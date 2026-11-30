"""The self-dispatch chain's decisions (scripts/forecast_chain.py), against a fake GitHub API.

The chain is the anthropic_direct workflow's OPT-IN fallback trigger (cron-job.org is the primary
one): with ``FORECAST_CHAIN_ENABLED=true`` the last job of a run waits for the next slot and starts
the workflow again, and with anything else it does nothing. Nothing here touches the network or
``gh``; the API is a recorded fake and time is a fake clock, so the properties that matter are
checked exactly: when a link dispatches, when it hands over, when it refuses, and that an
unreadable guard never costs a dispatch. The workflow side is pinned in
tests/test_workflow_reliability.py::TestSelfDispatchChain.
"""

from __future__ import annotations

import subprocess
from typing import Any

import pytest

from scripts import forecast_chain
from scripts.forecast_chain import ChainConfig, GitHubApiError

_REPO = "someone/fork"
_WORKFLOW = "run_bot_on_tournament_anthropic.yaml"
_WORKFLOW_PATH = f"repos/{_REPO}/actions/workflows/{_WORKFLOW}"
_RUNS_PATH = f"{_WORKFLOW_PATH}/runs?per_page={forecast_chain.RECENT_RUNS_PER_PAGE}"
_RUN_ID = 500


class FakeClock:
    def __init__(self, start: float = 1_000_000.0) -> None:
        self.t = start
        self.sleeps: list[float] = []

    def now(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.t += seconds


class FakeGitHub:
    """Canned responses per (method, path); a list is consumed one response per call, the last repeating."""

    def __init__(self, responses: dict[tuple[str, str], Any]) -> None:
        self.responses = dict(responses)
        self.calls: list[tuple[str, str, dict[str, str] | None]] = []

    def __call__(self, method: str, path: str, fields: dict[str, str] | None = None) -> Any:
        self.calls.append((method, path, fields))
        response = self.responses.get((method, path))
        if isinstance(response, list):
            response = response.pop(0) if len(response) > 1 else response[0]
        if isinstance(response, Exception):
            raise response
        return response

    def count(self, method: str, path: str) -> int:
        return sum(1 for called_method, called_path, _ in self.calls if (called_method, called_path) == (method, path))

    @property
    def dispatches(self) -> list[dict[str, str] | None]:
        return [
            fields for method, path, fields in self.calls if (method, path) == ("POST", f"{_WORKFLOW_PATH}/dispatches")
        ]


def _config(clock: FakeClock, *, started_ago: float = 120.0, override: str = "true", ref: str = "main") -> ChainConfig:
    return ChainConfig(
        repo=_REPO,
        workflow_file=_WORKFLOW,
        run_id=_RUN_ID,
        ref_name=ref,
        interval_seconds=15 * 60,
        run_started_epoch=clock.now() - started_ago,
        enabled_override=override,
    )


def _healthy() -> FakeGitHub:
    """A public repository on its default branch, nothing queued, the workflow active."""
    return FakeGitHub(
        {
            ("GET", f"repos/{_REPO}"): {"private": False, "default_branch": "main"},
            ("GET", _RUNS_PATH): {"workflow_runs": [{"id": _RUN_ID, "status": "in_progress"}]},
            ("GET", _WORKFLOW_PATH): {"state": "active"},
            ("POST", f"{_WORKFLOW_PATH}/dispatches"): None,
        }
    )


def _run(config: ChainConfig, api: FakeGitHub, clock: FakeClock) -> str:
    return forecast_chain.run_link(config, api, now=clock.now, sleep=clock.sleep)


class TestTheNormalLink:
    def test_it_waits_out_the_interval_from_the_bot_jobs_start_then_dispatches_once(self) -> None:
        clock = FakeClock()
        start = clock.now()
        api = _healthy()

        assert _run(_config(clock, started_ago=120.0), api, clock) == "dispatched"

        assert clock.now() - start == pytest.approx(15 * 60 - 120)
        assert api.dispatches == [{"ref": "main"}]

    def test_a_bot_run_longer_than_the_interval_still_leaves_a_minimum_gap(self) -> None:
        # A 40-minute bot run is already past its slot. Dispatching instantly is how a fast-failing
        # run would turn the chain into a tight loop, so the floor applies.
        clock = FakeClock()
        start = clock.now()
        api = _healthy()

        assert _run(_config(clock, started_ago=40 * 60), api, clock) == "dispatched"

        assert clock.now() - start == pytest.approx(forecast_chain.MIN_GAP_SECONDS)

    def test_it_polls_the_queue_about_once_a_minute_while_it_waits(self) -> None:
        clock = FakeClock()
        api = _healthy()

        _run(_config(clock, started_ago=0.0), api, clock)

        assert max(clock.sleeps) <= forecast_chain.POLL_SECONDS
        assert api.count("GET", _RUNS_PATH) == 15 + 1  # one read per sleep, and one more at the slot


class TestHandingOver:
    def test_a_run_already_queued_takes_over_and_nothing_is_dispatched(self) -> None:
        # A delivered cron firing or a manual dispatch is pending behind this run. Dispatching too
        # would cancel it; stopping lets it start at once and continue the chain.
        clock = FakeClock()
        queued = {"workflow_runs": [{"id": 501, "status": "pending"}, {"id": _RUN_ID, "status": "in_progress"}]}
        api = _healthy()
        api.responses[("GET", _RUNS_PATH)] = queued

        assert _run(_config(clock), api, clock) == "handed_over"

        assert api.dispatches == []
        assert clock.sleeps == [], "a link with a queued successor must release the group immediately"

    def test_a_run_that_arrives_mid_wait_is_handed_the_chain_within_one_poll(self) -> None:
        clock = FakeClock()
        only_me = {"workflow_runs": [{"id": _RUN_ID, "status": "in_progress"}]}
        with_successor = {"workflow_runs": [{"id": 777, "status": "queued"}, {"id": _RUN_ID, "status": "in_progress"}]}
        api = _healthy()
        api.responses[("GET", _RUNS_PATH)] = [only_me, only_me, with_successor]

        assert _run(_config(clock, started_ago=0.0), api, clock) == "handed_over"

        assert len(clock.sleeps) == 2
        assert api.dispatches == []

    def test_completed_runs_and_this_run_itself_are_not_successors(self) -> None:
        clock = FakeClock()
        api = _healthy()
        api.responses[("GET", _RUNS_PATH)] = {
            "workflow_runs": [
                {"id": _RUN_ID, "status": "in_progress"},
                {"id": 499, "status": "completed"},
                {"id": 498, "status": "completed"},
            ]
        }

        assert _run(_config(clock), api, clock) == "dispatched"


class TestRefusingToChain:
    @pytest.mark.parametrize("override", ["", "false", "0", "yes", "enabled"])
    def test_anything_but_true_stops_before_any_api_call(self, override: str) -> None:
        # Opt-in: the waiting job holds a runner for most of every interval, about 43,000
        # runner-minutes a month, which GitHub may treat as abuse even where it is free.
        clock = FakeClock()
        api = _healthy()

        assert _run(_config(clock, override=override), api, clock) == "skipped"

        assert api.calls == []
        assert clock.sleeps == []

    def test_the_refusal_says_how_to_opt_in(self) -> None:
        reason = forecast_chain.reason_not_to_chain(_config(FakeClock(), override=""), _healthy())
        assert reason is not None
        assert f"{forecast_chain.ENABLED_ENV}=true" in reason
        assert "'unset'" in reason

    def test_a_private_repository_chains_when_the_operator_says_so(self) -> None:
        clock = FakeClock()
        api = _healthy()
        api.responses[("GET", f"repos/{_REPO}")] = {"private": True, "default_branch": "main"}

        assert _run(_config(clock, override="true"), api, clock) == "dispatched"

    def test_a_run_on_another_branch_does_not_continue_the_chain(self) -> None:
        # A manual run of a feature branch shares the concurrency group; chaining from it would
        # move every later run onto that branch.
        clock = FakeClock()
        api = _healthy()

        assert _run(_config(clock, ref="experiment"), api, clock) == "skipped"
        assert api.dispatches == []

    def test_a_workflow_disabled_by_hand_is_left_alone(self) -> None:
        clock = FakeClock()
        api = _healthy()
        api.responses[("GET", _WORKFLOW_PATH)] = {"state": "disabled_manually"}

        assert _run(_config(clock), api, clock) == "skipped"

        assert api.dispatches == []
        assert api.count("PUT", f"{_WORKFLOW_PATH}/enable") == 0


class TestSurvivingGitHub:
    def test_a_workflow_disabled_for_inactivity_is_re_enabled_then_dispatched(self) -> None:
        # GitHub disables scheduled workflows after 60 days without repository activity, which
        # would end the cron and the chain together. A live link is the one thing that can undo it.
        clock = FakeClock()
        api = _healthy()
        api.responses[("GET", _WORKFLOW_PATH)] = {"state": "disabled_inactivity"}

        assert _run(_config(clock), api, clock) == "dispatched"

        assert api.count("PUT", f"{_WORKFLOW_PATH}/enable") == 1
        assert api.dispatches == [{"ref": "main"}]

    def test_unreadable_guards_never_cost_a_dispatch(self) -> None:
        # Every guard read fails. A missed dispatch costs forecasts and an extra one costs a
        # cancelled run, so the link carries on.
        clock = FakeClock()
        broken = GitHubApiError("HTTP 502")
        api = _healthy()
        api.responses[("GET", f"repos/{_REPO}")] = broken
        api.responses[("GET", _RUNS_PATH)] = broken
        api.responses[("GET", _WORKFLOW_PATH)] = broken

        assert _run(_config(clock), api, clock) == "dispatched"
        assert api.dispatches == [{"ref": "main"}]

    def test_a_malformed_runs_payload_reads_as_no_successor(self) -> None:
        clock = FakeClock()
        api = _healthy()
        api.responses[("GET", _RUNS_PATH)] = {"workflow_runs": [None, {"status": "queued"}, {"id": "x"}]}

        assert _run(_config(clock), api, clock) == "dispatched"

    def test_a_failing_dispatch_is_retried_with_backoff(self) -> None:
        clock = FakeClock()
        api = _healthy()
        api.responses[("POST", f"{_WORKFLOW_PATH}/dispatches")] = [
            GitHubApiError("HTTP 500"),
            GitHubApiError("HTTP 500"),
            None,
        ]

        assert _run(_config(clock, started_ago=40 * 60), api, clock) == "dispatched"

        assert len(api.dispatches) == 3
        assert clock.sleeps[-2:] == list(forecast_chain.DISPATCH_BACKOFFS_SECONDS[:2])

    def test_a_dispatch_that_never_succeeds_raises_so_the_job_goes_red(self) -> None:
        clock = FakeClock()
        api = _healthy()
        api.responses[("POST", f"{_WORKFLOW_PATH}/dispatches")] = GitHubApiError("HTTP 403: Resource not accessible")

        with pytest.raises(GitHubApiError, match="403"):
            _run(_config(clock), api, clock)

        assert len(api.dispatches) == 1 + len(forecast_chain.DISPATCH_BACKOFFS_SECONDS)

    def test_main_exits_non_zero_when_the_chain_breaks(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def _broken_link(*_args: Any, **_kwargs: Any) -> str:
            raise GitHubApiError("HTTP 403")

        monkeypatch.setattr(forecast_chain, "run_link", _broken_link)
        for name, value in {
            "GITHUB_REPOSITORY": _REPO,
            "GITHUB_RUN_ID": str(_RUN_ID),
            "GITHUB_REF_NAME": "main",
            forecast_chain.WORKFLOW_FILE_ENV: _WORKFLOW,
        }.items():
            monkeypatch.setenv(name, value)

        with pytest.raises(SystemExit) as excinfo:
            forecast_chain.main()
        assert excinfo.value.code == 1


class TestConfiguration:
    @pytest.mark.parametrize(
        ("raw", "expected_minutes"),
        [
            (None, 15),
            ("", 15),
            ("10", 10),
            ("not-a-number", 15),
            ("0", forecast_chain.MIN_INTERVAL_MINUTES),
            ("-5", forecast_chain.MIN_INTERVAL_MINUTES),
            ("240", forecast_chain.MAX_INTERVAL_MINUTES),
        ],
    )
    def test_the_interval_is_clamped_and_never_fails(self, raw: str | None, expected_minutes: int) -> None:
        # A typo in a repository variable must not end the chain, and 0 must not make it a tight loop.
        assert forecast_chain.interval_seconds_from(raw) == expected_minutes * 60

    def test_the_environment_is_read_into_one_config(self) -> None:
        env = {
            "GITHUB_REPOSITORY": _REPO,
            "GITHUB_RUN_ID": "42",
            "GITHUB_REF_NAME": "main",
            forecast_chain.WORKFLOW_FILE_ENV: _WORKFLOW,
            forecast_chain.RUN_STARTED_EPOCH_ENV: "900",
            forecast_chain.INTERVAL_MINUTES_ENV: "20",
            forecast_chain.ENABLED_ENV: " TRUE ",
        }

        config = forecast_chain.config_from_env(env, now=1000.0)

        assert config == ChainConfig(
            repo=_REPO,
            workflow_file=_WORKFLOW,
            run_id=42,
            ref_name="main",
            interval_seconds=20 * 60,
            run_started_epoch=900.0,
            enabled_override="true",
        )

    @pytest.mark.parametrize("raw_start", ["", "garbage", "5000"])
    def test_a_missing_malformed_or_future_start_reads_as_now(self, raw_start: str) -> None:
        # The bot job never started (no runner), or a skewed clock: the wait is then one full interval.
        env = {
            "GITHUB_REPOSITORY": _REPO,
            "GITHUB_RUN_ID": "42",
            "GITHUB_REF_NAME": "main",
            forecast_chain.WORKFLOW_FILE_ENV: _WORKFLOW,
            forecast_chain.RUN_STARTED_EPOCH_ENV: raw_start,
        }

        assert forecast_chain.config_from_env(env, now=1000.0).run_started_epoch == 1000.0


class TestGhApi:
    """The one function that shells out, with ``subprocess.run`` stubbed."""

    @staticmethod
    def _stub(
        monkeypatch: pytest.MonkeyPatch, *, returncode: int = 0, stdout: str = "", stderr: str = ""
    ) -> list[list[str]]:
        seen: list[list[str]] = []

        def _fake_run(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
            seen.append(cmd)
            return subprocess.CompletedProcess(cmd, returncode, stdout=stdout, stderr=stderr)

        monkeypatch.setattr(forecast_chain.subprocess, "run", _fake_run)
        return seen

    def test_fields_become_form_arguments_and_json_is_parsed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        seen = self._stub(monkeypatch, stdout='{"state": "active"}')

        assert forecast_chain.gh_api("POST", "repos/x/y/dispatches", {"ref": "main"}) == {"state": "active"}
        assert seen == [["gh", "api", "--method", "POST", "repos/x/y/dispatches", "-f", "ref=main"]]

    def test_an_empty_body_is_none(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # The dispatch and enable endpoints answer 204 with no body.
        self._stub(monkeypatch, stdout="")
        assert forecast_chain.gh_api("PUT", "repos/x/y/enable") is None

    def test_a_non_zero_exit_raises_with_the_stderr(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._stub(monkeypatch, returncode=1, stderr="HTTP 403: Resource not accessible by integration")
        with pytest.raises(GitHubApiError, match="Resource not accessible"):
            forecast_chain.gh_api("GET", "repos/x/y")

    def test_a_non_json_body_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._stub(monkeypatch, stdout="<html>bad gateway</html>")
        with pytest.raises(GitHubApiError, match="not JSON"):
            forecast_chain.gh_api("GET", "repos/x/y")

    def test_a_missing_gh_binary_or_a_hang_raises_the_same_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def _no_gh(*_args: Any, **_kwargs: Any) -> None:
            raise FileNotFoundError("gh")

        monkeypatch.setattr(forecast_chain.subprocess, "run", _no_gh)
        with pytest.raises(GitHubApiError, match="FileNotFoundError"):
            forecast_chain.gh_api("GET", "repos/x/y")
