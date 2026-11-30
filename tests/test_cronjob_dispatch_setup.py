"""Tests for the cron-job.org dispatcher setup (scripts/cronjob_dispatch_setup.py).

The script exists because GitHub delivers about a fifth of this repository's scheduled cron
firings, so an external dispatcher calls the workflow-dispatch endpoint instead; what is pinned
here is the exact job specs (URL, headers, body, cadence, enabled flags), the idempotency diff
(unchanged versus update, tolerant of remote-only fields, list order and header-name case), the
dry run's redaction (the GitHub token never appears in any output, the placeholder does), the
fail-fast on ``--apply`` without both secrets, and the target selection: upstream's three jobs on
upstream's repository when nothing is passed, a fork's repository and ref from ``--repo`` /
``GH_DISPATCH_REPO`` and ``--ref``, and the anthropic_direct job set from ``--profile`` or
``ROSTER_PROFILE``.

``FakeCronJobApi`` stands in for ``requests.Session`` with the REST API's own shapes, including the
one that matters for the diff: ``GET /jobs`` returns summaries WITHOUT ``extendedData`` or
``notification`` (only ``GET /jobs/<id>`` carries them), so a diff that read the list page alone
would fail here too. No live API: ``load_environment`` is neutralized so a developer's .env cannot
leak into the missing-secret cases, and the autouse egress guard in tests/conftest.py would raise
on any real connect anyway.
"""

from __future__ import annotations

import copy
import json
import re
from collections.abc import Sequence
from typing import Any

import pytest
import requests

from metaculus_bot import constants
from scripts import cronjob_dispatch_setup as setup
from scripts.cronjob_dispatch_setup import (
    ACTION_CREATE,
    ACTION_UNCHANGED,
    ACTION_UPDATE,
    ANTHROPIC_DIRECT_DISPATCH_JOBS,
    DISPATCH_JOBS,
    GH_DISPATCH_TOKEN_PLACEHOLDER,
    REQUEST_METHOD_POST,
    REQUEST_TIMEOUT_SECS,
    CronJobApiError,
    CronJobClient,
    DispatchJob,
    build_job_payload,
    job_matches,
    main,
    plan_actions,
)
from tests.http_fakes import json_response, text_response

FAKE_API_KEY = "cronjob-api-key-0123456789abcdef"
FAKE_GH_TOKEN = "github_pat_11ABCDEFG0123456789_secretpart"

FORK_REPO = "someone/nsb-fork"

TOURNAMENT, CUP, MANTIC = DISPATCH_JOBS
(ANTHROPIC_TOURNAMENT,) = ANTHROPIC_DIRECT_DISPATCH_JOBS


def remote_job(payload: dict[str, Any], job_id: int) -> dict[str, Any]:
    """A DetailedJob as cron-job.org returns it: our payload plus the fields the service adds."""
    job = copy.deepcopy(payload)
    job.update(
        {
            "jobId": job_id,
            "lastStatus": 0,
            "lastDuration": 0,
            "lastExecution": 0,
            "nextExecution": 1_800_000_000,
            "type": 0,
            "requestTimeout": -1,
            "redirectSuccess": False,
            "folderId": 0,
            "auth": {"enable": False, "user": "", "password": ""},
        }
    )
    job["schedule"]["expiresAt"] = 0
    job["notification"].update({"onFailureCount": 1, "onSslCertExpiry": False, "onSslCertExpirySeconds": 604800})
    return job


class FakeCronJobApi:
    """An in-memory cron-job.org behind the ``requests.Session`` surface the client uses."""

    _DETAIL_ONLY = ("extendedData", "notification", "auth")

    def __init__(self, jobs: Sequence[dict[str, Any]] = (), *, fail_with: tuple[int, str] | None = None) -> None:
        self.jobs: dict[int, dict[str, Any]] = {job["jobId"]: copy.deepcopy(job) for job in jobs}
        self.calls: list[tuple[str, str, dict[str, Any] | None]] = []
        self.headers: dict[str, str] = {}
        self._fail_with = fail_with
        self._next_id = 9000

    def request(self, method: str, url: str, *, json: dict[str, Any] | None, timeout: int) -> requests.Response:
        assert timeout == REQUEST_TIMEOUT_SECS
        assert url.startswith("https://api.cron-job.org/")
        path = url.removeprefix("https://api.cron-job.org")
        self.calls.append((method, path, json))
        if self._fail_with is not None:
            status, body = self._fail_with
            return text_response(body, status=status)
        if (method, path) == ("GET", "/jobs"):
            return json_response({"jobs": [self._summary(job) for job in self.jobs.values()], "someFailed": False})
        if method == "PUT" and path == "/jobs":
            assert json is not None
            self._next_id += 1
            self.jobs[self._next_id] = remote_job(json["job"], self._next_id)
            return json_response({"jobId": self._next_id})
        job_id = int(path.removeprefix("/jobs/"))
        if job_id not in self.jobs:
            return text_response("", status=404)
        if method == "GET":
            return json_response({"jobDetails": self.jobs[job_id]})
        assert method == "PATCH"
        assert json is not None
        self.jobs[job_id].update(copy.deepcopy(json["job"]))
        return json_response({})

    def _summary(self, job: dict[str, Any]) -> dict[str, Any]:
        return {name: value for name, value in job.items() if name not in self._DETAIL_ONLY}

    @property
    def writes(self) -> list[tuple[str, str, dict[str, Any] | None]]:
        return [call for call in self.calls if call[0] in ("PUT", "PATCH")]


def desired(job: DispatchJob) -> dict[str, Any]:
    return build_job_payload(job, FAKE_GH_TOKEN)


def payloads_printed(out: str) -> dict[str, dict[str, Any]]:
    """The dry run's JSON payloads keyed by title, parsed back from the ``--- title (file) ---`` blocks."""
    blocks = re.split(r"^--- (.+?) \(.+?\) ---$", out, flags=re.MULTILINE)[1:]
    decoder = json.JSONDecoder()
    return {title: decoder.raw_decode(body.lstrip())[0] for title, body in zip(blocks[::2], blocks[1::2], strict=True)}


@pytest.fixture
def clean_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    """No .env load, no secret or target variable set, no real sleeps; returns the patcher for ``secrets_env``."""
    monkeypatch.setattr(setup, "load_environment", lambda: None)
    monkeypatch.delenv(setup.CRONJOB_API_KEY_ENV, raising=False)
    monkeypatch.delenv(setup.GH_DISPATCH_TOKEN_ENV, raising=False)
    monkeypatch.delenv(setup.GH_DISPATCH_REPO_ENV, raising=False)
    monkeypatch.delenv(setup.ROSTER_PROFILE_ENV, raising=False)
    monkeypatch.setattr(setup.time, "sleep", lambda _secs: None)
    return monkeypatch


@pytest.fixture
def secrets_env(clean_env: pytest.MonkeyPatch) -> None:
    clean_env.setenv(setup.CRONJOB_API_KEY_ENV, FAKE_API_KEY)
    clean_env.setenv(setup.GH_DISPATCH_TOKEN_ENV, FAKE_GH_TOKEN)


@pytest.fixture
def no_session(monkeypatch: pytest.MonkeyPatch) -> None:
    """Any attempt to build a requests.Session is a test failure: these paths must never reach the API."""

    def _refuse() -> None:
        raise AssertionError("requests.Session constructed on a path that must make no request")

    monkeypatch.setattr(setup.requests, "Session", _refuse)


def install_fake_api(monkeypatch: pytest.MonkeyPatch, api: FakeCronJobApi) -> FakeCronJobApi:
    monkeypatch.setattr(setup.requests, "Session", lambda: api)
    return api


class TestJobTable:
    def test_the_three_jobs_and_their_cadence(self):
        assert [(job.title, job.workflow_file, job.minutes, job.enabled) for job in DISPATCH_JOBS] == [
            ("metaculus-bot dispatch: tournament", "run_bot_on_tournament.yaml", (2, 32), True),
            ("metaculus-bot dispatch: metaculus cup", "run_bot_on_metaculus_cup.yaml", (12, 42), True),
            ("metaculus-bot dispatch: mantic", "run_bot_on_mantic.yaml", (1, 16), True),
        ]

    def test_titles_are_unique_because_they_are_the_match_key(self):
        titles = [job.title for job in DISPATCH_JOBS]
        assert len(set(titles)) == len(titles)

    def test_minutes_never_collide_across_workflows(self):
        minutes = [minute for job in DISPATCH_JOBS for minute in job.minutes]
        assert len(set(minutes)) == len(minutes)


class TestJobPayload:
    def test_tournament_payload_exactly(self):
        assert build_job_payload(TOURNAMENT, GH_DISPATCH_TOKEN_PLACEHOLDER) == {
            "title": "metaculus-bot dispatch: tournament",
            "url": "https://api.github.com/repos/No-Stream/nostreambot-metaculus-bot/actions/workflows/run_bot_on_tournament.yaml/dispatches",
            "enabled": True,
            "saveResponses": False,
            "requestMethod": 1,
            "schedule": {
                "timezone": "UTC",
                "hours": [-1],
                "mdays": [-1],
                "minutes": [2, 32],
                "months": [-1],
                "wdays": [-1],
            },
            "extendedData": {
                "headers": {
                    "Authorization": "Bearer <GH_DISPATCH_TOKEN>",
                    "Accept": "application/vnd.github+json",
                    "X-GitHub-Api-Version": "2022-11-28",
                    "Content-Type": "application/json",
                },
                "body": '{"ref":"main"}',
            },
            "notification": {"onFailure": True, "onSuccess": False, "onDisable": True},
        }

    @pytest.mark.parametrize("job", DISPATCH_JOBS, ids=lambda job: job.workflow_file)
    def test_every_job_posts_a_main_dispatch_for_its_workflow(self, job: DispatchJob):
        payload = desired(job)

        assert payload["url"].endswith(f"/actions/workflows/{job.workflow_file}/dispatches")
        assert payload["requestMethod"] == REQUEST_METHOD_POST == 1
        assert payload["extendedData"]["body"] == '{"ref":"main"}'
        assert payload["extendedData"]["headers"]["Authorization"] == f"Bearer {FAKE_GH_TOKEN}"
        assert payload["schedule"]["minutes"] == list(job.minutes)
        assert payload["enabled"] is job.enabled

    def test_every_dispatch_job_is_enabled_by_default(self):
        assert {job.workflow_file: desired(job)["enabled"] for job in DISPATCH_JOBS} == {
            "run_bot_on_tournament.yaml": True,
            "run_bot_on_metaculus_cup.yaml": True,
            "run_bot_on_mantic.yaml": True,
        }


class TestJobMatches:
    def test_remote_only_fields_do_not_count_as_a_difference(self):
        assert job_matches(desired(CUP), remote_job(desired(CUP), 42))

    def test_minute_order_and_header_name_case_do_not_count(self):
        remote = remote_job(desired(CUP), 42)
        remote["schedule"]["minutes"] = [42, 12]
        remote["extendedData"]["headers"] = {
            name.lower(): value for name, value in remote["extendedData"]["headers"].items()
        }

        assert job_matches(desired(CUP), remote)

    @pytest.mark.parametrize(
        "mutate",
        [
            pytest.param(lambda job: job.__setitem__("enabled", False), id="enabled"),
            pytest.param(lambda job: job["schedule"].__setitem__("minutes", [12, 43]), id="minutes"),
            pytest.param(lambda job: job["schedule"].__setitem__("hours", [3]), id="hours"),
            pytest.param(lambda job: job["extendedData"].__setitem__("body", '{"ref":"dev"}'), id="body"),
            pytest.param(
                lambda job: job["extendedData"]["headers"].__setitem__("Authorization", "Bearer rotated"),
                id="rotated-token",
            ),
            pytest.param(lambda job: job["notification"].__setitem__("onFailure", False), id="notification"),
            pytest.param(lambda job: job.__setitem__("url", "https://api.github.com/other"), id="url"),
        ],
    )
    def test_a_differing_owned_field_is_a_difference(self, mutate):
        remote = remote_job(desired(CUP), 42)
        mutate(remote)
        assert not job_matches(desired(CUP), remote)


class TestDryRun:
    @pytest.mark.usefixtures("clean_env", "no_session")
    def test_without_secrets_prints_redacted_payloads_and_no_plan(self, capsys):
        assert main([]) == 0

        out = capsys.readouterr().out
        payloads = payloads_printed(out)
        assert list(payloads) == [job.title for job in DISPATCH_JOBS]
        for job in DISPATCH_JOBS:
            assert payloads[job.title] == build_job_payload(job, GH_DISPATCH_TOKEN_PLACEHOLDER)
            assert payloads[job.title]["extendedData"]["headers"]["Authorization"] == "Bearer <GH_DISPATCH_TOKEN>"
        assert "Skipped reading the cron-job.org account: CRONJOB_API_KEY and GH_DISPATCH_TOKEN not set" in out
        assert "would-" not in out

    @pytest.mark.usefixtures("clean_env", "no_session")
    def test_one_missing_secret_names_only_that_one(self, monkeypatch, capsys):
        monkeypatch.setenv(setup.CRONJOB_API_KEY_ENV, FAKE_API_KEY)

        assert main([]) == 0

        out = capsys.readouterr().out
        assert "Skipped reading the cron-job.org account: GH_DISPATCH_TOKEN not set" in out
        assert FAKE_API_KEY not in out

    @pytest.mark.usefixtures("clean_env", "no_session")
    def test_dry_run_shows_the_mantic_payload_enabled_by_default(self, capsys):
        assert main([]) == 0
        assert payloads_printed(capsys.readouterr().out)[MANTIC.title]["enabled"] is True

    def test_obsolete_enable_mantic_option_is_rejected(self, capsys):
        with pytest.raises(SystemExit) as excinfo:
            main(["--enable-mantic"])

        assert excinfo.value.code == 2
        assert "unrecognized arguments: --enable-mantic" in capsys.readouterr().err

    @pytest.mark.usefixtures("secrets_env")
    def test_with_secrets_plans_against_the_account_without_writing(self, monkeypatch, capsys):
        stale_mantic = remote_job(desired(MANTIC), 502)
        stale_mantic["schedule"]["minutes"] = [5, 35]
        api = install_fake_api(monkeypatch, FakeCronJobApi([remote_job(desired(CUP), 501), stale_mantic]))

        assert main([]) == 0

        out = capsys.readouterr().out
        plan = [line for line in out.splitlines() if line.startswith(("would-", "unchanged"))]
        assert plan == [
            "would-create  id=-         minutes=2,32   enabled=true   metaculus-bot dispatch: tournament",
            "unchanged     id=501       minutes=12,42  enabled=true   metaculus-bot dispatch: metaculus cup",
            "would-update  id=502       minutes=1,16   enabled=true   metaculus-bot dispatch: mantic",
        ]
        assert api.writes == []
        assert [call[:2] for call in api.calls] == [("GET", "/jobs"), ("GET", "/jobs/501"), ("GET", "/jobs/502")]
        assert api.headers == {"Authorization": f"Bearer {FAKE_API_KEY}"}
        assert FAKE_GH_TOKEN not in out
        assert FAKE_API_KEY not in out
        assert out.count(GH_DISPATCH_TOKEN_PLACEHOLDER) == len(DISPATCH_JOBS)


class TestApply:
    @pytest.mark.usefixtures("clean_env", "no_session")
    def test_apply_without_secrets_fails_fast_before_any_request(self, capsys):
        with pytest.raises(SystemExit) as excinfo:
            main(["--apply"])

        assert excinfo.value.code == 2
        err = capsys.readouterr().err
        assert "--apply needs CRONJOB_API_KEY and GH_DISPATCH_TOKEN" in err

    @pytest.mark.usefixtures("clean_env", "no_session")
    def test_apply_with_one_secret_names_the_missing_one(self, monkeypatch, capsys):
        monkeypatch.setenv(setup.GH_DISPATCH_TOKEN_ENV, FAKE_GH_TOKEN)

        with pytest.raises(SystemExit):
            main(["--apply"])

        err = capsys.readouterr().err
        assert "--apply needs CRONJOB_API_KEY in the environment" in err
        assert FAKE_GH_TOKEN not in err

    @pytest.mark.usefixtures("secrets_env")
    def test_apply_creates_updates_and_leaves_unchanged(self, monkeypatch, capsys):
        stale_mantic = remote_job(desired(MANTIC), 502)
        stale_mantic["schedule"]["minutes"] = [5, 35]
        api = install_fake_api(monkeypatch, FakeCronJobApi([remote_job(desired(CUP), 501), stale_mantic]))
        sleeps: list[float] = []
        monkeypatch.setattr(setup.time, "sleep", sleeps.append)

        assert main(["--apply"]) == 0

        out = capsys.readouterr().out
        assert out.splitlines() == [
            "create        id=9001      minutes=2,32   enabled=true   metaculus-bot dispatch: tournament",
            "unchanged     id=501       minutes=12,42  enabled=true   metaculus-bot dispatch: metaculus cup",
            "update        id=502       minutes=1,16   enabled=true   metaculus-bot dispatch: mantic",
        ]
        assert api.writes == [
            ("PUT", "/jobs", {"job": desired(TOURNAMENT)}),
            ("PATCH", "/jobs/502", {"job": desired(MANTIC)}),
        ]
        assert sleeps == [setup.WRITE_SPACING_SECS]
        assert api.jobs[502]["enabled"] is True
        assert FAKE_GH_TOKEN not in out

    @pytest.mark.usefixtures("secrets_env")
    def test_a_second_apply_changes_nothing(self, monkeypatch, capsys):
        api = install_fake_api(monkeypatch, FakeCronJobApi())

        assert main(["--apply"]) == 0
        first_writes = list(api.writes)
        assert [call[0] for call in first_writes] == ["PUT", "PUT", "PUT"]
        capsys.readouterr()

        assert main(["--apply"]) == 0

        assert api.writes == first_writes
        assert all(line.startswith("unchanged") for line in capsys.readouterr().out.splitlines())

    @pytest.mark.usefixtures("secrets_env")
    def test_plain_apply_keeps_the_active_mantic_job_enabled(self, monkeypatch, capsys):
        api = install_fake_api(
            monkeypatch, FakeCronJobApi([remote_job(desired(job), 600 + i) for i, job in enumerate(DISPATCH_JOBS)])
        )

        assert main(["--apply"]) == 0

        assert api.writes == []
        assert api.jobs[602]["enabled"] is True
        assert "unchanged     id=602" in capsys.readouterr().out

    @pytest.mark.usefixtures("secrets_env")
    def test_non_2xx_exits_non_zero_with_status_and_body_and_no_secret(self, monkeypatch, capsys):
        install_fake_api(monkeypatch, FakeCronJobApi(fail_with=(401, '{"error":"invalid api key"}')))

        assert main(["--apply"]) == 1

        captured = capsys.readouterr()
        assert captured.err.strip() == 'cron-job.org API error: HTTP 401: {"error":"invalid api key"}'
        assert FAKE_API_KEY not in captured.out + captured.err
        assert FAKE_GH_TOKEN not in captured.out + captured.err

    @pytest.mark.usefixtures("secrets_env")
    def test_duplicate_titles_abort_instead_of_guessing(self, monkeypatch):
        api = install_fake_api(
            monkeypatch, FakeCronJobApi([remote_job(desired(CUP), 701), remote_job(desired(CUP), 702)])
        )

        with pytest.raises(
            SystemExit,
            match=r"2 cron-job.org jobs share the title 'metaculus-bot dispatch: metaculus cup' \(ids 701, 702\)",
        ):
            plan_actions(CronJobClient(FAKE_API_KEY), [desired(CUP)])

        assert api.writes == []


class TestAnthropicDirectJobSet:
    def test_one_job_four_firings_an_hour_and_no_upstream_workflow(self):
        assert [(job.title, job.workflow_file, job.minutes, job.enabled) for job in ANTHROPIC_DIRECT_DISPATCH_JOBS] == [
            (
                "metaculus-bot dispatch: anthropic_direct tournament",
                "run_bot_on_tournament_anthropic.yaml",
                (2, 17, 32, 47),
                True,
            ),
        ]
        upstream_files = {job.workflow_file for job in DISPATCH_JOBS}
        assert not upstream_files & {job.workflow_file for job in ANTHROPIC_DIRECT_DISPATCH_JOBS}

    def test_its_title_never_matches_an_upstream_job(self):
        # Titles are the match key in the account: a shared title would make one set patch the other's job.
        assert not {job.title for job in DISPATCH_JOBS} & {job.title for job in ANTHROPIC_DIRECT_DISPATCH_JOBS}

    def test_the_profile_names_are_the_ones_the_bot_reads(self):
        assert setup.ROSTER_PROFILE_ENV == constants.ROSTER_PROFILE_ENV
        assert set(setup.JOB_SETS) == {constants.ROSTER_PROFILE_DEFAULT, constants.ROSTER_PROFILE_ANTHROPIC_DIRECT}

    def test_fork_payload_exactly(self):
        assert build_job_payload(ANTHROPIC_TOURNAMENT, GH_DISPATCH_TOKEN_PLACEHOLDER, repo=FORK_REPO, ref="main") == {
            "title": "metaculus-bot dispatch: anthropic_direct tournament",
            "url": "https://api.github.com/repos/someone/nsb-fork/actions/workflows/run_bot_on_tournament_anthropic.yaml/dispatches",
            "enabled": True,
            "saveResponses": False,
            "requestMethod": 1,
            "schedule": {
                "timezone": "UTC",
                "hours": [-1],
                "mdays": [-1],
                "minutes": [2, 17, 32, 47],
                "months": [-1],
                "wdays": [-1],
            },
            "extendedData": {
                "headers": {
                    "Authorization": "Bearer <GH_DISPATCH_TOKEN>",
                    "Accept": "application/vnd.github+json",
                    "X-GitHub-Api-Version": "2022-11-28",
                    "Content-Type": "application/json",
                },
                "body": '{"ref":"main"}',
            },
            "notification": {"onFailure": True, "onSuccess": False, "onDisable": True},
        }


class TestTargetSelection:
    @staticmethod
    def _dry_run(capsys, argv: list[str]) -> tuple[str, dict[str, dict[str, Any]]]:
        assert main(argv) == 0
        out = capsys.readouterr().out
        return out, payloads_printed(out)

    @pytest.mark.usefixtures("clean_env", "no_session")
    def test_nothing_passed_keeps_upstreams_jobs_repo_and_ref(self, capsys):
        out, payloads = self._dry_run(capsys, [])

        assert "Target: No-Stream/nostreambot-metaculus-bot ref=main profile=default" in out
        assert list(payloads) == [job.title for job in DISPATCH_JOBS]

    @pytest.mark.usefixtures("clean_env", "no_session")
    def test_the_profile_flag_selects_the_anthropic_job_set_on_the_given_repo(self, capsys):
        out, payloads = self._dry_run(capsys, ["--profile", "anthropic_direct", "--repo", FORK_REPO])

        assert "Target: someone/nsb-fork ref=main profile=anthropic_direct" in out
        assert payloads == {
            ANTHROPIC_TOURNAMENT.title: build_job_payload(
                ANTHROPIC_TOURNAMENT, GH_DISPATCH_TOKEN_PLACEHOLDER, repo=FORK_REPO
            )
        }

    @pytest.mark.usefixtures("no_session")
    def test_roster_profile_and_gh_dispatch_repo_in_the_environment_do_the_same(self, clean_env, capsys):
        clean_env.setenv(setup.ROSTER_PROFILE_ENV, " Anthropic_Direct ")
        clean_env.setenv(setup.GH_DISPATCH_REPO_ENV, FORK_REPO)

        _, payloads = self._dry_run(capsys, [])

        assert list(payloads) == [ANTHROPIC_TOURNAMENT.title]
        assert payloads[ANTHROPIC_TOURNAMENT.title]["url"].startswith(f"https://api.github.com/repos/{FORK_REPO}/")

    @pytest.mark.usefixtures("no_session")
    def test_flags_beat_the_environment(self, clean_env, capsys):
        clean_env.setenv(setup.ROSTER_PROFILE_ENV, "anthropic_direct")
        clean_env.setenv(setup.GH_DISPATCH_REPO_ENV, "someone/else")

        out, payloads = self._dry_run(capsys, ["--profile", "default", "--repo", FORK_REPO])

        assert "profile=default" in out
        assert list(payloads) == [job.title for job in DISPATCH_JOBS]
        for payload in payloads.values():
            assert payload["url"].startswith(f"https://api.github.com/repos/{FORK_REPO}/")

    @pytest.mark.usefixtures("no_session")
    def test_a_roster_profile_with_no_job_set_falls_back_to_the_default_set(self, clean_env, capsys):
        clean_env.setenv(setup.ROSTER_PROFILE_ENV, "something-else")

        _, payloads = self._dry_run(capsys, [])

        assert list(payloads) == [job.title for job in DISPATCH_JOBS]

    @pytest.mark.usefixtures("clean_env", "no_session")
    def test_the_ref_flag_changes_only_the_dispatch_body(self, capsys):
        _, payloads = self._dry_run(capsys, ["--ref", "experiment"])

        for job in DISPATCH_JOBS:
            assert payloads[job.title]["extendedData"]["body"] == '{"ref":"experiment"}'
            assert payloads[job.title]["url"] == desired(job)["url"]

    @pytest.mark.usefixtures("clean_env", "no_session")
    def test_the_anthropic_profile_without_a_repo_fails_before_any_request(self, capsys):
        with pytest.raises(SystemExit) as excinfo:
            main(["--profile", "anthropic_direct"])

        assert excinfo.value.code == 2
        assert "pass --repo owner/name or set GH_DISPATCH_REPO" in capsys.readouterr().err

    @pytest.mark.parametrize("repo", ["noslash", "a/b/c", "owner/..", "owner/.", "owner/name?x=1", "-owner/name"])
    @pytest.mark.usefixtures("clean_env", "no_session")
    def test_a_malformed_repo_is_rejected(self, repo, capsys):
        with pytest.raises(SystemExit) as excinfo:
            main([f"--repo={repo}"])

        assert excinfo.value.code == 2
        assert "--repo must look like owner/name" in capsys.readouterr().err

    @pytest.mark.usefixtures("clean_env", "no_session")
    def test_an_unknown_profile_flag_is_rejected(self, capsys):
        with pytest.raises(SystemExit) as excinfo:
            main(["--profile", "anthropic-direct", "--repo", FORK_REPO])

        assert excinfo.value.code == 2
        assert "invalid choice" in capsys.readouterr().err

    @pytest.mark.usefixtures("secrets_env")
    def test_apply_for_the_fork_creates_only_the_anthropic_job_and_prints_no_secret(self, monkeypatch, capsys):
        api = install_fake_api(monkeypatch, FakeCronJobApi([remote_job(desired(CUP), 501)]))

        assert main(["--profile", "anthropic_direct", "--repo", FORK_REPO, "--apply"]) == 0

        captured = capsys.readouterr()
        assert captured.out.splitlines() == [
            "create        id=9001      minutes=2,17,32,47 enabled=true   "
            "metaculus-bot dispatch: anthropic_direct tournament",
        ]
        expected = build_job_payload(ANTHROPIC_TOURNAMENT, FAKE_GH_TOKEN, repo=FORK_REPO)
        assert api.writes == [("PUT", "/jobs", {"job": expected})]
        assert api.jobs[501] == remote_job(desired(CUP), 501), "an upstream job in the same account is left alone"
        for secret in (FAKE_GH_TOKEN, FAKE_API_KEY):
            assert secret not in captured.out + captured.err

    @pytest.mark.usefixtures("secrets_env")
    def test_a_second_fork_apply_changes_nothing(self, monkeypatch, capsys):
        api = install_fake_api(monkeypatch, FakeCronJobApi())
        argv = ["--profile", "anthropic_direct", "--repo", FORK_REPO, "--apply"]

        assert main(argv) == 0
        first_writes = list(api.writes)
        capsys.readouterr()
        assert main(argv) == 0

        assert api.writes == first_writes
        assert capsys.readouterr().out.startswith("unchanged")


class TestClient:
    def test_non_2xx_raises_with_status_and_body(self, monkeypatch):
        install_fake_api(monkeypatch, FakeCronJobApi(fail_with=(429, "rate limited")))

        with pytest.raises(CronJobApiError, match="HTTP 429: rate limited") as excinfo:
            CronJobClient(FAKE_API_KEY).list_jobs()

        assert (excinfo.value.status_code, excinfo.value.body) == (429, "rate limited")

    def test_planned_action_repr_hides_the_payload(self):
        action = setup.PlannedAction(ACTION_CREATE, desired(TOURNAMENT), None)
        assert FAKE_GH_TOKEN not in repr(action)

    def test_action_kinds_are_the_three_words_the_report_prints(self):
        assert (ACTION_CREATE, ACTION_UPDATE, ACTION_UNCHANGED) == ("create", "update", "unchanged")
