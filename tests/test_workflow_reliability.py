"""Guards that a hung workflow step cannot hold a concurrency group for hours.

On 2026-08-19 the Azure Ubuntu mirror failed over and ``apt-get update`` hung inside
``playwright install --with-deps`` on four tournament runs. The step carried
``continue-on-error: true``, which covers a step that FAILS and not one that HANGS, and
no step-level ``timeout-minutes``, so each hang ran to the job-level backstop of 300
minutes while holding ``concurrency.group: ${{ github.workflow }}``. GitHub allows at
most one PENDING run per group and cancels the existing pending one when a new run
arrives, so 54 of the day's 68 fires were evicted, the group was held 18 of 24 hours,
and q45374 and q45375 opened and closed without a forecast.

The fix has two halves and this module pins both, because either alone leaves the hole:

1. Every step that shells out or touches the network declares its own
   ``timeout-minutes``. A step cap kills the process, lets ``continue-on-error`` do what
   it was already there for, and — where the step is not allowed to fail — reports a
   ``failure`` rather than the ``cancelled`` a job-level timeout reports, which is
   indistinguishable from a concurrency eviction.
2. Every job declares ``timeout-minutes`` at all, so nothing inherits GitHub's 360.

The numbers are sized in scratch/residual_2026-08-24/workflow_reliability_audit.md off
measured step durations (scratch/residual_2026-08-24/track_c_step_timings.json), with
one hard floor asserted here: the ``Run bot`` cap must clear the bot's OWN per-question
contract in constants.py, or the workflow silently truncates a run in the second it was
about to publish — the forfeit these caps exist to prevent. ``test_bot_basic.yaml``
shipped exactly that inversion, a 60-minute job cap over a 3600-second contract.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

from metaculus_bot.constants import (
    METACULUS_CLOSE_WINDOW_SECONDS,
    PER_QUESTION_WALL_CLOCK_DEADLINE,
    PUBLISH_RESERVE_SECONDS,
    TIME_BUDGET_FAST_PATH_THRESHOLD,
    WALL_CLOCK_STACKING_MIN_BUDGET,
)
from scripts import cronjob_dispatch_setup, forecast_chain

_REPO_ROOT = Path(__file__).resolve().parent.parent
_WORKFLOW_DIR = _REPO_ROOT / ".github" / "workflows"

# Repo-relative posix paths only: an assertion on a path derived from the developer's
# checkout passes locally by construction and fails on the first CI run.
_ALL_WORKFLOWS = sorted(p.relative_to(_REPO_ROOT).as_posix() for p in _WORKFLOW_DIR.glob("*.y*ml"))
_BOT_WORKFLOWS = sorted(p.relative_to(_REPO_ROOT).as_posix() for p in _WORKFLOW_DIR.glob("*bot*.y*ml"))
_NON_BOT_WORKFLOWS = sorted(set(_ALL_WORKFLOWS) - set(_BOT_WORKFLOWS))
# The ROSTER_PROFILE=anthropic_direct workflow (docs/anthropic_profile.md): Anthropic, AskNews, FRED and
# Metaculus keys only, so it deliberately carries neither the donated OpenRouter key nor the paid
# Gemini url_context rung; TestAnthropicDirectWorkflow pins that instead.
_ANTHROPIC_DIRECT_WORKFLOW = ".github/workflows/run_bot_on_tournament_anthropic.yaml"
_OPENROUTER_BOT_WORKFLOWS = [p for p in _BOT_WORKFLOWS if p != _ANTHROPIC_DIRECT_WORKFLOW]
# The opt-in self-dispatch chain job (scripts/forecast_chain.py), which only the anthropic_direct
# workflow carries: it sleeps and calls the GitHub API, so its cap answers to the chain interval and
# not to the bot's per-question contract. TestSelfDispatchChain pins it.
_CHAIN_JOB = "keep_coverage"

# Steps that provably cannot hang, so a cap would be noise: no network, no subprocess.
_UNCAPPED_BY_DESIGN = {"Warn if Playwright install failed"}

# Worst healthy duration measured over 200 successful runs per step, in seconds
# (track_c_step_timings.json), keyed by the step's LABEL — its ``name``, or its ``uses``
# for the action steps that declare none. Matched by prefix so bumping an action's
# version does not silently drop that step from the check. Caps must clear these by the
# multiple below, or a slow runner day starts killing healthy steps.
_MEASURED_WORST_SECONDS = {
    "Check out repository": 4,
    "astral-sh/setup-uv": 3,
    "Install dependencies": 22,
    "Install Playwright Chromium": 55,
    "Upload research outputs": 2,
}
_MIN_HEADROOM_OVER_MEASURED = 5

# A hang must cost far less than the 180-minute window a tournament question is open
# for; 300 (the pre-fix value) is longer than the whole window.
_MAX_TOLERABLE_JOB_CAP_MINUTES = 90

# ci.yaml and claude.yml have no publish deadline to protect, so their caps answer to
# measured duration alone: the worst of 131 successful CI jobs is 245 s, and claude.yml
# has never run past its @claude gate. Both bounds matter. Above, GitHub's uncapped
# 360-minute default is the defect these caps exist to remove, and claude.yml is the one
# workflow that spends a paid key while it hangs; below, a cap under 5 minutes would
# start killing healthy jobs — a red required check on a slow runner day.
_MAX_NON_BOT_JOB_CAP_MINUTES = 60
_MIN_JOB_CAP_MINUTES = 5


def _workflow(rel_path: str) -> dict[str, Any]:
    return yaml.safe_load((_REPO_ROOT / rel_path).read_text())


def _steps(workflow: dict[str, Any]) -> list[dict[str, Any]]:
    return [step for job in workflow["jobs"].values() for step in job.get("steps", [])]


def _named_step(workflow: dict[str, Any], name: str) -> dict[str, Any]:
    matches = [step for step in _steps(workflow) if step.get("name") == name]
    assert len(matches) == 1, f"expected exactly one {name!r} step, got {len(matches)}"
    return matches[0]


def _step_label(step: dict[str, Any]) -> str:
    return step.get("name") or step.get("uses", "<unnamed>")


def _labelled_step(workflow: dict[str, Any], label_prefix: str) -> dict[str, Any]:
    """The one step whose label starts with ``label_prefix`` (see _MEASURED_WORST_SECONDS)."""
    matches = [step for step in _steps(workflow) if _step_label(step).startswith(label_prefix)]
    assert len(matches) == 1, f"expected exactly one step labelled {label_prefix!r}, got {len(matches)}"
    return matches[0]


class TestEveryJobIsCapped:
    """No job may inherit GitHub's 360-minute default, in any workflow."""

    def test_the_workflow_set_is_what_we_think_it_is(self) -> None:
        # Pinned so a NEW workflow has to satisfy the invariants below rather than
        # silently escape them. .y*ml because both spellings are live (claude.yml).
        assert _ALL_WORKFLOWS == [
            ".github/workflows/ci.yaml",
            ".github/workflows/claude.yml",
            ".github/workflows/fetch_diagnostic.yaml",
            ".github/workflows/forecast_notification_test.yaml",
            ".github/workflows/run_bot_on_mantic.yaml",
            ".github/workflows/run_bot_on_metaculus_cup.yaml",
            ".github/workflows/run_bot_on_minibench.yaml",
            ".github/workflows/run_bot_on_tournament.yaml",
            ".github/workflows/run_bot_on_tournament_anthropic.yaml",
            ".github/workflows/test_bot.yaml",
            ".github/workflows/test_bot_basic.yaml",
        ]

    @pytest.mark.parametrize("rel_path", _ALL_WORKFLOWS)
    def test_workflow_parses(self, rel_path: str) -> None:
        # A yaml GitHub cannot parse is a workflow that silently never runs, and for the
        # cron bot workflows that is indistinguishable from cron starvation.
        assert _workflow(rel_path)["jobs"], f"{rel_path} declares no jobs"

    @pytest.mark.parametrize("rel_path", _ALL_WORKFLOWS)
    def test_every_job_declares_a_timeout(self, rel_path: str) -> None:
        for job_name, job in _workflow(rel_path)["jobs"].items():
            assert isinstance(job.get("timeout-minutes"), int), (
                f"{rel_path}:{job_name} has no timeout-minutes, so it inherits GitHub's 360-minute "
                "default — six hours of a held concurrency group per hang"
            )


class TestBotWorkflowStepsAreCapped:
    @pytest.mark.parametrize("rel_path", _BOT_WORKFLOWS)
    def test_every_step_that_can_hang_declares_a_timeout(self, rel_path: str) -> None:
        for step in _steps(_workflow(rel_path)):
            label = _step_label(step)
            if label in _UNCAPPED_BY_DESIGN:
                continue
            assert isinstance(step.get("timeout-minutes"), int), (
                f"{rel_path}: step {label!r} shells out or hits the network with no timeout-minutes. "
                "The job cap is not a substitute: it fires late and reports `cancelled`, which reads "
                "identically to a concurrency eviction in the run list"
            )

    @pytest.mark.parametrize("rel_path", _BOT_WORKFLOWS)
    def test_step_caps_clear_the_measured_worst_case(self, rel_path: str) -> None:
        for label, worst_seconds in _MEASURED_WORST_SECONDS.items():
            cap_seconds = _labelled_step(_workflow(rel_path), label)["timeout-minutes"] * 60
            assert cap_seconds >= worst_seconds * _MIN_HEADROOM_OVER_MEASURED, (
                f"{rel_path}: {label!r} capped at {cap_seconds}s but the worst of 200 healthy runs is "
                f"{worst_seconds}s; keep {_MIN_HEADROOM_OVER_MEASURED}x headroom so a slow runner day "
                "cannot kill a healthy step"
            )

    @pytest.mark.parametrize("rel_path", _BOT_WORKFLOWS)
    def test_playwright_step_is_both_capped_and_allowed_to_fail(self, rel_path: str) -> None:
        # Either half alone leaves the 2026-08-19 hole: continue-on-error cannot see a
        # hang, and a cap without continue-on-error would turn a benign apt blip into a
        # lost question instead of a degraded rendered-fetch rung.
        step = _named_step(_workflow(rel_path), "Install Playwright Chromium")
        assert step.get("continue-on-error") is True, (
            f"{rel_path}: a Chromium install failure must not fail the run — gap-fill v2 degrades to plain fetch"
        )
        assert isinstance(step.get("timeout-minutes"), int), (
            f"{rel_path}: continue-on-error does not cover a HANG; this step needs its own cap"
        )


class TestRunBotCapRespectsTheBotsOwnContract:
    """The workflow must not cut the bot off before its own deadline machinery fires."""

    def test_the_contract_is_still_the_one_hour_cycle(self) -> None:
        # If this ever changes, the caps below have to move with it — that is the point of
        # deriving them from the constants instead of hardcoding 60.
        assert PER_QUESTION_WALL_CLOCK_DEADLINE + WALL_CLOCK_STACKING_MIN_BUDGET == METACULUS_CLOSE_WINDOW_SECONDS

    @pytest.mark.parametrize("rel_path", _BOT_WORKFLOWS)
    def test_run_bot_cap_exceeds_the_per_question_contract(self, rel_path: str) -> None:
        cap_seconds = _named_step(_workflow(rel_path), "Run bot")["timeout-minutes"] * 60
        assert cap_seconds > METACULUS_CLOSE_WINDOW_SECONDS, (
            f"{rel_path}: 'Run bot' capped at {cap_seconds}s, but a question may legitimately use "
            f"PER_QUESTION_WALL_CLOCK_DEADLINE ({PER_QUESTION_WALL_CLOCK_DEADLINE}s) and then publish "
            f"inside WALL_CLOCK_STACKING_MIN_BUDGET ({WALL_CLOCK_STACKING_MIN_BUDGET}s). Questions run "
            "concurrently, so this bound does not scale with the batch size — a tighter cap kills a "
            "slow-but-recovering run in the second it was about to publish"
        )

    @pytest.mark.parametrize("rel_path", _BOT_WORKFLOWS)
    def test_job_cap_sits_above_the_run_bot_cap(self, rel_path: str) -> None:
        workflow = _workflow(rel_path)
        run_bot_cap = _named_step(workflow, "Run bot")["timeout-minutes"]
        for job_name, job in workflow["jobs"].items():
            if not any(step.get("name") == "Run bot" for step in job.get("steps", [])):
                continue
            assert job["timeout-minutes"] > run_bot_cap, (
                f"{rel_path}:{job_name} job cap ({job['timeout-minutes']}m) does not clear the 'Run bot' "
                f"step cap ({run_bot_cap}m), so the job cap fires first and the run ends as `cancelled` "
                "with no artifact upload instead of a legible step failure"
            )

    @pytest.mark.parametrize("rel_path", _BOT_WORKFLOWS)
    def test_job_cap_is_far_shorter_than_a_question_window(self, rel_path: str) -> None:
        for job_name, job in _workflow(rel_path)["jobs"].items():
            assert job["timeout-minutes"] <= _MAX_TOLERABLE_JOB_CAP_MINUTES, (
                f"{rel_path}:{job_name} job cap is {job['timeout-minutes']}m; a hang holds the "
                "concurrency group for that long, and a tournament question is only open for 180m"
            )

    def test_bot_job_caps_do_not_drift_apart(self) -> None:
        # The bot workflows are near-identical by design, and drift is how the unsafe cap
        # hid: test_bot_basic sat at 60 while the other four sat at 300, so the one file
        # whose cap was BELOW the bot's own contract looked like the conservative one.
        caps = {
            rel_path: sorted(
                {
                    job["timeout-minutes"]
                    for job_name, job in _workflow(rel_path)["jobs"].items()
                    if job_name != _CHAIN_JOB
                }
            )
            for rel_path in _BOT_WORKFLOWS
        }
        distinct = {tuple(value) for value in caps.values()}
        assert len(distinct) == 1, f"bot workflow job caps disagree: {caps}"


class TestNonBotWorkflowCapsStayInBand:
    """ci.yaml and claude.yml were swept as the same defect class, so pin their sizing.

    fetch_diagnostic.yaml (the operator-run egress probe) joins the same band: it is
    workflow_dispatch-only and holds no key, but it does hold the concurrency group while
    it makes ~30 sequential network requests, so an uncapped hang there costs the same.

    ``TestEveryJobIsCapped`` only asks whether a cap EXISTS, which a revert to GitHub's
    360-minute default satisfies with one keystroke. These are the workflows nobody
    watches — a required check spinning for six hours, on a workflow that holds a paid
    key while it does it.
    """

    @pytest.mark.parametrize("rel_path", _NON_BOT_WORKFLOWS)
    def test_job_caps_sit_between_the_floor_and_githubs_default(self, rel_path: str) -> None:
        for job_name, job in _workflow(rel_path)["jobs"].items():
            cap = job["timeout-minutes"]
            assert _MIN_JOB_CAP_MINUTES <= cap <= _MAX_NON_BOT_JOB_CAP_MINUTES, (
                f"{rel_path}:{job_name} job cap is {cap}m, outside the "
                f"{_MIN_JOB_CAP_MINUTES}-{_MAX_NON_BOT_JOB_CAP_MINUTES}m band. The worst of 131 "
                "successful CI jobs is 245s, so anything near GitHub's 360-minute default is the "
                "hole this closed, and anything under the floor kills healthy jobs on a slow runner"
            )

    def test_the_non_bot_set_is_what_we_think_it_is(self) -> None:
        # Complement of the pinned full set: a new non-bot workflow lands in the band
        # check above rather than escaping both parametrizations.
        assert _NON_BOT_WORKFLOWS == [
            ".github/workflows/ci.yaml",
            ".github/workflows/claude.yml",
            ".github/workflows/fetch_diagnostic.yaml",
            ".github/workflows/forecast_notification_test.yaml",
        ]


class TestScheduledBotCadence:
    """Every scheduled bot workflow runs hourly, off the hour, and not on top of the others.

    Latency is what the cadence buys. A question the bot never sees before it closes is a
    forfeit — the 2026-09-01 residual round found six in the triple era — and an hourly run
    that finds no new question spends nothing, because cli pins
    ``skip_previously_forecasted_questions`` on for every tournament-shaped mode. The
    Metaculus Cup workflow sat on ``3 0 */2 * *`` (00:03 every second day) until 2026-09-03,
    which could leave a cup question unforecast for most of its window.

    Distinct minutes are the second half. The four workflows sit in SEPARATE concurrency
    groups (``group: ${{ github.workflow }}``), so a shared minute does not queue — it
    starts two or three full bot runs at once, on the same runner pool and against the same
    shared AskNews / Gemini / OpenRouter quotas.

    The Mantic workflow's entries all sit early in the hour, and the pin below derives why.
    """

    mantic_rel_path = ".github/workflows/run_bot_on_mantic.yaml"
    _MANTIC_WINDOW_SECONDS = 3600
    _MANTIC_MIN_ENTRIES = 3

    @staticmethod
    def _schedule(rel_path: str) -> list[str]:
        # PyYAML reads YAML 1.1, where the bare key `on` is the BOOLEAN True, so the
        # triggers block is not under the string "on". Accept either spelling rather than
        # hardcoding the quirk, in case a workflow ever quotes the key.
        workflow: Any = _workflow(rel_path)  # Any: the key below is a bool, not a str
        triggers = workflow.get("on") or workflow.get(True) or {}
        return [entry["cron"] for entry in triggers.get("schedule", [])]

    @property
    def scheduled(self) -> dict[str, list[str]]:
        return {rel: crons for rel in _BOT_WORKFLOWS if (crons := self._schedule(rel))}

    def test_the_scheduled_bot_set_is_what_we_think_it_is(self) -> None:
        # Derived from the files, then pinned: the two test workflows are dispatch-only
        # (spending is the operator's choice), and a new cron on one of them would show up
        # here rather than silently starting to publish on a schedule. In the anthropic_direct
        # fork every other bot workflow has its schedule commented out (docs/anthropic_profile.md).
        assert sorted(self.scheduled) == [_ANTHROPIC_DIRECT_WORKFLOW]

    def test_every_scheduled_bot_workflow_is_hourly_and_off_the_hour(self) -> None:
        for rel_path, crons in self.scheduled.items():
            assert len(crons) >= 2, (
                f"{rel_path}: {len(crons)} cron entry(ies). GitHub silently drops schedules under "
                "runner load, so the cadence is split across several entries rather than one */N"
            )
            for cron in crons:
                minute, hour, day, month, weekday = cron.split()
                assert (hour, day, month, weekday) == ("*", "*", "*", "*"), (
                    f"{rel_path}: cron {cron!r} is not hourly. A question is open for about 180 "
                    "minutes and a run that finds nothing new costs nothing, so anything coarser "
                    "than hourly trades forfeits for no saving"
                )
                assert minute.isdigit(), f"{rel_path}: cron {cron!r} has a non-literal minute field"
                assert int(minute) != 0, (
                    f"{rel_path}: cron {cron!r} fires on the hour, into GitHub's :00 scheduling "
                    "burst; every other bot workflow deliberately sits off the hour"
                )

    def test_no_two_scheduled_bot_workflows_share_a_minute(self) -> None:
        minutes: dict[str, str] = {}
        for rel_path, crons in sorted(self.scheduled.items()):
            for cron in crons:
                minute = cron.split()[0]
                assert minute not in minutes, (
                    f"{rel_path} and {minutes[minute]} both fire at :{minute}. They are in separate "
                    "concurrency groups, so that is two simultaneous bot runs on one runner pool "
                    "and one set of shared research quotas, not a queue"
                )
                minutes[minute] = rel_path

    def test_every_mantic_entry_fires_early_enough_for_the_full_research_path(self) -> None:
        """Mantic questions open on the hour with 60-minute windows, so only early entries earn their keep.

        The per-question budget is the close time minus now minus PUBLISH_RESERVE_SECONDS, and a
        budget under TIME_BUDGET_FAST_PATH_THRESHOLD gets only the degraded research path, so an
        entry later than the derived minute buys a worse forecast and the last quarter-hour (under
        TIME_BUDGET_MIN_VIABLE_S) buys nothing. GitHub delivers about 22% of this repository's
        scheduled firings (7 to 23 of 72 a day, measured 2026-08-27 to 2026-09-07), which is why
        there are several early entries rather than one; the durable fix is an external dispatcher
        (docs/operations.md "Scheduling reliability"). Two crons at :17/:47 would have forfeited
        roughly half of all one-hour questions and given the :47 pickup only the fast path.
        """
        if self.mantic_rel_path not in self.scheduled:
            pytest.skip(f"{self.mantic_rel_path} has no schedule (disabled in the anthropic_direct fork)")
        minutes = sorted(int(cron.split()[0]) for cron in self.scheduled[self.mantic_rel_path])
        last_full_path_minute = (
            self._MANTIC_WINDOW_SECONDS - PUBLISH_RESERVE_SECONDS - TIME_BUDGET_FAST_PATH_THRESHOLD
        ) // 60
        assert len(minutes) >= self._MANTIC_MIN_ENTRIES, (
            f"{self.mantic_rel_path} has {len(minutes)} cron entry(ies); under GitHub's measured ~22% delivery a "
            f"60-minute Mantic window needs at least {self._MANTIC_MIN_ENTRIES} early chances"
        )
        assert max(minutes) <= last_full_path_minute, (
            f"{self.mantic_rel_path} fires at {minutes}, but a pickup after :{last_full_path_minute} of a "
            "60-minute Mantic window falls under the fast-path threshold and gets only the degraded research "
            "path; later entries buy little and the last quarter-hour buys nothing"
        )


class TestFetchDiagnosticCannotSpend:
    """The one non-bot workflow anybody may dispatch is exempt from the cost gate for a reason.

    ``fetch_diagnostic.yaml`` is on the FREE side of AGENTS.md's cost gate only because it is
    structurally incapable of spending: it holds no secret, so it cannot call an LLM, reach a
    paid research provider or publish to Metaculus, and it is ``workflow_dispatch``-only, so it
    fires only when somebody chooses to fire it. Both facts were stated in a YAML comment and
    asserted nowhere, so a later edit adding ``env: OPENROUTER_API_KEY: ${{ secrets... }}`` or a
    ``schedule:`` cron would pass every other test in this module while turning a free,
    anyone-can-dispatch job into one that spends the operator's credits on a timer.
    """

    rel_path = ".github/workflows/fetch_diagnostic.yaml"

    def test_no_secret_reaches_the_job(self) -> None:
        # Raw text, not the parsed tree: a secret can arrive as job env, step env, a `with:`
        # input, an inline expression in a `run:` line or a reusable-workflow `secrets:` block,
        # and only the source text catches all of them.
        raw = (_REPO_ROOT / self.rel_path).read_text()
        assert "secrets." not in raw, (
            f"{self.rel_path} now references a secret. Its inability to spend is exactly what "
            "puts it on the free side of the cost gate (AGENTS.md) and lets anyone dispatch it; "
            "a workflow that holds a key belongs in the paid list with the operator's sign-off"
        )

    def test_it_fires_only_on_an_explicit_dispatch(self) -> None:
        # `on` is YAML 1.1 truthy, so safe_load keys the trigger block under the bool True, not
        # under the string "on" — hence the parse here rather than the module's `_workflow` helper,
        # whose dict[str, Any] signature cannot be indexed by a bool.
        parsed: Any = yaml.safe_load((_REPO_ROOT / self.rel_path).read_text())
        triggers: Any = parsed.get("on", parsed.get(True))
        assert triggers, f"{self.rel_path} declares no trigger block at all"
        assert sorted(triggers) == ["workflow_dispatch"], (
            f"{self.rel_path} triggers on {sorted(triggers)}. A `schedule:` or `push:` here would "
            "run federal-host probes from the runner IP on somebody else's cadence; every fire of "
            "this workflow is meant to be a deliberate choice"
        )


class TestPaidUrlContextRungIsArmedInEveryBotWorkflow:
    """The resolution-source ladder's one paid rung ships ON, and only where its key is wired.

    ``RESOLUTION_SOURCE_URL_CONTEXT_ENABLED`` defaults off in code, so a bot workflow that forgets
    the line runs the whole ladder free and silently forfeits the pages only Gemini's egress can
    read, while the flag WITHOUT ``GOOGLE_API_KEY`` in the same step is the ``no_api_key``
    misconfiguration, byte-identical in the archive to a flag-off run. Both halves are pinned per
    workflow, so a new bot workflow has to make the same choice deliberately rather than inherit
    the code default. The operator turned the flag on in every bot workflow on 2026-09-04; turning
    it off anywhere is a cost-gate decision (AGENTS.md), not a tidy-up.
    """

    @staticmethod
    def _bot_step_env(workflow: dict[str, Any]) -> dict[str, Any]:
        # The one step that invokes main.py, not a flattened merge across steps: a flag set on
        # the checkout or uv-setup step would satisfy a merged assertion while the bot never saw it.
        # A workflow may run main.py in more than one step (the anthropic one adds a Market Pulse
        # pass), but every such step must carry the same env, or one mode would run a different bot.
        bot_steps = [step for step in _steps(workflow) if "main.py" in str(step.get("run", ""))]
        assert bot_steps, "expected a step invoking main.py"
        envs = [step.get("env") or {} for step in bot_steps]
        assert all(env == envs[0] for env in envs), "the steps invoking main.py carry different env blocks"
        return envs[0]

    @pytest.mark.parametrize("rel_path", _OPENROUTER_BOT_WORKFLOWS)
    def test_the_flag_is_on_in_the_bot_step(self, rel_path: str) -> None:
        env = self._bot_step_env(_workflow(rel_path))
        assert env.get("RESOLUTION_SOURCE_URL_CONTEXT_ENABLED") == "true", (
            f"{rel_path} does not set RESOLUTION_SOURCE_URL_CONTEXT_ENABLED: 'true' on its bot step, so "
            "its resolution-source ladder runs without the paid url_context rung the other bot "
            "workflows have on"
        )

    @pytest.mark.parametrize("rel_path", _OPENROUTER_BOT_WORKFLOWS)
    def test_the_key_the_rung_bills_to_is_wired_in_the_same_step(self, rel_path: str) -> None:
        env = self._bot_step_env(_workflow(rel_path))
        assert "secrets." in str(env.get("GOOGLE_API_KEY", "")), (
            f"{rel_path} arms the paid url_context rung but wires no GOOGLE_API_KEY secret on the bot "
            "step, so every admitted read would be a no_api_key skip and the run would read in the "
            "archive exactly like one with the flag off"
        )


class TestAnthropicDirectWorkflow:
    """The anthropic_direct workflow runs the tournament on Anthropic, AskNews, FRED and Metaculus keys only.

    Raw text for the secret checks, for the same reason as ``TestFetchDiagnosticCannotSpend``: a
    secret can arrive as job env, step env or an inline expression. Guide: docs/anthropic_profile.md.
    """

    _ALLOWED_SECRETS = frozenset(
        {
            "METACULUS_TOKEN",
            "PERSONAL_ANT_KEY",
            "ASKNEWS_API_KEY",
            "ASKNEWS_CLIENT_ID",
            "ASKNEWS_SECRET",
            "FRED_API_KEY",
        }
    )

    @property
    def raw(self) -> str:
        return (_REPO_ROOT / _ANTHROPIC_DIRECT_WORKFLOW).read_text()

    @property
    def bot_env(self) -> dict[str, Any]:
        return TestPaidUrlContextRungIsArmedInEveryBotWorkflow._bot_step_env(_workflow(_ANTHROPIC_DIRECT_WORKFLOW))

    def test_it_wires_only_the_profile_secrets(self) -> None:
        wired = set(re.findall(r"secrets\.([A-Za-z0-9_]+)", self.raw))
        assert wired == self._ALLOWED_SECRETS, f"unexpected secrets {sorted(wired - self._ALLOWED_SECRETS)}"

    def test_it_selects_the_profile_and_tournament_mode(self) -> None:
        env = self.bot_env
        assert env["ROSTER_PROFILE"] == "anthropic_direct"
        assert env["DONATED_OPENROUTER_KEY_ENABLED"] == "false"
        runs = [
            str(s.get("run", ""))
            for s in _steps(_workflow(_ANTHROPIC_DIRECT_WORKFLOW))
            if "main.py" in str(s.get("run", ""))
        ]
        # The tournament step runs main.py's default mode; the only other is the opt-in Market Pulse pass.
        assert "--mode" not in runs[0]
        assert all("--mode market_pulse" in run for run in runs[1:])

    def test_the_market_pulse_pass_is_off_unless_the_variable_says_true(self) -> None:
        step = next(s for s in _steps(_workflow(_ANTHROPIC_DIRECT_WORKFLOW)) if s.get("id") == "run_bot_market_pulse")
        assert step["if"] == "${{ !cancelled() && vars.MARKET_PULSE_ENABLED == 'true' }}"
        assert "FORECAST_RUN_STATUS_PATH=run_logs/market_pulse_status.json" in step["run"]

    def test_vendor_research_is_off_and_keyless_research_on(self) -> None:
        env = self.bot_env
        for flag in (
            "NATIVE_SEARCH_ENABLED",
            "GEMINI_SEARCH_ENABLED",
            "GAP_FILL_ENABLED",
            "GAP_FILL_V2_ENABLED",
            "RESOLUTION_SOURCE_URL_CONTEXT_ENABLED",
            "NUMERIC_STACKING_ENABLED",
            "BINARY_STACKING_ENABLED",
            "MC_STACKING_ENABLED",
        ):
            assert env[flag] == "false", flag
        for flag in ("FINANCIAL_DATA_ENABLED", "PREDICTION_MARKETS_ENABLED", "RESOLUTION_SOURCE_ENABLED"):
            assert env[flag] == "true", flag

    def test_it_caps_questions_per_run(self) -> None:
        # Exactly 6: Metaculus says 5 or fewer questions are usually open at once, and the cap is
        # also the largest burst one run can spend. A different value is a cost-gate decision.
        assert self.bot_env["MAX_QUESTIONS_PER_RUN"] == "6"

    def test_web_search_is_on_and_openai_native_search_stays_off(self) -> None:
        env = self.bot_env
        assert env["ANTHROPIC_SEARCH_ENABLED"] == "true"
        assert env["NATIVE_SEARCH_ENABLED"] == "false"

    def test_one_forecaster_reads_the_raw_news(self) -> None:
        # Input diversity for a single-vendor roster; 'false' restores one shared bundle.
        assert self.bot_env["RAW_NEWS_FORECASTER_ENABLED"] == "true"

    def test_it_fires_often_enough_for_a_three_hour_question_window(self) -> None:
        """Four offsets an hour. GitHub delivered about a fifth of this repository's scheduled
        firings upstream, with gaps of up to 3.5 hours (docs/operations.md "Scheduling
        reliability"), against a question window of exactly 3 hours."""
        minutes = sorted(int(cron.split()[0]) for cron in TestScheduledBotCadence._schedule(_ANTHROPIC_DIRECT_WORKFLOW))
        assert len(minutes) >= 4, minutes
        gaps = [later - earlier for earlier, later in zip(minutes, [*minutes[1:], minutes[0] + 60], strict=True)]
        assert max(gaps) <= 15, f"cron minutes {minutes} leave a {max(gaps)}-minute hole"


class TestBotStateSurvivesBetweenRuns:
    """The spend ledger and the attempt memory live in ``bot_state/`` and travel through the Actions cache.

    A hosted runner keeps nothing between runs, so pacing and the attempt cap are only as good as
    this plumbing. Two properties matter: the files reach the bot and get back out, and none of
    the plumbing can stop a forecast (every state step may fail, and without the files the bot
    reads zero spend and zero attempts).
    """

    _STATE_STEPS = (
        "Restore the bot state",
        "Fetch the last uploaded bot state when the cache has none",
        "Save the bot state",
        "Upload the bot state",
    )

    @property
    def workflow(self) -> dict[str, Any]:
        return _workflow(_ANTHROPIC_DIRECT_WORKFLOW)

    def _step(self, name: str) -> dict[str, Any]:
        return _named_step(self.workflow, name)

    def test_the_bot_is_told_where_both_files_live(self) -> None:
        env = TestPaidUrlContextRungIsArmedInEveryBotWorkflow._bot_step_env(self.workflow)
        assert env["SPEND_LEDGER_PATH"] == "bot_state/ledger.json"
        assert env["QUESTION_ATTEMPTS_PATH"] == "bot_state/attempts.json"

    def test_pacing_is_on_with_a_budget_under_the_credits(self) -> None:
        env = TestPaidUrlContextRungIsArmedInEveryBotWorkflow._bot_step_env(self.workflow)
        assert env["MONTHLY_BUDGET_USD"] == "${{ vars.MONTHLY_BUDGET_USD || '95' }}"
        assert env["BUDGET_CYCLE_START_DAY"] == "${{ vars.BUDGET_CYCLE_START_DAY || '5' }}"

    def test_no_state_step_can_fail_the_run(self) -> None:
        for name in self._STATE_STEPS:
            step = self._step(name)
            assert step.get("continue-on-error") is True, f"{name!r} must not be able to stop a forecast"

    def test_restore_and_save_agree_on_the_path_and_the_key_family(self) -> None:
        # actions/cache versions an entry by its path input, so a mismatch restores nothing, silently.
        restore = self._step("Restore the bot state")["with"]
        save = self._step("Save the bot state")["with"]
        assert restore["path"] == save["path"] == "bot_state"
        assert restore["key"] == save["key"] == "bot-state-${{ github.run_id }}-${{ github.run_attempt }}"
        assert restore["restore-keys"].strip() == "bot-state-", "the newest entry is found by prefix"

    def test_the_state_brackets_the_bot_run(self) -> None:
        names = [_step_label(step) for step in self.workflow["jobs"]["forecast_job"]["steps"]]
        order = [names.index(name) for name in (*self._STATE_STEPS[:2], "Run bot", *self._STATE_STEPS[2:])]
        assert order == sorted(order)

    def test_a_copy_is_saved_only_when_the_run_changed_a_file_and_even_if_it_failed(self) -> None:
        changed = "hashFiles('bot_state/ledger.json', 'bot_state/attempts.json') != steps.state_before.outputs.hash"
        for name in ("Save the bot state", "Upload the bot state"):
            condition = self._step(name)["if"]
            assert "always()" in condition, f"{name!r}: a red run spent money too"
            assert changed in condition, f"{name!r}: an idle poll must not add a cache entry"
        assert (
            "hashFiles('bot_state/ledger.json', 'bot_state/attempts.json')"
            in self._step("Note the bot state before the run")["run"]
        )

    def test_the_fallback_copy_is_the_artifact_the_run_uploads(self) -> None:
        upload = self._step("Upload the bot state")["with"]
        fetch = self._step("Fetch the last uploaded bot state when the cache has none")
        assert upload["name"] == "bot-state"
        assert "artifacts?name=bot-state&" in fetch["run"]
        assert "cache-matched-key == ''" in fetch["if"]
        # Fetched beside the primary files under the sibling names the bot merges (state_files).
        assert '"bot_state/${name}.artifact.json"' in fetch["run"]
        assert upload["retention-days"] >= 31, "the fallback must outlive a billing cycle"

    def test_the_bot_job_holds_a_read_only_token(self) -> None:
        # The job with the API keys: read the code, read this repository's artifacts, nothing else.
        assert self.workflow["permissions"] == {"contents": "read"}
        assert self.workflow["jobs"]["forecast_job"]["permissions"] == {"contents": "read", "actions": "read"}

    def test_the_other_bot_workflows_keep_no_state(self) -> None:
        for rel_path in _OPENROUTER_BOT_WORKFLOWS:
            assert "bot_state" not in (_REPO_ROOT / rel_path).read_text(), rel_path


class TestAnthropicDirectTriggers:
    """cron-job.org is the anthropic_direct workflow's primary trigger and the GitHub cron its backstop.

    GitHub delivered about a fifth of the scheduled firings upstream, with gaps longer than the
    3-hour question window; workflow_dispatch events are not dropped that way. The external job
    (scripts/cronjob_dispatch_setup.py, profile anthropic_direct) fires a few minutes ahead of each
    backstop cron entry, so when GitHub does deliver the cron, the dispatched run already holds the
    concurrency group and the cron run queues behind it instead of running alongside it.
    """

    @property
    def workflow(self) -> dict[str, Any]:
        return _workflow(_ANTHROPIC_DIRECT_WORKFLOW)

    @property
    def dispatch_minutes(self) -> list[int]:
        jobs = cronjob_dispatch_setup.JOB_SETS[cronjob_dispatch_setup.PROFILE_ANTHROPIC_DIRECT]
        assert [job.workflow_file for job in jobs] == [Path(_ANTHROPIC_DIRECT_WORKFLOW).name]
        return sorted(minute for job in jobs for minute in job.minutes)

    @property
    def cron_minutes(self) -> list[int]:
        return sorted(int(cron.split()[0]) for cron in TestScheduledBotCadence._schedule(_ANTHROPIC_DIRECT_WORKFLOW))

    def test_the_external_job_dispatches_this_workflow_four_times_an_hour(self) -> None:
        assert self.dispatch_minutes == [2, 17, 32, 47]

    def test_the_cron_backstop_never_fires_on_a_dispatch_minute(self) -> None:
        assert not set(self.cron_minutes) & set(self.dispatch_minutes), (
            "a cron entry on a dispatch minute starts two runs at the same instant; the backstop belongs "
            "a few minutes after each dispatch"
        )

    def test_every_cron_entry_trails_a_dispatch_by_a_few_minutes(self) -> None:
        # The dispatched run is then already running when the cron run arrives: the cron run queues
        # behind it, finds nothing new and spends nothing.
        assert len(self.cron_minutes) == len(self.dispatch_minutes)
        for dispatch, cron in zip(self.dispatch_minutes, self.cron_minutes, strict=True):
            assert 0 < cron - dispatch < 15, (dispatch, cron)

    def test_coinciding_triggers_queue_and_never_cancel_a_running_run(self) -> None:
        # One concurrency group for every trigger, so a dispatch and a cron firing never run at once;
        # with cancel-in-progress a late trigger would kill a run that is about to publish.
        concurrency = self.workflow["concurrency"]
        assert concurrency == {"group": "${{ github.workflow }}", "cancel-in-progress": False}
        for job_name, job in self.workflow["jobs"].items():
            assert "concurrency" not in job, f"{job_name} must not leave the workflow-level group"

    def test_the_header_names_cron_job_org_as_the_primary_trigger(self) -> None:
        header = (_REPO_ROOT / _ANTHROPIC_DIRECT_WORKFLOW).read_text(encoding="utf-8").split("\non:", 1)[0]
        assert "PRIMARY: an external cron-job.org job" in header
        assert "BACKSTOP: the cron below" in header
        assert "FORECAST_CHAIN_ENABLED is 'true'" in header


class TestSelfDispatchChain:
    """The anthropic_direct workflow's OPT-IN fallback: each run starts the next one.

    Off unless the repository variable ``FORECAST_CHAIN_ENABLED`` is ``true``: the waiting job keeps a
    runner asleep almost around the clock (about 43,000 runner-minutes a month), which risks being
    treated as Actions abuse, and cron-job.org covers the same gap without it. When opted in, the
    ``keep_coverage`` job waits for the next slot and dispatches the same workflow with the run's own
    ``GITHUB_TOKEN``. These pins are the properties that keep that off by default, from running away,
    from spending, and from silently not running at all. The decision logic is pinned in
    tests/test_forecast_chain.py.
    """

    @property
    def workflow(self) -> dict[str, Any]:
        return _workflow(_ANTHROPIC_DIRECT_WORKFLOW)

    @property
    def job(self) -> dict[str, Any]:
        return self.workflow["jobs"][_CHAIN_JOB]

    @property
    def chain_step(self) -> dict[str, Any]:
        return _named_step(self.workflow, "Wait for the next slot, then start the next run")

    def test_only_the_anthropic_direct_workflow_chains(self) -> None:
        # Every chained run is a bot run, so adding the job to another workflow is a cost-gate
        # decision (AGENTS.md), not a copy-paste.
        chained = [rel for rel in _ALL_WORKFLOWS if _CHAIN_JOB in _workflow(rel)["jobs"]]
        assert chained == [_ANTHROPIC_DIRECT_WORKFLOW]

    def test_the_workflow_can_be_dispatched_and_keeps_its_cron_backstop(self) -> None:
        parsed: Any = self.workflow
        triggers = parsed.get("on") or parsed.get(True)
        assert "workflow_dispatch" in triggers, "cron-job.org and the chain start runs through workflow_dispatch"
        assert triggers.get("schedule"), "the cron is the backstop for a dropped dispatch or a broken chain"

    def test_runs_are_serialized_and_a_running_one_is_never_cancelled(self) -> None:
        # One running plus one pending run is the bound on the chain, whatever fires it. With
        # cancel-in-progress a dispatch would kill the bot run that is about to publish.
        concurrency = self.workflow["concurrency"]
        assert concurrency["group"] == "${{ github.workflow }}"
        assert concurrency["cancel-in-progress"] is False
        for job_name, job in self.workflow["jobs"].items():
            assert "concurrency" not in job, f"{job_name} must not leave the workflow-level group"

    def test_the_chain_is_off_unless_the_operator_opts_in(self) -> None:
        # An unset variable reads as '' in an expression, so only an explicit 'true' starts the job.
        condition = self.job["if"]
        assert condition == "${{ always() && vars.FORECAST_CHAIN_ENABLED == 'true' }}"
        assert "!= 'false'" not in condition, "the old opt-out form ran the chain by default"

    def test_the_chain_survives_a_failed_bot_run_once_opted_in(self) -> None:
        assert self.job["needs"] == "forecast_job"
        assert "always()" in self.job["if"], "a failed or timed-out bot run must still start the next one"

    def test_the_job_token_can_dispatch_and_nothing_more(self) -> None:
        # An explicit block, so the chain does not depend on the fork's default token setting
        # (read-only on new repositories) and holds no write scope beyond Actions.
        assert self.job["permissions"] == {"actions": "write", "contents": "read"}

    def test_only_the_chain_job_may_dispatch(self) -> None:
        workflow = self.workflow
        assert workflow["permissions"] == {"contents": "read"}
        for job_name, job in workflow["jobs"].items():
            if job_name == _CHAIN_JOB:
                continue
            assert job.get("permissions", {}).get("actions") != "write", f"{job_name} must not hold actions: write"

    def test_the_job_cannot_spend_or_publish(self) -> None:
        rendered = str(self.job)
        assert "secrets." not in rendered
        assert "main.py" not in rendered
        assert self.chain_step["env"]["GH_TOKEN"] == "${{ github.token }}"
        assert self.chain_step["run"] == "python3 scripts/forecast_chain.py"

    def test_it_dispatches_its_own_workflow_file(self) -> None:
        assert self.chain_step["env"]["FORECAST_CHAIN_WORKFLOW_FILE"] == Path(_ANTHROPIC_DIRECT_WORKFLOW).name

    def test_the_wait_is_measured_from_the_bot_jobs_start(self) -> None:
        forecast = self.workflow["jobs"]["forecast_job"]
        assert forecast["steps"][0]["id"] == "run_start", "the start must be recorded before anything can fail"
        assert forecast["outputs"]["started_epoch"] == "${{ steps.run_start.outputs.epoch }}"
        assert (
            self.chain_step["env"]["FORECAST_CHAIN_RUN_STARTED_EPOCH"]
            == "${{ needs.forecast_job.outputs.started_epoch }}"
        )

    def test_the_caps_clear_the_longest_wait_the_script_allows(self) -> None:
        longest_wait_s = forecast_chain.MAX_INTERVAL_MINUTES * 60 + sum(forecast_chain.DISPATCH_BACKOFFS_SECONDS)
        step_cap_s = self.chain_step["timeout-minutes"] * 60
        assert step_cap_s > longest_wait_s + 5 * 60, "the step cap would kill a link before it dispatched"
        assert self.job["timeout-minutes"] > self.chain_step["timeout-minutes"]

    def test_the_default_interval_starts_no_more_runs_than_the_cron_asks_for(self) -> None:
        crons = TestScheduledBotCadence._schedule(_ANTHROPIC_DIRECT_WORKFLOW)
        assert "|| '15'" in self.chain_step["env"]["FORECAST_CHAIN_INTERVAL_MINUTES"]
        assert forecast_chain.DEFAULT_INTERVAL_MINUTES == 15
        assert len(crons) >= 60 // forecast_chain.DEFAULT_INTERVAL_MINUTES


class TestManticWorkflowSpendsOnlyPersonalKeys:
    """The Mantic workflow must never hold the Metaculus-donated OpenRouter key, and the
    Metaculus workflows must never lose it.

    Metaculus donates ``OAI_ANTH_OPENROUTER_KEY`` for its own tournaments, so a run that
    forecasts for Mantic (a different platform) spends only the operator's personal keys.
    The code side fails shut (``cli._assert_personal_keys_only`` refuses to start while
    ``DONATED_OPENROUTER_KEY_ENABLED`` reads true), and this pin is the workflow side of the
    same rule: the secret is simply not wired, so no code-path change can reach it. Raw
    text, not the parsed tree, for the same reason as ``TestFetchDiagnosticCannotSpend``: a
    secret can arrive as job env, step env or an inline expression, and only the source
    catches all of them. The inverse pin exists because the Mantic file was copied from the
    tournament one; copying it back over a Metaculus workflow would silently move every
    Metaculus run onto the personal key.
    """

    mantic_rel_path = ".github/workflows/run_bot_on_mantic.yaml"
    _DONATED_KEY_SECRET = "OAI_ANTH_OPENROUTER_KEY"

    @property
    def mantic_raw(self) -> str:
        return (_REPO_ROOT / self.mantic_rel_path).read_text()

    def test_the_donated_key_and_the_metaculus_token_are_absent(self) -> None:
        for forbidden in (self._DONATED_KEY_SECRET, "METACULUS_TOKEN"):
            assert forbidden not in self.mantic_raw, (
                f"{self.mantic_rel_path} references {forbidden}. A Mantic run must spend only the "
                "operator's personal keys and must not depend on Metaculus credentials at all"
            )

    def test_the_mantic_token_is_wired_from_a_secret(self) -> None:
        assert "secrets.MANTIC_TOKEN" in self.mantic_raw, (
            f"{self.mantic_rel_path} does not wire MANTIC_TOKEN from a repository secret, so the "
            "client cannot authenticate and every publish would 401"
        )

    def test_both_donated_routing_flags_are_forced_off(self) -> None:
        for flag in ("DONATED_OPENROUTER_KEY_ENABLED", "GEMINI_USE_DONATED_OPENROUTER_KEY"):
            assert f"{flag}: 'false'" in self.mantic_raw, (
                f"{self.mantic_rel_path} does not set {flag}: 'false'. Both default to true in code, "
                "and the master switch is what lets cli._assert_personal_keys_only start the run"
            )

    def test_the_run_step_selects_mantic_mode(self) -> None:
        assert "--mode mantic" in self.mantic_raw, (
            f"{self.mantic_rel_path} does not pass --mode mantic, so it would forecast the Metaculus "
            "tournament with no METACULUS_TOKEN and publish nothing"
        )

    @pytest.mark.parametrize(
        "rel_path", [p for p in _OPENROUTER_BOT_WORKFLOWS if not p.endswith("run_bot_on_mantic.yaml")]
    )
    def test_every_metaculus_bot_workflow_still_wires_the_donated_key(self, rel_path: str) -> None:
        raw = (_REPO_ROOT / rel_path).read_text()
        assert f"{self._DONATED_KEY_SECRET}: ${{{{ secrets.{self._DONATED_KEY_SECRET} }}}}" in raw, (
            f"{rel_path} no longer wires {self._DONATED_KEY_SECRET} from its secret. Every Metaculus "
            "workflow routes OpenAI, Anthropic and Google calls through the donated key first; "
            "dropping it moves the whole run onto the personal key. If this file was overwritten "
            "with a copy of the Mantic workflow, that is the mistake this pin exists to catch"
        )
