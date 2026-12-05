"""Monthly spend pacing for the anthropic_direct profile (docs/anthropic_profile.md "Spend pacing").

The profile runs on fixed credits with nobody watching the spend, so the bot reads the billing
cycle's running total from a ledger file and forecasts with a cheaper roster when the spend is
ahead of the pro-rated budget. These tests pin the three things that have to be right for that
to be safe unattended: the decision is a pure function of the budget, the spend and the date;
the ledger survives lost and stale copies; and nothing here can fail or change a run outside the
profile. No network, no LLM: the roster members are stand-ins carrying only a model id.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock, patch

import pytest
from forecasting_tools import GeneralLlm

from metaculus_bot import constants as c
from metaculus_bot import spend_pacing
from metaculus_bot.cli import main as cli_main
from metaculus_bot.credit_telemetry import reset_donated_key_state_cache
from metaculus_bot.fallback_openrouter import (
    reset_credit_key_fallback_count,
    reset_donated_404_fallback_count,
    reset_generic_key_fallback_count,
)
from metaculus_bot.llm_configs import ANTHROPIC_DIRECT_FORECASTER_EFFORTS, ANTHROPIC_DIRECT_PACING_DROP_ORDER
from metaculus_bot.mantic import reset_post_drop_count
from scripts.telemetry.markers import MARKER_SPECS
from tests.cli_test_helpers import _cli_main_test_mode, _forecaster_class, asyncio_run_stub

_OPUS, _FABLE, _SONNET = ANTHROPIC_DIRECT_FORECASTER_EFFORTS
_BUDGET = 95.0
# Mid-cycle in a 30-day month: half the budget is the pro-rated allowance.
_MID_NOVEMBER = datetime(2026, 11, 16, tzinfo=UTC)

# Estimated dollars per question at each level (docs/anthropic_profile.md "Estimated cost").
_COST_PER_QUESTION = {"full": 0.94, "no_fable": 0.60, "sonnet_only": 0.32, "sonnet_only_no_search": 0.23}


def _roster(*models: str) -> list[GeneralLlm]:
    """Stand-ins for the profile's roster (or ``models``): pacing reads nothing but ``.model``."""
    return cast(
        list[GeneralLlm], [SimpleNamespace(model=model) for model in models or ANTHROPIC_DIRECT_FORECASTER_EFFORTS]
    )


@pytest.fixture
def profile(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """The profile with a budget and a ledger path; returns the ledger path."""
    ledger = tmp_path / "spend_ledger" / "ledger.json"
    monkeypatch.setenv(c.ROSTER_PROFILE_ENV, c.ROSTER_PROFILE_ANTHROPIC_DIRECT)
    monkeypatch.setenv(c.MONTHLY_BUDGET_USD_ENV, str(_BUDGET))
    monkeypatch.setenv(c.SPEND_LEDGER_PATH_ENV, str(ledger))
    monkeypatch.setenv(c.ANTHROPIC_SEARCH_ENABLED_ENV, "true")
    monkeypatch.delenv(c.BUDGET_CYCLE_START_DAY_ENV, raising=False)
    return ledger


def _write(path: Path, cycles: dict[str, dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"version": 1, "cycles": cycles}), encoding="utf-8")


def _decide(spent: float, now: datetime = _MID_NOVEMBER, budget: float = _BUDGET) -> spend_pacing.PacingDecision:
    return spend_pacing.decide(budget_usd=budget, spent_usd=spent, now=now, start_day=1, ledger_state="ok")


class TestBillingCycle:
    @pytest.mark.parametrize(
        ("now", "start_day", "expected_start", "expected_end"),
        [
            (datetime(2026, 11, 16, 12, tzinfo=UTC), 1, "2026-11-01", "2026-12-01"),
            (datetime(2026, 11, 1, 0, 0, tzinfo=UTC), 1, "2026-11-01", "2026-12-01"),
            (datetime(2026, 11, 30, 23, 59, tzinfo=UTC), 1, "2026-11-01", "2026-12-01"),
            (datetime(2026, 11, 16, tzinfo=UTC), 20, "2026-10-20", "2026-11-20"),
            (datetime(2026, 11, 20, tzinfo=UTC), 20, "2026-11-20", "2026-12-20"),
            (datetime(2027, 1, 5, tzinfo=UTC), 20, "2026-12-20", "2027-01-20"),
            (datetime(2026, 12, 31, tzinfo=UTC), 1, "2026-12-01", "2027-01-01"),
        ],
    )
    def test_bounds(self, now: datetime, start_day: int, expected_start: str, expected_end: str) -> None:
        start, end = spend_pacing.cycle_bounds(now, start_day)
        assert (spend_pacing.cycle_key(start), spend_pacing.cycle_key(end)) == (expected_start, expected_end)

    def test_a_local_time_is_read_in_utc(self) -> None:
        # 23:30 on the 30th in UTC-3 is already the 1st in UTC: the new cycle.
        local = datetime(2026, 11, 30, 23, 30, tzinfo=UTC) + timedelta(hours=3)
        start, _ = spend_pacing.cycle_bounds(local, 1)
        assert spend_pacing.cycle_key(start) == "2026-12-01"

    @pytest.mark.parametrize("raw", ["0", "29", "31", "first", "1.5", "-1"])
    def test_a_malformed_start_day_fails_shut(self, monkeypatch: pytest.MonkeyPatch, raw: str) -> None:
        monkeypatch.setenv(c.BUDGET_CYCLE_START_DAY_ENV, raw)
        with pytest.raises(ValueError, match=c.BUDGET_CYCLE_START_DAY_ENV):
            spend_pacing.cycle_start_day()

    @pytest.mark.parametrize("raw", ["0", "-5", "abc", "nan", "inf"])
    def test_a_malformed_budget_fails_shut(self, monkeypatch: pytest.MonkeyPatch, raw: str) -> None:
        # A typo must not read as "no budget", which would silently switch pacing off.
        monkeypatch.setenv(c.MONTHLY_BUDGET_USD_ENV, raw)
        with pytest.raises(ValueError, match=c.MONTHLY_BUDGET_USD_ENV):
            spend_pacing.monthly_budget_usd()


class TestTheLadder:
    def test_levels_are_richest_first_and_cover_every_headroom(self) -> None:
        minimums = [level.min_headroom for level in spend_pacing.PACING_LEVELS]
        assert minimums == sorted(minimums, reverse=True)
        assert spend_pacing.PACING_LEVELS[0].min_headroom == 1.0, "exactly on pace is the full roster"
        assert minimums[-1] == float("-inf"), "the last level must take an overspent budget too"
        assert [level.index for level in spend_pacing.PACING_LEVELS] == list(range(len(minimums)))

    def test_each_step_gives_up_strictly_more(self) -> None:
        steps = [(level.forecasters_dropped, not level.web_search) for level in spend_pacing.PACING_LEVELS]
        assert steps == sorted(steps)
        assert len(set(steps)) == len(steps)
        assert steps[0] == (0, False), "the first level is the configured roster with search on"

    def test_the_cheapest_member_is_never_dropped(self) -> None:
        # Sonnet is the roster's cheapest forecaster; a ladder that could drop all three would
        # turn pacing into skipping, and a skipped question scores zero.
        assert ANTHROPIC_DIRECT_PACING_DROP_ORDER == (_FABLE, _OPUS)
        assert max(level.forecasters_dropped for level in spend_pacing.PACING_LEVELS) == 2
        assert _SONNET not in ANTHROPIC_DIRECT_PACING_DROP_ORDER

    def test_each_minimum_is_at_least_the_levels_own_relative_cost(self) -> None:
        # A level is chosen when the headroom is at least its minimum, so the minimum must not be
        # below what the level itself costs relative to the full roster, or the level overspends.
        full = _COST_PER_QUESTION["full"]
        for level in spend_pacing.PACING_LEVELS[:-1]:
            assert level.min_headroom >= _COST_PER_QUESTION[level.name] / full, level.name

    @pytest.mark.parametrize(
        ("spent", "expected"),
        [
            (0.0, "full"),
            (47.0, "full"),  # the pro-rated half is 47.50
            (48.0, "no_fable"),
            (64.0, "no_fable"),
            (65.0, "sonnet_only"),
            (75.0, "sonnet_only"),
            (77.0, "sonnet_only_no_search"),
            (95.0, "sonnet_only_no_search"),  # the ledger says the budget is gone
            (140.0, "sonnet_only_no_search"),
        ],
    )
    def test_mid_cycle_levels(self, spent: float, expected: str) -> None:
        assert _decide(spent).level.name == expected

    def test_the_decision_is_a_pure_function_of_its_inputs(self) -> None:
        assert _decide(60.0) == _decide(60.0)


class TestTheEdgesOfACycle:
    def test_an_early_burst_is_not_throttled(self) -> None:
        # Six questions on the first morning cost more than a day's pro-rated share. With no rate
        # to judge yet, the first tenth of the cycle reads as already elapsed.
        first_morning = datetime(2026, 11, 1, 9, tzinfo=UTC)
        assert _decide(6 * 0.92, now=first_morning).level.name == "full"
        assert _decide(_BUDGET * c.SPEND_PACING_GRACE_FRACTION + 0.5, now=first_morning).level.name == "no_fable"

    def test_leftover_budget_at_the_end_is_spent_at_full_strength(self) -> None:
        last_day = datetime(2026, 11, 30, 6, tzinfo=UTC)
        assert _decide(_BUDGET - 10.0, now=last_day).level.name == "full"

    def test_a_few_leftover_dollars_in_the_last_hour_are_not_unlimited_headroom(self) -> None:
        # One hour left and $1 remaining: without the one-day floor on the horizon the headroom
        # would read as 7x and a six-question burst would run past the credits.
        last_hour = datetime(2026, 11, 30, 23, tzinfo=UTC)
        assert _decide(_BUDGET - 1.0, now=last_hour).level.name == "sonnet_only_no_search"
        assert _decide(_BUDGET - 5.0, now=last_hour).level.name == "full"

    def test_a_new_cycle_starts_from_zero(self, profile: Path) -> None:
        _write(profile, {"2026-11-01": {"spent_usd": 94.0}})
        decision = spend_pacing.decide_for_run(datetime(2026, 12, 1, 0, 5, tzinfo=UTC))
        assert decision is not None
        assert (decision.spent_usd, decision.level.name) == (0.0, "full")


class TestTheMonthLasts:
    """A simulated cycle: the spend the controller allows against the budget, under cost overruns."""

    @staticmethod
    def _simulate(cost_multiplier: float, questions_per_day: int = 3) -> tuple[float, dict[str, int]]:
        spent = 0.0
        levels: dict[str, int] = dict.fromkeys(_COST_PER_QUESTION, 0)
        for day in range(30):
            for slot in range(questions_per_day):
                now = datetime(2026, 11, 1, tzinfo=UTC) + timedelta(days=day, hours=8 * slot)
                level = _decide(spent, now=now).level.name
                levels[level] += 1
                spent += _COST_PER_QUESTION[level] * cost_multiplier
        return spent, levels

    def test_on_budget_costs_keep_the_full_roster(self) -> None:
        # 90 questions at the estimated $0.94 is $85, under the budget: pacing must stay out of the way.
        spent, levels = self._simulate(1.0)
        assert levels["full"] == 90
        assert spent == pytest.approx(90 * 0.94)

    @pytest.mark.parametrize("cost_multiplier", [1.3, 1.6, 2.0, 2.5])
    def test_a_cost_overrun_is_absorbed_without_running_out(self, cost_multiplier: float) -> None:
        # Real costs 30% to 150% over the estimate: without pacing the credits end between the
        # 12th and the 25th. With it the cycle ends within one run's spend of the budget.
        spent, levels = self._simulate(cost_multiplier)
        assert spent <= _BUDGET + 6 * 0.94 * cost_multiplier
        assert levels["full"] > 0, "the controller must not sit at a reduced level all cycle"

    def test_double_the_question_volume_is_absorbed_too(self) -> None:
        spent, _ = self._simulate(1.0, questions_per_day=7)
        assert spent <= _BUDGET + 6 * 0.94


class TestReadingTheLedger:
    def test_no_ledger_yet_reads_as_zero_and_says_so(self, profile: Path) -> None:
        decision = spend_pacing.decide_for_run(_MID_NOVEMBER)
        assert decision is not None
        assert (decision.spent_usd, decision.ledger_state, decision.level.name) == (0.0, "missing", "full")

    def test_the_current_cycles_total_drives_the_level(self, profile: Path) -> None:
        _write(profile, {"2026-10-01": {"spent_usd": 91.0}, "2026-11-01": {"spent_usd": 60.0, "questions": 70}})
        decision = spend_pacing.decide_for_run(_MID_NOVEMBER)
        assert decision is not None
        assert (decision.spent_usd, decision.ledger_state, decision.level.name) == (60.0, "ok", "no_fable")
        assert decision.dropped_models == (_FABLE,)

    def test_a_stale_or_reset_copy_never_lowers_the_total(self, profile: Path) -> None:
        # The cache handed back a ledger that restarted from zero after an outage; the artifact
        # copy still has the real total. A cycle's spend only grows, so the larger one is right.
        _write(profile, {"2026-11-01": {"spent_usd": 3.0}})
        _write(profile.with_name("ledger.artifact.json"), {"2026-11-01": {"spent_usd": 70.0, "questions": 80}})

        decision = spend_pacing.decide_for_run(_MID_NOVEMBER)

        assert decision is not None
        assert decision.spent_usd == 70.0
        # Folded into the primary file at once, so a run that spends nothing still leaves the
        # merged total where the workflow saves it from.
        assert json.loads(profile.read_text())["cycles"]["2026-11-01"]["spent_usd"] == 70.0
        assert not profile.with_name("ledger.artifact.json").exists()

    def test_only_a_fallback_copy_is_enough(self, profile: Path) -> None:
        _write(profile.with_name("ledger.artifact.json"), {"2026-11-01": {"spent_usd": 66.0}})
        decision = spend_pacing.decide_for_run(_MID_NOVEMBER)
        assert decision is not None
        assert (decision.spent_usd, decision.ledger_state) == (66.0, "ok")
        assert profile.is_file()

    @pytest.mark.parametrize(
        "content",
        [
            "",
            "not json",
            "[]",
            '{"cycles": []}',
            '{"cycles": {"2026-11-01": {}}}',
            '{"cycles": {"2026-11-01": {"spent_usd": -4}}}',
        ],
    )
    def test_an_unreadable_ledger_never_fails_the_run(
        self, profile: Path, content: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        profile.parent.mkdir(parents=True)
        profile.write_text(content, encoding="utf-8")

        with caplog.at_level(logging.WARNING, logger="metaculus_bot.spend_pacing"):
            decision = spend_pacing.decide_for_run(_MID_NOVEMBER)

        assert decision is not None
        assert (decision.spent_usd, decision.ledger_state, decision.level.name) == (0.0, "unreadable", "full")
        assert any("SPEND_LEDGER_UNREADABLE" in record.getMessage() for record in caplog.records)

    def test_a_corrupt_primary_does_not_hide_a_good_copy(self, profile: Path) -> None:
        profile.parent.mkdir(parents=True)
        profile.write_text("{truncated", encoding="utf-8")
        _write(profile.with_name("ledger.artifact.json"), {"2026-11-01": {"spent_usd": 80.0}})

        decision = spend_pacing.decide_for_run(_MID_NOVEMBER)

        assert decision is not None
        assert (decision.spent_usd, decision.ledger_state) == (80.0, "ok")


class TestWhenPacingIsOff:
    def test_outside_the_profile_nothing_is_read_or_decided(
        self, profile: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _write(profile, {"2026-11-01": {"spent_usd": 90.0}})
        monkeypatch.delenv(c.ROSTER_PROFILE_ENV)
        # Even a malformed budget is inert on the default roster.
        monkeypatch.setenv(c.MONTHLY_BUDGET_USD_ENV, "garbage")

        assert spend_pacing.decide_for_run(_MID_NOVEMBER) is None

    def test_no_budget_means_no_pacing(self, profile: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        _write(profile, {"2026-11-01": {"spent_usd": 90.0}})
        monkeypatch.delenv(c.MONTHLY_BUDGET_USD_ENV)

        assert spend_pacing.decide_for_run(_MID_NOVEMBER) is None

    def test_outside_the_profile_nothing_is_recorded(self, profile: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv(c.ROSTER_PROFILE_ENV)
        spend_pacing.record_run_spend(charged_usd=2.0, n_questions=2, now=_MID_NOVEMBER)
        assert not profile.exists()


class TestApplyingALevel:
    def _apply(self, spent: float, caplog: pytest.LogCaptureFixture) -> tuple[list[str], str]:
        with caplog.at_level(logging.INFO, logger="metaculus_bot.spend_pacing"):
            kept = spend_pacing.apply_pacing(_decide(spent), _roster())
        (line,) = [r.getMessage() for r in caplog.records if r.getMessage().startswith("SPEND_PACING:")]
        return [llm.model for llm in kept], line

    def test_on_pace_keeps_the_roster_and_the_search(self, profile: Path, caplog: pytest.LogCaptureFixture) -> None:
        models, line = self._apply(10.0, caplog)
        assert models == [_OPUS, _FABLE, _SONNET]
        assert "level=0 name=full" in line
        assert line.endswith("web_search=on")
        assert c.anthropic_search_enabled() is True

    def test_ahead_of_budget_drops_fable_first(self, profile: Path, caplog: pytest.LogCaptureFixture) -> None:
        models, line = self._apply(60.0, caplog)
        assert models == [_OPUS, _SONNET]
        assert "level=1 name=no_fable" in line
        assert "forecasters=claude-opus-5-5,claude-sonnet-5-5" in line
        assert c.anthropic_search_enabled() is True

    def test_further_ahead_keeps_only_sonnet(self, profile: Path, caplog: pytest.LogCaptureFixture) -> None:
        models, line = self._apply(70.0, caplog)
        assert models == [_SONNET]
        assert "level=2 name=sonnet_only" in line
        assert line.endswith("web_search=on")

    def test_the_last_level_also_switches_web_search_off_for_the_process(
        self, profile: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        models, line = self._apply(94.0, caplog)
        assert models == [_SONNET]
        assert "level=3 name=sonnet_only_no_search" in line
        assert line.endswith("web_search=off")
        assert c.anthropic_search_enabled() is False

    def test_a_reduced_level_is_logged_as_a_warning(self, profile: Path, caplog: pytest.LogCaptureFixture) -> None:
        self._apply(60.0, caplog)
        (record,) = [r for r in caplog.records if r.getMessage().startswith("SPEND_PACING:")]
        assert record.levelno == logging.WARNING

    def test_a_roster_made_only_of_dropped_models_is_kept_whole(self, profile: Path) -> None:
        # Never an empty roster: pacing degrades a forecast, it does not cancel one.
        only_fable = _roster(_FABLE)
        assert spend_pacing.apply_pacing(_decide(70.0), only_fable) == only_fable

    def test_the_log_line_matches_its_marker_spec(self, profile: Path, caplog: pytest.LogCaptureFixture) -> None:
        _, line = self._apply(60.0, caplog)
        spec = next(s for s in MARKER_SPECS if s.name == "spend_pacing")
        match = spec.regex.search(line)
        assert match is not None
        assert match.groupdict() == {
            "level": "1",
            "name": "no_fable",
            "headroom": "0.737",
            "spent_usd": "60.0000",
            "budget_usd": "95.00",
            "cycle_start": "2026-11-01",
            "cycle_end": "2026-12-01",
            "ledger": "ok",
            "forecasters": "claude-opus-5-5,claude-sonnet-5-5",
            "web_search": "on",
        }


class TestRecordingARun:
    def test_runs_accumulate_into_the_cycle(self, profile: Path, caplog: pytest.LogCaptureFixture) -> None:
        spend_pacing.record_run_spend(charged_usd=2.76, n_questions=3, now=_MID_NOVEMBER)
        with caplog.at_level(logging.INFO, logger="metaculus_bot.spend_pacing"):
            spend_pacing.record_run_spend(charged_usd=0.92, n_questions=1, now=_MID_NOVEMBER + timedelta(hours=1))

        cycle = json.loads(profile.read_text())["cycles"]["2026-11-01"]
        assert cycle["spent_usd"] == pytest.approx(3.68)
        assert (cycle["questions"], cycle["runs"]) == (4, 2)
        assert cycle["updated_at"] == "2026-11-16T01:00:00Z"
        (line,) = [r.getMessage() for r in caplog.records if r.getMessage().startswith("SPEND_LEDGER:")]
        spec = next(s for s in MARKER_SPECS if s.name == "spend_ledger")
        match = spec.regex.search(line)
        assert match is not None
        assert match.groupdict() == {
            "cycle_start": "2026-11-01",
            "run_usd": "0.9200",
            "spent_usd": "3.6800",
            "questions": "4",
            "runs": "2",
        }

    def test_a_run_that_spent_nothing_leaves_the_file_untouched(self, profile: Path) -> None:
        # The workflow saves a new cache entry only when the file changed; a poll that found no
        # question must not create one.
        spend_pacing.record_run_spend(charged_usd=1.0, n_questions=1, now=_MID_NOVEMBER)
        before = profile.read_bytes()

        spend_pacing.record_run_spend(charged_usd=None, n_questions=0, now=_MID_NOVEMBER + timedelta(hours=1))
        spend_pacing.record_run_spend(charged_usd=0.0, n_questions=0, now=_MID_NOVEMBER + timedelta(hours=2))

        assert profile.read_bytes() == before

    def test_research_spend_on_a_question_that_failed_to_publish_is_still_counted(self, profile: Path) -> None:
        spend_pacing.record_run_spend(charged_usd=0.4, n_questions=0, now=_MID_NOVEMBER)
        assert json.loads(profile.read_text())["cycles"]["2026-11-01"]["spent_usd"] == pytest.approx(0.4)

    def test_a_new_cycle_gets_its_own_row_and_old_cycles_are_pruned(self, profile: Path) -> None:
        _write(
            profile,
            {"2026-09-01": {"spent_usd": 80.0}, "2026-10-01": {"spent_usd": 90.0}, "2026-11-01": {"spent_usd": 93.0}},
        )

        spend_pacing.record_run_spend(charged_usd=0.92, n_questions=1, now=datetime(2026, 12, 2, tzinfo=UTC))

        cycles = json.loads(profile.read_text())["cycles"]
        assert sorted(cycles) == ["2026-11-01", "2026-12-01"]
        assert cycles["2026-12-01"]["spent_usd"] == pytest.approx(0.92)
        assert cycles["2026-11-01"]["spent_usd"] == 93.0

    def test_recording_adds_to_the_merged_total_not_to_a_stale_primary(self, profile: Path) -> None:
        _write(profile, {"2026-11-01": {"spent_usd": 3.0}})
        _write(profile.with_name("ledger.artifact.json"), {"2026-11-01": {"spent_usd": 70.0}})

        spend_pacing.record_run_spend(charged_usd=1.0, n_questions=1, now=_MID_NOVEMBER)

        assert json.loads(profile.read_text())["cycles"]["2026-11-01"]["spent_usd"] == pytest.approx(71.0)

    def test_a_ledger_that_cannot_be_written_never_fails_the_run(
        self, profile: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        def _disk_full(*_args: Any, **_kwargs: Any) -> None:
            raise OSError("No space left on device")

        monkeypatch.setattr(spend_pacing, "_write_ledger", _disk_full)
        with caplog.at_level(logging.WARNING, logger="metaculus_bot.spend_pacing"):
            spend_pacing.record_run_spend(charged_usd=1.0, n_questions=1, now=_MID_NOVEMBER)

        assert any("SPEND_LEDGER_WRITE_FAILED" in record.getMessage() for record in caplog.records)

    def test_no_ledger_path_means_nothing_is_recorded(self, profile: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv(c.SPEND_LEDGER_PATH_ENV)
        spend_pacing.record_run_spend(charged_usd=1.0, n_questions=1, now=_MID_NOVEMBER)
        assert not profile.exists()


class TestCliWiring:
    """``cli.main`` decides before it builds the bot and records after the run, on every path."""

    @pytest.fixture(autouse=True)
    def _zero_cli_run_counters(self) -> Iterator[None]:
        """The process-global fallback counters cli exits on, zeroed as ``tests/cli/conftest.py`` does.

        This class sits outside ``tests/cli/``, so without it an earlier test's personal-key
        fallbacks leak in and turn the run's clean exit into ``SystemExit: 1`` (seen in CI).
        """
        resets = (
            reset_generic_key_fallback_count,
            reset_donated_404_fallback_count,
            reset_credit_key_fallback_count,
            reset_donated_key_state_cache,
            reset_post_drop_count,
        )
        for reset in resets:
            reset()
        yield
        for reset in resets:
            reset()

    def test_the_paced_roster_is_what_the_forecaster_is_built_with(self, profile: Path) -> None:
        _write(
            profile, {spend_pacing.cycle_key(spend_pacing.cycle_bounds(datetime.now(UTC), 1)[0]): {"spent_usd": 1e6}}
        )
        forecaster_class = _forecaster_class()
        with (
            _cli_main_test_mode(alertable_count=0, forecaster_class=forecaster_class),
            patch("metaculus_bot.cli._assert_anthropic_direct_ready"),
            patch("metaculus_bot.cli.FORECASTER_LLMS", _roster()),
        ):
            cli_main()

        built_with = forecaster_class.call_args.kwargs["llms"]["forecasters"]
        assert [llm.model for llm in built_with] == [_SONNET]

    def test_the_default_roster_is_passed_through_untouched(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv(c.ROSTER_PROFILE_ENV, raising=False)
        monkeypatch.setenv(c.MONTHLY_BUDGET_USD_ENV, "1")
        roster = _roster()
        forecaster_class = _forecaster_class()
        with (
            _cli_main_test_mode(alertable_count=0, forecaster_class=forecaster_class),
            patch("metaculus_bot.cli.FORECASTER_LLMS", roster),
        ):
            cli_main()

        assert forecaster_class.call_args.kwargs["llms"]["forecasters"] is roster

    def test_the_runs_spend_reaches_the_ledger_even_when_forecasting_crashes(self, profile: Path) -> None:
        def _crash(*_args: object, **_kwargs: object) -> None:
            raise RuntimeError("forecasting blew up")

        summary = MagicMock(charged_usd=1.84)
        with (
            _cli_main_test_mode(alertable_count=0),
            patch("metaculus_bot.cli._assert_anthropic_direct_ready"),
            patch("metaculus_bot.cli.run_spend_summary", return_value=summary),
            patch("metaculus_bot.cli.asyncio.run", side_effect=asyncio_run_stub(_crash)),
            pytest.raises(RuntimeError, match="forecasting blew up"),
        ):
            cli_main()

        (cycle,) = json.loads(profile.read_text())["cycles"].values()
        assert cycle["spent_usd"] == pytest.approx(1.84)
        assert cycle["questions"] == 0
