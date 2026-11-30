"""Per-question attempt memory across runs (docs/anthropic_profile.md "Attempt memory").

A question on which every forecaster fails publishes nothing, so the skip guard reads it as never
forecast and every run of its 3-hour window researches it again. These tests pin the bound: a
question is started at most ``QUESTION_MAX_ATTEMPTS`` times, spaced apart, the count survives
lost and stale copies of the file, and with no path configured nothing changes at all.
"""

from __future__ import annotations

import itertools
import json
import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock

import pytest
from forecasting_tools import BinaryQuestion
from forecasting_tools.data_models.questions import MetaculusQuestion
from forecasting_tools.forecast_bots.forecast_bot import ForecastBot

from metaculus_bot import attempt_memory
from metaculus_bot import constants as c
from metaculus_bot.account_preflight import AnthropicAccountBlockedError
from metaculus_bot.forecaster import TemplateForecaster
from scripts.telemetry.markers import MARKER_SPECS

_NOW = datetime(2026, 12, 3, 12, 0, tzinfo=UTC)
_GAP = timedelta(seconds=c.QUESTION_ATTEMPT_MIN_GAP_SECONDS)


def _question(question_id: int, *, mantic: bool = False) -> MetaculusQuestion:
    question = MagicMock(spec=BinaryQuestion)
    question.id_of_question = question_id
    question.id_of_post = question_id + 1000
    host = c.MANTIC_HOST if mantic else "www.metaculus.com"
    question.page_url = f"https://{host}/questions/{question_id + 1000}/"
    question.already_forecasted = False
    question.close_time = None
    question.api_json = {"question": {"my_forecasts": {"history": [], "latest": None, "score_data": {}}}}
    return cast(MetaculusQuestion, question)


@pytest.fixture
def attempts_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    path = tmp_path / "bot_state" / "attempts.json"
    monkeypatch.setenv(c.QUESTION_ATTEMPTS_PATH_ENV, str(path))
    monkeypatch.delenv(c.QUESTION_MAX_ATTEMPTS_ENV, raising=False)
    return path


def _rows(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())["questions"]


def _ids(questions: list[MetaculusQuestion]) -> list[int | None]:
    return [question.id_of_question for question in questions]


class TestTheBound:
    def test_a_question_is_started_at_most_cap_times_spaced_by_the_gap(self, attempts_file: Path) -> None:
        # A run every 15 minutes for the whole 3-hour window, against a question that never publishes.
        question = _question(7)
        started_at: list[datetime] = []
        for firing in range(12):
            now = _NOW + timedelta(minutes=15 * firing)
            eligible = attempt_memory.drop_exhausted([question], now)
            attempt_memory.record_attempts(eligible, now)
            if eligible:
                started_at.append(now)

        assert len(started_at) == c.QUESTION_MAX_ATTEMPTS_DEFAULT
        assert all(later - earlier >= _GAP for earlier, later in itertools.pairwise(started_at))
        assert started_at[-1] - _NOW <= timedelta(minutes=100), "the last try must still fit the full research path"

    def test_a_fresh_question_is_untouched(self, attempts_file: Path) -> None:
        assert _ids(attempt_memory.drop_exhausted([_question(1), _question(2)], _NOW)) == [1, 2]

    def test_only_the_failing_question_is_held_back(self, attempts_file: Path) -> None:
        attempt_memory.record_attempts([_question(1)], _NOW)
        later = _NOW + timedelta(minutes=15)
        assert _ids(attempt_memory.drop_exhausted([_question(1), _question(2)], later)) == [2]

    def test_the_cap_is_configurable_and_a_malformed_one_fails_shut(
        self, attempts_file: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(c.QUESTION_MAX_ATTEMPTS_ENV, "1")
        attempt_memory.record_attempts([_question(1)], _NOW)
        assert attempt_memory.drop_exhausted([_question(1)], _NOW + timedelta(hours=2)) == []

        for raw in ("0", "-1", "many"):
            monkeypatch.setenv(c.QUESTION_MAX_ATTEMPTS_ENV, raw)
            with pytest.raises(ValueError, match=c.QUESTION_MAX_ATTEMPTS_ENV):
                attempt_memory.max_attempts()

    def test_a_metaculus_and_a_mantic_question_with_one_id_do_not_share_a_row(self, attempts_file: Path) -> None:
        attempt_memory.record_attempts([_question(5)], _NOW)
        assert _ids(attempt_memory.drop_exhausted([_question(5, mantic=True)], _NOW)) == [5]
        assert sorted(_rows(attempts_file)) == ["metaculus:5"]


class TestTheSkipMarker:
    def _skip_line(self, attempts: int, caplog: pytest.LogCaptureFixture) -> logging.LogRecord:
        attempt_memory._write_attempts(
            attempt_memory.attempts_path() or Path(),
            {"metaculus:9": attempt_memory.AttemptRecord(attempts=attempts, last_attempt_at=_NOW)},
            _NOW,
        )
        with caplog.at_level(logging.INFO, logger="metaculus_bot.attempt_memory"):
            assert attempt_memory.drop_exhausted([_question(9)], _NOW + timedelta(minutes=5)) == []
        (record,) = [r for r in caplog.records if r.getMessage().startswith("QUESTION_ATTEMPT_SKIP:")]
        return record

    def test_a_question_out_of_attempts_is_a_warning(
        self, attempts_file: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        record = self._skip_line(3, caplog)
        assert record.levelno == logging.WARNING
        spec = next(s for s in MARKER_SPECS if s.name == "question_attempt_skip")
        match = spec.regex.search(record.getMessage())
        assert match is not None
        assert match.groupdict() == {
            "question": "9",
            "post_id": "1009",
            "platform": "metaculus",
            "attempts": "3",
            "cap": "3",
            "reason": "cap",
        }

    def test_a_question_waiting_out_the_gap_is_only_information(
        self, attempts_file: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        record = self._skip_line(1, caplog)
        assert record.levelno == logging.INFO
        assert record.getMessage().endswith("reason=too_soon")


class TestTheFile:
    def test_attempts_are_written_before_the_run_and_accumulate(self, attempts_file: Path) -> None:
        attempt_memory.record_attempts([_question(1), _question(2)], _NOW)
        attempt_memory.record_attempts([_question(1)], _NOW + _GAP)

        rows = _rows(attempts_file)
        assert rows["metaculus:1"] == {"attempts": 2, "last_attempt_at": "2026-12-03T12:40:00Z"}
        assert rows["metaculus:2"] == {"attempts": 1, "last_attempt_at": "2026-12-03T12:00:00Z"}

    def test_a_run_with_nothing_to_start_leaves_the_file_untouched(self, attempts_file: Path) -> None:
        attempt_memory.record_attempts([_question(1)], _NOW)
        before = attempts_file.read_bytes()
        attempt_memory.record_attempts([], _NOW + timedelta(hours=1))
        assert attempts_file.read_bytes() == before

    def test_a_stale_copy_never_lowers_a_count(self, attempts_file: Path) -> None:
        attempt_memory._write_attempts(
            attempts_file, {"metaculus:1": attempt_memory.AttemptRecord(1, _NOW - timedelta(hours=2))}, _NOW
        )
        attempts_file.with_name("attempts.artifact.json").write_text(
            json.dumps({"questions": {"metaculus:1": {"attempts": 3, "last_attempt_at": "2026-12-03T11:00:00Z"}}}),
            encoding="utf-8",
        )

        assert attempt_memory.drop_exhausted([_question(1)], _NOW) == []

        # An idle run folds the fetched copy into the primary file, where the workflow saves it from.
        attempt_memory.record_attempts([], _NOW)
        assert _rows(attempts_file)["metaculus:1"]["attempts"] == 3
        assert not attempts_file.with_name("attempts.artifact.json").exists()

    def test_old_rows_are_forgotten(self, attempts_file: Path) -> None:
        attempt_memory.record_attempts([_question(1)], _NOW - timedelta(days=c.QUESTION_ATTEMPTS_RETENTION_DAYS + 1))
        attempt_memory.record_attempts([_question(2)], _NOW)
        assert sorted(_rows(attempts_file)) == ["metaculus:2"]

    @pytest.mark.parametrize("content", ["", "nope", "[]", '{"questions": {"metaculus:1": {"attempts": "x"}}}'])
    def test_an_unreadable_file_reads_as_no_attempts(
        self, attempts_file: Path, content: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        attempts_file.parent.mkdir(parents=True)
        attempts_file.write_text(content, encoding="utf-8")
        with caplog.at_level(logging.WARNING, logger="metaculus_bot.state_files"):
            assert _ids(attempt_memory.drop_exhausted([_question(1)], _NOW)) == [1]
        assert any("QUESTION_ATTEMPTS_UNREADABLE" in record.getMessage() for record in caplog.records)

    def test_a_file_that_cannot_be_written_never_fails_the_run(
        self, attempts_file: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        def _read_only(*_args: Any, **_kwargs: Any) -> None:
            raise OSError("Read-only file system")

        monkeypatch.setattr(attempt_memory, "write_merged", _read_only)
        with caplog.at_level(logging.WARNING, logger="metaculus_bot.attempt_memory"):
            attempt_memory.record_attempts([_question(1)], _NOW)
        assert any("QUESTION_ATTEMPTS_WRITE_FAILED" in record.getMessage() for record in caplog.records)

    def test_without_a_path_nothing_is_read_or_written(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv(c.QUESTION_ATTEMPTS_PATH_ENV, raising=False)
        monkeypatch.chdir(tmp_path)
        questions = [_question(1)]

        assert attempt_memory.drop_exhausted(questions, _NOW) == questions
        attempt_memory.record_attempts(questions, _NOW)

        assert list(tmp_path.iterdir()) == []


class TestForecasterWiring:
    """``TemplateForecaster.forecast_questions`` is the one chokepoint every tournament run goes through."""

    @staticmethod
    def _bot(*, skip_previously_forecasted: bool = True, **kwargs: Any) -> TemplateForecaster:
        bot = TemplateForecaster(
            llms={
                "default": "mock",
                "summarizer": "mock_sum",
                "parser": "mock_parser",
                "researcher": "mock_researcher",
            },
            **kwargs,
        )
        bot.skip_previously_forecasted_questions = skip_previously_forecasted
        return bot

    @pytest.fixture
    def started(self, monkeypatch: pytest.MonkeyPatch) -> list[int | None]:
        """Question ids the framework fan-out was handed, in order, across every run in the test."""
        seen: list[int | None] = []

        async def _framework(self: Any, kept: list[MetaculusQuestion], return_exceptions: bool = False) -> list[Any]:
            del self, return_exceptions
            seen.extend(_ids(kept))
            return []

        monkeypatch.setattr(ForecastBot, "forecast_questions", _framework, raising=True)
        monkeypatch.delenv(c.ROSTER_PROFILE_ENV, raising=False)
        return seen

    async def test_a_tournament_run_counts_what_it_starts_and_stops_at_the_cap(
        self, attempts_file: Path, started: list[int | None], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(c.QUESTION_MAX_ATTEMPTS_ENV, "1")

        await self._bot().forecast_questions([_question(1)])
        assert _rows(attempts_file)["metaculus:1"]["attempts"] == 1
        await self._bot().forecast_questions([_question(1), _question(2)])

        assert started == [1, 2]

    async def test_a_question_cut_by_the_per_run_cap_does_not_use_an_attempt(
        self, attempts_file: Path, started: list[int | None]
    ) -> None:
        await self._bot(max_questions_per_run=1).forecast_questions([_question(1), _question(2)])

        assert started == [1]
        assert sorted(_rows(attempts_file)) == ["metaculus:1"]

    async def test_test_questions_mode_reforecasts_freely(self, attempts_file: Path, started: list[int | None]) -> None:
        # test_questions switches the skip guard off on purpose; attempt memory follows it.
        for _ in range(5):
            await self._bot(skip_previously_forecasted=False).forecast_questions([_question(1)])

        assert started == [1] * 5
        assert not attempts_file.exists()

    async def test_a_blocked_account_stops_the_run_before_it_uses_an_attempt(
        self, attempts_file: Path, started: list[int | None], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(c.ROSTER_PROFILE_ENV, c.ROSTER_PROFILE_ANTHROPIC_DIRECT)
        blocked = AsyncMock(side_effect=AnthropicAccountBlockedError("credit balance is too low"))
        monkeypatch.setattr("metaculus_bot.forecaster.assert_anthropic_account_usable", blocked)

        with pytest.raises(AnthropicAccountBlockedError):
            await self._bot().forecast_questions([_question(1)])

        assert started == []
        assert not attempts_file.exists(), "an account failure is not the question's failure"

    async def test_the_account_is_not_probed_when_there_is_nothing_to_forecast(
        self, attempts_file: Path, started: list[int | None], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(c.ROSTER_PROFILE_ENV, c.ROSTER_PROFILE_ANTHROPIC_DIRECT)
        probe = AsyncMock()
        monkeypatch.setattr("metaculus_bot.forecaster.assert_anthropic_account_usable", probe)
        already_done = _question(1)
        cast(Any, already_done).already_forecasted = True

        await self._bot().forecast_questions([already_done])

        probe.assert_not_awaited()

    async def test_the_default_roster_never_probes(
        self, started: list[int | None], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        probe = AsyncMock()
        monkeypatch.setattr("metaculus_bot.forecaster.assert_anthropic_account_usable", probe)

        await self._bot().forecast_questions([_question(1)])

        assert started == [1]
        probe.assert_not_awaited()
