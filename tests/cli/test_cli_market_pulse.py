"""``--mode market_pulse``: Metaculus's quarterly Market Pulse Challenge.

Its subquestions are spot-scored at close, so the mode forecasts each one once, inside the last
``MARKET_PULSE_FORECAST_WINDOW_HOURS`` before it closes, rather than whenever it first opens.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from metaculus_bot.cli import _closing_soon_source, _run_forecasts, persisted_tournament_id
from metaculus_bot.constants import MARKET_PULSE_FORECAST_WINDOW_HOURS, MARKET_PULSE_ID
from scripts.telemetry.markers import MARKER_SPECS

_NOW = datetime(2026, 12, 6, 18, 0, tzinfo=UTC)


def _question(post_id: int, close_time: datetime | None, question_id: int | None = None) -> SimpleNamespace:
    return SimpleNamespace(id_of_post=post_id, id_of_question=question_id or post_id * 10, close_time=close_time)


def _bot(*questions: SimpleNamespace) -> MagicMock:
    bot = MagicMock()
    bot.metaculus_client.get_all_open_questions_from_tournament.return_value = list(questions)
    bot.forecast_questions = AsyncMock(return_value=["report"])
    bot.forecast_on_tournament = AsyncMock(return_value=["report"])
    return bot


class TestClosingSoonSource:
    async def test_only_questions_closing_inside_the_window_are_forecast(self) -> None:
        inside = _question(1, _NOW + timedelta(hours=10))
        edge = _question(2, _NOW + timedelta(hours=12))
        too_early = _question(3, _NOW + timedelta(hours=12, minutes=1))
        already_closed = _question(4, _NOW - timedelta(minutes=1))
        no_close_time = _question(5, None)
        naive_inside = _question(6, (_NOW + timedelta(hours=2)).replace(tzinfo=None))
        bot = _bot(inside, edge, too_early, already_closed, no_close_time, naive_inside)

        factory = _closing_soon_source(bot, MARKET_PULSE_ID, None, window_hours=12, now=_NOW)

        assert await factory() == ["report"]
        bot.metaculus_client.get_all_open_questions_from_tournament.assert_called_once_with(MARKET_PULSE_ID)
        bot.forecast_questions.assert_awaited_once_with([inside, edge, naive_inside], return_exceptions=True)
        bot.forecast_on_tournament.assert_not_awaited()

    async def test_only_posts_narrows_the_window_further(self) -> None:
        first = _question(1, _NOW + timedelta(hours=1))
        second = _question(2, _NOW + timedelta(hours=2))
        bot = _bot(first, second)

        await _closing_soon_source(bot, MARKET_PULSE_ID, frozenset({2}), window_hours=12, now=_NOW)()

        bot.forecast_questions.assert_awaited_once_with([second], return_exceptions=True)

    async def test_nothing_in_the_window_forecasts_nothing(self) -> None:
        bot = _bot(_question(1, _NOW + timedelta(days=3)))

        assert await _closing_soon_source(bot, MARKET_PULSE_ID, None, window_hours=12, now=_NOW)() == []

        bot.forecast_questions.assert_not_awaited()

    def test_the_marker_line_is_the_one_the_harvester_reads(self, caplog: pytest.LogCaptureFixture) -> None:
        """Seam pin: the archive keys off the exact spelling (scripts/telemetry/markers.py)."""
        # Two subquestions of one group share a post: the post is listed once, the subquestions both.
        bot = _bot(
            _question(7, _NOW + timedelta(hours=3), 71),
            _question(7, _NOW + timedelta(hours=3), 72),
            _question(8, _NOW + timedelta(days=2), 81),
        )

        with caplog.at_level(logging.INFO, logger="metaculus_bot.cli"):
            _closing_soon_source(bot, MARKET_PULSE_ID, None, window_hours=12, now=_NOW)

        line = next(message for message in caplog.messages if message.startswith("CLOSING_SOON:"))
        match = next(s for s in MARKER_SPECS if s.name == "closing_soon").regex.search(line)
        assert match is not None, line
        assert match.group("tournament") == MARKET_PULSE_ID
        assert match.group("window_hours") == "12"
        assert match.group("open") == "3"
        assert match.group("eligible") == "2"
        assert match.group("posts") == "7"
        assert match.group("questions") == "71,72"


class TestMarketPulseMode:
    def test_the_mode_pins_the_respend_guard_and_uses_the_configured_window(self) -> None:
        closes_soon = _question(1, datetime.now(UTC) + timedelta(hours=MARKET_PULSE_FORECAST_WINDOW_HOURS / 2))
        closes_later = _question(2, datetime.now(UTC) + timedelta(hours=MARKET_PULSE_FORECAST_WINDOW_HOURS * 3))
        bot = _bot(closes_soon, closes_later)

        with (
            patch("metaculus_bot.cli.check_tournament_dates"),
            patch("metaculus_bot.cli.drain_litellm_callbacks", AsyncMock()),
        ):
            assert _run_forecasts(bot, "market_pulse") == ["report"]

        assert bot.skip_previously_forecasted_questions is True
        bot.forecast_questions.assert_awaited_once_with([closes_soon], return_exceptions=True)

    def test_research_is_archived_under_the_market_pulse_slug(self) -> None:
        assert persisted_tournament_id("market_pulse") == MARKET_PULSE_ID
