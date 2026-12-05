"""``--drafts-dir``: a ``test_questions`` run that publishes nothing and keeps its reports locally.

It exists so a human can have the bot draft forecasts for questions the bot account must not enter
(human prize tournaments allow AI assistance but count one entry per person), then review and
submit them by hand.
"""

from __future__ import annotations

import sys

import pytest

from metaculus_bot.cli import CliArgs, _parse_cli_args
from metaculus_bot.cli import main as cli_main
from tests.cli_test_helpers import _cli_main_test_mode, _forecaster_class


class TestParse:
    def test_drafts_dir_is_read_with_test_questions(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(sys, "argv", ["cli", "--mode", "test_questions", "--drafts-dir", "drafts/x"])
        assert _parse_cli_args() == CliArgs(run_mode="test_questions", only_posts=None, drafts_dir="drafts/x")

    def test_without_the_flag_there_is_no_drafts_dir(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(sys, "argv", ["cli", "--mode", "test_questions"])
        assert _parse_cli_args().drafts_dir is None

    @pytest.mark.parametrize("mode", ["tournament", "market_pulse", "metaculus_cup", "minibench", "mantic"])
    def test_a_publishing_mode_refuses_the_flag(
        self, mode: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        monkeypatch.setattr(sys, "argv", ["cli", "--mode", mode, "--drafts-dir", "drafts/x"])
        with pytest.raises(SystemExit):
            _parse_cli_args()
        assert "--drafts-dir applies only to --mode test_questions" in capsys.readouterr().err


class TestWiring:
    def test_a_draft_run_never_publishes_and_saves_its_reports(self) -> None:
        forecaster_class = _forecaster_class()
        with _cli_main_test_mode(alertable_count=0, forecaster_class=forecaster_class, drafts_dir="drafts/x"):
            cli_main()
        kwargs = forecaster_class.call_args.kwargs
        assert kwargs["publish_reports_to_metaculus"] is False
        assert kwargs["folder_to_save_reports_to"] == "drafts/x"

    def test_a_normal_run_still_publishes(self) -> None:
        forecaster_class = _forecaster_class()
        with _cli_main_test_mode(alertable_count=0, forecaster_class=forecaster_class):
            cli_main()
        kwargs = forecaster_class.call_args.kwargs
        assert kwargs["publish_reports_to_metaculus"] is True
        assert kwargs["folder_to_save_reports_to"] is None
