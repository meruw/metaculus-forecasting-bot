"""Input diversity for the anthropic_direct roster (docs/anthropic_profile.md "Input diversity").

All three members are Claude models reading one research bundle, so an omission or misreading in
the AskNews briefing reaches every member at once. With ``RAW_NEWS_FORECASTER_ENABLED`` one member
reads the raw articles in place of the briefing. These tests pin what makes that safe: only the
AskNews section differs, only the designated member gets it, the published research is the shared
bundle, and nothing changes outside the profile, in a backtest or for a lone forecaster.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from forecasting_tools import GeneralLlm

from metaculus_bot import constants as c
from metaculus_bot import prompts
from metaculus_bot.forecaster import TemplateForecaster
from metaculus_bot.llm_configs import ANTHROPIC_DIRECT_FORECASTER_EFFORTS
from metaculus_bot.prompts import RAW_NEWS_VIEW_BANNER, SUMMARIZER_SOFT_FAIL_BANNER
from metaculus_bot.research.orchestrator import ResearchOrchestrator
from scripts.telemetry.markers import MARKER_SPECS

_OPUS, _FABLE, _SONNET = ANTHROPIC_DIRECT_FORECASTER_EFFORTS
_RAW_ARTICLES = "Here are the relevant news articles:\n\n## Recent Developments\n\n**Agency reports 42**\nBody text."
_BRIEFING = "Analyst briefing: the agency reported 42 on 2026-11-20."
_SEARCH = "Web research: the next release is on 2026-12-18 [Calendar](https://example.org/calendar)."
_QID = 42


@pytest.fixture
def diversity_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(c.ROSTER_PROFILE_ENV, c.ROSTER_PROFILE_ANTHROPIC_DIRECT)
    monkeypatch.setenv(c.RAW_NEWS_FORECASTER_ENABLED_ENV, "true")


@pytest.fixture
def question() -> MagicMock:
    q = MagicMock()
    q.id_of_question = _QID
    q.question_text = "Will X happen by 2027?"
    q.page_url = "https://metaculus.com/questions/42"
    q.resolution_criteria = "Resolves YES if X happens"
    q.fine_print = ""
    q.options = None
    q.open_time = datetime(2026, 3, 15)
    return q


def _orchestrator(*, is_benchmarking: bool = False) -> ResearchOrchestrator:
    llm = GeneralLlm(model="test/model", temperature=0.0)
    return ResearchOrchestrator(default_llm=llm, summarizer_llm=llm, is_benchmarking=is_benchmarking)


async def _research(
    orchestrator: ResearchOrchestrator, question: MagicMock, *, briefing: Any = _BRIEFING, with_news: bool = True
) -> str:
    """Run the research phase over a stub AskNews provider and a stub web search provider."""
    providers = [(AsyncMock(return_value=_SEARCH), "native_search")]
    if with_news:
        providers.insert(0, (AsyncMock(return_value=_RAW_ARTICLES), "asknews"))
    with (
        patch.object(orchestrator, "_select_research_providers", return_value=providers),
        patch.object(orchestrator._summarizer_llm, "invoke", new_callable=AsyncMock, side_effect=[briefing]),
        patch("metaculus_bot.llm_retry.asyncio.sleep", new=AsyncMock()),
    ):
        return await orchestrator.run_research(question)


class TestTheRawNewsBundle:
    async def test_only_the_news_section_differs_from_the_shared_bundle(
        self, diversity_on: None, question: MagicMock
    ) -> None:
        orchestrator = _orchestrator()

        shared = await _research(orchestrator, question)
        raw_view = orchestrator.pop_raw_news_bundle(_QID)

        assert _BRIEFING in shared
        assert "Agency reports 42" not in shared, "the published research is the shared bundle"
        assert RAW_NEWS_VIEW_BANNER in raw_view
        assert "Agency reports 42" in raw_view
        assert _BRIEFING not in raw_view
        # Same sections, same order, same everything else.
        assert shared.split("\n\n---\n\n")[1:] == raw_view.split("\n\n---\n\n")[1:]
        assert raw_view.startswith("## News Articles (AskNews)\n")
        assert "#### Recent Developments" in raw_view, "in-body headings stay below the provider header"

    async def test_the_bundle_is_handed_out_once(self, diversity_on: None, question: MagicMock) -> None:
        orchestrator = _orchestrator()
        await _research(orchestrator, question)

        assert orchestrator.pop_raw_news_bundle(_QID) != ""
        assert orchestrator.pop_raw_news_bundle(_QID) == ""
        assert orchestrator.pop_raw_news_bundle(None) == ""

    async def test_the_flag_is_off_by_default(self, monkeypatch: pytest.MonkeyPatch, question: MagicMock) -> None:
        monkeypatch.setenv(c.ROSTER_PROFILE_ENV, c.ROSTER_PROFILE_ANTHROPIC_DIRECT)
        monkeypatch.delenv(c.RAW_NEWS_FORECASTER_ENABLED_ENV, raising=False)
        orchestrator = _orchestrator()
        await _research(orchestrator, question)
        assert orchestrator.pop_raw_news_bundle(_QID) == ""

    async def test_the_flag_is_inert_on_the_default_roster(
        self, monkeypatch: pytest.MonkeyPatch, question: MagicMock
    ) -> None:
        monkeypatch.delenv(c.ROSTER_PROFILE_ENV, raising=False)
        monkeypatch.setenv(c.RAW_NEWS_FORECASTER_ENABLED_ENV, "true")
        orchestrator = _orchestrator()
        await _research(orchestrator, question)
        assert orchestrator.pop_raw_news_bundle(_QID) == ""

    async def test_a_backtest_keeps_one_shared_bundle(self, diversity_on: None, question: MagicMock) -> None:
        # A backtest's research cache holds the shared bundle only, so a variant would exist for the
        # first arm to research a question and for no other.
        orchestrator = _orchestrator(is_benchmarking=True)
        await _research(orchestrator, question)
        assert orchestrator.pop_raw_news_bundle(_QID) == ""

    async def test_no_variant_when_the_briefing_already_is_the_raw_articles(
        self, diversity_on: None, question: MagicMock
    ) -> None:
        # The summarizer soft-failed: every member reads the raw articles under the failure banner.
        orchestrator = _orchestrator()
        shared = await _research(orchestrator, question, briefing="   ")
        assert SUMMARIZER_SOFT_FAIL_BANNER in shared
        assert orchestrator.pop_raw_news_bundle(_QID) == ""

    async def test_no_variant_without_news(self, diversity_on: None, question: MagicMock) -> None:
        orchestrator = _orchestrator()
        await _research(orchestrator, question, with_news=False)
        assert orchestrator.pop_raw_news_bundle(_QID) == ""

    async def test_a_bundle_that_gap_fill_extended_drops_the_variant(
        self, diversity_on: None, question: MagicMock
    ) -> None:
        # The variant was assembled before gap-fill and would lack what gap-fill added.
        orchestrator = _orchestrator()

        async def _extend(_question: Any, research: str, **_kwargs: Any) -> tuple[str, None]:
            return research + "\n\n---\n\n## Targeted Gap-Fill (second pass)\nmore", None

        with patch.object(orchestrator, "_run_gap_fill_passes", side_effect=_extend):
            await _research(orchestrator, question)

        assert orchestrator.pop_raw_news_bundle(_QID) == ""


class TestWhoReadsIt:
    @staticmethod
    def _bot(*models: str) -> TemplateForecaster:
        bot = TemplateForecaster(
            llms={"default": "mock", "summarizer": "mock_sum", "parser": "mock_parser", "researcher": "mock_researcher"}
        )
        bot._forecaster_llms = [cast(GeneralLlm, MagicMock(spec=GeneralLlm, model=model)) for model in models]
        return bot

    def _views(self, bot: TemplateForecaster, raw_view: str = "RAW VIEW") -> dict[str, str]:
        return {
            llm.model: bot._research_for_forecaster(llm, "SHARED", raw_view, qid=_QID) for llm in bot._forecaster_llms
        }

    def test_one_member_reads_the_raw_articles_and_the_others_the_briefing(
        self, diversity_on: None, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.INFO, logger="metaculus_bot.forecaster"):
            views = self._views(self._bot(_OPUS, _FABLE, _SONNET))

        assert views == {_OPUS: "SHARED", _FABLE: "SHARED", _SONNET: "RAW VIEW"}
        (line,) = [r.getMessage() for r in caplog.records if r.getMessage().startswith("RAW_NEWS_FORECASTER:")]
        spec = next(s for s in MARKER_SPECS if s.name == "raw_news_forecaster")
        match = spec.regex.search(line)
        assert match is not None
        assert match.groupdict() == {"question": "42", "model": _SONNET, "shared_chars": "6", "raw_view_chars": "8"}

    def test_the_designated_member_is_on_the_roster_and_is_its_cheapest_input(self) -> None:
        assert c.ANTHROPIC_DIRECT_RAW_NEWS_FORECASTER_MODEL == _SONNET
        assert c.ANTHROPIC_DIRECT_RAW_NEWS_FORECASTER_MODEL in ANTHROPIC_DIRECT_FORECASTER_EFFORTS

    def test_it_survives_spend_pacing_dropping_fable(self, diversity_on: None) -> None:
        assert self._views(self._bot(_OPUS, _SONNET)) == {_OPUS: "SHARED", _SONNET: "RAW VIEW"}

    def test_a_lone_forecaster_reads_the_shared_bundle(self, diversity_on: None) -> None:
        # Spend pacing's last levels leave Sonnet alone: there is no ensemble to diversify, and
        # the briefing's relevance screen is worth more to a single forecaster than raw volume.
        assert self._views(self._bot(_SONNET)) == {_SONNET: "SHARED"}

    def test_without_a_variant_everyone_reads_the_shared_bundle(self, diversity_on: None) -> None:
        assert set(self._views(self._bot(_OPUS, _FABLE, _SONNET), raw_view="").values()) == {"SHARED"}

    def test_with_the_flag_off_everyone_reads_the_shared_bundle(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(c.ROSTER_PROFILE_ENV, c.ROSTER_PROFILE_ANTHROPIC_DIRECT)
        monkeypatch.delenv(c.RAW_NEWS_FORECASTER_ENABLED_ENV, raising=False)
        assert set(self._views(self._bot(_OPUS, _FABLE, _SONNET)).values()) == {"SHARED"}


class TestTheBanner:
    """The raw view loses the briefing's relevance gate and [PRE-WINDOW] labels; the banner says so."""

    def test_it_hands_the_reader_the_screening_the_briefing_would_have_done(self) -> None:
        assert "No per-article relevance gate ran" in RAW_NEWS_VIEW_BANNER
        assert "no [PRE-WINDOW] labels were applied" in RAW_NEWS_VIEW_BANNER
        assert "Date every fact yourself" in RAW_NEWS_VIEW_BANNER
        # Defers to EVENT_WINDOW_RULE like every other text that talks about pre-open events.
        assert "apply the window rule in the question block to decide whether a pre-open event counts" in (
            RAW_NEWS_VIEW_BANNER
        )

    def test_it_does_not_claim_anything_failed(self) -> None:
        assert "failed" not in RAW_NEWS_VIEW_BANNER
        assert RAW_NEWS_VIEW_BANNER != prompts.SUMMARIZER_SOFT_FAIL_BANNER

    def test_it_is_not_a_markdown_heading(self) -> None:
        # _demote_inner_headings would shift a heading and break the provider header's level.
        assert not any(line.lstrip().startswith("#") for line in RAW_NEWS_VIEW_BANNER.splitlines())
