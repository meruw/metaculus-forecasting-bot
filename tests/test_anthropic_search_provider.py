"""The anthropic_direct profile's web search provider (docs/anthropic_profile.md "Anthropic web search").

Claude with Anthropic's server-side ``web_search`` tool fills the ``native_search`` research slot
that OpenAI native search holds on the default roster. Everything here is offline: the request is
captured at litellm's HTTP handler, and the one response-shaped test hands back a canned body.
"""

import logging
from collections.abc import Iterator
from typing import Any
from unittest.mock import MagicMock

import litellm
import pytest
from forecasting_tools import GeneralLlm
from litellm.integrations.custom_logger import CustomLogger

from metaculus_bot import constants as c
from metaculus_bot.credit_telemetry import (
    DIRECT_KEY_ALIAS,
    PERSONAL_KEY_ALIAS,
    ROLE_METADATA_KEY,
    RoleSpendTracker,
    drain_litellm_callbacks,
    llm_call_metadata,
    reset_role_spend,
    role_spend_rows,
)
from metaculus_bot.research import providers
from metaculus_bot.research.orchestrator import ResearchOrchestrator
from scripts.telemetry.markers import MARKER_SPECS
from tests.anthropic_direct_fakes import (
    FAKE_ANT_KEY,
    anthropic_error_body,
    capture_anthropic_request,
    invoke_and_capture,
    script_anthropic_responses,
    web_search_response,
)

_SEARCH_ENVS = (
    c.ANTHROPIC_SEARCH_ENABLED_ENV,
    c.ANTHROPIC_SEARCH_MODEL_ENV,
    c.ANTHROPIC_SEARCH_MAX_USES_ENV,
    c.ANTHROPIC_SEARCH_TOOL_VERSION_ENV,
)


@pytest.fixture
def profile_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """The profile's call-time environment, with every search override cleared."""
    monkeypatch.setenv(c.ROSTER_PROFILE_ENV, c.ROSTER_PROFILE_ANTHROPIC_DIRECT)
    monkeypatch.setenv(c.PERSONAL_ANTHROPIC_KEY_ENV, FAKE_ANT_KEY)
    for name in _SEARCH_ENVS:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def clean_role_ledger() -> Iterator[None]:
    reset_role_spend()
    yield
    reset_role_spend()


# Padding that takes a canned answer past ANTHROPIC_SEARCH_MIN_ANSWER_CHARS, as any real one is.
_FILLER = "Earlier monthly readings were 39, 40 and 41, and the next release is scheduled for 2026-12-18. " * 3


def _question(text: str = "Will X happen before 2027?") -> MagicMock:
    question = MagicMock()
    question.question_text = text
    question.resolution_criteria = "Resolves YES if X happens."
    question.fine_print = "Per the official registry."
    question.options = None
    question.id_of_question = 4242
    return question


class TestSearchGate:
    def test_flag_is_inert_outside_the_profile(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv(c.ROSTER_PROFILE_ENV, raising=False)
        monkeypatch.setenv(c.ANTHROPIC_SEARCH_ENABLED_ENV, "true")
        assert c.anthropic_search_enabled() is False

    @pytest.mark.parametrize(("raw", "expected"), [("true", True), ("false", False), ("", False)])
    def test_flag_decides_inside_the_profile(
        self, monkeypatch: pytest.MonkeyPatch, profile_env: None, raw: str, expected: bool
    ) -> None:
        monkeypatch.setenv(c.ANTHROPIC_SEARCH_ENABLED_ENV, raw)
        assert c.anthropic_search_enabled() is expected

    def test_search_does_not_revive_openai_native_search(
        self, monkeypatch: pytest.MonkeyPatch, profile_env: None
    ) -> None:
        monkeypatch.setenv(c.ANTHROPIC_SEARCH_ENABLED_ENV, "true")
        monkeypatch.setenv(c.NATIVE_SEARCH_ENABLED_ENV, "true")
        assert c.env_flag_enabled(c.NATIVE_SEARCH_ENABLED_ENV) is False


class TestSearchTool:
    @pytest.mark.parametrize(
        ("model", "version"),
        [
            ("anthropic/claude-haiku-5-5", c.ANTHROPIC_SEARCH_TOOL_BASIC),
            ("anthropic/claude-sonnet-5-5", c.ANTHROPIC_SEARCH_TOOL_DYNAMIC),
            ("anthropic/claude-opus-5-5", c.ANTHROPIC_SEARCH_TOOL_DYNAMIC),
        ],
    )
    def test_version_defaults_by_model(self, profile_env: None, model: str, version: str) -> None:
        assert providers.anthropic_search_tool(model) == {
            "type": version,
            "name": "web_search",
            "max_uses": c.ANTHROPIC_SEARCH_MAX_USES_DEFAULT,
        }

    def test_overrides_are_read_at_call_time(self, monkeypatch: pytest.MonkeyPatch, profile_env: None) -> None:
        monkeypatch.setenv(c.ANTHROPIC_SEARCH_TOOL_VERSION_ENV, c.ANTHROPIC_SEARCH_TOOL_DYNAMIC)
        monkeypatch.setenv(c.ANTHROPIC_SEARCH_MAX_USES_ENV, "3")
        assert providers.anthropic_search_tool("anthropic/claude-haiku-5-5") == {
            "type": c.ANTHROPIC_SEARCH_TOOL_DYNAMIC,
            "name": "web_search",
            "max_uses": 3,
        }

    @pytest.mark.parametrize(
        ("env", "raw"),
        [
            (c.ANTHROPIC_SEARCH_TOOL_VERSION_ENV, "web_search_latest"),
            (c.ANTHROPIC_SEARCH_MAX_USES_ENV, "0"),
            (c.ANTHROPIC_SEARCH_MAX_USES_ENV, "-1"),
            (c.ANTHROPIC_SEARCH_MAX_USES_ENV, "many"),
        ],
    )
    def test_malformed_overrides_fail_shut(
        self, monkeypatch: pytest.MonkeyPatch, profile_env: None, env: str, raw: str
    ) -> None:
        monkeypatch.setenv(env, raw)
        with pytest.raises(ValueError, match=env):
            providers.anthropic_search_tool("anthropic/claude-haiku-5-5")


class TestSearchLlm:
    def test_it_is_a_direct_anthropic_llm_on_the_native_search_role(self, profile_env: None) -> None:
        llm = providers.build_anthropic_search_llm()
        kwargs = llm.litellm_kwargs
        assert llm.model == c.ANTHROPIC_SEARCH_DEFAULT_MODEL
        assert kwargs["api_key"] == FAKE_ANT_KEY
        assert kwargs["metadata"][ROLE_METADATA_KEY] == "native_search"
        assert kwargs["reasoning_effort"] == c.ANTHROPIC_SEARCH_EFFORT
        assert kwargs["timeout"] == c.NATIVE_SEARCH_TIMEOUT
        assert kwargs["max_tokens"] == c.NATIVE_SEARCH_MAX_TOKENS
        assert "plugins" not in kwargs  # the OpenRouter web plugin belongs to the other provider
        assert "web_search_options" not in kwargs  # litellm would map it to the basic tool with its own max_uses

    def test_model_override_and_non_anthropic_slug(self, monkeypatch: pytest.MonkeyPatch, profile_env: None) -> None:
        monkeypatch.setenv(c.ANTHROPIC_SEARCH_MODEL_ENV, "anthropic/claude-sonnet-5-5")
        llm = providers.build_anthropic_search_llm()
        assert llm.model == "anthropic/claude-sonnet-5-5"
        assert llm.litellm_kwargs["tools"][0]["type"] == c.ANTHROPIC_SEARCH_TOOL_DYNAMIC

        monkeypatch.setenv(c.ANTHROPIC_SEARCH_MODEL_ENV, "openrouter/openai/gpt-6.1-sol")
        with pytest.raises(ValueError, match="expects an anthropic/"):
            providers.build_anthropic_search_llm()

    @pytest.mark.parametrize(
        ("model", "version"),
        [
            ("anthropic/claude-haiku-5-5", c.ANTHROPIC_SEARCH_TOOL_BASIC),
            ("anthropic/claude-sonnet-5-5", c.ANTHROPIC_SEARCH_TOOL_DYNAMIC),
        ],
    )
    async def test_litellm_passes_the_server_tool_through_unchanged(
        self, monkeypatch: pytest.MonkeyPatch, profile_env: None, model: str, version: str
    ) -> None:
        captured = await invoke_and_capture(monkeypatch, providers.build_anthropic_search_llm(model))

        body = captured["body"]
        assert captured["url"] == "https://api.anthropic.com/v1/messages"
        assert body["model"] == model.removeprefix(c.ANTHROPIC_DIRECT_PREFIX)
        assert body["tools"] == [
            {"type": version, "name": "web_search", "max_uses": c.ANTHROPIC_SEARCH_MAX_USES_DEFAULT}
        ]
        assert body["output_config"] == {"effort": c.ANTHROPIC_SEARCH_EFFORT}
        assert body["thinking"]["type"] == "adaptive"
        assert "tool_choice" not in body  # these models reject a forced tool choice
        for forbidden in ("plugins", "web_search_options", "temperature", "top_p"):
            assert forbidden not in body


class TestSearchProvider:
    async def test_it_returns_the_models_cited_text(self, monkeypatch: pytest.MonkeyPatch, profile_env: None) -> None:
        """A canned web-search turn through litellm's real response parser: the provider hands the
        forecasters the model's text blocks, with the inline markdown link it was asked to write."""
        answer = (
            "The agency reported 42 on 2026-11-20 [Report](https://example.org/report?utm_source=openai). " + _FILLER
        )
        captured = capture_anthropic_request(
            monkeypatch,
            response_body=web_search_response(text=answer, searches=2, input_tokens=30_000, output_tokens=500),
        )
        raw_log = MagicMock()
        monkeypatch.setattr(providers, "record_raw_research", raw_log)

        result = await providers.anthropic_search_provider()(_question())

        assert "The agency reported 42 on 2026-11-20 [Report](https://example.org/report)" in result
        assert "utm_source" not in result  # the forecaster-facing text is stripped like native search's
        assert raw_log.call_args.kwargs["provider"] == "native_search"
        assert "utm_source=openai" in raw_log.call_args.kwargs["payload"]  # the raw log keeps the payload as received
        prompt = captured["body"]["messages"][0]["content"]
        prompt_text = prompt if isinstance(prompt, str) else " ".join(part.get("text", "") for part in prompt)
        assert "Will X happen before 2027?" in prompt_text
        assert "Resolves YES if X happens." in prompt_text

    async def test_the_openrouter_provider_still_builds_its_own_llm(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The shared search helper did not change what the default roster's provider calls."""
        monkeypatch.delenv(c.ROSTER_PROFILE_ENV, raising=False)
        llm = MagicMock(spec=GeneralLlm)
        llm.model = "openrouter/openai/gpt-6.1-sol"
        llm.invoke.return_value = "OpenRouter research"
        builder = MagicMock(return_value=llm)
        monkeypatch.setattr(providers, "build_native_search_llm", builder)
        monkeypatch.setattr(
            providers, "build_anthropic_search_llm", MagicMock(side_effect=AssertionError("wrong path"))
        )
        monkeypatch.setattr(providers, "record_raw_research", MagicMock())

        assert await providers.native_search_provider("openai/gpt-6.1-sol")(_question()) == "OpenRouter research"
        builder.assert_called_once_with("openai/gpt-6.1-sol")


class TestSearchAnswerFloor:
    """A paused or search-less turn is a provider failure, never the web research section.

    A long search turn can end with ``stop_reason: pause_turn``; litellm reports that as a normal
    stop, so the text that arrived (often one sentence of preamble) used to be accepted.
    """

    async def _answer(
        self,
        monkeypatch: pytest.MonkeyPatch,
        text: str,
        stop_reason: str = "end_turn",
        *,
        citations: bool = False,
        searches: int = 1,
    ) -> str:
        body = web_search_response(
            text=text, searches=searches, input_tokens=5000, output_tokens=40, citations=citations
        )
        body["stop_reason"] = stop_reason
        capture_anthropic_request(monkeypatch, response_body=body)
        monkeypatch.setattr(providers, "record_raw_research", MagicMock())
        return await providers.anthropic_search_provider()(_question())

    async def test_the_preamble_of_a_paused_turn_is_rejected(
        self, monkeypatch: pytest.MonkeyPatch, profile_env: None
    ) -> None:
        with pytest.raises(RuntimeError, match="no cited research"):
            await self._answer(monkeypatch, "Let me search for the latest figures.", stop_reason="pause_turn")

    async def test_a_long_answer_from_a_turn_that_never_searched_is_rejected(
        self, monkeypatch: pytest.MonkeyPatch, profile_env: None
    ) -> None:
        with pytest.raises(RuntimeError, match="no link"):
            await self._answer(
                monkeypatch, "I could not run any search, but from memory the figure was 42. " * 10, searches=0
            )

    async def test_a_cited_answer_passes(self, monkeypatch: pytest.MonkeyPatch, profile_env: None) -> None:
        answer = "The agency reported 42 [Report](https://example.org/report). " + _FILLER
        assert answer.strip() in await self._answer(monkeypatch, answer)

    async def test_the_rejection_reaches_the_orchestrator_as_an_errored_provider(
        self, monkeypatch: pytest.MonkeyPatch, profile_env: None
    ) -> None:
        # Errored, not empty: the run goes red and the forecasters proceed on the other sources.
        body = web_search_response(
            text="Searching now.", searches=0, input_tokens=900, output_tokens=8, citations=False
        )
        capture_anthropic_request(monkeypatch, response_body=body)
        monkeypatch.setattr(providers, "record_raw_research", MagicMock())
        orchestrator = ResearchOrchestrator(default_llm=MagicMock(), summarizer_llm=MagicMock())

        research, results, _ = await orchestrator._run_providers_parallel(
            _question(), [(providers.anthropic_search_provider(), "native_search")]
        )

        assert research == ""
        assert [(result.name, result.status, result.error_type) for result in results] == [
            ("native_search", "errored", "RuntimeError")
        ]
        assert orchestrator.provider_failure_count == 1

    async def test_openai_native_search_is_not_held_to_the_floor(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv(c.ROSTER_PROFILE_ENV, raising=False)
        llm = MagicMock(spec=GeneralLlm)
        llm.model = "openrouter/openai/gpt-6.1-sol"
        llm.invoke.return_value = "Nothing found."
        monkeypatch.setattr(providers, "build_native_search_llm", MagicMock(return_value=llm))
        monkeypatch.setattr(providers, "record_raw_research", MagicMock())

        assert await providers.native_search_provider("openai/gpt-6.1-sol")(_question()) == "Nothing found."


class TestSearchRetry:
    """A fast 429 or an overloaded API is retried; the search has no OpenRouter key swap behind it.

    Each test drives the real provider through litellm's real error mapping (the HTTP status goes
    in, litellm's exception comes out), with only the transport and the backoff sleep replaced.
    """

    _RATE_LIMITED = (429, anthropic_error_body("rate_limit_error", "This request would exceed your rate limit."))
    _OVERLOADED = (529, anthropic_error_body("overloaded_error", "Overloaded"))
    _ANSWER = "The agency reported 42 [Report](https://example.org/report). " + _FILLER

    @pytest.fixture
    def sleeps(self, monkeypatch: pytest.MonkeyPatch) -> list[float]:
        recorded: list[float] = []

        async def _fake_sleep(seconds: float) -> None:
            # The patch is process-wide, and litellm yields with microsecond sleeps of its own on
            # a successful call; only whole-second waits are the retry ladder's.
            if seconds >= 1:
                recorded.append(seconds)

        monkeypatch.setattr("metaculus_bot.llm_retry.asyncio.sleep", _fake_sleep)
        monkeypatch.setattr(providers, "record_raw_research", MagicMock())
        return recorded

    def _ok(self) -> tuple[int, dict[str, Any]]:
        return (200, web_search_response(text=self._ANSWER, searches=1, input_tokens=1000, output_tokens=50))

    async def test_a_rate_limit_is_waited_out_and_the_search_succeeds(
        self, monkeypatch: pytest.MonkeyPatch, profile_env: None, sleeps: list[float]
    ) -> None:
        seen = script_anthropic_responses(monkeypatch, [self._RATE_LIMITED, self._RATE_LIMITED, self._ok()])

        result = await providers.anthropic_search_provider()(_question())

        assert self._ANSWER in result
        assert len(seen) == 3
        assert sleeps == list(c.ANTHROPIC_SEARCH_RETRY_BACKOFFS[:2])

    async def test_an_overloaded_api_is_retried_too(
        self, monkeypatch: pytest.MonkeyPatch, profile_env: None, sleeps: list[float]
    ) -> None:
        seen = script_anthropic_responses(monkeypatch, [self._OVERLOADED, self._ok()])

        assert self._ANSWER in await providers.anthropic_search_provider()(_question())
        assert len(seen) == 2
        assert sleeps == [c.ANTHROPIC_SEARCH_RETRY_BACKOFFS[0]]

    async def test_a_rate_limit_that_never_clears_fails_after_the_ladder(
        self, monkeypatch: pytest.MonkeyPatch, profile_env: None, sleeps: list[float]
    ) -> None:
        seen = script_anthropic_responses(monkeypatch, [self._RATE_LIMITED])

        with pytest.raises(litellm.exceptions.RateLimitError):
            await providers.anthropic_search_provider()(_question())

        assert len(seen) == 1 + len(c.ANTHROPIC_SEARCH_RETRY_BACKOFFS)
        assert sleeps == list(c.ANTHROPIC_SEARCH_RETRY_BACKOFFS)

    async def test_a_rejected_request_is_not_retried(
        self, monkeypatch: pytest.MonkeyPatch, profile_env: None, sleeps: list[float]
    ) -> None:
        # A 400 (a tool version the model does not take, say) fails the same way every time.
        bad_request = (400, anthropic_error_body("invalid_request_error", "tools.0: unknown tool type"))
        seen = script_anthropic_responses(monkeypatch, [bad_request])

        with pytest.raises(litellm.exceptions.BadRequestError):
            await providers.anthropic_search_provider()(_question())

        assert len(seen) == 1
        assert sleeps == []

    def test_the_ladder_spans_a_full_rate_limit_minute(self) -> None:
        # Anthropic's limits are per-minute buckets; a ladder that ends before one has refilled
        # retries into the same 429.
        assert sum(c.ANTHROPIC_SEARCH_RETRY_BACKOFFS) >= 60

    async def test_openai_native_search_still_leaves_a_rate_limit_to_the_key_swap(
        self, monkeypatch: pytest.MonkeyPatch, sleeps: list[float]
    ) -> None:
        monkeypatch.delenv(c.ROSTER_PROFILE_ENV, raising=False)
        llm = MagicMock(spec=GeneralLlm)
        llm.model = "openrouter/openai/gpt-6.1-sol"
        llm.invoke.side_effect = litellm.exceptions.RateLimitError("slow down", model="m", llm_provider="openrouter")
        monkeypatch.setattr(providers, "build_native_search_llm", MagicMock(return_value=llm))

        with pytest.raises(litellm.exceptions.RateLimitError):
            await providers.native_search_provider("openai/gpt-6.1-sol")(_question())

        assert llm.invoke.call_count == 1
        assert sleeps == []


class TestOrchestratorSelection:
    @staticmethod
    def _names(*, fast_path: bool = False) -> list[str]:
        llm = MagicMock(spec=GeneralLlm)
        orchestrator = ResearchOrchestrator(default_llm=llm, summarizer_llm=llm)
        return [name for _, name in orchestrator._select_research_providers(fast_path=fast_path)]

    @pytest.fixture
    def only_search_flags(self, monkeypatch: pytest.MonkeyPatch) -> None:
        for name in (
            c.ASKNEWS_CLIENT_ID_ENV,
            c.ASKNEWS_SECRET_ENV,
            c.GEMINI_SEARCH_ENABLED_ENV,
            c.FINANCIAL_DATA_ENABLED_ENV,
            c.TS_ANCHOR_ENABLED_ENV,
            c.PREDICTION_MARKETS_ENABLED_ENV,
            c.RESOLUTION_SOURCE_ENABLED_ENV,
            c.RESEARCH_PROVIDER_ENV,
        ):
            monkeypatch.delenv(name, raising=False)

    def test_profile_with_the_flag_adds_one_native_search_slot(
        self, monkeypatch: pytest.MonkeyPatch, profile_env: None, only_search_flags: None
    ) -> None:
        monkeypatch.setenv(c.ANTHROPIC_SEARCH_ENABLED_ENV, "true")
        monkeypatch.setenv(c.NATIVE_SEARCH_ENABLED_ENV, "true")  # forced off in the profile, so no second slot
        assert self._names() == ["native_search"]

    def test_fast_path_sheds_it_like_the_other_slow_searches(
        self, monkeypatch: pytest.MonkeyPatch, profile_env: None, only_search_flags: None
    ) -> None:
        monkeypatch.setenv(c.ANTHROPIC_SEARCH_ENABLED_ENV, "true")
        assert "native_search" not in self._names(fast_path=True)

    def test_profile_without_the_flag_has_no_search(self, profile_env: None, only_search_flags: None) -> None:
        assert "native_search" not in self._names()

    def test_default_roster_ignores_the_flag(self, monkeypatch: pytest.MonkeyPatch, only_search_flags: None) -> None:
        monkeypatch.delenv(c.ROSTER_PROFILE_ENV, raising=False)
        monkeypatch.delenv(c.NATIVE_SEARCH_ENABLED_ENV, raising=False)
        monkeypatch.setenv(c.ANTHROPIC_SEARCH_ENABLED_ENV, "true")
        assert "native_search" not in self._names()


class TestDirectSpendIsBookedInDollars:
    """The Anthropic API reports tokens only, so the profile books litellm's price-map estimate."""

    @staticmethod
    def _kwargs(key_alias: str, response_cost: Any) -> dict[str, Any]:
        return {
            "model": "claude-haiku-5-5",
            "response_cost": response_cost,
            "litellm_params": {"metadata": llm_call_metadata("native_search", key_alias)},
        }

    @staticmethod
    def _response() -> litellm.ModelResponse:
        return litellm.ModelResponse(usage=litellm.Usage(prompt_tokens=30_000, completion_tokens=500))

    async def test_profile_books_litellms_estimate(self, profile_env: None, clean_role_ledger: None) -> None:
        await RoleSpendTracker().async_log_success_event(
            self._kwargs(DIRECT_KEY_ALIAS, 0.0694), self._response(), None, None
        )
        (row,) = role_spend_rows()
        assert (row.role, row.key_alias, row.calls, row.costed_calls) == ("native_search", DIRECT_KEY_ALIAS, 1, 1)
        assert row.usd == pytest.approx(0.0694)
        assert row.charged_usd == pytest.approx(0.0694)

    @pytest.mark.parametrize("response_cost", [None, float("nan")])
    async def test_profile_call_without_an_estimate_stays_uncosted(
        self, profile_env: None, clean_role_ledger: None, response_cost: Any
    ) -> None:
        await RoleSpendTracker().async_log_success_event(
            self._kwargs(DIRECT_KEY_ALIAS, response_cost), self._response(), None, None
        )
        (row,) = role_spend_rows()
        assert (row.calls, row.costed_calls, row.usd) == (1, 0, None)

    async def test_default_roster_direct_calls_are_unchanged(
        self, monkeypatch: pytest.MonkeyPatch, clean_role_ledger: None
    ) -> None:
        monkeypatch.delenv(c.ROSTER_PROFILE_ENV, raising=False)
        await RoleSpendTracker().async_log_success_event(
            self._kwargs(DIRECT_KEY_ALIAS, 0.0694), self._response(), None, None
        )
        (row,) = role_spend_rows()
        assert (row.calls, row.costed_calls, row.usd) == (1, 0, None)

    async def test_openrouter_keys_never_take_the_estimate(self, profile_env: None, clean_role_ledger: None) -> None:
        await RoleSpendTracker().async_log_success_event(
            self._kwargs(PERSONAL_KEY_ALIAS, 0.0694), self._response(), None, None
        )
        (row,) = role_spend_rows()
        assert (row.calls, row.costed_calls, row.usd) == (1, 0, None)

    @pytest.mark.parametrize(
        ("input_tokens", "expected_usd"),
        [
            # 90,000 x $0.10/M + 1,500 x $0.50/M + 6 x $0.01.
            (90_000, 0.009 + 0.00075 + 0.06),
            # Past a 100K-token prompt Haiku 5.5 bills the WHOLE request at $0.50 / $2.50 per million:
            # 300,000 x $0.50/M + 1,500 x $2.50/M + 6 x $0.01. Five times the token cost of the row
            # above per token, which is why the default search cap keeps a turn near 100K.
            (300_000, 0.15 + 0.00375 + 0.06),
        ],
    )
    async def test_a_real_search_turn_is_priced_with_its_search_fee_and_its_tier(
        self, monkeypatch: pytest.MonkeyPatch, profile_env: None, input_tokens: int, expected_usd: float
    ) -> None:
        """The ``response_cost`` litellm hands its success callbacks for a Haiku search turn: tokens at
        the map's prices for the turn's tier plus $0.01 a search. That figure is what the role ledger
        books above, and so what spend pacing reads."""
        costs_by_prompt_tokens: dict[int, Any] = {}

        class _Recorder(CustomLogger):
            async def async_log_success_event(
                self, kwargs: dict[str, Any], response_obj: Any, start_time: Any, end_time: Any
            ) -> None:
                del start_time, end_time
                costs_by_prompt_tokens[response_obj.usage.prompt_tokens] = kwargs.get("response_cost")

        recorder = _Recorder()
        litellm.callbacks.append(recorder)
        try:
            capture_anthropic_request(
                monkeypatch,
                response_body=web_search_response(
                    text="Found it.", searches=6, input_tokens=input_tokens, output_tokens=1_500
                ),
            )
            await providers.build_anthropic_search_llm().invoke("research this")
            await drain_litellm_callbacks(timeout_s=10.0)
        finally:
            litellm.logging_callback_manager.remove_callback_from_all_lists(recorder)

        # Keyed by prompt size because litellm's logging worker is process-global and may also
        # deliver an event another test left queued.
        assert costs_by_prompt_tokens[input_tokens] == pytest.approx(expected_usd)


class TestCitedSources:
    """Claude cites search results as metadata, often with no URL in the text (first live smoke run)."""

    async def test_metadata_citations_become_a_sources_list_and_pass_the_floor(
        self, monkeypatch: pytest.MonkeyPatch, profile_env: None
    ) -> None:
        answer = "The agency reported 42 on 2026-11-20, per its latest report. " + _FILLER
        body = web_search_response(text=answer, searches=1, input_tokens=5000, output_tokens=40, citations=True)
        capture_anthropic_request(monkeypatch, response_body=body)
        monkeypatch.setattr(providers, "record_raw_research", MagicMock())

        result = await providers.anthropic_search_provider()(_question())

        assert answer.strip() in result
        assert "Sources:\n- [Report](https://example.org/report)" in result

    def test_sources_are_deduplicated_and_untitled_ones_fall_back_to_the_url(self) -> None:
        citations = [
            [{"url": "https://a.example/x", "title": "A [draft]"}, {"url": "https://a.example/x", "title": "A again"}],
            [{"url": "https://b.example/y", "title": ""}, {"url": "ftp://c.example/z", "title": "C"}, "junk"],
        ]
        assert providers.format_cited_sources(citations) == (
            "\n\nSources:\n- [A (draft)](https://a.example/x)\n- [https://b.example/y](https://b.example/y)"
        )

    async def test_an_uncited_full_answer_lists_the_results_it_read_and_passes_the_floor(
        self, monkeypatch: pytest.MonkeyPatch, profile_env: None, caplog: pytest.LogCaptureFixture
    ) -> None:
        # Live 2026-12-01..04: 5 of 16 searched answers (2.7k-4.2k chars) came back with no citations.
        answer = "The agency reported 42 on 2026-11-20, per its latest report. " + _FILLER * 4
        assert len(answer) >= c.ANTHROPIC_SEARCH_MIN_UNCITED_ANSWER_CHARS
        body = web_search_response(text=answer, searches=1, input_tokens=5000, output_tokens=40, citations=False)
        capture_anthropic_request(monkeypatch, response_body=body)
        monkeypatch.setattr(providers, "record_raw_research", MagicMock())

        with caplog.at_level(logging.INFO, logger=providers.logger.name):
            result = await providers.anthropic_search_provider()(_question())

        assert answer.strip() in result
        assert f"{c.ANTHROPIC_SEARCH_UNCITED_SOURCES_HEADER}\n- [Report](https://example.org/report)" in result
        assert "Sources:\n" not in result
        line = next(m for m in caplog.messages if m.startswith("ANTHROPIC_SEARCH_UNCITED:"))
        match = next(s for s in MARKER_SPECS if s.name == "anthropic_search_uncited").regex.search(line)
        assert match is not None, line
        assert match.group("results") == "1"
        # The text litellm returns includes the "Searching. " preamble block, so compare to its length.
        assert int(match.group("chars")) >= len(answer.strip())

    async def test_a_paused_partial_answer_below_the_uncited_floor_still_fails(
        self, monkeypatch: pytest.MonkeyPatch, profile_env: None
    ) -> None:
        # Past the 200-char cited floor but short of the uncited one: a pause mid-answer, not research.
        partial = "Early results suggest the figure rose in November, and analysts expect more. " * 4
        assert c.ANTHROPIC_SEARCH_MIN_ANSWER_CHARS < len(partial) < c.ANTHROPIC_SEARCH_MIN_UNCITED_ANSWER_CHARS
        body = web_search_response(text=partial, searches=1, input_tokens=5000, output_tokens=40, citations=False)
        capture_anthropic_request(monkeypatch, response_body=body)
        monkeypatch.setattr(providers, "record_raw_research", MagicMock())

        with pytest.raises(RuntimeError, match="no link"):
            await providers.anthropic_search_provider()(_question())

    async def test_a_short_uncited_turn_gets_no_result_list_and_still_fails(
        self, monkeypatch: pytest.MonkeyPatch, profile_env: None
    ) -> None:
        # A paused turn that searched but wrote only a preamble must not pass on the result list alone.
        body = web_search_response(
            text="Let me look that up.", searches=1, input_tokens=5000, output_tokens=8, citations=False
        )
        capture_anthropic_request(monkeypatch, response_body=body)
        monkeypatch.setattr(providers, "record_raw_research", MagicMock())

        with pytest.raises(RuntimeError, match="no link"):
            await providers.anthropic_search_provider()(_question())

    def test_searched_sources_keep_only_web_search_results(self) -> None:
        results = [
            {
                "type": "web_search_tool_result",
                "content": [
                    {"type": "web_search_result", "url": "https://a.example/x", "title": "A"},
                    {"type": "web_search_result", "url": "https://a.example/x", "title": "A again"},
                    {"type": "web_search_result", "url": "ftp://b.example/y", "title": "B"},
                ],
            },
            {"type": "web_search_tool_result", "content": {"type": "web_search_tool_result_error"}},
            {"type": "web_fetch_tool_result", "content": [{"type": "web_search_result", "url": "https://c.example"}]},
            "junk",
        ]
        assert providers.format_searched_sources(results) == (
            f"\n\n{c.ANTHROPIC_SEARCH_UNCITED_SOURCES_HEADER}\n- [A](https://a.example/x)"
        )
        assert providers.format_searched_sources(None) == ""
        assert providers.format_searched_sources([]) == ""

    def test_no_citations_adds_nothing(self) -> None:
        assert providers.format_cited_sources(None) == ""
        assert providers.format_cited_sources([]) == ""
        assert providers.format_cited_sources([[{"title": "no url"}]]) == ""
