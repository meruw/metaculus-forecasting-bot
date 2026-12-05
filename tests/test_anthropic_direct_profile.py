"""The opt-in ``ROSTER_PROFILE=anthropic_direct`` profile (docs/anthropic_profile.md).

The roster and the support-role models are frozen at import, so the profile's composition is
read from a fresh interpreter started with the profile's environment (no key in it is real, and
the child only imports and builds objects: nothing in it opens a connection). Call-time pieces
(the forced-off flags, the builder's routing, the request body litellm builds, the CLI guards)
run in-process. The default profile is pinned in-process, since the suite runs without it.
"""

import inspect
import json
import os
import subprocess
import sys
import textwrap
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import litellm
import pytest
from forecasting_tools import GeneralLlm
from pydantic import BaseModel

from metaculus_bot import cli
from metaculus_bot import constants as c
from metaculus_bot import fallback_openrouter as fo
from metaculus_bot.credit_telemetry import DIRECT_KEY_ALIAS, KEY_ALIAS_METADATA_KEY, ROLE_METADATA_KEY
from metaculus_bot.forecaster import TemplateForecaster
from metaculus_bot.llm_configs import (
    ANTHROPIC_DIRECT_FORECASTER_EFFORTS,
    FORECASTER_LLMS,
    FORECASTER_MODEL_NAMES,
    anthropic_direct_forecaster_efforts,
    forecaster_role,
)
from tests.anthropic_direct_fakes import FABLE_BARE_MODEL, FAKE_ANT_KEY, invoke_and_capture

_REPO_ROOT = Path(__file__).resolve().parent.parent
_FAKE_ANT_KEY = FAKE_ANT_KEY

# Every env var naming a key a profile run might read: blanked, so neither the developer's shell
# nor a local .env (dotenv never overrides a variable that is already set) leaks into the child.
_BLANKED_KEYS = (
    "OPENROUTER_API_KEY",
    "OAI_ANTH_OPENROUTER_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GOOGLE_API_KEY",
    "EXA_API_KEY",
    "METACULUS_TOKEN",
)

_PROBE = textwrap.dedent(
    """
    import json

    import litellm
    from pydantic import BaseModel

    from metaculus_bot import constants as c
    from metaculus_bot import fallback_openrouter as fo
    from metaculus_bot import llm_configs as lc
    from metaculus_bot.research import financial_data, page_digest
    from metaculus_bot.research.providers import build_anthropic_search_llm
    from metaculus_bot.structured_parse import _build_constrained_llm

    built = []
    real_builder = fo.build_llm_with_openrouter_fallback

    def recording_builder(*args, **kwargs):
        llm = real_builder(*args, **kwargs)
        built.append(llm)
        return llm

    financial_data.build_llm_with_openrouter_fallback = recording_builder
    financial_data.financial_data_provider()

    class Schema(BaseModel):
        value: float

    def describe(llm):
        kw = llm.litellm_kwargs
        return {
            "model": llm.model,
            "reasoning_effort": kw.get("reasoning_effort"),
            "has_reasoning_dict": "reasoning" in kw,
            "has_extra_body": "extra_body" in kw,
            "api_key": kw.get("api_key"),
            "metadata": kw.get("metadata"),
            "timeout": kw.get("timeout"),
            "tools": kw.get("tools"),
        }

    roles = {
        "summarizer": lc.SUMMARIZER_LLM,
        "parser": lc.PARSER_LLM,
        "researcher": lc.RESEARCHER_LLM,
        "stacker": lc.STACKER_LLM,
        "stacker_fallback": lc.STACKER_FALLBACK_LLM,
        "crux_analyzer": lc.DISAGREEMENT_ANALYZER_LLM,
        "page_digest_extractor": page_digest._build_extractor(),
        "financial_classifier": built[0],
        "parser_constrained": _build_constrained_llm(Schema, lc.PARSER_LLM.model),
        "market_ranker": fo.build_llm_with_openrouter_fallback(**lc.MARKET_RANKER_LLM_CONFIG),
        "market_query_author": fo.build_llm_with_openrouter_fallback(**lc.MARKET_QUERY_AUTHOR_LLM_CONFIG),
        "native_search": build_anthropic_search_llm(),
    }
    flags = {name: c.env_flag_enabled(name) for name in [
        c.NATIVE_SEARCH_ENABLED_ENV, c.GEMINI_SEARCH_ENABLED_ENV, c.GAP_FILL_ENABLED_ENV,
        c.GAP_FILL_V2_ENABLED_ENV, c.RESOLUTION_SOURCE_URL_CONTEXT_ENABLED_ENV,
        c.BINARY_STACKING_ENABLED_ENV, c.MC_STACKING_ENABLED_ENV, c.NUMERIC_STACKING_ENABLED_ENV,
        c.FINANCIAL_DATA_ENABLED_ENV, c.PREDICTION_MARKETS_ENABLED_ENV, c.RESOLUTION_SOURCE_ENABLED_ENV,
        c.TS_ANCHOR_ENABLED_ENV,
    ]}
    print("PROBE_JSON=" + json.dumps({
        "forecasters": [describe(llm) for llm in lc.FORECASTER_LLMS],
        "forecaster_names": lc.FORECASTER_MODEL_NAMES,
        "roles": {name: describe(llm) for name, llm in roles.items()},
        "flags": flags,
        "leakage_detector_model": c.LEAKAGE_DETECTOR_MODEL,
        "anthropic_search_enabled": c.anthropic_search_enabled(),
        "fable_in_model_map": bool(litellm.model_cost.get("claude-fable-5-2", {}).get("supports_output_config")),
    }))
    """
)


def _child_env(profile: str | None) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k != c.ROSTER_PROFILE_ENV}
    for key in _BLANKED_KEYS:
        env[key] = ""
    env[c.PERSONAL_ANTHROPIC_KEY_ENV] = _FAKE_ANT_KEY
    env["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"  # no remote price-map fetch at litellm import
    # Every research and stacking flag ON, so the profile's forced-off set is what turns them off.
    for flag in (
        "NATIVE_SEARCH_ENABLED",
        "GEMINI_SEARCH_ENABLED",
        "GAP_FILL_ENABLED",
        "GAP_FILL_V2_ENABLED",
        "RESOLUTION_SOURCE_URL_CONTEXT_ENABLED",
        "BINARY_STACKING_ENABLED",
        "MC_STACKING_ENABLED",
        "NUMERIC_STACKING_ENABLED",
        "FINANCIAL_DATA_ENABLED",
        "PREDICTION_MARKETS_ENABLED",
        "RESOLUTION_SOURCE_ENABLED",
        "TS_ANCHOR_ENABLED",
        "ANTHROPIC_SEARCH_ENABLED",
    ):
        env[flag] = "true"
    if profile is not None:
        env[c.ROSTER_PROFILE_ENV] = profile
    return env


@pytest.fixture(scope="module")
def profile_probe(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """The profile's import-time composition, read from a fresh interpreter."""
    result = subprocess.run(
        [sys.executable, "-c", _PROBE],
        capture_output=True,
        cwd=tmp_path_factory.mktemp("profile_probe"),
        env={**_child_env(c.ROSTER_PROFILE_ANTHROPIC_DIRECT), "PYTHONPATH": str(_REPO_ROOT)},
        text=True,
        timeout=300,
        check=False,
    )
    assert result.returncode == 0, result.stderr[-4000:]
    line = next(ln for ln in result.stdout.splitlines() if ln.startswith("PROBE_JSON="))
    return json.loads(line.removeprefix("PROBE_JSON="))


class TestAnthropicDirectComposition:
    def test_roster_is_three_direct_anthropic_members_with_their_efforts(self, profile_probe: dict[str, Any]) -> None:
        assert [(f["model"], f["reasoning_effort"]) for f in profile_probe["forecasters"]] == [
            ("anthropic/claude-opus-5-5", "high"),
            ("anthropic/claude-fable-5-2", "low"),
            ("anthropic/claude-sonnet-5-5", "high"),
        ]
        assert profile_probe["forecaster_names"] == ["claude-opus-5-5", "claude-fable-5-2", "claude-sonnet-5-5"]

    def test_fable_is_in_the_model_map_without_the_remote_fetch(self, profile_probe: dict[str, Any]) -> None:
        """The child runs on litellm's bundled map, which lacks Fable 5.2; building the roster registers it."""
        assert profile_probe["fable_in_model_map"] is True

    def test_web_search_fills_the_native_search_slot(self, profile_probe: dict[str, Any]) -> None:
        assert profile_probe["anthropic_search_enabled"] is True
        search = profile_probe["roles"]["native_search"]
        assert search["model"] == c.ANTHROPIC_SEARCH_DEFAULT_MODEL
        assert search["reasoning_effort"] == c.ANTHROPIC_SEARCH_EFFORT
        assert search["metadata"][ROLE_METADATA_KEY] == "native_search"
        assert search["tools"] == [
            {
                "type": c.ANTHROPIC_SEARCH_TOOL_BASIC,
                "name": "web_search",
                "max_uses": c.ANTHROPIC_SEARCH_MAX_USES_DEFAULT,
            }
        ]

    def test_forecasters_bill_the_personal_anthropic_key_and_keep_their_roles(
        self, profile_probe: dict[str, Any]
    ) -> None:
        roles = [f["metadata"][ROLE_METADATA_KEY] for f in profile_probe["forecasters"]]
        assert roles == ["forecaster:anthropic", "forecaster:anthropic_fable", "forecaster:anthropic_sonnet"]
        for member in profile_probe["forecasters"]:
            assert member["api_key"] == _FAKE_ANT_KEY
            assert member["metadata"][KEY_ALIAS_METADATA_KEY] == DIRECT_KEY_ALIAS
            assert not member["has_reasoning_dict"]
            assert not member["has_extra_body"]
            assert member["timeout"] == 480

    @pytest.mark.parametrize(
        ("role", "model", "effort"),
        [
            ("summarizer", c.ANTHROPIC_DIRECT_SUMMARIZER_MODEL, "low"),
            ("researcher", c.ANTHROPIC_DIRECT_SUMMARIZER_MODEL, "low"),
            ("parser", c.ANTHROPIC_DIRECT_UTILITY_MODEL, "low"),
            ("parser_constrained", c.ANTHROPIC_DIRECT_UTILITY_MODEL, "low"),
            ("page_digest_extractor", c.ANTHROPIC_DIRECT_UTILITY_MODEL, "low"),
            ("financial_classifier", c.ANTHROPIC_DIRECT_UTILITY_MODEL, "low"),
            ("market_ranker", c.ANTHROPIC_DIRECT_UTILITY_MODEL, "low"),
            ("market_query_author", c.ANTHROPIC_DIRECT_UTILITY_MODEL, "low"),
            ("crux_analyzer", c.ANTHROPIC_DIRECT_UTILITY_MODEL, "low"),
            ("stacker", "anthropic/claude-opus-5-5", "high"),
            ("stacker_fallback", "anthropic/claude-sonnet-5-5", "high"),
        ],
    )
    def test_every_support_role_is_direct_anthropic(
        self, profile_probe: dict[str, Any], role: str, model: str, effort: str
    ) -> None:
        described = profile_probe["roles"][role]
        assert described["model"] == model
        assert described["reasoning_effort"] == effort
        assert described["api_key"] == _FAKE_ANT_KEY
        assert described["metadata"][KEY_ALIAS_METADATA_KEY] == DIRECT_KEY_ALIAS
        assert not described["has_reasoning_dict"]
        assert not described["has_extra_body"]

    def test_no_llm_in_the_profile_names_openrouter(self, profile_probe: dict[str, Any]) -> None:
        models = [f["model"] for f in profile_probe["forecasters"]] + [
            r["model"] for r in profile_probe["roles"].values()
        ]
        assert all(m.startswith(c.ANTHROPIC_DIRECT_PREFIX) for m in models), models

    def test_research_flags_needing_other_vendors_are_forced_off(self, profile_probe: dict[str, Any]) -> None:
        flags = profile_probe["flags"]
        for name in c.ANTHROPIC_DIRECT_FORCED_OFF_FLAGS:
            assert flags[name] is False, name
        for name in ("FINANCIAL_DATA_ENABLED", "PREDICTION_MARKETS_ENABLED", "RESOLUTION_SOURCE_ENABLED"):
            assert flags[name] is True, name


class TestDefaultProfileUnchanged:
    def test_default_roster_is_the_openrouter_roster(self) -> None:
        assert os.getenv(c.ROSTER_PROFILE_ENV) in (None, "")
        assert c.ANTHROPIC_DIRECT_AT_IMPORT is False
        assert FORECASTER_MODEL_NAMES == ["gpt-6.1-sol", "claude-opus-5.5", "claude-fable-5.2", "gemini-4-argon"]
        assert all(llm.model.startswith("openrouter/") for llm in FORECASTER_LLMS)
        assert c.PAGE_DIGEST_EXTRACTOR_MODEL == "openrouter/openai/gpt-6-luna"
        assert c.PAGE_DIGEST_EXTRACTOR_EFFORT == "medium"
        assert c.FINANCIAL_CLASSIFIER_MODEL == "openrouter/openai/gpt-6-luna"

    def test_default_flags_follow_the_environment(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv(c.ROSTER_PROFILE_ENV, raising=False)
        for name in c.ANTHROPIC_DIRECT_FORCED_OFF_FLAGS:
            monkeypatch.setenv(name, "true")
            assert c.env_flag_enabled(name) is True

    def test_default_builder_leaves_an_anthropic_slug_on_the_old_path(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv(c.ROSTER_PROFILE_ENV, raising=False)
        monkeypatch.setenv(c.PERSONAL_ANTHROPIC_KEY_ENV, _FAKE_ANT_KEY)
        llm = fo.build_llm_with_openrouter_fallback(
            "anthropic/claude-haiku-5-5", role="parser", reasoning={"effort": "low"}
        )
        assert llm.litellm_kwargs.get("api_key") is None
        assert llm.litellm_kwargs["reasoning"] == {"effort": "low"}


class TestProfileSwitch:
    def test_unknown_profile_fails_shut(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(c.ROSTER_PROFILE_ENV, "anthropic-direct")
        with pytest.raises(ValueError, match="not a known roster profile"):
            c.roster_profile()

    @pytest.mark.parametrize("raw", ["", "default", "  DEFAULT "])
    def test_default_spellings(self, monkeypatch: pytest.MonkeyPatch, raw: str) -> None:
        monkeypatch.setenv(c.ROSTER_PROFILE_ENV, raw)
        assert c.anthropic_direct_profile_active() is False

    def test_forced_off_flags_read_the_profile_at_call_time(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(c.ROSTER_PROFILE_ENV, c.ROSTER_PROFILE_ANTHROPIC_DIRECT)
        monkeypatch.setenv(c.NATIVE_SEARCH_ENABLED_ENV, "true")
        monkeypatch.setenv(c.ASKNEWS_CLIENT_ID_ENV, "x")
        monkeypatch.setenv(c.FINANCIAL_DATA_ENABLED_ENV, "true")
        assert c.env_flag_enabled(c.NATIVE_SEARCH_ENABLED_ENV) is False
        assert c.env_flag_enabled(c.FINANCIAL_DATA_ENABLED_ENV) is True


class TestDirectAnthropicBuilder:
    def test_translates_openrouter_kwargs(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(c.PERSONAL_ANTHROPIC_KEY_ENV, _FAKE_ANT_KEY)
        llm = fo.build_direct_anthropic_llm(
            "anthropic/claude-haiku-5-5",
            role="page_digest_extractor",
            reasoning={"effort": "low"},
            extra_body={"provider": {"require_parameters": True}},
            timeout=30,
        )
        kwargs = llm.litellm_kwargs
        assert kwargs["reasoning_effort"] == "low"
        assert "reasoning" not in kwargs
        assert "extra_body" not in kwargs
        assert kwargs["api_key"] == _FAKE_ANT_KEY
        assert kwargs["metadata"][ROLE_METADATA_KEY] == "page_digest_extractor"

    @pytest.mark.parametrize(
        ("bad", "match"),
        [
            ({"model": "openrouter/anthropic/claude-opus-5.5"}, "expects an anthropic/"),
            ({"reasoning": {"effort": "low", "max_tokens": 10}}, "accepts only reasoning"),
            ({"reasoning": {"effort": "low"}, "reasoning_effort": "low"}, "not both"),
            ({"extra_body": {"provider": {}, "plugins": []}}, "cannot forward extra_body"),
        ],
    )
    def test_rejects_what_it_cannot_translate(self, bad: dict[str, Any], match: str) -> None:
        model = bad.pop("model", "anthropic/claude-haiku-5-5")
        with pytest.raises(ValueError, match=match):
            fo.build_direct_anthropic_llm(model, role="parser", **bad)

    def test_profile_routes_anthropic_slugs_to_the_direct_builder(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(c.ROSTER_PROFILE_ENV, c.ROSTER_PROFILE_ANTHROPIC_DIRECT)
        monkeypatch.setenv(c.PERSONAL_ANTHROPIC_KEY_ENV, _FAKE_ANT_KEY)
        llm = fo.build_llm_with_openrouter_fallback(
            "anthropic/claude-haiku-5-5", role="parser", reasoning={"effort": "low"}
        )
        assert llm.litellm_kwargs["api_key"] == _FAKE_ANT_KEY
        assert llm.litellm_kwargs["reasoning_effort"] == "low"

    @pytest.mark.parametrize(
        ("model", "effort"),
        [
            ("anthropic/claude-opus-5-5", "high"),
            ("anthropic/claude-fable-5-2", "medium"),
            ("anthropic/claude-sonnet-5-5", "high"),
            ("anthropic/claude-haiku-5-5", "low"),
        ],
    )
    async def test_litellm_sends_adaptive_thinking_and_the_effort(
        self, monkeypatch: pytest.MonkeyPatch, bundled_model_map: None, model: str, effort: str
    ) -> None:
        """The request body litellm builds for Anthropic, captured before the transport sends it.

        Runs on the bundled model map (no Fable 5.2) with ``drop_params`` on, as in production
        when litellm's remote map fetch fails: the builder's backfill is what keeps Fable's effort.
        """
        monkeypatch.setattr(litellm, "drop_params", True)  # forecasting-tools sets this on every call
        monkeypatch.setenv(c.PERSONAL_ANTHROPIC_KEY_ENV, _FAKE_ANT_KEY)
        llm = fo.build_direct_anthropic_llm(
            model,
            role="parser",
            reasoning={"effort": effort},
            extra_body={"provider": {"require_parameters": True}},
            temperature=None,
            max_tokens=c.OPENROUTER_OUTPUT_TOKEN_LIMIT,
            allowed_tries=1,
        )
        captured = await invoke_and_capture(monkeypatch, llm)

        body = captured["body"]
        assert captured["url"] == "https://api.anthropic.com/v1/messages"
        assert captured["headers"].get("x-api-key") == _FAKE_ANT_KEY
        assert body["model"] == model.removeprefix(c.ANTHROPIC_DIRECT_PREFIX)
        assert body["output_config"] == {"effort": effort}
        assert body["thinking"]["type"] == "adaptive"
        assert body["max_tokens"] == c.OPENROUTER_OUTPUT_TOKEN_LIMIT
        for forbidden in ("reasoning", "extra_body", "provider", "temperature", "top_p"):
            assert forbidden not in body

    async def test_structured_output_rides_with_its_beta_header(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """litellm sends a schema as the deprecated top-level ``output_format``, which the API accepts
        only with the ``structured-outputs-2025-11-13`` beta header. Pin both, so a litellm upgrade
        that drops the header (a 400 on every parser and page-digest call) fails here first."""

        class Schema(BaseModel):
            passages: list[str]

        monkeypatch.setenv(c.PERSONAL_ANTHROPIC_KEY_ENV, _FAKE_ANT_KEY)
        llm = fo.build_direct_anthropic_llm(
            c.ANTHROPIC_DIRECT_UTILITY_MODEL,
            role="page_digest_extractor",
            reasoning={"effort": "low"},
            response_format=Schema,
            allowed_tries=1,
        )
        captured = await invoke_and_capture(monkeypatch, llm)

        body = captured["body"]
        schema_param = body.get("output_format") or body["output_config"]["format"]
        assert schema_param["type"] == "json_schema"
        assert schema_param["schema"]["additionalProperties"] is False
        if "output_format" in body:
            assert "structured-outputs-2025-11-13" in captured["headers"].get("anthropic-beta", "")


@pytest.fixture
def bundled_model_map() -> Iterator[None]:
    """litellm's price map as the pinned version bundles it: no Fable 5.2 entry.

    The map litellm fetches at import does carry it, so whether a developer's process has the
    entry depends on that fetch. Removing it puts every test on the worse case; the original
    entry (or its absence) is restored afterwards, since registration mutates litellm's globals.
    """
    saved = litellm.model_cost.pop(FABLE_BARE_MODEL, None)
    yield
    litellm.model_cost.pop(FABLE_BARE_MODEL, None)
    if saved is not None:
        litellm.model_cost[FABLE_BARE_MODEL] = saved


class TestModelMapBackfill:
    async def test_the_locked_litellm_keeps_fables_effort_even_without_the_backfill(
        self, monkeypatch: pytest.MonkeyPatch, bundled_model_map: None
    ) -> None:
        """The original hazard (a model missing from the map losing its effort under ``drop_params``)
        no longer reproduces with the locked litellm: CI on 2026-12-04 saw ``output_config`` sent
        without the backfill. The backfill stays for its prices (the spend ledger reads them) and in
        case a later litellm regresses; if this starts failing, the backfill is load-bearing again."""
        monkeypatch.setattr(litellm, "drop_params", True)
        llm = GeneralLlm(
            model="anthropic/claude-fable-5-2", api_key=_FAKE_ANT_KEY, reasoning_effort="low", allowed_tries=1
        )
        captured = await invoke_and_capture(monkeypatch, llm)
        assert captured["body"]["output_config"]["effort"] == "low"

    def test_backfill_registers_fable_with_its_own_prices(self, bundled_model_map: None) -> None:
        assert fo.ensure_direct_anthropic_model_map("anthropic/claude-fable-5-2") is True
        entry = litellm.model_cost[FABLE_BARE_MODEL]
        assert entry["supports_output_config"] is True
        assert entry["litellm_provider"] == "anthropic"
        assert entry["input_cost_per_token"] == pytest.approx(8e-06)
        assert entry["output_cost_per_token"] == pytest.approx(4e-05)
        # Registered once: the second call finds the entry and leaves it alone.
        assert fo.ensure_direct_anthropic_model_map("anthropic/claude-fable-5-2") is False

    @pytest.mark.parametrize("model", ["anthropic/claude-opus-5-5", "anthropic/claude-not-a-model"])
    def test_backfill_leaves_known_and_unlisted_models_alone(self, model: str) -> None:
        before = litellm.model_cost.get(model.removeprefix(c.ANTHROPIC_DIRECT_PREFIX))
        assert fo.ensure_direct_anthropic_model_map(model) is False
        assert litellm.model_cost.get(model.removeprefix(c.ANTHROPIC_DIRECT_PREFIX)) == before

    def test_backfill_templates_are_models_the_bundled_map_carries(self) -> None:
        for bare, (template, prices) in c.ANTHROPIC_DIRECT_MODEL_MAP_BACKFILL.items():
            assert litellm.model_cost[template]["supports_output_config"] is True, (bare, template)
            assert {"input_cost_per_token", "output_cost_per_token"} <= set(prices)


class TestFableEffortOverride:
    def test_default_is_the_roster_table(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv(c.ANTHROPIC_DIRECT_FABLE_EFFORT_ENV, raising=False)
        assert anthropic_direct_forecaster_efforts() == ANTHROPIC_DIRECT_FORECASTER_EFFORTS
        assert ANTHROPIC_DIRECT_FORECASTER_EFFORTS["anthropic/claude-fable-5-2"] == "low"

    @pytest.mark.parametrize("raw", ["medium", " HIGH "])
    def test_override_changes_only_fable(self, monkeypatch: pytest.MonkeyPatch, raw: str) -> None:
        monkeypatch.setenv(c.ANTHROPIC_DIRECT_FABLE_EFFORT_ENV, raw)
        efforts = anthropic_direct_forecaster_efforts()
        assert efforts["anthropic/claude-fable-5-2"] == raw.strip().lower()
        assert efforts["anthropic/claude-opus-5-5"] == "high"
        assert efforts["anthropic/claude-sonnet-5-5"] == "high"
        assert list(efforts) == list(ANTHROPIC_DIRECT_FORECASTER_EFFORTS)  # roster order is the comment order

    def test_malformed_override_fails_shut(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(c.ANTHROPIC_DIRECT_FABLE_EFFORT_ENV, "extreme")
        with pytest.raises(ValueError, match=c.ANTHROPIC_DIRECT_FABLE_EFFORT_ENV):
            anthropic_direct_forecaster_efforts()


class TestForecasterRole:
    @pytest.mark.parametrize(
        ("model", "expected"),
        [
            ("anthropic/claude-opus-5-5", "forecaster:anthropic"),
            ("anthropic/claude-fable-5-2", "forecaster:anthropic_fable"),
            ("anthropic/claude-sonnet-5-5", "forecaster:anthropic_sonnet"),
        ],
    )
    def test_direct_slugs(self, model: str, expected: str) -> None:
        assert forecaster_role(model) == expected


class TestCliGuards:
    @staticmethod
    def _profile_llms(monkeypatch: pytest.MonkeyPatch, *extra_forecasters: str) -> None:
        """Give cli the profile's own models. In this process (no profile at import) its module-level
        roster is the OpenRouter one, whose slugs are never in litellm's Anthropic map, so the
        effort warning would fire for them whatever the map held."""

        def _llm(model: str) -> GeneralLlm:
            return fo.build_direct_anthropic_llm(model, reasoning={"effort": "low"}, allowed_tries=1)

        roster = [*ANTHROPIC_DIRECT_FORECASTER_EFFORTS, *extra_forecasters]
        monkeypatch.setenv(c.PERSONAL_ANTHROPIC_KEY_ENV, _FAKE_ANT_KEY)
        monkeypatch.delenv(c.ANTHROPIC_SEARCH_ENABLED_ENV, raising=False)
        monkeypatch.setattr(cli, "FORECASTER_LLMS", [_llm(model) for model in roster])
        monkeypatch.setattr(cli, "PARSER_LLM", _llm(c.ANTHROPIC_DIRECT_UTILITY_MODEL))
        monkeypatch.setattr(cli, "SUMMARIZER_LLM", _llm(c.ANTHROPIC_DIRECT_SUMMARIZER_MODEL))

    def test_the_profiles_own_roster_raises_no_effort_warning(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, bundled_model_map: None
    ) -> None:
        # Starting from the bundled map (no Fable 5.2): building the roster backfills it, and every
        # other profile model is in the map, so a healthy profile starts quietly.
        self._profile_llms(monkeypatch)
        with caplog.at_level("WARNING", logger=cli.logger.name):
            cli._assert_anthropic_direct_ready()
        assert "DROPS their configured effort" not in caplog.text

    def test_profile_warns_when_litellm_would_drop_an_effort(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, bundled_model_map: None
    ) -> None:
        # A roster edit adds a model that litellm's map does not know and the backfill does not
        # cover: litellm would drop its effort silently, so the startup check names it, and only it.
        unknown = "anthropic/claude-not-a-model"
        self._profile_llms(monkeypatch, unknown)
        with caplog.at_level("WARNING", logger=cli.logger.name):
            cli._assert_anthropic_direct_ready()
        (warning,) = [r.getMessage() for r in caplog.records if "DROPS their configured effort" in r.getMessage()]
        assert f"['{unknown}']" in warning

    def test_malformed_search_override_stops_the_run_at_startup(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(c.ROSTER_PROFILE_ENV, c.ROSTER_PROFILE_ANTHROPIC_DIRECT)
        monkeypatch.setenv(c.PERSONAL_ANTHROPIC_KEY_ENV, _FAKE_ANT_KEY)
        monkeypatch.setenv(c.ANTHROPIC_SEARCH_ENABLED_ENV, "true")
        monkeypatch.setenv(c.ANTHROPIC_SEARCH_MAX_USES_ENV, "plenty")
        with pytest.raises(ValueError, match=c.ANTHROPIC_SEARCH_MAX_USES_ENV):
            cli._assert_anthropic_direct_ready()
        monkeypatch.setenv(c.ANTHROPIC_SEARCH_ENABLED_ENV, "false")
        cli._assert_anthropic_direct_ready()  # the override is only read when the search is on

    def test_profile_without_anthropic_key_fails_shut(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv(c.PERSONAL_ANTHROPIC_KEY_ENV, raising=False)
        with pytest.raises(RuntimeError, match="PERSONAL_ANT_KEY"):
            cli._assert_anthropic_direct_ready()

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [("", {}), ("3", {"max_questions_per_run": 3}), (" Unlimited ", {"max_questions_per_run": None})],
    )
    def test_max_questions_per_run(self, monkeypatch: pytest.MonkeyPatch, raw: str, expected: dict) -> None:
        monkeypatch.setenv(c.MAX_QUESTIONS_PER_RUN_ENV, raw)
        assert cli._max_questions_per_run_kwargs() == expected

    @pytest.mark.parametrize("raw", ["0", "-2", "three", "2.5"])
    def test_malformed_question_cap_fails_shut(self, monkeypatch: pytest.MonkeyPatch, raw: str) -> None:
        monkeypatch.setenv(c.MAX_QUESTIONS_PER_RUN_ENV, raw)
        with pytest.raises(ValueError, match=c.MAX_QUESTIONS_PER_RUN_ENV):
            cli._max_questions_per_run_kwargs()

    def test_question_cap_reaches_the_forecaster(self) -> None:
        assert "max_questions_per_run" in inspect.signature(TemplateForecaster.__init__).parameters
