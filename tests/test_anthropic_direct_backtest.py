"""The profile-aware backtest path (docs/anthropic_profile.md "Validating it", step 3).

``backtest.py`` scores single-forecaster arms on resolved questions. Under
``ROSTER_PROFILE=anthropic_direct`` the arms are that roster's members, each at its roster effort,
plus Fable one effort level up, and the leakage screen runs on the Anthropic API, so the whole
run needs no OpenRouter key. Everything here builds objects only; no call is made.
"""

from __future__ import annotations

from typing import Any, cast

import pytest
from forecasting_tools import GeneralLlm

from metaculus_bot import constants as c
from metaculus_bot.backtest import leakage
from metaculus_bot.benchmark import bot_factory
from metaculus_bot.credit_telemetry import DIRECT_KEY_ALIAS, KEY_ALIAS_METADATA_KEY, ROLE_METADATA_KEY
from metaculus_bot.llm_configs import ANTHROPIC_DIRECT_BACKTEST_ARMS, ANTHROPIC_DIRECT_FORECASTER_EFFORTS
from tests.anthropic_direct_fakes import FAKE_ANT_KEY

_ARM_NAMES = ["claude-opus-5-5@high", "claude-fable-5-2@low", "claude-sonnet-5-5@high", "claude-fable-5-2@medium"]


@pytest.fixture
def profile(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(c.ROSTER_PROFILE_ENV, c.ROSTER_PROFILE_ANTHROPIC_DIRECT)
    monkeypatch.setenv(c.PERSONAL_ANTHROPIC_KEY_ENV, FAKE_ANT_KEY)
    monkeypatch.delenv(c.ANTHROPIC_DIRECT_FABLE_EFFORT_ENV, raising=False)


def _forecasters() -> dict[str, GeneralLlm]:
    return {str(spec["name"]): cast(GeneralLlm, spec["forecaster"]) for spec in bot_factory.individual_model_specs()}


class TestArms:
    def test_one_arm_per_roster_member_plus_fable_one_level_up(self, profile: None) -> None:
        assert list(_forecasters()) == _ARM_NAMES
        assert ANTHROPIC_DIRECT_BACKTEST_ARMS[:3] == tuple(ANTHROPIC_DIRECT_FORECASTER_EFFORTS.items())

    def test_each_arm_is_the_live_member_on_the_anthropic_api(self, profile: None) -> None:
        for name, llm in _forecasters().items():
            model, effort = name.split("@")
            assert llm.model == f"{c.ANTHROPIC_DIRECT_PREFIX}{model}"
            assert llm.litellm_kwargs["reasoning_effort"] == effort
            assert llm.litellm_kwargs["api_key"] == FAKE_ANT_KEY
            metadata = llm.litellm_kwargs["metadata"]
            assert metadata[KEY_ALIAS_METADATA_KEY] == DIRECT_KEY_ALIAS
            assert metadata[ROLE_METADATA_KEY].startswith("forecaster:anthropic")

    def test_the_two_fable_arms_differ_only_in_effort(self, profile: None) -> None:
        forecasters = _forecasters()
        low, medium = forecasters["claude-fable-5-2@low"], forecasters["claude-fable-5-2@medium"]
        differing = {key for key in low.litellm_kwargs if low.litellm_kwargs[key] != medium.litellm_kwargs.get(key)}
        assert differing == {"reasoning_effort"}

    def test_the_live_effort_override_does_not_move_the_arms(
        self, profile: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The comparison is low against medium whatever the workflow currently runs Fable at.
        monkeypatch.setenv(c.ANTHROPIC_DIRECT_FABLE_EFFORT_ENV, "high")
        assert list(_forecasters()) == _ARM_NAMES

    def test_the_arms_become_benchmark_bots_that_cannot_publish(self, profile: None) -> None:
        bots = bot_factory.create_individual_bots(
            cast("Any", bot_factory.individual_model_specs()),
            bot_factory.DEFAULT_HELPER_LLMS,
            bot_factory.BENCHMARK_BOT_CONFIG,
            batch_size=2,
            research_cache={},
        )
        assert [bot.name for bot in bots] == _ARM_NAMES
        assert all(bot.is_benchmarking for bot in bots)
        assert not any(bot.publish_reports_to_metaculus for bot in bots)
        assert all(len(bot._forecaster_llms) == 1 for bot in bots)

    def test_the_default_roster_keeps_the_catalog_arms(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv(c.ROSTER_PROFILE_ENV, raising=False)
        assert bot_factory.individual_model_specs() is bot_factory.INDIVIDUAL_MODEL_SPECS


class TestLeakageDetector:
    def test_the_profile_screens_on_the_anthropic_api(self, profile: None) -> None:
        detector = leakage.build_leakage_detector_llm()
        assert detector.model == c.ANTHROPIC_DIRECT_LEAKAGE_DETECTOR_MODEL
        assert detector.model.startswith(c.ANTHROPIC_DIRECT_PREFIX)
        assert detector.litellm_kwargs["reasoning_effort"] == c.LEAKAGE_DETECTOR_EFFORT
        assert detector.litellm_kwargs["api_key"] == FAKE_ANT_KEY
        assert detector.litellm_kwargs["metadata"][ROLE_METADATA_KEY] == "leakage_detector"

    def test_the_default_roster_keeps_its_openrouter_detector(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv(c.ROSTER_PROFILE_ENV, raising=False)
        detector = leakage.build_leakage_detector_llm()
        assert detector.model == c.LEAKAGE_DETECTOR_MODEL
        assert detector.litellm_kwargs["reasoning"] == {"effort": "high"}
