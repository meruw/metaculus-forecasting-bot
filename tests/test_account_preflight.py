"""The anthropic_direct account preflight (docs/anthropic_profile.md "Attempt memory").

One minimal call before a run starts any question. Exhausted credits or a revoked key stop the
run there, before it spends AskNews quota on forecasts that cannot be made; anything else lets
the run proceed. Each test drives the real probe through litellm's real error mapping: an HTTP
status and the Anthropic error envelope go in, and only the transport is replaced.
"""

from __future__ import annotations

from typing import Any

import litellm
import pytest

from metaculus_bot import account_preflight
from metaculus_bot import constants as c
from metaculus_bot.account_preflight import AnthropicAccountBlockedError, account_block_reason
from tests.anthropic_direct_fakes import FAKE_ANT_KEY, anthropic_error_body, script_anthropic_responses

_OK_BODY: dict[str, Any] = {
    "id": "msg_offline_fake",
    "type": "message",
    "role": "assistant",
    "model": "claude-haiku-5-5",
    "content": [{"type": "text", "text": "OK"}],
    "stop_reason": "end_turn",
    "stop_sequence": None,
    "usage": {"input_tokens": 12, "output_tokens": 3},
}

# The API's own wording for the two billing blocks, both HTTP 400 invalid_request_error.
_CREDITS_EXHAUSTED = (
    "Your credit balance is too low to access the Anthropic API. "
    "Please go to Plans & Billing to upgrade or purchase credits."
)
_USAGE_LIMIT = "You have reached your specified API usage limits. You will regain access on 2026-12-01 at 00:00 UTC."


@pytest.fixture(autouse=True)
def profile_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(c.ROSTER_PROFILE_ENV, c.ROSTER_PROFILE_ANTHROPIC_DIRECT)
    monkeypatch.setenv(c.PERSONAL_ANTHROPIC_KEY_ENV, FAKE_ANT_KEY)


class TestTheProbe:
    async def test_a_working_account_passes_on_one_small_cheap_request(self, monkeypatch: pytest.MonkeyPatch) -> None:
        seen = script_anthropic_responses(monkeypatch, [(200, _OK_BODY)])

        assert await account_preflight.probe_anthropic_account() is None
        await account_preflight.assert_anthropic_account_usable()

        assert len(seen) == 2
        body = seen[0]
        assert body["model"] == c.ANTHROPIC_DIRECT_UTILITY_MODEL.removeprefix(c.ANTHROPIC_DIRECT_PREFIX)
        assert body["max_tokens"] == c.ANTHROPIC_ACCOUNT_PREFLIGHT_MAX_TOKENS
        assert "tools" not in body

    @pytest.mark.parametrize(
        ("status", "error_type", "message", "expected"),
        [
            (401, "authentication_error", "invalid x-api-key", "status=401"),
            (
                403,
                "permission_error",
                "Your API key does not have permission to use the specified resource.",
                "status=403",
            ),
            (400, "invalid_request_error", _CREDITS_EXHAUSTED, "credit balance is too low"),
            (400, "invalid_request_error", _USAGE_LIMIT, "api usage limits"),
        ],
    )
    async def test_a_blocked_account_stops_the_run(
        self, monkeypatch: pytest.MonkeyPatch, status: int, error_type: str, message: str, expected: str
    ) -> None:
        seen = script_anthropic_responses(monkeypatch, [(status, anthropic_error_body(error_type, message))])

        with pytest.raises(AnthropicAccountBlockedError, match="no question was started"):
            await account_preflight.assert_anthropic_account_usable()

        assert len(seen) == 1, "the probe is one call, never retried"
        assert expected in (await account_preflight.probe_anthropic_account() or "")

    @pytest.mark.parametrize(
        ("status", "error_type", "message"),
        [
            (429, "rate_limit_error", "This request would exceed your rate limit."),
            (529, "overloaded_error", "Overloaded"),
            (500, "api_error", "Internal server error"),
            (400, "invalid_request_error", "max_tokens: must be greater than thinking budget"),
        ],
    )
    async def test_any_other_failure_lets_the_run_proceed(
        self, monkeypatch: pytest.MonkeyPatch, status: int, error_type: str, message: str
    ) -> None:
        # None of these says anything about the account, and the real calls have their own retries.
        script_anthropic_responses(monkeypatch, [(status, anthropic_error_body(error_type, message))])

        await account_preflight.assert_anthropic_account_usable()

    async def test_a_hung_probe_lets_the_run_proceed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        class _Hung:
            async def invoke(self, _prompt: str) -> str:
                raise TimeoutError

        monkeypatch.setattr(account_preflight, "build_direct_anthropic_llm", lambda *_a, **_k: _Hung())

        await account_preflight.assert_anthropic_account_usable()


class TestClassification:
    def test_a_non_llm_error_mentioning_credits_is_not_a_block(self) -> None:
        assert account_block_reason(RuntimeError("credit balance is too low")) is None
        assert account_block_reason(ValueError("billing")) is None

    def test_typed_auth_errors_are_blocks_whatever_their_status(self) -> None:
        error = litellm.exceptions.AuthenticationError("bad key", llm_provider="anthropic", model="m")
        assert account_block_reason(error) is not None

    def test_a_plain_bad_request_is_not_a_block(self) -> None:
        error = litellm.exceptions.BadRequestError("tools.0: unknown tool type", model="m", llm_provider="anthropic")
        assert account_block_reason(error) is None
