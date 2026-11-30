"""One near-free Anthropic call before any research: is the account able to pay for this run?

Under ``ROSTER_PROFILE=anthropic_direct`` every LLM role bills one Console key with no card
behind it. When the credits are gone, or the key is revoked, every forecaster call fails, but
only after the run has fetched AskNews (a metered quota) and the other research for each open
question, and it does so again on every later run. This probe is one minimal call on the
profile's cheapest model, made only when a run has questions to forecast and before it starts
any of them. An authentication, permission, billing or usage-limit answer stops the run there,
red, with nothing spent.

Anything else lets the run proceed: a timeout, an overloaded API or an empty reply says nothing
about the account, and the real calls have their own retries. So the probe can stop a run that
could not have published, and can never stop one that could.
"""

from __future__ import annotations

import asyncio
import logging

import litellm.exceptions

from metaculus_bot.constants import (
    ANTHROPIC_ACCOUNT_BLOCK_MESSAGE_MARKERS,
    ANTHROPIC_ACCOUNT_BLOCK_STATUS_CODES,
    ANTHROPIC_ACCOUNT_PREFLIGHT_MAX_TOKENS,
    ANTHROPIC_ACCOUNT_PREFLIGHT_TIMEOUT_SECONDS,
    ANTHROPIC_DIRECT_UTILITY_EFFORT,
    ANTHROPIC_DIRECT_UTILITY_MODEL,
)
from metaculus_bot.fallback_openrouter import build_direct_anthropic_llm
from metaculus_bot.llm_retry import llm_status_code

logger = logging.getLogger(__name__)

_PROBE_PROMPT: str = "Reply with the single word OK."


class AnthropicAccountBlockedError(RuntimeError):
    """The Anthropic account cannot be billed right now; no question was started."""


def account_block_reason(exc: BaseException) -> str | None:
    """A short reason when ``exc`` says the ACCOUNT is blocked, None for any other failure.

    A revoked or wrong key is a 401, a key without access a 403, and exhausted credits or a
    reached usage limit arrive as a 400 whose message names the cause. The message check is
    scoped to LLM API errors, so an unrelated exception mentioning credits is never read as one.
    """
    status = llm_status_code(exc)
    if status in ANTHROPIC_ACCOUNT_BLOCK_STATUS_CODES or isinstance(
        exc, (litellm.exceptions.AuthenticationError, litellm.exceptions.PermissionDeniedError)
    ):
        return f"{type(exc).__name__} status={status}"
    if status is None:
        return None
    message = str(exc).lower()
    for marker in ANTHROPIC_ACCOUNT_BLOCK_MESSAGE_MARKERS:
        if marker in message:
            return f"{type(exc).__name__} status={status} ({marker})"
    return None


async def probe_anthropic_account() -> str | None:
    """Make the one probe call. Returns why the account is blocked, or None when it is not known to be."""
    llm = build_direct_anthropic_llm(
        ANTHROPIC_DIRECT_UTILITY_MODEL,
        role="account_preflight",
        temperature=None,
        max_tokens=ANTHROPIC_ACCOUNT_PREFLIGHT_MAX_TOKENS,
        timeout=ANTHROPIC_ACCOUNT_PREFLIGHT_TIMEOUT_SECONDS,
        allowed_tries=1,
        reasoning={"effort": ANTHROPIC_DIRECT_UTILITY_EFFORT},
    )
    try:
        await asyncio.wait_for(llm.invoke(_PROBE_PROMPT), timeout=ANTHROPIC_ACCOUNT_PREFLIGHT_TIMEOUT_SECONDS)
    except Exception as exc:  # noqa: BLE001  # HARNESS-SCAN-EXEMPT-broad-except  # classified below: a block stops the run, anything else is not this probe's business
        reason = account_block_reason(exc)
        if reason is None:
            logger.info("ANTHROPIC_ACCOUNT_PREFLIGHT: inconclusive (%s); proceeding", type(exc).__name__)
        return reason
    return None


async def assert_anthropic_account_usable() -> None:
    """Raise ``AnthropicAccountBlockedError`` when the probe says the account cannot be billed."""
    reason = await probe_anthropic_account()
    if reason is None:
        return
    logger.error(
        "ANTHROPIC_ACCOUNT_BLOCKED: reason=%s; stopping before any research or forecast. Check the credit "
        "balance and the API key in the Anthropic Console (docs/anthropic_profile.md).",
        reason,
    )
    raise AnthropicAccountBlockedError(f"The Anthropic account cannot be billed ({reason}); no question was started.")
