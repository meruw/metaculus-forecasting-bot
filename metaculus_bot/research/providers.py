"""Research provider strategy abstraction.

`choose_provider_with_name` returns an async callable (and its name) that, given
a `MetaculusQuestion`, returns formatted research.  The selection is governed
by environment variables so the logic lives in one place instead of being in
`TemplateForecaster.run_research`.

Providers receive the full question (not just the text) so they can use
auxiliary fields like `id_of_question` for caching, `resolution_criteria` for
keyword extraction, and `scheduled_resolution_time` for backtest-leakage
defenses (see `prediction_market_provider.py`).
"""

import asyncio
import logging
import os
import re
import time
from collections.abc import Awaitable, Callable
from typing import Any, TypedDict
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from forecasting_tools import GeneralLlm
from forecasting_tools.data_models.questions import MetaculusQuestion

from metaculus_bot.constants import (
    ANTHROPIC_SEARCH_DEFAULT_MODEL,
    ANTHROPIC_SEARCH_EFFORT,
    ANTHROPIC_SEARCH_MAX_USES_DEFAULT,
    ANTHROPIC_SEARCH_MAX_USES_ENV,
    ANTHROPIC_SEARCH_MIN_ANSWER_CHARS,
    ANTHROPIC_SEARCH_MIN_UNCITED_ANSWER_CHARS,
    ANTHROPIC_SEARCH_MODEL_ENV,
    ANTHROPIC_SEARCH_RETRY_BACKOFFS,
    ANTHROPIC_SEARCH_TOOL_BASIC,
    ANTHROPIC_SEARCH_TOOL_DYNAMIC,
    ANTHROPIC_SEARCH_TOOL_VERSION_ENV,
    ANTHROPIC_SEARCH_TOOL_VERSIONS,
    ANTHROPIC_SEARCH_UNCITED_SOURCES_HEADER,
    ASKNEWS_API_KEY_ENV,
    ASKNEWS_BACKOFF_SECS,
    ASKNEWS_CLIENT_ID_ENV,
    ASKNEWS_MAX_CONCURRENCY,
    ASKNEWS_MAX_RPS,
    ASKNEWS_MAX_TRIES,
    ASKNEWS_SECRET_ENV,
    ASKNEWS_WALL_TIMEOUT,
    NATIVE_SEARCH_CONTEXT_SIZE,
    NATIVE_SEARCH_DEFAULT_MODEL,
    NATIVE_SEARCH_MAX_RESULTS,
    NATIVE_SEARCH_MAX_TOKENS,
    NATIVE_SEARCH_MODEL_ENV,
    NATIVE_SEARCH_REASONING_EFFORT_DEFAULT,
    NATIVE_SEARCH_REASONING_EFFORT_ENV,
    NATIVE_SEARCH_TIMEOUT,
    NATIVE_SEARCH_VERBOSITY_DEFAULT,
    NATIVE_SEARCH_VERBOSITY_ENV,
    RESEARCH_PROVIDER_ENV,
)
from metaculus_bot.fallback_openrouter import build_direct_anthropic_llm, build_llm_with_openrouter_fallback
from metaculus_bot.llm_retry import (
    DEFAULT_TRANSIENT_BACKOFFS,
    invoke_with_transient_retry,
    is_transient_or_rate_limited,
)
from metaculus_bot.prompts import web_research_prompt
from metaculus_bot.research.provider_diagnostics import record_provider_detail
from metaculus_bot.research.raw_log import record_raw_research

ResearchCallable = Callable[[MetaculusQuestion], Awaitable[str]]
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Concrete provider helpers
# ---------------------------------------------------------------------------


_ASKNEWS_GLOBAL_SEMAPHORE: asyncio.Semaphore | None = None
_ASKNEWS_RATE_LOCK: asyncio.Lock | None = None
_ASKNEWS_LAST_CALL_TS: float = 0.0


def _get_asknews_rate_lock() -> asyncio.Lock:
    """Get-or-create the process-wide lock guarding the AskNews RPS gate.

    Lazy purely for consistency with ``get_asknews_semaphore`` below, which owns the
    identical lifecycle for the same provider; an import-time primitive is also the
    shape that can bind to a loop that later dies. A latent-shape cleanup rather than
    a fix for an observed failure, and deliberately unpaired with a staleness check:
    see docs/research.md "AskNews dual-phase search".
    """
    global _ASKNEWS_RATE_LOCK  # noqa: PLW0603  # sole lazy-init of the process-wide AskNews lock; see docstring
    if _ASKNEWS_RATE_LOCK is None:
        _ASKNEWS_RATE_LOCK = asyncio.Lock()
    return _ASKNEWS_RATE_LOCK


async def _asknews_rate_gate() -> None:
    global _ASKNEWS_LAST_CALL_TS  # noqa: PLW0603  # process-wide AskNews RPS clock, shared by the provider and agentic tools
    if ASKNEWS_MAX_RPS <= 0:
        return
    min_interval = 1.0 / ASKNEWS_MAX_RPS
    async with _get_asknews_rate_lock():
        now = time.monotonic()
        wait = _ASKNEWS_LAST_CALL_TS + min_interval - now
        if wait > 0:
            await asyncio.sleep(wait)
            now = time.monotonic()
        _ASKNEWS_LAST_CALL_TS = now


async def asknews_rate_gate() -> None:
    """Public seam for the process-wide AskNews RPS gate.

    Delegates at call time so tests that monkeypatch ``_asknews_rate_gate``
    keep intercepting calls routed through this public name (used by
    ``research.agentic.tools``).
    """
    await _asknews_rate_gate()


class AsknewsAuth(TypedDict, total=False):
    """The AskNews SDK credential keyword arguments: ``api_key`` alone, or the client pair."""

    api_key: str
    client_id: str
    client_secret: str


def asknews_auth_kwargs() -> AsknewsAuth | None:
    """AskNews SDK credentials from the environment, or None when AskNews is not configured.

    ``ASKNEWS_API_KEY`` (the single key newer accounts receive) wins over the older
    ``ASKNEWS_CLIENT_ID`` + ``ASKNEWS_SECRET`` pair; a half-set pair counts as not configured.
    """
    api_key = os.getenv(ASKNEWS_API_KEY_ENV)
    if api_key:
        return {"api_key": api_key}
    client_id = os.getenv(ASKNEWS_CLIENT_ID_ENV)
    secret = os.getenv(ASKNEWS_SECRET_ENV)
    if client_id and secret:
        return {"client_id": client_id, "client_secret": secret}
    return None


def asknews_auth_label(auth: AsknewsAuth) -> str:
    """A log-safe description of ``auth``: never the secret, at most a client-id prefix."""
    if "api_key" in auth:
        return "api_key"
    return f"client_id={auth.get('client_id', '')[:8]}..."  # HARNESS-SCAN-EXEMPT-subsampling: a log-line preview, not a data reduction


def get_asknews_semaphore() -> asyncio.Semaphore:
    """Get-or-create the single process-wide AskNews concurrency semaphore.

    Owns the only lazy-init of ``_ASKNEWS_GLOBAL_SEMAPHORE`` so every AskNews
    caller (the two-phase provider here and ``research.agentic.tools``)
    contends on the same throttle.
    """
    global _ASKNEWS_GLOBAL_SEMAPHORE  # noqa: PLW0603  # sole lazy-init of the process-wide AskNews semaphore; see docstring
    if _ASKNEWS_GLOBAL_SEMAPHORE is None:
        _ASKNEWS_GLOBAL_SEMAPHORE = asyncio.Semaphore(max(1, int(ASKNEWS_MAX_CONCURRENCY)))
    return _ASKNEWS_GLOBAL_SEMAPHORE


def is_asknews_subscription_error(exc: BaseException) -> bool:
    """True iff exc is AskNews's 403011 subscription-inactive signature.

    Narrow match (class name AND inner message) so a generic "403 Forbidden"
    from an unrelated provider isn't silenced. SDK raises ForbiddenError with
    code 403011 or "subscription is not currently active" when billing lapses.
    """
    msg = str(exc).lower()
    return "forbiddenerror" in type(exc).__name__.lower() and (
        "403011" in msg or "subscription is not currently active" in msg
    )


# Per-phase AskNews search parameters: (log label, SDK strategy, n_articles).
_ASKNEWS_PHASES: dict[str, tuple[str, str, int]] = {
    "hot": ("HOT", "latest news", 6),
    "historical": ("HIST", "news knowledge", 10),
}

# A fixed wait before each phase on top of the RPS gate, because the vendor 429s anyway.
_ASKNEWS_PHASE_WAIT_SEC = 10.1


def _is_asknews_retryable(err: Exception) -> bool:
    """True iff err is one of AskNews's known-transient rate or concurrency errors.

    Matched on the message rather than on a status code, unlike the LLM paths that read
    ``llm_status_code``, because the AskNews SDK raises its own error classes and never
    subclasses ``openai.APIError``: see docs/research.md "AskNews dual-phase search".
    """
    msg = str(err).lower()
    return ("429" in msg) or ("rate limit" in msg) or ("concurrency limit" in msg)


async def _asknews_phase(
    sdk: Any,
    question_text: str,
    *,
    phase: str,
    tries: int,
    backoff: float,
    qid: int | None,
) -> tuple[Any, int]:
    """Run one AskNews search phase with its own retry loop; returns ``(articles, attempts_used)``.

    ``attempts_used`` is what lets the HISTORICAL phase spend only the budget HOT
    left over, so a phase that burned retries can't double the wall-clock cost.
    Only transient rate/concurrency errors are retried; anything else raises
    immediately, and an exhausted ladder re-raises the last error.
    """
    label, strategy, n_articles = _ASKNEWS_PHASES[phase]
    last_exc: Exception | None = None
    attempt_used = 0
    for attempt in range(1, tries + 1):
        attempt_used = attempt
        try:
            if phase == "historical":
                logger.info(
                    f"AskNews {label} attempt {attempt}/{tries}: Passing rate gate before historical news call..."
                )
                await _asknews_rate_gate()
                logger.info(f"AskNews {label} attempt {attempt}/{tries}: Calling historical news...")
            else:
                logger.info(f"AskNews {label} attempt {attempt}/{tries}: Calling latest news...")
                await _asknews_rate_gate()
            response = await sdk.news.search_news(
                query=question_text,
                n_articles=n_articles,
                return_type="both",
                strategy=strategy,
            )
            articles = response.as_dicts
            record_raw_research(qid=qid, provider="asknews", phase=phase, payload=articles)
            return articles, attempt_used
        except Exception as e:  # HARNESS-SCAN-EXEMPT-broad-except  # retry-then-reraise: non-retryable and exhausted ladder both re-raise below
            last_exc = e
            if not _is_asknews_retryable(e):
                raise
            if attempt < tries:
                sleep_for = backoff * (10 + 3**attempt)
                await asyncio.sleep(sleep_for)
            else:
                assert last_exc is not None
                raise last_exc  # noqa: B904  # re-raises the exception being handled; `from` would self-reference
    raise AssertionError("unreachable: the retry ladder either returns or raises")


def _asknews_provider() -> ResearchCallable:
    get_asknews_semaphore()

    async def _fetch(question: MetaculusQuestion) -> str:
        """Fetch AskNews research for one question under a hard wall-clock cap.

        The inner retry ladder fails fast on non-retryable errors but leaves a genuine
        network hang (connect stall, DNS hang, an unclosed stream) unbounded, so the cap
        is what stops a stuck AskNews call holding the whole research phase hostage.
        """
        return await asyncio.wait_for(
            _fetch_impl(question.question_text, qid=getattr(question, "id_of_question", None)),
            timeout=ASKNEWS_WALL_TIMEOUT,
        )

    async def _fetch_impl(question_text: str, *, qid: int | None = None) -> str:
        assert _ASKNEWS_GLOBAL_SEMAPHORE is not None
        tries = max(1, int(ASKNEWS_MAX_TRIES))
        backoff = float(ASKNEWS_BACKOFF_SECS)

        async with _ASKNEWS_GLOBAL_SEMAPHORE:
            from asknews_sdk import (  # noqa: PLC0415  # late import: tests patch asknews_sdk.AsyncAskNewsSDK at source
                AsyncAskNewsSDK,
            )

            auth = asknews_auth_kwargs()
            if auth is None:
                raise ValueError("Set ASKNEWS_API_KEY, or both ASKNEWS_CLIENT_ID and ASKNEWS_SECRET, to use AskNews")

            logger.info(f"AskNews: Using custom integration, auth={asknews_auth_label(auth)}")

            async with AsyncAskNewsSDK(**auth, scopes={"news"}) as sdk:
                logger.info(f"AskNews: Waiting {_ASKNEWS_PHASE_WAIT_SEC}s before hot news call...")
                await asyncio.sleep(_ASKNEWS_PHASE_WAIT_SEC)
                hot_articles, hot_attempt_used = await _asknews_phase(
                    sdk, question_text, phase="hot", tries=tries, backoff=backoff, qid=qid
                )
                assert hot_articles is not None

                logger.info(f"AskNews: Waiting {_ASKNEWS_PHASE_WAIT_SEC}s before historical news call...")
                await asyncio.sleep(_ASKNEWS_PHASE_WAIT_SEC)
                historical_articles, _ = await _asknews_phase(
                    sdk,
                    question_text,
                    phase="historical",
                    tries=max(1, tries - (hot_attempt_used - 1)),
                    backoff=backoff,
                    qid=qid,
                )
                assert historical_articles is not None

                logger.info(
                    f"AskNews: Got {len(hot_articles)} hot articles, {len(historical_articles)} historical articles"
                )

                formatted_articles = _format_asknews_dual_sections(
                    hot_articles=hot_articles,
                    historical_articles=historical_articles,
                )
                if not formatted_articles:
                    logger.warning(
                        f"ASKNEWS_NO_ARTICLES: question={qid} "
                        f"hot={len(hot_articles)} historical={len(historical_articles)}"
                    )
                    record_provider_detail(qid, "asknews", {"sources": {"articles": "empty(no_articles)"}})
                    return ""

                logger.info(
                    f"AskNews: Success, got {len(formatted_articles)} chars from {len(hot_articles)} hot + {len(historical_articles)} historical articles"
                )
                return formatted_articles

    return _fetch


def _format_single_article(article: Any) -> str:
    pub_date = article.pub_date.strftime("%B %d, %Y %I:%M %p")
    return (
        f"**{article.eng_title}**\n{article.summary}\n"
        f"Original language: {article.language}\n"
        f"Publish date: {pub_date}\n"
        f"Source:[{article.source_id}]({article.article_url})\n\n"
    )


def _format_asknews_dual_sections(
    hot_articles: list[Any],
    historical_articles: list[Any],
) -> str:
    """Format AskNews articles into two labeled sections: Historical Context and Recent Developments.

    Deduplicates within each list and cross-deduplicates (hot articles that duplicate historical
    URLs are removed), historical section first. Both phases empty returns ``""``, never a prose
    "no articles" sentence, and this stays pure: the WARN and the ``lost=articles:...`` token
    belong to the caller that owns the qid. Both rules and their receipts:
    docs/research.md "AskNews dual-phase search".
    """
    hist_deduped = _dedup_articles_by_url(historical_articles) if historical_articles else []
    hot_deduped = _dedup_articles_by_url(hot_articles) if hot_articles else []

    if hist_deduped:
        hist_urls = {_normalize_url_for_dedup(str(a.article_url)) for a in hist_deduped}
        hot_deduped = [a for a in hot_deduped if _normalize_url_for_dedup(str(a.article_url)) not in hist_urls]

    if not hist_deduped and not hot_deduped:
        return ""

    total_before = len(historical_articles) + len(hot_articles)
    total_after = len(hist_deduped) + len(hot_deduped)
    removed = total_before - total_after
    if removed > 0:
        logger.info(f"AskNews URL dedup: {total_before} -> {total_after} (removed {removed} duplicates)")

    formatted_articles = "Here are the relevant news articles:\n\n"

    if hist_deduped:
        sorted_hist = sorted(hist_deduped, key=lambda x: x.pub_date, reverse=True)
        formatted_articles += "## Historical Context & Background\n\n"
        for article in sorted_hist:
            formatted_articles += _format_single_article(article)

    if hot_deduped:
        sorted_hot = sorted(hot_deduped, key=lambda x: x.pub_date, reverse=True)
        formatted_articles += "\n## Recent Developments & Current News\n\n"
        for article in sorted_hot:
            formatted_articles += _format_single_article(article)

    return formatted_articles


def build_native_search_llm(
    model_slug: str | None = None,
    *,
    reasoning_effort: str | None = None,
    verbosity: str | None = None,
    search_context_size: str | None = None,
    role: str = "native_search",
) -> GeneralLlm:
    """Build a GeneralLlm configured for OpenAI native web search via OpenRouter.

    Shared by the native search research provider, the targeted research module, the gap-fill
    resolver and the resolver probe (``scripts/probes/gap_fill_resolver_probe.py``). ``role`` is
    the CREDIT_ROLE_SPEND line the completions book under, so the search spend lines stay
    separable in the run log.

    Reasoning effort and verbosity come from the NATIVE_SEARCH_REASONING_EFFORT /
    NATIVE_SEARCH_VERBOSITY env at call time (so workflow overrides take effect without
    re-importing) unless the caller passes an explicit override, which always wins; an empty
    string from either source drops the kwarg. ``search_context_size`` overrides the
    NATIVE_SEARCH_CONTEXT_SIZE constant the same way; there is no env read because production
    runs one size. Key routing and the ``allowed_tries=1`` rationale: docs/research.md
    "OpenAI native search".
    """
    base_model = model_slug or os.getenv(NATIVE_SEARCH_MODEL_ENV, NATIVE_SEARCH_DEFAULT_MODEL)
    model_with_search = f"openrouter/{base_model}"

    kwargs: dict = {
        "model": model_with_search,
        "role": role,
        "temperature": None,  # provider-default sampling, pinned against a future GeneralLlm default flip
        "max_tokens": NATIVE_SEARCH_MAX_TOKENS,
        "timeout": NATIVE_SEARCH_TIMEOUT,
        "allowed_tries": 1,  # the caller's wall is the budget; a same-call retry only multiplies a drip (2026-05-20)
        "plugins": [{"id": "web", "max_results": NATIVE_SEARCH_MAX_RESULTS, "engine": "native"}],
        "web_search_options": {"search_context_size": search_context_size or NATIVE_SEARCH_CONTEXT_SIZE},
    }

    effort = (
        reasoning_effort
        if reasoning_effort is not None
        else os.getenv(NATIVE_SEARCH_REASONING_EFFORT_ENV, NATIVE_SEARCH_REASONING_EFFORT_DEFAULT)
    )
    if effort:
        kwargs["reasoning"] = {"effort": effort}

    # Top-level, not inside extra_body: the canonical litellm / OpenRouter form for gpt-5 verbosity.
    verbosity_value = (
        verbosity if verbosity is not None else os.getenv(NATIVE_SEARCH_VERBOSITY_ENV, NATIVE_SEARCH_VERBOSITY_DEFAULT)
    )
    if verbosity_value:
        kwargs["verbosity"] = verbosity_value

    return build_llm_with_openrouter_fallback(**kwargs)


async def _run_web_search(
    llm: GeneralLlm,
    question: MetaculusQuestion,
    *,
    is_benchmarking: bool,
    log_name: str,
    retry_label: str = "native_search",
    retry_predicate: Callable[[BaseException], bool] | None = None,
    retry_backoffs: tuple[float, ...] = DEFAULT_TRANSIENT_BACKOFFS,
    invoke: Callable[[str], Awaitable[str]] | None = None,
) -> str:
    """One web-search research call: the shared prompt, the wall cap, the raw log and the UTM strip.

    The three ``retry_*`` arguments default to what OpenAI native search has always used (the
    transient predicate, which leaves a rate limit to the OpenRouter key swap). The Anthropic
    provider passes its own, because it has no second key.
    """
    from metaculus_bot.constants import (  # noqa: PLC0415  # late read: tests patch this constant on the constants module
        NATIVE_SEARCH_WALL_TIMEOUT,
    )

    prompt = web_research_prompt(
        question.question_text,
        resolution_criteria=question.resolution_criteria or "",
        fine_print=question.fine_print or "",
        # The MC ballot (None on other types): a model can only search names it was shown (q44952).
        options=getattr(question, "options", None),
        is_benchmarking=is_benchmarking,
        citation_style="markdown",
    )
    logger.info(f"{log_name}: Calling {llm.model} for research")
    # The wrapper owns the wall cap and recovers instant aiohttp blips without retrying a stall.
    result = await invoke_with_transient_retry(
        (lambda: invoke(prompt)) if invoke is not None else (lambda: llm.invoke(prompt)),
        wall_timeout=NATIVE_SEARCH_WALL_TIMEOUT,
        label=retry_label,
        backoffs=retry_backoffs,
        predicate=retry_predicate,
    )
    logger.info(f"{log_name}: Got {len(result)} chars from {llm.model}")
    record_raw_research(
        qid=getattr(question, "id_of_question", None),
        provider="native_search",
        payload=result,
    )
    # Only the forecaster-facing text is stripped; the raw log above keeps the untouched payload.
    return _strip_utm_source(result)


def _native_search_provider(
    model_slug: str | None = None,
    is_benchmarking: bool = False,
) -> ResearchCallable:
    """Research provider using models with native web search capability via OpenRouter :online suffix."""

    async def _fetch(question: MetaculusQuestion) -> str:
        return await _run_web_search(
            build_native_search_llm(model_slug), question, is_benchmarking=is_benchmarking, log_name="NativeSearch"
        )

    return _fetch


def anthropic_search_tool(model: str) -> dict[str, Any]:
    """Anthropic's server-side ``web_search`` tool definition for ``model``.

    The tool runs on Anthropic's side inside the one completion, so there is no client loop. The
    version defaults by model (``ANTHROPIC_SEARCH_TOOL_VERSION`` overrides it) and ``max_uses``
    caps the per-search fee. A malformed override fails shut, since a typo would otherwise reach
    the API as a 400 on every question.
    """
    version = os.getenv(ANTHROPIC_SEARCH_TOOL_VERSION_ENV, "").strip() or (
        ANTHROPIC_SEARCH_TOOL_BASIC if "haiku" in model else ANTHROPIC_SEARCH_TOOL_DYNAMIC
    )
    if version not in ANTHROPIC_SEARCH_TOOL_VERSIONS:
        raise ValueError(
            f"{ANTHROPIC_SEARCH_TOOL_VERSION_ENV}={version!r} is not a known web search tool version; "
            f"expected one of {sorted(ANTHROPIC_SEARCH_TOOL_VERSIONS)}"
        )
    raw_max_uses = os.getenv(ANTHROPIC_SEARCH_MAX_USES_ENV, "").strip()
    try:
        max_uses = int(raw_max_uses) if raw_max_uses else ANTHROPIC_SEARCH_MAX_USES_DEFAULT
    except ValueError:
        max_uses = 0
    if max_uses <= 0:
        raise ValueError(f"{ANTHROPIC_SEARCH_MAX_USES_ENV}={raw_max_uses!r} must be a positive integer")
    return {"type": version, "name": "web_search", "max_uses": max_uses}


def build_anthropic_search_llm(model_slug: str | None = None, *, role: str = "native_search") -> GeneralLlm:
    """A direct-Anthropic GeneralLlm carrying the server-side web search tool.

    The anthropic_direct profile's counterpart of ``build_native_search_llm``, booked under the
    same ``native_search`` spend role. Model, effort, search cap and cost: docs/anthropic_profile.md
    "Anthropic web search".
    """
    model = model_slug or os.getenv(ANTHROPIC_SEARCH_MODEL_ENV) or ANTHROPIC_SEARCH_DEFAULT_MODEL
    return build_direct_anthropic_llm(
        model,
        role=role,
        temperature=None,  # these models reject sampling params; None makes litellm omit it
        max_tokens=NATIVE_SEARCH_MAX_TOKENS,
        timeout=NATIVE_SEARCH_TIMEOUT,
        allowed_tries=1,  # the caller's wall is the budget, as for native search
        reasoning={"effort": ANTHROPIC_SEARCH_EFFORT},
        tools=[anthropic_search_tool(model)],
    )


def format_cited_sources(citations: object) -> str:
    """A markdown "Sources" list from litellm's Anthropic ``citations`` field, or "" when there are none.

    Claude returns web-search citations as structured metadata on its text blocks (litellm exposes
    them as ``message.provider_specific_fields["citations"]``, a list per text block) and often
    writes no URL into the text itself. Without this list the forecasters would get uncited prose
    and the answer floor would reject a turn that did search (seen live on the first smoke run).
    """
    if not isinstance(citations, list):
        return ""
    entries = [
        citation
        for block in citations
        for citation in (block if isinstance(block, list) else [block])
        if isinstance(citation, dict)
    ]
    return _markdown_source_list(entries, "Sources:")


def format_searched_sources(web_search_results: object) -> str:
    """A markdown list of the results a search turn read, or "" when it read none.

    The fallback for an answer that came back with no citation metadata: litellm exposes the
    ``web_search_tool_result`` blocks as ``message.provider_specific_fields["web_search_results"]``,
    each holding the ``web_search_result`` entries (url, title) the model was shown.
    """
    if not isinstance(web_search_results, list):
        return ""
    entries: list[dict[str, Any]] = []
    for block in web_search_results:
        if not isinstance(block, dict) or block.get("type") != "web_search_tool_result":
            continue
        content = block.get("content")
        if isinstance(content, list):  # an errored search carries an error object here instead
            entries.extend(e for e in content if isinstance(e, dict) and e.get("type") == "web_search_result")
    return _markdown_source_list(entries, ANTHROPIC_SEARCH_UNCITED_SOURCES_HEADER)


def _markdown_source_list(entries: list[dict[str, Any]], header: str) -> str:
    """``header`` and one deduplicated markdown link per http(s) ``url`` in ``entries``, or ""."""
    seen: dict[str, str] = {}
    for entry in entries:
        url = entry.get("url")
        if isinstance(url, str) and url.startswith(("http://", "https://")) and url not in seen:
            title = entry.get("title")
            seen[url] = title.strip() if isinstance(title, str) and title.strip() else url
    if not seen:
        return ""
    lines = [f"- [{title.replace('[', '(').replace(']', ')')}]({url})" for url, title in seen.items()]
    return f"\n\n{header}\n" + "\n".join(lines)


async def invoke_search_with_sources(llm: GeneralLlm, prompt: str) -> str:
    """Call ``llm`` once through litellm and return its text plus the cited sources.

    The same request ``GeneralLlm.invoke`` would send (its model, effort, tools and spend-role
    metadata all live in ``litellm_kwargs``), read directly so the citations are not dropped.
    An answer of at least ``ANTHROPIC_SEARCH_MIN_UNCITED_ANSWER_CHARS`` with no citation metadata
    gets the list of results the turn read instead (logged as ``ANTHROPIC_SEARCH_UNCITED``); a
    shorter one gets nothing, so a paused or search-less turn still fails the floor.
    """
    import litellm  # noqa: PLC0415  # late import: tests patch litellm's transport, not this module

    litellm.drop_params = True  # as GeneralLlm sets before every call
    response = await litellm.acompletion(messages=llm.model_input_to_message(prompt), **llm.litellm_kwargs)
    message = response.choices[0].message  # type: ignore[union-attr]
    text = message.content if isinstance(message.content, str) else ""
    fields = getattr(message, "provider_specific_fields", None) or {}
    sources = format_cited_sources(fields.get("citations"))
    if not sources and len(text.strip()) >= ANTHROPIC_SEARCH_MIN_UNCITED_ANSWER_CHARS:
        sources = format_searched_sources(fields.get("web_search_results"))
        if sources:
            logger.info("ANTHROPIC_SEARCH_UNCITED: chars=%d results=%d", len(text.strip()), sources.count("\n- ["))
    return text + sources


_LINK_RE = re.compile(r"https?://", re.IGNORECASE)


def _require_cited_research(text: str) -> str:
    """``text`` when it is a research answer, else raise so the provider is marked errored.

    The search loop runs server-side inside one completion, and a turn that stops early (a
    ``pause_turn``, which litellm reports as a normal stop, or a model that never searched) comes
    back as a short preamble with no link in it. Handing that to the forecasters as the web
    research section would be worse than handing them nothing.
    """
    stripped = text.strip()
    has_link = _LINK_RE.search(stripped) is not None
    if len(stripped) < ANTHROPIC_SEARCH_MIN_ANSWER_CHARS or not has_link:
        raise RuntimeError(
            f"Anthropic web search returned no cited research ({len(stripped)} chars, "
            f"{'too short' if has_link else 'no link'}): a paused or search-less turn"
        )
    return text


def anthropic_search_provider(
    model_slug: str | None = None,
    is_benchmarking: bool = False,
) -> ResearchCallable:
    """Research provider using Claude with Anthropic's server-side web search tool.

    It fills the ``native_search`` slot under ROSTER_PROFILE=anthropic_direct, where OpenAI
    native search is forced off, so everything downstream (the section heading, the raw log,
    the fast-path shed, the diagnostics) treats it as that provider.

    An answer that is too short or carries no link is a provider failure, not research (see
    ``_require_cited_research``). A fast 429 or an overloaded API (529) is retried over about a minute: this call has no
    OpenRouter key swap behind it, and a new Console organization starts on the lowest rate-limit
    tier while a search turn is the profile's largest request. A slow failure is never retried.
    """

    async def _fetch(question: MetaculusQuestion) -> str:
        llm = build_anthropic_search_llm(model_slug)
        result = await _run_web_search(
            llm,
            question,
            is_benchmarking=is_benchmarking,
            log_name="AnthropicSearch",
            retry_label="anthropic_search",
            retry_predicate=is_transient_or_rate_limited,
            retry_backoffs=ANTHROPIC_SEARCH_RETRY_BACKOFFS,
            invoke=lambda prompt: invoke_search_with_sources(llm, prompt),
        )
        # Not retried: a second search turn costs as much as the first and usually stops the same way.
        return _require_cited_research(result)

    return _fetch


# Public alias for the native search provider (used by tests and external callers)
native_search_provider = _native_search_provider


# ---------------------------------------------------------------------------
# Strategy selector
# ---------------------------------------------------------------------------


def _empty_provider() -> ResearchCallable:
    async def _empty(_: MetaculusQuestion) -> str:
        return ""

    return _empty


def _forced_provider_choice(
    forced_lc: str,
) -> tuple[ResearchCallable, str] | None:
    """Resolve an explicit ``RESEARCH_PROVIDER`` override, or None to fall through to auto."""
    if forced_lc == "none":
        return _empty_provider(), "none"
    if forced_lc == "asknews":
        # Fail fast if creds missing to make misconfig obvious
        if asknews_auth_kwargs() is None:
            raise ValueError(
                "RESEARCH_PROVIDER=asknews requires ASKNEWS_API_KEY, or ASKNEWS_CLIENT_ID and ASKNEWS_SECRET, to be set"
            )
        return _asknews_provider(), "asknews"
    # Any other value behaves as auto
    return None


def _auto_provider_choice() -> tuple[ResearchCallable, str]:
    """Choose AskNews when configured, or return an empty provider."""
    if asknews_auth_kwargs() is not None:
        return _asknews_provider(), "asknews"

    return _empty_provider(), "none"


def choose_provider_with_name() -> tuple[ResearchCallable, str]:
    """Return a research coroutine and its provider name.

    AskNews (ASKNEWS_CLIENT_ID & ASKNEWS_SECRET) is the only selectable primary provider.
    Without both credentials, the empty provider ("none") returns an empty string.

    ``RESEARCH_PROVIDER=asknews`` forces AskNews and fails if either credential is missing;
    ``RESEARCH_PROVIDER=none`` forces the empty provider. Other override values fall through
    to the same AskNews-or-empty choice.
    """
    forced = os.getenv(RESEARCH_PROVIDER_ENV)
    if forced:
        choice = _forced_provider_choice(forced.strip().lower())
        if choice is not None:
            return choice

    return _auto_provider_choice()


# ---------------------------------------------------------------------------
# URL normalization and dedup helpers (simple, robust, testable)
# ---------------------------------------------------------------------------


# Captures the leading separator and an optional trailing `&` so removal keeps the query well-formed.
_UTM_SOURCE_OPENAI_RE = re.compile(r"([?&])utm_source=openai\b(&)?")


def _strip_utm_source(text: str) -> str:
    """Drop ``utm_source=openai`` tracking params from URLs in native-search text.

    Handles the param as the sole query param (``?utm_source=openai`` -> ``), the
    first of several (``?utm_source=openai&a=b`` -> ``?a=b``), or a later one
    (``&utm_source=openai`` -> ``). Other query params are preserved. Operates on
    the free-text research blob (the native-search LLM emits the URLs inline).
    """

    def _repl(match: re.Match[str]) -> str:
        """Keep the leading separator only when another param follows (``?a&utm&b`` -> ``?a&b``)."""
        return match.group(1) if match.group(2) else ""

    return _UTM_SOURCE_OPENAI_RE.sub(_repl, text)


def _normalize_url_for_dedup(url: str) -> str:
    """Return a canonicalized URL for deduplication.

    - Lowercase scheme and netloc
    - Drop fragment
    - Remove common tracking params (utm_*, gclid, fbclid, igshid, ref, mc_cid, mc_eid)
    - Sort remaining query params, and strip a trailing slash inside a param value (b=2/ -> b=2)
    - Strip single trailing slash on path
    - Normalize mobile and AMP variants (m. subdomain, trailing /amp)
    """
    if not url:
        return url
    parts = urlsplit(url)
    scheme = (parts.scheme or "").lower()
    netloc = (parts.netloc or "").lower()

    if netloc.startswith("m."):
        netloc = netloc[2:]

    path = parts.path or ""
    if path.endswith("/amp"):
        path = path[:-4]
    if path != "/" and path.endswith("/"):
        path = path[:-1]

    drop_keys = {"gclid", "fbclid", "igshid", "ref", "mc_cid", "mc_eid"}
    kept_params = []
    for k, raw_value in parse_qsl(parts.query, keep_blank_values=True):
        if k.startswith("utm_") or k in drop_keys:
            continue
        value = raw_value.rstrip("/") if isinstance(raw_value, str) and raw_value.endswith("/") else raw_value
        kept_params.append((k, value))
    kept_params.sort()
    query = urlencode(kept_params, doseq=True)

    fragment = ""

    return urlunsplit((scheme, netloc, path, query, fragment))


def _dedup_articles_by_url(articles: list[Any]) -> list[Any]:
    """Order-preserving deduplication of articles by normalized URL.

    Articles may be objects with attribute `article_url` or dicts with key `article_url`.
    Items without a URL are kept.
    """
    seen: set[str] = set()
    result: list[Any] = []
    for item in articles:
        url = item.get("article_url") if isinstance(item, dict) else getattr(item, "article_url", None)  # type: ignore[unreachable]

        if not url:
            result.append(item)
            continue

        norm = _normalize_url_for_dedup(str(url))
        if norm in seen:
            continue
        seen.add(norm)
        result.append(item)

    return result
