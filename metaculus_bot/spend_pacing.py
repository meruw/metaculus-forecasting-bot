"""Monthly spend pacing for ``ROSTER_PROFILE=anthropic_direct``: make fixed credits last the cycle.

The profile runs on a fixed amount of API credits per billing cycle with no card behind them, so
credits that run out on the 20th forfeit every question until the 1st, and an unforecast question
scores zero. Nobody watches the spend, so the bot paces itself:

* A small JSON ledger holds the cycle's running total. ``record_run_spend`` adds each run's
  ``CREDIT_ROLE_SPEND`` total to it at the end of the run. The workflow restores the file before
  the run and saves it after (docs/anthropic_profile.md "Spend pacing").
* ``decide_for_run`` reads it at startup and picks a level from ``constants.SPEND_PACING_LEVELS``:
  the full roster while the spend is on pace, then progressively cheaper rosters. The choice is a
  pure function of the budget, the spend so far and the date, so it is reproducible from the
  ``SPEND_PACING`` log line alone.

Pacing degrades the roster and never skips a question; the credit limit is the hard stop. The
ledger counts litellm's list-price estimate of the calls that completed, so it reads a little
under the invoice (a call that timed out client-side may still be billed). Set the budget a few
percent under the real credits.

A cycle's spend only ever grows, which is what makes the ledger robust to a lost copy:
``load_ledger`` also reads sibling ``ledger.*.json`` files (older copies the workflow fetched)
and keeps, per cycle, the copy with the larger total. A stale copy can therefore never lower
the total, and a copy lost to a cache outage is recovered from any other.

Everything here is inert outside the profile, and a ledger that cannot be read or written never
fails a run: it logs and reads as zero spend.
"""

from __future__ import annotations

import json
import logging
import math
import os
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from forecasting_tools import GeneralLlm

from metaculus_bot.constants import (
    ANTHROPIC_SEARCH_ENABLED_ENV,
    BUDGET_CYCLE_START_DAY_DEFAULT,
    BUDGET_CYCLE_START_DAY_ENV,
    BUDGET_CYCLE_START_DAY_MAX,
    MONTHLY_BUDGET_USD_ENV,
    SPEND_LEDGER_CYCLES_KEPT,
    SPEND_LEDGER_PATH_ENV,
    SPEND_PACING_GRACE_FRACTION,
    SPEND_PACING_LEVELS,
    SPEND_PACING_MIN_HORIZON_DAYS,
    anthropic_direct_profile_active,
    anthropic_search_enabled,
)
from metaculus_bot.llm_configs import ANTHROPIC_DIRECT_PACING_DROP_ORDER
from metaculus_bot.state_files import read_copies, sibling_copies, write_merged

logger = logging.getLogger(__name__)

LEDGER_VERSION: int = 1
_SECONDS_PER_DAY: float = 86_400.0

# ``ledger=`` on the SPEND_PACING line: how far to trust the spend it was decided on.
LEDGER_STATE_OK: str = "ok"
LEDGER_STATE_MISSING: str = "missing"  # no file yet (first run of a deployment), or no path configured
LEDGER_STATE_UNREADABLE: str = "unreadable"  # a file exists but none of the copies parsed


@dataclass(frozen=True)
class CycleSpend:
    """One billing cycle's running total."""

    spent_usd: float = 0.0
    questions: int = 0
    runs: int = 0
    updated_at: str = ""


@dataclass(frozen=True)
class PacingLevel:
    index: int
    name: str
    min_headroom: float
    forecasters_dropped: int
    web_search: bool


@dataclass(frozen=True)
class PacingDecision:
    """What one run does about the cycle's spend, with the numbers it was decided on."""

    level: PacingLevel
    budget_usd: float
    spent_usd: float
    headroom: float
    cycle_start: datetime
    cycle_end: datetime
    ledger_state: str

    @property
    def dropped_models(self) -> tuple[str, ...]:
        return ANTHROPIC_DIRECT_PACING_DROP_ORDER[: self.level.forecasters_dropped]


PACING_LEVELS: tuple[PacingLevel, ...] = tuple(
    PacingLevel(index, name, min_headroom, dropped, web_search)
    for index, (name, min_headroom, dropped, web_search) in enumerate(SPEND_PACING_LEVELS)
)


def monthly_budget_usd() -> float | None:
    """``MONTHLY_BUDGET_USD`` as dollars, or None when unset. A malformed value fails shut."""
    raw = os.getenv(MONTHLY_BUDGET_USD_ENV, "").strip()
    if not raw:
        return None
    try:
        budget = float(raw)
    except ValueError:
        budget = math.nan
    if not math.isfinite(budget) or budget <= 0:
        raise ValueError(f"{MONTHLY_BUDGET_USD_ENV}={raw!r} must be a positive number of dollars")
    return budget


def cycle_start_day() -> int:
    """``BUDGET_CYCLE_START_DAY`` (1 to 28), the 1st when unset. A malformed value fails shut."""
    raw = os.getenv(BUDGET_CYCLE_START_DAY_ENV, "").strip()
    if not raw:
        return BUDGET_CYCLE_START_DAY_DEFAULT
    try:
        day = int(raw)
    except ValueError:
        day = 0
    if not 1 <= day <= BUDGET_CYCLE_START_DAY_MAX:
        raise ValueError(
            f"{BUDGET_CYCLE_START_DAY_ENV}={raw!r} must be a day of the month from 1 to {BUDGET_CYCLE_START_DAY_MAX}"
        )
    return day


def cycle_bounds(now: datetime, start_day: int) -> tuple[datetime, datetime]:
    """The UTC billing cycle containing ``now``: ``[start, end)``, each at 00:00 on ``start_day``."""
    now = now.astimezone(UTC)
    start = now.replace(day=start_day, hour=0, minute=0, second=0, microsecond=0)
    if start > now:
        start = _shift_month(start, -1)
    return start, _shift_month(start, 1)


def _shift_month(moment: datetime, months: int) -> datetime:
    """``moment`` moved by whole months. Safe because the day is never past the 28th."""
    month_index = moment.year * 12 + (moment.month - 1) + months
    return moment.replace(year=month_index // 12, month=month_index % 12 + 1)


def cycle_key(cycle_start: datetime) -> str:
    return cycle_start.date().isoformat()


def ledger_path() -> Path | None:
    raw = os.getenv(SPEND_LEDGER_PATH_ENV, "").strip()
    return Path(raw) if raw else None


def _parse_cycles(text: str) -> dict[str, CycleSpend]:
    """The cycles in one ledger file's text. Raises ``ValueError`` on anything that is not a ledger."""
    payload = json.loads(text)
    cycles = payload["cycles"] if isinstance(payload, dict) else None
    if not isinstance(cycles, dict):
        raise ValueError("no cycles object")  # one error type for every malformed shape
    parsed: dict[str, CycleSpend] = {}
    for key, row in cycles.items():
        spent = float(row["spent_usd"])
        if not math.isfinite(spent) or spent < 0:
            raise ValueError(f"cycle {key}: spent_usd={spent}")
        parsed[str(key)] = CycleSpend(
            spent_usd=spent,
            questions=int(row.get("questions", 0)),
            runs=int(row.get("runs", 0)),
            updated_at=str(row.get("updated_at", "")),
        )
    return parsed


def load_ledger(path: Path | None) -> tuple[dict[str, CycleSpend], str]:
    """Every cycle on record plus the ledger's state, merged over ``path`` and its sibling copies.

    Siblings are ``<stem>.*<suffix>`` next to ``path`` (``ledger.artifact.json`` beside
    ``ledger.json``). Per cycle the copy with the larger total wins, since a cycle's spend only
    grows. A copy that does not parse is skipped with a warning.
    """
    if path is None:
        return {}, LEDGER_STATE_MISSING
    copies, seen_any = read_copies(path, _parse_cycles, unreadable_marker="SPEND_LEDGER_UNREADABLE")
    merged: dict[str, CycleSpend] = {}
    for cycles in copies:
        for key, row in cycles.items():
            if key not in merged or row.spent_usd > merged[key].spent_usd:
                merged[key] = row
    if copies:
        return merged, LEDGER_STATE_OK
    return {}, LEDGER_STATE_UNREADABLE if seen_any else LEDGER_STATE_MISSING


def _write_ledger(path: Path, cycles: dict[str, CycleSpend]) -> None:
    """Write the newest cycles and remove the sibling copies they were merged from."""
    kept = dict(sorted(cycles.items())[-SPEND_LEDGER_CYCLES_KEPT:])
    payload: dict[str, Any] = {
        "version": LEDGER_VERSION,
        "cycles": {
            key: {
                "spent_usd": round(row.spent_usd, 6),
                "questions": row.questions,
                "runs": row.runs,
                "updated_at": row.updated_at,
            }
            for key, row in kept.items()
        },
    }
    write_merged(path, payload)


def headroom(
    *, budget_usd: float, spent_usd: float, now: datetime, cycle_start: datetime, cycle_end: datetime
) -> float:
    """Remaining budget over what the rest of the cycle costs at the budgeted daily rate.

    1.0 is exactly on pace, above it there is slack, below it the cycle's remaining days cannot be
    afforded at the full roster's rate. The elapsed time has a floor (the early-cycle grace) and
    the remaining time has a floor (one day); see the two constants.
    """
    cycle_days = (cycle_end - cycle_start).total_seconds() / _SECONDS_PER_DAY
    elapsed_days = (now.astimezone(UTC) - cycle_start).total_seconds() / _SECONDS_PER_DAY
    effective_elapsed = max(elapsed_days, cycle_days * SPEND_PACING_GRACE_FRACTION)
    remaining_days = max(cycle_days - effective_elapsed, SPEND_PACING_MIN_HORIZON_DAYS)
    budgeted_daily = budget_usd / cycle_days
    return (budget_usd - spent_usd) / (remaining_days * budgeted_daily)


def level_for(headroom_value: float) -> PacingLevel:
    """The richest level whose minimum headroom is met; the last level takes everything else."""
    for level in PACING_LEVELS:
        if headroom_value >= level.min_headroom:
            return level
    return PACING_LEVELS[-1]


def decide(*, budget_usd: float, spent_usd: float, now: datetime, start_day: int, ledger_state: str) -> PacingDecision:
    """The pure decision: one level from the budget, the cycle's spend and the date."""
    cycle_start, cycle_end = cycle_bounds(now, start_day)
    value = headroom(budget_usd=budget_usd, spent_usd=spent_usd, now=now, cycle_start=cycle_start, cycle_end=cycle_end)
    return PacingDecision(
        level=level_for(value),
        budget_usd=budget_usd,
        spent_usd=spent_usd,
        headroom=value,
        cycle_start=cycle_start,
        cycle_end=cycle_end,
        ledger_state=ledger_state,
    )


def decide_for_run(now: datetime | None = None) -> PacingDecision | None:
    """This run's pacing decision, or None when pacing is off (not the profile, or no budget set)."""
    if not anthropic_direct_profile_active():
        return None
    budget = monthly_budget_usd()
    if budget is None:
        logger.info("SPEND_PACING: off (%s is unset)", MONTHLY_BUDGET_USD_ENV)
        return None
    moment = now or datetime.now(UTC)
    start_day = cycle_start_day()
    path = ledger_path()
    cycles, ledger_state = load_ledger(path)
    if path is not None and ledger_state == LEDGER_STATE_OK and sibling_copies(path):
        # Fold the fetched copies into the primary file now, so a run that spends nothing still
        # leaves the merged total where the workflow saves it from.
        try:
            _write_ledger(path, cycles)
        except OSError as exc:
            logger.warning("SPEND_LEDGER_WRITE_FAILED: error=%s detail=%s", type(exc).__name__, exc)
    cycle_start, _ = cycle_bounds(moment, start_day)
    spent = cycles.get(cycle_key(cycle_start), CycleSpend()).spent_usd
    return decide(budget_usd=budget, spent_usd=spent, now=moment, start_day=start_day, ledger_state=ledger_state)


def apply_pacing(decision: PacingDecision, forecasters: Sequence[GeneralLlm]) -> list[GeneralLlm]:
    """The roster this run forecasts with, after logging the one ``SPEND_PACING`` line.

    Also switches the web search provider off for the process at the last level. The roster can
    never come back empty: when the dropped models are all there is, the run keeps everything.
    """
    dropped = set(decision.dropped_models)
    kept = [llm for llm in forecasters if llm.model not in dropped] or list(forecasters)
    search_before = anthropic_search_enabled()
    if not decision.level.web_search:
        # Read at call time by constants.anthropic_search_enabled, so this reaches the orchestrator.
        os.environ[ANTHROPIC_SEARCH_ENABLED_ENV] = "false"
    log = logger.info if decision.level.index == 0 else logger.warning
    log(
        "SPEND_PACING: level=%d name=%s headroom=%.3f spent_usd=%.4f budget_usd=%.2f cycle_start=%s cycle_end=%s"
        " ledger=%s forecasters=%s web_search=%s",
        decision.level.index,
        decision.level.name,
        decision.headroom,
        decision.spent_usd,
        decision.budget_usd,
        cycle_key(decision.cycle_start),
        cycle_key(decision.cycle_end),
        decision.ledger_state,
        ",".join(llm.model.rsplit("/", 1)[-1] for llm in kept),
        "on" if (search_before and decision.level.web_search) else "off",
    )
    return kept


def record_run_spend(*, charged_usd: float | None, n_questions: int, now: datetime | None = None) -> None:
    """Add this run's spend to the ledger. Never raises; a run that spent nothing writes nothing.

    Leaving the file untouched on a run with no spend is what lets the workflow save a new copy
    only when the total moved.
    """
    if not anthropic_direct_profile_active():
        return
    path = ledger_path()
    if path is None:
        return
    spent_this_run = charged_usd or 0.0
    if spent_this_run <= 0 and n_questions <= 0:
        return
    try:
        moment = now or datetime.now(UTC)
        cycle_start, _ = cycle_bounds(moment, cycle_start_day())
        key = cycle_key(cycle_start)
        cycles, _ = load_ledger(path)
        before = cycles.get(key, CycleSpend())
        after = CycleSpend(
            spent_usd=before.spent_usd + spent_this_run,
            questions=before.questions + n_questions,
            runs=before.runs + 1,
            updated_at=moment.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        )
        cycles[key] = after
        _write_ledger(path, cycles)
    except (OSError, ValueError) as exc:
        # Telemetry must not turn a published run red or lose its reports.
        logger.warning("SPEND_LEDGER_WRITE_FAILED: error=%s detail=%s", type(exc).__name__, exc)
        return
    logger.info(
        "SPEND_LEDGER: cycle_start=%s run_usd=%.4f spent_usd=%.4f questions=%d runs=%d",
        key,
        spent_this_run,
        after.spent_usd,
        after.questions,
        after.runs,
    )
