"""Per-question attempt memory across runs: a question that keeps failing costs a bounded amount.

The skip guard only knows about questions the bot has PUBLISHED on. A question on which every
forecaster fails (a refusal on all members, say) publishes nothing, so it reads as never forecast
and every later run researches it again: with a run every 15 minutes and a 3-hour window that is
up to a dozen research bundles for a forecast that will never exist.

With ``QUESTION_ATTEMPTS_PATH`` set, the bot keeps a small JSON file of how often it has started
each question and when. ``drop_exhausted`` removes a question that has used its attempts
(``QUESTION_MAX_ATTEMPTS``, 3 by default) or was tried less than
``QUESTION_ATTEMPT_MIN_GAP_SECONDS`` ago, and ``record_attempts`` counts the questions a run is
about to start, before any spend, so a run that dies still counts. The gap spreads the attempts
over the question's window, which is what lets a later one outlast an outage that an immediate
retry would only repeat. A published question never comes back, so its row is simply forgotten
after ``QUESTION_ATTEMPTS_RETENTION_DAYS``.

Like the spend ledger, the file travels through the Actions cache and its counts only grow, so
copies are merged by taking the larger count (``state_files``). Unset, nothing is read or
written and the bot behaves as it always has. A file that cannot be read or written never fails
a run: it logs and reads as no attempts.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from forecasting_tools.data_models.questions import MetaculusQuestion

from metaculus_bot.constants import (
    QUESTION_ATTEMPT_MIN_GAP_SECONDS,
    QUESTION_ATTEMPTS_PATH_ENV,
    QUESTION_ATTEMPTS_RETENTION_DAYS,
    QUESTION_MAX_ATTEMPTS_DEFAULT,
    QUESTION_MAX_ATTEMPTS_ENV,
)
from metaculus_bot.question_platform import question_platform
from metaculus_bot.state_files import read_copies, sibling_copies, write_merged

logger = logging.getLogger(__name__)

ATTEMPTS_VERSION: int = 1
_TIMESTAMP_FORMAT: str = "%Y-%m-%dT%H:%M:%SZ"

# ``reason=`` on the QUESTION_ATTEMPT_SKIP line.
SKIP_REASON_CAP: str = "cap"  # every attempt used: the question is forfeited
SKIP_REASON_TOO_SOON: str = "too_soon"  # tried recently: a later run picks it up


@dataclass(frozen=True)
class AttemptRecord:
    attempts: int
    last_attempt_at: datetime


def attempts_path() -> Path | None:
    raw = os.getenv(QUESTION_ATTEMPTS_PATH_ENV, "").strip()
    return Path(raw) if raw else None


def max_attempts() -> int:
    """``QUESTION_MAX_ATTEMPTS`` (a positive integer), the default when unset. Malformed fails shut."""
    raw = os.getenv(QUESTION_MAX_ATTEMPTS_ENV, "").strip()
    if not raw:
        return QUESTION_MAX_ATTEMPTS_DEFAULT
    try:
        cap = int(raw)
    except ValueError:
        cap = 0
    if cap <= 0:
        raise ValueError(f"{QUESTION_MAX_ATTEMPTS_ENV}={raw!r} must be a positive integer")
    return cap


def question_key(question: MetaculusQuestion) -> str:
    """``<platform>:<question id>``, so a Mantic id and a Metaculus id can never share a row."""
    return f"{question_platform(question)}:{question.id_of_question}"


def _parse_records(text: str) -> dict[str, AttemptRecord]:
    payload = json.loads(text)
    rows = payload["questions"] if isinstance(payload, dict) else None
    if not isinstance(rows, dict):
        raise ValueError("no questions object")  # one error type for every malformed shape
    parsed: dict[str, AttemptRecord] = {}
    for key, row in rows.items():
        attempts = int(row["attempts"])
        if attempts < 0:
            raise ValueError(f"question {key}: attempts={attempts}")
        last = datetime.strptime(str(row["last_attempt_at"]), _TIMESTAMP_FORMAT).replace(tzinfo=UTC)
        parsed[str(key)] = AttemptRecord(attempts=attempts, last_attempt_at=last)
    return parsed


def load_attempts(path: Path) -> dict[str, AttemptRecord]:
    """Every question on record, merged over ``path`` and its sibling copies by the larger count."""
    copies, _ = read_copies(path, _parse_records, unreadable_marker="QUESTION_ATTEMPTS_UNREADABLE")
    merged: dict[str, AttemptRecord] = {}
    for records in copies:
        for key, record in records.items():
            known = merged.get(key)
            if known is None or (record.attempts, record.last_attempt_at) > (known.attempts, known.last_attempt_at):
                merged[key] = record
    return merged


def _write_attempts(path: Path, records: dict[str, AttemptRecord], now: datetime) -> None:
    horizon = now - timedelta(days=QUESTION_ATTEMPTS_RETENTION_DAYS)
    payload: dict[str, Any] = {
        "version": ATTEMPTS_VERSION,
        "questions": {
            key: {"attempts": record.attempts, "last_attempt_at": record.last_attempt_at.strftime(_TIMESTAMP_FORMAT)}
            for key, record in records.items()
            if record.last_attempt_at >= horizon
        },
    }
    write_merged(path, payload)


def skip_reason(record: AttemptRecord | None, *, cap: int, now: datetime) -> str | None:
    """Why a question with this history must not be started now, or None when it may."""
    if record is None:
        return None
    if record.attempts >= cap:
        return SKIP_REASON_CAP
    if (now - record.last_attempt_at).total_seconds() < QUESTION_ATTEMPT_MIN_GAP_SECONDS:
        return SKIP_REASON_TOO_SOON
    return None


def drop_exhausted(questions: Sequence[MetaculusQuestion], now: datetime | None = None) -> list[MetaculusQuestion]:
    """The questions this run may start: not out of attempts, and not tried too recently.

    One ``QUESTION_ATTEMPT_SKIP`` line per dropped question. A question at its cap is a forfeit
    and logs at WARNING; one that is only waiting out the gap logs at INFO.
    """
    path = attempts_path()
    if path is None or not questions:
        return list(questions)
    cap = max_attempts()
    moment = (now or datetime.now(UTC)).astimezone(UTC)
    records = load_attempts(path)
    eligible: list[MetaculusQuestion] = []
    for question in questions:
        record = records.get(question_key(question))
        reason = skip_reason(record, cap=cap, now=moment)
        if reason is None or record is None:
            eligible.append(question)
            continue
        log = logger.warning if reason == SKIP_REASON_CAP else logger.info
        log(
            "QUESTION_ATTEMPT_SKIP: question=%s post_id=%s platform=%s attempts=%d cap=%d reason=%s",
            question.id_of_question,
            question.id_of_post,
            question_platform(question),
            record.attempts,
            cap,
            reason,
        )
    return eligible


def record_attempts(questions: Sequence[MetaculusQuestion], now: datetime | None = None) -> None:
    """Count one attempt on each question the run is about to start. Never raises."""
    path = attempts_path()
    if path is None:
        return
    moment = (now or datetime.now(UTC)).astimezone(UTC).replace(microsecond=0)
    try:
        if not questions:
            if sibling_copies(path):
                # Fold a fetched copy into the primary file even on an idle run, so the merged
                # counts are where the workflow saves them from.
                _write_attempts(path, load_attempts(path), moment)
            return
        records = load_attempts(path)
        for question in questions:
            key = question_key(question)
            known = records.get(key)
            records[key] = AttemptRecord(attempts=(known.attempts if known else 0) + 1, last_attempt_at=moment)
        _write_attempts(path, records, moment)
    except (OSError, ValueError) as exc:
        logger.warning("QUESTION_ATTEMPTS_WRITE_FAILED: error=%s detail=%s", type(exc).__name__, exc)
