"""Small JSON state files that outlive one run: the shared read and write mechanics.

Two files use this, the spend ledger (``spend_pacing``) and the attempt memory
(``attempt_memory``). A hosted runner keeps nothing between runs, so the workflow restores a
copy before the run and saves one after, and a second, possibly older copy may be fetched beside
the first as ``<stem>.<anything><suffix>`` (``ledger.artifact.json`` next to ``ledger.json``).
Both files hold values that only grow, so each owner merges the copies by taking the larger
value; this module only finds the copies, parses them one by one and writes the merged result
back atomically.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Every way a copy can fail to be the JSON its owner expects.
MALFORMED_STATE_ERRORS: tuple[type[Exception], ...] = (OSError, ValueError, KeyError, TypeError, AttributeError)


def sibling_copies(path: Path) -> list[Path]:
    """Other copies of ``path`` in its directory: ``ledger.artifact.json`` beside ``ledger.json``."""
    if not path.parent.is_dir():
        return []
    return sorted(path.parent.glob(f"{path.stem}.*{path.suffix}"))


def read_copies[T](path: Path, parse: Callable[[str], T], *, unreadable_marker: str) -> tuple[list[T], bool]:
    """Parse ``path`` and its sibling copies. Returns the parsed copies and whether any file existed.

    A copy that does not parse is skipped with a ``unreadable_marker`` warning, so one truncated
    file cannot hide a good one.
    """
    parsed: list[T] = []
    seen_any = False
    for candidate in [path, *sibling_copies(path)]:
        if not candidate.is_file():
            continue
        seen_any = True
        try:
            parsed.append(parse(candidate.read_text(encoding="utf-8")))
        except MALFORMED_STATE_ERRORS as exc:
            logger.warning("%s: path=%s error=%s", unreadable_marker, candidate.name, type(exc).__name__)
    return parsed, seen_any


def write_merged(path: Path, payload: dict[str, Any]) -> None:
    """Write ``payload`` to ``path`` atomically, then remove the sibling copies it was merged from.

    Deterministic bytes (sorted keys), so rewriting an unchanged state leaves the file's hash
    alone and the workflow does not save a new cache entry for it.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)
    for sibling in sibling_copies(path):
        sibling.unlink(missing_ok=True)
