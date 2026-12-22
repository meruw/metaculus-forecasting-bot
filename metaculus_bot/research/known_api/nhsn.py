"""The CDC NHSN hospital-admissions backend: the dataset behind the cited HRD dashboard.

``www.cdc.gov/nhsn/psc/hospital-respiratory-dashboard.html`` embeds an interactive chart, so a page
fetch succeeds and returns only the instructions for using it, never a figure. The same weekly
series is published as an open dataset on ``data.cdc.gov`` (Socrata, no key), and this module reads
that. It renders the all-ages weekly rate for the diseases and places the question names, always
with the United States beside them. Detail: docs/research.md "Known-API registry".

Like every known-API backend it never raises to its caller: a transport failure is ``error`` and a
response with no usable rate is ``empty``, and either one leaves the page ladder to run.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Any

from metaculus_bot.constants import GAP_FILL_V2_EVIDENCE_PASSAGE_MAX_CHARS
from metaculus_bot.research.known_api.result import KnownApiResult
from metaculus_bot.research.known_api.translate import NHSN_DATASET_ID
from metaculus_bot.research.market_retrieval.http import http_get_with_backoff, parse_iso, safe_float
from metaculus_bot.research.source_evidence import SourceExcerpt

logger = logging.getLogger(__name__)

NHSN_RESOURCE_URL = f"https://data.cdc.gov/resource/{NHSN_DATASET_ID}.json"
NHSN_SOURCE_URL = f"https://data.cdc.gov/d/{NHSN_DATASET_ID}"
# Two attempts fit well inside the 45 s resolution-source wall at 10 s per request.
NHSN_MAX_ATTEMPTS = 2
# Completed seasons shown beside the current one, enough to see how far the peak week moves year to year.
NHSN_PRIOR_SEASONS = 4
# A season runs October to September, which keeps a winter wave whole.
NHSN_SEASON_FIRST_MONTH = 10
# The newest weeks get a full row (rate, count, completeness); older weeks only their rate.
NHSN_DETAIL_WEEKS = 6
# October to late April, the span that shows whether an early high held or was overtaken.
NHSN_SEASON_SERIES_WEEKS = 30
# A near-zero series can sit at its high for months; past this many weeks the rest are only counted.
NHSN_MAX_TIED_WEEKS = 3
# At most 3,000 characters a block, so this stays inside the section's 18,000-character budget.
NHSN_MAX_BLOCKS = 6
# Above NHSN_MAX_BLOCKS places x 53 weeks x five seasons; Socrata's own default of 1,000 would truncate.
NHSN_ROW_LIMIT = 5000

_NATIONAL = "USA"


@dataclass(frozen=True, slots=True)
class _Disease:
    label: str
    # The dataset's column stem: total{stem}newadm, ...per100k, ...perchosprep.
    stem: str
    mention: re.Pattern[str]


_DISEASES: tuple[_Disease, ...] = (
    _Disease("Influenza", "confflu", re.compile(r"\b(?:influenza|flu)\b", re.IGNORECASE)),
    _Disease("COVID-19", "confc19", re.compile(r"\b(?:covid(?:-?19)?|sars-cov-2)\b", re.IGNORECASE)),
    _Disease("RSV", "confrsv", re.compile(r"\b(?:rsv|respiratory syncytial)\b", re.IGNORECASE)),
)

_PLACES: dict[str, str] = {
    "Alabama": "AL",
    "Alaska": "AK",
    "Arizona": "AZ",
    "Arkansas": "AR",
    "California": "CA",
    "Colorado": "CO",
    "Connecticut": "CT",
    "Delaware": "DE",
    "District of Columbia": "DC",
    "Florida": "FL",
    "Georgia": "GA",
    "Hawaii": "HI",
    "Idaho": "ID",
    "Illinois": "IL",
    "Indiana": "IN",
    "Iowa": "IA",
    "Kansas": "KS",
    "Kentucky": "KY",
    "Louisiana": "LA",
    "Maine": "ME",
    "Maryland": "MD",
    "Massachusetts": "MA",
    "Michigan": "MI",
    "Minnesota": "MN",
    "Mississippi": "MS",
    "Missouri": "MO",
    "Montana": "MT",
    "Nebraska": "NE",
    "Nevada": "NV",
    "New Hampshire": "NH",
    "New Jersey": "NJ",
    "New Mexico": "NM",
    "New York": "NY",
    "North Carolina": "NC",
    "North Dakota": "ND",
    "Ohio": "OH",
    "Oklahoma": "OK",
    "Oregon": "OR",
    "Pennsylvania": "PA",
    "Puerto Rico": "PR",
    "Rhode Island": "RI",
    "South Carolina": "SC",
    "South Dakota": "SD",
    "Tennessee": "TN",
    "Texas": "TX",
    "Utah": "UT",
    "Vermont": "VT",
    "Virginia": "VA",
    "Washington": "WA",
    "Washington, D.C.": "DC",
    "Washington, DC": "DC",
    "Washington D.C.": "DC",
    "Washington DC": "DC",
    "West Virginia": "WV",
    "Wisconsin": "WI",
    "Wyoming": "WY",
}
# Longest first, so "West Virginia" is never also read as Virginia nor "Washington, D.C." as the state.
_PLACE_RE = re.compile(
    r"\b(?:(?P<place>" + "|".join(re.escape(name) for name in sorted(_PLACES, key=len, reverse=True)) + r")(?!\w)"
    r"|Region\s+(?P<region>10|[1-9])\b)"
)


@dataclass(frozen=True, slots=True)
class _Week:
    ending: date
    rate: float
    admissions: float | None
    reporting_pct: float | None


def _named_diseases(query: str) -> list[_Disease]:
    """The diseases the question names, or all three when it names none."""
    return [disease for disease in _DISEASES if disease.mention.search(query)] or list(_DISEASES)


def _named_jurisdictions(query: str) -> dict[str, str]:
    """Dataset code to display name: the United States first, then each named state or HHS region."""
    places = {_NATIONAL: "United States"}
    for match in _PLACE_RE.finditer(query):
        if match["region"]:
            places.setdefault(f"Region {match['region']}", f"HHS Region {match['region']}")
        else:
            code = _PLACES[match["place"]]
            places.setdefault(code, "District of Columbia" if code == "DC" else match["place"])
    return places


def _season_start(day: date) -> date:
    return date(day.year if day.month >= NHSN_SEASON_FIRST_MONTH else day.year - 1, NHSN_SEASON_FIRST_MONTH, 1)


def _season_label(start: date) -> str:
    return f"{start.year}-{(start.year + 1) % 100:02d}"


def _weeks(rows: Sequence[dict[str, Any]], *, jurisdiction: str, disease: _Disease) -> list[_Week]:
    """One series, oldest first. A week with no published rate is skipped, never read as zero."""
    weeks: list[_Week] = []
    for row in rows:
        ending = parse_iso(row.get("weekendingdate"))
        rate = safe_float(row.get(f"total{disease.stem}newadmper100k"))
        if row.get("jurisdiction") != jurisdiction or ending is None or rate is None:
            continue
        weeks.append(
            _Week(
                ending=ending.date(),
                rate=rate,
                admissions=safe_float(row.get(f"total{disease.stem}newadm")),
                reporting_pct=safe_float(row.get(f"total{disease.stem}newadmperchosprep")),
            )
        )
    return sorted(weeks, key=lambda week: week.ending)


def _highest(weeks: Sequence[_Week]) -> str:
    """The season's highest rate with the weeks that reached it, since a tie leaves the peak week open."""
    top = max(week.rate for week in weeks)
    tied = [week.ending.isoformat() for week in weeks if week.rate == top]
    more = f" and {len(tied) - NHSN_MAX_TIED_WEEKS} more weeks" if len(tied) > NHSN_MAX_TIED_WEEKS else ""
    return f"{top:g} per 100,000 (week ending {', '.join(tied[:NHSN_MAX_TIED_WEEKS])}{more})"


def _detail_row(week: _Week, *, series: str) -> str:
    parts = [f"  - {series}; week ending {week.ending.isoformat()}: {week.rate:g} per 100,000"]
    if week.admissions is not None:
        parts.append(f"{week.admissions:,.0f} admissions")
    if week.reporting_pct is not None:
        parts.append(f"{week.reporting_pct:.1f}% of hospitals reporting")
    return "; ".join(parts)


def _season_series(weeks: Sequence[_Week]) -> str:
    """The season's opening weeks as bare rates, a missing week shown as ``n/a`` so positions stay weekly."""
    rates = {week.ending: week.rate for week in weeks}
    first = weeks[0].ending
    span = min((weeks[-1].ending - first).days // 7 + 1, NHSN_SEASON_SERIES_WEEKS)
    endings = [first + timedelta(weeks=offset) for offset in range(span)]
    return ", ".join(f"{rates[ending]:g}" if ending in rates else "n/a" for ending in endings)


def _render_block(weeks: list[_Week], *, series: str) -> tuple[list[str], list[str]]:
    """One disease in one place: the rendered lines, and the subset that stands alone as evidence."""
    seasons: dict[date, list[_Week]] = {}
    for week in weeks:
        seasons.setdefault(_season_start(week.ending), []).append(week)
    current, *earlier = sorted(seasons, reverse=True)
    latest = weeks[-1]
    high_line = (
        f"- {series}; {_season_label(current)} season so far: highest {_highest(seasons[current])}; "
        f"latest {latest.rate:g} (week ending {latest.ending.isoformat()})"
    )
    detail = [_detail_row(week, series=series) for week in reversed(weeks[-NHSN_DETAIL_WEEKS:])]
    earlier_lines = [f"  - {_season_label(start)} season: highest {_highest(seasons[start])}" for start in earlier]
    lines = [f"#### {series}", high_line, "- Newest weeks first:", *detail]
    if earlier_lines:
        lines += ["- Earlier seasons:", *earlier_lines]
    lines.append(f"- Rate per 100,000 week by week from October, first {NHSN_SEASON_SERIES_WEEKS} weeks at most:")
    lines += [
        f"  - {_season_label(start)}, from week ending {seasons[start][0].ending.isoformat()}: "
        + _season_series(seasons[start])
        for start in (current, *earlier)
    ]
    return lines, [high_line, *detail]


def _updated_line(rows: Sequence[dict[str, Any]]) -> str:
    updates = [stamp for row in rows if (stamp := parse_iso(row.get(":updated_at"))) is not None]
    updated = f"Dataset last updated {max(updates).date().isoformat()}. " if updates else ""
    return (
        f"{updated}CDC revises recent weeks as more hospitals report, so a figure first published in a "
        "news story or a FluView report can differ from the current value here."
    )


def _query_params(jurisdictions: Sequence[str], diseases: Sequence[_Disease], today: date) -> dict[str, str]:
    metrics = [
        f"total{disease.stem}newadm{suffix}" for disease in diseases for suffix in ("", "per100k", "perchosprep")
    ]
    current = _season_start(today)
    oldest = current.replace(year=current.year - NHSN_PRIOR_SEASONS)
    places = ", ".join(f"'{code}'" for code in jurisdictions)
    return {
        "$select": ", ".join([":updated_at", "weekendingdate", "jurisdiction", *metrics]),
        "$where": f"jurisdiction in ({places}) and weekendingdate >= '{oldest.isoformat()}'",
        "$order": "weekendingdate DESC",
        "$limit": str(NHSN_ROW_LIMIT),
    }


async def hospital_admissions(session: Any, *, query: str = "", today: date | None = None) -> KnownApiResult:
    """The weekly NHSN admission rates for the diseases and places ``query`` names.

    ``query`` is the question's own text and only selects series; an empty one reads all three
    diseases for the United States. At most :data:`NHSN_MAX_BLOCKS` series render, national first,
    and a line says how many were left out.
    """
    places = _named_jurisdictions(query)
    diseases = _named_diseases(query)
    wanted = [(code, disease) for code in places for disease in diseases]
    selected = wanted[:NHSN_MAX_BLOCKS]
    codes = list(dict.fromkeys(code for code, _ in selected))
    rows = await http_get_with_backoff(
        session,
        NHSN_RESOURCE_URL,
        _query_params(codes, diseases, today or datetime.now(tz=UTC).date()),
        max_attempts=NHSN_MAX_ATTEMPTS,
        label="CDC NHSN",
    )
    if not isinstance(rows, list):
        logger.warning("known_api NHSN read failed; falling back to the cited page")
        return KnownApiResult(
            status="error", content_markdown="CDC NHSN dataset read failed.", source_url=NHSN_SOURCE_URL
        )
    records = [row for row in rows if isinstance(row, dict)]

    blocks: list[str] = []
    evidence: list[str] = []
    for code, disease in selected:
        weeks = _weeks(records, jurisdiction=code, disease=disease)
        if not weeks:
            continue
        lines, quotable = _render_block(weeks, series=f"{disease.label}, {places[code]}")
        blocks.append("\n".join(lines))
        evidence += quotable
    if not blocks:
        return KnownApiResult(
            status="empty",
            content_markdown="CDC NHSN dataset returned no weekly rates for this question.",
            source_url=NHSN_SOURCE_URL,
        )

    header = [
        "### CDC NHSN weekly new hospital admissions, all ages",
        f"Source: {NHSN_SOURCE_URL} (the open dataset behind the NHSN Hospital Respiratory Data dashboard)",
        _updated_line(records),
    ]
    if len(wanted) > len(selected):
        header.append(f"{len(wanted) - len(selected)} more series named in the question are not shown.")
    return KnownApiResult(
        status="ok",
        content_markdown="\n\n".join(["\n".join(header), *blocks]),
        source_url=NHSN_SOURCE_URL,
        links=[NHSN_SOURCE_URL],
        evidence_passages=[
            SourceExcerpt(
                source_url=NHSN_SOURCE_URL,
                text=line,
                retrieval_method="known_api",
                content_origin="structured_data",
            )
            for line in evidence
            if len(line) <= GAP_FILL_V2_EVIDENCE_PASSAGE_MAX_CHARS
        ],
    )
