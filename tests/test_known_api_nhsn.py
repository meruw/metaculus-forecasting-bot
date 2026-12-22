"""The CDC NHSN known-API backend: the dataset behind the hospital-admissions dashboard.

The dashboard page answers 200 with instructions and no figures, so the reads here pin what a
forecaster gets instead: the season high, the newest weeks and how complete they are, and earlier
seasons, for the diseases and places the question names. Every response is faked.
"""

from __future__ import annotations

import json
from datetime import date
from typing import Any

import aiohttp
import pytest

from metaculus_bot.constants import RESOLUTION_SOURCE_TOTAL_MAX_CHARS
from metaculus_bot.research import resolution_source
from metaculus_bot.research.agentic import tools as agentic_tools
from metaculus_bot.research.fetch_ladder.context import LadderContext
from metaculus_bot.research.known_api import nhsn, translate
from metaculus_bot.research.market_retrieval import http as market_http
from tests.resolution_source_fakes import FakeResponse, FakeSession

pytestmark = pytest.mark.asyncio

_DASHBOARD = "https://www.cdc.gov/nhsn/psc/hospital-respiratory-dashboard.html"
_TODAY = date(2026, 12, 21)
_FLU_VIRGINIA = "How high will weekly flu hospital admissions peak in 2026-27? (Virginia)"


def _row(jurisdiction: str, ending: str, rate: str | None, *, stem: str = "confflu", **extra: str) -> dict[str, str]:
    row = {
        ":updated_at": "2026-12-18T14:30:45.512Z",
        "weekendingdate": f"{ending}T00:00:00.000",
        "jurisdiction": jurisdiction,
        f"total{stem}newadm": "20509.0",
        f"total{stem}newadmperchosprep": "80.11",
        **extra,
    }
    # Socrata omits a null column instead of sending null.
    if rate is not None:
        row[f"total{stem}newadmper100k"] = rate
    return row


_ROWS = [
    _row("USA", "2026-12-12", "6.08"),
    _row("USA", "2026-12-05", "7.03"),
    _row("USA", "2026-11-28", "5.78"),
    _row("USA", "2026-01-03", "12.6"),
    _row("USA", "2025-12-27", "11.11"),
    _row("VA", "2026-12-12", "5.72"),
    _row("VA", "2026-12-05", "6.36"),
]


def _session(rows: Any = _ROWS, *, status: int = 200) -> FakeSession:
    response = FakeResponse(status, body=json.dumps(rows).encode(), content_type="application/json")
    return FakeSession({nhsn.NHSN_RESOURCE_URL: response})


async def _read(session: FakeSession, query: str = _FLU_VIRGINIA) -> Any:
    return await nhsn.hospital_admissions(session, query=query, today=_TODAY)


@pytest.fixture(autouse=True)
def _no_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(market_http, "_retry_delay_s", lambda attempt: 0.0)


class TestTranslate:
    @pytest.mark.parametrize(
        "url",
        [
            _DASHBOARD,
            "https://cdc.gov/nhsn/psc/hospital-respiratory-dashboard.html/",
            f"{_DASHBOARD}?tab=flu#trend",
            "https://data.cdc.gov/d/ua7e-t2fy",
            "https://data.cdc.gov/Public-Health-Surveillance/Weekly-Hospital-Respiratory-Data/ua7e-t2fy/about_data",
        ],
    )
    async def test_dashboard_and_dataset_pages_are_owned(self, url: str) -> None:
        call = translate(url)
        assert call is not None
        assert call.kind == "nhsn"
        assert call.canonical_url == url

    @pytest.mark.parametrize(
        "url",
        [
            "https://www.cdc.gov/fluview/index.html",
            "https://www.cdc.gov/nhsn/index.html",
            "https://data.cdc.gov/",
            "https://data.cdc.gov/d/vh55-3he6",
            "https://data.cdc.gov/resource/ua7e-t2fy.json?jurisdiction=TX",
            "https://data.cdc.gov/api/views/ua7e-t2fy",
        ],
    )
    async def test_other_cdc_urls_stay_on_the_page_ladder(self, url: str) -> None:
        assert translate(url) is None


class TestSeriesSelection:
    @pytest.mark.parametrize(
        ("query", "codes"),
        [
            ("Flu admissions in the US", ["USA"]),
            ("Flu admissions (Virginia)", ["USA", "VA"]),
            ("Flu admissions (West Virginia)", ["USA", "WV"]),
            ("Flu admissions in Washington, D.C.", ["USA", "DC"]),
            ("Flu admissions in Washington", ["USA", "WA"]),
            ("Flu admissions in HHS Region 10 and Region 1", ["USA", "Region 10", "Region 1"]),
            ("Virginia, Texas, Virginia again", ["USA", "VA", "TX"]),
        ],
    )
    async def test_places(self, query: str, codes: list[str]) -> None:
        assert list(nhsn._named_jurisdictions(query)) == codes

    @pytest.mark.parametrize(
        ("query", "labels"),
        [
            ("weekly influenza admissions", ["Influenza"]),
            ("weekly flu admissions", ["Influenza"]),
            ("COVID-19 and RSV admissions", ["COVID-19", "RSV"]),
            ("respiratory admissions", ["Influenza", "COVID-19", "RSV"]),
            ("influencers and fluid", ["Influenza", "COVID-19", "RSV"]),
        ],
    )
    async def test_diseases(self, query: str, labels: list[str]) -> None:
        assert [disease.label for disease in nhsn._named_diseases(query)] == labels

    async def test_the_request_names_only_codes_and_columns(self) -> None:
        session = _session()
        await _read(session, "Will the flu's peak in Virginia'; DROP exceed 9?")
        params = session.get_kwargs[0]["params"]
        assert params["$where"] == "jurisdiction in ('USA', 'VA') and weekendingdate >= '2022-10-01'"
        assert "totalconfflunewadmper100k" in params["$select"]
        assert "confc19" not in params["$select"]


class TestRendering:
    async def test_season_high_latest_and_completeness_for_each_place(self) -> None:
        result = await _read(_session())
        text = result.content_markdown

        assert result.status == "ok"
        assert result.source_url == "https://data.cdc.gov/d/ua7e-t2fy"
        assert "Dataset last updated 2026-12-18." in text
        assert (
            "- Influenza, Virginia; 2026-27 season so far: highest 6.36 per 100,000 (week ending 2026-12-05); "
            "latest 5.72 (week ending 2026-12-12)"
        ) in text
        assert (
            "  - Influenza, United States; week ending 2026-12-12: 6.08 per 100,000; 20,509 admissions; "
            "80.1% of hospitals reporting"
        ) in text
        assert "  - 2025-26 season: highest 12.6 per 100,000 (week ending 2026-01-03)" in text
        assert text.index("#### Influenza, United States") < text.index("#### Influenza, Virginia")

    async def test_rows_arriving_in_any_order_render_the_same(self) -> None:
        forward = await _read(_session())
        backward = await _read(_session(list(reversed(_ROWS))))
        assert forward.content_markdown == backward.content_markdown

    async def test_a_tied_high_names_every_week(self) -> None:
        rows = [_row("USA", "2026-12-12", "7.03"), _row("USA", "2026-12-05", "7.03")]
        result = await _read(_session(rows), "flu")
        assert "highest 7.03 per 100,000 (week ending 2026-12-05, 2026-12-12)" in result.content_markdown

    async def test_a_flat_series_counts_its_ties_instead_of_listing_them(self) -> None:
        rows = [_row("USA", f"2026-10-{day:02d}", "0") for day in (3, 10, 17, 24, 31)]
        result = await _read(_session(rows), "flu")
        assert "(week ending 2026-10-03, 2026-10-10, 2026-10-17 and 2 more weeks)" in result.content_markdown

    async def test_a_missing_rate_is_never_read_as_zero(self) -> None:
        rows = [
            _row("USA", "2026-12-12", "6.08"),
            _row("USA", "2026-12-05", None),
            _row("USA", "2026-11-28", "5.78"),
        ]
        result = await _read(_session(rows), "flu")
        assert "from week ending 2026-11-28: 5.78, n/a, 6.08" in result.content_markdown
        assert "week ending 2026-12-05:" not in result.content_markdown

    async def test_september_belongs_to_the_season_before_october(self) -> None:
        rows = [_row("USA", "2026-10-03", "1.05"), _row("USA", "2026-09-26", "0.8")]
        text = (await _read(_session(rows), "flu")).content_markdown
        assert "2026-27 season so far: highest 1.05" in text
        assert "2025-26 season: highest 0.8" in text

    async def test_series_past_the_cap_are_counted_not_silently_dropped(self) -> None:
        query = "Admissions in Virginia, Texas and Ohio"
        rows = [
            _row(code, "2026-12-05", "1.0", stem=stem)
            for code in ("USA", "VA", "TX", "OH")
            for stem in ("confflu", "confc19", "confrsv")
        ]
        text = (await _read(_session(rows), query)).content_markdown
        assert text.count("#### ") == nhsn.NHSN_MAX_BLOCKS
        assert "6 more series named in the question are not shown." in text

    async def test_the_largest_render_fits_the_section_budget(self) -> None:
        endings = [
            date.fromordinal(date(2022, 10, 1).toordinal() + 7 * week).isoformat()
            for week in range(53 * (nhsn.NHSN_PRIOR_SEASONS + 1))
        ]
        rows = [
            _row(code, ending, "12.34", stem=stem)
            for code in ("USA", "NC")
            for stem in ("confflu", "confc19", "confrsv")
            for ending in endings
        ]
        result = await _read(_session(rows), "Admissions in North Carolina")
        assert result.content_markdown.count("#### ") == nhsn.NHSN_MAX_BLOCKS
        assert len(result.content_markdown) < RESOLUTION_SOURCE_TOTAL_MAX_CHARS

    async def test_evidence_lines_are_verbatim_and_stand_alone(self) -> None:
        result = await _read(_session())
        assert result.evidence_passages
        for passage in result.evidence_passages:
            assert passage.text in result.content_markdown
            assert "Influenza, " in passage.text


class TestFailuresLeaveThePageLadder:
    async def test_http_failure_is_error(self) -> None:
        session = _session([], status=503)
        assert (await _read(session)).status == "error"
        assert len(session.requested) == nhsn.NHSN_MAX_ATTEMPTS

    async def test_transport_failure_is_error(self) -> None:
        session = FakeSession({nhsn.NHSN_RESOURCE_URL: aiohttp.ClientConnectionError("down")})
        assert (await _read(session)).status == "error"

    @pytest.mark.parametrize("rows", [[], [{"jurisdiction": "USA"}], ["not a row"]])
    async def test_no_usable_rate_is_empty(self, rows: list[Any]) -> None:
        assert (await _read(_session(rows))).status == "empty"

    async def test_an_error_object_is_error(self) -> None:
        assert (await _read(_session({"message": "query timed out"}))).status == "error"


class TestWiring:
    async def test_resolution_source_passes_the_question_text(self, monkeypatch: pytest.MonkeyPatch) -> None:
        session = _session()
        monkeypatch.setattr(resolution_source.guard, "_get_session", lambda: session)

        results = await resolution_source.fetch_resolution_sources([_DASHBOARD], query=_FLU_VIRGINIA)

        assert [(result.status, result.route) for result in results] == [("success", "known_api")]
        assert "#### Influenza, Virginia" in results[0].text
        assert session.requested == [nhsn.NHSN_RESOURCE_URL]

    async def test_gap_fill_passes_the_question_text(self) -> None:
        session = _session()
        ctx = LadderContext(session=session)
        agentic_tools.build_gap_fill_tools(_FLU_VIRGINIA, ctx=ctx)

        assert ctx.policy.known_api is not None
        result = await ctx.policy.known_api(_DASHBOARD)

        assert result is not None
        assert "#### Influenza, Virginia" in result.text
