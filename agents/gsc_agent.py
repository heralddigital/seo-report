"""
Google Search Console data agent.

Fetches search-analytics data broken down by query, page, country, and
device for a given property and date range.  All results are returned as
normalised ``pandas.DataFrame`` objects wrapped in a ``GSCReport``.

Retry logic (3 attempts, exponential back-off) is handled by ``tenacity``.

Usage
-----
>>> from agents.gsc_agent import GSCAgent
>>> agent = GSCAgent()
>>> report = await agent.fetch(date_from="2024-01-01", date_to="2024-01-31")
>>> report.by_query.head()
"""
from __future__ import annotations

import logging
import time
from datetime import date, datetime
from typing import Any, Dict, List, Optional

import pandas as pd
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from pydantic import BaseModel, Field
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from config import Settings, get_settings
from google_oauth import GoogleOAuthManager

logger = logging.getLogger(__name__)

# ── Pydantic models ────────────────────────────────────────────────────────────


class SearchAnalyticsRow(BaseModel):
    """A single row returned by the GSC Search Analytics API."""

    keys: List[str]
    clicks: float = 0.0
    impressions: float = 0.0
    ctr: float = 0.0
    position: float = 0.0


class GSCQueryResult(BaseModel):
    """Structured result for a single dimension-group query."""

    dimensions: List[str]
    rows: List[SearchAnalyticsRow] = Field(default_factory=list)
    fetched_at: datetime = Field(default_factory=datetime.utcnow)
    response_time_ms: float = 0.0


class GSCReport(BaseModel):
    """Container for all GSC DataFrames for a given property + date range."""

    property_url: str
    date_from: str
    date_to: str
    by_query: Any = None          # pd.DataFrame
    by_page: Any = None           # pd.DataFrame
    by_country: Any = None        # pd.DataFrame
    by_device: Any = None         # pd.DataFrame
    by_query_page: Any = None     # pd.DataFrame – query × page cross-dim

    class Config:
        arbitrary_types_allowed = True


# ── Agent ──────────────────────────────────────────────────────────────────────


class GSCAgent:
    """Fetch Google Search Console analytics data as pandas DataFrames.

    Parameters
    ----------
    settings:
        Application settings.  Defaults to global singleton.
    oauth_manager:
        Credential manager.  A new one is created if not supplied.
    use_service_account:
        Use service-account flow instead of interactive OAuth.
    """

    _MAX_ROWS = 25_000  # GSC API hard limit per request

    def __init__(
        self,
        settings: Optional[Settings] = None,
        oauth_manager: Optional[GoogleOAuthManager] = None,
        *,
        use_service_account: bool = False,
    ) -> None:
        self._settings = settings or get_settings()
        self._oauth = oauth_manager or GoogleOAuthManager(self._settings)
        self._use_sa = use_service_account
        self._service: Any = None  # built lazily

    # ── Public API ─────────────────────────────────────────────────────────────

    async def fetch(
        self,
        date_from: str,
        date_to: str,
        property_url: Optional[str] = None,
    ) -> GSCReport:
        """Fetch all search-analytics breakdowns for the given date range.

        Parameters
        ----------
        date_from / date_to:
            ISO-8601 date strings (``YYYY-MM-DD``).
        property_url:
            GSC property URL.  Falls back to ``settings.gsc_property_url``.

        Returns
        -------
        GSCReport
            All DataFrames populated; individual frames may be empty if no
            data was returned by the API.
        """
        prop = property_url or self._settings.gsc_property_url
        logger.info(
            "GSC fetch start – property=%s  %s → %s",
            prop,
            date_from,
            date_to,
        )
        svc = self._get_service()

        frames: Dict[str, pd.DataFrame] = {}
        for dim_label, dimensions in {
            "by_query": ["query"],
            "by_page": ["page"],
            "by_country": ["country"],
            "by_device": ["device"],
            "by_query_page": ["query", "page"],
        }.items():
            frames[dim_label] = self._query_analytics(
                svc, prop, date_from, date_to, dimensions
            )

        report = GSCReport(
            property_url=prop,
            date_from=date_from,
            date_to=date_to,
            **frames,
        )
        logger.info("GSC fetch complete – %d query rows", len(report.by_query))
        return report

    # ── Internal helpers ───────────────────────────────────────────────────────

    def _get_service(self) -> Any:
        if self._service is None:
            creds = self._oauth.get_gsc_credentials(
                use_service_account=self._use_sa
            )
            self._service = build(
                "searchconsole",
                "v1",
                credentials=creds,
                cache_discovery=False,
            )
        return self._service

    @retry(
        retry=retry_if_exception_type(HttpError),
        wait=wait_exponential(multiplier=1, min=2, max=30),
        stop=stop_after_attempt(3),
        reraise=True,
    )
    def _query_analytics(
        self,
        service: Any,
        property_url: str,
        date_from: str,
        date_to: str,
        dimensions: List[str],
        start_row: int = 0,
    ) -> pd.DataFrame:
        """Execute one search-analytics query and return a DataFrame.

        Paginates automatically if the result set exceeds the API row limit.
        """
        all_rows: List[Dict[str, Any]] = []
        row_limit = self._MAX_ROWS

        while True:
            body: Dict[str, Any] = {
                "startDate": date_from,
                "endDate": date_to,
                "dimensions": dimensions,
                "rowLimit": row_limit,
                "startRow": start_row,
            }
            t0 = time.monotonic()
            try:
                response = (
                    service.searchanalytics()
                    .query(siteUrl=property_url, body=body)
                    .execute()
                )
            except HttpError as exc:
                logger.error(
                    "GSC API error (dimensions=%s): %s", dimensions, exc
                )
                raise

            elapsed_ms = (time.monotonic() - t0) * 1000
            logger.debug(
                "GSC query [%s] start_row=%d took %.0f ms",
                "+".join(dimensions),
                start_row,
                elapsed_ms,
            )

            page_rows: List[Dict[str, Any]] = response.get("rows", [])
            if not page_rows:
                break

            all_rows.extend(page_rows)

            if len(page_rows) < row_limit:
                break  # last page
            start_row += row_limit

        return _rows_to_dataframe(all_rows, dimensions)


# ── Data helpers ───────────────────────────────────────────────────────────────


def _rows_to_dataframe(
    rows: List[Dict[str, Any]],
    dimensions: List[str],
) -> pd.DataFrame:
    """Convert raw GSC API rows to a normalised DataFrame."""
    if not rows:
        cols = dimensions + ["clicks", "impressions", "ctr", "position"]
        return pd.DataFrame(columns=cols)

    records = []
    for row in rows:
        record: Dict[str, Any] = {}
        keys = row.get("keys", [])
        for i, dim in enumerate(dimensions):
            record[dim] = keys[i] if i < len(keys) else None
        record["clicks"] = int(row.get("clicks", 0))
        record["impressions"] = int(row.get("impressions", 0))
        record["ctr"] = round(float(row.get("ctr", 0.0)), 6)
        record["position"] = round(float(row.get("position", 0.0)), 2)
        records.append(record)

    df = pd.DataFrame(records)

    # Type coercions
    for col in ("clicks", "impressions"):
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
    for col in ("ctr", "position"):
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    return df.sort_values("clicks", ascending=False).reset_index(drop=True)
