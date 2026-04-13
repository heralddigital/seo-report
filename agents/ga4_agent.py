"""
Google Analytics 4 data agent.

Fetches sessions, users, channel breakdown, top pages, and conversions
for a given GA4 property ID and date range.  All results are returned as
normalised ``pandas.DataFrame`` objects wrapped in a ``GA4Report``.

Uses the ``google-analytics-data`` client library (BetaAnalyticsDataClient).

Retry logic (3 attempts, exponential back-off) is applied via ``tenacity``.

Usage
-----
>>> from agents.ga4_agent import GA4Agent
>>> agent = GA4Agent()
>>> report = await agent.fetch(date_from="2024-01-01", date_to="2024-01-31")
>>> report.sessions_over_time.head()
"""
from __future__ import annotations

import logging
import time
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd
from google.analytics.data_v1beta import BetaAnalyticsDataClient
from google.analytics.data_v1beta.types import (
    DateRange,
    Dimension,
    Filter,
    FilterExpression,
    Metric,
    OrderBy,
    RunReportRequest,
    RunReportResponse,
)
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


class GA4Report(BaseModel):
    """Container for all GA4 DataFrames for a given property + date range."""

    property_id: str
    date_from: str
    date_to: str
    # Main DataFrames – populated by fetch()
    sessions_over_time: Any = None         # daily sessions + users time series
    channel_breakdown: Any = None          # sessions/users by channel group
    top_pages: Any = None                  # top landing pages by sessions
    conversions: Any = None                # conversions by event name
    device_category: Any = None            # sessions by device
    geo_country: Any = None                # sessions by country
    new_vs_returning: Any = None           # new vs returning users
    fetched_at: datetime = Field(default_factory=datetime.utcnow)

    class Config:
        arbitrary_types_allowed = True


# ── Agent ──────────────────────────────────────────────────────────────────────


class GA4Agent:
    """Fetch Google Analytics 4 data as pandas DataFrames.

    Parameters
    ----------
    settings:
        Application settings.  Defaults to global singleton.
    oauth_manager:
        Credential manager.  A new one is created if not supplied.
    use_service_account:
        Use service-account flow instead of interactive OAuth.
    """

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
        self._client: Optional[BetaAnalyticsDataClient] = None

    # ── Public API ─────────────────────────────────────────────────────────────

    async def fetch(
        self,
        date_from: str,
        date_to: str,
        property_id: Optional[str] = None,
    ) -> GA4Report:
        """Fetch all GA4 report slices for the given date range.

        Parameters
        ----------
        date_from / date_to:
            ISO-8601 date strings (``YYYY-MM-DD``).
        property_id:
            Numeric GA4 property ID.  Falls back to settings.

        Returns
        -------
        GA4Report
            All DataFrames populated.
        """
        prop_id = property_id or self._settings.ga4_property_id
        prop_name = f"properties/{prop_id}"
        date_range = DateRange(start_date=date_from, end_date=date_to)

        logger.info(
            "GA4 fetch start – property=%s  %s → %s",
            prop_name,
            date_from,
            date_to,
        )
        client = self._get_client()

        report = GA4Report(
            property_id=prop_id,
            date_from=date_from,
            date_to=date_to,
        )

        report.sessions_over_time = self._fetch_sessions_over_time(
            client, prop_name, date_range
        )
        report.channel_breakdown = self._fetch_channel_breakdown(
            client, prop_name, date_range
        )
        report.top_pages = self._fetch_top_pages(
            client, prop_name, date_range
        )
        report.conversions = self._fetch_conversions(
            client, prop_name, date_range
        )
        report.device_category = self._fetch_by_dimension(
            client, prop_name, date_range, "deviceCategory", "Device"
        )
        report.geo_country = self._fetch_by_dimension(
            client, prop_name, date_range, "country", "Country"
        )
        report.new_vs_returning = self._fetch_by_dimension(
            client, prop_name, date_range, "newVsReturning", "UserType"
        )

        logger.info(
            "GA4 fetch complete – %d sessions rows, %d channel rows",
            len(report.sessions_over_time),
            len(report.channel_breakdown),
        )
        return report

    # ── Client factory ─────────────────────────────────────────────────────────

    def _get_client(self) -> BetaAnalyticsDataClient:
        if self._client is None:
            creds = self._oauth.get_ga4_credentials(
                use_service_account=self._use_sa
            )
            self._client = BetaAnalyticsDataClient(credentials=creds)
        return self._client

    # ── Individual report slices ───────────────────────────────────────────────

    @retry(
        retry=retry_if_exception_type(Exception),
        wait=wait_exponential(multiplier=1, min=2, max=30),
        stop=stop_after_attempt(3),
        reraise=True,
    )
    def _run_report(
        self,
        client: BetaAnalyticsDataClient,
        request: RunReportRequest,
        label: str = "",
    ) -> RunReportResponse:
        t0 = time.monotonic()
        response = client.run_report(request)
        elapsed_ms = (time.monotonic() - t0) * 1000
        logger.debug("GA4 report [%s] took %.0f ms", label, elapsed_ms)
        return response

    def _fetch_sessions_over_time(
        self,
        client: BetaAnalyticsDataClient,
        property_name: str,
        date_range: DateRange,
    ) -> pd.DataFrame:
        request = RunReportRequest(
            property=property_name,
            dimensions=[Dimension(name="date")],
            metrics=[
                Metric(name="sessions"),
                Metric(name="activeUsers"),
                Metric(name="newUsers"),
                Metric(name="bounceRate"),
                Metric(name="averageSessionDuration"),
                Metric(name="screenPageViews"),
            ],
            date_ranges=[date_range],
            order_bys=[OrderBy(dimension=OrderBy.DimensionOrderBy(dimension_name="date"))],
        )
        response = self._run_report(client, request, "sessions_over_time")
        df = _response_to_dataframe(response)
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"], format="%Y%m%d")
        return df

    def _fetch_channel_breakdown(
        self,
        client: BetaAnalyticsDataClient,
        property_name: str,
        date_range: DateRange,
    ) -> pd.DataFrame:
        request = RunReportRequest(
            property=property_name,
            dimensions=[Dimension(name="sessionDefaultChannelGroup")],
            metrics=[
                Metric(name="sessions"),
                Metric(name="activeUsers"),
                Metric(name="newUsers"),
                Metric(name="conversions"),
                Metric(name="bounceRate"),
            ],
            date_ranges=[date_range],
            order_bys=[OrderBy(metric=OrderBy.MetricOrderBy(metric_name="sessions"), desc=True)],
        )
        response = self._run_report(client, request, "channel_breakdown")
        return _response_to_dataframe(response)

    def _fetch_top_pages(
        self,
        client: BetaAnalyticsDataClient,
        property_name: str,
        date_range: DateRange,
        limit: int = 50,
    ) -> pd.DataFrame:
        request = RunReportRequest(
            property=property_name,
            dimensions=[
                Dimension(name="pagePath"),
                Dimension(name="pageTitle"),
            ],
            metrics=[
                Metric(name="sessions"),
                Metric(name="activeUsers"),
                Metric(name="screenPageViews"),
                Metric(name="averageSessionDuration"),
                Metric(name="bounceRate"),
                Metric(name="conversions"),
            ],
            date_ranges=[date_range],
            order_bys=[OrderBy(metric=OrderBy.MetricOrderBy(metric_name="sessions"), desc=True)],
            limit=limit,
        )
        response = self._run_report(client, request, "top_pages")
        return _response_to_dataframe(response)

    def _fetch_conversions(
        self,
        client: BetaAnalyticsDataClient,
        property_name: str,
        date_range: DateRange,
    ) -> pd.DataFrame:
        request = RunReportRequest(
            property=property_name,
            dimensions=[Dimension(name="eventName")],
            metrics=[
                Metric(name="conversions"),
                Metric(name="totalRevenue"),
            ],
            date_ranges=[date_range],
            dimension_filter=FilterExpression(
                filter=Filter(
                    field_name="isConversionEvent",
                    string_filter=Filter.StringFilter(value="true"),
                )
            ),
            order_bys=[OrderBy(metric=OrderBy.MetricOrderBy(metric_name="conversions"), desc=True)],
        )
        response = self._run_report(client, request, "conversions")
        return _response_to_dataframe(response)

    def _fetch_by_dimension(
        self,
        client: BetaAnalyticsDataClient,
        property_name: str,
        date_range: DateRange,
        dimension_name: str,
        label: str,
    ) -> pd.DataFrame:
        request = RunReportRequest(
            property=property_name,
            dimensions=[Dimension(name=dimension_name)],
            metrics=[
                Metric(name="sessions"),
                Metric(name="activeUsers"),
            ],
            date_ranges=[date_range],
            order_bys=[OrderBy(metric=OrderBy.MetricOrderBy(metric_name="sessions"), desc=True)],
            limit=50,
        )
        response = self._run_report(client, request, label)
        return _response_to_dataframe(response)


# ── Helpers ────────────────────────────────────────────────────────────────────


def _response_to_dataframe(response: RunReportResponse) -> pd.DataFrame:
    """Convert a GA4 RunReportResponse into a flat pandas DataFrame."""
    if not response.rows:
        dim_names = [h.name for h in response.dimension_headers]
        met_names = [h.name for h in response.metric_headers]
        return pd.DataFrame(columns=dim_names + met_names)

    dim_names = [h.name for h in response.dimension_headers]
    met_names = [h.name for h in response.metric_headers]

    records = []
    for row in response.rows:
        record: Dict[str, Any] = {}
        for i, dim in enumerate(dim_names):
            record[dim] = row.dimension_values[i].value
        for j, met in enumerate(met_names):
            record[met] = row.metric_values[j].value
        records.append(record)

    df = pd.DataFrame(records)

    # Coerce numeric columns
    for col in met_names:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    return df.reset_index(drop=True)
