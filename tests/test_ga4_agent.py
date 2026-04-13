"""Tests for agents/ga4_agent.py."""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from agents.ga4_agent import GA4Agent, _response_to_dataframe


# ── _response_to_dataframe ─────────────────────────────────────────────────────


class TestResponseToDataframe:
    def _make_response(self, dim_names, met_names, rows):
        """Construct a minimal fake RunReportResponse."""
        response = MagicMock()
        response.dimension_headers = [MagicMock(name=n) for n in dim_names]
        response.metric_headers = [MagicMock(name=n) for n in met_names]

        fake_rows = []
        for row_data in rows:
            row = MagicMock()
            row.dimension_values = [
                MagicMock(value=row_data[d]) for d in dim_names
            ]
            row.metric_values = [
                MagicMock(value=str(row_data[m])) for m in met_names
            ]
            fake_rows.append(row)
        response.rows = fake_rows
        return response

    def test_empty_response_returns_empty_df(self):
        response = MagicMock()
        response.dimension_headers = [MagicMock(name="date")]
        response.metric_headers = [MagicMock(name="sessions")]
        response.rows = []
        df = _response_to_dataframe(response)
        assert list(df.columns) == ["date", "sessions"]
        assert len(df) == 0

    def test_parses_rows_correctly(self):
        response = self._make_response(
            dim_names=["date"],
            met_names=["sessions", "activeUsers"],
            rows=[{"date": "20240101", "sessions": "100", "activeUsers": "80"}],
        )
        df = _response_to_dataframe(response)
        assert len(df) == 1
        assert df.loc[0, "sessions"] == 100.0
        assert df.loc[0, "activeUsers"] == 80.0

    def test_multi_dimension(self):
        response = self._make_response(
            dim_names=["sessionDefaultChannelGroup", "deviceCategory"],
            met_names=["sessions"],
            rows=[
                {
                    "sessionDefaultChannelGroup": "Organic Search",
                    "deviceCategory": "desktop",
                    "sessions": "500",
                }
            ],
        )
        df = _response_to_dataframe(response)
        assert df.loc[0, "sessionDefaultChannelGroup"] == "Organic Search"
        assert df.loc[0, "deviceCategory"] == "desktop"
        assert df.loc[0, "sessions"] == 500.0

    def test_metric_coerced_to_numeric(self):
        response = self._make_response(
            dim_names=["date"],
            met_names=["sessions"],
            rows=[{"date": "20240101", "sessions": "999"}],
        )
        df = _response_to_dataframe(response)
        assert pd.api.types.is_numeric_dtype(df["sessions"])


# ── GA4Agent ───────────────────────────────────────────────────────────────────


@pytest.fixture()
def mock_settings():
    s = MagicMock()
    s.ga4_property_id = "123456789"
    s.ga4_property_name = "properties/123456789"
    return s


@pytest.fixture()
def mock_oauth():
    mgr = MagicMock()
    mgr.get_ga4_credentials.return_value = MagicMock()
    return mgr


@pytest.fixture()
def agent(mock_settings, mock_oauth):
    return GA4Agent(settings=mock_settings, oauth_manager=mock_oauth)


def _empty_ga4_response():
    """Return a RunReportResponse with no rows."""
    resp = MagicMock()
    resp.dimension_headers = []
    resp.metric_headers = []
    resp.rows = []
    return resp


class TestGA4AgentFetch:
    @pytest.mark.asyncio
    async def test_fetch_returns_ga4_report(self, agent):
        """All DataFrames should be populated (even if empty)."""
        with patch(
            "agents.ga4_agent.BetaAnalyticsDataClient",
        ) as MockClient:
            instance = MockClient.return_value
            instance.run_report.return_value = _empty_ga4_response()

            # Force client creation with mock
            agent._client = instance
            report = await agent.fetch("2024-01-01", "2024-01-31")

        assert report.property_id == "123456789"
        assert isinstance(report.sessions_over_time, pd.DataFrame)
        assert isinstance(report.channel_breakdown, pd.DataFrame)
        assert isinstance(report.top_pages, pd.DataFrame)
        assert isinstance(report.conversions, pd.DataFrame)

    @pytest.mark.asyncio
    async def test_fetch_uses_correct_property_name(self, agent):
        with patch(
            "agents.ga4_agent.BetaAnalyticsDataClient",
        ):
            from google.analytics.data_v1beta.types import RunReportRequest

            captured = []

            def capture_request(req):
                captured.append(req)
                return _empty_ga4_response()

            mock_client = MagicMock()
            mock_client.run_report.side_effect = capture_request
            agent._client = mock_client

            await agent.fetch("2024-01-01", "2024-01-31")

        assert len(captured) > 0
        assert all(r.property == "properties/123456789" for r in captured)
