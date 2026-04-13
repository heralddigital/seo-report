"""Tests for agents/gsc_agent.py."""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from agents.gsc_agent import GSCAgent, _rows_to_dataframe


# ── _rows_to_dataframe ─────────────────────────────────────────────────────────


class TestRowsToDataframe:
    def test_empty_rows_returns_correct_columns(self):
        df = _rows_to_dataframe([], ["query"])
        assert list(df.columns) == ["query", "clicks", "impressions", "ctr", "position"]
        assert len(df) == 0

    def test_multi_dimension_empty(self):
        df = _rows_to_dataframe([], ["query", "page"])
        assert "query" in df.columns
        assert "page" in df.columns

    def test_normal_rows_parsed_correctly(self):
        rows = [
            {
                "keys": ["example keyword"],
                "clicks": 42,
                "impressions": 1000,
                "ctr": 0.042,
                "position": 3.7,
            }
        ]
        df = _rows_to_dataframe(rows, ["query"])
        assert len(df) == 1
        assert df.loc[0, "query"] == "example keyword"
        assert df.loc[0, "clicks"] == 42
        assert df.loc[0, "impressions"] == 1000
        assert pytest.approx(df.loc[0, "ctr"], abs=1e-6) == 0.042
        assert pytest.approx(df.loc[0, "position"], abs=0.01) == 3.7

    def test_multiple_dimensions_in_keys(self):
        rows = [{"keys": ["kw", "https://example.com/"], "clicks": 10, "impressions": 100, "ctr": 0.1, "position": 5.0}]
        df = _rows_to_dataframe(rows, ["query", "page"])
        assert df.loc[0, "query"] == "kw"
        assert df.loc[0, "page"] == "https://example.com/"

    def test_sorted_by_clicks_descending(self):
        rows = [
            {"keys": ["low"], "clicks": 5, "impressions": 50, "ctr": 0.1, "position": 10.0},
            {"keys": ["high"], "clicks": 100, "impressions": 500, "ctr": 0.2, "position": 2.0},
        ]
        df = _rows_to_dataframe(rows, ["query"])
        assert df.iloc[0]["query"] == "high"

    def test_missing_keys_field_handled(self):
        rows = [{"clicks": 1, "impressions": 10, "ctr": 0.1, "position": 5.0}]
        df = _rows_to_dataframe(rows, ["query"])
        assert len(df) == 1
        assert pd.isna(df.loc[0, "query"]) or df.loc[0, "query"] is None


# ── GSCAgent ───────────────────────────────────────────────────────────────────


@pytest.fixture()
def mock_settings():
    s = MagicMock()
    s.gsc_property_url = "https://www.example.com/"
    return s


@pytest.fixture()
def mock_oauth():
    mgr = MagicMock()
    mgr.get_gsc_credentials.return_value = MagicMock()
    return mgr


@pytest.fixture()
def agent(mock_settings, mock_oauth):
    return GSCAgent(settings=mock_settings, oauth_manager=mock_oauth)


class TestGSCAgentFetch:
    @pytest.mark.asyncio
    async def test_fetch_returns_gsc_report(self, agent):
        """fetch() should return a GSCReport with five DataFrames."""
        fake_response = {
            "rows": [
                {
                    "keys": ["seo tool"],
                    "clicks": 120,
                    "impressions": 2000,
                    "ctr": 0.06,
                    "position": 4.5,
                }
            ]
        }

        with patch(
            "agents.gsc_agent.build",
            return_value=_mock_gsc_service(fake_response),
        ):
            report = await agent.fetch("2024-01-01", "2024-01-31")

        assert report.property_url == "https://www.example.com/"
        assert report.date_from == "2024-01-01"
        assert report.date_to == "2024-01-31"
        assert isinstance(report.by_query, pd.DataFrame)
        assert isinstance(report.by_page, pd.DataFrame)
        assert isinstance(report.by_country, pd.DataFrame)
        assert isinstance(report.by_device, pd.DataFrame)
        assert isinstance(report.by_query_page, pd.DataFrame)

    @pytest.mark.asyncio
    async def test_fetch_uses_provided_property_url(self, agent):
        with patch(
            "agents.gsc_agent.build",
            return_value=_mock_gsc_service({}),
        ):
            report = await agent.fetch(
                "2024-01-01",
                "2024-01-31",
                property_url="https://override.com/",
            )
        assert report.property_url == "https://override.com/"

    @pytest.mark.asyncio
    async def test_empty_api_response_returns_empty_dataframe(self, agent):
        with patch(
            "agents.gsc_agent.build",
            return_value=_mock_gsc_service({}),
        ):
            report = await agent.fetch("2024-01-01", "2024-01-31")
        assert len(report.by_query) == 0


# ── Helpers ────────────────────────────────────────────────────────────────────


def _mock_gsc_service(response: dict):
    """Build a minimal mock of the Search Console service."""
    mock_result = MagicMock()
    mock_result.execute.return_value = response

    mock_query = MagicMock()
    mock_query.return_value = mock_result

    mock_analytics = MagicMock()
    mock_analytics.query = mock_query

    mock_service = MagicMock()
    mock_service.searchanalytics.return_value = mock_analytics
    return mock_service
