"""Tests for analysis/analysis_agent.py."""
from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from analysis.analysis_agent import (
    AnalysisAgent,
    DataBundle,
    _direction,
    _find_col,
    _score_to_grade,
)
from agents.ahrefs_agent import AhrefsReport
from agents.ga4_agent import GA4Report
from agents.gsc_agent import GSCReport


# ── Helpers ────────────────────────────────────────────────────────────────────


def _make_bundle(
    *,
    ahrefs_metrics: dict | None = None,
    metrics_history: pd.DataFrame | None = None,
    organic_keywords: pd.DataFrame | None = None,
    site_audit_issues: pd.DataFrame | None = None,
    gsc_by_query: pd.DataFrame | None = None,
    ga4_channel: pd.DataFrame | None = None,
) -> DataBundle:
    gsc = GSCReport(
        property_url="https://example.com/",
        date_from="2024-01-01",
        date_to="2024-01-31",
        by_query=gsc_by_query if gsc_by_query is not None else pd.DataFrame(),
        by_page=pd.DataFrame(),
        by_country=pd.DataFrame(),
        by_device=pd.DataFrame(),
        by_query_page=pd.DataFrame(),
    )
    ga4 = GA4Report(
        property_id="123",
        date_from="2024-01-01",
        date_to="2024-01-31",
        channel_breakdown=ga4_channel if ga4_channel is not None else pd.DataFrame(),
    )
    ahrefs = AhrefsReport(
        domain="example.com",
        date_from="2024-01-01",
        date_to="2024-01-31",
        metrics=ahrefs_metrics or {"domain_rating": 55, "org_traffic": 10000},
        metrics_history=metrics_history,
        organic_keywords=organic_keywords,
        site_audit_issues=site_audit_issues,
    )
    return DataBundle(gsc=gsc, ga4=ga4, ahrefs=ahrefs)


# ── _direction ─────────────────────────────────────────────────────────────────


class TestDirection:
    def test_positive_is_up(self):
        assert _direction(5.0) == "up"

    def test_negative_is_down(self):
        assert _direction(-3.0) == "down"

    def test_near_zero_is_flat(self):
        assert _direction(0.1) == "flat"
        assert _direction(-0.1) == "flat"


# ── _score_to_grade ────────────────────────────────────────────────────────────


class TestScoreToGrade:
    @pytest.mark.parametrize(
        "score,expected",
        [(95, "A+"), (85, "A"), (75, "B"), (65, "C"), (55, "D"), (30, "F")],
    )
    def test_grade_boundaries(self, score, expected):
        assert _score_to_grade(score) == expected


# ── _find_col ──────────────────────────────────────────────────────────────────


class TestFindCol:
    def test_finds_exact_match(self):
        df = pd.DataFrame({"sessions": [1], "users": [2]})
        assert _find_col(df, ["sessions"]) == "sessions"

    def test_case_insensitive(self):
        df = pd.DataFrame({"Sessions": [1]})
        assert _find_col(df, ["sessions"]) == "Sessions"

    def test_returns_none_when_not_found(self):
        df = pd.DataFrame({"a": [1]})
        assert _find_col(df, ["sessions", "users"]) is None

    def test_returns_first_match(self):
        df = pd.DataFrame({"volume": [1], "sv": [2]})
        assert _find_col(df, ["volume", "sv"]) == "volume"


# ── AnalysisAgent.run ──────────────────────────────────────────────────────────


class TestAnalysisAgentRun:
    def test_run_returns_analysis_result(self):
        bundle = _make_bundle()
        result = AnalysisAgent().run(bundle)
        assert result.domain == "example.com"
        assert result.date_from == "2024-01-01"
        assert result.date_to == "2024-01-31"

    def test_health_score_range(self):
        bundle = _make_bundle(ahrefs_metrics={"domain_rating": 72})
        result = AnalysisAgent().run(bundle)
        assert result.health_score is not None
        assert 0 <= result.health_score.total <= 100

    def test_health_score_grade_present(self):
        bundle = _make_bundle()
        result = AnalysisAgent().run(bundle)
        assert result.health_score.grade in {"A+", "A", "B", "C", "D", "F"}


# ── Keyword opportunities ──────────────────────────────────────────────────────


class TestKeywordOpportunities:
    def _kw_df(self, positions, volumes):
        return pd.DataFrame(
            {
                "keyword": [f"kw_{i}" for i in range(len(positions))],
                "position": positions,
                "volume": volumes,
                "url": ["https://example.com/"] * len(positions),
                "keyword_difficulty": [30] * len(positions),
                "sum_traffic": [v * 0.05 for v in volumes],
            }
        )

    def test_only_includes_position_5_to_20(self):
        kw_df = self._kw_df(
            positions=[1, 5, 12, 20, 21, 50],
            volumes=[1000, 800, 600, 400, 200, 100],
        )
        bundle = _make_bundle(organic_keywords=kw_df)
        result = AnalysisAgent().run(bundle)
        positions = [op.position for op in result.keyword_opportunities]
        assert all(5 <= p <= 20 for p in positions)

    def test_sorted_by_volume_descending(self):
        kw_df = self._kw_df(
            positions=[7, 9, 14, 18],
            volumes=[500, 200, 800, 300],
        )
        bundle = _make_bundle(organic_keywords=kw_df)
        result = AnalysisAgent().run(bundle)
        volumes = [op.volume for op in result.keyword_opportunities]
        assert volumes == sorted(volumes, reverse=True)

    def test_empty_keywords_returns_empty_list(self):
        bundle = _make_bundle(organic_keywords=pd.DataFrame())
        result = AnalysisAgent().run(bundle)
        assert result.keyword_opportunities == []


# ── Anomaly detection ──────────────────────────────────────────────────────────


class TestAnomalyDetection:
    def test_detects_spike(self):
        """A single spike > 2 stdev should be flagged as an anomaly."""
        # 12 months of stable data with one large spike at the end
        values = [100.0] * 11 + [1000.0]
        history = pd.DataFrame({"date": range(12), "org_traffic": values})
        bundle = _make_bundle(metrics_history=history)
        result = AnalysisAgent().run(bundle)
        # At least one anomaly detected
        assert len(result.anomalies) >= 1

    def test_no_anomalies_on_stable_data(self):
        values = [100.0 + i * 2 for i in range(12)]  # gradual growth
        history = pd.DataFrame({"date": range(12), "org_traffic": values})
        bundle = _make_bundle(metrics_history=history)
        result = AnalysisAgent().run(bundle)
        traffic_anomalies = [
            a for a in result.anomalies if "org_traffic" in a.metric
        ]
        assert len(traffic_anomalies) == 0


# ── MoM / YoY deltas ──────────────────────────────────────────────────────────


class TestDeltas:
    def test_mom_delta_calculated(self):
        history = pd.DataFrame(
            {
                "date": range(3),
                "org_traffic": [1000.0, 1100.0, 1210.0],
            }
        )
        bundle = _make_bundle(metrics_history=history)
        result = AnalysisAgent().run(bundle)
        traffic_delta = next(
            (d for d in result.mom_deltas if d.metric == "org_traffic"), None
        )
        assert traffic_delta is not None
        assert pytest.approx(traffic_delta.delta_pct, abs=0.1) == 10.0

    def test_insufficient_history_returns_empty(self):
        # Only one row — can't compute MoM
        history = pd.DataFrame({"date": [0], "org_traffic": [1000.0]})
        bundle = _make_bundle(metrics_history=history)
        result = AnalysisAgent().run(bundle)
        assert result.mom_deltas == []


# ── SEO health score ───────────────────────────────────────────────────────────


class TestSEOHealthScore:
    def test_perfect_dr_gives_max_dr_component(self):
        bundle = _make_bundle(ahrefs_metrics={"domain_rating": 100})
        result = AnalysisAgent().run(bundle)
        assert result.health_score.domain_rating == pytest.approx(30.0)

    def test_zero_dr_gives_zero_component(self):
        bundle = _make_bundle(ahrefs_metrics={"domain_rating": 0})
        result = AnalysisAgent().run(bundle)
        assert result.health_score.domain_rating == pytest.approx(0.0)

    def test_audit_issues_reduce_score(self):
        # 10 errors → 20 pts deducted from 25 → score 5
        issues = pd.DataFrame({"errors": [10], "warnings": [0]})
        bundle = _make_bundle(
            ahrefs_metrics={"domain_rating": 0},
            site_audit_issues=issues,
        )
        result = AnalysisAgent().run(bundle)
        assert result.health_score.audit_issues == pytest.approx(5.0)

    def test_total_is_sum_of_components(self):
        bundle = _make_bundle()
        score = AnalysisAgent().run(bundle).health_score
        expected = (
            score.domain_rating
            + score.traffic_trend
            + score.audit_issues
            + score.backlink_growth
        )
        assert score.total == pytest.approx(expected, abs=0.01)
