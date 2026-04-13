"""
Analysis agent.

Consumes the raw DataFrames returned by the three data agents and produces:

  - A ``MetricDeltas`` dict with MoM and YoY percentage changes for every
    key metric.
  - A list of ``Anomaly`` objects (any metric more than 2 standard deviations
    from its 3-month rolling mean).
  - A ranked list of ``KeywordOpportunity`` objects (keywords ranking 5–20,
    sorted by search volume descending).
  - An ``SEOHealthScore`` (0–100) built from:
      • Domain Rating (0–30 pts)
      • Organic traffic trend (0–25 pts)
      • Site audit issues (0–25 pts)
      • Backlink growth (0–20 pts)

All outputs are wrapped in an ``AnalysisResult`` pydantic model.

Usage
-----
>>> from analysis.analysis_agent import AnalysisAgent, DataBundle
>>> bundle = DataBundle(gsc=gsc_report, ga4=ga4_report, ahrefs=ahrefs_report)
>>> result = AnalysisAgent().run(bundle)
>>> result.health_score.total
72
"""
from __future__ import annotations

import logging
import math
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from agents.ahrefs_agent import AhrefsReport
from agents.ga4_agent import GA4Report
from agents.gsc_agent import GSCReport

logger = logging.getLogger(__name__)

# ── Pydantic models ────────────────────────────────────────────────────────────


class MetricDelta(BaseModel):
    """Percentage change for a single metric."""

    metric: str
    current: float
    previous: float
    delta_pct: float         # (current - previous) / previous * 100
    direction: str           # "up" | "down" | "flat"


class Anomaly(BaseModel):
    """A data point deviating more than ``threshold`` stdev from its mean."""

    metric: str
    date: Optional[str] = None
    value: float
    rolling_mean: float
    rolling_std: float
    z_score: float
    threshold: float = 2.0


class KeywordOpportunity(BaseModel):
    """A keyword ranking 5–20 with meaningful search volume."""

    keyword: str
    position: float
    volume: int
    url: str = ""
    difficulty: float = 0.0
    current_traffic: float = 0.0


class SEOHealthScore(BaseModel):
    """Composite SEO health score broken into four components."""

    domain_rating: float        # 0–30
    traffic_trend: float        # 0–25
    audit_issues: float         # 0–25
    backlink_growth: float      # 0–20
    total: float                # 0–100
    grade: str                  # A+, A, B, C, D, F


class AnalysisResult(BaseModel):
    """Full output of the AnalysisAgent."""

    domain: str
    date_from: str
    date_to: str
    mom_deltas: List[MetricDelta] = Field(default_factory=list)
    yoy_deltas: List[MetricDelta] = Field(default_factory=list)
    anomalies: List[Anomaly] = Field(default_factory=list)
    keyword_opportunities: List[KeywordOpportunity] = Field(default_factory=list)
    health_score: Optional[SEOHealthScore] = None
    analysed_at: datetime = Field(default_factory=datetime.utcnow)
    summary_stats: Dict[str, Any] = Field(default_factory=dict)


class DataBundle(BaseModel):
    """Holds the raw reports from all three data agents."""

    gsc: GSCReport
    ga4: GA4Report
    ahrefs: AhrefsReport

    class Config:
        arbitrary_types_allowed = True


# ── Agent ──────────────────────────────────────────────────────────────────────


class AnalysisAgent:
    """Transform raw data into actionable SEO insights."""

    # Keyword ranking range considered "opportunity"
    OPPORTUNITY_POSITION_MIN = 5
    OPPORTUNITY_POSITION_MAX = 20

    # Anomaly threshold in standard deviations
    ANOMALY_THRESHOLD = 2.0

    # Rolling window for anomaly detection (months)
    ROLLING_WINDOW = 3

    def run(self, bundle: DataBundle) -> AnalysisResult:
        """Execute the full analysis pipeline.

        Parameters
        ----------
        bundle:
            Raw DataFrames from all three data agents.

        Returns
        -------
        AnalysisResult
            Complete analysis output.
        """
        domain = bundle.ahrefs.domain
        logger.info("Analysis start – domain=%s", domain)

        result = AnalysisResult(
            domain=domain,
            date_from=bundle.ahrefs.date_from,
            date_to=bundle.ahrefs.date_to,
        )

        result.mom_deltas = self._compute_mom_deltas(bundle)
        result.yoy_deltas = self._compute_yoy_deltas(bundle)
        result.anomalies = self._detect_anomalies(bundle)
        result.keyword_opportunities = self._rank_opportunities(bundle)
        result.health_score = self._compute_health_score(bundle)
        result.summary_stats = self._build_summary_stats(bundle)

        logger.info(
            "Analysis complete – health=%s, opportunities=%d, anomalies=%d",
            result.health_score.grade if result.health_score else "N/A",
            len(result.keyword_opportunities),
            len(result.anomalies),
        )
        return result

    # ── MoM / YoY deltas ──────────────────────────────────────────────────────

    def _compute_mom_deltas(self, bundle: DataBundle) -> List[MetricDelta]:
        """Month-over-month deltas using Ahrefs metrics history."""
        history = bundle.ahrefs.metrics_history
        if history is None or history.empty:
            return []
        return self._deltas_from_history(history, label="MoM", periods=1)

    def _compute_yoy_deltas(self, bundle: DataBundle) -> List[MetricDelta]:
        """Year-over-year deltas using Ahrefs metrics history."""
        history = bundle.ahrefs.metrics_history
        if history is None or history.empty:
            return []
        return self._deltas_from_history(history, label="YoY", periods=12)

    def _deltas_from_history(
        self,
        history: pd.DataFrame,
        label: str,
        periods: int,
    ) -> List[MetricDelta]:
        numeric_cols = history.select_dtypes(include="number").columns.tolist()
        date_col = _detect_date_column(history)
        if date_col:
            history = history.sort_values(date_col)

        deltas: List[MetricDelta] = []
        for col in numeric_cols:
            series = history[col].dropna()
            if len(series) < periods + 1:
                continue
            current = float(series.iloc[-1])
            previous = float(series.iloc[-1 - periods])
            if previous == 0:
                continue
            delta_pct = (current - previous) / abs(previous) * 100
            deltas.append(
                MetricDelta(
                    metric=col,
                    current=current,
                    previous=previous,
                    delta_pct=round(delta_pct, 2),
                    direction=_direction(delta_pct),
                )
            )
        return deltas

    # ── Anomaly detection ──────────────────────────────────────────────────────

    def _detect_anomalies(self, bundle: DataBundle) -> List[Anomaly]:
        """Find data points > 2 stdev from the 3-month rolling mean."""
        anomalies: List[Anomaly] = []

        sources = {
            "ahrefs_metrics": bundle.ahrefs.metrics_history,
            "ahrefs_dr": bundle.ahrefs.domain_rating_history,
        }

        # Add GSC time series if available
        if bundle.gsc.by_query is not None and not bundle.gsc.by_query.empty:
            sources["gsc_clicks"] = bundle.gsc.by_query

        for source_name, df in sources.items():
            if df is None or df.empty:
                continue
            date_col = _detect_date_column(df)
            if date_col:
                df = df.sort_values(date_col)

            numeric_cols = df.select_dtypes(include="number").columns
            for col in numeric_cols:
                series = df[col].dropna()
                if len(series) < self.ROLLING_WINDOW + 1:
                    continue

                rolling_mean = series.rolling(self.ROLLING_WINDOW).mean()
                rolling_std = series.rolling(self.ROLLING_WINDOW).std()

                for idx in series.index:
                    mean = rolling_mean.get(idx)
                    std = rolling_std.get(idx)
                    if mean is None or std is None or std == 0 or math.isnan(std):
                        continue
                    z = (series[idx] - mean) / std
                    if abs(z) > self.ANOMALY_THRESHOLD:
                        date_val = (
                            str(df.loc[idx, date_col])
                            if date_col and date_col in df.columns
                            else None
                        )
                        anomalies.append(
                            Anomaly(
                                metric=f"{source_name}.{col}",
                                date=date_val,
                                value=round(float(series[idx]), 4),
                                rolling_mean=round(float(mean), 4),
                                rolling_std=round(float(std), 4),
                                z_score=round(float(z), 3),
                                threshold=self.ANOMALY_THRESHOLD,
                            )
                        )
        return anomalies

    # ── Keyword opportunities ──────────────────────────────────────────────────

    def _rank_opportunities(self, bundle: DataBundle) -> List[KeywordOpportunity]:
        """Return keywords ranking 5–20, sorted by volume descending."""
        kw_df = bundle.ahrefs.organic_keywords
        if kw_df is None or kw_df.empty:
            return []

        # Normalise column names to lower-case
        kw_df = kw_df.copy()
        kw_df.columns = [c.lower() for c in kw_df.columns]

        pos_col = _find_col(kw_df, ["position", "pos", "rank"])
        vol_col = _find_col(kw_df, ["volume", "search_volume", "sv"])
        kw_col = _find_col(kw_df, ["keyword", "query", "term"])

        if not pos_col or not vol_col or not kw_col:
            logger.warning(
                "Cannot build opportunities – missing columns in organic_keywords. "
                "Found: %s",
                list(kw_df.columns),
            )
            return []

        mask = (
            (kw_df[pos_col] >= self.OPPORTUNITY_POSITION_MIN)
            & (kw_df[pos_col] <= self.OPPORTUNITY_POSITION_MAX)
        )
        opp_df = kw_df[mask].sort_values(vol_col, ascending=False)

        opportunities: List[KeywordOpportunity] = []
        for _, row in opp_df.iterrows():
            opportunities.append(
                KeywordOpportunity(
                    keyword=str(row[kw_col]),
                    position=float(row[pos_col]),
                    volume=int(row.get(vol_col, 0)),
                    url=str(row.get("url", "")),
                    difficulty=float(row.get("keyword_difficulty", 0.0)),
                    current_traffic=float(row.get("sum_traffic", 0.0)),
                )
            )
        return opportunities

    # ── SEO health score ───────────────────────────────────────────────────────

    def _compute_health_score(self, bundle: DataBundle) -> SEOHealthScore:
        """Calculate composite health score (0–100)."""

        # ── Domain Rating component (0–30) ────────────────────────────────────
        dr = float(bundle.ahrefs.metrics.get("domain_rating", 0))
        dr_score = min(30.0, dr * 0.30)   # DR 100 → 30 pts

        # ── Organic traffic trend (0–25) ──────────────────────────────────────
        history = bundle.ahrefs.metrics_history
        traffic_score = 12.5  # neutral baseline
        if history is not None and not history.empty:
            traffic_col = _find_col(
                history,
                ["org_traffic", "organic_traffic", "traffic"],
            )
            if traffic_col and len(history) >= 2:
                last = float(history[traffic_col].iloc[-1])
                prev = float(history[traffic_col].iloc[-2])
                if prev > 0:
                    pct_change = (last - prev) / prev
                    # ±20 % change maps to ±12.5 pts around neutral 12.5
                    traffic_score = 12.5 + min(12.5, max(-12.5, pct_change * 62.5))

        # ── Site audit issues (0–25) ───────────────────────────────────────────
        audit_score = 25.0   # perfect if no issues
        issues_df = bundle.ahrefs.site_audit_issues
        if issues_df is not None and not issues_df.empty:
            errors_col = _find_col(issues_df, ["errors", "error_count", "critical"])
            warnings_col = _find_col(issues_df, ["warnings", "warning_count"])
            errors = int(issues_df[errors_col].sum()) if errors_col else 0
            warnings = int(issues_df[warnings_col].sum()) if warnings_col else 0
            # Deduct: each error costs 2 pts, each warning costs 0.5 pt (cap deduction at 25)
            deduction = min(25.0, errors * 2.0 + warnings * 0.5)
            audit_score = max(0.0, 25.0 - deduction)

        # ── Backlink growth (0–20) ────────────────────────────────────────────
        backlink_score = 10.0  # neutral baseline
        rd_history = bundle.ahrefs.metrics_history
        if rd_history is not None and not rd_history.empty:
            rd_col = _find_col(
                rd_history,
                ["referring_domains", "ref_domains", "refdomains"],
            )
            if rd_col and len(rd_history) >= 2:
                last_rd = float(rd_history[rd_col].iloc[-1])
                prev_rd = float(rd_history[rd_col].iloc[-2])
                if prev_rd > 0:
                    pct_change = (last_rd - prev_rd) / prev_rd
                    backlink_score = 10.0 + min(10.0, max(-10.0, pct_change * 50.0))

        total = dr_score + traffic_score + audit_score + backlink_score

        return SEOHealthScore(
            domain_rating=round(dr_score, 1),
            traffic_trend=round(traffic_score, 1),
            audit_issues=round(audit_score, 1),
            backlink_growth=round(backlink_score, 1),
            total=round(total, 1),
            grade=_score_to_grade(total),
        )

    # ── Summary stats ──────────────────────────────────────────────────────────

    def _build_summary_stats(self, bundle: DataBundle) -> Dict[str, Any]:
        stats: Dict[str, Any] = {}

        # GSC top-level
        gsc = bundle.gsc
        if gsc.by_query is not None and not gsc.by_query.empty:
            stats["gsc_total_clicks"] = int(gsc.by_query["clicks"].sum())
            stats["gsc_total_impressions"] = int(gsc.by_query["impressions"].sum())
            stats["gsc_avg_ctr"] = round(float(gsc.by_query["ctr"].mean()), 4)
            stats["gsc_avg_position"] = round(float(gsc.by_query["position"].mean()), 2)
            stats["gsc_query_count"] = len(gsc.by_query)

        # GA4 top-level
        ga4 = bundle.ga4
        if ga4.channel_breakdown is not None and not ga4.channel_breakdown.empty:
            cb = ga4.channel_breakdown
            sess_col = _find_col(cb, ["sessions"])
            if sess_col:
                stats["ga4_total_sessions"] = int(cb[sess_col].sum())

        # Ahrefs top-level
        stats["ahrefs_domain_rating"] = bundle.ahrefs.metrics.get("domain_rating")
        stats["ahrefs_organic_traffic"] = bundle.ahrefs.metrics.get("org_traffic")
        stats["ahrefs_referring_domains"] = bundle.ahrefs.metrics.get("referring_domains")
        stats["ahrefs_organic_keywords"] = bundle.ahrefs.metrics.get("org_keywords")

        return stats


# ── Utility helpers ────────────────────────────────────────────────────────────


def _direction(delta_pct: float) -> str:
    if delta_pct > 0.5:
        return "up"
    if delta_pct < -0.5:
        return "down"
    return "flat"


def _score_to_grade(score: float) -> str:
    if score >= 90:
        return "A+"
    if score >= 80:
        return "A"
    if score >= 70:
        return "B"
    if score >= 60:
        return "C"
    if score >= 50:
        return "D"
    return "F"


def _detect_date_column(df: pd.DataFrame) -> Optional[str]:
    """Return the name of the first column that looks like a date."""
    for candidate in ("date", "month", "week", "period", "created_at"):
        if candidate in df.columns:
            return candidate
    # Fall back: any column whose dtype is datetime
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col
    return None


def _find_col(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    """Return the first column name (case-insensitive) that exists in *df*."""
    lower_map = {c.lower(): c for c in df.columns}
    for c in candidates:
        if c.lower() in lower_map:
            return lower_map[c.lower()]
    return None
