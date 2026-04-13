"""
Report writer – Anthropic-powered insight generation.

Serialises the ``AnalysisResult`` into a structured prompt, calls the
Anthropic API (claude-sonnet-4-6 by default), and parses the JSON response
into a ``ReportContent`` object that ``PptxBuilder`` can consume.

The Anthropic call uses prompt caching for the static system instructions
block and streams the response for latency visibility.

Usage
-----
>>> from reports.report_writer import ReportWriter
>>> writer = ReportWriter()
>>> content = await writer.generate(analysis_result, domain="example.com")
>>> content.slides[0].title
'Website Performance Report'
"""
from __future__ import annotations

import json
import logging
import time
from datetime import datetime
from typing import Any, Dict, List, Optional

import anthropic
from pydantic import BaseModel, Field

from analysis.analysis_agent import AnalysisResult
from config import Settings, get_settings

logger = logging.getLogger(__name__)

# ── Pydantic models ────────────────────────────────────────────────────────────


class SlideContent(BaseModel):
    """Data for a single presentation slide."""

    slide_number: int
    slide_type: str          # title | executive_summary | chart | table | text
    title: str
    subtitle: str = ""
    body: str = ""           # main narrative paragraph
    bullets: List[str] = Field(default_factory=list)
    metrics: Dict[str, Any] = Field(default_factory=dict)
    chart_hint: str = ""     # suggestion for visualisation type
    notes: str = ""          # presenter notes


class Recommendation(BaseModel):
    """A single actionable recommendation."""

    priority: int            # 1 = highest
    title: str
    description: str
    expected_impact: str
    effort: str              # low | medium | high
    category: str            # technical | content | links | analytics


class ReportContent(BaseModel):
    """Complete structured report returned by the LLM."""

    meta: Dict[str, Any] = Field(default_factory=dict)
    executive_summary: str = ""
    slides: List[SlideContent] = Field(default_factory=list)
    recommendations: List[Recommendation] = Field(default_factory=list)
    key_wins: List[str] = Field(default_factory=list)
    key_concerns: List[str] = Field(default_factory=list)
    generated_at: datetime = Field(default_factory=datetime.utcnow)
    model_used: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0


# ── Report writer ──────────────────────────────────────────────────────────────

_SYSTEM_PROMPT = """\
You are an expert SEO strategist and data analyst producing a professional
website performance report for a client presentation.

RULES:
1. Respond ONLY with valid JSON — no markdown fences, no prose outside JSON.
2. Keep all copy concise, insightful, and jargon-free for a CMO audience.
3. Highlight wins positively; frame concerns as opportunities.
4. Back every claim with a specific metric from the data provided.
5. Recommendations must be concrete, prioritised, and actionable.
6. Avoid generic advice — every recommendation must reference the client data.

OUTPUT SCHEMA (strict):
{
  "executive_summary": "<2-3 sentence overall narrative>",
  "key_wins": ["<win 1>", "<win 2>", "<win 3>"],
  "key_concerns": ["<concern 1>", "<concern 2>"],
  "slides": [
    {
      "slide_number": 1,
      "slide_type": "title",
      "title": "<report title>",
      "subtitle": "<date range>",
      "body": "",
      "bullets": [],
      "metrics": {},
      "chart_hint": "",
      "notes": "<presenter note>"
    },
    {
      "slide_number": 2,
      "slide_type": "executive_summary",
      "title": "Executive Summary",
      "subtitle": "",
      "body": "<2-3 sentence narrative>",
      "bullets": ["<bullet 1>", "<bullet 2>", "<bullet 3>"],
      "metrics": {
        "organic_clicks": {"value": 0, "mom_delta_pct": 0.0, "yoy_delta_pct": 0.0},
        "sessions": {"value": 0, "mom_delta_pct": 0.0},
        "domain_rating": {"value": 0},
        "health_score": {"value": 0, "grade": ""}
      },
      "chart_hint": "kpi_cards",
      "notes": ""
    },
    {
      "slide_number": 3,
      "slide_type": "chart",
      "title": "Organic Traffic Trend",
      "subtitle": "Month-over-month & year-over-year",
      "body": "<narrative>",
      "bullets": [],
      "metrics": {},
      "chart_hint": "line_chart",
      "notes": ""
    },
    {
      "slide_number": 4,
      "slide_type": "table",
      "title": "Search Console Performance",
      "subtitle": "Top queries & pages",
      "body": "<narrative>",
      "bullets": ["<insight 1>", "<insight 2>"],
      "metrics": {},
      "chart_hint": "table",
      "notes": ""
    },
    {
      "slide_number": 5,
      "slide_type": "table",
      "title": "Keyword Opportunities",
      "subtitle": "Rankings 5–20 with high-volume potential",
      "body": "<narrative>",
      "bullets": ["<opportunity 1>", "<opportunity 2>", "<opportunity 3>"],
      "metrics": {},
      "chart_hint": "ranked_table",
      "notes": ""
    },
    {
      "slide_number": 6,
      "slide_type": "chart",
      "title": "Backlink Profile",
      "subtitle": "Domain Rating & referring-domain growth",
      "body": "<narrative>",
      "bullets": ["<insight 1>", "<insight 2>"],
      "metrics": {"domain_rating": {"value": 0}},
      "chart_hint": "combo_bar_line",
      "notes": ""
    },
    {
      "slide_number": 7,
      "slide_type": "text",
      "title": "Technical SEO Health",
      "subtitle": "Site audit summary",
      "body": "<narrative>",
      "bullets": ["<issue 1>", "<issue 2>", "<issue 3>"],
      "metrics": {"health_score": {"value": 0, "grade": ""}},
      "chart_hint": "donut",
      "notes": ""
    },
    {
      "slide_number": 8,
      "slide_type": "text",
      "title": "Recommendations & Next Steps",
      "subtitle": "Priority actions for next 30 days",
      "body": "<brief intro>",
      "bullets": ["<rec 1>", "<rec 2>", "<rec 3>", "<rec 4>", "<rec 5>"],
      "metrics": {},
      "chart_hint": "",
      "notes": ""
    }
  ],
  "recommendations": [
    {
      "priority": 1,
      "title": "<short title>",
      "description": "<2-3 sentence description>",
      "expected_impact": "<what will improve and by how much>",
      "effort": "low|medium|high",
      "category": "technical|content|links|analytics"
    }
  ]
}
"""


class ReportWriter:
    """Generate structured report content using the Anthropic API.

    Parameters
    ----------
    settings:
        Application settings.  Defaults to global singleton.
    """

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self._settings = settings or get_settings()
        self._client = anthropic.Anthropic(
            api_key=self._settings.anthropic_api_key
        )

    async def generate(
        self,
        analysis: AnalysisResult,
        domain: str,
        client_name: str = "",
    ) -> ReportContent:
        """Generate the full report content from an AnalysisResult.

        Parameters
        ----------
        analysis:
            Output of ``AnalysisAgent.run()``.
        domain:
            Target domain string.
        client_name:
            Optional client / brand name for the cover slide.

        Returns
        -------
        ReportContent
            Fully populated report model ready for ``PptxBuilder``.
        """
        logger.info(
            "ReportWriter generate – domain=%s model=%s",
            domain,
            self._settings.anthropic_model,
        )

        user_prompt = _build_user_prompt(
            analysis=analysis,
            domain=domain,
            client_name=client_name,
        )

        t0 = time.monotonic()
        message = self._client.messages.create(
            model=self._settings.anthropic_model,
            max_tokens=8192,
            system=[
                {
                    "type": "text",
                    "text": _SYSTEM_PROMPT,
                    "cache_control": {"type": "ephemeral"},   # prompt caching
                }
            ],
            messages=[{"role": "user", "content": user_prompt}],
        )
        elapsed_ms = (time.monotonic() - t0) * 1000

        logger.info(
            "Anthropic call complete – %.0f ms  in=%d out=%d",
            elapsed_ms,
            message.usage.input_tokens,
            message.usage.output_tokens,
        )

        raw_json = message.content[0].text
        content = _parse_report_content(raw_json)
        content.meta = {
            "domain": domain,
            "client_name": client_name or domain,
            "date_from": analysis.date_from,
            "date_to": analysis.date_to,
            "generated_at": analysis.analysed_at.isoformat(),
        }
        content.model_used = self._settings.anthropic_model
        content.prompt_tokens = message.usage.input_tokens
        content.completion_tokens = message.usage.output_tokens

        return content


# ── Prompt builder ─────────────────────────────────────────────────────────────


def _build_user_prompt(
    analysis: AnalysisResult,
    domain: str,
    client_name: str,
) -> str:
    """Serialise the AnalysisResult into a compact, structured prompt."""

    parts: List[str] = [
        f"DOMAIN: {domain}",
        f"CLIENT: {client_name or domain}",
        f"PERIOD: {analysis.date_from} to {analysis.date_to}",
        "",
        "## SUMMARY STATS",
        json.dumps(analysis.summary_stats, indent=2),
        "",
        "## HEALTH SCORE",
        analysis.health_score.model_dump_json(indent=2)
        if analysis.health_score
        else "{}",
        "",
        "## MoM DELTAS (top 10 by absolute change)",
    ]

    # Sort by absolute delta and include top 10
    mom_sorted = sorted(
        analysis.mom_deltas, key=lambda d: abs(d.delta_pct), reverse=True
    )[:10]
    parts.append(
        json.dumps([d.model_dump() for d in mom_sorted], indent=2)
    )

    parts += [
        "",
        "## YoY DELTAS (top 10 by absolute change)",
    ]
    yoy_sorted = sorted(
        analysis.yoy_deltas, key=lambda d: abs(d.delta_pct), reverse=True
    )[:10]
    parts.append(
        json.dumps([d.model_dump() for d in yoy_sorted], indent=2)
    )

    parts += [
        "",
        "## ANOMALIES DETECTED",
        json.dumps(
            [a.model_dump() for a in analysis.anomalies[:10]], indent=2
        ),
        "",
        "## KEYWORD OPPORTUNITIES (top 20)",
        json.dumps(
            [k.model_dump() for k in analysis.keyword_opportunities[:20]],
            indent=2,
        ),
        "",
        "Generate the report JSON now.",
    ]

    return "\n".join(parts)


# ── JSON parser ────────────────────────────────────────────────────────────────


def _parse_report_content(raw: str) -> ReportContent:
    """Parse raw LLM JSON into a ReportContent model."""
    # Strip any accidental markdown fences
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        text = "\n".join(
            line for line in lines
            if not line.startswith("```")
        ).strip()

    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        logger.error(
            "Failed to parse Anthropic JSON response: %s\nRaw: %s",
            exc,
            text[:500],
        )
        # Return a minimal fallback so the pipeline doesn't crash
        return ReportContent(
            executive_summary="Report generation encountered a parsing error.",
            slides=[
                SlideContent(
                    slide_number=1,
                    slide_type="title",
                    title="Website Performance Report",
                    subtitle="",
                )
            ],
        )

    slides = [SlideContent(**s) for s in data.get("slides", [])]
    recommendations = [
        Recommendation(**r) for r in data.get("recommendations", [])
    ]

    return ReportContent(
        executive_summary=data.get("executive_summary", ""),
        key_wins=data.get("key_wins", []),
        key_concerns=data.get("key_concerns", []),
        slides=slides,
        recommendations=recommendations,
    )
