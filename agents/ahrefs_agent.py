"""
Ahrefs data agent – powered by the MCP Python SDK.

Connects to the Ahrefs MCP server (stdio or HTTP/SSE transport) and calls
the following tools in sequence, then returns normalised pandas DataFrames
wrapped in an ``AhrefsReport``:

  1.  site-explorer-metrics
  2.  site-explorer-metrics-history
  3.  site-explorer-organic-keywords   (limit 100)
  4.  site-explorer-top-pages          (limit 20)
  5.  site-explorer-referring-domains  (limit 50)
  6.  site-explorer-backlinks-stats
  7.  site-explorer-domain-rating-history
  8.  rank-tracker-overview
  9.  site-audit-issues
  10. gsc-performance-history

All MCP tool calls are wrapped with ``tenacity`` retry logic (3 attempts,
exponential back-off).

Usage
-----
>>> from agents.ahrefs_agent import AhrefsAgent
>>> agent = AhrefsAgent()
>>> report = await agent.fetch(
...     domain="example.com",
...     date_from="2024-01-01",
...     date_to="2024-01-31",
... )
>>> report.organic_keywords.head()
"""
from __future__ import annotations

import json
import logging
import os
import time
from datetime import datetime
from typing import Any, Dict, List, Optional

import pandas as pd
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from pydantic import BaseModel, Field
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from config import Settings, get_settings

logger = logging.getLogger(__name__)

# ── Pydantic models ────────────────────────────────────────────────────────────


class AhrefsReport(BaseModel):
    """Container for all Ahrefs DataFrames for a given domain + date range."""

    domain: str
    date_from: str
    date_to: str
    # Scalar metrics snapshot
    metrics: Dict[str, Any] = Field(default_factory=dict)
    # Time-series DataFrames
    metrics_history: Any = None           # pd.DataFrame
    organic_keywords: Any = None          # pd.DataFrame
    top_pages: Any = None                 # pd.DataFrame
    referring_domains: Any = None         # pd.DataFrame
    backlinks_stats: Dict[str, Any] = Field(default_factory=dict)
    domain_rating_history: Any = None     # pd.DataFrame
    rank_tracker: Any = None              # pd.DataFrame
    site_audit_issues: Any = None         # pd.DataFrame
    gsc_performance_history: Any = None   # pd.DataFrame
    fetched_at: datetime = Field(default_factory=datetime.utcnow)

    class Config:
        arbitrary_types_allowed = True


# ── Agent ──────────────────────────────────────────────────────────────────────


class AhrefsAgent:
    """Fetch Ahrefs data via the MCP Python SDK.

    Parameters
    ----------
    settings:
        Application settings.  Defaults to global singleton.
    transport:
        ``"stdio"`` (default) or ``"http"``.  When ``"http"`` is selected
        ``settings.ahrefs_mcp_http_url`` must be set.
    """

    def __init__(
        self,
        settings: Optional[Settings] = None,
        transport: str = "stdio",
    ) -> None:
        self._settings = settings or get_settings()
        self._transport = transport

    # ── Public API ─────────────────────────────────────────────────────────────

    async def fetch(
        self,
        domain: str,
        date_from: str,
        date_to: str,
    ) -> AhrefsReport:
        """Fetch all Ahrefs data for *domain* over the given date range.

        Parameters
        ----------
        domain:
            Root domain without protocol, e.g. ``"example.com"``.
        date_from / date_to:
            ISO-8601 date strings (``YYYY-MM-DD``).
        """
        logger.info(
            "Ahrefs fetch start – domain=%s  %s → %s",
            domain,
            date_from,
            date_to,
        )

        report = AhrefsReport(
            domain=domain,
            date_from=date_from,
            date_to=date_to,
        )

        async with self._session() as session:
            await self._populate_report(
                session, report, domain, date_from, date_to
            )

        logger.info(
            "Ahrefs fetch complete – %d keyword rows",
            len(report.organic_keywords) if report.organic_keywords is not None else 0,
        )
        return report

    # ── Session factory ────────────────────────────────────────────────────────

    def _session(self):
        """Return a context manager that yields an initialised MCP ClientSession."""
        if self._transport == "http":
            return self._http_session()
        return self._stdio_session()

    def _stdio_session(self):
        """Open a stdio-transport session."""
        env = {**os.environ, "AHREFS_API_KEY": self._settings.ahrefs_api_key}
        server_params = StdioServerParameters(
            command=self._settings.ahrefs_mcp_command,
            args=[],
            env=env,
        )
        return _StdioSessionContext(server_params)

    def _http_session(self):
        """Open an HTTP/SSE-transport session."""
        if not self._settings.ahrefs_mcp_http_url:
            raise ValueError(
                "AHREFS_MCP_HTTP_URL must be set to use HTTP transport."
            )
        return _HttpSessionContext(self._settings.ahrefs_mcp_http_url)

    # ── Data population ────────────────────────────────────────────────────────

    async def _populate_report(
        self,
        session: ClientSession,
        report: AhrefsReport,
        domain: str,
        date_from: str,
        date_to: str,
    ) -> None:
        target = domain  # bare domain → mode=subdomains covers all subdomains
        mode = "subdomains"

        # 1. Current metrics snapshot
        raw = await _call_tool(
            session,
            "site-explorer-metrics",
            {"target": target, "date": date_to, "mode": mode},
        )
        report.metrics = _unwrap_dict(raw)

        # 2. Metrics history (monthly granularity)
        raw = await _call_tool(
            session,
            "site-explorer-metrics-history",
            {
                "target": target,
                "date_from": date_from,
                "date_to": date_to,
                "mode": mode,
                "history_grouping": "monthly",
            },
        )
        report.metrics_history = _to_dataframe(raw)

        # 3. Organic keywords (top 100, sorted by traffic)
        raw = await _call_tool(
            session,
            "site-explorer-organic-keywords",
            {
                "target": target,
                "date": date_to,
                "mode": mode,
                "select": (
                    "keyword,sum_traffic,volume,keyword_difficulty,"
                    "position,url,serp_features"
                ),
                "limit": 100,
                "order_by": "sum_traffic:desc",
            },
        )
        report.organic_keywords = _to_dataframe(raw)

        # 4. Top pages (top 20, sorted by organic traffic)
        raw = await _call_tool(
            session,
            "site-explorer-top-pages",
            {
                "target": target,
                "date": date_to,
                "mode": mode,
                "select": (
                    "url,sum_traffic,top_keyword,top_keyword_volume,"
                    "top_keyword_best_position,keywords_count"
                ),
                "limit": 20,
                "order_by": "sum_traffic:desc",
            },
        )
        report.top_pages = _to_dataframe(raw)

        # 5. Referring domains (top 50, sorted by DR descending)
        raw = await _call_tool(
            session,
            "site-explorer-referring-domains",
            {
                "target": target,
                "mode": mode,
                "select": "domain_rating,domain,dofollow_linked_domains,links_to_target",
                "limit": 50,
                "order_by": "domain_rating:desc",
            },
        )
        report.referring_domains = _to_dataframe(raw)

        # 6. Backlink statistics
        raw = await _call_tool(
            session,
            "site-explorer-backlinks-stats",
            {"target": target, "date": date_to, "mode": mode},
        )
        report.backlinks_stats = _unwrap_dict(raw)

        # 7. Domain-rating history (monthly)
        raw = await _call_tool(
            session,
            "site-explorer-domain-rating-history",
            {
                "target": target,
                "date_from": date_from,
                "date_to": date_to,
                "history_grouping": "monthly",
            },
        )
        report.domain_rating_history = _to_dataframe(raw)

        # 8. Rank tracker overview
        raw = await _call_tool(
            session,
            "rank-tracker-overview",
            {
                "project_id": self._settings.ahrefs_project_id,
                "date": date_to,
                "device": "desktop",
                "select": "keyword,position,volume,url,traffic",
                "order_by": "traffic:desc",
            },
        )
        report.rank_tracker = _to_dataframe(raw)

        # 9. Site audit issues
        raw = await _call_tool(
            session,
            "site-audit-issues",
            {"project_id": self._settings.ahrefs_project_id},
        )
        report.site_audit_issues = _to_dataframe(raw)

        # 10. GSC performance history (via Ahrefs GSC integration)
        raw = await _call_tool(
            session,
            "gsc-performance-history",
            {
                "project_id": self._settings.ahrefs_project_id,
                "date_from": date_from,
                "date_to": date_to,
                "history_grouping": "weekly",
            },
        )
        report.gsc_performance_history = _to_dataframe(raw)


# ── Session context managers ───────────────────────────────────────────────────


class _StdioSessionContext:
    """Async context manager wrapping stdio_client + ClientSession."""

    def __init__(self, server_params: StdioServerParameters) -> None:
        self._params = server_params
        self._stack: Any = None

    async def __aenter__(self) -> ClientSession:
        from contextlib import AsyncExitStack

        self._stack = AsyncExitStack()
        read, write = await self._stack.enter_async_context(
            stdio_client(self._params)
        )
        session: ClientSession = await self._stack.enter_async_context(
            ClientSession(read, write)
        )
        await session.initialize()
        logger.debug("Ahrefs MCP stdio session initialised")
        return session

    async def __aexit__(self, *args: Any) -> None:
        if self._stack:
            await self._stack.aclose()


class _HttpSessionContext:
    """Async context manager wrapping an HTTP/SSE MCP session."""

    def __init__(self, url: str) -> None:
        self._url = url
        self._stack: Any = None

    async def __aenter__(self) -> ClientSession:
        from contextlib import AsyncExitStack
        from mcp.client.sse import sse_client

        self._stack = AsyncExitStack()
        read, write = await self._stack.enter_async_context(
            sse_client(self._url)
        )
        session: ClientSession = await self._stack.enter_async_context(
            ClientSession(read, write)
        )
        await session.initialize()
        logger.debug("Ahrefs MCP HTTP session initialised at %s", self._url)
        return session

    async def __aexit__(self, *args: Any) -> None:
        if self._stack:
            await self._stack.aclose()


# ── MCP call helpers ───────────────────────────────────────────────────────────


@retry(
    wait=wait_exponential(multiplier=1, min=2, max=30),
    stop=stop_after_attempt(3),
    reraise=True,
)
async def _call_tool(
    session: ClientSession,
    tool_name: str,
    arguments: Dict[str, Any],
) -> Any:
    """Call an MCP tool and return the parsed result payload.

    Retries up to 3 times on any exception with exponential back-off.
    """
    t0 = time.monotonic()
    try:
        result = await session.call_tool(tool_name, arguments)
        elapsed_ms = (time.monotonic() - t0) * 1000
        logger.debug(
            "MCP tool %r returned in %.0f ms",
            tool_name,
            elapsed_ms,
        )
        return result
    except Exception as exc:
        logger.warning("MCP tool %r failed: %s – retrying…", tool_name, exc)
        raise


def _unwrap_dict(result: Any) -> Dict[str, Any]:
    """Extract a dict from an MCP tool result."""
    if result is None:
        return {}
    # result.content is a list of TextContent / other Content types
    if hasattr(result, "content"):
        for block in result.content:
            if hasattr(block, "text"):
                try:
                    return json.loads(block.text)
                except (json.JSONDecodeError, TypeError):
                    return {"raw": block.text}
    if isinstance(result, dict):
        return result
    return {"raw": str(result)}


def _to_dataframe(result: Any) -> pd.DataFrame:
    """Convert an MCP tool result to a pandas DataFrame."""
    data = _unwrap_dict(result)

    # Many Ahrefs tools return {"data": [...]} or similar
    for key in ("data", "rows", "results", "items", "keywords", "pages"):
        if key in data and isinstance(data[key], list):
            rows = data[key]
            break
    else:
        # Flat list at root
        if isinstance(data, list):
            rows = data
        elif data:
            # Single-row dict
            rows = [data]
        else:
            return pd.DataFrame()

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    # Coerce obvious numeric columns
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="ignore")
    return df.reset_index(drop=True)
