"""
SEO Report – main entry point.

Runs the full pipeline:

  1. Parse CLI arguments (domain + date range).
  2. Collect data concurrently from GSC, GA4, and Ahrefs.
  3. Run the analysis agent on the merged data.
  4. Generate a written report via the Anthropic API.
  5. Export PPTX + HTML + PDF to ``outputs/``.

Usage
-----
  python main.py --domain example.com --date-from 2024-01-01 --date-to 2024-01-31

Optional
--------
  --client-name "Acme Corp"          # Overrides the domain name in slides
  --transport http                   # Use HTTP/SSE transport for Ahrefs MCP
  --service-account                  # Use Google service account credentials
  --property-url sc-domain:acme.com  # Override GSC property URL
  --ga4-property-id 123456789        # Override GA4 property ID
"""
from __future__ import annotations

import asyncio
import logging
import sys
import time
from datetime import date
from typing import Optional

import click
from rich.console import Console
from rich.logging import RichHandler
from rich.progress import Progress, SpinnerColumn, TextColumn

from agents.ahrefs_agent import AhrefsAgent
from agents.ga4_agent import GA4Agent
from agents.gsc_agent import GSCAgent
from analysis.analysis_agent import AnalysisAgent, DataBundle
from config import get_settings
from reports.pptx_builder import PptxBuilder
from reports.report_writer import ReportWriter

# ── Logging setup ──────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    datefmt="[%X]",
    handlers=[RichHandler(rich_tracebacks=True, markup=True)],
)
logger = logging.getLogger(__name__)
console = Console()


# ── CLI ────────────────────────────────────────────────────────────────────────


@click.command()
@click.option("--domain", required=True, help="Root domain, e.g. example.com")
@click.option(
    "--date-from",
    required=True,
    type=click.DateTime(formats=["%Y-%m-%d"]),
    help="Start date (YYYY-MM-DD)",
)
@click.option(
    "--date-to",
    required=True,
    type=click.DateTime(formats=["%Y-%m-%d"]),
    help="End date (YYYY-MM-DD)",
)
@click.option("--client-name", default="", help="Client / brand name for slides")
@click.option(
    "--transport",
    default="stdio",
    type=click.Choice(["stdio", "http"]),
    help="Ahrefs MCP transport (stdio or http)",
)
@click.option(
    "--service-account",
    is_flag=True,
    default=False,
    help="Use Google service account instead of OAuth",
)
@click.option(
    "--property-url",
    default=None,
    help="Override GSC property URL from settings",
)
@click.option(
    "--ga4-property-id",
    default=None,
    help="Override GA4 property ID from settings",
)
def cli(
    domain: str,
    date_from: date,
    date_to: date,
    client_name: str,
    transport: str,
    service_account: bool,
    property_url: Optional[str],
    ga4_property_id: Optional[str],
) -> None:
    """Generate a full SEO performance report for DOMAIN."""
    date_from_str = date_from.strftime("%Y-%m-%d")
    date_to_str = date_to.strftime("%Y-%m-%d")

    console.rule("[bold navy]SEO Report Generator[/bold navy]")
    console.print(f"  Domain     : [cyan]{domain}[/cyan]")
    console.print(f"  Period     : [cyan]{date_from_str}[/cyan] → [cyan]{date_to_str}[/cyan]")
    console.print(f"  Client     : [cyan]{client_name or domain}[/cyan]")
    console.print()

    asyncio.run(
        run_pipeline(
            domain=domain,
            date_from=date_from_str,
            date_to=date_to_str,
            client_name=client_name,
            transport=transport,
            use_service_account=service_account,
            gsc_property_url=property_url,
            ga4_property_id=ga4_property_id,
        )
    )


# ── Pipeline ───────────────────────────────────────────────────────────────────


async def run_pipeline(
    domain: str,
    date_from: str,
    date_to: str,
    client_name: str = "",
    transport: str = "stdio",
    use_service_account: bool = False,
    gsc_property_url: Optional[str] = None,
    ga4_property_id: Optional[str] = None,
) -> None:
    """Full async pipeline: collect → analyse → write → export."""
    settings = get_settings()
    t_start = time.monotonic()

    # ── Phase 1: Concurrent data collection ───────────────────────────────────
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        task = progress.add_task("[bold]Collecting data from all sources…[/bold]")

        gsc_agent = GSCAgent(settings=settings, use_service_account=use_service_account)
        ga4_agent = GA4Agent(settings=settings, use_service_account=use_service_account)
        ahrefs_agent = AhrefsAgent(settings=settings, transport=transport)

        gsc_report, ga4_report, ahrefs_report = await asyncio.gather(
            gsc_agent.fetch(
                date_from=date_from,
                date_to=date_to,
                property_url=gsc_property_url,
            ),
            ga4_agent.fetch(
                date_from=date_from,
                date_to=date_to,
                property_id=ga4_property_id,
            ),
            ahrefs_agent.fetch(
                domain=domain,
                date_from=date_from,
                date_to=date_to,
            ),
            return_exceptions=True,
        )

        progress.update(task, completed=True)

    # Handle partial failures gracefully
    if isinstance(gsc_report, Exception):
        logger.error("GSC collection failed: %s", gsc_report)
        sys.exit(1)
    if isinstance(ga4_report, Exception):
        logger.error("GA4 collection failed: %s", ga4_report)
        sys.exit(1)
    if isinstance(ahrefs_report, Exception):
        logger.error("Ahrefs collection failed: %s", ahrefs_report)
        sys.exit(1)

    console.print(
        f"  [green]✓[/green] Data collected in "
        f"[bold]{time.monotonic() - t_start:.1f}s[/bold]"
    )

    # ── Phase 2: Analysis ─────────────────────────────────────────────────────
    console.print("  [bold]Running analysis…[/bold]")
    bundle = DataBundle(
        gsc=gsc_report,
        ga4=ga4_report,
        ahrefs=ahrefs_report,
    )
    analysis = AnalysisAgent().run(bundle)

    health = analysis.health_score
    if health:
        console.print(
            f"  [green]✓[/green] Health score: "
            f"[bold]{health.total:.0f}/100[/bold] ({health.grade})"
        )
    console.print(
        f"  [green]✓[/green] Opportunities: "
        f"[bold]{len(analysis.keyword_opportunities)}[/bold] keywords"
    )

    # ── Phase 3: AI-powered report generation ─────────────────────────────────
    console.print("  [bold]Generating report with Anthropic…[/bold]")
    writer = ReportWriter(settings=settings)
    report_content = await writer.generate(
        analysis=analysis,
        domain=domain,
        client_name=client_name,
    )
    console.print(
        f"  [green]✓[/green] Report generated "
        f"([bold]{report_content.prompt_tokens}[/bold] in / "
        f"[bold]{report_content.completion_tokens}[/bold] out tokens)"
    )

    # ── Phase 4: Export ───────────────────────────────────────────────────────
    console.print("  [bold]Building PPTX / HTML / PDF…[/bold]")
    builder = PptxBuilder(settings=settings)
    paths = builder.build(
        content=report_content,
        domain=domain,
        date_str=date_to.replace("-", ""),
    )

    elapsed = time.monotonic() - t_start
    console.rule()
    console.print(f"  [green bold]Done in {elapsed:.1f}s[/green bold]")
    console.print(f"  PPTX → [cyan]{paths.pptx}[/cyan]")
    console.print(f"  HTML → [cyan]{paths.html}[/cyan]")
    console.print(f"  PDF  → [cyan]{paths.pdf}[/cyan]")
    console.rule()


# ── Entry point ───────────────────────────────────────────────────────────────


if __name__ == "__main__":
    cli()
