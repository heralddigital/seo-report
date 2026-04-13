"""
Presentation builder.

Consumes a ``ReportContent`` object and generates three output files:
  - ``outputs/pptx/<domain>_<date>.pptx``
  - ``outputs/html/<domain>_<date>.html``
  - ``outputs/pdf/<domain>_<date>.pdf``

The HTML is rendered via a Jinja2 template; the PDF is produced from the
HTML via ``weasyprint``; the PPTX is built with ``python-pptx``.

Usage
-----
>>> from reports.pptx_builder import PptxBuilder
>>> from reports.report_writer import ReportContent
>>> builder = PptxBuilder()
>>> paths = builder.build(content, domain="example.com")
>>> paths["pptx"], paths["html"], paths["pdf"]
"""
from __future__ import annotations

import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from jinja2 import Environment, select_autoescape
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt
from pydantic import BaseModel

from config import Settings, get_settings
from reports.report_writer import ReportContent, SlideContent

logger = logging.getLogger(__name__)

# ── Brand palette ──────────────────────────────────────────────────────────────
NAVY = RGBColor(0x0D, 0x1B, 0x2A)
TEAL = RGBColor(0x17, 0xBE, 0xCF)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
LIGHT_GREY = RGBColor(0xF5, 0xF5, 0xF5)
DARK_GREY = RGBColor(0x44, 0x44, 0x44)
GREEN = RGBColor(0x27, 0xAE, 0x60)
RED = RGBColor(0xE7, 0x4C, 0x3C)

# Slide dimensions (widescreen 16:9)
SLIDE_W = Inches(13.33)
SLIDE_H = Inches(7.5)


class OutputPaths(BaseModel):
    """Paths of the generated output files."""

    pptx: Path
    html: Path
    pdf: Path


# ── Builder ────────────────────────────────────────────────────────────────────


class PptxBuilder:
    """Build PPTX, HTML, and PDF reports from a ``ReportContent``.

    Parameters
    ----------
    settings:
        Application settings.  Defaults to global singleton.
    """

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self._settings = settings or get_settings()

    def build(
        self,
        content: ReportContent,
        domain: str,
        *,
        date_str: Optional[str] = None,
    ) -> OutputPaths:
        """Generate all three output formats.

        Parameters
        ----------
        content:
            Populated ``ReportContent`` from ``ReportWriter``.
        domain:
            Target domain (used in filenames).
        date_str:
            Date string for filenames (defaults to today).

        Returns
        -------
        OutputPaths
            Absolute paths to the generated files.
        """
        date_str = date_str or datetime.utcnow().strftime("%Y%m%d")
        slug = _slugify(domain)
        stem = f"{slug}_{date_str}"

        out_pptx = self._settings.output_dir / "pptx" / f"{stem}.pptx"
        out_html = self._settings.output_dir / "html" / f"{stem}.html"
        out_pdf = self._settings.output_dir / "pdf" / f"{stem}.pdf"

        logger.info("Building PPTX → %s", out_pptx)
        self._build_pptx(content, out_pptx)

        logger.info("Building HTML → %s", out_html)
        self._build_html(content, out_html)

        logger.info("Building PDF  → %s", out_pdf)
        self._build_pdf(out_html, out_pdf)

        return OutputPaths(pptx=out_pptx, html=out_html, pdf=out_pdf)

    # ── PPTX ──────────────────────────────────────────────────────────────────

    def _build_pptx(self, content: ReportContent, out_path: Path) -> None:
        prs = Presentation()
        prs.slide_width = SLIDE_W
        prs.slide_height = SLIDE_H

        for slide_data in content.slides:
            if slide_data.slide_type == "title":
                self._add_title_slide(prs, slide_data, content.meta)
            else:
                self._add_content_slide(prs, slide_data)

        # Recommendations slide (if not already present as a slide)
        if content.recommendations and not any(
            s.slide_type == "recommendations" for s in content.slides
        ):
            self._add_recommendations_slide(prs, content)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        prs.save(str(out_path))
        logger.debug("PPTX saved (%d slides)", len(prs.slides))

    def _add_title_slide(
        self,
        prs: Presentation,
        data: SlideContent,
        meta: Dict[str, Any],
    ) -> None:
        blank_layout = prs.slide_layouts[6]  # blank
        slide = prs.slides.add_slide(blank_layout)
        bg = slide.background.fill
        bg.solid()
        bg.fore_color.rgb = NAVY

        # Title
        tf = _add_textbox(slide, Inches(1), Inches(2.2), Inches(11), Inches(1.5))
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT
        run = p.add_run()
        run.text = data.title or f"{meta.get('client_name', '')} — SEO Report"
        run.font.size = Pt(40)
        run.font.bold = True
        run.font.color.rgb = WHITE

        # Subtitle / date range
        subtitle = data.subtitle or (
            f"{meta.get('date_from', '')} – {meta.get('date_to', '')}"
        )
        tf2 = _add_textbox(slide, Inches(1), Inches(4.0), Inches(8), Inches(0.8))
        p2 = tf2.paragraphs[0]
        run2 = p2.add_run()
        run2.text = subtitle
        run2.font.size = Pt(20)
        run2.font.color.rgb = TEAL

        # Accent bar
        shape = slide.shapes.add_shape(
            1, Inches(1), Inches(3.8), Inches(5), Inches(0.06)
        )
        shape.fill.solid()
        shape.fill.fore_color.rgb = TEAL
        shape.line.fill.background()

    def _add_content_slide(
        self, prs: Presentation, data: SlideContent
    ) -> None:
        blank_layout = prs.slide_layouts[6]
        slide = prs.slides.add_slide(blank_layout)

        # Header bar
        hdr = slide.shapes.add_shape(1, 0, 0, SLIDE_W, Inches(1.1))
        hdr.fill.solid()
        hdr.fill.fore_color.rgb = NAVY
        hdr.line.fill.background()

        # Slide title
        tf = _add_textbox(slide, Inches(0.3), Inches(0.15), Inches(10), Inches(0.75))
        p = tf.paragraphs[0]
        run = p.add_run()
        run.text = data.title
        run.font.size = Pt(22)
        run.font.bold = True
        run.font.color.rgb = WHITE

        # Slide number
        num_tf = _add_textbox(
            slide, Inches(12.2), Inches(0.25), Inches(0.9), Inches(0.5)
        )
        nr = num_tf.paragraphs[0]
        nr.alignment = PP_ALIGN.RIGHT
        nrun = nr.add_run()
        nrun.text = str(data.slide_number)
        nrun.font.size = Pt(12)
        nrun.font.color.rgb = TEAL

        # Subtitle
        if data.subtitle:
            tf_sub = _add_textbox(
                slide, Inches(0.3), Inches(1.15), Inches(12), Inches(0.45)
            )
            p_sub = tf_sub.paragraphs[0]
            run_sub = p_sub.add_run()
            run_sub.text = data.subtitle
            run_sub.font.size = Pt(13)
            run_sub.font.italic = True
            run_sub.font.color.rgb = DARK_GREY

        # Body text
        y_cursor = Inches(1.65)
        if data.body:
            tf_body = _add_textbox(
                slide, Inches(0.5), y_cursor, Inches(12.3), Inches(1.2)
            )
            p_body = tf_body.paragraphs[0]
            p_body.word_wrap = True
            run_body = p_body.add_run()
            run_body.text = data.body
            run_body.font.size = Pt(12)
            run_body.font.color.rgb = DARK_GREY
            y_cursor += Inches(1.25)

        # Bullet points
        if data.bullets:
            for bullet in data.bullets:
                tf_b = _add_textbox(
                    slide, Inches(0.7), y_cursor, Inches(12.0), Inches(0.45)
                )
                p_b = tf_b.paragraphs[0]
                run_b = p_b.add_run()
                run_b.text = f"• {bullet}"
                run_b.font.size = Pt(12)
                run_b.font.color.rgb = DARK_GREY
                y_cursor += Inches(0.45)

        # Metric chips (KPI cards) for executive summary slide
        if data.metrics:
            self._add_metric_chips(slide, data.metrics)

        # Presenter notes
        if data.notes:
            slide.notes_slide.notes_text_frame.text = data.notes

    def _add_recommendations_slide(
        self, prs: Presentation, content: ReportContent
    ) -> None:
        blank_layout = prs.slide_layouts[6]
        slide = prs.slides.add_slide(blank_layout)

        hdr = slide.shapes.add_shape(1, 0, 0, SLIDE_W, Inches(1.1))
        hdr.fill.solid()
        hdr.fill.fore_color.rgb = NAVY
        hdr.line.fill.background()

        tf = _add_textbox(slide, Inches(0.3), Inches(0.15), Inches(12), Inches(0.75))
        p = tf.paragraphs[0]
        run = p.add_run()
        run.text = "Priority Recommendations"
        run.font.size = Pt(22)
        run.font.bold = True
        run.font.color.rgb = WHITE

        y = Inches(1.3)
        for rec in content.recommendations[:5]:
            # Priority badge
            badge = slide.shapes.add_shape(1, Inches(0.4), y, Inches(0.35), Inches(0.35))
            badge.fill.solid()
            badge.fill.fore_color.rgb = TEAL
            badge.line.fill.background()
            btf = badge.text_frame
            bp = btf.paragraphs[0]
            bp.alignment = PP_ALIGN.CENTER
            brun = bp.add_run()
            brun.text = str(rec.priority)
            brun.font.size = Pt(11)
            brun.font.bold = True
            brun.font.color.rgb = WHITE

            title_tf = _add_textbox(slide, Inches(0.9), y, Inches(12.0), Inches(0.35))
            tp = title_tf.paragraphs[0]
            trun = tp.add_run()
            trun.text = f"{rec.title}  [{rec.effort.upper()} effort]"
            trun.font.size = Pt(13)
            trun.font.bold = True
            trun.font.color.rgb = DARK_GREY
            y += Inches(0.4)

            desc_tf = _add_textbox(slide, Inches(0.9), y, Inches(12.0), Inches(0.4))
            dp = desc_tf.paragraphs[0]
            drun = dp.add_run()
            drun.text = rec.description
            drun.font.size = Pt(11)
            drun.font.color.rgb = DARK_GREY
            y += Inches(0.55)

    def _add_metric_chips(
        self, slide: Any, metrics: Dict[str, Any]
    ) -> None:
        """Render KPI metric chips at the bottom of the slide."""
        items = list(metrics.items())[:4]
        chip_w = Inches(2.8)
        chip_h = Inches(1.1)
        x_start = Inches(0.5)
        y = Inches(5.8)
        gap = Inches(0.35)

        for i, (name, info) in enumerate(items):
            x = x_start + i * (chip_w + gap)
            chip = slide.shapes.add_shape(1, x, y, chip_w, chip_h)
            chip.fill.solid()
            chip.fill.fore_color.rgb = LIGHT_GREY
            chip.line.color.rgb = TEAL

            tf = chip.text_frame
            tf.word_wrap = True

            label_p = tf.paragraphs[0]
            label_p.alignment = PP_ALIGN.CENTER
            label_run = label_p.add_run()
            label_run.text = _format_metric_label(name)
            label_run.font.size = Pt(9)
            label_run.font.color.rgb = DARK_GREY

            val_p = tf.add_paragraph()
            val_p.alignment = PP_ALIGN.CENTER
            val_run = val_p.add_run()
            val = info.get("value", info) if isinstance(info, dict) else info
            val_run.text = _format_metric_value(val)
            val_run.font.size = Pt(20)
            val_run.font.bold = True
            val_run.font.color.rgb = NAVY

            # Delta
            if isinstance(info, dict) and "mom_delta_pct" in info:
                delta = info["mom_delta_pct"]
                delta_p = tf.add_paragraph()
                delta_p.alignment = PP_ALIGN.CENTER
                delta_run = delta_p.add_run()
                sign = "+" if delta >= 0 else ""
                delta_run.text = f"{sign}{delta:.1f}% MoM"
                delta_run.font.size = Pt(9)
                delta_run.font.color.rgb = GREEN if delta >= 0 else RED

    # ── HTML ──────────────────────────────────────────────────────────────────

    def _build_html(self, content: ReportContent, out_path: Path) -> None:
        env = Environment(autoescape=select_autoescape(["html"]))
        template = env.from_string(_HTML_TEMPLATE)
        html = template.render(
            content=content,
            meta=content.meta,
            generated_at=datetime.utcnow().strftime("%d %b %Y %H:%M UTC"),
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(html, encoding="utf-8")

    # ── PDF ───────────────────────────────────────────────────────────────────

    def _build_pdf(self, html_path: Path, out_path: Path) -> None:
        try:
            from weasyprint import HTML as WeasyprintHTML

            out_path.parent.mkdir(parents=True, exist_ok=True)
            WeasyprintHTML(filename=str(html_path)).write_pdf(str(out_path))
            logger.debug("PDF saved (%s)", out_path)
        except ImportError:
            logger.warning(
                "weasyprint not installed – skipping PDF generation. "
                "Run: pip install weasyprint"
            )
        except Exception as exc:  # noqa: BLE001
            logger.error("PDF generation failed: %s", exc)


# ── HTML template ──────────────────────────────────────────────────────────────

_HTML_TEMPLATE = """\
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>SEO Report – {{ meta.get('client_name', '') }}</title>
  <style>
    :root {
      --navy: #0D1B2A;
      --teal: #17BECF;
      --light: #F5F5F5;
      --dark: #444;
      --green: #27AE60;
      --red: #E74C3C;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body { font-family: 'Segoe UI', Arial, sans-serif; color: var(--dark); background: #fff; }
    header {
      background: var(--navy);
      color: #fff;
      padding: 2rem 3rem;
      display: flex;
      justify-content: space-between;
      align-items: flex-end;
    }
    header h1 { font-size: 2rem; }
    header .meta { font-size: 0.85rem; opacity: 0.7; text-align: right; }
    .container { max-width: 1100px; margin: 0 auto; padding: 2rem 1.5rem; }
    .exec-summary {
      background: var(--navy);
      color: #fff;
      border-radius: 8px;
      padding: 1.5rem;
      margin-bottom: 2rem;
    }
    .exec-summary h2 { color: var(--teal); margin-bottom: 0.75rem; }
    .kpi-row { display: flex; gap: 1rem; flex-wrap: wrap; margin-bottom: 2rem; }
    .kpi-card {
      flex: 1 1 180px;
      background: var(--light);
      border-left: 4px solid var(--teal);
      border-radius: 6px;
      padding: 1rem;
    }
    .kpi-card .label { font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.05em; color: #888; }
    .kpi-card .value { font-size: 1.8rem; font-weight: 700; color: var(--navy); }
    .kpi-card .delta { font-size: 0.8rem; margin-top: 0.25rem; }
    .delta-up { color: var(--green); }
    .delta-down { color: var(--red); }
    .section { margin-bottom: 2.5rem; }
    .section h2 { font-size: 1.3rem; color: var(--navy); border-bottom: 2px solid var(--teal); padding-bottom: 0.4rem; margin-bottom: 1rem; }
    .bullets { list-style: none; }
    .bullets li::before { content: "→ "; color: var(--teal); font-weight: bold; }
    .bullets li { padding: 0.3rem 0; }
    .rec-card {
      border: 1px solid #e0e0e0;
      border-radius: 6px;
      padding: 1rem 1.25rem;
      margin-bottom: 0.75rem;
      display: flex;
      gap: 1rem;
      align-items: flex-start;
    }
    .rec-badge {
      background: var(--teal);
      color: #fff;
      font-weight: 700;
      border-radius: 50%;
      width: 2rem;
      height: 2rem;
      display: flex;
      align-items: center;
      justify-content: center;
      flex-shrink: 0;
    }
    .rec-title { font-weight: 600; color: var(--navy); }
    .rec-effort { font-size: 0.75rem; background: var(--light); padding: 0.1rem 0.4rem; border-radius: 3px; }
    .wins-concerns { display: grid; grid-template-columns: 1fr 1fr; gap: 1.5rem; margin-bottom: 2rem; }
    .wins { background: #f0faf3; border-left: 4px solid var(--green); padding: 1rem; border-radius: 6px; }
    .concerns { background: #fff3f3; border-left: 4px solid var(--red); padding: 1rem; border-radius: 6px; }
    .wins h3 { color: var(--green); margin-bottom: 0.5rem; }
    .concerns h3 { color: var(--red); margin-bottom: 0.5rem; }
    footer { text-align: center; font-size: 0.8rem; color: #aaa; padding: 2rem; border-top: 1px solid #eee; }
  </style>
</head>
<body>
<header>
  <div>
    <h1>{{ meta.get('client_name', 'SEO Report') }}</h1>
    <p style="color:var(--teal);margin-top:0.3rem;">Website Performance Report</p>
  </div>
  <div class="meta">
    <div>Period: {{ meta.get('date_from','') }} – {{ meta.get('date_to','') }}</div>
    <div>Generated: {{ generated_at }}</div>
    <div>Domain: {{ meta.get('domain','') }}</div>
  </div>
</header>

<div class="container">

  <!-- Executive Summary -->
  <div class="exec-summary">
    <h2>Executive Summary</h2>
    <p>{{ content.executive_summary }}</p>
  </div>

  <!-- Wins & Concerns -->
  {% if content.key_wins or content.key_concerns %}
  <div class="wins-concerns">
    <div class="wins">
      <h3>&#10003; Key Wins</h3>
      <ul class="bullets">
        {% for win in content.key_wins %}<li>{{ win }}</li>{% endfor %}
      </ul>
    </div>
    <div class="concerns">
      <h3>&#9888; Watch Points</h3>
      <ul class="bullets">
        {% for c in content.key_concerns %}<li>{{ c }}</li>{% endfor %}
      </ul>
    </div>
  </div>
  {% endif %}

  <!-- Slides -->
  {% for slide in content.slides %}
  {% if slide.slide_type != 'title' %}
  <div class="section">
    <h2>{{ slide.title }}{% if slide.subtitle %} <small style="font-weight:400;color:#888;">{{ slide.subtitle }}</small>{% endif %}</h2>

    {% if slide.metrics %}
    <div class="kpi-row">
      {% for name, info in slide.metrics.items() %}
      <div class="kpi-card">
        <div class="label">{{ name | replace('_',' ') | title }}</div>
        <div class="value">{{ (info.value if info is mapping else info) | default('—') }}</div>
        {% if info is mapping and info.get('mom_delta_pct') is not none %}
        <div class="delta {% if info.mom_delta_pct >= 0 %}delta-up{% else %}delta-down{% endif %}">
          {% if info.mom_delta_pct >= 0 %}+{% endif %}{{ info.mom_delta_pct | round(1) }}% MoM
        </div>
        {% endif %}
      </div>
      {% endfor %}
    </div>
    {% endif %}

    {% if slide.body %}<p style="margin-bottom:1rem;">{{ slide.body }}</p>{% endif %}

    {% if slide.bullets %}
    <ul class="bullets">
      {% for b in slide.bullets %}<li>{{ b }}</li>{% endfor %}
    </ul>
    {% endif %}
  </div>
  {% endif %}
  {% endfor %}

  <!-- Recommendations -->
  {% if content.recommendations %}
  <div class="section">
    <h2>Priority Recommendations</h2>
    {% for rec in content.recommendations %}
    <div class="rec-card">
      <div class="rec-badge">{{ rec.priority }}</div>
      <div>
        <div class="rec-title">{{ rec.title }} <span class="rec-effort">{{ rec.effort | upper }}</span></div>
        <p style="margin:.35rem 0;">{{ rec.description }}</p>
        <p style="font-size:.85rem;color:#888;">Expected impact: {{ rec.expected_impact }}</p>
      </div>
    </div>
    {% endfor %}
  </div>
  {% endif %}

</div>
<footer>Confidential — prepared by the SEO team &nbsp;|&nbsp; {{ generated_at }}</footer>
</body>
</html>
"""


# ── Utilities ─────────────────────────────────────────────────────────────────


def _slugify(text: str) -> str:
    """Convert a string to a URL/filename-safe slug."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    return text.strip("_")


def _add_textbox(
    slide: Any,
    left: Any,
    top: Any,
    width: Any,
    height: Any,
) -> Any:
    txBox = slide.shapes.add_textbox(left, top, width, height)
    tf = txBox.text_frame
    tf.word_wrap = True
    return tf


def _format_metric_label(name: str) -> str:
    return name.replace("_", " ").title()


def _format_metric_value(val: Any) -> str:
    if val is None:
        return "—"
    if isinstance(val, float):
        if abs(val) >= 1_000_000:
            return f"{val/1_000_000:.1f}M"
        if abs(val) >= 1_000:
            return f"{val/1_000:.1f}K"
        return f"{val:.1f}"
    if isinstance(val, int):
        if abs(val) >= 1_000_000:
            return f"{val//1_000_000}M"
        if abs(val) >= 1_000:
            return f"{val//1_000}K"
        return str(val)
    return str(val)
