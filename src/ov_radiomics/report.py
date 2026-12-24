"""Export fitted results as reusable figures, plain tables, and local study reports."""

import json
import re
import textwrap
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd

from ._native_common import clean_json
from ._region_io import new_directory
from .plot_style import COLORS

# Compact manuscript tables exclude individual predictions unless explicitly requested.
_SUMMARIES = (
    "metrics",
    "table1",
    "odds_ratios",
    "univariate",
    "coefficients",
    "delong",
    "centers",
    "heterogeneity",
    "sensitivity",
    "increment",
    "ovr",
    "selection_stability",
    "cv_metrics",
    "resources",
    "diagnostics",
    "calibration",
    "feature_importance",
    "hazard_ratios",
)


def _tables(result, individual):
    if isinstance(result, dict):
        source = result
    elif hasattr(result, "tables"):
        source = result.tables
    elif hasattr(result, "km") and hasattr(result.model, "effects"):
        source = {
            "hazard_ratios": result.model.effects,
            "km": result.km,
            "predictions": result.predictions,
        }
    else:
        raise TypeError("Supply a fitted study, comparison or mapping of named DataFrames.")
    selection = list(source) if individual or isinstance(result, dict) else _SUMMARIES
    tables = {}
    for name in selection:
        if name not in source:
            continue
        table = source[name]
        if not isinstance(table, pd.DataFrame) or not table.columns.is_unique:
            raise ValueError("Provide DataFrames with distinct column names.")
        if not table.empty:
            tables[str(name)] = table
    if not tables:
        raise ValueError("No result tables to export.")
    return tables


def _format(value):
    if isinstance(value, (dict, list, tuple, np.ndarray)):
        return json.dumps(clean_json(value), ensure_ascii=False)
    if pd.isna(value):
        return "—"
    return f"{value:.4g}" if isinstance(value, (float, np.floating)) else str(value)


def _excel(tables, path):
    try:
        from openpyxl import Workbook
        from openpyxl.cell import WriteOnlyCell
        from openpyxl.styles import Font, PatternFill
    except ImportError as exc:
        raise ImportError("Install ov-radiomics[report] for Excel output.") from exc
    book = Workbook(write_only=True)
    header = PatternFill(fill_type="solid", fgColor="176B75")
    font = Font(bold=True, color="FFFFFF")
    for i, (name, frame) in enumerate(tables.items(), 1):
        sheet = book.create_sheet(f"{i:02d}-" + re.sub(r"[\\/*?:\[\]]", "_", name)[:26])
        sheet.freeze_panes = "B2"

        def cells(values, head=False):
            result = []
            for value in values:
                if isinstance(value, np.generic):
                    value = value.item()
                if isinstance(value, (dict, list, tuple, np.ndarray)):
                    value = _format(value)
                if pd.isna(value):
                    value = None
                if isinstance(value, str) and len(value) > 32767:
                    raise ValueError(
                        "A cell exceeds the Excel text length limit. Export CSV instead."
                    )
                cell = WriteOnlyCell(sheet, value=value)
                if isinstance(value, str):
                    cell.data_type = "s"
                if head:
                    cell.fill, cell.font = header, font
                result.append(cell)
            return result

        sheet.append(cells(frame.columns, True))
        for row in frame.itertuples(index=False, name=None):
            sheet.append(cells(row))
    book.save(path)


def _preview(table, limit):
    """Print a bounded summary; CSV and Excel retain the entire table."""
    first = [
        "feature_set",
        "model",
        "group",
        "stage",
        "split",
        "n",
        "auc",
        "brier",
        "harrell_c",
        "uno_c",
        "ibs",
        "rmse",
        "macro_ovr_auc",
        "feature",
        "estimate",
        "odds_ratio",
        "hazard_ratio",
        "lower_95",
        "upper_95",
        "ci_low",
        "ci_high",
        "p_value",
    ]
    names = [n for n in first if n in table]
    names.extend(n for n in table if n not in names)
    return table.loc[:, names[:6]].head(limit)


def _word(title, tables, graphics, folder):
    try:
        from docx import Document
        from docx.shared import Inches, Pt, RGBColor
    except ImportError as exc:
        raise ImportError("Install ov-radiomics[report] for Word output.") from exc
    document = Document()
    document.styles["Normal"].font.size = Pt(10)
    document.styles["Heading 1"].font.color.rgb = RGBColor.from_string("176B75")
    document.add_heading(title, 0)
    document.add_paragraph(
        "Table previews show up to 12 rows and 6 fields. Full tables are in the CSV folder."
    )
    for name, frame in tables.items():
        part = _preview(frame, 12)
        document.add_heading(name.replace("_", " ").title(), level=1)
        table = document.add_table(rows=1, cols=len(part.columns))
        table.style = "Light Shading Accent 1"
        for cell, col in zip(table.rows[0].cells, part.columns):
            cell.text = str(col).replace("_", " ")
        for values in part.itertuples(index=False, name=None):
            for cell, value in zip(table.add_row().cells, values):
                cell.text = _format(value)
    for name, image in graphics:
        document.add_page_break()
        document.add_heading(name, level=1)
        from PIL import Image

        with Image.open(image) as bitmap:
            width = min(5.9, 7.2 * bitmap.width / bitmap.height)
        document.add_picture(str(image), width=Inches(width))
    document.save(folder / "report.docx")


def _pdf(title, tables, figures, folder):
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.figure import Figure

    with PdfPages(folder / "report.pdf", metadata={"Title": title}) as doc:
        for name, frame in tables.items():
            data = _preview(frame, 12)
            fig = Figure(figsize=(11.7, 8.3))
            ax = fig.add_axes([0.06, 0.10, 0.88, 0.76])
            ax.axis("off")
            fig.text(0.06, 0.92, title, fontsize=16, color=COLORS["ink"], fontweight="bold")
            fig.text(
                0.06, 0.865, name.replace("_", " ").title(), fontsize=13, color=COLORS["primary"]
            )

            def wrap(value):
                return textwrap.fill(_format(value), width=22, max_lines=3, placeholder="…")

            table = ax.table(
                cellText=[
                    [wrap(v) for v in row] for row in data.itertuples(index=False, name=None)
                ],
                colLabels=[wrap(str(x).replace("_", " ")) for x in data],
                cellLoc="left",
                colLoc="left",
                bbox=[0, 1 - (len(data) + 1) / 14, 1, (len(data) + 1) / 14],
            )
            table.auto_set_font_size(False)
            table.set_fontsize(8)
            for (i, _), cell in table.get_celld().items():
                cell.set_edgecolor("#FFFFFF")
                cell.set_facecolor(
                    COLORS["primary"] if not i else ("#EDF4F3" if i % 2 else "#F8FAFA")
                )
                if not i:
                    cell.get_text().set_color("white")
            fig.text(
                0.06,
                0.05,
                f"Preview of {len(frame)} rows and {len(frame.columns)} fields. "
                "See CSV for full precision.",
                fontsize=9,
                color=COLORS["neutral"],
            )
            doc.savefig(fig)
        for fig in figures.values():
            doc.savefig(fig, bbox_inches="tight")


def export(
    result,
    output,
    *,
    formats=("html", "pdf"),
    figures=None,
    title="Radiomics study",
    individual=False,
    dpi=300,
):
    """Save named plots plus aggregate tables. Requested Office formats require the report extra.

    Fitted analyses are never refitted. A user-supplied mapping exports its
    named tables as given. For study objects use individual=True to include
    per-record output. Make a fresh destination for each export.
    """
    formats = (formats,) if isinstance(formats, str) else tuple(formats)
    if not formats or not set(formats) <= {"html", "xlsx", "pdf", "docx", "csv"}:
        raise ValueError("Use html, xlsx, pdf, docx or csv.")
    if not isinstance(title, str) or not title.strip() or not np.isfinite(dpi) or dpi <= 0:
        raise ValueError("Supply a report title and positive DPI.")
    summary = getattr(result, "summary", {})
    if (
        summary.get("synthetic")
        or summary.get("options", {}).get("synthetic")
        or getattr(result, "config", {}).get("synthetic")
    ):
        title += " · Synthetic data"
    tables = _tables(result, individual)
    figures = {str(name): getattr(obj, "figure", obj) for name, obj in (figures or {}).items()}
    for name, fig in figures.items():
        if isinstance(fig, Path):
            from matplotlib.figure import Figure
            from matplotlib.image import imread

            pixels = imread(fig)
            height, width = pixels.shape[:2]
            saved = Figure(figsize=(width / dpi, height / dpi), dpi=dpi)
            axes = saved.add_axes([0, 0, 1, 1])
            axes.imshow(pixels)
            axes.set_axis_off()
            figures[name] = saved
    with new_directory(output) as stage:
        (stage / "tables").mkdir()
        (stage / "figures").mkdir()
        html = [
            '<!doctype html><html lang="en"><meta charset="utf-8">',
            '<meta name="viewport" content="width=device-width,initial-scale=1">',
            f"<title>{escape(title)}</title>",
            "<style>body{font:16px/1.6 system-ui;max-width:1040px;"
            "margin:auto;padding:3vw;color:#203342}"
            "h2,a{color:#176b75}section{overflow-x:auto}td,th{border-bottom:1px solid #dae3e6;"
            "padding:.5em;text-align:left;white-space:nowrap}"
            "table{border-collapse:collapse}img{max-width:100%}</style>",
            f"<h1>{escape(title)}</h1>",
        ]
        graphics = []
        for i, (name, fig) in enumerate(figures.items(), 1):
            image = stage / "figures" / f"figure-{i:02}.png"
            for ext in ("png", "pdf", "svg"):
                fig.savefig(
                    image.with_suffix("." + ext), dpi=dpi, bbox_inches="tight", facecolor="white"
                )
            graphics.append((name, image))
            html.append(
                f'<h2>{escape(name)}</h2><img alt="{escape(name)}" src="figures/{image.name}">'
            )
        for i, (name, data) in enumerate(tables.items(), 1):
            filename = f"{i:02}-" + re.sub(r"[^a-zA-Z0-9_-]", "_", name)[:55] + ".csv"
            data.to_csv(stage / "tables" / filename, index=False)
            html.extend(
                [
                    f"<h2>{escape(name)}</h2>"
                    f'<a href="tables/{filename}">{len(data)} rows · CSV</a>',
                    f" · Preview of 12 of {len(data.columns)} columns"
                    if len(data.columns) > 12
                    else "",
                    "<section>",
                    data.iloc[:16, :12].to_html(
                        index=False,
                        escape=True,
                        border=0,
                        na_rep="—",
                        float_format=lambda v: f"{v:.4g}",
                    ),
                    "</section>",
                ]
            )
        if "xlsx" in formats:
            _excel(tables, stage / "tables.xlsx")
        if "docx" in formats:
            _word(title, tables, graphics, stage)
        if "pdf" in formats:
            _pdf(title, tables, figures, stage)
        if "html" in formats:
            html.append("</html>")
            (stage / "index.html").write_text("\n".join(html), encoding="utf8")
    return Path(output)
