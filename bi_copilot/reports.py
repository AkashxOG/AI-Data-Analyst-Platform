"""PDF, Excel and CSV report generation.

PDF: fpdf2 (pure Python) with charts drawn by matplotlib (Plotly's static
image export needs an external browser engine, matplotlib doesn't).
"""
from __future__ import annotations

import io
from datetime import datetime

import matplotlib

matplotlib.use("Agg")  # headless backend: no window needed
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from fpdf import FPDF  # noqa: E402

from .insights import Insight, fmt_num  # noqa: E402
from .profiler import DatasetProfile, quality_label  # noqa: E402
from .schema import ColumnRoles  # noqa: E402

PURPLE = (124, 58, 237)
NAVY = (15, 23, 42)
GREY = (100, 116, 139)


def _latin1(text: str) -> str:
    """Core PDF fonts only support Latin-1; replace other characters safely."""
    repl = {"—": "-", "–": "-", "↔": "<->", "’": "'", "“": '"', "”": '"', "•": "-", "…": "...", "₹": "Rs "}
    for k, v in repl.items():
        text = text.replace(k, v)
    return text.encode("latin-1", "replace").decode("latin-1")


class _PDF(FPDF):
    def __init__(self, title: str):
        super().__init__()
        self.report_title = title
        self.set_auto_page_break(auto=True, margin=15)

    def header(self):
        self.set_fill_color(*NAVY)
        self.rect(0, 0, 210, 16, "F")
        self.set_text_color(255, 255, 255)
        self.set_font("Helvetica", "B", 11)
        self.set_xy(10, 4)
        self.cell(0, 8, _latin1(self.report_title))
        self.set_text_color(0, 0, 0)
        self.ln(16)

    def footer(self):
        self.set_y(-12)
        self.set_font("Helvetica", "", 8)
        self.set_text_color(*GREY)
        self.cell(0, 8, f"AI Business Intelligence  |  Page {self.page_no()}", align="C")

    def h2(self, text: str):
        self.ln(3)
        self.set_font("Helvetica", "B", 13)
        self.set_text_color(*PURPLE)
        self.cell(0, 8, _latin1(text), new_x="LMARGIN", new_y="NEXT")
        self.set_text_color(0, 0, 0)

    def para(self, text: str, size: int = 10):
        self.set_font("Helvetica", "", size)
        self.multi_cell(0, 5.5, _latin1(text), new_x="LMARGIN", new_y="NEXT")

    def table(self, df: pd.DataFrame, max_rows: int = 15, col_widths: list[float] | None = None):
        df = df.head(max_rows)
        widths = col_widths or [190 / max(len(df.columns), 1)] * len(df.columns)
        self.set_font("Helvetica", "B", 8.5)
        self.set_fill_color(237, 233, 254)
        for c, w in zip(df.columns, widths):
            self.cell(w, 7, _latin1(str(c))[:28], border=0, fill=True)
        self.ln()
        self.set_font("Helvetica", "", 8.5)
        for i, row in enumerate(df.itertuples(index=False)):
            fill = i % 2 == 1
            self.set_fill_color(248, 250, 252)
            for v, w in zip(row, widths):
                txt = fmt_num(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else str(v)
                self.cell(w, 6, _latin1(txt)[:32], border=0, fill=fill)
            self.ln()
        self.ln(2)

    def image_fig(self, fig, h: float = 70):
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=160, bbox_inches="tight")
        plt.close(fig)
        buf.seek(0)
        if self.get_y() + h > 280:
            self.add_page()
        self.image(buf, x=10, w=190, h=h)
        self.ln(3)


def _mpl_style(ax, title: str):
    ax.set_title(title, fontsize=11, color="#1e1b4b", loc="left", fontweight="bold")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    ax.tick_params(labelsize=8)


def build_pdf(df: pd.DataFrame, profile: DatasetProfile, roles: ColumnRoles, insights: list[Insight],
              kpi_values: dict, dataset_name: str, chat_history: list[dict] | None = None,
              ai_summary: str | None = None) -> bytes:
    pdf = _PDF(f"Business Intelligence Report - {dataset_name}")
    pdf.add_page()
    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(*GREY)
    pdf.cell(0, 6, f"Generated {datetime.now():%d %b %Y, %H:%M}", new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(0, 0, 0)

    pdf.h2("Key metrics")
    labels = {"revenue": "Revenue", "profit": "Profit", "margin_pct": "Margin %", "avg_order_value": "Avg order value",
              "units": "Units sold", "customers": "Customers", "rows": "Records", "mom_growth_pct": "MoM growth %"}
    def kfmt(k: str, v: float) -> str:
        if k.endswith("pct"):
            return f"{v:.1f}%"
        if k in {"rows", "customers"}:
            return f"{int(v):,}"
        return f"{v:,.2f}"
    kdf = pd.DataFrame([{"Metric": labels.get(k, k), "Value": kfmt(k, v)}
                        for k, v in kpi_values.items() if v is not None])
    pdf.table(kdf, col_widths=[95, 95])

    if ai_summary:
        pdf.h2("Executive summary (AI-written from computed facts)")
        pdf.para(ai_summary)

    pdf.h2("Key insights")
    for i, ins in enumerate(insights, 1):
        pdf.set_font("Helvetica", "B", 10)
        pdf.multi_cell(0, 5.5, _latin1(f"{i}. {ins.title}"), new_x="LMARGIN", new_y="NEXT")
        pdf.para(ins.detail, 9.5)

    pdf.h2("Data quality")
    pdf.para(f"{profile.n_rows:,} rows x {profile.n_cols} columns. Quality score {profile.quality_score}/100 "
             f"({quality_label(profile.quality_score)}): completeness {profile.quality_breakdown['completeness']}%, "
             f"uniqueness {profile.quality_breakdown['uniqueness']}%, consistency {profile.quality_breakdown['consistency']}%. "
             f"Missing cells: {profile.missing_total:,}. Duplicate rows: {profile.duplicate_rows:,}.")

    rev = roles.revenue
    if rev and roles.date:
        m = df.dropna(subset=[roles.date]).set_index(roles.date)[rev].resample("MS").sum()
        fig, ax = plt.subplots(figsize=(9, 3.2))
        ax.plot(m.index, m.values, color="#7c3aed", linewidth=2.2, marker="o", markersize=3)
        ax.fill_between(m.index, m.values, alpha=0.12, color="#7c3aed")
        _mpl_style(ax, f"Monthly {rev}")
        pdf.h2("Trend")
        pdf.image_fig(fig, 62)
    for dim in [roles.product, roles.region]:
        if rev and dim:
            g = df.groupby(dim)[rev].sum().sort_values(ascending=False).head(10)
            fig, ax = plt.subplots(figsize=(9, 3.2))
            ax.bar(g.index.astype(str), g.values, color="#6366f1")
            ax.tick_params(axis="x", rotation=30)
            _mpl_style(ax, f"{rev.title()} by {dim}")
            pdf.image_fig(fig, 62)
            t = g.reset_index()
            t["share %"] = (100 * t[rev] / df[rev].sum()).map(lambda x: f"{x:.1f}%")
            pdf.table(t, col_widths=[80, 60, 50])

    if chat_history:
        pdf.add_page()
        pdf.h2("Assistant Q&A log")
        for turn in chat_history[-12:]:
            pdf.set_font("Helvetica", "B", 9.5)
            prefix = "Q: " if turn["role"] == "user" else "A: "
            text = turn["content"].replace("**", "").replace("<sub>", "").replace("</sub>", "")
            if turn["role"] == "user":
                pdf.multi_cell(0, 5.5, _latin1(prefix + text), new_x="LMARGIN", new_y="NEXT")
            else:
                pdf.para(prefix + text[:1500], 9)
            pdf.ln(1)

    return bytes(pdf.output())


def build_excel(sheets: dict[str, pd.DataFrame]) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        for name, frame in sheets.items():
            out = frame.copy()
            for c in out.columns:  # Excel can't store timezone-aware datetimes
                if isinstance(out[c].dtype, pd.DatetimeTZDtype):
                    out[c] = out[c].dt.tz_localize(None)
            out.to_excel(writer, sheet_name=name[:31], index=False)
            ws = writer.sheets[name[:31]]
            for col_cells in ws.columns:
                width = max(len(str(c.value)) if c.value is not None else 0 for c in col_cells[:200])
                ws.column_dimensions[col_cells[0].column_letter].width = min(max(10, width + 2), 50)
    return buf.getvalue()


def build_summary_csv(kpi_values: dict, insights: list[Insight], profile: DatasetProfile) -> bytes:
    rows = [{"section": "KPI", "item": k, "value": round(v, 4) if isinstance(v, float) else v} for k, v in kpi_values.items()]
    rows += [{"section": "Quality", "item": k, "value": v} for k, v in profile.quality_breakdown.items()]
    rows.append({"section": "Quality", "item": "score", "value": profile.quality_score})
    rows += [{"section": "Insight", "item": i.title, "value": i.detail} for i in insights]
    return pd.DataFrame(rows).to_csv(index=False).encode("utf-8")
