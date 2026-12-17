"""Rule-based business insights computed directly with pandas.

These are used in demo mode, on the dashboard and in reports. Every number
is calculated; the text is just a template around it."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .analytics import AnalysisError, DataAnalyzer
from .schema import ColumnRoles


@dataclass
class Insight:
    title: str
    detail: str
    kind: str  # "positive" | "negative" | "neutral"


def fmt_num(v: float) -> str:
    a = abs(v)
    if a >= 1e9:
        return f"{v / 1e9:.2f}B"
    if a >= 1e6:
        return f"{v / 1e6:.2f}M"
    if a >= 1e3:
        return f"{v / 1e3:.1f}K"
    return f"{v:,.2f}" if a % 1 else f"{v:,.0f}"


def kpis(df: pd.DataFrame, roles: ColumnRoles) -> dict[str, float | None]:
    out: dict[str, float | None] = {"rows": float(len(df))}
    if roles.revenue:
        out["revenue"] = float(df[roles.revenue].sum())
        out["avg_order_value"] = float(df[roles.revenue].mean())
    if roles.profit:
        out["profit"] = float(df[roles.profit].sum())
        if roles.revenue and out["revenue"]:
            out["margin_pct"] = 100 * out["profit"] / out["revenue"]
    if roles.quantity:
        out["units"] = float(df[roles.quantity].sum())
    if roles.customer:
        out["customers"] = float(df[roles.customer].nunique())
    if roles.date and roles.revenue:
        m = df.dropna(subset=[roles.date]).set_index(roles.date)[roles.revenue].resample("MS").sum()
        if len(m) >= 2 and m.iloc[-2]:
            out["mom_growth_pct"] = 100 * (m.iloc[-1] - m.iloc[-2]) / m.iloc[-2]
    return out


def generate_insights(df: pd.DataFrame, roles: ColumnRoles, max_items: int = 6) -> list[Insight]:
    a = DataAnalyzer(df)
    rev = roles.revenue
    out: list[Insight] = []
    if not rev:
        num = a.numeric_columns
        if num:
            c = num[0]
            out.append(Insight(f"'{c}' overview", f"Total {fmt_num(df[c].sum())}, average {fmt_num(df[c].mean())}, "
                               f"range {fmt_num(df[c].min())} to {fmt_num(df[c].max())}.", "neutral"))
        return out

    # Trend: last 3 months vs previous 3
    if roles.date:
        try:
            ts = a.time_series(roles.date, rev, "M")
            change = ts.get("recent_change_pct")
            if change is not None:
                kind = "positive" if change > 0 else "negative"
                word = "up" if change > 0 else "down"
                out.append(Insight(f"{rev.title()} is {word} {abs(change):.1f}% recently",
                                   f"Average monthly {rev} over the last 3 months is {word} {abs(change):.1f}% versus the "
                                   f"3 months before. Best month: {ts['best_period']['period'][:7]} "
                                   f"({fmt_num(ts['best_period']['value'])}).", kind))
            # Biggest driver of the change
            dims = [d for d in [roles.region, roles.category, roles.product] if d]
            best = None
            for d in dims:
                ch = a.change_drivers(roles.date, rev, d, "M", 3)
                worst = ch["breakdown"][0] if ch["total_change"] < 0 else ch["breakdown"][-1]
                if best is None or abs(worst["change"]) > abs(best[1]["change"]):
                    best = (d, worst, ch)
            if best:
                d, row, ch = best
                direction = "decline" if ch["total_change"] < 0 else "growth"
                out.append(Insight(f"Biggest driver of {direction}: {row[d]} ({d})",
                                   f"{row[d]} changed by {fmt_num(row['change'])} ({row['change_pct']}%), "
                                   f"{row['share_of_total_change_pct']}% of the total {direction} in {rev}.",
                                   "negative" if direction == "decline" else "positive"))
        except AnalysisError:
            pass

    # Top product concentration
    if roles.product:
        g = df.groupby(roles.product)[rev].sum().sort_values(ascending=False)
        top3 = 100 * g.head(3).sum() / g.sum()
        out.append(Insight(f"Top product: {g.index[0]}",
                           f"{g.index[0]} generates {fmt_num(g.iloc[0])} ({100 * g.iloc[0] / g.sum():.1f}% of {rev}). "
                           f"The top 3 products make up {top3:.1f}%.", "neutral"))
    # Region
    if roles.region:
        g = df.groupby(roles.region)[rev].sum().sort_values(ascending=False)
        out.append(Insight(f"Strongest region: {g.index[0]}",
                           f"{g.index[0]} leads with {fmt_num(g.iloc[0])} ({100 * g.iloc[0] / g.sum():.1f}%); "
                           f"weakest is {g.index[-1]} with {fmt_num(g.iloc[-1])} ({100 * g.iloc[-1] / g.sum():.1f}%).",
                           "neutral"))
    # Margin by category
    if roles.profit and roles.category:
        g = df.groupby(roles.category)[[rev, roles.profit]].sum()
        g["margin"] = 100 * g[roles.profit] / g[rev]
        lo, hi = g["margin"].idxmin(), g["margin"].idxmax()
        out.append(Insight(f"Lowest margin category: {lo}",
                           f"{lo} earns a {g.loc[lo, 'margin']:.1f}% profit margin versus {g.loc[hi, 'margin']:.1f}% "
                           f"for {hi}.", "negative" if g.loc[lo, "margin"] < 15 else "neutral"))
    # Customer concentration (Pareto)
    if roles.customer:
        c = df.groupby(roles.customer)[rev].sum().sort_values(ascending=False)
        top20 = 100 * c.head(max(1, int(np.ceil(len(c) * 0.2)))).sum() / c.sum()
        out.append(Insight(f"Top 20% of customers drive {top20:.0f}% of {rev}",
                           f"{len(c):,} customers in total; the top customer spent {fmt_num(c.iloc[0])}.",
                           "neutral"))
    # Discount vs profit
    if "discount" in df.columns and roles.profit and pd.api.types.is_numeric_dtype(df["discount"]):
        r = df["discount"].corr(df[roles.profit])
        if pd.notna(r) and abs(r) >= 0.2:  # same threshold as 'weak' in analytics
            out.append(Insight("Discounts and profit are linked",
                               f"Correlation between discount and {roles.profit} is {r:.2f} "
                               f"({'higher discounts go with lower profit' if r < 0 else 'higher discounts go with higher profit'}).",
                               "negative" if r < 0 else "positive"))
    return out[:max_items]
