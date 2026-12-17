"""Plotly chart builders with one consistent dark theme."""
from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from .analytics import ALLOWED_AGGS, AnalysisError, DataAnalyzer

PALETTE = ["#8b5cf6", "#3b82f6", "#22d3ee", "#a78bfa", "#60a5fa", "#f472b6", "#34d399", "#fbbf24", "#f87171", "#818cf8"]
BG = "rgba(0,0,0,0)"
GRID = "rgba(148,163,184,0.12)"
TEXT = "#cbd5e1"


def style(fig: go.Figure, title: str | None = None, height: int = 360) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color="#e2e8f0"), x=0.01) if title else None,
        paper_bgcolor=BG, plot_bgcolor=BG, height=height,
        font=dict(family="Inter, system-ui, sans-serif", color=TEXT, size=12),
        margin=dict(l=10, r=10, t=48 if title else 16, b=10),
        # Legends go under the plot so they never collide with the title.
        legend=dict(bgcolor=BG, orientation="h", yanchor="top", y=-0.2, xanchor="left", x=0, title_text=""),
        colorway=PALETTE, hoverlabel=dict(bgcolor="#1e1b4b", font_color="#f8fafc", bordercolor="#8b5cf6"),
    )
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID)
    return fig


def trend_chart(df: pd.DataFrame, date_col: str, value_col: str, freq: str = "MS", title: str | None = None) -> go.Figure:
    s = df.dropna(subset=[date_col]).set_index(date_col)[value_col].resample(freq).sum().reset_index()
    fig = go.Figure(go.Scatter(x=s[date_col], y=s[value_col], mode="lines+markers", line=dict(color="#8b5cf6", width=3, shape="spline"),
                               fill="tozeroy", fillcolor="rgba(139,92,246,0.15)", marker=dict(size=6, color="#a78bfa"),
                               name=value_col, hovertemplate="%{x|%b %Y}<br>%{y:,.0f}<extra></extra>"))
    return style(fig, title or f"{value_col.title()} over time")


def bar_chart(df: pd.DataFrame, group_col: str, value_col: str, top_n: int = 10, title: str | None = None,
              horizontal: bool = True) -> go.Figure:
    s = df.groupby(group_col)[value_col].sum().sort_values(ascending=False).head(top_n).reset_index()
    if horizontal:
        s = s.iloc[::-1]
        fig = go.Figure(go.Bar(x=s[value_col], y=s[group_col].astype(str), orientation="h",
                               marker=dict(color=s[value_col], colorscale=[[0, "#3b82f6"], [1, "#8b5cf6"]]),
                               hovertemplate="%{y}<br>%{x:,.0f}<extra></extra>"))
    else:
        fig = go.Figure(go.Bar(x=s[group_col].astype(str), y=s[value_col],
                               marker=dict(color=s[value_col], colorscale=[[0, "#3b82f6"], [1, "#8b5cf6"]]),
                               hovertemplate="%{x}<br>%{y:,.0f}<extra></extra>"))
    return style(fig, title or f"Top {group_col} by {value_col}")


def donut_chart(df: pd.DataFrame, group_col: str, value_col: str, title: str | None = None) -> go.Figure:
    s = df.groupby(group_col)[value_col].sum().sort_values(ascending=False).reset_index()
    if len(s) > 8:
        other = s.iloc[7:][value_col].sum()
        s = pd.concat([s.iloc[:7], pd.DataFrame({group_col: ["Other"], value_col: [other]})])
    fig = go.Figure(go.Pie(labels=s[group_col].astype(str), values=s[value_col], hole=0.62,
                           marker=dict(colors=PALETTE, line=dict(color="#0b1020", width=2)),
                           hovertemplate="%{label}<br>%{value:,.0f} (%{percent})<extra></extra>",
                           sort=False))
    fig = style(fig, title or f"{value_col.title()} by {group_col}")
    fig.update_layout(legend=dict(orientation="h", yanchor="top", y=-0.02, xanchor="center", x=0.5))
    return fig


def stacked_area(df: pd.DataFrame, date_col: str, value_col: str, group_col: str, freq: str = "MS", title: str | None = None) -> go.Figure:
    pv = (df.dropna(subset=[date_col]).groupby([pd.Grouper(key=date_col, freq=freq), group_col])[value_col]
          .sum().reset_index())
    fig = px.area(pv, x=date_col, y=value_col, color=group_col, color_discrete_sequence=PALETTE)
    fig.update_xaxes(title=None)  # dates are self-explanatory; the label collided with the legend
    return style(fig, title or f"{value_col.title()} by {group_col} over time")


def heatmap(corr: pd.DataFrame, title: str = "Correlation matrix") -> go.Figure:
    fig = go.Figure(go.Heatmap(z=corr.values, x=corr.columns, y=corr.index, zmin=-1, zmax=1,
                               colorscale=[[0, "#3b82f6"], [0.5, "#0f172a"], [1, "#8b5cf6"]],
                               text=corr.round(2).values, texttemplate="%{text}", hoverongaps=False))
    return style(fig, title, height=420)


SEGMENT_COLORS = {"Champions": "#8b5cf6", "Loyal": "#3b82f6", "Regulars": "#22d3ee", "Promising": "#34d399",
                  "Needs Attention": "#fbbf24", "At Risk": "#f472b6", "Hibernating": "#64748b"}


def segment_color_map(names) -> dict[str, str]:
    out, extra = {}, iter(PALETTE[3:])
    for n in names:
        base = next((k for k in SEGMENT_COLORS if str(n).startswith(k)), None)
        out[n] = SEGMENT_COLORS[base] if base else next(extra, "#a78bfa")
    return out


def segment_scatter(customers: pd.DataFrame, title: str = "Customer segments (RFM)") -> go.Figure:
    # Log axes: a few very large customers would otherwise squash everyone else into a corner.
    fig = px.scatter(customers, x="frequency", y="monetary", color="segment", opacity=0.75, log_x=True, log_y=True,
                     hover_data={"recency_days": True}, color_discrete_map=segment_color_map(customers["segment"].unique()),
                     labels={"frequency": "Orders (log scale)", "monetary": "Total spend (log scale)", "recency_days": "Days since last order"})
    fig.update_traces(marker=dict(size=8, line=dict(width=0)))
    return style(fig, title, height=420)


def segment_donut(summary: pd.DataFrame, title: str = "Revenue share by segment") -> go.Figure:
    cmap = segment_color_map(summary["segment"])
    fig = go.Figure(go.Pie(labels=summary["segment"], values=summary["total_spend"], hole=0.62, sort=False,
                           marker=dict(colors=[cmap[s] for s in summary["segment"]], line=dict(color="#0b1020", width=2)),
                           hovertemplate="%{label}<br>%{value:,.0f} (%{percent})<extra></extra>"))
    fig = style(fig, title, height=420)
    fig.update_layout(legend=dict(orientation="h", yanchor="top", y=-0.02, xanchor="center", x=0.5))
    return fig


def anomaly_scatter(scored: pd.DataFrame, x: str, y: str, title: str = "Anomaly detection (Isolation Forest)") -> go.Figure:
    normal, anom = scored[~scored["is_anomaly"]], scored[scored["is_anomaly"]]
    fig = go.Figure()
    fig.add_trace(go.Scattergl(x=normal[x], y=normal[y], mode="markers", name="Normal",
                               marker=dict(color="rgba(96,165,250,0.35)", size=5)))
    fig.add_trace(go.Scattergl(x=anom[x], y=anom[y], mode="markers", name="Anomaly",
                               marker=dict(color="#f472b6", size=10, line=dict(color="white", width=1), symbol="diamond"),
                               text=anom["main_driver"], hovertemplate="%{text}<extra></extra>"))
    fig.update_xaxes(title=x)
    fig.update_yaxes(title=y)
    return style(fig, title, height=420)


def forecast_chart(history: pd.DataFrame, forecast: pd.DataFrame, title: str = "Sales forecast") -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=history["period"], y=history["actual"], name="Actual", mode="lines+markers",
                             line=dict(color="#8b5cf6", width=3)))
    fig.add_trace(go.Scatter(x=history["period"], y=history["fitted"], name="Trend", mode="lines",
                             line=dict(color="#64748b", dash="dot")))
    fig.add_trace(go.Scatter(x=list(forecast["period"]) + list(forecast["period"][::-1]),
                             y=list(forecast["upper"]) + list(forecast["lower"][::-1]), fill="toself",
                             fillcolor="rgba(34,211,238,0.15)", line=dict(width=0), name="80% interval", hoverinfo="skip"))
    # Start the forecast line at the last actual point so the two lines join up.
    fx = [history["period"].iloc[-1]] + list(forecast["period"])
    fy = [history["actual"].iloc[-1]] + list(forecast["forecast"])
    fig.add_trace(go.Scatter(x=fx, y=fy, name="Forecast", mode="lines+markers",
                             line=dict(color="#22d3ee", width=3, dash="dash")))
    return style(fig, title, height=400)


# --------------------------------------------------------------------------- #
# Generic chart from a validated spec (used by the AI chart tool)
# --------------------------------------------------------------------------- #
CHART_TYPES = {"bar", "line", "pie", "scatter", "histogram", "area"}


def figure_from_spec(analyzer: DataAnalyzer, spec: dict[str, Any]) -> go.Figure:
    """Build a chart from a small JSON spec. Every field is validated, so the
    LLM can describe a chart but can't run anything."""
    ctype = str(spec.get("chart_type", "bar")).lower()
    if ctype not in CHART_TYPES:
        raise AnalysisError(f"chart_type must be one of {sorted(CHART_TYPES)}")
    agg = str(spec.get("agg") or "sum").lower()
    agg = "mean" if agg in {"avg", "average"} else agg
    if agg not in ALLOWED_AGGS:
        raise AnalysisError(f"agg must be one of {sorted(ALLOWED_AGGS)}")
    df = analyzer.apply_filters(spec.get("filters"))
    x = analyzer.resolve_column(spec["x"]) if spec.get("x") else None
    y = analyzer.resolve_column(spec["y"]) if spec.get("y") else None
    color = analyzer.resolve_column(spec["color"]) if spec.get("color") else None
    title = spec.get("title")
    top_n = int(spec.get("top_n") or 15)

    if x is None:
        raise AnalysisError("A chart needs an 'x' column.")
    if ctype == "histogram":
        return style(px.histogram(df, x=x, color=color, nbins=40, color_discrete_sequence=PALETTE), title or f"Distribution of {x}")
    if ctype == "scatter":
        if y is None:
            raise AnalysisError("A scatter chart needs both 'x' and 'y'.")
        plot_df = df.sample(5000, random_state=0) if len(df) > 5000 else df
        return style(px.scatter(plot_df, x=x, y=y, color=color, opacity=0.7, color_discrete_sequence=PALETTE), title or f"{y} vs {x}")

    is_date = pd.api.types.is_datetime64_any_dtype(df[x])
    freq = {"day": "D", "week": "W", "month": "MS", "quarter": "QS", "year": "YS"}.get(str(spec.get("time_grain") or "month"), "MS")
    keys = [pd.Grouper(key=x, freq=freq) if is_date else x] + ([color] if color else [])
    if y is None:
        grouped = df.groupby(keys).size().rename("count").reset_index()
        y_name = "count"
    else:
        if agg not in {"count", "nunique"} and not pd.api.types.is_numeric_dtype(df[y]):
            raise AnalysisError(f"Column '{y}' is not numeric; use agg='count'.")
        grouped = df.groupby(keys)[y].agg(agg).reset_index()
        y_name = y
    if not is_date and not color:
        grouped = grouped.sort_values(y_name, ascending=False).head(top_n)
    label = f"{agg} of {y}" if y else "count"
    title = title or f"{label.capitalize()} by {x}"
    if ctype == "pie":
        fig = px.pie(grouped, names=x, values=y_name, hole=0.55, color_discrete_sequence=PALETTE)
    elif ctype in {"line", "area"}:
        grouped = grouped.sort_values(x)
        fn = px.line if ctype == "line" else px.area
        fig = fn(grouped, x=x, y=y_name, color=color, color_discrete_sequence=PALETTE, markers=ctype == "line")
    else:
        fig = px.bar(grouped, x=x, y=y_name, color=color, color_discrete_sequence=PALETTE)
    return style(fig, title)
