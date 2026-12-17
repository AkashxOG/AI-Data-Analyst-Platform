"""Custom LangChain tools.

How it works: each tool is a normal Python function with a clear name, a
docstring and typed arguments. LangChain turns these into a schema the LLM
can read. When the LLM decides "I need the total revenue", it asks to call
`sum_column(column="revenue")`; *our* code runs the pandas calculation and
returns the real number. The LLM only chooses tools and writes the answer.

Tools are created by a factory (`build_tools`) so each one is bound to the
current dataset -- different uploads never share data.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable, Literal

import plotly.graph_objects as go
from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, Field

from . import charts, ml
from .analytics import AnalysisError, DataAnalyzer
from .schema import ColumnRoles

MAX_TOOL_OUTPUT_CHARS = 6000


@dataclass
class ChartSink:
    """Collects charts produced by tools during one question so the UI can show them."""
    charts: list[tuple[str, go.Figure]] = field(default_factory=list)
    tables: list[tuple[str, Any]] = field(default_factory=list)

    def add_chart(self, title: str, fig: go.Figure) -> None:
        self.charts.append((title, fig))

    def clear(self) -> None:
        self.charts.clear()
        self.tables.clear()


# ----------------------------------------------------------------- arg schemas
Operator = Literal["==", "!=", ">", ">=", "<", "<=", "contains", "in", "not_in", "between"]


class FilterCondition(BaseModel):
    column: str = Field(description="Exact column name to filter on.")
    operator: Operator = Field(default="==", description="Comparison operator.")
    value: str = Field(
        description="Value to compare with, as text. For 'in'/'not_in' use comma-separated values "
                    "(e.g. 'North,South'); for 'between' use 'low,high' (numbers or YYYY-MM-DD dates)."
    )


def _filters_to_dicts(filters: list[FilterCondition] | list[dict] | None) -> list[dict] | None:
    if not filters:
        return None
    out = []
    for f in filters:
        d = f.model_dump() if isinstance(f, BaseModel) else dict(f)
        if d.get("operator") in {"in", "not_in", "between"} and isinstance(d.get("value"), str):
            d["value"] = [v.strip() for v in d["value"].split(",") if v.strip()]
        out.append(d)
    return out


def _dump(result: Any) -> str:
    text = json.dumps(result, default=str, ensure_ascii=False)
    if len(text) > MAX_TOOL_OUTPUT_CHARS:
        text = text[:MAX_TOOL_OUTPUT_CHARS] + ' ... [truncated: ask for fewer rows or a narrower filter]'
    return text


def _safe(fn: Callable[[], Any]) -> str:
    """Run a calculation and turn expected errors into messages the LLM can fix."""
    try:
        return _dump(fn())
    except (AnalysisError, ml.MLError, KeyError, ValueError, TypeError) as exc:
        return f"ERROR: {exc}"


# ------------------------------------------------------------------- factory
def build_tools(analyzer: DataAnalyzer, roles: ColumnRoles, sink: ChartSink,
                retriever: Callable[[str], str] | None = None) -> list[BaseTool]:
    """Create all tools bound to one dataset."""
    df = analyzer.df

    @tool
    def dataset_overview() -> str:
        """Get the list of columns, their data types, detected business roles (revenue, date,
        product, region, customer...), row count and date range. Call this first if unsure
        which column to use."""
        def run():
            info = {
                "rows": len(df), "columns": len(df.columns),
                "column_types": {str(c): str(t) for c, t in df.dtypes.items()},
                "detected_roles": roles.as_dict(),
            }
            if roles.date:
                info["date_range"] = [str(df[roles.date].min().date()), str(df[roles.date].max().date())]
            return info
        return _safe(run)

    def _agg_tool(op: str):
        def inner(column: str, filters: list[FilterCondition] | None = None) -> str:
            return _safe(lambda: analyzer.aggregate(column, op, _filters_to_dicts(filters)))
        return inner

    @tool
    def sum_column(column: str, filters: list[FilterCondition] | None = None) -> str:
        """Calculate the exact SUM (total) of a numeric column, e.g. total revenue or total
        quantity. Optional filters restrict the rows (e.g. region == North)."""
        return _agg_tool("sum")(column, filters)

    @tool
    def average_column(column: str, filters: list[FilterCondition] | None = None) -> str:
        """Calculate the exact AVERAGE (mean) of a numeric column, e.g. average order value.
        Optional filters restrict the rows."""
        return _agg_tool("mean")(column, filters)

    @tool
    def max_column(column: str, filters: list[FilterCondition] | None = None) -> str:
        """Find the MAXIMUM value of a numeric column and return the full row where it occurs
        (e.g. the single largest order). For 'which product has the highest total sales' use
        group_by_aggregate instead."""
        return _agg_tool("max")(column, filters)

    @tool
    def min_column(column: str, filters: list[FilterCondition] | None = None) -> str:
        """Find the MINIMUM value of a numeric column and return the full row where it occurs."""
        return _agg_tool("min")(column, filters)

    @tool
    def count_rows(column: str, distinct: bool = False, filters: list[FilterCondition] | None = None) -> str:
        """Count rows (non-empty values of a column) or, with distinct=True, the number of
        unique values (e.g. number of unique customers)."""
        return _safe(lambda: analyzer.aggregate(column, "nunique" if distinct else "count", _filters_to_dicts(filters)))

    @tool
    def group_by_aggregate(group_column: str, value_column: str | None = None,
                           aggregation: Literal["sum", "mean", "median", "max", "min", "count", "nunique"] = "sum",
                           top_n: int = 10, ascending: bool = False,
                           filters: list[FilterCondition] | None = None) -> str:
        """Group rows by a column and aggregate another, sorted. Use for rankings and
        breakdowns: 'which product has the highest sales', 'revenue by region', 'average
        rating per category', 'worst performing city' (ascending=True)."""
        return _safe(lambda: analyzer.group_by(group_column, value_column, aggregation, top_n, ascending,
                                               _filters_to_dicts(filters)))

    @tool
    def filter_data(filters: list[FilterCondition], columns: list[str] | None = None, limit: int = 20) -> str:
        """Return rows matching filter conditions plus the matching row count and numeric
        totals. Use to look up specific records, e.g. orders above 1000 or orders in Mumbai."""
        return _safe(lambda: analyzer.filter_rows(_filters_to_dicts(filters) or [], columns, limit))

    @tool
    def correlation_analysis(columns: list[str] | None = None, target: str | None = None) -> str:
        """Pearson correlation between numeric columns. Give `target` to see what relates to
        one metric (e.g. target='profit'). Correlation is not causation."""
        def run():
            res = analyzer.correlation(columns, target)
            import pandas as pd
            sink.add_chart("Correlation matrix", charts.heatmap(pd.DataFrame(res["matrix"])))
            res.pop("matrix")
            return res
        return _safe(run)

    @tool
    def detect_outliers(column: str, method: Literal["iqr", "zscore"] = "iqr", limit: int = 10) -> str:
        """Find statistical outliers in ONE numeric column using the IQR rule (default) or
        z-scores. Returns bounds, count and the most extreme rows."""
        return _safe(lambda: analyzer.outliers(column, method, None, limit))

    @tool
    def find_anomalies(columns: list[str] | None = None, contamination: float = 0.01, limit: int = 10) -> str:
        """Machine-learning anomaly detection (Isolation Forest) across several numeric columns
        at once. Use for 'find unusual transactions'. Returns the most anomalous rows and the
        column that makes each one unusual."""
        def run():
            cols = [analyzer.resolve_column(c) for c in columns] if columns else None
            scored = ml.detect_anomalies(df, cols, contamination)
            anom = scored[scored["is_anomaly"]].sort_values("anomaly_score", ascending=False)
            num = cols or [c for c in analyzer.numeric_columns]
            x = roles.quantity if roles.quantity in num else num[0]
            y = roles.revenue if roles.revenue in num else (num[1] if len(num) > 1 else num[0])
            sink.add_chart("Anomalies", charts.anomaly_scatter(scored, x, y))
            from .analytics import records
            return {"method": "IsolationForest", "rows_checked": len(scored), "anomalies_found": int(len(anom)),
                    "contamination": contamination, "most_anomalous": records(anom, max(1, min(limit, 30)))}
        return _safe(run)

    @tool
    def time_series_analysis(value_column: str | None = None, date_column: str | None = None,
                             frequency: Literal["D", "W", "M", "Q", "Y"] = "M",
                             aggregation: Literal["sum", "mean", "count", "median", "max", "min"] = "sum",
                             filters: list[FilterCondition] | None = None) -> str:
        """Aggregate a metric over time (daily/weekly/monthly/quarterly/yearly) and report the
        trend direction, best/worst period and recent change. Also draws a line chart. Use
        for 'show monthly sales' or 'is revenue growing?'."""
        def run():
            dcol = date_column or roles.date
            if not dcol:
                raise AnalysisError("No date column found in this dataset.")
            res = analyzer.time_series(dcol, value_column, frequency, aggregation, _filters_to_dicts(filters))
            import pandas as pd
            series = pd.DataFrame(res["series"])
            vname = res["value_column"]
            fig = go.Figure(go.Scatter(x=series["period"], y=series[vname], mode="lines+markers",
                                       line=dict(color="#8b5cf6", width=3), fill="tozeroy",
                                       fillcolor="rgba(139,92,246,0.15)"))
            sink.add_chart(f"{vname} by period", charts.style(fig, f"{aggregation.title()} of {vname} by period ({frequency})"))
            if len(res["series"]) > 36:
                res["series"] = res["series"][-36:]
                res["series_note"] = "Only the last 36 periods are listed."
            return res
        return _safe(run)

    @tool
    def explain_change(dimension: str, value_column: str | None = None, periods: int = 3,
                       frequency: Literal["M", "Q", "W"] = "M") -> str:
        """Explain WHY a metric went up or down: compares the last `periods` periods with the
        `periods` before, broken down by a dimension (e.g. region, product, category, channel),
        showing which groups contributed most to the change. Call it for several dimensions
        to answer 'why are sales decreasing?'."""
        def run():
            if not roles.date:
                raise AnalysisError("No date column found in this dataset.")
            vcol = value_column or roles.revenue
            if not vcol:
                raise AnalysisError("Please specify value_column.")
            return analyzer.change_drivers(roles.date, vcol, dimension, frequency, periods)
        return _safe(run)

    @tool
    def create_chart(chart_type: Literal["bar", "line", "pie", "scatter", "histogram", "area"], x: str,
                     y: str | None = None, aggregation: Literal["sum", "mean", "count", "median", "max", "min"] = "sum",
                     color: str | None = None, top_n: int = 15,
                     time_grain: Literal["day", "week", "month", "quarter", "year"] = "month",
                     title: str | None = None, filters: list[FilterCondition] | None = None) -> str:
        """Draw an interactive chart for the user. x is the category/date column, y the numeric
        column to aggregate (omit y to count rows). The chart is shown in the chat."""
        def run():
            spec = {"chart_type": chart_type, "x": x, "y": y, "agg": aggregation, "color": color, "top_n": top_n,
                    "time_grain": time_grain, "title": title, "filters": _filters_to_dicts(filters)}
            fig = charts.figure_from_spec(analyzer, spec)
            sink.add_chart(title or f"{chart_type} chart", fig)
            return {"status": "chart displayed to the user", "chart_type": chart_type, "x": x, "y": y}
        return _safe(run)

    @tool
    def customer_segmentation() -> str:
        """Segment customers with KMeans clustering on RFM features (recency, frequency,
        monetary value). Returns each segment's size, spend and share of revenue."""
        def run():
            if not (roles.customer and roles.revenue):
                raise AnalysisError("Segmentation needs a customer column and a revenue column.")
            res = ml.customer_segmentation(df, roles.customer, roles.revenue, roles.date)
            sink.add_chart("Customer segments", charts.segment_scatter(res.customers))
            from .analytics import records
            return {"method": "KMeans on RFM", "k": res.k, "silhouette_score": res.silhouette,
                    "segments": records(res.summary)}
        return _safe(run)

    @tool
    def forecast_sales(periods: int = 3, value_column: str | None = None) -> str:
        """Forecast the next months of a metric (default revenue) with a linear-trend model.
        Returns predictions, an 80% interval and backtest error (MAPE). Use only when the user
        asks for a forecast or prediction."""
        def run():
            vcol = analyzer._require_numeric(value_column) if value_column else roles.revenue
            if not (roles.date and vcol):
                raise AnalysisError("Forecasting needs a date column and a numeric value column.")
            res = ml.sales_forecast(df, roles.date, vcol, periods)
            sink.add_chart("Forecast", charts.forecast_chart(res.history, res.forecast, f"{vcol} forecast"))
            from .analytics import records
            return {"method": res.method, "backtest_mape_pct": res.backtest_mape,
                    "trend_per_month": res.slope_per_period, "forecast": records(res.forecast)}
        return _safe(run)

    tools: list[BaseTool] = [
        dataset_overview, sum_column, average_column, max_column, min_column, count_rows,
        group_by_aggregate, filter_data, correlation_analysis, detect_outliers, find_anomalies,
        time_series_analysis, explain_change, create_chart, customer_segmentation, forecast_sales,
    ]

    if retriever is not None:
        @tool
        def search_dataset_knowledge(query: str) -> str:
            """Search the dataset's knowledge base (column descriptions, metadata, data-quality
            notes, pre-computed summaries and any business notes the user added). Use it to
            understand what columns mean or for context -- NOT for exact numbers; compute those
            with the calculation tools."""
            try:
                return retriever(query)
            except Exception as exc:  # embedding API errors etc.
                return f"ERROR: knowledge search failed: {exc}"
        tools.append(search_dataset_knowledge)
    return tools
