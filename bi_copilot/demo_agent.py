"""Demo-mode assistant: works with NO API key.

It is honest about what it is -- a keyword router, not an LLM. It detects the
intent ("total", "top", "trend", "why", "unusual"...), the metric and
dimension columns, and any category values mentioned (e.g. "North"), then
calls the same pandas/ML functions the AI agent uses. It keeps a little
memory of the last question so simple follow-ups ("what about South?",
"and by category?") work.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from . import charts, ml
from .agent import AgentReply
from .analytics import AnalysisError, DataAnalyzer
from .data_loader import is_text
from .insights import fmt_num, generate_insights
from .schema import ColumnRoles

DIM_WORDS = {
    "product": ["product", "item", "sku"], "category": ["category", "categories"],
    "region": ["region", "regions"], "customer": ["customer", "customers", "client"],
}


@dataclass
class DemoState:
    last_intent: str | None = None
    last_metric: str | None = None
    last_dimension: str | None = None
    last_filters: list[dict] = field(default_factory=list)


class DemoAssistant:
    def __init__(self, analyzer: DataAnalyzer, roles: ColumnRoles):
        self.a = analyzer
        self.df = analyzer.df
        self.roles = roles
        self.state = DemoState()
        # Index of category values -> column, for filter detection ("in the North")
        self._values: dict[str, str] = {}
        for c in self.df.columns:
            s = self.df[c]
            if is_text(s) and 1 < s.nunique() <= 60:
                for v in s.dropna().unique():
                    if len(str(v)) >= 3:
                        self._values[str(v).lower()] = c

    # --------------------------------------------------------------- parsing
    def _find_metric(self, q: str) -> str | None:
        for c in self.a.numeric_columns:
            name = str(c).lower()
            if re.search(rf"\b{re.escape(name)}\b", q) or re.search(rf"\b{re.escape(name.replace('_', ' '))}\b", q):
                return c
        if any(w in q for w in ("sales", "revenue", "turnover", "income")) and self.roles.revenue:
            return self.roles.revenue
        if any(w in q for w in ("profit", "margin")) and self.roles.profit:
            return self.roles.profit
        if any(w in q for w in ("units", "quantity", "volume")) and self.roles.quantity:
            return self.roles.quantity
        return None

    def _find_dimension(self, q: str) -> str | None:
        for c in self.df.columns:
            if c in self.a.numeric_columns or c in self.a.datetime_columns:
                continue
            name = str(c).lower()
            if re.search(rf"\b{re.escape(name)}s?\b", q) or re.search(rf"\b{re.escape(name.replace('_', ' '))}s?\b", q):
                return c
        for role, words in DIM_WORDS.items():
            col = getattr(self.roles, role)
            if col and any(re.search(rf"\b{w}\b", q) for w in words):
                return col
        if re.search(r"\bcit(y|ies)\b", q) and "city" in self.df.columns:
            return "city"
        return None

    def _find_filters(self, q: str) -> list[dict]:
        found = []
        for v, col in sorted(self._values.items(), key=lambda kv: -len(kv[0])):
            if re.search(rf"\b{re.escape(v)}\b", q) and not any(f["column"] == col for f in found):
                found.append({"column": col, "operator": "==", "value": v})
        return found

    @staticmethod
    def _intent(q: str) -> str | None:
        rules = [
            ("insights", r"insight|summar|overview|key findings|tell me about"),
            ("why", r"\bwhy\b|reason|cause|driv|decreas|declin|drop|fall|increas|grow"),
            ("anomaly", r"unusual|anomal|outlier|fraud|suspicious|strange|odd "),
            ("forecast", r"forecast|predict|next month|future|projection"),
            ("segment", r"segment|cluster|rfm|customer group|type of customer"),
            ("correlation", r"correlat|relationship|related|relation"),
            ("trend", r"monthly|weekly|daily|quarterly|yearly|trend|over time|per month|by month|timeline"),
            ("top", r"highest|top|best|most|largest|biggest|leading|maximum sales"),
            ("bottom", r"lowest|worst|least|smallest|bottom|weakest"),
            ("average", r"average|mean|avg|typical"),
            ("max", r"\bmax|maximum|largest single|biggest single"),
            ("min", r"\bmin\b|minimum"),
            ("count", r"how many|number of|count"),
            ("total", r"total|sum|overall|how much"),
            ("breakdown", r"\bby\b|breakdown|split|per\b|each"),
        ]
        for name, pattern in rules:
            if re.search(pattern, q):
                return name
        return None

    # ----------------------------------------------------------------- answer
    def ask(self, question: str) -> AgentReply:
        q = question.lower().strip()
        intent = self._intent(q)
        metric = self._find_metric(q)
        dimension = self._find_dimension(q)
        filters = self._find_filters(q)
        follow_up = bool(re.match(r"^(what about|and|how about|same for|now|only)\b", q))
        if follow_up and self.state.last_intent:
            intent = intent if intent not in (None, "breakdown") or not dimension else intent
            intent = intent or self.state.last_intent
            metric = metric or self.state.last_metric
            if not dimension and intent in {"top", "bottom", "breakdown"}:
                dimension = self.state.last_dimension
        metric = metric or self.roles.revenue or (self.a.numeric_columns[0] if self.a.numeric_columns else None)
        try:
            reply = self._dispatch(intent, metric, dimension, filters, q)
        except (AnalysisError, ml.MLError) as exc:
            reply = AgentReply(answer=f"I couldn't compute that: {exc}")
        self.state = DemoState(intent, metric, dimension, filters)
        reply.answer += "\n\n<sub>Demo mode: answered by the offline keyword assistant using exact pandas calculations. " \
                        "Connect Claude or Gemini for full natural-language reasoning.</sub>"
        return reply

    def _filter_text(self, filters: list[dict]) -> str:
        return (" for " + ", ".join(f"{f['column']} = {f['value'].title()}" for f in filters)) if filters else ""

    def _dispatch(self, intent: str | None, metric: str | None, dim: str | None, filters: list[dict], q: str) -> AgentReply:
        a, r = self.a, self.roles
        ft = self._filter_text(filters)
        tc = lambda name, **kw: {"tool": name, "args": kw}  # noqa: E731

        if intent == "insights":
            ins = generate_insights(self.df, r, max_items=5)
            body = "\n".join(f"{i + 1}. **{x.title}** — {x.detail}" for i, x in enumerate(ins))
            return AgentReply(answer=f"Here are {len(ins)} key business insights:\n\n{body}",
                              tool_calls=[tc("generate_insights")],
                              follow_ups=["Why are sales decreasing?", "Find unusual transactions", "Show monthly sales"])

        if intent == "why":
            if not (r.date and metric):
                raise AnalysisError("I need a date column to explain changes over time.")
            ts = a.time_series(r.date, metric, "M", filters=filters)
            dims = [d for d in [r.region, r.category, r.product, "channel"] if d and d in self.df.columns]
            lines, calls = [], [tc("time_series_analysis", value_column=metric)]
            for d in dims[:3]:
                ch = a.change_drivers(r.date, metric, d, "M", 3)
                rows = sorted(ch["breakdown"], key=lambda x: x["change"])
                top = rows[0] if ch["total_change"] < 0 else rows[-1]
                lines.append(f"- By **{d}**: biggest mover is **{top[d]}** ({fmt_num(top['change'])}, "
                             f"{top['change_pct']}%), {top['share_of_total_change_pct']}% of the total change.")
                calls.append(tc("explain_change", dimension=d))
            change = ts.get("recent_change_pct")
            direction = "down" if (change or 0) < 0 else "up"
            head = (f"Average monthly **{metric}**{ft} over the last 3 months is **{direction} {abs(change or 0):.1f}%** "
                    f"versus the previous 3 months (overall trend: {ts['trend_direction']}).")
            fig = charts.trend_chart(a.apply_filters(filters), r.date, metric)
            return AgentReply(answer=head + "\n\nWhere the change comes from (last 3 months vs previous 3):\n" + "\n".join(lines) +
                              "\n\n_These show where the change happened, not necessarily the root cause._",
                              charts=[("Trend", fig)], tool_calls=calls,
                              key_metrics=[{"label": "Recent change", "value": f"{change:.1f}%" if change is not None else "n/a"}])

        if intent == "anomaly":
            scored = ml.detect_anomalies(self.df, None, 0.01)
            anom = scored[scored["is_anomaly"]].sort_values("anomaly_score", ascending=False)
            num = a.numeric_columns
            x = r.quantity or num[0]
            y = r.revenue or num[-1]
            cols = [c for c in [self.df.columns[0], r.date, r.product, r.quantity, r.revenue, "main_driver"] if c]
            fig = charts.anomaly_scatter(scored, x, y)
            preview = anom[list(dict.fromkeys(cols))].head(8).copy()
            for c in preview.columns:
                if pd.api.types.is_datetime64_any_dtype(preview[c]):
                    preview[c] = preview[c].dt.strftime("%Y-%m-%d")
            return AgentReply(
                answer=f"Isolation Forest flagged **{len(anom)} unusual transactions** out of {len(scored):,}. "
                       f"The most anomalous ones are listed below with the column that makes them unusual.\n\n"
                       + preview.to_markdown(index=False),
                charts=[("Anomalies", fig)], tool_calls=[tc("find_anomalies")],
                key_metrics=[{"label": "Anomalies", "value": str(len(anom))}])

        if intent == "forecast":
            if not (r.date and metric):
                raise AnalysisError("Forecasting needs a date column.")
            res = ml.sales_forecast(self.df, r.date, metric, 3)
            rows = "\n".join(f"- {p:%b %Y}: **{fmt_num(v)}** (80% range {fmt_num(lo)}–{fmt_num(hi)})"
                             for p, v, lo, hi in res.forecast[["period", "forecast", "lower", "upper"]].itertuples(index=False))
            return AgentReply(answer=f"Forecast of monthly **{metric}** using *{res.method}* (chosen by backtest):\n\n{rows}\n\n"
                                     f"Backtest error (MAPE on the last months): **{res.backtest_mape}%**. "
                                     "Treat this as a rough trend projection, not a precise prediction.",
                              charts=[("Forecast", charts.forecast_chart(res.history, res.forecast))],
                              tool_calls=[tc("forecast_sales", periods=3)])

        if intent == "segment":
            if not (r.customer and r.revenue):
                raise AnalysisError("Segmentation needs a customer column and a revenue column.")
            res = ml.customer_segmentation(self.df, r.customer, r.revenue, r.date)
            return AgentReply(answer=f"KMeans found **{res.k} customer segments** (silhouette {res.silhouette}):\n\n"
                                     + res.summary.to_markdown(index=False),
                              charts=[("Segments", charts.segment_scatter(res.customers))],
                              tool_calls=[tc("customer_segmentation")])

        if intent == "correlation":
            res = a.correlation(target=metric if metric in a.numeric_columns else None)
            lines = "\n".join(f"- {p['column_a']} ↔ {p['column_b']}: r = {p['pearson_r']} ({p['strength']})" for p in res["pairs"][:6])
            return AgentReply(answer=f"Strongest correlations:\n\n{lines}\n\n_Correlation does not imply causation._",
                              charts=[("Correlation", charts.heatmap(pd.DataFrame(res["matrix"])))],
                              tool_calls=[tc("correlation_analysis")])

        if intent == "trend":
            if not r.date:
                raise AnalysisError("No date column found.")
            freq = "W" if "week" in q else "D" if "dai" in q else "Q" if "quarter" in q else "Y" if "year" in q else "M"
            res = a.time_series(r.date, metric, freq, filters=filters)
            fig = charts.trend_chart(a.apply_filters(filters), r.date, metric,
                                     {"M": "MS", "Q": "QS", "Y": "YS"}.get(freq, freq), f"{metric.title()}{ft} by period")
            return AgentReply(answer=f"**{metric.title()}{ft}** from {res['start']} to {res['end']}: total **{fmt_num(res['total'])}**, "
                                     f"trend **{res['trend_direction']}**. Best period {res['best_period']['period']} "
                                     f"({fmt_num(res['best_period']['value'])}), worst {res['worst_period']['period']} "
                                     f"({fmt_num(res['worst_period']['value'])}).\n\n_{res['note']}_",
                              charts=[("Trend", fig)], tool_calls=[tc("time_series_analysis", value_column=metric, frequency=freq)])

        if intent in {"top", "bottom", "breakdown"} and (dim or intent == "breakdown"):
            dim = dim or r.product or r.category
            if not dim:
                raise AnalysisError("Tell me which column to group by.")
            res = a.group_by(dim, metric, "sum", 10, intent == "bottom", filters)
            rows = res["results"]
            vkey = [k for k in rows[0] if k not in (dim, "share_pct")][0]
            first = rows[0]
            word = {"top": "highest", "bottom": "lowest"}.get(intent, "")
            head = (f"**{first[dim]}** has the {word} total {metric}{ft}: **{fmt_num(first[vkey])}**"
                    + (f" ({first['share_pct']}% of total)." if "share_pct" in first else ".")) if word else \
                   f"Total {metric}{ft} by {dim}:"
            table = pd.DataFrame(rows).to_markdown(index=False, floatfmt=",.2f")
            fig = charts.bar_chart(a.apply_filters(filters), dim, metric, 10, f"{metric.title()} by {dim}{ft}")
            return AgentReply(answer=f"{head}\n\n{table}", charts=[("Ranking", fig)],
                              tool_calls=[tc("group_by_aggregate", group_column=dim, value_column=metric)],
                              key_metrics=[{"label": f"{word.title() or 'Top'} {dim}", "value": str(first[dim])}])

        if intent == "count" and dim:
            res = a.aggregate(dim, "nunique", filters)
            return AgentReply(answer=f"There are **{res['value']:,}** unique **{dim}** values{ft} "
                                     f"(across {res['rows_used']:,} rows).",
                              key_metrics=[{"label": f"Unique {dim}", "value": f"{res['value']:,}"}],
                              tool_calls=[tc("count_rows", column=dim, distinct=True)])

        op = {"average": "mean", "max": "max", "min": "min", "count": "count", "total": "sum", "top": "max", "bottom": "min"}.get(intent or "")
        if op and metric:
            res = a.aggregate(metric, op, filters)
            label = {"mean": "Average", "max": "Maximum", "min": "Minimum", "count": "Count", "sum": "Total"}[op]
            exact = f"{res['value']:,.2f}" if isinstance(res["value"], float) else f"{res['value']:,}"
            ans = f"{label} **{metric}**{ft}: **{exact}** (from {res['rows_used']:,} rows)."
            if "row" in res:
                row = res["row"]
                keys = [k for k in [self.df.columns[0], r.date, r.product, r.customer, r.region] if k]
                ans += "\n\nRecord: " + ", ".join(f"{k} = {row.get(k)}" for k in keys)
            return AgentReply(answer=ans, key_metrics=[{"label": f"{label} {metric}", "value": exact}],
                              tool_calls=[tc({"sum": "sum_column", "mean": "average_column", "max": "max_column",
                                              "min": "min_column", "count": "count_rows"}[op], column=metric)])

        return AgentReply(answer=(
            "In demo mode I understand questions like:\n"
            "- *What is my total revenue?* / *Average profit in the North?*\n"
            "- *Which product has the highest sales?* / *Revenue by region*\n"
            "- *Show monthly sales* / *Why are sales decreasing?*\n"
            "- *Find unusual transactions* / *Segment my customers* / *Forecast sales*\n"
            "- *Give me five important business insights*"),
            follow_ups=["What is my total revenue?", "Which product has the highest sales?", "Show monthly sales"])
