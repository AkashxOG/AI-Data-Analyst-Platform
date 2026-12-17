"""The calculation engine. Every number the app reports comes from here.

Key safety decision: the LLM never writes or runs code. It can only call
these fixed functions with simple arguments (column names, an operator from
an allow-list, a value). Filters are applied with boolean masks, not
`eval()` or `df.query()`, so there is no way to inject code.
"""
from __future__ import annotations

import difflib
from typing import Any, Literal

import numpy as np
import pandas as pd

AggOp = Literal["sum", "mean", "median", "max", "min", "count", "nunique"]
ALLOWED_AGGS = {"sum", "mean", "median", "max", "min", "count", "nunique"}
ALLOWED_OPERATORS = {"==", "!=", ">", ">=", "<", "<=", "contains", "in", "not_in", "between"}
FREQ_ALIASES = {"D": "D", "day": "D", "daily": "D", "W": "W", "week": "W", "weekly": "W",
                "M": "MS", "MS": "MS", "month": "MS", "monthly": "MS",
                "Q": "QS", "QS": "QS", "quarter": "QS", "quarterly": "QS",
                "Y": "YS", "YS": "YS", "year": "YS", "yearly": "YS"}


class AnalysisError(ValueError):
    """Raised with a message the LLM/user can act on (e.g. bad column name)."""


def _to_py(v: Any) -> Any:
    """Convert numpy/pandas scalars into plain JSON-friendly Python values."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return None if np.isnan(v) else round(float(v), 4)
    if isinstance(v, float):
        return round(v, 4)
    if isinstance(v, (pd.Timestamp, np.datetime64)):
        return str(pd.Timestamp(v).date()) if pd.Timestamp(v).time() == pd.Timestamp(0).time() else str(pd.Timestamp(v))
    if isinstance(v, pd.Period):
        return str(v)
    return v


def records(df: pd.DataFrame, limit: int = 50) -> list[dict[str, Any]]:
    return [{k: _to_py(v) for k, v in row.items()} for row in df.head(limit).to_dict(orient="records")]


class DataAnalyzer:
    """Wraps one DataFrame and exposes safe, deterministic analysis methods."""

    def __init__(self, df: pd.DataFrame):
        self.df = df

    # ------------------------------------------------------------------ helpers
    @property
    def numeric_columns(self) -> list[str]:
        return list(self.df.select_dtypes(include="number").columns)

    @property
    def datetime_columns(self) -> list[str]:
        return [c for c in self.df.columns if pd.api.types.is_datetime64_any_dtype(self.df[c])]

    def resolve_column(self, name: str) -> str:
        """Match a column name case-insensitively, with typo tolerance."""
        if name in self.df.columns:
            return name
        if not isinstance(name, str):
            raise AnalysisError(f"Column name must be text, got {name!r}.")
        lookup = {str(c).lower().replace(" ", "_"): c for c in self.df.columns}
        key = name.strip().lower().replace(" ", "_")
        if key in lookup:
            return lookup[key]
        close = difflib.get_close_matches(key, list(lookup), n=1, cutoff=0.75)
        if close:
            return lookup[close[0]]
        raise AnalysisError(
            f"Column '{name}' not found. Available columns: {', '.join(map(str, self.df.columns))}"
        )

    def _require_numeric(self, col: str) -> str:
        col = self.resolve_column(col)
        if not pd.api.types.is_numeric_dtype(self.df[col]):
            raise AnalysisError(f"Column '{col}' is not numeric. Numeric columns: {', '.join(self.numeric_columns)}")
        return col

    def _coerce_value(self, col: str, value: Any) -> Any:
        s = self.df[col]
        if isinstance(value, (list, tuple)):
            return [self._coerce_value(col, v) for v in value]
        if pd.api.types.is_numeric_dtype(s):
            try:
                return float(value)
            except (TypeError, ValueError) as exc:
                raise AnalysisError(f"Value {value!r} is not a number but column '{col}' is numeric.") from exc
        if pd.api.types.is_datetime64_any_dtype(s):
            try:
                return pd.Timestamp(value)
            except (TypeError, ValueError) as exc:
                raise AnalysisError(f"Value {value!r} is not a valid date for column '{col}'.") from exc
        return value

    def _match_category(self, col: str, value: Any) -> Any:
        """Case-insensitive match of a text value against actual column values."""
        if not isinstance(value, str) or pd.api.types.is_numeric_dtype(self.df[col]):
            return value
        uniques = self.df[col].dropna().astype(str).unique()
        lower = {u.lower(): u for u in uniques}
        return lower.get(value.strip().lower(), value)

    def apply_filters(self, filters: list[dict[str, Any]] | None) -> pd.DataFrame:
        """Apply [{"column", "operator", "value"}] filters with boolean masks."""
        df = self.df
        if not filters:
            return df
        mask = pd.Series(True, index=df.index)
        for f in filters:
            col = self.resolve_column(f.get("column", ""))
            op = str(f.get("operator", "==")).strip().lower()
            if op in {"=", "eq", "equals"}:
                op = "=="
            if op not in ALLOWED_OPERATORS:
                raise AnalysisError(f"Operator '{op}' not allowed. Use one of {sorted(ALLOWED_OPERATORS)}.")
            raw_value = f.get("value")
            s = df[col]
            if op == "contains":
                mask &= s.astype(str).str.contains(str(raw_value), case=False, na=False, regex=False)
                continue
            if op in {"in", "not_in"}:
                vals = raw_value if isinstance(raw_value, list) else [raw_value]
                vals = [self._match_category(col, v) for v in vals]
                vals = self._coerce_value(col, vals)
                m = s.isin(vals)
                mask &= m if op == "in" else ~m
                continue
            if op == "between":
                if not isinstance(raw_value, (list, tuple)) or len(raw_value) != 2:
                    raise AnalysisError("'between' needs a value like [low, high].")
                lo, hi = self._coerce_value(col, list(raw_value))
                mask &= s.between(lo, hi)
                continue
            value = self._coerce_value(col, self._match_category(col, raw_value))
            if op == "==":
                mask &= s == value
            elif op == "!=":
                mask &= s != value
            elif op == ">":
                mask &= s > value
            elif op == ">=":
                mask &= s >= value
            elif op == "<":
                mask &= s < value
            elif op == "<=":
                mask &= s <= value
        return df[mask]

    # ------------------------------------------------------------- calculations
    def aggregate(self, column: str, op: str = "sum", filters: list[dict] | None = None) -> dict[str, Any]:
        op = op.lower().strip()
        if op in {"average", "avg"}:
            op = "mean"
        if op not in ALLOWED_AGGS:
            raise AnalysisError(f"Aggregation '{op}' not supported. Use one of {sorted(ALLOWED_AGGS)}.")
        col = self.resolve_column(column) if op in {"count", "nunique"} else self._require_numeric(column)
        data = self.apply_filters(filters)
        s = data[col]
        value = getattr(s, op)()
        result: dict[str, Any] = {
            "operation": op, "column": col, "value": _to_py(value),
            "rows_used": int(len(data)), "non_null_values": int(s.notna().sum()),
        }
        if filters:
            result["filters"] = filters
        # For max/min, also return the full record so we can say *which* row.
        if op in {"max", "min"} and s.notna().any():
            idx = s.idxmax() if op == "max" else s.idxmin()
            result["row"] = {k: _to_py(v) for k, v in data.loc[idx].to_dict().items()}
        return result

    def group_by(
        self, group_column: str, value_column: str | None = None, agg: str = "sum",
        top_n: int = 10, ascending: bool = False, filters: list[dict] | None = None,
    ) -> dict[str, Any]:
        gcol = self.resolve_column(group_column)
        agg = agg.lower().strip()
        if agg in {"average", "avg"}:
            agg = "mean"
        if agg not in ALLOWED_AGGS:
            raise AnalysisError(f"Aggregation '{agg}' not supported. Use one of {sorted(ALLOWED_AGGS)}.")
        data = self.apply_filters(filters)
        if value_column is None or agg == "count":
            grouped = data.groupby(gcol, dropna=False).size().rename("count")
            vcol = "count"
        else:
            vcol = self._require_numeric(value_column) if agg not in {"nunique"} else self.resolve_column(value_column)
            grouped = data.groupby(gcol, dropna=False)[vcol].agg(agg)
        grouped = grouped.sort_values(ascending=ascending)
        total = grouped.sum() if agg in {"sum", "count"} else None
        top_n = max(1, min(int(top_n), 100))
        out = grouped.head(top_n).reset_index()
        out.columns = [gcol, f"{agg}_{vcol}" if vcol != "count" else "count"]
        value_name = out.columns[1]
        if total:
            out["share_pct"] = (100 * out[value_name] / total).round(2)
        return {
            "group_column": gcol, "value_column": vcol, "aggregation": agg,
            "groups_total": int(grouped.shape[0]), "rows_used": int(len(data)),
            "results": records(out, top_n),
        }

    def filter_rows(self, filters: list[dict], columns: list[str] | None = None, limit: int = 20) -> dict[str, Any]:
        data = self.apply_filters(filters)
        cols = [self.resolve_column(c) for c in columns] if columns else list(data.columns)
        limit = max(1, min(int(limit), 100))
        summary = {}
        for c in self.numeric_columns[:6]:
            summary[c] = {"sum": _to_py(data[c].sum()), "mean": _to_py(data[c].mean())}
        return {
            "matching_rows": int(len(data)), "total_rows": int(len(self.df)),
            "numeric_summary": summary, "preview": records(data[cols], limit),
        }

    def correlation(self, columns: list[str] | None = None, target: str | None = None) -> dict[str, Any]:
        cols = [self._require_numeric(c) for c in columns] if columns else self.numeric_columns
        if target:
            target = self._require_numeric(target)
            if target not in cols:
                cols = cols + [target]
        if len(cols) < 2:
            raise AnalysisError("Need at least two numeric columns for correlation.")
        corr = self.df[cols].corr(numeric_only=True)
        pairs = []
        for i, a in enumerate(cols):
            for b in cols[i + 1:]:
                if target and target not in (a, b):
                    continue
                r = corr.loc[a, b]
                if pd.notna(r):
                    pairs.append({"column_a": a, "column_b": b, "pearson_r": round(float(r), 3),
                                  "strength": _corr_strength(r)})
        pairs.sort(key=lambda p: abs(p["pearson_r"]), reverse=True)
        return {"columns": cols, "pairs": pairs[:25],
                "matrix": {a: {b: _to_py(corr.loc[a, b]) for b in cols} for a in cols}}

    def outliers(self, column: str, method: str = "iqr", threshold: float | None = None, limit: int = 15) -> dict[str, Any]:
        col = self._require_numeric(column)
        s = self.df[col].dropna()
        method = method.lower()
        if method == "zscore":
            thr = threshold or 3.0
            z = (s - s.mean()) / (s.std(ddof=0) or 1)
            mask = z.abs() > thr
            bounds = {"z_threshold": thr}
        else:
            k = threshold or 1.5
            q1, q3 = s.quantile([0.25, 0.75])
            iqr = q3 - q1
            lo, hi = q1 - k * iqr, q3 + k * iqr
            mask = (s < lo) | (s > hi)
            bounds = {"lower_bound": _to_py(lo), "upper_bound": _to_py(hi), "iqr_multiplier": k}
            method = "iqr"
        idx = s[mask].index
        rows = self.df.loc[idx].assign(_abs=s[mask].abs()).sort_values("_abs", ascending=False).drop(columns="_abs")
        return {"column": col, "method": method, **bounds, "outlier_count": int(mask.sum()),
                "outlier_pct": round(100 * mask.mean(), 2), "column_mean": _to_py(s.mean()),
                "column_median": _to_py(s.median()), "top_outliers": records(rows, limit)}

    def time_series(self, date_column: str, value_column: str | None = None, freq: str = "M",
                    agg: str = "sum", filters: list[dict] | None = None) -> dict[str, Any]:
        dcol = self.resolve_column(date_column)
        if not pd.api.types.is_datetime64_any_dtype(self.df[dcol]):
            raise AnalysisError(f"Column '{dcol}' is not a date column. Date columns: {', '.join(self.datetime_columns) or 'none'}")
        rule = FREQ_ALIASES.get(freq, FREQ_ALIASES.get(str(freq).lower()))
        if rule is None:
            raise AnalysisError("freq must be one of D, W, M, Q, Y.")
        agg = "mean" if agg in {"average", "avg"} else agg
        if agg not in ALLOWED_AGGS:
            raise AnalysisError(f"Aggregation '{agg}' not supported.")
        data = self.apply_filters(filters).dropna(subset=[dcol])
        if value_column:
            vcol = self._require_numeric(value_column)
            series = data.set_index(dcol)[vcol].resample(rule).agg(agg)
        else:
            vcol = "count"
            series = data.set_index(dcol).resample(rule).size()
        series = series.fillna(0)
        if series.empty:
            raise AnalysisError("No data in the selected period.")
        pct = series.pct_change().replace([np.inf, -np.inf], np.nan)
        x = np.arange(len(series))
        slope = float(np.polyfit(x, series.to_numpy(dtype=float), 1)[0]) if len(series) >= 2 else 0.0
        table = pd.DataFrame({"period": series.index.strftime("%Y-%m-%d"), vcol: series.values,
                              "pct_change": (100 * pct).round(2).values})
        last_n = min(3, len(series) // 2) or 1
        recent, prior = series.iloc[-last_n:].mean(), series.iloc[-2 * last_n:-last_n].mean() if len(series) >= 2 * last_n else np.nan
        return {
            "date_column": dcol, "value_column": vcol, "frequency": rule, "aggregation": agg,
            "periods": int(len(series)), "start": str(series.index.min().date()), "end": str(series.index.max().date()),
            "total": _to_py(series.sum()), "trend_slope_per_period": round(slope, 4),
            "trend_direction": "increasing" if slope > 0 else "decreasing" if slope < 0 else "flat",
            "best_period": {"period": str(series.idxmax().date()), "value": _to_py(series.max())},
            "worst_period": {"period": str(series.idxmin().date()), "value": _to_py(series.min())},
            f"avg_last_{last_n}_periods": _to_py(recent),
            f"avg_previous_{last_n}_periods": _to_py(prior),
            "recent_change_pct": _to_py(100 * (recent - prior) / prior) if prior and not np.isnan(prior) else None,
            "note": "The first and last periods may be partial if the data does not cover them fully.",
            "series": records(table, 120),
        }

    def change_drivers(self, date_column: str, value_column: str, dimension: str, freq: str = "M",
                       periods: int = 3) -> dict[str, Any]:
        """Compare the last `periods` with the `periods` before them, broken down by a
        dimension (e.g. region), to explain *why* a metric went up or down."""
        dcol = self.resolve_column(date_column)
        vcol = self._require_numeric(value_column)
        dim = self.resolve_column(dimension)
        rule = FREQ_ALIASES.get(freq, FREQ_ALIASES.get(str(freq).lower(), "MS"))
        data = self.df.dropna(subset=[dcol]).copy()
        data["_period"] = data[dcol].dt.to_period(rule.rstrip("S") or "M").dt.start_time
        all_periods = sorted(data["_period"].unique())
        periods = max(1, int(periods))
        if len(all_periods) < 2 * periods:
            raise AnalysisError(f"Need at least {2 * periods} periods of data; found {len(all_periods)}.")
        recent_p, prior_p = all_periods[-periods:], all_periods[-2 * periods:-periods]
        recent = data[data["_period"].isin(recent_p)].groupby(dim)[vcol].sum()
        prior = data[data["_period"].isin(prior_p)].groupby(dim)[vcol].sum()
        comp = pd.DataFrame({"previous": prior, "recent": recent}).fillna(0)
        comp["change"] = comp["recent"] - comp["previous"]
        comp["change_pct"] = (100 * comp["change"] / comp["previous"].replace(0, np.nan)).round(2)
        total_change = comp["change"].sum()
        comp["share_of_total_change_pct"] = (100 * comp["change"] / total_change).round(2) if total_change else 0.0
        comp = comp.sort_values("change").reset_index().rename(columns={"index": dim})
        return {
            "dimension": dim, "value_column": vcol,
            "recent_periods": [str(pd.Timestamp(p).date()) for p in recent_p],
            "previous_periods": [str(pd.Timestamp(p).date()) for p in prior_p],
            "previous_total": _to_py(comp["previous"].sum()), "recent_total": _to_py(comp["recent"].sum()),
            "total_change": _to_py(total_change),
            "total_change_pct": _to_py(100 * total_change / comp["previous"].sum()) if comp["previous"].sum() else None,
            "breakdown": records(comp, 30),
        }


def _corr_strength(r: float) -> str:
    a = abs(r)
    if a >= 0.7:
        return "strong"
    if a >= 0.4:
        return "moderate"
    if a >= 0.2:
        return "weak"
    return "negligible"
