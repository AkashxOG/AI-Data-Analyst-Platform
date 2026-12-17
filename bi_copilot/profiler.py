"""Automatic dataset analysis: shape, missing values, duplicates, types,
statistics and an overall data-quality score."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .data_loader import is_text


@dataclass
class DatasetProfile:
    n_rows: int
    n_cols: int
    missing_total: int
    missing_by_column: pd.Series
    duplicate_rows: int
    dtypes: pd.DataFrame
    numeric_stats: pd.DataFrame
    categorical_summary: pd.DataFrame
    quality_score: float
    quality_breakdown: dict[str, float]
    quality_issues: list[str] = field(default_factory=list)
    memory_mb: float = 0.0


def _friendly_type(s: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(s):
        return "boolean"
    if pd.api.types.is_numeric_dtype(s):
        return "integer" if pd.api.types.is_integer_dtype(s) else "decimal"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "datetime"
    if s.nunique(dropna=True) <= max(20, int(len(s) * 0.05)):
        return "category"
    return "text"


def profile_dataframe(df: pd.DataFrame) -> DatasetProfile:
    n_rows, n_cols = df.shape
    missing_by_col = df.isna().sum()
    missing_total = int(missing_by_col.sum())
    duplicates = int(df.duplicated().sum())

    dtypes = pd.DataFrame(
        {
            "column": df.columns,
            "pandas_dtype": [str(t) for t in df.dtypes],
            "type": [_friendly_type(df[c]) for c in df.columns],
            "unique_values": [int(df[c].nunique(dropna=True)) for c in df.columns],
            "missing": [int(missing_by_col[c]) for c in df.columns],
            "missing_pct": [round(100 * missing_by_col[c] / max(n_rows, 1), 2) for c in df.columns],
        }
    )

    num = df.select_dtypes(include="number")
    if not num.empty:
        stats = num.describe().T
        stats["skew"] = num.skew(numeric_only=True)
        numeric_stats = stats.round(3)
    else:
        numeric_stats = pd.DataFrame()

    cat_cols = [c for c in df.columns if is_text(df[c]) or isinstance(df[c].dtype, pd.CategoricalDtype)]
    cat_rows = []
    for c in cat_cols:
        vc = df[c].value_counts(dropna=True)
        cat_rows.append(
            {
                "column": c,
                "unique": int(df[c].nunique(dropna=True)),
                "most_common": str(vc.index[0]) if not vc.empty else None,
                "most_common_count": int(vc.iloc[0]) if not vc.empty else 0,
            }
        )
    categorical_summary = pd.DataFrame(cat_rows)

    # --- Quality score (0-100) ---------------------------------------
    # Completeness: share of non-missing cells.
    total_cells = max(n_rows * n_cols, 1)
    completeness = 100 * (1 - missing_total / total_cells)
    # Uniqueness: share of non-duplicate rows.
    uniqueness = 100 * (1 - duplicates / max(n_rows, 1))
    # Consistency: penalise text columns that are mostly numbers (mixed types)
    # and constant columns that carry no information.
    issues: list[str] = []
    bad_cols = 0
    for c in df.columns:
        s = df[c]
        if s.nunique(dropna=True) <= 1 and n_rows > 1:
            bad_cols += 1
            issues.append(f"Column '{c}' has a single constant value.")
        elif is_text(s):
            as_num = pd.to_numeric(s.dropna().astype(str).str.replace(",", ""), errors="coerce")
            if len(as_num) and 0.5 < as_num.notna().mean() < 1:
                bad_cols += 1
                issues.append(f"Column '{c}' mixes numbers and text.")
    consistency = 100 * (1 - bad_cols / max(n_cols, 1))
    for c in df.columns:
        pct = 100 * missing_by_col[c] / max(n_rows, 1)
        if pct > 0:
            issues.append(f"Column '{c}' is missing {pct:.1f}% of values.")
    if duplicates:
        issues.append(f"{duplicates:,} duplicate rows found.")

    breakdown = {
        "completeness": round(completeness, 1),
        "uniqueness": round(uniqueness, 1),
        "consistency": round(consistency, 1),
    }
    score = round(0.5 * completeness + 0.3 * uniqueness + 0.2 * consistency, 1)

    return DatasetProfile(
        n_rows=n_rows,
        n_cols=n_cols,
        missing_total=missing_total,
        missing_by_column=missing_by_col,
        duplicate_rows=duplicates,
        dtypes=dtypes,
        numeric_stats=numeric_stats,
        categorical_summary=categorical_summary,
        quality_score=float(np.clip(score, 0, 100)),
        quality_breakdown=breakdown,
        quality_issues=issues,
        memory_mb=round(df.memory_usage(deep=True).sum() / 1e6, 2),
    )


def quality_label(score: float) -> str:
    if score >= 90:
        return "Excellent"
    if score >= 75:
        return "Good"
    if score >= 50:
        return "Fair"
    return "Poor"
