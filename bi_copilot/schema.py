"""Detect what each column *means* (revenue? date? product? region?).

Users upload all kinds of files, so we can't assume a column is called
exactly "revenue". We look for common names and pick the best match. The
dashboard and the demo assistant use these roles; the AI agent sees them
in its prompt too.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import pandas as pd

# Ordered by preference: earlier keywords win.
ROLE_KEYWORDS: dict[str, list[str]] = {
    "revenue": ["revenue", "sales", "amount", "total_price", "totalprice", "gross", "turnover", "income", "price_total"],
    "profit": ["profit", "margin", "net_income", "earnings"],
    "quantity": ["quantity", "qty", "units", "unit_sold", "units_sold", "volume"],
    "date": ["order_date", "date", "timestamp", "datetime", "time", "day", "month", "period"],
    "product": ["product_name", "product", "item", "sku", "model", "title"],
    "category": ["category", "sub_category", "subcategory", "department", "segment_product", "type"],
    "region": ["region", "state", "country", "zone", "territory", "area", "city", "location", "market"],
    "customer": ["customer_id", "customer", "client", "user_id", "buyer", "account"],
}

NUMERIC_ROLES = {"revenue", "profit", "quantity"}


@dataclass
class ColumnRoles:
    revenue: str | None = None
    profit: str | None = None
    quantity: str | None = None
    date: str | None = None
    product: str | None = None
    category: str | None = None
    region: str | None = None
    customer: str | None = None

    def as_dict(self) -> dict[str, str | None]:
        return asdict(self)


def _normalise(name: str) -> str:
    return str(name).strip().lower().replace(" ", "_").replace("-", "_")


def detect_roles(df: pd.DataFrame) -> ColumnRoles:
    roles = ColumnRoles()
    used: set[str] = set()
    norm = {c: _normalise(c) for c in df.columns}

    for role, keywords in ROLE_KEYWORDS.items():
        best = None
        for kw in keywords:
            # exact match first, then "contains"
            exact = [c for c, n in norm.items() if n == kw and c not in used]
            contains = [c for c, n in norm.items() if kw in n and c not in used]
            for cand in exact + contains:
                s = df[cand]
                if role in NUMERIC_ROLES and not pd.api.types.is_numeric_dtype(s):
                    continue
                if role == "date" and not pd.api.types.is_datetime64_any_dtype(s):
                    continue
                if role not in NUMERIC_ROLES | {"date"} and pd.api.types.is_numeric_dtype(s) and role != "customer":
                    continue
                best = cand
                break
            if best:
                break
        if role == "date" and best is None:
            # Fall back to any datetime column.
            dt_cols = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c]) and c not in used]
            best = dt_cols[0] if dt_cols else None
        if best:
            setattr(roles, role, best)
            used.add(best)
    return roles
