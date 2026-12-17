"""Generate a realistic synthetic e-commerce dataset for demo mode.

Run:  python scripts/generate_sample_data.py
The data is fake but has realistic patterns: seasonality, regional
differences, a mid-year sales dip, and a few planted anomalies so the
anomaly detector has something real to find.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
N_ORDERS = 5000

PRODUCTS = {
    # product: (category, base_price, unit_cost_ratio)
    "Wireless Earbuds": ("Electronics", 59.0, 0.70),
    "Smartwatch": ("Electronics", 199.0, 0.76),
    "Bluetooth Speaker": ("Electronics", 89.0, 0.68),
    "Laptop Stand": ("Accessories", 39.0, 0.55),
    "USB-C Hub": ("Accessories", 49.0, 0.58),
    "Mechanical Keyboard": ("Accessories", 119.0, 0.66),
    "Running Shoes": ("Fashion", 129.0, 0.56),
    "Denim Jacket": ("Fashion", 89.0, 0.52),
    "Backpack": ("Fashion", 69.0, 0.50),
    "Coffee Maker": ("Home", 149.0, 0.66),
    "Air Purifier": ("Home", 229.0, 0.70),
    "Desk Lamp": ("Home", 45.0, 0.52),
}
REGIONS = {
    "North": ["Delhi", "Chandigarh", "Lucknow"],
    "South": ["Bengaluru", "Chennai", "Hyderabad"],
    "East": ["Kolkata", "Bhubaneswar", "Patna"],
    "West": ["Mumbai", "Pune", "Ahmedabad"],
    "Central": ["Bhopal", "Indore", "Nagpur"],
}
REGION_WEIGHT = [0.24, 0.27, 0.13, 0.26, 0.10]
CHANNELS = ["Website", "Mobile App", "Marketplace"]
PAYMENTS = ["UPI", "Credit Card", "Debit Card", "Cash on Delivery", "Wallet"]
SEGMENTS = ["Consumer", "Corporate", "Small Business"]


def generate(n_orders: int = N_ORDERS, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_customers = 900
    customer_ids = [f"C{1000 + i}" for i in range(n_customers)]
    customer_segment = dict(zip(customer_ids, rng.choice(SEGMENTS, n_customers, p=[0.6, 0.25, 0.15])))
    # Some customers buy much more often than others (Pareto-ish).
    cust_weights = rng.pareto(3.0, n_customers) + 1
    cust_weights /= cust_weights.sum()

    dates = pd.date_range("2024-01-01", "2025-06-30", freq="D")
    # Seasonality: Diwali / year-end peak, a dip in Jun-Aug 2025-ish.
    month = dates.month.to_numpy()
    season = 1 + 0.35 * np.isin(month, [10, 11]) + 0.2 * (month == 12) - 0.15 * np.isin(month, [6, 7])
    trend = np.linspace(1.0, 1.25, len(dates))
    # Sales slowdown from March 2025 (gives "why are sales decreasing?" a real answer)
    slowdown = np.where(dates >= "2025-03-01", 0.72, 1.0)
    day_w = season * trend * slowdown
    day_w /= day_w.sum()

    product_names = list(PRODUCTS)
    prod_pop = np.array([1.6, 0.8, 1.0, 1.2, 1.1, 0.6, 0.9, 0.7, 1.0, 0.5, 0.4, 1.3])
    prod_pop /= prod_pop.sum()

    rows = []
    order_dates = rng.choice(dates, n_orders, p=day_w)
    for i in range(n_orders):
        product = rng.choice(product_names, p=prod_pop)
        category, base_price, cost_ratio = PRODUCTS[product]
        region = rng.choice(list(REGIONS), p=REGION_WEIGHT)
        city = rng.choice(REGIONS[region])
        customer = rng.choice(customer_ids, p=cust_weights)
        qty = int(rng.choice([1, 1, 1, 2, 2, 3, 4], p=[0.3, 0.2, 0.15, 0.15, 0.1, 0.06, 0.04]))
        price = round(base_price * rng.uniform(0.92, 1.08), 2)
        order_date = pd.Timestamp(order_dates[i])
        # Electronics discounts got deeper in 2025 -> lower margins
        disc_hi = 0.30 if (category == "Electronics" and order_date >= pd.Timestamp("2025-03-01")) else 0.15
        discount = round(float(rng.choice([0, 0, 0.05, 0.1, rng.uniform(0.1, disc_hi)])), 2)
        revenue = round(qty * price * (1 - discount), 2)
        cost = round(qty * base_price * cost_ratio, 2)
        rows.append(
            {
                "order_id": f"ORD-{100000 + i}",
                "order_date": order_date.date(),
                "customer_id": customer,
                "customer_segment": customer_segment[customer],
                "region": region,
                "city": city,
                "category": category,
                "product": product,
                "channel": rng.choice(CHANNELS, p=[0.45, 0.35, 0.20]),
                "payment_method": rng.choice(PAYMENTS, p=[0.38, 0.22, 0.15, 0.15, 0.10]),
                "quantity": qty,
                "unit_price": price,
                "discount": discount,
                "revenue": revenue,
                "cost": cost,
                "profit": round(revenue - cost, 2),
                "rating": int(rng.choice([1, 2, 3, 4, 5], p=[0.04, 0.06, 0.15, 0.40, 0.35])),
            }
        )

    df = pd.DataFrame(rows).sort_values("order_date").reset_index(drop=True)

    # Planted anomalies: a handful of huge bulk orders.
    idx = rng.choice(len(df), 8, replace=False)
    df.loc[idx, "quantity"] = rng.integers(40, 80, len(idx))
    df.loc[idx, "revenue"] = (df.loc[idx, "quantity"] * df.loc[idx, "unit_price"] * (1 - df.loc[idx, "discount"])).round(2)
    df.loc[idx, "cost"] = (df.loc[idx, "quantity"] * df.loc[idx, "unit_price"] * 0.65).round(2)
    df.loc[idx, "profit"] = (df.loc[idx, "revenue"] - df.loc[idx, "cost"]).round(2)

    # Realistic dirtiness: a few missing ratings / payment methods and duplicates.
    df.loc[rng.choice(len(df), 60, replace=False), "rating"] = np.nan
    df.loc[rng.choice(len(df), 25, replace=False), "payment_method"] = np.nan
    df = pd.concat([df, df.sample(12, random_state=seed)], ignore_index=True)
    return df


if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1] / "data" / "sample_ecommerce.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    data = generate()
    data.to_csv(out, index=False)
    print(f"Wrote {len(data):,} rows to {out}")
