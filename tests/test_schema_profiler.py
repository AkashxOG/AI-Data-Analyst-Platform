import pandas as pd

from bi_copilot.profiler import profile_dataframe, quality_label
from bi_copilot.schema import detect_roles


def test_roles_detected(roles):
    assert roles.revenue == "revenue"
    assert roles.date == "order_date"
    assert roles.product == "product"
    assert roles.region == "region"
    assert roles.customer == "customer_id"
    assert roles.profit == "profit"


def test_roles_on_differently_named_columns():
    df = pd.DataFrame({"Sales Amount": [1.0, 2.0], "Txn Date": pd.to_datetime(["2024-01-01", "2024-01-02"]),
                       "Item": ["a", "b"], "State": ["X", "Y"]})
    r = detect_roles(df)
    assert (r.revenue, r.date, r.product, r.region) == ("Sales Amount", "Txn Date", "Item", "State")


def test_profile_counts(profile, sales_df):
    assert profile.n_rows == len(sales_df)
    assert profile.duplicate_rows == int(sales_df.duplicated().sum()) == 12
    assert profile.missing_total == int(sales_df.isna().sum().sum())
    assert 0 <= profile.quality_score <= 100


def test_quality_drops_with_bad_data():
    good = pd.DataFrame({"a": range(100), "b": range(100)})
    bad = pd.DataFrame({"a": [None] * 50 + list(range(50)), "b": [1] * 100})
    assert profile_dataframe(bad).quality_score < profile_dataframe(good).quality_score
    assert quality_label(95) == "Excellent" and quality_label(40) == "Poor"
