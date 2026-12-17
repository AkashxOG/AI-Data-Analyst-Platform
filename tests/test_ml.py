import pandas as pd
import pytest

from bi_copilot import ml


def test_segmentation(sales_df):
    res = ml.customer_segmentation(sales_df, "customer_id", "revenue", "order_date")
    assert 3 <= res.k <= 6
    assert res.summary["customers"].sum() == sales_df["customer_id"].nunique()
    assert res.summary["segment"].is_unique
    assert res.summary["share_of_revenue_pct"].sum() == pytest.approx(100, abs=0.1)


def test_anomalies_find_planted_bulk_orders(sales_df):
    scored = ml.detect_anomalies(sales_df, ["quantity", "revenue", "profit"], 0.01)
    flagged = scored[scored["is_anomaly"]]
    bulk = sales_df[sales_df["quantity"] >= 40]
    assert set(bulk.index) <= set(flagged.index)  # every planted bulk order is caught


def test_forecast(sales_df):
    res = ml.sales_forecast(sales_df, "order_date", "revenue", periods=4)
    assert len(res.forecast) == 4
    assert (res.forecast["lower"] <= res.forecast["forecast"]).all()
    assert res.method in ml.MODELS
    assert res.backtest_mape == min(v for v in res.candidates.values() if v is not None)


def test_ml_errors_on_tiny_data():
    tiny = pd.DataFrame({"c": ["a", "b"], "v": [1.0, 2.0], "d": pd.to_datetime(["2024-01-01", "2024-02-01"])})
    with pytest.raises(ml.MLError):
        ml.customer_segmentation(tiny, "c", "v", "d")
    with pytest.raises(ml.MLError):
        ml.sales_forecast(tiny, "d", "v")
