import pytest

from bi_copilot.analytics import AnalysisError


def test_sum_matches_pandas(analyzer, sales_df):
    assert analyzer.aggregate("revenue", "sum")["value"] == pytest.approx(sales_df["revenue"].sum(), rel=1e-9)


def test_case_insensitive_and_typo_tolerant_columns(analyzer):
    assert analyzer.resolve_column("Revenue") == "revenue"
    assert analyzer.resolve_column("revenu") == "revenue"
    with pytest.raises(AnalysisError, match="not found"):
        analyzer.resolve_column("completely_unknown")


def test_filters(analyzer, sales_df):
    res = analyzer.aggregate("revenue", "sum", [{"column": "region", "operator": "==", "value": "north"}])
    assert res["value"] == pytest.approx(sales_df.loc[sales_df.region == "North", "revenue"].sum())
    big = analyzer.filter_rows([{"column": "revenue", "operator": ">", "value": "1000"}])
    assert big["matching_rows"] == int((sales_df.revenue > 1000).sum())
    inn = analyzer.apply_filters([{"column": "region", "operator": "in", "value": ["North", "South"]}])
    assert set(inn["region"]) == {"North", "South"}
    btw = analyzer.apply_filters([{"column": "order_date", "operator": "between", "value": ["2024-03-01", "2024-03-31"]}])
    assert btw["order_date"].dt.month.eq(3).all()


def test_code_injection_is_never_executed(analyzer):
    # Malicious strings are treated as plain (non-matching) names/values, never evaluated.
    with pytest.raises(AnalysisError):
        analyzer.aggregate("__import__('os').system('echo hacked')", "sum")
    with pytest.raises(AnalysisError, match="not allowed"):
        analyzer.apply_filters([{"column": "region", "operator": "; DROP", "value": "x"}])
    res = analyzer.apply_filters([{"column": "region", "operator": "==", "value": "North' or 1==1 or '"}])
    assert len(res) == 0


def test_group_by_ranking(analyzer, sales_df):
    res = analyzer.group_by("product", "revenue", "sum", top_n=3)
    expected = sales_df.groupby("product")["revenue"].sum().sort_values(ascending=False)
    assert res["results"][0]["product"] == expected.index[0]
    assert res["results"][0]["sum_revenue"] == pytest.approx(expected.iloc[0], rel=1e-4)
    assert len(res["results"]) == 3


def test_max_returns_row(analyzer, sales_df):
    res = analyzer.aggregate("revenue", "max")
    assert res["row"]["revenue"] == pytest.approx(sales_df["revenue"].max())


def test_time_series_and_drivers(analyzer, sales_df):
    ts = analyzer.time_series("order_date", "revenue", "M")
    assert ts["total"] == pytest.approx(sales_df["revenue"].sum(), rel=1e-6)
    assert ts["periods"] == 18
    ch = analyzer.change_drivers("order_date", "revenue", "region", "M", 3)
    assert sum(r["change"] for r in ch["breakdown"]) == pytest.approx(ch["total_change"], abs=0.05)


def test_outliers_and_correlation(analyzer):
    out = analyzer.outliers("quantity")
    assert out["outlier_count"] > 0 and out["upper_bound"] is not None
    corr = analyzer.correlation(target="profit")
    assert all("profit" in (p["column_a"], p["column_b"]) for p in corr["pairs"])


def test_non_numeric_sum_rejected(analyzer):
    with pytest.raises(AnalysisError, match="not numeric"):
        analyzer.aggregate("region", "sum")
