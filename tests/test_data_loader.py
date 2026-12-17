import io

import pandas as pd
import pytest

from bi_copilot.data_loader import DataLoadError, dataset_id_from_bytes, load_dataframe


def test_csv_parses_dates(sales_df):
    assert pd.api.types.is_datetime64_any_dtype(sales_df["order_date"])
    assert len(sales_df) == 1512  # 1500 + 12 planted duplicates


def test_semicolon_csv_autodetected():
    raw = b"date;amount;city\n2024-01-01;10.5;Pune\n2024-01-02;20;Delhi\n"
    df = load_dataframe(raw, "x.csv")
    assert list(df.columns) == ["date", "amount", "city"]
    assert df["amount"].sum() == pytest.approx(30.5)


def test_excel_roundtrip():
    buf = io.BytesIO()
    pd.DataFrame({"sales": [1, 2, 3], "region": ["A", "B", "A"]}).to_excel(buf, index=False)
    df = load_dataframe(buf.getvalue(), "file.xlsx")
    assert df["sales"].sum() == 6


@pytest.mark.parametrize("raw,name,msg", [
    (b"a,b\n1,2", "file.txt", "Unsupported"),
    (b"", "file.csv", "empty"),
    (b"not,an\x00excel", "file.xlsx", "Could not read"),
])
def test_bad_files_raise_friendly_errors(raw, name, msg):
    with pytest.raises(DataLoadError, match=msg):
        load_dataframe(raw, name)


def test_row_limit():
    with pytest.raises(DataLoadError, match="limit"):
        load_dataframe(b"a\n1\n2\n3\n", "x.csv", max_rows=2)


def test_dataset_id_is_content_based():
    assert dataset_id_from_bytes(b"abc") == dataset_id_from_bytes(b"abc")
    assert dataset_id_from_bytes(b"abc") != dataset_id_from_bytes(b"abd")
