import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from generate_sample_data import generate  # noqa: E402

from bi_copilot.analytics import DataAnalyzer  # noqa: E402
from bi_copilot.data_loader import load_dataframe  # noqa: E402
from bi_copilot.profiler import profile_dataframe  # noqa: E402
from bi_copilot.schema import detect_roles  # noqa: E402


@pytest.fixture(scope="session")
def sales_df() -> pd.DataFrame:
    """Sample e-commerce data, round-tripped through CSV like a real upload."""
    raw = generate(n_orders=1500, seed=7).to_csv(index=False).encode()
    return load_dataframe(raw, "sales.csv")


@pytest.fixture(scope="session")
def roles(sales_df):
    return detect_roles(sales_df)


@pytest.fixture(scope="session")
def analyzer(sales_df):
    return DataAnalyzer(sales_df)


@pytest.fixture(scope="session")
def profile(sales_df):
    return profile_dataframe(sales_df)
