"""Load CSV / Excel files safely into a pandas DataFrame."""
from __future__ import annotations

import hashlib
import io
from pathlib import Path

import pandas as pd


def is_text(s: pd.Series) -> bool:
    """True for text columns (pandas 3 uses a 'str' dtype, older pandas uses 'object')."""
    return pd.api.types.is_string_dtype(s) or pd.api.types.is_object_dtype(s)


class DataLoadError(Exception):
    """Raised with a user-friendly message when a file can't be loaded."""


SUPPORTED_EXTENSIONS = {".csv", ".xlsx", ".xls"}


def dataset_id_from_bytes(raw: bytes) -> str:
    """A short fingerprint of the file contents.

    We use it to keep chat memory and vector indexes separate per dataset:
    upload a different file -> different id -> fresh, isolated conversation.
    """
    return hashlib.sha256(raw).hexdigest()[:16]


def _parse_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Convert text columns that look like dates into real datetimes."""
    for col in df.columns:
        if not is_text(df[col]):
            continue
        name = str(col).lower()
        if not any(k in name for k in ("date", "time", "day", "month", "period", "timestamp")):
            continue
        parsed = pd.to_datetime(df[col], errors="coerce", format="mixed")
        # Only accept the conversion if most values really are dates.
        if parsed.notna().mean() >= 0.8:
            df[col] = parsed
    return df


def _clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = [str(c).strip() for c in df.columns]
    # Drop fully empty "Unnamed: 0" style index columns.
    unnamed = [c for c in df.columns if c.lower().startswith("unnamed") and df[c].isna().all()]
    return df.drop(columns=unnamed)


def load_dataframe(raw: bytes, filename: str, max_rows: int = 1_000_000) -> pd.DataFrame:
    """Parse uploaded bytes into a DataFrame. Raises DataLoadError on failure."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise DataLoadError(f"Unsupported file type '{ext}'. Please upload a CSV or Excel file.")
    if not raw:
        raise DataLoadError("The uploaded file is empty.")
    try:
        if ext == ".csv":
            df = None
            for encoding in ("utf-8", "utf-8-sig", "latin-1"):
                try:
                    # sep=None + python engine auto-detects , ; | or tab
                    df = pd.read_csv(io.BytesIO(raw), sep=None, engine="python", encoding=encoding)
                    break
                except UnicodeDecodeError:
                    continue
            if df is None:
                raise DataLoadError("Could not decode the CSV file (unknown text encoding).")
        else:
            df = pd.read_excel(io.BytesIO(raw))
    except DataLoadError:
        raise
    except Exception as exc:  # pandas raises many different exception types
        raise DataLoadError(f"Could not read '{filename}': {exc}") from exc

    if df.empty or df.shape[1] == 0:
        raise DataLoadError("The file has no data rows or columns.")
    if len(df) > max_rows:
        raise DataLoadError(f"The file has {len(df):,} rows; the limit is {max_rows:,}.")
    df = _clean_columns(df)
    df = _parse_dates(df)
    return df


def load_path(path: str | Path, max_rows: int = 1_000_000) -> tuple[pd.DataFrame, str]:
    """Load a file from disk. Returns (dataframe, dataset_id)."""
    path = Path(path)
    raw = path.read_bytes()
    return load_dataframe(raw, path.name, max_rows), dataset_id_from_bytes(raw)
