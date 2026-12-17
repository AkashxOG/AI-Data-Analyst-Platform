"""Machine learning: customer segmentation (KMeans on RFM), anomaly detection
(Isolation Forest) and a simple, honest sales forecast (linear trend)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LinearRegression
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42


class MLError(ValueError):
    pass


# --------------------------------------------------------------------------- #
# Customer segmentation
# --------------------------------------------------------------------------- #
@dataclass
class SegmentationResult:
    customers: pd.DataFrame        # one row per customer with RFM + segment
    summary: pd.DataFrame          # one row per segment
    k: int
    silhouette: float


SEGMENT_NAMES = {
    2: ["Loyal", "Hibernating"],
    3: ["Champions", "Regulars", "Hibernating"],
    4: ["Champions", "Loyal", "Needs Attention", "Hibernating"],
    5: ["Champions", "Loyal", "Regulars", "Needs Attention", "Hibernating"],
    6: ["Champions", "Loyal", "Regulars", "Promising", "Needs Attention", "Hibernating"],
}


def _name_segments(z: pd.DataFrame) -> dict[int, str]:
    """Give each cluster a distinct business name.

    Clusters are ranked by an overall RFM score (more spend and orders = better,
    more days since last order = worse) and named from best to worst. A cluster
    that spends a lot but has gone quiet is called 'At Risk' instead, because
    that's the group a marketing team most needs to win back."""
    score = z["monetary"] + z["frequency"] - z["recency_days"]
    order = list(score.sort_values(ascending=False).index)
    names = SEGMENT_NAMES.get(len(order), [f"Segment {i + 1}" for i in range(len(order))])
    out = {cl: names[i] for i, cl in enumerate(order)}
    at_risk = [cl for cl in order if z.loc[cl, "recency_days"] > 0.5 and z.loc[cl, "monetary"] > 0.3]
    if at_risk:
        out[at_risk[0]] = "At Risk (high value)"
    return out


def customer_segmentation(df: pd.DataFrame, customer_col: str, value_col: str, date_col: str | None = None,
                          k: int | None = None) -> SegmentationResult:
    """RFM segmentation: Recency (days since last purchase), Frequency (number of
    orders) and Monetary (total spend), scaled, then grouped with KMeans.

    If k is not given we try k = 2..6 and keep the one with the best silhouette
    score (a measure of how well-separated the clusters are)."""
    data = df.dropna(subset=[customer_col, value_col])
    if data[customer_col].nunique() < 10:
        raise MLError("Segmentation needs at least 10 distinct customers.")
    g = data.groupby(customer_col)
    rfm = pd.DataFrame({"frequency": g.size(), "monetary": g[value_col].sum()})
    if date_col and pd.api.types.is_datetime64_any_dtype(data[date_col]):
        ref = data[date_col].max() + pd.Timedelta(days=1)
        rfm["recency_days"] = (ref - g[date_col].max()).dt.days
    else:
        rfm["recency_days"] = 0  # no dates -> recency carries no information
    features = pd.DataFrame({
        "recency": rfm["recency_days"],
        # log1p squashes the long tail so a few big spenders don't dominate.
        "frequency": np.log1p(rfm["frequency"]),
        "monetary": np.log1p(rfm["monetary"].clip(lower=0)),
    })
    X = StandardScaler().fit_transform(features.fillna(0))
    X = np.nan_to_num(X)

    # Silhouette alone tends to prefer k=2, which is rarely useful for a business,
    # so with enough customers we search 3..6 segments.
    candidates = [k] if k else (list(range(3, 7)) if len(X) >= 60 else list(range(2, 5)))
    best = None
    rng = np.random.default_rng(RANDOM_STATE)
    sample_idx = rng.choice(len(X), size=min(len(X), 3000), replace=False)
    for kk in candidates:
        if kk >= len(X):
            continue
        model = KMeans(n_clusters=kk, n_init=10, random_state=RANDOM_STATE).fit(X)
        labels = model.labels_
        if len(set(labels[sample_idx])) < 2:
            continue
        score = float(silhouette_score(X[sample_idx], labels[sample_idx]))
        if best is None or score > best[2]:
            best = (kk, labels, score)
    if best is None:
        raise MLError("Could not form distinct customer segments from this data.")
    kk, labels, score = best

    rfm["cluster"] = labels
    means = rfm.groupby("cluster")[["recency_days", "frequency", "monetary"]].mean()
    overall_mean = rfm[["recency_days", "frequency", "monetary"]].mean()
    overall_std = rfm[["recency_days", "frequency", "monetary"]].std().replace(0, 1)
    z = (means - overall_mean) / overall_std
    names = _name_segments(z)
    rfm["segment"] = rfm["cluster"].map(names)

    summary = rfm.groupby("segment").agg(
        customers=("frequency", "size"), avg_orders=("frequency", "mean"),
        avg_spend=("monetary", "mean"), total_spend=("monetary", "sum"),
        avg_recency_days=("recency_days", "mean"),
    ).sort_values("total_spend", ascending=False)
    summary["share_of_revenue_pct"] = 100 * summary["total_spend"] / summary["total_spend"].sum()
    summary = summary.round(2).reset_index()
    return SegmentationResult(customers=rfm.reset_index(), summary=summary, k=kk, silhouette=round(score, 3))


# --------------------------------------------------------------------------- #
# Anomaly detection
# --------------------------------------------------------------------------- #
def detect_anomalies(df: pd.DataFrame, columns: list[str] | None = None, contamination: float = 0.01) -> pd.DataFrame:
    """Flag unusual rows with an Isolation Forest.

    Isolation Forest builds random trees; rows that get isolated after very few
    splits are 'easy to separate' from the rest -> likely anomalies. We also
    report which column deviates most for each flagged row, so the result is
    explainable rather than a black box."""
    cols = columns or list(df.select_dtypes(include="number").columns)
    cols = [c for c in cols if df[c].nunique(dropna=True) > 1]
    if not cols:
        raise MLError("Anomaly detection needs at least one numeric column with varying values.")
    if len(df) < 20:
        raise MLError("Anomaly detection needs at least 20 rows.")
    contamination = float(min(max(contamination, 0.001), 0.2))
    X = df[cols].astype(float)
    X = X.fillna(X.median())
    model = IsolationForest(n_estimators=200, contamination=contamination, random_state=RANDOM_STATE)
    model.fit(X)
    scores = -model.score_samples(X)  # higher = more anomalous
    flags = model.predict(X) == -1

    z = (X - X.mean()) / X.std(ddof=0).replace(0, 1)
    top_feature = z.abs().idxmax(axis=1)
    top_z = z.abs().max(axis=1)
    out = df.copy()
    out["anomaly_score"] = np.round(scores, 4)
    out["is_anomaly"] = flags
    out["main_driver"] = [f"{f} ({'high' if z.loc[i, f] > 0 else 'low'}, z={zz:.1f})"
                          for i, f, zz in zip(X.index, top_feature, top_z)]
    return out


# --------------------------------------------------------------------------- #
# Forecast
# --------------------------------------------------------------------------- #
@dataclass
class ForecastResult:
    history: pd.DataFrame   # period, actual, fitted
    forecast: pd.DataFrame  # period, forecast, lower, upper
    backtest_mape: float | None
    slope_per_period: float
    method: str
    candidates: dict[str, float | None]


def _linear_model(y: np.ndarray, horizon: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Straight-line trend. Returns (fitted, forecast, slope)."""
    x = np.arange(len(y)).reshape(-1, 1)
    model = LinearRegression().fit(x, y)
    future = np.arange(len(y), len(y) + horizon).reshape(-1, 1)
    return model.predict(x), model.predict(future), float(model.coef_[0])


def _holt_model(y: np.ndarray, horizon: int, phi: float = 0.9) -> tuple[np.ndarray, np.ndarray, float]:
    """Holt's damped-trend exponential smoothing.

    It keeps a running 'level' and 'trend' that adapt to recent data
    (alpha/beta control how fast). Damping (phi < 1) flattens the trend into
    the future so forecasts don't run away. alpha/beta are picked by grid
    search on one-step-ahead errors."""
    best = None
    for alpha in np.linspace(0.1, 0.9, 9):
        for beta in np.linspace(0.05, 0.5, 6):
            level, trend = y[0], y[1] - y[0]
            fitted = [y[0]]
            for t in range(1, len(y)):
                pred = level + phi * trend
                fitted.append(pred)
                new_level = alpha * y[t] + (1 - alpha) * pred
                trend = beta * (new_level - level) + (1 - beta) * phi * trend
                level = new_level
            sse = float(np.sum((y[1:] - np.array(fitted[1:])) ** 2))
            if best is None or sse < best[0]:
                best = (sse, np.array(fitted), level, trend)
    _, fitted, level, trend = best
    steps = np.array([sum(phi ** i for i in range(1, h + 1)) for h in range(1, horizon + 1)])
    return fitted, level + steps * trend, float(trend)


MODELS = {"Holt damped-trend exponential smoothing": _holt_model,
          "Linear trend (scikit-learn LinearRegression)": _linear_model}


def _mape(actual: np.ndarray, pred: np.ndarray) -> float | None:
    with np.errstate(divide="ignore", invalid="ignore"):
        v = np.nanmean(np.abs((actual - pred) / np.where(actual == 0, np.nan, actual))) * 100
    return None if np.isnan(v) else round(float(v), 2)


def sales_forecast(df: pd.DataFrame, date_col: str, value_col: str, periods: int = 3, freq: str = "MS") -> ForecastResult:
    """Forecast monthly totals with a ~80% interval.

    Two transparent models compete in a backtest: hide the last few months,
    forecast them, measure the error (MAPE = mean absolute % error). The model
    with the lower error is refitted on all data and used."""
    s = df.dropna(subset=[date_col]).set_index(date_col)[value_col].resample(freq).sum()
    # Drop an incomplete final period (e.g. a month with only a few days of data).
    last_date = df[date_col].max()
    if freq == "MS" and len(s) and last_date < (s.index[-1] + pd.offsets.MonthEnd(0)) - pd.Timedelta(days=3):
        s = s.iloc[:-1]
    if len(s) < 6:
        raise MLError("Forecasting needs at least 6 complete periods of history.")
    periods = int(min(max(periods, 1), 12))
    y = s.to_numpy(dtype=float)
    holdout = min(3, len(y) // 4) or 1

    scores: dict[str, float | None] = {}
    for name, fn in MODELS.items():
        _, pred, _ = fn(y[:-holdout], holdout)
        scores[name] = _mape(y[-holdout:], pred)
    best_name = min(scores, key=lambda k: scores[k] if scores[k] is not None else np.inf)

    fitted, pred, slope = MODELS[best_name](y, periods)
    resid_std = float(np.std(y - fitted, ddof=1))
    future_idx = pd.date_range(s.index[-1], periods=periods + 1, freq=freq)[1:]
    z80 = 1.2816
    fc = pd.DataFrame({"period": future_idx, "forecast": pred.round(2),
                       "lower": (pred - z80 * resid_std).clip(min=0).round(2),
                       "upper": (pred + z80 * resid_std).round(2)})
    hist = pd.DataFrame({"period": s.index, "actual": y.round(2), "fitted": np.round(fitted, 2)})
    return ForecastResult(history=hist, forecast=fc, backtest_mape=scores[best_name],
                          slope_per_period=round(slope, 2), method=best_name, candidates=scores)
