"""Monitoring features: a small, stable set of numeric signals computed identically
at training time (the reference profile) and at serving time (the prediction log).

Calendar columns are left out on purpose: their distribution depends on when
clients call the API, not on the grid, so they raise false drift alarms.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from gridcast_platform.features import make_features

MONITORING_COLUMNS = [
    "level_mw",  # trailing 168 h mean demand at the origin (raw MW)
    "l_mean24",  # demand features normalised by level_mw
    "l_std24",
    "l_min24",
    "l_max24",
    "l_diff24",
    "forecast_ratio",  # mean 24 h forecast / level_mw: catches output drift
]
# Raw level grows with load every year, so it is logged (dashboards) but not drift-tested.
DRIFT_COLUMNS = [c for c in MONITORING_COLUMNS if c != "level_mw"]
REFERENCE_FILE = "reference.csv"


def monitoring_frame(df: pd.DataFrame, forecasts: pd.DataFrame | None = None) -> pd.DataFrame:
    """Monitoring rows for every origin in ``df`` that has complete features.

    ``forecasts`` is the long frame from ``DirectForecaster.predict_frame``; when
    given, ``forecast_ratio`` is added for the origins it covers.
    """
    X, _, m = make_features(df, 1)
    out = pd.DataFrame({"level_mw": m}, index=df.index)
    for col in ("l_mean24", "l_std24", "l_min24", "l_max24", "l_diff24"):
        out[col] = X[col]
    if forecasts is not None:
        mean_fc = forecasts.groupby("origin")["yhat"].mean()
        out["forecast_ratio"] = mean_fc.reindex(out.index) / out["level_mw"]
    return out.dropna()


def monitoring_row(history: pd.DataFrame, forecast: pd.DataFrame) -> dict[str, float]:
    """Monitoring features for the last origin of a serving request."""
    row = monitoring_frame(history.iloc[-200:]).iloc[-1]
    values = {k: float(row[k]) for k in MONITORING_COLUMNS if k in row}
    values["forecast_ratio"] = float(np.mean(forecast["yhat"]) / row["level_mw"])
    return values


def build_reference(
    model, train: pd.DataFrame, days: int | None = None, every_hours: int = 6
) -> pd.DataFrame:
    """Reference profile over the training data (all of it by default), sampled every ``every_hours``.

    It keeps its origin timestamps so monitoring can pick a season-matched slice
    (see ``seasonal_reference``) instead of comparing December traffic with September.
    """
    window = train if days is None else train[train.index > train.index[-1] - pd.Timedelta(days=days)]
    origins = window.index[::every_hours]
    forecasts = model.predict_frame(train, origins)
    ref = monitoring_frame(train, forecasts).reindex(origins).dropna()
    return ref[MONITORING_COLUMNS]


def seasonal_reference(
    reference: pd.DataFrame, current_index: pd.DatetimeIndex, window_days: int = 21, min_rows: int = 100
) -> pd.DataFrame:
    """Reference rows within ``window_days`` (day of year, wrapping at New Year) of the current window.

    Demand shape changes with season and holidays; comparing like with like stops
    every Christmas week from looking like drift. Falls back to the full reference
    when too few rows match (e.g. a model trained on less than a year).
    """
    ref_doy = reference.index.dayofyear.to_numpy()
    cur_doy = np.unique(current_index.dayofyear.to_numpy())
    dist = np.abs(ref_doy[:, None] - cur_doy[None, :])
    dist = np.minimum(dist, 366 - dist).min(axis=1)
    matched = reference[dist <= window_days]
    return matched if len(matched) >= min_rows else reference
