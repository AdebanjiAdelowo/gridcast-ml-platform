"""Leakage-safe features for direct multi-horizon forecasting.

Adapted (simplified) from the GridCast research project,
``electricity-demand-forecasting/src/gridcast/features/build.py`` and
``features/calendar.py`` (same author, MIT licence). Changes for serving:

* only demand lags and calendar features are kept (no weather regimes), so the
  API needs nothing but recent demand history;
* lags reach back at most 168 hours, so a request needs ``MIN_HISTORY`` hours;
* calendar features are computed directly at the target time ``t + h``
  instead of by shifting a future-indexed frame, so the last origin of a
  request (where no future rows exist) still gets its calendar features.

Row ``t`` of the matrix for horizon ``h`` describes a forecast issued at origin
``t`` (once demand for the hour ending at ``t`` is known) for the hour ending at
``t + h``. Demand features and the target are divided by the trailing 168-hour
mean at the origin so tree models stay inside their training range as load grows.
"""

from __future__ import annotations

from functools import lru_cache

import holidays
import numpy as np
import pandas as pd

LOCAL_TZ = "US/Central"  # ERCOT operates on Central time
HORIZONS = list(range(1, 25))
ORIGIN_LAGS = [0, 1, 2, 3, 6, 12, 23, 24, 25, 47, 48, 71, 72, 167, 168]
NORM_WINDOW = 168
MIN_HISTORY = 169  # rows needed so every lag and the normaliser are defined at the last origin
CATEGORICAL = ["c_hour", "c_dow"]


@lru_cache(maxsize=8)
def holiday_dates(year_min: int, year_max: int) -> frozenset:
    cal = holidays.country_holidays("US", years=range(year_min - 1, year_max + 2), observed=True)
    return frozenset(cal.keys())


def calendar_frame(target_times: pd.DatetimeIndex) -> pd.DataFrame:
    """Deterministic calendar features for hour-ending UTC timestamps."""
    loc = (target_times - pd.Timedelta(hours=1)).tz_convert(LOCAL_TZ)
    hol = holiday_dates(int(loc.year.min()), int(loc.year.max()))
    dates = pd.Series(loc.date)
    is_hol = dates.isin(hol).to_numpy()
    adjacent = (
        (dates - pd.Timedelta(days=1)).isin(hol) | (dates + pd.Timedelta(days=1)).isin(hol)
    ).to_numpy()
    hour = loc.hour.to_numpy()
    dow = loc.dayofweek.to_numpy()
    doy = loc.dayofyear.to_numpy()
    return pd.DataFrame(
        {
            "c_hour": hour,
            "c_dow": dow,
            "c_month": loc.month.to_numpy(),
            "c_is_weekend": (dow >= 5).astype(int),
            "c_is_holiday": is_hol.astype(int),
            "c_is_holiday_adjacent": adjacent.astype(int),
            "c_is_offday": ((dow >= 5) | is_hol).astype(int),
            "c_hour_sin": np.sin(2 * np.pi * hour / 24),
            "c_hour_cos": np.cos(2 * np.pi * hour / 24),
            "c_doy_sin": np.sin(2 * np.pi * doy / 365.25),
            "c_doy_cos": np.cos(2 * np.pi * doy / 365.25),
        }
    )


def level(demand: pd.Series) -> pd.Series:
    return demand.rolling(NORM_WINDOW, min_periods=NORM_WINDOW).mean()


def make_features(df: pd.DataFrame, h: int) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Return ``(X, y_norm, level)`` indexed by forecast origin for horizon ``h``.

    ``y_norm`` is NaN where the target lies beyond the frame (always true for
    the last ``h`` rows, which is exactly what serving predicts).
    """
    if h not in HORIZONS:
        raise ValueError(f"Horizon must be in 1..24, got {h}")
    y = df["demand"].astype(float)
    m = level(y)
    f = pd.DataFrame(index=df.index)
    for lag in ORIGIN_LAGS:
        f[f"l_lag{lag}"] = y.shift(lag) / m
    # most recent observed value at the same hour of day / week as the target (h <= 24)
    f["l_same_hour_day"] = y.shift(24 - h) / m
    f["l_same_hour_week"] = y.shift(168 - h) / m
    for win in (24, 168):
        r = y.rolling(win, min_periods=win)
        f[f"l_mean{win}"] = r.mean() / m
        f[f"l_std{win}"] = r.std() / m
        f[f"l_min{win}"] = r.min() / m
        f[f"l_max{win}"] = r.max() / m
    f["l_diff24"] = (y - y.shift(24)) / m
    f["l_diff168"] = (y - y.shift(168)) / m
    cal = calendar_frame(df.index + pd.Timedelta(hours=h))
    cal.index = df.index
    X = pd.concat([f, cal], axis=1)
    target = y.shift(-h) / m
    return X, target, m


def check_history(df: pd.DataFrame) -> None:
    """Validate a demand history frame before features are built from it."""
    if "demand" not in df.columns:
        raise ValueError("History needs a 'demand' column")
    idx = df.index
    if not isinstance(idx, pd.DatetimeIndex) or idx.tz is None:
        raise ValueError("History must be indexed by timezone-aware timestamps")
    if len(df) < MIN_HISTORY:
        raise ValueError(f"Need at least {MIN_HISTORY} hourly values, got {len(df)}")
    if not idx.is_monotonic_increasing or idx.has_duplicates:
        raise ValueError("Timestamps must be strictly increasing")
    if (idx[1:] - idx[:-1] != pd.Timedelta(hours=1)).any():
        raise ValueError("History must be contiguous hourly data")
    tail = df["demand"].iloc[-MIN_HISTORY:]
    if tail.isna().any() or not np.isfinite(tail.to_numpy(float)).all():
        raise ValueError("Recent demand history contains missing or non-finite values")
