"""Deterministic synthetic ERCOT-like hourly demand.

This is NOT real ERCOT data. It is a seeded generator whose shape (daily and
weekly cycles, a summer cooling peak, a smaller winter heating bump, US holiday
dips, slow load growth and autocorrelated noise) is close enough to ERCOT
system load for the platform to be exercised end to end without a download.
Swap in real data through :func:`load_csv` (columns ``timestamp``, ``demand``).

Timestamps follow the hour-ending convention used by the source GridCast
project: the row stamped 01:00 UTC holds the demand for 00:00-01:00 UTC.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from gridcast_platform.features import LOCAL_TZ, holiday_dates


def synthetic_demand(start: str = "2023-01-01", days: int = 365 * 2, seed: int = 0) -> pd.DataFrame:
    """Return a frame indexed by UTC hour-ending timestamps with a ``demand`` column in MW."""
    if days < 14:
        raise ValueError("Need at least 14 days of synthetic history")
    rng = np.random.default_rng(seed)
    index = pd.date_range(pd.Timestamp(start, tz="UTC") + pd.Timedelta(hours=1), periods=days * 24, freq="h")
    local = (index - pd.Timedelta(hours=1)).tz_convert(LOCAL_TZ)
    hour = local.hour.to_numpy()
    dow = local.dayofweek.to_numpy()
    doy = local.dayofyear.to_numpy()
    t_years = np.arange(len(index)) / (24 * 365.25)

    # Synthetic temperature (deg C): seasonal + diurnal + weather systems (AR(1) on daily scale).
    seasonal_temp = 20 - 10 * np.cos(2 * np.pi * (doy - 15) / 365.25)
    diurnal_temp = 5 * np.sin(2 * np.pi * (hour - 9) / 24)
    anomaly = np.zeros(len(index))
    shocks = rng.normal(0, 0.35, len(index))
    for i in range(1, len(index)):
        anomaly[i] = 0.995 * anomaly[i - 1] + shocks[i]
    temp = seasonal_temp + diurnal_temp + anomaly

    base = 42_000 * (1 + 0.04 * t_years)  # ~4 percent annual load growth
    daily_shape = 0.10 * np.sin(2 * np.pi * (hour - 10) / 24) + 0.04 * np.sin(4 * np.pi * (hour - 6) / 24)
    weekend = np.where(dow >= 5, -0.07, 0.0)
    cooling = 0.022 * np.clip(temp - 22, 0, None)
    heating = 0.012 * np.clip(12 - temp, 0, None)
    dates = pd.Series(local.date)
    hol = holiday_dates(local.year.min(), local.year.max())
    holiday = np.where(dates.isin(hol).to_numpy(), -0.06, 0.0)

    noise = np.zeros(len(index))
    eps = rng.normal(0, 0.006, len(index))
    for i in range(1, len(index)):
        noise[i] = 0.9 * noise[i - 1] + eps[i]

    demand = base * (1 + daily_shape + weekend + cooling + heating + holiday + noise)
    return pd.DataFrame({"demand": demand.round(1), "temp": temp.round(2)}, index=index).rename_axis(
        "timestamp"
    )


def load_csv(path: str) -> pd.DataFrame:
    """Load real data with columns ``timestamp`` (timezone-aware, hour ending) and ``demand``."""
    df = pd.read_csv(path, parse_dates=["timestamp"])
    df["timestamp"] = pd.DatetimeIndex(df["timestamp"]).tz_convert("UTC")
    df = df.set_index("timestamp").sort_index()
    if df.index.has_duplicates:
        raise ValueError("Duplicate timestamps")
    return df.asfreq("h")
