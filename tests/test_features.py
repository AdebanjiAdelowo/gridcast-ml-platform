import numpy as np
import pandas as pd
import pytest

from gridcast_platform.data import synthetic_demand
from gridcast_platform.features import MIN_HISTORY, calendar_frame, check_history, make_features


def test_synthetic_data_is_deterministic_and_plausible():
    a, b = synthetic_demand(days=20, seed=1), synthetic_demand(days=20, seed=1)
    pd.testing.assert_frame_equal(a, b)
    assert not a.equals(synthetic_demand(days=20, seed=2))
    assert a.index.tz is not None and a.index.freqstr == "h"
    assert a["demand"].min() > 25_000 and a["demand"].max() < 90_000


def test_features_do_not_read_the_future(demand):
    """Changing demand after origin t must not change the features at t."""
    h, t = 6, demand.index[400]
    X, _, _ = make_features(demand, h)
    tampered = demand.copy()
    tampered.loc[tampered.index > t, "demand"] *= 3
    X2, _, _ = make_features(tampered, h)
    pd.testing.assert_series_equal(X.loc[t], X2.loc[t])


def test_target_is_h_hours_ahead_normalised(demand):
    h = 24
    _, y, m = make_features(demand, h)
    t = demand.index[500]
    assert y.loc[t] * m.loc[t] == pytest.approx(demand["demand"].iloc[500 + h])


def test_calendar_features_are_at_target_time():
    # 2024-07-04 17:00 UTC hour-ending = 11:00-12:00 Central on Independence Day
    cal = calendar_frame(pd.DatetimeIndex([pd.Timestamp("2024-07-04 17:00", tz="UTC")]))
    assert cal.loc[0, "c_hour"] == 11
    assert cal.loc[0, "c_is_holiday"] == 1
    assert cal.loc[0, "c_is_offday"] == 1


def test_last_origin_has_complete_features(demand):
    history = demand.iloc[-MIN_HISTORY:]
    for h in (1, 24):
        X, _, _ = make_features(history, h)
        assert X.iloc[-1].notna().all()


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda d: d.iloc[: MIN_HISTORY - 1], "at least"),
        (lambda d: d.drop(d.index[50]), "contiguous"),
        (
            lambda d: d.assign(demand=np.where(np.arange(len(d)) == len(d) - 1, np.nan, d["demand"])),
            "missing",
        ),
        (lambda d: d.tz_localize(None), "timezone"),
    ],
)
def test_check_history_rejects_bad_input(demand, mutate, message):
    with pytest.raises(ValueError, match=message):
        check_history(mutate(demand.iloc[-MIN_HISTORY - 5 :]))
