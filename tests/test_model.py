import numpy as np
import pandas as pd

from conftest import FAST
from gridcast_platform.features import MIN_HISTORY
from gridcast_platform.model import DirectForecaster, score, seasonal_naive


def test_predict_next_returns_24_hourly_forecasts(fitted, demand):
    out = fitted.predict_next(demand.iloc[-MIN_HISTORY:])
    assert list(out["h"]) == list(range(1, 25))
    assert (out["target_time"] == demand.index[-1] + pd.to_timedelta(out["h"], unit="h")).all()
    assert np.isfinite(out["yhat"]).all() and (out["yhat"] > 0).all()


def test_training_is_deterministic(demand):
    train = demand.iloc[: -24 * 14]
    a = DirectForecaster(FAST, horizons=[1, 24]).fit(train).predict_next(demand.iloc[-MIN_HISTORY:])
    b = DirectForecaster(FAST, horizons=[1, 24]).fit(train).predict_next(demand.iloc[-MIN_HISTORY:])
    pd.testing.assert_frame_equal(a, b)


def test_beats_seasonal_naive_on_holdout(fitted, demand):
    origins = demand.index[-24 * 13 : -24]
    model, naive = (
        score(fitted.predict_frame(demand, origins), demand),
        score(seasonal_naive(demand, origins, fitted.horizons), demand),
    )
    assert model["n"] == naive["n"] > 0
    assert model["mae"] < naive["mae"]


def test_save_load_roundtrip(fitted, demand, tmp_path):
    fitted.save(tmp_path)
    loaded = DirectForecaster.load(tmp_path)
    history = demand.iloc[-MIN_HISTORY:]
    pd.testing.assert_frame_equal(fitted.predict_next(history), loaded.predict_next(history))
