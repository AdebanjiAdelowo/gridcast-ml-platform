"""Direct multi-horizon LightGBM forecaster: one model per horizon 1..24.

Mirrors ``LightGBMForecaster`` in the GridCast research project
(``electricity-demand-forecasting/src/gridcast/models/tabular.py``), reduced to
the point forecast, with deterministic training so tests are reproducible.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from gridcast_platform.features import CATEGORICAL, HORIZONS, check_history, make_features

BUNDLE_FILE = "forecaster.joblib"


@dataclass
class LGBMParams:
    n_estimators: int = 300
    num_leaves: int = 31
    learning_rate: float = 0.05
    min_child_samples: int = 40
    subsample: float = 0.8
    subsample_freq: int = 1
    colsample_bytree: float = 0.8
    reg_lambda: float = 1.0
    seed: int = 0
    # Exponential sample weights: a row this many days older than the newest weighs half as much.
    # None = uniform. Lets a retrain after drift lean on recent behaviour.
    recency_halflife_days: float | None = None
    # shared machine: never take every core
    n_jobs: int = field(default_factory=lambda: int(os.environ.get("GRIDCAST_JOBS", "2")))

    def lgbm_kwargs(self) -> dict:
        p = asdict(self)
        seed = p.pop("seed")
        p.pop("recency_halflife_days")
        return dict(p, random_state=seed, deterministic=True, force_row_wise=True, verbose=-1)


class DirectForecaster:
    def __init__(self, params: LGBMParams | None = None, horizons: list[int] | None = None):
        self.params = params or LGBMParams()
        self.horizons = horizons or HORIZONS
        self.models: dict[int, lgb.LGBMRegressor] = {}
        self.feature_names: list[str] = []
        self.metadata: dict = {}
        self.reference: pd.DataFrame | None = None  # monitoring reference profile

    def fit(self, df: pd.DataFrame) -> DirectForecaster:
        for h in self.horizons:
            X, y, _ = make_features(df, h)
            ok = X.notna().all(axis=1) & y.notna()
            if ok.sum() < 100:
                raise ValueError(f"Too few complete training rows for h={h}: {int(ok.sum())}")
            model = lgb.LGBMRegressor(objective="l2", **self.params.lgbm_kwargs())
            model.fit(X[ok], y[ok], sample_weight=self._weights(X.index[ok]), categorical_feature=CATEGORICAL)
            self.models[h] = model
            self.feature_names = list(X.columns)
        self.metadata["train_start"] = str(df.index[0])
        self.metadata["train_end"] = str(df.index[-1])
        return self

    def _weights(self, index: pd.DatetimeIndex) -> np.ndarray | None:
        half = self.params.recency_halflife_days
        if not half:
            return None
        age_days = (index[-1] - index) / pd.Timedelta(days=1)
        return np.power(0.5, np.asarray(age_days, dtype=float) / half)

    def predict_frame(self, df: pd.DataFrame, origins: pd.DatetimeIndex | None = None) -> pd.DataFrame:
        """Forecasts for many origins at once (for backtests). Long format."""
        rows = []
        for h in self.horizons:
            X, _, m = make_features(df, h)
            if origins is not None:
                X, m = X.reindex(origins), m.reindex(origins)
            ok = X.notna().all(axis=1).to_numpy()
            yhat = np.full(len(X), np.nan)
            if ok.any():
                yhat[ok] = self.models[h].predict(X[ok]) * m.to_numpy()[ok]
            rows.append(
                pd.DataFrame(
                    {"origin": X.index, "h": h, "target_time": X.index + pd.Timedelta(hours=h), "yhat": yhat}
                )
            )
        return pd.concat(rows, ignore_index=True)

    def predict_next(self, history: pd.DataFrame) -> pd.DataFrame:
        """24-hour forecast issued at the last timestamp of ``history``."""
        check_history(history)
        origin = history.index[-1:]
        out = self.predict_frame(history, origins=origin)
        if out["yhat"].isna().any():
            raise ValueError("Could not build complete features for the last origin")
        return out[["h", "target_time", "yhat"]].reset_index(drop=True)

    def save(self, directory: str | Path) -> Path:
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "params": self.params,
                "horizons": self.horizons,
                "models": self.models,
                "feature_names": self.feature_names,
                "metadata": self.metadata,
                "reference": self.reference,
            },
            path / BUNDLE_FILE,
        )
        return path / BUNDLE_FILE

    @classmethod
    def load(cls, directory: str | Path) -> DirectForecaster:
        path = Path(directory)
        if path.is_dir():
            path = path / BUNDLE_FILE
        bundle = joblib.load(path)
        f = cls(bundle["params"], bundle["horizons"])
        f.models, f.feature_names, f.metadata = bundle["models"], bundle["feature_names"], bundle["metadata"]
        f.reference = bundle.get("reference")
        return f


def seasonal_naive(df: pd.DataFrame, origins: pd.DatetimeIndex, horizons: list[int]) -> pd.DataFrame:
    """Same hour last week: the baseline a model must beat before it is registered."""
    y = df["demand"]
    rows = []
    for h in horizons:
        target = origins + pd.Timedelta(hours=h)
        rows.append(
            pd.DataFrame(
                {
                    "origin": origins,
                    "h": h,
                    "target_time": target,
                    "yhat": y.reindex(target - pd.Timedelta(hours=168)).to_numpy(),
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def score(pred: pd.DataFrame, df: pd.DataFrame) -> dict[str, float]:
    actual = df["demand"].reindex(pred["target_time"]).to_numpy()
    yhat = pred["yhat"].to_numpy()
    ok = np.isfinite(actual) & np.isfinite(yhat)
    err = yhat[ok] - actual[ok]
    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "mape": float(np.mean(np.abs(err) / np.abs(actual[ok])) * 100),
        "n": int(ok.sum()),
    }
