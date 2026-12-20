"""Operational jobs shared by the CLI, the Kubernetes CronJobs and the Kubeflow pipeline.

* ``check``: read the prediction log, run Evidently drift against the model's
  reference profile, score served forecasts against actuals, and decide.
* ``retrain_cycle``: train, gate, register, champion/challenger, export the champion.
* ``replay_traffic``: simulate a client calling /predict every N hours (demos, tests).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from gridcast_platform.features import MIN_HISTORY
from gridcast_platform.model import DirectForecaster, LGBMParams
from gridcast_platform.monitoring.drift import detect_drift, forecast_accuracy, write_report
from gridcast_platform.monitoring.features import monitoring_row, seasonal_reference
from gridcast_platform.monitoring.prediction_log import PredictionLogger, read_log
from gridcast_platform.retrain import Decision, RetrainPolicy, decide, promote_if_better
from gridcast_platform.train import (
    DEFAULT_EXPERIMENT,
    DEFAULT_MODEL_NAME,
    DEFAULT_TRACKING_URI,
    export_registered,
    run_training,
)


def replay_traffic(
    model: DirectForecaster, df: pd.DataFrame, start, end, log_dir: str | Path, every_hours: int = 1
) -> int:
    """Call the model like the API would for each origin in [start, end] and log it. Returns #calls."""
    logger = PredictionLogger(log_dir)
    version = str(model.metadata.get("model_version", "unknown"))
    origins = df.index[(df.index >= pd.Timestamp(start)) & (df.index <= pd.Timestamp(end))][::every_hours]
    for origin in origins:
        history = df.loc[:origin].iloc[-MIN_HISTORY - 31 :][["demand"]]
        forecast = model.predict_next(history)
        logger.log(origin, version, monitoring_row(history, forecast), forecast)
    return len(origins)


def check(
    model_dir: str | Path,
    log_dir: str | Path,
    actuals: pd.DataFrame | None = None,
    since: pd.Timestamp | None = None,
    now: pd.Timestamp | None = None,
    out_dir: str | Path | None = None,
    policy: RetrainPolicy | None = None,
    drift_threshold: float = 0.1,
) -> tuple[dict, Decision]:
    model = DirectForecaster.load(model_dir)
    if model.reference is None:
        raise ValueError("Model bundle has no monitoring reference profile; retrain with this version")
    features, forecasts = read_log(log_dir, since)
    if features.empty:
        raise ValueError(f"No prediction log records in {log_dir}")
    version = str(model.metadata.get("model_version"))
    if version in set(features["model_version"]):  # judge this model only, not its predecessors
        features = features[features["model_version"] == version]
        forecasts = forecasts[forecasts["model_version"] == version]
    html = Path(out_dir) / "drift_report.html" if out_dir else None
    reference = seasonal_reference(model.reference, features.index)
    drift = detect_drift(reference, features, threshold=drift_threshold, html_path=html)
    accuracy = forecast_accuracy(forecasts, actuals) if actuals is not None else {"n": 0}
    now = now or features.index.max()
    decision = decide(drift, accuracy, model.metadata, now, policy)
    payload = {
        "model_version": version,
        "reference_rows": len(reference),
        "window": {
            "start": str(features.index.min()),
            "end": str(features.index.max()),
            "requests": len(features),
        },
        "drift": drift.to_dict(),
        "accuracy": accuracy,
        "decision": decision.to_dict(),
    }
    if out_dir:
        write_report(Path(out_dir) / "monitoring.json", payload)
    return payload, decision


def retrain_cycle(
    df: pd.DataFrame,
    params: LGBMParams | None = None,
    holdout_days: int = 28,
    eval_days: int = 14,
    tracking_uri: str = DEFAULT_TRACKING_URI,
    experiment: str = DEFAULT_EXPERIMENT,
    model_name: str = DEFAULT_MODEL_NAME,
    min_skill: float = 0.0,
    min_improvement: float = 0.0,
    serving_dir: str | Path | None = None,
    horizons: list[int] | None = None,
    data_source: str = "synthetic",
) -> dict:
    """Train on ``df`` minus the evaluation window, gate, register, then champion/challenger on it.

    Holding out ``eval_days`` from training keeps the comparison fair: neither the
    challenger nor (older) champion has seen that window.
    """
    eval_start = df.index[-1] - pd.Timedelta(days=eval_days)
    train_part = df[df.index <= eval_start]
    result = run_training(
        train_part,
        params,
        holdout_days,
        horizons,
        tracking_uri,
        experiment,
        model_name,
        min_skill=min_skill,
        data_source=data_source,
    )
    out = {
        "train": {
            "run_id": result.run_id,
            "gate_passed": result.passed,
            "version": result.model_version,
            "metrics": result.metrics,
        }
    }
    if not result.registered:
        out["promotion"] = {"promoted": False, "reason": "candidate failed the baseline gate"}
        return out
    promo = promote_if_better(model_name, result.model_version, df, eval_days, tracking_uri, min_improvement)
    out["promotion"] = promo.to_dict()
    if promo.promoted and serving_dir:
        export_registered(f"models:/{model_name}@champion", str(serving_dir), tracking_uri)
        out["exported_to"] = str(serving_dir)
    return out
