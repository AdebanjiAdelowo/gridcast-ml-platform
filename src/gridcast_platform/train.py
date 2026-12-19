"""Training pipeline: split, fit, evaluate against a baseline, log to MLflow, gate, register.

Each function is a step that a Kubeflow / Vertex AI pipeline component can wrap
in phase 2 (see README). Locally everything runs in-process.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from gridcast_platform.features import HORIZONS, MIN_HISTORY
from gridcast_platform.model import BUNDLE_FILE, DirectForecaster, LGBMParams, score, seasonal_naive

DEFAULT_TRACKING_URI = "sqlite:///mlflow.db"
DEFAULT_EXPERIMENT = "gridcast-demand-24h"
DEFAULT_MODEL_NAME = "gridcast-demand-24h"


@dataclass
class TrainResult:
    run_id: str | None
    passed: bool
    metrics: dict[str, float]
    registered: bool
    model_version: str | None
    export_dir: str | None


def split(df: pd.DataFrame, holdout_days: int) -> tuple[pd.DataFrame, pd.DatetimeIndex]:
    """Train on everything before the cutoff; evaluate on hourly origins after it.

    Test origins stop 24 hours before the end so every horizon has an actual.
    Features at test origins only read demand at or before the origin, so
    passing the full frame to the backtest does not leak.
    """
    cutoff = df.index[-1] - pd.Timedelta(days=holdout_days)
    train = df[df.index <= cutoff]
    origins = df.index[(df.index > cutoff) & (df.index <= df.index[-1] - pd.Timedelta(hours=24))]
    if len(train) < MIN_HISTORY + 24 * 7 or len(origins) == 0:
        raise ValueError("Not enough data for the requested holdout")
    return train, origins


def evaluate(model: DirectForecaster, df: pd.DataFrame, origins: pd.DatetimeIndex) -> dict[str, float]:
    pred = model.predict_frame(df, origins)
    base = seasonal_naive(df, origins, model.horizons)
    m, b = score(pred, df), score(base, df)
    out = {
        "mae": m["mae"],
        "rmse": m["rmse"],
        "mape": m["mape"],
        "n_eval": m["n"],
        "naive_mae": b["mae"],
        "naive_mape": b["mape"],
        "skill_vs_naive": 1 - m["mae"] / b["mae"],
    }
    for h in (1, 6, 12, 24):
        if h in model.horizons:
            out[f"mae_h{h:02d}"] = score(pred[pred.h == h], df)["mae"]
    return out


def run_training(
    df: pd.DataFrame,
    params: LGBMParams | None = None,
    holdout_days: int = 28,
    horizons: list[int] | None = None,
    tracking_uri: str = DEFAULT_TRACKING_URI,
    experiment: str = DEFAULT_EXPERIMENT,
    model_name: str = DEFAULT_MODEL_NAME,
    min_skill: float = 0.0,
    export_dir: str | None = None,
    use_mlflow: bool = True,
    data_source: str = "synthetic",
) -> TrainResult:
    params = params or LGBMParams()
    train, origins = split(df, holdout_days)
    model = DirectForecaster(params, horizons or HORIZONS).fit(train)
    metrics = evaluate(model, df, origins)
    passed = metrics["skill_vs_naive"] > min_skill
    model.metadata.update({"metrics": metrics, "data_source": data_source, "model_name": model_name})

    run_id = version = None
    if use_mlflow:
        run_id, version = _log_and_register(
            model, metrics, params, holdout_days, tracking_uri, experiment, model_name, passed, data_source
        )
    model.metadata["model_version"] = version or "unregistered"
    model.metadata["mlflow_run_id"] = run_id
    if export_dir and passed:
        model.save(export_dir)
    return TrainResult(run_id, passed, metrics, version is not None, version, export_dir if passed else None)


def _log_and_register(
    model, metrics, params, holdout_days, tracking_uri, experiment, model_name, passed, data_source
):
    import mlflow

    from gridcast_platform.pyfunc import GridcastPyfunc, example_input

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment)
    with mlflow.start_run() as run, tempfile.TemporaryDirectory() as tmp:
        mlflow.log_params(
            {
                **asdict(params),
                "holdout_days": holdout_days,
                "n_horizons": len(model.horizons),
                "data_source": data_source,
                "min_history_hours": MIN_HISTORY,
            }
        )
        mlflow.log_metrics(metrics)
        mlflow.set_tags(
            {"gate": "passed" if passed else "rejected", "train_end": model.metadata["train_end"]}
        )
        mlflow.log_dict(model.metadata, "metadata.json")
        if not passed:
            return run.info.run_id, None
        model.save(tmp)
        info = mlflow.pyfunc.log_model(
            name="model",
            python_model=GridcastPyfunc(),
            artifacts={"bundle": str(Path(tmp) / BUNDLE_FILE)},
            input_example=example_input(),
            registered_model_name=model_name,
            pip_requirements=[
                "lightgbm>=4.3",
                "scikit-learn>=1.4",
                "pandas>=2.2",
                "numpy>=1.26",
                "holidays>=0.50",
                "joblib>=1.4",
            ],
            code_paths=[str(Path(__file__).parent)],
        )
        version = str(info.registered_model_version) if info.registered_model_version else None
        if version:
            mlflow.MlflowClient().set_registered_model_alias(model_name, "candidate", version)
        return run.info.run_id, version


def export_registered(model_uri: str, export_dir: str, tracking_uri: str = DEFAULT_TRACKING_URI) -> Path:
    """Copy the raw forecaster bundle of a registered MLflow model into a serving directory."""
    import mlflow

    mlflow.set_tracking_uri(tracking_uri)
    local = Path(mlflow.artifacts.download_artifacts(artifact_uri=model_uri))
    bundles = list(local.rglob(BUNDLE_FILE))
    if not bundles:
        raise FileNotFoundError(f"No {BUNDLE_FILE} in {model_uri}")
    out = Path(export_dir)
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(bundles[0], out / BUNDLE_FILE)
    (out / "SOURCE.json").write_text(json.dumps({"model_uri": model_uri}))
    return out
