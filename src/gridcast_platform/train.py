"""Training steps: split, fit, evaluate against a baseline, log to MLflow, gate, register.

Each function is one step. ``run_training`` chains them in-process; the Kubeflow
pipeline in ``gridcast_platform.pipeline`` runs the same functions as separate
components with artifacts passed between them.
"""

from __future__ import annotations

import json
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from gridcast_platform.features import HORIZONS, MIN_HISTORY
from gridcast_platform.model import BUNDLE_FILE, DirectForecaster, LGBMParams, score, seasonal_naive

DEFAULT_TRACKING_URI = "sqlite:///mlflow.db"
DEFAULT_EXPERIMENT = "gridcast-demand-24h"
DEFAULT_MODEL_NAME = "gridcast-demand-24h"
PIP_REQUIREMENTS = [
    "lightgbm>=4.3",
    "scikit-learn>=1.4",
    "pandas>=2.2,<3",
    "numpy>=1.26",
    "holidays>=0.50",
    "joblib>=1.4",
]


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


def fit(train: pd.DataFrame, params: LGBMParams, horizons: list[int] | None = None) -> DirectForecaster:
    from gridcast_platform.monitoring.features import build_reference

    model = DirectForecaster(params, horizons or HORIZONS).fit(train)
    model.reference = build_reference(model, train)
    return model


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
    model = fit(train, params, horizons)
    metrics = evaluate(model, df, origins)
    passed = metrics["skill_vs_naive"] > min_skill
    model.metadata.update({"metrics": metrics, "data_source": data_source, "model_name": model_name})

    run_id = version = None
    if use_mlflow:
        run_id, version = log_and_register(
            model, metrics, params, holdout_days, tracking_uri, experiment, model_name, passed, data_source
        )
    model.metadata["model_version"] = version or "unregistered"
    model.metadata["mlflow_run_id"] = run_id
    if export_dir and passed:
        model.save(export_dir)
    return TrainResult(run_id, passed, metrics, version is not None, version, export_dir if passed else None)


def ensure_experiment(tracking_uri: str, experiment: str) -> None:
    """Create the experiment with an absolute artifact root next to a local SQLite store.

    Without this MLflow uses ``./mlruns`` relative to the current directory, which
    differs between pipeline component subprocesses, CronJobs and the CLI.
    """
    import mlflow

    mlflow.set_tracking_uri(tracking_uri)
    client = mlflow.MlflowClient(tracking_uri)
    if client.get_experiment_by_name(experiment) is None:
        location = None
        if tracking_uri.startswith("sqlite:///"):
            db = Path(tracking_uri.removeprefix("sqlite:///")).resolve()
            location = (db.parent / "mlartifacts").as_uri()
        client.create_experiment(experiment, artifact_location=location)
    mlflow.set_experiment(experiment)


def log_and_register(
    model, metrics, params, holdout_days, tracking_uri, experiment, model_name, passed, data_source
):
    import mlflow

    from gridcast_platform.pyfunc import GridcastPyfunc, example_input

    ensure_experiment(tracking_uri, experiment)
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
        if model.reference is not None:
            mlflow.log_text(model.reference.to_csv(), "monitoring/reference.csv")
        if not passed:
            return run.info.run_id, None
        model.save(tmp)
        info = mlflow.pyfunc.log_model(
            name="model",
            python_model=GridcastPyfunc(),
            artifacts={"bundle": str(Path(tmp) / BUNDLE_FILE)},
            input_example=example_input(),
            registered_model_name=model_name,
            pip_requirements=PIP_REQUIREMENTS,
            code_paths=[str(Path(__file__).parent)],
        )
        version = str(info.registered_model_version) if info.registered_model_version else None
        if version:
            mlflow.MlflowClient(tracking_uri).set_registered_model_alias(model_name, "candidate", version)
        return run.info.run_id, version


def resolve_version(model_uri: str, tracking_uri: str) -> str | None:
    """``models:/name@alias`` or ``models:/name/3`` -> ``"3"``."""
    import mlflow

    if not model_uri.startswith("models:/"):
        return None
    ref = model_uri.removeprefix("models:/")
    client = mlflow.MlflowClient(tracking_uri)
    if "@" in ref:
        name, alias = ref.split("@", 1)
        return str(client.get_model_version_by_alias(name, alias).version)
    return ref.split("/", 1)[1] if "/" in ref else None


def export_registered(model_uri: str, export_dir: str, tracking_uri: str = DEFAULT_TRACKING_URI) -> Path:
    """Copy a registered model's forecaster bundle into a serving directory, stamped with its version."""
    import mlflow

    mlflow.set_tracking_uri(tracking_uri)
    with tempfile.TemporaryDirectory() as tmp:
        local = Path(mlflow.artifacts.download_artifacts(artifact_uri=model_uri, dst_path=tmp))
        bundles = list(local.rglob(BUNDLE_FILE))
        if not bundles:
            raise FileNotFoundError(f"No {BUNDLE_FILE} in {model_uri}")
        model = DirectForecaster.load(bundles[0])
    version = resolve_version(model_uri, tracking_uri)
    model.metadata["model_version"] = version or model.metadata.get("model_version", "unknown")
    out = Path(export_dir)
    model.save(out)
    if model.reference is not None:
        model.reference.to_csv(out / "reference.csv")
    (out / "SOURCE.json").write_text(json.dumps({"model_uri": model_uri, "model_version": version}))
    return out
