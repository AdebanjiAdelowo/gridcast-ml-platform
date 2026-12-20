"""KFP v2 training pipeline: ingest, validate, train, evaluate, [gate], register + champion/challenger.

Every component is a thin wrapper around a function in ``gridcast_platform``;
the package is preinstalled in the pipeline image (``Dockerfile.pipeline``), so
components install nothing at run time. The image is taken from the environment
variable ``GRIDCAST_PIPELINE_IMAGE`` when this module is imported, so set it
before compiling for Vertex AI (``gridcast-platform pipeline compile --image ...``).

On Vertex AI, read a CSV from GCS through the FUSE mount, e.g. ``source=/gcs/<bucket>/ercot.csv``.
"""

import os

from kfp import dsl
from kfp.dsl import Dataset, Input, Metrics, Model, Output

IMAGE = os.environ.get("GRIDCAST_PIPELINE_IMAGE", "gridcast-pipeline:local")
component = dsl.component(base_image=IMAGE, install_kfp_package=False)  # decorator with fixed settings


@component
def ingest(source: str, days: int, seed: int, drift_start: str, drift_factor: float, data: Output[Dataset]):
    from gridcast_platform.data import load_csv, synthetic_demand

    if source == "synthetic":
        df = synthetic_demand(
            days=days, seed=seed, drift_start=drift_start or None, drift_factor=drift_factor
        )
    else:
        df = load_csv(source)
    df.to_csv(data.path)
    data.metadata.update(
        {"rows": len(df), "start": str(df.index[0]), "end": str(df.index[-1]), "source": source}
    )


@component
def validate_data(data: Input[Dataset], report: Output[Metrics]):
    from gridcast_platform.data import load_csv, quality_report

    checks = quality_report(load_csv(data.path))
    for key in ("rows", "timestamp_gaps", "missing_share", "nonpositive_values", "hourly_jumps_over_limit"):
        report.log_metric(key, float(checks[key]))
    if not checks["ok"]:
        raise ValueError(f"Data validation failed: {checks['problems']}")


@component
def train(
    data: Input[Dataset],
    holdout_days: int,
    eval_days: int,
    n_estimators: int,
    seed: int,
    model: Output[Model],
):
    import pandas as pd

    from gridcast_platform.data import load_csv
    from gridcast_platform.model import LGBMParams
    from gridcast_platform.train import fit, split

    df = load_csv(data.path)
    df = df[df.index <= df.index[-1] - pd.Timedelta(days=eval_days)]  # champion/challenger window held out
    train_df, _ = split(df, holdout_days)
    forecaster = fit(train_df, LGBMParams(n_estimators=n_estimators, seed=seed))
    forecaster.save(model.path)
    model.metadata.update({"framework": "lightgbm", "train_end": forecaster.metadata["train_end"]})


@component
def evaluate(
    data: Input[Dataset],
    model: Input[Model],
    holdout_days: int,
    eval_days: int,
    min_skill: float,
    metrics: Output[Metrics],
) -> bool:
    """Backtest against seasonal naive; returns whether the model passes the gate."""
    import pandas as pd

    from gridcast_platform.data import load_csv
    from gridcast_platform.model import DirectForecaster
    from gridcast_platform.train import evaluate as backtest
    from gridcast_platform.train import split

    df = load_csv(data.path)
    df = df[df.index <= df.index[-1] - pd.Timedelta(days=eval_days)]
    _, origins = split(df, holdout_days)
    result = backtest(DirectForecaster.load(model.path), df, origins)
    for k, v in result.items():
        metrics.log_metric(k, float(v))
    passed = bool(result["skill_vs_naive"] > min_skill)
    metrics.log_metric("gate_passed", float(passed))
    return passed


@component
def register_and_promote(
    data: Input[Dataset],
    model: Input[Model],
    metrics: Input[Metrics],
    holdout_days: int,
    eval_days: int,
    n_estimators: int,
    seed: int,
    tracking_uri: str,
    experiment: str,
    model_name: str,
    min_improvement: float,
) -> str:
    import json

    from gridcast_platform.data import load_csv
    from gridcast_platform.model import DirectForecaster, LGBMParams
    from gridcast_platform.retrain import promote_if_better
    from gridcast_platform.train import log_and_register

    forecaster = DirectForecaster.load(model.path)
    scores = {
        k: float(v) for k, v in metrics.metadata.items() if isinstance(v, (int, float)) and k != "gate_passed"
    }
    forecaster.metadata.update({"metrics": scores, "model_name": model_name, "data_source": "kfp-pipeline"})
    run_id, version = log_and_register(
        forecaster,
        scores,
        LGBMParams(n_estimators=n_estimators, seed=seed),
        holdout_days,
        tracking_uri,
        experiment,
        model_name,
        True,
        "kfp-pipeline",
    )
    promo = promote_if_better(
        model_name, version, load_csv(data.path), eval_days, tracking_uri, min_improvement
    )
    return json.dumps({"run_id": run_id, "version": version, **promo.to_dict()})


@dsl.pipeline(
    name="gridcast-training", description="Train, gate, register and champion/challenger the 24h forecaster"
)
def training_pipeline(
    source: str = "synthetic",
    days: int = 730,
    seed: int = 0,
    drift_start: str = "",
    drift_factor: float = 0.0,
    holdout_days: int = 28,
    eval_days: int = 14,
    n_estimators: int = 300,
    min_skill: float = 0.0,
    min_improvement: float = 0.0,
    tracking_uri: str = "sqlite:///mlflow.db",
    experiment: str = "gridcast-demand-24h",
    model_name: str = "gridcast-demand-24h",
):
    data = ingest(source=source, days=days, seed=seed, drift_start=drift_start, drift_factor=drift_factor)
    data.set_display_name("ingest")
    check = validate_data(data=data.outputs["data"])
    trained = train(
        data=data.outputs["data"],
        holdout_days=holdout_days,
        eval_days=eval_days,
        n_estimators=n_estimators,
        seed=seed,
    ).after(check)
    trained.set_cpu_limit("4").set_memory_limit("8G")
    scored = evaluate(
        data=data.outputs["data"],
        model=trained.outputs["model"],
        holdout_days=holdout_days,
        eval_days=eval_days,
        min_skill=min_skill,
    )
    with dsl.If(scored.outputs["Output"] == True, name="beats-seasonal-naive"):  # noqa: E712 (KFP syntax)
        register_and_promote(
            data=data.outputs["data"],
            model=trained.outputs["model"],
            metrics=scored.outputs["metrics"],
            holdout_days=holdout_days,
            eval_days=eval_days,
            n_estimators=n_estimators,
            seed=seed,
            tracking_uri=tracking_uri,
            experiment=experiment,
            model_name=model_name,
            min_improvement=min_improvement,
        )


def compile_pipeline(path: str) -> str:
    from kfp import compiler

    compiler.Compiler().compile(training_pipeline, package_path=path)
    return path


def run_local(pipeline_root: str, **params) -> None:
    """Run every component as a local subprocess in the current environment (no Kubernetes, no pip)."""
    import sys
    from pathlib import Path

    from kfp import local

    import gridcast_platform

    bin_dir = str(Path(sys.executable).parent)  # components call `python3`; make it this venv's python
    os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")
    # Component subprocesses must import this exact package, whether installed or run from src/.
    pkg_root = str(Path(gridcast_platform.__file__).resolve().parent.parent)
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [pkg_root, os.environ.get("PYTHONPATH")]))
    local.init(
        runner=local.SubprocessRunner(use_venv=False), pipeline_root=pipeline_root, raise_on_error=True
    )
    training_pipeline(**params)


def submit_vertex(
    template_path: str,
    project: str,
    region: str,
    pipeline_root: str,
    service_account: str,
    params: dict,
    display_name: str = "gridcast-training",
) -> str:
    """Submit a compiled pipeline to Vertex AI Pipelines. Needs ``google-cloud-aiplatform`` and GCP auth.

    Not exercised by the test-suite (it creates billable cloud resources).
    """
    from google.cloud import aiplatform  # optional dependency, installed only where it is used

    aiplatform.init(project=project, location=region)
    job = aiplatform.PipelineJob(
        display_name=display_name,
        template_path=template_path,
        pipeline_root=pipeline_root,
        parameter_values=params,
        enable_caching=False,
    )
    job.submit(service_account=service_account)
    return job.resource_name
