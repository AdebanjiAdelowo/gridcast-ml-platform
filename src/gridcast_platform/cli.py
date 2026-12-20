"""Command line entry point.

gridcast-platform train      train, gate, log to MLflow, register (@candidate)
gridcast-platform export     copy a registered model into a serving directory
gridcast-platform replay     simulate API traffic into the prediction log
gridcast-platform monitor    Evidently drift + live accuracy + retrain decision
gridcast-platform retrain    train -> gate -> register -> champion/challenger -> export
gridcast-platform promote    champion/challenger for an existing version
gridcast-platform rollback   point @champion at an earlier version
gridcast-platform pipeline   compile | run-local | submit-vertex (Kubeflow / Vertex AI)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from gridcast_platform.data import load_csv, synthetic_demand
from gridcast_platform.model import DirectForecaster, LGBMParams
from gridcast_platform.train import (
    DEFAULT_EXPERIMENT,
    DEFAULT_MODEL_NAME,
    DEFAULT_TRACKING_URI,
    export_registered,
    run_training,
)

EXIT_RETRAIN_NEEDED = 10  # `monitor` exit code a CronJob or workflow can branch on


def _data_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--csv", help="Real data (timestamp, demand). Default: synthetic ERCOT-like data")
    p.add_argument("--days", type=int, default=730, help="Synthetic history length in days")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--drift-start", help="Synthetic drift scenario start (e.g. 2024-09-01)")
    p.add_argument("--drift-factor", type=float, default=0.0, help="Flat baseload added after drift start")
    p.add_argument("--until", help="Use data up to this timestamp only (simulates 'today')")


def _registry_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--tracking-uri", default=DEFAULT_TRACKING_URI)
    p.add_argument("--experiment", default=DEFAULT_EXPERIMENT)
    p.add_argument("--model-name", default=DEFAULT_MODEL_NAME)


def _load(a) -> pd.DataFrame:
    if a.csv:
        df = load_csv(a.csv)
    else:
        df = synthetic_demand(
            days=a.days, seed=a.seed, drift_start=a.drift_start, drift_factor=a.drift_factor
        )
    if a.until:
        df = df[df.index <= pd.Timestamp(a.until, tz="UTC")]
    return df


def _source(a) -> str:
    return a.csv or f"synthetic(days={a.days},seed={a.seed},drift={a.drift_start}:{a.drift_factor})"


def _print(payload) -> None:
    print(json.dumps(payload, indent=2, default=str))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="gridcast-platform")
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train", help="Train, evaluate, log to MLflow and register the forecaster")
    _data_args(t)
    _registry_args(t)
    t.add_argument("--holdout-days", type=int, default=28)
    t.add_argument("--n-estimators", type=int, default=300)
    t.add_argument("--min-skill", type=float, default=0.0, help="Required MAE skill vs seasonal naive")
    t.add_argument("--export-dir", help="Also write the serving bundle here")
    t.add_argument("--no-mlflow", action="store_true", help="Skip MLflow (used inside the Docker build)")

    e = sub.add_parser("export", help="Copy a registered model's bundle into a serving directory")
    e.add_argument("--model-uri", default=f"models:/{DEFAULT_MODEL_NAME}@champion")
    e.add_argument("--export-dir", default="model")
    e.add_argument("--tracking-uri", default=DEFAULT_TRACKING_URI)

    r = sub.add_parser("replay", help="Simulate hourly API calls into the prediction log")
    _data_args(r)
    r.add_argument("--model-dir", default="model")
    r.add_argument("--log-dir", default="prediction_logs")
    r.add_argument("--start", required=True)
    r.add_argument("--end", required=True)
    r.add_argument("--every-hours", type=int, default=1)

    m = sub.add_parser("monitor", help="Evidently drift + live accuracy + retrain decision")
    _data_args(m)
    m.add_argument("--model-dir", default="model")
    m.add_argument("--log-dir", default="prediction_logs")
    m.add_argument("--since", help="Only log records with origin >= this")
    m.add_argument("--no-actuals", action="store_true", help="Skip accuracy (no ground truth available)")
    m.add_argument("--out-dir", default="reports")
    m.add_argument("--drift-threshold", type=float, default=0.1)
    m.add_argument("--max-age-days", type=int, default=30)
    m.add_argument("--retrain-on-drift", action="store_true", help="Let input drift alone trigger retraining")
    m.add_argument("--pushgateway", help="host:port of a Prometheus Pushgateway")
    m.add_argument(
        "--fail-on-retrain",
        action="store_true",
        help=f"Exit {EXIT_RETRAIN_NEEDED} when retraining is needed (for workflows that branch on it)",
    )

    rt = sub.add_parser("retrain", help="Train, gate, register, champion/challenger, export the champion")
    _data_args(rt)
    _registry_args(rt)
    rt.add_argument("--holdout-days", type=int, default=28)
    rt.add_argument("--eval-days", type=int, default=14)
    rt.add_argument("--n-estimators", type=int, default=300)
    rt.add_argument("--min-skill", type=float, default=0.0)
    rt.add_argument("--min-improvement", type=float, default=0.01, help="Relative MAE gain needed to promote")
    rt.add_argument("--recency-halflife-days", type=float, help="Down-weight older rows (helps after drift)")
    rt.add_argument("--serving-dir", help="Export the champion here if it changes")

    pr = sub.add_parser("promote", help="Champion/challenger for an already registered version")
    _data_args(pr)
    _registry_args(pr)
    pr.add_argument("--version", required=True)
    pr.add_argument("--eval-days", type=int, default=14)
    pr.add_argument("--min-improvement", type=float, default=0.01)

    rb = sub.add_parser("rollback", help="Point @champion at an earlier version")
    _registry_args(rb)
    rb.add_argument("--version", required=True)

    pl = sub.add_parser("pipeline", help="Kubeflow / Vertex AI training pipeline")
    plsub = pl.add_subparsers(dest="pcmd", required=True)
    c = plsub.add_parser("compile")
    c.add_argument("--output", default="pipelines/training_pipeline.yaml")
    c.add_argument("--image", help="Container image for every component (Artifact Registry path on Vertex)")
    lr = plsub.add_parser("run-local", help="Run all components as local subprocesses")
    lr.add_argument("--pipeline-root", default="pipeline_runs")
    lr.add_argument("--params", default="{}", help="JSON of pipeline parameters")
    sv = plsub.add_parser(
        "submit-vertex", help="Submit the compiled pipeline (needs google-cloud-aiplatform)"
    )
    sv.add_argument("--template", default="pipelines/training_pipeline.yaml")
    sv.add_argument("--project", required=True)
    sv.add_argument("--region", default="europe-west1")
    sv.add_argument("--pipeline-root", required=True, help="gs://<bucket>/pipeline-root")
    sv.add_argument("--service-account", required=True)
    sv.add_argument("--params", default="{}")
    return p


def main(argv: list[str] | None = None) -> int:
    import os

    os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    a = build_parser().parse_args(argv)

    if a.cmd == "train":
        r = run_training(
            _load(a),
            LGBMParams(n_estimators=a.n_estimators, seed=a.seed),
            a.holdout_days,
            tracking_uri=a.tracking_uri,
            experiment=a.experiment,
            model_name=a.model_name,
            min_skill=a.min_skill,
            export_dir=a.export_dir,
            use_mlflow=not a.no_mlflow,
            data_source=_source(a),
        )
        _print(
            {
                "run_id": r.run_id,
                "gate_passed": r.passed,
                "registered": r.registered,
                "model_version": r.model_version,
                "export_dir": r.export_dir,
                "metrics": r.metrics,
            }
        )
        return 0 if r.passed else 2  # non-zero exit fails a CI/pipeline step when the gate rejects

    if a.cmd == "export":
        out = export_registered(a.model_uri, a.export_dir, a.tracking_uri)
        print(f"exported {a.model_uri} -> {out}")
        return 0

    if a.cmd == "replay":
        from gridcast_platform.ops import replay_traffic

        model = DirectForecaster.load(a.model_dir)
        n = replay_traffic(
            model,
            _load(a),
            pd.Timestamp(a.start, tz="UTC"),
            pd.Timestamp(a.end, tz="UTC"),
            a.log_dir,
            a.every_hours,
        )
        print(f"logged {n} predictions to {a.log_dir}")
        return 0

    if a.cmd == "monitor":
        from gridcast_platform.monitoring.drift import DriftResult, push_to_gateway
        from gridcast_platform.ops import check
        from gridcast_platform.retrain import RetrainPolicy

        payload, decision = check(
            a.model_dir,
            a.log_dir,
            actuals=None if a.no_actuals else _load(a),
            since=pd.Timestamp(a.since, tz="UTC") if a.since else None,
            out_dir=a.out_dir,
            policy=RetrainPolicy(max_model_age_days=a.max_age_days, retrain_on_drift=a.retrain_on_drift),
            drift_threshold=a.drift_threshold,
        )
        if a.pushgateway:
            push_to_gateway(a.pushgateway, DriftResult(**payload["drift"]), payload["accuracy"])
        _print(payload)
        return EXIT_RETRAIN_NEEDED if (decision.retrain and a.fail_on_retrain) else 0

    if a.cmd == "retrain":
        from gridcast_platform.ops import retrain_cycle

        out = retrain_cycle(
            _load(a),
            LGBMParams(
                n_estimators=a.n_estimators, seed=a.seed, recency_halflife_days=a.recency_halflife_days
            ),
            a.holdout_days,
            a.eval_days,
            a.tracking_uri,
            a.experiment,
            a.model_name,
            a.min_skill,
            a.min_improvement,
            a.serving_dir,
            data_source=_source(a),
        )
        _print(out)
        return 0 if out["train"]["gate_passed"] else 2

    if a.cmd == "promote":
        from gridcast_platform.retrain import promote_if_better

        _print(
            promote_if_better(
                a.model_name, a.version, _load(a), a.eval_days, a.tracking_uri, a.min_improvement
            ).to_dict()
        )
        return 0

    if a.cmd == "rollback":
        from gridcast_platform.retrain import rollback

        previous = rollback(a.model_name, a.version, a.tracking_uri)
        print(f"@champion: {previous} -> {a.version}")
        return 0

    if a.cmd == "pipeline":
        import os

        if a.pcmd == "compile":
            if a.image:
                os.environ["GRIDCAST_PIPELINE_IMAGE"] = a.image  # read when the pipeline module is imported
            from gridcast_platform.pipeline.training import compile_pipeline

            Path(a.output).parent.mkdir(parents=True, exist_ok=True)
            print(f"compiled -> {compile_pipeline(a.output)}")
            return 0
        from gridcast_platform.pipeline.training import run_local, submit_vertex

        params = json.loads(a.params)
        if a.pcmd == "run-local":
            uri = params.get("tracking_uri", DEFAULT_TRACKING_URI)
            if uri.startswith("sqlite:///") and not uri.startswith("sqlite:////"):
                # components run as subprocesses: make the store path absolute
                params["tracking_uri"] = "sqlite:///" + str(Path(uri.removeprefix("sqlite:///")).resolve())
            run_local(str(Path(a.pipeline_root).resolve()), **params)
            return 0
        name = submit_vertex(a.template, a.project, a.region, a.pipeline_root, a.service_account, params)
        print(f"submitted {name}")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
