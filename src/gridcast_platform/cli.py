"""Command line entry point: ``gridcast-platform train|export``."""

from __future__ import annotations

import argparse
import json

from gridcast_platform.data import load_csv, synthetic_demand
from gridcast_platform.model import LGBMParams
from gridcast_platform.train import (
    DEFAULT_EXPERIMENT,
    DEFAULT_MODEL_NAME,
    DEFAULT_TRACKING_URI,
    export_registered,
    run_training,
)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="gridcast-platform")
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train", help="Train, evaluate, log to MLflow and register the forecaster")
    t.add_argument("--csv", help="Real data (timestamp, demand). Default: synthetic ERCOT-like data")
    t.add_argument("--days", type=int, default=730, help="Synthetic history length in days")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--holdout-days", type=int, default=28)
    t.add_argument("--n-estimators", type=int, default=300)
    t.add_argument("--min-skill", type=float, default=0.0, help="Required MAE skill vs seasonal naive")
    t.add_argument("--tracking-uri", default=DEFAULT_TRACKING_URI)
    t.add_argument("--experiment", default=DEFAULT_EXPERIMENT)
    t.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    t.add_argument("--export-dir", help="Also write the serving bundle here")
    t.add_argument("--no-mlflow", action="store_true", help="Skip MLflow (used inside the Docker build)")

    e = sub.add_parser("export", help="Copy a registered model's bundle into a serving directory")
    e.add_argument("--model-uri", default=f"models:/{DEFAULT_MODEL_NAME}@candidate")
    e.add_argument("--export-dir", default="model")
    e.add_argument("--tracking-uri", default=DEFAULT_TRACKING_URI)

    a = p.parse_args(argv)
    if a.cmd == "train":
        df = load_csv(a.csv) if a.csv else synthetic_demand(days=a.days, seed=a.seed)
        r = run_training(
            df,
            LGBMParams(n_estimators=a.n_estimators, seed=a.seed),
            a.holdout_days,
            tracking_uri=a.tracking_uri,
            experiment=a.experiment,
            model_name=a.model_name,
            min_skill=a.min_skill,
            export_dir=a.export_dir,
            use_mlflow=not a.no_mlflow,
            data_source=a.csv or f"synthetic(days={a.days},seed={a.seed})",
        )
        print(
            json.dumps(
                {
                    "run_id": r.run_id,
                    "gate_passed": r.passed,
                    "registered": r.registered,
                    "model_version": r.model_version,
                    "export_dir": r.export_dir,
                    "metrics": r.metrics,
                },
                indent=2,
            )
        )
        return 0 if r.passed else 2  # non-zero exit fails a CI/pipeline step when the gate rejects
    out = export_registered(a.model_uri, a.export_dir, a.tracking_uri)
    print(f"exported {a.model_uri} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
