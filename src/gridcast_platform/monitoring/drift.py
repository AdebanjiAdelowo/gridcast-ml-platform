"""Data drift with Evidently and forecast accuracy once actuals arrive."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from gridcast_platform.monitoring.features import DRIFT_COLUMNS


@dataclass
class DriftResult:
    dataset_drift: bool
    drift_share: float  # share of monitored columns that drifted
    n_reference: int
    n_current: int
    columns: dict[str, dict] = field(default_factory=dict)  # column -> {method, value, threshold, drifted}

    def to_dict(self) -> dict:
        return asdict(self)


def detect_drift(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    columns: list[str] | None = None,
    method: str = "wasserstein",
    threshold: float = 0.1,
    drift_share: float = 0.5,
    html_path: str | Path | None = None,
) -> DriftResult:
    """Run Evidently's DataDriftPreset on the monitoring columns.

    Normalised Wasserstein distance (Evidently's default for large samples) is
    used instead of K-S: with thousands of rows K-S flags shifts too small to matter.
    The dataset counts as drifted when at least ``drift_share`` of columns drift.
    """
    from evidently import DataDefinition, Dataset, Report
    from evidently.presets import DataDriftPreset

    cols = [c for c in (columns or DRIFT_COLUMNS) if c in reference and c in current]
    if not cols:
        raise ValueError("No monitoring columns shared by reference and current data")
    if len(current) < 2 or len(reference) < 2:
        raise ValueError("Need at least two rows in reference and current data")
    definition = DataDefinition(numerical_columns=cols)
    ref = Dataset.from_pandas(
        reference[cols].astype(float).reset_index(drop=True), data_definition=definition
    )
    cur = Dataset.from_pandas(current[cols].astype(float).reset_index(drop=True), data_definition=definition)
    report = Report([DataDriftPreset(num_method=method, num_threshold=threshold, drift_share=drift_share)])
    snapshot = report.run(cur, ref)
    if html_path:
        Path(html_path).parent.mkdir(parents=True, exist_ok=True)
        snapshot.save_html(str(html_path))

    per_col: dict[str, dict] = {}
    for m in snapshot.dict()["metrics"]:
        cfg = m["config"]
        if cfg.get("type", "").endswith("ValueDrift"):
            value, thr, meth = float(m["value"]), float(cfg["threshold"]), cfg["method"]
            # p-value tests drift when small; distance metrics drift when large
            drifted = value < thr if "p_value" in meth else value >= thr
            per_col[cfg["column"]] = {"method": meth, "value": value, "threshold": thr, "drifted": drifted}
    share = float(np.mean([c["drifted"] for c in per_col.values()])) if per_col else 0.0
    return DriftResult(share >= drift_share, share, len(reference), len(current), per_col)


def forecast_accuracy(forecasts: pd.DataFrame, actuals: pd.DataFrame) -> dict[str, float]:
    """MAE/MAPE of logged forecasts whose target time now has an actual."""
    if forecasts.empty:
        return {"n": 0}
    actual = actuals["demand"].reindex(pd.DatetimeIndex(forecasts["target_time"])).to_numpy()
    yhat = forecasts["yhat"].to_numpy(float)
    ok = np.isfinite(actual) & np.isfinite(yhat)
    if not ok.any():
        return {"n": 0}
    err = yhat[ok] - actual[ok]
    return {
        "n": int(ok.sum()),
        "mae": float(np.mean(np.abs(err))),
        "mape": float(np.mean(np.abs(err) / np.abs(actual[ok])) * 100),
        "bias": float(np.mean(err)),
    }


def write_report(path: str | Path, payload: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str))
    return path


def push_to_gateway(gateway: str, drift: DriftResult, accuracy: dict, job: str = "gridcast-drift") -> None:
    """Expose monitoring results to Prometheus through a Pushgateway (batch jobs cannot be scraped)."""
    from prometheus_client import CollectorRegistry, Gauge
    from prometheus_client import push_to_gateway as push

    registry = monitoring_registry(drift, accuracy, CollectorRegistry(), Gauge)
    push(gateway, job=job, registry=registry)


def monitoring_registry(drift: DriftResult, accuracy: dict, registry, gauge_cls):
    g_share = gauge_cls("gridcast_drift_share", "Share of monitored features drifted", registry=registry)
    g_flag = gauge_cls("gridcast_dataset_drift", "1 if dataset drift detected", registry=registry)
    g_col = gauge_cls(
        "gridcast_feature_drift_score", "Per-feature drift score", ["feature"], registry=registry
    )
    g_share.set(drift.drift_share)
    g_flag.set(int(drift.dataset_drift))
    for col, info in drift.columns.items():
        g_col.labels(col).set(info["value"])
    if accuracy.get("n"):
        g_mae = gauge_cls("gridcast_live_mae_mw", "MAE of served forecasts vs actuals", registry=registry)
        g_mae.set(accuracy["mae"])
    return registry
