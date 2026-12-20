"""Append-only JSONL log of served predictions: the raw material for drift and accuracy monitoring.

One line per ``/predict`` call, in daily files ``predictions-YYYY-MM-DD.jsonl`` (UTC
date of the forecast origin). Locally and on kind this is a mounted volume; on
GCP the same records go to Cloud Logging / BigQuery (see README, phase 3).
"""

from __future__ import annotations

import json
import threading
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd


class PredictionLogger:
    def __init__(self, directory: str | Path):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def log(self, origin: pd.Timestamp, model_version: str, features: dict, forecast: pd.DataFrame) -> None:
        record = {
            "logged_at": datetime.now(UTC).isoformat(),
            "origin": origin.isoformat(),
            "model_version": model_version,
            "features": features,
            "forecasts": [
                {"h": int(r.h), "target_time": r.target_time.isoformat(), "yhat": round(float(r.yhat), 1)}
                for r in forecast.itertuples()
            ],
        }
        path = self.dir / f"predictions-{origin.strftime('%Y-%m-%d')}.jsonl"
        line = json.dumps(record, separators=(",", ":")) + "\n"
        with self._lock, path.open("a") as fh:
            fh.write(line)


def read_log(directory: str | Path, since: pd.Timestamp | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``(features, forecasts)``.

    ``features`` has one row per request, indexed by origin, with the monitoring
    columns and ``model_version``. ``forecasts`` is long: origin, h, target_time, yhat, model_version.
    """
    rows, fc = [], []
    for path in sorted(Path(directory).glob("predictions-*.jsonl")):
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            origin = pd.Timestamp(rec["origin"])
            if since is not None and origin < since:
                continue
            rows.append({"origin": origin, "model_version": rec["model_version"], **rec["features"]})
            for f in rec["forecasts"]:
                fc.append(
                    {
                        "origin": origin,
                        "h": f["h"],
                        "target_time": pd.Timestamp(f["target_time"]),
                        "yhat": f["yhat"],
                        "model_version": rec["model_version"],
                    }
                )
    features = pd.DataFrame(rows)
    if not features.empty:
        features = features.drop_duplicates("origin", keep="last").set_index("origin").sort_index()
    return features, pd.DataFrame(fc)
