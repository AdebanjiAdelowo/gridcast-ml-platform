"""Send realistic /predict traffic to a running server (local, Docker or a port-forwarded k8s Service).

    python scripts/send_traffic.py --url http://localhost:8080 --start 2024-09-01 --hours 72 --every 3

Each request carries the 200 hours of synthetic demand that precede its origin, exactly
what a client would send. Use --drift-start/--drift-factor to simulate a shifted grid.
"""

from __future__ import annotations

import argparse
import json
import urllib.request

import pandas as pd

from gridcast_platform.data import synthetic_demand


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://localhost:8000")
    p.add_argument("--start", default="2024-09-01")
    p.add_argument("--hours", type=int, default=48)
    p.add_argument("--every", type=int, default=1)
    p.add_argument("--days", type=int, default=730)
    p.add_argument("--drift-start")
    p.add_argument("--drift-factor", type=float, default=0.0)
    a = p.parse_args()
    df = synthetic_demand(days=a.days, drift_start=a.drift_start, drift_factor=a.drift_factor)
    start = pd.Timestamp(a.start, tz="UTC")
    ok = 0
    for origin in pd.date_range(start, periods=a.hours // a.every, freq=f"{a.every}h"):
        hist = df.loc[:origin].iloc[-200:]
        body = json.dumps({"end_time": origin.isoformat(), "demand": hist["demand"].tolist()}).encode()
        req = urllib.request.Request(f"{a.url}/predict", body, {"content-type": "application/json"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            ok += resp.status == 200
    print(f"sent {ok} successful requests")


if __name__ == "__main__":
    main()
