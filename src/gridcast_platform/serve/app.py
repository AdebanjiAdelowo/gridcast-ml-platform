"""FastAPI serving app: ``POST /predict``, ``GET /health``, ``GET /metrics`` (Prometheus).

The model bundle is read once at startup from ``MODEL_DIR`` (default
``/app/model``). The serving image does not need MLflow: the registry export
step (``gridcast-platform export``) or the Docker build places the bundle there.

Run with ``uvicorn --factory gridcast_platform.serve.app:create_app``.
"""

from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager
from datetime import datetime

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field, field_validator

from gridcast_platform.features import MIN_HISTORY
from gridcast_platform.model import DirectForecaster
from gridcast_platform.monitoring.features import monitoring_row
from gridcast_platform.monitoring.prediction_log import PredictionLogger

log = logging.getLogger("gridcast.serve")

REQUESTS = Counter("gridcast_http_requests_total", "HTTP requests", ["path", "method", "status"])
LATENCY = Histogram(
    "gridcast_http_request_duration_seconds",
    "Request latency",
    ["path"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5),
)
PREDICTIONS = Counter("gridcast_predictions_total", "Forecasts served (one per 24-hour request)")
PREDICTION_ERRORS = Counter("gridcast_prediction_errors_total", "Rejected or failed predictions", ["reason"])
FORECAST_MW = Histogram(
    "gridcast_forecast_mw",
    "Distribution of forecast values (drift signal)",
    buckets=tuple(range(20_000, 90_001, 5_000)),
)
INPUT_LAST_MW = Histogram(
    "gridcast_input_last_demand_mw",
    "Last observed demand in requests (drift signal)",
    buckets=tuple(range(20_000, 90_001, 5_000)),
)
MODEL_INFO = Gauge("gridcast_model_info", "Loaded model", ["model_name", "model_version", "train_end"])
MODEL_LOADED = Gauge("gridcast_model_loaded", "1 if a model is loaded")
LOG_FAILURES = Counter("gridcast_prediction_log_failures_total", "Predictions that could not be logged")


class PredictRequest(BaseModel):
    end_time: datetime = Field(description="Hour-ending timestamp (timezone-aware) of the LAST demand value")
    demand: list[float] = Field(min_length=MIN_HISTORY, description="Hourly demand in MW, oldest first")

    @field_validator("end_time")
    @classmethod
    def tz_aware(cls, v: datetime) -> datetime:
        if v.tzinfo is None:
            raise ValueError("end_time must include a timezone offset, e.g. 2024-06-01T12:00:00Z")
        return v

    @field_validator("demand")
    @classmethod
    def finite(cls, v: list[float]) -> list[float]:
        if not np.isfinite(np.asarray(v, dtype=float)).all() or min(v) <= 0:
            raise ValueError("demand values must be finite and positive")
        return v


class Forecast(BaseModel):
    h: int
    target_time: datetime
    demand_mw: float


class PredictResponse(BaseModel):
    origin: datetime
    model_name: str
    model_version: str
    forecasts: list[Forecast]


def load_model(model_dir: str) -> DirectForecaster:
    model = DirectForecaster.load(model_dir)
    meta = model.metadata
    version = os.environ.get("MODEL_VERSION", str(meta.get("model_version", "unknown")))
    meta["model_version"] = version
    MODEL_INFO.labels(meta.get("model_name", "gridcast-demand-24h"), version, meta.get("train_end", "")).set(
        1
    )
    MODEL_LOADED.set(1)
    return model


def create_app(
    model: DirectForecaster | None = None, model_dir: str | None = None, log_dir: str | None = None
) -> FastAPI:
    """``log_dir`` (or env ``PREDICTION_LOG_DIR``) turns on the prediction log used for drift monitoring."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app.state.model is None:
            path = model_dir or os.environ.get("MODEL_DIR", "/app/model")
            app.state.model = load_model(path)  # fail fast: a pod without a model must not become Ready
            log.info("loaded model from %s", path)
        yield

    app = FastAPI(title="GridCast 24h demand forecaster", version="0.1.0", lifespan=lifespan)
    app.state.model = model
    log_dir = log_dir or os.environ.get("PREDICTION_LOG_DIR")
    app.state.logger = PredictionLogger(log_dir) if log_dir else None
    if model is not None:
        MODEL_LOADED.set(1)

    @app.middleware("http")
    async def observe(request: Request, call_next):
        start = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            route = request.scope.get("route")
            path = getattr(route, "path", "unmatched")  # route template keeps label cardinality bounded
            if path != "/metrics":
                LATENCY.labels(path).observe(time.perf_counter() - start)
                REQUESTS.labels(path, request.method, str(status)).inc()

    @app.get("/health")
    def health():
        m = app.state.model
        if m is None:
            raise HTTPException(503, "model not loaded")
        return {
            "status": "ok",
            "model_version": m.metadata.get("model_version"),
            "horizons": len(m.horizons),
            "min_history_hours": MIN_HISTORY,
        }

    @app.get("/metrics")
    def metrics():
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.post("/predict", response_model=PredictResponse)
    def predict(req: PredictRequest):
        m: DirectForecaster = app.state.model
        end = pd.Timestamp(req.end_time).tz_convert("UTC")
        index = pd.date_range(end=end, periods=len(req.demand), freq="h")
        history = pd.DataFrame({"demand": req.demand}, index=index)
        try:
            out = m.predict_next(history)
        except ValueError as exc:
            PREDICTION_ERRORS.labels("invalid_input").inc()
            raise HTTPException(422, str(exc)) from exc
        PREDICTIONS.inc()
        INPUT_LAST_MW.observe(req.demand[-1])
        for v in out["yhat"]:
            FORECAST_MW.observe(float(v))
        if app.state.logger is not None:
            try:  # monitoring must never fail a forecast
                app.state.logger.log(
                    end, str(m.metadata.get("model_version")), monitoring_row(history, out), out
                )
            except Exception:  # noqa: BLE001
                LOG_FAILURES.inc()
                log.exception("prediction log write failed")
        return PredictResponse(
            origin=end.to_pydatetime(),
            model_name=m.metadata.get("model_name", "gridcast-demand-24h"),
            model_version=str(m.metadata.get("model_version", "unknown")),
            forecasts=[
                Forecast(h=int(r.h), target_time=r.target_time.to_pydatetime(), demand_mw=round(r.yhat, 1))
                for r in out.itertuples()
            ],
        )

    return app
