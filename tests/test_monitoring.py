import numpy as np
import pandas as pd
import pytest

from conftest import FAST
from gridcast_platform.data import synthetic_demand
from gridcast_platform.features import MIN_HISTORY
from gridcast_platform.monitoring.drift import detect_drift, forecast_accuracy, monitoring_registry
from gridcast_platform.monitoring.features import (
    DRIFT_COLUMNS,
    MONITORING_COLUMNS,
    monitoring_frame,
    monitoring_row,
    seasonal_reference,
)
from gridcast_platform.monitoring.prediction_log import PredictionLogger, read_log
from gridcast_platform.ops import check, replay_traffic
from gridcast_platform.train import fit


@pytest.fixture(scope="module")
def monitored(demand):
    """A model with a reference profile, trained on the first 56 of 70 days."""
    model = fit(demand.iloc[: -24 * 14], FAST)
    model.metadata.update(model_version="7", metrics={"mae": 900.0})
    return model


def test_reference_profile_is_built_at_training(monitored):
    ref = monitored.reference
    assert list(ref.columns) == MONITORING_COLUMNS
    assert len(ref) > 100 and ref.notna().all().all()
    assert ref["forecast_ratio"].between(0.7, 1.3).all()  # mean forecast close to the trailing level


def test_serving_row_matches_batch_features(monitored, demand):
    history = demand.iloc[-MIN_HISTORY - 31 :][["demand"]]
    forecast = monitored.predict_next(history)
    row = monitoring_row(history, forecast)
    batch = monitoring_frame(history).iloc[-1]
    for col in ("level_mw", "l_std24", "l_diff24"):
        assert row[col] == pytest.approx(batch[col])
    assert row["forecast_ratio"] == pytest.approx(forecast["yhat"].mean() / batch["level_mw"])


def test_prediction_log_roundtrip(monitored, demand, tmp_path):
    n = replay_traffic(
        monitored, demand, demand.index[-24 * 10], demand.index[-24 * 9], tmp_path, every_hours=6
    )
    features, forecasts = read_log(tmp_path)
    assert len(features) == n == 5
    assert set(MONITORING_COLUMNS) <= set(features.columns)
    assert len(forecasts) == n * 24 and (forecasts["model_version"] == "7").all()
    PredictionLogger(tmp_path).log(  # a duplicate origin keeps the latest record only
        features.index[0],
        "8",
        features.iloc[0][MONITORING_COLUMNS].to_dict(),
        monitored.predict_next(demand.loc[: features.index[0]].iloc[-MIN_HISTORY:]),
    )
    again, _ = read_log(tmp_path)
    assert len(again) == n and again.iloc[0]["model_version"] == "8"


def test_seasonal_reference_wraps_new_year():
    idx = pd.date_range("2023-01-01", "2024-12-31", freq="6h", tz="UTC")
    ref = pd.DataFrame({"x": np.arange(len(idx))}, index=idx)
    current = pd.date_range("2025-01-02", periods=5, freq="D", tz="UTC")
    picked = seasonal_reference(ref, current, window_days=10, min_rows=10)
    assert set(picked.index.month) == {12, 1}
    assert len(seasonal_reference(ref.iloc[:20], current, min_rows=100)) == 20  # falls back to full


def test_detect_drift_flags_shift_and_ignores_resample(tmp_path):
    rng = np.random.default_rng(0)
    # Sample sizes matter: with a few hundred rows the normalised Wasserstein distance between two
    # samples of the SAME distribution already approaches Evidently's 0.1 threshold.
    ref = pd.DataFrame({c: rng.normal(1, 0.05, 4000) for c in DRIFT_COLUMNS})
    same = pd.DataFrame({c: rng.normal(1, 0.05, 2000) for c in DRIFT_COLUMNS})
    shifted = same.copy()
    shifted[DRIFT_COLUMNS[:4]] += 0.1  # two standard deviations
    quiet = detect_drift(ref, same)
    loud = detect_drift(ref, shifted, html_path=tmp_path / "report.html")
    assert not quiet.dataset_drift and quiet.drift_share == 0
    assert loud.dataset_drift and loud.drift_share == pytest.approx(4 / len(DRIFT_COLUMNS))
    assert loud.columns["l_mean24"]["drifted"] and not loud.columns["forecast_ratio"]["drifted"]
    assert (tmp_path / "report.html").stat().st_size > 10_000


def test_forecast_accuracy_matches_by_target_time():
    idx = pd.date_range("2024-01-01", periods=48, freq="h", tz="UTC")
    actuals = pd.DataFrame({"demand": 100.0}, index=idx)
    fc = pd.DataFrame({"target_time": idx[:10], "yhat": [110.0] * 5 + [95.0] * 5})
    acc = forecast_accuracy(fc, actuals)
    assert acc == pytest.approx({"n": 10, "mae": 7.5, "mape": 7.5, "bias": 2.5})
    future = pd.DataFrame({"target_time": idx + pd.Timedelta(days=10), "yhat": 1.0})
    assert forecast_accuracy(future, actuals) == {"n": 0}


def test_drift_metrics_for_prometheus():
    from prometheus_client import CollectorRegistry, Gauge, generate_latest

    rng = np.random.default_rng(1)
    ref = pd.DataFrame({c: rng.normal(size=200) for c in DRIFT_COLUMNS})
    drift = detect_drift(ref, ref + 3)
    text = generate_latest(
        monitoring_registry(drift, {"n": 5, "mae": 812.0}, CollectorRegistry(), Gauge)
    ).decode()
    assert "gridcast_dataset_drift 1.0" in text
    assert 'gridcast_feature_drift_score{feature="l_std24"}' in text
    assert "gridcast_live_mae_mw 812.0" in text


def test_check_end_to_end(monitored, demand, tmp_path):
    monitored.save(tmp_path / "model")
    replay_traffic(
        monitored, demand, demand.index[-24 * 12], demand.index[-25], tmp_path / "logs", every_hours=3
    )
    payload, decision = check(tmp_path / "model", tmp_path / "logs", actuals=demand, out_dir=tmp_path / "rep")
    assert payload["model_version"] == "7" and payload["window"]["requests"] == 88
    assert payload["accuracy"]["n"] > 1000
    assert set(payload["drift"]["columns"]) == set(DRIFT_COLUMNS)
    assert (tmp_path / "rep" / "monitoring.json").exists() and (
        tmp_path / "rep" / "drift_report.html"
    ).exists()
    assert isinstance(decision.retrain, bool)


def test_drift_scenario_changes_the_data():
    base = synthetic_demand(days=40, seed=3)
    drifted = synthetic_demand(days=40, seed=3, drift_start="2023-01-20", drift_factor=0.15)
    before, after = (
        base.index < pd.Timestamp("2023-01-20", tz="UTC"),
        base.index > pd.Timestamp("2023-01-28", tz="UTC"),
    )
    pd.testing.assert_series_equal(base.demand[before], drifted.demand[before])
    ratio = (drifted.demand[after] - base.demand[after]).mean() / base.demand[after].mean()
    assert 0.12 < ratio < 0.18
