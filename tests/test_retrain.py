import numpy as np
import pandas as pd
import pytest

from conftest import FAST
from gridcast_platform.data import quality_report, synthetic_demand
from gridcast_platform.model import DirectForecaster, LGBMParams
from gridcast_platform.monitoring.drift import DriftResult
from gridcast_platform.retrain import RetrainPolicy, decide

NOW = pd.Timestamp("2024-06-30", tz="UTC")
META = {"metrics": {"mae": 1000.0}, "train_end": "2024-06-20 00:00:00+00:00"}


def drift(flag: bool) -> DriftResult:
    cols = {
        "l_std24": {"drifted": flag, "value": 0.4 if flag else 0.01},
        "l_mean24": {"drifted": flag, "value": 0},
    }
    return DriftResult(flag, 1.0 if flag else 0.0, 100, 50, cols)


def test_no_retrain_when_healthy():
    d = decide(drift(False), {"n": 5000, "mae": 1100}, META, NOW)
    assert not d.retrain and d.reasons == [] and d.warnings == []


def test_accuracy_degradation_triggers():
    d = decide(None, {"n": 5000, "mae": 1400}, META, NOW)
    assert d.retrain and "1.40x the backtest" in d.reasons[0]


def test_too_few_live_forecasts_are_not_trusted():
    assert not decide(None, {"n": 10, "mae": 9999}, META, NOW).retrain


def test_model_age_triggers():
    d = decide(None, None, META, NOW + pd.Timedelta(days=40))
    assert d.retrain and "days old" in d.reasons[0]


def test_drift_is_a_warning_unless_policy_says_retrain():
    d = decide(drift(True), None, META, NOW)
    assert not d.retrain and "data drift in 2/2" in d.warnings[0]
    d2 = decide(drift(True), None, META, NOW, RetrainPolicy(retrain_on_drift=True))
    assert d2.retrain and d2.reasons == d.warnings


def test_quality_report_blocks_bad_data():
    df = synthetic_demand(days=70, seed=2)
    assert quality_report(df)["ok"]
    bad = df.copy()
    bad.iloc[100, 0] = -5.0
    bad = bad.drop(bad.index[500])
    report = quality_report(bad)
    assert not report["ok"]
    assert report["timestamp_gaps"] == 1 and report["nonpositive_values"] == 1


def test_recency_weights_favour_recent_rows():
    m = DirectForecaster(LGBMParams(recency_halflife_days=10))
    idx = pd.date_range("2024-01-01", periods=24 * 21, freq="h", tz="UTC")
    w = m._weights(idx)
    assert w[-1] == 1.0 and w[-1 - 24 * 10] == pytest.approx(0.5) and np.all(np.diff(w) > 0)
    assert DirectForecaster(FAST)._weights(idx) is None


mlflow = pytest.importorskip("mlflow")


@pytest.fixture
def tracking(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return f"sqlite:///{tmp_path / 'mlflow.db'}"


def test_champion_challenger_and_rollback(tracking, tmp_path):
    from gridcast_platform.ops import retrain_cycle
    from gridcast_platform.retrain import promote_if_better, rollback

    df = synthetic_demand(days=100, seed=5)
    first = retrain_cycle(
        df.iloc[: -24 * 20],
        FAST,
        holdout_days=7,
        eval_days=7,
        tracking_uri=tracking,
        horizons=[1, 24],
        serving_dir=tmp_path / "serving",
    )
    assert first["promotion"]["promoted"] and first["promotion"]["reason"] == "no champion yet"
    assert DirectForecaster.load(tmp_path / "serving").metadata["model_version"] == "1"

    # An impossible improvement requirement keeps the champion, and the decision is tagged.
    second = retrain_cycle(
        df, FAST, holdout_days=7, eval_days=7, tracking_uri=tracking, horizons=[1, 24], min_improvement=0.99
    )
    p = second["promotion"]
    assert p["candidate_version"] == "2" and p["champion_version"] == "1" and not p["promoted"]
    client = mlflow.MlflowClient(tracking)
    assert str(client.get_model_version_by_alias("gridcast-demand-24h", "champion").version) == "1"
    assert client.get_model_version("gridcast-demand-24h", "2").tags["promotion"] == "rejected"

    # Any improvement at all is enough with min_improvement=-1; then roll back.
    forced = promote_if_better("gridcast-demand-24h", "2", df, 7, tracking, min_improvement=-1.0)
    assert forced.promoted
    assert rollback("gridcast-demand-24h", "1", tracking) == "2"
    assert str(client.get_model_version_by_alias("gridcast-demand-24h", "champion").version) == "1"


def test_promotion_refuses_a_candidate_that_saw_the_window(tracking):
    from gridcast_platform.retrain import promote_if_better
    from gridcast_platform.train import run_training

    df = synthetic_demand(days=80, seed=6)
    r = run_training(df, FAST, holdout_days=7, horizons=[1], tracking_uri=tracking)
    with pytest.raises(ValueError, match="inside the comparison window"):
        promote_if_better("gridcast-demand-24h", r.model_version, df, 14, tracking)
