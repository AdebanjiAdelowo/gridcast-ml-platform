"""End-to-end training against a throwaway local MLflow store (SQLite file in tmp_path)."""

import pytest

pytest.importorskip("mlflow")

import mlflow  # noqa: E402
import pandas as pd  # noqa: E402

from conftest import FAST  # noqa: E402
from gridcast_platform.cli import main  # noqa: E402
from gridcast_platform.features import MIN_HISTORY  # noqa: E402
from gridcast_platform.model import DirectForecaster  # noqa: E402
from gridcast_platform.train import export_registered, run_training  # noqa: E402


@pytest.fixture
def tracking(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # default artifact root lands under tmp_path
    return f"sqlite:///{tmp_path / 'mlflow.db'}"


def test_train_logs_registers_and_exports(demand, tracking, tmp_path):
    r = run_training(
        demand,
        FAST,
        holdout_days=10,
        horizons=[1, 12, 24],
        tracking_uri=tracking,
        export_dir=str(tmp_path / "model"),
    )
    assert r.passed and r.registered and r.model_version == "1"
    assert r.metrics["skill_vs_naive"] > 0

    client = mlflow.MlflowClient(tracking_uri=tracking)
    run = client.get_run(r.run_id)
    assert run.data.tags["gate"] == "passed"
    assert run.data.metrics["mae"] == pytest.approx(r.metrics["mae"])
    assert str(client.get_model_version_by_alias("gridcast-demand-24h", "candidate").version) == "1"

    # The registered pyfunc and the exported serving bundle give identical forecasts.
    history = demand.iloc[-MIN_HISTORY:]
    mlflow.set_tracking_uri(tracking)
    pyfunc = mlflow.pyfunc.load_model("models:/gridcast-demand-24h@candidate")
    frame = pd.DataFrame({"timestamp": history.index.astype(str), "demand": history["demand"].to_numpy()})
    via_registry = pyfunc.predict(frame)["yhat"].to_numpy()
    exported = export_registered("models:/gridcast-demand-24h/1", str(tmp_path / "exported"), tracking)
    via_bundle = DirectForecaster.load(exported).predict_next(history)["yhat"].to_numpy()
    assert via_registry == pytest.approx(via_bundle)


def test_quality_gate_blocks_registration(demand, tracking):
    r = run_training(demand, FAST, holdout_days=10, horizons=[1], tracking_uri=tracking, min_skill=0.99)
    assert not r.passed and not r.registered and r.model_version is None
    client = mlflow.MlflowClient(tracking_uri=tracking)
    assert client.get_run(r.run_id).data.tags["gate"] == "rejected"
    assert client.search_registered_models() == []


def test_cli_without_mlflow_exports_bundle(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    code = main(
        [
            "train",
            "--no-mlflow",
            "--days",
            "45",
            "--holdout-days",
            "7",
            "--n-estimators",
            "10",
            "--export-dir",
            str(tmp_path / "model"),
        ]
    )
    assert code == 0
    assert (tmp_path / "model" / "forecaster.joblib").exists()
    assert not (tmp_path / "mlflow.db").exists()
