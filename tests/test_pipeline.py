"""The Kubeflow pipeline compiles, and runs end to end with KFP's local subprocess runner."""

import pytest
import yaml

pytest.importorskip("kfp")
mlflow = pytest.importorskip("mlflow")

from gridcast_platform.pipeline.training import compile_pipeline, run_local  # noqa: E402

SMALL = {"days": 120, "n_estimators": 150, "holdout_days": 10, "eval_days": 7}


def test_pipeline_compiles_with_gate(tmp_path):
    with open(compile_pipeline(str(tmp_path / "p.yaml"))) as fh:
        spec = yaml.safe_load(fh)
    tasks = spec["root"]["dag"]["tasks"]
    assert {"ingest", "validate-data", "train", "evaluate", "condition-1"} <= set(tasks)
    assert "register-and-promote" in spec["components"]["comp-condition-1"]["dag"]["tasks"]
    assert "evaluate" in tasks["condition-1"]["dependentTasks"]
    resources = spec["deploymentSpec"]["executors"]["exec-train"]["container"]["resources"]
    assert resources["cpuLimit"] == 4.0


def _run(tmp_path, **params):
    tracking = f"sqlite:///{tmp_path / 'mlflow.db'}"
    run_local(str(tmp_path / "runs"), tracking_uri=tracking, **SMALL, **params)
    return mlflow.MlflowClient(tracking)


def test_pipeline_runs_locally_and_registers_champion(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    client = _run(tmp_path)
    version = client.get_model_version_by_alias("gridcast-demand-24h", "champion")
    assert str(version.version) == "1" and version.tags["promotion"] == "promoted"


def test_pipeline_gate_skips_registration(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    client = _run(tmp_path, min_skill=0.99)
    assert client.search_registered_models() == []
