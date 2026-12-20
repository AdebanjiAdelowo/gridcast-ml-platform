import pytest
from fastapi.testclient import TestClient

from gridcast_platform.features import MIN_HISTORY
from gridcast_platform.serve.app import create_app


@pytest.fixture(scope="module")
def client(fitted):
    fitted.metadata.update(model_version="test", model_name="gridcast-demand-24h")
    with TestClient(create_app(model=fitted)) as c:
        yield c


def payload(demand, n=MIN_HISTORY):
    tail = demand.iloc[-n:]
    return {"end_time": tail.index[-1].isoformat(), "demand": tail["demand"].tolist()}


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok" and r.json()["model_version"] == "test"


def test_predict(client, demand):
    r = client.post("/predict", json=payload(demand))
    assert r.status_code == 200
    body = r.json()
    assert body["model_version"] == "test"
    assert [f["h"] for f in body["forecasts"]] == list(range(1, 25))
    assert all(f["demand_mw"] > 0 for f in body["forecasts"])


@pytest.mark.parametrize(
    "bad",
    [
        lambda p: {**p, "demand": p["demand"][:10]},  # too short
        lambda p: {**p, "end_time": "2024-01-01T00:00:00"},  # naive timestamp
        lambda p: {**p, "demand": p["demand"][:-1] + [-5.0]},  # non-positive
    ],
)
def test_predict_rejects_bad_payloads(client, demand, bad):
    assert client.post("/predict", json=bad(payload(demand))).status_code == 422


def test_metrics_exposes_prometheus_series(client, demand):
    client.post("/predict", json=payload(demand))
    client.get("/does-not-exist")
    text = client.get("/metrics").text
    assert "gridcast_predictions_total" in text
    assert 'gridcast_http_requests_total{method="POST",path="/predict",status="200"}' in text
    assert 'path="unmatched"' in text and "/does-not-exist" not in text
    assert "gridcast_forecast_mw_bucket" in text


def test_app_fails_fast_without_model(tmp_path):
    with pytest.raises(FileNotFoundError), TestClient(create_app(model_dir=str(tmp_path / "missing"))):
        pass


def test_predictions_are_logged_for_monitoring(fitted, demand, tmp_path):
    from gridcast_platform.monitoring.prediction_log import read_log

    with TestClient(create_app(model=fitted, log_dir=str(tmp_path))) as c:
        assert c.post("/predict", json=payload(demand)).status_code == 200
    features, forecasts = read_log(tmp_path)
    assert len(features) == 1 and len(forecasts) == 24
    assert features.iloc[0]["model_version"] == "test"
