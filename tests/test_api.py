"""Tests for the FastAPI serving application and Prometheus metrics."""

import sys
import types
from pathlib import Path

from fastapi.testclient import TestClient
from prometheus_client import CONTENT_TYPE_LATEST, REGISTRY

from api.main import app

SAMPLE_CLIENT = {
    "age": 41,
    "job": "technician",
    "marital": "married",
    "education": "university.degree",
    "default": "no",
    "housing": "yes",
    "loan": "no",
    "contact": "cellular",
    "campaign": 2,
    "pdays": 999,
    "previous": 0,
    "poutcome": "nonexistent",
    "emp_var_rate": -1.8,
    "cons_price_idx": 92.89,
    "cons_conf_idx": -46.2,
    "euribor3m": 1.3,
    "nr_employed": 5099.1,
}


def _counter_value(name: str, labels: dict[str, str]) -> float:
    return REGISTRY.get_sample_value(name, labels) or 0.0


def test_health_with_baseline_model(monkeypatch) -> None:
    monkeypatch.setenv("MODEL_DIR", "models")
    monkeypatch.delenv("USE_DUMMY_MODEL", raising=False)

    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_version"] == "baseline"
    assert body["threshold"] == 0.5


def test_predict_with_baseline_and_metrics(monkeypatch) -> None:
    monkeypatch.setenv("MODEL_DIR", "models")
    monkeypatch.delenv("USE_DUMMY_MODEL", raising=False)

    before_req = _counter_value("bank_requests_total", {"endpoint": "/predict", "status": "200"})
    before_prob_count = _counter_value(
        "bank_predicted_probability_count", {"model_version": "baseline"}
    )

    with TestClient(app) as client:
        pred_resp = client.post("/predict", json=SAMPLE_CLIENT)
        metrics_resp = client.get("/metrics")

    assert pred_resp.status_code == 200
    body = pred_resp.json()
    assert set(body.keys()) == {"probability", "prediction", "label", "threshold", "model_version"}
    assert 0.0 <= body["probability"] <= 1.0
    assert body["prediction"] in (0, 1)
    assert body["label"] == ("yes" if body["prediction"] == 1 else "no")
    assert body["model_version"] == "baseline"

    assert _counter_value("bank_requests_total", {"endpoint": "/predict", "status": "200"}) == (
        before_req + 1.0
    )
    assert _counter_value("bank_predicted_probability_count", {"model_version": "baseline"}) == (
        before_prob_count + 1.0
    )

    assert metrics_resp.status_code == 200
    assert metrics_resp.headers["content-type"] == CONTENT_TYPE_LATEST
    for metric_name in (
        "bank_requests_total",
        "bank_request_latency_seconds",
        "bank_predictions_total",
        "bank_predicted_probability",
    ):
        assert metric_name in metrics_resp.text
    assert (
        REGISTRY.get_sample_value("bank_requests_total", {"endpoint": "/metrics", "status": "200"})
        is None
    )


def test_predict_validation_error_tracks_422(monkeypatch) -> None:
    monkeypatch.setenv("USE_DUMMY_MODEL", "true")
    before = _counter_value("bank_requests_total", {"endpoint": "/predict", "status": "422"})

    invalid = {**SAMPLE_CLIENT, "age": 10}
    with TestClient(app) as client:
        response = client.post("/predict", json=invalid)

    assert response.status_code == 422
    assert _counter_value("bank_requests_total", {"endpoint": "/predict", "status": "422"}) == (
        before + 1.0
    )


def test_explain_dummy_mode(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("MODEL_DIR", str(tmp_path))
    monkeypatch.setenv("USE_DUMMY_MODEL", "true")

    with TestClient(app) as client:
        response = client.post("/explain", json={**SAMPLE_CLIENT, "top_k": 5})

    assert response.status_code == 200
    body = response.json()
    assert body["probability"] == 0.5
    assert body["base_value"] == 0.0
    assert len(body["contributions"]) == 5


def test_explain_returns_501_when_explain_module_missing(monkeypatch) -> None:
    monkeypatch.setenv("MODEL_DIR", "models")
    monkeypatch.delenv("USE_DUMMY_MODEL", raising=False)
    monkeypatch.setitem(sys.modules, "mylib.explain", None)

    with TestClient(app) as client:
        response = client.post("/explain", json={**SAMPLE_CLIENT, "top_k": 8})

    assert response.status_code == 501
    assert "mylib.explain.contributions" in response.json()["detail"]


def test_explain_with_stubbed_module(monkeypatch) -> None:
    monkeypatch.setenv("MODEL_DIR", "models")
    monkeypatch.delenv("USE_DUMMY_MODEL", raising=False)

    fake_explain = types.ModuleType("mylib.explain")
    fake_explain.contributions = lambda _booster, _df, top_k: {
        "probability": 0.99,
        "base_value": -2.1,
        "contributions": [{"feature": "euribor3m", "value": 1.3, "shap": 0.84}][:top_k],
    }
    monkeypatch.setitem(sys.modules, "mylib.explain", fake_explain)

    with TestClient(app) as client:
        pred_prob = client.post("/predict", json=SAMPLE_CLIENT).json()["probability"]
        response = client.post("/explain", json={**SAMPLE_CLIENT, "top_k": 4})

    assert response.status_code == 200
    body = response.json()
    assert body["probability"] == pred_prob
    assert body["base_value"] == -2.1
    assert body["contributions"] == [{"feature": "euribor3m", "value": 1.3, "shap": 0.84}]


def test_endpoints_return_503_when_predictor_uninitialized(monkeypatch) -> None:
    monkeypatch.setattr(app.state, "predictor", None, raising=False)
    client = TestClient(app)

    assert client.get("/health").status_code == 503
    assert client.post("/predict", json=SAMPLE_CLIENT).status_code == 503
    assert client.post("/explain", json=SAMPLE_CLIENT).status_code == 503
