"""Tests for the Gradio UI client with mocked httpx calls."""

import gradio as gr
import httpx
import pytest

from gui import app as gui_app

SAMPLE_ARGS = (
    41,
    "technician",
    "married",
    "university.degree",
    "no",
    "yes",
    "no",
    "cellular",
    2,
    999,
    0,
    "nonexistent",
    -1.8,
    92.89,
    -46.2,
    1.3,
    5099.1,
)

SAMPLE_RESPONSE = {
    "probability": 0.41,
    "prediction": 1,
    "label": "yes",
    "threshold": 0.23,
    "model_version": "baseline",
}


def test_predict_deposit_sends_exact_payload(monkeypatch) -> None:
    captured: dict[str, object] = {}

    def fake_post(url: str, json: dict[str, object], timeout: float) -> httpx.Response:
        captured["url"] = url
        captured["json"] = json
        captured["timeout"] = timeout
        return httpx.Response(
            200,
            json=SAMPLE_RESPONSE,
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(gui_app, "API_URL", "http://fake-api:8000")
    monkeypatch.setattr(gui_app.httpx, "post", fake_post)

    decision, prob, threshold, raw = gui_app.predict_deposit(*SAMPLE_ARGS)

    assert captured["url"] == "http://fake-api:8000/predict"
    assert isinstance(captured["json"], dict)
    assert len(captured["json"]) == 17
    assert type(captured["json"]["age"]) is int
    assert type(captured["json"]["euribor3m"]) is float
    assert decision == "YES (prediction=1)"
    assert prob == 0.41
    assert threshold == 0.23
    assert raw == SAMPLE_RESPONSE


def test_predict_deposit_rejects_missing_numeric() -> None:
    args = (None, *SAMPLE_ARGS[1:])
    with pytest.raises(gr.Error, match="numeric fields"):
        gui_app.predict_deposit(*args)


def test_predict_deposit_http_error_json_detail(monkeypatch) -> None:
    def fake_post(url: str, json: dict[str, object], timeout: float) -> httpx.Response:
        return httpx.Response(
            422,
            json={"detail": "Invalid age"},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(gui_app.httpx, "post", fake_post)
    with pytest.raises(gr.Error, match="422.*Invalid age"):
        gui_app.predict_deposit(*SAMPLE_ARGS)


def test_predict_deposit_http_error_plain_text(monkeypatch) -> None:
    def fake_post(url: str, json: dict[str, object], timeout: float) -> httpx.Response:
        return httpx.Response(
            500,
            text="Internal error",
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(gui_app.httpx, "post", fake_post)
    with pytest.raises(gr.Error, match="500.*Internal error"):
        gui_app.predict_deposit(*SAMPLE_ARGS)


def test_predict_deposit_connection_error(monkeypatch) -> None:
    def fake_post(url: str, json: dict[str, object], timeout: float) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=httpx.Request("POST", url))

    monkeypatch.setattr(gui_app.httpx, "post", fake_post)
    with pytest.raises(gr.Error, match="Could not reach API"):
        gui_app.predict_deposit(*SAMPLE_ARGS)


def test_build_demo_returns_blocks() -> None:
    demo = gui_app.build_demo()
    assert isinstance(demo, gr.Blocks)
