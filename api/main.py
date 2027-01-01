"""FastAPI application serving Bank Marketing predictions, explanations, and metrics."""

import os
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from starlette.concurrency import run_in_threadpool

from api.metrics import (
    PREDICTED_PROBABILITY,
    PREDICTIONS_TOTAL,
    REQUEST_LATENCY_SECONDS,
    REQUESTS_TOTAL,
)
from mylib.predictor import Predictor
from mylib.schema import (
    CONTRACT_VERSION,
    ClientFeatures,
    ExplainRequest,
    ExplanationOut,
    HealthOut,
    PredictionOut,
)

APP_VERSION = f"0.1.0-contract-{CONTRACT_VERSION}"
EXCLUDED_METRIC_PATHS = {"/metrics"}


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    """Load the Predictor once on startup and release it on shutdown."""
    model_dir = os.getenv("MODEL_DIR", "models")
    application.state.predictor = Predictor(model_dir=model_dir)
    yield
    application.state.predictor = None


app = FastAPI(
    title="Bank Marketing MLOps API",
    version=APP_VERSION,
    lifespan=lifespan,
)


def _get_predictor(request: Request) -> Predictor:
    predictor: Predictor | None = getattr(request.app.state, "predictor", None)
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model predictor is not initialized.")
    return predictor


@app.middleware("http")
async def track_metrics(
    request: Request,
    call_next: Callable[[Request], Awaitable[Response]],
) -> Response:
    """Record request count and latency using route templates to bound cardinality."""
    if request.url.path in EXCLUDED_METRIC_PATHS:
        return await call_next(request)

    start = time.perf_counter()
    status_code = "500"
    try:
        response = await call_next(request)
        status_code = str(response.status_code)
        return response
    finally:
        elapsed = time.perf_counter() - start
        route = request.scope.get("route")
        endpoint = getattr(route, "path", "unmatched")
        REQUESTS_TOTAL.labels(endpoint=endpoint, status=status_code).inc()
        REQUEST_LATENCY_SECONDS.labels(endpoint=endpoint).observe(elapsed)


@app.get("/health", response_model=HealthOut)
async def health(request: Request) -> HealthOut:
    """Return service health status and loaded model metadata."""
    predictor = _get_predictor(request)
    return HealthOut(
        status="ok",
        model_version=predictor.model_version,
        threshold=predictor.threshold,
    )


@app.post("/predict", response_model=PredictionOut)
async def predict_endpoint(request: Request, payload: ClientFeatures) -> PredictionOut:
    """Predict term deposit subscription probability and binary decision."""
    predictor = _get_predictor(request)
    results = await run_in_threadpool(predictor.predict, [payload.model_dump()])
    result = results[0]

    PREDICTIONS_TOTAL.labels(
        label=result["label"],
        model_version=result["model_version"],
    ).inc()
    PREDICTED_PROBABILITY.labels(model_version=result["model_version"]).observe(
        result["probability"]
    )
    return PredictionOut(**result)


@app.post("/explain", response_model=ExplanationOut)
async def explain_endpoint(request: Request, payload: ExplainRequest) -> ExplanationOut:
    """Return top-k Tree SHAP contributions in log-odds for a single client."""
    predictor = _get_predictor(request)
    record = payload.model_dump(exclude={"top_k"})
    try:
        explanation = await run_in_threadpool(predictor.explain, record, payload.top_k)
    except NotImplementedError as exc:
        raise HTTPException(status_code=501, detail=str(exc)) from exc
    return ExplanationOut(**explanation)


@app.get("/metrics")
async def metrics() -> Response:
    """Expose Prometheus metrics in text exposition format."""
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
