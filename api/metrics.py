"""Prometheus metrics definitions for the Bank Marketing API."""

from prometheus_client import Counter, Histogram

REQUEST_LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0)
PROBABILITY_BUCKETS = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0)

REQUESTS_TOTAL = Counter(
    "bank_requests_total",
    "Total HTTP requests handled by the API.",
    labelnames=("endpoint", "status"),
)

REQUEST_LATENCY_SECONDS = Histogram(
    "bank_request_latency_seconds",
    "HTTP request latency in seconds.",
    labelnames=("endpoint",),
    buckets=REQUEST_LATENCY_BUCKETS,
)

PREDICTIONS_TOTAL = Counter(
    "bank_predictions_total",
    "Total predictions produced by label and model version.",
    labelnames=("label", "model_version"),
)

PREDICTED_PROBABILITY = Histogram(
    "bank_predicted_probability",
    "Distribution of calibrated predicted probabilities.",
    labelnames=("model_version",),
    buckets=PROBABILITY_BUCKETS,
)
