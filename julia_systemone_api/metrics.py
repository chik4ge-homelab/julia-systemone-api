"""Prometheus metrics for SystemOne inference requests."""

from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Gauge, Histogram, generate_latest
from fastapi.responses import Response

REGISTRY = CollectorRegistry()
REQUESTS = Counter(
    "julia_systemone_requests_total", "Completed SystemOne requests", ["status"], registry=REGISTRY
)
IN_PROGRESS = Gauge(
    "julia_systemone_requests_in_progress", "SystemOne requests currently in progress", registry=REGISTRY
)
DURATION = Histogram(
    "julia_systemone_request_duration_seconds", "SystemOne request duration",
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60), registry=REGISTRY,
)
INFERENCE = Histogram(
    "julia_systemone_inference_duration_seconds", "SystemOne inference duration",
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60), registry=REGISTRY,
)
QUESTIONS = Histogram(
    "julia_systemone_questions_per_request", "Questions per SystemOne request",
    buckets=(1, 2, 4, 8, 16, 32, 64, 128), registry=REGISTRY,
)

# Initialize status counters so the first request contributes to rate calculations.
for status in ("200", "400", "422", "500", "503"):
    REQUESTS.labels(status=status)


def response() -> Response:
    return Response(generate_latest(REGISTRY), headers={"Content-Type": CONTENT_TYPE_LATEST})


def record_request(status: int, elapsed: float, inference_ms: float | None, questions: int) -> None:
    REQUESTS.labels(status=str(status)).inc()
    DURATION.observe(elapsed)
    if inference_ms is not None:
        INFERENCE.observe(inference_ms / 1000)
    if questions > 0:
        QUESTIONS.observe(questions)
