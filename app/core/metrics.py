"""
Prometheus metrics definitions.

All metrics are module-level singletons registered with the default
Prometheus registry. They are exposed via GET /metrics in Prometheus
text exposition format.
"""
from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

# ── Request counters ──────────────────────────────────────────────────────────

INFERENCE_REQUESTS_TOTAL = Counter(
    name="inference_requests_total",
    documentation="Total inference requests, labelled by model and terminal status.",
    labelnames=["model", "status"],
    # status values: success | error | timeout | queue_full
)

# ── Active workload gauges ────────────────────────────────────────────────────

INFERENCE_ACTIVE_REQUESTS = Gauge(
    name="inference_active_requests",
    documentation="Number of requests currently being processed by the inference backend.",
)

INFERENCE_QUEUE_SIZE = Gauge(
    name="inference_queue_size",
    documentation="Number of requests waiting in queue for a free inference slot.",
)

# ── Latency histograms ────────────────────────────────────────────────────────

INFERENCE_REQUEST_DURATION_SECONDS = Histogram(
    name="inference_request_duration_seconds",
    documentation="End-to-end request duration in seconds (wall clock, including queue wait).",
    labelnames=["model"],
    buckets=[0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0],
)

# ── Token counters ────────────────────────────────────────────────────────────

INFERENCE_TOKENS_TOTAL = Counter(
    name="inference_tokens_total",
    documentation="Total tokens processed, split by prompt and completion.",
    labelnames=["model", "token_type"],
    # token_type: prompt | completion
)

# ── Cache counters ────────────────────────────────────────────────────────────

INFERENCE_CACHE_HITS_TOTAL = Counter(
    name="inference_cache_hits_total",
    documentation="Total requests served from the exact-match Redis cache.",
    labelnames=["model"],
)

INFERENCE_CACHE_MISSES_TOTAL = Counter(
    name="inference_cache_misses_total",
    documentation="Total requests that required live inference (cache miss).",
    labelnames=["model"],
)

# ── Circuit breaker ───────────────────────────────────────────────────────────

CIRCUIT_BREAKER_STATE = Gauge(
    name="inference_circuit_breaker_state",
    documentation="Circuit breaker state per backend: 0=closed (healthy), 1=open (failing), 2=half_open (probing).",
    labelnames=["backend"],
)
