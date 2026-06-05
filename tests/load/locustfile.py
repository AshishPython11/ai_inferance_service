"""
Locust Load Test — AI Inference Service

Usage:
    # Interactive web UI (open http://localhost:8089 in browser):
    locust -f tests/load/locustfile.py --host http://localhost:80

    # Headless run (CI):
    locust -f tests/load/locustfile.py \
        --host http://localhost:80 \
        --headless \
        --users 10 \
        --spawn-rate 2 \
        --run-time 60s \
        --csv results/load_test

Scenarios defined:
    InferenceUser: mixed workload (short completions, medium, health, models)

Planned concurrency scenarios:
    --users 1    baseline
    --users 5    light load
    --users 10   target concurrency (production steady state)
    --users 20   stress test
    --users 50   overload / 429 saturation test

Set API_KEY env var to your test API key if AUTH_ENABLED=true.
"""
from __future__ import annotations

import json
import os
import random

from locust import HttpUser, between, events, task

# ── Configuration ─────────────────────────────────────────────────────────────

# Set this to a valid API key if AUTH_ENABLED=true on the target service
API_KEY = os.getenv("API_KEY", "load-test-key")

AUTH_HEADERS = {"X-API-Key": API_KEY}

# Representative prompts for summarization / chatbot use cases
SHORT_PROMPTS = [
    "Summarize: Artificial intelligence is transforming how businesses operate.",
    "What are the key benefits of microservices architecture?",
    "Explain load balancing in distributed systems in one sentence.",
    "What is the difference between REST and GraphQL?",
    "Define: latency vs throughput in a web service context.",
]

MEDIUM_PROMPTS = [
    "Write a brief introduction to Python async programming. Cover the event loop, coroutines, and when to use asyncio.",
    "Explain the CAP theorem in distributed databases with a concrete example.",
    "What are the trade-offs between CPU-only and GPU inference for large language models?",
    "Describe the circuit breaker pattern and when it should be used in a microservices architecture.",
]


# ── User classes ──────────────────────────────────────────────────────────────

class InferenceUser(HttpUser):
    """
    Simulates a mixed workload of AI application clients.

    Task weights:
        50% short completions  (< 100 tokens)
        20% medium completions (< 300 tokens)
        20% health checks      (fast, no auth)
        10% model listing      (fast)
    """
    wait_time = between(1, 5)  # Seconds between requests per user

    @task(5)
    def short_chat_completion(self):
        """Short summarization-style request — most common workload."""
        payload = {
            "model": "qwen3-14b",
            "messages": [{"role": "user", "content": random.choice(SHORT_PROMPTS)}],
            "max_tokens": 100,
            "temperature": 0.7,
            "stream": False,
        }
        with self.client.post(
            "/v1/chat/completions",
            json=payload,
            headers=AUTH_HEADERS,
            catch_response=True,
            timeout=120,
        ) as resp:
            if resp.status_code == 200:
                resp.success()
            elif resp.status_code == 429:
                # Expected under load — don't count as failure
                resp.success()
            else:
                resp.failure(f"Unexpected status {resp.status_code}: {resp.text[:200]}")

    @task(2)
    def medium_chat_completion(self):
        """Medium explanation-style request."""
        payload = {
            "model": "qwen3-14b",
            "messages": [
                {"role": "system", "content": "You are a helpful technical assistant."},
                {"role": "user", "content": random.choice(MEDIUM_PROMPTS)},
            ],
            "max_tokens": 300,
            "temperature": 0.8,
        }
        with self.client.post(
            "/v1/chat/completions",
            json=payload,
            headers=AUTH_HEADERS,
            catch_response=True,
            timeout=180,
        ) as resp:
            if resp.status_code in (200, 429):
                resp.success()
            else:
                resp.failure(f"Unexpected status {resp.status_code}")

    @task(2)
    def health_check(self):
        """Health endpoint — no auth required, should always be fast."""
        with self.client.get("/health", catch_response=True) as resp:
            if resp.status_code in (200, 206):
                resp.success()
            else:
                resp.failure(f"Health check failed: {resp.status_code}")

    @task(1)
    def list_models(self):
        """Model listing — fast metadata request."""
        with self.client.get(
            "/v1/models", headers=AUTH_HEADERS, catch_response=True
        ) as resp:
            if resp.status_code == 200:
                resp.success()
            else:
                resp.failure(f"Models listing failed: {resp.status_code}")


class SummarizationUser(HttpUser):
    """
    Simulates a summarization service (high repetition, cache-friendly).
    Uses the same 3 prompts repeatedly to exercise the Redis cache.
    """
    wait_time = between(0.5, 2)

    FIXED_PROMPTS = [
        "Summarize this report: Q3 revenue increased by 15% driven by AI product adoption.",
        "Summarize: The system processed 10,000 requests per second with 99.9% uptime.",
        "Key points: Transformer models outperform LSTM on sequence tasks.",
    ]

    @task
    def cached_summarization(self):
        payload = {
            "model": "qwen3-14b",
            "messages": [{"role": "user", "content": random.choice(self.FIXED_PROMPTS)}],
            "max_tokens": 80,
            "temperature": 0.0,  # Deterministic = best cache hit rate
        }
        with self.client.post(
            "/v1/chat/completions",
            json=payload,
            headers=AUTH_HEADERS,
            catch_response=True,
            timeout=60,
        ) as resp:
            if resp.status_code in (200, 429):
                resp.success()
            else:
                resp.failure(f"Unexpected status {resp.status_code}")


# ── Event hooks ───────────────────────────────────────────────────────────────

@events.test_start.add_listener
def on_test_start(environment, **kwargs):
    print(f"\n{'='*60}")
    print(f"  AI Inference Service Load Test")
    print(f"  Target: {environment.host}")
    print(f"  API Key: {'SET' if API_KEY != 'load-test-key' else 'DEFAULT (check AUTH_ENABLED)'}")
    print(f"{'='*60}\n")


@events.test_stop.add_listener
def on_test_stop(environment, **kwargs):
    stats = environment.stats.total
    print(f"\n{'='*60}")
    print(f"  Load Test Complete")
    print(f"  Total Requests:  {stats.num_requests}")
    print(f"  Failures:        {stats.num_failures}")
    print(f"  Avg Latency:     {stats.avg_response_time:.0f}ms")
    print(f"  95th percentile: {stats.get_response_time_percentile(0.95):.0f}ms")
    print(f"{'='*60}\n")
