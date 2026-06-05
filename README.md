# AI Inference Service

A centralized, production-grade AI inference platform providing an **OpenAI-compatible API** for self-hosted large language models. Designed to replace direct dependencies on external LLM providers (Groq, OpenAI, Anthropic) across all internal AI applications.

## Architecture

```
                          ┌────────────────────────────────────┐
  Client Applications     │         NGINX (port 80)            │
  (OCR Summarizer /       │  Rate limiting │ SSE proxy         │
   Chatbot / Agents)      └──────────────┬─────────────────────┘
         │                               │
         │ OpenAI SDK                    ▼
         │ base_url=http://             ┌────────────────────────────────────┐
         │ ai-inference-service         │     API Service  (FastAPI)         │
         └─────────────────────────────▶│  Auth │ Queue │ Cache │ Metrics    │
                                        └──────────────┬─────────────────────┘
                                                       │
                                         ┌─────────────┼─────────────┐
                                         ▼             ▼             ▼
                                    ┌─────────┐  ┌─────────┐  ┌──────────────┐
                                    │  Redis  │  │ Circuit │  │  llama.cpp   │
                                    │  Cache  │  │ Breaker │  │  (port 8080) │
                                    └─────────┘  └─────────┘  └──────┬───────┘
                                                                      │
                                                              ┌───────▼───────┐
                                                              │ Qwen3-14B-Q8  │
                                                              │  /models/     │
                                                              └───────────────┘
```

## Quick Start

### 1. Prerequisites

- Docker and Docker Compose v2+
- ~20 GB free disk space (for model)
- ~30 GB RAM available

### 2. Configure

```bash
cp .env.example .env
```

Edit `.env` and set your API keys:

```env
API_KEYS=your-secret-key-here
```

Generate a secure key: `openssl rand -hex 32`

### 3. Start the Service & Auto-Download the Model

You do not need to manually download the model file. The Docker Compose stack includes an automatic `model-downloader` service that will check if the model is present, and if not, automatically download it with a real-time progress bar.

Start the services:
```bash
docker compose up -d
```

To watch the model download progress, speed, and ETA:
```bash
docker compose logs -f model-downloader
```

Once the downloader completes, `llama.cpp` will load the model into memory. You can follow the startup logs with:
```bash
docker compose logs -f api-service
```

### 4. Interactive Testing

You can verify and interact with the service using three different methods:

#### A. Interactive Playground (Web UI)
Navigate to **`http://localhost/test`** in your browser. This built-in web dashboard allows you to:
* Input your API Key (e.g. `my-custom-secure-service-key-2026`, which saves to your browser's local storage).
* Write prompts and test real-time SSE streaming.
* Measure metrics like **TTFT (Time to First Token)**, generation speed, and total response tokens.

#### B. Swagger Documentation
Navigate to **`http://localhost/docs`** to access the OpenAPI Swagger interface. 
* Click the green **Authorize** button at the top-right.
* Paste your API Key (`X-API-Key`) to lock it in.
* Test any endpoint interactively.

#### C. Command Line (cURL)
```bash
# Check health (public)
curl http://localhost/health

# List models (authenticated)
curl -H "X-API-Key: your-secret-key-here" http://localhost/v1/models

# Run an inference (authenticated)
curl -X POST http://localhost/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "X-API-Key: your-secret-key-here" \
  -d '{
    "model": "qwen3-14b",
    "messages": [{"role": "user", "content": "What is 2+2?"}],
    "max_tokens": 100
  }'
```

---

## Client Migration from Groq

**Zero code changes** beyond the constructor:

```python
# Before — Groq
from groq import Groq
client = Groq(api_key=os.environ["GROQ_API_KEY"])

# After — AI Inference Service
from openai import OpenAI
client = OpenAI(
    api_key="your-internal-api-key",
    base_url="http://ai-inference-service/v1"
)

# All existing call patterns work identically:
response = client.chat.completions.create(
    model="qwen3-14b",
    messages=[{"role": "user", "content": "Summarize this..."}],
    max_tokens=200,
)
print(response.choices[0].message.content)

# Streaming also works:
for chunk in client.chat.completions.create(..., stream=True):
    print(chunk.choices[0].delta.content or "", end="")
```

---

## API Reference

### Authentication

All endpoints (except `/health` and `/metrics`) require an API key:

```
X-API-Key: your-api-key
# OR
Authorization: Bearer your-api-key
```

### Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET`  | `/health` | Service health check (no auth) |
| `GET`  | `/metrics` | Prometheus metrics (no auth) |
| `GET`  | `/v1/models` | List available models |
| `POST` | `/v1/chat/completions` | Chat inference (streaming + blocking) |
| `GET`  | `/docs` | Interactive API documentation |

### Chat Completion Request

```json
{
  "model": "qwen3-14b",
  "messages": [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Explain machine learning."}
  ],
  "temperature": 0.7,
  "max_tokens": 500,
  "stream": false,
  "top_p": 1.0,
  "stop": null
}
```

### Health Response

```json
{
  "status": "healthy",
  "components": {
    "api": {"status": "healthy"},
    "llama_backend": {"status": "healthy", "message": "...", "latency_ms": 3.2},
    "circuit_breaker": {"state": "closed", "status": "healthy"},
    "queue": {"active_requests": 2, "waiting_requests": 0}
  }
}
```

### Error Response

```json
{
  "error": {
    "code": "MODEL_BUSY",
    "message": "Inference queue is full. Retry later."
  }
}
```

**Error codes**: `INVALID_REQUEST` | `UNAUTHORIZED` | `MODEL_BUSY` | `MODEL_UNAVAILABLE` | `REQUEST_TIMEOUT` | `INFERENCE_ERROR` | `NOT_FOUND`

---

## Configuration Reference

All configuration is via environment variables (see `.env.example`):

| Variable | Default | Description |
|---|---|---|
| `API_KEYS` | — | Comma-separated valid API keys (required) |
| `AUTH_ENABLED` | `true` | Enable API key authentication |
| `MAX_CONCURRENT_REQUESTS` | `10` | Parallel inference slots |
| `MAX_QUEUE_SIZE` | `100` | Max waiting requests before HTTP 429 |
| `QUEUE_WAIT_TIMEOUT` | `30` | Seconds to wait for a slot before HTTP 429 |
| `REQUEST_TIMEOUT` | `300` | Max inference seconds before timeout |
| `CACHE_ENABLED` | `true` | Enable Redis exact-match cache |
| `CACHE_TTL` | `3600` | Cache TTL in seconds |
| `LOG_LEVEL` | `INFO` | `DEBUG` / `INFO` / `WARNING` / `ERROR` |
| `CIRCUIT_BREAKER_FAILURE_THRESHOLD` | `5` | Failures before circuit opens |
| `CIRCUIT_BREAKER_RECOVERY_TIMEOUT` | `30` | Seconds before recovery probe |
| `LLAMA_CTX_SIZE` | `8192` | Model context window (reduce to `2048` for local dev/laptops) |
| `LLAMA_PARALLEL` | `10` | Concurrency slots in llama.cpp (reduce to `1` for local dev/laptops) |
| `LLAMA_THREADS` | `48` | CPU threads used by llama.cpp (reduce to `4` for local dev/laptops) |

---

## Running Tests

```bash
# Install test dependencies
pip install -r requirements.txt

# Unit tests (no external services required)
pytest tests/unit/ -v

# Integration tests (no external services required — uses mocks)
pytest tests/integration/ -v

# All tests with coverage
pytest --cov=app --cov-report=term-missing

# Load tests (requires running service)
locust -f tests/load/locustfile.py --host http://localhost
```

---

## Prometheus Metrics

Access Prometheus at `http://localhost:9090` after startup.

Key metrics for dashboards:

```promql
# Request rate
rate(inference_requests_total[5m])

# Success rate
rate(inference_requests_total{status="success"}[5m])
/ rate(inference_requests_total[5m])

# Queue depth
inference_queue_size

# p95 latency
histogram_quantile(0.95, rate(inference_request_duration_seconds_bucket[5m]))

# Cache hit rate
rate(inference_cache_hits_total[5m])
/ (rate(inference_cache_hits_total[5m]) + rate(inference_cache_misses_total[5m]))

# Token throughput
rate(inference_tokens_total{token_type="completion"}[5m])
```

---

## Project Structure

```
ai-inference-service/
├── app/
│   ├── main.py                  # FastAPI application factory + lifespan
│   ├── core/
│   │   ├── config.py            # Pydantic settings (all env vars)
│   │   ├── logging.py           # JSON structured logging
│   │   ├── metrics.py           # Prometheus metric definitions
│   │   ├── registry.py          # Model registry (model_registry.yaml)
│   │   └── circuit_breaker.py   # Three-state circuit breaker
│   ├── schemas/
│   │   ├── chat.py              # OpenAI-compatible request/response schemas
│   │   ├── models.py            # /v1/models response schema
│   │   └── errors.py            # Standardized error envelope
│   ├── adapters/
│   │   ├── base.py              # BaseInferenceAdapter (ABC)
│   │   └── llama_cpp.py         # llama-server HTTP adapter
│   ├── services/
│   │   ├── queue_service.py     # Async semaphore-based queue
│   │   ├── cache_service.py     # Redis exact-match cache
│   │   └── llm_service.py       # Orchestration (cache→queue→breaker→adapter)
│   ├── middleware/
│   │   ├── auth.py              # API key authentication (pure ASGI)
│   │   └── request_context.py   # Correlation ID + access logging (pure ASGI)
│   ├── ui/
│   │   └── playground.html      # Interactive UI playground
│   └── api/v1/endpoints/
│       ├── chat.py              # POST /v1/chat/completions
│       ├── models.py            # GET /v1/models
│       └── health.py            # GET /health
├── tests/
│   ├── unit/                    # Schema, queue, circuit breaker tests
│   ├── integration/             # Full HTTP stack tests (mocked services)
│   └── load/locustfile.py       # Locust load scenarios
├── docker/api.Dockerfile        # Multi-stage API container
├── nginx/nginx.conf             # Reverse proxy + SSE config
├── prometheus/prometheus.yml    # Scrape config
├── scripts/
│   ├── download_model.sh        # One-time model download
│   ├── healthcheck.sh           # External health probe script
│   └── test_stream.py           # CLI test script for response streaming
├── model_registry.yaml          # Model configuration (add models here)
├── docker-compose.yml           # Full stack orchestration
└── .env.example                 # Configuration template
```

---

## Future Roadmap

| Version | Feature |
|---|---|
| **V1** (current) | Single model, CPU-only, Docker Compose |
| **V2** | Model hot reload (blue/green), Admin API |
| **V3** | Multi-model routing (model per use case) |
| **V4** | GPU + vLLM adapter, 10–20× throughput |
| **V5** | Horizontal scaling, multi-node |

---

## Architecture Decision Records

| ADR | Decision | Rationale |
|---|---|---|
| ADR-001 | llama.cpp over vLLM | vLLM requires CUDA; llama.cpp is the production CPU inference engine |
| ADR-002 | Qwen3-14B-Q8 | Best quality/RAM ratio within 45GB hardware constraint |
| ADR-003 | OpenAI-compatible API | Zero-code client migration from Groq |
| ADR-004 | Docker Compose over Kubernetes | Simpler ops for single-server deployment |
| ADR-005 | Adapter Pattern | Engine swappable without API contract changes |
| ADR-006 | Single active model | Multi-model in V3; V1 complexity kept minimal |
| ADR-007 | Pure ASGI middleware | BaseHTTPMiddleware buffers streaming responses; pure ASGI doesn't |
| ADR-008 | asyncio.Semaphore queue | Correct for CPU-bound single-backend; avoids thread-safety complexity |
