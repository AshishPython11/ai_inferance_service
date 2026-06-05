# ─────────────────────────────────────────────────────────────────────────────
# AI Inference Service — API Service Dockerfile
# Multi-stage build: slim runtime image, no build tools in production
# ─────────────────────────────────────────────────────────────────────────────

# ── Stage 1: dependency installation ─────────────────────────────────────────
FROM python:3.12-slim AS builder

WORKDIR /build

# Install build tools for any compiled wheels (e.g. cryptography)
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt


# ── Stage 2: production runtime ───────────────────────────────────────────────
FROM python:3.12-slim AS runtime

# Metadata
LABEL org.opencontainers.image.title="AI Inference Service"
LABEL org.opencontainers.image.description="OpenAI-compatible LLM inference API"

# Create a non-root user for security
RUN useradd --system --shell /usr/sbin/nologin --uid 1001 appuser

WORKDIR /app

# Install curl for health checks
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy installed packages from builder
COPY --from=builder /install /usr/local

# Copy application source
COPY app/ ./app/
COPY model_registry.yaml .

# Ensure the app runs as non-root
RUN chown -R appuser:appuser /app
USER appuser

# Expose the API port
EXPOSE 8000

# Health check (Docker-level, before orchestrator health checks)
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=5 \
    CMD curl -sf http://localhost:8000/health || exit 1

# Use uvicorn with a single worker (CPU-bound inference doesn't benefit from multiple workers)
# Graceful shutdown timeout matches our REQUEST_TIMEOUT
CMD ["uvicorn", "app.main:app", \
     "--host", "0.0.0.0", \
     "--port", "8000", \
     "--workers", "1", \
     "--timeout-graceful-shutdown", "300"]
