#!/usr/bin/env bash
# =============================================================================
# Health check script
# Used by Docker HEALTHCHECK and external monitoring.
# Exits 0 if service is healthy, 1 otherwise.
# =============================================================================
set -euo pipefail

HOST="${HEALTH_HOST:-localhost}"
PORT="${HEALTH_PORT:-8000}"
URL="http://${HOST}:${PORT}/health"

response=$(curl -sf --max-time 5 "${URL}" 2>/dev/null) || {
    echo "UNHEALTHY: Could not reach ${URL}"
    exit 1
}

status=$(echo "${response}" | python3 -c "import sys, json; print(json.load(sys.stdin).get('status', 'unknown'))" 2>/dev/null || echo "unknown")

case "${status}" in
    healthy)
        echo "HEALTHY: ${URL} → ${status}"
        exit 0
        ;;
    degraded)
        echo "DEGRADED: ${URL} → ${status}"
        exit 0  # Degraded is still serving — exit 0 keeps container alive
        ;;
    *)
        echo "UNHEALTHY: ${URL} → ${status}"
        exit 1
        ;;
esac
