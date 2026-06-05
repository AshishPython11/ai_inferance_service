#!/usr/bin/env bash
# =============================================================================
# Download Qwen3-14B-Q8 model from Hugging Face
# Run this once before starting the service.
#
# Usage:
#   chmod +x scripts/download_model.sh
#   ./scripts/download_model.sh
#
# Requirements: curl (or huggingface-cli)
# =============================================================================
set -euo pipefail

MODEL_DIR="${MODEL_DIR:-./models}"
MODEL_FILE="qwen3-14b-q8.gguf"
MODEL_DEST="${MODEL_DIR}/${MODEL_FILE}"

# Hugging Face direct download URL
# Source: https://huggingface.co/Qwen/Qwen3-14B-GGUF
MODEL_URL="https://huggingface.co/Qwen/Qwen3-14B-GGUF/resolve/main/Qwen3-14B-Q8_0.gguf"

echo "=================================================="
echo "  AI Inference Service — Model Downloader"
echo "=================================================="
echo "  Model:       Qwen3-14B-Q8_0 (GGUF)"
echo "  Destination: ${MODEL_DEST}"
echo ""

# Create models directory if it doesn't exist
mkdir -p "${MODEL_DIR}"

# Skip if already downloaded
if [ -f "${MODEL_DEST}" ]; then
    echo "✓ Model already exists at ${MODEL_DEST}"
    echo "  Size: $(du -sh "${MODEL_DEST}" | cut -f1)"
    exit 0
fi

echo "Downloading model... (this is ~15GB, may take a while)"
echo "URL: ${MODEL_URL}"
echo ""

# Try huggingface-cli first (better resume support), fall back to curl
if command -v huggingface-cli &>/dev/null; then
    huggingface-cli download Qwen/Qwen3-14B-GGUF Qwen3-14B-Q8_0.gguf \
        --local-dir "${MODEL_DIR}" \
        --local-dir-use-symlinks False
else
    curl \
        --location \
        --continue-at - \
        --output "${MODEL_DEST}" \
        --progress-bar \
        "${MODEL_URL}"
fi

echo ""
echo "=================================================="
echo "✓ Download complete!"
echo "  File: ${MODEL_DEST}"
echo "  Size: $(du -sh "${MODEL_DEST}" | cut -f1)"
echo ""
echo "Next step: docker compose up -d"
echo "=================================================="
