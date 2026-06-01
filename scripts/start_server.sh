#!/bin/bash
set -e

MODEL_ID=""
if [ -f "$(dirname "$0")/../.env" ]; then
    MODEL_ID=$(grep -E '^MODEL_ID=' "$(dirname "$0")/../.env" | cut -d '=' -f2-)
fi
if [ -z "$MODEL_ID" ]; then
    MODEL_ID="google/gemma-3-12b-it"
fi

echo "Loading model: $MODEL_ID"
echo "Starting vLLM Triton Inference Server stack..."
docker compose up -d triton_server

echo "Waiting for Triton to be ready..."
TIMEOUT=300
ELAPSED=0
until curl -sf http://localhost:8000/v2/health/ready; do
    sleep 5
    ELAPSED=$((ELAPSED + 5))
    if [ "$ELAPSED" -ge "$TIMEOUT" ]; then
        echo "Timed out after $TIMEOUT seconds waiting for Triton to be ready."
        exit 1
    fi
    echo "  still waiting... (${ELAPSED}s / ${TIMEOUT}s)"
done

echo "Server ready! Run: uv run vllm-inference monitor  (or  scripts/monitor.sh)"
