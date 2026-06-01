#!/bin/bash
set -e
CONCURRENCY=${1:-32}
RATE=${2:-10}
REQUESTS=${3:-500}
echo "Running load test: concurrency=$CONCURRENCY, rate=$RATE req/s, $REQUESTS requests"
uv run vllm-inference load-test --concurrency $CONCURRENCY --request-rate $RATE --max-requests $REQUESTS
