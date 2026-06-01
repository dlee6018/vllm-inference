#!/bin/bash
# Run the next unfinished experiment, then show the current leaderboard.
# Safe to call repeatedly -- auto-detects where we left off.
set -e

TRITON_URL=${1:-http://localhost:8000}
OUTPUT_DIR=${2:-./benchmark_results}

uv run vllm-inference benchmark next-experiment \
  --triton-url "$TRITON_URL" \
  --output-dir "$OUTPUT_DIR" \
  --duration 120 \
  --profiles chatbot,code_completion,document_summarization,batch_analytics,creative_writing \
  --instances-per-profile 2 \
  --skip-confirm

echo ""
echo "=== Current leaderboard ==="
uv run vllm-inference benchmark compare --output-dir "$OUTPUT_DIR" 2>/dev/null || true
