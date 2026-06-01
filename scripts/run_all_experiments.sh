#!/bin/bash
# Fully automated experiment sweep.
# - Pulls the Triton image if needed
# - For each experiment: sets env vars, force-recreates container, waits for ready, runs benchmark
# - Safe to re-run: skips already-completed experiments (reads benchmark_results/all_results.json)
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
OUTPUT_DIR="$REPO_ROOT/benchmark_results"
TRITON_URL="http://localhost:8000"
DURATION=${DURATION:-300}
RAMP_UP=${RAMP_UP:-30}
PROFILES="chatbot,code_completion,document_summarization,batch_analytics,creative_writing"
INSTANCES=${INSTANCES:-5}
RESTART_TIMEOUT=360

mkdir -p "$OUTPUT_DIR"

# ── helper: wait for Triton ready ──────────────────────────────────────────────
wait_ready() {
    local elapsed=0
    until curl -sf "$TRITON_URL/v2/health/ready" > /dev/null; do
        sleep 5
        elapsed=$((elapsed + 5))
        if [ "$elapsed" -ge "$RESTART_TIMEOUT" ]; then
            echo "ERROR: Triton not ready after ${RESTART_TIMEOUT}s" >&2
            docker compose -f "$REPO_ROOT/docker-compose.yml" logs --tail=50 triton_server >&2
            exit 1
        fi
        echo "  waiting for Triton... (${elapsed}s / ${RESTART_TIMEOUT}s)"
    done
    echo "  Triton ready."
}

# ── helper: check if experiment already done ──────────────────────────────────
is_done() {
    local name="$1"
    if [ ! -f "$OUTPUT_DIR/all_results.json" ]; then return 1; fi
    python3 -c "
import json, sys
with open('$OUTPUT_DIR/all_results.json') as f:
    done = {r['experiment_name'] for r in json.load(f)}
sys.exit(0 if '$name' in done else 1)
" 2>/dev/null
}

# ── pull image if missing ──────────────────────────────────────────────────────
IMAGE="nvcr.io/nvidia/tritonserver:25.01-vllm-python-py3"
if ! docker image inspect "$IMAGE" > /dev/null 2>&1; then
    echo "==> Pulling Triton image (first run, ~18GB)..."
    docker pull "$IMAGE"
fi

# ── load experiments ───────────────────────────────────────────────────────────
EXPERIMENTS_JSON="$REPO_ROOT/configs/experiments.json"
mapfile -t EXP_NAMES < <(python3 -c "
import json
with open('$EXPERIMENTS_JSON') as f:
    for e in json.load(f):
        print(e['name'])
")

echo "==> Experiment sweep: ${#EXP_NAMES[@]} experiments, ${DURATION}s each"
echo "==> Output: $OUTPUT_DIR"

for exp_name in "${EXP_NAMES[@]}"; do
    if is_done "$exp_name"; then
        echo ""
        echo "==> [SKIP] $exp_name (already in all_results.json)"
        continue
    fi

    echo ""
    echo "════════════════════════════════════════════════"
    echo "==> [RUN ] $exp_name"
    echo "════════════════════════════════════════════════"

    # Extract env_overrides and write to a temp env file
    TEMP_ENV=$(mktemp /tmp/triton_exp_XXXXXX.env)
    python3 -c "
import json, sys
with open('$EXPERIMENTS_JSON') as f:
    exps = json.load(f)
match = next((e for e in exps if e['name'] == '$exp_name'), None)
if not match:
    print(f'ERROR: {sys.argv[1]} not found', file=sys.stderr); sys.exit(1)
for k, v in match.get('env_overrides', {}).items():
    print(f'{k}={v}')
" > "$TEMP_ENV"

    echo "  Env overrides:"
    cat "$TEMP_ENV" | sed 's/^/    /'

    # Merge base .env + experiment overrides into a single env file for docker
    MERGED_ENV=$(mktemp /tmp/triton_merged_XXXXXX.env)
    cat "$REPO_ROOT/.env" > "$MERGED_ENV"
    cat "$TEMP_ENV" >> "$MERGED_ENV"

    # Source overrides into shell for docker-compose substitution
    set -a
    # shellcheck disable=SC1090
    source "$MERGED_ENV"
    set +a

    echo "  Recreating container..."
    cd "$REPO_ROOT"
    # Pass the merged env as env-file override
    docker compose --env-file "$MERGED_ENV" up -d --force-recreate triton_server

    echo "  Waiting for model to load..."
    wait_ready

    echo "  Running benchmark..."
    cd "$REPO_ROOT"
    uv run vllm-inference benchmark run-one "$exp_name" \
        --triton-url "$TRITON_URL" \
        --output-dir "$OUTPUT_DIR" \
        --duration "$DURATION" \
        --ramp-up "$RAMP_UP" \
        --profiles "$PROFILES" \
        --instances-per-profile "$INSTANCES" \
        --skip-confirm

    rm -f "$TEMP_ENV" "$MERGED_ENV"
done

echo ""
echo "════════════════════════════════════════════════"
echo "==> All experiments complete. Leaderboard:"
echo "════════════════════════════════════════════════"
cd "$REPO_ROOT"
uv run vllm-inference benchmark compare --output-dir "$OUTPUT_DIR"
