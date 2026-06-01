#!/bin/bash
set -e

EXPERIMENT_NAME="$1"

if [ -z "$EXPERIMENT_NAME" ]; then
    echo "Usage: $0 <experiment_name>"
    echo ""
    echo "Available experiments:"
    python3 -c "
import json, sys
with open('$(dirname "$0")/../configs/experiments.json') as f:
    exps = json.load(f)
for e in exps:
    print('  ' + e['name'])
"
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
EXPERIMENTS_JSON="$REPO_ROOT/configs/experiments.json"

echo "==> Loading env_overrides for experiment: $EXPERIMENT_NAME"

# Parse the env_overrides for the named experiment and export each variable
eval "$(python3 -c "
import json, sys

with open('$EXPERIMENTS_JSON') as f:
    experiments = json.load(f)

match = next((e for e in experiments if e['name'] == '$EXPERIMENT_NAME'), None)
if match is None:
    print('echo \"ERROR: experiment \'$EXPERIMENT_NAME\' not found in $EXPERIMENTS_JSON\" >&2', flush=True)
    print('exit 1', flush=True)
    sys.exit(0)

for key, value in match.get('env_overrides', {}).items():
    # Use printf %q equivalent: single-quote the value with escaped single quotes
    safe = value.replace(\"'\", \"'\\\\''\" )
    print(f\"export {key}='{safe}'\")
")"

echo "==> Exported env_overrides:"
python3 -c "
import json
with open('$EXPERIMENTS_JSON') as f:
    experiments = json.load(f)
match = next((e for e in experiments if e['name'] == '$EXPERIMENT_NAME'), None)
if match:
    for k, v in match.get('env_overrides', {}).items():
        print(f'     {k}={v}')
"

echo "==> Recreating triton_server container with new configuration..."
cd "$REPO_ROOT"
docker compose up -d --force-recreate triton_server

echo "==> Waiting for Triton to be ready (timeout: 300s)..."
TIMEOUT=300
ELAPSED=0
until curl -sf http://localhost:8000/v2/health/ready; do
    sleep 5
    ELAPSED=$((ELAPSED + 5))
    if [ "$ELAPSED" -ge "$TIMEOUT" ]; then
        echo "ERROR: Timed out after $TIMEOUT seconds waiting for Triton to be ready."
        exit 1
    fi
    echo "  still waiting... (${ELAPSED}s / ${TIMEOUT}s)"
done

echo "==> Server ready. Running benchmark for experiment: $EXPERIMENT_NAME"
cd "$REPO_ROOT"
uv run vllm-inference benchmark run-one "$EXPERIMENT_NAME" --skip-confirm
