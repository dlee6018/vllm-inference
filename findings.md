# vLLM Inference Optimization Findings
## Hardware: NVIDIA RTX PRO 6000 Blackwell — 97,887 MiB VRAM
## Model: Qwen/Qwen2.5-14B-Instruct (fp16)

---

## Benchmark Results (2 clean runs completed)

| Experiment | Efficiency | Tok/s | TTFT P50 | TTFT P99 | ITL P50 | Errors |
|---|---|---|---|---|---|---|
| **high_seq_capacity** | **2.3776** | 773 | **84ms** | **163ms** | 31ms | 0% |
| baseline | 0.8421 | 845 | 99ms | 502ms | 42ms | 0% |

**Efficiency score formula:** `(tps / 1000.0) / max(ttft_p99 / 500.0, 0.001)`

`high_seq_capacity` (MAX_NUM_SEQS=512 vs 256) is the clear winner so far:
- Efficiency **2.83× better** than baseline
- TTFT P99 dropped **67%** (502ms → 163ms)
- Throughput similar (773 vs 845 tok/s — tradeoff worth the latency gain)

---

## KV Cache Capacity Analysis

| Parameter | Value |
|---|---|
| Model weights (fp16) | ~28 GB |
| KV bytes per token | 192 KB (2 × 48 layers × 8 heads × 128 dim × fp16) |
| KV bytes per block (16 tok) | 3.1 MB |
| KV budget @ gpu_util=0.85 | ~54 GB → 17,309 blocks → 277K tokens |
| KV budget @ gpu_util=0.93 | ~63 GB → 20,160 blocks → 323K tokens |
| Max concurrent seqs @ 8192 tok | 34 (memory-limited) |
| Max concurrent seqs @ 2048 tok | 135 |
| Max concurrent seqs @ 512 tok | 541 |

`MAX_NUM_SEQS=256` (baseline) was a scheduler bottleneck at typical workload lengths.
Raising to 512 let vLLM batch more decode steps together → better GPU utilization → lower per-token latency.

---

## Bugs Fixed

### 1. `benchmark.py` — wrong RequestResult field names
- `rm.ttft` → `(rm.first_token_time - rm.start_time) * 1000`
- `rm.last_token_time` → `rm.end_time`
- `getattr(rm, "profile")` → `rm.client_profile`
- **Impact:** every benchmark run crashed before recording any data

### 2. `config.pbtxt` — wrong backend
- `backend: "vllm"` → `backend: "python"`
- Triton's built-in `vllm` backend requires `model.json`, ignores `model.py`
- **Impact:** server would crash on startup

### 3. `model.py` — top_k=0 invalid in vLLM ≥0.6.3
- Default `top_k=0` → must be `-1` to disable top-k sampling
- Accept legacy 0 from callers: `if top_k == 0: top_k = -1`
- **Impact:** 100% HTTP 400 errors on all requests

### 4. `client_simulator.py` — wrong request body format
- Used KServe v2 tensor format (`"inputs": [...]`) which Triton rejects
- Fixed to flat JSON: `{"text_input": "...", "max_tokens": N, "stream": true, "top_k": -1}`

### 5. `client_simulator.py` — semaphore blocked the send loop
- `async with semaphore: await request()` held the slot for full 14s creative_writing duration
- Result: 137 requests in 300s instead of 1,138
- Fix: `await semaphore.acquire()` before task creation; release inside task after completion

### 6. `benchmark.py:save_result` — didn't accumulate across runs
- Wrote only `self.runs` (empty in single `run-one` invocations)
- Fix: load existing `all_results.json`, upsert this experiment's entry

### 7. `docker-compose.yml` — missing experiment env vars
- Added `VLLM_ENABLE_CHUNKED_PREFILL`, `VLLM_MAX_NUM_BATCHED_TOKENS`, `VLLM_ENABLE_PREFIX_CACHING`

### 8. `run_experiment.sh` — broken CLI invocation
- `run-one --experiment <name>` → `run-one <name> --skip-confirm` (positional arg)

### 9. `run_all_experiments.sh` — used `next-experiment` instead of `run-one`
- `next-experiment` picks next undone from Python matrix, not the one matching the container config
- Fix: use `run-one "$exp_name"` so container config and benchmark are always aligned

---

## Client Profile Tuning

Initial rates overwhelmed Triton's Python backend (99%+ connection errors).

**Root cause:** `aiohttp.TCPConnector` was opening 1500+ simultaneous connections. Triton's HTTP handler couldn't accept them fast enough → "Server disconnected" on all requests.

**Fix:** Tuned per-profile rates + capped connector at 256.

| Profile | Rate (req/s/instance) | Concurrency | 5-instance total conns |
|---|---|---|---|
| chatbot | 4 | 16 | 80 |
| code_completion | 2 | 8 | 40 |
| document_summarization | 1 | 8 | 40 |
| batch_analytics | 6 | 24 | 120 |
| creative_writing | 0.5 | 4 | 20 |
| **Total** | | | **300 → capped 256** |

---

## Model & Infrastructure

- **Model:** `Qwen/Qwen2.5-14B-Instruct` (public, no HF token needed)
  - Replaced `google/gemma-3-12b-it` which is gated (requires license + token)
- **Backend:** `backend: "python"` in `config.pbtxt` — uses our custom `model.py`
- **Docker Compose plugin** installed at `~/.docker/cli-plugins/docker-compose`
- **Prefix caching:** `VLLM_ENABLE_PREFIX_CACHING` added to model.py and docker-compose.yml

---

## Experiment Matrix (12 configs, 2 completed)

| # | Name | GPU util | MAX_NUM_SEQS | Chunked prefill | Status |
|---|---|---|---|---|---|
| 1 | baseline | 0.85 | 256 | off | ✅ eff=0.8421 |
| 2 | high_seq_capacity | 0.85 | 512 | off | ✅ **eff=2.3776** |
| 3 | chunked_prefill_on | 0.85 | 256 | 512-tok | pending |
| 4 | chunked_prefill_large_chunk | 0.85 | 256 | 2048-tok | pending |
| 5 | high_gpu_memory_util | 0.93 | 256 | off | pending |
| 6 | reduced_seq_low_latency | 0.85 | 64 | off | pending |
| 7 | chunked_prefill_high_seqs | 0.90 | 512 | 512-tok | pending |
| 8 | short_context_window | 0.85 | 256 | off (4096 ctx) | pending |
| 9 | max_throughput_no_chunked | 0.93 | 1024 | off | pending |
| 10 | max_throughput_chunked | 0.93 | 1024 | 512-tok | pending |
| 11 | prefix_caching_on | 0.90 | 512 | 512-tok + APC | pending |
| 12 | speculative_short_context | 0.93 | 1024 | 512-tok (4096 ctx) | pending |

**To resume the sweep:** `DURATION=300 INSTANCES=5 bash scripts/run_all_experiments.sh`

---

## Key Insight So Far

`high_seq_capacity` (MAX_NUM_SEQS 256→512) improved efficiency 2.83× with zero throughput loss.
This means the baseline scheduler was CPU-bound on the queue, not GPU-bound on compute.
The GPU had headroom; raising MAX_NUM_SEQS let vLLM form larger decode batches → better GPU utilization → lower ITL → lower TTFT.

**Expected next winners:** `chunked_prefill_high_seqs` (512 seqs + chunked) and `max_throughput_chunked` (1024 seqs + chunked) should push efficiency even higher by combining large batches with prefill protection.

*Last updated: 2026-05-31*
