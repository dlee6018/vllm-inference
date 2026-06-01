
export const meta = {
  name: 'vllm-inference-engine',
  description: 'Build full vLLM + Triton inference engine with load generator and observability',
  phases: [
    { title: 'Scaffold', detail: 'Project structure, dependencies, Docker orchestration' },
    { title: 'Triton Backend', detail: 'Model repo layout, config.pbtxt, vLLM model.py' },
    { title: 'Load Generator', detail: 'Async variable-length traffic simulator with TTFT/ITL measurement' },
    { title: 'Observability', detail: 'Prometheus config, Grafana dashboard, metrics collector' },
    { title: 'Entrypoint & Docs', detail: 'main.py CLI, scripts, README' },
  ],
}

phase('Scaffold')

const [scaffold, dockerCompose] = await parallel([
  () => agent(`Write the updated pyproject.toml for the project at /home/ec2-user/vllm-inference/.

The project name is "vllm-inference". It needs these dependencies:
- aiohttp>=3.9
- aiofiles>=23.0
- numpy>=1.26
- prometheus-client>=0.20
- rich>=13.0  (for CLI dashboard)
- tritonclient[all]>=2.43  (Triton HTTP/gRPC client)
- transformers>=4.40  (tokenizer for token counting)
- click>=8.1  (CLI)
- pyyaml>=6.0

Python >=3.12. Include a [project.scripts] entry: vllm-inference = "vllm_inference.cli:main"

Write the complete pyproject.toml to /home/ec2-user/vllm-inference/pyproject.toml.
Also create the package directory /home/ec2-user/vllm-inference/vllm_inference/__init__.py with just a version string: __version__ = "0.1.0"

Return "DONE" when files are written.`, {label: 'pyproject + package init', phase: 'Scaffold'}),

  () => agent(`Write a docker-compose.yml for a vLLM + Triton Inference Server stack at /home/ec2-user/vllm-inference/docker-compose.yml.

The stack has these services:

1. triton_server:
   - image: nvcr.io/nvidia/tritonserver:25.01-vllm-python-py3
   - ports: "8000:8000" (HTTP), "8001:8001" (gRPC), "8002:8002" (metrics)
   - volumes: ./triton_model_repo:/models
   - command: tritonserver --model-repository=/models --log-verbose=1
   - deploy.resources.reservations.devices: driver=nvidia, count=1, capabilities=[gpu]
   - environment:
     - CUDA_VISIBLE_DEVICES=0
   - healthcheck: curl -sf http://localhost:8000/v2/health/ready
   - restart: unless-stopped

2. prometheus:
   - image: prom/prometheus:v2.51.0
   - ports: "9090:9090"
   - volumes: ./observability/prometheus.yml:/etc/prometheus/prometheus.yml:ro
   - depends_on: triton_server
   - restart: unless-stopped

3. grafana:
   - image: grafana/grafana:10.4.0
   - ports: "3000:3000"
   - environment: GF_SECURITY_ADMIN_PASSWORD=admin, GF_USERS_ALLOW_SIGN_UP=false
   - volumes:
     - ./observability/grafana/provisioning:/etc/grafana/provisioning:ro
     - ./observability/grafana/dashboards:/var/lib/grafana/dashboards:ro
   - depends_on: prometheus
   - restart: unless-stopped

Write the complete docker-compose.yml. Return "DONE".`, {label: 'docker-compose.yml', phase: 'Scaffold'}),
])

phase('Triton Backend')

const [tritonConfig, tritonModel] = await parallel([
  () => agent(`Write the Triton model config at /home/ec2-user/vllm-inference/triton_model_repo/vllm_model/config.pbtxt.

First create the directory: triton_model_repo/vllm_model/1/ (create an empty placeholder at triton_model_repo/vllm_model/1/.gitkeep too).

The config.pbtxt should configure a vLLM backend with decoupled transaction mode:

name: "vllm_model"
backend: "vllm"
max_batch_size: 0  (delegate to vLLM)

inputs:
- text_input: TYPE_STRING, dims [-1]
- stream: TYPE_BOOL, dims [1], optional
- sampling_parameters: TYPE_STRING, dims [1], optional
- exclude_input_in_output: TYPE_BOOL, dims [1], optional

outputs:
- text_output: TYPE_STRING, dims [-1]

model_transaction_policy: { decoupled: true }

instance_group: [{ kind: KIND_MODEL, count: 1 }]

Write the complete config.pbtxt with proper protobuf text format syntax. The decoupled mode is critical for streaming. Return "DONE".`, {label: 'config.pbtxt', phase: 'Triton Backend'}),

  () => agent(`Write the vLLM backend model script at /home/ec2-user/vllm-inference/triton_model_repo/vllm_model/1/model.py.

This is the Python backend that Triton loads to execute vLLM inference. It must:

1. Import: triton_python_backend_utils as pb_utils, vllm (AsyncLLMEngine, SamplingParams, AsyncEngineArgs), asyncio, json, threading, numpy as np

2. Class TritonPythonModel with methods:

initialize(self, args):
  - Parse model config from args["model_config"]
  - Build AsyncEngineArgs:
    model = os.environ.get("MODEL_ID", "google/gemma-3-12b-it")
    tokenizer = same as model
    dtype = "float16"
    gpu_memory_utilization = float(os.environ.get("GPU_MEMORY_UTIL", "0.85"))
    max_model_len = int(os.environ.get("MAX_MODEL_LEN", "8192"))
    enforce_eager = False
    disable_log_requests = False
    max_num_seqs = int(os.environ.get("MAX_NUM_SEQS", "256"))
  - Create self.engine = AsyncLLMEngine.from_engine_args(engine_args)
  - Start asyncio event loop in background thread: self.loop = asyncio.new_event_loop(); threading.Thread(target=self.loop.run_forever, daemon=True).start()

execute(self, requests):
  - For each request in requests:
    - Extract text_input (bytes -> decode utf-8)
    - Extract stream flag (default True)
    - Extract sampling_parameters JSON string (default "{}")
    - Parse sampling_parameters dict, build SamplingParams (temperature, top_p, max_tokens, etc.)
    - Generate unique request_id = str(uuid.uuid4())
    - If stream=True: use decoupled response sender
      - response_sender = request.get_response_sender()
      - Schedule async generator: asyncio.run_coroutine_threadsafe(self._stream_response(request_id, prompt, sampling_params, response_sender), self.loop)
    - If stream=False: collect all tokens, send single response
  - Return None (decoupled mode)

async _stream_response(self, request_id, prompt, sampling_params, response_sender):
  - async for output in self.engine.generate(prompt, sampling_params, request_id):
    - text_outputs = [output.outputs[0].text]
    - out_tensor = pb_utils.Tensor("text_output", np.array(text_outputs, dtype=object))
    - response = pb_utils.InferenceResponse(output_tensors=[out_tensor])
    - flags = pb_utils.TRITONSERVER_RESPONSE_COMPLETE_FINAL if output.finished else 0
    - response_sender.send(response, flags=flags)

finalize(self): pass

Write the complete model.py. Handle imports carefully - uuid must be imported. Return "DONE".`, {label: 'model.py vLLM backend', phase: 'Triton Backend'}),
])

phase('Load Generator')

const loadGen = await agent(`Write the load generator at /home/ec2-user/vllm-inference/vllm_inference/load_generator.py.

This is an async Python load generator that simulates real-world variable-length LLM traffic against the Triton server and measures TTFT and ITL.

Requirements:

IMPORTS: asyncio, aiohttp, numpy as np, time, json, dataclasses, typing, rich (Console, Table, Live, Progress), collections.deque, statistics, click, uuid

DATACLASS RequestMetrics:
  request_id: str
  prompt_tokens: int
  start_time: float
  first_token_time: float | None = None
  last_token_time: float | None = None
  tokens_generated: int = 0
  inter_token_times: list[float] = field(default_factory=list)
  error: str | None = None

  @property ttft(self) -> float | None: first_token_time - start_time if first_token_time else None
  @property avg_itl(self) -> float | None: statistics.mean(inter_token_times) if len(inter_token_times) > 1 else None
  @property throughput_tps(self) -> float | None: tokens_generated / (last_token_time - start_time) if last_token_time else None

CLASS LoadGenerator:
  __init__(self, triton_url, model_name, concurrency, request_rate, max_requests):
    self.triton_url = triton_url  (e.g. "http://localhost:8000")
    self.model_name = model_name
    self.concurrency = concurrency
    self.request_rate = request_rate  (requests/sec, Poisson distributed)
    self.max_requests = max_requests
    self.results: list[RequestMetrics] = []
    self._semaphore = asyncio.Semaphore(concurrency)

  async _generate_prompt(self, token_count: int) -> str:
    - Generate a realistic-ish prompt of approximately token_count tokens
    - Use a template with repeated text patterns to hit the target length
    - Return prompt string

  async _send_streaming_request(self, session: aiohttp.ClientSession, prompt: str, prompt_tokens: int, sampling_params: dict) -> RequestMetrics:
    - Build Triton HTTP inference request body (KServe v2 format):
      {
        "id": str(uuid.uuid4()),
        "inputs": [
          {"name": "text_input", "shape": [1, 1], "datatype": "BYTES", "data": [prompt]},
          {"name": "stream", "shape": [1, 1], "datatype": "BOOL", "data": [True]},
          {"name": "sampling_parameters", "shape": [1, 1], "datatype": "BYTES", "data": [json.dumps(sampling_params)]},
          {"name": "exclude_input_in_output", "shape": [1, 1], "datatype": "BOOL", "data": [True]}
        ],
        "outputs": [{"name": "text_output"}]
      }
    - POST to {triton_url}/v2/models/{model_name}/generate_stream
    - Use aiohttp with response.content.iter_any() to stream SSE chunks
    - On first chunk arrival: record first_token_time
    - For each subsequent token: record inter-token time
    - Track total tokens_generated by counting non-empty text pieces
    - Return RequestMetrics

  async run(self) -> list[RequestMetrics]:
    - Use Poisson inter-arrival times: await asyncio.sleep(np.random.exponential(1/request_rate))
    - Sample prompt length from log-normal distribution: np.random.lognormal(mean=6.5, sigma=1.2) clipped to [64, 8192]
    - Sample max_tokens from log-normal: np.random.lognormal(mean=5.5, sigma=0.8) clipped to [32, 1024]
    - Create task with semaphore guard
    - Collect up to max_requests

  def print_summary(self):
    - Print a rich Table with columns: Metric, P50, P90, P99, Mean
    - Rows: TTFT (ms), ITL (ms), Tokens/sec per request, Total requests, Error rate
    - Compute percentiles from self.results using numpy

CLICK CLI at bottom:
@click.command()
@click.option("--triton-url", default="http://localhost:8000")
@click.option("--model-name", default="vllm_model")
@click.option("--concurrency", default=32, type=int)
@click.option("--request-rate", default=10.0, type=float, help="Requests/sec (Poisson)")
@click.option("--max-requests", default=500, type=int)
@click.option("--duration", default=None, type=int, help="Run for N seconds instead of fixed request count")
def main(**kwargs): asyncio.run(LoadGenerator(**kwargs).run())

Write the complete file. Return "DONE".`, {label: 'load_generator.py', phase: 'Load Generator'})

phase('Observability')

const [prometheusConfig, grafanaDashboard, grafanaProvisioning, metricsCollector] = await parallel([
  () => agent(`Write the Prometheus config at /home/ec2-user/vllm-inference/observability/prometheus.yml.

global:
  scrape_interval: 5s
  evaluation_interval: 5s

scrape_configs:
  - job_name: triton_vllm
    static_configs:
      - targets: ['triton_server:8002']
    metrics_path: /metrics
    scrape_interval: 5s

  - job_name: prometheus
    static_configs:
      - targets: ['localhost:9090']

Write the complete YAML. Return "DONE".`, {label: 'prometheus.yml', phase: 'Observability'}),

  () => agent(`Write a Grafana dashboard JSON at /home/ec2-user/vllm-inference/observability/grafana/dashboards/vllm_inference.json.

Create a dashboard titled "vLLM Inference Engine - Blackwell" with these panels:

1. KV Cache Usage % (Gauge panel)
   - Metric: vllm:gpu_cache_usage_perc (or vllm_gpu_cache_usage_perc)
   - Thresholds: green <70%, yellow 70-90%, red >90%

2. Active/Waiting/Swapped Requests (Time series, 3 lines)
   - vllm:num_requests_running
   - vllm:num_requests_waiting  
   - vllm:num_requests_swapped

3. Time to First Token P50/P90/P99 (Time series)
   - histogram_quantile(0.50, rate(vllm:time_to_first_token_seconds_bucket[1m])) * 1000
   - histogram_quantile(0.90, ...) * 1000
   - histogram_quantile(0.99, ...) * 1000

4. Inter-Token Latency P50/P90 (Time series)
   - histogram_quantile(0.50, rate(vllm:time_per_output_token_seconds_bucket[1m])) * 1000
   - histogram_quantile(0.90, ...) * 1000

5. Token Throughput (Time series)
   - rate(vllm:generation_tokens_total[1m])

6. GPU Memory (Time series)
   - nvidia_gpu_memory_used_bytes / nvidia_gpu_memory_total_bytes * 100

Use datasource uid "prometheus" (default Prometheus datasource name).
Set refresh: "5s", time range: last 15 minutes.

Write a complete valid Grafana dashboard JSON. Return "DONE".`, {label: 'grafana dashboard JSON', phase: 'Observability'}),

  () => agent(`Write Grafana provisioning files for /home/ec2-user/vllm-inference/observability/grafana/provisioning/.

Create two files:

1. observability/grafana/provisioning/datasources/prometheus.yml:
apiVersion: 1
datasources:
  - name: Prometheus
    type: prometheus
    uid: prometheus
    url: http://prometheus:9090
    isDefault: true
    access: proxy
    jsonData:
      timeInterval: "5s"

2. observability/grafana/provisioning/dashboards/default.yml:
apiVersion: 1
providers:
  - name: Default
    orgId: 1
    folder: ""
    type: file
    disableDeletion: false
    updateIntervalSeconds: 30
    options:
      path: /var/lib/grafana/dashboards

Write both files. Return "DONE".`, {label: 'grafana provisioning', phase: 'Observability'}),

  () => agent(`Write a metrics collector/live dashboard at /home/ec2-user/vllm-inference/vllm_inference/metrics_monitor.py.

This is a standalone CLI tool that polls the Triton/vLLM Prometheus endpoint and displays a live Rich dashboard in the terminal.

IMPORTS: asyncio, aiohttp, click, rich (Console, Table, Live, Panel, Text, Layout), time, collections.deque (maxlen=60 for rolling history)

KEY METRICS TO TRACK (scrape from /metrics endpoint on Triton port 8002):
- vllm:gpu_cache_usage_perc  -> "KV Cache %"
- vllm:num_requests_running  -> "Active Requests"
- vllm:num_requests_waiting  -> "Waiting Queue"
- vllm:num_requests_swapped  -> "Swapped to CPU"
- vllm:generation_tokens_total -> "Tokens Generated (total)"
- (compute rate over 5s window)

LAYOUT:
- Top row: 4 stat boxes (KV Cache %, Active, Waiting, Swapped)
- Middle: rolling 60-point history rendered as a simple ASCII sparkline for KV cache and throughput
- Bottom: last-updated timestamp and Triton server URL

CLASS MetricsMonitor:
  async scrape(self, session) -> dict: parse Prometheus text format from /metrics endpoint
  def sparkline(self, values: deque) -> str: render as unicode block chars (▁▂▃▄▅▆▇█)
  async run(self):
    - Use rich.live.Live with 1s refresh
    - Poll every 2s
    - Render live layout

CLICK CLI:
@click.command()
@click.option("--triton-url", default="http://localhost:8002")
@click.option("--interval", default=2.0, type=float)
def main(**kwargs): asyncio.run(MetricsMonitor(**kwargs).run())

Write the complete file. Return "DONE".`, {label: 'metrics_monitor.py', phase: 'Observability'}),
])

phase('Entrypoint & Docs')

const [mainCli, envConfig, scripts] = await parallel([
  () => agent(`Write the main CLI entrypoint at /home/ec2-user/vllm-inference/vllm_inference/cli.py.

This is the top-level click CLI that groups subcommands:

@click.group()
def main(): "vLLM Inference Engine - RTX PRO 6000 Blackwell"

Subcommands:
1. "load-test" -> imports and calls vllm_inference.load_generator:main
2. "monitor" -> imports and calls vllm_inference.metrics_monitor:main
3. "check" -> simple health check: GET http://localhost:8000/v2/health/ready, print status with rich

Write the complete cli.py. Return "DONE".`, {label: 'cli.py', phase: 'Entrypoint & Docs'}),

  () => agent(`Write an environment config file at /home/ec2-user/vllm-inference/.env.example.

This is a template for users to copy to .env. Include:

# Model configuration
MODEL_ID=google/gemma-3-12b-it
MAX_MODEL_LEN=8192
GPU_MEMORY_UTIL=0.85
MAX_NUM_SEQS=256
DTYPE=float16

# Triton server
TRITON_HTTP_PORT=8000
TRITON_GRPC_PORT=8001
TRITON_METRICS_PORT=8002

# HuggingFace (if model needs auth)
# HUGGING_FACE_HUB_TOKEN=hf_...

Also update /home/ec2-user/vllm-inference/.gitignore to add .env on its own line (read existing .gitignore first and append).

Return "DONE".`, {label: '.env.example + .gitignore', phase: 'Entrypoint & Docs'}),

  () => agent(`Write convenience shell scripts for /home/ec2-user/vllm-inference/scripts/.

1. scripts/start_server.sh:
#!/bin/bash
set -e
echo "Starting vLLM Triton Inference Server stack..."
docker compose up -d triton_server prometheus grafana
echo "Waiting for Triton to be ready..."
until curl -sf http://localhost:8000/v2/health/ready; do sleep 5; echo "  still waiting..."; done
echo "Server ready! Dashboard: http://localhost:3000 (admin/admin)"

2. scripts/stop_server.sh:
#!/bin/bash
docker compose down
echo "Server stopped."

3. scripts/run_load_test.sh:
#!/bin/bash
set -e
CONCURRENCY=\${1:-32}
RATE=\${2:-10}
REQUESTS=\${3:-500}
echo "Running load test: concurrency=\$CONCURRENCY, rate=\$RATE req/s, \$REQUESTS requests"
uv run vllm-inference load-test --concurrency \$CONCURRENCY --request-rate \$RATE --max-requests \$REQUESTS

4. scripts/monitor.sh:
#!/bin/bash
uv run vllm-inference monitor --triton-url http://localhost:8002

Make all scripts executable (chmod +x). Return "DONE".`, {label: 'scripts/', phase: 'Entrypoint & Docs'}),
])

// Final: update main.py to delegate to CLI
await agent(`Update /home/ec2-user/vllm-inference/main.py to:

from vllm_inference.cli import main

if __name__ == "__main__":
    main()

Just overwrite the file with these 4 lines. Return "DONE".`, {label: 'main.py', phase: 'Entrypoint & Docs'})

log("All components written. Project structure complete.")
return "vLLM Inference Engine scaffold complete."
