"""
client_simulator.py - Realistic multi-client load simulator for vLLM/Triton inference.

Spawns independent async client coroutines, each following its own traffic profile,
to replicate production workload patterns across diverse use-cases.
"""

import asyncio
import json
import logging
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import aiohttp
import click
import numpy as np
from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.progress import Progress
from rich.table import Table

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class ClientProfile:
    name: str
    description: str
    prompt_tokens_mean: float
    prompt_tokens_std: float
    prompt_tokens_min: int
    prompt_tokens_max: int
    output_tokens_mean: float
    output_tokens_std: float
    output_tokens_min: int
    output_tokens_max: int
    request_rate: float   # requests/sec per client instance
    concurrency: int      # simultaneous in-flight requests per client

    def sample_prompt_tokens(self) -> int:
        """Sample prompt token count from clipped normal distribution."""
        value = np.random.normal(self.prompt_tokens_mean, self.prompt_tokens_std)
        return int(np.clip(value, self.prompt_tokens_min, self.prompt_tokens_max))

    def sample_output_tokens(self) -> int:
        """Sample output token count from clipped normal distribution."""
        value = np.random.normal(self.output_tokens_mean, self.output_tokens_std)
        return int(np.clip(value, self.output_tokens_min, self.output_tokens_max))


@dataclass
class RequestResult:
    request_id: str
    client_profile: str
    prompt_tokens: int
    target_output_tokens: int
    tokens_generated: int
    start_time: float
    first_token_time: Optional[float]
    end_time: Optional[float]
    inter_token_times: List[float]
    error: Optional[str]

    @property
    def ttft_ms(self) -> Optional[float]:
        """Time-to-first-token in milliseconds."""
        if self.first_token_time is None:
            return None
        return (self.first_token_time - self.start_time) * 1000.0

    @property
    def avg_itl_ms(self) -> Optional[float]:
        """Average inter-token latency in milliseconds."""
        if not self.inter_token_times:
            return None
        return float(np.mean(self.inter_token_times)) * 1000.0

    @property
    def e2e_latency_ms(self) -> Optional[float]:
        """End-to-end latency in milliseconds."""
        if self.end_time is None:
            return None
        return (self.end_time - self.start_time) * 1000.0

    @property
    def throughput_tps(self) -> Optional[float]:
        """Output tokens per second."""
        if self.end_time is None or self.tokens_generated == 0:
            return None
        duration = self.end_time - self.start_time
        if duration <= 0:
            return None
        return self.tokens_generated / duration


# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

_PROMPT_TEMPLATES = [
    # Technical / engineering
    (
        "You are a senior software engineer reviewing a pull request. "
        "The following code implements {topic}. Analyze it for correctness, "
        "performance, and maintainability. Provide specific, actionable feedback "
        "with code examples where appropriate. Focus on edge cases and potential "
        "race conditions. Here is the code under review:\n\n"
        "{padding}"
    ),
    # Creative / narrative
    (
        "You are a creative writing assistant helping draft a story. "
        "The narrative involves {topic} in a richly detailed world. "
        "Continue the following passage, maintaining the established tone, "
        "voice, and pacing. Introduce at least one unexpected plot development:\n\n"
        "{padding}"
    ),
    # Analytical / research
    (
        "You are an analytical research assistant. Provide a comprehensive "
        "analysis of {topic}, covering historical context, current state, "
        "key challenges, and future outlook. Structure your response with "
        "clear sections and support claims with reasoning. Context provided:\n\n"
        "{padding}"
    ),
    # Summarization / extraction
    (
        "You are a document processing assistant. Read the following material "
        "about {topic} carefully and produce a concise, accurate summary that "
        "preserves all key facts, figures, and conclusions. Omit filler. "
        "Document content:\n\n"
        "{padding}"
    ),
    # Question answering / factual
    (
        "You are a knowledgeable assistant. Answer the following questions "
        "about {topic} thoroughly and precisely. Cite your reasoning at each "
        "step and flag any uncertainty explicitly. Questions and context:\n\n"
        "{padding}"
    ),
]

_TOPICS = [
    "distributed consensus algorithms",
    "transformer attention mechanisms",
    "neural network quantization strategies",
    "Kubernetes pod scheduling policies",
    "async I/O patterns in Python",
    "CUDA memory management",
    "gradient checkpointing trade-offs",
    "speculative decoding for LLM inference",
    "KV cache eviction policies",
    "Rust ownership and borrowing semantics",
    "database query plan optimization",
    "load balancing in microservice architectures",
    "zero-copy networking in the Linux kernel",
    "token streaming in HTTP/2",
    "PagedAttention and memory efficiency",
]

# Approximate chars-per-token ratio used for prompt construction
_CHARS_PER_TOKEN = 4.0


def _build_prompt(token_count: int, template_index: int) -> str:
    """
    Build a realistic prompt of approximately `token_count` tokens by
    selecting a template and padding with representative content.
    """
    template = _PROMPT_TEMPLATES[template_index % len(_PROMPT_TEMPLATES)]
    topic = _TOPICS[template_index % len(_TOPICS)]

    # Reserve tokens for the template shell (~60 tokens) and compute padding
    shell_tokens = 60
    padding_tokens = max(0, token_count - shell_tokens)
    # Pad with repeated realistic-looking content to hit target length
    padding_unit = (
        "The system exhibits complex emergent behavior under high concurrency. "
        "Each component exposes a clean interface while hiding implementation "
        "details behind a well-defined abstraction layer. "
    )
    padding_chars = int(padding_tokens * _CHARS_PER_TOKEN)
    if padding_chars > 0:
        repeats = (padding_chars // len(padding_unit)) + 1
        padding = (padding_unit * repeats)[:padding_chars]
    else:
        padding = ""

    return template.format(topic=topic, padding=padding)


# ---------------------------------------------------------------------------
# Main simulator class
# ---------------------------------------------------------------------------

class MultiClientSimulator:
    """
    Spawns independent async client coroutines for each (profile, instance)
    combination and drives them concurrently for `duration_seconds`.
    """

    def __init__(
        self,
        triton_url: str,
        model_name: str,
        profiles: List[Tuple[ClientProfile, int]],
        duration_seconds: float,
        ramp_up_seconds: float = 10.0,
    ):
        """
        Parameters
        ----------
        triton_url:
            Base URL of the Triton HTTP server, e.g. "http://localhost:8000".
        model_name:
            Name of the model as registered in Triton.
        profiles:
            List of (ClientProfile, num_instances) tuples.
        duration_seconds:
            Total duration of the simulation in seconds.
        ramp_up_seconds:
            Duration over which arrival rates are linearly increased from 0 to
            their target values.
        """
        self.triton_url = triton_url.rstrip("/")
        self.model_name = model_name
        self.profiles = profiles
        self.duration_seconds = duration_seconds
        self.ramp_up_seconds = ramp_up_seconds

        self.results: List[RequestResult] = []
        self._lock: asyncio.Lock = None  # initialised in run()
        self._request_counter: int = 0   # used for template rotation
        self._console = Console()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    async def _generate_prompt(self, token_count: int) -> str:
        """Return a prompt string targeting approximately `token_count` tokens."""
        idx = self._request_counter
        self._request_counter += 1
        return _build_prompt(token_count, idx)

    async def _send_request(
        self,
        session: aiohttp.ClientSession,
        profile: ClientProfile,
        instance_id: int,
    ) -> RequestResult:
        """
        Send a single streaming generation request to the Triton KServe v2
        HTTP endpoint and collect per-token timing telemetry.
        """
        request_id = str(uuid.uuid4())
        prompt_tokens = profile.sample_prompt_tokens()
        target_output = profile.sample_output_tokens()

        prompt_text = await self._generate_prompt(prompt_tokens)

        # Triton vLLM generate_stream accepts a flat JSON body with text_input
        # at the top level (not wrapped in the KServe v2 inputs array format).
        body = {
            "id": request_id,
            "text_input": prompt_text,
            "max_tokens": target_output,
            "stream": True,
            "temperature": 1.0,
            "top_p": 1.0,
            "top_k": -1,  # -1 = disabled (vLLM ≥0.6.3 requires -1, not 0)
        }

        url = f"{self.triton_url}/v2/models/{self.model_name}/generate_stream"

        start_time = time.perf_counter()
        first_token_time: Optional[float] = None
        end_time: Optional[float] = None
        inter_token_times: List[float] = []
        tokens_generated = 0
        error: Optional[str] = None
        last_token_time = start_time

        try:
            async with session.post(
                url,
                json=body,
                headers={"Accept": "text/event-stream"},
            ) as resp:
                resp.raise_for_status()
                async for raw_line in resp.content:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line or not line.startswith("data:"):
                        continue

                    data_str = line[len("data:"):].strip()
                    if data_str == "[DONE]":
                        break

                    # Each SSE data chunk represents one decode step / token
                    now = time.perf_counter()
                    if first_token_time is None:
                        first_token_time = now
                    else:
                        inter_token_times.append(now - last_token_time)
                    last_token_time = now
                    tokens_generated += 1

                    # Optionally parse for finish_reason to detect early stop
                    try:
                        payload = json.loads(data_str)
                        if payload.get("finish_reason") in ("stop", "length"):
                            break
                    except json.JSONDecodeError:
                        pass

                end_time = time.perf_counter()

        except aiohttp.ClientResponseError as exc:
            end_time = time.perf_counter()
            error = f"HTTP {exc.status}: {exc.message}"
            logger.warning(
                "[%s/%s] HTTP error for request %s: %s",
                profile.name,
                instance_id,
                request_id,
                error,
            )
        except aiohttp.ClientConnectionError as exc:
            end_time = time.perf_counter()
            error = f"Connection error: {exc}"
            logger.warning(
                "[%s/%s] Connection error for request %s: %s",
                profile.name,
                instance_id,
                request_id,
                error,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            end_time = time.perf_counter()
            error = f"Unexpected error: {type(exc).__name__}: {exc}"
            logger.exception(
                "[%s/%s] Unexpected error for request %s",
                profile.name,
                instance_id,
                request_id,
            )

        return RequestResult(
            request_id=request_id,
            client_profile=profile.name,
            prompt_tokens=prompt_tokens,
            target_output_tokens=target_output,
            tokens_generated=tokens_generated,
            start_time=start_time,
            first_token_time=first_token_time,
            end_time=end_time,
            inter_token_times=inter_token_times,
            error=error,
        )

    async def _run_client(
        self,
        session: aiohttp.ClientSession,
        profile: ClientProfile,
        instance_id: int,
        start_event: asyncio.Event,
        semaphore: asyncio.Semaphore,
        deadline: float,
        sim_start: float,
    ) -> None:
        """
        Drive a single virtual client for a given profile.

        Waits for `start_event`, then fires requests with Poisson-distributed
        inter-arrival times. The semaphore limits max concurrent in-flight
        requests but does NOT block the send loop — requests are fired as
        async tasks so the client keeps issuing new ones at the target rate
        regardless of how long outstanding ones take to complete.
        """
        await start_event.wait()
        pending: List[asyncio.Task] = []

        async def _fire_and_collect():
            result = await self._send_request(session, profile, instance_id)
            async with self._lock:
                self.results.append(result)
            semaphore.release()

        try:
            while time.perf_counter() < deadline:
                elapsed = time.perf_counter() - sim_start
                if self.ramp_up_seconds > 0 and elapsed < self.ramp_up_seconds:
                    ramp_factor = elapsed / self.ramp_up_seconds
                else:
                    ramp_factor = 1.0

                effective_rate = profile.request_rate * ramp_factor
                if effective_rate <= 0:
                    await asyncio.sleep(0.1)
                    continue

                # Poisson inter-arrival: draw from Exp(1/rate)
                inter_arrival = np.random.exponential(1.0 / effective_rate)
                await asyncio.sleep(inter_arrival)

                if time.perf_counter() >= deadline:
                    break

                # Acquire before creating task: back-pressures send rate when
                # concurrency slots are full. Release happens in _fire_and_collect.
                await semaphore.acquire()
                if time.perf_counter() >= deadline:
                    semaphore.release()
                    break
                t = asyncio.create_task(_fire_and_collect())
                pending.append(t)

        except asyncio.CancelledError:
            pass  # deadline reached from run() cancel — drain below

        # Drain in-flight requests from this client (up to 120s)
        still_running = [t for t in pending if not t.done()]
        if still_running:
            await asyncio.wait(still_running, timeout=120)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def run(self) -> List[RequestResult]:
        """
        Execute the full simulation and return all collected RequestResults.
        """
        self._lock = asyncio.Lock()
        self.results = []
        self._request_counter = 0

        # Total connector limit capped at 256 to avoid overwhelming Triton's
        # Python backend HTTP handler. vLLM's internal queue handles backpressure.
        total_concurrency = sum(
            profile.concurrency * num_instances
            for profile, num_instances in self.profiles
        )
        connector_limit = min(total_concurrency * 2, 256)

        connector = aiohttp.TCPConnector(limit=connector_limit)
        timeout = aiohttp.ClientTimeout(total=300, connect=10)

        async with aiohttp.ClientSession(
            connector=connector, timeout=timeout
        ) as session:
            start_event = asyncio.Event()
            sim_start = time.perf_counter()
            deadline = sim_start + self.duration_seconds

            tasks: List[asyncio.Task] = []

            for profile, num_instances in self.profiles:
                semaphore = asyncio.Semaphore(profile.concurrency)
                for instance_id in range(num_instances):
                    task = asyncio.create_task(
                        self._run_client(
                            session=session,
                            profile=profile,
                            instance_id=instance_id,
                            start_event=start_event,
                            semaphore=semaphore,
                            deadline=deadline,
                            sim_start=sim_start,
                        ),
                        name=f"{profile.name}-{instance_id}",
                    )
                    tasks.append(task)

            self._console.print(
                Panel(
                    f"[bold green]Simulation started[/bold green]\n"
                    f"Duration: {self.duration_seconds}s | "
                    f"Ramp-up: {self.ramp_up_seconds}s | "
                    f"Profiles: {len(self.profiles)} | "
                    f"Total tasks: {len(tasks)}",
                    title="Multi-Client Simulator",
                )
            )

            # Release all clients simultaneously
            start_event.set()

            try:
                await asyncio.sleep(self.duration_seconds)
            finally:
                # Signal deadline to all clients by cancelling driver tasks.
                # Each _run_client will then drain its own in-flight requests.
                for task in tasks:
                    task.cancel()
                # Wait for all drivers AND their in-flight requests (120s max)
                await asyncio.gather(*tasks, return_exceptions=True)

        self._console.print(
            Panel(
                f"[bold blue]Simulation complete[/bold blue]\n"
                f"Total requests collected: {len(self.results)}",
                title="Multi-Client Simulator",
            )
        )

        return self.results


# ---------------------------------------------------------------------------
# Predefined profile registry
# ---------------------------------------------------------------------------

PREDEFINED_PROFILES = {
    "chatbot": ClientProfile(
        name="chatbot",
        description=(
            "Interactive chat assistant traffic: short-to-medium prompts with "
            "conversational history prepended, short replies, latency-sensitive "
            "users who will abandon if TTFT exceeds ~1s."
        ),
        prompt_tokens_mean=256,
        prompt_tokens_std=96,
        prompt_tokens_min=64,
        prompt_tokens_max=768,
        output_tokens_mean=128,
        output_tokens_std=64,
        output_tokens_min=16,
        output_tokens_max=384,
        request_rate=4,    # 4 req/s × 5 instances = 20 req/s total
        concurrency=16,    # 16 simultaneous × 5 = 80 max connections
    ),
    "code_completion": ClientProfile(
        name="code_completion",
        description=(
            "IDE copilot-style fill-in-the-middle completions: medium-length prompts "
            "carrying file context plus a cursor marker, medium output length."
        ),
        prompt_tokens_mean=1024,
        prompt_tokens_std=512,
        prompt_tokens_min=256,
        prompt_tokens_max=3072,
        output_tokens_mean=256,
        output_tokens_std=128,
        output_tokens_min=32,
        output_tokens_max=768,
        request_rate=2,    # 2 req/s × 5 instances = 10 req/s total
        concurrency=8,
    ),
    "document_summarization": ClientProfile(
        name="document_summarization",
        description=(
            "Offline document ingestion pipeline: long prompts requesting a concise "
            "extraction or summary. Stresses prefill and KV cache."
        ),
        prompt_tokens_mean=4096,
        prompt_tokens_std=1536,
        prompt_tokens_min=1024,
        prompt_tokens_max=7680,
        output_tokens_mean=192,
        output_tokens_std=64,
        output_tokens_min=48,
        output_tokens_max=512,
        request_rate=1,    # 1 req/s × 5 = 5 req/s — long requests, keeps KV busy
        concurrency=8,
    ),
    "batch_analytics": ClientProfile(
        name="batch_analytics",
        description=(
            "Periodic bursty analytics job: short prompts, short outputs, "
            "throughput-oriented. Tests scheduler fairness under burst load."
        ),
        prompt_tokens_mean=512,
        prompt_tokens_std=256,
        prompt_tokens_min=128,
        prompt_tokens_max=2048,
        output_tokens_mean=64,
        output_tokens_std=32,
        output_tokens_min=16,
        output_tokens_max=256,
        request_rate=6,    # 6 req/s × 5 = 30 req/s total throughput pressure
        concurrency=24,    # 24 × 5 = 120 max connections for this profile
    ),
    "creative_writing": ClientProfile(
        name="creative_writing",
        description=(
            "Long-form generation: very long outputs, sustained KV cache pressure. "
            "Latency-tolerant but ITL consistency matters."
        ),
        prompt_tokens_mean=768,
        prompt_tokens_std=256,
        prompt_tokens_min=256,
        prompt_tokens_max=2048,
        output_tokens_mean=1024,
        output_tokens_std=384,
        output_tokens_min=512,
        output_tokens_max=2048,
        request_rate=0.5,  # 0.5 req/s × 5 = 2.5 req/s — long sessions, fills decode
        concurrency=4,
    ),
}


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def _print_summary(results: List[RequestResult], console: Console) -> None:
    """Render a per-profile summary table to the console."""
    # Group by profile
    by_profile: dict = {}
    for r in results:
        by_profile.setdefault(r.client_profile, []).append(r)

    table = Table(title="Simulation Summary", show_lines=True)
    table.add_column("Profile", style="bold cyan")
    table.add_column("Requests", justify="right")
    table.add_column("Errors", justify="right", style="red")
    table.add_column("TTFT p50 (ms)", justify="right")
    table.add_column("TTFT p99 (ms)", justify="right")
    table.add_column("Avg ITL (ms)", justify="right")
    table.add_column("E2E p50 (ms)", justify="right")
    table.add_column("Throughput (tok/s)", justify="right")

    for profile_name, reqs in sorted(by_profile.items()):
        errors = sum(1 for r in reqs if r.error is not None)
        ttfts = [r.ttft_ms for r in reqs if r.ttft_ms is not None]
        itls = [r.avg_itl_ms for r in reqs if r.avg_itl_ms is not None]
        e2es = [r.e2e_latency_ms for r in reqs if r.e2e_latency_ms is not None]
        tputs = [r.throughput_tps for r in reqs if r.throughput_tps is not None]

        def _fmt(values, pct=50):
            if not values:
                return "n/a"
            return f"{float(np.percentile(values, pct)):.1f}"

        table.add_row(
            profile_name,
            str(len(reqs)),
            str(errors),
            _fmt(ttfts, 50),
            _fmt(ttfts, 99),
            _fmt(itls, 50),
            _fmt(e2es, 50),
            _fmt(tputs, 50),
        )

    console.print(table)


@click.command()
@click.option("--triton-url", default="http://localhost:8000", show_default=True,
              help="Base URL of the Triton HTTP server.")
@click.option("--model-name", default="vllm_model", show_default=True,
              help="Model name as registered in Triton.")
@click.option("--profiles", default="chatbot,code_completion", show_default=True,
              help="Comma-separated profile names from PREDEFINED_PROFILES.")
@click.option("--instances", default=2, type=int, show_default=True,
              help="Client instances per profile.")
@click.option("--duration", default=60, type=int, show_default=True,
              help="Simulation duration in seconds.")
@click.option("--ramp-up", default=10, type=int, show_default=True,
              help="Ramp-up period in seconds (rate linearly increases from 0).")
@click.option("--output-file", default=None,
              help="Save raw results to a JSON file.")
def main(triton_url, model_name, profiles, instances, duration, ramp_up, output_file):
    """Run realistic multi-client simulation against a Triton/vLLM server."""
    unknown = [p for p in profiles.split(",") if p and p not in PREDEFINED_PROFILES]
    if unknown:
        raise click.BadParameter(
            f"Unknown profile(s): {', '.join(unknown)}. "
            f"Valid choices: {', '.join(PREDEFINED_PROFILES)}",
            param_hint="--profiles",
        )

    profile_list = [
        (PREDEFINED_PROFILES[p], instances)
        for p in profiles.split(",")
        if p in PREDEFINED_PROFILES
    ]

    if not profile_list:
        raise click.UsageError("No valid profiles selected.")

    sim = MultiClientSimulator(triton_url, model_name, profile_list, duration, ramp_up)
    results = asyncio.run(sim.run())

    _print_summary(results, sim._console)

    if output_file:
        import os
        os.makedirs(os.path.dirname(os.path.abspath(output_file)), exist_ok=True)
        payload = [
            {
                "request_id": r.request_id,
                "client_profile": r.client_profile,
                "prompt_tokens": r.prompt_tokens,
                "target_output_tokens": r.target_output_tokens,
                "tokens_generated": r.tokens_generated,
                "start_time": r.start_time,
                "first_token_time": r.first_token_time,
                "end_time": r.end_time,
                "inter_token_times": r.inter_token_times,
                "error": r.error,
                "ttft_ms": r.ttft_ms,
                "avg_itl_ms": r.avg_itl_ms,
                "e2e_latency_ms": r.e2e_latency_ms,
                "throughput_tps": r.throughput_tps,
            }
            for r in results
        ]
        with open(output_file, "w") as fh:
            json.dump(payload, fh, indent=2)
        sim._console.print(f"[green]Results saved to {output_file}[/green]")


if __name__ == "__main__":
    main()
