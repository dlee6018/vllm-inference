"""
experiment_runner.py - Top-level experiment runner for vLLM inference optimization.

Iterates through the experiment matrix, updates the config, runs the simulation,
collects results, and compares across all experiments.
"""

import asyncio
import json
import os
import time
import urllib.request
import urllib.error
from dataclasses import asdict
from pathlib import Path
from typing import List, Optional, Tuple

import click
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress
from rich.table import Table

from vllm_inference.client_simulator import MultiClientSimulator, PREDEFINED_PROFILES
from vllm_inference.benchmark import BenchmarkHarness, BenchmarkResult
from vllm_inference.results_store import ResultsStore

console = Console()

# ---------------------------------------------------------------------------
# Experiment matrix
# ---------------------------------------------------------------------------

EXPERIMENT_MATRIX = [
    {
        "name": "baseline",
        "description": (
            "Default configuration matching the existing .env.example and model.py defaults. "
            "GPU memory utilization 0.85, max_num_seqs 256, max_model_len 8192, no chunked "
            "prefill, enforce_eager=False (cuda graph on). This is the reference point for "
            "the efficiency_score denominator."
        ),
        "env_overrides": {
            "GPU_MEMORY_UTIL": "0.85",
            "MAX_NUM_SEQS": "256",
            "MAX_MODEL_LEN": "8192",
            "VLLM_CHUNKED_PREFILL": "0",
            "VLLM_ENABLE_CHUNKED_PREFILL": "false",
        },
        "expected_effect": (
            "Establishes the throughput and latency floor. TTFT will be high under "
            "document_summarization load because long prefills block the scheduler. ITL will "
            "be stable since decode batches are unconstrained. KV cache utilization expected "
            "to peak around 70-80% under mixed load."
        ),
    },
    {
        "name": "high_seq_capacity",
        "description": (
            "Increase max_num_seqs from 256 to 512 to allow more requests to be batched "
            "simultaneously. All other parameters held at baseline. Tests whether the RTX PRO "
            "6000's 96GB headroom allows larger in-flight batches to improve throughput before "
            "memory pressure causes swapping."
        ),
        "env_overrides": {
            "GPU_MEMORY_UTIL": "0.85",
            "MAX_NUM_SEQS": "512",
            "MAX_MODEL_LEN": "8192",
            "VLLM_ENABLE_CHUNKED_PREFILL": "false",
        },
        "expected_effect": (
            "Higher batch size should increase output tokens/sec by 15-30% under mixed load. "
            "Risk: more concurrent KV cache blocks reserved, higher peak KV cache utilization, "
            "potential OOM or swapping under document_summarization bursts. TTFT may worsen "
            "slightly due to longer decode steps per scheduler iteration."
        ),
    },
    {
        "name": "chunked_prefill_on",
        "description": (
            "Enable vLLM chunked prefill with a chunk size of 512 tokens. This splits long "
            "prefills across multiple scheduler steps, interleaving decode steps in between. "
            "Directly targets the TTFT regression seen in document_summarization and "
            "batch_analytics profiles when long inputs monopolize the GPU."
        ),
        "env_overrides": {
            "GPU_MEMORY_UTIL": "0.85",
            "MAX_NUM_SEQS": "256",
            "MAX_MODEL_LEN": "8192",
            "VLLM_ENABLE_CHUNKED_PREFILL": "true",
            "VLLM_MAX_NUM_BATCHED_TOKENS": "512",
        },
        "expected_effect": (
            "TTFT P99 for chatbot and code_completion profiles should drop 30-50% under mixed "
            "load because long prefills no longer stall the scheduler. Document_summarization "
            "TTFT will increase (more scheduler steps to complete prefill). System throughput "
            "may dip 5-10% due to reduced prefill parallelism. ITL P99 should improve across "
            "all profiles."
        ),
    },
    {
        "name": "chunked_prefill_large_chunk",
        "description": (
            "Chunked prefill enabled with a larger chunk size of 2048 tokens. Compares against "
            "chunked_prefill_on (512-token chunks) to find the optimal chunk granularity. Larger "
            "chunks reduce prefill overhead per token but restore more of the TTFT interference "
            "for concurrent chatbot requests."
        ),
        "env_overrides": {
            "GPU_MEMORY_UTIL": "0.85",
            "MAX_NUM_SEQS": "256",
            "MAX_MODEL_LEN": "8192",
            "VLLM_ENABLE_CHUNKED_PREFILL": "true",
            "VLLM_MAX_NUM_BATCHED_TOKENS": "2048",
        },
        "expected_effect": (
            "Throughput should recover toward baseline versus 512-chunk variant because fewer "
            "scheduler iterations are needed to complete each prefill. TTFT for latency-sensitive "
            "profiles will be intermediate between baseline and 512-chunk. Ideal if "
            "document_summarization throughput matters more than chatbot TTFT."
        ),
    },
    {
        "name": "high_gpu_memory_util",
        "description": (
            "Increase GPU memory utilization from 0.85 to 0.93 to allocate more KV cache blocks "
            "from the 96GB VRAM. No other changes. Tests whether the Blackwell architecture's "
            "memory bandwidth and capacity allow a larger working set without destabilizing the "
            "engine."
        ),
        "env_overrides": {
            "GPU_MEMORY_UTIL": "0.93",
            "MAX_NUM_SEQS": "256",
            "MAX_MODEL_LEN": "8192",
            "VLLM_ENABLE_CHUNKED_PREFILL": "false",
        },
        "expected_effect": (
            "More KV cache blocks available reduces block eviction and swapping under "
            "creative_writing and document_summarization loads. Expect swap_events to drop to "
            "near zero and ITL P99 to improve by 10-20%. Risk: leaves only ~6.7GB headroom for "
            "activations and CUDA overhead; if model weights plus peak activations exceed "
            "headroom an OOM will terminate the engine."
        ),
    },
    {
        "name": "reduced_seq_low_latency",
        "description": (
            "Reduce max_num_seqs to 64 to deliberately limit batch size and prioritize "
            "per-request latency over raw throughput. Simulates a latency-optimized deployment "
            "where SLA requires chatbot TTFT P99 under 500ms. Measures the throughput cost of "
            "strict latency control."
        ),
        "env_overrides": {
            "GPU_MEMORY_UTIL": "0.85",
            "MAX_NUM_SEQS": "64",
            "MAX_MODEL_LEN": "8192",
            "VLLM_ENABLE_CHUNKED_PREFILL": "false",
        },
        "expected_effect": (
            "TTFT P50 and P99 should improve significantly for chatbot profile (fewer requests "
            "competing per decode step). Throughput tokens/sec will drop 40-60% versus baseline "
            "because the GPU is underutilized during decode. Queue depth (waiting_requests) will "
            "grow under batch_analytics burst load, causing elevated E2E latency for that profile."
        ),
    },
    {
        "name": "chunked_prefill_high_seqs",
        "description": (
            "Combine chunked prefill (512-token chunks) with max_num_seqs=512 and GPU memory "
            "utilization 0.90. This is the candidate 'best-of-both-worlds' config: chunked "
            "prefill protects TTFT for interactive profiles while the higher seq count and memory "
            "budget allows more concurrent requests for throughput. The combined effect on the "
            "efficiency_score is the key question."
        ),
        "env_overrides": {
            "GPU_MEMORY_UTIL": "0.90",
            "MAX_NUM_SEQS": "512",
            "MAX_MODEL_LEN": "8192",
            "VLLM_ENABLE_CHUNKED_PREFILL": "true",
            "VLLM_MAX_NUM_BATCHED_TOKENS": "512",
        },
        "expected_effect": (
            "Expected to achieve the highest efficiency_score across the matrix. Throughput "
            "should match or exceed high_seq_capacity (+20-35% vs baseline) while TTFT P99 "
            "stays within the chatbot 800ms target. KV cache utilization will be high (85-92%); "
            "watch swap_events closely. This config is the primary recommendation candidate if "
            "swap_events remain zero."
        ),
    },
    {
        "name": "short_context_window",
        "description": (
            "Reduce max_model_len from 8192 to 4096 tokens. Halving the maximum context length "
            "directly halves the KV cache memory per slot, allowing the engine to keep more "
            "requests in flight simultaneously at the same gpu_memory_utilization. Relevant only "
            "if the workload rarely exceeds 4096 total tokens (prompt + output). "
            "document_summarization requests exceeding this limit will be rejected."
        ),
        "env_overrides": {
            "GPU_MEMORY_UTIL": "0.85",
            "MAX_NUM_SEQS": "256",
            "MAX_MODEL_LEN": "4096",
            "VLLM_ENABLE_CHUNKED_PREFILL": "false",
        },
        "expected_effect": (
            "Throughput for chatbot, code_completion, and batch_analytics profiles (all well "
            "under 4096 tokens) should increase 20-40% due to more available KV cache blocks. "
            "document_summarization requests with prompt > 4096 tokens will error (captured in "
            "error_rate). Creative_writing requests generating > (4096 - prompt_tokens) output "
            "tokens will be truncated at EOS or hit max_tokens cap earlier."
        ),
    },
    # ----------------------------------------------------------------
    # GPU-saturation experiments — designed for the RTX PRO 6000 96GB
    # KV analysis: Qwen2.5-14B at fp16 = ~3.1MB/block(16 tok).
    # At gpu_util=0.85, ~54GB KV budget → ~17,300 blocks → 277K tokens.
    # Max concurrent seqs at avg 1024 tok/seq ≈ 270, so MAX_NUM_SEQS=512+
    # becomes the binding constraint only once requests queue deeply.
    # ----------------------------------------------------------------
    {
        "name": "max_throughput_no_chunked",
        "description": (
            "Aggressive throughput config: max_num_seqs=1024, gpu_memory_utilization=0.93. "
            "Removes scheduler cap as bottleneck on the 96GB GPU. No chunked prefill, so "
            "long prefills may stall short requests but decode batches will be maximally "
            "large. This is the raw ceiling for system_tokens_per_sec."
        ),
        "env_overrides": {
            "GPU_MEMORY_UTIL": "0.93",
            "MAX_NUM_SEQS": "1024",
            "MAX_MODEL_LEN": "8192",
            "VLLM_ENABLE_CHUNKED_PREFILL": "false",
        },
        "expected_effect": (
            "Highest system_tokens_per_sec of the matrix. The 96GB KV budget supports ~700+ "
            "short-context sequences concurrently. Decode batches will be very large, improving "
            "GPU utilization from ~60% (baseline) toward 90%+. TTFT P99 will degrade badly "
            "under mixed load due to large un-chunked prefills monopolizing the scheduler. "
            "efficiency_score may be lower than chunked_prefill_high_seqs despite higher TPS."
        ),
    },
    {
        "name": "max_throughput_chunked",
        "description": (
            "Combine aggressive capacity (max_num_seqs=1024, gpu_memory_utilization=0.93) "
            "with chunked prefill (512-token chunks). This is the full-saturation candidate: "
            "large decode batches AND protected TTFT for interactive profiles. Tests whether "
            "the chunked prefill overhead is negligible at this scale."
        ),
        "env_overrides": {
            "GPU_MEMORY_UTIL": "0.93",
            "MAX_NUM_SEQS": "1024",
            "MAX_MODEL_LEN": "8192",
            "VLLM_ENABLE_CHUNKED_PREFILL": "true",
            "VLLM_MAX_NUM_BATCHED_TOKENS": "512",
        },
        "expected_effect": (
            "Expected to be the best overall efficiency_score. TPS should match or approach "
            "max_throughput_no_chunked while TTFT P99 for chatbot/code_completion stays "
            "within the 800ms target. At 1024 seqs and 512-tok chunks the scheduler runs "
            "very fine-grained steps; watch for ITL P99 regression if steps become too short. "
            "KV utilization expected 88-95%; swap_events should remain zero."
        ),
    },
    {
        "name": "prefix_caching_on",
        "description": (
            "Enable vLLM automatic prefix caching (APC). Requests sharing a common prefix "
            "(e.g. a system prompt, conversation history, or repeated document preamble) "
            "reuse already-computed KV blocks, skipping their prefill entirely. Combined "
            "with chunked prefill and aggressive capacity. Tests whether our mixed-profile "
            "workload has enough prefix overlap to benefit."
        ),
        "env_overrides": {
            "GPU_MEMORY_UTIL": "0.90",
            "MAX_NUM_SEQS": "512",
            "MAX_MODEL_LEN": "8192",
            "VLLM_ENABLE_CHUNKED_PREFILL": "true",
            "VLLM_MAX_NUM_BATCHED_TOKENS": "512",
            "VLLM_ENABLE_PREFIX_CACHING": "true",
        },
        "expected_effect": (
            "TTFT for chatbot and code_completion profiles should drop significantly if "
            "requests share common prompt prefixes (template headers, system prompts). "
            "GPU cache utilization may increase as cached blocks stay resident. Throughput "
            "should improve for prefix-heavy profiles. Our synthetic prompts currently have "
            "low prefix overlap, so improvement may be modest — but documents from the same "
            "template will benefit. With prefix caching, KV cache is shared across requests, "
            "so effective capacity is higher than the per-request numbers suggest."
        ),
    },
    {
        "name": "speculative_short_context",
        "description": (
            "Short context window (4096) with aggressive capacity (max_num_seqs=1024, "
            "gpu_memory_utilization=0.93) and chunked prefill. Halving max_model_len "
            "doubles the number of KV blocks available per GB, so block reuse is much "
            "higher. Combines all three positive levers for workloads that fit in 4096 tokens."
        ),
        "env_overrides": {
            "GPU_MEMORY_UTIL": "0.93",
            "MAX_NUM_SEQS": "1024",
            "MAX_MODEL_LEN": "4096",
            "VLLM_ENABLE_CHUNKED_PREFILL": "true",
            "VLLM_MAX_NUM_BATCHED_TOKENS": "512",
        },
        "expected_effect": (
            "Highest TPS for workloads fitting within 4096 tokens. KV blocks are half the "
            "size, so ~34,600 blocks available → 554K token capacity → 1000+ short-context "
            "sequences in flight. document_summarization requests >4096 tokens will error. "
            "If the mixed workload error_rate stays below 5%, this will win the efficiency "
            "score for latency-tolerant deployments."
        ),
    },
]


# ---------------------------------------------------------------------------
# ExperimentRunner
# ---------------------------------------------------------------------------

class ExperimentRunner:
    """
    Top-level runner that iterates through the experiment matrix, prompts for
    server restarts, drives the simulation, collects results, and compares.
    """

    def __init__(
        self,
        triton_url: str,
        model_name: str,
        output_dir: str,
        duration_seconds: int,
        ramp_up_seconds: int,
    ) -> None:
        self.triton_url = triton_url
        self.model_name = model_name
        self.output_dir = output_dir
        self.duration_seconds = duration_seconds
        self.ramp_up_seconds = ramp_up_seconds
        self.harness = BenchmarkHarness(output_dir)
        self.store = ResultsStore(output_dir + "/store")

    async def run_experiment(
        self,
        exp: dict,
        profile_mix: List[Tuple[str, int]],
        skip_confirm: bool = False,
    ) -> BenchmarkResult:
        """
        Run a single experiment configuration.

        Parameters
        ----------
        exp:
            Experiment dict with keys: name, description, env_overrides, expected_effect.
        profile_mix:
            List of (profile_name, num_instances) tuples.
        skip_confirm:
            When True, skip the server-restart confirmation prompt.

        Returns
        -------
        BenchmarkResult with all metrics computed.
        """
        name = exp["name"]
        description = exp["description"]
        env_overrides = exp.get("env_overrides", {})
        expected_effect = exp.get("expected_effect", "")

        console.print(
            Panel(
                f"[bold cyan]Running:[/bold cyan] {name}\n\n"
                f"[bold]Description:[/bold] {description}",
                title="Experiment",
                expand=False,
            )
        )
        console.print(
            Panel(
                f"[italic]{expected_effect}[/italic]",
                title="[yellow]Expected Effect[/yellow]",
                expand=False,
            )
        )

        # Prompt for server restart with env vars
        console.print(
            "\n[bold red]REQUIRES SERVER RESTART[/bold red] with these env vars:\n"
        )
        env_table = Table(show_header=True, header_style="bold magenta")
        env_table.add_column("Environment Variable", style="cyan", no_wrap=True)
        env_table.add_column("Value", style="green")
        for var, val in env_overrides.items():
            env_table.add_row(var, val)
        console.print(env_table)
        console.print()

        if not skip_confirm:
            console.print(
                "[yellow]Please restart the vLLM/Triton server with the env vars shown above,[/yellow]\n"
                "[yellow]then press Enter to continue, or type 'skip' to skip this experiment.[/yellow]"
            )
            user_input = await asyncio.get_event_loop().run_in_executor(
                None, input, "Confirm (Enter / skip): "
            )
            if user_input.strip().lower() == "skip":
                console.print(f"[yellow]Skipping experiment: {name}[/yellow]")
                # Return a zeroed-out result so the matrix stays intact
                return BenchmarkResult(
                    experiment_name=name,
                    config=env_overrides,
                    start_time=time.time(),
                    end_time=time.time(),
                    total_requests=0,
                    successful_requests=0,
                    error_rate=0.0,
                    total_tokens_generated=0,
                    system_tokens_per_sec=0.0,
                    ttft_p50=0.0,
                    ttft_p90=0.0,
                    ttft_p99=0.0,
                    ttft_mean=0.0,
                    itl_p50=0.0,
                    itl_p90=0.0,
                    itl_p99=0.0,
                    itl_mean=0.0,
                    e2e_p50=0.0,
                    e2e_p90=0.0,
                    e2e_p99=0.0,
                    per_profile={},
                    efficiency_score=0.0,
                    results_file="",
                )

        # Build the list of (ClientProfile, num_instances) for the simulator
        resolved_profiles: List[Tuple] = []
        for profile_name, num_instances in profile_mix:
            if profile_name not in PREDEFINED_PROFILES:
                console.print(
                    f"[red]Unknown profile '{profile_name}', skipping.[/red]"
                )
                continue
            resolved_profiles.append(
                (PREDEFINED_PROFILES[profile_name], num_instances)
            )

        if not resolved_profiles:
            raise ValueError(
                f"No valid profiles resolved for experiment '{name}'. "
                f"Check that profile names are in PREDEFINED_PROFILES."
            )

        console.print(
            f"[bold green]Starting simulation for '{name}'[/bold green] "
            f"({self.duration_seconds}s, ramp-up {self.ramp_up_seconds}s, "
            f"{len(resolved_profiles)} profile type(s))"
        )

        simulator = MultiClientSimulator(
            triton_url=self.triton_url,
            model_name=self.model_name,
            profiles=resolved_profiles,
            duration_seconds=self.duration_seconds,
            ramp_up_seconds=self.ramp_up_seconds,
        )

        wall_start = time.perf_counter()
        request_results = await simulator.run()
        wall_time = time.perf_counter() - wall_start

        console.print(
            f"[green]Simulation complete.[/green] "
            f"Collected {len(request_results)} request results in {wall_time:.1f}s."
        )

        result = self.harness.compute_metrics(
            experiment_name=name,
            config=env_overrides,
            request_results=request_results,
            wall_time=wall_time,
        )

        self.harness.save_result(result)
        self.store.add(asdict(result))

        self.harness.print_single_result(result)

        return result

    async def run_all(
        self,
        experiments: List[dict],
        profile_mix: List[Tuple[str, int]],
        skip_confirm: bool = False,
    ) -> List[BenchmarkResult]:
        """
        Run each experiment in sequence, then print a comparison table.

        Returns the list of all BenchmarkResult objects.
        """
        all_results: List[BenchmarkResult] = []

        console.print(
            Panel(
                f"[bold]Running {len(experiments)} experiment(s)[/bold]\n"
                f"Profile mix: {profile_mix}\n"
                f"Duration per experiment: {self.duration_seconds}s\n"
                f"Ramp-up: {self.ramp_up_seconds}s",
                title="[bold magenta]Experiment Matrix Run[/bold magenta]",
            )
        )

        for i, exp in enumerate(experiments, start=1):
            console.rule(
                f"[bold cyan]Experiment {i}/{len(experiments)}: {exp['name']}[/bold cyan]"
            )
            result = await self.run_experiment(exp, profile_mix, skip_confirm)
            all_results.append(result)

        # Comparison table
        console.rule("[bold magenta]Results Comparison[/bold magenta]")
        self.harness.print_comparison_table(all_results)

        # Best config
        valid_results = [r for r in all_results if r.total_requests > 0]
        if valid_results:
            best = max(valid_results, key=lambda r: r.efficiency_score)
            console.print(
                Panel(
                    f"[bold green]Best config: {best.experiment_name}[/bold green]  "
                    f"(efficiency: {best.efficiency_score:.4f})",
                    title="Recommendation",
                    expand=False,
                )
            )
        else:
            console.print("[yellow]No valid results to determine a best config.[/yellow]")

        return all_results


# ---------------------------------------------------------------------------
# Click CLI
# ---------------------------------------------------------------------------

@click.group()
def main():
    """Experiment runner for vLLM inference optimization."""


def _build_profile_mix(
    profiles_str: str, instances_per_profile: int
) -> List[Tuple[str, int]]:
    """Parse comma-separated profile names into (name, instances) tuples."""
    names = [p.strip() for p in profiles_str.split(",") if p.strip()]
    return [(name, instances_per_profile) for name in names]


@main.command("run-all")
@click.option(
    "--triton-url",
    default="http://localhost:8000",
    show_default=True,
    help="Base URL of the Triton HTTP server.",
)
@click.option(
    "--model-name",
    default="vllm_model",
    show_default=True,
    help="Model name as registered in Triton.",
)
@click.option(
    "--output-dir",
    default="./benchmark_results",
    show_default=True,
    help="Directory to write benchmark output files.",
)
@click.option(
    "--duration",
    default=120,
    type=int,
    show_default=True,
    help="Seconds per experiment.",
)
@click.option(
    "--ramp-up",
    default=15,
    type=int,
    show_default=True,
    help="Ramp-up seconds at the start of each experiment.",
)
@click.option(
    "--skip-confirm",
    is_flag=True,
    default=False,
    help="Skip server restart confirmation prompts.",
)
@click.option(
    "--profiles",
    default="chatbot,code_completion,document_summarization",
    show_default=True,
    help="Comma-separated profile names to include in the simulation.",
)
@click.option(
    "--instances-per-profile",
    default=3,
    type=int,
    show_default=True,
    help="Number of virtual client instances per profile.",
)
def run_all(
    triton_url: str,
    model_name: str,
    output_dir: str,
    duration: int,
    ramp_up: int,
    skip_confirm: bool,
    profiles: str,
    instances_per_profile: int,
) -> None:
    """Run the full experiment matrix sequentially and compare results."""
    profile_mix = _build_profile_mix(profiles, instances_per_profile)
    runner = ExperimentRunner(
        triton_url=triton_url,
        model_name=model_name,
        output_dir=output_dir,
        duration_seconds=duration,
        ramp_up_seconds=ramp_up,
    )
    asyncio.run(runner.run_all(EXPERIMENT_MATRIX, profile_mix, skip_confirm))


@main.command("run-one")
@click.argument("experiment_name")
@click.option(
    "--triton-url",
    default="http://localhost:8000",
    show_default=True,
    help="Base URL of the Triton HTTP server.",
)
@click.option(
    "--model-name",
    default="vllm_model",
    show_default=True,
    help="Model name as registered in Triton.",
)
@click.option(
    "--output-dir",
    default="./benchmark_results",
    show_default=True,
    help="Directory to write benchmark output files.",
)
@click.option(
    "--duration",
    default=120,
    type=int,
    show_default=True,
    help="Seconds per experiment.",
)
@click.option(
    "--ramp-up",
    default=15,
    type=int,
    show_default=True,
    help="Ramp-up seconds at the start of the experiment.",
)
@click.option(
    "--skip-confirm",
    is_flag=True,
    default=False,
    help="Skip server restart confirmation prompt.",
)
@click.option(
    "--profiles",
    default="chatbot,code_completion,document_summarization",
    show_default=True,
    help="Comma-separated profile names to include in the simulation.",
)
@click.option(
    "--instances-per-profile",
    default=3,
    type=int,
    show_default=True,
    help="Number of virtual client instances per profile.",
)
def run_one(
    experiment_name: str,
    triton_url: str,
    model_name: str,
    output_dir: str,
    duration: int,
    ramp_up: int,
    skip_confirm: bool,
    profiles: str,
    instances_per_profile: int,
) -> None:
    """Run a single named experiment from EXPERIMENT_MATRIX."""
    # Find the experiment in the matrix
    matched = [e for e in EXPERIMENT_MATRIX if e["name"] == experiment_name]
    if not matched:
        available = ", ".join(e["name"] for e in EXPERIMENT_MATRIX)
        raise click.UsageError(
            f"Experiment '{experiment_name}' not found in EXPERIMENT_MATRIX.\n"
            f"Available: {available}"
        )
    exp = matched[0]
    profile_mix = _build_profile_mix(profiles, instances_per_profile)
    runner = ExperimentRunner(
        triton_url=triton_url,
        model_name=model_name,
        output_dir=output_dir,
        duration_seconds=duration,
        ramp_up_seconds=ramp_up,
    )
    asyncio.run(runner.run_experiment(exp, profile_mix, skip_confirm))


@main.command("list-experiments")
def list_experiments() -> None:
    """Print the experiment matrix as a rich table."""
    table = Table(
        title="Experiment Matrix",
        show_header=True,
        header_style="bold magenta",
        show_lines=True,
    )
    table.add_column("#", style="dim", justify="right", no_wrap=True)
    table.add_column("Name", style="cyan", no_wrap=True)
    table.add_column("Env Overrides", style="green")
    table.add_column("Expected Effect")

    for i, exp in enumerate(EXPERIMENT_MATRIX, start=1):
        env_str = "\n".join(
            f"{k}={v}" for k, v in exp.get("env_overrides", {}).items()
        )
        table.add_row(
            str(i),
            exp["name"],
            env_str,
            exp.get("expected_effect", ""),
        )

    console.print(table)


@main.command("compare")
@click.option(
    "--output-dir",
    default="./benchmark_results",
    show_default=True,
    help="Directory containing benchmark output files.",
)
def compare(output_dir: str) -> None:
    """Load all results from the store and print a comparison table."""
    store = ResultsStore(output_dir + "/store")
    runs = store.list_runs()

    if not runs:
        console.print(
            "[yellow]No benchmark results found in the store. "
            f"Run some experiments first (output-dir: {output_dir}/store).[/yellow]"
        )
        return

    run_ids = [entry["run_id"] for entry in runs]
    console.print(
        f"[bold]Found {len(run_ids)} result(s) in store:[/bold] "
        + ", ".join(run_ids)
    )

    # Also try to load from the harness all_results.json for a richer comparison
    all_results_path = Path(output_dir) / "all_results.json"
    if all_results_path.exists():
        try:
            with all_results_path.open("r") as fh:
                raw_list = json.load(fh)

            # Reconstruct BenchmarkResult objects from saved dicts
            from vllm_inference.benchmark import BenchmarkResult
            results: List[BenchmarkResult] = []
            for d in raw_list:
                # Filter to only keys that BenchmarkResult accepts
                valid_keys = BenchmarkResult.__dataclass_fields__.keys()
                filtered = {k: v for k, v in d.items() if k in valid_keys}
                results.append(BenchmarkResult(**filtered))

            harness = BenchmarkHarness(output_dir)
            harness.print_comparison_table(results)

            valid = [r for r in results if r.total_requests > 0]
            if valid:
                best = max(valid, key=lambda r: r.efficiency_score)
                console.print(
                    Panel(
                        f"[bold green]Best config: {best.experiment_name}[/bold green]  "
                        f"(efficiency: {best.efficiency_score:.4f})",
                        title="Recommendation",
                        expand=False,
                    )
                )
            return
        except Exception as exc:  # noqa: BLE001
            console.print(
                f"[yellow]Could not load all_results.json ({exc}); "
                "falling back to store compare.[/yellow]"
            )

    # Fallback: use store.compare for side-by-side scalar metrics
    comparison_table = store.compare(run_ids)
    console.print(comparison_table)


def _server_ready(triton_url: str) -> bool:
    """Return True if the Triton health endpoint responds 200."""
    try:
        url = triton_url.rstrip("/") + "/v2/health/ready"
        with urllib.request.urlopen(url, timeout=5) as r:
            return r.status == 200
    except Exception:
        return False


def _completed_experiments(output_dir: str) -> set:
    """Return set of experiment names that have saved results."""
    p = Path(output_dir) / "all_results.json"
    if not p.exists():
        return set()
    try:
        with p.open() as f:
            return {r["experiment_name"] for r in json.load(f)}
    except Exception:
        return set()


@main.command("next-experiment")
@click.option("--triton-url", default="http://localhost:8000", show_default=True)
@click.option("--model-name", default="vllm_model", show_default=True)
@click.option("--output-dir", default="./benchmark_results", show_default=True)
@click.option("--duration", default=120, type=int, show_default=True)
@click.option("--ramp-up", default=15, type=int, show_default=True)
@click.option("--profiles", default="chatbot,code_completion,document_summarization,batch_analytics,creative_writing", show_default=True)
@click.option("--instances-per-profile", default=2, type=int, show_default=True)
@click.option("--skip-confirm", is_flag=True, default=False)
def next_experiment(triton_url, model_name, output_dir, duration, ramp_up, profiles, instances_per_profile, skip_confirm):
    """Auto-detect and run the next unfinished experiment. Safe to call repeatedly."""
    if not _server_ready(triton_url):
        console.print(f"[red]Server not ready at {triton_url}. Start it first:[/red]")
        console.print("  bash scripts/start_server.sh")
        return

    done = _completed_experiments(output_dir)
    remaining = [e for e in EXPERIMENT_MATRIX if e["name"] not in done]

    if not remaining:
        console.print("[bold green]All experiments complete![/bold green] Run: vllm-inference benchmark compare")
        return

    exp = remaining[0]
    console.print(f"[bold]Completed:[/bold] {sorted(done) or 'none'}")
    console.print(f"[bold cyan]Next up:[/bold cyan] {exp['name']} ({len(remaining)-1} remaining after this)")

    profile_mix = _build_profile_mix(profiles, instances_per_profile)
    runner = ExperimentRunner(triton_url=triton_url, model_name=model_name,
                              output_dir=output_dir, duration_seconds=duration,
                              ramp_up_seconds=ramp_up)
    asyncio.run(runner.run_experiment(exp, profile_mix, skip_confirm))


if __name__ == "__main__":
    main()
