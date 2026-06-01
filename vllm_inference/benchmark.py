"""
benchmark.py - Benchmark harness that runs experiments, collects results,
and computes all metrics defined in the metric schema.
"""

import asyncio
import json
import math
import time
import statistics
from collections import defaultdict
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

import numpy as np
from rich.console import Console
from rich.table import Table
from rich.panel import Panel

from vllm_inference.client_simulator import RequestResult  # noqa: F401

console = Console()


# ---------------------------------------------------------------------------
# BenchmarkResult dataclass
# ---------------------------------------------------------------------------

@dataclass
class BenchmarkResult:
    experiment_name: str
    config: dict                    # env_overrides that were active
    start_time: float
    end_time: float
    total_requests: int
    successful_requests: int
    error_rate: float
    # Throughput
    total_tokens_generated: int
    system_tokens_per_sec: float    # total_tokens / wall_time
    # TTFT stats (ms)
    ttft_p50: float
    ttft_p90: float
    ttft_p99: float
    ttft_mean: float
    # ITL stats (ms)
    itl_p50: float
    itl_p90: float
    itl_p99: float
    itl_mean: float
    # E2E latency stats (ms)
    e2e_p50: float
    e2e_p90: float
    e2e_p99: float
    # Per-profile breakdown: dict of profile_name -> sub-stats dict
    per_profile: dict
    # Efficiency score
    efficiency_score: float
    # Raw request results path (for later analysis)
    results_file: str


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _safe_percentile(arr: list[float], p: float) -> float:
    """Return the p-th percentile of arr, or 0.0 if arr is empty."""
    if not arr:
        return 0.0
    return float(np.percentile(arr, p))


def _safe_mean(arr: list[float]) -> float:
    if not arr:
        return 0.0
    return float(np.mean(arr))


def _compute_profile_stats(requests: list[dict]) -> dict:
    """
    Given a list of per-request dicts (already filtered to successful),
    compute the sub-stats dict used in per_profile and aggregate output.
    """
    successful = [r for r in requests if r.get("error") is None]
    total = len(requests)
    n_ok = len(successful)
    errors = total - n_ok
    error_rate = errors / total if total > 0 else 0.0

    ttft_vals = [r["ttft_ms"] for r in successful if r.get("ttft_ms") is not None]
    # Flatten all per-token ITL values across requests
    itl_flat = []
    for r in successful:
        itl_arr = r.get("itl_ms_per_token") or []
        itl_flat.extend(itl_arr)

    e2e_vals = [r["e2e_latency_ms"] for r in successful if r.get("e2e_latency_ms") is not None]
    output_tokens = [r.get("output_tokens", 0) for r in successful]
    prompt_tokens = [r.get("prompt_tokens", 0) for r in successful]

    wall_start = min((r["start_time_unix"] for r in successful), default=0.0)
    wall_end = max(
        (r["start_time_unix"] + r["e2e_latency_ms"] / 1000.0
         for r in successful if r.get("e2e_latency_ms") is not None),
        default=wall_start,
    )
    wall_time = max(wall_end - wall_start, 1e-6)

    total_output = sum(output_tokens)
    total_prompt = sum(prompt_tokens)

    return {
        "total_requests": total,
        "successful_requests": n_ok,
        "error_rate": error_rate,
        "throughput_tokens_per_sec": total_output / wall_time,
        "throughput_prompt_tokens_per_sec": total_prompt / wall_time,
        "ttft_p50_ms": _safe_percentile(ttft_vals, 50),
        "ttft_p90_ms": _safe_percentile(ttft_vals, 90),
        "ttft_p99_ms": _safe_percentile(ttft_vals, 99),
        "ttft_mean_ms": _safe_mean(ttft_vals),
        "itl_p50_ms": _safe_percentile(itl_flat, 50),
        "itl_p90_ms": _safe_percentile(itl_flat, 90),
        "itl_p99_ms": _safe_percentile(itl_flat, 99),
        "itl_mean_ms": _safe_mean(itl_flat),
        "e2e_p50_ms": _safe_percentile(e2e_vals, 50),
        "e2e_p90_ms": _safe_percentile(e2e_vals, 90),
        "e2e_p99_ms": _safe_percentile(e2e_vals, 99),
        "total_tokens_generated": total_output,
    }


# ---------------------------------------------------------------------------
# BenchmarkHarness
# ---------------------------------------------------------------------------

class BenchmarkHarness:
    """
    Collects RequestMetrics from one or more experiment runs, computes the
    full metric schema, persists results to disk, and renders Rich tables.
    """

    def __init__(self, output_dir: str):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.runs: list[BenchmarkResult] = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def compute_metrics(
        self,
        experiment_name: str,
        config: dict,
        request_results: list,  # list of RequestMetrics dataclass instances
        wall_time: float,
    ) -> BenchmarkResult:
        """
        Convert a list of RequestMetrics objects into a BenchmarkResult.

        Parameters
        ----------
        experiment_name : str
            Human-readable name for this experiment run.
        config : dict
            The env_overrides / vLLM config that was active during the run.
        request_results : list[RequestMetrics]
            Raw RequestMetrics instances produced by LoadGenerator.
        wall_time : float
            Total elapsed wall-clock seconds for the measurement window.
        """
        # ---- Build per-request dicts matching the metric schema ----------
        per_request_list: list[dict] = []

        for rm in request_results:
            # RequestResult stores first_token_time and end_time as absolute perf_counter values
            ttft_ms: Optional[float] = None
            if rm.first_token_time is not None:
                ttft_ms = (rm.first_token_time - rm.start_time) * 1000.0

            itl_ms: list[float] = [t * 1000.0 for t in (rm.inter_token_times or [])]
            itl_mean_ms: Optional[float] = (
                float(np.mean(itl_ms)) if len(itl_ms) >= 1 else None
            )
            itl_p90_ms: Optional[float] = (
                float(np.percentile(itl_ms, 90)) if len(itl_ms) >= 1 else None
            )

            e2e_latency_ms: Optional[float] = None
            if rm.end_time is not None:
                e2e_latency_ms = (rm.end_time - rm.start_time) * 1000.0

            # queue_wait_ms: e2e - (ttft + itl_mean * output_tokens)
            queue_wait_ms: Optional[float] = None
            if (
                e2e_latency_ms is not None
                and ttft_ms is not None
                and itl_mean_ms is not None
                and rm.tokens_generated > 0
            ):
                decode_estimate = itl_mean_ms * rm.tokens_generated
                queue_wait_ms = max(0.0, e2e_latency_ms - (ttft_ms + decode_estimate))

            profile = rm.client_profile

            per_request_list.append({
                "request_id": rm.request_id,
                "profile": profile,
                "experiment": experiment_name,
                "prompt_tokens": rm.prompt_tokens,
                "output_tokens": rm.tokens_generated,
                "ttft_ms": ttft_ms,
                "itl_ms_per_token": itl_ms,
                "itl_mean_ms": itl_mean_ms,
                "itl_p90_ms": itl_p90_ms,
                "e2e_latency_ms": e2e_latency_ms,
                "queue_wait_ms": queue_wait_ms,
                "start_time_unix": rm.start_time,
                "error": rm.error,
            })

        # ---- Aggregate stats -------------------------------------------
        successful = [r for r in per_request_list if r["error"] is None]
        total = len(per_request_list)
        n_ok = len(successful)
        errors = total - n_ok
        error_rate = errors / total if total > 0 else 0.0

        output_tokens_list = [r["output_tokens"] for r in successful]
        prompt_tokens_list = [r["prompt_tokens"] for r in successful]
        total_output_tokens = sum(output_tokens_list)
        total_prompt_tokens = sum(prompt_tokens_list)

        system_tokens_per_sec = total_output_tokens / max(wall_time, 1e-6)

        ttft_vals = [r["ttft_ms"] for r in successful if r["ttft_ms"] is not None]
        itl_flat = []
        for r in successful:
            itl_flat.extend(r["itl_ms_per_token"])
        e2e_vals = [r["e2e_latency_ms"] for r in successful if r["e2e_latency_ms"] is not None]

        ttft_p50 = _safe_percentile(ttft_vals, 50)
        ttft_p90 = _safe_percentile(ttft_vals, 90)
        ttft_p99 = _safe_percentile(ttft_vals, 99)
        ttft_mean = _safe_mean(ttft_vals)

        itl_p50 = _safe_percentile(itl_flat, 50)
        itl_p90 = _safe_percentile(itl_flat, 90)
        itl_p99 = _safe_percentile(itl_flat, 99)
        itl_mean = _safe_mean(itl_flat)

        e2e_p50 = _safe_percentile(e2e_vals, 50)
        e2e_p90 = _safe_percentile(e2e_vals, 90)
        e2e_p99 = _safe_percentile(e2e_vals, 99)

        # ---- Per-profile breakdown ------------------------------------
        by_profile: dict[str, list[dict]] = defaultdict(list)
        for r in per_request_list:
            by_profile[r["profile"]].append(r)

        per_profile: dict[str, dict] = {}
        for profile_name, reqs in by_profile.items():
            per_profile[profile_name] = _compute_profile_stats(reqs)

        # ---- Efficiency score -----------------------------------------
        # Baseline targets: 1000 tok/s and P99 TTFT of 500 ms.
        # Score > 1 means beating the target on both axes.
        efficiency_score = (system_tokens_per_sec / 1000.0) / max(
            ttft_p99 / 500.0, 0.001
        )

        # ---- Window timestamps ----------------------------------------
        start_time = (
            min(r["start_time_unix"] for r in per_request_list)
            if per_request_list
            else time.time()
        )
        end_time = start_time + wall_time

        # ---- Persist raw request results ------------------------------
        raw_path = self.output_dir / f"{experiment_name}_raw.json"
        with open(raw_path, "w") as fh:
            json.dump(per_request_list, fh, indent=2)

        result = BenchmarkResult(
            experiment_name=experiment_name,
            config=config,
            start_time=start_time,
            end_time=end_time,
            total_requests=total,
            successful_requests=n_ok,
            error_rate=error_rate,
            total_tokens_generated=total_output_tokens,
            system_tokens_per_sec=system_tokens_per_sec,
            ttft_p50=ttft_p50,
            ttft_p90=ttft_p90,
            ttft_p99=ttft_p99,
            ttft_mean=ttft_mean,
            itl_p50=itl_p50,
            itl_p90=itl_p90,
            itl_p99=itl_p99,
            itl_mean=itl_mean,
            e2e_p50=e2e_p50,
            e2e_p90=e2e_p90,
            e2e_p99=e2e_p99,
            per_profile=per_profile,
            efficiency_score=efficiency_score,
            results_file=str(raw_path),
        )
        return result

    def save_result(self, result: BenchmarkResult) -> None:
        """
        Append result to the consolidated all_results.json (loading prior
        runs from disk so single-experiment run-one calls accumulate correctly).
        """
        # Per-experiment result file
        result_path = self.output_dir / f"{result.experiment_name}_result.json"
        with open(result_path, "w") as fh:
            json.dump(asdict(result), fh, indent=2)

        # Load existing consolidated results, upsert this experiment's entry
        all_path = self.output_dir / "all_results.json"
        existing: list[dict] = []
        if all_path.exists():
            try:
                with all_path.open() as fh:
                    existing = json.load(fh)
            except Exception:
                existing = []

        # Replace existing entry for this experiment or append
        new_entry = asdict(result)
        updated = [e for e in existing if e.get("experiment_name") != result.experiment_name]
        updated.append(new_entry)

        with open(all_path, "w") as fh:
            json.dump(updated, fh, indent=2)

        console.print(
            f"[green]Saved result for '{result.experiment_name}' "
            f"-> {result_path}[/green]"
        )

    def print_comparison_table(self, results: list[BenchmarkResult]) -> None:
        """
        Print a Rich table comparing multiple BenchmarkResult objects.
        Sorted by efficiency_score descending; best row highlighted in green.
        """
        if not results:
            console.print("[yellow]No results to compare.[/yellow]")
            return

        sorted_results = sorted(results, key=lambda r: r.efficiency_score, reverse=True)
        best_name = sorted_results[0].experiment_name

        table = Table(
            title="Experiment Comparison",
            show_header=True,
            header_style="bold magenta",
        )
        table.add_column("Experiment", style="cyan", no_wrap=True)
        table.add_column("Tok/s", justify="right")
        table.add_column("TTFT P50 (ms)", justify="right")
        table.add_column("TTFT P99 (ms)", justify="right")
        table.add_column("ITL P50 (ms)", justify="right")
        table.add_column("ITL P99 (ms)", justify="right")
        table.add_column("E2E P99 (ms)", justify="right")
        table.add_column("Error %", justify="right")
        table.add_column("Efficiency", justify="right")

        for r in sorted_results:
            is_best = r.experiment_name == best_name
            style = "bold green" if is_best else ""

            table.add_row(
                r.experiment_name,
                f"{r.system_tokens_per_sec:.1f}",
                f"{r.ttft_p50:.1f}",
                f"{r.ttft_p99:.1f}",
                f"{r.itl_p50:.1f}",
                f"{r.itl_p99:.1f}",
                f"{r.e2e_p99:.1f}",
                f"{r.error_rate * 100:.2f}%",
                f"{r.efficiency_score:.3f}",
                style=style,
            )

        console.print(table)

    def print_single_result(self, result: BenchmarkResult) -> None:
        """
        Print a Rich panel with overview stats and a per-profile breakdown table.
        """
        wall_time = result.end_time - result.start_time

        overview_lines = [
            f"[bold]Experiment:[/bold]        {result.experiment_name}",
            f"[bold]Wall time:[/bold]         {wall_time:.1f}s",
            f"[bold]Total requests:[/bold]    {result.total_requests}",
            f"[bold]Successful:[/bold]        {result.successful_requests}",
            f"[bold]Error rate:[/bold]        {result.error_rate * 100:.2f}%",
            "",
            f"[bold]Output tokens:[/bold]     {result.total_tokens_generated:,}",
            f"[bold]Throughput:[/bold]        {result.system_tokens_per_sec:.1f} tok/s",
            "",
            f"[bold]TTFT (ms):[/bold]         P50={result.ttft_p50:.1f}  P90={result.ttft_p90:.1f}  P99={result.ttft_p99:.1f}  mean={result.ttft_mean:.1f}",
            f"[bold]ITL  (ms):[/bold]         P50={result.itl_p50:.1f}  P90={result.itl_p90:.1f}  P99={result.itl_p99:.1f}  mean={result.itl_mean:.1f}",
            f"[bold]E2E  (ms):[/bold]         P50={result.e2e_p50:.1f}  P90={result.e2e_p90:.1f}  P99={result.e2e_p99:.1f}",
            "",
            f"[bold]Efficiency score:[/bold]  {result.efficiency_score:.4f}",
            f"[bold]Raw results:[/bold]       {result.results_file}",
        ]

        console.print(
            Panel(
                "\n".join(overview_lines),
                title=f"[bold cyan]Benchmark: {result.experiment_name}[/bold cyan]",
                expand=False,
            )
        )

        if not result.per_profile:
            return

        profile_table = Table(
            title="Per-Profile Breakdown",
            show_header=True,
            header_style="bold blue",
        )
        profile_table.add_column("Profile", style="cyan", no_wrap=True)
        profile_table.add_column("Requests", justify="right")
        profile_table.add_column("Errors", justify="right")
        profile_table.add_column("Tok/s", justify="right")
        profile_table.add_column("TTFT P50 (ms)", justify="right")
        profile_table.add_column("TTFT P99 (ms)", justify="right")
        profile_table.add_column("ITL P50 (ms)", justify="right")
        profile_table.add_column("ITL P99 (ms)", justify="right")
        profile_table.add_column("E2E P99 (ms)", justify="right")

        for profile_name, stats in sorted(result.per_profile.items()):
            n_total = stats.get("total_requests", 0)
            n_ok = stats.get("successful_requests", 0)
            n_err = n_total - n_ok
            profile_table.add_row(
                profile_name,
                str(n_total),
                str(n_err),
                f"{stats.get('throughput_tokens_per_sec', 0.0):.1f}",
                f"{stats.get('ttft_p50_ms', 0.0):.1f}",
                f"{stats.get('ttft_p99_ms', 0.0):.1f}",
                f"{stats.get('itl_p50_ms', 0.0):.1f}",
                f"{stats.get('itl_p99_ms', 0.0):.1f}",
                f"{stats.get('e2e_p99_ms', 0.0):.1f}",
            )

        console.print(profile_table)

    # ------------------------------------------------------------------
    # Aggregate metric-schema output (for external consumption)
    # ------------------------------------------------------------------

    def build_aggregate_record(
        self,
        result: BenchmarkResult,
        monitor_records: Optional[list[dict]] = None,
        profile: str = "all",
        max_tokens_per_sec_baseline: float = 1000.0,
        target_ttft_ms: float = 500.0,
    ) -> dict:
        """
        Build the aggregate metric schema dict as defined in the spec.

        Parameters
        ----------
        result : BenchmarkResult
        monitor_records : optional list of JSONL dicts from MetricsMonitor
        profile : profile name or 'all'
        max_tokens_per_sec_baseline : peak throughput from the baseline experiment
        target_ttft_ms : profile-specific TTFT SLA in milliseconds
        """
        window_start = result.start_time
        window_end = result.end_time
        window_duration = max(window_end - window_start, 1e-6)

        # Choose stats source
        if profile == "all" or profile not in result.per_profile:
            stats = {
                "total_requests": result.total_requests,
                "successful_requests": result.successful_requests,
                "error_rate": result.error_rate,
                "throughput_tokens_per_sec": result.system_tokens_per_sec,
                "throughput_prompt_tokens_per_sec": 0.0,  # not tracked at top level
                "ttft_p50_ms": result.ttft_p50,
                "ttft_p90_ms": result.ttft_p90,
                "ttft_p99_ms": result.ttft_p99,
                "ttft_mean_ms": result.ttft_mean,
                "itl_p50_ms": result.itl_p50,
                "itl_p90_ms": result.itl_p90,
                "itl_p99_ms": result.itl_p99,
                "itl_mean_ms": result.itl_mean,
                "e2e_p50_ms": result.e2e_p50,
                "e2e_p90_ms": result.e2e_p90,
                "e2e_p99_ms": result.e2e_p99,
            }
        else:
            stats = result.per_profile[profile]

        # Build KV cache and queue-depth curves from MetricsMonitor records
        kv_cache_curve: list[dict] = []
        queue_depth_curve: list[dict] = []
        swap_events: int = 0

        if monitor_records:
            for rec in monitor_records:
                if "error" in rec:
                    continue
                elapsed = rec.get("elapsed_seconds", 0.0)
                kv_cache_curve.append({
                    "elapsed_seconds": elapsed,
                    "kv_cache_pct": rec.get("kv_cache_pct", 0.0),
                })
                queue_depth_curve.append({
                    "elapsed_seconds": elapsed,
                    "active_requests": rec.get("active_requests", 0),
                    "waiting_requests": rec.get("waiting_requests", 0),
                    "swapped_requests": rec.get("swapped_requests", 0),
                })
                if rec.get("swapped_requests", 0) > 0:
                    swap_events += 1

        # Efficiency score using schema formula
        tps = stats.get("throughput_tokens_per_sec", result.system_tokens_per_sec)
        ttft_p99 = stats.get("ttft_p99_ms", result.ttft_p99)
        efficiency_score = (tps / max(max_tokens_per_sec_baseline, 1e-6)) / max(
            ttft_p99 / max(target_ttft_ms, 1e-6), 0.001
        )

        return {
            "experiment": result.experiment_name,
            "profile": profile,
            "window_start_unix": window_start,
            "window_end_unix": window_end,
            "total_requests": stats.get("total_requests", result.total_requests),
            "successful_requests": stats.get("successful_requests", result.successful_requests),
            "error_rate": stats.get("error_rate", result.error_rate),
            "throughput_tokens_per_sec": stats.get("throughput_tokens_per_sec", result.system_tokens_per_sec),
            "throughput_prompt_tokens_per_sec": stats.get("throughput_prompt_tokens_per_sec", 0.0),
            "ttft_p50_ms": stats.get("ttft_p50_ms", result.ttft_p50),
            "ttft_p90_ms": stats.get("ttft_p90_ms", result.ttft_p90),
            "ttft_p99_ms": stats.get("ttft_p99_ms", result.ttft_p99),
            "ttft_mean_ms": stats.get("ttft_mean_ms", result.ttft_mean),
            "itl_p50_ms": stats.get("itl_p50_ms", result.itl_p50),
            "itl_p90_ms": stats.get("itl_p90_ms", result.itl_p90),
            "itl_p99_ms": stats.get("itl_p99_ms", result.itl_p99),
            "itl_mean_ms": stats.get("itl_mean_ms", result.itl_mean),
            "e2e_p50_ms": stats.get("e2e_p50_ms", result.e2e_p50),
            "e2e_p90_ms": stats.get("e2e_p90_ms", result.e2e_p90),
            "e2e_p99_ms": stats.get("e2e_p99_ms", result.e2e_p99),
            "kv_cache_utilization_curve": kv_cache_curve,
            "queue_depth_curve": queue_depth_curve,
            "swap_events": swap_events,
            "efficiency_score": efficiency_score,
        }


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """Print usage info when benchmark.py is run directly."""
    console.print(
        "[bold cyan]BenchmarkHarness[/bold cyan] — import and use programmatically, "
        "or invoke via [bold]experiment_runner.py[/bold]."
    )


if __name__ == "__main__":
    main()
