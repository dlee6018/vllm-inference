"""
results_store.py - Lightweight results persistence and comparison layer.

Stores benchmark run results as individual JSON files, maintains an index,
and provides comparison and export utilities.
"""

import csv
import json
import time
from pathlib import Path
from typing import Optional

from rich.console import Console
from rich.table import Table

console = Console()

# Scalar metrics expected on a BenchmarkResult dict.
# Used for comparison tables and CSV export.
BENCHMARK_SCALAR_METRICS = [
    "efficiency_score",
    "total_requests",
    "successful_requests",
    "error_rate",
    "request_rate",
    "concurrency",
    "duration_seconds",
    "ttft_p50_ms",
    "ttft_p90_ms",
    "ttft_p99_ms",
    "ttft_mean_ms",
    "itl_p50_ms",
    "itl_p90_ms",
    "itl_p99_ms",
    "itl_mean_ms",
    "tps_p50",
    "tps_p90",
    "tps_p99",
    "tps_mean",
    "tokens_per_sec_total",
]


class ResultsStore:
    """Persist, retrieve, and compare benchmark run results."""

    INDEX_FILENAME = "index.json"

    def __init__(self, store_dir: str) -> None:
        self.store_dir = Path(store_dir)
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self._index: list[dict] = self._load_index()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _index_path(self) -> Path:
        return self.store_dir / self.INDEX_FILENAME

    def _run_path(self, run_id: str) -> Path:
        return self.store_dir / f"{run_id}.json"

    def _load_index(self) -> list[dict]:
        path = self._index_path()
        if path.exists():
            try:
                with path.open("r") as fh:
                    return json.load(fh)
            except (json.JSONDecodeError, OSError):
                return []
        return []

    def _save_index(self) -> None:
        with self._index_path().open("w") as fh:
            json.dump(self._index, fh, indent=2)

    @staticmethod
    def _config_summary(result_dict: dict) -> dict:
        """Extract a compact config summary from a result dict."""
        config_keys = [
            "experiment_name",
            "model_name",
            "concurrency",
            "request_rate",
            "duration_seconds",
            "total_requests",
            "triton_url",
        ]
        return {k: result_dict[k] for k in config_keys if k in result_dict}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def add(self, result_dict: dict) -> str:
        """Persist a result dict and return its run_id."""
        experiment_name = result_dict.get("experiment_name", "run")
        ts = int(time.time())
        run_id = f"{experiment_name}_{ts}"

        # Save the full result.
        with self._run_path(run_id).open("w") as fh:
            json.dump(result_dict, fh, indent=2)

        # Build the index entry.
        entry = {
            "run_id": run_id,
            "experiment_name": experiment_name,
            "efficiency_score": result_dict.get("efficiency_score"),
            "ts": ts,
            "config_summary": self._config_summary(result_dict),
        }
        self._index.append(entry)
        self._save_index()
        return run_id

    def list_runs(self) -> list[dict]:
        """Return all index entries sorted by timestamp descending."""
        return sorted(self._index, key=lambda e: e.get("ts", 0), reverse=True)

    def get(self, run_id: str) -> dict:
        """Load and return the full result dict for a run."""
        path = self._run_path(run_id)
        if not path.exists():
            raise FileNotFoundError(f"No result found for run_id '{run_id}' at {path}")
        with path.open("r") as fh:
            return json.load(fh)

    def best(self, metric: str = "efficiency_score") -> Optional[dict]:
        """Return the full result dict for the run with the highest value of metric."""
        candidates = [e for e in self._index if e.get(metric) is not None]
        if not candidates:
            # Fall back: load all runs and check the metric directly.
            all_runs = []
            for entry in self._index:
                try:
                    data = self.get(entry["run_id"])
                    val = data.get(metric)
                    if val is not None:
                        all_runs.append((val, entry["run_id"]))
                except FileNotFoundError:
                    continue
            if not all_runs:
                return None
            best_run_id = max(all_runs, key=lambda x: x[0])[1]
            return self.get(best_run_id)

        # Use index values for the default metric or when present.
        best_entry = max(candidates, key=lambda e: e[metric])
        return self.get(best_entry["run_id"])

    def compare(self, run_ids: list[str]) -> Table:
        """
        Build a rich Table showing side-by-side scalar metrics for the given runs.

        Columns: Metric | <run_id_1> | <run_id_2> | ...
        The best (highest) value per row is highlighted in green.
        """
        if not run_ids:
            raise ValueError("run_ids must not be empty")

        # Load all requested runs.
        runs: dict[str, dict] = {}
        for rid in run_ids:
            runs[rid] = self.get(rid)

        # Collect all scalar metric names present across any run.
        all_metric_keys: list[str] = []
        seen: set[str] = set()
        # First add the canonical list in order, then any extras.
        for key in BENCHMARK_SCALAR_METRICS:
            if key not in seen:
                all_metric_keys.append(key)
                seen.add(key)
        for rid, data in runs.items():
            for key, val in data.items():
                if key not in seen and isinstance(val, (int, float)) and not isinstance(val, bool):
                    all_metric_keys.append(key)
                    seen.add(key)

        # Filter to keys that appear in at least one run.
        metric_keys = [
            k for k in all_metric_keys
            if any(isinstance(runs[rid].get(k), (int, float)) and not isinstance(runs[rid].get(k), bool)
                   for rid in run_ids)
        ]

        table = Table(
            title="Benchmark Comparison",
            show_header=True,
            header_style="bold magenta",
        )
        table.add_column("Metric", style="cyan", no_wrap=True)
        for rid in run_ids:
            # Use a short label: last part of run_id or full id if short.
            table.add_column(rid, justify="right")

        for metric in metric_keys:
            row_values: list[Optional[float]] = [
                runs[rid].get(metric) for rid in run_ids
            ]

            # Determine the best (max) value index.
            numeric = [v for v in row_values if v is not None]
            best_val = max(numeric) if numeric else None

            cells: list[str] = []
            for val in row_values:
                if val is None:
                    cells.append("[dim]-[/dim]")
                else:
                    formatted = f"{val:.4g}"
                    if best_val is not None and val == best_val and len(numeric) > 1:
                        cells.append(f"[bold green]{formatted}[/bold green]")
                    else:
                        cells.append(formatted)

            table.add_row(metric, *cells)

        return table

    def export_csv(self, output_path: str, run_ids: Optional[list[str]] = None) -> None:
        """
        Write a CSV of all (or specified) runs.

        Each row is one run; columns are run_id, experiment_name, ts,
        followed by all scalar metrics.
        """
        if run_ids is None:
            run_ids = [e["run_id"] for e in self._index]

        if not run_ids:
            console.print("[yellow]No runs to export.[/yellow]")
            return

        # Load all runs and collect union of scalar metric keys.
        loaded: list[tuple[str, dict]] = []
        extra_keys: list[str] = []
        seen_extra: set[str] = set()

        for rid in run_ids:
            try:
                data = self.get(rid)
                loaded.append((rid, data))
                for key, val in data.items():
                    if (
                        key not in seen_extra
                        and key not in {"run_id", "experiment_name", "ts"}
                        and isinstance(val, (int, float))
                        and not isinstance(val, bool)
                    ):
                        extra_keys.append(key)
                        seen_extra.add(key)
            except FileNotFoundError:
                console.print(f"[yellow]WARNING: run '{rid}' not found on disk, skipping.[/yellow]")

        # Build ordered column list.
        metric_columns: list[str] = []
        metric_seen: set[str] = set()
        for key in BENCHMARK_SCALAR_METRICS:
            if key in seen_extra and key not in metric_seen:
                metric_columns.append(key)
                metric_seen.add(key)
        for key in extra_keys:
            if key not in metric_seen:
                metric_columns.append(key)
                metric_seen.add(key)

        fieldnames = ["run_id", "experiment_name", "ts"] + metric_columns

        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            for rid, data in loaded:
                row = {
                    "run_id": rid,
                    "experiment_name": data.get("experiment_name", ""),
                    "ts": data.get("ts", ""),
                }
                for key in metric_columns:
                    row[key] = data.get(key, "")
                writer.writerow(row)

        console.print(f"[green]Exported {len(loaded)} run(s) to {output_path}[/green]")
