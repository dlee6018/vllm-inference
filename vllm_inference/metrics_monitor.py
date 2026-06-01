"""
metrics_monitor.py - Simple structured logger for vLLM / Triton metrics.

Polls Triton's built-in /metrics endpoint (no Prometheus server needed)
and emits JSON log lines to stdout and optionally a file.
"""

import asyncio
import json
import time
from collections import deque

import aiohttp
import click
from rich.console import Console
from rich.table import Table

console = Console()

METRICS_OF_INTEREST = {
    "vllm:gpu_cache_usage_perc": "kv_cache_pct",
    "vllm:num_requests_running": "active_requests",
    "vllm:num_requests_waiting": "waiting_requests",
    "vllm:num_requests_swapped": "swapped_requests",
    "vllm:generation_tokens_total": "_tokens_total",  # used for rate, not logged raw
}

# Tracks which missing-metric warnings have already been emitted.
_seen_warnings: set[str] = set()


def _parse_prometheus_text(text: str) -> dict[str, float]:
    result: dict[str, float] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        brace = parts[0].find("{")
        base = parts[0][:brace] if brace != -1 else parts[0]
        try:
            val = float(parts[1])
        except ValueError:
            continue
        result[base] = result.get(base, 0.0) + val
    return result


def _get(raw: dict[str, float], colon_key: str, default: float = 0.0) -> float:
    """Look up a vLLM metric by its colon-namespaced key, falling back to the
    underscore form used by older vLLM versions (e.g. 'vllm_gpu_cache_usage_perc').
    Emits a one-time warning when neither form is present in the scraped data.
    """
    if colon_key in raw:
        return raw[colon_key]
    underscore_key = colon_key.replace(":", "_", 1)
    if underscore_key in raw:
        return raw[underscore_key]
    # Neither form present — warn once.
    if colon_key not in _seen_warnings:
        _seen_warnings.add(colon_key)
        console.print(
            f"[yellow]WARNING: metric '{colon_key}' (nor '{underscore_key}') "
            f"found in scraped data; defaulting to {default}[/yellow]"
        )
    return default


class MetricsMonitor:
    def __init__(self, triton_url: str, interval: float, output_file: str | None):
        self.metrics_url = triton_url.rstrip("/") + "/metrics"
        self.interval = interval
        self.output_file = output_file
        self._last_tokens: float | None = None
        self._last_ts: float | None = None
        self._token_rate: float = 0.0
        self._kv_history: deque[float] = deque(maxlen=30)
        self._start_ts: float = time.monotonic()

    def _log(self, record: dict) -> None:
        line = json.dumps(record)
        console.print(line)
        if self.output_file:
            with open(self.output_file, "a") as f:
                f.write(line + "\n")

    async def _scrape(self, session: aiohttp.ClientSession) -> dict[str, float]:
        async with session.get(self.metrics_url, timeout=aiohttp.ClientTimeout(total=5)) as r:
            r.raise_for_status()
            return _parse_prometheus_text(await r.text())

    def _compute_token_rate(self, raw: dict[str, float]) -> float:
        tokens = _get(raw, "vllm:generation_tokens_total", 0.0)
        now = time.monotonic()
        rate = 0.0
        if self._last_tokens is not None and self._last_ts is not None:
            dt = now - self._last_ts
            if dt > 0:
                rate = max(0.0, (tokens - self._last_tokens) / dt)
        self._last_tokens = tokens
        self._last_ts = now
        return rate

    async def run(self) -> None:
        if self.output_file:
            console.print(f"[dim]Logging to {self.output_file}[/dim]")
        console.print(f"[dim]Polling {self.metrics_url} every {self.interval}s  (Ctrl-C to stop)[/dim]\n")

        connector = aiohttp.TCPConnector(limit=4)
        async with aiohttp.ClientSession(connector=connector) as session:
            while True:
                t0 = time.monotonic()
                try:
                    raw = await self._scrape(session)
                    rate = self._compute_token_rate(raw)
                    kv = _get(raw, "vllm:gpu_cache_usage_perc", 0.0)
                    self._kv_history.append(kv)

                    swapped = int(_get(raw, "vllm:num_requests_swapped", 0.0))

                    # Derive severity level.
                    level = "INFO"
                    if kv > 85 or swapped > 0:
                        level = "WARN"
                    if kv > 95 or swapped > 0:
                        level = "CRIT"

                    elapsed_seconds = round(time.monotonic() - self._start_ts, 1)

                    record = {
                        "level": level,
                        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                        "elapsed_seconds": elapsed_seconds,
                        "kv_cache_pct": round(kv, 2),
                        "active_requests": int(_get(raw, "vllm:num_requests_running", 0.0)),
                        "waiting_requests": int(_get(raw, "vllm:num_requests_waiting", 0.0)),
                        "swapped_requests": swapped,
                        "tokens_per_sec": round(rate, 1),
                    }
                    self._log(record)

                except aiohttp.ClientError as exc:
                    elapsed_seconds = round(time.monotonic() - self._start_ts, 1)
                    self._log({
                        "level": "ERROR",
                        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                        "elapsed_seconds": elapsed_seconds,
                        "error": str(exc),
                    })

                elapsed = time.monotonic() - t0
                await asyncio.sleep(max(0.0, self.interval - elapsed))

    def print_final_summary(self, results: list[dict]) -> None:
        if not results:
            return
        table = Table(title="Metrics Summary", show_header=True, header_style="bold magenta")
        table.add_column("Metric", style="cyan")
        table.add_column("Min", justify="right")
        table.add_column("Max", justify="right")
        table.add_column("Last", justify="right")

        for key in ("kv_cache_pct", "active_requests", "waiting_requests", "tokens_per_sec"):
            vals = [r[key] for r in results if key in r]
            if vals:
                table.add_row(key, str(min(vals)), str(max(vals)), str(vals[-1]))
        console.print(table)


@click.command()
@click.option("--triton-url", default="http://localhost:8002", show_default=True,
              help="Triton metrics base URL (port 8002 by default).")
@click.option("--interval", default=5.0, type=float, show_default=True,
              help="Polling interval in seconds.")
@click.option("--output-file", default=None,
              type=click.Path(dir_okay=False, writable=True),
              help="Optional path to append JSONL log lines.")
def main(triton_url: str, interval: float, output_file: str | None) -> None:
    """Poll Triton/vLLM metrics and emit structured JSON log lines."""
    asyncio.run(MetricsMonitor(triton_url, interval, output_file).run())


if __name__ == "__main__":
    main()
