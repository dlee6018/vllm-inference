"""
live_dashboard.py - Live Rich terminal dashboard for benchmark experiments.

Displays real-time stats (TTFT, ITL, throughput, per-profile counts) as requests
complete during a MultiClientSimulator run.  Updated every 2 seconds.

Usage (embedded):
    dashboard = LiveDashboard("my-experiment", ["chat", "code", "batch"])
    with dashboard:
        # pass to MultiClientSimulator …
        simulator.run(dashboard=dashboard)

Usage (standalone demo):
    python -m vllm_inference.live_dashboard
"""

from __future__ import annotations

import threading
import time
from collections import deque
from typing import TYPE_CHECKING, Dict, List, Optional

import numpy as np
from rich.columns import Columns
from rich.console import Console
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

if TYPE_CHECKING:
    from vllm_inference.client_simulator import RequestResult


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _percentile(data: deque, p: float) -> Optional[float]:
    """Return the p-th percentile of *data* or None if empty."""
    if not data:
        return None
    return float(np.percentile(list(data), p))


def _fmt_ms(value: Optional[float], decimals: int = 1) -> str:
    if value is None:
        return "—"
    return f"{value:.{decimals}f} ms"


def _ttft_color(value_ms: float, target_ms: float) -> str:
    if value_ms < target_ms:
        return "green"
    if value_ms < 2 * target_ms:
        return "yellow"
    return "red"


# ---------------------------------------------------------------------------
# LiveDashboard
# ---------------------------------------------------------------------------

class LiveDashboard:
    """
    Thread-safe live dashboard that renders inside a Rich Live context.

    Parameters
    ----------
    experiment_name:
        Human-readable name shown in the top bar.
    profiles:
        List of client-profile names to track individually.
    target_ttft_ms:
        SLO for time-to-first-token.  Used for colour coding.
    target_tps:
        SLO for aggregate output-token throughput (tokens/s).
    refresh_per_second:
        How many times per second Rich redraws the display.
    """

    def __init__(
        self,
        experiment_name: str,
        profiles: List[str],
        target_ttft_ms: float = 500.0,
        target_tps: float = 1000.0,
        refresh_per_second: float = 0.5,  # 1 / 2 seconds
    ) -> None:
        self.experiment_name = experiment_name
        self.profiles = list(profiles)
        self.target_ttft_ms = target_ttft_ms
        self.target_tps = target_tps
        self._refresh_per_second = refresh_per_second

        # Rolling windows
        self.ttft_window: deque = deque(maxlen=100)   # ms values
        self.itl_window: deque = deque(maxlen=500)    # ms values
        self.tps_window: deque = deque(maxlen=60)     # (timestamp, tokens) pairs

        # Counters
        self.completed: int = 0
        self.errors: int = 0
        self._profile_counts: Dict[str, int] = {p: 0 for p in profiles}

        self._lock = threading.Lock()
        self._live: Optional[Live] = None
        self._start_time: float = 0.0
        self._console = Console()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def record(self, result: "RequestResult") -> None:
        """Thread-safe update from a completed (or failed) request."""
        with self._lock:
            if result.error:
                self.errors += 1
            else:
                self.completed += 1
                # TTFT
                ttft = result.ttft_ms
                if ttft is not None:
                    self.ttft_window.append(ttft)
                # ITL — add every inter-token interval
                for itl_s in result.inter_token_times:
                    self.itl_window.append(itl_s * 1000.0)  # → ms
                # Throughput sample
                if result.end_time is not None and result.tokens_generated:
                    self.tps_window.append((result.end_time, result.tokens_generated))

            profile = result.client_profile
            if profile in self._profile_counts:
                self._profile_counts[profile] += 1
            else:
                self._profile_counts[profile] = 1

    # ------------------------------------------------------------------
    # Layout builders
    # ------------------------------------------------------------------

    def _elapsed_str(self) -> str:
        elapsed = time.monotonic() - self._start_time
        h = int(elapsed // 3600)
        m = int((elapsed % 3600) // 60)
        s = int(elapsed % 60)
        if h:
            return f"{h}h {m:02d}m {s:02d}s"
        return f"{m:02d}m {s:02d}s"

    def _build_header(self) -> Panel:
        with self._lock:
            completed = self.completed
            errors = self.errors
        total = completed + errors
        error_rate = (errors / total * 100) if total else 0.0

        header_text = Text()
        header_text.append("  Experiment: ", style="bold white")
        header_text.append(self.experiment_name, style="bold cyan")
        header_text.append("   Elapsed: ", style="bold white")
        header_text.append(self._elapsed_str(), style="bold yellow")
        header_text.append("   Completed: ", style="bold white")
        header_text.append(str(completed), style="bold green")
        header_text.append("   Errors: ", style="bold white")
        err_style = "bold red" if errors else "green"
        header_text.append(f"{errors} ({error_rate:.1f}%)", style=err_style)

        return Panel(header_text, style="bold blue")

    def _build_latency_panel(self) -> Panel:
        with self._lock:
            ttft_list = list(self.ttft_window)
            itl_list = list(self.itl_window)

        table = Table(show_header=True, header_style="bold magenta", box=None, padding=(0, 2))
        table.add_column("Metric", style="bold white", no_wrap=True)
        table.add_column("P50", justify="right")
        table.add_column("P90", justify="right")
        table.add_column("P99", justify="right")
        table.add_column("N", justify="right", style="dim")

        # TTFT row
        p50 = _percentile(ttft_list, 50)
        p90 = _percentile(ttft_list, 90)
        p99 = _percentile(ttft_list, 99)

        def _ttft_text(v: Optional[float]) -> Text:
            if v is None:
                return Text("—", style="dim")
            color = _ttft_color(v, self.target_ttft_ms)
            return Text(_fmt_ms(v), style=color)

        table.add_row(
            "TTFT",
            _ttft_text(p50),
            _ttft_text(p90),
            _ttft_text(p99),
            str(len(ttft_list)),
        )

        # ITL row
        ip50 = _percentile(itl_list, 50)
        ip90 = _percentile(itl_list, 90)
        table.add_row(
            "ITL",
            Text(_fmt_ms(ip50), style="cyan"),
            Text(_fmt_ms(ip90), style="cyan"),
            Text("—", style="dim"),
            str(len(itl_list)),
        )

        return Panel(table, title="[bold]Latency[/bold]", border_style="cyan")

    def _compute_rolling_tps(self) -> float:
        """Compute tokens/s over the rolling tps_window (last 60 samples)."""
        with self._lock:
            samples = list(self.tps_window)

        if len(samples) < 2:
            return 0.0

        # Window is (timestamp, tokens); sum tokens over elapsed wall time
        oldest_ts = samples[0][0]
        newest_ts = samples[-1][0]
        duration = newest_ts - oldest_ts
        if duration <= 0:
            return 0.0
        total_tokens = sum(t for _, t in samples)
        return total_tokens / duration

    def _build_throughput_panel(self) -> Panel:
        tps = self._compute_rolling_tps()
        tps_color = "green" if tps >= self.target_tps else ("yellow" if tps >= self.target_tps * 0.5 else "red")

        text = Text()
        text.append("Rolling tok/s: ", style="bold white")
        text.append(f"{tps:,.1f}", style=f"bold {tps_color}")
        text.append(f"  (target: {self.target_tps:,.0f})", style="dim")

        return Panel(text, title="[bold]Throughput[/bold]", border_style="green")

    def _build_profile_panel(self) -> Panel:
        with self._lock:
            counts = dict(self._profile_counts)

        table = Table(show_header=True, header_style="bold magenta", box=None, padding=(0, 2))
        table.add_column("Profile", style="bold white")
        table.add_column("Requests", justify="right", style="cyan")

        for profile in self.profiles:
            table.add_row(profile, str(counts.get(profile, 0)))

        # Also show any profiles that appeared but were not pre-declared
        extra = sorted(k for k in counts if k not in self.profiles)
        for profile in extra:
            table.add_row(f"[dim]{profile}[/dim]", str(counts[profile]))

        return Panel(table, title="[bold]Per-Profile Counts[/bold]", border_style="magenta")

    def _build_layout(self) -> Layout:
        layout = Layout()

        layout.split_column(
            Layout(name="header", size=3),
            Layout(name="row1", size=8),
            Layout(name="row2", size=8),
        )

        layout["row1"].split_row(
            Layout(name="latency"),
            Layout(name="throughput"),
        )

        layout["row2"].split_row(
            Layout(name="profile"),
            Layout(name="spacer"),
        )

        layout["header"].update(self._build_header())
        layout["latency"].update(self._build_latency_panel())
        layout["throughput"].update(self._build_throughput_panel())
        layout["profile"].update(self._build_profile_panel())
        layout["spacer"].update(Panel("", border_style="dim"))

        return layout

    # ------------------------------------------------------------------
    # Context manager
    # ------------------------------------------------------------------

    def __enter__(self) -> "LiveDashboard":
        self._start_time = time.monotonic()
        self._live = Live(
            self._build_layout(),
            console=self._console,
            refresh_per_second=self._refresh_per_second,
            screen=False,
        )
        self._live.__enter__()
        # Start a background thread that pushes layout updates
        self._stop_event = threading.Event()
        self._update_thread = threading.Thread(target=self._update_loop, daemon=True)
        self._update_thread.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if hasattr(self, "_stop_event"):
            self._stop_event.set()
        if hasattr(self, "_update_thread"):
            self._update_thread.join(timeout=5)
        if self._live is not None:
            # Final render
            self._live.update(self._build_layout())
            self._live.__exit__(exc_type, exc_val, exc_tb)
            self._live = None

    def _update_loop(self) -> None:
        interval = 1.0 / max(self._refresh_per_second, 0.1)
        while not self._stop_event.is_set():
            if self._live is not None:
                self._live.update(self._build_layout())
            self._stop_event.wait(timeout=interval)


# ---------------------------------------------------------------------------
# Standalone demo
# ---------------------------------------------------------------------------

def _run_demo() -> None:
    """Generate fake data every 100 ms and display the live dashboard."""
    import random
    from dataclasses import dataclass, field
    from typing import List as _List, Optional as _Optional

    # Minimal stand-in for RequestResult so we don't need the real simulator
    @dataclass
    class FakeResult:
        request_id: str
        client_profile: str
        prompt_tokens: int
        target_output_tokens: int
        tokens_generated: int
        start_time: float
        first_token_time: _Optional[float]
        end_time: _Optional[float]
        inter_token_times: _List[float]
        error: _Optional[str]

        @property
        def ttft_ms(self):
            if self.first_token_time is None:
                return None
            return (self.first_token_time - self.start_time) * 1000.0

        @property
        def avg_itl_ms(self):
            if not self.inter_token_times:
                return None
            return float(np.mean(self.inter_token_times)) * 1000.0

    profiles = ["chat", "code-gen", "summarisation", "batch"]
    dashboard = LiveDashboard(
        experiment_name="[DEMO] fake benchmark",
        profiles=profiles,
        target_ttft_ms=500,
        target_tps=800,
    )

    console = Console()
    console.print("[bold cyan]Running live dashboard demo.  Press Ctrl+C to exit.[/bold cyan]")

    with dashboard:
        try:
            req_idx = 0
            while True:
                t0 = time.monotonic()
                profile = random.choice(profiles)
                n_tokens = random.randint(20, 300)
                # Simulate occasional errors
                is_error = random.random() < 0.03
                if is_error:
                    result = FakeResult(
                        request_id=f"req-{req_idx}",
                        client_profile=profile,
                        prompt_tokens=random.randint(50, 512),
                        target_output_tokens=n_tokens,
                        tokens_generated=0,
                        start_time=t0,
                        first_token_time=None,
                        end_time=None,
                        inter_token_times=[],
                        error="connection timeout",
                    )
                else:
                    ttft_s = random.gauss(0.35, 0.12)
                    ttft_s = max(0.05, ttft_s)
                    itl_times = [max(0.005, random.gauss(0.025, 0.008)) for _ in range(n_tokens)]
                    result = FakeResult(
                        request_id=f"req-{req_idx}",
                        client_profile=profile,
                        prompt_tokens=random.randint(50, 512),
                        target_output_tokens=n_tokens,
                        tokens_generated=n_tokens,
                        start_time=t0,
                        first_token_time=t0 + ttft_s,
                        end_time=t0 + ttft_s + sum(itl_times),
                        inter_token_times=itl_times,
                        error=None,
                    )
                dashboard.record(result)
                req_idx += 1
                time.sleep(0.1)
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    _run_demo()
