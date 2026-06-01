import asyncio
import aiohttp
import numpy as np
import time
import json
import statistics
import uuid
import dataclasses
from dataclasses import dataclass, field
from typing import Optional
from collections import deque

import click
from rich.console import Console
from rich.table import Table
from rich.live import Live
from rich.progress import Progress

console = Console()


@dataclass
class RequestMetrics:
    request_id: str
    prompt_tokens: int
    start_time: float
    first_token_time: Optional[float] = None
    last_token_time: Optional[float] = None
    tokens_generated: int = 0
    inter_token_times: list[float] = field(default_factory=list)
    error: Optional[str] = None

    @property
    def ttft(self) -> Optional[float]:
        return self.first_token_time - self.start_time if self.first_token_time is not None else None

    @property
    def avg_itl(self) -> Optional[float]:
        return statistics.mean(self.inter_token_times) if len(self.inter_token_times) > 1 else None

    @property
    def throughput_tps(self) -> Optional[float]:
        if self.last_token_time is not None and self.last_token_time > self.start_time:
            return self.tokens_generated / (self.last_token_time - self.start_time)
        return None


class LoadGenerator:
    def __init__(
        self,
        triton_url: str,
        model_name: str,
        concurrency: int,
        request_rate: float,
        max_requests: int,
        duration: Optional[int] = None,
        request_timeout: int = 300,
        output_file: Optional[str] = None,
        warmup_requests: int = 0,
    ):
        self.triton_url = triton_url.rstrip("/")
        self.model_name = model_name
        self.concurrency = concurrency
        self.request_rate = request_rate
        self.max_requests = max_requests
        self.duration = duration
        self.request_timeout = request_timeout
        self.output_file = output_file
        self.warmup_requests = warmup_requests
        self.results: list[RequestMetrics] = []
        self._semaphore = asyncio.Semaphore(concurrency)

    async def _generate_prompt(self, token_count: int) -> str:
        base_sentences = [
            "The quick brown fox jumps over the lazy dog. ",
            "In a world where technology advances rapidly, artificial intelligence plays a central role. ",
            "Large language models have transformed natural language processing tasks significantly. ",
            "Scientists have discovered new methods for improving machine learning efficiency. ",
            "The economic impact of automation continues to reshape industries worldwide. ",
            "Researchers are exploring the boundaries of what neural networks can achieve. ",
            "Data-driven approaches provide valuable insights for complex decision-making problems. ",
            "Modern computing infrastructure enables unprecedented scale of model training. ",
            "The intersection of hardware and software engineering defines AI capabilities. ",
            "Building reliable systems requires careful attention to both performance and correctness. ",
        ]

        # Approximate: ~4 chars per token on average
        target_chars = token_count * 4
        prompt_parts = []
        current_len = 0
        idx = 0

        while current_len < target_chars:
            sentence = base_sentences[idx % len(base_sentences)]
            prompt_parts.append(sentence)
            current_len += len(sentence)
            idx += 1

        prompt = "".join(prompt_parts)
        # Trim to approximate target
        prompt = prompt[:target_chars]
        return prompt

    async def _send_streaming_request(
        self,
        session: aiohttp.ClientSession,
        prompt: str,
        prompt_tokens: int,
        sampling_params: dict,
    ) -> RequestMetrics:
        request_id = str(uuid.uuid4())
        metrics = RequestMetrics(
            request_id=request_id,
            prompt_tokens=prompt_tokens,
            start_time=time.perf_counter(),
        )

        body = {
            "id": request_id,
            "inputs": [
                {
                    "name": "text_input",
                    "shape": [1, 1],
                    "datatype": "BYTES",
                    "data": [prompt],
                },
                {
                    "name": "stream",
                    "shape": [1, 1],
                    "datatype": "BOOL",
                    "data": [True],
                },
                {
                    "name": "sampling_parameters",
                    "shape": [1, 1],
                    "datatype": "BYTES",
                    "data": [json.dumps(sampling_params)],
                },
                {
                    "name": "exclude_input_in_output",
                    "shape": [1, 1],
                    "datatype": "BOOL",
                    "data": [True],
                },
            ],
            "outputs": [{"name": "text_output"}],
        }

        url = f"{self.triton_url}/v2/models/{self.model_name}/generate_stream"

        try:
            async with session.post(url, json=body) as response:
                response.raise_for_status()
                last_token_time = None

                async for chunk in response.content.iter_any():
                    if not chunk:
                        continue

                    now = time.perf_counter()
                    chunk_str = chunk.decode("utf-8", errors="replace")

                    # Parse SSE: lines starting with "data: "
                    lines = chunk_str.splitlines()
                    for line in lines:
                        line = line.strip()
                        if not line.startswith("data:"):
                            continue
                        data_str = line[len("data:"):].strip()
                        if not data_str or data_str == "[DONE]":
                            continue

                        try:
                            data = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue

                        # Extract text from response
                        text_piece = None
                        outputs = data.get("outputs", [])
                        for output in outputs:
                            if output.get("name") == "text_output":
                                output_data = output.get("data", [])
                                if output_data:
                                    text_piece = output_data[0]
                                    break

                        if text_piece is None:
                            # Try direct text_output field
                            text_piece = data.get("text_output", "")

                        if text_piece:
                            if metrics.first_token_time is None:
                                metrics.first_token_time = now
                            else:
                                if last_token_time is not None:
                                    metrics.inter_token_times.append(now - last_token_time)

                            last_token_time = now
                            # Each non-empty SSE data event represents exactly one vLLM decode step (one token).
                            metrics.tokens_generated += 1

                if last_token_time is not None:
                    metrics.last_token_time = last_token_time

        except aiohttp.ClientResponseError as exc:
            metrics.error = f"HTTP {exc.status}: {exc.message}"
        except asyncio.TimeoutError:
            metrics.error = "Request timed out"
        except Exception as exc:
            metrics.error = str(exc)

        return metrics

    async def _run_single_request(
        self,
        session: aiohttp.ClientSession,
        prompt_tokens: int,
        max_tokens: int,
    ) -> RequestMetrics:
        async with self._semaphore:
            prompt = await self._generate_prompt(prompt_tokens)
            sampling_params = {
                "max_tokens": max_tokens,
                "temperature": 1.0,
                "top_p": 0.9,
            }
            return await self._send_streaming_request(session, prompt, prompt_tokens, sampling_params)

    def _format_live_status(self, sent: int, done: int, errors: int, recent: deque) -> str:
        ttft_vals = [r.ttft * 1000 for r in recent if r.ttft is not None and r.error is None]
        itl_vals = [r.avg_itl * 1000 for r in recent if r.avg_itl is not None and r.error is None]

        ttft_p50 = f"{np.percentile(ttft_vals, 50):.0f}ms" if ttft_vals else "N/A"
        itl_p50 = f"{np.percentile(itl_vals, 50):.0f}ms" if itl_vals else "N/A"

        return (
            f"Sent: {sent} | Done: {done} | Errors: {errors} | "
            f"TTFT p50: {ttft_p50} | ITL p50: {itl_p50}"
        )

    async def run(self) -> list[RequestMetrics]:
        tasks = deque()
        request_count = 0

        deadline = None
        if self.duration is not None:
            deadline = time.perf_counter() + self.duration

        timeout = aiohttp.ClientTimeout(total=self.request_timeout)
        connector = aiohttp.TCPConnector(limit=self.concurrency * 2)

        # Counters shared with the status printer
        done_count = 0
        error_count = 0
        recent_results: deque[RequestMetrics] = deque(maxlen=50)

        async def _collect(task, is_warmup: bool):
            nonlocal done_count, error_count
            result = await task
            done_count += 1
            if isinstance(result, RequestMetrics):
                if result.error is not None:
                    error_count += 1
                recent_results.append(result)
                if not is_warmup:
                    self.results.append(result)
            elif isinstance(result, Exception):
                error_count += 1
                err_metric = RequestMetrics(
                    request_id=str(uuid.uuid4()),
                    prompt_tokens=0,
                    start_time=time.perf_counter(),
                    error=str(result),
                )
                recent_results.append(err_metric)
                if not is_warmup:
                    self.results.append(err_metric)

        async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:

            # ------------------------------------------------------------------
            # Warmup phase
            # ------------------------------------------------------------------
            if self.warmup_requests > 0:
                console.print(f"[yellow]Running {self.warmup_requests} warmup request(s)...[/yellow]")
                warmup_tasks = []
                for _ in range(self.warmup_requests):
                    prompt_tokens = int(np.clip(np.random.lognormal(mean=6.5, sigma=1.2), 64, 8192))
                    max_tokens = int(np.clip(np.random.lognormal(mean=5.5, sigma=0.8), 32, 1024))
                    t = asyncio.create_task(self._run_single_request(session, prompt_tokens, max_tokens))
                    warmup_tasks.append(t)
                await asyncio.gather(*warmup_tasks, return_exceptions=True)
                console.print("[yellow]Warmup complete.[/yellow]")
                # Reset counters so warmup does not pollute live stats
                done_count = 0
                error_count = 0
                recent_results.clear()

            # ------------------------------------------------------------------
            # Measurement phase
            # ------------------------------------------------------------------
            start_wall = time.perf_counter()
            last_status_time = start_wall

            async def _status_printer():
                nonlocal last_status_time
                while True:
                    await asyncio.sleep(5)
                    now = time.perf_counter()
                    last_status_time = now
                    console.print(
                        "[bold green]" +
                        self._format_live_status(request_count, done_count, error_count, recent_results) +
                        "[/bold green]"
                    )

            status_task = asyncio.create_task(_status_printer())

            try:
                if self.duration is not None:
                    task_bar_desc = f"[cyan]Running for {self.duration}s..."
                    task_bar_total = self.duration
                else:
                    task_bar_desc = "[cyan]Sending requests..."
                    task_bar_total = self.max_requests

                with Progress(console=console) as progress:
                    task_bar = progress.add_task(task_bar_desc, total=task_bar_total)

                    while True:
                        if deadline is not None:
                            now = time.perf_counter()
                            if now >= deadline:
                                break
                            progress.update(task_bar, completed=min(now - start_wall, self.duration))
                        else:
                            if request_count >= self.max_requests:
                                break
                            progress.update(task_bar, completed=request_count)

                        # Sample prompt and output lengths from log-normal distributions
                        prompt_tokens = int(
                            np.clip(np.random.lognormal(mean=6.5, sigma=1.2), 64, 8192)
                        )
                        max_tokens = int(
                            np.clip(np.random.lognormal(mean=5.5, sigma=0.8), 32, 1024)
                        )

                        raw_task = asyncio.create_task(
                            self._run_single_request(session, prompt_tokens, max_tokens)
                        )
                        collector = asyncio.create_task(_collect(raw_task, is_warmup=False))
                        tasks.append(collector)
                        request_count += 1

                        # Poisson inter-arrival: sleep Exponential(1/rate)
                        inter_arrival = np.random.exponential(1.0 / self.request_rate)
                        await asyncio.sleep(inter_arrival)

                # Wait for all outstanding tasks
                if tasks:
                    console.print(f"[yellow]Waiting for {len(tasks)} in-flight requests to complete...[/yellow]")
                    await asyncio.gather(*tasks, return_exceptions=True)

            finally:
                status_task.cancel()
                try:
                    await status_task
                except asyncio.CancelledError:
                    pass

        return self.results

    def save_results(self, path: str):
        with open(path, "w") as fh:
            json.dump([dataclasses.asdict(r) for r in self.results], fh, indent=2)
        console.print(f"[green]Results written to {path}[/green]")

    def print_summary(self):
        if not self.results:
            console.print("[red]No results to summarize.[/red]")
            return

        successful = [r for r in self.results if r.error is None]
        total = len(self.results)
        errors = total - len(successful)
        error_rate = errors / total if total > 0 else 0.0

        ttft_vals = [r.ttft * 1000 for r in successful if r.ttft is not None]
        itl_vals = [r.avg_itl * 1000 for r in successful if r.avg_itl is not None]
        tps_vals = [r.throughput_tps for r in successful if r.throughput_tps is not None]

        def percentiles(vals):
            if not vals:
                return "N/A", "N/A", "N/A", "N/A"
            arr = np.array(vals)
            return (
                f"{np.percentile(arr, 50):.2f}",
                f"{np.percentile(arr, 90):.2f}",
                f"{np.percentile(arr, 99):.2f}",
                f"{np.mean(arr):.2f}",
            )

        table = Table(title="Load Generator Summary", show_header=True, header_style="bold magenta")
        table.add_column("Metric", style="cyan", no_wrap=True)
        table.add_column("P50", justify="right")
        table.add_column("P90", justify="right")
        table.add_column("P99", justify="right")
        table.add_column("Mean", justify="right")

        ttft_p50, ttft_p90, ttft_p99, ttft_mean = percentiles(ttft_vals)
        table.add_row("TTFT (ms)", ttft_p50, ttft_p90, ttft_p99, ttft_mean)

        itl_p50, itl_p90, itl_p99, itl_mean = percentiles(itl_vals)
        table.add_row("ITL (ms)", itl_p50, itl_p90, itl_p99, itl_mean)

        tps_p50, tps_p90, tps_p99, tps_mean = percentiles(tps_vals)
        table.add_row("Tokens/sec per request", tps_p50, tps_p90, tps_p99, tps_mean)

        table.add_row(
            "Total requests",
            str(total), "", "", "",
        )
        table.add_row(
            "Error rate",
            f"{error_rate:.2%}", "", "", "",
        )

        console.print(table)


@click.command()
@click.option("--triton-url", default="http://localhost:8000", show_default=True, help="Triton server base URL")
@click.option("--model-name", default="vllm_model", show_default=True, help="Model name registered in Triton")
@click.option("--concurrency", default=32, type=int, show_default=True, help="Max concurrent requests")
@click.option("--request-rate", default=10.0, type=float, show_default=True, help="Requests/sec (Poisson)")
@click.option("--max-requests", default=500, type=int, show_default=True, help="Total requests to send")
@click.option("--duration", default=None, type=int, help="Run for N seconds instead of fixed request count")
@click.option("--request-timeout", default=300, type=int, show_default=True, help="Per-request HTTP timeout in seconds")
@click.option("--output-file", default=None, type=str, help="Write per-request metrics as JSON array to this file")
@click.option("--warmup-requests", default=0, type=int, show_default=True, help="Number of warmup requests to send before measurement (excluded from results)")
def main(triton_url, model_name, concurrency, request_rate, max_requests, duration,
         request_timeout, output_file, warmup_requests):
    generator = LoadGenerator(
        triton_url=triton_url,
        model_name=model_name,
        concurrency=concurrency,
        request_rate=request_rate,
        max_requests=max_requests,
        duration=duration,
        request_timeout=request_timeout,
        output_file=output_file,
        warmup_requests=warmup_requests,
    )
    try:
        asyncio.run(generator.run())
    except KeyboardInterrupt:
        console.print("[yellow]Interrupted by user — printing partial results.[/yellow]")
    finally:
        if output_file and generator.results:
            generator.save_results(output_file)
        generator.print_summary()


if __name__ == "__main__":
    main()
