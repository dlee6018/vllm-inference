import urllib.request
import urllib.error

import click
from rich.console import Console
from rich.panel import Panel

console = Console()


@click.group()
def main():
    """vLLM Inference Engine - RTX PRO 6000 Blackwell"""
    pass


@main.command("load-test", context_settings={"ignore_unknown_options": True, "allow_extra_args": True})
@click.pass_context
def load_test(ctx):
    """Run load generation against the vLLM inference server."""
    from vllm_inference.load_generator import main as _main
    _main(ctx.args, standalone_mode=False)


@main.command("monitor", context_settings={"ignore_unknown_options": True, "allow_extra_args": True})
@click.pass_context
def monitor(ctx):
    """Poll Triton metrics and emit structured JSON log lines."""
    from vllm_inference.metrics_monitor import main as _main
    _main(ctx.args, standalone_mode=False)


@main.command("check")
@click.option(
    "--url",
    default="http://localhost:8000/v2/health/ready",
    show_default=True,
    help="Health-check endpoint URL.",
)
def check(url: str):
    """Health check: verify vLLM server is ready."""
    try:
        with urllib.request.urlopen(url, timeout=5) as resp:
            status = resp.status
        style = "green" if status == 200 else "yellow"
        label = "READY" if status == 200 else f"HTTP {status}"
        console.print(Panel(
            f"[bold {style}]Server is {label}[/bold {style}]\nURL: {url}",
            title="Health Check", border_style=style,
        ))
    except urllib.error.URLError as exc:
        console.print(Panel(
            f"[bold red]Server is UNREACHABLE[/bold red]\nURL: {url}\nError: {exc.reason}",
            title="Health Check", border_style="red",
        ))


@main.command("version")
def version():
    """Print the installed vllm-inference version."""
    from vllm_inference import __version__
    console.print(__version__)


@main.command("simulate", context_settings={"ignore_unknown_options": True, "allow_extra_args": True})
@click.pass_context
def simulate(ctx):
    """Run multi-client simulation against the Triton server."""
    from vllm_inference.client_simulator import main as _main
    _main(ctx.args, standalone_mode=False)


@main.command("benchmark", context_settings={"ignore_unknown_options": True, "allow_extra_args": True})
@click.pass_context
def benchmark_cmd(ctx):
    """Run optimization experiment suite."""
    from vllm_inference.experiment_runner import main as _main
    _main(ctx.args, standalone_mode=False)


@main.command("dashboard")
def dashboard():
    """Show live demo dashboard."""
    from vllm_inference.live_dashboard import demo
    demo()


if __name__ == "__main__":
    main()
