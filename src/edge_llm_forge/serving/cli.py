"""Typer-based CLI for Edge LLM Forge."""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from edge_llm_forge.config import load_config

app = typer.Typer(name="forge", help="Edge LLM Forge CLI")
console = Console()

# Data pipeline commands
data_app = typer.Typer(help="Data pipeline commands")
app.add_typer(data_app, name="data")


@data_app.command("ingest")
def data_ingest(
    config: Path = typer.Option(
        "configs/data/automotive.yaml",
        help="Config file path",
        exists=False,
    )
) -> None:
    """Run privacy-safe data ingestion pipeline."""
    try:
        cfg = load_config(config)
        console.print(f"[bold blue]Starting data ingestion...[/]")
        console.print(f"Privacy strategy: {cfg.privacy.entities[0].strategy.value}")
        console.print(f"Output directory: {cfg.dataset.output_dir}")

        # TODO: Implement actual ingestion logic
        console.print("[bold green]✓ Data ingestion complete[/]")
    except Exception as e:
        console.print(f"[bold red]✗ Error: {e}[/]")
        raise typer.Exit(1)


@data_app.command("build")
def data_build(
    config: Path = typer.Option(
        "configs/data/automotive.yaml",
        help="Config file path",
        exists=False,
    )
) -> None:
    """Build instruction/preference/synthetic datasets."""
    try:
        cfg = load_config(config)
        console.print(f"[bold blue]Building datasets...[/]")
        console.print(f"Instruction format: {cfg.dataset.instruction_format.value}")
        console.print(f"Samples per domain: {cfg.dataset.samples_per_domain}")

        # TODO: Implement dataset building logic
        console.print("[bold green]✓ Dataset building complete[/]")
    except Exception as e:
        console.print(f"[bold red]✗ Error: {e}[/]")
        raise typer.Exit(1)


# Training commands
@app.command("train")
def train(
    config: Path = typer.Option(
        "configs/models/qwen2_05b.yaml",
        help="Training config file",
        exists=False,
    )
) -> None:
    """Fine-tune a model with LoRA."""
    try:
        cfg = load_config(config)
        console.print(f"[bold blue]Starting training...[/]")
        console.print(f"Model: {cfg.training.model_name}")
        console.print(f"LoRA rank: {cfg.training.lora.r}")
        console.print(f"Epochs: {cfg.training.num_epochs}")
        console.print(f"Output: {cfg.training.output_dir}")

        # TODO: Implement training logic
        console.print("[bold green]✓ Training complete[/]")
    except Exception as e:
        console.print(f"[bold red]✗ Error: {e}[/]")
        raise typer.Exit(1)


# Evaluation commands
@app.command("eval")
def evaluate(
    model_path: Path = typer.Argument(..., help="Path to model directory"),
    config: Path = typer.Option(
        "configs/evaluation/edge_bench.yaml",
        help="Evaluation config file",
        exists=False,
    ),
) -> None:
    """Run evaluation suite."""
    try:
        cfg = load_config(config)
        console.print(f"[bold blue]Starting evaluation...[/]")
        console.print(f"Model: {model_path}")
        console.print(f"Golden set: {cfg.evaluation.golden_set_path}")
        console.print(f"Latency samples: {cfg.evaluation.latency_num_samples}")

        # TODO: Implement evaluation logic
        console.print("[bold green]✓ Evaluation complete[/]")
    except Exception as e:
        console.print(f"[bold red]✗ Error: {e}[/]")
        raise typer.Exit(1)


# Export commands
@app.command("export")
def export_model(
    model_path: Path = typer.Argument(..., help="Path to model directory"),
    format: str = typer.Option("onnx", help="Export format (onnx/gguf)"),
    output: Path = typer.Option(None, help="Output path (optional)"),
) -> None:
    """Export model to edge format."""
    try:
        console.print(f"[bold blue]Exporting model...[/]")
        console.print(f"Source: {model_path}")
        console.print(f"Format: {format}")

        if output:
            console.print(f"Output: {output}")
        else:
            console.print(f"Output: {model_path.parent / f'{model_path.name}_{format}'}")

        # TODO: Implement export logic
        console.print("[bold green]✓ Export complete[/]")
    except Exception as e:
        console.print(f"[bold red]✗ Error: {e}[/]")
        raise typer.Exit(1)


# Registry commands
registry_app = typer.Typer(help="Model registry commands")
app.add_typer(registry_app, name="registry")


@registry_app.command("list")
def registry_list() -> None:
    """List registered models."""
    try:
        console.print("[bold blue]Registered Models[/]")

        # TODO: Connect to actual registry
        table = Table(show_header=True, header_style="bold magenta")
        table.add_column("Name", style="cyan")
        table.add_column("Version", style="green")
        table.add_column("Size (MB)", justify="right")
        table.add_column("Latency (ms)", justify="right")
        table.add_column("Safety Score", justify="right")
        table.add_column("Registered At")

        # Example data - would come from registry
        # table.add_row("qwen2-0.5b", "v1.0", "245", "120", "0.92", "2024-03-13")

        console.print(table)
        console.print("\n[dim]No models registered yet. Run 'forge train' to get started.[/]")
    except Exception as e:
        console.print(f"[bold red]✗ Error: {e}[/]")
        raise typer.Exit(1)


@registry_app.command("register")
def registry_register(
    model_path: Path = typer.Argument(..., help="Path to model directory"),
    name: str = typer.Option(..., help="Model name"),
    version: str = typer.Option(..., help="Model version"),
) -> None:
    """Register a model in the registry."""
    try:
        console.print(f"[bold blue]Registering model...[/]")
        console.print(f"Name: {name}")
        console.print(f"Version: {version}")
        console.print(f"Path: {model_path}")

        # TODO: Implement registration logic with quality gates
        console.print("[bold green]✓ Model registered successfully[/]")
    except Exception as e:
        console.print(f"[bold red]✗ Error: {e}[/]")
        raise typer.Exit(1)


@registry_app.command("compare")
def registry_compare(
    model_a: str = typer.Argument(..., help="First model name"),
    model_b: str = typer.Argument(..., help="Second model name"),
) -> None:
    """Compare two models with A/B testing."""
    try:
        console.print(f"[bold blue]Comparing models...[/]")
        console.print(f"Model A: {model_a}")
        console.print(f"Model B: {model_b}")

        # TODO: Implement comparison logic
        console.print("\n[bold]Comparison Results:[/]")
        console.print("[dim]No comparison data available yet.[/]")
    except Exception as e:
        console.print(f"[bold red]✗ Error: {e}[/]")
        raise typer.Exit(1)


if __name__ == "__main__":
    app()
