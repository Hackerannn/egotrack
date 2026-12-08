"""Strict command line interface."""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console

from .config import load_config
from .pipeline import Pipeline
from .version import __version__

app = typer.Typer(add_completion=False, help="EgoTrack V1 real-model annotation pipeline.")
console = Console()


@app.command()
def info() -> None:
    console.print(f"[bold]EgoTrack[/] v{__version__}")
    console.print("Qwen ontology -> MediaPipe -> Grounding DINO -> SAM2 video -> interaction")
    console.print("CPU/synthetic fallback is intentionally unavailable.")


@app.command()
def validate(config: Path = typer.Option(..., "--config", "-c")) -> None:
    loaded = load_config(config)
    console.print_json(data=loaded.model_dump(mode="json"))
    console.print("[green]Configuration is valid.[/]")


@app.command()
def run(
    config: Path = typer.Option(..., "--config", "-c"),
    input: Path = typer.Option(..., "--input", "-i"),
    output: Path | None = typer.Option(None, "--output", "-o"),
    overwrite: bool = typer.Option(False, "--overwrite"),
) -> None:
    loaded = load_config(config)
    pipeline = Pipeline.from_config(loaded)
    clip = pipeline.run(input, output_dir=output, overwrite=overwrite)
    console.print(
        f"[green]Done[/]: {len(clip.frames)} frames, "
        f"{sum(len(frame.hands) for frame in clip.frames)} hands, "
        f"{len(clip.tracks)} tracks, "
        f"{sum(bool(frame.interactions) for frame in clip.frames)} interaction frames"
    )


def main() -> None:
    app()


if __name__ == "__main__":
    app()
