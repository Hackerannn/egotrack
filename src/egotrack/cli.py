"""Strict command line interface."""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console

from .config import TargetConfig, load_config
from .pipeline import Pipeline
from .version import __version__

app = typer.Typer(
    add_completion=False,
    help="EgoTrack v2.1 active-object mask segmentation and VISOR evaluation pipeline.",
)
console = Console()


@app.command()
def info() -> None:
    console.print(f"[bold]EgoTrack[/] v{__version__}")
    console.print("Qwen/manual target -> optional MediaPipe ROI -> Grounding DINO -> SAM2 mask")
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
    target_label: str | None = typer.Option(None, "--target-label"),
    target_prompt: str | None = typer.Option(None, "--target-prompt"),
    candidate_label: list[str] | None = typer.Option(None, "--candidate-label"),
    gt_mask_dir: Path | None = typer.Option(None, "--gt-mask-dir"),
    overwrite: bool = typer.Option(False, "--overwrite"),
) -> None:
    loaded = load_config(config)
    if target_label:
        loaded = loaded.model_copy(
            update={
                "manual_targets": [
                    TargetConfig(
                        label=target_label,
                        prompt=target_prompt or target_label,
                    )
                ]
            },
            deep=True,
        )
    elif target_prompt:
        raise typer.BadParameter("--target-prompt requires --target-label")
    if candidate_label:
        loaded = loaded.model_copy(
            update={
                "qwen": loaded.qwen.model_copy(
                    update={"candidate_labels": candidate_label},
                    deep=True,
                )
            },
            deep=True,
        )
    pipeline = Pipeline.from_config(loaded)
    clip = pipeline.run(
        input,
        output_dir=output,
        overwrite=overwrite,
        gt_mask_dir=gt_mask_dir,
    )
    console.print(
        f"[green]Done[/]: {len(clip.frames)} frames, "
        f"{sum(len(frame.hands) for frame in clip.frames)} hands, "
        f"{len(clip.tracks)} object tracks"
    )


def main() -> None:
    app()


if __name__ == "__main__":
    app()
