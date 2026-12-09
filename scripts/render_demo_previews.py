#!/usr/bin/env python
"""Render small, clean README previews from completed experiment artifacts."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import yaml
from PIL import Image

from egotrack.io.frames import load_frame_store
from egotrack.schema import ClipAnnotation
from egotrack.viz.overlay import draw_frame


@dataclass(frozen=True)
class Demo:
    clip_id: str
    experiment: str
    output_name: str
    show_hands: bool = False
    width: int = 640
    frame_start: int | None = None
    frame_end: int | None = None


DEFAULT_DEMOS = (
    Demo("cereal_bag_1694", "d1", "cereal-bag-d1"),
    Demo(
        "soy_milk_0954",
        "d2",
        "soy-milk-d2-two-hands",
        show_hands=True,
        width=800,
        frame_start=20,
        frame_end=34,
    ),
    Demo(
        "soy_milk_0954",
        "q1",
        "soy-milk-q1-success",
        show_hands=True,
        width=800,
        frame_start=20,
        frame_end=34,
    ),
    Demo("spoon_5176", "q1", "spoon-q1-failure"),
)


def render_gif(
    manifest_path: Path,
    results_root: Path,
    output_root: Path,
    *,
    width: int,
    fps: int,
) -> list[Path]:
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    clips = {item["id"]: item for item in manifest["clips"]}
    output_root.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for demo in DEFAULT_DEMOS:
        clip_config = clips[demo.clip_id]
        run_dir = results_root / demo.clip_id / demo.experiment
        clip = ClipAnnotation.load(run_dir / "clip_full.json")
        frame_dir = manifest_path.parent / clip_config["input"]
        gt_dir = manifest_path.parent / clip_config["gt_mask_dir"]
        store = load_frame_store(frame_dir, sample_fps=None, stride=1, max_frames=None)
        frames: list[Image.Image] = []
        step = max(1, round(clip.video_meta.fps / fps))
        for index, frame in enumerate(clip.frames):
            in_focus_window = (
                demo.frame_start is not None
                and demo.frame_end is not None
                and demo.frame_start <= frame.frame_id <= demo.frame_end
            )
            if demo.frame_start is not None and not in_focus_window:
                continue
            if demo.frame_start is None and index % step:
                continue
            gt_path = gt_dir / f"{frame.frame_id:06d}.png"
            gt = cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE)
            if gt is None:
                raise FileNotFoundError(gt_path)
            canvas = draw_frame(
                store.get(frame.frame_id),
                frame,
                clip,
                gt_mask=gt,
                show_hands=demo.show_hands,
                show_dino_boxes=False,
                show_target_zoom=False,
            )
            output_width = demo.width
            height = max(1, round(canvas.shape[0] * output_width / canvas.shape[1]))
            resized = cv2.resize(
                canvas,
                (output_width, height),
                interpolation=cv2.INTER_AREA,
            )
            frames.append(Image.fromarray(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)))
        path = output_root / f"{demo.output_name}.gif"
        frames[0].save(
            path,
            save_all=True,
            append_images=frames[1:],
            duration=max(20, round(1000 / fps)),
            loop=0,
            optimize=True,
        )
        paths.append(path)
        print(f"{demo.clip_id}/{demo.experiment}: {path} ({path.stat().st_size / 1024**2:.1f} MiB)")
    return paths


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("datasets/visor_contact10/manifest.yaml"),
    )
    parser.add_argument(
        "--results-root",
        type=Path,
        default=Path("outputs/experiments_v3"),
    )
    parser.add_argument("--output-root", type=Path, default=Path("docs/assets/demo"))
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--fps", type=int, default=12)
    args = parser.parse_args()
    render_gif(
        args.manifest.resolve(),
        args.results_root.resolve(),
        args.output_root.resolve(),
        width=args.width,
        fps=args.fps,
    )


if __name__ == "__main__":
    main()
