"""Dataset-level tracking and interaction quality summaries."""

from __future__ import annotations

import json
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

from .schema import ClipAnnotation
from .schema.rle import mask_area


def summarize_run(run_dir: str | Path) -> dict[str, Any]:
    root = Path(run_dir)
    clip = ClipAnnotation.load(root / "clip_full.json")
    masks_by_track: dict[int, list[int]] = {track.instance_id: [] for track in clip.tracks}
    frame_ids = [frame.frame_id for frame in clip.frames]
    hand_frames = 0
    interaction_frames = 0
    for frame in clip.frames:
        hand_frames += int(bool(frame.hands))
        interaction_frames += int(bool(frame.interactions))
        for mask in frame.masks:
            masks_by_track.setdefault(mask.instance_id, []).append(mask_area(mask.rle()))
    frame_count = len(clip.frames)
    track_stats = []
    for track in clip.tracks:
        areas = masks_by_track.get(track.instance_id, [])
        expected = sum(track.first_frame <= frame_id <= track.last_frame for frame_id in frame_ids)
        track_stats.append(
            {
                "instance_id": track.instance_id,
                "label": track.label,
                "first_frame": track.first_frame,
                "last_frame": track.last_frame,
                "mask_frames": len(areas),
                "mask_missing_rate": round(1 - len(areas) / max(expected, 1), 4),
                "mean_mask_area": round(mean(areas), 2) if areas else 0.0,
                "mask_area_std": round(pstdev(areas), 2) if len(areas) > 1 else 0.0,
                "mask_area_cv": round(pstdev(areas) / mean(areas), 4)
                if len(areas) > 1 and mean(areas) > 0
                else 0.0,
            }
        )
    runtime = clip.provenance.get("runtime", {})
    return {
        "run": str(root),
        "task": clip.semantic.task if clip.semantic else None,
        "frames": frame_count,
        "fps": clip.video_meta.sampled_fps or clip.video_meta.fps,
        "hands": sum(len(frame.hands) for frame in clip.frames),
        "hand_frame_coverage": round(hand_frames / max(frame_count, 1), 4),
        "tracks": track_stats,
        "interaction_frames": interaction_frames,
        "contact_segments": len(clip.action_segments),
        "runtime_sec": runtime.get("total_sec"),
        "peak_allocated_gb": runtime.get("peak_allocated_gb"),
        "timings_sec": runtime.get("timings_sec", {}),
    }


def write_benchmark(run_dirs: list[str | Path], output_dir: str | Path) -> Path:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    summaries = [summarize_run(path) for path in run_dirs]
    (output / "benchmark.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    lines = [
        "# EgoTrack Benchmark",
        "",
        "| Run | Frames | Tracks | Hand coverage | Interaction frames | Runtime s | Peak GB |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for item in summaries:
        lines.append(
            f"| {item['run']} | {item['frames']} | {len(item['tracks'])} | "
            f"{item['hand_frame_coverage']} | {item['interaction_frames']} | "
            f"{item['runtime_sec']} | {item['peak_allocated_gb']} |"
        )
    path = output / "benchmark.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
