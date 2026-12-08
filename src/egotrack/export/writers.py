"""Strict JSON and COCO exports."""

from __future__ import annotations

import json
from pathlib import Path

from ..schema import ClipAnnotation, save_coco


def write_json(clip: ClipAnnotation, output_dir: str | Path) -> Path:
    if clip.semantic is None:
        raise ValueError("Cannot export a clip without Qwen semantic context")
    output = Path(output_dir)
    frames_dir = output / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    for frame in clip.frames:
        (frames_dir / f"{frame.frame_id:06d}.json").write_text(
            frame.model_dump_json(indent=2), encoding="utf-8"
        )
    path = output / "clip_full.json"
    clip.save(path)
    manifest = {
        "schema_version": clip.schema_version,
        "video_meta": json.loads(clip.video_meta.model_dump_json()),
        "semantic": json.loads(clip.semantic.model_dump_json()),
        "frame_count": len(clip.frames),
        "tracks": [json.loads(track.model_dump_json()) for track in clip.tracks],
        "action_segments": [
            json.loads(segment.model_dump_json()) for segment in clip.action_segments
        ],
        "provenance": clip.provenance,
    }
    (output / "clip.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return path


def write_coco(clip: ClipAnnotation, output_dir: str | Path) -> Path:
    return save_coco(clip, Path(output_dir) / "annotations.coco.json")
