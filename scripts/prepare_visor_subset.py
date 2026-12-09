#!/usr/bin/env python
"""Convert selected VISOR dense annotations into a reproducible local subset."""

from __future__ import annotations

import argparse
import json
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

FRAME_RE = re.compile(r"frame_(\d+)")


def _frame_id(name: str) -> int:
    match = FRAME_RE.search(name)
    if not match:
        raise ValueError(f"Cannot parse VISOR frame name: {name}")
    return int(match.group(1))


def _source_frame(name: str, mapping: dict[str, str]) -> int:
    mapped = mapping.get(name) or mapping.get(str(Path(name).with_suffix(".jpg")))
    if mapped is None:
        raise ValueError(f"VISOR frame is missing from frame_mapping: {name}")
    return _frame_id(mapped)


def _load_annotations(path: Path) -> dict[int, list[dict[str, Any]]]:
    data = json.loads(path.read_text(encoding="utf-8"))["video_annotations"]
    by_frame: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for item in data:
        by_frame[_frame_id(item["image"]["name"])].extend(item["annotations"])
    return dict(by_frame)


def _load_sparse_contacts(path: Path) -> dict[int, list[dict[str, str]]]:
    data = json.loads(path.read_text(encoding="utf-8"))["video_annotations"]
    special = {"hand-not-in-contact", "none-of-the-above", "inconclusive"}
    by_frame: dict[int, list[dict[str, str]]] = defaultdict(list)
    for item in data:
        frame_id = _frame_id(item["image"]["name"])
        by_id = {str(annotation["id"]): annotation["name"] for annotation in item["annotations"]}
        for annotation in item["annotations"]:
            if not str(annotation["name"]).endswith("hand"):
                continue
            contact_id = annotation.get("in_contact_object")
            if not contact_id or contact_id in special:
                continue
            by_frame[frame_id].append(
                {
                    "hand": str(annotation["name"]),
                    "label": str(by_id.get(str(contact_id), contact_id)),
                }
            )
    return dict(by_frame)


def _contact_target(
    contacts: dict[int, list[dict[str, str]]],
    start_frame: int,
    end_frame: int,
    requested_label: str,
) -> tuple[str, list[dict[str, str]]]:
    selected = [
        {"frame_id": frame_id, **contact}
        for frame_id in sorted(contacts)
        if start_frame <= frame_id <= end_frame
        for contact in contacts[frame_id]
    ]
    if not selected:
        raise ValueError(f"No VISOR hand-contact annotation in {start_frame}-{end_frame}")
    counts = Counter(item["label"] for item in selected)
    if requested_label != "auto":
        if requested_label not in counts:
            raise ValueError(
                f"Requested target {requested_label!r} is not in contact labels {dict(counts)}"
            )
        return requested_label, selected
    ranked = counts.most_common(2)
    if len(ranked) > 1 and ranked[0][1] == ranked[1][1]:
        raise ValueError(
            f"Contact target is ambiguous in {start_frame}-{end_frame}: {dict(counts)}"
        )
    return ranked[0][0], selected


def _map_frame(
    visor_frame: int,
    image_by_frame: dict[int, dict[str, Any]],
    mapping: dict[str, str],
) -> int:
    image = image_by_frame[visor_frame]
    start_name = image["interpolation_start_frame"]
    end_name = image["interpolation_end_frame"]
    start_visor = _frame_id(start_name)
    end_visor = _frame_id(end_name)
    start_source = _source_frame(start_name, mapping)
    end_source = _source_frame(end_name, mapping)
    if end_visor == start_visor:
        return start_source
    ratio = (visor_frame - start_visor) / (end_visor - start_visor)
    return int(round(start_source + ratio * (end_source - start_source)))


def _target_polygons(annotations: list[dict[str, Any]], label: str) -> list[list[list[int]]]:
    return [
        annotation["segments"]
        for annotation in annotations
        if annotation["name"].casefold() == label.casefold()
    ]


def _largest_mask(
    polygons: list[list[list[int]]],
    shape: tuple[int, int],
    annotation_canvas: tuple[int, int],
) -> np.ndarray:
    best = np.zeros(shape, dtype=np.uint8)
    best_area = 0
    output_height, output_width = shape
    annotation_height, annotation_width = annotation_canvas
    scale_x = output_width / annotation_width
    scale_y = output_height / annotation_height
    for mask_polygons in polygons:
        candidate = np.zeros(shape, dtype=np.uint8)
        contours = [
            np.asarray(
                [[round(float(x) * scale_x), round(float(y) * scale_y)] for x, y in points],
                dtype=np.int32,
            )
            for points in mask_polygons
        ]
        cv2.fillPoly(candidate, contours, 255)
        area = int((candidate > 0).sum())
        if area > best_area:
            best = candidate
            best_area = area
    return best


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-config", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    config = yaml.safe_load(args.dataset_config.read_text(encoding="utf-8"))
    source_dir = args.source_dir.resolve()
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        if not args.overwrite:
            raise FileExistsError(f"Output is not empty: {output}; pass --overwrite")
        shutil.rmtree(output)
    clips_root = output / "clips"
    clips_root.mkdir(parents=True, exist_ok=True)

    annotation_data = json.loads((source_dir / config["annotations"]).read_text(encoding="utf-8"))
    image_by_frame = {
        _frame_id(item["image"]["name"]): item["image"]
        for item in annotation_data["video_annotations"]
    }
    by_frame = _load_annotations(source_dir / config["annotations"])
    contacts = _load_sparse_contacts(source_dir / config["sparse_annotations"])
    mapping = json.loads((source_dir / config["frame_mapping"]).read_text(encoding="utf-8"))[
        Path(config["source_video"]).stem
    ]

    capture = cv2.VideoCapture(str(source_dir / config["source_video"]))
    if not capture.isOpened():
        raise FileNotFoundError(source_dir / config["source_video"])
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    source_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    source_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    annotation_width = int(config.get("annotation_width", source_width))
    annotation_height = int(config.get("annotation_height", source_height))
    scale = min(1.0, float(config.get("max_width", source_width)) / source_width)
    width = int(round(source_width * scale))
    height = int(round(source_height * scale))

    manifest_clips = []
    for clip in config["clips"]:
        requested_label = str(clip.get("target_label", "auto")).strip()
        target_label, contact_labels = _contact_target(
            contacts,
            int(clip["start_frame"]),
            int(clip["end_frame"]),
            requested_label,
        )
        candidate_labels = sorted(
            {
                annotation["name"]
                for frame_id in range(int(clip["start_frame"]), int(clip["end_frame"]) + 1)
                for annotation in by_frame[frame_id]
                if not str(annotation["name"]).endswith(("hand", "glove"))
            },
            key=str.casefold,
        )
        clip_root = clips_root / clip["id"]
        frame_dir = clip_root / "frames"
        mask_dir = clip_root / "gt_masks"
        frame_dir.mkdir(parents=True, exist_ok=True)
        mask_dir.mkdir(parents=True, exist_ok=True)
        for sequence_id, visor_frame in enumerate(
            range(int(clip["start_frame"]), int(clip["end_frame"]) + 1)
        ):
            if visor_frame not in image_by_frame or visor_frame not in by_frame:
                raise ValueError(f"{clip['id']}: missing VISOR frame {visor_frame}")
            polygons = _target_polygons(by_frame[visor_frame], target_label)
            if not polygons:
                raise ValueError(
                    f"{clip['id']}: {target_label!r} missing at VISOR frame {visor_frame}"
                )
            source_frame = _map_frame(visor_frame, image_by_frame, mapping)
            capture.set(cv2.CAP_PROP_POS_FRAMES, source_frame)
            ok, image = capture.read()
            if not ok:
                raise ValueError(f"Failed to decode source frame {source_frame}")
            if image.shape[1] != width or image.shape[0] != height:
                image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
            if not cv2.imwrite(str(frame_dir / f"{sequence_id:06d}.jpg"), image):
                raise ValueError(f"Failed to write frame {sequence_id}")
            mask = _largest_mask(
                polygons,
                (source_height, source_width),
                (annotation_height, annotation_width),
            )
            if mask.shape != (height, width):
                mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
            if not mask.any():
                raise ValueError(
                    f"{clip['id']}: {target_label!r} rasterized to an empty mask "
                    f"at VISOR frame {visor_frame}"
                )
            if not cv2.imwrite(str(mask_dir / f"{sequence_id:06d}.png"), mask):
                raise ValueError(f"Failed to write mask {sequence_id}")
        manifest_clips.append(
            {
                "id": clip["id"],
                "input": f"clips/{clip['id']}/frames",
                "gt_mask_dir": f"clips/{clip['id']}/gt_masks",
                "source_video": config["source_video"],
                "source_frame_start": int(clip["start_frame"]),
                "source_frame_end": int(clip["end_frame"]),
                "target_label": target_label,
                "target_prompt": str(clip.get("target_prompt", target_label)),
                "candidate_labels": candidate_labels,
                "contact_labels": contact_labels,
            }
        )
        print(
            f"prepared {clip['id']}: target={target_label}, "
            f"{clip['end_frame'] - clip['start_frame'] + 1} frames",
            flush=True,
        )
    capture.release()

    manifest = {
        "dataset": "EPIC-KITCHENS VISOR",
        "source_video": config["source_video"],
        "fps": fps,
        "source_width": source_width,
        "source_height": source_height,
        "width": width,
        "height": height,
        "clips": manifest_clips,
    }
    (output / "manifest.yaml").write_text(
        yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8"
    )
    (output / "provenance.json").write_text(
        json.dumps(
            {
                "dataset": "EPIC-KITCHENS VISOR",
                "license": "CC BY-NC 4.0",
                "source_video": config["source_video"],
                "source_annotations": config["annotations"],
                "clip_count": len(manifest_clips),
                "frames_per_clip": {
                    item["id"]: item["source_frame_end"] - item["source_frame_start"] + 1
                    for item in manifest_clips
                },
                "target_source": "VISOR sparse in_contact_object relations",
                "source_resolution": [source_width, source_height],
                "annotation_resolution": [annotation_width, annotation_height],
                "evaluation_resolution": [width, height],
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
