"""COCO export for object masks and hand keypoints."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..topology import STANDARD21_NAMES
from .core import ClipAnnotation, HandPose
from .rle import mask_area, mask_to_bbox

HAND_CATEGORY_ID = 1


def _hand_bbox(hand: HandPose) -> list[float]:
    points = [p for p in hand.keypoints_2d if p[2] > 0]
    if not points:
        return [0.0, 0.0, 0.0, 0.0]
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return [min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)]


def _hand_keypoints(hand: HandPose) -> list[float]:
    flat: list[float] = []
    for x, y, confidence in hand.keypoints_2d:
        visibility = 0 if confidence <= 0 else (2 if confidence >= 0.5 else 1)
        flat.extend([float(x), float(y), visibility])
    return flat


def to_coco(clip: ClipAnnotation, file_name_fmt: str = "{:06d}.jpg") -> dict[str, Any]:
    labels = sorted({mask.label for frame in clip.frames for mask in frame.masks})
    category_ids = {label: index + 2 for index, label in enumerate(labels)}
    categories = [
        {
            "id": HAND_CATEGORY_ID,
            "name": "hand",
            "supercategory": "person",
            "keypoints": list(STANDARD21_NAMES),
        }
    ]
    categories.extend(
        {"id": category_ids[label], "name": label, "supercategory": "object"} for label in labels
    )

    images: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    ann_id = 1
    for frame in clip.frames:
        images.append(
            {
                "id": frame.frame_id,
                "file_name": file_name_fmt.format(frame.frame_id),
                "width": clip.video_meta.width,
                "height": clip.video_meta.height,
                "timestamp": frame.timestamp,
            }
        )
        for hand in frame.hands:
            bbox = _hand_bbox(hand)
            annotations.append(
                {
                    "id": ann_id,
                    "image_id": frame.frame_id,
                    "category_id": HAND_CATEGORY_ID,
                    "keypoints": _hand_keypoints(hand),
                    "num_keypoints": sum(1 for point in hand.keypoints_2d if point[2] > 0),
                    "bbox": bbox,
                    "area": float(bbox[2] * bbox[3]),
                    "iscrowd": 0,
                    "score": float(hand.score),
                    "side": hand.side,
                }
            )
            ann_id += 1
        for mask in frame.masks:
            bbox = mask_to_bbox(mask.rle())
            annotations.append(
                {
                    "id": ann_id,
                    "image_id": frame.frame_id,
                    "category_id": category_ids[mask.label],
                    "segmentation": mask.rle(),
                    "bbox": bbox,
                    "area": float(mask_area(mask.rle())),
                    "iscrowd": 0,
                    "instance_id": mask.instance_id,
                    "score": float(mask.score),
                }
            )
            ann_id += 1

    return {
        "info": {
            "description": "EgoTrack active-object mask pipeline",
            "version": clip.schema_version,
            "target_labels": (
                [item.label for item in clip.semantic.objects] if clip.semantic else []
            ),
        },
        "images": images,
        "annotations": annotations,
        "categories": categories,
    }


def save_coco(clip: ClipAnnotation, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_coco(clip), indent=2), encoding="utf-8")
    return path
