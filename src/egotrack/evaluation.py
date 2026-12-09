"""Ground-truth mask evaluation for active-object experiments."""

from __future__ import annotations

import json
import re
from pathlib import Path
from statistics import mean
from typing import Any

import cv2
import numpy as np

from .schema import ClipAnnotation


def normalize_label(value: str) -> str:
    value = re.sub(r"[^a-z0-9]+", " ", value.casefold())
    return " ".join(value.split())


def _read_mask(path: Path, shape: tuple[int, int]) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Cannot read ground-truth mask: {path}")
    if image.shape != shape:
        image = cv2.resize(image, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return image > 0


def _iou(left: np.ndarray, right: np.ndarray) -> float:
    union = np.logical_or(left, right).sum()
    return float(np.logical_and(left, right).sum() / union) if union else 1.0


def _dice(left: np.ndarray, right: np.ndarray) -> float:
    denominator = left.sum() + right.sum()
    return float(2 * np.logical_and(left, right).sum() / denominator) if denominator else 1.0


def _predicted_mask(frame, expected_label: str) -> np.ndarray | None:
    if not frame.masks:
        return None
    expected = normalize_label(expected_label)
    matching = [mask for mask in frame.masks if normalize_label(mask.label) == expected]
    candidates = matching or frame.masks
    selected = max(
        candidates,
        key=lambda mask: np.asarray(mask.size, dtype=np.int64).prod() * int(mask.score > 0),
    )
    return selected.decode() > 0


def evaluate_target_labels(
    expected_label: str,
    predicted_labels: list[str],
) -> dict[str, Any]:
    expected_normalized = normalize_label(expected_label)
    predicted_normalized = [normalize_label(label) for label in predicted_labels]
    exact_match = expected_normalized in predicted_normalized
    expected_tokens = set(expected_normalized.split())
    relaxed_match = any(
        expected_tokens <= set(label.split()) or set(label.split()) <= expected_tokens
        for label in predicted_normalized
    )
    return {
        "expected_target": expected_label,
        "predicted_targets": predicted_labels,
        "target_match": exact_match,
        "target_match_relaxed": relaxed_match,
    }


def evaluate_run(
    run_dir: str | Path,
    gt_mask_dir: str | Path,
    expected_label: str,
    *,
    relaxed_target_match: bool = True,
) -> dict[str, Any]:
    root = Path(run_dir)
    gt_root = Path(gt_mask_dir)
    clip = ClipAnnotation.load(root / "clip_full.json")
    pred_labels = sorted({mask.label for frame in clip.frames for mask in frame.masks})
    if not pred_labels and clip.semantic:
        pred_labels = [item.label for item in clip.semantic.objects]
    target_metrics = evaluate_target_labels(expected_label, pred_labels)

    ious: list[float] = []
    dices: list[float] = []
    pred_areas: list[float] = []
    gt_areas: list[float] = []
    pred_temporal: list[float] = []
    gt_temporal: list[float] = []
    previous_pred: np.ndarray | None = None
    previous_gt: np.ndarray | None = None
    missing_prediction = 0
    gt_frames = 0

    for frame in clip.frames:
        gt_path = gt_root / f"{frame.frame_id:06d}.png"
        if not gt_path.is_file():
            continue
        gt = _read_mask(gt_path, (clip.video_meta.height, clip.video_meta.width))
        pred = _predicted_mask(frame, expected_label)
        if pred is None:
            missing_prediction += 1
            pred = np.zeros_like(gt, dtype=bool)
        gt_frames += 1
        pred_areas.append(float(pred.mean()))
        gt_areas.append(float(gt.mean()))
        ious.append(_iou(pred, gt))
        dices.append(_dice(pred, gt))
        if previous_pred is not None and previous_gt is not None:
            pred_temporal.append(_iou(previous_pred, pred))
            gt_temporal.append(_iou(previous_gt, gt))
        previous_pred = pred
        previous_gt = gt

    return {
        "run": str(root),
        **target_metrics,
        "target_match_relaxed": (
            target_metrics["target_match_relaxed"]
            if relaxed_target_match
            else target_metrics["target_match"]
        ),
        "gt_mask_frames": gt_frames,
        "predicted_mask_frames": gt_frames - missing_prediction,
        "mask_coverage": round((gt_frames - missing_prediction) / max(gt_frames, 1), 4),
        "mean_iou": round(mean(ious), 4) if ious else 0.0,
        "mean_dice": round(mean(dices), 4) if dices else 0.0,
        "mean_pred_area_ratio": round(mean(pred_areas), 4) if pred_areas else 0.0,
        "mean_gt_area_ratio": round(mean(gt_areas), 4) if gt_areas else 0.0,
        "temporal_iou": round(mean(pred_temporal), 4) if pred_temporal else 0.0,
        "gt_temporal_iou": round(mean(gt_temporal), 4) if gt_temporal else 0.0,
        "runtime_sec": clip.provenance.get("runtime", {}).get("total_sec"),
        "dino_anchors": clip.provenance.get("grounding", {}).get("anchor_frames", []),
    }


def write_evaluation(metrics: dict[str, Any], path: str | Path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return output
