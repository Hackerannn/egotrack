"""Deterministic uncompressed COCO RLE helpers."""

from __future__ import annotations

from typing import Any

import numpy as np

RLE = dict[str, Any]


def encode_mask(binary: np.ndarray) -> RLE:
    mask = (np.asarray(binary) > 0).astype(np.uint8)
    if mask.ndim != 2:
        raise ValueError(f"mask must be 2D, got {mask.shape}")
    height, width = mask.shape
    flat = np.asfortranarray(mask).reshape(-1, order="F")
    counts: list[int] = []
    previous = False
    run = 0
    for value in flat:
        current = bool(value)
        if current == previous:
            run += 1
        else:
            counts.append(run)
            run = 1
            previous = current
    counts.append(run)
    return {"size": [int(height), int(width)], "counts": counts}


def decode_mask(rle: RLE) -> np.ndarray:
    if not isinstance(rle["counts"], (list, tuple)):
        raise ValueError("EgoTrack stores uncompressed RLE only")
    height, width = map(int, rle["size"])
    flat = np.zeros(height * width, dtype=np.uint8)
    cursor = 0
    value = 0
    for run in rle["counts"]:
        run = int(run)
        if value:
            flat[cursor : cursor + run] = 1
        cursor += run
        value ^= 1
    return flat.reshape((width, height)).T


def mask_to_bbox(rle: RLE) -> list[float]:
    mask = decode_mask(rle)
    ys, xs = np.where(mask > 0)
    if not xs.size:
        return [0.0, 0.0, 0.0, 0.0]
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    return [float(x0), float(y0), float(x1 - x0 + 1), float(y1 - y0 + 1)]


def mask_area(rle: RLE) -> int:
    return int(decode_mask(rle).sum())
