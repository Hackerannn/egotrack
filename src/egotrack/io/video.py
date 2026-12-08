"""Video probing and deterministic frame iteration."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def is_video_file(path: str | Path) -> bool:
    return Path(path).suffix.lower() in VIDEO_EXTS


def probe_video(path: str | Path) -> dict[str, float | int | str | None]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {path}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
        codec = "".join(chr((fourcc >> 8 * i) & 0xFF) for i in range(4)).strip("\x00")
    finally:
        cap.release()
    return {
        "fps": fps,
        "width": width,
        "height": height,
        "num_frames": frames,
        "codec": codec or None,
        "duration_sec": frames / fps if fps else None,
    }


class VideoReader:
    def __init__(
        self,
        path: str | Path,
        *,
        sample_fps: float | None,
        stride: int,
        max_frames: int | None,
    ) -> None:
        self.path = str(path)
        self.meta = probe_video(path)
        source_fps = float(self.meta["fps"])
        self.stride = max(1, round(source_fps / sample_fps)) if sample_fps else max(1, stride)
        self.max_frames = max_frames

    def __iter__(self) -> Iterator[tuple[int, float, np.ndarray]]:
        cap = cv2.VideoCapture(self.path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {self.path}")
        idx = 0
        kept = 0
        fps = float(self.meta["fps"])
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if idx % self.stride == 0:
                    yield idx, idx / fps, frame
                    kept += 1
                    if self.max_frames and kept >= self.max_frames:
                        break
                idx += 1
        finally:
            cap.release()


class ImageDirReader:
    def __init__(
        self,
        path: str | Path,
        *,
        stride: int,
        max_frames: int | None,
        fps: float = 30.0,
    ) -> None:
        self.files = sorted(p for p in Path(path).iterdir() if p.suffix.lower() in IMAGE_EXTS)
        if not self.files:
            raise FileNotFoundError(f"No images found in {path}")
        self.stride = max(1, stride)
        self.max_frames = max_frames
        self.fps = fps

    def __iter__(self) -> Iterator[tuple[int, float, np.ndarray]]:
        kept = 0
        for idx, path in enumerate(self.files):
            if idx % self.stride:
                continue
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"Cannot read image: {path}")
            yield idx, idx / self.fps, image
            kept += 1
            if self.max_frames and kept >= self.max_frames:
                break
