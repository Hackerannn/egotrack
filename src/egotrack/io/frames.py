"""Frame ingestion into a canonical in-memory store."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from ..schema.core import VideoMeta
from .video import ImageDirReader, VideoReader, is_video_file


@dataclass
class FrameStore:
    meta: VideoMeta
    _frames: dict[int, np.ndarray] = field(default_factory=dict)
    _timestamps: dict[int, float] = field(default_factory=dict)

    def add(self, frame_id: int, image: np.ndarray, timestamp: float) -> None:
        if image is None or image.ndim != 3:
            raise ValueError(f"invalid frame {frame_id}")
        self._frames[frame_id] = image
        self._timestamps[frame_id] = float(timestamp)

    def get(self, frame_id: int) -> np.ndarray:
        return self._frames[frame_id]

    def timestamp(self, frame_id: int) -> float:
        return self._timestamps[frame_id]

    def frame_ids(self) -> list[int]:
        return sorted(self._frames)

    def __len__(self) -> int:
        return len(self._frames)


def _source(
    path: Path,
    *,
    sample_fps: float | None,
    stride: int,
    max_frames: int | None,
) -> tuple[VideoMeta, Iterator[tuple[int, float, np.ndarray]]]:
    if path.is_dir():
        reader = ImageDirReader(path, stride=stride, max_frames=max_frames)
        first = cv2.imread(str(reader.files[0]))
        if first is None:
            raise ValueError(f"Cannot read image: {reader.files[0]}")
        meta = VideoMeta(
            path=str(path),
            fps=reader.fps,
            width=int(first.shape[1]),
            height=int(first.shape[0]),
            num_frames=len(reader.files),
            sampled_fps=reader.fps / reader.stride,
        )
        return meta, iter(reader)
    if is_video_file(path):
        reader = VideoReader(path, sample_fps=sample_fps, stride=stride, max_frames=max_frames)
        info = reader.meta
        meta = VideoMeta(
            path=str(path),
            fps=float(info["fps"]),
            width=int(info["width"]),
            height=int(info["height"]),
            num_frames=int(info["num_frames"]),
            codec=info["codec"],
            duration_sec=info["duration_sec"],
            sampled_fps=float(info["fps"]) / reader.stride,
        )
        return meta, iter(reader)
    raise FileNotFoundError(f"Input must be a video or image directory: {path}")


def load_frame_store(
    input_path: str | Path,
    *,
    sample_fps: float | None,
    stride: int,
    max_frames: int | None,
) -> FrameStore:
    meta, frames = _source(
        Path(input_path), sample_fps=sample_fps, stride=stride, max_frames=max_frames
    )
    store = FrameStore(meta=meta)
    for frame_id, timestamp, image in frames:
        store.add(frame_id, image, timestamp)
    if not len(store):
        raise ValueError("No frames were decoded")
    meta.num_frames = len(store)
    return store
