"""Draw object, hand, and interaction annotations and encode an MP4."""

from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np

from ..io.frames import FrameStore
from ..schema import ClipAnnotation, FrameAnnotation
from ..schema.rle import mask_to_bbox
from ..topology import FINGERTIP_INDICES, HAND_EDGES


def _colour(instance_id: int) -> tuple[int, int, int]:
    digest = hashlib.sha1(str(instance_id).encode("utf-8")).digest()
    return int(digest[0]), int(digest[1]), int(digest[2])


def draw_frame(image: np.ndarray, frame: FrameAnnotation, clip: ClipAnnotation) -> np.ndarray:
    canvas = image.copy()
    blended = image.copy()
    for mask in frame.masks:
        binary = mask.decode() > 0
        blended[binary] = _colour(mask.instance_id)
    canvas = cv2.addWeighted(blended, 0.35, canvas, 0.65, 0)

    for mask in frame.masks:
        x, y, width, height = (int(round(value)) for value in mask_to_bbox(mask.rle()))
        colour = _colour(mask.instance_id)
        cv2.rectangle(canvas, (x, y), (x + width, y + height), colour, 2)
        cv2.putText(
            canvas,
            f"{mask.label} id={mask.instance_id}",
            (x, max(16, y - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            colour,
            1,
            cv2.LINE_AA,
        )

    for detection in frame.detections:
        x, y, width, height = (int(round(value)) for value in detection.bbox)
        cv2.rectangle(canvas, (x, y), (x + width, y + height), (0, 255, 255), 1)

    contact_hand_ids = {item.hand_track_id for item in frame.interactions}
    for hand in frame.hands:
        colour = (255, 120, 0) if hand.side == "left" else (0, 160, 255)
        keypoints = hand.kp2d_array()
        for start, end in HAND_EDGES:
            p1 = tuple(np.round(keypoints[start, :2]).astype(int))
            p2 = tuple(np.round(keypoints[end, :2]).astype(int))
            cv2.line(canvas, p1, p2, colour, 2)
        for x, y, confidence in keypoints:
            if confidence > 0:
                cv2.circle(canvas, (int(round(x)), int(round(y))), 3, colour, -1)
        if hand.track_id in contact_hand_ids:
            for index in FINGERTIP_INDICES:
                x, y = keypoints[index, :2]
                cv2.circle(canvas, (int(round(x)), int(round(y))), 6, (0, 0, 255), 2)

    active = ", ".join(
        f"{item.label}:{item.object_id} ({item.hand_track_id})" for item in frame.active_objects
    )
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 48), (20, 20, 20), -1)
    cv2.putText(
        canvas,
        f"TASK: {clip.semantic.task}",
        (8, 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"ACTIVE: {active or 'none'}",
        (8, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (200, 255, 200),
        1,
        cv2.LINE_AA,
    )
    return canvas


def render_overlay(
    clip: ClipAnnotation,
    frames: FrameStore,
    output_dir: str | Path,
    *,
    fps: float | None = None,
) -> Path:
    output = Path(output_dir)
    frame_output = output / "viz"
    frame_output.mkdir(parents=True, exist_ok=True)
    video_path = output / "overlay.mp4"
    writer = None
    try:
        for frame in clip.frames:
            canvas = draw_frame(frames.get(frame.frame_id), frame, clip)
            cv2.imwrite(str(frame_output / f"{frame.frame_id:06d}.jpg"), canvas)
            if writer is None:
                height, width = canvas.shape[:2]
                video_fps = fps or clip.video_meta.sampled_fps or clip.video_meta.fps
                writer = cv2.VideoWriter(
                    str(video_path),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    float(video_fps),
                    (width, height),
                )
                if not writer.isOpened():
                    raise RuntimeError("Cannot open overlay.mp4 writer")
            writer.write(canvas)
    finally:
        if writer is not None:
            writer.release()
    if not video_path.is_file() or video_path.stat().st_size == 0:
        raise RuntimeError("Overlay video was not created")
    return video_path
