"""Draw predicted and ground-truth object masks and encode an MP4."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from ..io.frames import FrameStore
from ..schema import ClipAnnotation, FrameAnnotation
from ..schema.rle import mask_to_bbox
from ..topology import HAND_EDGES


def draw_frame(
    image: np.ndarray,
    frame: FrameAnnotation,
    clip: ClipAnnotation,
    *,
    gt_mask: np.ndarray | None = None,
    show_hands: bool = True,
    show_dino_boxes: bool = True,
    show_target_zoom: bool = True,
) -> np.ndarray:
    canvas = image.copy()
    predicted_blend = image.copy()
    predicted = np.zeros(image.shape[:2], dtype=bool)
    for mask in frame.masks:
        binary = mask.decode() > 0
        predicted |= binary
        predicted_blend[binary] = (0, 215, 255)
    canvas = cv2.addWeighted(predicted_blend, 0.65, canvas, 0.35, 0)

    for mask in frame.masks:
        binary = mask.decode() > 0
        contours, _ = cv2.findContours(
            binary.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(canvas, contours, -1, (0, 255, 255), 4)
        x, y, _, _ = (int(round(value)) for value in mask_to_bbox(mask.rle()))
        cv2.putText(
            canvas,
            f"{mask.label} id={mask.instance_id}",
            (x, max(16, y - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )

    if show_dino_boxes:
        for detection in frame.detections:
            x, y, width, height = (int(round(value)) for value in detection.bbox)
            colour = (255, 255, 0)
            cv2.rectangle(canvas, (x, y), (x + width, y + height), colour, 2)
            text_x = min(max(8, x), max(8, canvas.shape[1] - 360))
            text_y = max(62, min(y - 7, canvas.shape[0] - 8))
            cv2.putText(
                canvas,
                f"DINO: {detection.label} {detection.score:.2f}",
                (text_x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                colour,
                1,
                cv2.LINE_AA,
            )

    if show_hands:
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
    gt = np.zeros(image.shape[:2], dtype=bool)
    iou_text = "GT: unavailable"
    if gt_mask is not None:
        gt = gt_mask > 0
        count, labels, stats, _ = cv2.connectedComponentsWithStats(gt.astype(np.uint8), 8)
        if count > 1:
            largest = int(stats[1:, cv2.CC_STAT_AREA].max())
            keep_ids = [
                index + 1
                for index, area in enumerate(stats[1:, cv2.CC_STAT_AREA])
                if int(area) >= max(16, int(largest * 0.05))
            ]
            gt = np.isin(labels, keep_ids)
        gt_blend = canvas.copy()
        gt_blend[gt] = (0, 210, 60)
        canvas = cv2.addWeighted(gt_blend, 0.22, canvas, 0.78, 0)
        union = np.logical_or(predicted, gt).sum()
        iou = float(np.logical_and(predicted, gt).sum() / union) if union else 1.0
        iou_text = f"GT: green | Pred: yellow | IoU: {iou:.3f}"
    target = ", ".join(item.label for item in clip.semantic.objects) if clip.semantic else "none"
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 50), (20, 20, 20), -1)
    cv2.putText(
        canvas,
        f"TARGET: {target}",
        (8, 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        iou_text,
        (8, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (200, 255, 200),
        1,
        cv2.LINE_AA,
    )
    if not frame.masks:
        cv2.putText(
            canvas,
            "NO PREDICTION",
            (max(8, canvas.shape[1] // 2 - 120), 88),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )

    focus = np.logical_or(predicted, gt)
    if show_target_zoom and focus.any() and canvas.shape[1] >= 320 and canvas.shape[0] >= 240:
        ys, xs = np.where(focus)
        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.max())
        pad = 24
        x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
        x1 = min(canvas.shape[1] - 1, x1 + pad)
        y1 = min(canvas.shape[0] - 1, y1 + pad)
        if x1 - x0 >= 8 and y1 - y0 >= 8:
            crop = canvas[y0 : y1 + 1, x0 : x1 + 1]
            zoom_width, zoom_height = 240, 150
            scale = min(zoom_width / crop.shape[1], zoom_height / crop.shape[0])
            resized = cv2.resize(
                crop,
                (
                    max(1, int(round(crop.shape[1] * scale))),
                    max(1, int(round(crop.shape[0] * scale))),
                ),
                interpolation=cv2.INTER_NEAREST,
            )
            inset = np.zeros((zoom_height + 24, zoom_width, 3), dtype=np.uint8)
            inset[:] = (25, 25, 25)
            cv2.putText(
                inset,
                "TARGET ZOOM",
                (6, 17),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            top = 24 + max(0, (zoom_height - resized.shape[0]) // 2)
            left = max(0, (zoom_width - resized.shape[1]) // 2)
            inset[top : top + resized.shape[0], left : left + resized.shape[1]] = resized
            right = canvas.shape[1] - 8
            left_panel = right - zoom_width
            canvas[58 : 58 + inset.shape[0], left_panel:right] = inset
            cv2.rectangle(
                canvas,
                (left_panel, 58),
                (right, 58 + inset.shape[0]),
                (0, 255, 255),
                1,
            )
    return canvas


def render_overlay(
    clip: ClipAnnotation,
    frames: FrameStore,
    output_dir: str | Path,
    *,
    fps: float | None = None,
    gt_mask_dir: str | Path | None = None,
    show_hands: bool = True,
    show_dino_boxes: bool = True,
    show_target_zoom: bool = True,
) -> Path:
    output = Path(output_dir)
    frame_output = output / "viz"
    frame_output.mkdir(parents=True, exist_ok=True)
    video_path = output / "overlay.mp4"
    writer = None
    try:
        for frame in clip.frames:
            gt_mask = None
            if gt_mask_dir is not None:
                gt_path = Path(gt_mask_dir) / f"{frame.frame_id:06d}.png"
                if gt_path.is_file():
                    gt_mask = cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE)
                    if gt_mask is None:
                        raise RuntimeError(f"Cannot read ground-truth mask: {gt_path}")
            canvas = draw_frame(
                frames.get(frame.frame_id),
                frame,
                clip,
                gt_mask=gt_mask,
                show_hands=show_hands,
                show_dino_boxes=show_dino_boxes,
                show_target_zoom=show_target_zoom,
            )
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
