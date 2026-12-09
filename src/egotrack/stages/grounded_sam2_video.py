"""Qwen-prompted Grounding DINO detection followed by SAM2 video propagation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ..config import DinoConfig, SAM2Config
from ..io.roi import CropROI, hand_rois
from ..schema import ClipAnnotation, Detection, Mask, Track
from .base import RunContext, Stage, StageError


@dataclass
class _SeedCandidate:
    frame_index: int
    frame_id: int
    detection: Detection
    quality: float


def _match_prompt(label: str, prompts: list[tuple[str, str]]) -> tuple[str, str] | None:
    normalized = label.casefold().strip()
    for prompt_label, prompt in prompts:
        if normalized in prompt.casefold() or prompt.casefold() in normalized:
            return prompt_label, prompt
    return None


def _box_iou(left: Detection, right: Detection) -> float:
    lx, ly, lw, lh = left.bbox
    rx, ry, rw, rh = right.bbox
    x0 = max(lx, rx)
    y0 = max(ly, ry)
    x1 = min(lx + lw, rx + rw)
    y1 = min(ly + lh, ry + rh)
    intersection = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    union = max(0.0, lw) * max(0.0, lh) + max(0.0, rw) * max(0.0, rh) - intersection
    return intersection / union if union > 0 else 0.0


def _filter_detections(
    detections: list[Detection],
    *,
    image_width: int,
    image_height: int,
    config: DinoConfig,
) -> tuple[list[Detection], list[dict[str, float | str]]]:
    image_area = max(1, image_width * image_height)
    kept: list[Detection] = []
    rejected: list[dict[str, float | str]] = []
    for detection in sorted(detections, key=lambda item: item.score, reverse=True):
        _, _, width, height = detection.bbox
        area_ratio = max(0.0, width) * max(0.0, height) / image_area
        if not config.min_box_area_ratio <= area_ratio <= config.max_box_area_ratio:
            rejected.append(
                {
                    "label": detection.label,
                    "reason": "area_ratio",
                    "value": round(area_ratio, 6),
                }
            )
            continue
        overlap = max(
            (_box_iou(detection, existing) for existing in kept),
            default=0.0,
        )
        if overlap > config.nms_iou_threshold:
            rejected.append(
                {
                    "label": detection.label,
                    "reason": "duplicate_box",
                    "value": round(overlap, 6),
                }
            )
            continue
        kept.append(detection)
        if len(kept) >= config.max_detections:
            break
    return kept, rejected


def _mask_quality_errors(
    *,
    coverage_by_object: dict[int, float],
    duplicate_mask_frames: int,
    multi_object_frames: int,
    config: SAM2Config,
) -> tuple[list[str], float]:
    errors: list[str] = []
    low_coverage = {
        object_id: round(coverage, 4)
        for object_id, coverage in coverage_by_object.items()
        if coverage < config.min_mask_coverage
    }
    if low_coverage:
        errors.append(f"mask coverage below {config.min_mask_coverage:.0%}: {low_coverage}")
    duplicate_ratio = duplicate_mask_frames / multi_object_frames if multi_object_frames else 0.0
    if duplicate_ratio > config.max_duplicate_mask_ratio:
        errors.append(
            "duplicate object masks in "
            f"{duplicate_mask_frames}/{multi_object_frames} multi-object frames"
        )
    return errors, duplicate_ratio


class GroundedSAM2VideoStage(Stage):
    name = "grounded_sam2_video"

    def __init__(self, dino: DinoConfig, sam2: SAM2Config, device: str) -> None:
        self.dino = dino
        self.sam2 = sam2
        self.device = device
        self._torch = None
        self._processor = None
        self._dino_model = None
        self._predictor = None

    def _load(self) -> None:
        try:
            import torch
            from transformers import AutoProcessor, GroundingDinoForObjectDetection
        except ImportError as exc:
            raise StageError(
                "Grounding DINO requires torch, torchvision, and transformers"
            ) from exc
        if not torch.cuda.is_available():
            raise StageError("CUDA is required for the EgoTrack real-model pipeline")
        try:
            self._processor = AutoProcessor.from_pretrained(self.dino.model_id)
            self._dino_model = (
                GroundingDinoForObjectDetection.from_pretrained(self.dino.model_id)
                .to(self.device)
                .eval()
            )
        except Exception as exc:
            raise StageError(f"Failed to load Grounding DINO: {exc}") from exc
        try:
            from sam2.build_sam import build_sam2_video_predictor
        except ImportError as exc:
            raise StageError(
                "SAM2 is not installed. Install facebookresearch/sam2 and provide a checkpoint."
            ) from exc
        try:
            self._predictor = build_sam2_video_predictor(
                self.sam2.config,
                str(self.sam2.checkpoint),
                device=self.device,
            )
        except Exception as exc:
            raise StageError(f"Failed to load SAM2 video predictor: {exc}") from exc
        self._torch = torch

    def _detect(self, image: np.ndarray, prompts: list[tuple[str, str]]) -> list[Detection]:
        from PIL import Image

        text = ". ".join(prompt for _, prompt in prompts) + "."
        pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        inputs = self._processor(images=pil, text=text, return_tensors="pt").to(self.device)
        with self._torch.inference_mode():
            outputs = self._dino_model(**inputs)
        kwargs = {
            "outputs": outputs,
            "input_ids": inputs["input_ids"],
            "target_sizes": [(image.shape[0], image.shape[1])],
        }
        try:
            result = self._processor.post_process_grounded_object_detection(
                **kwargs,
                box_threshold=self.dino.box_threshold,
                text_threshold=self.dino.text_threshold,
            )[0]
        except TypeError:
            result = self._processor.post_process_grounded_object_detection(
                **kwargs,
                threshold=self.dino.box_threshold,
                text_threshold=self.dino.text_threshold,
            )[0]
        boxes = result.get("boxes")
        if boxes is None or not len(boxes):
            return []
        scores = result["scores"]
        labels = result.get("text_labels", result.get("labels", []))
        detections: list[Detection] = []
        for box, score, raw_label in zip(boxes, scores, labels, strict=False):
            x0, y0, x1, y1 = (float(value) for value in box.tolist())
            matched = _match_prompt(str(raw_label), prompts)
            if matched is None:
                continue
            label, _ = matched
            detections.append(
                Detection(
                    label=label,
                    score=float(score),
                    bbox=[x0, y0, x1 - x0, y1 - y0],
                )
            )
        return detections

    def _detect_at_frame(
        self,
        frame,
        image: np.ndarray,
        prompts: list[tuple[str, str]],
    ) -> tuple[
        list[Detection],
        list[dict[str, float | int | str]],
        int,
        list[dict[str, float | int | str]],
    ]:
        sources = [CropROI(0, 0, image.shape[1], image.shape[0])]
        if self.dino.use_hand_crops:
            sources.extend(
                hand_rois(
                    frame.hands,
                    image_width=image.shape[1],
                    image_height=image.shape[0],
                    margin=self.dino.hand_crop_margin,
                    min_size=self.dino.hand_crop_min_size,
                )
            )
        raw_detections: list[Detection] = []
        crops: list[dict[str, float | int | str]] = []
        for roi in sources:
            local_detections = self._detect(roi.crop(image), prompts)
            for detection in local_detections:
                detection.bbox = roi.to_global_bbox(detection.bbox)
                raw_detections.append(detection)
            crops.append(
                {
                    "frame_id": frame.frame_id,
                    "x": roi.x,
                    "y": roi.y,
                    "width": roi.width,
                    "height": roi.height,
                }
            )
        filtered, rejected = _filter_detections(
            raw_detections,
            image_width=image.shape[1],
            image_height=image.shape[0],
            config=self.dino,
        )
        best_by_label: dict[str, Detection] = {}
        for detection in filtered:
            best_by_label.setdefault(detection.label, detection)
        return (
            list(best_by_label.values()),
            [{"frame_id": frame.frame_id, **item} for item in rejected],
            len(raw_detections),
            crops,
        )

    @staticmethod
    def _write_frames(context: RunContext) -> tuple[Path, list[int]]:
        frame_dir = context.output_dir / ".work" / "sam2_frames"
        frame_dir.mkdir(parents=True, exist_ok=True)
        for old_frame in frame_dir.glob("*.jpg"):
            old_frame.unlink()
        frame_ids = context.frames.frame_ids()
        for sequence_index, frame_id in enumerate(frame_ids):
            path = frame_dir / f"{sequence_index:06d}.jpg"
            if not cv2.imwrite(str(path), context.frames.get(frame_id)):
                raise StageError(f"Failed to write SAM2 frame: {path}")
        return frame_dir, frame_ids

    @staticmethod
    def _candidate_quality(detection: Detection, image_shape: tuple[int, int], frame) -> float:
        height, width = image_shape
        x, y, box_width, box_height = detection.bbox
        area_ratio = max(0.0, box_width) * max(0.0, box_height) / max(1, width * height)
        quality = detection.score
        if area_ratio > 0.25:
            quality *= 0.35
        elif area_ratio > 0.15:
            quality *= 0.65
        if area_ratio < 0.0002:
            quality *= 0.7
        if frame.hands:
            box_right = x + box_width
            box_bottom = y + box_height
            distances = []
            for hand in frame.hands:
                points = hand.kp2d_array()[:, :2]
                hand_left, hand_top = points.min(axis=0)
                hand_right, hand_bottom = points.max(axis=0)
                gap_x = max(
                    0.0,
                    max(x, hand_left) - min(box_right, hand_right),
                )
                gap_y = max(
                    0.0,
                    max(y, hand_top) - min(box_bottom, hand_bottom),
                )
                distances.append(float(np.hypot(gap_x, gap_y)))
            nearest_gap = min(distances, default=0.0)
            normalized_gap = nearest_gap / np.hypot(width, height)
            if normalized_gap > 0.15:
                quality *= 0.4
            elif normalized_gap > 0.07:
                quality *= 0.75
            else:
                quality *= 1.1
        return quality

    def _clean_mask(self, binary: np.ndarray) -> np.ndarray:
        component_count, labels, stats, _ = cv2.connectedComponentsWithStats(
            binary.astype(np.uint8),
            8,
        )
        if component_count <= 1:
            return binary
        areas = stats[1:, cv2.CC_STAT_AREA]
        largest = int(areas.max())
        minimum = max(16, int(round(largest * self.sam2.min_component_ratio)))
        keep_ids = [index + 1 for index, area in enumerate(areas) if int(area) >= minimum]
        cleaned = np.isin(labels, keep_ids)
        kernel_size = int(self.sam2.mask_close_kernel)
        if kernel_size > 1:
            kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
            cleaned = cv2.morphologyEx(
                cleaned.astype(np.uint8),
                cv2.MORPH_CLOSE,
                kernel,
            ).astype(bool)
        return cleaned

    @staticmethod
    def _normalize_box(
        detection: Detection,
        *,
        image_width: int,
        image_height: int,
    ) -> np.ndarray:
        """Convert an image-space xywh box to SAM2's normalized xyxy format."""
        x, y, width, height = detection.bbox
        return np.asarray(
            [
                x / max(1, image_width),
                y / max(1, image_height),
                (x + width) / max(1, image_width),
                (y + height) / max(1, image_height),
            ],
            dtype=np.float32,
        )

    def _propagate_seed(
        self,
        *,
        frame_dir: Path,
        frame_ids: list[int],
        anchor_index: int,
        detection: Detection,
        image_width: int,
        image_height: int,
    ) -> dict[int, np.ndarray]:
        # SAM2 internally resizes video frames to a square canvas. Pixel-space boxes
        # would therefore be distorted on non-square input frames.
        box = self._normalize_box(
            detection,
            image_width=image_width,
            image_height=image_height,
        )
        masks_by_frame: dict[int, np.ndarray] = {}
        directions = (
            (False, len(frame_ids) - anchor_index),
            (True, anchor_index + 1),
        )
        for reverse, limit in directions:
            if limit <= 0:
                continue
            state = self._predictor.init_state(
                video_path=str(frame_dir),
                offload_video_to_cpu=True,
            )
            self._predictor.add_new_points_or_box(
                inference_state=state,
                frame_idx=anchor_index,
                obj_id=1,
                box=box,
                # The normalized xyxy box is already in [0, 1]. In the SAM2
                # video API this corresponds to normalize_coords=False.
                normalize_coords=False,
            )
            for sequence_index, object_ids, mask_logits in self._predictor.propagate_in_video(
                state,
                start_frame_idx=anchor_index,
                max_frame_num_to_track=limit,
                reverse=reverse,
            ):
                if 1 not in {int(value) for value in object_ids}:
                    continue
                position = [int(value) for value in object_ids].index(1)
                binary = mask_logits.detach().cpu().numpy()[position]
                if binary.ndim == 3:
                    binary = binary[0]
                binary = binary > 0
                if binary.any():
                    masks_by_frame[frame_ids[sequence_index]] = self._clean_mask(binary)
        return masks_by_frame

    def process(self, clip: ClipAnnotation, context: RunContext) -> ClipAnnotation:
        self._load()
        if not clip.semantic.objects:
            raise StageError("Qwen ontology contains no objects")
        if len(clip.semantic.objects) != 1:
            raise StageError("Final active-object experiments require exactly one target")
        # Qwen's prompt describes the action and often contains words such as
        # "hand". Use its selected canonical label for DINO grounding, otherwise
        # a generic "hand" phrase can be misclassified as the target object.
        prompts = [(item.label, item.label) for item in clip.semantic.objects]
        object_label = prompts[0][0]
        frame_dir, frame_ids = self._write_frames(context)
        frame_by_id = {frame.frame_id: frame for frame in clip.frames}
        first_image = context.frames.get(frame_ids[0])
        image_height, image_width = first_image.shape[:2]
        raw_detection_count = 0
        usable_detection_count = 0
        rejected_detections: list[dict[str, float | int | str]] = []
        detection_crops: list[dict[str, float | int | str]] = []
        anchor_frames: list[int] = []
        candidates: list[_SeedCandidate] = []
        interval = self.dino.detect_interval_sec
        sampled_fps = clip.video_meta.sampled_fps or clip.video_meta.fps
        chunk_size = (
            max(1, round(sampled_fps * interval)) if interval is not None else len(frame_ids)
        )

        for anchor_index in range(0, len(frame_ids), chunk_size):
            anchor_frame_id = frame_ids[anchor_index]
            anchor_frame = frame_by_id[anchor_frame_id]
            anchor_image = context.frames.get(anchor_frame_id)
            detections, rejected, raw_count, crops = self._detect_at_frame(
                anchor_frame,
                anchor_image,
                prompts,
            )
            raw_detection_count += raw_count
            rejected_detections.extend(rejected)
            detection_crops.extend(crops)
            if not detections:
                continue
            anchor_frame.detections.extend(detections)
            anchor_frames.append(anchor_frame_id)
            usable_detection_count += len(detections)
            hand_frame = anchor_frame
            if self.dino.rank_seeds_near_hand and not hand_frame.hands:
                for offset in range(1, chunk_size + 1):
                    nearby_indices = (anchor_index - offset, anchor_index + offset)
                    hand_frame = next(
                        (
                            frame_by_id[frame_ids[index]]
                            for index in nearby_indices
                            if 0 <= index < len(frame_ids) and frame_by_id[frame_ids[index]].hands
                        ),
                        hand_frame,
                    )
                    if hand_frame.hands:
                        break
            candidates.extend(
                _SeedCandidate(
                    frame_index=anchor_index,
                    frame_id=anchor_frame_id,
                    detection=detection,
                    quality=self._candidate_quality(
                        detection,
                        (anchor_image.shape[0], anchor_image.shape[1]),
                        hand_frame,
                    ),
                )
                for detection in detections
            )

        if not candidates:
            raise StageError("Grounding DINO produced no usable target detections")
        if not hasattr(self._predictor, "add_new_points_or_box"):
            raise StageError(
                "Installed SAM2 lacks add_new_points_or_box; install current facebookresearch/sam2"
            )
        candidates.sort(key=lambda item: item.quality, reverse=True)
        tried: list[dict[str, float | int | str]] = []
        best_candidate: _SeedCandidate | None = None
        best_masks: dict[int, np.ndarray] = {}
        for candidate in candidates[: self.dino.seed_candidate_limit]:
            masks_by_frame = self._propagate_seed(
                frame_dir=frame_dir,
                frame_ids=frame_ids,
                anchor_index=candidate.frame_index,
                detection=candidate.detection,
                image_width=image_width,
                image_height=image_height,
            )
            coverage = len(masks_by_frame) / max(1, len(frame_ids))
            mean_area = (
                float(np.mean([mask.mean() for mask in masks_by_frame.values()]))
                if masks_by_frame
                else 0.0
            )
            tried.append(
                {
                    "frame_id": candidate.frame_id,
                    "dino_score": round(candidate.detection.score, 6),
                    "quality": round(candidate.quality, 6),
                    "coverage": round(coverage, 4),
                    "mean_mask_area": round(mean_area, 6),
                }
            )
            if len(masks_by_frame) > len(best_masks) or (
                len(masks_by_frame) == len(best_masks)
                and candidate.quality > (best_candidate.quality if best_candidate else -1)
            ):
                best_candidate = candidate
                best_masks = masks_by_frame
            if coverage >= self.dino.preferred_seed_coverage:
                best_candidate = candidate
                best_masks = masks_by_frame
                break

        if not best_masks or best_candidate is None:
            raise StageError("SAM2 produced no non-empty masks")
        coverage_by_object = {1: len(best_masks) / max(1, len(frame_ids))}
        quality_errors, duplicate_mask_ratio = _mask_quality_errors(
            coverage_by_object=coverage_by_object,
            duplicate_mask_frames=0,
            multi_object_frames=0,
            config=self.sam2,
        )
        if quality_errors:
            detection_summary = (
                f"{raw_detection_count} raw DINO detections, "
                f"{usable_detection_count} usable after filtering"
            )
            raise StageError(
                f"SAM2 quality check failed ({detection_summary}): " + "; ".join(quality_errors)
            )
        for frame_id, binary in best_masks.items():
            frame_by_id[frame_id].masks.append(
                Mask.from_binary(
                    binary,
                    instance_id=1,
                    label=object_label,
                    score=best_candidate.detection.score,
                )
            )
        mask_frames = sorted(best_masks)
        clip.tracks = [
            Track(
                instance_id=1,
                label=object_label,
                score=best_candidate.detection.score,
                first_frame=mask_frames[0],
                last_frame=mask_frames[-1],
            )
        ]
        clip.provenance["grounding"] = {
            "dino_model": self.dino.model_id,
            "sam2_checkpoint": str(self.sam2.checkpoint),
            "prompt_frame": best_candidate.frame_id,
            "selected_seed_box": best_candidate.detection.bbox,
            "selected_seed_score": best_candidate.detection.score,
            "anchor_frames": anchor_frames,
            "seed_candidates": tried,
            "object_count": 1,
            "raw_detection_count": raw_detection_count,
            "detection_crops": detection_crops,
            "rejected_detections": rejected_detections,
            "mask_coverage": {"1": round(coverage_by_object[1], 4)},
            "duplicate_mask_ratio": round(duplicate_mask_ratio, 4),
        }
        return clip

    def close(self) -> None:
        self._dino_model = None
        self._processor = None
        self._predictor = None
        if self._torch is not None and self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()
