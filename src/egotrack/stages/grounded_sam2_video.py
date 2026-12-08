"""Qwen-prompted Grounding DINO detection followed by SAM2 video propagation."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from ..config import DinoConfig, SAM2Config
from ..schema import ClipAnnotation, Detection, Mask, Track
from .base import RunContext, Stage, StageError


def _match_prompt(label: str, prompts: list[tuple[str, str]]) -> tuple[str, str]:
    normalized = label.casefold().strip()
    for prompt_label, prompt in prompts:
        if normalized in prompt.casefold() or prompt.casefold() in normalized:
            return prompt_label, prompt
    return normalized or prompts[0][0], prompts[0][1]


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
            label, _ = _match_prompt(str(raw_label), prompts)
            detections.append(
                Detection(
                    label=label,
                    score=float(score),
                    bbox=[x0, y0, x1 - x0, y1 - y0],
                )
            )
        return detections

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

    def process(self, clip: ClipAnnotation, context: RunContext) -> ClipAnnotation:
        self._load()
        if not clip.semantic.objects:
            raise StageError("Qwen ontology contains no objects")
        prompts = [(item.label, item.prompt) for item in clip.semantic.objects]
        initial_frame = clip.frames[0]
        detections = self._detect(context.frames.get(initial_frame.frame_id), prompts)
        if not detections:
            raise StageError("Grounding DINO found no objects on the initial frame")
        initial_frame.detections.extend(detections)

        frame_dir, frame_ids = self._write_frames(context)
        state = self._predictor.init_state(video_path=str(frame_dir), offload_video_to_cpu=True)
        object_labels: dict[int, str] = {}
        first_frame_by_id: dict[int, int] = {}
        last_frame_by_id: dict[int, int] = {}
        score_by_id: dict[int, float] = {}
        for object_id, detection in enumerate(detections, start=1):
            object_labels[object_id] = detection.label
            first_frame_by_id[object_id] = initial_frame.frame_id
            last_frame_by_id[object_id] = initial_frame.frame_id
            score_by_id[object_id] = detection.score
            x, y, width, height = detection.bbox
            if not hasattr(self._predictor, "add_new_points_or_box"):
                raise StageError(
                    "Installed SAM2 lacks add_new_points_or_box; "
                    "install current facebookresearch/sam2"
                )
            self._predictor.add_new_points_or_box(
                inference_state=state,
                frame_idx=0,
                obj_id=object_id,
                box=np.asarray([x, y, x + width, y + height], dtype=np.float32),
                normalize_coords=False,
            )

        frame_by_id = {frame.frame_id: frame for frame in clip.frames}
        propagated_any = False
        seen_object_ids: set[int] = set()
        for sequence_index, object_ids, mask_logits in self._predictor.propagate_in_video(state):
            if sequence_index >= len(frame_ids):
                raise StageError("SAM2 returned an out-of-range frame index")
            frame_id = frame_ids[sequence_index]
            frame = frame_by_id[frame_id]
            masks = mask_logits.detach().cpu().numpy()
            for position, object_id in enumerate(object_ids):
                object_id = int(object_id)
                binary = masks[position]
                if binary.ndim == 3:
                    binary = binary[0]
                binary = binary > 0
                if not binary.any():
                    continue
                propagated_any = True
                seen_object_ids.add(object_id)
                frame.masks.append(
                    Mask.from_binary(
                        binary,
                        instance_id=object_id,
                        label=object_labels[object_id],
                        score=score_by_id[object_id],
                    )
                )
                last_frame_by_id[object_id] = max(last_frame_by_id[object_id], frame_id)

        if not propagated_any:
            raise StageError("SAM2 produced no non-empty masks")
        missing = sorted(set(object_labels) - seen_object_ids)
        if missing:
            raise StageError(f"SAM2 produced no masks for object ids: {missing}")
        clip.tracks = [
            Track(
                instance_id=object_id,
                label=object_labels[object_id],
                score=score_by_id[object_id],
                first_frame=first_frame_by_id[object_id],
                last_frame=last_frame_by_id[object_id],
            )
            for object_id in sorted(object_labels)
        ]
        clip.provenance["grounding"] = {
            "dino_model": self.dino.model_id,
            "sam2_checkpoint": str(self.sam2.checkpoint),
            "prompt_frame": initial_frame.frame_id,
            "object_count": len(detections),
        }
        return clip

    def close(self) -> None:
        self._dino_model = None
        self._processor = None
        self._predictor = None
        if self._torch is not None and self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()
