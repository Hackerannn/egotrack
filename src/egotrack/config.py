"""Strict configuration for the real EgoTrack pipeline."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator


class IOConfig(BaseModel):
    sample_fps: float | None = None
    stride: int = 1
    max_frames: int | None = None

    @field_validator("stride")
    @classmethod
    def _stride(cls, value: int) -> int:
        if value < 1:
            raise ValueError("io.stride must be >= 1")
        return value


class QwenConfig(BaseModel):
    model_id: str
    keyframe_count: int = 4
    max_objects: int = Field(default=3, ge=1, le=5)
    candidate_labels: list[str] = Field(default_factory=list)
    max_new_tokens: int = 512
    device_map: str = "cuda"
    local_files_only: bool = False

    @field_validator("keyframe_count")
    @classmethod
    def _keyframes(cls, value: int) -> int:
        if not 1 <= value <= 8:
            raise ValueError("qwen.keyframe_count must be between 1 and 8")
        return value

    @field_validator("device_map")
    @classmethod
    def _cuda_map(cls, value: str) -> str:
        if not value.startswith("cuda"):
            raise ValueError("qwen.device_map must target CUDA")
        return value


class MediaPipeConfig(BaseModel):
    model_path: Path
    num_hands: int = 2
    min_detection_confidence: float = 0.5
    min_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5


class DinoConfig(BaseModel):
    model_id: str = "IDEA-Research/grounding-dino-tiny"
    box_threshold: float = 0.3
    text_threshold: float = 0.25
    use_hand_crops: bool = True
    rank_seeds_near_hand: bool = True
    detect_interval_sec: float | None = Field(default=None, gt=0)
    redetect_on_mask_loss: bool = False
    lost_mask_patience: int = Field(default=3, ge=1)
    seed_candidate_limit: int = Field(default=1, ge=1, le=5)
    preferred_seed_coverage: float = Field(default=0.50, gt=0, le=1)
    hand_crop_margin: float = Field(default=0.75, ge=0, le=3)
    hand_crop_min_size: int = Field(default=320, ge=64)
    min_box_area_ratio: float = Field(default=0.00005, gt=0, le=1)
    max_box_area_ratio: float = Field(default=0.35, gt=0, le=1)
    max_detections: int = Field(default=5, ge=1)
    nms_iou_threshold: float = Field(default=0.90, gt=0, le=1)


class SAM2Config(BaseModel):
    checkpoint: Path
    config: str = "configs/sam2.1/sam2.1_hiera_t.yaml"
    min_mask_coverage: float = Field(default=0.0, ge=0, le=1)
    max_duplicate_mask_ratio: float = Field(default=0.25, gt=0, le=1)
    mask_close_kernel: int = Field(default=5, ge=1, le=31)
    min_component_ratio: float = Field(default=0.03, ge=0, le=1)


class TargetConfig(BaseModel):
    label: str
    prompt: str

    @field_validator("label", "prompt")
    @classmethod
    def _non_empty(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("target label and prompt must not be empty")
        return value


class ExportConfig(BaseModel):
    model_config = {"populate_by_name": True}

    json_export: bool = Field(default=True, alias="json")
    coco: bool = True
    overlay: bool = True
    overlay_fps: float | None = None


class PipelineConfig(BaseModel):
    name: str = "egotrack_v1"
    device: str = "cuda"
    output_dir: Path = Path("outputs/egotrack_v1")
    io: IOConfig = Field(default_factory=IOConfig)
    qwen: QwenConfig
    manual_targets: list[TargetConfig] = Field(default_factory=list)
    mediapipe: MediaPipeConfig
    dino: DinoConfig = Field(default_factory=DinoConfig)
    sam2: SAM2Config
    export: ExportConfig = Field(default_factory=ExportConfig)

    @field_validator("device")
    @classmethod
    def _cuda_only(cls, value: str) -> str:
        if not value.startswith("cuda"):
            raise ValueError(
                "EgoTrack is a strict real-model pipeline and requires device='cuda'. "
                "CPU/synthetic fallback is not supported."
            )
        return value

    @model_validator(mode="after")
    def _paths(self) -> PipelineConfig:
        if not self.mediapipe.model_path.is_file():
            raise ValueError(f"MediaPipe model does not exist: {self.mediapipe.model_path}")
        if not self.sam2.checkpoint.is_file():
            raise ValueError(f"SAM2 checkpoint does not exist: {self.sam2.checkpoint}")
        if len(self.manual_targets) > 5:
            raise ValueError("manual_targets supports at most 5 objects")
        return self


def load_config(path: str | Path) -> PipelineConfig:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Config not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Pipeline config must be a YAML mapping")

    def expand(value: Any) -> Any:
        if isinstance(value, str):
            return str(Path(os.path.expandvars(value)).expanduser())
        if isinstance(value, list):
            return [expand(item) for item in value]
        if isinstance(value, dict):
            return {key: expand(item) for key, item in value.items()}
        return value

    data = expand(data)
    return PipelineConfig.model_validate(data)
