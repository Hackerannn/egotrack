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


class SAM2Config(BaseModel):
    checkpoint: Path
    config: str = "configs/sam2.1/sam2.1_hiera_t.yaml"


class FusionConfig(BaseModel):
    contact_threshold: float = 0.35
    fingertip_weight: float = 0.7
    proximity_weight: float = 0.3
    contact_on_frames: int = 2
    contact_off_frames: int = 3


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
    mediapipe: MediaPipeConfig
    dino: DinoConfig = Field(default_factory=DinoConfig)
    sam2: SAM2Config
    fusion: FusionConfig = Field(default_factory=FusionConfig)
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
