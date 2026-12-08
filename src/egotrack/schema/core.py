"""Validated data contract shared by every EgoTrack stage."""

from __future__ import annotations

import json
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ..topology import NUM_HAND_KEYPOINTS, HandConvention

SCHEMA_VERSION = "egotrack_v1"


class HandSide(str, Enum):
    LEFT = "left"
    RIGHT = "right"
    UNKNOWN = "unknown"


class ContactState(str, Enum):
    NO_CONTACT = "no_contact"
    CONTACT = "contact"


def _to_builtin(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _to_builtin(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_builtin(v) for v in value]
    return value


class EgoTrackModel(BaseModel):
    model_config = ConfigDict(extra="forbid", use_enum_values=True)

    @model_validator(mode="before")
    @classmethod
    def _coerce_numpy(cls, data: Any) -> Any:
        return _to_builtin(data)


class ObjectPrompt(EgoTrackModel):
    label: str
    prompt: str

    @field_validator("label", "prompt")
    @classmethod
    def _non_empty(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Qwen object label and prompt must not be empty")
        return value


class SemanticContext(EgoTrackModel):
    task: str
    scene: str
    objects: list[ObjectPrompt]
    action_hints: list[str] = Field(default_factory=list)
    qwen_model: str
    raw_response_path: str | None = None

    @field_validator("task", "scene", "qwen_model")
    @classmethod
    def _non_empty_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("semantic text fields must not be empty")
        return value

    @field_validator("objects")
    @classmethod
    def _objects(cls, value: list[ObjectPrompt]) -> list[ObjectPrompt]:
        if not 1 <= len(value) <= 5:
            raise ValueError("Qwen must produce between 1 and 5 objects")
        labels = [item.label.casefold() for item in value]
        prompts = [item.prompt.casefold() for item in value]
        if len(labels) != len(set(labels)) or len(prompts) != len(set(prompts)):
            raise ValueError("Qwen object labels and prompts must be unique")
        return value


class HandPose(EgoTrackModel):
    side: HandSide = HandSide.UNKNOWN
    track_id: str | None = None
    keypoints_2d: list[list[float]]
    score: float = 1.0
    keypoint_convention: HandConvention = HandConvention.MEDIAPIPE

    @field_validator("keypoints_2d")
    @classmethod
    def _kp2d(cls, value: list[list[float]]) -> list[list[float]]:
        if len(value) != NUM_HAND_KEYPOINTS:
            raise ValueError(f"expected {NUM_HAND_KEYPOINTS} hand keypoints")
        if any(len(point) != 3 for point in value):
            raise ValueError("each hand keypoint must be [x, y, confidence]")
        return value

    def kp2d_array(self) -> np.ndarray:
        return np.asarray(self.keypoints_2d, dtype=np.float64)


class Detection(EgoTrackModel):
    label: str
    score: float = 1.0
    bbox: list[float]

    @field_validator("bbox")
    @classmethod
    def _bbox(cls, value: list[float]) -> list[float]:
        if len(value) != 4:
            raise ValueError("bbox must be [x, y, w, h]")
        return value


class Mask(EgoTrackModel):
    size: list[int]
    counts: str | list[int]
    instance_id: int
    label: str
    score: float = 1.0

    @field_validator("size")
    @classmethod
    def _size(cls, value: list[int]) -> list[int]:
        if len(value) != 2 or value[0] <= 0 or value[1] <= 0:
            raise ValueError("mask size must be [height, width]")
        return value

    def rle(self) -> dict[str, Any]:
        return {"size": list(self.size), "counts": self.counts}

    def decode(self) -> np.ndarray:
        from .rle import decode_mask

        return decode_mask(self.rle())

    @classmethod
    def from_binary(
        cls,
        binary: np.ndarray,
        *,
        instance_id: int,
        label: str,
        score: float = 1.0,
    ) -> Mask:
        from .rle import encode_mask

        rle = encode_mask(binary)
        return cls(
            size=rle["size"],
            counts=rle["counts"],
            instance_id=instance_id,
            label=label,
            score=score,
        )


class HandObjectInteraction(EgoTrackModel):
    hand_side: HandSide
    hand_track_id: str
    object_instance_id: int
    object_label: str
    contact_state: ContactState
    contact_score: float
    hand_bbox: list[float] | None = None
    object_bbox: list[float] | None = None


class ActiveObject(EgoTrackModel):
    object_id: int
    label: str
    bbox: list[float]
    hand_track_id: str
    contact_score: float


class ActionSegment(EgoTrackModel):
    start_sec: float
    end_sec: float
    start_frame: int
    end_frame: int
    fps: float
    verb: str
    noun: str
    text: str


class FrameAnnotation(EgoTrackModel):
    frame_id: int
    timestamp: float
    hands: list[HandPose] = Field(default_factory=list)
    detections: list[Detection] = Field(default_factory=list)
    masks: list[Mask] = Field(default_factory=list)
    interactions: list[HandObjectInteraction] = Field(default_factory=list)
    active_objects: list[ActiveObject] = Field(default_factory=list)


class VideoMeta(EgoTrackModel):
    path: str
    fps: float
    width: int
    height: int
    num_frames: int
    codec: str | None = None
    duration_sec: float | None = None
    sampled_fps: float | None = None

    @field_validator("fps", "width", "height", "num_frames")
    @classmethod
    def _positive(cls, value: float) -> float:
        if value <= 0:
            raise ValueError("video metadata values must be positive")
        return value


class Track(EgoTrackModel):
    instance_id: int
    label: str
    score: float = 1.0
    first_frame: int
    last_frame: int


class ClipAnnotation(EgoTrackModel):
    schema_version: str = SCHEMA_VERSION
    video_meta: VideoMeta
    semantic: SemanticContext | None = None
    frames: list[FrameAnnotation]
    tracks: list[Track] = Field(default_factory=list)
    action_segments: list[ActionSegment] = Field(default_factory=list)
    provenance: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _frames_unique(self) -> ClipAnnotation:
        if not self.frames:
            raise ValueError("clip must contain at least one frame")
        frame_ids = [frame.frame_id for frame in self.frames]
        if len(frame_ids) != len(set(frame_ids)):
            raise ValueError("frame ids must be unique")
        return self

    def save(self, path: str | Path, indent: int | None = 2) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=indent), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> ClipAnnotation:
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))


def dumps_dict(model: EgoTrackModel) -> dict[str, Any]:
    return json.loads(model.model_dump_json())
