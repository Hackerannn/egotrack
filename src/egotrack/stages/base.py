"""Strict stage contract. Stages never produce synthetic fallback outputs."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..io.frames import FrameStore
from ..schema import ClipAnnotation


class StageError(RuntimeError):
    """Raised when a required model or stage operation fails."""


@dataclass
class RunContext:
    output_dir: Path
    device: str
    frames: FrameStore
    extras: dict[str, Any] = field(default_factory=dict)


class Stage(ABC):
    name = "stage"

    @abstractmethod
    def process(self, clip: ClipAnnotation, context: RunContext) -> ClipAnnotation:
        """Process annotations or raise StageError."""

    @abstractmethod
    def close(self) -> None:
        """Release model resources."""
