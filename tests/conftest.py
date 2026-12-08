from __future__ import annotations

import numpy as np
import pytest

from egotrack.schema import (
    ClipAnnotation,
    FrameAnnotation,
    HandPose,
    Mask,
    ObjectPrompt,
    SemanticContext,
    VideoMeta,
)


@pytest.fixture
def semantic() -> SemanticContext:
    return SemanticContext(
        task="pick up the cup",
        scene="a workbench",
        objects=[ObjectPrompt(label="cup", prompt="a cup")],
        qwen_model="test-qwen",
    )


@pytest.fixture
def hand() -> HandPose:
    points = np.zeros((21, 3), dtype=np.float64)
    points[:, 0] = np.linspace(40, 60, 21)
    points[:, 1] = np.linspace(40, 60, 21)
    points[:, 2] = 1.0
    return HandPose(side="right", track_id="hand_right_01", keypoints_2d=points)


@pytest.fixture
def cup_mask() -> Mask:
    binary = np.zeros((100, 100), dtype=np.uint8)
    binary[35:70, 45:75] = 1
    return Mask.from_binary(binary, instance_id=1, label="cup", score=0.9)


@pytest.fixture
def clip(semantic, hand, cup_mask) -> ClipAnnotation:
    frame = FrameAnnotation(
        frame_id=0,
        timestamp=0.0,
        hands=[hand],
        masks=[cup_mask],
    )
    return ClipAnnotation(
        video_meta=VideoMeta(
            path="clip.mp4", fps=30, width=100, height=100, num_frames=1, sampled_fps=30
        ),
        semantic=semantic,
        frames=[frame],
    )
