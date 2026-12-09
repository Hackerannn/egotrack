import numpy as np

from egotrack.config import DinoConfig, SAM2Config
from egotrack.schema import Detection
from egotrack.stages.grounded_sam2_video import (
    GroundedSAM2VideoStage,
    _filter_detections,
    _mask_quality_errors,
    _match_prompt,
)


def test_dino_prompt_matching_rejects_unrelated_generic_label():
    assert _match_prompt("soy milk carton", [("soy milk", "soy milk")]) == (
        "soy milk",
        "soy milk",
    )
    assert _match_prompt("hand", [("soy milk", "soy milk")]) is None


def test_dino_filter_rejects_near_full_frame_box():
    detections = [
        Detection(label="tape", score=0.8, bbox=[10, 10, 20, 20]),
        Detection(label="workbench", score=0.9, bbox=[0, 0, 100, 100]),
    ]
    kept, rejected = _filter_detections(
        detections,
        image_width=100,
        image_height=100,
        config=DinoConfig(max_box_area_ratio=0.70),
    )
    assert [item.label for item in kept] == ["tape"]
    assert rejected[0]["label"] == "workbench"
    assert rejected[0]["reason"] == "area_ratio"


def test_dino_filter_removes_duplicate_boxes():
    detections = [
        Detection(label="cup", score=0.9, bbox=[10, 10, 30, 30]),
        Detection(label="cup", score=0.8, bbox=[10, 10, 30, 30]),
    ]
    kept, rejected = _filter_detections(
        detections,
        image_width=100,
        image_height=100,
        config=DinoConfig(),
    )
    assert len(kept) == 1
    assert rejected[0]["reason"] == "duplicate_box"


def test_sam2_quality_rejects_duplicate_masks_and_low_coverage(tmp_path):
    config = SAM2Config(
        checkpoint=tmp_path / "sam2.pt",
        min_mask_coverage=0.8,
        max_duplicate_mask_ratio=0.1,
    )
    errors, duplicate_ratio = _mask_quality_errors(
        coverage_by_object={1: 0.4, 2: 0.4},
        duplicate_mask_frames=3,
        multi_object_frames=4,
        config=config,
    )
    assert duplicate_ratio == 0.75
    assert any("coverage" in error for error in errors)
    assert any("duplicate" in error for error in errors)


def test_mask_cleanup_removes_tiny_disconnected_component(tmp_path):
    stage = GroundedSAM2VideoStage(
        DinoConfig(),
        SAM2Config(checkpoint=tmp_path / "sam2.pt", mask_close_kernel=1),
        "cuda",
    )
    mask = np.zeros((100, 100), dtype=bool)
    mask[20:60, 20:60] = True
    mask[90, 95] = True

    cleaned = stage._clean_mask(mask)

    assert cleaned[30, 30]
    assert not cleaned[90, 95]


def test_sam2_box_is_normalized_for_non_square_frames(tmp_path):
    stage = GroundedSAM2VideoStage(
        DinoConfig(),
        SAM2Config(checkpoint=tmp_path / "sam2.pt"),
        "cuda",
    )
    detection = Detection(
        label="soy milk",
        score=0.9,
        bbox=[640, 360, 320, 180],
    )

    box = stage._normalize_box(
        detection,
        image_width=1280,
        image_height=720,
    )

    np.testing.assert_allclose(box, [0.5, 0.5, 0.75, 0.75])
