from __future__ import annotations

import cv2
import numpy as np

from egotrack.evaluation import evaluate_run
from egotrack.schema import Track


def test_ground_truth_mask_evaluation(clip, tmp_path):
    run_dir = tmp_path / "run"
    gt_dir = tmp_path / "gt"
    run_dir.mkdir()
    gt_dir.mkdir()
    clip.tracks.append(Track(instance_id=1, label="cup", first_frame=0, last_frame=0))
    clip.save(run_dir / "clip_full.json")
    gt = np.zeros((100, 100), dtype=np.uint8)
    gt[35:70, 45:75] = 255
    assert cv2.imwrite(str(gt_dir / "000000.png"), gt)

    metrics = evaluate_run(run_dir, gt_dir, "cup")

    assert metrics["target_match"] is True
    assert metrics["mean_iou"] == 1.0
    assert metrics["mask_coverage"] == 1.0
