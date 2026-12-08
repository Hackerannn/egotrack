import json

import numpy as np

from egotrack.benchmark import summarize_run
from egotrack.io.frames import FrameStore
from egotrack.schema import Track, to_coco
from egotrack.schema.rle import decode_mask
from egotrack.viz import render_overlay


def test_mask_roundtrip(cup_mask):
    restored = decode_mask(cup_mask.rle())
    assert restored.sum() == 35 * 30


def test_coco_contains_hand_mask_and_bbox(clip):
    coco = to_coco(clip)
    categories = {item["name"] for item in coco["categories"]}
    assert {"hand", "cup"} <= categories
    annotations = coco["annotations"]
    assert any("keypoints" in item for item in annotations)
    mask_ann = next(item for item in annotations if "segmentation" in item)
    assert mask_ann["bbox"] == [45.0, 35.0, 30.0, 35.0]
    assert mask_ann["area"] > 0
    json.dumps(coco)


def test_benchmark_summary(clip, tmp_path):
    clip.tracks.append(Track(instance_id=1, label="cup", first_frame=0, last_frame=0))
    clip.save(tmp_path / "clip_full.json")
    summary = summarize_run(tmp_path)
    assert summary["frames"] == 1
    assert summary["tracks"][0]["label"] == "cup"


def test_overlay_video_is_written(clip, tmp_path):
    store = FrameStore(meta=clip.video_meta)
    store.add(0, np.zeros((100, 100, 3), dtype=np.uint8), 0.0)
    path = render_overlay(clip, store, tmp_path)
    assert path.is_file() and path.stat().st_size > 0
