import numpy as np

from egotrack.io.roi import CropROI, hand_rois


def test_hand_roi_contains_hand_and_maps_local_box(hand):
    rois = hand_rois(
        [hand],
        image_width=100,
        image_height=100,
        margin=0.5,
        min_size=40,
    )
    assert len(rois) == 1
    roi = rois[0]
    assert roi.x <= 40 and roi.y <= 40
    assert roi.x + roi.width >= 60
    assert roi.y + roi.height >= 60
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    assert roi.crop(image).shape[:2] == (roi.height, roi.width)


def test_local_bbox_maps_to_global_coordinates():
    roi = CropROI(x=120, y=80, width=320, height=320)
    assert roi.to_global_bbox([10.0, 20.0, 30.0, 40.0]) == [
        130.0,
        100.0,
        30.0,
        40.0,
    ]
