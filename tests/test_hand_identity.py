import numpy as np

from egotrack.schema import ClipAnnotation, FrameAnnotation, HandPose, VideoMeta
from egotrack.stages.hand_identity import HandIdentityStage


def _hand(x: float, side: str) -> HandPose:
    points = np.zeros((21, 3), dtype=np.float64)
    points[:, 0] = x
    points[:, 1] = 50
    points[:, 2] = 1
    return HandPose(side=side, keypoints_2d=points)


def test_hand_identity_keeps_position_tracks_stable():
    clip = ClipAnnotation(
        video_meta=VideoMeta(path="x", fps=30, width=100, height=100, num_frames=2),
        frames=[
            FrameAnnotation(frame_id=0, timestamp=0, hands=[_hand(20, "left"), _hand(80, "right")]),
            FrameAnnotation(
                frame_id=1, timestamp=0.1, hands=[_hand(21, "right"), _hand(79, "left")]
            ),
        ],
    )
    context = type(
        "Context", (), {"frames": None, "output_dir": None, "extras": {}, "device": "cuda"}
    )()
    result = HandIdentityStage().process(clip, context)
    tracks = {
        tuple(round(value, 0) for value in hand.keypoints_2d[0][:2]): hand.track_id
        for frame in result.frames
        for hand in frame.hands
    }
    assert tracks[(20.0, 50.0)] == tracks[(21.0, 50.0)]
    assert tracks[(80.0, 50.0)] == tracks[(79.0, 50.0)]
    assert tracks[(20.0, 50.0)] != tracks[(80.0, 50.0)]
