from egotrack.config import FusionConfig
from egotrack.io.frames import FrameStore
from egotrack.stages.hand_object import HandObjectMergeStage


def test_hand_contact_is_annotated(clip):
    store = FrameStore(meta=clip.video_meta)
    context = type(
        "Context",
        (),
        {"output_dir": None, "device": "cuda", "frames": store, "extras": {}},
    )()
    stage = HandObjectMergeStage(
        FusionConfig(contact_on_frames=1, contact_off_frames=1, contact_threshold=0.3)
    )
    result = stage.process(clip, context)
    assert result.frames[0].interactions
    assert result.frames[0].interactions[0].object_instance_id == 1
    assert result.frames[0].active_objects[0].label == "cup"
    assert result.action_segments[0].verb == "contact"
