from egotrack.schema import ObjectPrompt
from egotrack.stages.qwen import filter_background_objects, parse_qwen_json


def test_parse_plain_json():
    data = parse_qwen_json('{"objects":[{"label":"cup","prompt":"a cup","confidence":0.9}]}')
    assert data["objects"][0]["label"] == "cup"


def test_parse_fenced_json():
    data = parse_qwen_json('```json\n{"objects":[{"label":"cup","prompt":"a cup"}]}\n```')
    assert data["objects"][0]["prompt"] == "a cup"


def test_background_objects_are_removed():
    kept, rejected = filter_background_objects(
        [
            ObjectPrompt(label="workbench", prompt="metal workbench with tools"),
            ObjectPrompt(label="tape roll", prompt="white tape roll"),
            ObjectPrompt(label="tape roll", prompt="duplicate"),
        ]
    )
    assert [item.label for item in kept] == ["tape roll"]
    assert rejected == ["workbench"]
