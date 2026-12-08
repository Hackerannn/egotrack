from egotrack.stages.qwen import parse_qwen_json


def test_parse_plain_json():
    data = parse_qwen_json(
        '{"task":"move cup","scene":"table","objects":[{"label":"cup","prompt":"a cup"}]}'
    )
    assert data["task"] == "move cup"


def test_parse_fenced_json():
    data = parse_qwen_json(
        '```json\n{"task":"move cup","scene":"table",'
        '"objects":[{"label":"cup","prompt":"a cup"}]}\n```'
    )
    assert data["objects"][0]["prompt"] == "a cup"
