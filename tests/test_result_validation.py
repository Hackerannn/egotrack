import importlib.util
import json
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts/validate_results.py"
_SPEC = importlib.util.spec_from_file_location("validate_results", _SCRIPT)
assert _SPEC and _SPEC.loader
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)
validate_results = _MODULE.validate_results


def _write_summary(root: Path) -> list[dict]:
    expected = {
        "d1": (0.6411, 10),
        "d2": (0.4925, 10),
        "q1": (0.4430, 6),
    }
    records = []
    for experiment, (mean_iou, matching_runs) in expected.items():
        for index in range(10):
            clip_id = f"clip_{index:02d}"
            run_dir = root / clip_id / experiment
            run_dir.mkdir(parents=True)
            for name in ("mask_metrics.json", "clip_full.json", "run_manifest.json"):
                (run_dir / name).write_text("{}", encoding="utf-8")
            (run_dir / "overlay.mp4").write_bytes(b"video")
            records.append(
                {
                    "clip_id": clip_id,
                    "experiment": experiment,
                    "status": "passed",
                    "metrics": {
                        "mean_iou": mean_iou,
                        "target_match": index < matching_runs,
                        "target_match_relaxed": index < matching_runs,
                    },
                }
            )
    (root / "experiment_summary.json").write_text(json.dumps(records), encoding="utf-8")
    (root / "summary_report.md").write_text("# Results\n", encoding="utf-8")
    return records


def test_result_validation_accepts_complete_final_set(tmp_path):
    _write_summary(tmp_path)

    result = validate_results(tmp_path, strict=True)

    assert result["runs"] == 30
    assert result["aggregates"]["d1"]["mean_iou"] == 0.6411


def test_result_validation_rejects_changed_metrics(tmp_path):
    records = _write_summary(tmp_path)
    records[0]["metrics"]["mean_iou"] = 0.0
    (tmp_path / "experiment_summary.json").write_text(json.dumps(records), encoding="utf-8")

    with pytest.raises(ValueError, match="mean IoU changed"):
        validate_results(tmp_path, strict=True)
