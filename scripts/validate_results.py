#!/usr/bin/env python
"""Validate the checked-in benchmark description against final run artifacts."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

EXPERIMENTS = ("d1", "d2", "q1")
EXPECTED_RUNS = 30
EXPECTED_PER_EXPERIMENT = 10
STRICT_METRICS = {
    "d1": {"mean_iou": 0.6411, "exact_match_rate": 1.0},
    "d2": {"mean_iou": 0.4925, "exact_match_rate": 1.0},
    "q1": {"mean_iou": 0.4430, "exact_match_rate": 0.6},
}


def _read_json(path: Path) -> Any:
    if not path.is_file():
        raise ValueError(f"Missing file: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path}: {exc}") from exc


def validate_results(root: Path, *, strict: bool = False) -> dict[str, Any]:
    errors: list[str] = []
    records = _read_json(root / "experiment_summary.json")
    if not isinstance(records, list):
        raise ValueError("experiment_summary.json must contain a list")
    if len(records) != EXPECTED_RUNS:
        errors.append(f"expected {EXPECTED_RUNS} runs, found {len(records)}")

    seen: set[tuple[str, str]] = set()
    passed_by_experiment: dict[str, list[dict[str, Any]]] = {
        experiment: [] for experiment in EXPERIMENTS
    }
    for record in records:
        clip_id = str(record.get("clip_id", ""))
        experiment = str(record.get("experiment", ""))
        key = (clip_id, experiment)
        if not clip_id or experiment not in EXPERIMENTS:
            errors.append(f"invalid run identity: {key}")
            continue
        if key in seen:
            errors.append(f"duplicate run: {key}")
            continue
        seen.add(key)
        if record.get("status") != "passed":
            errors.append(f"{key} did not pass")
            continue
        run_dir = root / clip_id / experiment
        required = ("mask_metrics.json", "clip_full.json", "run_manifest.json", "overlay.mp4")
        missing = [name for name in required if not (run_dir / name).is_file()]
        if missing:
            errors.append(f"{key} missing artifacts: {', '.join(missing)}")
        elif (run_dir / "overlay.mp4").stat().st_size == 0:
            errors.append(f"{key} has an empty overlay.mp4")
        metrics = record.get("metrics")
        if not isinstance(metrics, dict):
            errors.append(f"{key} has no metrics")
            continue
        passed_by_experiment[experiment].append(metrics)

    aggregates: dict[str, dict[str, float | int]] = {}
    for experiment, metrics in passed_by_experiment.items():
        expected_count = EXPECTED_PER_EXPERIMENT
        if len(metrics) != expected_count:
            errors.append(
                f"{experiment} expected {expected_count} passed runs, found {len(metrics)}"
            )
        if not metrics:
            aggregates[experiment] = {
                "runs": 0,
                "mean_iou": 0.0,
                "median_iou": 0.0,
                "exact_match_rate": 0.0,
                "relaxed_match_rate": 0.0,
            }
            continue
        aggregate = {
            "runs": len(metrics),
            "mean_iou": round(statistics.mean(float(item["mean_iou"]) for item in metrics), 4),
            "median_iou": round(statistics.median(float(item["mean_iou"]) for item in metrics), 4),
            "exact_match_rate": round(
                sum(bool(item.get("target_match")) for item in metrics) / len(metrics),
                4,
            ),
            "relaxed_match_rate": round(
                sum(bool(item.get("target_match_relaxed")) for item in metrics) / len(metrics),
                4,
            ),
        }
        aggregates[experiment] = aggregate
        if strict:
            expected = STRICT_METRICS[experiment]
            if abs(float(aggregate["mean_iou"]) - float(expected["mean_iou"])) > 0.00005:
                errors.append(
                    f"{experiment} mean IoU changed: "
                    f"{aggregate['mean_iou']} != {expected['mean_iou']}"
                )
            if (
                abs(float(aggregate["exact_match_rate"]) - float(expected["exact_match_rate"]))
                > 0.00005
            ):
                errors.append(
                    f"{experiment} exact match rate changed: "
                    f"{aggregate['exact_match_rate']} != {expected['exact_match_rate']}"
                )

    if not (root / "summary_report.md").is_file():
        errors.append("summary_report.md is missing")
    if errors:
        raise ValueError("\n".join(f"- {error}" for error in errors))
    return {"runs": len(records), "aggregates": aggregates}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("outputs/experiments_v3"))
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Also require the final v3 aggregate values.",
    )
    args = parser.parse_args()
    try:
        result = validate_results(args.root, strict=args.strict)
    except ValueError as exc:
        raise SystemExit(f"Result validation failed:\n{exc}") from exc
    print(json.dumps(result, indent=2))
    print("Final experiment artifacts are complete and consistent.")


if __name__ == "__main__":
    main()
