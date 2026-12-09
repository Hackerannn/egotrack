#!/usr/bin/env python
"""Run the D1, D2, and Q1 EgoTrack experiments from one manifest."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

from egotrack.evaluation import evaluate_run, evaluate_target_labels, write_evaluation

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = {
    "d1": (ROOT / "configs/experiments/d1_manual_periodic.yaml", True),
    "d2": (ROOT / "configs/experiments/d2_manual_periodic_redetect.yaml", True),
    "q1": (ROOT / "configs/experiments/q1_qwen_full.yaml", False),
}


def _load_manifest(path: Path) -> list[dict[str, Any]]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("clips"), list):
        raise ValueError("manifest must contain a clips list")
    clips: list[dict[str, Any]] = []
    for raw in data["clips"]:
        if not isinstance(raw, dict):
            raise ValueError("each clip entry must be a mapping")
        clip = dict(raw)
        for field in ("id", "input", "target_label", "target_prompt", "gt_mask_dir"):
            if not str(clip.get(field, "")).strip():
                raise ValueError(f"clip is missing {field}: {raw}")
        input_path = Path(str(clip["input"])).expanduser()
        if not input_path.is_absolute():
            input_path = (path.parent / input_path).resolve()
        clip["input"] = str(input_path)
        mask_path = Path(str(clip["gt_mask_dir"])).expanduser()
        if not mask_path.is_absolute():
            mask_path = (path.parent / mask_path).resolve()
        clip["gt_mask_dir"] = str(mask_path)
        clip["candidate_labels"] = [
            str(label).strip() for label in clip.get("candidate_labels", []) if str(label).strip()
        ]
        clips.append(clip)
    return clips


def _model_environment() -> dict[str, str]:
    env = dict(os.environ)
    defaults = {
        "EGOTRACK_QWEN_MODEL": ROOT / "models/Qwen2.5-VL-3B-Instruct",
        "EGOTRACK_DINO_MODEL": ROOT / "models/grounding-dino-tiny",
        "EGOTRACK_MEDIAPIPE_TASK": ROOT / "models/hand_landmarker.task",
        "EGOTRACK_SAM2_CHECKPOINT": ROOT / "models/sam2.1_hiera_tiny.pt",
    }
    for key, value in defaults.items():
        env.setdefault(key, str(value))
    return env


def _run_one(
    *,
    clip: dict[str, Any],
    experiment: str,
    output_root: Path,
    overwrite: bool,
    dry_run: bool,
) -> dict[str, Any]:
    config_path, use_manual_target = EXPERIMENTS[experiment]
    output_dir = output_root / str(clip["id"]) / experiment
    command = (
        [
            sys.executable,
            "-m",
            "egotrack.cli",
            "run",
            "-c",
            str(config_path),
            "-i",
            str(clip["input"]),
            "-o",
            str(output_dir),
            "--gt-mask-dir",
            str(clip["gt_mask_dir"]),
            "--target-label",
            str(clip["target_label"]),
            "--target-prompt",
            str(clip["target_prompt"]),
        ]
        if use_manual_target
        else [
            sys.executable,
            "-m",
            "egotrack.cli",
            "run",
            "-c",
            str(config_path),
            "-i",
            str(clip["input"]),
            "-o",
            str(output_dir),
            "--gt-mask-dir",
            str(clip["gt_mask_dir"]),
        ]
    )
    if not use_manual_target:
        for label in clip.get("candidate_labels", []):
            command.extend(["--candidate-label", str(label)])
    if overwrite:
        command.append("--overwrite")
    record: dict[str, Any] = {
        "clip_id": clip["id"],
        "experiment": experiment,
        "command": command,
        "status": "dry_run" if dry_run else "pending",
    }
    if dry_run:
        return record

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    process = subprocess.run(command, cwd=ROOT, env=_model_environment(), check=False)
    record["returncode"] = process.returncode
    manifest_path = output_dir / "run_manifest.json"
    failed_path = output_dir / "run_failed.json"
    if process.returncode == 0 and manifest_path.is_file():
        record["manifest"] = json.loads(manifest_path.read_text(encoding="utf-8"))
        try:
            metrics = evaluate_run(
                output_dir,
                str(clip["gt_mask_dir"]),
                str(clip["target_label"]),
            )
            write_evaluation(metrics, output_dir / "mask_metrics.json")
            record["metrics"] = metrics
            record["status"] = "passed"
        except Exception as exc:
            record["status"] = "failed"
            record["failure"] = {
                "status": "failed",
                "stage": "mask_evaluation",
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
    else:
        record["status"] = "failed"
        if failed_path.is_file():
            record["failure"] = json.loads(failed_path.read_text(encoding="utf-8"))
        qwen_path = output_dir / "qwen_annotation.json"
        if qwen_path.is_file():
            semantic = json.loads(qwen_path.read_text(encoding="utf-8"))
            predicted = [str(item["label"]) for item in semantic.get("objects", [])]
            record["target_metrics"] = evaluate_target_labels(
                str(clip["target_label"]),
                predicted,
            )
    return record


def _load_existing_record(
    *,
    clip: dict[str, Any],
    experiment: str,
    output_root: Path,
) -> dict[str, Any]:
    output_dir = output_root / str(clip["id"]) / experiment
    record: dict[str, Any] = {
        "clip_id": clip["id"],
        "experiment": experiment,
        "target_label": clip["target_label"],
    }
    metrics_path = output_dir / "mask_metrics.json"
    failed_path = output_dir / "run_failed.json"
    manifest_path = output_dir / "run_manifest.json"
    if metrics_path.is_file():
        record.update(status="passed", metrics=json.loads(metrics_path.read_text()))
    elif failed_path.is_file():
        record.update(status="failed", failure=json.loads(failed_path.read_text()))
    elif manifest_path.is_file():
        metrics = evaluate_run(
            output_dir,
            str(clip["gt_mask_dir"]),
            str(clip["target_label"]),
        )
        write_evaluation(metrics, metrics_path)
        record.update(status="passed", metrics=metrics)
    else:
        record.update(
            status="missing",
            failure={"status": "failed", "error": "run artifacts are missing"},
        )
    qwen_path = output_dir / "qwen_annotation.json"
    if qwen_path.is_file():
        semantic = json.loads(qwen_path.read_text())
        record["target_metrics"] = evaluate_target_labels(
            str(clip["target_label"]),
            [str(item["label"]) for item in semantic.get("objects", [])],
        )
    return record


def _write_markdown(records: list[dict[str, Any]], output_root: Path) -> Path:
    path = output_root / "experiment_summary.md"
    lines = [
        "# EgoTrack Experiments",
        "",
        "| Clip | Experiment | Status | Target | Predicted | Match | IoU | Dice | "
        "Coverage | Temporal IoU | Error |",
        "|---|---|---|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for record in records:
        metrics = record.get("metrics") or {}
        target_metrics = record.get("target_metrics") or {}
        target = metrics.get(
            "expected_target",
            target_metrics.get("expected_target", record.get("target_label", "")),
        )
        predicted = ", ".join(
            metrics.get("predicted_targets", target_metrics.get("predicted_targets", []))
        )
        match = (
            str(metrics.get("target_match"))
            if metrics.get("target_match") is not None
            else str(target_metrics.get("target_match", ""))
        )
        error = (record.get("failure") or {}).get("error", "")
        if len(error) > 100:
            error = error[:97] + "..."
        lines.append(
            f"| {record['clip_id']} | {record['experiment']} | {record['status']} | "
            f"{target} | {predicted} | {match} | {metrics.get('mean_iou', '')} | "
            f"{metrics.get('mean_dice', '')} | {metrics.get('mask_coverage', '')} | "
            f"{metrics.get('temporal_iou', '')} | {error} |"
        )
    failures = [record for record in records if record["status"] == "failed"]
    lines.extend(["", "## Error Summary", ""])
    if failures:
        for record in failures:
            print_error = (record.get("failure") or {}).get("error", "unknown failure")
            lines.append(f"- `{record['clip_id']}/{record['experiment']}`: {print_error}")
    else:
        lines.append("No failed runs.")
    lines.extend(["", "## Aggregate", ""])
    for experiment in EXPERIMENTS:
        selected = [record for record in records if record["experiment"] == experiment]
        passed = [record for record in selected if record["status"] == "passed"]
        metrics = [record["metrics"] for record in passed]
        mean_iou = sum(item["mean_iou"] for item in metrics) / len(metrics) if metrics else 0.0
        target_metrics = [
            record.get("metrics") or record.get("target_metrics") or {} for record in selected
        ]
        target_metrics = [item for item in target_metrics if "target_match" in item]
        mean_match = (
            sum(bool(item["target_match"]) for item in target_metrics) / len(target_metrics)
            if target_metrics
            else 0.0
        )
        lines.append(
            f"- **{experiment}**: {len(passed)}/{len(selected)} mask runs passed, "
            f"target evaluated={len(target_metrics)}, exact target-match rate={mean_match:.3f}, "
            f"mean IoU on completed runs={mean_iou:.4f}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=ROOT / "outputs/experiments_v3")
    parser.add_argument(
        "--only",
        nargs="+",
        choices=sorted(EXPERIMENTS),
        default=sorted(EXPERIMENTS),
    )
    parser.add_argument("--clip", dest="clip_ids", nargs="+")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()

    clips = _load_manifest(args.manifest)
    if args.clip_ids:
        wanted = set(args.clip_ids)
        clips = [clip for clip in clips if clip["id"] in wanted]
    records = []
    for clip in clips:
        for experiment in args.only:
            record = (
                _load_existing_record(
                    clip=clip,
                    experiment=experiment,
                    output_root=args.output_root,
                )
                if args.summarize_only
                else _run_one(
                    clip=clip,
                    experiment=experiment,
                    output_root=args.output_root,
                    overwrite=args.overwrite,
                    dry_run=args.dry_run,
                )
            )
            record["target_label"] = clip["target_label"]
            records.append(record)
            print(json.dumps(record, ensure_ascii=False))

    summary = args.output_root / "experiment_summary.json"
    summary.parent.mkdir(parents=True, exist_ok=True)
    summary.write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"summary={summary}")
    if not args.dry_run:
        print(f"report={_write_markdown(records, args.output_root)}")


if __name__ == "__main__":
    main()
