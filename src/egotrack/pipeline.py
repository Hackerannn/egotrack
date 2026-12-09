"""The strict EgoTrack V1 execution pipeline."""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

from .config import PipelineConfig
from .export import write_coco, write_json
from .io.frames import load_frame_store
from .schema import ClipAnnotation, FrameAnnotation, ObjectPrompt, SemanticContext
from .stages import (
    GroundedSAM2VideoStage,
    MediaPipeHandsStage,
    QwenOntologyStage,
)
from .stages.base import RunContext, Stage, StageError
from .utils import get_logger
from .viz import render_overlay

log = get_logger("egotrack.pipeline")


class Pipeline:
    def __init__(self, config: PipelineConfig) -> None:
        self.config = config

    @classmethod
    def from_config(cls, config: PipelineConfig) -> Pipeline:
        return cls(config)

    def _ingest(
        self, input_path: str | Path, output_dir: Path
    ) -> tuple[ClipAnnotation, RunContext]:
        store = load_frame_store(
            input_path,
            sample_fps=self.config.io.sample_fps,
            stride=self.config.io.stride,
            max_frames=self.config.io.max_frames,
        )
        frames = [
            FrameAnnotation(
                frame_id=frame_id,
                timestamp=store.timestamp(frame_id),
            )
            for frame_id in store.frame_ids()
        ]
        clip = ClipAnnotation(video_meta=store.meta, frames=frames)
        context = RunContext(output_dir=output_dir, device=self.config.device, frames=store)
        return clip, context

    @staticmethod
    def _run_stage(
        stage: Stage,
        clip: ClipAnnotation,
        context: RunContext,
        timings: dict[str, float],
    ) -> ClipAnnotation:
        started = time.perf_counter()
        log.info("running %s", stage.name)
        try:
            clip = stage.process(clip, context)
        finally:
            stage.close()
        timings[stage.name] = round(time.perf_counter() - started, 3)
        return clip

    def run(
        self,
        input_path: str | Path,
        output_dir: str | Path | None = None,
        *,
        overwrite: bool = False,
        gt_mask_dir: str | Path | None = None,
    ) -> ClipAnnotation:
        try:
            import torch
        except ImportError as exc:
            raise StageError("PyTorch is required for the real GPU pipeline") from exc

        if not torch.cuda.is_available():
            raise StageError(
                "CUDA is required. EgoTrack does not provide a CPU or synthetic fallback."
            )
        output = Path(output_dir or self.config.output_dir).resolve()
        if output.exists() and any(output.iterdir()) and not overwrite:
            raise FileExistsError(f"Output directory is not empty: {output}; pass --overwrite")
        output.mkdir(parents=True, exist_ok=True)
        if overwrite:
            for child in ("frames", "viz", ".work"):
                shutil.rmtree(output / child, ignore_errors=True)
            for name in (
                "qwen_raw_response.json",
                "qwen_annotation.json",
                "clip.json",
                "clip_full.json",
                "annotations.coco.json",
                "overlay.mp4",
                "egotrack.schema.json",
                "run_manifest.json",
                "run_failed.json",
            ):
                (output / name).unlink(missing_ok=True)

        clip, context = self._ingest(input_path, output)
        timings: dict[str, float] = {}
        started = time.perf_counter()
        peak_gb: float | None = None
        try:
            if self.config.manual_targets:
                clip.semantic = SemanticContext(
                    objects=[
                        ObjectPrompt(label=item.label, prompt=item.prompt)
                        for item in self.config.manual_targets
                    ],
                    qwen_model="manual",
                )
                clip.provenance["targets"] = {
                    "source": "manual",
                    "labels": [item.label for item in self.config.manual_targets],
                }
            else:
                clip = self._run_stage(QwenOntologyStage(self.config.qwen), clip, context, timings)
                if clip.semantic is None:
                    raise StageError("Qwen stage did not produce semantic context")
            if self.config.dino.use_hand_crops or self.config.dino.rank_seeds_near_hand:
                clip = self._run_stage(
                    MediaPipeHandsStage(self.config.mediapipe), clip, context, timings
                )
            clip = self._run_stage(
                GroundedSAM2VideoStage(self.config.dino, self.config.sam2, self.config.device),
                clip,
                context,
                timings,
            )
            overlay_path = None
            if self.config.export.overlay:
                overlay_path = render_overlay(
                    clip,
                    context.frames,
                    output,
                    fps=self.config.export.overlay_fps,
                    gt_mask_dir=gt_mask_dir,
                )
            peak_gb = torch.cuda.max_memory_allocated() / 1024**3
            clip.provenance["runtime"] = {
                "device": self.config.device,
                "gpu": torch.cuda.get_device_name(0),
                "qwen_model": self.config.qwen.model_id,
                "dino_model": self.config.dino.model_id,
                "sam2_checkpoint": str(self.config.sam2.checkpoint),
                "mediapipe_model": str(self.config.mediapipe.model_path),
                "timings_sec": timings,
                "peak_allocated_gb": round(peak_gb, 3),
                "total_sec": round(time.perf_counter() - started, 3),
                "overlay": str(overlay_path) if overlay_path else None,
            }
            if self.config.export.json_export:
                write_json(clip, output)
            else:
                clip.save(output / "clip_full.json")
            if self.config.export.coco:
                write_coco(clip, output)
            schema_path = output / "egotrack.schema.json"
            schema_path.write_text(
                json.dumps(ClipAnnotation.model_json_schema(), indent=2), encoding="utf-8"
            )
            manifest = {
                "status": "passed",
                "schema_version": clip.schema_version,
                "frames": len(clip.frames),
                "hands": sum(len(frame.hands) for frame in clip.frames),
                "objects": len(clip.tracks),
                "object_labels": [track.label for track in clip.tracks],
                "provenance": clip.provenance,
            }
            (output / "run_manifest.json").write_text(
                json.dumps(manifest, indent=2), encoding="utf-8"
            )
            shutil.rmtree(output / ".work", ignore_errors=True)
            return clip
        except Exception as exc:
            failure = {
                "status": "failed",
                "error_type": type(exc).__name__,
                "error": str(exc),
                "timings_sec": timings,
            }
            (output / "run_failed.json").write_text(json.dumps(failure, indent=2), encoding="utf-8")
            raise
