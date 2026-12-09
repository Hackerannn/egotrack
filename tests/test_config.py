from __future__ import annotations

from pathlib import Path

import pytest

from egotrack.config import PipelineConfig, load_config
from egotrack.pipeline import Pipeline
from egotrack.stages.base import StageError


def _config_text(mediapipe: Path, checkpoint: Path) -> str:
    return f"""
name: test
device: cuda
output_dir: outputs/test
io:
  sample_fps: null
  stride: 1
qwen:
  model_id: Qwen/Qwen2.5-VL-3B-Instruct
mediapipe:
  model_path: "{mediapipe}"
sam2:
  checkpoint: "{checkpoint}"
"""


def test_config_loads_real_paths(tmp_path):
    mediapipe = tmp_path / "hand.task"
    checkpoint = tmp_path / "sam2.pt"
    mediapipe.write_bytes(b"task")
    checkpoint.write_bytes(b"checkpoint")
    path = tmp_path / "config.yaml"
    path.write_text(_config_text(mediapipe, checkpoint), encoding="utf-8")
    config = load_config(path)
    assert config.device == "cuda"
    assert config.mediapipe.model_path == mediapipe


def test_manual_targets_load(tmp_path):
    mediapipe = tmp_path / "hand.task"
    checkpoint = tmp_path / "sam2.pt"
    mediapipe.write_bytes(b"task")
    checkpoint.write_bytes(b"checkpoint")
    path = tmp_path / "config.yaml"
    path.write_text(
        _config_text(mediapipe, checkpoint)
        + "\nmanual_targets:\n"
        + "  - label: adhesive tape\n"
        + "    prompt: white adhesive tape roll\n",
        encoding="utf-8",
    )
    config = load_config(path)
    assert config.manual_targets[0].label == "adhesive tape"


def test_cpu_config_is_rejected(tmp_path):
    mediapipe = tmp_path / "hand.task"
    checkpoint = tmp_path / "sam2.pt"
    mediapipe.write_bytes(b"task")
    checkpoint.write_bytes(b"checkpoint")
    path = tmp_path / "config.yaml"
    path.write_text(
        _config_text(mediapipe, checkpoint).replace("device: cuda", "device: cpu"),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="requires device='cuda'"):
        load_config(path)


def test_pipeline_rejects_missing_cuda(monkeypatch, tmp_path):
    mediapipe = tmp_path / "hand.task"
    checkpoint = tmp_path / "sam2.pt"
    mediapipe.write_bytes(b"task")
    checkpoint.write_bytes(b"checkpoint")

    class FakeCuda:
        @staticmethod
        def is_available() -> bool:
            return False

    class FakeTorch:
        cuda = FakeCuda()

    monkeypatch.setitem(__import__("sys").modules, "torch", FakeTorch())
    config = PipelineConfig(
        device="cuda",
        qwen={"model_id": "Qwen/Qwen2.5-VL-3B-Instruct"},
        mediapipe={"model_path": mediapipe},
        sam2={"checkpoint": checkpoint},
    )
    with pytest.raises(StageError, match="does not provide a CPU"):
        Pipeline(config).run(tmp_path / "video.mp4")
