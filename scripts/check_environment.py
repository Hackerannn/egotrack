#!/usr/bin/env python
from __future__ import annotations

import importlib
import os
from pathlib import Path


def main() -> None:
    modules = ("torch", "transformers", "qwen_vl_utils", "mediapipe", "sam2")
    missing = []
    for name in modules:
        try:
            importlib.import_module(name)
            print(f"{name}: OK")
        except Exception as exc:
            missing.append(name)
            print(f"{name}: MISSING ({exc})")
    try:
        import torch

        print(f"torch: {torch.__version__}")
        print(f"cuda: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"gpu: {torch.cuda.get_device_name(0)}")
    except Exception:
        pass
    project_root = Path(__file__).resolve().parents[1]
    expected_paths = {
        "EGOTRACK_QWEN_MODEL": project_root / "models/Qwen2.5-VL-3B-Instruct",
        "EGOTRACK_DINO_MODEL": project_root / "models/grounding-dino-tiny",
        "EGOTRACK_MEDIAPIPE_TASK": project_root / "models/hand_landmarker.task",
        "EGOTRACK_SAM2_CHECKPOINT": project_root / "models/sam2.1_hiera_tiny.pt",
    }
    for env_name, default_path in expected_paths.items():
        value = Path(os.environ.get(env_name, default_path)).expanduser()
        is_model_directory = env_name.endswith(("_QWEN_MODEL", "_DINO_MODEL"))
        ok = value.is_dir() if is_model_directory else value.is_file()
        print(f"{env_name}: {'OK' if ok else 'MISSING'} ({value})")
        if not ok:
            missing.append(env_name)
    if missing:
        raise SystemExit(f"Environment is not ready: {', '.join(missing)}")
    print("Environment is ready for the real GPU pipeline.")


if __name__ == "__main__":
    main()
