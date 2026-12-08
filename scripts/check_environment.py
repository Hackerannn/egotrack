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
    for env_name in ("EGOTRACK_MEDIAPIPE_TASK", "EGOTRACK_SAM2_CHECKPOINT"):
        value = os.environ.get(env_name)
        ok = bool(value and Path(value).is_file())
        print(f"{env_name}: {'OK' if ok else 'MISSING'} ({value})")
        if not ok:
            missing.append(env_name)
    if missing:
        raise SystemExit(f"Environment is not ready: {', '.join(missing)}")
    print("Environment is ready for the real GPU pipeline.")


if __name__ == "__main__":
    main()
