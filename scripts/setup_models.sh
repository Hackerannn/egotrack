#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

python -m pip install -e ".[models,dev]"

mkdir -p models third_party

if [[ ! -f models/hand_landmarker.task ]]; then
  curl -fL \
    -o models/hand_landmarker.task \
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
fi

if [[ ! -d third_party/sam2/.git ]]; then
  git clone --depth 1 https://github.com/facebookresearch/sam2.git third_party/sam2
fi
python -m pip install --no-build-isolation -e third_party/sam2

if [[ ! -f models/sam2.1_hiera_tiny.pt ]]; then
  curl -fL \
    -o models/sam2.1_hiera_tiny.pt \
    "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt"
fi

if [[ ! -d models/Qwen2.5-VL-3B-Instruct ]]; then
  python - <<'PY'
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="Qwen/Qwen2.5-VL-3B-Instruct",
    local_dir="models/Qwen2.5-VL-3B-Instruct",
)
PY
fi

if [[ ! -d models/grounding-dino-tiny ]]; then
  python - <<'PY'
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="IDEA-Research/grounding-dino-tiny",
    local_dir="models/grounding-dino-tiny",
)
PY
fi

cat <<'EOF'
Models are ready.

export EGOTRACK_QWEN_MODEL="$PWD/models/Qwen2.5-VL-3B-Instruct"
export EGOTRACK_DINO_MODEL="$PWD/models/grounding-dino-tiny"
export EGOTRACK_MEDIAPIPE_TASK="$PWD/models/hand_landmarker.task"
export EGOTRACK_SAM2_CHECKPOINT="$PWD/models/sam2.1_hiera_tiny.pt"
EOF
