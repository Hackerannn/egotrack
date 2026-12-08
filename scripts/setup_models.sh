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

cat <<'EOF'
Models are ready.

export EGOTRACK_MEDIAPIPE_TASK="$PWD/models/hand_landmarker.task"
export EGOTRACK_SAM2_CHECKPOINT="$PWD/models/sam2.1_hiera_tiny.pt"

Qwen2.5-VL and Grounding DINO weights download through Hugging Face on first use.
EOF
