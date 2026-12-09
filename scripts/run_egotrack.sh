#!/usr/bin/env bash
set -euo pipefail

usage() {
  echo "Usage: $0 --input VIDEO [--output DIR] [--config FILE] [--overwrite]" >&2
  exit 2
}

INPUT=""
OUTPUT=""
CONFIG="configs/egotrack_v1.yaml"
OVERWRITE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --input|-i) INPUT="${2:-}"; shift 2 ;;
    --output|-o) OUTPUT="${2:-}"; shift 2 ;;
    --config|-c) CONFIG="${2:-}"; shift 2 ;;
    --overwrite) OVERWRITE=1; shift ;;
    -h|--help) usage ;;
    *) echo "Unknown argument: $1" >&2; usage ;;
  esac
done

[[ -n "$INPUT" ]] || usage
[[ -f "$INPUT" || -d "$INPUT" ]] || { echo "Input not found: $INPUT" >&2; exit 2; }
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export EGOTRACK_QWEN_MODEL="${EGOTRACK_QWEN_MODEL:-$ROOT/models/Qwen2.5-VL-3B-Instruct}"
export EGOTRACK_DINO_MODEL="${EGOTRACK_DINO_MODEL:-$ROOT/models/grounding-dino-tiny}"
export EGOTRACK_MEDIAPIPE_TASK="${EGOTRACK_MEDIAPIPE_TASK:-$ROOT/models/hand_landmarker.task}"
export EGOTRACK_SAM2_CHECKPOINT="${EGOTRACK_SAM2_CHECKPOINT:-$ROOT/models/sam2.1_hiera_tiny.pt}"

ARGS=(run -c "$CONFIG" -i "$INPUT")
[[ -z "$OUTPUT" ]] || ARGS+=(-o "$OUTPUT")
[[ "$OVERWRITE" -eq 0 ]] || ARGS+=(--overwrite)

python -m egotrack.cli "${ARGS[@]}"
