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
[[ -n "${EGOTRACK_MEDIAPIPE_TASK:-}" ]] || {
  echo "Set EGOTRACK_MEDIAPIPE_TASK to hand_landmarker.task" >&2
  exit 2
}
[[ -n "${EGOTRACK_SAM2_CHECKPOINT:-}" ]] || {
  echo "Set EGOTRACK_SAM2_CHECKPOINT to the SAM2 checkpoint" >&2
  exit 2
}

ARGS=(run -c "$CONFIG" -i "$INPUT")
[[ -z "$OUTPUT" ]] || ARGS+=(-o "$OUTPUT")
[[ "$OVERWRITE" -eq 0 ]] || ARGS+=(--overwrite)

python -m egotrack.cli "${ARGS[@]}"
