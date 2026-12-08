# EgoTrack V1

**Strict real-model Ego video annotation: Qwen ontology, MediaPipe hands, Grounding DINO, SAM2 video tracking, and hand-object contact.**

EgoTrack V1 is an independent, focused implementation with one strict pipeline.
It intentionally excludes MANO, retargeting, SLAM, Hiera, HDF5, LeRobot, and
CPU dry-run paths. Required upstream attribution is recorded in `NOTICE` and
`LICENSE`.

## Pipeline

```text
Ego video
  -> canonical frames + timestamps
  -> Qwen2.5-VL keyframe ontology
  -> MediaPipe hands on every frame
  -> handedness/identity smoothing
  -> Grounding DINO on the initial keyframe
  -> SAM2 video predictor propagation
  -> per-frame hand-object contact
  -> JSON/COCO + diagnostics
  -> overlay.mp4
  -> benchmark summary
```

There is deliberately no CPU/synthetic execution path. If Qwen, MediaPipe,
Grounding DINO, or SAM2 cannot load or run, the pipeline fails and writes
`run_failed.json`.

## Requirements

- Python 3.10-3.12
- NVIDIA CUDA GPU
- CUDA-compatible PyTorch
- `hand_landmarker.task`
- SAM2 source installation and checkpoint
- Hugging Face access for Qwen2.5-VL and Grounding DINO

Prepare dependencies:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
bash scripts/setup_models.sh
export EGOTRACK_MEDIAPIPE_TASK="$PWD/models/hand_landmarker.task"
export EGOTRACK_SAM2_CHECKPOINT="$PWD/models/sam2.1_hiera_tiny.pt"
python scripts/check_environment.py
```

If you already manage CUDA PyTorch, install the project only:

```bash
python -m pip install -e ".[models,dev]"
python -m pip install --no-build-isolation -e /path/to/sam2
```

## Input

Use a continuous 5-15 second Ego video:

```text
clip.mp4
```

V1 requires all intended objects to be visible in the first frame. This makes
the initial SAM2 object IDs the global track IDs for the clip.

The input can also be a directory of ordered images. Qwen, MediaPipe, and SAM2
all consume the same canonical `FrameStore`; frame IDs remain mapped to source
timestamps even when `stride` or `sample_fps` is used.

## Run

```bash
scripts/run_egotrack.sh \
  --input /data/ego/clip.mp4 \
  --output outputs/egotrack_v1 \
  --overwrite
```

Equivalent CLI:

```bash
egotrack run \
  -c configs/egotrack_v1.yaml \
  -i /data/ego/clip.mp4 \
  -o outputs/egotrack_v1 \
  --overwrite
```

Validate the YAML and model paths without running models:

```bash
egotrack validate -c configs/egotrack_v1.yaml
```

## Outputs

```text
outputs/egotrack_v1/
├── qwen_annotation.json
├── qwen_raw_response.json
├── frames/*.json
├── clip.json
├── clip_full.json
├── egotrack.schema.json
├── annotations.coco.json
├── viz/*.jpg
├── overlay.mp4
├── run_manifest.json
└── run_failed.json          # only on failure
```

The overlay displays:

- Qwen task
- object masks and track IDs
- hand skeletons and stable left/right identities
- fingertip markers for active hand-object contacts
- active object and controlling hand

## Quality summary

```bash
python scripts/benchmark_egotrack.py \
  outputs/run_a outputs/run_b \
  --output outputs/benchmark
```

The benchmark reports mask missing rate, track coverage, mask-area stability,
hand coverage, interaction-frame count, runtime, and peak allocated GPU memory.
These are engineering metrics, not semantic ground-truth accuracy.

## Data contract

Each clip contains:

- `SemanticContext`: Qwen task, scene, object labels, and grounding prompts
- `HandPose`: MediaPipe 21-point keypoints and a stable hand track ID
- `Detection`: Grounding DINO boxes on the initial prompt frame
- `Mask`: SAM2 video masks with a unique instance ID
- `Track`: one global object track per SAM2 object ID
- `HandObjectInteraction`: hand/object contact score and bbox evidence
- `ActionSegment`: stabilized contact spans

See [architecture.md](docs/architecture.md) and [models.md](docs/models.md).

## Scope

This is a data-generation and benchmark project. It does not produce robot
joint actions, policy checkpoints, MANO meshes, SLAM trajectories, or real
robot-control ground truth.
