# EgoTrack Mask

[简体中文](README.md) | English

EgoTrack is an egocentric active-object segmentation pipeline built around
Qwen2.5-VL, optional MediaPipe hand ROIs, Grounding DINO, and SAM2 video
propagation. The project measures predicted masks against EPIC-KITCHENS VISOR
ground-truth masks.

The final scope intentionally excludes hand-object contact scoring. The
pipeline answers three questions:

1. Can the target active object be identified from video (Qwen/manual)?
2. Can Grounding DINO localize it on full frames or hand-centered crops?
3. Can SAM2 propagate an accurate, temporally stable object mask?

## Final benchmark

The current 10-clip VISOR benchmark is complete:

| Experiment | Completed | Mean IoU | Median IoU | Exact target match |
|---|---:|---:|---:|---:|
| D1 | 10/10 | **0.6411** | **0.8165** | 100% |
| D2 | 10/10 | 0.4925 | 0.6132 | 100% |
| Q1 | 10/10 | 0.4430 | 0.5697 | 60% |

D1 is the strongest configuration. Hand ROIs and Qwen free-form selection did
not improve the aggregate result. The main remaining problems are target
instance ambiguity, partially visible objects, and scene-scale masks. See
[docs/results.md](docs/results.md) for the per-clip results and error analysis.

## Demo

Four representative previews are included:

| D1: plate | D2: two hands + MediaPipe |
|:---:|:---:|
| ![Plate D1](docs/assets/demo/plate-d1.gif) | ![Soy milk D2 two hands](docs/assets/demo/soy-milk-d2-two-hands.gif) |
| Clean full-frame segmentation, IoU 0.8881 | Soy milk, IoU 0.7843 |

| Q1 success: cereal bag | Q1 failure: spoon selected as drawer |
|:---:|:---:|
| ![Cereal bag Q1 success](docs/assets/demo/cereal-bag-q1-success.gif) | ![Spoon Q1 failure](docs/assets/demo/spoon-q1-failure.gif) |
| Qwen selects a valid cereal candidate; IoU 0.9439 | Wrong target class; IoU 0.0113 |

The two middle success examples show MediaPipe hands and object masks together.
The D1 preview is intentionally clean. Q1 uses the same MediaPipe crop and
DINO/SAM2 backend as D2; the final example demonstrates the remaining target
selection failure mode.

The complete prepared dataset, all overlays, metrics, run manifests, and final
report are stored in the private Hugging Face Dataset repository:

<https://huggingface.co/datasets/wanjr/egotrack-benchmark-v3>

## Pipeline

```text
Ego video / image sequence
  -> VISOR in_contact_object target OR Qwen active-object proposal
  -> MediaPipe hands for seed ranking and optional hand ROIs
  -> multi-anchor Grounding DINO candidates
  -> best-seed bidirectional SAM2 propagation
  -> JSON / COCO / overlay
  -> VISOR mask GT evaluation
```

All final D1/D2/Q1 runs use MediaPipe hand landmarks. D1 ranks full-frame
candidates near the hands but does not create hand-centered crops. D2 and Q1
also run DINO inside hand crops. Ground-truth masks, action labels, and contact
relations are never passed to Qwen, DINO, or SAM2.

## Requirements

- Python 3.10-3.12
- NVIDIA CUDA GPU
- CUDA-compatible PyTorch
- Qwen2.5-VL, Grounding DINO, MediaPipe, and SAM2 model files

```bash
python3.11 -m venv .venv
source .venv/bin/activate
bash scripts/setup_models.sh
python scripts/check_environment.py
```

## Final VISOR subset

The final experiment uses ten 31-60 frame clips from EPIC-KITCHENS VISOR video
`P01_107`. Targets are derived from VISOR sparse `in_contact_object` relations,
not merely from persistent object masks. The clips cover `plate`,
`food container`, `soy milk`, `cereal box`, `cereal bag`, `drawer`, `spoon`, and
`cup`. Frames and GT masks are resized consistently to 1280×720.

VISOR is licensed CC BY-NC 4.0. Use it only under its research/non-commercial
terms and cite the VISOR and EPIC-KITCHENS papers.

```bash
bash scripts/fetch_visor_p01_107.sh

python scripts/prepare_visor_subset.py \
  --dataset-config configs/visor_p01_107_clips.yaml \
  --source-dir datasets/visor_source \
  --output datasets/visor_contact10 \
  --overwrite
```

This creates:

```text
datasets/visor_contact10/
├── manifest.yaml
├── provenance.json
└── clips/<clip_id>/
    ├── frames/*.jpg
    └── gt_masks/*.png
```

## Experiments

| ID | Target source | DINO/SAM2 |
|---|---|---|
| D1 | VISOR contact-derived target | full-frame DINO, hand-aware ranking, best single seed |
| D2 | VISOR contact-derived target | full frame + MediaPipe crop, up to three seed fallbacks |
| Q1 | Qwen constrained candidate selection | same DINO/SAM2 setup as D2 |

D1 and D2 are the data-label baselines. Q1 sees RGB keyframes and an unordered
candidate list derived from visible VISOR object labels. The list includes
distractors; Qwen never receives the expected target, contact relation, action
description, or GT mask.

Run all 30 final runs and evaluate every successful mask:

```bash
python scripts/run_experiments.py \
  --manifest datasets/visor_contact10/manifest.yaml \
  --output-root outputs/experiments_v3 \
  --overwrite
```

Each run writes `mask_metrics.json`. The aggregate report includes target match
rate, mask IoU and Dice, mask frame coverage, temporal IoU, runtime, and failure
reason.

Mask coverage is reported as a quality metric rather than an abort threshold.
A run fails only when SAM2 produces no usable target mask; partial tracking is
still evaluated so that coverage and IoU remain comparable across experiments.

Validate the final local dataset and result artifacts:

```bash
python scripts/validate_results.py \
  --root outputs/experiments_v3 \
  --strict
```

Regenerate the clean README previews from existing results without rerunning
the models:

```bash
python scripts/render_demo_previews.py
```

## Overlay

The overlay is designed for mask inspection:

- VISOR GT mask: low-opacity green fill, display-only fragment filtering
- predicted SAM2 mask: 65% fill with a bright 4 px contour
- yellow Grounding DINO box
- target label and per-frame IoU
- target zoom inset and explicit `NO PREDICTION` state
- MediaPipe hand skeleton in diagnostic renders for all final experiments

The GT contour is drawn after inference and is never used as model input.

## Outputs

```text
outputs/experiments_v3/
├── experiment_summary.json
├── experiment_summary.md
├── summary_report.md
└── <clip_id>/<experiment>/
    ├── clip_full.json
    ├── frames/*.json
    ├── annotations.coco.json
    ├── mask_metrics.json
    ├── overlay.mp4
    ├── run_manifest.json
    └── run_failed.json          # only on failure
```

The source dataset and outputs are ignored by Git because of size and dataset
licensing. The tracked
[docs/results.md](docs/results.md) records the final benchmark and
`scripts/validate_results.py` verifies that local artifacts still match it.

Additional reading:

- [Dataset and VISOR frame mapping](docs/dataset.md)
- [Experiment analysis](docs/experiment-analysis.md)
- [Hugging Face dataset card template](docs/huggingface_dataset_card.md)
- [Publishing policy](docs/publishing.md)
