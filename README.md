# EgoTrack Mask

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

The previews below are rendered in clean mode: only the video, predicted mask,
GT mask, target label, and per-frame IoU are shown. Diagnostic DINO boxes, hand
skeletons, and target-zoom insets are hidden.

| Cereal bag, D1 | Plate, D1 |
|---|---|
| ![Cereal bag D1](docs/assets/demo/cereal-bag-d1.gif) | ![Plate D1](docs/assets/demo/plate-d1.gif) |

| Soy milk, D1 | Qwen failure: spoon becomes drawer |
|---|---|
| ![Soy milk D1](docs/assets/demo/soy-milk-d1.gif) | ![Spoon Q1](docs/assets/demo/spoon-q1.gif) |

D1 segments the spoon in the final example, while Q1 selects the drawer class.
The paired `spoon-d1.gif` and `spoon-q1.gif` show why automatic target selection
is still the limiting component.

| Cereal bag, Q1 | Soy milk held in hand, D1 |
|---|---|
| ![Cereal bag Q1](docs/assets/demo/cereal-bag-q1.gif) | ![Soy milk 3529 D1](docs/assets/demo/soy-milk-3529-d1.gif) |

| Food container, D1 | Drawer limitation, D1 |
|---|---|
| ![Food container D1](docs/assets/demo/food-container-d1.gif) | ![Drawer D1](docs/assets/demo/drawer-d1.gif) |

The final row includes scenes with different object scales. The drawer example
shows a current limitation: a class-generic detector and single-instance SAM2
mask do not represent a large structural object such as the entire drawer well.

The D2 diagnostic preview keeps MediaPipe's hand skeleton visible together with
the predicted and GT masks:

![Cup D2 with MediaPipe](docs/assets/demo/cup-d2-mediapipe.gif)

## Pipeline

```text
Ego video / image sequence
  -> VISOR in_contact_object target OR Qwen active-object proposal
  -> optional MediaPipe hand ROI
  -> multi-anchor Grounding DINO candidates
  -> best-seed bidirectional SAM2 propagation
  -> JSON / COCO / overlay
  -> VISOR mask GT evaluation
```

D1 never runs MediaPipe. D2 and Q1 run MediaPipe only to generate hand-centered
DINO crops. Ground-truth masks, action labels, and contact relations are never
passed to Qwen, DINO, or SAM2.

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
| D1 | VISOR contact-derived target | full-frame DINO, best single seed |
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
- MediaPipe hand skeleton for D2/Q1 diagnostics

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
