---
pretty_name: EgoTrack VISOR Benchmark v3
license: other
task_categories:
  - image-segmentation
tags:
  - egocentric-vision
  - hand-object-interaction
  - video-object-segmentation
  - visor
  - epic-kitchens
  - sam2
  - grounding-dino
  - qwen2.5-vl
---

# EgoTrack VISOR Benchmark v3

This repository contains the final data and generated artifacts for the
EgoTrack active-object mask segmentation benchmark.

## Contents

```text
dataset/visor_contact10/
├── manifest.yaml
├── provenance.json
└── clips/<clip_id>/
    ├── frames/*.jpg
    └── gt_masks/*.png

results/experiments_v3/
├── summary_report.md
├── experiment_summary.json
├── experiment_summary.md
└── <clip_id>/<experiment>/
    ├── mask_metrics.json
    ├── clip_full.json
    ├── run_manifest.json
    ├── overlay.mp4
    └── viz/*.jpg
```

The benchmark contains 10 clips and 523 prepared frames. Experiments are:

- `d1`: full-frame periodic Grounding DINO with one SAM2 seed
- `d2`: full frame plus MediaPipe hand crops and up to three seed candidates
- `q1`: Qwen constrained candidate selection followed by the D2 backend

## Final metrics

| Experiment | Completed | Mean IoU | Median IoU | Exact target match |
|---|---:|---:|---:|---:|
| D1 | 10/10 | 0.6411 | 0.8165 | 100% |
| D2 | 10/10 | 0.4925 | 0.6132 | 100% |
| Q1 | 10/10 | 0.4430 | 0.5697 | 60% |

D1 is the strongest configuration. Hand crops select narrower objects or
incorrect same-category instances. Qwen is constrained to an oracle vocabulary
and still misidentifies several manipulated objects.

## Preparation and frame mapping

The source is EPIC-KITCHENS VISOR video `P01_107`. VISOR annotation frames are
mapped into the original MP4 using `frame_mapping.json` and dense interpolation
endpoints. Object polygons are scaled from the VISOR `853x480` annotation
canvas to the original video and then to `1280x720` evaluation frames.

The prepared image sequence uses VISOR annotation-frame time. The source video
rate is retained as provenance, while the image-directory inference reader
currently assumes 30 FPS.

## Licenses and attribution

- VISOR annotations: CC BY-NC 4.0, research/non-commercial use.
- EPIC-KITCHENS source video and extracted RGB frames retain the upstream
  EPIC-KITCHENS dataset terms.
- EgoTrack source code: MIT.

This repository does not relicense VISOR annotations or EPIC-KITCHENS video.
Do not make this repository public unless redistribution of the extracted RGB
frames has been checked against the upstream dataset terms.

## Related project

Source code and concise documentation:
<https://github.com/Hackerannn/egotrack>
