# Changelog

## Unreleased

- Added a Chinese project README and retained the previous English README as
  `README.en.md`.

## 2.1.0

- Finalized the scope on active-object mask segmentation and removed
  hand-object contact scoring and hand-identity stages.
- Switched the benchmark subset to VISOR sparse `in_contact_object` targets.
- Fixed the VISOR `853x480` annotation-canvas scaling bug.
- Fixed SAM2 box-prompt coordinate semantics on non-square video frames.
- Added strict DINO target matching and label-only grounding prompts.
- Added Qwen candidate-constraint correction and failure-preserving evaluation.
- Added final result validation, compact overlays, and reproducible experiment
  reporting.
- Completed the final 30-run D1/D2/Q1 benchmark with 30 overlay videos.

## 2.0.0

- Added VISOR mask evaluation and reproducible D1/D2/Q1 experiment configs.

## 1.0.0

- Initial real-model Qwen, MediaPipe, Grounding DINO, and SAM2 pipeline.
