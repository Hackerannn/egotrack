# Models

## Qwen2.5-VL

Default: `Qwen/Qwen2.5-VL-3B-Instruct`

Responsibility:

- understand 3-5 keyframes
- produce task and scene text
- produce 1-5 object labels and grounding prompts

Qwen cannot produce coordinates, masks, or track IDs. Invalid JSON or ontology
validation aborts the run.

## MediaPipe Hand Landmarker

Responsibility:

- detect up to two hands per frame
- emit 21 2D keypoints and handedness

Set `EGOTRACK_MEDIAPIPE_TASK`.

## Grounding DINO

Default: `IDEA-Research/grounding-dino-tiny`

Responsibility:

- detect objects on the initial frame using Qwen prompts
- assign a separate provisional ID for every box

Same-class instances receive different IDs.

## SAM2 video predictor

Responsibility:

- accept initial-frame box prompts
- propagate each object mask through the complete clip
- provide persistent IDs to EgoTrack

Install SAM2 from source and set `EGOTRACK_SAM2_CHECKPOINT`.

## Why SAM2 image predictor is not used

The image predictor segments frames independently. EgoTrack V1 uses temporal
memory through `propagate_in_video`, so a per-frame image predictor would lose
the core video-tracking behavior.
