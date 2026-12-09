# Models

## Qwen2.5-VL

Responsibility:

- inspect chronological full-frame keyframes
- identify the physical active object directly manipulated by a hand
- choose from an unordered candidate list containing distractors when provided
- return one `label`, one grounding `prompt`, and optional confidence

Qwen does not receive action labels, the expected object label, GT masks, or
contact relations. It does not produce coordinates or masks.

If Qwen returns an object outside the supplied candidate set, the stage performs
one correction pass that repeats the candidate constraint. A second invalid
answer remains a failure; GT is never used as a fallback.

## MediaPipe Hand Landmarker

Responsibility in D2/Q1:

- detect up to two hands per frame
- provide hand boxes used to generate Grounding DINO crops

All final experiments run MediaPipe for hand-aware seed ranking. D1 does not
create hand crops; D2/Q1 use the landmarks both for ranking and hand-centered
DINO crops. MediaPipe has no contact-scoring responsibility.

## Grounding DINO

Responsibility:

- detect the target object at denser anchor candidates
- run on the full frame and optionally hand-centered crops
- produce box prompts for SAM2

Grounding DINO receives the selected category label rather than Qwen's full
action phrase. Unmatched detections are discarded, and oversized boxes are
rejected before seed ranking.

## SAM2 video predictor

Responsibility:

- accept ranked box-prompt candidates
- propagate from the best seed both forward and backward
- provide the predicted object mask evaluated against VISOR GT

The video predictor uses normalized box prompts and
`normalize_coords=False`. This is required because video frames are internally
resized to a square canvas before segmentation.

## Evaluation

VISOR object masks are the only semantic mask ground truth. No target label or
mask GT is fed to Qwen, MediaPipe, DINO, or SAM2.
