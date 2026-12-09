# Architecture

## Execution order

```text
1. Frame ingestion
2. Manual target assignment OR Qwen active-object proposal
3. MediaPipe hands for seed ranking; optional hand ROIs in D2/Q1
4. Multi-anchor Grounding DINO candidates
5. Best-seed bidirectional SAM2 propagation
6. JSON / COCO / overlay export
7. VISOR GT mask evaluation
```

The execution order separates inference from evaluation. Expected labels, GT
masks, action labels, and contact relations are not available to inference
stages.

## Target definition

The target is one physical active object directly touched, held, used, or
manipulated by a hand. It is not necessarily the noun in the action
description. For example, while stirring a pot with a spoon, the direct active
object is the spoon unless another hand touches the pot.

Each clip has one primary target. D1/D2 receive its VISOR label. Q1 must infer it
from RGB keyframes and an unordered candidate list.

Dataset targets are audited against VISOR sparse `in_contact_object` relations.
An object mask being present is not sufficient to make it the hand-contact
target.

## Object IDs

DINO returns boxes at periodic anchor frames. Each configured target keeps a
stable SAM2 object ID:

```text
target label -> SAM2 ID 1
```

DINO candidates are ranked by score and box-plausibility. SAM2 starts from the
best candidate and propagates both forward and backward. D2/Q1 can fall back to
additional seed candidates when coverage is low.

Predicted masks are cleaned by removing tiny disconnected components and closing
small gaps. GT masks remain raw for evaluation.

DINO receives the selected canonical object label, not Qwen's full action
description. A detection that does not match the target category is dropped.
This prevents generic phrases such as `hand` from being mapped to the target.

SAM2 internally resizes non-square video frames to a square canvas. The stage
therefore sends a normalized `xyxy` box with `normalize_coords=False`; passing
normalized coordinates with `normalize_coords=True` applies normalization twice
and produces masks far away from the prompt.

## MediaPipe and hand ROIs

The pipeline runs MediaPipe when `dino.use_hand_crops=true` or
`dino.rank_seeds_near_hand=true`. All final experiments explicitly enable
hand-aware seed ranking. D1 uses the resulting landmarks only to rank
full-frame DINO candidates. D2/Q1 additionally generate hand-centered DINO
crops. MediaPipe does not produce contact labels or contact scores.

## Evaluation

VISOR dense polygons are rasterized to binary masks before the experiment.
After inference, predicted masks are compared with GT using target label match,
mean mask IoU, Dice, mask frame coverage, and temporal IoU.

The overlay draws GT and prediction together, but GT remains evaluation-only.
It does not draw a mask bounding box because disconnected mask pixels can make
that box span the full frame.
Low mask coverage is reported rather than treated as a model crash, so partial
tracking can be compared fairly across experiments.

## Target category versus target instance

The current benchmark associates each run with one semantic label. When several
instances share that label, a correct category does not guarantee that DINO
selected the annotated instance. This is visible in `food_container_0608`:
D2/Q1 choose a container but not the VISOR-covered container. Future work must
associate sparse contact relations with a dense object track ID rather than
silently selecting the largest same-label polygon.

## Failure policy

There is no synthetic fallback. A model or mask-evaluation failure writes
`run_failed.json` or aborts evaluation instead of producing a fabricated
result.
