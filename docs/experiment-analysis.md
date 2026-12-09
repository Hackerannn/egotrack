# Experiment Analysis

## D1: full-frame positive baseline

D1 uses the VISOR-derived target label as a short Grounding DINO text prompt.
DINO runs periodically on full frames, and SAM2 propagates from the selected
box. It does not use Qwen or hand-centered crops, but it does use MediaPipe
landmarks to rank candidate seeds near the hands.

Final result:

```text
Mean IoU:       0.6411
Median IoU:     0.8165
Target match:   10/10
```

D1 is the main method because the target category is known and the full frame
preserves the object's complete spatial context. D2 differs by adding crop
detections and additional seed candidates, not by being the first experiment to
run MediaPipe.

## D2: MediaPipe hand crops

For each MediaPipe hand, the stage computes the 2D extent of the 21 landmarks.
It expands that extent into a square ROI:

```text
side = max(hand_width, hand_height)
size = max(320, side * (1 + 2 * margin))
```

The default margin is `0.75`, so the crop is about 2.5 times the hand extent.
DINO runs on the full frame plus one crop per hand. Crop detections are mapped
back to full-frame coordinates before filtering and ranking.

D2 did not improve the benchmark:

| Clip | D1 IoU | D2 IoU | D2 predicted area / GT area |
|---|---:|---:|---:|
| `plate_0330` | 0.8881 | 0.5136 | 0.0226 / 0.0428 |
| `food_container_0608` | 0.4653 | 0.0000 | 0.0467 / 0.0305 |
| `cereal_bag_1694` | 0.9568 | 0.6593 | 0.0390 / 0.0556 |
| `cereal_bag_2080` | 0.9493 | 0.6005 | 0.0344 / 0.0566 |

The failure is in seed selection:

1. Crop detections can have higher DINO confidence while covering only part of
   the object. `cereal_bag_1694` rises from 0.705 to 0.759 confidence but loses
   roughly 30 IoU points.
2. Crop candidates can represent another instance. `food_container_0608`
   selects a different container-like object.
3. The implementation merges full-frame and crop detections, then keeps the
   highest-scoring box. A confident crop false positive can replace a better
   full-frame box.
4. Seed candidates are ranked using DINO confidence, area plausibility, and
   hand distance. These scores do not measure instance identity or mask
   completeness.
5. The first candidate with at least 50% frame coverage is accepted and
   propagation stops. A wrong object can track continuously with coverage
   `1.0`, so coverage is not a correctness signal.

MediaPipe is optional. It supplies a cheap hand prior, not an object label,
instance ID, or contact score. A future D2 should keep full-frame and crop
candidates separate, evaluate at least two seeds, and rank them by mask-box
agreement, temporal stability, and cross-crop consensus.

The `soy-milk-d2-two-hands.gif`, `cereal-bag-q1-success.gif`, and
`spoon-q1-failure.gif` README previews document both the successful and failed
selection paths. The two success examples retain the MediaPipe skeletons so the
hand prior and final object mask can be inspected together. They use different
clips and focus on intervals where both hands are detected.

## Q1: constrained Qwen selection

Q1 is not open-ended automatic annotation. Before inference, the dataset
preparation stage builds an unordered candidate list from object names visible
in the clip:

```text
soy_milk_0954:
[food container, fridge, soy milk]
```

The target is guaranteed to be in the list. Qwen views six RGB keyframes and
chooses exactly one candidate; it does not receive the target label, contact
relation, GT mask, or action description. The chosen canonical label is then
passed to the same DINO/SAM2 backend as D2.

This is an oracle-vocabulary setting. It tests whether Qwen can replace manual
target selection when the ontology is already known, not whether Qwen can
discover every possible object in an unconstrained video.

Q1 results:

```text
Mean IoU:          0.4430
Exact match:       6/10
Relaxed match:     7/10
```

Observed target errors:

- `cereal_box_1071` -> `food container`
- `drawer_5103` -> `cutlery tray`
- `spoon_5176` -> `drawer`

`cereal_bag_2080` selects `cereal`, which is counted as a relaxed match. Qwen's
practical value in this project is therefore as an automatic-target-selection
ablation, not yet as a production auto-labeler.

## Evaluation integrity

GT masks and expected target labels are evaluation-only. They are read after
inference to compute target match, IoU, Dice, frame coverage, and temporal IoU.
The overlay also adds GT only after all inference stages have finished.
