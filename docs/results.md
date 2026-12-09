# Final Results

## Benchmark

The final benchmark contains 10 EPIC-KITCHENS VISOR clips from `P01_107`.
Every clip comes from an explicit VISOR sparse `in_contact_object` relation.
The ground-truth canvas is scaled from `853x480` to the source video and then
to the common `1280x720` evaluation resolution.

| Experiment | Completed | Mean IoU | Median IoU | Exact target match | Relaxed target match |
|---|---:|---:|---:|---:|---:|
| D1 | 10/10 | 0.6411 | 0.8165 | 1.000 | 1.000 |
| D2 | 10/10 | 0.4925 | 0.6132 | 1.000 | 1.000 |
| Q1 | 10/10 | 0.4430 | 0.5697 | 0.600 | 0.700 |

D1 is the strongest configuration. Manual target labels avoid Qwen selection
errors, and the absence of hand crops avoids several false-positive instances.
D2 and Q1 complete successfully but do not improve the benchmark mean.

## Per-clip IoU

| Clip | D1 | D2 | Q1 |
|---|---:|---:|---:|
| `plate_0330` | 0.8881 | 0.5136 | 0.5136 |
| `food_container_0608` | 0.4653 | 0.0000 | 0.0000 |
| `soy_milk_0954` | 0.7843 | 0.7843 | 0.7843 |
| `cereal_box_1071` | 0.0000 | 0.0000 | 0.0000 |
| `cereal_bag_1694` | 0.9568 | 0.6593 | 0.6593 |
| `cereal_bag_2080` | 0.9493 | 0.6005 | 0.9439 |
| `soy_milk_3529` | 0.6259 | 0.6259 | 0.6259 |
| `drawer_5103` | 0.0189 | 0.0189 | 0.0177 |
| `spoon_5176` | 0.8486 | 0.8486 | 0.0113 |
| `cup_5462` | 0.8741 | 0.8742 | 0.8742 |

## Failure analysis

- `cereal_box_1071` is partially visible at the top edge. DINO selected a
  different box-like object lower in the image.
- `drawer_5103` is a large scene object. A class-generic object detector and a
  single instance mask are a poor fit for the full drawer region.
- `food_container_0608` contains multiple container-like objects. D2/Q1 chose
  the same semantic class but a different instance.
- Q1 selects `drawer` for `spoon` and `cutlery tray` for `drawer`, demonstrating
  that free-form Qwen label selection still confuses nearby manipulated or
  action-related objects.

## Reliability notes

- The final run has 30 successful evaluations and 30 non-empty overlay videos.
- Target category success does not imply instance success.
- The next high-value improvement is instance-aware target selection and
  candidate tracking, not adding more models or longer prompts.
- The result artifacts are generated data and remain ignored by Git. The
  tracked source of truth is this document plus
  `scripts/validate_results.py`.
