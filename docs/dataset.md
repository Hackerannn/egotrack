# Dataset

## What VISOR provides

VISOR extends EPIC-KITCHENS-100 with pixel-level annotations for hands and
active objects. For this project it provides:

- RGB kitchen video
- dense object masks
- sparse hand and object annotations
- frame-level `in_contact_object` relations
- mappings from VISOR's annotation timeline to the original video frames

The final subset is not merely "video plus a class label". The dense masks are
required to evaluate whether DINO/SAM2 recovered the annotated object. The
contact relation is used to choose the active object for each clip.

## VISOR frames versus the MP4

VISOR frame numbers and original MP4 frame numbers are separate timelines.
VISOR's interpolation file contains endpoints such as:

```text
interpolation_start_frame
interpolation_end_frame
```

`frame_mapping.json` maps those endpoints into the original EPIC-KITCHENS video.
The preparation stage linearly maps every requested VISOR frame into the source
video, reads the matching MP4 frame, and aligns the object mask to that image.

This is necessary because annotation sampling can differ from source video
sampling. Applying VISOR frame 608's mask directly to MP4 frame 608 would mix
different moments if the two timelines have different rates or offsets.

The prepared image sequence uses the VISOR annotation timeline. DINO anchor
spacing is therefore interpreted in prepared-frame time. The manifest retains
the source MP4 rate for provenance, but image-directory inference currently
uses `ImageDirReader`'s 30 FPS default.

## Resolution mapping

The aligned pipeline uses three coordinate systems:

```text
VISOR polygon canvas: 853x480
EPIC-KITCHENS source video: 1920x1080
Experiment evaluation frames: 1280x720
```

Polygons are first scaled from the annotation canvas to the source-video
coordinate system, then resized with nearest-neighbor interpolation to
1280x720. Images use area/bilinear resizing. This keeps each GT mask aligned
with its RGB frame.

## Prepared subset

The final subset contains 10 clips and 523 frames:

- `plate_0330`: 34 frames
- `food_container_0608`: 60
- `soy_milk_0954`: 60
- `cereal_box_1071`: 31
- `cereal_bag_1694`: 60
- `cereal_bag_2080`: 60
- `soy_milk_3529`: 60
- `drawer_5103`: 47
- `spoon_5176`: 51
- `cup_5462`: 60

See the generated dataset manifest for exact frame ranges, target labels,
candidate labels, and contact evidence.

## License

VISOR annotations are released under CC BY-NC 4.0 and are used here for
non-commercial research. The project code is MIT-licensed; that does not
relicense VISOR annotations or EPIC-KITCHENS source video. Public artifact
distribution must follow both upstream datasets' terms and attribution.
