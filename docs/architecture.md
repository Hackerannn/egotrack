# Architecture

## Execution order

```text
1. Frame ingestion
2. Qwen keyframe ontology
3. MediaPipe hands
4. Hand identity smoothing
5. Grounding DINO initial-frame detection
6. SAM2 video propagation
7. Hand-object contact fusion
8. JSON/COCO exports
9. Overlay video
10. Run manifest
```

Qwen is closed before the GPU segmentation models run. MediaPipe runs on CPU.
DINO and SAM2 share the same `FrameStore` and canonical frame sequence.

## Object IDs

Grounding DINO returns object boxes on the initial frame. Each box is assigned a
separate SAM2 object ID. For V1, all targets must be visible initially, so the
SAM2 object ID is also the global track ID:

```text
cup1 -> SAM2 ID 1 -> global instance 1
cup2 -> SAM2 ID 2 -> global instance 2
plate -> SAM2 ID 3 -> global instance 3
```

Periodic re-detection and cross-chunk global ID reconciliation are intentionally
out of scope in V1. They would require a separate TrackManager.

## Hand IDs

MediaPipe detects hands on every frame. Handedness can flip, so
`HandIdentityStage` associates wrists across adjacent frames and assigns a
stable ID such as:

```text
hand_left_01
hand_right_01
```

Hand IDs and object IDs are separate namespaces.

## Hand-object contact

For each frame, hand, and object:

```text
0.7 * fingertip-in-mask ratio
+ 0.3 * normalized proximity score
```

At least one fingertip must enter the mask. Contact must persist for N frames,
and release requires N consecutive missing frames. Stabilized contact spans are
written as `ActionSegment`.

## Failure policy

There is no dry-run or synthetic model output. Any required model failure aborts
the run and writes `run_failed.json`.
