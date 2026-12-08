"""Per-frame hand-object contact and contact-span annotations."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..config import FusionConfig
from ..schema import (
    ActionSegment,
    ActiveObject,
    ClipAnnotation,
    ContactState,
    HandObjectInteraction,
    HandPose,
    Mask,
)
from ..topology import FINGERTIP_INDICES
from .base import RunContext, Stage


@dataclass
class _PairState:
    active: bool = False
    on_count: int = 0
    off_count: int = 0
    start_frame: int | None = None
    start_sec: float | None = None
    label: str = ""


def _bbox_from_points(points: np.ndarray) -> list[float]:
    return [
        float(points[:, 0].min()),
        float(points[:, 1].min()),
        float(points[:, 0].max() - points[:, 0].min()),
        float(points[:, 1].max() - points[:, 1].min()),
    ]


def _mask_bbox(mask: Mask) -> list[float]:
    from ..schema.rle import mask_to_bbox

    return mask_to_bbox(mask.rle())


def contact_score(
    hand: HandPose,
    mask: Mask,
    *,
    image_diagonal: float,
    fingertip_weight: float,
    proximity_weight: float,
) -> tuple[float, int, list[float]]:
    keypoints = hand.kp2d_array()
    binary = mask.decode() > 0
    height, width = binary.shape
    hits = 0
    for index in FINGERTIP_INDICES:
        x, y = keypoints[index, :2]
        xi = min(max(int(round(x)), 0), width - 1)
        yi = min(max(int(round(y)), 0), height - 1)
        hits += int(binary[yi, xi])
    mask_box = _mask_bbox(mask)
    hand_box = _bbox_from_points(keypoints[:, :2])
    mask_center = np.asarray(
        [mask_box[0] + mask_box[2] / 2, mask_box[1] + mask_box[3] / 2], dtype=np.float64
    )
    hand_center = np.asarray(
        [hand_box[0] + hand_box[2] / 2, hand_box[1] + hand_box[3] / 2], dtype=np.float64
    )
    distance = float(np.linalg.norm(mask_center - hand_center) / max(image_diagonal, 1.0))
    proximity = max(0.0, 1.0 - min(distance / 0.25, 1.0))
    score = fingertip_weight * (hits / len(FINGERTIP_INDICES)) + proximity_weight * proximity
    return score, hits, hand_box


class HandObjectMergeStage(Stage):
    name = "hand_object_merge"

    def __init__(self, config: FusionConfig) -> None:
        self.config = config

    def process(self, clip: ClipAnnotation, context: RunContext) -> ClipAnnotation:
        diagonal = float(np.hypot(clip.video_meta.width, clip.video_meta.height))
        pair_states: dict[tuple[str, int], _PairState] = {}
        open_segments: dict[tuple[str, int], tuple[int, float, str, str, str]] = {}

        for frame in clip.frames:
            candidates_by_hand: dict[str, list[tuple[float, HandPose, Mask, list[float]]]] = {}
            for hand in frame.hands:
                hand_id = hand.track_id or f"hand_{hand.side}"
                candidates: list[tuple[float, HandPose, Mask, list[float]]] = []
                for mask in frame.masks:
                    score, hits, hand_box = contact_score(
                        hand,
                        mask,
                        image_diagonal=diagonal,
                        fingertip_weight=self.config.fingertip_weight,
                        proximity_weight=self.config.proximity_weight,
                    )
                    key = (hand_id, mask.instance_id)
                    state = pair_states.setdefault(key, _PairState(label=mask.label))
                    raw_on = hits > 0 and score >= self.config.contact_threshold
                    if raw_on:
                        state.on_count += 1
                        state.off_count = 0
                        if not state.active and state.on_count >= self.config.contact_on_frames:
                            state.active = True
                            state.start_frame = frame.frame_id
                            state.start_sec = frame.timestamp
                            open_segments[key] = (
                                frame.frame_id,
                                frame.timestamp,
                                mask.label,
                                hand_id,
                                str(hand.side),
                            )
                    else:
                        state.off_count += 1
                        state.on_count = 0
                        if state.active and state.off_count >= self.config.contact_off_frames:
                            state.active = False
                            span = open_segments.pop(key, None)
                            if span is not None:
                                start_frame, start_sec, label, hand_track_id, side = span
                                clip.action_segments.append(
                                    ActionSegment(
                                        start_sec=start_sec,
                                        end_sec=frame.timestamp,
                                        start_frame=start_frame,
                                        end_frame=frame.frame_id,
                                        fps=clip.video_meta.sampled_fps or clip.video_meta.fps,
                                        verb="contact",
                                        noun=label,
                                        text=f"{side} hand contacts {label}",
                                    )
                                )
                    if state.active:
                        interaction = HandObjectInteraction(
                            hand_side=hand.side,
                            hand_track_id=hand_id,
                            object_instance_id=mask.instance_id,
                            object_label=mask.label,
                            contact_state=ContactState.CONTACT,
                            contact_score=float(score),
                            hand_bbox=hand_box,
                            object_bbox=_mask_bbox(mask),
                        )
                        frame.interactions.append(interaction)
                        candidates.append((score, hand, mask, hand_box))
                candidates_by_hand[hand_id] = candidates

            for hand_id, candidates in candidates_by_hand.items():
                if not candidates:
                    continue
                score, hand, mask, _ = max(candidates, key=lambda item: item[0])
                frame.active_objects.append(
                    ActiveObject(
                        object_id=mask.instance_id,
                        label=mask.label,
                        bbox=_mask_bbox(mask),
                        hand_track_id=hand_id,
                        contact_score=float(score),
                    )
                )

        final_frame = clip.frames[-1]
        for (_hand_id, _object_id), span in open_segments.items():
            start_frame, start_sec, label, _, side = span
            clip.action_segments.append(
                ActionSegment(
                    start_sec=start_sec,
                    end_sec=final_frame.timestamp,
                    start_frame=start_frame,
                    end_frame=final_frame.frame_id,
                    fps=clip.video_meta.sampled_fps or clip.video_meta.fps,
                    verb="contact",
                    noun=label,
                    text=f"{side} hand contacts {label}",
                )
            )
        clip.provenance["hand_object"] = {
            "contact_threshold": self.config.contact_threshold,
            "contact_frames": sum(bool(frame.interactions) for frame in clip.frames),
            "contact_segments": len(clip.action_segments),
        }
        return clip

    def close(self) -> None:
        return None
