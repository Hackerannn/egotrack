"""Stabilize MediaPipe handedness over time."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from ..schema import ClipAnnotation, HandPose, HandSide
from .base import RunContext, Stage


@dataclass
class _Track:
    index: int
    last_frame: int
    last_center: np.ndarray
    hands: list[HandPose] = field(default_factory=list)
    raw_sides: list[HandSide] = field(default_factory=list)
    centers: list[np.ndarray] = field(default_factory=list)
    side: HandSide = HandSide.UNKNOWN
    track_id: str | None = None


def _wrist(hand: HandPose) -> np.ndarray:
    return hand.kp2d_array()[0, :2]


class HandIdentityStage(Stage):
    name = "hand_identity"

    def process(self, clip: ClipAnnotation, context: RunContext) -> ClipAnnotation:
        diagonal = float(np.hypot(clip.video_meta.width, clip.video_meta.height))
        tracks: list[_Track] = []
        next_index = 0

        for frame in clip.frames:
            unmatched_tracks = set(range(len(tracks)))
            unmatched_hands = set(range(len(frame.hands)))
            pairs: list[tuple[float, int, int]] = []
            for hand_index, hand in enumerate(frame.hands):
                center = _wrist(hand)
                for track_index in unmatched_tracks:
                    track = tracks[track_index]
                    if frame.frame_id - track.last_frame > 3:
                        continue
                    distance = float(
                        np.linalg.norm(center - track.last_center) / max(diagonal, 1.0)
                    )
                    pairs.append((distance, hand_index, track_index))
            for distance, hand_index, track_index in sorted(pairs):
                if distance > 0.22:
                    continue
                if hand_index not in unmatched_hands or track_index not in unmatched_tracks:
                    continue
                hand = frame.hands[hand_index]
                track = tracks[track_index]
                track.hands.append(hand)
                track.raw_sides.append(HandSide(hand.side))
                track.centers.append(_wrist(hand))
                track.last_center = _wrist(hand)
                track.last_frame = frame.frame_id
                unmatched_hands.remove(hand_index)
                unmatched_tracks.remove(track_index)

            for hand_index in sorted(unmatched_hands):
                hand = frame.hands[hand_index]
                track = _Track(
                    index=next_index,
                    last_frame=frame.frame_id,
                    last_center=_wrist(hand),
                    hands=[hand],
                    raw_sides=[HandSide(hand.side)],
                    centers=[_wrist(hand)],
                )
                next_index += 1
                tracks.append(track)

        active = [track for track in tracks if track.hands]
        for track in active:
            votes = Counter(side for side in track.raw_sides if side != HandSide.UNKNOWN)
            if votes:
                track.side = HandSide(votes.most_common(1)[0][0])
            else:
                mean_x = float(np.mean([center[0] for center in track.centers]))
                track.side = HandSide.LEFT if mean_x < clip.video_meta.width / 2 else HandSide.RIGHT

        if len(active) == 2 and active[0].side == active[1].side:
            ordered = sorted(
                active, key=lambda track: float(np.mean([c[0] for c in track.centers]))
            )
            ordered[0].side = HandSide.LEFT
            ordered[1].side = HandSide.RIGHT

        side_counts: Counter[HandSide] = Counter()
        for track in sorted(active, key=lambda item: item.index):
            side_counts[track.side] += 1
            suffix = "unknown" if track.side == HandSide.UNKNOWN else track.side.value
            track.track_id = f"hand_{suffix}_{side_counts[track.side]:02d}"
            for hand in track.hands:
                hand.side = track.side
                hand.track_id = track.track_id

        clip.provenance["hand_identity"] = {
            "track_count": len(active),
            "track_ids": [track.track_id for track in active],
        }
        return clip

    def close(self) -> None:
        return None
