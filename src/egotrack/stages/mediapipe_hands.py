"""Real MediaPipe Hand Landmarker stage."""

from __future__ import annotations

import numpy as np

from ..config import MediaPipeConfig
from ..schema import ClipAnnotation, HandPose, HandSide
from .base import RunContext, Stage, StageError


class MediaPipeHandsStage(Stage):
    name = "mediapipe_hands"

    def __init__(self, config: MediaPipeConfig) -> None:
        self.config = config
        self._mp = None
        self._landmarker = None

    def _load(self) -> None:
        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision
        except ImportError as exc:
            raise StageError("MediaPipe is required: pip install 'egotrack[models]'") from exc
        if not self.config.model_path.is_file():
            raise StageError(f"MediaPipe model not found: {self.config.model_path}")
        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(self.config.model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=self.config.num_hands,
            min_hand_detection_confidence=self.config.min_detection_confidence,
            min_hand_presence_confidence=self.config.min_presence_confidence,
            min_tracking_confidence=self.config.min_tracking_confidence,
        )
        self._mp = mp
        self._landmarker = vision.HandLandmarker.create_from_options(options)

    def process(self, clip: ClipAnnotation, context: RunContext) -> ClipAnnotation:
        self._load()
        assert self._landmarker is not None and self._mp is not None
        import cv2

        for frame in clip.frames:
            image = context.frames.get(frame.frame_id)
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            height, width = image.shape[:2]
            mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
            result = self._landmarker.detect_for_video(mp_image, int(round(frame.timestamp * 1000)))
            for index, landmarks in enumerate(result.hand_landmarks):
                keypoints = np.asarray(
                    [[landmark.x * width, landmark.y * height, 1.0] for landmark in landmarks],
                    dtype=np.float64,
                )
                if keypoints.shape != (21, 3):
                    raise StageError(f"MediaPipe returned invalid keypoints at {frame.frame_id}")
                side = HandSide.UNKNOWN
                score = 1.0
                if result.handedness and index < len(result.handedness):
                    category = result.handedness[index][0]
                    side = HandSide.RIGHT if category.category_name == "Right" else HandSide.LEFT
                    score = float(category.score)
                frame.hands.append(
                    HandPose(
                        side=side,
                        keypoints_2d=keypoints,
                        score=score,
                    )
                )
        clip.provenance["mediapipe"] = {
            "model_path": str(self.config.model_path),
            "num_hands": self.config.num_hands,
        }
        return clip

    def close(self) -> None:
        landmarker = self._landmarker
        self._landmarker = None
        self._mp = None
        if landmarker is not None:
            close = getattr(landmarker, "close", None)
            if callable(close):
                close()
