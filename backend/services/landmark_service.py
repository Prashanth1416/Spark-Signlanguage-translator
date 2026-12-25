"""Isolated, thread-safe MediaPipe HandLandmarker service foundation.

Uses the modern MediaPipe Tasks API (``HandLandmarker``) against
``models/hand_landmarker.task`` with:
  - Lazy initialization (no heavy load on import or test startup).
  - Thread lock around ``detect_for_video``.
  - Strictly monotonically increasing integer millisecond timestamps (required by
    MediaPipe ``RunningMode.VIDEO``).
  - Normalized 126-D feature extraction via ``ml.landmark_processor``
    (``norm_v1_126``).

NOTE: Do NOT pass outputs of ``extract_normalized_features`` to the legacy
raw-coordinate MLP (``models/twohand_mlp.h5``).
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

from ml.landmark_processor import (
    FEATURE_SPEC_VERSION,
    ProcessedLandmarks,
    process_mediapipe_result,
)


class LandmarkServiceError(RuntimeError):
    """Raised when the landmark service cannot initialize or process a frame."""


class LandmarkService:
    """Thread-safe wrapper around MediaPipe HandLandmarker (Tasks API)."""

    feature_spec_version: str = FEATURE_SPEC_VERSION

    def __init__(
        self,
        model_asset_path: Path,
        *,
        num_hands: int = 2,
        min_hand_detection_confidence: float = 0.5,
        min_hand_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        self._model_asset_path = Path(model_asset_path)
        self._num_hands = num_hands
        self._min_hand_detection_confidence = min_hand_detection_confidence
        self._min_hand_presence_confidence = min_hand_presence_confidence
        self._min_tracking_confidence = min_tracking_confidence

        self._lock = threading.Lock()
        self._landmarker: Any = None
        self._last_timestamp_ms: int = 0

    @property
    def is_initialized(self) -> bool:
        return self._landmarker is not None

    @property
    def model_asset_exists(self) -> bool:
        return self._model_asset_path.is_file()

    def _next_timestamp_ms(self, candidate_ms: Optional[int] = None) -> int:
        now_ms = int(candidate_ms) if candidate_ms is not None else int(time.monotonic() * 1000)
        if now_ms <= self._last_timestamp_ms:
            now_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = now_ms
        return now_ms

    def initialize(self) -> None:
        """Initialize the MediaPipe HandLandmarker using the configured .task file."""
        with self._lock:
            if self._landmarker is not None:
                return
            if not self._model_asset_path.is_file():
                raise LandmarkServiceError(
                    f"HandLandmarker model asset not found: {self._model_asset_path}"
                )

            from mediapipe.tasks.python import BaseOptions, vision
            from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions

            options = HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(self._model_asset_path)),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=self._num_hands,
                min_hand_detection_confidence=self._min_hand_detection_confidence,
                min_hand_presence_confidence=self._min_hand_presence_confidence,
                min_tracking_confidence=self._min_tracking_confidence,
            )
            self._landmarker = HandLandmarker.create_from_options(options)

    def detect_rgb_frame(self, rgb_frame: np.ndarray, timestamp_ms: Optional[int] = None) -> Any:
        """Run HandLandmarker on an RGB uint8 HxWx3 numpy frame."""
        if not isinstance(rgb_frame, np.ndarray) or rgb_frame.ndim != 3 or rgb_frame.shape[2] != 3:
            raise ValueError("rgb_frame must be an HxWx3 numpy ndarray.")

        with self._lock:
            if self._landmarker is None:
                raise LandmarkServiceError("LandmarkService is not initialized.")

            from mediapipe import Image, ImageFormat

            mp_image = Image(image_format=ImageFormat.SRGB, data=np.ascontiguousarray(rgb_frame))
            ts = self._next_timestamp_ms(timestamp_ms)
            return self._landmarker.detect_for_video(mp_image, ts)

    def extract_normalized_features(self, mp_result: Any) -> ProcessedLandmarks:
        """Convert a MediaPipe result into a validated `norm_v1_126` feature vector."""
        return process_mediapipe_result(mp_result)

    def close(self) -> None:
        """Release underlying MediaPipe resources safely."""
        with self._lock:
            if self._landmarker is not None:
                try:
                    self._landmarker.close()
                finally:
                    self._landmarker = None
