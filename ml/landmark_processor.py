"""
SPARK — Shared Two-Hand Landmark Processor (D:\\SPARK-integration)
==================================================================
FEATURE_SPEC_VERSION: "norm_v1_126"

COMPATIBILITY WARNING:
  This normalized feature vector MUST NOT be passed to the legacy raw-coordinate
  model pipeline (`app.py` / `app_phase1.py` -> `models/twohand_mlp.h5`).
  Keep this module separate until a new model is trained on `norm_v1_126` data.

Supports BOTH MediaPipe APIs present in this repository:
  1. MediaPipe Tasks API (`HandLandmarker` used in `app.py` & `app_phase1.py`):
     - `result.hand_landmarks` (list of list[NormalizedLandmark])
     - `result.handedness` (list of list[Category] with `.category_name`)
  2. MediaPipe legacy Solutions API (`mp.solutions.hands` used in `src/*.py`):
     - `result.multi_hand_landmarks` (list of NormalizedLandmarkList with `.landmark`)
     - `result.multi_handedness` (list of ClassificationList with `.classification[0].label`)

Vector layout (`np.float32`, shape=`(126,)`):
  - Indices   0..62 : Left hand  (21 landmarks * 3 coords: x, y, z)
  - Indices  63..125: Right hand (21 landmarks * 3 coords: x, y, z)
  - Missing hand slot is zero-padded (63 zeros).

Normalization:
  - Both hands present: origin = midpoint(wrist_L, wrist_R);
    scale = mean(palm_size_L, palm_size_R) where palm_size = ||lm[9] - lm[0]||_2.
    Preserves inter-hand relative distance & orientation while being
    translation- and scale-invariant.
  - One hand present: origin = wrist; scale = palm_size.
  - No hands present: returns 126 zeros.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

FEATURE_SPEC_VERSION = "norm_v1_126"
NUM_LANDMARKS = 21
COORDS_PER_LANDMARK = 3
HAND_FEATURES = NUM_LANDMARKS * COORDS_PER_LANDMARK  # 63
FEATURE_DIM = HAND_FEATURES * 2  # 126

WRIST_IDX = 0
MIDDLE_MCP_IDX = 9
MIN_PALM_SCALE = 1e-6


@dataclass(frozen=True)
class ProcessedLandmarks:
    """Validated 126-D normalized feature vector with slot metadata."""

    features: np.ndarray
    has_left: bool
    has_right: bool
    spec_version: str = FEATURE_SPEC_VERSION


def _extract_hand_array(hand_landmarks: Any) -> np.ndarray:
    """Convert either a Tasks hand list or a Solutions NormalizedLandmarkList to (21, 3)."""
    raw_lms = getattr(hand_landmarks, "landmark", hand_landmarks)
    if raw_lms is None:
        raise ValueError("Hand landmarks object is None.")

    coords: List[Tuple[float, float, float]] = []
    for lm in raw_lms:
        if hasattr(lm, "x") and hasattr(lm, "y") and hasattr(lm, "z"):
            x, y, z = float(lm.x), float(lm.y), float(lm.z)
        elif isinstance(lm, Sequence) and len(lm) == 3:
            x, y, z = float(lm[0]), float(lm[1]), float(lm[2])
        else:
            raise ValueError(f"Invalid landmark entry: {lm!r}")
        coords.append((x, y, z))

    if len(coords) != NUM_LANDMARKS:
        raise ValueError(
            f"Expected {NUM_LANDMARKS} landmarks per hand, got {len(coords)}."
        )

    arr = np.asarray(coords, dtype=np.float32)
    if arr.shape != (NUM_LANDMARKS, COORDS_PER_LANDMARK):
        raise ValueError(f"Invalid hand array shape: {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Hand landmarks contain non-finite values (NaN or Inf).")
    return arr


def _extract_handedness_label(entry: Any) -> Optional[str]:
    """Extract 'Left' or 'Right' from Tasks Category list, Solutions ClassificationList, or str."""
    if entry is None:
        return None
    if isinstance(entry, str):
        norm = entry.strip().capitalize()
        return norm if norm in ("Left", "Right") else None

    # Legacy Solutions API: entry.classification[0].label
    classifications = getattr(entry, "classification", None)
    if classifications and len(classifications) > 0:
        label = str(getattr(classifications[0], "label", "")).strip().capitalize()
        return label if label in ("Left", "Right") else None

    # Modern Tasks API: entry is list[Category] where Category has .category_name
    if isinstance(entry, Sequence) and len(entry) > 0:
        first = entry[0]
        raw_name = getattr(first, "category_name", None) or getattr(first, "label", None)
        if raw_name is not None:
            norm = str(raw_name).strip().capitalize()
            return norm if norm in ("Left", "Right") else None

    # Single Category object
    raw_name = getattr(entry, "category_name", None)
    if raw_name is not None:
        norm = str(raw_name).strip().capitalize()
        return norm if norm in ("Left", "Right") else None

    return None


def _palm_scale(hand_arr: np.ndarray) -> float:
    scale = float(np.linalg.norm(hand_arr[MIDDLE_MCP_IDX] - hand_arr[WRIST_IDX]))
    if not np.isfinite(scale) or scale < MIN_PALM_SCALE:
        raise ValueError(
            f"Degenerate palm scale ({scale}); cannot normalize safely."
        )
    return scale


def assign_hand_slots(
    hand_landmarks_list: Optional[Sequence[Any]],
    handedness_list: Optional[Sequence[Any]] = None,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Assign up to 2 hands into (left_hand, right_hand) slots using handedness.

    Falls back to wrist-X sorting only when handedness is absent or collides.
    """
    if not hand_landmarks_list:
        return None, None
    if len(hand_landmarks_list) > 2:
        raise ValueError(f"Expected at most 2 hands, got {len(hand_landmarks_list)}.")

    hands = [_extract_hand_array(h) for h in hand_landmarks_list]
    if handedness_list is not None:
        if len(handedness_list) != len(hands):
            raise ValueError("handedness length must match hand_landmarks length.")
        labels = [_extract_handedness_label(entry) for entry in handedness_list]
    else:
        labels = [None] * len(hands)

    if len(hands) == 1:
        if labels[0] == "Right":
            return None, hands[0]
        return hands[0], None

    if set(labels) == {"Left", "Right"}:
        left_hand = next(h for h, l in zip(hands, labels) if l == "Left")
        right_hand = next(h for h, l in zip(hands, labels) if l == "Right")
        return left_hand, right_hand

    sorted_hands = sorted(hands, key=lambda arr: float(arr[WRIST_IDX, 0]))
    return sorted_hands[0], sorted_hands[1]


def process_landmarks(
    hand_landmarks_list: Optional[Sequence[Any]],
    handedness_list: Optional[Sequence[Any]] = None,
) -> ProcessedLandmarks:
    """Convert up to two hands into a validated 126-D normalized float32 vector."""
    left_hand, right_hand = assign_hand_slots(hand_landmarks_list, handedness_list)
    features = np.zeros(FEATURE_DIM, dtype=np.float32)

    if left_hand is not None and right_hand is not None:
        origin = 0.5 * (left_hand[WRIST_IDX] + right_hand[WRIST_IDX])
        scale = 0.5 * (_palm_scale(left_hand) + _palm_scale(right_hand))
        features[:HAND_FEATURES] = ((left_hand - origin) / scale).reshape(-1)
        features[HAND_FEATURES:] = ((right_hand - origin) / scale).reshape(-1)
    elif left_hand is not None:
        origin = left_hand[WRIST_IDX]
        scale = _palm_scale(left_hand)
        features[:HAND_FEATURES] = ((left_hand - origin) / scale).reshape(-1)
    elif right_hand is not None:
        origin = right_hand[WRIST_IDX]
        scale = _palm_scale(right_hand)
        features[HAND_FEATURES:] = ((right_hand - origin) / scale).reshape(-1)

    if features.shape != (FEATURE_DIM,):
        raise ValueError(f"Output feature vector has invalid shape: {features.shape}")
    if not np.all(np.isfinite(features)):
        raise ValueError("Output feature vector contains non-finite values.")

    return ProcessedLandmarks(
        features=features,
        has_left=left_hand is not None,
        has_right=right_hand is not None,
    )


def process_mediapipe_result(mp_result: Any) -> ProcessedLandmarks:
    """Accept either a MediaPipe Tasks `HandLandmarkerResult` or a legacy Solutions result."""
    if hasattr(mp_result, "hand_landmarks"):
        return process_landmarks(
            getattr(mp_result, "hand_landmarks", None),
            getattr(mp_result, "handedness", None),
        )
    return process_landmarks(
        getattr(mp_result, "multi_hand_landmarks", None),
        getattr(mp_result, "multi_handedness", None),
    )
