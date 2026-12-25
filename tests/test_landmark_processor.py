"""Automated tests for ml.landmark_processor (both Tasks & Solutions APIs)."""

from __future__ import annotations

import math
import unittest
from types import SimpleNamespace

import numpy as np

from ml.landmark_processor import (
    FEATURE_DIM,
    FEATURE_SPEC_VERSION,
    HAND_FEATURES,
    NUM_LANDMARKS,
    process_landmarks,
    process_mediapipe_result,
)


def _make_lms(offset_x: float = 0.0, offset_y: float = 0.0, scale: float = 1.0):
    lms = []
    for i in range(NUM_LANDMARKS):
        if i == 0:
            x, y, z = 0.0, 0.0, 0.0
        elif i == 9:
            x, y, z = 0.0, 0.1 * scale, 0.0
        else:
            x = (0.01 * (i % 5)) * scale
            y = (0.02 * (i // 5)) * scale
            z = (0.005 * i) * scale
        lms.append(SimpleNamespace(x=x + offset_x, y=y + offset_y, z=z))
    return lms


def _make_solutions_hand(offset_x=0.0, offset_y=0.0, scale=1.0):
    return SimpleNamespace(landmark=_make_lms(offset_x, offset_y, scale))


def _make_solutions_handedness(label: str):
    return SimpleNamespace(classification=[SimpleNamespace(label=label)])


def _make_tasks_handedness(label: str):
    return [SimpleNamespace(category_name=label)]


class TestLandmarkProcessor(unittest.TestCase):
    def test_no_hands_returns_zeros(self):
        out = process_landmarks(None, None)
        self.assertEqual(out.features.shape, (FEATURE_DIM,))
        self.assertEqual(out.features.dtype, np.float32)
        self.assertFalse(out.has_left)
        self.assertFalse(out.has_right)
        self.assertTrue(np.all(out.features == 0.0))
        self.assertEqual(out.spec_version, FEATURE_SPEC_VERSION)

    def test_tasks_api_single_right_hand(self):
        tasks_result = SimpleNamespace(
            hand_landmarks=[_make_lms(0.7, 0.3)],
            handedness=[_make_tasks_handedness("Right")],
        )
        out = process_mediapipe_result(tasks_result)
        self.assertFalse(out.has_left)
        self.assertTrue(out.has_right)
        self.assertTrue(np.all(out.features[:HAND_FEATURES] == 0.0))
        np.testing.assert_allclose(out.features[HAND_FEATURES:HAND_FEATURES + 3], [0, 0, 0], atol=1e-6)

    def test_tasks_api_two_hands_crossed_order_preserved(self):
        tasks_result = SimpleNamespace(
            hand_landmarks=[_make_lms(0.2, 0.5), _make_lms(0.8, 0.5)],
            handedness=[_make_tasks_handedness("Right"), _make_tasks_handedness("Left")],
        )
        out = process_mediapipe_result(tasks_result)
        self.assertTrue(out.has_left and out.has_right)
        self.assertGreater(out.features[0], 0.0)
        self.assertLess(out.features[HAND_FEATURES], 0.0)

    def test_solutions_api_single_left_hand(self):
        sol_result = SimpleNamespace(
            multi_hand_landmarks=[_make_solutions_hand(0.2, 0.4)],
            multi_handedness=[_make_solutions_handedness("Left")],
        )
        out = process_mediapipe_result(sol_result)
        self.assertTrue(out.has_left)
        self.assertFalse(out.has_right)
        self.assertTrue(np.all(out.features[HAND_FEATURES:] == 0.0))

    def test_two_hand_translation_and_scale_invariance(self):
        out1 = process_landmarks(
            [_make_solutions_hand(0.2, 0.3, 1.0), _make_solutions_hand(0.6, 0.3, 1.0)],
            [_make_solutions_handedness("Left"), _make_solutions_handedness("Right")],
        )
        out2 = process_landmarks(
            [_make_solutions_hand(0.1, 0.1, 2.0), _make_solutions_hand(0.9, 0.1, 2.0)],
            [_make_solutions_handedness("Left"), _make_solutions_handedness("Right")],
        )
        np.testing.assert_allclose(out1.features, out2.features, atol=1e-5)

    def test_rejects_invalid_inputs(self):
        # Wrong landmark count
        with self.assertRaises(ValueError):
            process_landmarks([_make_lms()[:20]])
        # NaN value
        bad = _make_lms()
        bad[3].x = math.nan
        with self.assertRaises(ValueError):
            process_landmarks([bad])
        # Inf value
        bad_inf = _make_lms()
        bad_inf[4].y = math.inf
        with self.assertRaises(ValueError):
            process_landmarks([bad_inf])
        # Degenerate palm scale
        flat = [SimpleNamespace(x=0.5, y=0.5, z=0.0)] * NUM_LANDMARKS
        with self.assertRaises(ValueError):
            process_landmarks([flat])
        # > 2 hands
        with self.assertRaises(ValueError):
            process_landmarks([_make_lms(), _make_lms(), _make_lms()])
        # Mismatched handedness length
        with self.assertRaises(ValueError):
            process_landmarks([_make_lms(), _make_lms()], [_make_tasks_handedness("Left")])


if __name__ == "__main__":
    unittest.main()
