"""Artifact integrity tests for D:\\SPARK-integration\\models."""

from __future__ import annotations

import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"


class TestModelArtifacts(unittest.TestCase):
    def test_hand_landmarker_task_exists_and_non_empty(self):
        task_path = MODELS_DIR / "hand_landmarker.task"
        self.assertTrue(task_path.is_file(), "models/hand_landmarker.task is missing")
        self.assertGreater(task_path.stat().st_size, 1_000_000)

    def test_mlp_model_and_labels_presence_check(self):
        mlp_path = MODELS_DIR / "twohand_mlp.h5"
        labels_path = MODELS_DIR / "twohand_label_classes.npy"
        if not mlp_path.is_file() or not labels_path.is_file():
            self.skipTest(
                "models/twohand_mlp.h5 and/or models/twohand_label_classes.npy "
                "are not present in D:\\SPARK-integration (excluded by .gitignore)."
            )
        self.assertGreater(mlp_path.stat().st_size, 0)
        self.assertGreater(labels_path.stat().st_size, 0)

    def test_tensorflow_load_smoke_test(self):
        try:
            import numpy as np
            import tensorflow as tf
        except ImportError:
            self.skipTest("TensorFlow is not installed in current Python environment.")

        mlp_path = MODELS_DIR / "twohand_mlp.h5"
        labels_path = MODELS_DIR / "twohand_label_classes.npy"
        if not mlp_path.is_file() or not labels_path.is_file():
            self.skipTest("MLP model/labels missing from D:\\SPARK-integration\\models.")

        labels = np.load(labels_path, allow_pickle=True)
        model = tf.keras.models.load_model(mlp_path, compile=False)
        self.assertEqual(model.input_shape, (None, 126))
        self.assertEqual(model.output_shape, (None, len(labels)))


if __name__ == "__main__":
    unittest.main()
