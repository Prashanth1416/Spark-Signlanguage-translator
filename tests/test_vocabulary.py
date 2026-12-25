"""Automated tests for config/vocabulary.json in D:\\SPARK-integration."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VOCAB_PATH = ROOT / "config" / "vocabulary.json"


class TestVocabulary(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(VOCAB_PATH, "r", encoding="utf-8") as f:
            cls.vocab = json.load(f)
        cls.signs = cls.vocab["signs"]

    def test_count_and_uniqueness(self):
        self.assertGreaterEqual(len(self.signs), 30)
        self.assertLessEqual(len(self.signs), 50)
        ids = [s["id"] for s in self.signs]
        labels = [s["label"] for s in self.signs]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(len(labels), len(set(labels)))
        self.assertEqual(len([l.lower() for l in labels]), len(set(l.lower() for l in labels)))

    def test_schema_fields(self):
        required = {
            "id", "label", "display_name", "type", "category",
            "description", "aliases", "avatar_animation_id", "verification_status",
        }
        for s in self.signs:
            self.assertTrue(required.issubset(s.keys()))
            self.assertIn(s["type"], ("static", "dynamic"))
            self.assertEqual(s["label"], s["label"].upper())
            self.assertIsInstance(s["aliases"], list)
            self.assertEqual(s["verification_status"], "pending_isl_reference")


if __name__ == "__main__":
    unittest.main()
