"""Automated API and service-foundation tests for the SPARK FastAPI backend."""

from __future__ import annotations

import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from fastapi.testclient import TestClient

from backend.config import PROJECT_ROOT, get_settings
from backend.main import create_app
from backend.services.inference_service import (
    FEATURE_SPEC_LEGACY_RAW,
    FeatureSchemaError,
    InferenceService,
    LegacyRawMLPAdapter,
    ModelNotReadyError,
    NormalizedMLPAdapter,
)
from backend.services.landmark_service import LandmarkService, LandmarkServiceError
from backend.services.translation import TranslationService
from ml.landmark_processor import FEATURE_DIM, FEATURE_SPEC_VERSION


class TestFastAPIFoundation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_app(get_settings())
        cls.client_cm = TestClient(cls.app)
        cls.client = cls.client_cm.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.client_cm.__exit__(None, None, None)

    def test_health_endpoint_no_secrets_and_reports_isolation(self):
        resp = self.client.get("/api/health")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["active_feature_spec"], FEATURE_SPEC_VERSION)
        self.assertFalse(data["mediapipe_initialized"])

        # Ensure no secret-like keys or raw filesystem paths are exposed
        raw_text = resp.text.lower()
        for forbidden in ("secret", "password", "123456", "d:\\", "d:/"):
            self.assertNotIn(forbidden, raw_text)

        self.assertTrue(data["artifacts"]["hand_landmarker_task"])
        self.assertTrue(data["artifacts"]["vocabulary_config"])
        self.assertTrue(data["artifacts"]["dictionary_data"])

        models_by_name = {m["name"]: m for m in data["models"]}
        self.assertIn("legacy_twohand_mlp", models_by_name)
        self.assertIn("normalized_twohand_mlp", models_by_name)
        self.assertEqual(
            models_by_name["legacy_twohand_mlp"]["feature_spec_version"],
            FEATURE_SPEC_LEGACY_RAW,
        )
        self.assertEqual(
            models_by_name["normalized_twohand_mlp"]["feature_spec_version"],
            FEATURE_SPEC_VERSION,
        )
        self.assertEqual(
            models_by_name["normalized_twohand_mlp"]["status"],
            "model_not_ready",
        )

    def test_languages_endpoint(self):
        resp = self.client.get("/api/languages")
        self.assertEqual(resp.status_code, 200)
        langs = resp.json()["languages"]
        self.assertEqual(len(langs), 10)
        self.assertEqual(langs["en"], "English")
        self.assertEqual(langs["ta"], "Tamil")
        self.assertEqual(langs["hi"], "Hindi")

    def test_vocabulary_endpoint(self):
        resp = self.client.get("/api/vocabulary")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["language"], "ISL")
        self.assertEqual(data["count"], 40)
        self.assertEqual(len(data["signs"]), 40)
        self.assertEqual(data["signs"][0]["verification_status"], "pending_isl_reference")

    def test_dictionary_endpoint(self):
        resp = self.client.get("/api/dictionary")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertIn("greetings", data)
        self.assertIn("common", data)

    def test_public_html_pages_render_with_static_urls(self):
        for route in ("/", "/translator", "/about", "/dictionary", "/learn"):
            with self.subTest(route=route):
                resp = self.client.get(route)
                self.assertEqual(resp.status_code, 200)
                self.assertIn("text/html", resp.headers.get("content-type", ""))
                self.assertIn("/static/", resp.text)
                self.assertNotIn("url_for(", resp.text)

    def test_static_asset_serving(self):
        resp = self.client.get("/static/images/spark-logo.png")
        self.assertEqual(resp.status_code, 200)
        self.assertGreater(len(resp.content), 0)

    def test_cors_allows_configured_origin_and_blocks_unknown(self):
        ok_resp = self.client.options(
            "/api/health",
            headers={
                "Origin": "http://127.0.0.1:8000",
                "Access-Control-Request-Method": "GET",
            },
        )
        self.assertEqual(
            ok_resp.headers.get("access-control-allow-origin"),
            "http://127.0.0.1:8000",
        )

        bad_resp = self.client.options(
            "/api/health",
            headers={
                "Origin": "https://untrusted.example.com",
                "Access-Control-Request-Method": "GET",
            },
        )
        self.assertIsNone(bad_resp.headers.get("access-control-allow-origin"))


class TestIsolatedServices(unittest.TestCase):
    def test_translation_service_isolated_and_validated(self):
        calls = []

        def fake_translate(text: str, source: str, target: str) -> str:
            calls.append((text, source, target))
            return f"[{target}]{text}"

        svc = TranslationService(translator_fn=fake_translate)

        # Same language skips backend
        same = svc.translate("Hello", target_lang="en")
        self.assertTrue(same.skipped)
        self.assertEqual(same.translated_text, "Hello")
        self.assertEqual(calls, [])

        # Empty text skips backend
        empty = svc.translate("   ", target_lang="ta")
        self.assertTrue(empty.skipped)
        self.assertEqual(calls, [])

        # Supported target invokes backend
        ok = svc.translate("Hello", target_lang="ta")
        self.assertFalse(ok.skipped)
        self.assertEqual(ok.translated_text, "[ta]Hello")
        self.assertEqual(calls, [("Hello", "en", "ta")])

        # Unsupported language raises ValueError
        with self.assertRaises(ValueError):
            svc.translate("Hello", target_lang="xx")

    def test_landmark_service_monotonic_timestamps_and_not_initialized_guard(self):
        svc = LandmarkService(PROJECT_ROOT / "models" / "hand_landmarker.task")
        self.assertTrue(svc.model_asset_exists)
        self.assertFalse(svc.is_initialized)

        t1 = svc._next_timestamp_ms(100)
        t2 = svc._next_timestamp_ms(100)
        t3 = svc._next_timestamp_ms(50)
        self.assertGreater(t2, t1)
        self.assertGreater(t3, t2)

        with self.assertRaises(LandmarkServiceError):
            svc.detect_rgb_frame(np.zeros((10, 10, 3), dtype=np.uint8))

        empty_result = SimpleNamespace(hand_landmarks=[], handedness=[])
        processed = svc.extract_normalized_features(empty_result)
        self.assertEqual(processed.spec_version, FEATURE_SPEC_VERSION)
        self.assertEqual(processed.features.shape, (FEATURE_DIM,))

    def test_inference_service_strict_feature_schema_isolation(self):
        legacy = LegacyRawMLPAdapter(
            PROJECT_ROOT / "models" / "twohand_mlp.h5",
            PROJECT_ROOT / "models" / "twohand_label_classes.npy",
        )
        normalized = NormalizedMLPAdapter(
            Path("models/does_not_exist_norm.h5"),
            Path("models/does_not_exist_labels.npy"),
        )
        svc = InferenceService(legacy_adapter=legacy, normalized_adapter=normalized)
        vec = np.zeros(FEATURE_DIM, dtype=np.float32)

        # CRITICAL: norm_v1_126 MUST be rejected by legacy raw-coordinate model
        with self.assertRaises(FeatureSchemaError):
            svc.predict("legacy_twohand_mlp", vec, FEATURE_SPEC_VERSION)

        # raw_legacy_v0 MUST be rejected by normalized model
        with self.assertRaises(FeatureSchemaError):
            svc.predict("normalized_twohand_mlp", vec, FEATURE_SPEC_LEGACY_RAW)

        # Valid schema on unloaded legacy model raises ModelNotReadyError
        with self.assertRaises(ModelNotReadyError):
            svc.predict("legacy_twohand_mlp", vec, FEATURE_SPEC_LEGACY_RAW)

        # Valid schema on untrained normalized model raises ModelNotReadyError
        with self.assertRaises(ModelNotReadyError):
            svc.predict("normalized_twohand_mlp", vec, FEATURE_SPEC_VERSION)

        # Wrong shape and NaN rejected
        with self.assertRaises(FeatureSchemaError):
            svc.predict("legacy_twohand_mlp", np.zeros(63, dtype=np.float32), FEATURE_SPEC_LEGACY_RAW)
        bad = np.zeros(FEATURE_DIM, dtype=np.float32)
        bad[0] = np.nan
        with self.assertRaises(FeatureSchemaError):
            svc.predict("normalized_twohand_mlp", bad, FEATURE_SPEC_VERSION)


if __name__ == "__main__":
    unittest.main()
