"""Offline automated tests for Phase 3B endpoints, services, and frontend contract.

No live network calls to Google Translate or gTTS are made in this test suite.
"""

from __future__ import annotations

import base64
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from fastapi.testclient import TestClient

from backend.config import Settings
from backend.main import create_app
from backend.services.image_utils import (
    ImagePayloadTooLargeError,
    InvalidImageError,
    decode_frame_to_rgb,
)
from backend.services.inference_service import (
    FeatureSchemaError,
    InferenceService,
    LegacyRawMLPAdapter,
    NormalizedMLPAdapter,
)
from backend.services.landmark_service import LandmarkServiceError
from backend.services.translation import (
    GOOGLE_TRANSLATE_URL,
    TranslationProviderError,
    TranslationService,
    translate_google_http,
)
from backend.services.tts_service import TTSService
from ml.landmark_processor import FEATURE_SPEC_VERSION, NUM_LANDMARKS, process_mediapipe_result


def _make_jpeg_data_url(width: int = 64, height: int = 48, fmt: str = ".jpg") -> str:
    img = np.zeros((height, width, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(fmt, img)
    assert ok
    mime = "image/jpeg" if fmt == ".jpg" else "image/png"
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _make_hand_lms(offset_x: float = 0.2):
    lms = []
    for i in range(NUM_LANDMARKS):
        if i == 0:
            x, y, z = 0.0, 0.0, 0.0
        elif i == 9:
            x, y, z = 0.0, 0.1, 0.0
        else:
            x, y, z = 0.01 * (i % 5), 0.02 * (i // 5), 0.005 * i
        lms.append(SimpleNamespace(x=x + offset_x, y=y + 0.3, z=z))
    return lms


def _make_tasks_result(labels: list[str]):
    return SimpleNamespace(
        hand_landmarks=[_make_hand_lms(0.2 + i * 0.4) for i in range(len(labels))],
        handedness=[[SimpleNamespace(category_name=lbl)] for lbl in labels],
    )


class _FakeLandmarkService:
    def __init__(self, result_factory=None, fail_init: bool = False):
        self._result_factory = result_factory or (lambda: _make_tasks_result([]))
        self._fail_init = fail_init
        self._initialized = False
        self.init_calls = 0
        self.detect_calls = 0
        self.close_calls = 0
        self._last_ts = 0
        self.timestamps: list[int] = []
        self._lock = threading.Lock()

    @property
    def is_initialized(self) -> bool:
        return self._initialized

    def initialize(self) -> None:
        with self._lock:
            self.init_calls += 1
            if self._fail_init:
                raise LandmarkServiceError("HandLandmarker model asset not found.")
            self._initialized = True

    def detect_rgb_frame(self, rgb_frame: np.ndarray, timestamp_ms=None):
        with self._lock:
            if not self._initialized:
                raise LandmarkServiceError("Not initialized.")
            self.detect_calls += 1
            ts = int(timestamp_ms) if timestamp_ms is not None else self._last_ts + 1
            if ts <= self._last_ts:
                ts = self._last_ts + 1
            self._last_ts = ts
            self.timestamps.append(ts)
            return self._result_factory()

    def extract_normalized_features(self, mp_result):
        return process_mediapipe_result(mp_result)

    def close(self) -> None:
        with self._lock:
            self.close_calls += 1
            self._initialized = False


class TestImageUtils(unittest.TestCase):
    def test_valid_jpeg_and_png_data_urls_and_raw_base64(self):
        jpg_url = _make_jpeg_data_url(80, 60, ".jpg")
        rgb, (w, h) = decode_frame_to_rgb(jpg_url)
        self.assertEqual((w, h), (80, 60))
        self.assertEqual(rgb.shape, (60, 80, 3))
        self.assertEqual(rgb.dtype, np.uint8)

        png_url = _make_jpeg_data_url(32, 24, ".png")
        rgb_png, dims_png = decode_frame_to_rgb(png_url)
        self.assertEqual(dims_png, (32, 24))
        self.assertEqual(rgb_png.shape, (24, 32, 3))

        raw_b64 = jpg_url.split(",", 1)[1]
        _, dims_raw = decode_frame_to_rgb(raw_b64)
        self.assertEqual(dims_raw, (80, 60))

    def test_rejects_malformed_and_oversized_images(self):
        with self.assertRaises(InvalidImageError):
            decode_frame_to_rgb("   ")
        with self.assertRaises(InvalidImageError):
            decode_frame_to_rgb("data:image/jpeg;base64")  # missing comma
        with self.assertRaises(InvalidImageError):
            decode_frame_to_rgb("data:image/gif;base64,R0lGODlhAQABAAAAACw=")
        with self.assertRaises(InvalidImageError):
            decode_frame_to_rgb("data:image/jpeg;base64,!!!not-base64!!!")
        with self.assertRaises(InvalidImageError):
            decode_frame_to_rgb("data:image/jpeg;base64," + base64.b64encode(b"not-an-image").decode())

        jpg_url = _make_jpeg_data_url(120, 80)
        with self.assertRaises(ImagePayloadTooLargeError):
            decode_frame_to_rgb(jpg_url, max_payload_chars=20)
        with self.assertRaises(ImagePayloadTooLargeError):
            decode_frame_to_rgb(jpg_url, max_image_bytes=20)
        with self.assertRaises(InvalidImageError):
            decode_frame_to_rgb(jpg_url, max_width=64, max_height=64)


class TestPhase3BEndpoints(unittest.TestCase):
    def _build_client(self, *, tx_fn=None, tts_fn=None, lm_service=None, inf_service=None, settings=None):
        cfg = settings or Settings(init_mediapipe_on_startup=False, init_legacy_model_on_startup=False)
        tx = TranslationService(supported_languages=cfg.languages, translator_fn=tx_fn)
        tts = TTSService(
            supported_languages=cfg.tts_languages,
            timeout_seconds=cfg.provider_timeout_seconds,
            synthesizer_fn=tts_fn,
        )
        lm = lm_service or _FakeLandmarkService()
        inf = inf_service or InferenceService(
            legacy_adapter=LegacyRawMLPAdapter(cfg.legacy_mlp_path, cfg.legacy_labels_path),
            normalized_adapter=NormalizedMLPAdapter(cfg.normalized_mlp_path, cfg.normalized_labels_path),
        )
        app = create_app(
            cfg,
            translation_service=tx,
            tts_service=tts,
            landmark_service=lm,
            inference_service=inf,
        )
        return TestClient(app), lm, inf

    def test_languages_exposes_tts_unsupported_punjabi(self):
        client, _, _ = self._build_client()
        with client:
            resp = client.get("/api/languages")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertIn("pa", data["languages"])
        self.assertIn("pa", data["tts_unsupported"])

    def test_translate_success_skip_punjabi_and_errors(self):
        seen = []

        def fake_tx(text, src, tgt):
            seen.append((text, src, tgt))
            if text == "BOOM":
                raise RuntimeError("provider down")
            if text == "SLOW":
                raise TimeoutError("timed out")
            return f"{tgt}:{text}"

        client, _, _ = self._build_client(tx_fn=fake_tx)
        with client:
            ok = client.post("/api/translate", json={"text": "Hello", "lang": "ta"})
            self.assertEqual(ok.status_code, 200)
            self.assertEqual(ok.json()["translated"], "ta:Hello")
            self.assertFalse(ok.json()["skipped"])

            # Punjabi translation IS supported
            pa = client.post("/api/translate", json={"text": "Hello", "lang": "pa"})
            self.assertEqual(pa.status_code, 200)
            self.assertEqual(pa.json()["translated"], "pa:Hello")

            # Empty / same language skipped
            empty = client.post("/api/translate", json={"text": "   ", "lang": "ta"})
            self.assertEqual(empty.status_code, 200)
            self.assertTrue(empty.json()["skipped"])
            same = client.post("/api/translate", json={"text": "Hello", "lang": "en"})
            self.assertEqual(same.status_code, 200)
            self.assertTrue(same.json()["skipped"])

            # Unsupported language -> 400
            bad_lang = client.post("/api/translate", json={"text": "Hello", "lang": "xx"})
            self.assertEqual(bad_lang.status_code, 400)

            # Provider failure -> 502; timeout -> 504
            err = client.post("/api/translate", json={"text": "BOOM", "lang": "ta"})
            self.assertEqual(err.status_code, 502)
            timeout = client.post("/api/translate", json={"text": "SLOW", "lang": "ta"})
            self.assertEqual(timeout.status_code, 504)

    def test_speak_audio_bytes_punjabi_rejected_and_errors(self):
        fake_mp3 = b"ID3-fake-mp3-bytes"
        timeouts_seen = []

        def fake_tts(text, lang, timeout_s):
            timeouts_seen.append(timeout_s)
            if text == "EMPTY":
                return b""
            if text == "BOOM":
                raise RuntimeError("gTTS network error")
            if text == "SLOW":
                raise TimeoutError("gTTS timed out")
            return fake_mp3

        client, _, _ = self._build_client(tts_fn=fake_tts)
        with client:
            ok = client.post("/api/speak", json={"text": "Hello", "lang": "en"})
            self.assertEqual(ok.status_code, 200)
            self.assertEqual(ok.headers["content-type"], "audio/mpeg")
            self.assertEqual(ok.headers["cache-control"], "no-store")
            self.assertEqual(ok.content, fake_mp3)
            self.assertEqual(timeouts_seen, [10.0])

            # Punjabi TTS explicitly rejected (400)
            pa = client.post("/api/speak", json={"text": "Hello", "lang": "pa"})
            self.assertEqual(pa.status_code, 400)
            self.assertIn("gTTS", pa.json()["detail"])

            # Empty / "None" rejected (400)
            self.assertEqual(client.post("/api/speak", json={"text": "  ", "lang": "en"}).status_code, 400)
            self.assertEqual(client.post("/api/speak", json={"text": "None", "lang": "en"}).status_code, 400)

            # Empty audio / provider failure -> 502; timeout -> 504
            self.assertEqual(client.post("/api/speak", json={"text": "EMPTY", "lang": "en"}).status_code, 502)
            self.assertEqual(client.post("/api/speak", json={"text": "BOOM", "lang": "en"}).status_code, 502)
            self.assertEqual(client.post("/api/speak", json={"text": "SLOW", "lang": "en"}).status_code, 504)

    def test_predict_no_hands_one_hand_two_hands_and_no_echo(self):
        frame = _make_jpeg_data_url(64, 48)
        state = {"labels": []}
        lm = _FakeLandmarkService(result_factory=lambda: _make_tasks_result(state["labels"]))
        client, lm_ref, inf_ref = self._build_client(lm_service=lm)

        with client:
            # 0 hands
            state["labels"] = []
            r0 = client.post("/api/predict", json={"frame": frame})
            self.assertEqual(r0.status_code, 200)
            d0 = r0.json()
            self.assertEqual(d0["status"], "no_hands")
            self.assertEqual(d0["hands_detected"], 0)
            self.assertNotIn("frame", d0)

            # 1 hand (Left) -> model_not_ready, NOT predicted
            state["labels"] = ["Left"]
            r1 = client.post("/api/predict", json={"frame": frame})
            self.assertEqual(r1.status_code, 200)
            d1 = r1.json()
            self.assertEqual(d1["status"], "model_not_ready")
            self.assertEqual(d1["gesture"], "None")
            self.assertEqual(d1["confidence"], 0.0)
            self.assertEqual(d1["hands_detected"], 1)
            self.assertTrue(d1["has_left"])
            self.assertFalse(d1["has_right"])
            self.assertEqual(d1["feature_spec_version"], FEATURE_SPEC_VERSION)
            self.assertNotIn("frame", d1)

            # 2 hands -> model_not_ready
            state["labels"] = ["Left", "Right"]
            r2 = client.post("/api/predict", json={"frame": frame})
            self.assertEqual(r2.status_code, 200)
            d2 = r2.json()
            self.assertEqual(d2["status"], "model_not_ready")
            self.assertEqual(d2["hands_detected"], 2)
            self.assertTrue(d2["has_left"] and d2["has_right"])

            # Lifecycle: initialized ONCE across 3 frames, legacy model never loaded/touched
            self.assertEqual(lm_ref.init_calls, 1)
            self.assertEqual(lm_ref.detect_calls, 3)
            self.assertFalse(inf_ref.legacy_adapter.is_loaded)

        self.assertEqual(lm_ref.close_calls, 1)

    def test_predict_validation_missing_model_and_schema_guard(self):
        frame = _make_jpeg_data_url(64, 48)

        # Invalid image payload -> 400
        client, _, _ = self._build_client()
        with client:
            self.assertEqual(
                client.post("/api/predict", json={"frame": "data:image/gif;base64,AAAA"}).status_code,
                400,
            )

        # Oversized payload -> 413
        small_cfg = Settings(max_frame_payload_chars=50)
        client_small, _, _ = self._build_client(settings=small_cfg)
        with client_small:
            self.assertEqual(
                client_small.post("/api/predict", json={"frame": frame}).status_code,
                413,
            )

        # Missing MediaPipe asset -> 503
        bad_lm = _FakeLandmarkService(fail_init=True)
        client_503, _, _ = self._build_client(lm_service=bad_lm)
        with client_503:
            self.assertEqual(
                client_503.post("/api/predict", json={"frame": frame}).status_code,
                503,
            )

        # FeatureSchemaError -> 409
        class _BadAdapter(NormalizedMLPAdapter):
            def predict(self, features, feature_spec_version):
                raise FeatureSchemaError("schema mismatch")

        bad_inf = InferenceService(
            legacy_adapter=LegacyRawMLPAdapter(Path("models/twohand_mlp.h5"), Path("models/twohand_label_classes.npy")),
            normalized_adapter=_BadAdapter(Path("models/none.h5"), Path("models/none.npy")),
        )
        lm_one = _FakeLandmarkService(result_factory=lambda: _make_tasks_result(["Right"]))
        client_409, _, _ = self._build_client(lm_service=lm_one, inf_service=bad_inf)
        with client_409:
            self.assertEqual(
                client_409.post("/api/predict", json={"frame": frame}).status_code,
                409,
            )

    def test_predict_concurrent_requests_keep_monotonic_timestamps(self):
        frame = _make_jpeg_data_url(64, 48)
        lm = _FakeLandmarkService(result_factory=lambda: _make_tasks_result(["Left"]))
        client, lm_ref, _ = self._build_client(lm_service=lm)

        with client:
            with ThreadPoolExecutor(max_workers=4) as pool:
                responses = list(
                    pool.map(lambda _: client.post("/api/predict", json={"frame": frame}), range(8))
                )

        self.assertTrue(all(r.status_code == 200 for r in responses))
        self.assertEqual(len(lm_ref.timestamps), 8)
        self.assertEqual(lm_ref.timestamps, sorted(set(lm_ref.timestamps)))

    def test_translator_page_contains_browser_audio_and_status_handling(self):
        client, _, _ = self._build_client()
        with client:
            resp = client.get("/translator")
        self.assertEqual(resp.status_code, 200)
        html = resp.text
        self.assertIn("URL.createObjectURL", html)
        self.assertIn("URL.revokeObjectURL", html)
        self.assertIn("audio.play()", html)
        self.assertIn("model_not_ready", html)
        self.assertIn("no_hands", html)


class TestTranslationTimeoutTransport(unittest.TestCase):
    def test_http_transport_passes_connect_read_timeout_and_parses_html(self):
        captured = {}

        class _FakeResponse:
            status_code = 200
            text = '<html><body><div class="result-container">வணக்கம்</div></body></html>'

            def close(self):
                captured["closed"] = True

        def fake_get(url, *, params, timeout):
            captured["url"] = url
            captured["params"] = params
            captured["timeout"] = timeout
            return _FakeResponse()

        svc = TranslationService(timeout_seconds=7.5, http_get=fake_get)
        result = svc.translate("Hello", target_lang="ta", source_lang="en")

        self.assertEqual(result.translated_text, "வணக்கம்")
        self.assertFalse(result.skipped)
        self.assertEqual(captured["url"], GOOGLE_TRANSLATE_URL)
        self.assertEqual(captured["params"], {"sl": "en", "tl": "ta", "q": "Hello"})
        self.assertEqual(captured["timeout"], (5.0, 7.5))
        self.assertTrue(captured["closed"])

    def test_http_transport_parses_primary_t0_selector_and_handles_errors(self):
        class _Resp:
            def __init__(self, status_code, text):
                self.status_code = status_code
                self.text = text

            def close(self):
                pass

        # Primary selector div.t0
        out = translate_google_http(
            "Hello",
            "en",
            "hi",
            http_get=lambda *a, **k: _Resp(200, '<div class="t0">नमस्ते</div>'),
        )
        self.assertEqual(out, "नमस्ते")

        # HTTP 429 -> TranslationProviderError
        with self.assertRaises(TranslationProviderError):
            translate_google_http("Hello", "en", "hi", http_get=lambda *a, **k: _Resp(429, ""))

        # HTTP 500 -> TranslationProviderError
        with self.assertRaises(TranslationProviderError):
            translate_google_http("Hello", "en", "hi", http_get=lambda *a, **k: _Resp(500, "err"))

        # Missing result element -> TranslationProviderError
        with self.assertRaises(TranslationProviderError):
            translate_google_http("Hello", "en", "hi", http_get=lambda *a, **k: _Resp(200, "<html></html>"))

    def test_api_translate_maps_requests_read_timeout_to_504_and_provider_error_to_502(self):
        import requests

        def timeout_get(url, *, params, timeout):
            raise requests.exceptions.ReadTimeout("read timed out")

        def fail_get(url, *, params, timeout):
            class _ErrResp:
                status_code = 429
                text = ""

                def close(self):
                    pass

            return _ErrResp()

        cfg = Settings(init_mediapipe_on_startup=False, init_legacy_model_on_startup=False)
        app_504 = create_app(cfg, translation_service=TranslationService(timeout_seconds=3.0, http_get=timeout_get))
        with TestClient(app_504) as c504:
            r504 = c504.post("/api/translate", json={"text": "Hello", "lang": "ta"})
            self.assertEqual(r504.status_code, 504)

        app_502 = create_app(cfg, translation_service=TranslationService(timeout_seconds=3.0, http_get=fail_get))
        with TestClient(app_502) as c502:
            r502 = c502.post("/api/translate", json={"text": "Hello", "lang": "ta"})
            self.assertEqual(r502.status_code, 502)


if __name__ == "__main__":
    unittest.main()
