"""Centralized, environment-driven configuration for the SPARK FastAPI backend.

All filesystem paths are derived relative to the repository root so the backend
runs consistently regardless of the current working directory. No secrets are
hardcoded or exposed by health endpoints.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Tuple

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

SUPPORTED_LANGUAGES: Dict[str, str] = {
    "en": "English",
    "ta": "Tamil",
    "hi": "Hindi",
    "te": "Telugu",
    "ml": "Malayalam",
    "kn": "Kannada",
    "mr": "Marathi",
    "gu": "Gujarati",
    "bn": "Bengali",
    "pa": "Punjabi",
}

# Verified against gTTS 2.5.1 `gtts.lang.tts_langs()`:
# 'pa' (Punjabi) is NOT supported by gTTS 2.5.1, while translation supports it.
TTS_SUPPORTED_LANGUAGES: Dict[str, str] = {
    code: name for code, name in SUPPORTED_LANGUAGES.items() if code != "pa"
}

DEFAULT_CORS_ORIGINS: Tuple[str, ...] = (
    "http://127.0.0.1:8000",
    "http://localhost:8000",
    "http://127.0.0.1:5000",
    "http://localhost:5000",
)


def _parse_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in ("1", "true", "yes", "on")


def _parse_cors_origins(value: str | None) -> Tuple[str, ...]:
    if not value or not value.strip():
        return DEFAULT_CORS_ORIGINS
    origins = tuple(item.strip() for item in value.split(",") if item.strip())
    return origins or DEFAULT_CORS_ORIGINS


@dataclass(frozen=True)
class Settings:
    """Immutable runtime settings for the SPARK FastAPI backend."""

    app_name: str = "SPARK Sign Language Translator API"
    app_version: str = "0.3.0-foundation"
    env: str = field(default_factory=lambda: os.environ.get("SPARK_ENV", "development").strip().lower())
    host: str = field(default_factory=lambda: os.environ.get("SPARK_HOST", "127.0.0.1").strip())
    port: int = field(default_factory=lambda: int(os.environ.get("SPARK_PORT", "8000")))
    cors_origins: Tuple[str, ...] = field(
        default_factory=lambda: _parse_cors_origins(os.environ.get("SPARK_CORS_ORIGINS"))
    )

    # Project-root-relative paths
    templates_dir: Path = PROJECT_ROOT / "templates"
    static_dir: Path = PROJECT_ROOT / "static"
    config_dir: Path = PROJECT_ROOT / "config"
    dictionary_dir: Path = PROJECT_ROOT / "dictionary"
    models_dir: Path = PROJECT_ROOT / "models"

    vocabulary_path: Path = PROJECT_ROOT / "config" / "vocabulary.json"
    dictionary_path: Path = PROJECT_ROOT / "dictionary" / "signs.json"
    hand_landmarker_task_path: Path = PROJECT_ROOT / "models" / "hand_landmarker.task"
    legacy_mlp_path: Path = PROJECT_ROOT / "models" / "twohand_mlp.h5"
    legacy_labels_path: Path = PROJECT_ROOT / "models" / "twohand_label_classes.npy"

    # Future normalized model artifact locations (not yet trained)
    normalized_mlp_path: Path = PROJECT_ROOT / "models" / "twohand_mlp_norm_v1.h5"
    normalized_labels_path: Path = PROJECT_ROOT / "models" / "twohand_label_classes_norm_v1.npy"

    # Safe foundation defaults: do not eagerly initialize heavy runtimes unless enabled
    init_mediapipe_on_startup: bool = field(
        default_factory=lambda: _parse_bool(os.environ.get("SPARK_INIT_MEDIAPIPE"), default=False)
    )
    init_legacy_model_on_startup: bool = field(
        default_factory=lambda: _parse_bool(os.environ.get("SPARK_INIT_LEGACY_MODEL"), default=False)
    )

    # Configurable image validation limits (Phase 3B)
    max_frame_payload_chars: int = field(
        default_factory=lambda: int(os.environ.get("SPARK_MAX_FRAME_CHARS", "2000000"))
    )
    max_image_bytes: int = field(
        default_factory=lambda: int(os.environ.get("SPARK_MAX_IMAGE_BYTES", "1500000"))
    )
    max_image_width: int = field(
        default_factory=lambda: int(os.environ.get("SPARK_MAX_IMAGE_WIDTH", "1920"))
    )
    max_image_height: int = field(
        default_factory=lambda: int(os.environ.get("SPARK_MAX_IMAGE_HEIGHT", "1080"))
    )

    # Provider timeout (applied natively to gTTS; see TranslationService docstring)
    provider_timeout_seconds: float = field(
        default_factory=lambda: float(os.environ.get("SPARK_PROVIDER_TIMEOUT", "10.0"))
    )

    # Supported language maps
    languages: Dict[str, str] = field(default_factory=lambda: dict(SUPPORTED_LANGUAGES))
    tts_languages: Dict[str, str] = field(default_factory=lambda: dict(TTS_SUPPORTED_LANGUAGES))


def get_settings() -> Settings:
    """Return a fresh Settings snapshot from the current environment."""
    return Settings()
