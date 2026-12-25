"""Initial read-only API endpoints for health, languages, vocabulary, and dictionary."""

from __future__ import annotations

import json
import sys
from typing import Any, Dict

from fastapi import APIRouter, HTTPException, Request

from backend.config import Settings
from backend.schemas import (
    ArtifactsStatus,
    HealthResponse,
    LanguagesResponse,
    VocabularyResponse,
)
from ml.landmark_processor import FEATURE_SPEC_VERSION

router = APIRouter(prefix="/api", tags=["foundation"])


def _read_json_file(path, label: str) -> Dict[str, Any]:
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"{label} file not found.")
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=500, detail=f"Failed to read {label}: {type(exc).__name__}") from exc
    if not isinstance(data, dict):
        raise HTTPException(status_code=500, detail=f"Invalid {label} JSON structure.")
    return data


@router.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    """Return non-secret service health, artifact presence, and model slot status."""
    settings: Settings = request.app.state.settings
    landmark_service = request.app.state.landmark_service
    inference_service = request.app.state.inference_service

    artifacts = ArtifactsStatus(
        hand_landmarker_task=settings.hand_landmarker_task_path.is_file(),
        legacy_mlp_model=settings.legacy_mlp_path.is_file(),
        legacy_label_classes=settings.legacy_labels_path.is_file(),
        normalized_mlp_model=settings.normalized_mlp_path.is_file(),
        normalized_label_classes=settings.normalized_labels_path.is_file(),
        vocabulary_config=settings.vocabulary_path.is_file(),
        dictionary_data=settings.dictionary_path.is_file(),
    )

    return HealthResponse(
        status="ok",
        app_name=settings.app_name,
        version=settings.app_version,
        env=settings.env,
        python_version=f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        active_feature_spec=FEATURE_SPEC_VERSION,
        mediapipe_initialized=bool(landmark_service.is_initialized),
        artifacts=artifacts,
        models=inference_service.list_statuses(),
    )


@router.get("/languages", response_model=LanguagesResponse)
def get_languages(request: Request) -> LanguagesResponse:
    """Return supported output language codes and display names."""
    translation_service = request.app.state.translation_service
    tts_service = request.app.state.tts_service
    supported = translation_service.supported_languages
    tts_supported = tts_service.supported_languages
    tts_unsupported = [code for code in supported if code not in tts_supported]
    return LanguagesResponse(languages=supported, tts_unsupported=tts_unsupported)


@router.get("/vocabulary", response_model=VocabularyResponse)
def get_vocabulary(request: Request) -> VocabularyResponse:
    """Serve the candidate ISL vocabulary configuration."""
    settings: Settings = request.app.state.settings
    data = _read_json_file(settings.vocabulary_path, "vocabulary")
    signs = data.get("signs", [])
    return VocabularyResponse(
        schema_version=str(data.get("schema_version", "unknown")),
        project=str(data.get("project", "SPARK")),
        language=str(data.get("language", "ISL")),
        verification_note=data.get("verification_note"),
        count=len(signs),
        signs=signs,
    )


@router.get("/dictionary")
def get_dictionary(request: Request) -> Dict[str, Any]:
    """Serve the legacy sign dictionary JSON unchanged for dictionary.html compatibility."""
    settings: Settings = request.app.state.settings
    return _read_json_file(settings.dictionary_path, "dictionary")
