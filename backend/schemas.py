"""Pydantic response and service contract schemas for the SPARK FastAPI backend."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class ArtifactsStatus(BaseModel):
    """Presence flags for local model/config artifacts (no absolute paths or secrets)."""

    hand_landmarker_task: bool
    legacy_mlp_model: bool
    legacy_label_classes: bool
    normalized_mlp_model: bool
    normalized_label_classes: bool
    vocabulary_config: bool
    dictionary_data: bool


class ModelSlotStatus(BaseModel):
    """Status summary for an inference model slot."""

    name: str
    feature_spec_version: str
    status: str
    artifact_present: bool
    loaded: bool
    warning: Optional[str] = None


class HealthResponse(BaseModel):
    """Safe, non-secret service health snapshot."""

    status: str = "ok"
    app_name: str
    version: str
    env: str
    python_version: str
    active_feature_spec: str
    mediapipe_initialized: bool
    artifacts: ArtifactsStatus
    models: List[ModelSlotStatus]


class LanguagesResponse(BaseModel):
    """Supported output languages."""

    languages: Dict[str, str]
    tts_unsupported: List[str] = Field(default_factory=list)


class VocabularySign(BaseModel):
    """Single entry from config/vocabulary.json."""

    model_config = ConfigDict(extra="allow")

    id: str
    label: str
    display_name: str
    type: str
    category: str
    description: str
    aliases: List[str] = Field(default_factory=list)
    avatar_animation_id: Optional[str] = None
    verification_status: str


class VocabularyResponse(BaseModel):
    """Response wrapper for config/vocabulary.json."""

    schema_version: str
    project: str
    language: str
    verification_note: Optional[str] = None
    count: int
    signs: List[VocabularySign]


class DictionaryEntry(BaseModel):
    """Single entry from dictionary/signs.json."""

    model_config = ConfigDict(extra="allow")

    word: str
    file: Optional[str] = None
    difficulty: Optional[str] = None
    hands: Optional[str] = None
    description: Optional[str] = None


class TranslationResult(BaseModel):
    """Result returned by the isolated translation service."""

    source_text: str
    target_lang: str
    translated_text: str
    skipped: bool = False


class PredictionResult(BaseModel):
    """Structured inference result returned by model adapters."""

    gesture: str
    confidence: float = Field(ge=0.0, le=1.0)
    feature_spec_version: str
    model_name: str
    raw_metadata: Dict[str, Any] = Field(default_factory=dict)


# ----------------------------------------------------------------------------
# Phase 3B API Request / Response Contracts
# ----------------------------------------------------------------------------


class TranslateRequest(BaseModel):
    """Request payload for POST /api/translate."""

    text: str = Field(default="", max_length=2000)
    lang: str = Field(default="en", min_length=2, max_length=10)
    source_lang: str = Field(default="en", min_length=2, max_length=10)


class TranslateResponse(BaseModel):
    """Response payload for POST /api/translate (preserves `translated` key)."""

    translated: str
    source_text: str
    lang: str
    source_lang: str
    skipped: bool = False


class SpeakRequest(BaseModel):
    """Request payload for POST /api/speak."""

    text: str = Field(..., max_length=500)
    lang: str = Field(default="en", min_length=2, max_length=10)


class PredictRequest(BaseModel):
    """Request payload for POST /api/predict."""

    frame: str = Field(..., min_length=1)


class PredictResponse(BaseModel):
    """Response payload for POST /api/predict (never echoes frame image data).

    `status` distinguishes:
      - `no_hands`: landmark detection ran cleanly; zero hands in frame.
      - `model_not_ready`: hands detected and `norm_v1_126` extracted, but no
        compatible trained normalized model is loaded. NOT a valid prediction.
      - `predicted`: a compatible `norm_v1_126` model produced a gesture output.
    """

    success: bool = True
    status: Literal["no_hands", "model_not_ready", "predicted"]
    gesture: str = "None"
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    hands_detected: int = Field(default=0, ge=0, le=2)
    has_left: bool = False
    has_right: bool = False
    feature_spec_version: str
    model_name: str
    message: Optional[str] = None
