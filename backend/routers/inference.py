"""Phase 3B API routes: translation, in-memory TTS, and Option-1 normalized prediction."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request, Response

from backend.config import Settings
from backend.schemas import (
    PredictRequest,
    PredictResponse,
    SpeakRequest,
    TranslateRequest,
    TranslateResponse,
)
from backend.services.image_utils import (
    ImagePayloadTooLargeError,
    InvalidImageError,
    decode_frame_to_rgb,
)
from backend.services.inference_service import FeatureSchemaError, ModelNotReadyError
from backend.services.landmark_service import LandmarkServiceError
from backend.services.tts_service import (
    TTSUnsupportedLanguageError,
    TTSValidationError,
)
from ml.landmark_processor import FEATURE_SPEC_VERSION

router = APIRouter(prefix="/api", tags=["inference"])

_NORMALIZED_MODEL_NAME = "normalized_twohand_mlp"


def _is_timeout_error(exc: BaseException) -> bool:
    if isinstance(exc, TimeoutError):
        return True
    try:
        import requests

        return isinstance(exc, requests.exceptions.Timeout)
    except ImportError:
        return False


@router.post("/translate", response_model=TranslateResponse)
def translate_text(payload: TranslateRequest, request: Request) -> TranslateResponse:
    """Translate text into a supported target language."""
    translation_service = request.app.state.translation_service
    try:
        result = translation_service.translate(
            text=payload.text,
            target_lang=payload.lang,
            source_lang=payload.source_lang,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        if _is_timeout_error(exc):
            raise HTTPException(status_code=504, detail="Translation provider timed out.") from exc
        raise HTTPException(
            status_code=502,
            detail=f"Translation provider failed ({type(exc).__name__}).",
        ) from exc

    return TranslateResponse(
        translated=result.translated_text,
        source_text=result.source_text,
        lang=result.target_lang,
        source_lang=(payload.source_lang or "en").strip().lower(),
        skipped=result.skipped,
    )


@router.post("/speak")
def speak_text(payload: SpeakRequest, request: Request) -> Response:
    """Synthesize MP3 speech in memory and return audio bytes for browser playback."""
    tts_service = request.app.state.tts_service
    try:
        audio_bytes = tts_service.synthesize(text=payload.text, lang=payload.lang)
    except (TTSValidationError, TTSUnsupportedLanguageError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        if _is_timeout_error(exc):
            raise HTTPException(status_code=504, detail="TTS provider timed out.") from exc
        raise HTTPException(
            status_code=502,
            detail=f"TTS synthesis failed ({type(exc).__name__}).",
        ) from exc

    return Response(
        content=audio_bytes,
        media_type="audio/mpeg",
        headers={
            "Cache-Control": "no-store",
            "Content-Disposition": 'inline; filename="spark-tts.mp3"',
        },
    )


@router.post("/predict", response_model=PredictResponse)
def predict_sign(payload: PredictRequest, request: Request) -> PredictResponse:
    """Validate a webcam frame, extract `norm_v1_126` landmarks, and query the normalized model slot.

    Uses Option 1 strictly:
      - Never routes `norm_v1_126` features to the legacy raw-coordinate MLP.
      - Never echoes webcam image bytes back in the JSON response.
      - Explicitly reports `status="model_not_ready"` when hands are detected but
        no trained `norm_v1_126` model is loaded.
    """
    settings: Settings = request.app.state.settings
    landmark_service = request.app.state.landmark_service
    inference_service = request.app.state.inference_service

    try:
        rgb_frame, _dims = decode_frame_to_rgb(
            payload.frame,
            max_payload_chars=settings.max_frame_payload_chars,
            max_image_bytes=settings.max_image_bytes,
            max_width=settings.max_image_width,
            max_height=settings.max_image_height,
        )
    except ImagePayloadTooLargeError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except InvalidImageError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    # Lifecycle-safe lazy initialization (runs at most once, never per frame)
    if not landmark_service.is_initialized:
        try:
            landmark_service.initialize()
        except LandmarkServiceError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=503,
                detail=f"Failed to initialize MediaPipe HandLandmarker ({type(exc).__name__}).",
            ) from exc

    try:
        mp_result = landmark_service.detect_rgb_frame(rgb_frame)
        processed = landmark_service.extract_normalized_features(mp_result)
    except LandmarkServiceError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    hands_detected = int(processed.has_left) + int(processed.has_right)
    if hands_detected == 0:
        return PredictResponse(
            success=True,
            status="no_hands",
            gesture="None",
            confidence=0.0,
            hands_detected=0,
            has_left=False,
            has_right=False,
            feature_spec_version=processed.spec_version,
            model_name=_NORMALIZED_MODEL_NAME,
            message="No hands detected in frame.",
        )

    try:
        result = inference_service.predict(
            _NORMALIZED_MODEL_NAME,
            processed.features,
            processed.spec_version,
        )
    except ModelNotReadyError:
        return PredictResponse(
            success=True,
            status="model_not_ready",
            gesture="None",
            confidence=0.0,
            hands_detected=hands_detected,
            has_left=processed.has_left,
            has_right=processed.has_right,
            feature_spec_version=processed.spec_version,
            model_name=_NORMALIZED_MODEL_NAME,
            message=(
                f"Detected {hands_detected} hand(s) and extracted {FEATURE_SPEC_VERSION} "
                "landmarks, but the normalized recognition model is not trained or loaded yet."
            ),
        )
    except FeatureSchemaError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    return PredictResponse(
        success=True,
        status="predicted",
        gesture=result.gesture,
        confidence=result.confidence,
        hands_detected=hands_detected,
        has_left=processed.has_left,
        has_right=processed.has_right,
        feature_spec_version=result.feature_spec_version,
        model_name=result.model_name,
        message=None,
    )
