"""SPARK FastAPI backend application factory (Phase 3 Foundation).

Preserves existing Flask apps (`app.py`, `app_phase1.py`), templates, static
assets, and model artifacts untouched. Does not introduce authentication,
MySQL, SQLite, or unverified webcam/TTS routes during this foundation stage.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator, Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from backend.config import Settings, get_settings
from backend.routers import health as health_router
from backend.routers import inference as inference_router
from backend.routers import pages as pages_router
from backend.services.inference_service import (
    InferenceService,
    LegacyRawMLPAdapter,
    NormalizedMLPAdapter,
)
from backend.services.landmark_service import LandmarkService
from backend.services.translation import TranslationService
from backend.services.tts_service import TTSService


def _create_templates(settings: Settings) -> Jinja2Templates:
    """Configure Jinja2Templates with a Flask-compatible `url_for` shim.

    Existing templates use `url_for('static', filename='...')` (Flask style)
    instead of Starlette's `path=...`. This shim keeps existing HTML files
    unchanged.
    """
    templates = Jinja2Templates(directory=str(settings.templates_dir))

    def compat_url_for(endpoint: str, **kwargs: str) -> str:
        if endpoint == "static":
            asset = kwargs.get("filename") or kwargs.get("path") or ""
            return f"/static/{asset.lstrip('/')}"
        return f"/{endpoint.lstrip('/')}"

    templates.env.globals["url_for"] = compat_url_for
    return templates


def create_app(
    settings: Optional[Settings] = None,
    *,
    translation_service: Optional[TranslationService] = None,
    tts_service: Optional[TTSService] = None,
    landmark_service: Optional[LandmarkService] = None,
    inference_service: Optional[InferenceService] = None,
) -> FastAPI:
    """Build and configure a SPARK FastAPI application instance."""
    cfg = settings or get_settings()

    tx_service = translation_service or TranslationService(
        supported_languages=cfg.languages,
        timeout_seconds=cfg.provider_timeout_seconds,
    )
    speech_service = tts_service or TTSService(
        supported_languages=cfg.tts_languages,
        timeout_seconds=cfg.provider_timeout_seconds,
    )
    lm_service = landmark_service or LandmarkService(cfg.hand_landmarker_task_path)
    inf_service = inference_service or InferenceService(
        legacy_adapter=LegacyRawMLPAdapter(cfg.legacy_mlp_path, cfg.legacy_labels_path),
        normalized_adapter=NormalizedMLPAdapter(cfg.normalized_mlp_path, cfg.normalized_labels_path),
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.settings = cfg
        app.state.translation_service = tx_service
        app.state.tts_service = speech_service
        app.state.landmark_service = lm_service
        app.state.inference_service = inf_service
        app.state.templates = _create_templates(cfg)

        if cfg.init_mediapipe_on_startup:
            lm_service.initialize()
        if cfg.init_legacy_model_on_startup:
            inf_service.legacy_adapter.load()

        try:
            yield
        finally:
            lm_service.close()

    app = FastAPI(
        title=cfg.app_name,
        version=cfg.app_version,
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(cfg.cors_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Accept"],
    )

    # Ensure state is also available if inspected before lifespan enters
    app.state.settings = cfg
    app.state.translation_service = tx_service
    app.state.tts_service = speech_service
    app.state.landmark_service = lm_service
    app.state.inference_service = inf_service
    app.state.templates = _create_templates(cfg)

    if cfg.static_dir.is_dir():
        app.mount("/static", StaticFiles(directory=str(cfg.static_dir)), name="static")

    app.include_router(health_router.router)
    app.include_router(inference_router.router)
    app.include_router(pages_router.router)

    return app


app = create_app()
