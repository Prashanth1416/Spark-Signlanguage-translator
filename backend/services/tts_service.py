"""Isolated in-memory Text-to-Speech (TTS) service wrapping gTTS.

Synthesizes MP3 audio strictly into memory (``io.BytesIO``) so no temporary
files are created on disk and audio plays in the client browser instead of on
the backend machine.

Passes ``timeout`` natively to ``gTTS(..., timeout=...)`` (socket-level timeout
forwarded to ``requests.Session.send``).
"""

from __future__ import annotations

import io
from typing import Callable, Dict, Optional

from backend.config import TTS_SUPPORTED_LANGUAGES

SynthesizerFn = Callable[[str, str, float], bytes]


class TTSValidationError(ValueError):
    """Raised when TTS text input is empty or invalid."""


class TTSUnsupportedLanguageError(ValueError):
    """Raised when a requested language is not supported by gTTS 2.5.1."""


def _default_synthesizer(text: str, lang: str, timeout_seconds: float) -> bytes:
    from gtts import gTTS

    buf = io.BytesIO()
    tts = gTTS(text=text, lang=lang, slow=False, timeout=timeout_seconds)
    tts.write_to_fp(buf)
    return buf.getvalue()


class TTSService:
    """Testable in-memory TTS service with explicit language checks and injectable backend."""

    def __init__(
        self,
        supported_languages: Optional[Dict[str, str]] = None,
        timeout_seconds: float = 10.0,
        synthesizer_fn: Optional[SynthesizerFn] = None,
    ) -> None:
        self._supported_languages = (
            dict(supported_languages)
            if supported_languages is not None
            else dict(TTS_SUPPORTED_LANGUAGES)
        )
        self._timeout_seconds = float(timeout_seconds)
        self._synthesizer_fn: SynthesizerFn = synthesizer_fn or _default_synthesizer

    @property
    def supported_languages(self) -> Dict[str, str]:
        return dict(self._supported_languages)

    def synthesize(self, text: str, lang: str = "en") -> bytes:
        """Synthesize text into MP3 bytes for browser playback."""
        cleaned = (text or "").strip()
        target = (lang or "en").strip().lower()

        if not cleaned or cleaned.lower() == "none":
            raise TTSValidationError("Text for speech synthesis must not be empty.")

        if target not in self._supported_languages:
            raise TTSUnsupportedLanguageError(
                f"TTS is not supported for language '{target}'. "
                f"(Note: Punjabi 'pa' is supported for translation but not by gTTS 2.5.1.)"
            )

        audio_bytes = self._synthesizer_fn(cleaned, target, self._timeout_seconds)
        if not audio_bytes:
            raise RuntimeError("TTS provider returned empty audio data.")
        return audio_bytes
