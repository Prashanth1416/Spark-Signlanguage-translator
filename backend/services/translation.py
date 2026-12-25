"""Isolated translation service wrapping deep-translator.

This service performs no network calls on import or initialization and validates
target language codes before delegating to the translator backend.
"""

from __future__ import annotations

from typing import Callable, Dict, Optional

from backend.config import SUPPORTED_LANGUAGES
from backend.schemas import TranslationResult

TranslatorFn = Callable[[str, str, str], str]


def _default_translator(text: str, source: str, target: str) -> str:
    from deep_translator import GoogleTranslator

    return GoogleTranslator(source=source, target=target).translate(text)


class TranslationService:
    """Stateless, testable translation service with injectable backend."""

    def __init__(
        self,
        supported_languages: Optional[Dict[str, str]] = None,
        translator_fn: Optional[TranslatorFn] = None,
    ) -> None:
        self._supported_languages = (
            dict(supported_languages)
            if supported_languages is not None
            else dict(SUPPORTED_LANGUAGES)
        )
        self._translator_fn: TranslatorFn = translator_fn or _default_translator

    @property
    def supported_languages(self) -> Dict[str, str]:
        return dict(self._supported_languages)

    def translate(self, text: str, target_lang: str = "en", source_lang: str = "en") -> TranslationResult:
        """Translate text into a supported target language."""
        cleaned = (text or "").strip()
        target = (target_lang or "en").strip().lower()
        source = (source_lang or "en").strip().lower()

        if target not in self._supported_languages:
            raise ValueError(f"Unsupported target language: '{target}'.")

        if not cleaned or target == source:
            return TranslationResult(
                source_text=cleaned,
                target_lang=target,
                translated_text=cleaned,
                skipped=True,
            )

        translated = self._translator_fn(cleaned, source, target)
        return TranslationResult(
            source_text=cleaned,
            target_lang=target,
            translated_text=translated if translated is not None else cleaned,
            skipped=False,
        )
