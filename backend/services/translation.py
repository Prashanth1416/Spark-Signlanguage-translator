"""Isolated translation service with genuine HTTP connection/read timeouts.

Uses ``requests`` and ``BeautifulSoup`` (both already installed as dependencies
of ``deep-translator``) against Google Translate's mobile endpoint
(``https://translate.google.com/m``), passing a real ``(connect, read)`` timeout
tuple directly to ``requests.Session.get(...)``.

Why not call ``deep_translator.GoogleTranslator.translate()`` directly?
  - ``deep-translator==1.11.4`` calls ``requests.get(...)`` with no ``timeout=``
    parameter, so stalled sockets can hang indefinitely.
  - This module avoids global ``requests.get`` monkey-patching and avoids fake
    ``Future.result(timeout=...)`` cancellation.

Provider-specific limitations:
  - Uses Google Translate's unauthenticated HTML endpoint (``/m``), which may
    rate-limit (HTTP 429), throttle, or change its HTML selectors (``div.t0`` /
    ``div.result-container``) without notice.
  - Requires outbound internet access at runtime; automated tests inject mock
    callables so tests always run offline.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Tuple

from backend.config import SUPPORTED_LANGUAGES
from backend.schemas import TranslationResult

GOOGLE_TRANSLATE_URL = "https://translate.google.com/m"

TranslatorFn = Callable[[str, str, str], str]
HttpGetFn = Callable[..., Any]


class TranslationProviderError(RuntimeError):
    """Raised when the upstream translation provider returns an error or unparseable response."""


def _default_http_get(url: str, *, params: Dict[str, str], timeout: Tuple[float, float]) -> Any:
    import requests

    with requests.Session() as session:
        return session.get(url, params=params, timeout=timeout)


def translate_google_http(
    text: str,
    source: str,
    target: str,
    *,
    connect_timeout: float = 5.0,
    read_timeout: float = 10.0,
    http_get: Optional[HttpGetFn] = None,
) -> str:
    """Translate text via Google Translate mobile HTML with explicit socket timeouts."""
    from bs4 import BeautifulSoup

    if connect_timeout <= 0 or read_timeout <= 0:
        raise ValueError("Translation timeouts must be positive numbers.")

    get_fn = http_get or _default_http_get
    params = {"sl": source, "tl": target, "q": text}
    timeout_tuple = (float(connect_timeout), float(read_timeout))

    response = get_fn(GOOGLE_TRANSLATE_URL, params=params, timeout=timeout_tuple)
    try:
        status_code = int(getattr(response, "status_code", 0))
        if status_code == 429:
            raise TranslationProviderError("Translation provider rate-limited the request (HTTP 429).")
        if status_code != 200:
            raise TranslationProviderError(f"Translation provider returned HTTP {status_code}.")

        soup = BeautifulSoup(response.text, "html.parser")
    finally:
        close_fn = getattr(response, "close", None)
        if callable(close_fn):
            close_fn()

    element = soup.find("div", {"class": "t0"}) or soup.find("div", {"class": "result-container"})
    if element is None:
        raise TranslationProviderError("Translation result element not found in provider response.")

    translated = element.get_text(strip=True)
    if not translated:
        raise TranslationProviderError("Translation provider returned empty text.")
    return translated


class TranslationService:
    """Stateless, testable translation service with genuine HTTP timeouts and injectable backend."""

    def __init__(
        self,
        supported_languages: Optional[Dict[str, str]] = None,
        timeout_seconds: float = 10.0,
        connect_timeout_seconds: Optional[float] = None,
        translator_fn: Optional[TranslatorFn] = None,
        http_get: Optional[HttpGetFn] = None,
    ) -> None:
        self._supported_languages = (
            dict(supported_languages)
            if supported_languages is not None
            else dict(SUPPORTED_LANGUAGES)
        )
        self._read_timeout = float(timeout_seconds)
        self._connect_timeout = (
            float(connect_timeout_seconds)
            if connect_timeout_seconds is not None
            else min(5.0, self._read_timeout)
        )
        if self._read_timeout <= 0 or self._connect_timeout <= 0:
            raise ValueError("Translation timeout values must be positive.")

        self._http_get = http_get
        self._translator_fn: Optional[TranslatorFn] = translator_fn

    @property
    def supported_languages(self) -> Dict[str, str]:
        return dict(self._supported_languages)

    @property
    def timeout_tuple(self) -> Tuple[float, float]:
        return (self._connect_timeout, self._read_timeout)

    def translate(self, text: str, target_lang: str = "en", source_lang: str = "en") -> TranslationResult:
        """Translate text into a supported target language."""
        cleaned = (text or "").strip()
        target = (target_lang or "en").strip().lower()
        source = (source_lang or "en").strip().lower()

        if source not in self._supported_languages:
            raise ValueError(f"Unsupported source language: '{source}'.")
        if target not in self._supported_languages:
            raise ValueError(f"Unsupported target language: '{target}'.")

        if not cleaned or target == source:
            return TranslationResult(
                source_text=cleaned,
                target_lang=target,
                translated_text=cleaned,
                skipped=True,
            )

        if self._translator_fn is not None:
            translated = self._translator_fn(cleaned, source, target)
        else:
            translated = translate_google_http(
                cleaned,
                source,
                target,
                connect_timeout=self._connect_timeout,
                read_timeout=self._read_timeout,
                http_get=self._http_get,
            )

        return TranslationResult(
            source_text=cleaned,
            target_lang=target,
            translated_text=translated if translated is not None else cleaned,
            skipped=False,
        )
