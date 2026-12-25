"""Strict base64 webcam frame decoding and validation utilities for SPARK."""

from __future__ import annotations

import base64
import binascii
from typing import Tuple

import cv2
import numpy as np

ALLOWED_IMAGE_MIMES = frozenset({"image/jpeg", "image/jpg", "image/png"})


class InvalidImageError(ValueError):
    """Raised when a submitted image payload is malformed or exceeds dimension limits."""


class ImagePayloadTooLargeError(ValueError):
    """Raised when a submitted frame exceeds configured payload or byte size limits."""


def decode_frame_to_rgb(
    frame_data: str,
    *,
    max_payload_chars: int = 2_000_000,
    max_image_bytes: int = 1_500_000,
    max_width: int = 1920,
    max_height: int = 1080,
    flip_horizontal: bool = True,
) -> Tuple[np.ndarray, Tuple[int, int]]:
    """Decode and validate a base64 image or data URL into an RGB HxWx3 uint8 ndarray.

    Returns ``(rgb_frame, (width, height))``.
    """
    if not isinstance(frame_data, str):
        raise InvalidImageError("Frame payload must be a base64 string or data URL.")

    raw = frame_data.strip()
    if not raw:
        raise InvalidImageError("Frame payload is empty.")

    if len(raw) > max_payload_chars:
        raise ImagePayloadTooLargeError(
            f"Frame payload exceeds maximum allowed length ({max_payload_chars} characters)."
        )

    b64_part = raw
    if raw.startswith("data:"):
        header_sep = raw.find(",")
        if header_sep == -1:
            raise InvalidImageError("Malformed data URL: missing comma separator.")
        header = raw[:header_sep].lower()
        b64_part = raw[header_sep + 1 :]
        if ";base64" not in header:
            raise InvalidImageError("Malformed data URL: only base64-encoded images are supported.")
        mime = header[5:].split(";", 1)[0].strip()
        if mime not in ALLOWED_IMAGE_MIMES:
            raise InvalidImageError(
                f"Unsupported image MIME type '{mime}'. Allowed: image/jpeg, image/png."
            )

    if not b64_part:
        raise InvalidImageError("Image data payload is empty.")

    try:
        image_bytes = base64.b64decode(b64_part, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise InvalidImageError("Invalid base64 image encoding.") from exc

    if not image_bytes:
        raise InvalidImageError("Decoded image payload is empty.")

    if len(image_bytes) > max_image_bytes:
        raise ImagePayloadTooLargeError(
            f"Decoded image exceeds maximum allowed size ({max_image_bytes} bytes)."
        )

    buf = np.frombuffer(image_bytes, dtype=np.uint8)
    bgr_img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if bgr_img is None or bgr_img.ndim != 3 or bgr_img.shape[2] != 3:
        raise InvalidImageError("Unable to decode image bytes as a valid 3-channel JPEG/PNG image.")

    height, width = int(bgr_img.shape[0]), int(bgr_img.shape[1])
    if width <= 0 or height <= 0:
        raise InvalidImageError("Decoded image has invalid zero dimensions.")
    if width > max_width or height > max_height:
        raise InvalidImageError(
            f"Image dimensions ({width}x{height}) exceed configured limit ({max_width}x{max_height})."
        )

    if flip_horizontal:
        bgr_img = cv2.flip(bgr_img, 1)

    rgb_img = np.ascontiguousarray(cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB))
    return rgb_img, (width, height)
