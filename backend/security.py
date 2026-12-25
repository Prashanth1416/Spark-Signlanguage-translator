"""
SPARK — Security foundation module (`D:\\SPARK-integration`).

Uses Python standard library modules (`hashlib`, `hmac`, `os`, `secrets`) so
it has zero external dependencies.

NOTE: Existing login/register routes in `app_phase1.py` are intentionally
preserved unchanged during Phase 2. See `docs/PHASE_2_RESULTS.md` for how to
integrate these helpers in a future phase.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
from typing import Optional

_PBKDF2_ALGO = "sha256"
_PBKDF2_ITERATIONS = 260_000
_SALT_BYTES = 16


def get_secret_key(env_var: str = "SECRET_KEY") -> str:
    """Load the application secret key from an environment variable.

    Raises RuntimeError if missing when ``SPARK_ENV=production``.
    Generates an ephemeral CSPRNG key for local development when unset.
    """
    value = os.environ.get(env_var, "").strip()
    if value:
        return value

    if os.environ.get("SPARK_ENV", "development").lower() == "production":
        raise RuntimeError(
            f"Missing required environment variable '{env_var}' in production mode."
        )

    return secrets.token_hex(32)


def hash_password(password: str, *, salt: Optional[bytes] = None) -> str:
    """Hash a password with salted PBKDF2-HMAC-SHA256.

    Format: ``pbkdf2_sha256$<iterations>$<salt_hex>$<hash_hex>``
    """
    if not isinstance(password, str) or not password.strip():
        raise ValueError("Password must be a non-empty string.")
    if salt is not None and (not isinstance(salt, (bytes, bytearray)) or len(salt) < 8):
        raise ValueError("Salt must be bytes of length >= 8.")

    salt_bytes = bytes(salt) if salt is not None else secrets.token_bytes(_SALT_BYTES)
    digest = hashlib.pbkdf2_hmac(
        _PBKDF2_ALGO,
        password.encode("utf-8"),
        salt_bytes,
        _PBKDF2_ITERATIONS,
    )
    return f"pbkdf2_{_PBKDF2_ALGO}${_PBKDF2_ITERATIONS}${salt_bytes.hex()}${digest.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a password against a stored PBKDF2 hash in constant time."""
    if not isinstance(password, str) or not isinstance(stored_hash, str):
        return False

    parts = stored_hash.split("$")
    if len(parts) != 4 or parts[0] != f"pbkdf2_{_PBKDF2_ALGO}":
        return False

    try:
        iterations = int(parts[1])
        if iterations <= 0:
            return False
        salt_bytes = bytes.fromhex(parts[2])
        expected_hex = parts[3]
    except ValueError:
        return False

    actual_digest = hashlib.pbkdf2_hmac(
        _PBKDF2_ALGO,
        password.encode("utf-8"),
        salt_bytes,
        iterations,
    )
    return hmac.compare_digest(actual_digest.hex(), expected_hex)
