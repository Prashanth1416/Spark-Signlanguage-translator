"""Automated tests for backend.security helpers."""

from __future__ import annotations

import os
import unittest

from backend.security import get_secret_key, hash_password, verify_password


class TestSecurity(unittest.TestCase):
    def test_salted_pbkdf2_hash_and_verify(self):
        h1 = hash_password("SparkTest!2026")
        h2 = hash_password("SparkTest!2026")
        self.assertNotEqual(h1, h2)
        self.assertTrue(h1.startswith("pbkdf2_sha256$"))
        self.assertTrue(verify_password("SparkTest!2026", h1))
        self.assertFalse(verify_password("wrong", h1))
        self.assertFalse(verify_password("SparkTest!2026", "not-a-valid-hash"))

    def test_invalid_password_rejected(self):
        with self.assertRaises(ValueError):
            hash_password("")
        with self.assertRaises(ValueError):
            hash_password("   ")

    def test_secret_key_from_env(self):
        old = os.environ.get("SECRET_KEY")
        try:
            os.environ["SECRET_KEY"] = "test-env-secret"
            self.assertEqual(get_secret_key(), "test-env-secret")
        finally:
            if old is None:
                os.environ.pop("SECRET_KEY", None)
            else:
                os.environ["SECRET_KEY"] = old


if __name__ == "__main__":
    unittest.main()
