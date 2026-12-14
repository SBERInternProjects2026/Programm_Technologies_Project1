"""Minimal deterministic redaction for safe synthetic demos.

This is NOT a complete personal-data compliance or DLP solution.
"""

from __future__ import annotations

import re

_EMAIL = re.compile(r"(?<!\w)[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}(?!\w)")
_PHONE = re.compile(r"(?<!\d)(?:\+7|8)[\s()-]*\d{3}[\s()-]*\d{3}[\s()-]*\d{2}[\s()-]*\d{2}(?!\d)")
_API_KEY = re.compile(r"\b(?:sk|ghp|gho|glpat)-?[A-Za-z0-9_-]{16,}\b")
_BEARER = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~-]{8,}\b")


def redact(text: str) -> str:
    """Mask common contact details and tokens before logging or persistence."""
    value = _BEARER.sub("[REDACTED_TOKEN]", text)
    value = _API_KEY.sub("[REDACTED_TOKEN]", value)
    value = _EMAIL.sub("[REDACTED_EMAIL]", value)
    return _PHONE.sub("[REDACTED_PHONE]", value)
