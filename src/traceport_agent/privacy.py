"""Redaction applied before any trace-derived content reaches persistent state."""

from __future__ import annotations

import re
from collections.abc import Iterable

_DEFAULT_PATTERNS = [
    r"(?i)\b(?:api[-_ ]?key|token|secret|password)\b\s*[:=]\s*[\"']?[^\s,\"']+",
    r"(?i)\bbearer\s+[a-z0-9._~+/=-]+",
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
    r"\b(?:\+?\d[\d .()-]{7,}\d)\b",
    r"\b\d{3}-\d{2}-\d{4}\b",
    r"\b(?:sk|pk|ghp|github_pat)_[A-Za-z0-9_-]{12,}\b",
    r"\b(?:lsv2|pylf)(?:_[A-Za-z0-9-]+){2,}\b",
]


class Redactor:
    """Deterministically remove common secrets and personal identifiers."""

    def __init__(self, extra_patterns: Iterable[str] = ()) -> None:
        self._patterns = [re.compile(pattern) for pattern in [*_DEFAULT_PATTERNS, *extra_patterns]]

    def redact(self, value: str, *, limit: int | None = None) -> str:
        """Redact and optionally cap a string before persistence."""
        redacted = value
        for pattern in self._patterns:
            redacted = pattern.sub("[REDACTED]", redacted)
        if limit is not None and len(redacted) > limit:
            return redacted[:limit].rstrip() + "…"
        return redacted
