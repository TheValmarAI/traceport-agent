"""Temporary, redacted trace files for targeted investigator inspection."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from traceport import Session

from traceport_agent.core.privacy import Redactor

_SENSITIVE_KEY_PARTS = (
    "api_key",
    "apikey",
    "authorization",
    "cookie",
    "password",
    "secret",
    "token",
)


@contextmanager
def temporary_telemetry_workspace(
    sessions: Iterable[Session],
    *,
    redactor: Redactor,
) -> Iterator[Path]:
    """Write all fetched traces to a redacted directory that is deleted after the scan."""
    with TemporaryDirectory(prefix="traceport-agent-telemetry-") as directory:
        root = Path(directory)
        traces_root = root / "traces"
        traces_root.mkdir()
        index_sessions: list[dict[str, Any]] = []
        written: dict[tuple[str, str | None, str], str] = {}

        for session in sorted(sessions, key=lambda item: item.id):
            trace_files: list[str] = []
            for trace in session.full_traces:
                identity = (trace.provider, trace.project, trace.id)
                relative_path = written.get(identity)
                if relative_path is None:
                    digest = hashlib.sha256(
                        "\0".join(part or "" for part in identity).encode()
                    ).hexdigest()
                    relative_path = f"traces/{digest}.json"
                    payload = _redact_tree(trace.model_dump(mode="json"), redactor=redactor)
                    (root / relative_path).write_text(
                        json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n",
                        encoding="utf-8",
                    )
                    written[identity] = relative_path
                trace_files.append(f"/telemetry/{relative_path}")
            index_sessions.append(
                {
                    "session_id": redactor.redact(session.id),
                    "provider": session.provider,
                    "project": redactor.redact(session.project or ""),
                    "trace_ids": [redactor.redact(trace.id) for trace in session.full_traces],
                    "trace_files": trace_files,
                }
            )

        index = {
            "schema_version": 1,
            "purpose": (
                "Temporary redacted telemetry fetched once for this scan. "
                "Use grep before targeted file reads."
            ),
            "sessions": index_sessions,
        }
        (root / "index.json").write_text(
            json.dumps(index, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        yield root


def _redact_tree(
    value: Any,
    *,
    redactor: Redactor,
    key: str | None = None,
) -> Any:
    """Redact strings recursively and fully mask values under credential-like keys."""
    if key is not None and any(part in key.lower() for part in _SENSITIVE_KEY_PARTS):
        return "[REDACTED]"
    if isinstance(value, str):
        return redactor.redact(value)
    if isinstance(value, Mapping):
        return {
            str(child_key): _redact_tree(child, redactor=redactor, key=str(child_key))
            for child_key, child in value.items()
        }
    if isinstance(value, list):
        return [_redact_tree(child, redactor=redactor) for child in value]
    if isinstance(value, tuple):
        return [_redact_tree(child, redactor=redactor) for child in value]
    return value
