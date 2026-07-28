"""Fetch sessions through Traceport, apply the watermark, and skip unchanged ones."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

from traceport import Session, TraceClient

from traceport_agent.core.config import AgentConfig
from traceport_agent.core.models import CompactSessionRecord, Cursor, utc_now
from traceport_agent.core.privacy import Redactor
from traceport_agent.core.self_tracing import AgentTracer
from traceport_agent.traceport_integration.compaction import compact_session
from traceport_agent.traceport_integration.signals import (
    SIGNAL_FINGERPRINT_VERSION,
    read_provider_feedback_signals,
)

ProgressCallback = Callable[[str], None]


@dataclass
class FetchResult:
    """New-or-changed sessions for this scan, plus the bookkeeping needed to advance the cursor."""

    refs: list[Any]
    listed_sessions: dict[str, Session]
    sessions: dict[str, Session]
    records: list[CompactSessionRecord]
    redactor: Redactor
    observed_fingerprints: dict[str, str] = field(default_factory=dict)
    feedback_warnings: list[str] = field(default_factory=list)


def fetch_new_sessions(
    config: AgentConfig,
    cursor: Cursor,
    *,
    client: TraceClient | None,
    since: datetime | None,
    until: datetime | None,
    max_sessions: int | None,
    scan_id: str,
    tracer: AgentTracer,
    progress: ProgressCallback | None,
) -> FetchResult:
    """List sessions since the watermark and skip ones whose fingerprint hasn't changed."""
    source = client or TraceClient.from_env(config.trace.provider)
    scan_since = since or next_since(config, cursor)
    limit = min(max_sessions or config.trace.max_sessions, 500)
    if progress is not None:
        progress(
            f"Fetching up to {limit} sessions since {scan_since.isoformat()} "
            f"from {config.trace.provider}/{config.trace.project}."
        )
    with tracer.span(
        "traceport-agent.fetch",
        metadata={
            "scan_id": scan_id,
            "source_provider": config.trace.provider,
            "source_project": config.trace.project,
            "component": "host",
        },
        tags=["fetch", "host"],
    ) as fetch_run:
        refs = source.list_sessions(
            project=config.trace.project,
            since=scan_since,
            until=until,
            agent_only=True,
            limit=limit,
            scan_limit=limit,
        )
        redactor = Redactor(config.privacy.extra_secret_patterns)
        listed_sessions = {
            ref.id: source.get_session(ref.id, project=config.trace.project) for ref in refs
        }
        feedback_signals, feedback_warnings = read_provider_feedback_signals(
            source,
            listed_sessions.values(),
            policy=config.signals,
            redact=redactor.redact,
        )
        observed_fingerprints: dict[str, str] = {}
        sessions: dict[str, Session] = {}
        for session in listed_sessions.values():
            fingerprint = session_fingerprint(session, feedback_signals.get(session.id, []))
            observed_fingerprints[session.id] = fingerprint
            if cursor.session_fingerprints.get(session.id) == fingerprint:
                continue
            sessions[session.id] = session
        records = [
            compact_session(
                session,
                message_chars=config.privacy.screener_message_chars,
                total_chars=config.privacy.screener_total_chars,
                redact=redactor.redact,
                signal_policy=config.signals,
                additional_signals=feedback_signals.get(session.id, []),
            )
            for session in sessions.values()
        ]
        if progress is not None:
            progress(
                f"Fetched {len(refs)} sessions: {len(records)} new or changed, "
                f"{len(refs) - len(records)} unchanged."
            )
        if fetch_run is not None:
            fetch_run.add_outputs(
                {
                    "listed_sessions": len(refs),
                    "new_or_changed_sessions": len(records),
                }
            )
    return FetchResult(
        refs=refs,
        listed_sessions=listed_sessions,
        sessions=sessions,
        records=records,
        redactor=redactor,
        observed_fingerprints=observed_fingerprints,
        feedback_warnings=feedback_warnings,
    )


def session_fingerprint(
    session: Session,
    feedback_signals: list[str] | None = None,
) -> str:
    """Hash a session's trace/span/feedback shape so re-fetches can detect real changes."""
    coordinates = {
        "signal_fingerprint_version": SIGNAL_FINGERPRINT_VERSION,
        "traces": [
            {
                "id": trace.id,
                "status": str(trace.status),
                "spans": sorted(
                    (
                        span.id,
                        str(span.status),
                        span.end_time.isoformat() if span.end_time else None,
                        span.raw.get("feedback_stats"),
                    )
                    for span in trace.spans
                ),
            }
            for trace in sorted(session.full_traces, key=lambda item: item.id)
        ],
        "feedback_signals": sorted(feedback_signals or []),
    }
    return hashlib.sha256(
        json.dumps(coordinates, ensure_ascii=False, sort_keys=True, default=str).encode()
    ).hexdigest()


def advanced_cursor(
    cursor: Cursor,
    refs: list[Any],
    observed_fingerprints: dict[str, str],
) -> Cursor:
    """Advance the watermark to the latest observed session and merge in new fingerprints."""
    observed = [
        ref.end_time or ref.start_time
        for ref in refs
        if getattr(ref, "end_time", None) is not None
        or getattr(ref, "start_time", None) is not None
    ]
    watermark = max(observed) if observed else cursor.watermark
    fingerprints = {**cursor.session_fingerprints, **observed_fingerprints}
    return Cursor(
        watermark=watermark,
        session_fingerprints=dict(list(fingerprints.items())[-10_000:]),
    )


def next_since(config: AgentConfig, cursor: Cursor) -> datetime:
    """Return the scan window start: the watermark minus overlap, or the bootstrap window."""
    if cursor.watermark is None:
        return utc_now() - timedelta(days=config.trace.bootstrap_days)
    return cursor.watermark - timedelta(minutes=config.trace.overlap_minutes)
