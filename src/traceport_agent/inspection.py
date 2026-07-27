"""Agent-specific bounded telemetry built on Traceport inspection primitives."""

from __future__ import annotations

import json
from collections.abc import Callable

from traceport import Session, SpanKind, Status
from traceport.inspection import build_transcript_view, effective_token_total


def bounded_session_context(
    session: Session,
    *,
    redact: Callable[..., str],
    per_message_chars: int,
    total_chars: int,
) -> str:
    """Return a redacted, content-bounded session payload for an investigator model."""
    events = session.agent_traces
    fair_share = max(256, total_chars // max(1, len(events)))
    message_cap = min(per_message_chars, fair_share)
    transcript = build_transcript_view(
        kind="session",
        identifier=session.id,
        provider=session.provider,
        project=session.project,
        trace_ids=[trace.id for trace in session.full_traces],
        events=events,
        transform=redact,
        max_chars=message_cap,
    )
    traces = [
        {
            "trace_id": trace.id,
            "status": (trace.status.value if isinstance(trace.status, Status) else trace.status),
            "latency_ms": trace.latency_ms,
            "tokens": effective_token_total(trace),
            "cost_usd": trace.cost_usd,
            "spans": [
                {
                    "id": span.id,
                    "parent_id": span.parent_id,
                    "name": span.name,
                    "span_kind": (
                        span.span_kind.value
                        if isinstance(span.span_kind, SpanKind)
                        else span.span_kind
                    ),
                    "start_time": (
                        span.start_time.isoformat() if span.start_time is not None else None
                    ),
                    "latency_ms": span.latency_ms,
                    "status": (
                        span.status.value if isinstance(span.status, Status) else span.status
                    ),
                    "status_message": (
                        redact(span.status_message, limit=1_000) if span.status_message else None
                    ),
                    "tokens": (span.token_usage.total if span.token_usage is not None else None),
                }
                for span in trace.spans
            ],
        }
        for trace in session.full_traces
    ]
    payload = {
        "session_id": session.id,
        "trace_ids": [trace.id for trace in session.full_traces],
        "provider": session.provider,
        "project": session.project,
        "status": (session.status.value if isinstance(session.status, Status) else session.status),
        "tokens": sum(
            total
            for trace in session.full_traces
            if (total := effective_token_total(trace)) is not None
        )
        or None,
        "messages": [message.model_dump(mode="json") for message in transcript.messages],
        "traces": traces,
        "content_policy": {
            "per_message_chars": message_cap,
            "total_chars": total_chars,
            "full_content_available_to_model": False,
        },
    }
    return json.dumps(payload, ensure_ascii=False, default=str)
