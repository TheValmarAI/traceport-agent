"""Agent-specific bounded telemetry built on Traceport inspection primitives."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from typing import TypeVar

from traceport import Session, SpanKind, Status, Trace
from traceport.inspection import build_transcript_view, effective_token_total

_T = TypeVar("_T")


def bounded_session_context(
    session: Session,
    *,
    redact: Callable[..., str],
    per_message_chars: int,
    total_chars: int,
) -> str:
    """Return a redacted, content-bounded session payload for an investigator model."""
    events = session.agent_traces
    transcript_budget = max(1, total_chars // 2)
    fair_share = max(1, transcript_budget // max(1, len(events)))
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
    messages = _head_tail(transcript.messages, limit=50)
    included_traces = _head_tail(session.full_traces, limit=10)
    traces = [
        {
            "trace_id": redact(trace.id, limit=200),
            "status": (trace.status.value if isinstance(trace.status, Status) else trace.status),
            "latency_ms": trace.latency_ms,
            "tokens": effective_token_total(trace),
            "cost_usd": trace.cost_usd,
            "spans": [
                {
                    "id": redact(span.id, limit=200),
                    "parent_id": (redact(span.parent_id, limit=200) if span.parent_id else None),
                    "name": redact(span.name, limit=300),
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
                for span in _head_tail(trace.spans, limit=10)
            ],
        }
        for trace in included_traces
    ]
    payload = {
        "session_id": redact(session.id, limit=200),
        "trace_ids": [
            redact(trace.id, limit=200) for trace in _head_tail(session.full_traces, limit=40)
        ],
        "provider": session.provider,
        "project": redact(session.project, limit=300) if session.project else None,
        "status": (session.status.value if isinstance(session.status, Status) else session.status),
        "tokens": sum(
            total
            for trace in session.full_traces
            if (total := effective_token_total(trace)) is not None
        )
        or None,
        "traces": traces,
        "content_policy": {
            "per_message_chars": message_cap,
            "total_chars": total_chars,
            "full_content_available_to_model": False,
            "message_count": len(transcript.messages),
            "included_messages": len(messages),
            "trace_count": len(session.full_traces),
            "included_traces": len(included_traces),
        },
        "messages": [message.model_dump(mode="json") for message in messages],
    }
    return _bounded_json(payload, limit=total_chars)


def bounded_trace_context(
    trace: Trace,
    *,
    redact: Callable[..., str],
    per_message_chars: int,
    total_chars: int,
) -> str:
    """Return a strictly bounded semantic-evaluator view without span inputs or outputs."""
    events = trace.agent_spans
    transcript_budget = max(256, total_chars * 2 // 3)
    fair_share = max(64, transcript_budget // max(1, len(events)))
    message_cap = min(per_message_chars, fair_share)
    transcript = build_transcript_view(
        kind="trace",
        identifier=trace.id,
        provider=trace.provider,
        project=trace.project,
        trace_ids=[trace.id],
        events=events,
        transform=redact,
        max_chars=message_cap,
    )
    messages = _head_tail(transcript.messages, limit=20)
    span_summaries = [
        {
            "id": redact(span.id, limit=200),
            "parent_id": redact(span.parent_id, limit=200) if span.parent_id else None,
            "name": redact(span.name, limit=300),
            "span_kind": (
                span.span_kind.value if isinstance(span.span_kind, SpanKind) else span.span_kind
            ),
            "latency_ms": span.latency_ms,
            "status": span.status.value if isinstance(span.status, Status) else span.status,
            "status_message": (
                redact(span.status_message, limit=500) if span.status_message else None
            ),
            "tokens": span.token_usage.total if span.token_usage is not None else None,
        }
        for span in _head_tail(trace.spans, limit=20)
    ]
    payload = {
        "trace_id": trace.id,
        "session_id": trace.session_id,
        "provider": trace.provider,
        "project": trace.project,
        "name": trace.name,
        "status": trace.status.value if isinstance(trace.status, Status) else trace.status,
        "latency_ms": trace.latency_ms,
        "tokens": effective_token_total(trace),
        "cost_usd": trace.cost_usd,
        "messages": [message.model_dump(mode="json") for message in messages],
        "span_summaries": span_summaries,
        "content_policy": {
            "per_message_chars": message_cap,
            "total_chars": total_chars,
            "span_inputs_outputs_included": False,
            "full_content_injected": False,
            "span_count": len(trace.spans),
            "included_span_summaries": len(span_summaries),
            "message_count": len(transcript.messages),
            "included_messages": len(messages),
        },
    }
    rendered = json.dumps(payload, ensure_ascii=False, default=str)
    return _head_tail_text(rendered, limit=total_chars)


def _head_tail(values: Sequence[_T], *, limit: int) -> list[_T]:
    if len(values) <= limit:
        return list(values)
    head = limit * 2 // 3
    return [*values[:head], *values[-(limit - head) :]]


def _head_tail_text(value: str, *, limit: int) -> str:
    if len(value) <= limit:
        return value
    marker = f"\n… [{len(value) - limit} characters omitted from context] …\n"
    content_limit = limit - len(marker)
    if content_limit < 2:
        return value[:limit]
    head = max(1, content_limit * 2 // 3)
    tail = max(1, content_limit - head)
    return value[:head] + marker + value[-tail:]


def _bounded_json(payload: Mapping[str, object], *, limit: int) -> str:
    """Return valid JSON no longer than limit, using a head/tail envelope if necessary."""
    rendered = json.dumps(payload, ensure_ascii=False, default=str)
    if len(rendered) <= limit:
        return rendered

    envelope: dict[str, object] = {
        "context_excerpt": "",
        "content_policy": {
            "total_chars": limit,
            "outer_truncated": True,
            "format": "head_tail_json_excerpt",
        },
    }
    empty = json.dumps(envelope, ensure_ascii=False)
    excerpt_limit = max(1, limit - len(empty))
    while excerpt_limit > 0:
        envelope["context_excerpt"] = _head_tail_text(rendered, limit=excerpt_limit)
        bounded = json.dumps(envelope, ensure_ascii=False)
        if len(bounded) <= limit:
            return bounded
        excerpt_limit -= len(bounded) - limit
    return "{}"
