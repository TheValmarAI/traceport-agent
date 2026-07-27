"""Compact screening and focused investigation interfaces."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from typing import Protocol

from traceport import Session, Span, SpanKind, Status, Trace
from traceport.inspection import build_transcript_view, effective_token_total

from traceport_agent.config import SignalPolicyConfig
from traceport_agent.models import CandidateFinding, CompactSessionRecord


class Analyzer(Protocol):
    """Replaceable analysis boundary used by deterministic integration tests."""

    def screen_batch(self, records: Sequence[CompactSessionRecord]) -> list[CandidateFinding]: ...

    def investigate(
        self,
        candidate: CandidateFinding,
        session: Session,
    ) -> CandidateFinding | None: ...


class SignalAnalyzer:
    """Base analyzer that leaves objective telemetry facts for semantic interpretation."""

    def screen_batch(self, records: Sequence[CompactSessionRecord]) -> list[CandidateFinding]:
        del records
        return []

    def investigate(self, candidate: CandidateFinding, session: Session) -> CandidateFinding | None:
        """Ground deterministic candidates in hydrated telemetry without changing category."""
        span_count = sum(len(trace.spans) for trace in session.full_traces)
        details = [
            (
                f"Session {session.id} contains {len(session.full_traces)} trace(s) "
                f"and {span_count} span(s)."
            ),
            candidate.diagnosis,
        ]
        candidate.diagnosis = " ".join(details)
        return candidate


def compact_session(
    session: Session,
    *,
    message_chars: int,
    total_chars: int,
    redact: Callable[..., str],
    signal_policy: SignalPolicyConfig | None = None,
    additional_signals: Sequence[str] = (),
) -> CompactSessionRecord:
    """Build the bounded session view shared with Traceport's session inspection CLI."""
    events = session.agent_traces
    fair_share = max(256, total_chars // max(1, len(events)))
    per_message_cap = min(message_chars, fair_share)
    transcript = build_transcript_view(
        kind="session",
        identifier=session.id,
        provider=session.provider,
        project=session.project,
        trace_ids=[trace.id for trace in session.full_traces],
        events=events,
        transform=redact,
        max_chars=per_message_cap,
    )
    token_totals = [
        total
        for trace in session.full_traces
        if (total := effective_token_total(trace)) is not None
    ]
    trace_costs = [trace.cost_usd for trace in session.full_traces if trace.cost_usd is not None]
    latency_ms = None
    if session.start_time is not None and session.end_time is not None:
        latency_ms = max(0.0, (session.end_time - session.start_time).total_seconds() * 1000)
    policy = signal_policy or SignalPolicyConfig()
    signals = {
        redact(signal, limit=500)
        for signal in [*deterministic_signals(session, policy=policy), *additional_signals]
    }
    return CompactSessionRecord(
        session_id=session.id,
        trace_ids=[trace.id for trace in session.full_traces],
        provider=session.provider,
        project=session.project,
        observed_at=session.start_time,
        status=session.status.value if isinstance(session.status, Status) else session.status,
        latency_ms=latency_ms,
        tokens=sum(token_totals) if token_totals else None,
        cost_usd=sum(trace_costs) if trace_costs else None,
        transcript=[message.model_dump(mode="json") for message in transcript.messages],
        signals=sorted(signals),
    )


def deterministic_signals(
    session: Session,
    *,
    policy: SignalPolicyConfig | None = None,
) -> list[str]:
    """Return reproducible signals aggregated across one conversation."""
    active_policy = policy or SignalPolicyConfig()
    signals = {
        signal
        for trace in session.full_traces
        for signal in _trace_signals(trace, policy=active_policy)
    }
    return sorted(signals)


def _trace_signals(trace: Trace, *, policy: SignalPolicyConfig) -> list[str]:
    signals: list[str] = []
    failed_tools = [
        span
        for span in trace.spans
        if SpanKind(span.span_kind) == SpanKind.TOOL
        and (span.status.value if isinstance(span.status, Status) else span.status) == "ERROR"
    ]
    if failed_tools:
        signals.extend(f"explicit_error:tool:{_slug(span.name)}" for span in failed_tools)
    elif _status_value(trace.status) == "ERROR":
        signals.append(f"explicit_error:trace:{_slug(trace.name or trace.id)}")

    for span in trace.spans:
        error_text = _span_error_text(span)
        if _status_value(span.status) == "ERROR" and _looks_like_timeout(error_text):
            signals.append(f"timeout:{_slug(span.name)}")
        if SpanKind(span.span_kind) == SpanKind.EVALUATOR and (
            _status_value(span.status) == "ERROR"
            or _payload_failed(span.outputs, threshold=policy.evaluator_failure_max_score)
        ):
            signals.append(f"online_evaluator_failure:{_slug(span.name)}")
        signals.extend(_feedback_stat_signals(span, policy=policy))

    return signals


def _feedback_stat_signals(span: Span, *, policy: SignalPolicyConfig) -> list[str]:
    feedback_stats = span.raw.get("feedback_stats")
    if not isinstance(feedback_stats, dict):
        return []
    signals: list[str] = []
    for key, raw_stats in feedback_stats.items():
        stats = raw_stats if isinstance(raw_stats, dict) else {}
        average = stats.get("avg")
        values = stats.get("values")
        negative = (
            isinstance(average, (int, float))
            and not isinstance(average, bool)
            and float(average) <= policy.negative_feedback_max_score
        )
        if not negative and isinstance(values, dict):
            negative = any(
                str(value).strip().lower().replace(" ", "_")
                in {
                    "bad",
                    "down",
                    "fail",
                    "failed",
                    "false",
                    "incorrect",
                    "negative",
                    "thumbs_down",
                }
                and _has_observations(count)
                for value, count in values.items()
            )
        if negative:
            signals.append(f"negative_feedback:{_slug(str(key))}:avg={average}")
    return signals


def _has_observations(value: object) -> bool:
    try:
        return float(value) > 0  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False


def _payload_failed(value: object, *, threshold: float) -> bool:
    if not isinstance(value, dict):
        return False
    for key in ("passed", "pass", "verdict", "success"):
        if value.get(key) is False:
            return True
    for key in ("score", "rating"):
        score = value.get(key)
        if isinstance(score, (int, float)) and not isinstance(score, bool):
            return float(score) <= threshold
    for nested in value.values():
        if isinstance(nested, dict) and _payload_failed(nested, threshold=threshold):
            return True
    return False


def _span_error_text(span: Span) -> str:
    values = [
        span.status_message,
        span.raw.get("error"),
        span.attributes.get("error"),
        span.attributes.get("exception.message"),
    ]
    return "\n".join(str(value) for value in values if value)


def _looks_like_timeout(value: str) -> bool:
    normalized = value.casefold()
    return any(
        marker in normalized
        for marker in ("timed out", "timeout", "deadline exceeded", "deadline_exceeded")
    )


def _status_value(status: Status | str) -> str:
    return status.value if isinstance(status, Status) else str(status)


def _slug(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_.-]+", "_", value).strip("_")[:80] or "unknown"
