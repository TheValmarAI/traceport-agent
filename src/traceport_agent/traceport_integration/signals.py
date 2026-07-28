"""Provider feedback ingestion and high-priority screening signal contracts."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from typing import Any

from traceport import Session, TraceClient

from traceport_agent.core.config import SignalPolicyConfig

PRIORITY_SIGNAL_PREFIXES = (
    "explicit_error:",
    "timeout:",
    "online_evaluator_failure:",
    "negative_user_feedback:",
    "negative_feedback:",
)
SIGNAL_FINGERPRINT_VERSION = 1

_NEGATIVE_VALUES = {
    "0",
    "bad",
    "down",
    "fail",
    "failed",
    "false",
    "incorrect",
    "negative",
    "thumbs_down",
}


def is_priority_signal(signal: str) -> bool:
    """Return whether agentic screening must explicitly disposition this cue."""
    return signal.startswith(PRIORITY_SIGNAL_PREFIXES)


def priority_signal_type(signal: str) -> str | None:
    """Return the stable family for a high-priority signal with volatile details."""
    for prefix in PRIORITY_SIGNAL_PREFIXES:
        if signal.startswith(prefix):
            return prefix.removesuffix(":")
    return None


def read_provider_feedback_signals(
    client: TraceClient,
    sessions: Iterable[Session],
    *,
    policy: SignalPolicyConfig,
    redact: Callable[..., str],
) -> tuple[dict[str, list[str]], list[str]]:
    """Read provider feedback without changing Traceport's public trace contracts."""
    session_list = list(sessions)
    if client.provider != "langsmith" or not session_list:
        return {}, []
    native_client = getattr(client.adapter, "client", None)
    if native_client is None or not hasattr(native_client, "list_feedback"):
        return {}, ["LangSmith feedback could not be read: adapter client is unavailable."]

    run_to_session: dict[str, str] = {}
    for session in session_list:
        for trace in session.full_traces:
            run_to_session[trace.id] = session.id
            for span in trace.spans:
                run_to_session[span.id] = session.id

    signals: dict[str, set[str]] = {}
    warnings: list[str] = []
    run_ids = list(run_to_session)
    try:
        for start in range(0, len(run_ids), 100):
            feedback_records = native_client.list_feedback(run_ids=run_ids[start : start + 100])
            for feedback in feedback_records:
                record = _as_dict(feedback)
                session_id = _feedback_session_id(record, run_to_session)
                if session_id is None:
                    continue
                signal = _feedback_signal(record, policy=policy, redact=redact)
                if signal is not None:
                    signals.setdefault(session_id, set()).add(signal)
    except Exception as error:  # provider failures remain visible without leaking credentials
        warnings.append(
            f"LangSmith feedback could not be read ({type(error).__name__}); "
            "feedback-based screening was skipped."
        )
    return (
        {session_id: sorted(values) for session_id, values in signals.items()},
        warnings,
    )


def _feedback_session_id(
    record: dict[str, Any],
    run_to_session: dict[str, str],
) -> str | None:
    for key in ("run_id", "trace_id"):
        value = record.get(key)
        if value is not None and str(value) in run_to_session:
            return run_to_session[str(value)]
    return None


def _feedback_signal(
    record: dict[str, Any],
    *,
    policy: SignalPolicyConfig,
    redact: Callable[..., str],
) -> str | None:
    source = _as_dict(record.get("feedback_source"))
    source_type = str(source.get("type") or "unknown").lower()
    is_evaluator = source_type in {"evaluator", "model"}
    threshold = (
        policy.evaluator_failure_max_score if is_evaluator else policy.negative_feedback_max_score
    )
    if not _is_negative(record.get("score"), record.get("value"), threshold=threshold):
        return None

    key = _slug(str(record.get("key") or "feedback"))
    observed = _feedback_value(record.get("score"), record.get("value"))
    comment = record.get("comment")
    detail = f":comment={redact(str(comment), limit=200)}" if comment else ""
    prefix = "online_evaluator_failure" if is_evaluator else "negative_user_feedback"
    return f"{prefix}:{key}:{observed}{detail}"


def _is_negative(score: Any, value: Any, *, threshold: float) -> bool:
    if isinstance(score, (int, float)) and not isinstance(score, bool):
        return float(score) <= threshold
    if isinstance(score, bool):
        return not score
    normalized = str(value).strip().lower().replace(" ", "_") if value is not None else ""
    return normalized in _NEGATIVE_VALUES


def _feedback_value(score: Any, value: Any) -> str:
    if score is not None:
        return f"score={score}"
    return f"value={_slug(str(value))}"


def _slug(value: str) -> str:
    normalized = re.sub(r"[^a-zA-Z0-9_.-]+", "_", value.strip()).strip("_")
    return (normalized or "unknown")[:80]


def _as_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if hasattr(value, "model_dump"):
        dumped = value.model_dump()
        return dumped if isinstance(dumped, dict) else {}
    if hasattr(value, "dict"):
        dumped = value.dict()
        return dumped if isinstance(dumped, dict) else {}
    return {}
