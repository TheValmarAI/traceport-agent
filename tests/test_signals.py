from __future__ import annotations

from datetime import UTC, datetime, timedelta

from conftest import make_trace
from traceport import Span, SpanKind, Status
from traceport.adapters.memory import MemoryAdapter
from traceport.client import TraceClient

from traceport_agent.core.config import SignalPolicyConfig
from traceport_agent.core.privacy import Redactor
from traceport_agent.traceport_integration.compaction import deterministic_signals
from traceport_agent.traceport_integration.signals import read_provider_feedback_signals


def test_deterministic_signals_only_surface_objective_failures_and_feedback() -> None:
    trace = make_trace(
        "signal-trace",
        session_id="signal-session",
        ai_message="I can’t create an upload link from here.",
    )
    started = trace.start_time or datetime.now(UTC)
    trace.end_time = started + timedelta(seconds=61)
    trace.spans[0].raw["feedback_stats"] = {"correctness": {"n": 1, "avg": 0.0, "values": {}}}
    trace.spans.extend(
        [
            Span(
                id="timed-out-tool",
                trace_id=trace.id,
                name="upload_asset",
                span_kind=SpanKind.TOOL,
                status=Status.ERROR,
                status_message="Deadline exceeded while waiting for the upload service.",
                latency_ms=120_000,
            ),
            Span(
                id="online-evaluator",
                trace_id=trace.id,
                name="correctness",
                span_kind=SpanKind.EVALUATOR,
                status=Status.OK,
                outputs={"score": 0.0},
            ),
        ]
    )
    session = MemoryAdapter([trace]).get_session("signal-session")

    signals = deterministic_signals(session)

    assert "explicit_error:tool:upload_asset" in signals
    assert "timeout:upload_asset" in signals
    assert "online_evaluator_failure:correctness" in signals
    assert "negative_feedback:correctness:avg=0.0" in signals
    assert not any(signal.startswith("capability_refusal:") for signal in signals)
    assert not any(signal.startswith("latency_anomaly:") for signal in signals)
    assert not any(signal.startswith("silent_tool_error:") for signal in signals)
    assert not any(signal.startswith("failed_error_recovery:") for signal in signals)


class _FeedbackClient:
    def __init__(self, records: list[dict[str, object]]) -> None:
        self.records = records
        self.requested_run_ids: list[str] = []

    def list_feedback(self, *, run_ids: list[str]):
        self.requested_run_ids.extend(run_ids)
        return iter(self.records)


class _FeedbackMemoryAdapter(MemoryAdapter):
    provider = "langsmith"

    def __init__(self, traces, records) -> None:
        super().__init__(traces)
        self.client = _FeedbackClient(records)


def test_langsmith_feedback_is_prioritized_without_traceport_schema_changes() -> None:
    trace = make_trace("feedback-trace", session_id="feedback-session")
    adapter = _FeedbackMemoryAdapter(
        [trace],
        [
            {
                "run_id": trace.id,
                "key": "correctness",
                "score": 0.0,
                "comment": "The answer ignored the cancellation request.",
                "feedback_source": {"type": "evaluator"},
            },
            {
                "run_id": trace.id,
                "key": "user_score",
                "score": 0.0,
                "value": "thumbs_down",
                "feedback_source": {"type": "app"},
            },
            {
                "run_id": trace.id,
                "key": "helpfulness",
                "score": 1.0,
                "feedback_source": {"type": "evaluator"},
            },
        ],
    )
    client = TraceClient(adapter=adapter)
    session = adapter.get_session("feedback-session")

    signals, warnings = read_provider_feedback_signals(
        client,
        [session],
        policy=SignalPolicyConfig(),
        redact=Redactor().redact,
    )

    assert warnings == []
    assert any(
        signal.startswith("online_evaluator_failure:correctness:score=0.0")
        for signal in signals["feedback-session"]
    )
    assert "negative_user_feedback:user_score:score=0.0" in signals["feedback-session"]
    assert not any("helpfulness" in signal for signal in signals["feedback-session"])
    assert trace.id in adapter.client.requested_run_ids
