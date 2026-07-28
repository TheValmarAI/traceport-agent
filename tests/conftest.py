from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from traceport import Span, SpanKind, Status, Trace
from traceport.adapters.memory import MemoryAdapter
from traceport.client import TraceClient

from traceport_agent.core.config import AgentConfig
from traceport_agent.core.models import CandidateFinding, CompactSessionRecord


class FixtureAnalyzer:
    """Deterministic test double for scan lifecycle tests, not production detection."""

    def screen_batch(self, records: list[CompactSessionRecord]) -> list[CandidateFinding]:
        return [
            CandidateFinding(
                session_id=record.session_id,
                category="failed_error_recovery",
                cluster_key="failed_error_recovery:order-service",
                title="Order service recovery failed",
                reason="Synthetic lifecycle-test finding.",
                diagnosis="Synthetic lifecycle-test diagnosis.",
                severity="high",
                confidence=1.0,
            )
            for record in records
            if record.status == "ERROR"
        ]

    def investigate(
        self,
        candidate: CandidateFinding,
        session: object,
    ) -> CandidateFinding:
        del session
        return candidate


@pytest.fixture(autouse=True)
def disable_live_self_tracing(monkeypatch) -> None:
    """Keep ignored developer credentials and tracing out of unit tests."""
    for key in (
        "TRACEPORT_AGENT_LANGSMITH_API_KEY",
        "TRACEPORT_AGENT_LANGSMITH_ENDPOINT",
        "TRACEPORT_AGENT_LANGSMITH_WORKSPACE_ID",
        "TRACEPORT_AGENT_LANGSMITH_PROJECT",
    ):
        monkeypatch.setenv(key, "")


def make_trace(
    trace_id: str,
    *,
    session_id: str | None = None,
    repeated_calls: int = 0,
    clean_tool: bool = False,
    pii_output: bool = False,
    minutes_ago: int = 0,
    system_prompt: str | None = None,
    human_message: str = "Find order 42",
    ai_message: str | None = None,
) -> Trace:
    started = datetime.now(UTC) - timedelta(minutes=minutes_ago)
    input_messages = []
    if system_prompt is not None:
        input_messages.append({"role": "system", "content": system_prompt})
    input_messages.append({"role": "user", "content": human_message})
    spans: list[Span] = [
        Span(
            id=f"{trace_id}-root",
            trace_id=trace_id,
            name="agent",
            span_kind=SpanKind.AGENT,
            start_time=started,
            status=Status.OK,
            inputs={"messages": input_messages},
            outputs={
                "messages": [
                    {
                        "role": "assistant",
                        "content": (
                            "Customer: jane@example.com"
                            if pii_output
                            else (ai_message or "Order 42 is ready.")
                        ),
                    }
                ]
            },
        )
    ]
    tool_count = repeated_calls or (1 if clean_tool else 0)
    for index in range(tool_count):
        failed = repeated_calls > 0
        spans.append(
            Span(
                id=f"{trace_id}-tool-{index}",
                trace_id=trace_id,
                parent_id=f"{trace_id}-root",
                name="lookup_order",
                span_kind=SpanKind.TOOL,
                start_time=started + timedelta(seconds=index + 1),
                status=Status.ERROR if failed else Status.OK,
                status_message="Order service failed." if failed else None,
                inputs={"order_id": 42},
                outputs={"error": "Order service failed."} if failed else {"status": "ready"},
            )
        )
    return Trace(
        id=trace_id,
        session_id=session_id,
        provider="memory",
        project="demo",
        start_time=started,
        status=Status.ERROR if repeated_calls else Status.OK,
        spans=spans,
    )


@pytest.fixture
def trace_client() -> TraceClient:
    traces = [
        make_trace("bad-1", repeated_calls=3, minutes_ago=5),
        make_trace("bad-2", repeated_calls=4, minutes_ago=4),
        make_trace("good-1", clean_tool=True, minutes_ago=3),
        make_trace("good-2", clean_tool=True, minutes_ago=2),
        make_trace("good-3", clean_tool=True, minutes_ago=1),
    ]
    return TraceClient(adapter=MemoryAdapter(traces))


@pytest.fixture
def config() -> AgentConfig:
    return AgentConfig.model_validate(
        {
            "trace": {"provider": "memory", "project": "demo"},
            "models": {"investigator": "fake:test"},
            "repository": {"url": None},
        }
    )
