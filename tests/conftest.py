from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from traceport import Span, SpanKind, Status, Trace
from traceport.adapters.memory import MemoryAdapter
from traceport.client import TraceClient

from traceport_agent.config import AgentConfig


def make_trace(
    trace_id: str,
    *,
    repeated_calls: int = 0,
    clean_tool: bool = False,
    pii_output: bool = False,
    minutes_ago: int = 0,
) -> Trace:
    started = datetime.now(UTC) - timedelta(minutes=minutes_ago)
    spans: list[Span] = [
        Span(
            id=f"{trace_id}-root",
            trace_id=trace_id,
            name="agent",
            span_kind=SpanKind.AGENT,
            start_time=started,
            status=Status.OK,
            inputs={"messages": [{"role": "user", "content": "Find order 42"}]},
            outputs={
                "messages": [
                    {
                        "role": "assistant",
                        "content": (
                            "Customer: jane@example.com" if pii_output else "Order 42 is ready."
                        ),
                    }
                ]
            },
        )
    ]
    tool_count = repeated_calls or (1 if clean_tool else 0)
    for index in range(tool_count):
        spans.append(
            Span(
                id=f"{trace_id}-tool-{index}",
                trace_id=trace_id,
                parent_id=f"{trace_id}-root",
                name="lookup_order",
                span_kind=SpanKind.TOOL,
                start_time=started + timedelta(seconds=index + 1),
                status=Status.OK,
                inputs={"order_id": 42},
                outputs={"status": "ready"},
            )
        )
    return Trace(
        id=trace_id,
        provider="memory",
        project="demo",
        start_time=started,
        status=Status.OK,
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
