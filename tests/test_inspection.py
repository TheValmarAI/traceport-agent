from __future__ import annotations

import json

from traceport import AgentSpan, Span, SpanKind, Status, TokenUsage, Trace
from traceport.adapters.memory import MemoryAdapter
from traceport.inspection import build_transcript_view, effective_token_total

from traceport_agent.core.privacy import Redactor
from traceport_agent.traceport_integration.compaction import compact_session
from traceport_agent.traceport_integration.inspection import bounded_session_context


def test_message_views_bound_system_prompts_and_expand_only_selected_indexes() -> None:
    events = [
        AgentSpan(name="system", type="system_prompt", content="S" * 5_000),
        AgentSpan(name="user", type="human_message", content="hello"),
    ]

    bounded = build_transcript_view(
        kind="trace",
        identifier="trace-1",
        provider="memory",
        project="demo",
        trace_ids=["trace-1"],
        events=events,
        transform=Redactor().redact,
    )
    expanded = build_transcript_view(
        kind="trace",
        identifier="trace-1",
        provider="memory",
        project="demo",
        trace_ids=["trace-1"],
        events=events,
        transform=Redactor().redact,
        expand={0},
    )

    assert bounded.messages[0].truncated is True
    assert bounded.messages[0].omitted_chars == 3_500
    assert "3500 characters omitted" in bounded.messages[0].content
    assert bounded.messages[1].truncated is False
    assert expanded.messages[0].content == "S" * 5_000
    assert expanded.messages[0].truncated is False


def test_effective_tokens_ignore_copied_middleware_usage() -> None:
    usage = TokenUsage(input=24_704, output=39, total=24_743)
    trace = Trace(
        id="trace-1",
        provider="memory",
        project="demo",
        status=Status.OK,
        token_usage=TokenUsage(total=247_430),
        spans=[
            Span(
                id="llm",
                trace_id="trace-1",
                name="model",
                span_kind=SpanKind.LLM,
                token_usage=usage,
                inputs={"messages": [{"role": "user", "content": "hello"}]},
                outputs={"messages": [{"role": "assistant", "content": "hi"}]},
            ),
            *[
                Span(
                    id=f"middleware-{index}",
                    trace_id="trace-1",
                    name="middleware",
                    span_kind=SpanKind.CHAIN,
                    token_usage=usage,
                )
                for index in range(9)
            ],
        ],
    )

    session = MemoryAdapter([trace]).get_session("trace:trace-1")
    record = compact_session(
        session,
        message_chars=500,
        total_chars=2_000,
        redact=Redactor().redact,
    )

    assert effective_token_total(trace) == 24_743
    assert record.tokens == 24_743
    assert "context_explosion" not in record.signals


def test_investigator_session_context_is_bounded_and_content_free_for_spans() -> None:
    secret_tail = "THE-END"
    system = "S" * 10_000 + secret_tail
    trace = Trace(
        id="trace-1",
        provider="memory",
        project="demo",
        spans=[
            Span(
                id="llm",
                trace_id="trace-1",
                name="model",
                span_kind=SpanKind.LLM,
                inputs={"messages": [{"role": "system", "content": system}]},
                outputs={"messages": [{"role": "assistant", "content": "done"}]},
            )
        ],
    )

    session = MemoryAdapter([trace]).get_session("trace:trace-1")
    payload = json.loads(
        bounded_session_context(
            session,
            redact=Redactor().redact,
            per_message_chars=1_000,
            total_chars=2_000,
        )
    )

    assert payload["messages"][0]["truncated"] is True
    assert len(payload["messages"][0]["content"]) < 1_100
    assert payload["messages"][0]["content"].endswith(secret_tail)
    assert payload["session_id"] == "trace:trace-1"
    assert "inputs" not in payload["traces"][0]["spans"][0]
    assert payload["content_policy"]["full_content_available_to_model"] is False


def test_investigator_session_context_enforces_total_budget_for_many_messages() -> None:
    messages = [
        {
            "role": "user" if index % 2 == 0 else "assistant",
            "content": f"message-{index}-" + ("x" * 500),
        }
        for index in range(200)
    ]
    trace = Trace(
        id="trace-many",
        provider="memory",
        project="demo",
        spans=[
            Span(
                id="agent",
                trace_id="trace-many",
                name="agent",
                span_kind=SpanKind.AGENT,
                inputs={"messages": messages},
            )
        ],
    )
    session = MemoryAdapter([trace]).get_session("trace:trace-many")

    context = bounded_session_context(
        session,
        redact=Redactor().redact,
        per_message_chars=4_000,
        total_chars=30_000,
    )

    assert len(context) <= 30_000
    assert isinstance(json.loads(context), dict)
