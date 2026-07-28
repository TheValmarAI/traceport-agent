from __future__ import annotations

import json

import pytest
from conftest import make_trace
from traceport.adapters.memory import MemoryAdapter

from traceport_agent.agents.toolbox import AgentToolbox
from traceport_agent.core.privacy import Redactor
from traceport_agent.traceport_integration.compaction import compact_session


def test_redaction_happens_before_compact_persistence() -> None:
    trace = make_trace("pii", session_id="session-pii", pii_output=True)
    session = MemoryAdapter([trace]).get_session("session-pii")
    redactor = Redactor()
    record = compact_session(
        session,
        message_chars=500,
        total_chars=2_000,
        redact=redactor.redact,
    )
    assert record.transcript[-1]["content"] == "Customer: [REDACTED]"
    assert "jane@example.com" not in record.model_dump_json()
    assert redactor.redact("api_key=supersecret") == "[REDACTED]"


def test_screener_sees_bounded_session_and_investigator_is_flag_gated() -> None:
    trace = make_trace("trace-1", session_id="session-1", repeated_calls=3)
    session = MemoryAdapter([trace]).get_session("session-1")
    record = compact_session(
        session,
        message_chars=100,
        total_chars=1_000,
        redact=Redactor().redact,
    )
    toolbox = AgentToolbox({"session-1": record}, {"session-1": session}, set())

    assert [message["index"] for message in record.transcript] == list(range(5))
    assert [message["role"] for message in record.transcript] == [
        "human",
        "ai",
        "tool",
        "tool",
        "tool",
    ]
    listed = json.loads(toolbox.list_scan_records(["session-1"]))
    assert listed[0]["session_id"] == "session-1"
    assert "spans" not in listed[0]
    assert "transcript" not in listed[0]
    transcript = json.loads(toolbox.get_session_transcript("session-1"))
    assert transcript[0]["content"] == "Find order 42"
    with pytest.raises(PermissionError):
        toolbox.get_session_context("session-1")
    with pytest.raises(PermissionError):
        toolbox.get_message_chunk("session-1", 0)
    assert toolbox.session_context_reads == []

    toolbox.flagged.add("session-1")
    bounded = json.loads(toolbox.get_session_context("session-1"))
    assert bounded["session_id"] == "session-1"
    assert bounded["trace_ids"] == ["trace-1"]
    assert bounded["content_policy"]["full_content_available_to_model"] is False
    assert "inputs" not in bounded["traces"][0]["spans"][0]
    assert toolbox.session_context_reads == ["session-1"]


def test_investigator_message_chunks_are_redacted_bounded_and_budgeted() -> None:
    message = "BEGIN-" + "A" * 200 + " api_key=supersecret " + "B" * 300 + "IMPORTANT-END"
    trace = make_trace(
        "trace-chunk",
        session_id="session-chunk",
        human_message=message,
    )
    session = MemoryAdapter([trace]).get_session("session-chunk")
    record = compact_session(
        session,
        message_chars=100,
        total_chars=1_000,
        redact=Redactor().redact,
    )
    toolbox = AgentToolbox(
        {"session-chunk": record},
        {"session-chunk": session},
        {"session-chunk"},
        investigator_message_chars=100,
        investigator_total_chars=150,
    )

    assert record.transcript[0]["content"].startswith("BEGIN-")
    assert record.transcript[0]["content"].endswith("IMPORTANT-END")

    first = json.loads(toolbox.get_message_chunk("session-chunk", 0, offset=190, max_chars=500))
    assert "[REDACTED]" in first["content"]
    assert "supersecret" not in first["content"]
    assert first["has_more"] is True
    assert first["budget_remaining"] == 50

    second = json.loads(toolbox.get_message_chunk("session-chunk", 0, offset=290, max_chars=100))
    assert len(second["content"]) == 50
    assert second["budget_remaining"] == 0
    with pytest.raises(PermissionError, match="budget is exhausted"):
        toolbox.get_message_chunk("session-chunk", 0, offset=340, max_chars=1)
    assert [read["message_index"] for read in toolbox.message_chunk_reads] == [0, 0]
