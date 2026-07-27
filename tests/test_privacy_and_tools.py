from __future__ import annotations

import json

import pytest
from conftest import make_trace

from traceport_agent.analyzer import compact_trace
from traceport_agent.deep_agent import AgentToolbox
from traceport_agent.privacy import Redactor


def test_redaction_happens_before_compact_persistence() -> None:
    trace = make_trace("pii", pii_output=True)
    redactor = Redactor()
    record = compact_trace(trace, preview_chars=500, redact=redactor.redact)
    assert record.output_preview == "Customer: [REDACTED]"
    assert "jane@example.com" not in record.model_dump_json()
    assert redactor.redact("api_key=supersecret") == "[REDACTED]"


def test_screener_surface_has_no_full_trace_and_investigator_is_flag_gated() -> None:
    trace = make_trace("trace-1", repeated_calls=3)
    record = compact_trace(trace, preview_chars=100, redact=Redactor().redact)
    toolbox = AgentToolbox({"trace-1": record}, {"trace-1": trace}, set())

    assert [step["index"] for step in record.trajectory] == list(range(5))
    assert [step["role"] for step in record.trajectory] == [
        "human",
        "ai",
        "tool",
        "tool",
        "tool",
    ]
    assert "feedback" not in record.model_dump()
    listed = json.loads(toolbox.list_scan_records(["trace-1"]))
    assert listed[0]["trace_id"] == "trace-1"
    assert "spans" not in listed[0]
    assert "Find order 42" not in toolbox.get_trajectory("trace-1")
    with pytest.raises(PermissionError):
        toolbox.get_trace_context("trace-1")
    assert toolbox.full_trace_reads == []

    toolbox.flagged.add("trace-1")
    full = toolbox.get_trace_context("trace-1")
    assert '"trace-1"' in full
    assert toolbox.full_trace_reads == ["trace-1"]
