from __future__ import annotations

import json

from conftest import make_trace
from traceport.adapters.memory import MemoryAdapter

from traceport_agent.agents.environment import build_agent_environment
from traceport_agent.core.config import AgentConfig
from traceport_agent.core.privacy import Redactor
from traceport_agent.traceport_integration.workspace import temporary_telemetry_workspace


def test_temporary_workspace_contains_all_redacted_trace_files_then_disappears() -> None:
    first = make_trace("trace-one", session_id="session-one")
    first.spans[0].inputs["api_key"] = "secret-source-key"
    first.spans[0].outputs["owner"] = "jane@example.com"
    second = make_trace("trace-two", session_id="session-two")
    second.spans[0].inputs["loose_credential"] = (
        "pylf_v2_us_00000000-0000-0000-0000-000000000000_example"
    )
    adapter = MemoryAdapter([first, second])
    sessions = [
        adapter.get_session("session-one"),
        adapter.get_session("session-two"),
    ]

    with temporary_telemetry_workspace(sessions, redactor=Redactor()) as root:
        workspace_path = root
        index = json.loads((root / "index.json").read_text(encoding="utf-8"))
        trace_files = sorted((root / "traces").glob("*.json"))
        combined = "\n".join(path.read_text(encoding="utf-8") for path in trace_files)

        assert len(index["sessions"]) == 2
        assert len(trace_files) == 2
        assert "trace-one" in combined
        assert "trace-two" in combined
        assert "Find order 42" in combined
        assert "secret-source-key" not in combined
        assert "pylf_v2_us_" not in combined
        assert "jane@example.com" not in combined
        assert combined.count("[REDACTED]") >= 2

        config = AgentConfig.model_validate(
            {
                "trace": {"provider": "memory", "project": "demo"},
                "models": {"investigator": "fake:test"},
            }
        )
        backend, *_ = build_agent_environment(
            config,
            repository_path=None,
            telemetry_path=root,
        )
        grep_result = backend.grep("Find order", path="/telemetry/")
        assert grep_result.error is None
        assert len(grep_result.matches) == 2

    assert not workspace_path.exists()
