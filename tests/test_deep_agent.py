from __future__ import annotations

import pytest
from conftest import make_trace
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from traceport.adapters.memory import MemoryAdapter

from traceport_agent.agents.coordinator import (
    DeepAgentAnalyzer,
    _structured_candidates,
    _validate_signal_assessments,
)
from traceport_agent.agents.investigator import create_investigator_agent
from traceport_agent.agents.screener import create_screener_agent
from traceport_agent.core.config import AgentConfig
from traceport_agent.core.models import (
    CandidateFinding,
    CandidateFindingBatch,
    CompactSessionRecord,
    SignalAssessment,
)
from traceport_agent.core.privacy import Redactor
from traceport_agent.core.state import StateStore
from traceport_agent.traceport_integration.compaction import compact_session


class ToolCapableFakeModel(FakeListChatModel):
    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        del tools, tool_choice, kwargs
        return self


def test_real_direct_deep_agent_graphs_compile(tmp_path) -> None:
    config = AgentConfig.model_validate(
        {
            "trace": {"provider": "memory", "project": "demo"},
            "models": {"investigator": "fake:test"},
        }
    )
    fake_model = ToolCapableFakeModel(responses=["[]"])
    config.models.investigator = fake_model  # type: ignore[assignment]
    config.models.screener = fake_model  # type: ignore[assignment]
    config.models.evaluator = fake_model  # type: ignore[assignment]
    store = StateStore(tmp_path / "state", config.state_identity)
    store.initialize()

    screener = create_screener_agent(config, store, {}, {})
    investigator = create_investigator_agent(config, store, {}, {}, set(), None)

    assert type(screener).__name__ == "CompiledStateGraph"
    assert type(investigator).__name__ == "CompiledStateGraph"


def test_structured_agent_can_flag_semantic_failure(tmp_path, monkeypatch) -> None:
    trace = make_trace("semantic", session_id="session-semantic", clean_tool=True)
    session = MemoryAdapter([trace]).get_session("session-semantic")
    record = compact_session(
        session,
        message_chars=100,
        total_chars=1_000,
        redact=Redactor().redact,
    )
    config = AgentConfig.model_validate(
        {
            "trace": {"provider": "memory", "project": "demo"},
            "models": {"investigator": "fake:test"},
        }
    )
    finding = CandidateFinding.model_validate(
        {
            "session_id": "session-semantic",
            "category": "hallucination",
            "cluster_key": "hallucination:order-status",
            "title": "Unsupported order claim",
            "reason": "No supporting tool result",
            "diagnosis": "The answer exceeds observed tool evidence.",
            "severity": "high",
            "confidence": 0.9,
            "source_locations": [],
        }
    )

    invoked: list[dict[str, object]] = []

    class StructuredAgent:
        def invoke(self, inputs, config):
            invoked.append({"inputs": inputs, "config": config})
            return {"structured_response": CandidateFindingBatch(findings=[finding])}

    monkeypatch.setattr(
        "traceport_agent.agents.coordinator.create_screener_agent",
        lambda *args, **kwargs: StructuredAgent(),
    )
    store = StateStore(tmp_path / "state", config.state_identity)
    store.initialize()
    analyzer = DeepAgentAnalyzer(config, store, {session.id: session})

    findings = analyzer.screen_batch([record])

    assert len(findings) == 1
    assert findings[0].session_id == "session-semantic"
    assert findings[0].category.value == "hallucination"
    assert "Delegate" not in str(invoked[0]["inputs"])


def test_structured_candidates_accepts_validated_model_and_mapping() -> None:
    finding = CandidateFinding.model_validate(
        {
            "session_id": "session-semantic",
            "category": "hallucination",
            "cluster_key": "hallucination:order-status",
            "title": "Unsupported order claim",
            "reason": "No supporting tool result",
            "diagnosis": "The answer exceeds observed tool evidence.",
            "severity": "high",
            "confidence": 0.9,
        }
    )
    batch = CandidateFindingBatch(findings=[finding])

    assert _structured_candidates({"structured_response": batch}) == [finding]
    assert _structured_candidates({"structured_response": batch.model_dump(mode="json")}) == [
        finding
    ]


def test_investigator_can_refute_a_screening_candidate(tmp_path) -> None:
    trace = make_trace("refuted", session_id="session-refuted", clean_tool=True)
    session = MemoryAdapter([trace]).get_session("session-refuted")
    config = AgentConfig.model_validate(
        {
            "trace": {"provider": "memory", "project": "demo"},
            "models": {"investigator": "fake:test"},
        }
    )
    store = StateStore(tmp_path / "state", config.state_identity)
    store.initialize()
    candidate = CandidateFinding(
        session_id=session.id,
        category="feature_gap",
        cluster_key="feature_gap:upload",
        title="Possible missing upload flow",
        reason="The user requested an upload link.",
        diagnosis="Screening candidate pending focused investigation.",
        severity="low",
        confidence=0.7,
    )

    class RefutingAgent:
        def invoke(self, inputs, config):
            del inputs, config
            return {"structured_response": CandidateFindingBatch()}

    analyzer = DeepAgentAnalyzer(config, store, {session.id: session})
    analyzer._investigator_agent = RefutingAgent()

    assert analyzer.investigate(candidate, session) is None


def test_missing_or_invalid_structured_response_is_rejected() -> None:
    with pytest.raises(ValueError, match="required CandidateFindingBatch"):
        _structured_candidates({"messages": []})

    with pytest.raises(ValueError, match="invalid CandidateFindingBatch"):
        _structured_candidates(
            {
                "structured_response": {
                    "findings": [
                        {
                            "finding": "Wrong field names",
                            "confidence": 0.9,
                            "cluster": "wrong",
                        }
                    ]
                }
            }
        )


def test_deterministic_signals_require_exact_llm_assessments() -> None:
    record = CompactSessionRecord(
        session_id="session-1",
        trace_ids=["trace-1"],
        provider="memory",
        project="demo",
        status="ERROR",
        signals=["explicit_error:tool:lookup_order"],
    )

    with pytest.raises(ValueError, match="missing session-1::explicit_error"):
        _validate_signal_assessments([record], CandidateFindingBatch())

    counts = _validate_signal_assessments(
        [record],
        CandidateFindingBatch(
            signal_assessments=[
                SignalAssessment(
                    session_id="session-1",
                    signal="explicit_error",
                    outcome="handled",
                )
            ]
        ),
    )
    assert counts == {"supports_finding": 0, "handled": 1}


def test_signal_assessments_reject_absent_families_and_duplicates() -> None:
    record = CompactSessionRecord(
        session_id="session-1",
        trace_ids=["trace-1"],
        provider="memory",
        project="demo",
        status="ERROR",
        signals=["explicit_error:tool:upload_asset"],
    )
    batch = CandidateFindingBatch(
        signal_assessments=[
            SignalAssessment(
                session_id="session-1",
                signal="explicit_error",
                outcome="handled",
            ),
            SignalAssessment(
                session_id="session-1",
                signal="timeout",
                outcome="handled",
            ),
        ]
    )

    with pytest.raises(ValueError, match="unexpected session-1::timeout"):
        _validate_signal_assessments([record], batch)

    batch.signal_assessments[1].signal = "explicit_error"
    with pytest.raises(ValueError, match="duplicate"):
        _validate_signal_assessments([record], batch)


def test_supports_finding_assessment_requires_a_finding_for_that_session() -> None:
    record = CompactSessionRecord(
        session_id="session-1",
        trace_ids=["trace-1"],
        provider="memory",
        project="demo",
        status="ERROR",
        signals=["explicit_error:tool:upload_asset"],
    )
    batch = CandidateFindingBatch(
        signal_assessments=[
            SignalAssessment(
                session_id="session-1",
                signal="explicit_error",
                outcome="supports_finding",
            )
        ]
    )

    with pytest.raises(ValueError, match="require one for that session"):
        _validate_signal_assessments([record], batch)


def test_direct_agents_receive_only_their_tools_and_context(tmp_path, monkeypatch) -> None:
    import deepagents

    config = AgentConfig.model_validate(
        {
            "trace": {"provider": "memory", "project": "demo"},
            "models": {"investigator": "fake:test"},
            "agent": {
                "description": (
                    "A winery operations assistant that must ground claims in uploaded evidence."
                )
            },
        }
    )
    store = StateStore(tmp_path / "state", config.state_identity)
    store.initialize()
    captured: list[dict[str, object]] = []

    def fake_create_deep_agent(**kwargs):
        captured.append(kwargs)
        return object()

    monkeypatch.setattr(deepagents, "create_deep_agent", fake_create_deep_agent)

    create_screener_agent(config, store, {}, {})
    telemetry_path = tmp_path / "telemetry"
    telemetry_path.mkdir()
    create_investigator_agent(
        config,
        store,
        {},
        {},
        set(),
        None,
        telemetry_path,
    )

    description = config.agent.normalized_description or ""
    assert {agent["name"] for agent in captured} == {
        "session-screener",
        "issue-investigator",
    }
    assert all(description in str(agent["system_prompt"]) for agent in captured)
    assert all(agent["subagents"] == [] for agent in captured)
    screener = next(agent for agent in captured if agent["name"] == "session-screener")
    investigator = next(agent for agent in captured if agent["name"] == "issue-investigator")
    assert "deterministic signals" in str(screener["system_prompt"])
    assert "feature_gap" in str(screener["system_prompt"])
    assert "A workaround does not by itself make the interaction successful" in str(
        screener["system_prompt"]
    )
    assert "prefer a low-confidence feature_gap candidate" in str(screener["system_prompt"])
    assert "get_message_chunk" in str(investigator["system_prompt"])
    assert "do not read every chunk by default" in str(investigator["system_prompt"])
    assert "/telemetry/index.json" in str(investigator["system_prompt"])
    assert "use grep" in str(investigator["system_prompt"])
    assert "/telemetry/" in investigator["backend"].routes
    assert "/telemetry/**" in investigator["permissions"][0].paths
    assert {tool.name for tool in investigator["tools"]} >= {  # type: ignore[union-attr]
        "get_session_context",
        "get_message_chunk",
    }
    assert "get_message_chunk" not in {  # type: ignore[union-attr]
        tool.name for tool in screener["tools"]
    }
    assert {
        tool.name
        for tool in screener["tools"]  # type: ignore[union-attr]
    } == {"list_scan_records", "get_session_transcript"}
    assert all(
        agent["response_format"].schema is CandidateFindingBatch  # type: ignore[union-attr]
        for agent in captured
    )
