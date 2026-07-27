from __future__ import annotations

import pytest
from conftest import make_trace
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from traceport.adapters.memory import MemoryAdapter

from traceport_agent.analyzer import compact_session
from traceport_agent.config import AgentConfig
from traceport_agent.deep_agent import (
    DeepAgentAnalyzer,
    _structured_candidates,
    _validate_signal_reviews,
    create_traceport_agent,
)
from traceport_agent.models import (
    CandidateFinding,
    CandidateFindingBatch,
    CompactSessionRecord,
    SignalReview,
)
from traceport_agent.privacy import Redactor
from traceport_agent.state import StateStore


class ToolCapableFakeModel(FakeListChatModel):
    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        del tools, tool_choice, kwargs
        return self


def test_real_deep_agents_graph_compiles_with_restricted_subagents(tmp_path) -> None:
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

    graph = create_traceport_agent(config, store, {}, {}, set(), None)

    assert type(graph).__name__ == "CompiledStateGraph"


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

    class StructuredAgent:
        def invoke(self, inputs, config):
            del inputs, config
            return {"structured_response": CandidateFindingBatch(findings=[finding])}

    monkeypatch.setattr(
        "traceport_agent.deep_agent.create_traceport_agent",
        lambda *args, **kwargs: StructuredAgent(),
    )
    store = StateStore(tmp_path / "state", config.state_identity)
    store.initialize()
    analyzer = DeepAgentAnalyzer(config, store, {session.id: session})

    findings = analyzer.screen_batch([record])

    assert len(findings) == 1
    assert findings[0].session_id == "session-semantic"
    assert findings[0].category.value == "hallucination"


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
    analyzer._agent = RefutingAgent()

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


def test_high_priority_signals_require_explicit_semantic_disposition() -> None:
    record = CompactSessionRecord(
        session_id="session-1",
        trace_ids=["trace-1"],
        provider="memory",
        project="demo",
        status="ERROR",
        signals=["explicit_error:tool:lookup_order"],
    )

    with pytest.raises(ValueError, match="did not disposition"):
        _validate_signal_reviews([record], CandidateFindingBatch())

    _validate_signal_reviews(
        [record],
        CandidateFindingBatch(
            signal_reviews=[
                SignalReview(
                    session_id="session-1",
                    signal="explicit_error",
                    disposition="benign",
                    reason="The agent reported the upstream failure clearly and stopped safely.",
                )
            ]
        ),
    )


def test_signal_reviews_allow_extra_benign_checks_but_not_other_sessions() -> None:
    record = CompactSessionRecord(
        session_id="session-1",
        trace_ids=["trace-1"],
        provider="memory",
        project="demo",
        status="ERROR",
        signals=["explicit_error:tool:upload_asset"],
    )
    batch = CandidateFindingBatch(
        signal_reviews=[
            SignalReview(
                session_id="session-1",
                signal="explicit_error",
                disposition="benign",
                reason="The agent clearly reported the failed upload and stopped safely.",
            ),
            SignalReview(
                session_id="session-1",
                signal="semantic_observation",
                disposition="benign",
                reason="An additional behavior check found no separate task failure.",
            ),
        ]
    )

    _validate_signal_reviews([record], batch)

    batch.signal_reviews[1].session_id = "session-2"
    with pytest.raises(ValueError, match="outside its current session batch"):
        _validate_signal_reviews([record], batch)


def test_agent_description_and_structured_strategy_reach_deep_agents(tmp_path, monkeypatch) -> None:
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
            "issues": {
                "ordinary_min_evidence_sessions": 3,
                "safety_min_evidence_sessions": 2,
                "existing_min_evidence_sessions": 1,
            },
        }
    )
    store = StateStore(tmp_path / "state", config.state_identity)
    store.initialize()
    captured: dict[str, object] = {}

    def fake_create_deep_agent(**kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(deepagents, "create_deep_agent", fake_create_deep_agent)

    create_traceport_agent(config, store, {}, {}, set(), None)

    description = config.agent.normalized_description or ""
    assert description in str(captured["system_prompt"])
    assert "Ordinary issues require 3" in str(captured["system_prompt"])
    assert {
        subagent["name"]
        for subagent in captured["subagents"]  # type: ignore[union-attr]
    } == {"session-screener", "issue-investigator"}
    assert all(
        description in str(subagent["system_prompt"])
        for subagent in captured["subagents"]  # type: ignore[union-attr]
    )
    screener = next(
        subagent
        for subagent in captured["subagents"]  # type: ignore[union-attr]
        if subagent["name"] == "session-screener"
    )
    investigator = next(
        subagent
        for subagent in captured["subagents"]  # type: ignore[union-attr]
        if subagent["name"] == "issue-investigator"
    )
    assert "online evaluator failures" in str(screener["system_prompt"])
    assert "feature_gap" in str(screener["system_prompt"])
    assert "get_message_chunk" in str(investigator["system_prompt"])
    assert "do not read every chunk by default" in str(investigator["system_prompt"])
    assert {tool.name for tool in investigator["tools"]} >= {  # type: ignore[union-attr]
        "get_session_context",
        "get_message_chunk",
    }
    assert "get_message_chunk" not in {  # type: ignore[union-attr]
        tool.name for tool in screener["tools"]
    }
    response_format = captured["response_format"]
    assert response_format.schema is CandidateFindingBatch  # type: ignore[union-attr]
