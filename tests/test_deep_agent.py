from __future__ import annotations

from conftest import make_trace
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from traceport_agent.analyzer import compact_trace
from traceport_agent.config import AgentConfig
from traceport_agent.deep_agent import DeepAgentAnalyzer, create_traceport_agent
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


def test_fake_structured_model_can_flag_semantic_failure(tmp_path) -> None:
    trace = make_trace("semantic", clean_tool=True)
    record = compact_trace(trace, preview_chars=100, redact=Redactor().redact)
    config = AgentConfig.model_validate(
        {
            "trace": {"provider": "memory", "project": "demo"},
            "models": {"investigator": "fake:test"},
        }
    )
    fake_model = ToolCapableFakeModel(
        responses=[
            (
                '[{"trace_id":"semantic","category":"hallucination",'
                '"cluster_key":"hallucination:order-status",'
                '"title":"Unsupported order claim","reason":"No supporting tool result",'
                '"diagnosis":"The answer exceeds observed tool evidence.",'
                '"severity":"high","confidence":0.9,"source_locations":[]}]'
            )
        ]
    )
    config.models.investigator = fake_model  # type: ignore[assignment]
    config.models.screener = fake_model  # type: ignore[assignment]
    config.models.evaluator = fake_model  # type: ignore[assignment]
    store = StateStore(tmp_path / "state", config.state_identity)
    store.initialize()
    analyzer = DeepAgentAnalyzer(config, store, {trace.id: trace})

    findings = analyzer.screen_batch([record])

    assert len(findings) == 1
    assert findings[0].trace_id == "semantic"
    assert findings[0].category.value == "hallucination"
