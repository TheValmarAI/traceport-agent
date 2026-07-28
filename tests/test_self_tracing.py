from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any

import pytest
from conftest import FixtureAnalyzer

from traceport_agent.core.self_tracing import (
    AgentTracer,
    SelfTracingSettings,
    load_self_tracing_settings,
)
from traceport_agent.core.state import StateStore


class FakeClient:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


class FakeRun:
    def __init__(self) -> None:
        self.metadata: dict[str, Any] = {}
        self.outputs: dict[str, Any] = {}

    def add_metadata(self, values: dict[str, Any]) -> None:
        self.metadata.update(values)

    def add_outputs(self, values: dict[str, Any]) -> None:
        self.outputs.update(values)


def _settings(*, api_key: str = "agent-key") -> SelfTracingSettings:
    return SelfTracingSettings(
        api_key=api_key,
        endpoint="https://agent.smith.example",
        workspace_id="agent-workspace",
        project="traceport-agent-observability",
    )


def test_dedicated_client_uses_only_prefixed_agent_values(config, monkeypatch) -> None:
    captured: dict[str, Any] = {}
    fake_client = FakeClient()

    def client_factory(**kwargs: Any) -> FakeClient:
        captured.update(kwargs)
        return fake_client

    monkeypatch.setattr("traceport_agent.core.self_tracing.Client", client_factory)
    tracer = AgentTracer.from_environment(
        config,
        environ={
            "LANGSMITH_API_KEY": "source-key",
            "LANGSMITH_ENDPOINT": "https://source.smith.example",
            "LANGSMITH_WORKSPACE_ID": "source-workspace",
            "LANGSMITH_PROJECT": "source-project-from-env",
            "TRACEPORT_AGENT_LANGSMITH_API_KEY": "agent-key",
            "TRACEPORT_AGENT_LANGSMITH_ENDPOINT": "https://agent.smith.example",
            "TRACEPORT_AGENT_LANGSMITH_WORKSPACE_ID": "agent-workspace",
            "TRACEPORT_AGENT_LANGSMITH_PROJECT": "agent-project",
        },
    )

    assert captured == {
        "api_url": "https://agent.smith.example",
        "api_key": "agent-key",
        "workspace_id": "agent-workspace",
    }
    assert tracer.settings is not None
    assert tracer.settings.project == "agent-project"
    tracer.close()
    assert fake_client.closed


def test_ordinary_langsmith_environment_never_enables_self_tracing(config, monkeypatch) -> None:
    calls: list[dict[str, Any]] = []

    @contextmanager
    def fake_tracing_context(**kwargs: Any):
        calls.append(kwargs)
        yield

    monkeypatch.setattr(
        "traceport_agent.core.self_tracing.tracing_context",
        fake_tracing_context,
    )
    tracer = AgentTracer.from_environment(
        config,
        environ={
            "LANGSMITH_API_KEY": "source-key",
            "LANGSMITH_ENDPOINT": "https://source.smith.example",
            "LANGSMITH_WORKSPACE_ID": "source-workspace",
            "LANGSMITH_PROJECT": "source-project",
            "LANGSMITH_TRACING": "true",
        },
    )

    assert not tracer.enabled
    with tracer.context():
        pass
    assert calls == [{"enabled": False}]


def test_partial_self_tracing_configuration_lists_missing_variables(config) -> None:
    with pytest.raises(ValueError) as error:
        load_self_tracing_settings(
            config,
            environ={
                "TRACEPORT_AGENT_LANGSMITH_API_KEY": "agent-key",
                "TRACEPORT_AGENT_LANGSMITH_PROJECT": "agent-project",
            },
        )

    message = str(error.value)
    assert "TRACEPORT_AGENT_LANGSMITH_ENDPOINT" in message
    assert "TRACEPORT_AGENT_LANGSMITH_WORKSPACE_ID" in message
    assert "LANGSMITH_API_KEY" not in message


def test_identical_source_and_self_tracing_destination_is_rejected(config) -> None:
    config.trace.provider = "langsmith"
    config.trace.project = "same-project"

    with pytest.raises(ValueError, match="same LangSmith endpoint, workspace, and project"):
        load_self_tracing_settings(
            config,
            environ={
                "LANGSMITH_API_KEY": "source-key",
                "LANGSMITH_ENDPOINT": "https://api.smith.langchain.com/",
                "LANGSMITH_WORKSPACE_ID": "same-workspace",
                "TRACEPORT_AGENT_LANGSMITH_API_KEY": "agent-key",
                "TRACEPORT_AGENT_LANGSMITH_ENDPOINT": "https://api.smith.langchain.com",
                "TRACEPORT_AGENT_LANGSMITH_WORKSPACE_ID": "same-workspace",
                "TRACEPORT_AGENT_LANGSMITH_PROJECT": "same-project",
            },
        )


def test_matching_endpoint_and_project_are_rejected_for_implicit_source_workspace(
    config,
) -> None:
    config.trace.provider = "langsmith"
    config.trace.project = "same-project"

    with pytest.raises(ValueError, match="same LangSmith endpoint, workspace, and project"):
        load_self_tracing_settings(
            config,
            environ={
                "LANGSMITH_API_KEY": "source-key",
                "LANGSMITH_ENDPOINT": "https://api.smith.langchain.com/",
                "TRACEPORT_AGENT_LANGSMITH_API_KEY": "agent-key",
                "TRACEPORT_AGENT_LANGSMITH_ENDPOINT": "https://api.smith.langchain.com",
                "TRACEPORT_AGENT_LANGSMITH_WORKSPACE_ID": "explicit-agent-workspace",
                "TRACEPORT_AGENT_LANGSMITH_PROJECT": "same-project",
            },
        )


def test_scan_traces_nested_operations_and_preserves_parent_in_workers(
    config,
    trace_client,
    tmp_path,
    monkeypatch,
) -> None:
    current_span: ContextVar[str | None] = ContextVar("current_span", default=None)
    spans: list[dict[str, Any]] = []
    contexts: list[dict[str, Any]] = []
    client = FakeClient()

    @contextmanager
    def fake_tracing_context(**kwargs: Any):
        contexts.append(kwargs)
        yield

    @contextmanager
    def fake_trace(name: str, **kwargs: Any):
        parent = current_span.get()
        token = current_span.set(name)
        run = FakeRun()
        spans.append(
            {
                "name": name,
                "parent": parent,
                "kwargs": kwargs,
                "run": run,
            }
        )
        try:
            yield run
        finally:
            current_span.reset(token)

    monkeypatch.setattr(
        "traceport_agent.core.self_tracing.tracing_context",
        fake_tracing_context,
    )
    monkeypatch.setattr("traceport_agent.core.self_tracing.trace", fake_trace)

    store = StateStore(tmp_path / "state", config.state_identity)
    store.initialize()
    store.write_overview_draft("# Agent Overview\n")
    store.approve_overview()
    tracer = AgentTracer(_settings(), client=client)  # type: ignore[arg-type]

    from traceport_agent.loop.run import run_scan

    report = run_scan(
        config,
        store,
        client=trace_client,
        analyzer=FixtureAnalyzer(),
        tracer=tracer,
    )

    names = [span["name"] for span in spans]
    assert report.status == "completed"
    assert contexts[0]["project_name"] == "traceport-agent-observability"
    assert contexts[0]["client"] is client
    assert "traceport-agent.scan" in names
    assert "traceport-agent.fetch" in names
    assert "traceport-agent.screen" in names
    assert "traceport-agent.investigate" in names
    assert "traceport-agent.issue-update" in names
    assert "traceport-agent.evaluator-test" in names
    assert "traceport-agent.regression-assertions" in names
    assert "traceport-agent.evaluate" not in names
    assert all(
        span["parent"] == "traceport-agent.scan"
        for span in spans
        if span["name"] == "traceport-agent.screen"
    )
    assert all(
        span["kwargs"]["project_name"] == "traceport-agent-observability"
        and span["kwargs"]["client"] is client
        for span in spans
    )


def test_self_tracing_credentials_are_not_persisted(
    config,
    trace_client,
    tmp_path,
    monkeypatch,
) -> None:
    secret = "agent-secret-that-must-not-be-written"

    @contextmanager
    def fake_tracing_context(**kwargs: Any):
        del kwargs
        yield

    @contextmanager
    def fake_trace(name: str, **kwargs: Any):
        del name, kwargs
        yield FakeRun()

    monkeypatch.setattr(
        "traceport_agent.core.self_tracing.tracing_context",
        fake_tracing_context,
    )
    monkeypatch.setattr("traceport_agent.core.self_tracing.trace", fake_trace)

    store = StateStore(tmp_path / "state", config.state_identity)
    store.initialize()
    store.write_overview_draft("# Agent Overview\n")
    store.approve_overview()
    tracer = AgentTracer(_settings(api_key=secret), client=FakeClient())  # type: ignore[arg-type]

    from traceport_agent.loop.run import run_scan

    run_scan(
        config,
        store,
        client=trace_client,
        analyzer=FixtureAnalyzer(),
        tracer=tracer,
    )

    persisted = "\n".join(
        path.read_text(encoding="utf-8") for path in Path(store.root).rglob("*") if path.is_file()
    )
    assert secret not in persisted
