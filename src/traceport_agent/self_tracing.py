"""Optional, isolated LangSmith tracing for Traceport Agent itself."""

from __future__ import annotations

import os
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Literal
from urllib.parse import urlparse

from langsmith import Client
from langsmith.run_helpers import trace, tracing_context

from traceport_agent.config import AgentConfig

_DEFAULT_LANGSMITH_ENDPOINT = "https://api.smith.langchain.com"
_ENV_KEYS = (
    "TRACEPORT_AGENT_LANGSMITH_API_KEY",
    "TRACEPORT_AGENT_LANGSMITH_ENDPOINT",
    "TRACEPORT_AGENT_LANGSMITH_WORKSPACE_ID",
    "TRACEPORT_AGENT_LANGSMITH_PROJECT",
)


@dataclass(frozen=True)
class SelfTracingSettings:
    """Complete environment-only destination for Agent self-tracing."""

    api_key: str
    endpoint: str
    workspace_id: str
    project: str


def load_self_tracing_settings(
    config: AgentConfig,
    *,
    environ: Mapping[str, str] | None = None,
) -> SelfTracingSettings | None:
    """Load an all-or-nothing Agent tracing destination without source fallbacks."""
    environment = os.environ if environ is None else environ
    values = {key: environment.get(key, "").strip() for key in _ENV_KEYS}
    configured = [key for key, value in values.items() if value]
    if not configured:
        return None
    missing = [key for key, value in values.items() if not value]
    if missing:
        raise ValueError(
            "Incomplete Traceport Agent self-tracing configuration; missing: " + ", ".join(missing)
        )

    endpoint = values["TRACEPORT_AGENT_LANGSMITH_ENDPOINT"]
    parsed = urlparse(endpoint)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("TRACEPORT_AGENT_LANGSMITH_ENDPOINT must be an absolute HTTP(S) URL.")
    if parsed.username or parsed.password:
        raise ValueError(
            "TRACEPORT_AGENT_LANGSMITH_ENDPOINT must not contain embedded credentials."
        )

    settings = SelfTracingSettings(
        api_key=values["TRACEPORT_AGENT_LANGSMITH_API_KEY"],
        endpoint=endpoint,
        workspace_id=values["TRACEPORT_AGENT_LANGSMITH_WORKSPACE_ID"],
        project=values["TRACEPORT_AGENT_LANGSMITH_PROJECT"],
    )
    _reject_source_destination_collision(config, settings, environment)
    return settings


class AgentTracer:
    """Create LangSmith spans with a dedicated client and explicit project."""

    def __init__(
        self,
        settings: SelfTracingSettings | None,
        *,
        client: Client | None = None,
    ) -> None:
        self.settings = settings
        self.client = (
            client
            if client is not None
            else Client(
                api_url=settings.endpoint,
                api_key=settings.api_key,
                workspace_id=settings.workspace_id,
            )
            if settings is not None
            else None
        )

    @classmethod
    def from_environment(
        cls,
        config: AgentConfig,
        *,
        environ: Mapping[str, str] | None = None,
    ) -> AgentTracer:
        """Construct a disabled or explicitly configured tracer."""
        return cls(load_self_tracing_settings(config, environ=environ))

    @property
    def enabled(self) -> bool:
        """Return whether the dedicated destination is configured."""
        return self.settings is not None

    @contextmanager
    def context(self) -> Iterator[None]:
        """Override ambient LangSmith tracing for the complete scan."""
        if self.settings is None:
            with tracing_context(enabled=False):
                yield
            return
        with tracing_context(
            project_name=self.settings.project,
            tags=["traceport-agent"],
            metadata={"component": "traceport-agent"},
            enabled=True,
            client=self.client,
        ):
            yield

    @contextmanager
    def span(
        self,
        name: str,
        *,
        run_type: Literal[
            "tool",
            "chain",
            "llm",
            "retriever",
            "embedding",
            "prompt",
            "parser",
        ] = "chain",
        inputs: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        tags: list[str] | None = None,
    ) -> Iterator[Any | None]:
        """Create one child span, or a no-op when self-tracing is disabled."""
        if self.settings is None:
            yield None
            return
        with trace(
            name,
            run_type=run_type,
            inputs=inputs,
            project_name=self.settings.project,
            client=self.client,
            metadata=metadata,
            tags=["traceport-agent", *(tags or [])],
        ) as run:
            yield run

    def close(self) -> None:
        """Flush and close the dedicated client when present."""
        if self.client is not None:
            self.client.close()


def _reject_source_destination_collision(
    config: AgentConfig,
    settings: SelfTracingSettings,
    environment: Mapping[str, str],
) -> None:
    if config.trace.provider.lower() != "langsmith":
        return
    source_workspace = environment.get("LANGSMITH_WORKSPACE_ID", "").strip()
    if not source_workspace:
        return
    source_endpoint = (
        environment.get("LANGSMITH_ENDPOINT", "").strip() or _DEFAULT_LANGSMITH_ENDPOINT
    )
    same_destination = (
        _normalize_endpoint(source_endpoint) == _normalize_endpoint(settings.endpoint)
        and source_workspace == settings.workspace_id
        and config.trace.project == settings.project
    )
    if same_destination:
        raise ValueError(
            "Trace source and Traceport Agent self-tracing resolve to the same LangSmith "
            "endpoint, workspace, and project. Configure a separate Agent tracing project."
        )


def _normalize_endpoint(value: str) -> str:
    return value.rstrip("/").lower()
