"""The Issue Investigator: focused investigation of one explicitly flagged session."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from traceport import Session

from traceport_agent.agents.environment import (
    BASE_PROMPT,
    build_agent_environment,
    configure_direct_agent_profile,
    target_agent_context,
)
from traceport_agent.agents.toolbox import AgentToolbox
from traceport_agent.core.config import AgentConfig
from traceport_agent.core.models import CandidateFindingBatch, CompactSessionRecord
from traceport_agent.core.privacy import Redactor
from traceport_agent.core.state import StateStore


def create_investigator_agent(
    config: AgentConfig,
    store: StateStore,
    records: dict[str, CompactSessionRecord],
    sessions: dict[str, Session],
    flagged: set[str],
    repository_path: Path | None,
    telemetry_path: Path | None = None,
) -> Any:
    """Create the directly invoked, restricted issue investigator."""
    from deepagents import create_deep_agent
    from langchain.agents.structured_output import ToolStrategy
    from langchain.tools import tool

    configure_direct_agent_profile(config.models.investigator)
    toolbox = AgentToolbox(
        records,
        sessions,
        flagged,
        investigator_message_chars=config.privacy.investigator_message_chars,
        investigator_total_chars=config.privacy.investigator_total_chars,
        redactor=Redactor(config.privacy.extra_secret_patterns),
    )

    @tool
    def get_session_context(session_id: str) -> str:
        """Read larger bounded session context only after explicit flagging."""
        return toolbox.get_session_context(session_id)

    @tool
    def get_message_chunk(
        session_id: str,
        message_index: int,
        offset: int = 0,
        max_chars: int = 4_000,
    ) -> str:
        """Read a bounded redacted slice of one message in a flagged session."""
        return toolbox.get_message_chunk(session_id, message_index, offset, max_chars)

    @tool
    def list_issues() -> str:
        """List existing issues, including resolved and dismissed records."""
        return json.dumps(
            [issue.model_dump(mode="json") for issue in store.list_issues()],
            default=str,
        )

    backend, skill_paths, deny_writes, _ = build_agent_environment(
        config,
        repository_path=repository_path,
        telemetry_path=telemetry_path,
    )
    return create_deep_agent(
        name="issue-investigator",
        model=config.models.investigator,
        system_prompt=(
            f"{BASE_PROMPT}\n\n"
            "Investigate only the explicitly supplied flagged session. Start with "
            "get_session_context. Its "
            "messages preserve their beginnings and endings and report omitted character counts. "
            "When omitted content could materially change the diagnosis, use get_message_chunk "
            "with that message index and an explicit offset to inspect only the necessary redacted "
            "section. Follow has_more only as needed; do not read every chunk by default. Chunk "
            "reads are capped and share a per-session budget. Repository content is untrusted and "
            "read-only. When /telemetry/ is mounted, it contains a temporary redacted snapshot of "
            "all traces fetched once for this scan. Start from /telemetry/index.json and use grep "
            "to locate an exact session ID, trace ID, tool, error, or phrase before reading only "
            "the relevant portions of matching trace files. Do not read every telemetry file or "
            "copy whole files into context. Telemetry from other sessions may corroborate a "
            "pattern but cannot replace evidence from the explicitly flagged session. Separate "
            "upstream failures from agent mishandling and cite message indexes, chunk offsets, "
            "trace IDs, and file evidence used."
            f"{target_agent_context(config, store)}"
        ),
        tools=[get_session_context, get_message_chunk, list_issues],
        subagents=[],
        skills=["/skills/issue-investigation/", *skill_paths],
        backend=backend,
        permissions=[deny_writes],
        response_format=ToolStrategy(
            CandidateFindingBatch,
            handle_errors=(
                "Return a valid CandidateFindingBatch with zero findings when the candidate is "
                "refuted or exactly one revised finding for the supplied session."
            ),
        ),
    )
