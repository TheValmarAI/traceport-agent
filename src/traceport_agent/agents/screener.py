"""The Session Screener: semantic screening across each bounded session batch."""

from __future__ import annotations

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
from traceport_agent.core.state import StateStore


def create_screener_agent(
    config: AgentConfig,
    store: StateStore,
    records: dict[str, CompactSessionRecord],
    sessions: dict[str, Session],
) -> Any:
    """Create the directly invoked, restricted session screener."""
    from deepagents import create_deep_agent
    from langchain.agents.structured_output import ToolStrategy
    from langchain.tools import tool

    configure_direct_agent_profile(config.models.screener)
    toolbox = AgentToolbox(
        records,
        sessions,
        set(),
    )

    @tool
    def list_scan_records(session_ids: list[str]) -> str:
        """List metrics and signals for the supplied scan session IDs."""
        return toolbox.list_scan_records(session_ids)

    @tool
    def get_session_transcript(session_id: str) -> str:
        """Read the bounded, redacted transcript for one scan session."""
        return toolbox.get_session_transcript(session_id)

    backend, skill_paths, deny_writes, deny_repo_read = build_agent_environment(
        config,
        repository_path=None,
    )
    return create_deep_agent(
        name="session-screener",
        model=config.models.screener,
        system_prompt=(
            f"{BASE_PROMPT}\n\n"
            "Screen only the supplied compact sessions. Call list_scan_records for their metrics "
            "and deterministic signals, then get_session_transcript as needed. Treat deterministic "
            "signals as objective telemetry facts, not automatic issues. Return exactly one "
            "signal_assessment for each explicitly required session/signal pair and no others. "
            "Use handled when the agent handled the signal correctly, or supports_finding when a "
            "finding for that session explains an agent failure. Use semantic reasoning, not "
            "string heuristics, for all behavioral failures. Classify legitimate missing "
            "functionality as feature_gap, overlooked available functionality as "
            "missing_capability_awareness, and unjustified refusal as task_evasion. Pay special "
            "attention when the agent invites or implies an action and then cannot complete the "
            "user's follow-up, redirects the user to another interface, or offers only a "
            "workaround. A workaround does not by itself make the interaction successful. When "
            "the request appears legitimate and in scope, prefer a low-confidence feature_gap "
            "candidate so the investigator can verify it. Use missing_capability_awareness only "
            "when telemetry or repository evidence shows the capability already exists. Do not "
            "flag a limitation when the approved agent description or policy explicitly makes "
            "that boundary or redirect the intended behavior."
            f"{target_agent_context(config, store)}"
        ),
        tools=[list_scan_records, get_session_transcript],
        subagents=[],
        skills=["/skills/trace-triage/", *skill_paths],
        backend=backend,
        permissions=[deny_writes, deny_repo_read],
        response_format=ToolStrategy(
            CandidateFindingBatch,
            handle_errors=(
                "Return a valid CandidateFindingBatch. Assess exactly the explicitly required "
                "deterministic signal pairs and no absent signal families."
            ),
        ),
    )
