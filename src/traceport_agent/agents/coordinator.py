"""Production Analyzer: hands work to the screener/investigator agents and validates output."""

from __future__ import annotations

import json
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from traceport import Session

from traceport_agent.agents.contract import SignalAnalyzer
from traceport_agent.agents.investigator import create_investigator_agent
from traceport_agent.agents.screener import create_screener_agent
from traceport_agent.core.config import AgentConfig
from traceport_agent.core.models import (
    CandidateFinding,
    CandidateFindingBatch,
    CompactSessionRecord,
)
from traceport_agent.core.state import StateStore
from traceport_agent.traceport_integration.signals import is_priority_signal, priority_signal_type


class DeepAgentAnalyzer(SignalAnalyzer):
    """Use deterministic signals plus bounded Deep Agents semantic screening."""

    def __init__(
        self,
        config: AgentConfig,
        store: StateStore,
        sessions: dict[str, Session],
        repository_path: Path | None = None,
        telemetry_path: Path | None = None,
    ) -> None:
        self.config = config
        self.store = store
        self.sessions = sessions
        self.repository_path = repository_path
        self.telemetry_path = telemetry_path
        self._records: dict[str, CompactSessionRecord] = {}
        self._flagged: set[str] = set()
        self._investigator_agent: Any | None = None
        self._agent_lock = threading.Lock()
        self._signal_assessment_lock = threading.Lock()
        self._signal_assessment_counts = {"supports_finding": 0, "handled": 0}

    @property
    def signal_assessment_counts(self) -> dict[str, int]:
        """Return exact deterministic-signal assessments made during this scan."""
        with self._signal_assessment_lock:
            return dict(self._signal_assessment_counts)

    def screen_batch(self, records: Sequence[CompactSessionRecord]) -> list[CandidateFinding]:
        deterministic = super().screen_batch(records)
        batch_records = {record.session_id: record for record in records}
        self._records.update(batch_records)
        self._flagged.update(item.session_id for item in deterministic)
        required_assessments = sorted(_expected_signal_assessments(records))
        agent = create_screener_agent(
            self.config,
            self.store,
            batch_records,
            self.sessions,
        )
        result = agent.invoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "Inspect only these session IDs: "
                            f"{[record.session_id for record in records]}. Use the bounded "
                            "session transcripts to understand the conversation. Assess exactly "
                            "these deterministic signal pairs and no others: "
                            f"{json.dumps(required_assessments)}. Return one signal_assessment "
                            "per pair with outcome handled or supports_finding. When the list is "
                            "empty, return signal_assessments=[]. Separately use semantic "
                            "reasoning to find unsupported or unexpectedly unhandled behavior. "
                            "Return findings=[] only when no supported failure remains."
                        ),
                    }
                ]
            },
            config={
                "run_name": "traceport-agent.screen-agent",
                "tags": ["traceport-agent", "screen", "screener"],
                "metadata": {
                    "source_provider": self.config.trace.provider,
                    "source_project": self.config.trace.project,
                    "session_count": len(records),
                    "agent_role": "screener",
                },
            },
        )
        batch = _structured_batch(result)
        semantic = batch.findings
        assessment_counts = _validate_signal_assessments(records, batch)
        with self._signal_assessment_lock:
            for outcome, count in assessment_counts.items():
                self._signal_assessment_counts[outcome] += count
        outside_batch = [
            candidate.session_id
            for candidate in semantic
            if candidate.session_id not in batch_records
        ]
        if outside_batch:
            raise ValueError(
                "The screener returned findings for sessions outside its batch: "
                + ", ".join(sorted(set(outside_batch)))
            )
        self._flagged.update(item.session_id for item in semantic)
        return _deduplicate_candidates([*deterministic, *semantic])

    def investigate(self, candidate: CandidateFinding, session: Session) -> CandidateFinding | None:
        self._flagged.add(session.id)
        agent = self._get_investigator_agent()
        result = agent.invoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            f"Investigate the explicitly flagged session {session.id}. "
                            "The screener candidate to verify is: "
                            f"{candidate.model_dump_json()}. Return exactly one revised finding "
                            "for this session when the larger bounded evidence supports it. "
                            "Return findings=[] only when that evidence refutes the candidate. "
                            "Use the required CandidateFindingBatch structured response, grounded "
                            "in bounded telemetry and, if mounted, read-only repository evidence."
                        ),
                    }
                ]
            },
            config={
                "run_name": "traceport-agent.investigator-agent",
                "tags": ["traceport-agent", "investigate", "investigator"],
                "metadata": {
                    "source_provider": self.config.trace.provider,
                    "source_project": self.config.trace.project,
                    "agent_role": "investigator",
                },
            },
        )
        candidates = _structured_candidates(result)
        matching = [finding for finding in candidates if finding.session_id == session.id]
        if not candidates:
            return None
        if len(candidates) != 1 or len(matching) != 1:
            raise ValueError(
                "The investigator must return zero findings or exactly one finding for the "
                "flagged session."
            )
        return matching[0]

    def _get_investigator_agent(self) -> Any:
        if self._investigator_agent is None:
            with self._agent_lock:
                if self._investigator_agent is None:
                    self._investigator_agent = create_investigator_agent(
                        self.config,
                        self.store,
                        self._records,
                        self.sessions,
                        self._flagged,
                        self.repository_path,
                        self.telemetry_path,
                    )
        return self._investigator_agent


def _structured_batch(result: Any) -> CandidateFindingBatch:
    if not isinstance(result, dict) or "structured_response" not in result:
        raise ValueError("The agent did not return the required CandidateFindingBatch.")
    try:
        response = result["structured_response"]
        batch = (
            response
            if isinstance(response, CandidateFindingBatch)
            else CandidateFindingBatch.model_validate(response)
        )
    except (TypeError, ValueError) as error:
        raise ValueError("The agent returned an invalid CandidateFindingBatch.") from error
    return batch


def _structured_candidates(result: Any) -> list[CandidateFinding]:
    return _structured_batch(result).findings


def _expected_signal_assessments(
    records: Sequence[CompactSessionRecord],
) -> set[tuple[str, str]]:
    """Return the exact deterministic signal families the LLM must assess."""
    return {
        (record.session_id, signal_type)
        for record in records
        for signal in record.signals
        if is_priority_signal(signal)
        if (signal_type := priority_signal_type(signal)) is not None
    }


def _validate_signal_assessments(
    records: Sequence[CompactSessionRecord],
    batch: CandidateFindingBatch,
) -> dict[str, int]:
    expected = _expected_signal_assessments(records)
    assessed = [
        (
            assessment.session_id,
            priority_signal_type(f"{assessment.signal}:") or assessment.signal,
        )
        for assessment in batch.signal_assessments
    ]
    if len(assessed) != len(set(assessed)):
        raise ValueError("The screener returned duplicate deterministic signal assessments.")
    actual = set(assessed)
    missing = expected - actual
    extra = actual - expected
    if missing or extra:
        details: list[str] = []
        if missing:
            details.append(
                "missing "
                + ", ".join(f"{session_id}::{signal}" for session_id, signal in sorted(missing))
            )
        if extra:
            details.append(
                "unexpected "
                + ", ".join(f"{session_id}::{signal}" for session_id, signal in sorted(extra))
            )
        raise ValueError(
            "The screener must assess exactly the supplied deterministic signals: "
            + "; ".join(details)
        )
    finding_sessions = {finding.session_id for finding in batch.findings}
    unsupported = [
        assessment
        for assessment in batch.signal_assessments
        if assessment.outcome == "supports_finding"
        and assessment.session_id not in finding_sessions
    ]
    if unsupported:
        raise ValueError("Signal assessments that support a finding require one for that session.")
    return {
        outcome: sum(assessment.outcome == outcome for assessment in batch.signal_assessments)
        for outcome in ("supports_finding", "handled")
    }


def _deduplicate_candidates(
    candidates: list[CandidateFinding],
) -> list[CandidateFinding]:
    unique: dict[tuple[str, str, str], CandidateFinding] = {}
    for candidate in candidates:
        key = (
            candidate.session_id,
            candidate.category.value
            if hasattr(candidate.category, "value")
            else str(candidate.category),
            candidate.cluster_key,
        )
        unique[key] = candidate
    return list(unique.values())
