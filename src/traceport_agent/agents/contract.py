"""The screening/investigation interface every analyzer implementation must satisfy."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from traceport import Session

from traceport_agent.core.models import CandidateFinding, CompactSessionRecord


class Analyzer(Protocol):
    """Replaceable analysis boundary used by deterministic integration tests."""

    def screen_batch(self, records: Sequence[CompactSessionRecord]) -> list[CandidateFinding]: ...

    def investigate(
        self,
        candidate: CandidateFinding,
        session: Session,
    ) -> CandidateFinding | None: ...


class SignalAnalyzer:
    """Base analyzer that leaves objective telemetry facts for semantic interpretation."""

    def screen_batch(self, records: Sequence[CompactSessionRecord]) -> list[CandidateFinding]:
        del records
        return []

    def investigate(self, candidate: CandidateFinding, session: Session) -> CandidateFinding | None:
        """Ground deterministic candidates in hydrated telemetry without changing category."""
        span_count = sum(len(trace.spans) for trace in session.full_traces)
        details = [
            (
                f"Session {session.id} contains {len(session.full_traces)} trace(s) "
                f"and {span_count} span(s)."
            ),
            candidate.diagnosis,
        ]
        candidate.diagnosis = " ".join(details)
        return candidate
