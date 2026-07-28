"""Capability boundary shared by both agents' tools and permission tests."""

from __future__ import annotations

import json

from traceport import Session
from traceport.inspection import build_transcript_view

from traceport_agent.core.models import CompactSessionRecord
from traceport_agent.core.privacy import Redactor
from traceport_agent.traceport_integration.inspection import bounded_session_context


class AgentToolbox:
    """Capability boundary shared by Deep Agent tools and permission tests."""

    def __init__(
        self,
        records: dict[str, CompactSessionRecord],
        sessions: dict[str, Session],
        flagged: set[str],
        *,
        investigator_message_chars: int = 4_000,
        investigator_total_chars: int = 30_000,
        redactor: Redactor | None = None,
    ) -> None:
        self.records = records
        self.sessions = sessions
        self.flagged = flagged
        self.investigator_message_chars = investigator_message_chars
        self.investigator_total_chars = investigator_total_chars
        self.redactor = redactor or Redactor()
        self.session_context_reads: list[str] = []
        self.message_chunk_reads: list[dict[str, int | str]] = []
        self._message_chunk_chars: dict[str, int] = {}

    def list_scan_records(self, session_ids: list[str]) -> str:
        """Return session metrics and signals without duplicating transcript content."""
        return json.dumps(
            [
                self.records[session_id].model_dump(mode="json", exclude={"transcript"})
                for session_id in session_ids
                if session_id in self.records
            ],
            default=str,
        )

    def get_session_transcript(self, session_id: str) -> str:
        """Return the bounded, redacted transcript for a session in the current batch."""
        record = self.records.get(session_id)
        if record is None:
            raise ValueError("Session is outside the current screening batch.")
        return json.dumps(record.transcript, ensure_ascii=False, default=str)

    def get_session_context(self, session_id: str) -> str:
        """Return larger bounded context only for an explicitly flagged session."""
        if session_id not in self.flagged:
            raise PermissionError("Only explicitly flagged sessions may be hydrated.")
        self.session_context_reads.append(session_id)
        return bounded_session_context(
            self.sessions[session_id],
            redact=self.redactor.redact,
            per_message_chars=self.investigator_message_chars,
            total_chars=self.investigator_total_chars,
        )

    def get_message_chunk(
        self,
        session_id: str,
        message_index: int,
        offset: int = 0,
        max_chars: int = 4_000,
    ) -> str:
        """Return one redacted message slice for an explicitly flagged session."""
        if session_id not in self.flagged:
            raise PermissionError("Only explicitly flagged sessions may be hydrated.")
        if offset < 0:
            raise ValueError("Message chunk offset must be zero or greater.")
        if max_chars < 1:
            raise ValueError("Message chunk size must be positive.")
        session = self.sessions[session_id]
        events = session.agent_traces
        if message_index < 0 or message_index >= len(events):
            raise ValueError("Message index is outside the flagged session transcript.")

        used = self._message_chunk_chars.get(session_id, 0)
        remaining = self.investigator_total_chars - used
        if remaining <= 0:
            raise PermissionError("Investigator message expansion budget is exhausted.")
        allowed = min(max_chars, self.investigator_message_chars, remaining)
        transcript = build_transcript_view(
            kind="session",
            identifier=session.id,
            provider=session.provider,
            project=session.project,
            trace_ids=[trace.id for trace in session.full_traces],
            events=events,
            transform=self.redactor.redact,
            expand={message_index},
        )
        message = transcript.messages[message_index]
        if offset > len(message.content):
            raise ValueError("Message chunk offset exceeds the redacted message length.")
        content = message.content[offset : offset + allowed]
        self._message_chunk_chars[session_id] = used + len(content)
        self.message_chunk_reads.append(
            {
                "session_id": session_id,
                "message_index": message_index,
                "offset": offset,
                "chars": len(content),
            }
        )
        return json.dumps(
            {
                "session_id": session_id,
                "message_index": message_index,
                "role": message.role,
                "offset": offset,
                "end_offset": offset + len(content),
                "original_chars": message.original_chars,
                "redacted_chars": len(message.content),
                "content": content,
                "has_more": offset + len(content) < len(message.content),
                "budget_remaining": remaining - len(content),
                "sha256": message.sha256,
            },
            ensure_ascii=False,
        )
