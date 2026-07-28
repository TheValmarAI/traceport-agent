"""Deterministic issue matching and lifecycle transitions."""

from __future__ import annotations

import hashlib
from typing import Literal

from traceport_agent.core.models import CandidateFinding, Issue, SessionEvidence, utc_now
from traceport_agent.core.state import StateStore


class IssueLifecycle:
    """Apply findings to the durable issue board."""

    def __init__(self, store: StateStore) -> None:
        self.store = store

    def upsert(
        self, candidate: CandidateFinding, evidence: list[SessionEvidence]
    ) -> tuple[Issue | None, str]:
        """Create, update, reopen, or suppress one clustered issue."""
        existing = next(
            (
                issue
                for issue in self.store.list_issues()
                if issue.category == candidate.category
                and issue.cluster_key == candidate.cluster_key
            ),
            None,
        )
        if existing is not None and existing.status == "dismissed":
            return None, "suppressed"
        if existing is None:
            issue = Issue(
                id=_issue_id(candidate.category.value, candidate.cluster_key),
                title=candidate.title,
                category=candidate.category,
                cluster_key=candidate.cluster_key,
                severity=candidate.severity,
                diagnosis=candidate.diagnosis,
                source_locations=candidate.source_locations,
                evidence=_deduplicate_evidence(evidence),
            )
            self.store.save_issue(issue)
            return issue, "created"

        merged = _deduplicate_evidence([*existing.evidence, *evidence])
        source_locations = sorted(set(existing.source_locations + candidate.source_locations))
        changed = (
            merged != existing.evidence
            or existing.title != candidate.title
            or existing.severity != candidate.severity
            or existing.diagnosis != candidate.diagnosis
            or existing.source_locations != source_locations
        )
        reopened = existing.status == "resolved"
        existing.status = "open"
        existing.title = candidate.title
        existing.severity = candidate.severity
        existing.diagnosis = candidate.diagnosis
        existing.source_locations = source_locations
        existing.evidence = merged
        if changed or reopened:
            existing.revision += 1
            existing.updated_at = utc_now()
            self.store.save_issue(existing)
        return existing, "reopened" if reopened else "updated"

    def transition(
        self,
        issue_id: str,
        status: Literal["open", "resolved", "dismissed"],
    ) -> Issue:
        """Apply an explicit human lifecycle transition."""
        if status not in {"open", "resolved", "dismissed"}:
            raise ValueError(f"Unsupported issue status: {status}")
        issue = self.store.get_issue(issue_id)
        if issue.status != status:
            issue.status = status
            issue.revision += 1
            issue.updated_at = utc_now()
            self.store.save_issue(issue)
        return issue

    def set_priority(
        self,
        issue_id: str,
        priority: Literal["unset", "low", "medium", "high", "urgent"],
    ) -> Issue:
        """Update only the human-owned priority field."""
        if priority not in {"unset", "low", "medium", "high", "urgent"}:
            raise ValueError(f"Unsupported issue priority: {priority}")
        issue = self.store.get_issue(issue_id)
        if issue.priority != priority:
            issue.priority = priority
            issue.revision += 1
            issue.updated_at = utc_now()
            self.store.save_issue(issue)
        return issue


def _issue_id(category: str, cluster_key: str) -> str:
    digest = hashlib.sha256(f"{category}:{cluster_key}".encode()).hexdigest()[:12]
    return f"iss_{digest}"


def _deduplicate_evidence(evidence: list[SessionEvidence]) -> list[SessionEvidence]:
    unique: dict[tuple[str, str | None, str], SessionEvidence] = {}
    for item in evidence:
        unique[item.key] = item
    return sorted(unique.values(), key=lambda item: item.key)
