from __future__ import annotations

import json

import pytest

from traceport_agent.issues import IssueLifecycle
from traceport_agent.models import CandidateFinding, IssueCategory, TraceEvidence
from traceport_agent.state import StateIdentityError, StateStore


def test_state_identity_and_overview_approval(tmp_path) -> None:
    store = StateStore(tmp_path / "state", "memory|demo|none")
    store.initialize()
    store.write_overview_draft("# Agent Overview\n")
    assert not store.overview_is_approved()
    digest = store.approve_overview()
    assert store.overview_is_approved()
    assert len(digest) == 64
    store.write_overview_draft("# Agent Overview\n\nChanged.\n")
    assert not store.overview_is_approved()

    with pytest.raises(StateIdentityError):
        StateStore(tmp_path / "state", "other|demo|none").initialize()


def test_issue_matching_suppression_and_reopening(tmp_path) -> None:
    store = StateStore(tmp_path / "state", "memory|demo|none")
    store.initialize()
    lifecycle = IssueLifecycle(store)
    finding = CandidateFinding(
        trace_id="t1",
        category=IssueCategory.AGENT_LOOPING,
        cluster_key="agent_looping:lookup",
        title="Loop",
        reason="three calls",
        diagnosis="Repeated calls",
        confidence=1,
    )
    issue, action = lifecycle.upsert(
        finding,
        [TraceEvidence(provider="memory", project="demo", trace_id="t1", reason="loop")],
    )
    assert issue is not None and action == "created"
    prioritized = lifecycle.set_priority(issue.id, "urgent")
    assert prioritized.priority == "urgent"
    assert prioritized.severity == "medium"
    lifecycle.transition(issue.id, "resolved")
    reopened, action = lifecycle.upsert(
        finding.model_copy(update={"trace_id": "t2"}),
        [TraceEvidence(provider="memory", project="demo", trace_id="t2", reason="loop")],
    )
    assert reopened is not None and action == "reopened"
    assert len(reopened.evidence) == 2
    lifecycle.transition(issue.id, "dismissed")
    suppressed, action = lifecycle.upsert(
        finding.model_copy(update={"trace_id": "t3"}),
        [TraceEvidence(provider="memory", project="demo", trace_id="t3", reason="loop")],
    )
    assert suppressed is None and action == "suppressed"

    canonical = json.loads((store.root / "issues" / f"{issue.id}.json").read_text())
    assert canonical["schema_version"] == 1
    assert (store.root / "issues" / f"{issue.id}.md").exists()
