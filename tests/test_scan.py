from __future__ import annotations

from traceport_agent.analyzer import SignalAnalyzer
from traceport_agent.dispatch import LogDispatcher, build_handoff
from traceport_agent.scan import run_scan
from traceport_agent.state import StateStore


def test_release_acceptance_loop(config, trace_client, tmp_path) -> None:
    store = StateStore(tmp_path / "state", config.state_identity)
    first = run_scan(config, store, client=trace_client, analyzer=SignalAnalyzer())
    assert first.status == "approval_required"
    assert store.overview_path.exists()
    assert store.list_issues() == []

    store.approve_overview()
    report = run_scan(config, store, client=trace_client, analyzer=SignalAnalyzer())
    assert report.status == "completed"
    assert report.listed_traces == 5
    assert len(report.issues_created) == 1

    issue = store.get_issue(report.issues_created[0])
    assert len(issue.evidence) == 2
    evaluator = store.get_evaluator(issue.evaluator_id or "")
    assert evaluator.status == "validated_on_sample"
    assert len(issue.regression_example_ids) == 2

    repeat = run_scan(config, store, client=trace_client, analyzer=SignalAnalyzer())
    assert repeat.issues_created == []
    assert repeat.issues_updated == []

    dispatcher = LogDispatcher(store)
    handoff = build_handoff(issue, config, store)
    first_dispatch = dispatcher.dispatch(handoff)
    second_dispatch = dispatcher.dispatch(handoff)
    assert first_dispatch.status == "logged"
    assert second_dispatch.status == "already_logged"
    assert "not sent" in first_dispatch.message
