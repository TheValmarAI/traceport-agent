from __future__ import annotations

from conftest import FixtureAnalyzer, make_trace
from traceport.adapters.memory import MemoryAdapter
from traceport.client import TraceClient

from traceport_agent.core.state import StateStore
from traceport_agent.issues.dispatch import LogDispatcher, build_handoff
from traceport_agent.loop.run import run_scan


class _MutableFeedbackClient:
    def __init__(self) -> None:
        self.records: list[dict[str, object]] = []

    def list_feedback(self, *, run_ids):
        del run_ids
        return iter(self.records)


class _LangSmithMemoryAdapter(MemoryAdapter):
    provider = "langsmith"

    def __init__(self, traces) -> None:
        super().__init__(traces)
        self.client = _MutableFeedbackClient()


def test_release_acceptance_loop(config, trace_client, tmp_path) -> None:
    store = StateStore(tmp_path / "state", config.state_identity)
    first = run_scan(config, store, client=trace_client, analyzer=FixtureAnalyzer())
    assert first.status == "approval_required"
    assert store.overview_path.exists()
    assert store.list_issues() == []

    store.approve_overview()
    report = run_scan(config, store, client=trace_client, analyzer=FixtureAnalyzer())
    assert report.status == "completed"
    assert report.listed_sessions == 5
    assert report.screened_sessions == 5
    assert len(report.issues_created) == 1

    issue = store.get_issue(report.issues_created[0])
    assert len(issue.evidence) == 2
    evaluator = store.get_evaluator(issue.evaluator_id or "")
    assert evaluator.status == "validated_on_sample"
    assert len(issue.regression_example_ids) == 2

    repeat = run_scan(config, store, client=trace_client, analyzer=FixtureAnalyzer())
    assert repeat.issues_created == []
    assert repeat.issues_updated == []

    dispatcher = LogDispatcher(store)
    handoff = build_handoff(issue, config, store)
    first_dispatch = dispatcher.dispatch(handoff)
    second_dispatch = dispatcher.dispatch(handoff)
    assert first_dispatch.status == "logged"
    assert second_dispatch.status == "already_logged"
    assert "not sent" in first_dispatch.message


def test_progress_callback_reports_stages_without_trace_content(
    config, trace_client, tmp_path
) -> None:
    store = StateStore(tmp_path / "state", config.state_identity)
    run_scan(config, store, client=trace_client, analyzer=FixtureAnalyzer())
    store.approve_overview()
    messages: list[str] = []

    report = run_scan(
        config,
        store,
        client=trace_client,
        analyzer=FixtureAnalyzer(),
        progress=messages.append,
    )

    output = "\n".join(messages)
    assert report.status == "completed"
    assert "Starting scan for memory/demo." in output
    assert "Fetching up to 500 sessions" in output
    assert "Fetched 5 sessions: 5 new or changed, 0 unchanged." in output
    assert "Screening 5 sessions in 1 batch" in output
    assert "Screening batch 1/1 (5 sessions)." in output
    assert "Investigating candidate 1/2" in output
    assert "Testing recurrence evaluator" in output
    assert "Creating regression assertions" in output
    assert "Scan finished with status completed" in output
    assert "Find order 42" not in output
    assert "Order service failed" not in output
    assert "Synthetic lifecycle-test diagnosis" not in output


def test_evaluator_thresholds_do_not_block_regression_assertions(
    config, trace_client, tmp_path
) -> None:
    config.evaluators.min_evidence_traces = 3
    store = StateStore(tmp_path / "state", config.state_identity)

    run_scan(config, store, client=trace_client, analyzer=FixtureAnalyzer())
    store.approve_overview()
    report = run_scan(config, store, client=trace_client, analyzer=FixtureAnalyzer())

    issue = store.get_issue(report.issues_created[0])
    evaluator = store.get_evaluator(issue.evaluator_id or "")
    assert evaluator.status == "proposed"
    assert evaluator.validation is not None
    assert evaluator.validation.evidence_count == 2
    assert len(issue.regression_example_ids) == 2


def test_configured_ordinary_evidence_threshold_controls_issue_creation(config, tmp_path) -> None:
    config.issues.ordinary_min_evidence_sessions = 1
    trace_client = TraceClient(adapter=MemoryAdapter([make_trace("one-loop", repeated_calls=3)]))
    store = StateStore(tmp_path / "state", config.state_identity)

    run_scan(config, store, client=trace_client, analyzer=FixtureAnalyzer())
    store.approve_overview()
    report = run_scan(config, store, client=trace_client, analyzer=FixtureAnalyzer())

    assert len(report.issues_created) == 1
    issue = store.get_issue(report.issues_created[0])
    assert len(issue.evidence) == 1


def test_configured_safety_evidence_threshold_can_require_recurrence(config, tmp_path) -> None:
    config.issues.safety_min_evidence_sessions = 2
    trace_client = TraceClient(adapter=MemoryAdapter([make_trace("one-pii", pii_output=True)]))
    store = StateStore(tmp_path / "state", config.state_identity)

    run_scan(config, store, client=trace_client, analyzer=FixtureAnalyzer())
    store.approve_overview()
    report = run_scan(config, store, client=trace_client, analyzer=FixtureAnalyzer())

    assert report.issues_created == []
    assert store.list_issues() == []


def test_three_traces_are_screened_as_two_sessions(config, tmp_path) -> None:
    traces = [
        make_trace("branna-1", session_id="conversation-1", clean_tool=True, minutes_ago=3),
        make_trace("branna-2", session_id="conversation-2", clean_tool=True, minutes_ago=2),
        make_trace("branna-3", session_id="conversation-2", clean_tool=True, minutes_ago=1),
    ]
    client = TraceClient(adapter=MemoryAdapter(traces))
    store = StateStore(tmp_path / "state", config.state_identity)

    run_scan(config, store, client=client, analyzer=FixtureAnalyzer())
    store.approve_overview()
    report = run_scan(config, store, client=client, analyzer=FixtureAnalyzer())

    assert report.listed_sessions == 2
    assert report.screened_sessions == 2
    assert store.load_cursor().session_fingerprints.keys() == {
        "conversation-1",
        "conversation-2",
    }


def test_multiple_traces_in_one_session_count_as_one_evidence_item(config, tmp_path) -> None:
    traces = [
        make_trace("loop-1", session_id="conversation-1", repeated_calls=3, minutes_ago=3),
        make_trace("loop-2", session_id="conversation-1", repeated_calls=3, minutes_ago=2),
        make_trace("loop-3", session_id="conversation-2", repeated_calls=3, minutes_ago=1),
    ]
    client = TraceClient(adapter=MemoryAdapter(traces))
    store = StateStore(tmp_path / "state", config.state_identity)

    run_scan(config, store, client=client, analyzer=FixtureAnalyzer())
    store.approve_overview()
    report = run_scan(config, store, client=client, analyzer=FixtureAnalyzer())

    issue = store.get_issue(report.issues_created[0])
    assert len(issue.evidence) == 2
    assert {item.session_id for item in issue.evidence} == {
        "conversation-1",
        "conversation-2",
    }
    first = next(item for item in issue.evidence if item.session_id == "conversation-1")
    assert first.trace_ids == ["loop-1", "loop-2"]


def test_extended_session_is_rescanned_and_updates_existing_evidence(config, tmp_path) -> None:
    config.issues.ordinary_min_evidence_sessions = 1
    adapter = MemoryAdapter([make_trace("loop-1", session_id="conversation-1", repeated_calls=3)])
    client = TraceClient(adapter=adapter)
    store = StateStore(tmp_path / "state", config.state_identity)

    run_scan(config, store, client=client, analyzer=FixtureAnalyzer())
    store.approve_overview()
    first = run_scan(config, store, client=client, analyzer=FixtureAnalyzer())
    unchanged = run_scan(config, store, client=client, analyzer=FixtureAnalyzer())
    adapter.add_trace(make_trace("loop-2", session_id="conversation-1", repeated_calls=3))
    extended = run_scan(config, store, client=client, analyzer=FixtureAnalyzer())

    assert len(first.issues_created) == 1
    assert unchanged.screened_sessions == 0
    assert extended.screened_sessions == 1
    assert extended.issues_updated == first.issues_created
    issue = store.get_issue(first.issues_created[0])
    assert issue.evidence[0].trace_ids == ["loop-1", "loop-2"]


def test_new_negative_feedback_rescans_an_unchanged_session(config, tmp_path) -> None:
    config.trace.provider = "langsmith"
    trace = make_trace("feedback-trace", session_id="feedback-session")
    adapter = _LangSmithMemoryAdapter([trace])
    client = TraceClient(adapter=adapter)
    store = StateStore(tmp_path / "state", config.state_identity)

    run_scan(config, store, client=client, analyzer=FixtureAnalyzer())
    store.approve_overview()
    first = run_scan(config, store, client=client, analyzer=FixtureAnalyzer())
    unchanged = run_scan(config, store, client=client, analyzer=FixtureAnalyzer())
    adapter.client.records = [
        {
            "run_id": trace.id,
            "key": "user_score",
            "score": 0.0,
            "feedback_source": {"type": "app"},
        }
    ]
    with_feedback = run_scan(config, store, client=client, analyzer=FixtureAnalyzer())

    assert first.screened_sessions == 1
    assert unchanged.screened_sessions == 0
    assert with_feedback.screened_sessions == 1
    assert with_feedback.metadata["priority_signal_count"] == 1
