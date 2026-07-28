"""`evals`: inspect and test recurrence evaluators."""

from __future__ import annotations

import argparse
from collections.abc import Iterable

from traceport import Trace, TraceClient

from traceport_agent.cli._shared import context
from traceport_agent.core.privacy import Redactor
from traceport_agent.evaluation.judge import LangChainJudge, test_evaluator


def evals_list(args: argparse.Namespace) -> int:
    """Print one summary line per stored recurrence evaluator."""
    _, store = context(args)
    evaluators = store.list_evaluators()
    if not evaluators:
        print("No evaluators.")
    for evaluator in evaluators:
        print(f"{evaluator.id}  {evaluator.status:<20} {evaluator.kind:<10} {evaluator.name}")
    return 0


def evals_show(args: argparse.Namespace) -> int:
    """Print one evaluator's full record as JSON."""
    _, store = context(args)
    print(store.get_evaluator(args.evaluator_id).model_dump_json(indent=2))
    return 0


def evals_test(args: argparse.Namespace) -> int:
    """Fetch fresh evidence and control traces, then re-test a stored evaluator against them."""
    config, store = context(args)
    evaluator = store.get_evaluator(args.evaluator_id)
    issue = store.get_issue(evaluator.issue_id)
    client = TraceClient.from_env(config.trace.provider)
    evidence_sessions = [
        client.get_session(item.session_id, project=config.trace.project) for item in issue.evidence
    ]
    evidence = _unique_traces(
        trace for session in evidence_sessions for trace in session.full_traces
    )
    evidence_ids = {trace.id for trace in evidence}
    evidence_session_ids = {session.id for session in evidence_sessions}
    control_refs = client.list_sessions(
        project=config.trace.project,
        agent_only=True,
        limit=max(10, len(evidence) * 3),
    )
    control_sessions = [
        client.get_session(ref.id, project=config.trace.project)
        for ref in control_refs
        if ref.id not in evidence_session_ids
    ]
    controls = [
        trace
        for trace in _unique_traces(
            trace for session in control_sessions for trace in session.full_traces
        )
        if trace.id not in evidence_ids
    ][: max(2, len(evidence))]
    tested = test_evaluator(
        evaluator,
        evidence,
        controls,
        judge=LangChainJudge(
            config.models.evaluator or config.models.investigator,
            redactor=Redactor(config.privacy.extra_secret_patterns),
            per_message_chars=config.privacy.screener_message_chars,
            total_chars=config.privacy.screener_total_chars,
        ),
        min_evidence_traces=config.evaluators.min_evidence_traces,
        min_control_traces=config.evaluators.min_control_traces,
        min_sensitivity=config.evaluators.min_sensitivity,
        min_specificity=config.evaluators.min_specificity,
    )
    store.save_evaluator(tested)
    print(tested.model_dump_json(indent=2))
    return 0


def _unique_traces(traces: Iterable[Trace]) -> list[Trace]:
    """Deduplicate traces by ID, keeping the last occurrence of each."""
    unique: dict[str, Trace] = {}
    for trace in traces:
        unique[trace.id] = trace
    return list(unique.values())
