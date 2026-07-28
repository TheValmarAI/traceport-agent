"""Diagnose, cluster, and compare findings with existing issues; gate on evidence threshold."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from typing import Any

from traceport import Session, Trace

from traceport_agent.core.config import AgentConfig
from traceport_agent.core.models import (
    CandidateFinding,
    CompactSessionRecord,
    IssueCategory,
    ScanReport,
    SessionEvidence,
)
from traceport_agent.core.privacy import Redactor
from traceport_agent.core.self_tracing import AgentTracer
from traceport_agent.core.state import StateStore
from traceport_agent.issues.lifecycle import IssueLifecycle
from traceport_agent.loop.regression import create_regression_assertions, test_recurrence_evaluator

ProgressCallback = Callable[[str], None]


def deduplicate_findings(
    findings: list[CandidateFinding],
) -> list[CandidateFinding]:
    """Keep the last finding per (session, category, cluster) triple."""
    unique: dict[tuple[str, str, str], CandidateFinding] = {}
    for finding in findings:
        unique[(finding.session_id, finding.category.value, finding.cluster_key)] = finding
    return list(unique.values())


def apply_clusters(
    *,
    config: AgentConfig,
    store: StateStore,
    records: list[CompactSessionRecord],
    sessions: dict[str, Session],
    findings: list[CandidateFinding],
    report: ScanReport,
    redactor: Redactor,
    tracer: AgentTracer,
    progress: ProgressCallback | None,
) -> None:
    """For each cluster past evidence threshold, upsert the issue, evaluator, and regressions."""
    lifecycle = IssueLifecycle(store)
    existing_keys = {
        (issue.category.value, issue.cluster_key): issue for issue in store.list_issues()
    }
    grouped: dict[tuple[str, str], list[CandidateFinding]] = defaultdict(list)
    for finding in findings:
        grouped[(finding.category.value, finding.cluster_key)].append(finding)
    record_by_id = {record.session_id: record for record in records}
    flagged_ids = {finding.session_id for finding in findings}
    controls = [
        trace
        for session_id, session in sessions.items()
        if session_id not in flagged_ids
        for trace in session.full_traces
    ]

    for cluster_index, ((category_value, cluster_key), candidates) in enumerate(
        grouped.items(),
        start=1,
    ):
        distinct = {candidate.session_id for candidate in candidates}
        existing = existing_keys.get((category_value, cluster_key))
        category = IssueCategory(category_value)
        required = config.issues.required_evidence_sessions(
            category.value,
            existing=existing is not None,
        )
        if progress is not None:
            progress(
                f"Checking cluster {cluster_index}/{len(grouped)} "
                f"({category.value}, {len(distinct)}/{required} evidence sessions)."
            )
        if len(distinct) < required:
            if progress is not None:
                progress("Cluster did not meet its evidence threshold.")
            continue
        representative = max(candidates, key=lambda item: item.confidence)
        representative = representative.model_copy(
            update={
                "title": redactor.redact(representative.title, limit=200),
                "reason": redactor.redact(representative.reason, limit=1000),
                "diagnosis": redactor.redact(representative.diagnosis, limit=4000),
            }
        )
        evidence = [
            _evidence(config, record_by_id[session_id], representative)
            for session_id in sorted(distinct)
        ]
        with tracer.span(
            "traceport-agent.issue-update",
            metadata={
                "scan_id": report.id,
                "source_provider": config.trace.provider,
                "source_project": config.trace.project,
                "component": "host",
                "issue_category": category.value,
            },
            tags=["issue", "host"],
        ) as issue_run:
            issue, action = lifecycle.upsert(representative, evidence)
            if issue_run is not None:
                issue_run.add_outputs(
                    {
                        "action": action,
                        "issue_id": issue.id if issue is not None else None,
                    }
                )
        if issue is None:
            if progress is not None:
                progress("Issue update was suppressed by lifecycle policy.")
            continue
        if progress is not None:
            progress(f"Issue {issue.id} was {action}.")
        if action == "created":
            report.issues_created.append(issue.id)
        elif action == "reopened":
            report.issues_reopened.append(issue.id)
        elif action == "updated":
            report.issues_updated.append(issue.id)
        evidence_session_ids = sorted(distinct)
        evidence_sessions = [sessions[session_id] for session_id in evidence_session_ids]
        evidence_traces = _traces_for_sessions(evidence_sessions)
        matched_controls = _matched_controls(evidence_traces, controls)
        if progress is not None:
            progress(
                f"Testing recurrence evaluator for {issue.id} with "
                f"{len(evidence_traces)} evidence and {len(matched_controls)} control traces."
            )
        with tracer.span(
            "traceport-agent.evaluator-test",
            metadata={
                "scan_id": report.id,
                "source_provider": config.trace.provider,
                "source_project": config.trace.project,
                "issue_id": issue.id,
                "pipeline_stage": "evaluator_test",
            },
            tags=["evaluate", "host-workflow"],
        ):
            evaluator = test_recurrence_evaluator(
                issue=issue,
                store=store,
                evaluator_model=config.models.evaluator or config.models.investigator,
                policy=config.evaluators,
                evidence_traces=evidence_traces,
                controls=matched_controls,
                redactor=redactor,
                evaluator_message_chars=config.privacy.screener_message_chars,
                evaluator_total_chars=config.privacy.screener_total_chars,
            )
        if evaluator is not None and progress is not None:
            progress(f"Recurrence evaluator {evaluator.id} is {evaluator.status}.")
        if progress is not None:
            progress(
                f"Creating regression assertions for {issue.id} from "
                f"{len(evidence_sessions)} evidence sessions."
            )
        with tracer.span(
            "traceport-agent.regression-assertions",
            metadata={
                "scan_id": report.id,
                "source_provider": config.trace.provider,
                "source_project": config.trace.project,
                "issue_id": issue.id,
                "pipeline_stage": "regression_assertions",
            },
            tags=["regression", "host-workflow"],
        ):
            example_count = create_regression_assertions(
                issue=issue,
                store=store,
                evidence_sessions=evidence_sessions,
                records=record_by_id,
                redactor=redactor,
            )
        if progress is not None:
            progress(f"Stored {example_count} regression assertion examples for {issue.id}.")


def _evidence(
    config: AgentConfig,
    record: CompactSessionRecord,
    candidate: CandidateFinding,
) -> SessionEvidence:
    excerpt = next(
        (
            str(message.get("content", ""))
            for message in reversed(record.transcript)
            if message.get("role") in {"ai", "human", "tool"}
        ),
        None,
    )
    return SessionEvidence(
        provider=config.trace.provider,
        project=config.trace.project,
        session_id=record.session_id,
        trace_ids=record.trace_ids,
        observed_at=record.observed_at,
        status=record.status,
        latency_ms=record.latency_ms,
        tokens=record.tokens,
        cost_usd=record.cost_usd,
        excerpt=excerpt,
        reason=candidate.reason,
    )


def _matched_controls(evidence: list[Trace], controls: list[Trace]) -> list[Trace]:
    evidence_tools = {
        span.name
        for trace in evidence
        for span in trace.spans
        if str(span.span_kind) in {"SpanKind.TOOL", "TOOL"}
    }

    def score(trace: Trace) -> tuple[int, float]:
        tools = {
            span.name for span in trace.spans if str(span.span_kind) in {"SpanKind.TOOL", "TOOL"}
        }
        overlap = len(evidence_tools.intersection(tools))
        observed = trace.start_time.timestamp() if trace.start_time else 0.0
        return (-overlap, -observed)

    return sorted(controls, key=score)[: max(2, len(evidence))]


def _traces_for_sessions(sessions: Any) -> list[Trace]:
    unique: dict[str, Trace] = {}
    for session in sessions:
        for trace in session.full_traces:
            unique[trace.id] = trace
    return list(unique.values())
