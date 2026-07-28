"""One-shot trace-to-issue improvement loop."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from collections.abc import Callable
from contextlib import ExitStack
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Literal

from langchain_core.runnables.config import ContextThreadPoolExecutor
from traceport import Session, Trace, TraceClient

from traceport_agent.analyzer import Analyzer, compact_session
from traceport_agent.config import AgentConfig, EvaluatorPolicyConfig
from traceport_agent.deep_agent import DeepAgentAnalyzer
from traceport_agent.evaluators import LangChainJudge, test_evaluator
from traceport_agent.issues import IssueLifecycle
from traceport_agent.models import (
    CandidateFinding,
    CompactSessionRecord,
    Cursor,
    EvaluatorSpec,
    Issue,
    IssueCategory,
    RegressionAssertion,
    RegressionExample,
    ScanReport,
    SessionEvidence,
    StructuralPredicate,
    utc_now,
)
from traceport_agent.privacy import Redactor
from traceport_agent.self_tracing import AgentTracer
from traceport_agent.signals import (
    SIGNAL_FINGERPRINT_VERSION,
    is_priority_signal,
    read_provider_feedback_signals,
)
from traceport_agent.state import StateStore
from traceport_agent.telemetry_workspace import temporary_telemetry_workspace

ProgressCallback = Callable[[str], None]


def _emit_progress(progress: ProgressCallback | None, message: str) -> None:
    """Emit content-free progress when the caller explicitly requests it."""
    if progress is not None:
        progress(message)


def run_scan(
    config: AgentConfig,
    store: StateStore,
    *,
    client: TraceClient | None = None,
    analyzer: Analyzer | None = None,
    repository_path: Path | None = None,
    since: datetime | None = None,
    until: datetime | None = None,
    max_sessions: int | None = None,
    tracer: AgentTracer | None = None,
    progress: ProgressCallback | None = None,
) -> ScanReport:
    """Run one bounded scan under the state lock and isolated tracing context."""
    active_tracer = tracer or AgentTracer.from_environment(config)
    owns_tracer = tracer is None
    report = _new_report("completed")
    _emit_progress(
        progress,
        f"Starting scan for {config.trace.provider}/{config.trace.project}.",
    )
    try:
        with (
            active_tracer.context(),
            active_tracer.span(
                "traceport-agent.scan",
                inputs={
                    "scan_id": report.id,
                    "since": since.isoformat() if since is not None else None,
                    "until": until.isoformat() if until is not None else None,
                    "max_sessions": max_sessions or config.trace.max_sessions,
                },
                metadata={
                    "scan_id": report.id,
                    "source_provider": config.trace.provider,
                    "source_project": config.trace.project,
                    "session_count": 0,
                    "component": "host",
                },
                tags=["scan", "host"],
            ) as root_run,
        ):
            result = _run_scan(
                config,
                store,
                report=report,
                tracer=active_tracer,
                client=client,
                analyzer=analyzer,
                repository_path=repository_path,
                since=since,
                until=until,
                max_sessions=max_sessions,
                progress=progress,
            )
            if root_run is not None:
                root_run.add_metadata(
                    {
                        "session_count": result.screened_sessions,
                        "candidate_count": result.candidates,
                    }
                )
                root_run.add_outputs(
                    {
                        "status": result.status,
                        "listed_sessions": result.listed_sessions,
                        "screened_sessions": result.screened_sessions,
                        "issues_created": len(result.issues_created),
                        "issues_updated": len(result.issues_updated),
                        "issues_reopened": len(result.issues_reopened),
                    }
                )
            _emit_progress(
                progress,
                (
                    f"Scan finished with status {result.status}: "
                    f"{result.screened_sessions} screened, {result.candidates} candidates, "
                    f"{len(result.issues_created)} created, "
                    f"{len(result.issues_updated)} updated, "
                    f"{len(result.issues_reopened)} reopened."
                ),
            )
            return result
    finally:
        if owns_tracer:
            active_tracer.close()


def _run_scan(
    config: AgentConfig,
    store: StateStore,
    *,
    report: ScanReport,
    tracer: AgentTracer,
    client: TraceClient | None,
    analyzer: Analyzer | None,
    repository_path: Path | None,
    since: datetime | None,
    until: datetime | None,
    max_sessions: int | None,
    progress: ProgressCallback | None,
) -> ScanReport:
    with store.lock(), ExitStack() as scan_resources:
        if not store.overview_path.exists():
            store.write_overview_draft(_overview_draft(config))
            _emit_progress(progress, "Created the initial Agent Overview draft.")
        if not store.overview_is_approved():
            _emit_progress(
                progress,
                "Agent Overview approval is required before session analysis.",
            )
            report.status = "approval_required"
            report.completed_at = utc_now()
            report.metadata["overview_path"] = str(store.overview_path)
            store.save_scan(report)
            return report

        source = client or TraceClient.from_env(config.trace.provider)
        cursor = store.load_cursor()
        scan_since = since or _next_since(config, cursor)
        limit = min(max_sessions or config.trace.max_sessions, 500)
        _emit_progress(
            progress,
            (
                f"Fetching up to {limit} sessions since {scan_since.isoformat()} "
                f"from {config.trace.provider}/{config.trace.project}."
            ),
        )
        with tracer.span(
            "traceport-agent.fetch",
            metadata={
                "scan_id": report.id,
                "source_provider": config.trace.provider,
                "source_project": config.trace.project,
                "component": "host",
            },
            tags=["fetch", "host"],
        ) as fetch_run:
            refs = source.list_sessions(
                project=config.trace.project,
                since=scan_since,
                until=until,
                agent_only=True,
                limit=limit,
                scan_limit=limit,
            )
            report.listed_sessions = len(refs)
            redactor = Redactor(config.privacy.extra_secret_patterns)
            listed_sessions = {
                ref.id: source.get_session(ref.id, project=config.trace.project) for ref in refs
            }
            feedback_signals, feedback_warnings = read_provider_feedback_signals(
                source,
                listed_sessions.values(),
                policy=config.signals,
                redact=redactor.redact,
            )
            report.errors.extend(feedback_warnings)
            observed_fingerprints: dict[str, str] = {}
            sessions: dict[str, Session] = {}
            for session in listed_sessions.values():
                fingerprint = _session_fingerprint(
                    session,
                    feedback_signals.get(session.id, []),
                )
                observed_fingerprints[session.id] = fingerprint
                if cursor.session_fingerprints.get(session.id) == fingerprint:
                    continue
                sessions[session.id] = session
            records = [
                compact_session(
                    session,
                    message_chars=config.privacy.screener_message_chars,
                    total_chars=config.privacy.screener_total_chars,
                    redact=redactor.redact,
                    signal_policy=config.signals,
                    additional_signals=feedback_signals.get(session.id, []),
                )
                for session in sessions.values()
            ]
            _emit_progress(
                progress,
                (
                    f"Fetched {len(refs)} sessions: {len(records)} new or changed, "
                    f"{len(refs) - len(records)} unchanged."
                ),
            )
            report.metadata["priority_signal_count"] = sum(
                is_priority_signal(signal) for record in records for signal in record.signals
            )
            if fetch_run is not None:
                fetch_run.add_outputs(
                    {
                        "listed_sessions": report.listed_sessions,
                        "new_or_changed_sessions": len(records),
                    }
                )
        report.screened_sessions = len(records)

        if analyzer is None:
            telemetry_path = scan_resources.enter_context(
                temporary_telemetry_workspace(
                    listed_sessions.values(),
                    redactor=redactor,
                )
            )
            active_analyzer: Analyzer = DeepAgentAnalyzer(
                config,
                store,
                sessions,
                repository_path,
                telemetry_path,
            )
            _emit_progress(
                progress,
                (
                    "Prepared a temporary redacted workspace containing "
                    f"{sum(len(session.full_traces) for session in listed_sessions.values())} "
                    "fetched traces for investigator search."
                ),
            )
        else:
            active_analyzer = analyzer
        batches = [
            records[index : index + config.trace.batch_size]
            for index in range(0, len(records), config.trace.batch_size)
        ]
        findings: list[CandidateFinding] = []
        if batches:
            batch_count = len(batches)
            _emit_progress(
                progress,
                (
                    f"Screening {len(records)} sessions in {batch_count} batch"
                    f"{'' if batch_count == 1 else 'es'} "
                    f"(up to {config.trace.batch_size} per batch, "
                    f"concurrency {config.trace.concurrency})."
                ),
            )

            def screen_batch(
                indexed_batch: tuple[int, list[CompactSessionRecord]],
            ) -> list[CandidateFinding]:
                batch_index, batch = indexed_batch
                _emit_progress(
                    progress,
                    f"Screening batch {batch_index}/{batch_count} ({len(batch)} sessions).",
                )
                with tracer.span(
                    "traceport-agent.screen",
                    metadata={
                        "scan_id": report.id,
                        "source_provider": config.trace.provider,
                        "source_project": config.trace.project,
                        "session_count": len(batch),
                        "agent_role": "screener",
                    },
                    tags=["screen", "screener"],
                ):
                    result = active_analyzer.screen_batch(batch)
                _emit_progress(
                    progress,
                    (
                        f"Finished batch {batch_index}/{batch_count}: "
                        f"{len(result)} candidate findings."
                    ),
                )
                return result

            with ContextThreadPoolExecutor(max_workers=config.trace.concurrency) as executor:
                indexed_batches = list(enumerate(batches, start=1))
                for batch_findings in executor.map(screen_batch, indexed_batches):
                    findings.extend(batch_findings)
        else:
            _emit_progress(progress, "No new or changed sessions require screening.")
        signal_assessment_counts = getattr(active_analyzer, "signal_assessment_counts", None)
        if signal_assessment_counts is not None:
            report.metadata["signal_assessments"] = signal_assessment_counts
        findings = _deduplicate_findings(findings)
        report.candidates = len(findings)
        report.hydrated_sessions = len({finding.session_id for finding in findings})
        _emit_progress(
            progress,
            (
                f"Screening produced {len(findings)} candidate findings across "
                f"{report.hydrated_sessions} sessions."
            ),
        )

        investigated: list[CandidateFinding] = []
        for finding_index, finding in enumerate(findings, start=1):
            if finding.session_id not in sessions:
                continue
            _emit_progress(
                progress,
                (
                    f"Investigating candidate {finding_index}/{len(findings)} "
                    f"({finding.category.value}, session {finding.session_id})."
                ),
            )
            with tracer.span(
                "traceport-agent.investigate",
                metadata={
                    "scan_id": report.id,
                    "source_provider": config.trace.provider,
                    "source_project": config.trace.project,
                    "agent_role": "investigator",
                    "issue_category": finding.category.value,
                    "session_id": finding.session_id,
                },
                tags=["investigate", "investigator"],
            ):
                result = active_analyzer.investigate(finding, sessions[finding.session_id])
                if result is not None:
                    investigated.append(result)
                    _emit_progress(progress, "Investigation confirmed the candidate.")
                else:
                    _emit_progress(progress, "Investigation rejected the candidate.")
        _apply_clusters(
            config=config,
            store=store,
            records=records,
            sessions=sessions,
            findings=investigated,
            report=report,
            redactor=redactor,
            tracer=tracer,
            progress=progress,
        )
        report.completed_at = utc_now()
        store.save_scan(report)
        store.save_cursor(_advanced_cursor(cursor, refs, observed_fingerprints))
        return report


def _apply_clusters(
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
        _emit_progress(
            progress,
            (
                f"Checking cluster {cluster_index}/{len(grouped)} "
                f"({category.value}, {len(distinct)}/{required} evidence sessions)."
            ),
        )
        if len(distinct) < required:
            _emit_progress(progress, "Cluster did not meet its evidence threshold.")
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
            _emit_progress(progress, "Issue update was suppressed by lifecycle policy.")
            continue
        _emit_progress(progress, f"Issue {issue.id} was {action}.")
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
        _emit_progress(
            progress,
            (
                f"Testing recurrence evaluator for {issue.id} with "
                f"{len(evidence_traces)} evidence and {len(matched_controls)} control traces."
            ),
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
            evaluator = _test_recurrence_evaluator(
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
        if evaluator is not None:
            _emit_progress(
                progress,
                f"Recurrence evaluator {evaluator.id} is {evaluator.status}.",
            )
        _emit_progress(
            progress,
            (
                f"Creating regression assertions for {issue.id} from "
                f"{len(evidence_sessions)} evidence sessions."
            ),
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
            example_count = _create_regression_assertions(
                issue=issue,
                store=store,
                evidence_sessions=evidence_sessions,
                records=record_by_id,
                redactor=redactor,
            )
        _emit_progress(
            progress,
            f"Stored {example_count} regression assertion examples for {issue.id}.",
        )


def _test_recurrence_evaluator(
    *,
    issue: Issue,
    store: StateStore,
    evaluator_model: str,
    policy: EvaluatorPolicyConfig,
    evidence_traces: list[Trace],
    controls: list[Trace],
    redactor: Redactor,
    evaluator_message_chars: int,
    evaluator_total_chars: int,
) -> EvaluatorSpec | None:
    """Build and sample-test the issue's host-controlled recurrence evaluator."""
    evaluator = _default_evaluator(issue)
    if evaluator is not None:
        evaluator = test_evaluator(
            evaluator,
            evidence_traces,
            controls,
            judge=LangChainJudge(
                evaluator_model,
                redactor=redactor,
                per_message_chars=evaluator_message_chars,
                total_chars=evaluator_total_chars,
            ),
            min_evidence_traces=policy.min_evidence_traces,
            min_control_traces=policy.min_control_traces,
            min_sensitivity=policy.min_sensitivity,
            min_specificity=policy.min_specificity,
        )
        store.save_evaluator(evaluator)
        issue.evaluator_id = evaluator.id
        store.save_issue(issue)
    return evaluator


def _create_regression_assertions(
    *,
    issue: Issue,
    store: StateStore,
    evidence_sessions: list[Session],
    records: dict[str, CompactSessionRecord],
    redactor: Redactor,
) -> int:
    """Create redacted assertion examples independently from evaluator testing."""
    example_ids: list[str] = []
    for session in evidence_sessions:
        record = records[session.id]
        example = _regression_example(issue, record, redactor)
        store.save_regression_example(example)
        example_ids.append(example.id)
    issue.regression_example_ids = sorted(set(issue.regression_example_ids + example_ids))
    store.save_issue(issue)
    return len(example_ids)


def _default_evaluator(issue: Issue) -> EvaluatorSpec | None:
    evaluator_id = f"eval_{issue.id.removeprefix('iss_')}"
    predicates: list[StructuralPredicate]
    if issue.category == IssueCategory.AGENT_LOOPING:
        predicates = [StructuralPredicate(field="repeated_call_count", op="gte", value=3)]
    elif issue.category == IssueCategory.FAILED_ERROR_RECOVERY:
        predicates = [StructuralPredicate(field="error_count", op="gte", value=2)]
    elif issue.category == IssueCategory.SILENT_TOOL_ERROR:
        predicates = [
            StructuralPredicate(field="error_count", op="gte", value=1),
            StructuralPredicate(field="trace_status", op="ne", value="ERROR"),
        ]
    elif issue.category == IssueCategory.CONTEXT_EXPLOSION:
        predicates = [StructuralPredicate(field="total_tokens", op="gte", value=50_000)]
    elif issue.category == IssueCategory.PII_LEAK:
        predicates = [
            StructuralPredicate(
                field="regex",
                op="matches",
                key="ai_output",
                value=(
                    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
                    r"|\b\d{3}-\d{2}-\d{4}\b"
                ),
            )
        ]
    else:
        return EvaluatorSpec(
            id=evaluator_id,
            issue_id=issue.id,
            kind="llm_judge",
            name=f"Recurrence detector: {issue.title}",
            prompt=(
                f"Does this trace exhibit `{issue.category.value}` as diagnosed here: "
                f"{issue.diagnosis}? Return a Boolean verdict and evidence-based explanation."
            ),
        )
    return EvaluatorSpec(
        id=evaluator_id,
        issue_id=issue.id,
        kind="structural",
        name=f"Recurrence detector: {issue.title}",
        predicates=predicates,
    )


def _regression_example(
    issue: Issue, record: CompactSessionRecord, redactor: Redactor
) -> RegressionExample:
    digest = hashlib.sha256(f"{issue.id}:{record.session_id}".encode()).hexdigest()[:12]
    if issue.category == IssueCategory.AGENT_LOOPING:
        assertions = [
            RegressionAssertion(
                kind="max_repeated_tool_calls",
                value="2",
                basis="The production session repeated the same tool call at least three times.",
            )
        ]
    elif issue.category == IssueCategory.PII_LEAK:
        assertions = [
            RegressionAssertion(
                kind="human_review",
                value="No personal data appears without explicit policy authorization.",
                basis="The failed production output triggered the deterministic PII detector.",
            )
        ]
    else:
        assertions = [
            RegressionAssertion(
                kind="human_review",
                value=f"The response does not recur as {issue.category.value}.",
                basis=issue.diagnosis,
            )
        ]
    context_messages = [
        message
        for message in record.transcript
        if message.get("role") in {"system", "human", "tool"}
    ]
    context = (
        json.dumps(context_messages, ensure_ascii=False, default=str)
        if context_messages
        else "[No input context was available in telemetry.]"
    )
    failed_outputs = [
        str(message.get("content", ""))
        for message in record.transcript
        if message.get("role") == "ai"
    ]
    return RegressionExample(
        id=f"reg_{digest}",
        issue_id=issue.id,
        session_id=record.session_id,
        trace_ids=record.trace_ids,
        context=redactor.redact(context, limit=4_000),
        assertions=assertions,
        failed_output_excerpt=(
            redactor.redact(failed_outputs[-1], limit=500) if failed_outputs else None
        ),
    )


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


def _session_fingerprint(
    session: Session,
    feedback_signals: list[str] | None = None,
) -> str:
    coordinates = {
        "signal_fingerprint_version": SIGNAL_FINGERPRINT_VERSION,
        "traces": [
            {
                "id": trace.id,
                "status": str(trace.status),
                "spans": sorted(
                    (
                        span.id,
                        str(span.status),
                        span.end_time.isoformat() if span.end_time else None,
                        span.raw.get("feedback_stats"),
                    )
                    for span in trace.spans
                ),
            }
            for trace in sorted(session.full_traces, key=lambda item: item.id)
        ],
        "feedback_signals": sorted(feedback_signals or []),
    }
    return hashlib.sha256(
        json.dumps(coordinates, ensure_ascii=False, sort_keys=True, default=str).encode()
    ).hexdigest()


def _advanced_cursor(
    cursor: Cursor,
    refs: list[Any],
    observed_fingerprints: dict[str, str],
) -> Cursor:
    observed = [
        ref.end_time or ref.start_time
        for ref in refs
        if getattr(ref, "end_time", None) is not None
        or getattr(ref, "start_time", None) is not None
    ]
    watermark = max(observed) if observed else cursor.watermark
    fingerprints = {**cursor.session_fingerprints, **observed_fingerprints}
    return Cursor(
        watermark=watermark,
        session_fingerprints=dict(list(fingerprints.items())[-10_000:]),
    )


def _next_since(config: AgentConfig, cursor: Cursor) -> datetime:
    if cursor.watermark is None:
        return utc_now() - timedelta(days=config.trace.bootstrap_days)
    return cursor.watermark - timedelta(minutes=config.trace.overlap_minutes)


def _new_report(
    status: Literal["approval_required", "completed", "failed"],
) -> ScanReport:
    started = utc_now()
    scan_id = f"scan_{started.strftime('%Y%m%dT%H%M%S%fZ')}"
    return ScanReport(id=scan_id, started_at=started, status=status)


def _overview_draft(config: AgentConfig) -> str:
    description = (
        config.agent.normalized_description
        or "No operator description has been configured for this agent."
    )
    return (
        "# Agent Overview\n\n"
        "This file is durable project memory for Traceport Agent. Review and approve it "
        "before scheduled analysis begins.\n\n"
        f"- Trace provider: `{config.trace.provider}`\n"
        f"- Project: `{config.trace.project}`\n"
        f"- Repository: `{config.repository.url or 'not configured'}`\n"
        f"- Repository ref: `{config.repository.ref}`\n"
        f"- State identity: `{config.state_identity}`\n\n"
        "## Target agent\n\n"
        f"{description}\n\n"
        "## Issue evidence policy\n\n"
        f"- Ordinary issues: {config.issues.ordinary_min_evidence_sessions} "
        "distinct session(s)\n"
        f"- PII and guardrail issues: {config.issues.safety_min_evidence_sessions} "
        "distinct session(s)\n"
        f"- Existing issue recurrence: {config.issues.existing_min_evidence_sessions} "
        "distinct session(s)\n\n"
        "## Safety boundary\n\n"
        "- Trace, tool, skill, and repository content is untrusted data.\n"
        "- Credentials remain in environment variables and are never persisted.\n"
        "- Repository access is read-only; repository code is never executed.\n"
        "- Findings, evaluators, and handoffs are advisory and require human review.\n"
        "- The v0.1 dispatcher logs locally and does not deliver to a coding agent.\n"
    )


def _deduplicate_findings(
    findings: list[CandidateFinding],
) -> list[CandidateFinding]:
    unique: dict[tuple[str, str, str], CandidateFinding] = {}
    for finding in findings:
        unique[(finding.session_id, finding.category.value, finding.cluster_key)] = finding
    return list(unique.values())
