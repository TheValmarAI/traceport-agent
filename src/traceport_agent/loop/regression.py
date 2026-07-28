"""Test the recurrence evaluator and create redacted regression assertions for an issue."""

from __future__ import annotations

import hashlib
import json

from traceport import Session, Trace

from traceport_agent.core.config import EvaluatorPolicyConfig
from traceport_agent.core.models import (
    CompactSessionRecord,
    EvaluatorSpec,
    Issue,
    IssueCategory,
    RegressionAssertion,
    RegressionExample,
    StructuralPredicate,
)
from traceport_agent.core.privacy import Redactor
from traceport_agent.core.state import StateStore
from traceport_agent.evaluation.judge import LangChainJudge, test_evaluator


def test_recurrence_evaluator(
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
    evaluator = default_evaluator(issue)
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


def create_regression_assertions(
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
        example = regression_example(issue, record, redactor)
        store.save_regression_example(example)
        example_ids.append(example.id)
    issue.regression_example_ids = sorted(set(issue.regression_example_ids + example_ids))
    store.save_issue(issue)
    return len(example_ids)


def default_evaluator(issue: Issue) -> EvaluatorSpec | None:
    """Return the host-authored structural evaluator for known categories, else an LLM judge."""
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


def regression_example(
    issue: Issue, record: CompactSessionRecord, redactor: Redactor
) -> RegressionExample:
    """Build one redacted regression example asserting the issue must not recur."""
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
