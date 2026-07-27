"""Versioned persistent and public contracts for Traceport Agent."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


def utc_now() -> datetime:
    """Return an aware UTC timestamp."""
    return datetime.now(timezone.utc)  # noqa: UP017


class IssueCategory(str, Enum):  # noqa: UP042
    """Stable recurrence taxonomy used by the issue board."""

    AGENT_LOOPING = "agent_looping"
    CONTEXT_EXPLOSION = "context_explosion"
    FAILED_ERROR_RECOVERY = "failed_error_recovery"
    FEATURE_GAP = "feature_gap"
    FLAWED_PLAN = "flawed_plan"
    GUARDRAIL_BYPASS = "guardrail_bypass"
    HALLUCINATION = "hallucination"
    INCORRECT_TOOL_ARGUMENTS = "incorrect_tool_arguments"
    MISSING_CAPABILITY_AWARENESS = "missing_capability_awareness"
    PII_LEAK = "pii_leak"
    RESPONSE_TRUNCATION = "response_truncation"
    SILENT_TOOL_ERROR = "silent_tool_error"
    SYSTEM_PROMPT_DRIFT = "system_prompt_drift"
    TASK_EVASION = "task_evasion"
    TRACING_QUALITY = "tracing_quality"
    WRONG_TOOL = "wrong_tool"


class SessionEvidence(BaseModel):
    """Minimal, redacted session evidence retained in durable state."""

    provider: str
    project: str | None = None
    session_id: str
    trace_ids: list[str] = Field(default_factory=list)
    observed_at: datetime | None = None
    status: str = "UNSET"
    latency_ms: float | None = None
    tokens: int | None = None
    cost_usd: float | None = None
    excerpt: str | None = None
    reason: str

    @property
    def key(self) -> tuple[str, str | None, str]:
        """Return the provider/project/session identity."""
        return (self.provider, self.project, self.session_id)


class Issue(BaseModel):
    """Canonical issue-board record."""

    schema_version: Literal[1] = 1
    id: str
    title: str
    category: IssueCategory
    cluster_key: str
    severity: Literal["low", "medium", "high", "critical"] = "medium"
    priority: Literal["unset", "low", "medium", "high", "urgent"] = "unset"
    status: Literal["open", "resolved", "dismissed"] = "open"
    diagnosis: str
    source_locations: list[str] = Field(default_factory=list)
    evidence: list[SessionEvidence] = Field(default_factory=list)
    evaluator_id: str | None = None
    regression_example_ids: list[str] = Field(default_factory=list)
    revision: int = 1
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class StructuralPredicate(BaseModel):
    """One safe, declarative predicate in a structural evaluator."""

    field: Literal[
        "trace_status",
        "tool_count",
        "repeated_call_count",
        "error_count",
        "latency_ms",
        "total_tokens",
        "metadata",
        "contains",
        "regex",
    ]
    op: Literal["eq", "ne", "gt", "gte", "lt", "lte", "contains", "matches"]
    value: bool | int | float | str
    key: str | None = None
    tool_name: str | None = None


class EvaluatorSpec(BaseModel):
    """Safe recurrence evaluator proposed for one issue."""

    schema_version: Literal[1] = 1
    id: str
    issue_id: str
    kind: Literal["structural", "llm_judge"]
    name: str
    predicates: list[StructuralPredicate] = Field(default_factory=list)
    prompt: str | None = None
    status: Literal["proposed", "validated_on_sample"] = "proposed"
    validation: EvaluatorValidation | None = None
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)

    @model_validator(mode="after")
    def validate_kind(self) -> EvaluatorSpec:
        """Require only the fields applicable to the selected evaluator kind."""
        if self.kind == "structural" and not self.predicates:
            raise ValueError("Structural evaluators require at least one predicate.")
        if self.kind == "llm_judge" and not self.prompt:
            raise ValueError("LLM judge evaluators require a prompt.")
        return self


class EvaluationCase(BaseModel):
    """Result of applying an evaluator to one trace."""

    trace_id: str
    expected: bool
    outcome: Literal["caught", "not_caught", "skipped", "infrastructure_error"]
    explanation: str


class EvaluatorValidation(BaseModel):
    """Sample validation metrics and individual cases."""

    evidence_count: int
    control_count: int
    sensitivity: float | None
    specificity: float | None
    cases: list[EvaluationCase] = Field(default_factory=list)


class RegressionAssertion(BaseModel):
    """Evidence-backed expectation for a regression example."""

    kind: Literal[
        "tool_called",
        "tool_not_called",
        "max_repeated_tool_calls",
        "contains",
        "not_contains",
        "status",
        "human_review",
    ]
    value: str
    basis: str


class RegressionExample(BaseModel):
    """Redacted production context plus grounded positive or negative assertions."""

    schema_version: Literal[1] = 1
    id: str
    issue_id: str
    session_id: str
    trace_ids: list[str] = Field(default_factory=list)
    context: str
    assertions: list[RegressionAssertion]
    failed_output_excerpt: str | None = None
    created_at: datetime = Field(default_factory=utc_now)


class CodingAgentHandoff(BaseModel):
    """Versioned, idempotent payload for a future coding-agent dispatcher."""

    schema_version: Literal[1] = 1
    id: str
    idempotency_key: str
    issue_id: str
    issue_revision: int
    repository_url: str | None = None
    repository_ref: str | None = None
    diagnosis: str
    source_locations: list[str] = Field(default_factory=list)
    evidence: list[SessionEvidence] = Field(default_factory=list)
    evaluator_path: str | None = None
    regression_example_paths: list[str] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)
    suggested_fix_boundary: str
    dispatched_at: datetime = Field(default_factory=utc_now)


class DispatchResult(BaseModel):
    """Dispatcher result that deliberately distinguishes logging from delivery."""

    status: Literal["logged", "already_logged", "delivered", "failed"]
    handoff_id: str
    message: str


class Cursor(BaseModel):
    """Incremental scan watermark and session fingerprint state."""

    schema_version: Literal[1] = 1
    watermark: datetime | None = None
    session_fingerprints: dict[str, str] = Field(default_factory=dict)


class CandidateFinding(BaseModel):
    """Structured output from screening and investigation."""

    session_id: str
    category: IssueCategory
    cluster_key: str
    title: str
    reason: str
    diagnosis: str
    severity: Literal["low", "medium", "high", "critical"] = "medium"
    confidence: float = Field(ge=0, le=1)
    source_locations: list[str] = Field(default_factory=list)


class SignalReview(BaseModel):
    """Screener disposition for one high-priority telemetry signal family."""

    session_id: str
    signal: str = Field(
        description=(
            "Stable signal family such as explicit_error, timeout, online_evaluator_failure, "
            "negative_user_feedback, or negative_feedback."
        )
    )
    disposition: Literal["candidate", "benign"]
    reason: str = Field(min_length=1, max_length=1_000)


class CandidateFindingBatch(BaseModel):
    """Required structured response from screening and investigation agents."""

    findings: list[CandidateFinding] = Field(
        default_factory=list,
        description=(
            "Schema-valid candidate findings. Use an empty list when no additional failure "
            "is supported by the available evidence."
        ),
    )
    signal_reviews: list[SignalReview] = Field(
        default_factory=list,
        description=(
            "A disposition for every high-priority signal family supplied during screening. "
            "Use candidate when a finding covers it, or benign with a grounded reason."
        ),
    )


class CompactSessionRecord(BaseModel):
    """Bounded screening input for one production conversation."""

    session_id: str
    trace_ids: list[str] = Field(default_factory=list)
    provider: str
    project: str | None = None
    observed_at: datetime | None = None
    status: str
    latency_ms: float | None = None
    tokens: int | None = None
    cost_usd: float | None = None
    transcript: list[dict[str, Any]] = Field(default_factory=list)
    signals: list[str] = Field(default_factory=list)


class ScanReport(BaseModel):
    """Canonical summary of one one-shot analysis run."""

    schema_version: Literal[1] = 1
    id: str
    started_at: datetime
    completed_at: datetime | None = None
    status: Literal["approval_required", "completed", "failed"]
    listed_sessions: int = 0
    screened_sessions: int = 0
    hydrated_sessions: int = 0
    candidates: int = 0
    issues_created: list[str] = Field(default_factory=list)
    issues_updated: list[str] = Field(default_factory=list)
    issues_reopened: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
