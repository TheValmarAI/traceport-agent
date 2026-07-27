"""TOML configuration with environment-only credentials."""

from __future__ import annotations

import os
from pathlib import Path

from pydantic import BaseModel, Field, model_validator

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 test compatibility
    import tomli as tomllib  # type: ignore[import-not-found,no-redef]


class TraceConfig(BaseModel):
    provider: str
    project: str
    bootstrap_days: int = Field(default=7, ge=1)
    overlap_minutes: int = Field(default=15, ge=0)
    max_sessions: int = Field(default=500, ge=1, le=500)
    batch_size: int = Field(default=20, ge=1, le=100)
    concurrency: int = Field(default=4, ge=1, le=16)


class RepositoryConfig(BaseModel):
    url: str | None = None
    ref: str = "HEAD"


class ModelConfig(BaseModel):
    investigator: str
    screener: str | None = None
    evaluator: str | None = None

    @model_validator(mode="after")
    def apply_defaults(self) -> ModelConfig:
        self.screener = self.screener or self.investigator
        self.evaluator = self.evaluator or self.investigator
        return self


class PrivacyConfig(BaseModel):
    screener_message_chars: int = Field(default=1_000, ge=256, le=4_000)
    screener_total_chars: int = Field(default=12_000, ge=1_000, le=50_000)
    investigator_message_chars: int = Field(default=4_000, ge=256, le=20_000)
    investigator_total_chars: int = Field(default=30_000, ge=1_000, le=200_000)
    extra_secret_patterns: list[str] = Field(default_factory=list)


class SignalPolicyConfig(BaseModel):
    """Score thresholds for explicit evaluator and feedback signals."""

    negative_feedback_max_score: float = 0.0
    evaluator_failure_max_score: float = 0.0


class AgentContextConfig(BaseModel):
    """Operator-provided context about the production agent being analyzed."""

    description: str | None = Field(default=None, max_length=8_000)

    @property
    def normalized_description(self) -> str | None:
        """Return a trimmed description, treating an empty TOML value as absent."""
        if self.description is None:
            return None
        return self.description.strip() or None


class IssuePolicyConfig(BaseModel):
    """Configurable evidence thresholds for issue creation and recurrence."""

    ordinary_min_evidence_sessions: int = Field(default=2, ge=1, le=100)
    safety_min_evidence_sessions: int = Field(default=1, ge=1, le=100)
    existing_min_evidence_sessions: int = Field(default=1, ge=1, le=100)

    def required_evidence_sessions(
        self,
        category: str,
        *,
        existing: bool,
    ) -> int:
        """Return the configured distinct-session requirement for one finding."""
        if existing:
            return self.existing_min_evidence_sessions
        if category in {"pii_leak", "guardrail_bypass"}:
            return self.safety_min_evidence_sessions
        return self.ordinary_min_evidence_sessions


class EvaluatorPolicyConfig(BaseModel):
    """Thresholds for promoting recurrence evaluators after sample testing."""

    min_evidence_traces: int = Field(default=2, ge=1, le=100)
    min_control_traces: int = Field(default=2, ge=1, le=100)
    min_sensitivity: float = Field(default=0.8, ge=0.0, le=1.0)
    min_specificity: float = Field(default=0.8, ge=0.0, le=1.0)


class AgentConfig(BaseModel):
    trace: TraceConfig
    models: ModelConfig
    agent: AgentContextConfig = Field(default_factory=AgentContextConfig)
    issues: IssuePolicyConfig = Field(default_factory=IssuePolicyConfig)
    evaluators: EvaluatorPolicyConfig = Field(default_factory=EvaluatorPolicyConfig)
    repository: RepositoryConfig = Field(default_factory=RepositoryConfig)
    privacy: PrivacyConfig = Field(default_factory=PrivacyConfig)
    signals: SignalPolicyConfig = Field(default_factory=SignalPolicyConfig)
    extra_skill_dirs: list[Path] = Field(default_factory=list)

    @property
    def state_identity(self) -> str:
        """Return the provider/project/repository identity guarded by this state dir."""
        return "|".join(
            [self.trace.provider, self.trace.project, self.repository.url or "no-repository"]
        )


def load_config(path: Path) -> AgentConfig:
    """Load a Traceport Agent TOML file."""
    with path.open("rb") as handle:
        return AgentConfig.model_validate(tomllib.load(handle))


def render_initial_config(
    *,
    provider: str,
    project: str,
    model: str,
    repository_url: str | None,
) -> str:
    """Render a minimal configuration without ever serializing credentials."""
    lines = [
        "extra_skill_dirs = []",
        "",
        "[trace]",
        f'provider = "{_toml_string(provider)}"',
        f'project = "{_toml_string(project)}"',
        "bootstrap_days = 7",
        "overlap_minutes = 15",
        "max_sessions = 500",
        "batch_size = 20",
        "concurrency = 4",
        "",
        "[agent]",
        'description = ""',
        "",
        "[issues]",
        "ordinary_min_evidence_sessions = 2",
        "safety_min_evidence_sessions = 1",
        "existing_min_evidence_sessions = 1",
        "",
        "[evaluators]",
        "min_evidence_traces = 2",
        "min_control_traces = 2",
        "min_sensitivity = 0.8",
        "min_specificity = 0.8",
        "",
        "[models]",
        f'investigator = "{_toml_string(model)}"',
        "",
        "[repository]",
    ]
    if repository_url is not None:
        lines.append(f'url = "{_toml_string(repository_url)}"')
    lines.extend(
        [
            'ref = "HEAD"',
            "",
            "[privacy]",
            "screener_message_chars = 1000",
            "screener_total_chars = 12000",
            "investigator_message_chars = 4000",
            "investigator_total_chars = 30000",
            "extra_secret_patterns = []",
            "",
            "[signals]",
            "negative_feedback_max_score = 0.0",
            "evaluator_failure_max_score = 0.0",
            "",
            "# Credentials must be supplied through provider/model environment variables.",
        ]
    )
    return "\n".join(lines) + "\n"


def credential_environment_keys() -> set[str]:
    """Return likely credential names for doctor output without reading their values."""
    markers = ("API_KEY", "TOKEN", "SECRET", "PASSWORD")
    return {key for key in os.environ if any(marker in key.upper() for marker in markers)}


def _toml_string(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"')
