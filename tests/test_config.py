from __future__ import annotations

from traceport_agent.core.config import AgentConfig, load_config, render_initial_config


def test_existing_configs_keep_default_agent_and_issue_policy() -> None:
    config = AgentConfig.model_validate(
        {
            "trace": {"provider": "memory", "project": "demo"},
            "models": {"investigator": "fake:test"},
        }
    )

    assert config.agent.normalized_description is None
    assert config.issues.ordinary_min_evidence_sessions == 2
    assert config.issues.safety_min_evidence_sessions == 1
    assert config.issues.existing_min_evidence_sessions == 1
    assert config.evaluators.min_evidence_traces == 2
    assert config.evaluators.min_control_traces == 2
    assert config.evaluators.min_sensitivity == 0.8
    assert config.evaluators.min_specificity == 0.8
    assert config.signals.negative_feedback_max_score == 0.0
    assert config.signals.evaluator_failure_max_score == 0.0


def test_toml_loads_agent_description_and_issue_thresholds(tmp_path) -> None:
    path = tmp_path / "traceport-agent.toml"
    path.write_text(
        """
[trace]
provider = "memory"
project = "demo"

[agent]
description = "A support agent that must ground refund claims in tool results."

[issues]
ordinary_min_evidence_sessions = 3
safety_min_evidence_sessions = 2
existing_min_evidence_sessions = 2

[evaluators]
min_evidence_traces = 4
min_control_traces = 5
min_sensitivity = 0.9
min_specificity = 0.95

[models]
investigator = "fake:test"
""".strip()
        + "\n",
        encoding="utf-8",
    )

    config = load_config(path)

    assert config.agent.normalized_description == (
        "A support agent that must ground refund claims in tool results."
    )
    assert config.issues.required_evidence_sessions("hallucination", existing=False) == 3
    assert config.issues.required_evidence_sessions("pii_leak", existing=False) == 2
    assert config.issues.required_evidence_sessions("guardrail_bypass", existing=False) == 2
    assert config.issues.required_evidence_sessions("hallucination", existing=True) == 2
    assert config.evaluators.min_evidence_traces == 4
    assert config.evaluators.min_control_traces == 5
    assert config.evaluators.min_sensitivity == 0.9
    assert config.evaluators.min_specificity == 0.95


def test_initial_config_renders_new_sections(tmp_path) -> None:
    path = tmp_path / "traceport-agent.toml"
    path.write_text(
        render_initial_config(
            provider="memory",
            project="demo",
            model="fake:test",
            repository_url=None,
        ),
        encoding="utf-8",
    )

    content = path.read_text(encoding="utf-8")
    config = load_config(path)

    assert "[agent]" in content
    assert 'description = ""' in content
    assert "[issues]" in content
    assert "[evaluators]" in content
    assert "[signals]" in content
    assert config.agent.normalized_description is None
    assert config.issues.ordinary_min_evidence_sessions == 2
    assert config.evaluators.min_evidence_traces == 2
    assert config.signals.negative_feedback_max_score == 0.0
