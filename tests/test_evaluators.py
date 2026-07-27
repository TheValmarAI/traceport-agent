from __future__ import annotations

import pytest
from conftest import make_trace

from traceport_agent.evaluators import (
    LangChainJudge,
    evaluate_structural,
)
from traceport_agent.evaluators import (
    test_evaluator as run_evaluator_test,
)
from traceport_agent.models import EvaluatorSpec, StructuralPredicate


def test_structural_evaluator_validates_on_two_evidence_and_controls() -> None:
    evaluator = EvaluatorSpec(
        id="eval-loop",
        issue_id="iss-loop",
        kind="structural",
        name="Loop recurrence",
        predicates=[StructuralPredicate(field="repeated_call_count", op="gte", value=3)],
    )
    tested = run_evaluator_test(
        evaluator,
        [make_trace("bad-1", repeated_calls=3), make_trace("bad-2", repeated_calls=4)],
        [make_trace("good-1", clean_tool=True), make_trace("good-2", clean_tool=True)],
    )
    assert tested.status == "validated_on_sample"
    assert tested.validation is not None
    assert tested.validation.sensitivity == 1
    assert tested.validation.specificity == 1


def test_configured_thresholds_control_sample_promotion() -> None:
    def evaluator() -> EvaluatorSpec:
        return EvaluatorSpec(
            id="eval-loop",
            issue_id="iss-loop",
            kind="structural",
            name="Loop recurrence",
            predicates=[StructuralPredicate(field="repeated_call_count", op="gte", value=3)],
        )

    evidence = [make_trace("bad-1", repeated_calls=3)]
    controls = [make_trace("good-1", clean_tool=True)]

    assert run_evaluator_test(evaluator(), evidence, controls).status == "proposed"
    assert (
        run_evaluator_test(
            evaluator(),
            evidence,
            controls,
            min_evidence_traces=1,
            min_control_traces=1,
            min_sensitivity=1.0,
            min_specificity=1.0,
        ).status
        == "validated_on_sample"
    )


def test_predicate_dsl_cannot_execute_code_or_unsafe_regex() -> None:
    evaluator = EvaluatorSpec(
        id="eval-regex",
        issue_id="iss-regex",
        kind="structural",
        name="Safe regex",
        predicates=[StructuralPredicate(field="regex", op="matches", value=r"(?=danger)")],
    )
    tested = run_evaluator_test(
        evaluator,
        [make_trace("bad")],
        [make_trace("good")],
    )
    assert tested.status == "proposed"
    assert tested.validation is not None
    assert {case.outcome for case in tested.validation.cases} == {"infrastructure_error"}

    outcome, _ = evaluate_structural(
        EvaluatorSpec(
            id="eval-status",
            issue_id="iss-status",
            kind="structural",
            name="Status",
            predicates=[StructuralPredicate(field="trace_status", op="eq", value="OK")],
        ),
        make_trace("ok"),
    )
    assert outcome == "caught"


def test_judge_rejects_ungrounded_structured_output() -> None:
    class FakeStructuredModel:
        def invoke(self, messages):
            del messages
            return {
                "verdict": True,
                "explanation": "It failed.",
                "evidence": ["an unrelated claim"],
            }

    judge = LangChainJudge("fake:test")
    judge._model = FakeStructuredModel()

    with pytest.raises(ValueError, match="did not reference"):
        judge("Check recurrence.", make_trace("trace-1"))
