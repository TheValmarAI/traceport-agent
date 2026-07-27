---
name: eval-design
description: Design and validate safe recurrence evaluators and assertion-based regression examples for confirmed Traceport Agent issues. Use after an issue has grounded evidence traces and matched clean controls, without generating executable evaluator code.
---

# Eval Design

Prefer the smallest evaluator that detects the diagnosed recurrence.

1. Use the structural predicate DSL when telemetry can decide the outcome.
2. Use an LLM judge only when semantic judgment is necessary; require a Boolean verdict and evidence-based explanation.
3. Never emit Python, JavaScript, shell, templates, or expressions for execution.
4. Test against issue evidence and time/tool-matched clean controls.
5. Treat missing applicability as skipped and provider/model failure as infrastructure error.
6. Mark validation only with at least two decisive evidence traces, two decisive controls, sensitivity at least 0.8, and specificity at least 0.8.
7. Keep failed cases when validation remains proposed.
8. Build regression assertions from repository policy, tool results, deterministic state, or explicit human review. Never use the failed production answer as ground truth.
