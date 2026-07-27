# Changelog

## 0.1.0 (2026-07-27)

Initial release.

- one-shot CLI and externally scheduled container
- optional content-free `--verbose` progress for every scan stage
- Traceport-backed session screening and flagged-session investigation
- shared Traceport bounded session transcripts for screener and investigator context
- LLM-span token accounting that ignores copied middleware counters
- content-bounded investigator telemetry with no model-accessible full expansion
- investigator-only, redacted and budgeted message chunk reads for flagged sessions
- beginning-and-end excerpts for every truncated Traceport transcript message
- directly invoked, restricted Deep Agent screener and investigator without an LLM supervisor hop
- durable Agent Overview approval and schema-versioned file issue board
- deterministic issue matching, dismissal suppression, and resolved-issue reopening
- safe structural and LLM-judge evaluator contracts with sample validation
- separate host-controlled evaluator testing and redacted regression assertion creation
- public coding-agent dispatcher protocol and audit-only `LogDispatcher`
- optional LangSmith self-tracing with a fully isolated endpoint, workspace, project, and API key
- structured CandidateFinding responses with automatic schema-correction retries
- configurable agent description, session evidence thresholds, and evaluator promotion thresholds
- deliberately small telemetry checks for explicit errors, timeouts, evaluator failures, and
  negative feedback; behavioral anomalies remain semantic
- exact compact semantic assessments for present deterministic signals, with missing, duplicate,
  and extra assessments rejected and feedback-aware sessions rescanned
