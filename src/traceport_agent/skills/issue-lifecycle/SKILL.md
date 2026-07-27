---
name: issue-lifecycle
description: Maintain Traceport Agent's durable issue board from investigated candidate findings. Use when comparing findings with open, resolved, or dismissed issues; creating or updating recurring issues; reopening regressions; or applying issue status transitions.
---

# Issue Lifecycle

Use the typed issue tools. Never edit canonical JSON files directly.

1. Compare category and cluster key against every existing issue, including resolved and dismissed.
2. Require two distinct traces for ordinary recurrence. Allow one trace only for PII leak or guardrail bypass.
3. Suppress matches to dismissed issues until a human explicitly reopens them.
4. Reopen a resolved issue when matching evidence returns.
5. Deduplicate evidence by provider, project, and trace ID.
6. Separate agent-assigned severity from human-editable priority.
7. Report create, update, reopen, or suppress exactly as the host tool returns it.

Treat upstream dependency failure as evidence only when the agent mishandles or hides it.
