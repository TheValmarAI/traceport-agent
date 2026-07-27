# Traceport Agent

Traceport Agent is an open-source, file-based improvement loop for production AI agents. It reads
telemetry through [Traceport](https://github.com/TheValmarAI/traceport), screens compact
trajectories, investigates recurring failures with LangChain Deep Agents, and produces reviewable
issues, recurrence evaluators, regression assertions, and coding-agent handoffs.

V0.1 is deliberately advisory:

- no trace-provider writes
- no web UI or database
- no repository writes or code execution
- no generated Python or JavaScript evaluators
- no PR creation or deployment
- no external handoff delivery

## Install

Install the provider extra you need:

```bash
uv add 'traceport-agent[langsmith]'
uv add 'traceport-agent[logfire]'
uv add 'traceport-agent[langfuse]'
uv add 'traceport-agent[phoenix]'
```

Python 3.11 or newer is required. Credentials must be supplied through provider and model
environment variables; they are never accepted in `traceport-agent.toml`.

## LangSmith connection example

Install Traceport Agent with the LangSmith adapter:

```bash
uv add 'traceport-agent[langsmith]'
```

Export the LangSmith read credential and the credential for the model Traceport Agent will use.
The values below are placeholders; do not put them in `traceport-agent.toml` or commit them:

```bash
export LANGSMITH_API_KEY="lsv2_..."
export OPENAI_API_KEY="sk-..."
```

Hosted LangSmith uses its default API endpoint. Set these only when your LangSmith deployment or
account requires them:

```bash
export LANGSMITH_ENDPOINT="https://api.smith.langchain.com"
export LANGSMITH_WORKSPACE_ID="your-workspace-id"
```

Before configuring the agent, you can verify the Traceport connection directly. `my-agent` must
be the exact LangSmith project containing the traces you want to analyze:

```bash
traceport traces \
  --provider langsmith \
  --project my-agent \
  --since 7d \
  --limit 5
```

Then initialize Traceport Agent with the same provider and project:

```bash
traceport-agent init \
  --provider langsmith \
  --project my-agent \
  --repo https://github.com/example/my-agent \
  --model openai:gpt-5.5

traceport-agent doctor
```

This writes the provider and project to `traceport-agent.toml`, while credentials remain in the
process environment. `doctor` checks that the LangSmith adapter, model, state directory, and
optional repository are reachable without printing credential values. `LANGSMITH_PROJECT` is not
required for reading: Traceport Agent passes `[trace].project` from its TOML configuration to
Traceport.

## Quick start

```bash
traceport-agent init \
  --provider langsmith \
  --project my-agent \
  --repo https://github.com/example/my-agent \
  --model openai:gpt-5.5

traceport-agent doctor
traceport-agent run
traceport-agent overview show
traceport-agent overview approve
traceport-agent run
traceport-agent issues list
```

The first run drafts `state/memories/AGENTS.md` and exits. Analysis begins only after the exact
current file hash is approved.

By default the CLI reads `traceport-agent.toml` and stores state under `.traceport-agent/`. Override
them before the command:

```bash
traceport-agent --config /config/traceport-agent.toml --state /state run
```

Run this one-shot command from cron, Kubernetes, Cloud Run Jobs, or another external scheduler.
A six-hour cadence is a useful starting point.

## Commands

```text
traceport-agent init --provider ... --project ... --repo ... --model ...
traceport-agent doctor
traceport-agent overview show
traceport-agent overview approve
traceport-agent run [--since ...] [--until ...] [--max-traces ...]
traceport-agent issues list|show|close|dismiss|reopen|prioritize|send
traceport-agent evals list|show|test
```

`issues send` invokes `LogDispatcher`. Its result is `logged` or `already_logged`; it makes no
network call and never reports that the handoff was sent.

## Processing loop

```text
list references -> compact trajectories -> batches of 20
  -> specialized screening -> flagged full-trace investigation
  -> issue matching -> safe evaluator validation
  -> redacted regression assertions -> scan report
```

The default scan bootstraps seven days, then advances a watermark with a 15-minute overlap and
trace-ID deduplication. It processes at most 500 traces, uses batches of 20, and allows four
concurrent batches.

Ordinary issue creation requires two distinct evidence traces. A high-severity PII or guardrail
finding may create an issue from one trace, but its evaluator remains proposed until validation has
enough examples. Resolved issues reopen on matching evidence; dismissed issues remain suppressed
until a human reopens them.

## Deep Agent access

The supervisor uses a `CompositeBackend` with ephemeral scratch state and virtual filesystem
routes:

| Route | Access |
| --- | --- |
| `/memories/` | persistent, read-only to the model |
| `/artifacts/` | persistent, read-only to the model |
| `/skills/` | bundled and user-controlled skills, read-only |
| `/repo/` | temporary shallow checkout, investigator read-only |

No shell backend is installed. The host creates a credential-free HTTPS GitHub checkout, removes
write permissions, mounts it only for the scan, and never executes repository code.

Typed tool capabilities are separate from methodology skills. Screeners receive only
`list_scan_records` and `get_trajectory`. Only investigators receive `get_trace_context`, and that
tool rejects IDs that were not explicitly flagged. Canonical issue, evaluator, memory, and handoff
writes remain host-controlled.

The bundled original skills are:

- `issue-lifecycle`
- `trace-triage`
- `issue-investigation`
- `eval-design`
- `memory-curation`
- `coding-agent-handoff`

Add user-managed skill directories with `extra_skill_dirs` in the TOML configuration. Traceport
Agent does not vendor LangChain's eval-engineering skill or Phoenix skills.

```toml
extra_skill_dirs = ["/opt/my-agent-skills"]
```

## State and contracts

```text
state/
├── memories/AGENTS.md
├── overview-approval.json
├── cursor.json
├── scans/
├── issues/
├── evaluators/
├── regression-examples/
└── handoffs/
```

Canonical artifacts are schema-validated JSON with `schema_version: 1`. Markdown issue and evaluator
files are regenerated human projections. Writes use a same-directory temporary file, `fsync`, and
atomic replace. An advisory state lock prevents overlapping runs. Each state directory is bound to
one provider/project/repository identity.

Only trace IDs, metrics, and capped redacted excerpts are persisted by default. Full traces remain
in memory during the current run.

## Evaluators

Structural evaluators use a whitelisted predicate DSL over trace status, tool counts, repeated
calls, errors, latency, tokens, metadata, contains, and bounded regex. Arbitrary code cannot be
represented or executed. Semantic evaluators require a structured Boolean judge verdict plus an
explanation.

An evaluator becomes `validated_on_sample` only with at least two decisive evidence traces, two
decisive clean controls, sensitivity at least 0.8, and specificity at least 0.8. Skipped cases do
not count; tool or model failures remain infrastructure errors.

Regression examples retain redacted inputs/context and grounded assertions. Failed production
answers are evidence, never ground truth.

## Container

Build from this package directory:

```bash
docker build -t traceport-agent:0.1.0 .
docker run --rm \
  --env-file traceport-agent.env \
  -v "$PWD/traceport-agent.toml:/config/traceport-agent.toml:ro" \
  -v "$PWD/state:/state" \
  traceport-agent:0.1.0 \
  --config /config/traceport-agent.toml --state /state run
```

See `examples/` for a Kubernetes CronJob and GitHub Actions schedule.

## Development

```bash
uv sync
uv run ruff format --check src tests
uv run ruff check src tests
uv run mypy src
uv run pytest
uv build
```

Live provider and model tests are intentionally opt-in and credential-gated.

Traceport Agent depends on the existing Traceport `0.1.x` public API. It derives its bounded
screening trajectory internally from `Trace.agent_spans`, so Traceport itself requires no API or
schema changes.

## Methodology and attribution

The compact-screening, specialized-investigation, persistent-memory, and discovery-before-fixing
workflow is informed by [LangSmith Engine's technical
write-up](https://www.langchain.com/blog/how-we-built-langsmith-engine-our-agent-for-improving-agents)
and [Engine documentation](https://docs.langchain.com/langsmith/engine). The tool/skill separation
and telemetry-first diagnostic boundary are also informed by [Arize's agent-harness
article](https://arize.com/blog/closing-the-loop-coding-agents-telemetry-and-the-path-to-self-improving-software/).

Deep Agents is used as an MIT-licensed dependency. The six Traceport Agent skills are original
implementations of public methodology. This package does not copy or vendor LangChain's
eval-engineering skill or Phoenix skills; users may mount separately obtained skills through
`extra_skill_dirs`.
