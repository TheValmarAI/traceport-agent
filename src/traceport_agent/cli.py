"""Command-line operator surface for the one-shot improvement loop."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from traceport import Trace, TraceClient

from traceport_agent import __version__
from traceport_agent.config import (
    AgentConfig,
    load_config,
    render_initial_config,
)
from traceport_agent.dispatch import LogDispatcher, build_handoff
from traceport_agent.evaluators import LangChainJudge, test_evaluator
from traceport_agent.issues import IssueLifecycle
from traceport_agent.privacy import Redactor
from traceport_agent.repository import read_only_checkout, validate_repository_url
from traceport_agent.scan import run_scan
from traceport_agent.self_tracing import AgentTracer
from traceport_agent.state import StateStore


def main(argv: list[str] | None = None) -> int:
    """Run the Traceport Agent CLI."""
    load_dotenv()
    parser = _parser()
    args = parser.parse_args(argv)
    if args.command == "version":
        print(__version__)
        return 0
    try:
        return int(args.handler(args))
    except (FileNotFoundError, KeyError, RuntimeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="traceport-agent",
        description="Find and diagnose recurring agent failures from Traceport telemetry.",
    )
    parser.add_argument("--config", type=Path, default=Path("traceport-agent.toml"))
    parser.add_argument("--state", type=Path, default=Path(".traceport-agent"))
    commands = parser.add_subparsers(dest="command", required=True)

    init = commands.add_parser("init", help="Create config and bind a state directory.")
    init.add_argument("--provider", required=True)
    init.add_argument("--project", required=True)
    init.add_argument("--repo")
    init.add_argument("--model", required=True, help="Required provider:model identifier.")
    init.set_defaults(handler=_init)

    doctor = commands.add_parser("doctor", help="Validate provider, model, repository, and state.")
    doctor.set_defaults(handler=_doctor)

    overview = commands.add_parser("overview", help="Manage durable Agent Overview memory.")
    overview_commands = overview.add_subparsers(dest="overview_command", required=True)
    overview_show = overview_commands.add_parser("show")
    overview_show.set_defaults(handler=_overview_show)
    overview_approve = overview_commands.add_parser("approve")
    overview_approve.set_defaults(handler=_overview_approve)

    run = commands.add_parser("run", help="Run one bounded improvement scan.")
    run.add_argument("--since", type=_datetime)
    run.add_argument("--until", type=_datetime)
    run.add_argument("--max-sessions", type=int)
    run.add_argument(
        "--verbose",
        action="store_true",
        help="Print safe pipeline progress without message or credential content.",
    )
    run.set_defaults(handler=_run)

    issues = commands.add_parser("issues", help="Inspect and manage the issue board.")
    issue_commands = issues.add_subparsers(dest="issue_command", required=True)
    issues_list = issue_commands.add_parser("list")
    issues_list.add_argument(
        "--status", choices=["open", "resolved", "dismissed", "all"], default="open"
    )
    issues_list.set_defaults(handler=_issues_list)
    issues_show = issue_commands.add_parser("show")
    issues_show.add_argument("issue_id")
    issues_show.set_defaults(handler=_issues_show)
    for name, status in (
        ("close", "resolved"),
        ("dismiss", "dismissed"),
        ("reopen", "open"),
    ):
        command = issue_commands.add_parser(name)
        command.add_argument("issue_id")
        command.set_defaults(handler=_issue_transition, target_status=status)
    issues_send = issue_commands.add_parser("send")
    issues_send.add_argument("issue_id")
    issues_send.set_defaults(handler=_issue_send)
    issues_prioritize = issue_commands.add_parser("prioritize")
    issues_prioritize.add_argument("issue_id")
    issues_prioritize.add_argument("priority", choices=["unset", "low", "medium", "high", "urgent"])
    issues_prioritize.set_defaults(handler=_issue_prioritize)

    evals = commands.add_parser("evals", help="Inspect and test recurrence evaluators.")
    eval_commands = evals.add_subparsers(dest="eval_command", required=True)
    eval_list = eval_commands.add_parser("list")
    eval_list.set_defaults(handler=_evals_list)
    eval_show = eval_commands.add_parser("show")
    eval_show.add_argument("evaluator_id")
    eval_show.set_defaults(handler=_evals_show)
    eval_test = eval_commands.add_parser("test")
    eval_test.add_argument("evaluator_id")
    eval_test.set_defaults(handler=_evals_test)

    version = commands.add_parser("version")
    version.set_defaults(handler=lambda _: 0)
    return parser


def _init(args: argparse.Namespace) -> int:
    if args.config.exists():
        raise ValueError(f"Refusing to overwrite existing config: {args.config}")
    if args.repo:
        validate_repository_url(args.repo)
    content = render_initial_config(
        provider=args.provider,
        project=args.project,
        model=args.model,
        repository_url=args.repo,
    )
    args.config.parent.mkdir(parents=True, exist_ok=True)
    args.config.write_text(content, encoding="utf-8")
    config = load_config(args.config)
    store = _store(config, args.state)
    store.initialize()
    print(f"Created {args.config} and bound state at {store.root}.")
    print("Credentials were not written; supply them through environment variables.")
    return 0


def _doctor(args: argparse.Namespace) -> int:
    config, store = _context(args)
    checks: list[tuple[str, str]] = []
    store.initialize()
    checks.append(("state", f"writable and bound at {store.root}"))
    TraceClient.from_env(config.trace.provider)
    checks.append(("provider", f"{config.trace.provider} adapter configured"))
    _validate_model(config.models.investigator)
    checks.append(("model", f"{config.models.investigator} resolved"))
    tracer = AgentTracer.from_environment(config)
    checks.append(
        (
            "self-tracing",
            (
                "configured with isolated endpoint, workspace, project, and API key"
                if tracer.enabled
                else "disabled"
            ),
        )
    )
    try:
        if config.repository.url:
            validate_repository_url(config.repository.url)
            subprocess.run(
                [
                    "git",
                    "ls-remote",
                    "--exit-code",
                    config.repository.url,
                    config.repository.ref,
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=30,
            )
            checks.append(("repository", "reachable over read-only HTTPS"))
        else:
            checks.append(("repository", "not configured (optional)"))
    finally:
        tracer.close()
    for name, detail in checks:
        print(f"ok  {name}: {detail}")
    print("No credential values were displayed or persisted.")
    return 0


def _overview_show(args: argparse.Namespace) -> int:
    config, store = _context(args)
    store.initialize()
    del config
    if not store.overview_path.exists():
        raise FileNotFoundError("No Agent Overview exists. Run the agent once first.")
    print(store.overview_path.read_text(encoding="utf-8"))
    print(f"Approval: {'approved' if store.overview_is_approved() else 'approval required'}")
    return 0


def _overview_approve(args: argparse.Namespace) -> int:
    _, store = _context(args)
    digest = store.approve_overview()
    print(f"Approved current Agent Overview sha256:{digest}.")
    return 0


def _run(args: argparse.Namespace) -> int:
    config, store = _context(args)
    progress = _print_progress if args.verbose else None
    if not store.overview_path.exists() or not store.overview_is_approved():
        report = run_scan(
            config,
            store,
            since=args.since,
            until=args.until,
            max_sessions=args.max_sessions,
            progress=progress,
        )
    else:
        if progress is not None:
            progress("Preparing the optional read-only repository context.")
        with read_only_checkout(config.repository.url, config.repository.ref) as repository_path:
            report = run_scan(
                config,
                store,
                repository_path=repository_path,
                since=args.since,
                until=args.until,
                max_sessions=args.max_sessions,
                progress=progress,
            )
    print(report.model_dump_json(indent=2))
    if report.status == "approval_required":
        print("Review the generated Agent Overview, then run `traceport-agent overview approve`.")
    return 0


def _print_progress(message: str) -> None:
    """Print one immediately visible, content-free progress line."""
    print(f"[traceport-agent] {message}", flush=True)


def _issues_list(args: argparse.Namespace) -> int:
    _, store = _context(args)
    issues = store.list_issues()
    if args.status != "all":
        issues = [issue for issue in issues if issue.status == args.status]
    if not issues:
        print("No matching issues.")
        return 0
    for issue in issues:
        print(
            f"{issue.id}  {issue.status:<9} {issue.severity:<8} "
            f"{issue.category.value:<30} {issue.title}"
        )
    return 0


def _issues_show(args: argparse.Namespace) -> int:
    _, store = _context(args)
    print(store.get_issue(args.issue_id).model_dump_json(indent=2))
    return 0


def _issue_transition(args: argparse.Namespace) -> int:
    _, store = _context(args)
    issue = IssueLifecycle(store).transition(args.issue_id, args.target_status)
    print(f"{issue.id} is now {issue.status} at revision {issue.revision}.")
    return 0


def _issue_send(args: argparse.Namespace) -> int:
    config, store = _context(args)
    issue = store.get_issue(args.issue_id)
    result = LogDispatcher(store).dispatch(build_handoff(issue, config, store))
    print(result.model_dump_json(indent=2))
    return 0


def _issue_prioritize(args: argparse.Namespace) -> int:
    _, store = _context(args)
    issue = IssueLifecycle(store).set_priority(args.issue_id, args.priority)
    print(f"{issue.id} priority is now {issue.priority} at revision {issue.revision}.")
    return 0


def _evals_list(args: argparse.Namespace) -> int:
    _, store = _context(args)
    evaluators = store.list_evaluators()
    if not evaluators:
        print("No evaluators.")
    for evaluator in evaluators:
        print(f"{evaluator.id}  {evaluator.status:<20} {evaluator.kind:<10} {evaluator.name}")
    return 0


def _evals_show(args: argparse.Namespace) -> int:
    _, store = _context(args)
    print(store.get_evaluator(args.evaluator_id).model_dump_json(indent=2))
    return 0


def _evals_test(args: argparse.Namespace) -> int:
    config, store = _context(args)
    evaluator = store.get_evaluator(args.evaluator_id)
    issue = store.get_issue(evaluator.issue_id)
    client = TraceClient.from_env(config.trace.provider)
    evidence_sessions = [
        client.get_session(item.session_id, project=config.trace.project) for item in issue.evidence
    ]
    evidence = _unique_traces(
        trace for session in evidence_sessions for trace in session.full_traces
    )
    evidence_ids = {trace.id for trace in evidence}
    evidence_session_ids = {session.id for session in evidence_sessions}
    control_refs = client.list_sessions(
        project=config.trace.project,
        agent_only=True,
        limit=max(10, len(evidence) * 3),
    )
    control_sessions = [
        client.get_session(ref.id, project=config.trace.project)
        for ref in control_refs
        if ref.id not in evidence_session_ids
    ]
    controls = [
        trace
        for trace in _unique_traces(
            trace for session in control_sessions for trace in session.full_traces
        )
        if trace.id not in evidence_ids
    ][: max(2, len(evidence))]
    tested = test_evaluator(
        evaluator,
        evidence,
        controls,
        judge=LangChainJudge(
            config.models.evaluator or config.models.investigator,
            redactor=Redactor(config.privacy.extra_secret_patterns),
            per_message_chars=config.privacy.screener_message_chars,
            total_chars=config.privacy.screener_total_chars,
        ),
        min_evidence_traces=config.evaluators.min_evidence_traces,
        min_control_traces=config.evaluators.min_control_traces,
        min_sensitivity=config.evaluators.min_sensitivity,
        min_specificity=config.evaluators.min_specificity,
    )
    store.save_evaluator(tested)
    print(tested.model_dump_json(indent=2))
    return 0


def _context(args: argparse.Namespace) -> tuple[AgentConfig, StateStore]:
    config = load_config(args.config)
    return config, _store(config, args.state)


def _store(config: AgentConfig, state_path: Path) -> StateStore:
    return StateStore(state_path, config.state_identity)


def _validate_model(identifier: str) -> None:
    if ":" not in identifier or identifier.startswith(":") or identifier.endswith(":"):
        raise ValueError("Model identifiers must use provider:model format.")
    try:
        from langchain.chat_models import init_chat_model

        init_chat_model(identifier)
    except ImportError as error:
        raise RuntimeError("Deep Agents model dependencies are not installed.") from error
    except Exception as error:
        raise RuntimeError(f"Model `{identifier}` could not be initialized: {error}") from error


def _datetime(value: str) -> datetime:
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "Expected an ISO-8601 timestamp, for example 2026-07-27T12:00:00Z."
        ) from error


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)


def _unique_traces(traces: Iterable[Trace]) -> list[Trace]:
    unique: dict[str, Trace] = {}
    for trace in traces:
        unique[trace.id] = trace
    return list(unique.values())


if __name__ == "__main__":
    raise SystemExit(main())
