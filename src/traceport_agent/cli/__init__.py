"""Command-line operator surface for the one-shot improvement loop."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv

from traceport_agent import __version__
from traceport_agent.cli import init as init_cmd
from traceport_agent.cli import run as run_cmd
from traceport_agent.cli._shared import parse_datetime
from traceport_agent.cli.evals import evals_list, evals_show, evals_test
from traceport_agent.cli.issues import (
    issue_prioritize,
    issue_send,
    issue_transition,
    issues_list,
    issues_show,
)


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
    """Build the `traceport-agent` argument parser and wire each subcommand to its handler."""
    parser = argparse.ArgumentParser(
        prog="traceport-agent",
        description="Find and diagnose recurring agent failures from Traceport telemetry.",
    )
    parser.add_argument("--config", type=Path, default=Path("traceport-agent.toml"))
    parser.add_argument("--state", type=Path, default=Path(".traceport-agent"))
    commands = parser.add_subparsers(dest="command", required=True)

    init_parser = commands.add_parser("init", help="Create config and bind a state directory.")
    init_parser.add_argument("--provider", required=True)
    init_parser.add_argument("--project", required=True)
    init_parser.add_argument("--repo")
    init_parser.add_argument("--model", required=True, help="Required provider:model identifier.")
    init_parser.set_defaults(handler=init_cmd.init)

    doctor_parser = commands.add_parser(
        "doctor", help="Validate provider, model, repository, and state."
    )
    doctor_parser.set_defaults(handler=init_cmd.doctor)

    overview = commands.add_parser("overview", help="Manage durable Agent Overview memory.")
    overview_commands = overview.add_subparsers(dest="overview_command", required=True)
    overview_show_parser = overview_commands.add_parser("show")
    overview_show_parser.set_defaults(handler=init_cmd.overview_show)
    overview_approve_parser = overview_commands.add_parser("approve")
    overview_approve_parser.set_defaults(handler=init_cmd.overview_approve)

    run_parser = commands.add_parser("run", help="Run one bounded improvement scan.")
    run_parser.add_argument("--since", type=parse_datetime)
    run_parser.add_argument("--until", type=parse_datetime)
    run_parser.add_argument("--max-sessions", type=int)
    run_parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print safe pipeline progress without message or credential content.",
    )
    run_parser.set_defaults(handler=run_cmd.run)

    issues = commands.add_parser("issues", help="Inspect and manage the issue board.")
    issue_commands = issues.add_subparsers(dest="issue_command", required=True)
    issues_list_parser = issue_commands.add_parser("list")
    issues_list_parser.add_argument(
        "--status", choices=["open", "resolved", "dismissed", "all"], default="open"
    )
    issues_list_parser.set_defaults(handler=issues_list)
    issues_show_parser = issue_commands.add_parser("show")
    issues_show_parser.add_argument("issue_id")
    issues_show_parser.set_defaults(handler=issues_show)
    for name, status in (
        ("close", "resolved"),
        ("dismiss", "dismissed"),
        ("reopen", "open"),
    ):
        command = issue_commands.add_parser(name)
        command.add_argument("issue_id")
        command.set_defaults(handler=issue_transition, target_status=status)
    issues_send_parser = issue_commands.add_parser("send")
    issues_send_parser.add_argument("issue_id")
    issues_send_parser.set_defaults(handler=issue_send)
    issues_prioritize_parser = issue_commands.add_parser("prioritize")
    issues_prioritize_parser.add_argument("issue_id")
    issues_prioritize_parser.add_argument(
        "priority", choices=["unset", "low", "medium", "high", "urgent"]
    )
    issues_prioritize_parser.set_defaults(handler=issue_prioritize)

    evals = commands.add_parser("evals", help="Inspect and test recurrence evaluators.")
    eval_commands = evals.add_subparsers(dest="eval_command", required=True)
    eval_list = eval_commands.add_parser("list")
    eval_list.set_defaults(handler=evals_list)
    eval_show = eval_commands.add_parser("show")
    eval_show.add_argument("evaluator_id")
    eval_show.set_defaults(handler=evals_show)
    eval_test = eval_commands.add_parser("test")
    eval_test.add_argument("evaluator_id")
    eval_test.set_defaults(handler=evals_test)

    version = commands.add_parser("version")
    version.set_defaults(handler=lambda _: 0)
    return parser


if __name__ == "__main__":
    raise SystemExit(main())
