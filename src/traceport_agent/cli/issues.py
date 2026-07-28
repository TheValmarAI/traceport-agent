"""`issues`: inspect and manage the issue board, including handoff dispatch."""

from __future__ import annotations

import argparse

from traceport_agent.cli._shared import context
from traceport_agent.issues.dispatch import LogDispatcher, build_handoff
from traceport_agent.issues.lifecycle import IssueLifecycle


def issues_list(args: argparse.Namespace) -> int:
    """Print one summary line per issue, optionally filtered by status."""
    _, store = context(args)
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


def issues_show(args: argparse.Namespace) -> int:
    """Print one issue's full record as JSON."""
    _, store = context(args)
    print(store.get_issue(args.issue_id).model_dump_json(indent=2))
    return 0


def issue_transition(args: argparse.Namespace) -> int:
    """Move an issue to `args.target_status` (close, dismiss, or reopen)."""
    _, store = context(args)
    issue = IssueLifecycle(store).transition(args.issue_id, args.target_status)
    print(f"{issue.id} is now {issue.status} at revision {issue.revision}.")
    return 0


def issue_send(args: argparse.Namespace) -> int:
    """Build and locally log an auditable coding-agent handoff for one issue."""
    config, store = context(args)
    issue = store.get_issue(args.issue_id)
    result = LogDispatcher(store).dispatch(build_handoff(issue, config, store))
    print(result.model_dump_json(indent=2))
    return 0


def issue_prioritize(args: argparse.Namespace) -> int:
    """Set an issue's human-assigned priority."""
    _, store = context(args)
    issue = IssueLifecycle(store).set_priority(args.issue_id, args.priority)
    print(f"{issue.id} priority is now {issue.priority} at revision {issue.revision}.")
    return 0
