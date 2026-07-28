"""`run`: execute one bounded improvement scan."""

from __future__ import annotations

import argparse

from traceport_agent.cli._shared import context
from traceport_agent.core.repository import read_only_checkout
from traceport_agent.loop.run import run_scan


def run(args: argparse.Namespace) -> int:
    """Run one bounded scan, mounting the optional read-only repository once approved."""
    config, store = context(args)
    progress = print_progress if args.verbose else None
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


def print_progress(message: str) -> None:
    """Print one immediately visible, content-free progress line."""
    print(f"[traceport-agent] {message}", flush=True)
