"""`init`, `doctor`, and `overview`: create config/state and validate the environment."""

from __future__ import annotations

import argparse
import subprocess

from traceport import TraceClient

from traceport_agent.cli._shared import context, store, validate_model
from traceport_agent.core.config import load_config, render_initial_config
from traceport_agent.core.repository import validate_repository_url
from traceport_agent.core.self_tracing import AgentTracer


def init(args: argparse.Namespace) -> int:
    """Write a new config file and bind an empty state directory to it."""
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
    bound_store = store(config, args.state)
    bound_store.initialize()
    print(f"Created {args.config} and bound state at {bound_store.root}.")
    print("Credentials were not written; supply them through environment variables.")
    return 0


def doctor(args: argparse.Namespace) -> int:
    """Validate state, provider, model, self-tracing, and repository; print no credentials."""
    config, bound_store = context(args)
    checks: list[tuple[str, str]] = []
    bound_store.initialize()
    checks.append(("state", f"writable and bound at {bound_store.root}"))
    TraceClient.from_env(config.trace.provider)
    checks.append(("provider", f"{config.trace.provider} adapter configured"))
    validate_model(config.models.investigator)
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


def overview_show(args: argparse.Namespace) -> int:
    """Print the current Agent Overview and its approval status."""
    config, bound_store = context(args)
    bound_store.initialize()
    del config
    if not bound_store.overview_path.exists():
        raise FileNotFoundError("No Agent Overview exists. Run the agent once first.")
    print(bound_store.overview_path.read_text(encoding="utf-8"))
    print(f"Approval: {'approved' if bound_store.overview_is_approved() else 'approval required'}")
    return 0


def overview_approve(args: argparse.Namespace) -> int:
    """Approve the current Agent Overview so scheduled analysis can proceed."""
    _, bound_store = context(args)
    digest = bound_store.approve_overview()
    print(f"Approved current Agent Overview sha256:{digest}.")
    return 0
