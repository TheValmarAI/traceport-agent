"""Helpers shared by every CLI subcommand module."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from traceport_agent.core.config import AgentConfig, load_config
from traceport_agent.core.state import StateStore


def context(args: argparse.Namespace) -> tuple[AgentConfig, StateStore]:
    """Load the config file and bind its state store for one CLI invocation."""
    config = load_config(args.config)
    return config, store(config, args.state)


def store(config: AgentConfig, state_path: Path) -> StateStore:
    """Bind a state store at `state_path` to the identity declared by `config`."""
    return StateStore(state_path, config.state_identity)


def validate_model(identifier: str) -> None:
    """Raise if `identifier` isn't a resolvable `provider:model` identifier."""
    if ":" not in identifier or identifier.startswith(":") or identifier.endswith(":"):
        raise ValueError("Model identifiers must use provider:model format.")
    try:
        from langchain.chat_models import init_chat_model

        init_chat_model(identifier)
    except ImportError as error:
        raise RuntimeError("Deep Agents model dependencies are not installed.") from error
    except Exception as error:
        raise RuntimeError(f"Model `{identifier}` could not be initialized: {error}") from error


def parse_datetime(value: str) -> datetime:
    """Parse an ISO-8601 CLI argument, accepting a trailing `Z` for UTC."""
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "Expected an ISO-8601 timestamp, for example 2026-07-27T12:00:00Z."
        ) from error


def to_json(value: Any) -> str:
    """Serialize `value` to stable, ASCII-safe JSON for CLI output."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
