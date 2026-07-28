"""Atomic, schema-validated filesystem state."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel

from traceport_agent.core.models import (
    CodingAgentHandoff,
    Cursor,
    EvaluatorSpec,
    Issue,
    RegressionExample,
    ScanReport,
)

ModelT = TypeVar("ModelT", bound=BaseModel)

_STATE_DIRS = (
    "memories",
    "scans",
    "issues",
    "evaluators",
    "regression-examples",
    "handoffs",
)


class StateIdentityError(ValueError):
    """Raised when a state directory is reused for a different target."""


class StateStore:
    """Own all durable state reads and atomic writes."""

    def __init__(self, root: Path, identity: str) -> None:
        self.root = root.resolve()
        self.identity = identity

    def initialize(self) -> None:
        """Create and bind a state directory to exactly one target identity."""
        self.root.mkdir(parents=True, exist_ok=True)
        for name in _STATE_DIRS:
            (self.root / name).mkdir(exist_ok=True)
        identity_path = self.root / "state-identity.json"
        expected = {"schema_version": 1, "identity": self.identity}
        if identity_path.exists():
            existing = self._read_json(identity_path)
            if existing != expected:
                raise StateIdentityError(
                    "State directory belongs to a different provider/project/repository."
                )
        else:
            self._write_json(identity_path, expected)

    @contextmanager
    def lock(self) -> Iterator[None]:
        """Hold the single-run advisory lock for this state directory."""
        self.initialize()
        lock_path = self.root / ".run.lock"
        with lock_path.open("a+", encoding="utf-8") as handle:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError(
                    "Another Traceport Agent run owns this state directory."
                ) from error
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    @property
    def overview_path(self) -> Path:
        return self.root / "memories" / "AGENTS.md"

    def overview_hash(self) -> str | None:
        """Return the current Agent Overview digest."""
        if not self.overview_path.exists():
            return None
        return hashlib.sha256(self.overview_path.read_bytes()).hexdigest()

    def overview_is_approved(self) -> bool:
        """Return whether the current overview content has explicit approval."""
        path = self.root / "overview-approval.json"
        digest = self.overview_hash()
        return (
            digest is not None and path.exists() and self._read_json(path).get("sha256") == digest
        )

    def write_overview_draft(self, content: str) -> None:
        self._write_text(self.overview_path, content)

    def approve_overview(self) -> str:
        """Approve the exact current overview and return its digest."""
        digest = self.overview_hash()
        if digest is None:
            raise FileNotFoundError("No Agent Overview exists. Run the agent once first.")
        self._write_json(
            self.root / "overview-approval.json",
            {"schema_version": 1, "sha256": digest},
        )
        return digest

    def load_cursor(self) -> Cursor:
        path = self.root / "cursor.json"
        return self._read_model(path, Cursor) if path.exists() else Cursor()

    def save_cursor(self, cursor: Cursor) -> None:
        self._write_model(self.root / "cursor.json", cursor)

    def list_issues(self) -> list[Issue]:
        return self._list_models(self.root / "issues", Issue)

    def get_issue(self, issue_id: str) -> Issue:
        return self._read_model(self.root / "issues" / f"{issue_id}.json", Issue)

    def save_issue(self, issue: Issue) -> None:
        self._write_model(self.root / "issues" / f"{issue.id}.json", issue)
        self._write_text(self.root / "issues" / f"{issue.id}.md", _issue_markdown(issue))

    def list_evaluators(self) -> list[EvaluatorSpec]:
        return self._list_models(self.root / "evaluators", EvaluatorSpec)

    def get_evaluator(self, evaluator_id: str) -> EvaluatorSpec:
        return self._read_model(self.root / "evaluators" / f"{evaluator_id}.json", EvaluatorSpec)

    def save_evaluator(self, evaluator: EvaluatorSpec) -> None:
        self._write_model(self.root / "evaluators" / f"{evaluator.id}.json", evaluator)
        self._write_text(
            self.root / "evaluators" / f"{evaluator.id}.md",
            _evaluator_markdown(evaluator),
        )

    def save_regression_example(self, example: RegressionExample) -> None:
        self._write_model(self.root / "regression-examples" / f"{example.id}.json", example)

    def get_regression_example(self, example_id: str) -> RegressionExample:
        return self._read_model(
            self.root / "regression-examples" / f"{example_id}.json",
            RegressionExample,
        )

    def save_scan(self, scan: ScanReport) -> None:
        self._write_model(self.root / "scans" / f"{scan.id}.json", scan)

    def save_handoff(self, handoff: CodingAgentHandoff) -> None:
        self._write_model(self.root / "handoffs" / f"{handoff.id}.json", handoff)

    def find_handoff_by_key(self, idempotency_key: str) -> CodingAgentHandoff | None:
        for handoff in self._list_models(self.root / "handoffs", CodingAgentHandoff):
            if handoff.idempotency_key == idempotency_key:
                return handoff
        return None

    def _list_models(self, directory: Path, model: type[ModelT]) -> list[ModelT]:
        if not directory.exists():
            return []
        return [self._read_model(path, model) for path in sorted(directory.glob("*.json"))]

    def _read_model(self, path: Path, model: type[ModelT]) -> ModelT:
        return model.model_validate(self._read_json(path))

    def _write_model(self, path: Path, model: BaseModel) -> None:
        self._write_json(path, model.model_dump(mode="json"))

    @staticmethod
    def _read_json(path: Path) -> dict[str, Any]:
        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            raise ValueError(f"Expected a JSON object in {path}.")
        return value

    @staticmethod
    def _write_json(path: Path, value: dict[str, Any]) -> None:
        payload = json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
        StateStore._write_text(path, payload)

    @staticmethod
    def _write_text(path: Path, value: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        file_descriptor, temporary_name = tempfile.mkstemp(
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            text=True,
        )
        temporary_path = Path(temporary_name)
        try:
            with os.fdopen(file_descriptor, "w", encoding="utf-8") as handle:
                handle.write(value)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_path, path)
        finally:
            if temporary_path.exists():
                temporary_path.unlink()


def _issue_markdown(issue: Issue) -> str:
    evidence = "\n".join(
        (
            f"- `{item.provider}/{item.project or '-'}/{item.session_id}` "
            f"({len(item.trace_ids)} trace(s)) — {item.reason}"
        )
        for item in issue.evidence
    )
    locations = "\n".join(f"- `{location}`" for location in issue.source_locations)
    return (
        f"# {issue.title}\n\n"
        f"- ID: `{issue.id}`\n"
        f"- Category: `{issue.category.value}`\n"
        f"- Status: `{issue.status}`\n"
        f"- Severity: `{issue.severity}`\n"
        f"- Priority: `{issue.priority}`\n"
        f"- Revision: `{issue.revision}`\n\n"
        f"## Diagnosis\n\n{issue.diagnosis}\n\n"
        f"## Evidence\n\n{evidence or '- None'}\n\n"
        f"## Relevant source locations\n\n{locations or '- None'}\n"
    )


def _evaluator_markdown(evaluator: EvaluatorSpec) -> str:
    definition = (
        "\n".join(
            f"- `{predicate.field} {predicate.op} {predicate.value!r}`"
            for predicate in evaluator.predicates
        )
        if evaluator.kind == "structural"
        else evaluator.prompt or ""
    )
    return (
        f"# {evaluator.name}\n\n"
        f"- ID: `{evaluator.id}`\n"
        f"- Issue: `{evaluator.issue_id}`\n"
        f"- Kind: `{evaluator.kind}`\n"
        f"- Status: `{evaluator.status}`\n\n"
        f"## Definition\n\n{definition}\n"
    )
