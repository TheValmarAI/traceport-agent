"""Read-only GitHub checkout prepared by the host, never by the model."""

from __future__ import annotations

import os
import stat
import subprocess
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlparse


def validate_repository_url(url: str) -> None:
    """Accept only credential-free HTTPS GitHub repository URLs."""
    parsed = urlparse(url)
    if (
        parsed.scheme != "https"
        or parsed.hostname not in {"github.com", "www.github.com"}
        or parsed.username is not None
        or parsed.password is not None
        or len(parsed.path.strip("/").split("/")) < 2
    ):
        raise ValueError("Repository must be a credential-free HTTPS GitHub URL.")


@contextmanager
def read_only_checkout(url: str | None, ref: str = "HEAD") -> Iterator[Path | None]:
    """Create a shallow temporary checkout and make every path non-writable."""
    if url is None:
        yield None
        return
    validate_repository_url(url)
    with tempfile.TemporaryDirectory(prefix="traceport-agent-repo-") as temporary:
        root = Path(temporary) / "repo"
        command = [
            "git",
            "clone",
            "--depth",
            "1",
            "--filter=blob:none",
        ]
        if ref != "HEAD":
            command.extend(["--branch", ref, "--single-branch"])
        command.extend([url, str(root)])
        subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
            timeout=120,
        )
        _make_read_only(root)
        yield root


def _make_read_only(root: Path) -> None:
    for current_root, directories, files in os.walk(root):
        for name in [*directories, *files]:
            path = Path(current_root) / name
            mode = path.stat().st_mode
            path.chmod(mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    root.chmod(root.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
