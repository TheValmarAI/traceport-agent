from __future__ import annotations

import pytest

from traceport_agent.core.repository import validate_repository_url


def test_repository_url_is_github_https_and_credential_free() -> None:
    validate_repository_url("https://github.com/example/agent")

    for url in (
        "http://github.com/example/agent",
        "https://token@github.com/example/agent",
        "https://gitlab.com/example/agent",
        "https://github.com/example",
    ):
        with pytest.raises(ValueError):
            validate_repository_url(url)
