from __future__ import annotations

from traceport_agent.cli import main


def test_init_writes_no_credentials_and_first_run_requests_approval(tmp_path) -> None:
    config_path = tmp_path / "traceport-agent.toml"
    state_path = tmp_path / "state"
    result = main(
        [
            "--config",
            str(config_path),
            "--state",
            str(state_path),
            "init",
            "--provider",
            "memory",
            "--project",
            "demo",
            "--model",
            "fake:test",
        ]
    )
    assert result == 0
    config_text = config_path.read_text()
    assert "api_key" not in config_text.lower()
    assert "password" not in config_text.lower()

    result = main(
        [
            "--config",
            str(config_path),
            "--state",
            str(state_path),
            "run",
        ]
    )
    assert result == 0
    assert (state_path / "memories" / "AGENTS.md").exists()
