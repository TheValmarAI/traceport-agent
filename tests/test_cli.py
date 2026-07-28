from __future__ import annotations

from argparse import Namespace

from traceport_agent.cli import _parser, main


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


def test_doctor_reports_credential_free_self_tracing_status(tmp_path, monkeypatch, capsys) -> None:
    from traceport_agent.cli.init import doctor

    config_path = tmp_path / "traceport-agent.toml"
    config_path.write_text(
        """
[trace]
provider = "memory"
project = "demo"

[models]
investigator = "fake:test"
""".strip()
        + "\n",
        encoding="utf-8",
    )

    class FakeTracer:
        enabled = True

        def close(self) -> None:
            pass

    monkeypatch.setattr("traceport_agent.cli.init.TraceClient.from_env", lambda provider: object())
    monkeypatch.setattr("traceport_agent.cli.init.validate_model", lambda model: None)
    monkeypatch.setattr(
        "traceport_agent.cli.init.AgentTracer.from_environment",
        lambda config: FakeTracer(),
    )

    result = doctor(
        Namespace(
            config=config_path,
            state=tmp_path / "state",
        )
    )
    output = capsys.readouterr().out

    assert result == 0
    assert (
        "ok  self-tracing: configured with isolated endpoint, workspace, project, and API key"
        in output
    )
    assert "agent-key" not in output


def test_run_accepts_verbose_progress_flag() -> None:
    args = _parser().parse_args(["run", "--max-sessions", "10", "--verbose"])

    assert args.max_sessions == 10
    assert args.verbose is True
