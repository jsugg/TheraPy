import json
import subprocess
from pathlib import Path

import pytest

from scripts import ensure_turn_password

ROOT = Path(__file__).resolve().parents[3]
KEY = "THERAPY_TURN_PASSWORD"
PRIVATE = "test-private-credential"
SERVICES = ("therapy", "turn", "turn2")


def compose_model(*, password: str = PRIVATE, disagree: bool = False) -> str:
    return json.dumps({
        "services": {
            name: {
                "environment": {KEY: password},
                "command": [
                    "--user=therapy:" + ("different-credential" if disagree and name == "turn" else password)
                ],
            }
            for name in SERVICES
        },
    })


@pytest.fixture
def workdir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(KEY, PRIVATE)
    return tmp_path


def test_compose_requires_an_explicit_turn_password() -> None:
    compose = (ROOT / "compose.yaml").read_text()

    assert compose.count("${THERAPY_TURN_PASSWORD:?set THERAPY_TURN_PASSWORD (run make up once)}") == 5
    assert "${THERAPY_TURN_PASSWORD:-therapy-local}" not in compose


@pytest.mark.parametrize(("environment_password", "reason"), [("therapy-local", "sample"), (PRIVATE, "disagrees")])
def test_coturn_refuses_an_explicit_sample_before_exec(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, environment_password: str, reason: str,
) -> None:
    stub = tmp_path / "docker-entrypoint.sh"
    stub.write_text("#!/bin/sh\nprintf 'unexpected relay launch\\n'\n")
    stub.chmod(0o700)
    monkeypatch.setenv("PATH", f"{tmp_path}:/usr/bin:/bin")
    monkeypatch.setenv(KEY, environment_password)

    result = subprocess.run(
        ["sh", str(ROOT / "deploy/turn/entrypoint.sh"), "--user=therapy:therapy-local"],
        capture_output=True, text=True, check=False,
    )

    assert result.returncode != 0
    assert "unexpected relay launch" not in result.stdout
    assert reason in result.stderr
    assert "therapy-local" not in result.stderr


@pytest.mark.parametrize(("action", "failed_command"), [("up", "up"), ("rebuild", "build")])
def test_lifecycle_redacts_both_streams_and_preserves_failure_status(
    workdir: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
    action: str, failed_command: str,
) -> None:
    commands: list[str] = []

    def run(args: list[str], *, check: bool, **options: object) -> subprocess.CompletedProcess[str] | subprocess.CompletedProcess[bytes]:
        commands.append(args[1])
        if args[1] == "config":
            return subprocess.CompletedProcess(args, 0, stdout=compose_model())
        assert args[1] == failed_command
        assert options.get("capture_output") is True
        result = subprocess.CompletedProcess(args, 37, stdout=f"stdout {PRIVATE}\n".encode(),
                                             stderr=f"stderr {PRIVATE} {PRIVATE}\n".encode())
        if check:
            result.check_returncode()
        return result

    monkeypatch.setattr(ensure_turn_password.subprocess, "run", run)
    monkeypatch.setattr(ensure_turn_password.sys, "argv", ["probe", action, "therapy", "compose"])

    assert ensure_turn_password.main() == 37
    assert commands == ["config", failed_command]
    captured = capsys.readouterr()
    assert captured.out == "stdout ***\n"
    assert captured.err == "stderr *** ***\n"


def test_changed_relay_user_command_refuses_before_start(
    workdir: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    commands: list[str] = []

    def run(args: list[str], **_options: object) -> subprocess.CompletedProcess[str]:
        commands.append(args[1])
        return subprocess.CompletedProcess(args, 0, stdout=compose_model(disagree=True))

    monkeypatch.setattr(ensure_turn_password.subprocess, "run", run)
    monkeypatch.setattr(ensure_turn_password.sys, "argv", ["probe", "up", "therapy", "compose"])

    assert ensure_turn_password.main() == 1
    assert commands == ["config"]
    error = capsys.readouterr().err
    assert "inconsistent" in error or "disagree" in error
    assert PRIVATE not in error
    assert "different-credential" not in error


@pytest.mark.parametrize(("container_password", "reason"), [
    (PRIVATE, ""),
    (None, "missing"),
    ("therapy-local", "sample"),
    ("different-private-credential", "disagrees"),
])
def test_recovery_restarts_only_with_matching_private_container_credentials(
    workdir: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
    container_password: str | None, reason: str,
) -> None:
    commands: list[list[str]] = []

    def run(args: list[str], **_options: object) -> subprocess.CompletedProcess[str]:
        commands.append(args)
        if args[2:3] == ["config"]:
            output = compose_model()
        elif args[2:3] == ["ps"]:
            output = "container-id\n"
        elif args[1] == "inspect":
            output = json.dumps([] if container_password is None else [f"{KEY}={container_password}"])
        else:
            output = ""
        return subprocess.CompletedProcess(args, 0, stdout=output, stderr="")

    monkeypatch.setattr(ensure_turn_password.subprocess, "run", run)
    monkeypatch.setattr(ensure_turn_password.sys, "argv", [
        "probe", "recover-existing", "therapy", "docker", "compose",
    ])

    result = ensure_turn_password.main()
    if not reason:
        assert result == 0
        assert commands[-1] == ["docker", "compose", "restart", "therapy"]
    else:
        assert result == 1
        assert not any("restart" in command or "up" in command for command in commands)
        lines = capsys.readouterr().err.splitlines()
        assert len(lines) == 1
        assert reason in lines[0].lower()
        assert PRIVATE not in lines[0]
        if container_password:
            assert container_password not in lines[0]
    assert list(workdir.iterdir()) == []
