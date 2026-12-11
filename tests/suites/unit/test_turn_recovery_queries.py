import json
import os
import subprocess
from pathlib import Path

import pytest

from scripts import ensure_turn_password

ROOT = Path(__file__).resolve().parents[3]
KEY = "THERAPY_TURN_PASSWORD"
PRIVATE = "fixture-private-credential"


@pytest.mark.parametrize("case", [
    "no-containers", "docker-unavailable", "config", "app-ps", "relay-ps", "inspect",
    "malformed-inspect", "duplicate-inspect", "odd-model",
])
def test_recovery_attempts_restart_without_unsafe_credential_evidence(
    case: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    calls: list[list[str]] = []
    model = {
        "services": {
            name: {
                "environment": {KEY: PRIVATE},
                "command": [None] if case == "odd-model" and name == "turn"
                else [f"--user=therapy:{PRIVATE}"],
            }
            for name in ("therapy", "turn", "turn2")
        },
    }

    def run(args: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str] | subprocess.CompletedProcess[bytes]:
        calls.append(args)
        match args:
            case [_, "compose", "config", *_]:
                if case == "docker-unavailable":
                    raise FileNotFoundError
                if case == "config":
                    raise subprocess.CalledProcessError(42, args, stderr=PRIVATE)
                return subprocess.CompletedProcess(args, 0, stdout=json.dumps(model))
            case [_, "compose", "ps", *_]:
                label = "app-ps" if "--all" in args else "relay-ps"
                if case == label:
                    raise subprocess.CalledProcessError(43, args, stderr=PRIVATE)
                return subprocess.CompletedProcess(args, 0, stdout="" if case == "no-containers" else "id")
            case [_, "inspect", *_]:
                if case == "inspect":
                    raise subprocess.CalledProcessError(44, args, stderr=PRIVATE)
                rows = [f"{KEY}={PRIVATE}"] * (2 if case == "duplicate-inspect" else 1)
                return subprocess.CompletedProcess(args, 0, stdout="{" if case == "malformed-inspect" else json.dumps(rows))
            case [_, "compose", "restart", "therapy"]:
                return subprocess.CompletedProcess(args, 37, stdout=b"", stderr=b"")
            case _:
                pytest.fail("unexpected command")

    monkeypatch.setenv(KEY, PRIVATE)
    monkeypatch.setattr(ensure_turn_password.subprocess, "run", run)
    monkeypatch.setattr(ensure_turn_password.sys, "argv", ["probe", "recover-existing", "therapy", "docker", "compose"])

    assert ensure_turn_password.main() == 37
    assert calls[-1] == ["docker", "compose", "restart", "therapy"]
    lines = capsys.readouterr().err.splitlines()
    if case == "no-containers":
        assert lines == []
    else:
        assert len(lines) == 1
        assert "could not run" in lines[0]
        assert PRIVATE not in lines[0]


def test_crlf_credential_is_masked_before_decoding(capsys: pytest.CaptureFixture[str]) -> None:
    credential = "private\r\nfixture"
    script = "import os, sys; value = os.environ['THERAPY_TURN_PASSWORD'].encode(); os.write(1, value); os.write(2, value); sys.exit(37)"
    env = {**os.environ, KEY: credential}

    status = ensure_turn_password.run_redacted(["python3", "-c", script], env, credential)

    assert status == 37
    captured = capsys.readouterr()
    assert captured.out == "***"
    assert captured.err == "***"


def test_vps_unit_selects_the_validators_env_file() -> None:
    unit = (ROOT / "deploy/systemd/therapy-hostwatch.service").read_text()
    docs = (ROOT / "deploy/vps/README.md").read_text()

    assert "Environment=COMPOSE_ENV_FILES=/etc/therapy/vps.env" in unit
    assert "COMPOSE_ENV_FILES" in docs
