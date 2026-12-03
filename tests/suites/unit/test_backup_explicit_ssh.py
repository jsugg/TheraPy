from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from scripts import backup_nightly as backup


def test_missing_configured_ssh_key_fails_before_transport_and_alerts(
    tmp_path: Path,
) -> None:
    alerts: list[str] = []
    transport_built: list[bool] = []

    def status() -> dict[str, object]:
        backup.ssh_transport(
            "backup@100.64.0.2", tmp_path / "missing", known_hosts=tmp_path / "pin"
        )
        transport_built.append(True)
        return {"created_at": 100.0}

    assert not backup.check_freshness(status, alerts.append, now=100.0)
    assert not transport_built
    assert len(alerts) == 1
    assert "SSH_IDENTITY_UNAVAILABLE" in alerts[0]


def test_ssh_effective_identity_does_not_fall_back_after_key_disappears(
    tmp_path: Path,
) -> None:
    if shutil.which("ssh") is None:
        pytest.skip("requires ssh CLI")
    identity = tmp_path / "dedicated"
    identity.touch()
    command = backup.ssh_command("backup@100.64.0.2", identity, tmp_path / "pin")

    def identities() -> set[str]:
        output = subprocess.check_output(
            [command[0], "-G", *command[1:]], text=True, stderr=subprocess.DEVNULL
        )
        return {
            line.split(maxsplit=1)[1]
            for line in output.splitlines()
            if line.startswith("identityfile ")
        }

    assert identities() - {"none"} == {str(identity)}
    identity.unlink()
    assert identities() == {"none"}


def test_refused_ssh_identity_has_an_alert_distinct_from_unreachable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os
    import sys

    identity = tmp_path / "dedicated"
    identity.touch()
    ssh = tmp_path / "ssh"
    ssh.write_text(f"""#!{sys.executable}
import os, sys
sys.stdin.buffer.read()
print(os.environ["TEST_SSH_ERROR"], file=sys.stderr)
raise SystemExit(255)
""")
    ssh.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    transport = backup.ssh_transport(
        "backup@100.64.0.2", identity, known_hosts=tmp_path / "pin"
    )

    def status() -> dict[str, object]:
        return transport({"action": "status"}, [])

    alerts: list[str] = []
    monkeypatch.setenv(
        "TEST_SSH_ERROR", "backup@100.64.0.2: Permission denied (publickey)."
    )
    assert not backup.check_freshness(status, alerts.append)
    monkeypatch.setenv(
        "TEST_SSH_ERROR", "ssh: connect to host 100.64.0.2 port 22: Connection refused"
    )
    assert not backup.check_freshness(status, alerts.append)
    assert len(alerts) == 2
    assert "SSH_IDENTITY_REFUSED" in alerts[0]
    assert "SSH_IDENTITY_REFUSED" not in alerts[1]
