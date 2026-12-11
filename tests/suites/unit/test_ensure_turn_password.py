import json
import re
import stat
import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest

from scripts import ensure_turn_password


@pytest.fixture
def dotenv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    return tmp_path / ".env"


def test_creates_a_private_dotenv(dotenv: Path) -> None:
    ensure_turn_password.ensure_password([])

    assert stat.S_IMODE(dotenv.stat().st_mode) == 0o600
    assert re.fullmatch(rb"THERAPY_TURN_PASSWORD=[0-9a-f]{32,}\n", dotenv.read_bytes())


def test_preserves_a_dotenv_with_a_password(
    dotenv: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = b"# Keep the comment and CRLF\r\nTHERAPY_TURN_PASSWORD='custom value'\r\n"
    dotenv.write_bytes(original)
    dotenv.chmod(0o400)
    monkeypatch.setattr(ensure_turn_password, "has_password", Mock(return_value=True))

    ensure_turn_password.ensure_password([])

    assert dotenv.read_bytes() == original
    assert stat.S_IMODE(dotenv.stat().st_mode) == 0o400


def test_preserves_the_generated_value_on_the_second_run(
    dotenv: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ensure_turn_password.ensure_password([])
    original = dotenv.read_bytes()
    monkeypatch.setattr(ensure_turn_password, "has_password", Mock(return_value=True))

    ensure_turn_password.ensure_password([])

    assert dotenv.read_bytes() == original


def test_appends_after_an_empty_value_without_a_final_newline(
    dotenv: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = b"THERAPY_TURN_PASSWORD=''"
    dotenv.write_bytes(original)
    monkeypatch.setattr(ensure_turn_password, "has_password", Mock(return_value=False))

    ensure_turn_password.ensure_password([])

    assert dotenv.read_bytes().startswith(original + b"\nTHERAPY_TURN_PASSWORD=")


def test_password_is_not_written_to_output(
    dotenv: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ensure_turn_password.ensure_password([])

    assert dotenv.is_file()
    captured = capsys.readouterr()
    assert (captured.out, captured.err) == ("", "")


@pytest.mark.parametrize("operation", ["fsync", "replace"])
def test_failed_atomic_write_keeps_the_original_bytes_and_mode(
    dotenv: Path, monkeypatch: pytest.MonkeyPatch, operation: str
) -> None:
    original = b"# retained\n"
    dotenv.write_bytes(original)
    dotenv.chmod(0o644)
    monkeypatch.setattr(ensure_turn_password, "has_password", Mock(return_value=False))
    monkeypatch.setattr(ensure_turn_password.os, operation, Mock(side_effect=OSError("injected")))

    with pytest.raises(OSError, match="injected"):
        ensure_turn_password.ensure_password([])

    assert dotenv.read_bytes() == original
    assert stat.S_IMODE(dotenv.stat().st_mode) == 0o644
    assert list(dotenv.parent.iterdir()) == [dotenv]


def test_makes_a_symlink_target_private_before_writing(
    dotenv: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = dotenv.with_name("custom.env")
    target.write_bytes(b"# retained\n")
    target.chmod(0o644)
    dotenv.symlink_to(target.name)
    monkeypatch.setattr(ensure_turn_password, "has_password", Mock(return_value=False))

    ensure_turn_password.ensure_password([])

    assert dotenv.is_symlink()
    assert target.read_bytes().startswith(b"# retained\nTHERAPY_TURN_PASSWORD=")
    assert stat.S_IMODE(target.stat().st_mode) == 0o600


def test_warns_about_readable_existing_credentials_without_changing_them(
    dotenv: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    original = b"THERAPY_TURN_PASSWORD=credential-sentinel\n"
    dotenv.write_bytes(original)
    dotenv.chmod(0o644)
    monkeypatch.setattr(ensure_turn_password, "has_password", Mock(return_value=True))

    ensure_turn_password.ensure_password([])

    assert dotenv.read_bytes() == original
    assert stat.S_IMODE(dotenv.stat().st_mode) == 0o644
    captured = capsys.readouterr()
    assert len(captured.err.splitlines()) == 1
    assert "readable" in captured.err
    assert "credential-sentinel" not in captured.out + captured.err


def test_uses_at_least_128_bits_from_secrets(
    dotenv: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    random_hex = Mock(return_value="ab" * 16)
    monkeypatch.setattr(ensure_turn_password.secrets, "token_hex", random_hex)

    ensure_turn_password.ensure_password([])

    assert random_hex.call_count == 1
    assert random_hex.call_args.args[0] >= 16
    assert dotenv.read_bytes() == b"THERAPY_TURN_PASSWORD=" + b"ab" * 16 + b"\n"


@pytest.mark.parametrize("shell_override", [None, ""])
def test_rebuild_reuses_the_password_from_up_for_all_services(
    dotenv: Path, monkeypatch: pytest.MonkeyPatch, shell_override: str | None
) -> None:
    monkeypatch.delenv(ensure_turn_password.PASSWORD, raising=False)
    def has_password(_compose: list[str], _files: tuple[Path, ...]) -> bool:
        return dotenv.exists()

    monkeypatch.setattr(ensure_turn_password, "has_password", has_password)
    rendered: list[str] = []
    actions: list[list[str]] = []

    def run(
        args: list[str], *, env: dict[str, str], **_kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        built = ""
        if args[1] == "config":
            assert ensure_turn_password.PASSWORD not in env
            password = dotenv.read_text().split("=", 1)[1].strip()
            services = {
                name: {
                    "environment": {ensure_turn_password.PASSWORD: password},
                    "command": [f"--user=therapy:{password}"],
                }
                for name in ("therapy", "turn", "turn2")
            }
            built = json.dumps({"services": services})
            rendered.append(built)
        else:
            actions.append(args[1:])
        return subprocess.CompletedProcess(args, 0, stdout=built)

    monkeypatch.setattr(ensure_turn_password.subprocess, "run", run)
    monkeypatch.setattr(ensure_turn_password.sys, "argv", ["probe", "up", "therapy", "compose"])
    assert ensure_turn_password.main() == 0
    if shell_override is not None:
        monkeypatch.setenv(ensure_turn_password.PASSWORD, shell_override)
    monkeypatch.setattr(ensure_turn_password.sys, "argv", ["probe", "rebuild", "therapy", "compose"])
    assert ensure_turn_password.main() == 0

    assert len(rendered) == 2
    assert rendered[0] == rendered[1]
    assert actions == [
        ["up", "-d", "--build", "therapy", "turn", "turn2"],
        ["build", "--no-cache", "therapy"],
        ["up", "-d", "--no-build", "therapy", "turn", "turn2"],
    ]
