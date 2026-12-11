"""File exports stay on the volume when THERAPY_REQUIRE_DATA_MARKER=1."""

from __future__ import annotations

import json
import os
import stat
import threading
from pathlib import Path
from typing import cast

import pytest

from tests.utils.type_contracts import HttpTestClient
from therapy.memory.__main__ import main as memory_main
from therapy.server.data_marker import MARKER_NAME

pytestmark = pytest.mark.usefixtures("disk_backed_guard_fixture")


@pytest.fixture
def volume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    data = tmp_path / "volume"
    data.mkdir()
    (data / MARKER_NAME).touch()
    monkeypatch.setenv("THERAPY_DATA_DIR", str(data))
    return data


@pytest.fixture
def required(monkeypatch: pytest.MonkeyPatch, volume: Path) -> Path:
    monkeypatch.setenv("THERAPY_REQUIRE_DATA_MARKER", "1")
    return volume


@pytest.fixture
def not_required(monkeypatch: pytest.MonkeyPatch, volume: Path) -> Path:
    monkeypatch.delenv("THERAPY_REQUIRE_DATA_MARKER", raising=False)
    return volume


def test_export_cli_refuses_an_outside_output_and_writes_nothing(
    required: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    outside = tmp_path / "export.json"

    assert memory_main(["export", "--output", str(outside)]) != 0

    assert not outside.exists()
    assert sorted(required.iterdir()) == [required / MARKER_NAME]
    assert "outside the data directory" in capsys.readouterr().err


def test_export_cli_writes_inside_the_data_directory_when_required(
    required: Path,
) -> None:
    inside = required / "exports" / "export.json"

    assert memory_main(["export", "--output", str(inside)]) == 0

    assert inside.is_file()


def test_export_cli_writes_anywhere_when_not_required(
    not_required: Path, tmp_path: Path
) -> None:
    outside = tmp_path / "export.json"

    assert memory_main(["export", "--output", str(outside)]) == 0

    assert outside.is_file()


def test_export_cli_writes_into_an_existing_pipe_when_not_required(
    not_required: Path, tmp_path: Path
) -> None:
    pipe = tmp_path / "export.pipe"
    os.mkfifo(pipe)
    received: list[bytes] = []
    reader = threading.Thread(target=lambda: received.append(pipe.read_bytes()), daemon=True)
    reader.start()

    assert memory_main(["export", "--output", str(pipe)]) == 0
    reader.join(timeout=10)

    assert stat.S_ISFIFO(pipe.lstat().st_mode)
    assert received
    assert json.loads(received[0])


def test_export_cli_refuses_a_symlink_outside_the_volume(
    required: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (required / "exports").symlink_to(outside)

    assert memory_main(["export", "--output", str(required / "exports" / "a.json")]) == 1

    assert list(outside.iterdir()) == []
    assert "outside the data directory" in capsys.readouterr().err


def test_export_cli_checks_marker_before_opening_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    absent = tmp_path / "absent"
    monkeypatch.setenv("THERAPY_DATA_DIR", str(absent))
    monkeypatch.setenv("THERAPY_REQUIRE_DATA_MARKER", "1")

    assert memory_main(["export", "--output", str(absent / "export.json")]) == 1

    assert not absent.exists()
    assert MARKER_NAME in capsys.readouterr().err


def test_guarded_export_requires_output_before_opening_storage(
    required: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert memory_main(["export"]) == 1

    captured = capsys.readouterr()
    assert "--output" in captured.err
    assert captured.out == ""
    assert list(required.iterdir()) == [required / MARKER_NAME]


@pytest.mark.parametrize("name", ["therapy-v2.db", "therapy-v2.db-wal", "therapy-v2.db-shm"])
def test_guarded_export_refuses_database_links(
    required: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], name: str
) -> None:
    outside = tmp_path / name
    (required / name).symlink_to(outside)

    assert memory_main(["export", "--output", str(required / "exports" / "export.json")]) == 1

    assert not outside.exists()
    assert "outside the data directory" in capsys.readouterr().err


@pytest.mark.parametrize("setting", ["0", "1"])
def test_export_replaces_hard_link_without_changing_target(
    volume: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, setting: str,
) -> None:
    monkeypatch.setenv("THERAPY_REQUIRE_DATA_MARKER", setting)
    outside = tmp_path / "original"
    outside.write_bytes(b"original")
    output = volume / "exports" / "export.json"
    output.parent.mkdir()
    output.hardlink_to(outside)

    assert memory_main(["export", "--output", str(output)]) == 0

    assert outside.read_bytes() == b"original"
    assert output.stat().st_ino != outside.stat().st_ino
    assert output.read_bytes().startswith(b"{")


def test_guarded_export_does_not_follow_a_swapped_output_parent(
    required: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from therapy.data import DataSovereignty

    outside = tmp_path / "outside"
    outside.mkdir()
    parent = required / "exports"
    parent.mkdir()

    def export_after_parent_changes(_store: DataSovereignty) -> bytes:
        parent.rename(required / "previous")
        parent.symlink_to(outside, target_is_directory=True)
        return b"{}"

    monkeypatch.setattr(DataSovereignty, "export_json", export_after_parent_changes)
    result = memory_main(["export", "--output", str(parent / "export.json")])

    assert not (outside / "export.json").exists()
    if result == 0:
        assert (required / "previous" / "export.json").read_bytes() == b"{}"


@pytest.mark.parametrize("entrypoint", ["cli", "http"])
@pytest.mark.parametrize("directory", ["audio", "research/sources"])
def test_guarded_restore_refuses_linked_private_storage(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest,
    entrypoint: str, directory: str,
) -> None:
    import shutil

    from therapy.data import DataSovereignty
    from therapy.memory import MemoryStore

    required = data_dir
    (required / MARKER_NAME).touch()
    monkeypatch.setenv("THERAPY_REQUIRE_DATA_MARKER", "1")
    store = MemoryStore(required)
    session = store.create_session()
    store.add_turn(session, "user", "voice", "en", "fixture", audio=b"\x00\x00")
    service = DataSovereignty(required)
    storage = required / directory
    if directory == "research/sources":
        (storage / "fixture.txt").write_text("research")
    snapshot = service.export_json()
    current = store.create_session()
    outside = required.with_name(required.name + "-outside")
    outside.mkdir()
    shutil.rmtree(storage)
    storage.symlink_to(outside, target_is_directory=True)

    if entrypoint == "cli":
        source = required / "snapshot.json"
        source.write_bytes(snapshot)
        assert memory_main(["restore", "--yes", "--input", str(source)]) == 1
    else:
        client = cast(HttpTestClient, request.getfixturevalue("client"))
        response = client.post(
            "/api/data/restore",
            files={"file": ("snapshot.json", snapshot, "application/json")},
        )
        assert response.status_code == 422

    assert list(outside.iterdir()) == []
    assert store.has_session(current)


def test_guarded_exports_must_use_exports_directory_and_delete_removes_it(
    required: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    outside_exports = required / "snapshot.json"
    assert memory_main(["export", "--output", str(outside_exports)]) == 1
    assert "exports/" in capsys.readouterr().err
    assert not outside_exports.exists()

    output = required / "exports" / "nested" / "snapshot.json"
    assert memory_main(["export", "--output", str(output)]) == 0
    assert output.is_file()

    assert memory_main(["delete", "--yes"]) == 0
    assert not (required / "exports").exists()
    assert "exports/" in capsys.readouterr().err


@pytest.mark.parametrize("command", [["delete", "--yes"], ["research-list"], ["export"]])
def test_guarded_commands_refuse_a_missing_data_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str], command: list[str],
) -> None:
    absent = tmp_path / "missing"
    monkeypatch.setenv("THERAPY_DATA_DIR", str(absent))
    monkeypatch.setenv("THERAPY_REQUIRE_DATA_MARKER", "1")

    assert memory_main(command) == 1
    assert not absent.exists()
    assert "Verify the volume is mounted" in capsys.readouterr().err


@pytest.mark.parametrize("path", ["therapy-v2.db", "therapy-v2.db-wal", "therapy-v2.db-shm", "audio/capture.json", ".encrypted-volume"])
@pytest.mark.parametrize("setting", ["0", "1"])
def test_export_refuses_live_storage(
    volume: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch,
    path: str, setting: str,
) -> None:
    monkeypatch.setenv("THERAPY_REQUIRE_DATA_MARKER", setting)
    assert memory_main(["export", "--output", str(volume / path)]) == 1
    assert "live storage" in capsys.readouterr().err
    assert list(volume.iterdir()) == [volume / MARKER_NAME]


@pytest.mark.parametrize("setting", ["0", "1"])
def test_export_refuses_a_hard_link_to_live_database(
    volume: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
    setting: str,
) -> None:
    from therapy.memory import MemoryStore

    monkeypatch.setenv("THERAPY_REQUIRE_DATA_MARKER", setting)
    store = MemoryStore(volume)
    store.create_session()
    store.invalidate_connections()
    database = volume / "therapy-v2.db"
    before = database.read_bytes()
    output = volume / "exports" / "alias.json"
    output.parent.mkdir()
    output.hardlink_to(database)

    assert memory_main(["export", "--output", str(output)]) == 1
    assert "live storage" in capsys.readouterr().err
    assert output.samefile(database)
    assert database.read_bytes() == before


@pytest.mark.parametrize("setting", ["0", "1"])
def test_delete_reports_removing_only_the_exports_symlink(
    volume: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str], setting: str,
) -> None:
    monkeypatch.setenv("THERAPY_REQUIRE_DATA_MARKER", setting)
    outside = tmp_path / "outside"
    outside.mkdir()
    snapshot = outside / "snapshot.json"
    snapshot.write_text("original")
    exports = volume / "exports"
    exports.symlink_to(outside, target_is_directory=True)

    assert memory_main(["delete", "--yes"]) == 0
    assert not exports.is_symlink()
    assert snapshot.read_text() == "original"
    err = capsys.readouterr().err
    assert "Removed the exports/ symlink." in err
    assert "Removed exports/." not in err
