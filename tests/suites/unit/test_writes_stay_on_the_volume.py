"""File exports stay on the volume when THERAPY_REQUIRE_DATA_MARKER=1."""

from __future__ import annotations

from pathlib import Path

import pytest

from therapy.memory.__main__ import main as memory_main
from therapy.server.data_marker import MARKER_NAME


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


@pytest.mark.parametrize("name", ["therapy.db", "therapy.db-wal", "therapy.db-shm"])
def test_guarded_export_refuses_database_links(
    required: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], name: str
) -> None:
    outside = tmp_path / name
    (required / name).symlink_to(outside)

    assert memory_main(["export", "--output", str(required / "export.json")]) == 1

    assert not outside.exists()
    assert "outside the data directory" in capsys.readouterr().err


def test_guarded_export_replaces_hard_link_without_changing_target(
    required: Path, tmp_path: Path
) -> None:
    outside = tmp_path / "original"
    outside.write_bytes(b"original")
    output = required / "export.json"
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
