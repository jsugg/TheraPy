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
