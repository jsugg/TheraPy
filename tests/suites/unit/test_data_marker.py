"""THERAPY_REQUIRE_DATA_MARKER: no start on a data directory without the volume's marker."""

from __future__ import annotations

import asyncio
import logging
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from therapy.observability import capture
from therapy.observability.config import ObservabilityConfig
from therapy.observability.logging import broad_logger
from therapy.server import app as server
from therapy.server.data_marker import (
    MARKER_NAME,
    DataVolumeRefused,
    require_data_marker,
)


class _ReachedCapture(Exception):
    pass


def _enter_lifespan() -> None:
    async def enter() -> None:
        async with server.lifespan(FastAPI()):
            pass

    asyncio.run(enter())


@pytest.fixture
def capture_attempts(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    seen: list[str] = []

    async def reached(_config: ObservabilityConfig, *, build_version: str) -> None:
        seen.append(os.environ["THERAPY_DATA_DIR"])
        raise _ReachedCapture

    monkeypatch.setattr(capture, "start_capture", reached)
    return seen


def test_required_marker_missing_refuses_and_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capture_attempts: list[str]
) -> None:
    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setenv("THERAPY_DATA_DIR", str(data))
    monkeypatch.setenv("THERAPY_REQUIRE_DATA_MARKER", "1")

    with pytest.raises(DataVolumeRefused) as refused:
        _enter_lifespan()

    assert capture_attempts == []
    message = str(refused.value)
    assert MARKER_NAME in message
    assert str(data) in message
    assert "THERAPY_REQUIRE_DATA_MARKER" in message
    assert list(data.iterdir()) == []
    assert [p.name for p in tmp_path.iterdir()] == ["data"]


def test_required_marker_missing_directory_is_not_created(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capture_attempts: list[str]
) -> None:
    data = tmp_path / "absent"
    monkeypatch.setenv("THERAPY_DATA_DIR", str(data))
    monkeypatch.setenv("THERAPY_REQUIRE_DATA_MARKER", "1")

    with pytest.raises(DataVolumeRefused):
        _enter_lifespan()

    assert capture_attempts == []
    assert not data.exists()


def test_required_marker_that_is_a_symlink_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capture_attempts: list[str]
) -> None:
    data = tmp_path / "data"
    data.mkdir()
    (tmp_path / "elsewhere").write_text("")
    (data / MARKER_NAME).symlink_to(tmp_path / "elsewhere")
    monkeypatch.setenv("THERAPY_DATA_DIR", str(data))
    monkeypatch.setenv("THERAPY_REQUIRE_DATA_MARKER", "1")

    with pytest.raises(DataVolumeRefused):
        _enter_lifespan()

    assert capture_attempts == []


@pytest.mark.usefixtures("disk_backed_guard_fixture")
def test_required_marker_present_starts_as_before(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capture_attempts: list[str]
) -> None:
    data = tmp_path / "data"
    data.mkdir()
    (data / MARKER_NAME).write_text("")
    monkeypatch.setenv("THERAPY_DATA_DIR", str(data))
    monkeypatch.setenv("THERAPY_REQUIRE_DATA_MARKER", "1")

    with pytest.raises(_ReachedCapture):
        _enter_lifespan()

    assert capture_attempts == [str(data)]


@pytest.mark.parametrize("setting", [None, "", "0"], ids=["unset", "empty", "zero"])
def test_marker_not_required_starts_as_before_without_it(
    setting: str | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capture_attempts: list[str],
) -> None:
    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setenv("THERAPY_DATA_DIR", str(data))
    if setting is None:
        monkeypatch.delenv("THERAPY_REQUIRE_DATA_MARKER", raising=False)
    else:
        monkeypatch.setenv("THERAPY_REQUIRE_DATA_MARKER", setting)

    with pytest.raises(_ReachedCapture):
        _enter_lifespan()

    assert capture_attempts == [str(data)]
    # Startup still takes its data-directory lock; the guard adds nothing.
    assert [path.name for path in data.iterdir()] == ["voice-workers.json.lock"]


def test_an_unrecognised_setting_refuses_rather_than_guessing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capture_attempts: list[str]
) -> None:
    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setenv("THERAPY_DATA_DIR", str(data))
    monkeypatch.setenv("THERAPY_REQUIRE_DATA_MARKER", "yes please")

    with pytest.raises(DataVolumeRefused, match="THERAPY_REQUIRE_DATA_MARKER"):
        _enter_lifespan()

    assert capture_attempts == []
    assert list(data.iterdir()) == []


@pytest.mark.skipif(sys.platform != "linux", reason="Linux tmpfs")
def test_marker_on_tmpfs_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    if not Path("/dev/shm").is_dir():
        pytest.skip("no /dev/shm tmpfs")
    monkeypatch.setenv("THERAPY_REQUIRE_DATA_MARKER", "1")
    with TemporaryDirectory(dir="/dev/shm") as directory:
        data = Path(directory)
        (data / MARKER_NAME).touch(mode=0)
        with pytest.raises(DataVolumeRefused, match="tmpfs"):
            require_data_marker(data)


@pytest.mark.parametrize("name", ["journal.sqlite3", "journal.sqlite3-wal"])
@pytest.mark.usefixtures("disk_backed_guard_fixture")
def test_startup_refuses_outside_journal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    data = tmp_path / "data"
    data.mkdir()
    (data / MARKER_NAME).touch()
    outside = tmp_path / name
    journal = outside if name == "journal.sqlite3" else data / "journal.sqlite3"
    if journal != outside:
        (data / name).symlink_to(outside)
    monkeypatch.setenv("THERAPY_DATA_DIR", str(data))
    monkeypatch.setenv("THERAPY_REQUIRE_DATA_MARKER", "1")
    monkeypatch.setenv("THERAPY_INTERACTION_JOURNAL", str(journal))

    with pytest.raises(DataVolumeRefused, match="outside the data directory"):
        _enter_lifespan()

    assert not outside.exists()
    assert not (data / "therapy-v2.db").exists()


@pytest.mark.usefixtures("disk_backed_guard_fixture")
def test_marker_diagnostics_distinguish_upgrade_from_access_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("THERAPY_REQUIRE_DATA_MARKER", "1")
    marker = tmp_path / MARKER_NAME
    with pytest.raises(DataVolumeRefused, match=r"marker.*missing") as missing:
        require_data_marker(tmp_path)
    assert str(marker) in str(missing.value)
    marker.touch()
    require_data_marker(tmp_path)
    lstat = Path.lstat

    def inaccessible(path: Path) -> os.stat_result:
        if path == marker:
            raise PermissionError(13, "Permission denied", str(path))
        return lstat(path)

    monkeypatch.setattr(Path, "lstat", inaccessible)
    with pytest.raises(DataVolumeRefused, match=r"(?i)permission denied") as denied:
        require_data_marker(tmp_path)
    assert str(marker) in str(denied.value)
    assert "missing" not in str(denied.value)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux backing device report")
@pytest.mark.usefixtures("disk_backed_guard_fixture")
def test_guarded_startup_creates_database_and_journal_on_volume(
    data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    request: pytest.FixtureRequest,
) -> None:
    (data_dir / MARKER_NAME).touch()
    monkeypatch.setenv("THERAPY_REQUIRE_DATA_MARKER", "1")
    monkeypatch.setenv("THERAPY_INTERACTION_JOURNAL", str(data_dir / "capture.sqlite3"))
    logger = broad_logger()
    monkeypatch.setattr(logger, "propagate", True)
    with caplog.at_level(logging.INFO, logger=logger.name):
        assert isinstance(request.getfixturevalue("client"), TestClient)

    assert (data_dir / "therapy-v2.db").is_file()
    assert (data_dir / "capture.sqlite3").is_file()
    assert any(
        record.message == "storage.data_volume_dm_crypt"
        and getattr(record, "outcome", None) in {"yes", "no", "partial", "unavailable"}
        for record in caplog.records
    )


def test_dm_crypt_reports_partition_and_mixed_backing_devices(tmp_path: Path) -> None:
    from therapy.server.data_marker import (
        _dm_crypt,  # pyright: ignore[reportPrivateUsage]
    )

    disk = tmp_path / "disk"
    partition = disk / "partition1"
    partition.mkdir(parents=True)
    (partition / "partition").touch()
    crypt = tmp_path / "crypt"
    (crypt / "dm").mkdir(parents=True)
    (crypt / "dm" / "uuid").write_text("CRYPT-LUKS2-fixture")
    stack = tmp_path / "stack"
    slaves = stack / "slaves"
    slaves.mkdir(parents=True)
    (slaves / "crypt").symlink_to(crypt, target_is_directory=True)

    assert _dm_crypt(partition, set()) == "no"
    assert _dm_crypt(stack, set()) == "yes"
    (slaves / "plain").symlink_to(partition, target_is_directory=True)
    assert _dm_crypt(stack, set()) == "partial"
    assert _dm_crypt(tmp_path / "absent", set()) == "unavailable"


@pytest.mark.skipif(sys.platform != "linux", reason="Linux backing device report")
@pytest.mark.usefixtures("disk_backed_guard_fixture")
def test_dm_crypt_probe_failure_logs_at_warning_and_allows_startup(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture, request: pytest.FixtureRequest,
) -> None:
    from therapy.server import data_marker

    def broken_probe(_device: Path, _visited: set[Path]) -> str:
        raise ValueError("synthetic sysfs failure")

    monkeypatch.setattr(data_marker, "_dm_crypt", broken_probe)
    monkeypatch.setenv("THERAPY_REQUIRE_DATA_MARKER", "1")
    (data_dir / MARKER_NAME).touch()
    logger = broad_logger()
    monkeypatch.setattr(logger, "propagate", True)
    with caplog.at_level(logging.WARNING, logger=logger.name):
        assert isinstance(request.getfixturevalue("client"), TestClient)

    assert (data_dir / "therapy-v2.db").is_file()
    assert any(
        record.message == "storage.data_volume_dm_crypt"
        and record.levelno == logging.WARNING
        and getattr(record, "outcome", None) == "unavailable"
        for record in caplog.records
    )


@pytest.mark.parametrize("target", ["INTEGRITY", "VERITY"])
def test_dm_crypt_does_not_count_non_encrypting_targets(tmp_path: Path, target: str) -> None:
    from therapy.server.data_marker import (
        _dm_crypt,  # pyright: ignore[reportPrivateUsage]
    )

    disk = tmp_path / "disk"
    disk.mkdir()
    mapped = tmp_path / "mapped"
    (mapped / "dm").mkdir(parents=True)
    (mapped / "dm" / "uuid").write_text(f"CRYPT-{target}-fixture")
    (mapped / "slaves").mkdir()
    (mapped / "slaves" / "disk").symlink_to(disk, target_is_directory=True)

    assert _dm_crypt(mapped, set()) == "no"
