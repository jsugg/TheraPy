"""THERAPY_REQUIRE_DATA_MARKER: no start on a data directory without the volume's marker."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

import pytest
from fastapi import FastAPI

from therapy.observability import capture
from therapy.observability.config import ObservabilityConfig
from therapy.server import app as server
from therapy.server.data_marker import MARKER_NAME, DataVolumeRefused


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
    assert list(data.iterdir()) == []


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
