"""Shutting the inference service down removes its socket and nothing else."""

from __future__ import annotations

import shutil
import tempfile
from collections.abc import Iterator
from pathlib import Path

import pytest

from therapy.inference import supervisor


@pytest.fixture
def short_dir() -> Iterator[Path]:
    """A directory short enough that the socket sits directly in the data dir."""
    path = Path(tempfile.mkdtemp(dir="/tmp"))
    yield path
    shutil.rmtree(path, ignore_errors=True)


def test_a_data_directory_reached_through_a_link_survives_shutdown(
    short_dir: Path,
) -> None:
    real = short_dir / "real-data"
    real.mkdir()
    linked = short_dir / "data"
    linked.symlink_to(real, target_is_directory=True)
    socket_path = supervisor.socket_path_for(linked)
    assert socket_path.parent == linked, "the short path must not go through an alias"
    socket_path.touch()

    supervisor.remove_socket(socket_path)

    assert not socket_path.exists()
    assert linked.is_symlink(), "shutdown deleted the link to the data directory"


def test_the_short_alias_made_for_a_long_data_path_is_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(supervisor.tempfile, "gettempdir", lambda: str(tmp_path))
    data_dir = tmp_path / ("d" * 120)
    socket_path = supervisor.socket_path_for(data_dir)
    socket_path.touch()
    alias = socket_path.parent
    assert alias.is_symlink()

    supervisor.remove_socket(socket_path)

    assert not alias.is_symlink()
    assert not alias.exists()
    assert data_dir.is_dir()
