"""Fail before a stalled profiler fills the shared telemetry volume."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from scripts.observability import pyroscope_guard


def _file(root: Path, name: str, stamp: float) -> Path:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"profiles")
    os.utime(path, (stamp, stamp))
    return path


def test_size_budget_counts_the_dlq_too(tmp_path: Path) -> None:
    _file(tmp_path, "dlq/data", 99)
    assert "size" in " ".join(pyroscope_guard.check(tmp_path, max_bytes=8, now=100))


def test_old_uncompacted_segments_fail_even_when_ready(tmp_path: Path) -> None:
    _file(tmp_path, "shared/segments/one/data", 1)
    assert "compaction" in " ".join(pyroscope_guard.check(tmp_path, now=7201))


def test_active_ingestion_with_stale_blocks_fails(tmp_path: Path) -> None:
    _file(tmp_path, "shared/blocks/one/data", 0)
    _file(tmp_path, "shared/segments/two/data", 1)
    assert "compaction" in " ".join(pyroscope_guard.check(tmp_path, now=7201))


def test_idle_blocks_and_fresh_segments_are_healthy(tmp_path: Path) -> None:
    _file(tmp_path, "shared/blocks/one/data", 1)
    assert pyroscope_guard.check(tmp_path, now=7201) == []
    _file(tmp_path, "shared/segments/two/data", 7200)
    _file(tmp_path, "shared/blocks/three/data", 7200)
    assert pyroscope_guard.check(tmp_path, now=7201) == []


def test_missing_volume_is_not_healthy(tmp_path: Path) -> None:
    assert pyroscope_guard.check(tmp_path / "missing", now=100)


def test_pinned_v2_retention_is_configured() -> None:
    import yaml

    compose = yaml.safe_load(Path("compose.yaml").read_text())
    assert (
        compose["services"]["lgtm"]["environment"]["PYROSCOPE_EXTRA_ARGS"]
        == "-retention-period=168h"
    )


def test_command_returns_a_failure_for_a_missing_volume(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import sys

    monkeypatch.setattr(sys, "argv", ["pyroscope_guard", str(tmp_path / "missing")])
    assert pyroscope_guard.main() == 1
    assert "missing" in capsys.readouterr().out


def test_size_budget_includes_directory_allocation(tmp_path: Path) -> None:
    assert "size" in " ".join(pyroscope_guard.check(tmp_path, max_bytes=1, now=100))


def test_ingestion_resuming_after_an_idle_day_has_no_backlog(tmp_path: Path) -> None:
    _file(tmp_path, "shared/blocks/one/data", 1)
    _file(tmp_path, "shared/segments/two/data", 86401)
    assert pyroscope_guard.check(tmp_path, now=86401) == []


@pytest.mark.parametrize("age", [7199, 7200])
def test_compaction_ages_only_segments_ahead_of_the_latest_block(
    tmp_path: Path, age: int
) -> None:
    _file(tmp_path, "shared/segments/already-compacted/data", 1)
    _file(tmp_path, "shared/blocks/one/data", 2)
    _file(tmp_path, "shared/segments/backlog/data", 3)
    failures = pyroscope_guard.check(tmp_path, now=3 + age)
    assert bool(failures) is (age == 7200)


def test_sparse_logical_size_does_not_consume_the_disk_budget(tmp_path: Path) -> None:
    with (tmp_path / "sparse").open("wb") as stream:
        stream.truncate(4 * 1024**3)
    assert pyroscope_guard.check(tmp_path, now=100) == []


@pytest.mark.parametrize("headroom", [0, 1])
def test_allocated_disk_budget_is_inclusive(tmp_path: Path, headroom: int) -> None:
    path = _file(tmp_path, "profiles", 1)
    allocated = (tmp_path.stat().st_blocks + path.stat().st_blocks) * 512
    failures = pyroscope_guard.check(tmp_path, max_bytes=allocated + headroom, now=100)
    assert bool(failures) is (headroom == 0)


def test_denied_subtree_cannot_report_a_healthy_volume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from collections.abc import Callable, Iterator

    def denied(
        _root: Path, *, onerror: Callable[[OSError], None]
    ) -> Iterator[tuple[str, list[str], list[str]]]:
        onerror(PermissionError("denied subtree"))
        return iter(())

    monkeypatch.setattr(pyroscope_guard.os, "walk", denied)
    assert "cannot inspect" in " ".join(pyroscope_guard.check(tmp_path, now=100))
