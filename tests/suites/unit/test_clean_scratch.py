from __future__ import annotations

import fcntl
import os
import time
from pathlib import Path

import pytest

from tests.scripts import prune_e2e_evidence as prune


def _lock_directory(path: Path) -> int:
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return descriptor


def test_clean_scratch_target_uses_the_safe_evidence_pruner() -> None:
    makefile = Path("Makefile").read_text(encoding="utf-8")

    assert "clean-scratch:" in makefile
    assert "tests/scripts/prune_e2e_evidence.py --apply" in makefile


def test_safe_pruner_always_keeps_lane_counts(tmp_path: Path) -> None:
    scratch = tmp_path / ".e2e-tmp"
    citations = tmp_path / ".local" / "voice-messaging"
    scratch.mkdir()
    citations.mkdir(parents=True)
    durable = scratch / "lane-counts"
    durable.mkdir()
    (durable / "manifest.json").write_text("{}", encoding="utf-8")
    old = time.time() - 30 * 86_400
    os.utime(durable, (old, old))
    (scratch / "stale-run").mkdir()
    (scratch / "stale-run" / "run.log").write_text("old", encoding="utf-8")
    os.utime(scratch / "stale-run" / "run.log", (old, old))
    os.utime(scratch / "stale-run", (old, old))

    result = prune.plan(scratch, citations, days=7, now=time.time())

    assert all(entry.name != "lane-counts" for entry in result.reclaimable)
    assert [entry.name for entry in result.reclaimable] == ["stale-run"]


def test_pruner_refuses_a_symlinked_scratch_root(tmp_path: Path) -> None:
    external = tmp_path / "external"
    external.mkdir()
    sentinel = external / "keep.txt"
    sentinel.write_text("keep", encoding="utf-8")
    root = tmp_path / ".e2e-tmp"
    root.symlink_to(external, target_is_directory=True)
    citations = tmp_path / ".local" / "voice-messaging"
    citations.mkdir(parents=True)

    with pytest.raises(NotADirectoryError):
        prune.plan(root, citations, days=0)

    assert sentinel.read_text(encoding="utf-8") == "keep"


def test_delete_refuses_a_root_replaced_with_an_external_symlink(
    tmp_path: Path,
) -> None:
    scratch = tmp_path / ".e2e-tmp"
    citations = tmp_path / ".local" / "voice-messaging"
    run = scratch / "stale-run"
    run.mkdir(parents=True)
    citations.mkdir(parents=True)
    old = time.time() - 30 * 86_400
    evidence = run / "run.log"
    evidence.write_text("old", encoding="utf-8")
    os.utime(evidence, (old, old))
    os.utime(run, (old, old))
    plan = prune.plan(scratch, citations, days=7)
    external = tmp_path / "external"
    external_run = external / "stale-run"
    external_run.mkdir(parents=True)
    sentinel = external_run / "keep.txt"
    sentinel.write_text("keep", encoding="utf-8")
    os.utime(sentinel, (old, old))
    os.utime(external_run, (old, old))
    original = tmp_path / "original-scratch"
    scratch.rename(original)
    scratch.symlink_to(external, target_is_directory=True)

    deletion = prune.delete(plan)

    assert not deletion.deleted
    assert sentinel.read_text(encoding="utf-8") == "keep"
    assert (original / "stale-run" / "run.log").is_file()


def test_pruner_does_not_plan_a_directory_with_a_held_lock(
    tmp_path: Path,
) -> None:
    scratch = tmp_path / ".e2e-tmp"
    citations = tmp_path / ".local" / "voice-messaging"
    run = scratch / "active-run"
    lock_path = run / "run.lock"
    run.mkdir(parents=True)
    citations.mkdir(parents=True)
    lock_path.write_text("", encoding="utf-8")
    old = time.time() - 30 * 86_400
    os.utime(lock_path, (old, old))
    os.utime(run, (old, old))

    with lock_path.open("r+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = prune.plan(scratch, citations, days=7)

    assert "active-run" not in {entry.name for entry in result.reclaimable}


def test_pruner_does_not_plan_a_directory_with_a_held_directory_lock(
    tmp_path: Path,
) -> None:
    scratch = tmp_path / ".e2e-tmp"
    citations = tmp_path / ".local" / "voice-messaging"
    run = scratch / "active-run"
    run.mkdir(parents=True)
    citations.mkdir(parents=True)
    evidence = run / "run.log"
    evidence.write_text("old", encoding="utf-8")
    old = time.time() - 30 * 86_400
    os.utime(evidence, (old, old))
    os.utime(run, (old, old))
    descriptor = _lock_directory(run)
    try:
        result = prune.plan(scratch, citations, days=7)
    finally:
        os.close(descriptor)

    assert "active-run" not in {entry.name for entry in result.reclaimable}


def test_delete_rechecks_and_holds_a_run_lock_until_removal(
    tmp_path: Path,
) -> None:
    scratch = tmp_path / ".e2e-tmp"
    citations = tmp_path / ".local" / "voice-messaging"
    run = scratch / "active-run"
    scratch.mkdir()
    citations.mkdir(parents=True)
    run.mkdir()
    evidence = run / "run.log"
    evidence.write_text("old", encoding="utf-8")
    old = time.time() - 30 * 86_400
    os.utime(evidence, (old, old))
    os.utime(run, (old, old))
    plan = prune.plan(scratch, citations, days=7)
    lock_path = run / "run.lock"
    lock_path.write_text("", encoding="utf-8")
    os.utime(lock_path, (old, old))
    os.utime(run, (old, old))

    with lock_path.open("r+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        deletion = prune.delete(plan)

    assert not deletion.deleted
    assert evidence.is_file()


def test_delete_rechecks_a_held_directory_lock_before_removal(
    tmp_path: Path,
) -> None:
    scratch = tmp_path / ".e2e-tmp"
    citations = tmp_path / ".local" / "voice-messaging"
    run = scratch / "active-run"
    scratch.mkdir()
    citations.mkdir(parents=True)
    run.mkdir()
    evidence = run / "run.log"
    evidence.write_text("old", encoding="utf-8")
    old = time.time() - 30 * 86_400
    os.utime(evidence, (old, old))
    os.utime(run, (old, old))
    plan = prune.plan(scratch, citations, days=7)
    descriptor = _lock_directory(run)
    try:
        deletion = prune.delete(plan)
    finally:
        os.close(descriptor)

    assert not deletion.deleted
    assert evidence.is_file()


def test_latest_pointer_survives_two_cleanup_passes(tmp_path: Path) -> None:
    scratch = tmp_path / ".e2e-tmp"
    citations = tmp_path / ".local" / "voice-messaging"
    scratch.mkdir()
    citations.mkdir(parents=True)
    pointer = scratch / "repeat-latest"
    run = scratch / "repeat-20261020"
    run.mkdir()
    (run / "run.log").write_text("evidence", encoding="utf-8")
    pointer.write_text("repeat-20261020\n", encoding="utf-8")
    old = time.time() - 30 * 86_400
    for path in (run / "run.log", run, pointer):
        os.utime(path, (old, old))

    first = prune.delete(prune.plan(scratch, citations, days=7))
    second = prune.plan(scratch, citations, days=7)

    assert all(entry.name != "repeat-latest" for entry in first.deleted)
    assert pointer.is_file()
    assert all(entry.name != "repeat-20261020" for entry in second.reclaimable)
