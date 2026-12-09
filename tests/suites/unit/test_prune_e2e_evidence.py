"""Old, uncited e2e evidence is listed for deletion, and nothing else ever is."""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

from tests.scripts import prune_e2e_evidence as prune

_DAY = 86_400.0


def _backdate(path: Path, days: float, now: float) -> None:
    """Set `path` and everything under it to `days` old, deepest first."""
    stamp = now - days * _DAY
    if path.is_dir() and not path.is_symlink():
        for directory, dirnames, filenames in os.walk(path, topdown=False):
            for name in (*filenames, *dirnames):
                os.utime(Path(directory, name), (stamp, stamp), follow_symlinks=False)
    os.utime(path, (stamp, stamp), follow_symlinks=False)


def _evidence(tmp_path: Path, now: float) -> tuple[Path, Path]:
    """A scratch tree holding one of each kind of entry, and its citation corpus."""
    e2e = tmp_path / ".e2e-tmp"
    citations = tmp_path / "voice-messaging"
    (citations / "deep").mkdir(parents=True)
    (citations / "notes.md").write_text(
        "server log: `.e2e-tmp/real-voice-cited/server.log:12`\n", encoding="utf-8"
    )
    (citations / "deep" / "nested.md").write_text(
        "pcap loose-cited-deep.txt", encoding="utf-8"
    )
    (citations / "real-voice-old.txt").write_text(
        "a non-markdown note cites nothing", encoding="utf-8"
    )
    for name in (
        "real-voice-old",
        "real-voice-cited",
        "real-voice-linked",
        "repeat-20261020",
        "half-old",
        "young",
        "loaded-arm",
    ):
        (e2e / name).mkdir(parents=True)
        (e2e / name / "server.log").write_text(f"{name}\n" * 100, encoding="utf-8")
    (e2e / "repeat-20261020" / "run-1-server").symlink_to(e2e / "real-voice-linked")
    (e2e / "loose-old.log").write_text("x" * 5000, encoding="utf-8")
    (e2e / "loose-cited-deep.txt").write_text("y", encoding="utf-8")
    (e2e / "repeat-latest").write_text(".e2e-tmp/repeat-20261020\n", encoding="utf-8")
    for name in (
        "real-voice-old",
        "real-voice-cited",
        "real-voice-linked",
        "repeat-20261020",
        "half-old",
        "loaded-arm",
        "loose-old.log",
        "loose-cited-deep.txt",
    ):
        _backdate(e2e / name, 10, now)
    # Old as a directory, but something inside it changed yesterday.
    (e2e / "half-old" / "late.log").write_text("late", encoding="utf-8")
    _backdate(e2e / "half-old" / "late.log", 1, now)
    os.utime(e2e / "half-old", (now - 10 * _DAY, now - 10 * _DAY))
    _backdate(e2e / "young", 1, now)
    _backdate(e2e / "repeat-latest", 1, now)
    return e2e, citations


def test_only_old_uncited_unpointed_evidence_is_reclaimable(tmp_path: Path) -> None:
    """RED at HEAD: no retention existed, so `.e2e-tmp` grew until the disk filled.

    Mutation: drop the `*-latest` exclusion -> the pointed-to run and the server
    it links become reclaimable -> RED.
    """
    now = time.time()
    e2e, citations = _evidence(tmp_path, now)

    plan = prune.plan(e2e, citations, days=7, now=now)

    assert sorted(entry.name for entry in plan.reclaimable) == [
        "loose-old.log",
        "real-voice-old",
    ]
    assert plan.total_bytes == sum(entry.size_bytes for entry in plan.reclaimable)
    assert plan.total_bytes > 0
    assert (
        sorted(
            entry.name
            for entry in prune.plan(e2e, citations, days=30, now=now).reclaimable
        )
        == []
    )


def test_the_default_run_deletes_nothing_and_says_what_it_would(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    e2e, citations = _evidence(tmp_path, time.time())
    before = sorted(path.name for path in e2e.iterdir())
    monkeypatch.setattr(prune, "E2E_TMP", e2e)
    monkeypatch.setattr(prune, "CITATION_DIR", citations)

    assert prune.main([]) == 0

    assert sorted(path.name for path in e2e.iterdir()) == before
    output = capsys.readouterr().out
    assert "would delete" in output
    assert "real-voice-old/" in output
    assert "loose-old.log" in output
    assert "real-voice-cited" not in output
    assert "DRY RUN: 2 entries" in output


def test_apply_deletes_exactly_the_reclaimable_entries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    e2e, citations = _evidence(tmp_path, time.time())
    monkeypatch.setattr(prune, "E2E_TMP", e2e)
    monkeypatch.setattr(prune, "CITATION_DIR", citations)

    assert prune.main(["--apply"]) == 0

    assert sorted(path.name for path in e2e.iterdir()) == [
        "half-old",
        "loaded-arm",
        "loose-cited-deep.txt",
        "real-voice-cited",
        "real-voice-linked",
        "repeat-20261020",
        "repeat-latest",
        "young",
    ]
    assert (e2e / "repeat-20261020" / "run-1-server" / "server.log").is_file()


def test_without_its_citation_corpus_nothing_is_reclaimable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails closed: an unreadable corpus would make every old entry look uncited."""
    e2e, _ = _evidence(tmp_path, time.time())
    before = sorted(path.name for path in e2e.iterdir())
    monkeypatch.setattr(prune, "E2E_TMP", e2e)
    monkeypatch.setattr(prune, "CITATION_DIR", tmp_path / "missing")

    assert prune.main(["--apply"]) == 2

    assert sorted(path.name for path in e2e.iterdir()) == before
    assert "citation corpus" in capsys.readouterr().err
