"""Recovery and own-reason regressions from R107, on disposable candidates."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from tests.scripts import apply_mutation as tool
from tests.suites.unit.test_apply_mutation import REPO, copy_target, run


def git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-c", "user.name=TheraPy Tests", "-c", "user.email=tests@example.test", *args], cwd=repo, check=True, capture_output=True)


def snapshot(state: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in state.iterdir() if p.is_file()}


@pytest.mark.parametrize("operation", ["apply", "restore"])
def test_write_fault_never_leaves_mixed_target_bytes(
    tmp_path: Path, operation: str
) -> None:
    mutation = tool.BY_KEY["AC-15-bs1"]
    target, original = copy_target(tmp_path, mutation)
    state = tmp_path / "state"
    if operation == "restore":
        assert run(tmp_path, state, "apply", mutation.key).returncode == 0
    before = target.read_bytes()
    assert mutation.anchor is not None
    limit = original.index(mutation.anchor.encode()) + 100
    script = """
import resource
import signal
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from tests.scripts import apply_mutation as tool
limit = int(sys.argv[2])
signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
def constrain():
    resource.setrlimit(resource.RLIMIT_FSIZE, (limit, limit))
if sys.argv[3] == 'restore':
    constrain()
else:
    write = tool._atomic_write
    def write_then_constrain(path, data):
        write(path, data)
        if path.suffix == '.json':
            constrain()
    tool._atomic_write = write_then_constrain
sys.exit(tool.main(sys.argv[4:]))
"""
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            script,
            str(REPO),
            str(limit),
            operation,
            "--repo",
            str(tmp_path),
            "--state-dir",
            str(state),
            operation,
            mutation.key,
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1, result.stderr
    assert target.read_bytes() == before, "failed source write changed target bytes"
    assert "ERROR:" in result.stderr
    assert "Traceback" not in result.stderr
    assert (state / f"{mutation.key}.orig").read_bytes() == original
    assert run(tmp_path, state, "restore", mutation.key).returncode == 0
    assert target.read_bytes() == original


@pytest.mark.parametrize("restore_args", [("restore", "AC-13"), ("restore", "--any")])
def test_conflicting_edit_is_not_overwritten(
    tmp_path: Path, restore_args: tuple[str, ...]
) -> None:
    mutation = tool.BY_KEY["AC-13"]
    target, _ = copy_target(tmp_path, mutation)
    state = tmp_path / "state"
    assert run(tmp_path, state, "apply", mutation.key).returncode == 0
    edited = target.read_bytes() + b"# owner's local edit\n"
    target.write_bytes(edited)
    before = snapshot(state)
    result = run(tmp_path, state, *restore_args)
    assert result.returncode == 2
    assert target.read_bytes() == edited
    assert snapshot(state) == before


@pytest.mark.parametrize("kind", ["copy", "unstaged", "staged", "staged-only"])
def test_dirty_target_is_refused_before_sidecars(tmp_path: Path, kind: str) -> None:
    mutation = tool.BY_KEY["AC-13"]
    target, original = copy_target(tmp_path, mutation)
    if kind != "copy":
        git(tmp_path, "init", "-q")
        git(tmp_path, "add", mutation.file)
        git(tmp_path, "commit", "-qm", "fixture")
    target.write_bytes(original + b"# dirty before apply\n")
    if kind in ("staged", "staged-only"):
        git(tmp_path, "add", mutation.file)
    if kind == "staged-only":
        target.write_bytes(original)
    before = target.read_bytes()
    state = tmp_path / "state"
    result = run(tmp_path, state, "apply", mutation.key)
    assert result.returncode == 2
    assert target.read_bytes() == before
    assert not state.exists()


@pytest.mark.parametrize(
    "command", [("verify", "AC-13"), ("restore", "AC-13"), ("restore", "--any")]
)
def test_recovery_is_bound_to_the_applied_checkout(
    tmp_path: Path, command: tuple[str, ...]
) -> None:
    mutation = tool.BY_KEY["AC-13"]
    first, second = tmp_path / "first", tmp_path / "second"
    target, _ = copy_target(first, mutation)
    other, original = copy_target(second, mutation)
    state = tmp_path / "state"
    assert run(first, state, "apply", mutation.key).returncode == 0
    applied = target.read_bytes()
    before = snapshot(state)
    result = run(second, state, *command)
    assert result.returncode == 2
    assert target.read_bytes() == applied
    assert other.read_bytes() == original
    assert snapshot(state) == before


@pytest.mark.parametrize("command", ["verify", "restore"])
def test_recovery_refuses_a_redirected_target(tmp_path: Path, command: str) -> None:
    mutation = tool.BY_KEY["AC-13"]
    target, _ = copy_target(tmp_path, mutation)
    state = tmp_path / "state"
    assert run(tmp_path, state, "apply", mutation.key).returncode == 0
    other = tmp_path / "other.py"
    other.write_bytes(target.read_bytes())
    meta_path = state / f"{mutation.key}.json"
    meta = json.loads(meta_path.read_text())
    meta["abs_path"] = str(other)
    meta_path.write_text(json.dumps(meta))
    before = snapshot(state)
    applied = target.read_bytes()
    assert run(tmp_path, state, command, mutation.key).returncode == 2
    assert target.read_bytes() == applied
    assert other.read_bytes() == applied
    assert snapshot(state) == before


def test_active_mutation_cannot_be_bypassed_with_another_state_directory(
    tmp_path: Path,
) -> None:
    first, second = tool.BY_KEY["AC-13"], tool.BY_KEY["AC-15-bs1"]
    target, _ = copy_target(tmp_path, first)
    other, original = copy_target(tmp_path, second)
    state, other_state = tmp_path / "state", tmp_path / "other-state"
    assert run(tmp_path, state, "apply", first.key).returncode == 0
    applied = target.read_bytes()
    assert run(tmp_path, other_state, "apply", second.key).returncode == 2
    assert target.read_bytes() == applied
    assert other.read_bytes() == original
    assert not other_state.exists()


def test_overlapping_applies_have_exactly_one_winner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first, second = tool.BY_KEY["AC-13"], tool.BY_KEY["AC-15-bs1"]
    for mutation in (first, second):
        copy_target(tmp_path, mutation)
    state = tmp_path / "state"
    first_read, release, second_read, second_started = (
        threading.Event() for _ in range(4)
    )
    sidecars: Callable[[Path], list[Path]] = vars(tool)["_sidecars"]

    def paused_read(path: Path) -> list[Path]:
        result = sidecars(path)
        if threading.current_thread().name.startswith("first"):
            first_read.set()
            assert release.wait(5), "first apply was not released"
        else:
            second_read.set()
        return result

    monkeypatch.setattr(tool, "_sidecars", paused_read)

    def apply(key: str) -> int:
        if key == second.key:
            second_started.set()
        return tool.main(
            ["--repo", str(tmp_path), "--state-dir", str(state), "apply", key]
        )

    with (
        ThreadPoolExecutor(1, thread_name_prefix="first") as a,
        ThreadPoolExecutor(1, thread_name_prefix="second") as b,
    ):
        one = a.submit(apply, first.key)
        try:
            assert first_read.wait(5)
            two = b.submit(apply, second.key)
            assert second_started.wait(5)
            if second_read.wait(1):
                assert two.result(timeout=5) in (0, 2)
        finally:
            release.set()
        results = [one.result(timeout=5), two.result(timeout=5)]
    assert sorted(results) == [0, 2], "two simultaneous source mutations were admitted"
    assert len(list(state.glob("*.json"))) == 1


@pytest.mark.parametrize(
    "case",
    [
        "own",
        "adjacent",
        "green",
        "wrong-claim",
        "wrong-node",
        "missing-marker",
        "missing-reply",
    ],
)
def test_ac7_credits_only_its_failed_carrier_claim(tmp_path: Path, case: str) -> None:
    mutation = tool.BY_KEY["AC-7"]
    claim = "client_receives_one_audio_reply_per_close_turn_boundary"
    count = 1 if case == "missing-reply" else 4
    marker: dict[str, object] = {
        "ac": mutation.ac,
        "claim": claim,
        "passed": False,
        "evaluated": True,
        "measured": {
            "boundary_count": 2,
            "assistant_transcript_count": count,
            "assistant_reply_has_audio": [True] * count,
        },
    }
    node = mutation.carrier
    if case == "adjacent":
        marker["claim"] = "close_user_turns_remain_two_stored_visible_messages"
    if case == "green":
        marker["passed"] = True
    if case == "wrong-claim":
        marker["claim"] = "some_other_reply_claim"
    if case == "wrong-node":
        node = "tests/other.py::" + node.split("::")[-1]
    lines = [f"FAILED {node} - AssertionError: {mutation.fragments_all[0]}"]
    if case != "missing-marker":
        lines.append("GATE_ASSERTION " + json.dumps(marker))
    log = tmp_path / "red.log"
    log.write_text("\n".join(lines))
    expected = 0 if case == "own" else 5
    assert (
        run(
            tmp_path, tmp_path / "state", "red-check", mutation.key, str(log)
        ).returncode
        == expected
    )


@pytest.mark.parametrize("kind", ["unstaged", "staged", "staged-only"])
def test_git_executable_mode_edit_is_refused_before_apply(
    tmp_path: Path, kind: str
) -> None:
    mutation = tool.BY_KEY["AC-13"]
    target, original = copy_target(tmp_path, mutation)
    target.chmod(0o644)
    git(tmp_path, "init", "-q")
    git(tmp_path, "add", mutation.file)
    git(tmp_path, "commit", "-qm", "fixture")
    target.chmod(0o755)
    if kind != "unstaged":
        git(tmp_path, "add", mutation.file)
    if kind == "staged-only":
        target.chmod(0o644)
    before_mode = target.stat().st_mode
    state = tmp_path / "state"
    assert run(tmp_path, state, "apply", mutation.key).returncode == 2
    assert target.read_bytes() == original
    assert target.stat().st_mode == before_mode
    assert not state.exists()


@pytest.mark.parametrize("restore_args", [("restore", "AC-13"), ("restore", "--any")])
def test_restore_preserves_mode_only_edits(
    tmp_path: Path, restore_args: tuple[str, ...]
) -> None:
    mutation = tool.BY_KEY["AC-13"]
    target, _ = copy_target(tmp_path, mutation)
    target.chmod(0o644)
    state = tmp_path / "state"
    assert run(tmp_path, state, "apply", mutation.key).returncode == 0
    applied = target.read_bytes()
    target.chmod(0o755)
    before = snapshot(state)
    assert run(tmp_path, state, *restore_args).returncode == 2
    assert target.read_bytes() == applied
    assert target.stat().st_mode & 0o7777 == 0o755
    assert snapshot(state) == before


@pytest.mark.parametrize("edit", ["in-place", "atomic-save", "mode"])
@pytest.mark.parametrize("restore_args", [("restore", "AC-13"), ("restore", "--any")])
def test_save_after_final_comparison_is_recoverable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    edit: str,
    restore_args: tuple[str, ...],
) -> None:
    mutation = tool.BY_KEY["AC-13"]
    target, _ = copy_target(tmp_path, mutation)
    target.chmod(0o644)
    state = tmp_path / "state"
    assert run(tmp_path, state, "apply", mutation.key).returncode == 0
    applied = target.read_bytes()
    edited = applied if edit == "mode" else applied + b"# concurrent editor save\n"
    before = snapshot(state)
    read = Path.read_bytes
    reads = 0
    injected = False

    def read_then_save(path: Path) -> bytes:
        nonlocal reads, injected
        content = read(path)
        if path == target:
            reads += 1
            if reads == 2:
                # Return the old comparison bytes after the editor has saved.
                if edit == "in-place":
                    target.write_bytes(edited)
                elif edit == "atomic-save":
                    saved = tmp_path / "editor-save.py"
                    saved.write_bytes(edited)
                    saved.replace(target)
                else:
                    target.chmod(0o755)
                assert read(target) == edited
                injected = True
        return content

    monkeypatch.setattr(Path, "read_bytes", read_then_save)
    result = tool.main(
        [
            "--repo",
            str(tmp_path),
            "--state-dir",
            str(state),
            *restore_args,
        ]
    )
    assert injected, "save did not reach the final comparison boundary"
    assert result == 2
    assert snapshot(state) == before
    candidates = [target, *(tmp_path / ".e2e-tmp/g14-control").iterdir()]
    assert any(
        p.is_file()
        and read(p) == edited
        and (edit != "mode" or p.stat().st_mode & 0o7777 == 0o755)
        for p in candidates
    ), "the concurrent edit is missing from both the target and recovery files"


def test_a_save_through_an_open_editor_fd_remains_recoverable(tmp_path: Path) -> None:
    mutation = tool.BY_KEY["AC-13"]
    target, original = copy_target(tmp_path, mutation)
    state = tmp_path / "state"
    assert run(tmp_path, state, "apply", mutation.key).returncode == 0
    applied = target.read_bytes()
    with target.open("r+b") as editor:
        identity = target.stat()
        assert run(tmp_path, state, "restore", mutation.key).returncode == 0
        edited = applied + b"# saved through the pre-existing editor descriptor\n"
        editor.seek(0)
        editor.write(edited)
        editor.truncate()
        editor.flush()
        retained = [
            p
            for p in (tmp_path / ".e2e-tmp/g14-control").iterdir()
            if p.is_file()
            and p.stat().st_dev == identity.st_dev
            and p.stat().st_ino == identity.st_ino
        ]
        assert retained, "restore unlinked the inode still held by the editor"
        assert retained[0].read_bytes() == edited
    assert target.read_bytes() == original


@pytest.mark.parametrize(
    ("tracked_mode", "expected"),
    [(0o755, 2), (0o644, 0)],
    ids=["owner-execute-removed-is-dirty", "group-other-execute-is-git-clean"],
)
def test_git_mode_uses_only_the_owner_execute_bit(
    tmp_path: Path,
    tracked_mode: int,
    expected: int,
) -> None:
    mutation = tool.BY_KEY["AC-13"]
    target, original = copy_target(tmp_path, mutation)
    target.chmod(tracked_mode)
    git(tmp_path, "init", "-q")
    git(tmp_path, "add", mutation.file)
    git(tmp_path, "commit", "-qm", "fixture")
    target.chmod(0o655)
    dirty = subprocess.run(
        ["git", "diff", "--quiet", "--", mutation.file],
        cwd=tmp_path,
        check=False,
    )
    assert dirty.returncode == (1 if tracked_mode == 0o755 else 0)
    state = tmp_path / "state"
    applied = run(tmp_path, state, "apply", mutation.key)
    assert applied.returncode == expected, applied.stderr
    assert target.stat().st_mode & 0o7777 == 0o655
    if expected == 2:
        assert target.read_bytes() == original
        assert not state.exists()
    else:
        assert target.read_bytes() != original
        assert run(tmp_path, state, "restore", mutation.key).returncode == 0
        assert target.read_bytes() == original
        assert target.stat().st_mode & 0o7777 == 0o655
