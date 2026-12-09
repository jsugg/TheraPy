"""The e2e harness reads what the container's root wrote, on a host that may not.

On native Docker the bind-mounted scratch root keeps container ownership, so a
0600 file an isolated server wrote is closed to the host user. The stand-in for
that file is a path whose `open` raises the same `PermissionError`, whoever
runs the test.
"""

from __future__ import annotations

import errno
import json
import sqlite3
import subprocess
import sys
import time
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest

from tests.utils import container_files, isolated_server

_Exec = Callable[..., subprocess.CompletedProcess[bytes]]


def _close_to_the_host(monkeypatch: pytest.MonkeyPatch, closed: Path) -> None:
    """Make `closed` open as a root-owned 0600 file does for another user."""
    host_open: Callable[..., Any] = Path.open

    def open_(path: Path, *args: Any, **kwargs: Any) -> Any:
        if path == closed:
            raise PermissionError(errno.EACCES, "Permission denied", str(path))
        return host_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", open_)


def _container(
    monkeypatch: pytest.MonkeyPatch, scratch: Path, answer: _Exec
) -> list[tuple[str, ...]]:
    """Stand in for `docker compose exec`, with `scratch` as the shared root."""
    asked: list[tuple[str, ...]] = []

    def exec_(*command: str, stdin: bytes = b"") -> subprocess.CompletedProcess[bytes]:
        asked.append((*command, stdin.decode()) if stdin else command)
        return answer(*command)

    monkeypatch.setattr(container_files, "SCRATCH_ROOT", scratch)
    monkeypatch.setattr(container_files, "_exec", exec_)
    return asked


def _refuse(*command: str) -> subprocess.CompletedProcess[bytes]:
    raise AssertionError(f"the container was asked: {command}")


def _answering(status: int, stdout: bytes = b"", stderr: bytes = b"") -> _Exec:
    def answer(*command: str) -> subprocess.CompletedProcess[bytes]:
        return subprocess.CompletedProcess(command, status, stdout, stderr)

    return answer


def test_what_the_host_may_open_is_read_without_the_container(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """OrbStack's case: the host owns everything, so the lane runs as it did."""
    _container(monkeypatch, tmp_path, _refuse)
    record = tmp_path / "real-voice-abc" / "voice-workers.json"
    record.parent.mkdir()
    record.write_bytes(b"0123456789")

    assert container_files.read_bytes(record, 4) == b"0123"
    assert container_files.read_bytes(record) == b"0123456789"
    assert container_files.adopt(record.parent) is False


def test_a_file_closed_to_the_host_is_read_in_the_container(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    record = tmp_path / "real-voice-abc" / "voice-workers.json"
    _close_to_the_host(monkeypatch, record)
    asked = _container(monkeypatch, tmp_path, _answering(0, b"0123"))

    assert container_files.read_bytes(record, 4) == b"0123"
    ((*_, path, limit),) = asked
    assert (path, limit) == ("/e2e-tmp/real-voice-abc/voice-workers.json", "4")


def test_a_closed_file_the_container_does_not_have_is_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    record = tmp_path / "real-voice-abc" / "voice-workers.json"
    _close_to_the_host(monkeypatch, record)
    _container(monkeypatch, tmp_path, _answering(44))

    with pytest.raises(FileNotFoundError):
        container_files.read_bytes(record)


def test_a_closed_file_the_container_cannot_read_stays_a_permission_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    record = tmp_path / "real-voice-abc" / "voice-workers.json"
    _close_to_the_host(monkeypatch, record)
    _container(monkeypatch, tmp_path, _answering(1, stderr=b"service not running"))

    with pytest.raises(PermissionError, match="service not running"):
        container_files.read_bytes(record)


def test_a_file_closed_to_the_host_is_rewritten_in_place_in_the_container(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A root-owned 0644 store: the host may read it and may not write it."""
    store = tmp_path / "journey-abc" / "therapy-v2.db"
    store.parent.mkdir()
    store.write_bytes(b"a database")

    def write_bytes(path: Path, data: bytes) -> int:
        raise PermissionError(errno.EACCES, "Permission denied", str(path))

    monkeypatch.setattr(Path, "write_bytes", write_bytes)
    asked = _container(monkeypatch, tmp_path, _answering(0))

    container_files.write_bytes(store, b"not one")

    ((*_, path, sent),) = asked
    assert (path, sent) == ("/e2e-tmp/journey-abc/therapy-v2.db", "not one")


def _journal(path: Path) -> None:
    path.parent.mkdir()
    with closing(sqlite3.connect(path)) as store, store:
        store.execute("create table interactions (request text)")
        store.execute("insert into interactions values ('hola'), (null)")


def test_a_store_the_host_may_open_is_queried_without_the_container(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    journal = tmp_path / "real-voice-abc" / "interaction-journal.sqlite3"
    _journal(journal)
    _container(monkeypatch, tmp_path, _refuse)

    rows = container_files.sqlite_rows(journal, "select request from interactions")

    assert rows == [("hola",), (None,)]


def test_a_store_closed_to_the_host_is_queried_in_the_container(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    journal = tmp_path / "real-voice-abc" / "interaction-journal.sqlite3"
    _journal(journal)

    def closed(path: Path, mode: int) -> bool:
        return False

    monkeypatch.setattr(container_files.os, "access", closed)
    asked = _container(monkeypatch, tmp_path, _answering(0, b'[["hola"], [null]]'))

    rows = container_files.sqlite_rows(journal, "select request from interactions")

    assert rows == [("hola",), (None,)]
    ((*_, path, query),) = asked
    assert (path, query) == (
        "/e2e-tmp/real-voice-abc/interaction-journal.sqlite3",
        "select request from interactions",
    )


def test_a_followed_file_arrives_once_per_content_and_closing_ends_the_follower(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The follower's own script, run here as the container runs it.

    Window: 5 s a wait. Mutation: a follower that ignores its stdin -> RED,
    `close` kills it after its 30 s and `ended` was never its own doing.
    """
    relay = tmp_path / "guest-stall-evidence.json"

    def follow(path: Path, pause_s: float, beat_s: float) -> list[str]:
        script = container_files._FOLLOW  # pyright: ignore[reportPrivateUsage]
        return [
            sys.executable,
            "-I",
            "-c",
            script,
            str(path),
            str(pause_s),
            "30",
            str(beat_s),
        ]

    def arrive(follower: container_files.Follower) -> list[bytes]:
        first = follower.wait_for_arrival(5.0)
        assert first is not None, "nothing arrived"
        contents = [first, *follower.arrived()]
        return [content for _, content in contents]

    monkeypatch.setattr(container_files, "_follow_command", follow)
    follower = container_files.Follower(relay, 0.01, 0.05)
    try:
        relay.write_bytes(b"one")
        assert arrive(follower) == [b"one"]
        relay.write_bytes(b"two")
        assert arrive(follower) == [b"two"]
        assert not follower.ended
        said = len(follower.heard)
        deadline = time.monotonic() + 5.0
        assert follower.wait_for_heard(said + 3, max(0.0, deadline - time.monotonic())), (
            "a follower with nothing new said nothing"
        )
        assert follower.arrived() == []
        relay.chmod(0o000)
        assert follower.wait_for_errors(max(0.0, deadline - time.monotonic())), (
            "an unreadable file was not reported"
        )
    finally:
        relay.chmod(0o600)
        closing_at = time.monotonic()
        follower.close()

    assert time.monotonic() - closing_at < 5.0
    assert [name for _, name in follower.errors] == ["PermissionError"]
    assert (follower.ended, follower.lost) == (True, False)


def test_a_dir_another_user_owns_is_handed_over_by_owner_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`chown` and nothing else: the server's 0600 and 0700 stay as it set them."""
    data_dir = tmp_path / "real-voice-abc"
    (data_dir / "keys").mkdir(parents=True)
    asked = _container(monkeypatch, tmp_path, _answering(0))
    monkeypatch.setattr(container_files, "_host_owner", lambda: (4242, 4243))

    assert container_files.adopt(data_dir) is True
    assert asked == [("chown", "-R", "-h", "4242:4243", "/e2e-tmp/real-voice-abc")]


def test_a_worker_record_closed_to_the_host_is_still_observed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RED at 7c2aadf: `PermissionError` from `observe_spawns`, in every warm fixture.

    One call is the window. Mutation: open the record on the host only -> RED,
    the same `PermissionError`.
    """
    record = tmp_path / "exact-audio-abc" / "voice-workers.json"
    payload = json.dumps(
        {"boot_id": "boot-1", "workers": [{"index": 1, "pid": 4242, "starttime": 7}]}
    ).encode()
    _close_to_the_host(monkeypatch, record)
    _container(monkeypatch, tmp_path, _answering(0, payload))
    settings = isolated_server._WarmSettings(1.0, 1.0, 1.0, 1)  # pyright: ignore[reportPrivateUsage]
    slots = isolated_server._WorkerStarts(record, settings, boot_id="boot-1")  # pyright: ignore[reportPrivateUsage]

    slots.observe_spawns(100.0)

    assert {
        slot: (start.pid, start.starttime) for slot, start in slots.started.items()
    } == {1: (4242, 7)}


def _docker(
    monkeypatch: pytest.MonkeyPatch, scratch: Path, *, mounted: Path
) -> list[list[str]]:
    """Stand in for the docker CLI; `/e2e-tmp` in the container is `mounted`."""
    ran: list[list[str]] = []

    def run(argv: list[str], **_: object) -> subprocess.CompletedProcess[bytes]:
        ran.append(argv[5:])
        if argv[5] == "cat":
            seen = mounted / Path(argv[6]).relative_to("/e2e-tmp")
            if not seen.exists():
                return subprocess.CompletedProcess(argv, 1, b"", b"No such file")
            return subprocess.CompletedProcess(argv, 0, seen.read_bytes(), b"")
        return subprocess.CompletedProcess(argv, 0, b"0123", b"")

    monkeypatch.setattr(container_files, "SCRATCH_ROOT", scratch)
    monkeypatch.setattr(container_files, "_scratch_is_shared", False)
    monkeypatch.setattr(container_files.subprocess, "run", run)
    return ran


def test_a_container_that_mounts_another_checkouts_scratch_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With a shared compose project name the container found is another checkout's.

    Mutation: do not compare what the container read back -> RED, the read is answered.
    """
    scratch, other = tmp_path / "mine", tmp_path / "another-checkout"
    other.mkdir()
    record = scratch / "real-voice-abc" / "voice-workers.json"
    _close_to_the_host(monkeypatch, record)
    ran = _docker(monkeypatch, scratch, mounted=other)

    with pytest.raises(RuntimeError, match="another checkout"):
        container_files.read_bytes(record, 4)

    assert [argv[0] for argv in ran] == ["cat"]
    assert list(scratch.iterdir()) == []


def test_the_scratch_mount_is_checked_once_and_then_trusted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scratch = tmp_path / "mine"
    record = scratch / "real-voice-abc" / "voice-workers.json"
    _close_to_the_host(monkeypatch, record)
    ran = _docker(monkeypatch, scratch, mounted=scratch)

    assert container_files.read_bytes(record, 4) == b"0123"
    assert container_files.read_bytes(record, 4) == b"0123"

    assert [argv[0] for argv in ran] == [
        "cat",
        "/app/.venv/bin/python",
        "/app/.venv/bin/python",
    ]
    assert list(scratch.iterdir()) == []


def test_a_store_is_overwritten_in_place_on_the_host_and_in_the_container(
    tmp_path: Path,
) -> None:
    """The server holds the store open: a renamed file would leave it on the old one.

    Mutation: write a new file and rename it over the store -> RED, another inode.
    """
    store = tmp_path / "therapy-v2.db"
    store.write_bytes(b"a database")
    inode = store.stat().st_ino

    container_files.write_bytes(store, b"not one")
    on_host = (store.read_bytes(), store.stat().st_ino)
    script = container_files._WRITE  # pyright: ignore[reportPrivateUsage]
    subprocess.run(
        [sys.executable, "-I", "-c", script, str(store)], input=b"nor this", check=True
    )

    assert on_host == (b"not one", inode)
    assert (store.read_bytes(), store.stat().st_ino) == (b"nor this", inode)
