"""Reach what the app container wrote under the scratch root it shares with the host.

Isolated servers run as root in the container and create 0600 files and 0700
directories. A bind mount that keeps container ownership (native Docker on
Linux) closes those to the host user. OrbStack presents them as the host
user's, so there neither function asks the container anything.
"""

from __future__ import annotations

import json
import os
import queue
import secrets
import sqlite3
import subprocess
import threading
import time
from contextlib import closing
from pathlib import Path

SCRATCH_ROOT = Path(__file__).resolve().parents[2] / ".e2e-tmp"
SCRATCH_MOUNT = "/e2e-tmp"

# Bounds one container exec, like the reaper's.
_EXEC_TIMEOUT_S = 30.0
_ABSENT = 44
_READ = """
import sys
try:
    file = open(sys.argv[1], "rb")
except FileNotFoundError:
    sys.exit(44)
with file:
    sys.stdout.buffer.write(file.read(int(sys.argv[2])))
"""
_WRITE = """
import sys
with open(sys.argv[1], "wb") as file:
    file.write(sys.stdin.buffer.read())
"""
_QUERY = """
import json, sqlite3, sys
store = sqlite3.connect(f"file:{sys.argv[1]}?mode=ro", uri=True)
try:
    print(json.dumps(store.execute(sys.argv[2]).fetchall()))
finally:
    store.close()
"""
# Follows a file until stdin closes or its hour is up, one line a fact: `=` and the
# new content, `!` and why it cannot be read (bare once it can again), `#` when
# it has said nothing else for a beat.
_FOLLOW = """
import os, select, sys, time
path, pause, beat = sys.argv[1], float(sys.argv[2]), float(sys.argv[4])
until = time.monotonic() + float(sys.argv[3])
seen, said, spoke = b"", "", time.monotonic()
def say(line):
    global spoke
    sys.stdout.buffer.write(line + b"\\n")
    sys.stdout.buffer.flush()
    spoke = time.monotonic()
while time.monotonic() < until:
    content, error = seen, ""
    try:
        with open(path, "rb") as file:
            content = file.read()
    except FileNotFoundError:
        pass
    except OSError as exc:
        error = type(exc).__name__
    if error != said:
        said = error
        say(b"!" + error.encode())
    if content != seen:
        seen = content
        say(b"=" + content.replace(b"\\n", b" "))
    elif time.monotonic() - spoke >= beat:
        say(b"#")
    if select.select([0], [], [], pause)[0] and not os.read(0, 4096):
        break
"""
# No e2e test outlives its hour; a follower whose host died without closing its stdin does not either.
_FOLLOW_LIFETIME_S = 3600.0
_PYTHON = ("/app/.venv/bin/python", "-I", "-c")


def in_container(host_path: Path) -> str:
    """Where the container sees a path under the scratch root."""
    return f"{SCRATCH_MOUNT}/{host_path.relative_to(SCRATCH_ROOT)}"


_scratch_is_shared = False


def _require_shared_scratch() -> None:
    """Refuse a container that mounts some other checkout's scratch root.

    Compose finds the container by project name, which another checkout can
    share; its `/e2e-tmp` is then that checkout's, and a path read or handed
    over there is another run's. Asked once a process.
    """
    global _scratch_is_shared
    if _scratch_is_shared:
        return
    SCRATCH_ROOT.mkdir(exist_ok=True)
    token = secrets.token_hex(16)
    sentinel = SCRATCH_ROOT / f".mount-check-{os.getpid()}"
    sentinel.write_text(token, encoding="ascii")
    try:
        seen = _run("cat", in_container(sentinel))
    finally:
        sentinel.unlink(missing_ok=True)
    if seen.returncode != 0 or seen.stdout.decode(errors="replace") != token:
        raise RuntimeError(
            f"the therapy container does not mount {SCRATCH_ROOT} at {SCRATCH_MOUNT}: "
            "it belongs to another checkout, whose files this run must not touch"
        )
    _scratch_is_shared = True


def _exec(*command: str, stdin: bytes = b"") -> subprocess.CompletedProcess[bytes]:
    _require_shared_scratch()
    return _run(*command, stdin=stdin)


def _run(*command: str, stdin: bytes = b"") -> subprocess.CompletedProcess[bytes]:
    try:
        return subprocess.run(
            ["docker", "compose", "exec", "-T", "therapy", *command],
            cwd=SCRATCH_ROOT.parent,
            input=stdin,
            check=False,
            capture_output=True,
            timeout=_EXEC_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError(f"container did not answer: {command[0]}") from exc


def _host_owner() -> tuple[int, int]:
    return os.getuid(), os.getgid()


def read_bytes(path: Path, limit: int = -1) -> bytes:
    """Up to `limit` bytes of `path`, read in the container when the host may not."""
    try:
        with path.open("rb") as file:
            return file.read(limit)
    except PermissionError:
        result = _exec(*_PYTHON, _READ, in_container(path), str(limit))
    if result.returncode == _ABSENT:
        raise FileNotFoundError(path)
    return _answer(path, result)


def _answer(path: Path, result: subprocess.CompletedProcess[bytes]) -> bytes:
    if result.returncode != 0:
        raise PermissionError(
            f"{path}: closed to the host, and the container failed on it: "
            f"{result.stderr.decode(errors='replace').strip()}"
        )
    return result.stdout


def write_bytes(path: Path, data: bytes) -> None:
    """Replace the content of `path` in place, in the container when the host may not.

    In place, never by rename: the caller overwrites a store its server holds
    open, and a renamed file would leave the server reading the old one.
    """
    try:
        path.write_bytes(data)
    except PermissionError:
        _answer(path, _exec(*_PYTHON, _WRITE, in_container(path), stdin=data))


def closed_to_host(path: Path) -> bool:
    """Whether `path` exists and the host user may not read it."""
    return path.exists() and not os.access(path, os.R_OK)


def _follow_command(path: Path, pause_s: float, beat_s: float) -> list[str]:
    _require_shared_scratch()
    script_args = (
        _FOLLOW,
        in_container(path),
        str(pause_s),
        str(_FOLLOW_LIFETIME_S),
        str(beat_s),
    )
    return ["docker", "compose", "exec", "-T", "therapy", *_PYTHON, *script_args]


class Follower:
    """Each new content of a file closed to the host, stamped on the host as it arrives.

    One process in the container for the follower's whole life, checking the file
    every `pause_s` and saying so every `beat_s` it has nothing else to say. It
    ends when `close` shuts its stdin.
    """

    def __init__(self, path: Path, pause_s: float, beat_s: float) -> None:
        #: When each line arrived, a beat included: the follower's own liveness.
        self.heard: list[int] = []
        #: Each time the file could not be read, and why.
        self.errors: list[tuple[int, str]] = []
        self._closing = False
        self._process = subprocess.Popen(
            _follow_command(path, pause_s, beat_s),
            cwd=SCRATCH_ROOT.parent,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        self._arrived: queue.Queue[tuple[int, bytes]] = queue.Queue()
        self._changed = threading.Condition()
        self._ended = threading.Event()
        threading.Thread(
            target=self._receive, name="container-follower", daemon=True
        ).start()

    def _receive(self) -> None:
        assert self._process.stdout is not None
        for line in self._process.stdout:
            at = time.monotonic_ns()
            with self._changed:
                self.heard.append(at)
                if line.startswith(b"="):
                    self._arrived.put((at, line[1:].rstrip(b"\n")))
                elif line.startswith(b"!") and line.strip() != b"!":
                    self.errors.append((at, line[1:].strip().decode(errors="replace")))
                self._changed.notify_all()
        with self._changed:
            self._ended.set()
            self._changed.notify_all()

    @property
    def ended(self) -> bool:
        """True once the container sends nothing more, by `close` or by a fault."""
        return self._ended.is_set()

    @property
    def lost(self) -> bool:
        """True when it ended without being closed: nothing is watching the file."""
        return self._ended.is_set() and not self._closing

    def arrived(self) -> list[tuple[int, bytes]]:
        """Contents not yet handed out, oldest first, each with its host arrival time."""
        contents: list[tuple[int, bytes]] = []
        with self._changed:
            while True:
                try:
                    contents.append(self._arrived.get_nowait())
                except queue.Empty:
                    return contents

    def wait_for_arrival(self, timeout: float) -> tuple[int, bytes] | None:
        """Wait for one file update, ending early if the follower exits."""
        with self._changed:
            if not self._changed.wait_for(
                lambda: not self._arrived.empty() or self._ended.is_set(), timeout
            ):
                return None
            try:
                return self._arrived.get_nowait()
            except queue.Empty:
                return None

    def wait_for_heard(self, count: int, timeout: float) -> bool:
        """Wait until the follower reports `count` lines or ends."""
        with self._changed:
            self._changed.wait_for(
                lambda: len(self.heard) >= count or self._ended.is_set(), timeout
            )
            return len(self.heard) >= count

    def wait_for_errors(self, timeout: float) -> bool:
        """Wait until the follower reports a read error or ends."""
        with self._changed:
            self._changed.wait_for(lambda: bool(self.errors) or self._ended.is_set(), timeout)
            return bool(self.errors)

    def close(self) -> None:
        assert self._process.stdin is not None
        self._closing = True
        self._process.stdin.close()
        try:
            self._process.wait(timeout=_EXEC_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait()


def sqlite_rows(
    path: Path, query: str, *, container_only: bool = False
) -> list[tuple[object, ...]]:
    """Rows of a read-only `query`, run in the container when the host may not open `path`.

    Use `container_only` for a live WAL to keep its shared memory in the app's VM.
    Container results support text, number and null columns.
    """
    if not container_only and not closed_to_host(path):
        with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True)) as store:
            return [tuple(row) for row in store.execute(query)]
    answer = _answer(path, _exec(*_PYTHON, _QUERY, in_container(path), query))
    return [tuple(row) for row in json.loads(answer)]


def _held_by_another_user(directory: Path) -> bool:
    uid = _host_owner()[0]
    if directory.lstat().st_uid != uid:
        return True
    # A directory closed to the host is still named, and owned, in its parent.
    for parent, dirnames, filenames in os.walk(directory):
        for name in (*dirnames, *filenames):
            if os.lstat(os.path.join(parent, name)).st_uid != uid:
                return True
    return False


def adopt(directory: Path) -> bool:
    """Give the host user everything under `directory`; True if the container had to.

    Ownership only: every mode stays as the server set it. Call it once nothing
    in the container can still be writing there.
    """
    if not _held_by_another_user(directory):
        return False
    uid, gid = _host_owner()
    result = _exec("chown", "-R", "-h", f"{uid}:{gid}", in_container(directory))
    if result.returncode != 0:
        raise PermissionError(
            f"{directory}: the container could not hand it to the host user: "
            f"{result.stderr.decode(errors='replace').strip()}"
        )
    return True
