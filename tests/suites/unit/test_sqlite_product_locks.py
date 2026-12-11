"""Product code must not drop a live process's SQLite locks or copy around its WAL.

POSIX locks belong to the process, and closing any descriptor on the database file
releases all of them. Lock scenarios run in a child process that holds a real
connection, and peers in further processes observe the locks and the data.
"""

import json
import os
import sqlite3
import stat
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

SOURCE = Path(__file__).resolve().parents[3] / "src"

_PEERS = '''
import subprocess
import sys

_LOCK_PEER = """
import fcntl
import sys

with open(sys.argv[1], "rb+") as main:
    try:
        fcntl.lockf(main, fcntl.LOCK_EX | fcntl.LOCK_NB, int(sys.argv[3]), int(sys.argv[2]))
    except OSError:
        print("held")
    else:
        print("free")
"""

# Byte ranges of the unix VFS: SHARED_FIRST..+SHARED_SIZE and RESERVED_BYTE.
SHARED = (0x40000002, 510)
RESERVED = (0x40000001, 1)


def lock(path, byte_range):
    return subprocess.check_output(
        [sys.executable, "-c", _LOCK_PEER, str(path), *map(str, byte_range)], text=True, timeout=10
    ).strip()


def peer(code, *args):
    return subprocess.check_output([sys.executable, "-c", code, *map(str, args)], text=True, timeout=10).strip()
'''


def _run_child(code: str, root: Path) -> dict[str, object]:
    child = subprocess.run(
        [sys.executable, "-c", _PEERS + code, str(root)],
        env={**os.environ, "PYTHONPATH": str(SOURCE)},
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert child.returncode == 0, child.stderr
    return json.loads(child.stdout)


def test_format_check_preserves_open_wal_writer(tmp_path: Path) -> None:
    evidence = _run_child(
        """
from contextlib import closing
import json
from pathlib import Path
import sqlite3

from therapy.control_format import _database_format

root = Path(sys.argv[1])
db = root / "therapy-v2.db"
out = {"sqlite": sqlite3.sqlite_version}
with closing(sqlite3.connect(db)) as writer:
    assert writer.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
    writer.execute("PRAGMA wal_autocheckpoint=0")
    writer.execute("CREATE TABLE witness (id INTEGER PRIMARY KEY)")
    writer.execute("INSERT INTO witness VALUES (1)")
    writer.commit()
    out["shared_before"] = lock(db, SHARED)
    out["format"] = _database_format(root)
    out["shared_after"] = lock(db, SHARED)
    peer('''
from contextlib import closing
import sqlite3
import sys

with closing(sqlite3.connect(sys.argv[1])) as reader:
    assert reader.execute("SELECT id FROM witness").fetchall() == [(1,)]
''', db)
    out["sidecars_after_peer_close"] = sorted(
        p.name for p in root.iterdir() if p.name in {"therapy-v2.db-wal", "therapy-v2.db-shm"}
    )
    writer.execute("INSERT INTO witness VALUES (2)")
    writer.commit()
    out["fresh_reader_rows"] = json.loads(peer('''
from contextlib import closing
import json
import sqlite3
import sys

with closing(sqlite3.connect(sys.argv[1])) as reader:
    print(json.dumps(reader.execute("SELECT id FROM witness ORDER BY id").fetchall()))
''', db))
print(json.dumps(out))
""",
        tmp_path,
    )
    assert {key: value for key, value in evidence.items() if key != "sqlite"} == {
        "shared_before": "held",
        "format": 0,
        "shared_after": "held",
        "sidecars_after_peer_close": ["therapy-v2.db-shm", "therapy-v2.db-wal"],
        "fresh_reader_rows": [[1], [2]],
    }, evidence


def test_format_check_preserves_rollback_writer_lock(tmp_path: Path) -> None:
    evidence = _run_child(
        """
from contextlib import closing
import json
from pathlib import Path
import sqlite3

from therapy.control_format import _database_format

root = Path(sys.argv[1])
db = root / "therapy-v2.db"
out = {"sqlite": sqlite3.sqlite_version}
with closing(sqlite3.connect(db, isolation_level=None)) as writer:
    writer.execute("CREATE TABLE witness (id INTEGER PRIMARY KEY)")
    writer.execute("BEGIN IMMEDIATE")
    writer.execute("INSERT INTO witness VALUES (1)")
    out["reserved_before"] = lock(db, RESERVED)
    out["format"] = _database_format(root)
    out["reserved_after"] = lock(db, RESERVED)
    out["second_writer"] = peer('''
from contextlib import closing
import sqlite3
import sys

with closing(sqlite3.connect(sys.argv[1], timeout=0, isolation_level=None)) as other:
    try:
        other.execute("BEGIN IMMEDIATE")
    except sqlite3.OperationalError:
        print("refused")
    else:
        other.execute("ROLLBACK")
        print("admitted")
''', db)
    writer.execute("COMMIT")
print(json.dumps(out))
""",
        tmp_path,
    )
    assert {key: value for key, value in evidence.items() if key != "sqlite"} == {
        "reserved_before": "held",
        "format": 0,
        "reserved_after": "held",
        "second_writer": "refused",
    }, evidence


@pytest.mark.parametrize("failure", [
    FileNotFoundError("head"),
    subprocess.CalledProcessError(1, ["head"]),
    subprocess.TimeoutExpired(["head"], 30.0),
])
def test_unreadable_header_is_unavailable_not_guessed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: Exception
) -> None:
    from therapy import control_format

    with sqlite3.connect(tmp_path / "therapy-v2.db") as writer:
        writer.execute("CREATE TABLE ordinary(value)")
    writer.close()

    def fail(*_args: object, **_kwargs: object) -> None:
        raise failure

    reads: list[object] = []

    def read(*args: object, **kwargs: object) -> None:
        reads.append(args)
        raise AssertionError("read the database without its header")

    monkeypatch.setattr(control_format.subprocess, "run", fail)
    monkeypatch.setattr(control_format.sqlite3, "connect", read)
    with pytest.raises(control_format.ControlFormatUnavailable):
        control_format.check_compatibility(tmp_path)
    assert reads == []


def _cold_wal_database(root: Path) -> None:
    with sqlite3.connect(root / "therapy-v2.db") as writer:
        assert writer.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
        writer.execute("CREATE TABLE ordinary(value)")
    writer.close()
    assert not (root / "therapy-v2.db-wal").exists()


def test_a_failing_head_is_unavailable_whatever_it_printed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from therapy import control_format

    root, bin_dir = tmp_path / "root", tmp_path / "bin"
    root.mkdir()
    bin_dir.mkdir()
    _cold_wal_database(root)
    head = bin_dir / "head"
    # A cold-WAL header, then failure.
    head.write_text("#!/bin/sh\nprintf 'SQLite format 3\\000\\020\\000\\002\\002'\nexit 1\n")
    head.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    with pytest.raises(control_format.ControlFormatUnavailable):
        control_format.check_compatibility(root)


def test_the_header_read_has_a_finite_bound(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from therapy import control_format

    _cold_wal_database(tmp_path)
    run: Callable[..., subprocess.CompletedProcess[Any]] = subprocess.run
    timeouts: list[object] = []

    def spy(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess[Any]:
        timeouts.append(kwargs.get("timeout"))
        return run(*args, **kwargs)

    monkeypatch.setattr(control_format.subprocess, "run", spy)
    assert control_format.check_compatibility(tmp_path) == 0
    assert len(timeouts) == 1
    timeout = timeouts[0]
    assert isinstance(timeout, (int, float))
    assert 0 < timeout <= 30


def test_format_check_reads_the_live_wal_behind_a_symlinked_database(tmp_path: Path) -> None:
    from therapy.control_format import check_compatibility

    real, alias = tmp_path / "real", tmp_path / "alias"
    real.mkdir()
    alias.mkdir()
    (alias / "therapy-v2.db").symlink_to(real / "therapy-v2.db")
    writer = sqlite3.connect(real / "therapy-v2.db")
    try:
        assert writer.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
        writer.execute("PRAGMA wal_autocheckpoint=0")
        writer.execute("CREATE TABLE schema_migrations(component TEXT PRIMARY KEY, version INTEGER, applied_at TEXT)")
        writer.execute("INSERT INTO schema_migrations VALUES ('data_control', 8, '2026-12-05')")
        writer.commit()
        assert writer.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0] == 0
        writer.execute("UPDATE schema_migrations SET version = 9 WHERE component = 'data_control'")
        writer.commit()
        assert check_compatibility(alias, supported=9) == 9
    finally:
        writer.close()


class _FailingBackup(sqlite3.Connection):
    def backup(self, *_args: object, **_kwargs: object) -> None:
        raise OSError("backup interrupted")


class _WatchedBackup(sqlite3.Connection):
    target_modes: list[str] = []

    def backup(self, target: sqlite3.Connection, *args: Any, **kwargs: Any) -> None:
        path = target.execute("PRAGMA database_list").fetchone()[2]
        self.target_modes.append(oct(os.stat(path).st_mode & 0o777))
        super().backup(target, *args, **kwargs)


class _NamedBackup(sqlite3.Connection):
    target_names: list[str] = []

    def backup(self, target: sqlite3.Connection, *args: Any, **kwargs: Any) -> None:
        self.target_names.append(Path(target.execute("PRAGMA database_list").fetchone()[2]).name)
        super().backup(target, *args, **kwargs)


def test_a_backup_staging_file_left_by_a_crash_is_erased(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from therapy.data import DataSovereignty
    from therapy.knowledge import schema

    monkeypatch.setattr(_NamedBackup, "target_names", [])
    source_dir, root = tmp_path / "source", tmp_path / "root"
    source_dir.mkdir()
    root.mkdir()
    db = source_dir / "therapy-v2.db"
    source = sqlite3.connect(db, factory=_NamedBackup)
    try:
        source.execute("CREATE TABLE nodes (id INTEGER PRIMARY KEY)")
        source.execute("CREATE TABLE schema_migrations (component TEXT PRIMARY KEY, version INTEGER)")
        source.commit()
        assert schema.backup_if_needed(db, source) is not None
    finally:
        source.close()
    assert len(_NamedBackup.target_names) == 1
    service = DataSovereignty(root)
    leftover = root / _NamedBackup.target_names[0]
    leftover.write_bytes(b"backup interrupted by a crash")
    service.delete_all()
    assert not leftover.exists()


@pytest.mark.parametrize("factory", [_WatchedBackup, _FailingBackup])
def test_pre_migration_backup_publishes_whole_or_not_at_all(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, factory: type[sqlite3.Connection]
) -> None:
    from therapy.knowledge import schema

    class _Clock:
        @staticmethod
        def now(_tz: object) -> object:
            class _Stamp:
                @staticmethod
                def strftime(_format: str) -> str:
                    return "fixed"

            return _Stamp()

    monkeypatch.setattr(schema, "datetime", _Clock)
    monkeypatch.setattr(_WatchedBackup, "target_modes", [])
    db = tmp_path / "therapy-v2.db"
    os.close(os.open(db, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o640))
    destination = tmp_path / "therapy-v2.db.pre-phase4-fixed.bak"
    destination.write_bytes(b"partial previous backup")
    partial = destination.stat().st_ino
    synced: list[tuple[bool, bool]] = []
    fsync = os.fsync

    def recording_fsync(descriptor: int) -> None:
        is_directory = stat.S_ISDIR(os.fstat(descriptor).st_mode)
        synced.append((is_directory, destination.exists() and destination.stat().st_ino != partial))
        fsync(descriptor)

    monkeypatch.setattr(os, "fsync", recording_fsync)
    source = sqlite3.connect(db, factory=factory)
    try:
        source.execute("CREATE TABLE nodes (id INTEGER PRIMARY KEY)")
        source.execute("CREATE TABLE schema_migrations (component TEXT PRIMARY KEY, version INTEGER)")
        source.execute("INSERT INTO nodes VALUES (1)")
        source.commit()
        if factory is _FailingBackup:
            destination.unlink()
            with pytest.raises(OSError, match="backup interrupted"):
                schema.backup_if_needed(db, source)
            assert sorted(path.name for path in tmp_path.iterdir()) == ["therapy-v2.db"]
            return
        assert schema.backup_if_needed(db, source) == destination
    finally:
        source.close()
    assert _WatchedBackup.target_modes == ["0o600"]
    assert synced == [(False, False), (True, True)]
    assert oct(destination.stat().st_mode & 0o777) == "0o640"
    with sqlite3.connect(destination) as reader:
        assert reader.execute("SELECT id FROM nodes").fetchall() == [(1,)]
    reader.close()
    assert sorted(path.name for path in tmp_path.iterdir()) == ["therapy-v2.db", destination.name]


def test_pre_migration_backup_includes_committed_wal_rows(tmp_path: Path) -> None:
    evidence = _run_child(
        """
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import stat

from therapy.knowledge.schema import backup_if_needed

db = Path(sys.argv[1]) / "therapy-v2.db"
os.close(os.open(db, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))
out = {"sqlite": sqlite3.sqlite_version}
with closing(sqlite3.connect(db)) as writer:
    assert writer.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
    writer.execute("PRAGMA wal_autocheckpoint=0")
    writer.execute("CREATE TABLE nodes (id INTEGER PRIMARY KEY)")
    writer.execute("CREATE TABLE schema_migrations (component TEXT PRIMARY KEY, version INTEGER)")
    writer.execute("INSERT INTO nodes VALUES (1)")
    writer.commit()
    assert writer.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0] == 0

    writer.execute("INSERT INTO nodes VALUES (2)")
    writer.commit()
    assert db.with_name(db.name + "-wal").stat().st_size > 0
    snapshot = backup_if_needed(db, writer)
    out["shared_after"] = lock(db, SHARED)
assert snapshot is not None
out["mode"] = oct(stat.S_IMODE(snapshot.stat().st_mode))
with closing(sqlite3.connect(snapshot)) as reader:
    out["rows"] = reader.execute("SELECT id FROM nodes ORDER BY id").fetchall()
print(json.dumps(out))
""",
        tmp_path,
    )
    assert {key: value for key, value in evidence.items() if key != "sqlite"} == {
        "shared_after": "held",
        "mode": "0o600",
        "rows": [[1], [2]],
    }, evidence
