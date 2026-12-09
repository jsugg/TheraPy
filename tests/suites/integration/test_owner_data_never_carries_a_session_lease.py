"""The owner's data never carries a session's lease, out or back in.

C2 LD20. `sessions.lease_g` fences finalizer writes in the running app; it is not
something the owner said or chose. An export that carried it would be refused by
every build from before leases (a restore takes only columns it knows), and a
restore that put one back would hand a session a lease no start committed.
"""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from types import ModuleType
from typing import Literal, cast
from unittest.mock import Mock

import pytest

from tests.utils import disk_bytes
from therapy.data import DataSovereignty
from therapy.memory.store import resume_window_secs

#: Every column a session row had before leases: what an older build restores.
_SESSION_COLUMNS_BEFORE_LEASES = frozenset(
    {
        "id",
        "started_at",
        "ended_at",
        "summary",
        "title",
        "recap",
        "title_source",
        "persona",
        "pinned",
    }
)

#: A lease some start committed: past every default, as any minted lease is.
_A_COMMITTED_LEASE = (3 << 32) | 1
# Pinned format-v1 owner-data implementation before the eligibility column.
_LEGACY_EXPORT_REF = "c6153f4afa48b14250140ae49b7c4404c4257691"


def _a_session_under_a_lease(service: DataSovereignty) -> str:
    session_id = service.store.create_session()
    with closing(sqlite3.connect(service.db_path)) as connection, connection:
        connection.execute(
            "UPDATE sessions SET lease_g = ? WHERE id = ?",
            (_A_COMMITTED_LEASE, session_id),
        )
    return session_id


def _session_rows(snapshot: dict[str, object]) -> list[dict[str, object]]:
    tables = cast(dict[str, list[dict[str, object]]], snapshot["tables"])
    return tables["sessions"]


@pytest.fixture
def old_owner_data(monkeypatch: pytest.MonkeyPatch) -> Callable[[Path], DataSovereignty]:
    """Run the pinned former exporter/restorer and its SQLite store, not a facsimile."""
    root = Path(__file__).resolve().parents[3]

    def load(name: str, path: str) -> ModuleType:
        source_ref = f"{_LEGACY_EXPORT_REF}:{path}"
        source = subprocess.check_output(["git", "-C", str(root), "show", source_ref])
        module = ModuleType(name)
        monkeypatch.setitem(sys.modules, name, module)
        exec(compile(source, source_ref, "exec"), vars(module))
        return module

    old_store = load("_legacy_owner_store", "src/therapy/memory/store.py")
    old_data = load("_legacy_owner_data", "src/therapy/data.py")
    vars(old_data)["MemoryStore"] = vars(old_store)["MemoryStore"]
    constructor = cast(Callable[..., DataSovereignty], vars(old_data)["DataSovereignty"])

    def legacy(data_dir: Path) -> DataSovereignty:
        # The pinned exporter initializes its own schema. Avoid instantiating
        # today's service dependencies during the old binary's invocation.
        return constructor(data_dir, model=Mock(), research=Mock(), proactivity=Mock())

    return legacy


def test_new_binary_reads_a_pre_upgrade_v1_archive(
    tmp_path: Path, old_owner_data: Callable[[Path], DataSovereignty],
) -> None:
    old = old_owner_data(tmp_path / "original")
    session = _a_session_under_a_lease(old)
    turn = old.store.add_turn(session, "user", "voice", "en", "Old question", audio=b"\x13\x00")
    snapshot = cast(dict[str, object], json.loads(old.export_json()))
    assert snapshot["version"] == 1
    assert all("lease_g" not in row for row in _session_rows(snapshot))
    target = DataSovereignty(tmp_path / "restored")
    target.restore_snapshot(snapshot)
    assert target.store.turn_audio_path(session, turn) is not None
    assert target.store.owed_reconnect_reply(session) == turn
    with closing(sqlite3.connect(target.db_path)) as connection:
        assert connection.execute("SELECT DISTINCT lease_g FROM sessions").fetchall() == [(0,)]


def test_old_binary_refuses_v2_archive_before_changing_existing_data(
    tmp_path: Path, old_owner_data: Callable[[Path], DataSovereignty],
) -> None:
    old = old_owner_data(tmp_path / "old")
    session = _a_session_under_a_lease(old)
    turn = old.store.add_turn(session, "user", "voice", "en", "Keep this", audio=b"\x13\x00")
    path = old.store.turn_audio_path(session, turn)
    assert path is not None
    original_wav = path.read_bytes()
    with closing(sqlite3.connect(old.db_path)) as connection:
        original_db = tuple(connection.iterdump())

    new = DataSovereignty(tmp_path / "new")
    replacement = new.store.create_session()
    new.store.add_turn(replacement, "user", "text", "en", "Different history")
    snapshot = new.export_snapshot()
    assert snapshot["version"] == 2
    with pytest.raises(ValueError, match="unsupported TheraPy export format/version"):
        old.restore_snapshot(snapshot)

    with closing(sqlite3.connect(old.db_path)) as connection:
        assert tuple(connection.iterdump()) == original_db
    assert path.read_bytes() == original_wav


def test_an_export_carries_only_what_a_build_from_before_leases_restores(
    tmp_path: Path,
) -> None:
    """A session under a committed lease exports with no column an older build lacks."""
    service = DataSovereignty(tmp_path)
    _a_session_under_a_lease(service)

    snapshot = cast(dict[str, object], json.loads(service.export_json()))

    unknown = [
        set(row) - _SESSION_COLUMNS_BEFORE_LEASES for row in _session_rows(snapshot)
    ]
    print(f"[lease-export] columns_an_older_build_lacks={unknown}")
    assert unknown == [set()]


@pytest.mark.parametrize("taken", ["before_leases", "after_leases"])
def test_a_snapshot_from_before_or_after_leases_restores_with_the_default_lease(
    tmp_path: Path, taken: Literal["before_leases", "after_leases"]
) -> None:
    """Both snapshot shapes restore; the restored session holds no committed lease.

    A snapshot from before leases is this build's export as it looked then: its
    session rows hold exactly the columns they had.
    """
    service = DataSovereignty(tmp_path)
    session_id = _a_session_under_a_lease(service)
    snapshot = cast(dict[str, object], json.loads(service.export_json()))
    if taken == "before_leases":
        rows = _session_rows(snapshot)
        rows[:] = [
            {key: row[key] for key in _SESSION_COLUMNS_BEFORE_LEASES} for row in rows
        ]

    service.restore_snapshot(snapshot)

    with closing(sqlite3.connect(service.db_path)) as connection:
        restored = connection.execute(
            "SELECT lease_g FROM sessions WHERE id = ?", (session_id,)
        ).fetchone()
    print(f"[lease-restore {taken}] restored={restored}")
    assert restored == (0,)


def test_restore_rederives_resume_membership_without_accepting_it_as_owner_data(tmp_path: Path) -> None:
    service = DataSovereignty(tmp_path)
    stored, shell = service.store.create_session(), service.store.create_session()
    service.store.add_turn(stored, "user", "text", "en", "Restored history")
    snapshot = service.export_snapshot()
    assert service.store.delete_session(stored)
    assert service.store.delete_session(shell)
    service.restore_snapshot(snapshot)
    assert service.store.resume_candidate(resume_window_secs()) == stored, "restored turns did not rederive membership"
    for row in _session_rows(snapshot):
        row["resume_eligible"] = 0 if row["id"] == stored else 1
    service.restore_snapshot(snapshot)
    with closing(sqlite3.connect(service.db_path)) as connection:
        membership = dict(connection.execute("SELECT id, resume_eligible FROM sessions"))
    assert membership == {stored: 1, shell: 0}, "restore trusted forged membership"
    assert service.store.resume_candidate(resume_window_secs()) == stored


@pytest.mark.parametrize(("table", "column", "value"), [
    ("sessions", "lease_g", _A_COMMITTED_LEASE),
    ("sessions", "unknown_column", 0),
    ("sessions", "resume_eligible", True),
    ("sessions", "resume_eligible", 2),
    ("sessions", "resume_eligible", "1"),
    ("turns", "resume_eligible", 1),
])
def test_v1_rollback_compatibility_does_not_broaden_the_owner_schema(
    tmp_path: Path, table: str, column: str, value: object,
) -> None:
    service = DataSovereignty(tmp_path)
    session = _a_session_under_a_lease(service)
    service.store.add_turn(session, "user", "text", "en", "Restored history")
    snapshot = service.export_snapshot()
    _session_rows(snapshot)[0]["resume_eligible"] = 1
    tables = cast(dict[str, list[dict[str, object]]], snapshot["tables"])
    tables[table][0][column] = value
    with pytest.raises(ValueError, match="invalid columns"):
        service.restore_snapshot(snapshot)
    with closing(sqlite3.connect(service.db_path)) as connection:
        row = connection.execute("SELECT lease_g, resume_eligible FROM sessions WHERE id = ?", (session,)).fetchone()
    assert row == (_A_COMMITTED_LEASE, 1), "rejected data changed the live session"


def test_upgrade_leaves_the_legacy_database_for_the_old_binary(
    tmp_path: Path, old_owner_data: Callable[[Path], DataSovereignty],
) -> None:
    from therapy.memory import MemoryStore

    old = old_owner_data(tmp_path)
    session = old.store.create_session()
    turn = old.store.add_turn(session, "user", "voice", "en", "Before upgrade", audio=b"\x13\x00")
    wav = old.store.turn_audio_path(session, turn)
    assert wav is not None
    original_audio = wav.read_bytes()
    old.store.invalidate_connections()
    legacy = tmp_path / "therapy.db"
    prior_bytes = legacy.read_bytes()

    current = MemoryStore(tmp_path)
    assert current.has_session(session)
    assert legacy.read_bytes() == prior_bytes, "upgrade modified the legacy database file"
    new_turn = current.add_turn(session, "user", "voice", "en", "New binary wrote here", audio=b"\x33\x00")
    new_wav = current.turn_audio_path(session, new_turn)
    assert new_wav is not None
    new_audio = new_wav.read_bytes()
    new_path = tmp_path / "therapy-v2.db"
    current.invalidate_connections()
    new_bytes = new_path.read_bytes()

    old_turn = old.store.add_turn(session, "user", "voice", "en", "Old binary wrote here", audio=b"\x44\x00")
    assert old_turn == new_turn
    assert old.store.turn_audio_path(session, old_turn) != new_wav
    assert [row["text"] for row in old.store.session_turns(session)] == [
        "Before upgrade", "Old binary wrote here",
    ]
    assert [row["text"] for row in current.session_turns(session)] == ["Before upgrade", "New binary wrote here"]
    assert new_wav.read_bytes() == new_audio
    assert disk_bytes.read_bytes(new_path) == new_bytes
    assert wav.read_bytes() == original_audio
    old.store.invalidate_connections()


def _crash_filename_upgrade(tmp_path: Path, phase: str) -> None:
    child = subprocess.run(
        [sys.executable, "-c", """
import functools
import os
import stat
import sys
from pathlib import Path

import therapy.database as database
from therapy.memory import MemoryStore

directory, phase = Path(sys.argv[1]), sys.argv[2]
if phase == "replace":
    original = os.replace
    def stop_after_replace(source, destination):
        original(source, destination)
        if Path(destination) == database.database_path(directory):
            os._exit(77)
    os.replace = stop_after_replace
elif phase == "directory_sync":
    original = os.fsync
    def stop_after_sync(fd):
        original(fd)
        if stat.S_ISDIR(os.fstat(fd).st_mode) and database.database_path(directory).exists():
            os._exit(77)
    os.fsync = stop_after_sync
else:
    operation = "_remove_staging" if phase == "cleanup" else phase
    original = getattr(database, operation)
    @functools.wraps(original)
    def stop_after_phase(*args, **kwargs):
        original(*args, **kwargs)
        if phase != "cleanup" or database.database_path(directory).exists():
            os._exit(77)
    setattr(database, operation, stop_after_phase)
MemoryStore(directory)
""", str(tmp_path), phase],
        check=False,
        timeout=20,
    )
    assert child.returncode == 77, f"migration child did not reach {phase}"


@pytest.mark.parametrize(
    ("phase", "published"),
    [
        ("_remove_staging", False),
        ("_copy_database", False),
        ("_upgrade_database", False),
        ("_flush_database", False),
        ("replace", True),
        ("directory_sync", True),
        ("cleanup", True),
    ],
)
def test_upgrade_process_death_can_resume_without_recopied_history(
    tmp_path: Path, old_owner_data: Callable[[Path], DataSovereignty],
    phase: str, published: bool,
) -> None:
    from therapy.memory import MemoryStore

    old = old_owner_data(tmp_path)
    session = old.store.create_session()
    turn = old.store.add_turn(session, "user", "voice", "en", "Committed in WAL", audio=b"\x22\x00")
    wav = old.store.turn_audio_path(session, turn)
    assert wav is not None
    audio = wav.read_bytes()
    legacy = tmp_path / "therapy.db"
    wal = tmp_path / "therapy.db-wal"
    legacy_bytes, wal_bytes = disk_bytes.read_bytes(legacy), disk_bytes.read_bytes(wal)
    assert wal_bytes

    _crash_filename_upgrade(tmp_path, phase)
    active = tmp_path / "therapy-v2.db"
    assert active.exists() is published
    assert disk_bytes.read_bytes(legacy) == legacy_bytes
    assert disk_bytes.read_bytes(wal) == wal_bytes
    if published:
        with closing(sqlite3.connect(f"{active.as_uri()}?mode=ro", uri=True)) as reopened:
            assert reopened.execute("PRAGMA quick_check").fetchone() == ("ok",)
            assert reopened.execute("SELECT id, text FROM turns").fetchall() == [
                (turn, "Committed in WAL"),
            ]
            assert reopened.execute("SELECT COUNT(*) FROM answer_display_outbox").fetchone() == (0,)

    current = MemoryStore(tmp_path)
    assert [row["id"] for row in current.session_turns(session)] == [turn]
    assert current.turn_audio_path(session, turn) == wav
    assert wav.read_bytes() == audio
    assert disk_bytes.read_bytes(legacy) == legacy_bytes
    assert disk_bytes.read_bytes(wal) == wal_bytes
    current.add_turn(session, "user", "text", "en", "New binary wrote here")
    assert [row["text"] for row in MemoryStore(tmp_path).session_turns(session)] == [
        "Committed in WAL", "New binary wrote here",
    ]
    assert not list(tmp_path.glob(".therapy-v2.db.upgrade*"))


def test_explicit_erasure_removes_the_retained_legacy_database(
    tmp_path: Path, old_owner_data: Callable[[Path], DataSovereignty],
) -> None:
    old = old_owner_data(tmp_path)
    session = old.store.create_session()
    old.store.add_turn(session, "user", "voice", "en", "Erase me", audio=b"\x13\x00")
    old.store.invalidate_connections()
    current = DataSovereignty(tmp_path)
    assert current.store.has_session(session)
    assert old.db_path.is_file()

    current.delete_all()
    assert not old.db_path.exists()
    assert not current.store.has_session(session)
    assert not (tmp_path / "audio").exists()


def test_restore_preserves_the_original_binaries_media(tmp_path: Path, old_owner_data: Callable[[Path], DataSovereignty]) -> None:
    shared = tmp_path / "shared"
    old = old_owner_data(shared)
    original = old.store.create_session()
    turn = old.store.add_turn(original, "user", "voice", "en", "Rollback words", audio=b"\x72\x00")
    original_wav = old.store.turn_audio_path(original, turn)
    assert original_wav is not None
    original_audio = original_wav.read_bytes()
    old.store.invalidate_connections()
    legacy_bytes = old.db_path.read_bytes()

    source = DataSovereignty(tmp_path / "source")
    session = source.store.create_session()
    replacement = source.store.add_turn(session, "user", "voice", "en", "Replacement", audio=b"\x12\x00")
    replacement_wav = source.store.turn_audio_path(session, replacement)
    assert replacement_wav is not None

    active = DataSovereignty(shared)
    active.restore_snapshot(source.export_snapshot())
    assert not active.store.has_session(original)
    actual = active.store.turn_audio_path(session, replacement)
    assert actual is not None
    assert actual.read_bytes() == replacement_wav.read_bytes()
    assert old.db_path.read_bytes() == legacy_bytes
    assert original_wav.read_bytes() == original_audio
    assert old.store.turn_audio_path(original, turn) == original_wav


@pytest.mark.parametrize("seed", [1741, 5603, 8311])
def test_generated_upgrade_crashes_replay_the_same_legacy_snapshot(
    tmp_path: Path, old_owner_data: Callable[[Path], DataSovereignty], seed: int,
) -> None:
    from random import Random
    from traceback import extract_tb

    from therapy.memory import MemoryStore

    random = Random(seed)
    early = random.sample(["_remove_staging", "_copy_database", "_upgrade_database", "_flush_database"], 2)
    late = ("replace", "directory_sync", "cleanup")
    trace = (*early, random.choice(late))

    def replay(directory: Path, cuts: tuple[str, ...]) -> None:
        old = old_owner_data(directory)
        session = old.store.create_session()
        legacy = directory / "therapy.db"
        active = directory / "therapy-v2.db"
        turns: list[tuple[int, bytes]] = []
        for cut in cuts:
            turn = old.store.add_turn(session, "user", "voice", "en", f"Before {cut}", audio=b"\x23\x00")
            wav = old.store.turn_audio_path(session, turn)
            assert wav is not None
            turns.append((turn, wav.read_bytes()))
            before = disk_bytes.read_bytes(legacy)
            _crash_filename_upgrade(directory, cut)
            assert disk_bytes.read_bytes(legacy) == before, f"legacy write at {cut}"
            assert active.exists() == (cut in late), f"wrong publication state at {cut}"

        current = MemoryStore(directory)
        assert [row["id"] for row in current.session_turns(session)] == [key for key, _ in turns]
        for key, audio in turns:
            wav = current.turn_audio_path(session, key)
            assert wav is not None
            assert wav.read_bytes() == audio
        assert not list(directory.glob(".therapy-v2.db.upgrade*"))

    try:
        replay(tmp_path / "original", trace)
    except AssertionError as original:
        site = extract_tb(original.__traceback__)[-1]
        minimal = trace
        for index, phase in enumerate(trace):
            candidate = tuple(cut for cut in minimal if cut != phase)
            if not candidate:
                continue
            try:
                replay(tmp_path / f"shrink-{index}", candidate)
            except AssertionError as shrunk:
                if extract_tb(shrunk.__traceback__)[-1] == site:
                    minimal = candidate
        original.add_note(f"seed={seed}, minimal cutover trace={minimal!r}")
        raise
