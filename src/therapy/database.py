"""Locate the active product database and publish an isolated legacy upgrade."""

from __future__ import annotations

import fcntl
import os
import sqlite3
import threading
from collections.abc import Callable, Generator
from contextlib import closing, contextmanager, suppress
from contextvars import ContextVar
from pathlib import Path
from typing import Final

from therapy import write_fence
from therapy.control_format import check_compatibility

LEGACY_DATABASE_NAME: Final = "therapy.db"
DATABASE_NAME: Final = "therapy-v2.db"


_busy_limit_ms: ContextVar[int | None] = ContextVar("sqlite_busy_limit_ms", default=None)


@contextmanager
def sqlite_time_limit(milliseconds: int) -> Generator[None, None, None]:
    """Apply a shorter lock wait to connections opened by this operation."""
    previous = _busy_limit_ms.get()
    token = _busy_limit_ms.set(milliseconds if previous is None else min(previous, milliseconds))
    try:
        yield
    finally:
        _busy_limit_ms.reset(token)


def sqlite_timeout(default_seconds: float) -> float:
    limit = _busy_limit_ms.get()
    return default_seconds if limit is None else min(default_seconds, limit / 1000)


@contextmanager
def sqlite_busy_timeout(
    connection: sqlite3.Connection, milliseconds: int | None = None,
) -> Generator[None, None, None]:
    """Bound this call's lock wait on a cached connection and restore the prior value."""
    limit = _busy_limit_ms.get()
    if limit is not None:
        milliseconds = limit if milliseconds is None else min(limit, milliseconds)
    if milliseconds is None:
        yield
        return
    previous = int(connection.execute("PRAGMA busy_timeout").fetchone()[0])
    connection.execute(f"PRAGMA busy_timeout={int(milliseconds)}")
    try:
        yield
    finally:
        with suppress(sqlite3.Error):
            connection.execute(f"PRAGMA busy_timeout={previous}")


def sqlite_contention(error: sqlite3.Error) -> bool:
    return (getattr(error, "sqlite_errorcode", 0) & 0xFF) in {
        sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED,
    }


def database_path(data_dir: Path) -> Path:
    """Locate the new database without creating or opening it."""
    return data_dir / DATABASE_NAME


def open_database_path(data_dir: Path) -> Path:
    """Publish a fully upgraded SQLite copy before opening existing owner data."""
    check_compatibility(data_dir)
    active = database_path(data_dir)
    legacy = data_dir / LEGACY_DATABASE_NAME
    if active.exists() or not legacy.exists():
        return active

    staging = data_dir / f".{DATABASE_NAME}.upgrade"
    # Lock the directory inode so concurrent workers cannot race each other's
    # staging cleanup or copy a second snapshot over a published database.
    descriptor = os.open(data_dir, os.O_RDONLY)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        if active.exists():
            return active
        _remove_staging(staging)
        try:
            _copy_database(legacy, staging)
            _upgrade_database(data_dir, staging)
            _flush_database(staging)
            with write_fence.durable():
                os.replace(staging, active)
                os.fsync(descriptor)
        finally:
            _remove_staging(staging)
    finally:
        os.close(descriptor)
    return active


def _remove_staging(staging: Path) -> None:
    for suffix in ("", "-wal", "-shm", "-journal"):
        staging.with_name(staging.name + suffix).unlink(missing_ok=True)


def _copy_database(legacy: Path, staging: Path) -> None:
    # A read-only SQLite backup includes committed pages still in the legacy
    # WAL. Copying only the main file could lose an acknowledged write.
    descriptor = os.open(staging, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    os.close(descriptor)
    with (
        closing(sqlite3.connect(f"{legacy.resolve().as_uri()}?mode=ro", uri=True)) as source,
        closing(sqlite3.connect(staging)) as target,
    ):
        source.backup(target)


def _upgrade_database(data_dir: Path, staging: Path) -> None:
    from therapy.knowledge.schema import migrate_database
    from therapy.memory.store import MemoryStore

    migrate_database(staging, create_backup=False)
    store = MemoryStore(data_dir, _database_path=staging)
    store.invalidate_connections()


def _flush_database(staging: Path) -> None:
    with closing(sqlite3.connect(staging)) as connection:
        mode = connection.execute("PRAGMA journal_mode=DELETE").fetchone()
        if mode != ("delete",):
            raise RuntimeError("The staged database still depends on its WAL")
        if connection.execute("PRAGMA quick_check").fetchone() != ("ok",):
            raise RuntimeError("The staged database failed its integrity check")
    with staging.open("rb") as staged:
        os.fsync(staged.fileno())


def owner_key_directory(data_dir: Path, connection: sqlite3.Connection | None = None) -> Path:
    """Resolve owner keys from the same generation as the active database."""
    if connection is None:
        active = database_path(data_dir)
        if not active.is_file():
            return data_dir
        with closing(sqlite3.connect(f"{active.resolve().as_uri()}?mode=ro", uri=True)) as reader:
            return owner_key_directory(data_dir, reader)
    generation = owner_generation(connection)
    return data_dir if generation == "original" else data_dir / ".owner-keys" / generation


def owner_generation(connection: sqlite3.Connection) -> str:
    """Return the transcript generation in the caller's SQLite view."""
    table = connection.execute(
        "SELECT 1 FROM sqlite_schema WHERE type = 'table' AND name = 'owner_restore_generation'"
    ).fetchone()
    if table is None:
        return "original"
    row = connection.execute("SELECT token FROM owner_restore_generation WHERE id = 1").fetchone()
    if row is None:
        return "original"
    token = str(row[0])
    if len(token) != 32 or any(character not in "0123456789abcdef" for character in token):
        raise RuntimeError("Invalid owner-data generation")
    return token


def owner_memory_revision(connection: sqlite3.Connection) -> tuple[str, int, int]:
    """O(1) snapshot of owner-controlled memory, episode, research, and privacy state.

    Advances monotonically on restores, privacy purges, boundary changes, claim
    edits/deletes/resolutions, session deletions, and owner research edits,
    without scanning graph tables or reacting to index maintenance rebuilds.
    """
    gen = owner_generation(connection)
    purge_id = 0
    if (
        connection.execute(
            "SELECT 1 FROM sqlite_schema WHERE type = 'table' AND name = 'privacy_purge_events'"
        ).fetchone()
        is not None
    ):
        row = connection.execute(
            "SELECT COALESCE(MAX(id), 0) FROM privacy_purge_events"
        ).fetchone()
        purge_id = int(row[0]) if row is not None else 0
    rev = 0
    if (
        connection.execute(
            "SELECT 1 FROM sqlite_schema WHERE type = 'table' AND name = 'owner_memory_revision'"
        ).fetchone()
        is not None
    ):
        rrow = connection.execute(
            "SELECT rev FROM owner_memory_revision WHERE id = 1"
        ).fetchone()
        rev = int(rrow[0]) if rrow is not None else 0
    return gen, purge_id, rev


def bump_owner_memory_revision(connection: sqlite3.Connection) -> None:
    """Advance the O(1) owner memory revision counter inside the active transaction."""
    connection.execute(
        "CREATE TABLE IF NOT EXISTS owner_memory_revision ("
        "id INTEGER PRIMARY KEY CHECK (id = 1), "
        "rev INTEGER NOT NULL DEFAULT 0)"
    )
    connection.execute(
        "INSERT INTO owner_memory_revision (id, rev) VALUES (1, 1) "
        "ON CONFLICT(id) DO UPDATE SET rev = rev + 1"
    )


def owner_research_revision(connection: sqlite3.Connection) -> int:
    """O(1) revision of owner-controlled research corpus content.

    Advances on document ingest/reimport, owner OCR block edits, and document
    deletions, without reacting to lazy semantic index rebuilds.
    """
    if (
        connection.execute(
            "SELECT 1 FROM sqlite_schema WHERE type = 'table' AND name = 'owner_research_revision'"
        ).fetchone()
        is None
    ):
        return 0
    row = connection.execute(
        "SELECT rev FROM owner_research_revision WHERE id = 1"
    ).fetchone()
    return int(row[0]) if row is not None else 0


def bump_owner_research_revision(connection: sqlite3.Connection) -> None:
    """Advance the O(1) owner research content revision counter in the active transaction."""
    connection.execute(
        "CREATE TABLE IF NOT EXISTS owner_research_revision ("
        "id INTEGER PRIMARY KEY CHECK (id = 1), "
        "rev INTEGER NOT NULL DEFAULT 0)"
    )
    connection.execute(
        "INSERT INTO owner_research_revision (id, rev) VALUES (1, 1) "
        "ON CONFLICT(id) DO UPDATE SET rev = rev + 1"
    )


_same_thread_handoff = threading.local()


@contextmanager
def same_thread_handoff_guard(
    release_and_wait: Callable[[], None],
) -> Generator[None, None, None]:
    """Register a release hook for same-thread re-entrant writes during responder entry."""
    prev = getattr(_same_thread_handoff, "release", None)
    _same_thread_handoff.release = release_and_wait
    try:
        yield
    finally:
        _same_thread_handoff.release = prev


def release_same_thread_handoff() -> None:
    """Release an active responder handoff lock held on behalf of this thread before a write."""
    release = getattr(_same_thread_handoff, "release", None)
    if callable(release):
        _same_thread_handoff.release = None
        release()
