"""Read the existing owner serializer without starting application services."""

from __future__ import annotations

import json
import shutil
import sqlite3
import stat
import time
from collections.abc import Callable, Generator
from contextlib import closing, contextmanager
from pathlib import Path
from typing import cast
from uuid import uuid4

from therapy.data import DataSovereignty
from therapy.knowledge.schema import SCHEMA_COMPONENT, SCHEMA_VERSION
from therapy.observability.journal import (
    _DDL,  # pyright: ignore[reportPrivateUsage]
    JOURNAL_SCHEMA_VERSION,
)

SOURCE_LIMIT = 64 * 1024**2
JSON_LIMIT = 128 * 1024**2
SOURCE_RESERVE = 12 * 1024**3


class SourceError(RuntimeError):
    pass


def check_source_budget(root: Path) -> None:
    if shutil.disk_usage(root).free < SOURCE_RESERVE:
        raise SourceError("live data filesystem is below the free-space reserve")
    paths = [root / "therapy-v2.db", root / "therapy-v2.db-wal"]
    paths += [
        p
        for name in ("audio", "research/sources")
        for p in (root / name).rglob("*")
        if p.is_file()
    ]
    total = 0
    for path in paths:
        if path.is_symlink():
            raise SourceError("source backup paths must not be symlinks")
        if path.exists():
            total += path.stat().st_size
            if total > SOURCE_LIMIT:
                raise SourceError("source exceeds the bounded export size limit")


def file_state(path: Path) -> tuple[int, int, int, int, int] | None:
    try:
        metadata = path.stat(follow_symlinks=False)
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(metadata.st_mode):
        raise SourceError(
            "SOURCE_UNSAFE_WAL: database and sidecars must be regular files"
        )
    return (
        metadata.st_dev,
        metadata.st_ino,
        metadata.st_size,
        metadata.st_mtime_ns,
        metadata.st_ctime_ns,
    )


def directory_state(path: Path) -> tuple[int, int, int, int]:
    metadata = path.stat()
    return (
        metadata.st_dev,
        metadata.st_ino,
        metadata.st_mtime_ns,
        metadata.st_ctime_ns,
    )


def verify_snapshot_integrity(database: sqlite3.Connection) -> None:
    if database.execute("PRAGMA integrity_check").fetchone() != ("ok",):
        raise SourceError("read snapshot failed integrity check")


def verify_snapshot(
    database: sqlite3.Connection, validate: Callable[[sqlite3.Connection], None]
) -> sqlite3.Connection:
    try:
        validate(database)
    except BaseException:
        database.close()
        raise
    return database


def snapshot(
    path: Path,
    *,
    timeout: float = 5.0,
    validate: Callable[[sqlite3.Connection], None] = verify_snapshot_integrity,
) -> sqlite3.Connection:
    wal = path.with_name(path.name + "-wal")
    shm = path.with_name(path.name + "-shm")
    for _ in range(3):
        directory = directory_state(path.parent)
        main = file_state(path)
        if main is None or not 0 < main[2] <= SOURCE_LIMIT:
            raise SourceError(
                "source database is missing, empty or exceeds its size limit"
            )
        initial_wal, initial_shm = file_state(wal), file_state(shm)
        if initial_wal is not None and main[2] + initial_wal[2] > SOURCE_LIMIT:
            raise SourceError("source database plus WAL exceeds its size limit")
        with path.open("rb") as header:
            wal_mode = header.read(20)[18:20] == b"\x02\x02"
        if not wal_mode:
            if initial_wal is not None or initial_shm is not None:
                raise SourceError(
                    "SOURCE_UNSAFE_WAL: unexpected sidecars for rollback mode"
                )
            return verify_snapshot(
                read_into_memory(path, immutable=False, timeout=timeout), validate
            )
        if initial_wal is not None and initial_shm is not None:
            return verify_snapshot(
                read_into_memory(path, immutable=False, timeout=timeout), validate
            )
        if initial_shm is not None or (initial_wal is not None and initial_wal[2] != 0):
            raise SourceError(
                "SOURCE_UNSAFE_WAL: sidecars require SQLite recovery by the app"
            )
        candidate = read_into_memory(path, immutable=True, timeout=timeout)
        try:
            if (
                file_state(path),
                file_state(wal),
                file_state(shm),
                directory_state(path.parent),
            ) == (main, initial_wal, None, directory):
                return verify_snapshot(candidate, validate)
        except BaseException:
            candidate.close()
            raise
        candidate.close()
    raise SourceError(
        "SOURCE_CHANGED_DURING_SNAPSHOT: three checkpointed reads discarded"
    )


def read_into_memory(
    path: Path, *, immutable: bool, timeout: float
) -> sqlite3.Connection:
    options = "?mode=ro&cache=private" + ("&immutable=1" if immutable else "")
    result = sqlite3.connect(":memory:", uri=True)
    deadline = time.monotonic() + timeout

    def progress(_status: int, _remaining: int, _total: int) -> None:
        if time.monotonic() > deadline:
            raise SourceError("SOURCE_SNAPSHOT_TIMEOUT")

    try:
        with closing(
            sqlite3.connect(
                path.resolve().as_uri() + options,
                uri=True,
                timeout=min(timeout, 0.2),
            )
        ) as source:
            source.execute("PRAGMA query_only=ON")
            source.execute("PRAGMA temp_store=MEMORY")
            source.execute("BEGIN")
            source.execute("SELECT 1 FROM sqlite_schema LIMIT 1").fetchone()
            source.backup(result, pages=128, sleep=0.01, progress=progress)
        result.execute("PRAGMA temp_store=MEMORY")
        return result
    except sqlite3.OperationalError as error:
        result.close()
        if getattr(error, "sqlite_errorname", "").startswith("SQLITE_READONLY"):
            raise SourceError(
                "SOURCE_UNSAFE_WAL: native reader could not open the WAL index read-only"
            ) from error
        if "locked" in str(error) or "busy" in str(error):
            raise SourceError("SOURCE_SNAPSHOT_TIMEOUT") from error
        raise
    except BaseException:
        result.close()
        raise


class _ExportReader(DataSovereignty):
    def __init__(self, data_dir: Path, connection: sqlite3.Connection) -> None:
        self.data_dir = data_dir
        self.db_path = data_dir / "therapy-v2.db"
        self._snapshot = connection
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA query_only=ON")

    @contextmanager
    def _connect(self) -> Generator[sqlite3.Connection, None, None]:
        try:
            yield self._snapshot
        finally:
            self._snapshot.rollback()


def reader_export(root: Path) -> bytes:
    check_source_budget(root)
    generation = (root.stat().st_dev, root.stat().st_ino)
    with closing(snapshot(root / "therapy-v2.db")) as database:
        version = database.execute(
            "SELECT version FROM schema_migrations WHERE component=?",
            (SCHEMA_COMPONENT,),
        ).fetchone()
        if version != (SCHEMA_VERSION,):
            raise SourceError("uninitialized or incompatible owner schema")
        reader = _ExportReader(root, database)
        payload = reader.export_json()
        if len(payload) > JSON_LIMIT:
            raise SourceError(
                "logical export exceeds the bounded HTTP-compatible size limit"
            )
        decoded = cast(dict[str, object], json.loads(payload))
        try:
            # Use the shipped restore validator, without any startup constructor.
            reader._validate_snapshot(decoded)  # pyright: ignore[reportPrivateUsage]
        except (ValueError, sqlite3.Error) as error:
            raise SourceError(
                "export is not eligible for the shipped restore limits"
            ) from error
        if (root.stat().st_dev, root.stat().st_ino) != generation:
            raise SourceError("SOURCE_REPLACED during export")
        return payload


JOURNAL_FAILURES = {
    "JOURNAL_SCHEMA_INVALID": "incompatible diagnostics journal schema",
    "JOURNAL_INTEGRITY_FAILED": "diagnostics journal failed its integrity check",
    "JOURNAL_EMPTY": "diagnostics journal file is empty",
}


def journal_schema(
    database: sqlite3.Connection,
) -> dict[str, dict[str, tuple[str, int, int]]]:
    tables: list[str] = [
        row[0]
        for row in database.execute(
            "SELECT name FROM sqlite_schema WHERE type='table' AND name NOT GLOB 'sqlite_*'"
        )
    ]
    return {
        table: {
            name: (kind.upper(), not_null, hidden)
            for name, kind, not_null, hidden in database.execute(
                'SELECT name, type, "notnull", hidden FROM pragma_table_xinfo(?)',
                (table,),
            )
        }
        for table in tables
    }


def validate_journal(database: sqlite3.Connection) -> None:
    try:
        actual = journal_schema(database)
        with closing(sqlite3.connect(":memory:")) as template:
            template.executescript(_DDL)
            account_column = "account_id" in actual.get("interactions", {})
            if account_column:
                template.executescript(
                    "ALTER TABLE interactions ADD COLUMN account_id TEXT NULL;"
                    "CREATE TABLE erased_accounts (account_id TEXT PRIMARY KEY);"
                )
            expected = journal_schema(template)
        if actual != expected:
            raise SourceError(
                "JOURNAL_SCHEMA_INVALID: unsupported diagnostics journal tables or columns"
            )
        version = database.execute(
            "SELECT value FROM journal_metadata WHERE key='schema_version'"
        ).fetchone()
        if version != (str(JOURNAL_SCHEMA_VERSION),):
            raise SourceError(
                "JOURNAL_SCHEMA_INVALID: incompatible diagnostics journal version"
            )
        if database.execute("PRAGMA integrity_check").fetchone() != ("ok",):
            raise SourceError(
                "JOURNAL_INTEGRITY_FAILED: diagnostics journal failed its integrity check"
            )
    except sqlite3.Error as error:
        raise SourceError(
            "JOURNAL_INTEGRITY_FAILED: unreadable diagnostics journal"
        ) from error


def require_nonempty_journal(size: int) -> None:
    if size == 0:
        raise SourceError("JOURNAL_EMPTY: diagnostics journal file is empty")


def journal_bytes(path: Path) -> bytes:
    try:
        if (metadata := file_state(path)) is not None:
            require_nonempty_journal(metadata[2])
        with closing(snapshot(path, validate=validate_journal)) as database:
            uri = "file:therapy-journal-" + uuid4().hex + "?mode=memory&cache=shared"
            with closing(sqlite3.connect(uri, uri=True)) as portable:
                portable.execute("PRAGMA temp_store=MEMORY")
                database.execute("VACUUM INTO ?", (uri,))
                validate_journal(portable)
                return portable.serialize()
    except sqlite3.Error as error:
        raise SourceError(
            "JOURNAL_INTEGRITY_FAILED: unreadable diagnostics journal"
        ) from error
