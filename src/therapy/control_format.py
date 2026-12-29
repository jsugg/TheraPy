"""Read-only compatibility checks for dormant data-control formats."""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from typing import NamedTuple, cast

from therapy import root_publication

FORMAT_MARKER = ".data-control-format.json"
SUPPORTED_CONTROL_FORMAT = 0


class ControlFormatError(RuntimeError):
    pass


class ControlFormatUnavailable(RuntimeError):
    pass


class ControlFormatBusy(ControlFormatUnavailable):
    pass


def check_compatibility(root: Path | None = None, *, supported: int = SUPPORTED_CONTROL_FORMAT) -> int:
    directory = root if root is not None else Path(os.environ.get("THERAPY_DATA_DIR", "./data"))
    try:
        root_publication.require_admission(directory)
    except (OSError, root_publication.PublicationConflict) as exc:
        raise ControlFormatError(str(exc)) from exc
    marker = directory / FORMAT_MARKER
    try:
        with marker.open("rb") as source:
            raw = source.read(4097)
    except FileNotFoundError:
        if marker.is_symlink():
            raise ControlFormatError("Unreadable data control format marker") from None
        version = _database_format(directory)
        if version > supported:
            raise ControlFormatError(f"Data control format {version} requires a newer executable") from None
        return version
    except OSError as exc:
        raise ControlFormatError("Unreadable data control format marker") from exc
    try:
        value = json.loads(raw) if len(raw) <= 4096 else None
        version = cast(dict[str, object], value).get("format_version") if isinstance(value, dict) else None
        if type(version) is not int or version <= 0:
            raise ValueError
    except (ValueError, UnicodeError) as exc:
        raise ControlFormatError("Invalid data control format marker") from exc
    database_version = _database_format(directory)
    if database_version and database_version != version:
        raise ControlFormatError("Conflicting data control format markers")
    if version > supported:
        raise ControlFormatError(f"Data control format {version} requires a newer executable")
    return version


def supported_memory_version(version: int) -> bool:
    from therapy.memory.store import (
        _SCHEMA_VERSION,  # pyright: ignore[reportPrivateUsage]
    )

    return 0 <= version <= _SCHEMA_VERSION


class StoreVersions(NamedTuple):
    memory: int | None
    knowledge: int | None


def check_store_versions(
    reader: sqlite3.Connection, tables: set[str], target: StoreVersions | None = None,
) -> None:
    from therapy.knowledge.schema import SCHEMA_COMPONENT, SCHEMA_VERSION

    version = reader.execute("PRAGMA user_version").fetchone()[0]
    if not supported_memory_version(version):
        raise ControlFormatError(f"Unsupported memory schema version {version}")
    knowledge = 0
    if "schema_migrations" in tables:
        row = reader.execute(
            "SELECT version FROM schema_migrations WHERE component=?", (SCHEMA_COMPONENT,)
        ).fetchone()
        if row is not None and (type(row[0]) is not int or not 0 <= row[0] <= SCHEMA_VERSION):
            raise ControlFormatError(f"Unsupported knowledge schema version {row[0]}")
        if row is not None:
            knowledge = row[0]
    if target is not None:
        for name, stored, limit in (("memory", version, target.memory), ("knowledge", knowledge, target.knowledge)):
            if type(limit) is not int or limit < 0:
                raise ControlFormatError(f"Missing or invalid target {name} schema limit")
            if stored > limit:
                raise ControlFormatError(f"Target supports {name} schema up to {limit}, found {stored}")


def launch_rollback(
    root: Path, command: list[str], *, executable_format: int | None,
    target_memory_version: int | None = None, target_knowledge_version: int | None = None,
    active_root: Path | None = None, executable_revision: str | None = None,
    supported_writer_revisions: frozenset[str] = frozenset(),
    extension_checks: tuple[Callable[[Path], None], ...] = (),
) -> int:
    if active_root is not None and root.resolve() != active_root.resolve():
        raise ControlFormatError("Rollback requires the canonical active root")
    version = check_compatibility(root, supported=0 if executable_format is None else executable_format)
    if version and (active_root is None or executable_revision not in supported_writer_revisions):
        raise ControlFormatError("Rollback writer revision is below or unverified for the supported floor")
    from therapy.server.supervision import check_read_only_compatibility

    result = check_read_only_compatibility(
        root, supported=0 if executable_format is None else executable_format,
        target=StoreVersions(target_memory_version, target_knowledge_version),
        extension_checks=extension_checks,
    )
    if not result.compatible:
        raise ControlFormatError(f"Rollback incompatible: {result.details}")
    return subprocess.call(command)


def existing_store_path(directory: Path) -> Path:
    from therapy.database import LEGACY_DATABASE_NAME, database_path

    active = database_path(directory)
    return active if active.exists() else directory / LEGACY_DATABASE_NAME


def read_only_probe[T](path: Path, probe: Callable[[sqlite3.Connection], T], *, timeout: float = 2.0) -> T:
    active = path.resolve()
    uri = f"{active.as_uri()}?mode=ro"
    wal = active.with_name(active.name + "-wal")
    # Even mode=ro creates sidecars on a closed WAL store. Never ignore a live WAL.
    if not wal.exists() and _header(active)[18:20] == b"\x02\x02":
        with closing(sqlite3.connect(uri + "&immutable=1", uri=True, timeout=timeout)) as reader:
            result = probe(reader)
        if not wal.exists():
            return result
    with closing(sqlite3.connect(uri, uri=True, timeout=timeout)) as reader:
        return probe(reader)


def _database_format(directory: Path) -> int:
    from therapy.database import sqlite_contention, sqlite_timeout

    active = existing_store_path(directory)
    if not active.exists():
        return 0
    try:
        return read_only_probe(active, _read_database_format, timeout=sqlite_timeout(30.0))
    except sqlite3.Error as exc:
        if sqlite_contention(exc):
            raise ControlFormatBusy("Data control format check is temporarily busy") from exc
        raise ControlFormatError("Unreadable data control format migration record") from exc


def _header(active: Path) -> bytes:
    # Closing any descriptor on the database drops every SQLite lock this process
    # holds on it, so another process reads the header.
    try:
        return subprocess.run(["head", "-c", "20", "--", str(active)], capture_output=True, check=True, timeout=30.0).stdout
    except (OSError, subprocess.SubprocessError) as exc:
        raise ControlFormatUnavailable("Data control format header is unreadable") from exc


def _read_database_format(reader: sqlite3.Connection) -> int:
    names = {row[0] for row in reader.execute("SELECT name FROM sqlite_schema WHERE type='table'")}
    check_store_versions(reader, names)
    if "schema_migrations" not in names:
        if "data_control" in names:
            raise ControlFormatError("Missing data control format migration record")
        return 0
    row = reader.execute("SELECT version FROM schema_migrations WHERE component='data_control'").fetchone()
    if row is None:
        if "data_control" in names:
            raise ControlFormatError("Missing data control format migration record")
        return 0
    if type(row[0]) is not int or row[0] <= 0:
        raise ControlFormatError("Invalid data control format migration record")
    return row[0]
