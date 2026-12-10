"""What a data root holds, to show another account's work wrote none of it."""

from __future__ import annotations

import hashlib
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from therapy.accounts.catalog import CATALOG_DIRECTORY
from therapy.database import database_path

_SQLITE_SIDE_FILES = ("-wal", "-shm", "-journal")


@dataclass(frozen=True)
class RootState:
    rows: tuple[str, ...]
    files: tuple[tuple[str, str], ...]


def root_state(root: Path) -> RootState:
    """Every row of the root's database and every other file's content.

    The accounts catalog and the invited accounts' roots under it are not the
    owner's data. The database is compared row by row, since its file and side
    files change on a read under WAL.
    """
    database = database_path(root)
    rows: tuple[str, ...] = ()
    if database.exists():
        with sqlite3.connect(database) as connection:
            rows = tuple(connection.iterdump())
    catalog = root / CATALOG_DIRECTORY
    files = tuple(
        sorted(
            (str(path.relative_to(root)), hashlib.sha256(path.read_bytes()).hexdigest())
            for path in root.rglob("*")
            if path.is_file()
            and not path.is_relative_to(catalog)
            and path != database
            and not path.name.endswith(_SQLITE_SIDE_FILES)
        )
    )
    return RootState(rows, files)
