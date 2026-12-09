"""An existing database gains `sessions.lease_g` without its search index being rebuilt.

C2 §6.1 (G7). The lease column is added the way every later column was, under a
`PRAGMA table_info` check. `_SCHEMA_VERSION` is not the way to add it: that
version decides whether the full-text index is rebuilt, and a rebuild over every
conversation the owner has had is a startup cost paid for a column search never
reads.
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

from therapy.memory import MemoryStore

#: A turn id no conversation has: the index entry under it has no content row.
_ORPHAN_ROWID = 987_654_321


def test_an_old_database_gains_the_lease_column_and_keeps_its_search_index(
    tmp_path: Path,
) -> None:
    """A database from before leases: no `lease_g`, its search index already built.

    The index is given one entry no rebuild would keep, for a turn the content
    table does not hold; FTS5 rebuilds from the content table, so a rebuild is
    seen as that entry gone. `user_version` is put back to what such a database
    carries: left as this build stamped it, a bump of that version, the very
    thing this test is here to catch, would find nothing older to rebuild.
    """
    MemoryStore(tmp_path)
    database = tmp_path / "therapy-v2.db"
    with closing(sqlite3.connect(database)) as connection, connection:
        connection.execute("ALTER TABLE sessions DROP COLUMN lease_g")
        connection.execute("PRAGMA user_version = 1")
        connection.execute(
            "INSERT INTO turn_search(rowid, text) VALUES (?, 'orphaned')",
            (_ORPHAN_ROWID,),
        )

    MemoryStore(tmp_path)

    with closing(sqlite3.connect(database)) as connection:
        columns = {
            str(row[1]) for row in connection.execute("PRAGMA table_info(sessions)")
        }
        kept = connection.execute(
            "SELECT count(*) FROM turn_search_docsize WHERE id = ?", (_ORPHAN_ROWID,)
        ).fetchone()
    assert kept is not None
    print(f"[g7] lease_column={'lease_g' in columns} orphan_kept={kept[0]}")
    assert ("lease_g" in columns, kept[0]) == (True, 1)
