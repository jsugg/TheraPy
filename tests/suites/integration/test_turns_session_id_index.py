"""`session_turns` reads by session through an index, not a table scan.

The 2026-08-22d gate measured `GET /api/sessions/{id}` executing for 5.3 s
inside its worker (`handler_exec_ms=5335.8`, VERIFICATION "FIX-1 PHASE DATA"):
`turns` carried no index on `session_id`, so every per-session read — and
`/api/sessions`'s one-read-per-session summary loop — full-scanned the whole
turns table including text and peaks blobs. The fix is the index; this test is
its invariant: the query plan must be a SEARCH on that index.

Reddening input, stated before the first run (G-8/G-14): dropping the index
must flip the plan to SCAN turns and red the plan assertion BY NAME.
"""

import sqlite3
from pathlib import Path

import pytest

from therapy.memory.store import MemoryStore

INDEX_NAME = "turns_session_id_idx"


@pytest.fixture
def store(tmp_path: Path) -> MemoryStore:
    """A fresh store with two sessions and a few turns."""
    store = MemoryStore(data_dir=tmp_path / "data")
    first = store.create_session()
    second = store.create_session()
    for text in ("uno", "dos", "tres"):
        store.add_turn(first, "user", "voice", "en", text)
    store.add_turn(second, "assistant", "voice", "en", "cuatro")
    return store


def _query_plan(store: MemoryStore, sql: str) -> list[str]:
    with sqlite3.connect(store.data_dir / "therapy-v2.db") as connection:
        rows = connection.execute(f"EXPLAIN QUERY PLAN {sql}", ("x",)).fetchall()
    return [str(row[-1]) for row in rows]


def test_the_schema_creates_the_index_and_recreating_it_is_cheap(
    store: MemoryStore,
) -> None:
    # Positive witness for every absence below: the index exists, by name,
    # after a cold init.
    with sqlite3.connect(store.data_dir / "therapy-v2.db") as connection:
        names = [
            str(row[0])
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'index'"
            )
        ]
    assert INDEX_NAME in names

    # And init runs again against the SAME database without failing (the
    # schema script runs at every cold start; idempotency is load-bearing).
    MemoryStore(data_dir=store.data_dir)


def test_reading_one_sessions_turns_searches_the_index_not_the_table(
    store: MemoryStore,
) -> None:
    """The exact shape of `MemoryStore.session_turns`'s query must be indexed."""
    plan = _query_plan(
        store,
        "SELECT id FROM turns WHERE session_id = ? ORDER BY id ASC",
    )
    search_lines = [line for line in plan if line.startswith("SEARCH")]
    assert any(INDEX_NAME in line for line in search_lines), (
        f"expected a SEARCH using {INDEX_NAME}; plan was {plan!r}"
    )


def test_dropping_the_index_forces_a_scan_or_a_sort(
    store: MemoryStore,
) -> None:
    """Removing the named index loses its ordered lookup, even with another covering index."""
    with sqlite3.connect(store.data_dir / "therapy-v2.db") as connection:
        connection.execute(f"DROP INDEX IF EXISTS {INDEX_NAME}")
        connection.commit()

    plan = _query_plan(
        store,
        "SELECT id FROM turns WHERE session_id = ? ORDER BY id ASC",
    )
    assert not any(INDEX_NAME in line for line in plan)
    assert any(line.startswith("SCAN") or "USE TEMP B-TREE" in line for line in plan), (
        f"plan still had an ordered lookup: {plan!r}"
    )
