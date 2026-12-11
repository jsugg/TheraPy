"""A thread's cached connection outlives a schema change made on another one.

A process that first opens the user model on a new database changes the schema
under every connection already open. With foreign keys on, the first statement
such a connection runs being `DELETE FROM sessions` fails with `no such table:
sessions`, for a table that exists. Reading first brings the connection up to date.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from therapy.knowledge.user_model import UserModel
from therapy.memory.store import MemoryStore

pytestmark = [pytest.mark.integration]


def test_an_empty_session_is_deleted_after_the_schema_moved(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    session_id = store.create_session()
    with ThreadPoolExecutor(max_workers=1) as thread:
        lease_g = thread.submit(store.session_lease, session_id).result()
        UserModel(tmp_path)

        deleted = thread.submit(
            store.delete_session_if_empty, session_id, lease_g=lease_g
        ).result()

    assert deleted
    assert store.session_lease(session_id) == 0


def test_a_session_is_deleted_after_the_schema_moved(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    session_id = store.create_session()
    with ThreadPoolExecutor(max_workers=1) as thread:
        thread.submit(store.session_lease, session_id).result()
        UserModel(tmp_path)

        thread.submit(store.delete_session, session_id).result()

    assert store.session_lease(session_id) == 0


def test_everything_is_deleted_after_the_schema_moved(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    session_id = store.create_session()
    store.add_turn(session_id, "user", "voice", "en", "i had a long day")
    store.accept_voice_intake(session_id, "turn-1", b"\x01\x00" * 8, 16_000)
    with ThreadPoolExecutor(max_workers=1) as thread:
        thread.submit(store.session_lease, session_id).result()
        UserModel(tmp_path)

        thread.submit(store.delete_all).result()

    assert not store.has_session(session_id)
    assert store.voice_intake("turn-1") is None
