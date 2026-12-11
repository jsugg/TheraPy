"""The owner's erase answers success only when the erased words are gone from disk.

A connection that holds a read transaction on the product database keeps the
write-ahead log from being truncated, so the erased words stay in its frames.
The erase then answers "partial", and asking again once the reader has let go
finishes it.
"""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path

import httpx
import pytest

from tests.utils.disk_bytes import files_under
from tests.utils.type_contracts import HttpTestClient
from therapy.database import DATABASE_NAME
from therapy.knowledge.user_model import UserModel
from therapy.memory import MemoryStore
from therapy.memory.finalizer import finalization_pending

pytestmark = pytest.mark.integration

_MARKER = "ERASEDWORDSQX"
_PARTIAL = {
    "detail": "The erase is partial: some erased words may still be on disk. Try again.",
    "erase": "partial",
}


def _erase(client: HttpTestClient) -> httpx.Response:
    return client.request(
        "DELETE", "/api/data", json={"confirmation": "DELETE EVERYTHING"}
    )


def _files_holding_the_marker(data_dir: Path) -> list[str]:
    return sorted(
        str(path.relative_to(data_dir))
        for path, data in files_under(data_dir).items()
        if _MARKER.encode() in data
    )


def _words_on_disk(data_dir: Path) -> None:
    store = MemoryStore(data_dir)
    session = store.create_session()
    store.add_turn(session, "user", "text", "en", f"{_MARKER} said " * 50)
    UserModel(data_dir).add_user_statement("pattern", f"{_MARKER} pattern.")
    deadline = time.monotonic() + 30
    while finalization_pending() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert f"{DATABASE_NAME}-wal" in _files_holding_the_marker(data_dir)


def test_an_erase_with_no_reader_leaves_no_erased_word_on_disk(
    data_dir: Path, client: HttpTestClient
) -> None:
    _words_on_disk(data_dir)

    response = _erase(client)

    assert (response.status_code, response.json()) == (200, {"deleted": True})
    assert _files_holding_the_marker(data_dir) == []


def test_an_erase_a_reader_holds_back_answers_partial_until_it_is_asked_again(
    data_dir: Path, client: HttpTestClient
) -> None:
    _words_on_disk(data_dir)
    reader = sqlite3.connect(data_dir / DATABASE_NAME)
    try:
        reader.execute("BEGIN")
        reader.execute("SELECT count(*) FROM turns").fetchone()

        held_back = _erase(client)

        assert (held_back.status_code, held_back.json()) == (503, _PARTIAL)
        assert _files_holding_the_marker(data_dir) != []
    finally:
        reader.close()
    assert _files_holding_the_marker(data_dir) != []

    again = _erase(client)

    assert (again.status_code, again.json()) == (200, {"deleted": True})
    assert _files_holding_the_marker(data_dir) == []
