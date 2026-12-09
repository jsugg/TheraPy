from __future__ import annotations

import sqlite3
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from pathlib import Path
from threading import Barrier
from typing import Any, cast
from uuid import uuid4

import pytest

from therapy import data_operations as ops
from therapy.voice.workers.boot_record import DataDirOwnership, ownership_lock


@contextmanager
def reservation_store(
    root: Path, encoding: str = "UTF-8"
) -> Generator[tuple[ops.DataOperations, dict[str, Any]]]:
    root.mkdir()
    store = ops.DataOperations(root)
    with closing(sqlite3.connect(store.db_path, isolation_level=None)) as sql:
        sql.execute(f"PRAGMA encoding='{encoding}'")
        sql.execute("CREATE TABLE encoding_probe (id INTEGER)")
        sql.execute("DROP TABLE encoding_probe")
        assert sql.execute("PRAGMA encoding").fetchone()[0] == encoding
    owner = DataDirOwnership.take(ownership_lock(root / "voice-workers.json"))
    assert owner is not None
    try:
        state = store.transition(store.initialize(owner, boot_id=str(uuid4())), phase="OPEN")
        request: dict[str, Any] = dict(
            nonce=str(uuid4()),
            kind="restore",
            intent=dict(
                installation=state.installation_id, epoch=state.active_epoch,
                table=None, key=None, incarnation=None, key_column=None,
                incarnation_column=None, mode="all", policy="default-v1",
            ),
        )
        yield store, request
    finally:
        owner.release()


@pytest.mark.parametrize("encoding", ["UTF-8", "UTF-16le", "UTF-16be"])
def test_nonce_retry_preserves_sqlite_text_in_each_database_encoding(tmp_path: Path, encoding: str) -> None:
    with reservation_store(tmp_path / "root", encoding) as (store, request):
        with closing(sqlite3.connect(store.db_path)) as sql:
            assert sql.execute("PRAGMA encoding").fetchone()[0] == encoding
        issued = store.issue_reservation(**request)
        assert store.issue_reservation(**request) == issued == store.lookup(issued.id)
        with pytest.raises(ops.IntentConflict):
            store.issue_reservation(**cast(dict[str, Any], {**request, "kind": "export"}))
        assert store.issue_reservation(**request) == issued
        store.check_integrity()


def test_nonce_refuses_undecodable_epoch_without_changing_database(tmp_path: Path) -> None:
    with reservation_store(tmp_path / "root") as (store, request):
        issued = store.issue_reservation(**request)
        store.abandon_id(issued.id)
        with closing(sqlite3.connect(store.db_path)) as sql, sql:
            sql.execute("UPDATE data_operation_ids SET issued_epoch=CAST(X'FF' AS TEXT)")
        before = store.db_path.read_bytes()

        with pytest.raises(ops.ControlDamaged, match="Undecodable permanent reservation binding") as refused:
            store.issue_reservation(**request)

        assert not isinstance(refused.value.__cause__, sqlite3.OperationalError)
        assert store.db_path.read_bytes() == before


def test_nonce_reports_busy_for_a_separately_held_writer(tmp_path: Path) -> None:
    with reservation_store(tmp_path / "root") as (store, request):
        before = store.db_path.read_bytes()
        with closing(sqlite3.connect(store.db_path, isolation_level=None)) as writer:
            writer.execute("BEGIN IMMEDIATE")
            with pytest.raises(ops.StorageUnavailable, match="busy"):
                store.issue_reservation(**request)
        assert store.db_path.read_bytes() == before
        original = store.issue_reservation(**request)
        assert store.issue_reservation(**request) == original


@pytest.mark.parametrize("callers", [2, 8, 32])
@pytest.mark.parametrize("trial", range(20))
def test_stock_timeout_burst_resolves_all_resends(tmp_path: Path, callers: int, trial: int) -> None:
    count = min(4, callers)
    barrier = Barrier(count)

    with reservation_store(tmp_path / f"trial-{trial}") as (store, request):
        def submit(index: int) -> ops.Receipt | ops.StorageUnavailable:
            peer = ops.DataOperations(store.root)
            if index < count:
                barrier.wait(timeout=10)
            try:
                return peer.issue_reservation(**request)
            except ops.StorageUnavailable as exc:
                return exc

        with ThreadPoolExecutor(max_workers=count) as pool:
            results = list(pool.map(submit, range(callers)))

        confirmed = store.issue_reservation(**request)
        for result in results:
            if isinstance(result, ops.Receipt):
                assert result == confirmed
            assert store.issue_reservation(**request) == confirmed

        with closing(sqlite3.connect(store.db_path)) as reader:
            assert reader.execute("SELECT id FROM data_operation_ids").fetchall() == [(confirmed.id,)]
            assert reader.execute("SELECT id FROM data_issued_intents").fetchall() == [(confirmed.id,)]
            assert reader.execute("SELECT id FROM data_operations").fetchall() == []
        print(f"N={callers} trial={trial} receipts={sum(isinstance(r, ops.Receipt) for r in results)}")


def sqlite_varint(data: bytearray, offset: int) -> tuple[int, int]:
    value = 0
    for index in range(offset, offset + 8):
        byte = data[index]
        value = (value << 7) | (byte & 127)
        if byte < 128:
            return value, index + 1
    raise AssertionError("Unexpected large varint in the receipt fixture")


def store_odd_length_utf16_text(path: Path, column: str, ordinal: int, encoding: str) -> None:
    # The SQL BLOB-to-TEXT cast can discard the odd byte before storage.
    # Write it as BLOB and change the record's serial type to TEXT in place.
    with closing(sqlite3.connect(path)) as writer, writer:
        text = writer.execute(f"SELECT {column} FROM data_operation_ids").fetchone()[0]
        raw = text.encode(encoding) + b"\xff"
        writer.execute(f"UPDATE data_operation_ids SET {column}=?", (raw,))
        page_number = writer.execute(
            "SELECT rootpage FROM sqlite_schema WHERE name='data_operation_ids'"
        ).fetchone()[0]
        page_size = writer.execute("PRAGMA page_size").fetchone()[0]

    record = bytearray(path.read_bytes())
    page = (page_number - 1) * page_size
    assert record[page] == 13
    assert int.from_bytes(record[page + 3:page + 5], "big") == 1
    offset = page + int.from_bytes(record[page + 8:page + 10], "big")
    for _ in range(3 + ordinal):  # Payload size, rowid, header size, earlier serial types.
        _, offset = sqlite_varint(record, offset)
    serial_type, end = sqlite_varint(record, offset)
    assert serial_type == 12 + 2 * len(raw)
    record[end - 1] += 1
    path.write_bytes(record)

    with closing(sqlite3.connect(path)) as reader:
        row = reader.execute(
            f"SELECT typeof({column}), CAST({column} AS BLOB) FROM data_operation_ids"
        ).fetchone()
        assert row == ("text", raw)


@pytest.mark.parametrize("encoding", ["UTF-16le", "UTF-16be"])
@pytest.mark.parametrize(("column", "ordinal"), [("kind", 2), ("installation_id", 1), ("binding_digest", 7)])
def test_nonce_refuses_odd_length_utf16_binding_without_writing(
    tmp_path: Path, encoding: str, column: str, ordinal: int
) -> None:
    with reservation_store(tmp_path / "root", encoding) as (store, request):
        issued = store.issue_reservation(**request)
        store.abandon_id(issued.id)
        store_odd_length_utf16_text(store.db_path, column, ordinal, encoding)
        before = store.db_path.read_bytes()

        with pytest.raises(ops.ControlDamaged, match="Undecodable permanent reservation binding"):
            store.issue_reservation(**request)

        assert store.db_path.read_bytes() == before


@pytest.mark.parametrize("encoding", ["UTF-8", "UTF-16le", "UTF-16be"])
def test_nonce_rejects_decodable_non_ascii_kind_without_writing(tmp_path: Path, encoding: str) -> None:
    with reservation_store(tmp_path / "root", encoding) as (store, request):
        issued = store.issue_reservation(**request)
        store.abandon_id(issued.id)
        with closing(sqlite3.connect(store.db_path)) as writer, writer:
            writer.execute("UPDATE data_operation_ids SET kind=?", ("restoré",))
        before = store.db_path.read_bytes()

        with pytest.raises(ops.ControlDamaged, match="Undecodable permanent reservation binding") as refused:
            store.issue_reservation(**request)

        assert refused.value.__cause__ is None
        assert store.db_path.read_bytes() == before
