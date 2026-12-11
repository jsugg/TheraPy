from __future__ import annotations

import json
import os
import sqlite3
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from threading import Barrier, Event, local
from typing import Any, cast
from uuid import UUID, uuid4, uuid5

import pytest
from test_data_operations import (
    synthetic_proofs,
    verify_model_store,
    verify_model_workers,
)

from therapy import data_operations as operations
from therapy.voice.workers.boot_record import DataDirOwnership, ownership_lock

NONCE = "e1a3a4d4-e74e-47a3-a353-bc876d16a0df"

Enrolled = tuple[operations.DataOperations, DataDirOwnership]


def new_store(root: Path) -> operations.DataOperations:
    return operations.DataOperations(
        root, verify_workers=verify_model_workers, verify_recovery=verify_model_store
    )


@pytest.fixture
def enrolled(tmp_path: Path) -> Iterator[Enrolled]:
    store = new_store(tmp_path)
    owner = DataDirOwnership.take(ownership_lock(tmp_path / "voice-workers.json"))
    assert owner is not None
    try:
        boot = store.initialize(owner, boot_id=str(uuid4()))
        store.transition(boot, phase="OPEN")
        yield store, owner
    finally:
        owner.release()


@pytest.fixture
def reservation(enrolled: Enrolled) -> dict[str, Any]:
    store, _ = enrolled
    state = store.read()
    return {
        "nonce": NONCE,
        "kind": "restore",
        "intent": {
            "installation": state.installation_id,
            "epoch": state.active_epoch,
            "table": None,
            "key": None,
            "incarnation": None,
            "key_column": None,
            "incarnation_column": None,
            "mode": "all",
            "policy": "default-v1",
        },
    }


def issue_reservation(store: operations.DataOperations, **request: Any) -> operations.Receipt:
    issue = getattr(store, "issue_reservation", None)
    assert callable(issue), "Opt-in nonce issuance is missing"
    return cast(operations.Receipt, issue(**request))


def reservation_id(request: dict[str, Any]) -> str:
    return str(uuid5(UUID(request["intent"]["installation"]), "reservation-v1:" + request["nonce"]))


def issued_rows(store: operations.DataOperations) -> tuple[list[Any], list[Any]]:
    with closing(sqlite3.connect(store.db_path)) as reader:
        return (
            reader.execute("SELECT * FROM data_operation_ids ORDER BY id").fetchall(),
            reader.execute("SELECT * FROM data_issued_intents ORDER BY id").fetchall(),
        )


def test_lost_issue_reply_resolves_persisted_request_after_restart(enrolled: Enrolled, reservation: dict[str, Any]) -> None:
    store, owner = enrolled
    request_path = store.root / "reservation-request.json"
    with request_path.open("w") as request_file:
        json.dump(reservation, request_file)
        request_file.flush()
        os.fsync(request_file.fileno())

    issue_reservation(store, **reservation)
    before = issued_rows(store)

    restarted = new_store(store.root)
    restarted.initialize(owner, boot_id=str(uuid4()))
    request = json.loads(request_path.read_text())
    expected_id = reservation_id(request)
    encoded = json.dumps(request["intent"], sort_keys=True, separators=(",", ":"))
    digest = sha256(encoded.encode()).hexdigest()
    assert issue_reservation(restarted, **request) == operations.Receipt(
        expected_id, False, "restore", None, None, False, 0, digest
    )
    assert issued_rows(restarted) == before == (
        [(expected_id, request["intent"]["installation"], "restore", 0, None, None, 0, digest)],
        [(expected_id, encoded)],
    )


def test_retry_after_abandon_returns_not_applied(enrolled: Enrolled, reservation: dict[str, Any]) -> None:
    store, _ = enrolled
    issued = issue_reservation(store, **reservation)
    store.abandon_id(issued.id)
    before = issued_rows(store)

    retry = issue_reservation(store, **reservation)
    assert retry == store.lookup(issued.id)
    assert (retry.id, retry.consumed, retry.outcome, retry.detail_expired) == (
        issued.id, True, "not_applied", True
    )
    assert issued_rows(store) == before
    assert before[1] == []


@pytest.mark.parametrize("outcome", ["complete", "partial"])
def test_retry_after_finish_forget_and_epoch_change(enrolled: Enrolled, reservation: dict[str, Any], outcome: str) -> None:
    store, owner = enrolled
    issued = issue_reservation(store, **reservation)
    unused_request = {**reservation, "nonce": str(uuid4())}
    unused = issue_reservation(store, **unused_request)
    state = store.begin(issued.id, kind="restore", expected=store.read())
    state = store.begin_checking(state)
    state = store.transition(state, phase="DRAINING")
    state = store.transition(state, phase="APPLYING")

    def apply(writer: operations.OwnerWriter) -> operations.OperationBundle:
        retention: dict[str, Any] = {}
        if outcome == "partial":
            retention["example"] = {"class": "non_actionable_partial", "state": "retained"}
        return operations.OperationBundle(external_work={}, accepted_work={}, retention=retention)

    with store._physical_barrier(owner):  # pyright: ignore[reportPrivateUsage]
        state = store.transaction(state, apply)
    state = store.record_recovery(
        state, ownership=owner, worker_proofs=synthetic_proofs(state), external_work={}
    )
    state = store.finish(state, outcome="complete")
    store.forget_details(issued.id)
    before = issued_rows(store)

    restarted = new_store(store.root)
    state = restarted.initialize(owner, boot_id=str(uuid4()))
    assert state.active_epoch == 1
    retry = issue_reservation(restarted, **reservation)
    assert retry == restarted.lookup(issued.id)
    assert (retry.id, retry.outcome, retry.committed_epoch, retry.detail_expired) == (
        issued.id, outcome, 1, True
    )
    assert issue_reservation(restarted, **unused_request) == unused
    with pytest.raises(operations.IntentConflict, match="superseded data epoch"):
        restarted.begin(unused.id, kind="restore", expected=state)
    with pytest.raises(operations.IntentConflict):
        issue_reservation(restarted, **{**reservation, "nonce": str(uuid4())})
    assert issued_rows(restarted) == before


@pytest.mark.parametrize("change", ["kind", "epoch", "intent"])
def test_same_nonce_with_changed_arguments_refuses(enrolled: Enrolled, reservation: dict[str, Any], change: str) -> None:
    store, _ = enrolled
    issued = issue_reservation(store, **reservation)
    before = issued_rows(store)
    changed = {**reservation, "intent": dict(reservation["intent"])}
    if change == "kind":
        changed["kind"] = "export"
    elif change == "epoch":
        changed["intent"]["epoch"] += 1
    else:
        changed["intent"]["policy"] = "restore-v1"

    with pytest.raises(operations.IntentConflict):
        issue_reservation(store, **changed)

    assert issue_reservation(store, **reservation) == issued
    assert issued_rows(store) == before


@pytest.mark.parametrize(
    ("column", "sql_value"),
    [
        ("installation_id", "'broken'"),
        ("kind", "NULL"),
        ("issued_epoch", "'broken'"),
        ("binding_digest", "NULL"),
        ("binding_digest", "CAST(X'FF' AS TEXT)"),
    ],
)
def test_undecodable_permanent_binding_refuses_even_after_abandon(
    enrolled: Enrolled, reservation: dict[str, Any], column: str, sql_value: str
) -> None:
    store, _ = enrolled
    issued = issue_reservation(store, **reservation)
    store.abandon_id(issued.id)
    with closing(sqlite3.connect(store.db_path)) as writer, writer:
        writer.execute(f"UPDATE data_operation_ids SET {column}={sql_value} WHERE id=?", (issued.id,))
    before = store.db_path.read_bytes()

    with pytest.raises(operations.ControlDamaged):
        issue_reservation(store, **reservation)

    assert store.db_path.read_bytes() == before


@pytest.mark.parametrize("invalid", ["nonce", "kind", "intent", "epoch", "installation"])
def test_first_issue_requires_a_canonical_nonce_and_current_displayed_arguments(
    enrolled: Enrolled, reservation: dict[str, Any], invalid: str
) -> None:
    store, _ = enrolled
    if invalid == "nonce":
        reservation["nonce"] = UUID(NONCE).hex
    elif invalid == "kind":
        reservation["kind"] = None
    elif invalid == "intent":
        reservation["intent"] = None
    elif invalid == "epoch":
        reservation["intent"]["epoch"] = True
    else:
        reservation["intent"]["installation"] = str(uuid4())

    with pytest.raises(operations.IntentConflict):
        issue_reservation(store, **reservation)

    assert issued_rows(store) == ([], [])


def traced_writer(store: operations.DataOperations, trace: Callable[[sqlite3.Connection, str], None]) -> None:
    original_connect = store._connect  # pyright: ignore[reportPrivateUsage]

    def connect(*, readonly: bool = False) -> sqlite3.Connection:
        connection = original_connect(readonly=readonly)
        if not readonly:
            connection.set_trace_callback(lambda query: trace(connection, query))
        return connection

    store._connect = connect  # pyright: ignore[reportPrivateUsage]


def test_simultaneous_same_nonce_uses_one_reservation(enrolled: Enrolled, reservation: dict[str, Any]) -> None:
    store, _ = enrolled
    peers = [new_store(store.root), new_store(store.root)]
    ready = Barrier(2)

    def trace(connection: sqlite3.Connection, query: str) -> None:
        if query == "BEGIN IMMEDIATE":
            ready.wait(timeout=10)

    for peer in peers:
        traced_writer(peer, trace)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(issue_reservation, peer, **reservation) for peer in peers]
        responses: list[operations.Receipt] = []
        for future in futures:
            try:
                responses.append(future.result(timeout=15))
            except operations.StorageUnavailable:
                pass

    assert not ready.broken
    original = store.lookup(reservation_id(reservation))
    assert responses
    assert all(response == original for response in responses)
    assert (original.consumed, original.outcome) == (False, None)
    assert all(issue_reservation(peer, **reservation) == original for peer in peers)
    permanent, private = issued_rows(store)
    assert len(permanent) == len(private) == 1


@pytest.mark.parametrize("first", ["retry", "begin"])
def test_same_nonce_retry_serializes_with_begin(enrolled: Enrolled, reservation: dict[str, Any], first: str) -> None:
    store, _ = enrolled
    issued = issue_reservation(store, **reservation)
    expected = store.read()
    retry_store, begin_store = new_store(store.root), new_store(store.root)
    locked, contender = Event(), Event()
    observed: list[bool] = []

    def lock_holder(connection: sqlite3.Connection, query: str) -> None:
        if connection.in_transaction and not locked.is_set():
            locked.set()
            observed.append(contender.wait(timeout=10))

    def waiter(connection: sqlite3.Connection, query: str) -> None:
        if query == "BEGIN IMMEDIATE":
            contender.set()

    traced_writer(retry_store, lock_holder if first == "retry" else waiter)
    traced_writer(begin_store, lock_holder if first == "begin" else waiter)
    calls: dict[str, Callable[[], Any]] = {
        "retry": lambda: issue_reservation(retry_store, **reservation),
        "begin": lambda: begin_store.begin(issued.id, kind="restore", expected=expected),
    }
    second = "begin" if first == "retry" else "retry"
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = {first: pool.submit(calls[first])}
        assert locked.wait(timeout=10)
        futures[second] = pool.submit(calls[second])
        winner = futures[first].result(timeout=15)
        try:
            other = futures[second].result(timeout=15)
        except operations.StorageUnavailable:
            assert second == "retry"
            other = None
        except sqlite3.OperationalError as exc:
            if second != "begin" or exc.sqlite_errorcode != sqlite3.SQLITE_BUSY:
                raise
            other = None

    assert observed == [True]
    retry, begun = (winner, other) if first == "retry" else (other, winner)
    if begun is None:
        begun = calls["begin"]()
    assert begun.operation_id == issued.id
    if retry is not None:
        assert retry.id == issued.id
        assert (retry.consumed, retry.outcome) == (first == "begin", None)
    assert issue_reservation(store, **reservation) == store.lookup(issued.id)
    with pytest.raises(operations.AlreadyConsumed):
        store.begin(issued.id, kind="restore", expected=begun)
    permanent, private = issued_rows(store)
    assert len(permanent) == len(private) == 1

    other = issue_reservation(store, **{**reservation, "nonce": str(uuid4())})
    assert other.id != issued.id
    assert not other.consumed
    with pytest.raises(operations.StateConflict, match="Another operation owns admission"):
        store.begin(other.id, kind="restore", expected=store.read())


def test_nonce_key_is_derived_with_the_writer_transaction_held(
    enrolled: Enrolled, reservation: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    store, _ = enrolled
    current = local()
    observed: list[bool] = []
    derive = operations.uuid5

    def trace(connection: sqlite3.Connection, query: str) -> None:
        if query == "BEGIN IMMEDIATE":
            current.connection = connection

    def observe_derivation(namespace: UUID, name: str) -> UUID:
        connection = getattr(current, "connection", None)
        observed.append(connection is not None and connection.in_transaction)
        return derive(namespace, name)

    traced_writer(store, trace)
    monkeypatch.setattr(operations, "uuid5", observe_derivation)
    expected_id = reservation_id(reservation)
    assert issue_reservation(store, **reservation).id == expected_id
    assert observed == [True]


def test_legacy_default_issue_signature_and_uuid4_are_preserved(enrolled: Enrolled) -> None:
    import inspect

    store, _ = enrolled
    assert list(inspect.signature(store.issue_id).parameters) == ["kind", "intent"]
    first, second = store.issue_id(), store.issue_id()
    assert first != second
    assert UUID(first).version == UUID(second).version == 4
    assert store.lookup(first).kind is store.lookup(second).kind is None
