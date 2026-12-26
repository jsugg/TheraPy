"""A deleted conversation stays deleted.

An unused conversation id opens as itself, so a page that kept a recording for
a conversation the server never stored still has somewhere to send it. A
deleted conversation's id is not unused: the server keeps a fence (the id, no
content) and never opens that id again, never accepts a turn addressed to it,
and says it was deleted when asked for it. Erasing all data clears the fences;
export carries them. A restore is the owner returning to a point in time: it
installs the archive's rows and fences exactly, so a conversation deleted after
the backup comes back, but an archive that keeps a row under its own fence is
refused.

Deleting a conversation detaches its delivered insights while preserving their
state and receipts. They cannot be answered under the deleted id or repeated
in another conversation.
"""

from __future__ import annotations

import sqlite3
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import cast

import pytest

from tests.suites.integration.test_offer_api import FakeVoiceGateway
from tests.utils.type_contracts import HttpTestClient
from therapy.data import DataSovereignty
from therapy.knowledge import insight
from therapy.knowledge.user_model import UserModel
from therapy.memory import MemoryStore
from therapy.memory import store as memory_store
from therapy.server import app as app_module

MODES = ["keep_knowledge", "remove_derived"]


@pytest.fixture(autouse=True)
def released_warming_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(app_module, "_prewarm_done", True)


@pytest.fixture
def gateway_client(
    client: HttpTestClient,
) -> Iterator[tuple[HttpTestClient, FakeVoiceGateway]]:
    gateway = FakeVoiceGateway()
    app_module.app.dependency_overrides[app_module.get_voice_gateway] = lambda: gateway
    try:
        yield client, gateway
    finally:
        app_module.app.dependency_overrides.clear()


def _a_deleted_conversation(
    client: HttpTestClient, store: MemoryStore, mode: str = "keep_knowledge"
) -> str:
    session_id = store.create_session()
    store.add_turn(session_id, "user", "text", "en", "Something I said there")
    response = client.delete(f"/api/sessions/{session_id}?mode={mode}")
    assert response.status_code == 200
    assert not store.has_session(session_id)
    return session_id


def _offer(client: HttpTestClient, session_id: str) -> dict[str, object]:
    response = client.post(
        f"/api/offer?session={session_id}&persona=nico",
        json={"sdp": "offer-sdp", "type": "offer"},
    )
    assert response.status_code == 200
    return response.json()


@pytest.mark.parametrize("mode", MODES)
def test_a_deleted_conversation_is_never_opened_again(
    mode: str,
    data_dir: Path,
    gateway_client: tuple[HttpTestClient, FakeVoiceGateway],
) -> None:
    client, gateway = gateway_client
    store = MemoryStore(data_dir)
    session_id = _a_deleted_conversation(client, store, mode)

    payload = _offer(client, session_id)

    assert payload["session_id"] is None, (
        "the offer opened a deleted conversation's id again"
    )
    target = gateway.calls[0][1]
    assert (target.session_id, target.new_session) == (None, True)
    assert target.materialization_capability is None


def test_a_deleted_conversation_says_so_and_an_unused_one_does_not(
    data_dir: Path, client: HttpTestClient
) -> None:
    store = MemoryStore(data_dir)
    deleted = _a_deleted_conversation(client, store)

    gone = client.get(f"/api/sessions/{deleted}")
    unused = client.get(f"/api/sessions/{uuid.uuid4().hex}")

    assert gone.status_code == 404
    assert gone.json() == {"detail": "Session deleted"}
    assert unused.status_code == 404
    assert unused.json() == {"detail": "Session not found"}


def test_a_turn_addressed_to_a_deleted_conversation_is_refused(
    data_dir: Path, client: HttpTestClient
) -> None:
    """The audio another device kept for it does not bring the conversation back."""
    store = MemoryStore(data_dir)
    session_id = store.create_session()
    store.accept_voice_intake(session_id, "turn-before", b"\x01\x00" * 160, 16000)
    assert client.delete(f"/api/sessions/{session_id}").status_code == 200

    for turn_id in ("turn-before", "turn-after"):
        with pytest.raises(memory_store.SessionDeletedError):
            store.accept_voice_intake(session_id, turn_id, b"\x01\x00" * 160, 16000)

    assert not store.has_session(session_id)
    assert store.session_voice_intakes(session_id) == []


def test_a_deleted_conversation_is_not_materialized_again(
    data_dir: Path, client: HttpTestClient
) -> None:
    """The live pipeline's own path to a row, `ensure_session`, refuses a fenced id
    as the intake does: a worker still holding the id cannot bring it back."""
    store = MemoryStore(data_dir)
    session_id = _a_deleted_conversation(client, store)

    with pytest.raises(memory_store.SessionDeletedError):
        store.ensure_session(session_id, persona="nico")

    assert not store.has_session(session_id)


def test_an_empty_conversation_the_finalizer_discards_was_not_deleted(
    data_dir: Path,
) -> None:
    """Discarding an empty row is not the owner deleting a conversation. A page can
    still hold a recording for that id that never reached the server, so the id
    stays unused, not fenced, and the recording can still land under it."""
    store = MemoryStore(data_dir)
    session_id = store.create_session()
    assert store.delete_session_if_empty(session_id)

    assert not store.session_deleted(session_id)
    store.accept_voice_intake(session_id, "kept-turn", b"\x01\x00" * 160, 16000)
    assert store.has_session(session_id)


def test_erasing_everything_clears_the_fences(
    data_dir: Path, gateway_client: tuple[HttpTestClient, FakeVoiceGateway]
) -> None:
    client, _ = gateway_client
    service = DataSovereignty(data_dir)
    session_id = _a_deleted_conversation(client, service.store)

    service.delete_all()

    assert not service.store.session_deleted(session_id)
    assert _offer(client, session_id)["session_id"] == session_id


def test_export_and_restore_carry_the_fences(
    tmp_path: Path, data_dir: Path, client: HttpTestClient
) -> None:
    service = DataSovereignty(data_dir)
    session_id = _a_deleted_conversation(client, service.store)
    snapshot = service.export_snapshot()

    elsewhere = DataSovereignty(tmp_path / "elsewhere")
    elsewhere.restore_snapshot(snapshot)
    assert elsewhere.store.session_deleted(session_id)

    service.restore_snapshot(snapshot)
    assert service.store.session_deleted(session_id)


def test_a_snapshot_from_before_fences_restores_with_none(
    tmp_path: Path, data_dir: Path, client: HttpTestClient
) -> None:
    service = DataSovereignty(data_dir)
    session_id = _a_deleted_conversation(client, service.store)
    snapshot = service.export_snapshot()
    tables = snapshot["tables"]
    assert isinstance(tables, dict)
    del tables["session_deletions"]

    service.restore_snapshot(snapshot)

    assert not service.store.session_deleted(session_id)


def test_restoring_a_backup_from_before_a_deletion_brings_the_conversation_back(
    data_dir: Path, client: HttpTestClient
) -> None:
    """The lead's ruling: the owner chose that backup, so its state is restored
    exactly, with no fence the backup did not hold."""
    service = DataSovereignty(data_dir)
    session_id = service.store.create_session()
    service.store.add_turn(session_id, "user", "text", "en", "Stored before deletion")
    backup = service.export_snapshot()
    assert client.delete(f"/api/sessions/{session_id}").status_code == 200

    service.restore_snapshot(backup)

    assert service.store.has_session(session_id)
    assert not service.store.session_deleted(session_id)


def test_a_snapshot_that_keeps_a_row_under_its_own_fence_is_refused(
    data_dir: Path,
) -> None:
    service = DataSovereignty(data_dir)
    session_id = service.store.create_session()
    snapshot = service.export_snapshot()
    tables = snapshot["tables"]
    assert isinstance(tables, dict)
    cast(dict[str, list[dict[str, object]]], tables)["session_deletions"].append({"id": session_id})

    with pytest.raises(ValueError, match="deleted"):
        service.restore_snapshot(snapshot)

    assert service.store.has_session(session_id)
    assert not service.store.session_deleted(session_id)


def test_a_replay_for_an_id_fenced_in_the_restored_state_is_refused(
    tmp_path: Path, data_dir: Path, client: HttpTestClient
) -> None:
    """Restored over a state where X is live, an archive in which X was deleted
    leaves X deleted: audio another device kept for X does not bring it back."""
    service = DataSovereignty(data_dir)
    session_id = service.store.create_session()
    service.store.add_turn(session_id, "user", "text", "en", "Something I said there")
    live = service.export_snapshot()
    assert client.delete(f"/api/sessions/{session_id}").status_code == 200
    deleted = service.export_snapshot()
    service.restore_snapshot(live)
    assert service.store.has_session(session_id)

    service.restore_snapshot(deleted)

    with pytest.raises(memory_store.SessionDeletedError):
        service.store.accept_voice_intake(session_id, "kept", b"\x01\x00" * 160, 16000)
    assert not service.store.has_session(session_id)


def test_the_fence_wins_when_a_row_and_its_fence_both_exist(
    data_dir: Path, gateway_client: tuple[HttpTestClient, FakeVoiceGateway]
) -> None:
    client, gateway = gateway_client
    store = MemoryStore(data_dir)
    session_id = store.create_session()
    with sqlite3.connect(store._db_path) as connection:  # pyright: ignore[reportPrivateUsage]
        connection.execute("INSERT INTO session_deletions (id) VALUES (?)", (session_id,))

    payload = _offer(client, session_id)

    assert payload["session_id"] is None, "a row beside its fence was opened"
    target = gateway.calls[0][1]
    assert (target.session_id, target.new_session) == (None, True)



def test_the_fence_wins_on_every_implicit_read(
    data_dir: Path, gateway_client: tuple[HttpTestClient, FakeVoiceGateway]
) -> None:
    """R22's probe: a recent user turn under a fenced id (an archive an older
    build installed). Resumable, a no-id offer and the detail all refuse it."""
    client, _ = gateway_client
    store = MemoryStore(data_dir)
    session_id = store.create_session()
    store.add_turn(session_id, "user", "text", "en", "Stored before deletion")
    with sqlite3.connect(store._db_path) as connection:  # pyright: ignore[reportPrivateUsage]
        connection.execute("INSERT INTO session_deletions (id) VALUES (?)", (session_id,))

    resumable = client.get("/api/resumable")
    implicit = client.post("/api/offer", json={"sdp": "offer-sdp", "type": "offer"})
    detail = client.get(f"/api/sessions/{session_id}")

    assert resumable.status_code == implicit.status_code == 200
    assert resumable.json()["session_id"] != session_id, "resumable offered a fenced id"
    assert implicit.json()["session_id"] != session_id, "a no-id offer resumed a fenced id"
    assert not implicit.json().get("resumed"), "a no-id offer resumed a fenced id"
    assert (detail.status_code, detail.json()["detail"]) == (404, "Session deleted")


@pytest.mark.parametrize("mode", MODES)
def test_an_accepted_delete_fences_a_row_housekeeping_removed_first(
    mode: str, data_dir: Path, client: HttpTestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R19's interleaving: the route sees the empty row, housekeeping removes it
    during the evidence stage, and the route answers 200. The owner asked for the
    deletion, so the id is fenced all the same."""
    store = MemoryStore(data_dir)
    session_id = store.create_session()
    original = UserModel.delete_session_evidence

    def evidence_then_housekeeping(
        model: UserModel, session_id: str, *, remove_derived: bool
    ) -> object:
        provenance = original(model, session_id, remove_derived=remove_derived)
        assert store.delete_session_if_empty(session_id)
        return provenance

    monkeypatch.setattr(UserModel, "delete_session_evidence", evidence_then_housekeeping)

    response = client.delete(f"/api/sessions/{session_id}?mode={mode}")

    assert response.status_code == 200
    assert not store.has_session(session_id)
    assert store.session_deleted(session_id), "an accepted deletion left no fence"


def test_a_deleted_conversation_is_refused_before_storage_is_full(
    data_dir: Path, client: HttpTestClient
) -> None:
    store = MemoryStore(data_dir, voice_intake_max_turns=1)
    session_id = _a_deleted_conversation(client, store)
    store.accept_voice_intake(uuid.uuid4().hex, "fills-it", b"\x01\x00" * 160, 16000)

    with pytest.raises(memory_store.SessionDeletedError):
        store.accept_voice_intake(session_id, "for-x", b"\x01\x00" * 160, 16000)


def test_a_turn_id_accepted_elsewhere_is_refused_for_a_deleted_conversation(
    data_dir: Path, client: HttpTestClient
) -> None:
    """The fence is read before the dedupe: the same turn id already accepted in
    another conversation does not answer for the deleted one."""
    store = MemoryStore(data_dir)
    session_id = _a_deleted_conversation(client, store)
    elsewhere = uuid.uuid4().hex
    store.accept_voice_intake(elsewhere, "shared-turn", b"\x01\x00" * 160, 16000)

    with pytest.raises(memory_store.SessionDeletedError):
        store.accept_voice_intake(session_id, "shared-turn", b"\x01\x00" * 160, 16000)

    assert len(store.session_voice_intakes(elsewhere)) == 1


def _fenced_id_first(monkeypatch: pytest.MonkeyPatch, fenced: str) -> None:
    ids = iter([uuid.UUID(hex=fenced), uuid.uuid4()])
    monkeypatch.setattr(memory_store.uuid, "uuid4", lambda: next(ids))


def test_a_generated_conversation_id_never_reuses_a_fence(
    data_dir: Path, client: HttpTestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = MemoryStore(data_dir)
    fenced = _a_deleted_conversation(client, store)
    _fenced_id_first(monkeypatch, fenced)

    session_id, *_ = store.accept_http_turn(
        None, "A new message", "en",
        submission_id=None, expected_generation=store.transcript_generation(),
    )

    assert session_id != fenced
    assert not store.has_session(fenced)


def test_a_created_conversation_id_never_reuses_a_fence(
    data_dir: Path, client: HttpTestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = MemoryStore(data_dir)
    fenced = _a_deleted_conversation(client, store)
    _fenced_id_first(monkeypatch, fenced)

    assert store.create_session() != fenced
    assert not store.has_session(fenced)


def _proposed_node(model: UserModel) -> int:
    node_id: int | None = None
    for source in ("s1", "s1", "s2"):
        node_id = model.upsert_node("pattern", "Skips lunch when busy.", session_id=source)
    assert node_id is not None
    assert model.propose(node_id)
    return node_id


@pytest.mark.parametrize("mode", MODES)
def test_deleting_a_conversation_lets_go_of_the_insight_raised_in_it(
    mode: str, data_dir: Path, client: HttpTestClient
) -> None:
    """Deleting X detaches its delivered insight without repeating it elsewhere."""
    store = MemoryStore(data_dir)
    model = UserModel(data_dir)
    node_id = _proposed_node(model)
    service = insight.InsightService(model)
    service.sync_proposals()
    session_id = store.create_session()
    store.add_turn(session_id, "user", "text", "en", "lunch again")
    assert service.next_for_topic("lunch", session_id) is not None
    [before] = service.list()

    assert client.delete(f"/api/sessions/{session_id}?mode={mode}").status_code == 200

    assert service.resolve_conversational(session_id, "not now") is None, (
        "a snooze under the deleted conversation's id acted on the insight raised there"
    )
    node = model.get_node(node_id)
    assert node is not None
    assert node["status"] == "proposed"
    [pending] = service.list()
    assert pending["state"] == "shown"
    assert pending["delivery_token"] == before["delivery_token"]
    assert pending["delivered_at"] == before["delivered_at"]
    assert pending["delivery_session_id"] is None
    assert service.next_for_topic("lunch", uuid.uuid4().hex) is None


@pytest.mark.parametrize("mode", MODES)
def test_deleting_a_conversation_detaches_an_insight_already_answered_in_it(
    mode: str, data_dir: Path, client: HttpTestClient
) -> None:
    """R19's probe: confirmed in X before X is deleted. The pointer at X is cleared;
    the confirmation and the knowledge stay as they are."""
    store = MemoryStore(data_dir)
    model = UserModel(data_dir)
    node_id = _proposed_node(model)
    service = insight.InsightService(model)
    service.sync_proposals()
    session_id = store.create_session()
    store.add_turn(session_id, "user", "text", "en", "lunch again")
    delivered = service.next_for_topic("lunch", session_id)
    assert delivered is not None
    assert service.resolve(delivered["insight_id"], "confirmed", session_id=session_id) is not None

    assert client.delete(f"/api/sessions/{session_id}?mode={mode}").status_code == 200

    [settled] = service.list()
    assert settled["delivery_session_id"] is None, "a settled insight still points at X"
    assert settled["state"] == "confirmed"
    node = model.get_node(node_id)
    assert node is not None
    assert node["status"] == "confirmed"
