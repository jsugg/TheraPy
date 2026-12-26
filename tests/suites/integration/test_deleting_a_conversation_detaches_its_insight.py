from pathlib import Path

import pytest

from therapy.knowledge.insight import InsightService
from therapy.knowledge.user_model import UserModel
from therapy.memory.store import MemoryStore


@pytest.mark.parametrize("empty_only", [False, True])
@pytest.mark.parametrize("remove_derived", [False, True])
def test_deleting_a_conversation_preserves_its_delivered_insight(
    tmp_path: Path, empty_only: bool, remove_derived: bool
) -> None:
    store = MemoryStore(tmp_path)
    deleted_session = store.create_session()
    other_session = store.create_session()
    model = UserModel(tmp_path)
    claim_id = model.upsert_node("pattern", "Skips lunch when busy.", session_id="s1")
    model.upsert_node("pattern", "Skips lunch when busy.", session_id="s1")
    model.upsert_node("pattern", "Skips lunch when busy.", session_id="s2")
    assert claim_id is not None
    assert model.propose(claim_id)
    service = InsightService(model)
    service.sync_proposals()
    delivered = service.next_for_topic("lunch", deleted_session)
    assert delivered is not None
    bound = service.list()[0]

    if not empty_only:
        model.delete_session_evidence(deleted_session, remove_derived=remove_derived)
    delete = store.delete_session_if_empty if empty_only else store.delete_session
    assert delete(deleted_session)

    assert not store.has_session(deleted_session)
    rows = service.list()
    assert len(rows) == 1
    assert all(row["delivery_session_id"] != deleted_session for row in rows)
    detached = rows[0]
    assert detached["delivery_session_id"] is None
    for key in ("state", "delivery_token", "delivered_at"):
        assert detached[key] == bound[key]
    assert detached["id"] == bound["id"]
    assert model.get_node(claim_id) is not None
    assert service.resolve_conversational(deleted_session, "yes") is None
    assert service.next_for_topic("lunch", other_session) is None


@pytest.mark.parametrize("empty_only", [False, True])
def test_deleting_a_conversation_without_a_knowledge_schema_keeps_existing_behavior(
    tmp_path: Path, empty_only: bool
) -> None:
    store = MemoryStore(tmp_path)
    doomed = store.create_session()
    store.add_turn(
        doomed, "assistant", "voice", "en", "Hello.", audio=b"\x01\x00" * 160
    )
    kept = store.create_session()
    store.add_turn(kept, "user", "text", "en", "Keep me.")
    delete = store.delete_session_if_empty if empty_only else store.delete_session

    assert delete(doomed)
    assert not store.has_session(doomed)
    assert store.session_turns(doomed) == []
    assert not (tmp_path / "audio" / doomed).exists()
    assert store.has_session(kept)
    assert len(store.session_turns(kept)) == 1
    assert not delete("unknown")


@pytest.mark.parametrize("state", ["snoozed", "confirmed", "rejected", "dismissed"])
def test_deleting_a_conversation_detaches_resolved_deliveries_without_requeueing(
    tmp_path: Path, state: str
) -> None:
    store = MemoryStore(tmp_path)
    session = store.create_session()
    model = UserModel(tmp_path)
    claim_id = model.upsert_node("pattern", "Skips lunch when busy.", session_id="s1")
    model.upsert_node("pattern", "Skips lunch when busy.", session_id="s1")
    model.upsert_node("pattern", "Skips lunch when busy.", session_id="s2")
    assert claim_id is not None
    assert model.propose(claim_id)
    service = InsightService(model)
    delivered = service.next_for_topic("lunch", session)
    assert delivered is not None
    if state == "snoozed":
        assert service.snooze(delivered["insight_id"])
    elif state == "dismissed":
        assert service.dismiss(delivered["insight_id"])
    else:
        target = "confirmed" if state == "confirmed" else "rejected"
        assert service.resolve(delivered["insight_id"], target, session_id=session) is not None
    before = service.list()[0]

    assert store.delete_session(session)

    [after] = service.list()
    assert after["state"] == state
    assert after["delivery_session_id"] is None
    assert after["delivery_token"] == before["delivery_token"]
    assert after["delivered_at"] == before["delivered_at"]
    assert after["snoozed_until"] == before["snoozed_until"]
    assert after["resolved_at"] == before["resolved_at"]
    assert service.next_for_topic("lunch", store.create_session()) is None


def test_a_protected_conversation_keeps_its_insight_delivery(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    session = store.create_session()
    store.add_turn(session, "user", "text", "en", "Lunch was rushed.")
    model = UserModel(tmp_path)
    claim_id = model.upsert_node("pattern", "Skips lunch when busy.", session_id="s1")
    model.upsert_node("pattern", "Skips lunch when busy.", session_id="s1")
    model.upsert_node("pattern", "Skips lunch when busy.", session_id="s2")
    assert claim_id is not None
    assert model.propose(claim_id)
    service = InsightService(model)
    assert service.next_for_topic("lunch", session) is not None
    before = service.list()

    assert not store.delete_session_if_empty(session)

    assert store.has_session(session)
    assert service.list() == before
