from pathlib import Path

import pytest

from therapy.knowledge.insight import InsightService
from therapy.knowledge.user_model import UserModel
from therapy.memory.store import MemoryStore


def _proposal(
    tmp_path: Path,
) -> tuple[MemoryStore, UserModel, InsightService, str, str, int]:
    store = MemoryStore(tmp_path)
    first = store.create_session()
    second = store.create_session()
    model = UserModel(tmp_path)
    claim = None
    for session in (first, first, second):
        claim = model.upsert_node(
            "pattern", "Misses lunch when busy.", session_id=session
        )
    assert claim is not None
    assert model.propose(claim)
    service = InsightService(model)
    service.sync_proposals()
    return store, model, service, first, second, claim


@pytest.mark.parametrize("remove_derived", [False, True])
@pytest.mark.parametrize("action", ["confirm", "reject", "snooze", "dismiss"])
def test_a_deleted_delivery_is_not_repeated_and_can_still_be_resolved_in_the_inbox(
    tmp_path: Path, remove_derived: bool, action: str
) -> None:
    store, model, service, deleted, surviving, claim_id = _proposal(tmp_path)
    delivery = service.next_for_topic("lunch", deleted)
    assert delivery is not None
    [before] = service.list()

    model.delete_session_evidence(deleted, remove_derived=remove_derived)
    assert store.delete_session(deleted)

    [after] = service.list()
    assert after["state"] == "delivered"
    assert after["delivery_session_id"] is None
    assert after["delivery_token"] == before["delivery_token"]
    assert after["delivered_at"] == before["delivered_at"]
    assert service.resolve_conversational(deleted, "yes") is None
    assert service.next_for_topic("lunch", surviving) is None
    claim = model.get_node(claim_id)
    assert claim is not None
    assert claim["status"] == "needs_revalidation"
    assert claim["n_auditable_sessions"] == 1
    if action == "confirm":
        assert service.resolve(after["id"], "confirmed") is None
        expected = "delivered"
    elif action == "reject":
        assert service.resolve(after["id"], "rejected") is None
        expected = "delivered"
    elif action == "snooze":
        assert service.snooze(after["id"])
        expected = "snoozed"
    else:
        assert service.dismiss(after["id"])
        expected = "dismissed"
    assert service.list()[0]["state"] == expected


@pytest.mark.parametrize("action", ["confirm", "reject", "snooze", "dismiss"])
def test_a_detached_delivery_with_independent_evidence_keeps_its_inbox_actions(
    tmp_path: Path, action: str
) -> None:
    store, model, service, _, _, _ = _proposal(tmp_path)
    destination = store.create_session()
    delivery = service.next_for_topic("lunch", destination)
    assert delivery is not None
    model.delete_session_evidence(destination, remove_derived=True)
    assert store.delete_session(destination)
    assert service.next_for_topic("lunch", store.create_session()) is None
    insight_id = delivery["insight_id"]
    if action == "confirm":
        assert service.resolve(insight_id, "confirmed") is not None
        expected = "confirmed"
    elif action == "reject":
        assert service.resolve(insight_id, "rejected") is not None
        expected = "rejected"
    elif action == "snooze":
        assert service.snooze(insight_id)
        expected = "snoozed"
    else:
        assert service.dismiss(insight_id)
        expected = "dismissed"
    assert service.list()[0]["state"] == expected
