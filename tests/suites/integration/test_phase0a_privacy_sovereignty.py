"""Regression tests for Track A PR 0A: outreach live permission joins & Decision 01 restore."""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal, cast

import pytest

from therapy.data import DataSovereignty
from therapy.dialogue.outreach import ProactivityService
from therapy.knowledge.insight import InsightService
from therapy.knowledge.schema import TOMBSTONE_KEY_FILE
from therapy.knowledge.user_model import UserModel
from therapy.memory.store import MemoryStore


def _discard_push(
    _subscription: dict[str, object],
    _payload: str,
    *,
    urgency: str = "normal",
    ttl: int = 0,
) -> None:
    del urgency, ttl


def _enable_channel(
    service: ProactivityService,
    channel: Literal["greeting", "digest", "push", "check_in"],
    *,
    enabled: bool = True,
    topic: str | None = None,
    schedule_time: str = "09:00",
    timezone: str = "UTC",
) -> None:
    service.update_settings(
        channel,
        enabled=enabled,
        timezone=timezone,
        quiet_start="00:00",
        quiet_end="00:00",
        schedule_time=schedule_time,
        schedule_day=0,
        frequency="daily",
        topic=topic,
    )


def _seed_proposed_node(model: UserModel, statement: str, *, with_payload: bool = True) -> tuple[int, str]:
    node_id: int | None = None
    for index in range(3):
        node_id = model.upsert_node(
            "pattern",
            statement,
            quotes=[{"text": f"Quote {index}: {statement}", "language": "en", "session_id": f"s-{index}"}],
            session_id=f"s-{index}",
        )
    assert node_id is not None
    assert model.propose(node_id)
    insights = InsightService(model)
    insights.sync_proposals()
    if with_payload:
        insights.ensure_reflection_payloads()
    items = [item for item in insights.list() if item.get("claim_kind") == "node" and item.get("claim_id") == node_id]
    assert len(items) == 1
    return node_id, str(items[0]["id"])


def _seed_proposed_edge(
    model: UserModel,
    src_stmt: str = "Rest after work.",
    dst_stmt: str = "Evening walks outside.",
    edge_stmt: str = "Evening walks help me unwind after work.",
    *,
    with_payload: bool = True,
) -> tuple[int, int, int, str]:
    src = model.add_user_statement("goal", src_stmt)
    dst = model.add_user_statement("strategy", dst_stmt)
    assert src is not None
    assert dst is not None
    edge_id: int | None = None
    for index in range(3):
        edge_id = model.upsert_edge(
            src,
            dst,
            "supports",
            statement=edge_stmt,
            quotes=[{"text": f"Edge quote {index}: {edge_stmt}", "language": "en", "session_id": f"es-{index}"}],
            session_id=f"es-{index}",
        )
    assert edge_id is not None
    assert model.propose_edge(edge_id)
    insights = InsightService(model)
    insights.sync_proposals()
    if with_payload:
        insights.ensure_reflection_payloads()
    items = insights.list()
    assert len(items) == 1
    return src, dst, edge_id, str(items[0]["id"])


@pytest.mark.parametrize(
    "mutation",
    ["edited_statement", "stale_snapshot", "boundary", "suppressed_topic", "expired_revalidation"],
)
def test_digest_shown_push_fallback_enforces_full_node_permissions_between_devices(
    tmp_path: Path, mutation: str
) -> None:
    """Digest push re-checks full live permissions even after reflections are marked `shown`."""
    now = datetime(2026, 7, 15, 12, tzinfo=UTC)
    model = UserModel(tmp_path)
    node_id, insight_id = _seed_proposed_node(model, "Café breaks calm my afternoons.")
    sent: list[str] = []

    def send(
        _subscription: dict[str, object],
        payload: str,
        *,
        urgency: str = "normal",
        ttl: int = 0,
    ) -> None:
        del urgency, ttl
        sent.append(payload)
        if mutation == "edited_statement":
            assert model.edit_node(node_id, statement="Quiet reading calms my afternoons.")
        elif mutation == "stale_snapshot":
            with sqlite3.connect(service.db_path) as db, db:
                db.execute(
                    "UPDATE nodes SET statement = 'Updated wording.' WHERE id = ?",
                    (node_id,),
                )
        elif mutation == "boundary":
            model.add_boundary("never_initiate", "cafe-breaks")
        elif mutation == "suppressed_topic":
            service.suppress_topic("Café breaks")
        elif mutation == "expired_revalidation":
            with sqlite3.connect(service.db_path) as db, db:
                db.execute(
                    "UPDATE nodes SET revalidation_due_at = ? WHERE id = ?",
                    (now.isoformat(), node_id),
                )

    service = ProactivityService(tmp_path, model=model, push_sender=send)
    service.subscribe("https://push.example/phone", "key-1", "auth-1")
    service.subscribe("https://push.example/tablet", "key-2", "auth-2")
    _enable_channel(service, "digest")
    _enable_channel(service, "push")

    job_id = service.enqueue("digest", now, idempotency_key="digest-shown-node")
    result = service.deliver(job_id, now=now)
    assert result["state"] == "delivered"
    # The digest itself marked the rendered reflection `shown` before pushing.
    after = InsightService(model).get(insight_id)
    assert after is not None
    assert after["state"] == "shown"
    assert len(sent) == 1, f"second device should not be notified after {mutation}"


@pytest.mark.parametrize(
    "endpoint_mutation",
    ["mute_dst", "reject_src", "expire_dst", "boundary_on_dst"],
)
def test_digest_shown_push_fallback_enforces_edge_endpoint_permissions(
    tmp_path: Path, endpoint_mutation: str
) -> None:
    """Digest `shown` push fallback must enforce edge `src`/`dst` status, privacy, and boundaries."""
    now = datetime(2026, 7, 15, 12, tzinfo=UTC)
    model = UserModel(tmp_path)
    src, dst, _edge_id, insight_id = _seed_proposed_edge(model)
    sent: list[str] = []

    def send(
        _subscription: dict[str, object],
        payload: str,
        *,
        urgency: str = "normal",
        ttl: int = 0,
    ) -> None:
        del urgency, ttl
        sent.append(payload)
        if endpoint_mutation == "mute_dst":
            assert model.edit_node(dst, never_initiate=True)
        elif endpoint_mutation == "reject_src":
            with sqlite3.connect(service.db_path) as db, db:
                db.execute("UPDATE nodes SET status = 'rejected' WHERE id = ?", (src,))
        elif endpoint_mutation == "expire_dst":
            with sqlite3.connect(service.db_path) as db, db:
                db.execute(
                    "UPDATE nodes SET revalidation_due_at = ? WHERE id = ?",
                    (now.isoformat(), dst),
                )
        elif endpoint_mutation == "boundary_on_dst":
            model.add_boundary("never_initiate", "evening walks")

    service = ProactivityService(tmp_path, model=model, push_sender=send)
    service.subscribe("https://push.example/phone", "key-1", "auth-1")
    service.subscribe("https://push.example/tablet", "key-2", "auth-2")
    _enable_channel(service, "digest")
    _enable_channel(service, "push")

    job_id = service.enqueue("digest", now, idempotency_key="digest-shown-edge")
    result = service.deliver(job_id, now=now)
    assert result["state"] == "delivered"
    after = InsightService(model).get(insight_id)
    assert after is not None
    assert after["state"] == "shown"
    assert len(sent) == 1, f"second device should not be notified after {endpoint_mutation}"


@pytest.mark.parametrize(
    "ineligible_reason",
    ["muted_edge_endpoint", "boundary_blocked", "edited_statement", "expired", "off_topic"],
)
def test_next_scheduled_uses_live_permission_join_before_treating_push_as_guaranteed(
    tmp_path: Path, ineligible_reason: str
) -> None:
    """`next_scheduled` must not promote content-gated push over check-in on ineligible claims."""
    now = datetime(2026, 7, 15, 7, 0, tzinfo=UTC)
    model = UserModel(tmp_path)
    service = ProactivityService(tmp_path, model=model, push_sender=_discard_push)
    push_topic = "sleep" if ineligible_reason == "off_topic" else None
    _enable_channel(service, "push", schedule_time="08:00", topic=push_topic)
    _enable_channel(service, "check_in", schedule_time="08:30")

    if ineligible_reason == "muted_edge_endpoint":
        _src, dst, _edge, _ins = _seed_proposed_edge(model, with_payload=False)
        assert model.edit_node(dst, never_initiate=True)
    elif ineligible_reason == "boundary_blocked":
        _seed_proposed_node(model, "Café breaks help.", with_payload=False)
        model.add_boundary("never_initiate", "cafe-breaks")
    elif ineligible_reason == "edited_statement":
        node_id, _ins = _seed_proposed_node(model, "Café breaks help.", with_payload=False)
        assert model.edit_node(node_id, statement="Short walks help.")
    elif ineligible_reason == "expired":
        node_id, _ins = _seed_proposed_node(model, "Café breaks help.", with_payload=False)
        with sqlite3.connect(service.db_path) as db, db:
            db.execute(
                "UPDATE nodes SET revalidation_due_at = ? WHERE id = ?",
                (now.isoformat(), node_id),
            )
    elif ineligible_reason == "off_topic":
        _seed_proposed_node(model, "Morning coffee helps work focus.", with_payload=False)

    upcoming = service.next_scheduled(now=now)
    assert upcoming is not None
    assert upcoming["channel"] == "check_in", (
        f"ineligible reflection ({ineligible_reason}) should not make push guaranteed"
    )

    # Adding a genuinely eligible on-topic reflection makes earlier push guaranteed.
    _seed_proposed_node(
        model,
        "Consistent sleep routines help me rest." if push_topic else "Evening stretches help.",
        with_payload=False,
    )
    upcoming_after = service.next_scheduled(now=now)
    assert upcoming_after is not None
    assert upcoming_after["channel"] == "push"


@pytest.mark.parametrize(
    "late_mutation",
    [
        "never_initiate_node",
        "edited_node",
        "snoozed_insight",
        "rejected_node",
        "expired_revalidation",
        "boundary",
        "suppressed_topic",
        "muted_edge_endpoint",
    ],
)
def test_in_app_messages_hides_queued_reflections_after_late_privacy_or_claim_mutations(
    tmp_path: Path, late_mutation: str
) -> None:
    """Queued in-app reflection cards must vanish immediately on late permission/claim changes."""
    now = datetime.now(UTC)
    model = UserModel(tmp_path)
    service = ProactivityService(tmp_path, model=model, push_sender=_discard_push)
    _enable_channel(service, "greeting")

    if late_mutation == "muted_edge_endpoint":
        _src, dst, _edge_id, insight_id = _seed_proposed_edge(model, with_payload=True)
        node_id = dst
    else:
        node_id, insight_id = _seed_proposed_node(
            model, "Café breaks calm my afternoons.", with_payload=True
        )

    job_id = service.enqueue("greeting", now, idempotency_key="late-in-app")
    assert service.deliver(job_id, now=now)["state"] == "delivered"
    assert len(service.in_app_messages()) == 1

    if late_mutation in {"never_initiate_node", "muted_edge_endpoint"}:
        assert model.edit_node(node_id, never_initiate=True)
    elif late_mutation == "edited_node":
        assert model.edit_node(node_id, statement="Quiet reading helps instead.")
    elif late_mutation == "snoozed_insight":
        assert InsightService(model).snooze(insight_id)
    elif late_mutation == "rejected_node":
        assert model.reject_node(node_id)
    elif late_mutation == "expired_revalidation":
        with sqlite3.connect(service.db_path) as db, db:
            db.execute(
                "UPDATE nodes SET revalidation_due_at = ? WHERE id = ?",
                ((now - timedelta(minutes=5)).isoformat(), node_id),
            )
    elif late_mutation == "boundary":
        model.add_boundary("never_initiate", "cafe-breaks")
    elif late_mutation == "suppressed_topic":
        service.suppress_topic("Café breaks")

    assert service.in_app_messages() == []


def test_in_app_messages_hides_queued_grounded_and_topical_check_ins_when_blocked(
    tmp_path: Path,
) -> None:
    """Queued grounded or topical check-ins must be hidden if a boundary or mute is added later."""
    now = datetime.now(UTC)
    model = UserModel(tmp_path)
    store = MemoryStore(tmp_path)
    sid = store.create_session()
    store.add_turn(sid, "user", "text", "en", "Talked about marathon prep today.")
    store.end_session(sid, summary="Discussed marathon training plan.")
    with sqlite3.connect(store.db_path) as db, db:
        db.execute("UPDATE sessions SET title = ? WHERE id = ?", ("Marathon training plan", sid))

    service = ProactivityService(tmp_path, model=model, push_sender=_discard_push)
    _enable_channel(service, "check_in", topic=None)
    grounded_job = service.enqueue("check_in", now, idempotency_key="grounded-ci")
    assert service.deliver(grounded_job, now=now)["state"] == "delivered"
    waiting = service.in_app_messages()
    assert len(waiting) == 1
    assert "marathon" in str(waiting[0]["message"]).casefold()

    model.add_boundary("never_initiate", "marathon")
    assert service.in_app_messages() == []

    # Topical check-in hidden after suppress_topic (including diacritic normalization).
    _enable_channel(service, "check_in", topic="Café routine")
    topical_job = service.enqueue(
        "check_in", now + timedelta(minutes=5), idempotency_key="topical-ci", topic="Café routine"
    )
    assert service.deliver(topical_job, now=now + timedelta(minutes=5))["state"] == "delivered"
    assert len(service.in_app_messages()) == 1
    service.suppress_topic("cafe")
    assert service.in_app_messages() == []


def test_check_in_retry_replaces_stale_or_muted_in_app_message_before_retry_push(
    tmp_path: Path,
) -> None:
    """If a check-in push retries after its queued reflection was muted, the stale card is replaced."""
    now = datetime.now(UTC)
    model = UserModel(tmp_path)
    node_id, _insight_id = _seed_proposed_node(model, "Sunday planning eases Monday stress.")

    attempts = 0
    delivered_payloads: list[str] = []

    def flaky_push(
        _subscription: dict[str, object],
        payload: str,
        *,
        urgency: str = "normal",
        ttl: int = 0,
    ) -> None:
        nonlocal attempts
        del urgency, ttl
        attempts += 1
        if attempts == 1:
            raise RuntimeError("transient 503")
        delivered_payloads.append(payload)

    service = ProactivityService(tmp_path, model=model, push_sender=flaky_push)
    service.subscribe("https://push.example/phone", "key-1", "auth-1")
    _enable_channel(service, "check_in", topic=None)

    job_id = service.enqueue("check_in", now, idempotency_key="ci-retry-mute")
    first = service.deliver(job_id, now=now)
    assert first["state"] == "retry"
    assert len(service.in_app_messages()) == 1

    # Owner mutes the node before the retry runs!
    assert model.edit_node(node_id, never_initiate=True)
    assert service.in_app_messages() == []

    retry_at = datetime.fromisoformat(str(first["next_attempt_at"]))
    second = service.deliver(job_id, now=retry_at)
    assert second["state"] == "delivered"
    assert len(delivered_payloads) == 1
    # Check-in replaced the muted reflection with a clean empty-memory warm fallback, never leaking it.
    waiting = service.in_app_messages()
    assert len(waiting) == 1
    assert waiting[0].get("insight_id") is None
    assert "sunday planning" not in str(waiting[0]["message"]).casefold()


def test_caring_followup_push_rechecks_permission_before_each_device(tmp_path: Path) -> None:
    """24h caring follow-up push stops immediately if push is disabled or unsubscribed mid-send."""
    now = datetime(2026, 7, 15, 12, tzinfo=UTC)
    model = UserModel(tmp_path)
    model.record_crisis_arc(
        session_id="crisis-1",
        severity="heavy_crisis",
        recorded_at=(now - timedelta(hours=25)).isoformat(),
        source="test",
    )
    sent: list[str] = []

    def send_and_disable(
        _subscription: dict[str, object],
        payload: str,
        *,
        urgency: str = "normal",
        ttl: int = 0,
    ) -> None:
        del urgency, ttl
        sent.append(payload)
        _enable_channel(service, "push", enabled=False)

    service = ProactivityService(tmp_path, model=model, push_sender=send_and_disable)
    service.subscribe("https://push.example/phone", "key-1", "auth-1")
    service.subscribe("https://push.example/tablet", "key-2", "auth-2")
    _enable_channel(service, "push", enabled=True)

    msg_id = service.deliver_caring_followup_if_due(now=now, language="en", account_id="local")
    assert msg_id is not None
    assert len(sent) == 1


@pytest.mark.parametrize("omit_tombstone_key", [False, True])
@pytest.mark.parametrize("with_never_store_rule", [False, True])
def test_decision01_restore_wins_clears_conflicting_live_tombstones_and_keeps_never_store(
    tmp_path: Path, omit_tombstone_key: bool, with_never_store_rule: bool
) -> None:
    """Decision 01: restoring an older backup lets restored claims win cleanly without split-brain
    tombstones, while preserving unrelated post-backup tombstones and hard `never_store` rules.
    """
    data_dir = tmp_path / "account"
    sovereignty = DataSovereignty(data_dir)
    model = UserModel(data_dir)

    node_a = model.add_user_statement("pattern", "Morning walks calm my nerves.")
    node_b = model.add_user_statement("goal", "Sleep before eleven.")
    assert node_a is not None
    assert node_b is not None
    edge_id = model.upsert_edge(
        node_a,
        node_b,
        "supports",
        statement="Morning walks help me sleep earlier.",
        session_id="s-0",
    )
    assert edge_id is not None
    canary = "SALARY_SECRET_CANARY_4242"
    node_c = model.add_user_statement("pattern", f"Discussed salary {canary}.")
    assert node_c is not None

    snapshot = sovereignty.export_snapshot()
    if omit_tombstone_key:
        raw_files = snapshot["files"]
        assert isinstance(raw_files, list)
        snapshot["files"] = [
            entry
            for entry in cast(list[object], raw_files)
            if isinstance(entry, dict)
            and cast(dict[str, object], entry).get("path") != TOMBSTONE_KEY_FILE
        ]

    # Post-backup deletions & privacy changes on the live DB:
    # 1. Forget Node A (which also tombstones incident Edge E's stmt_sig and base_sig!).
    assert model.delete_node(node_a)
    # 2. Add & forget an unrelated post-backup claim NOT present in the older backup.
    node_d = model.add_user_statement("pattern", "Post-backup deleted note.")
    assert node_d is not None
    assert model.delete_node(node_d)
    # 3. Also add a compatible-type live tombstone for Node A's statement (`thread` resolves onto `pattern`).
    compatible_node = model.add_user_statement("thread", "Morning walks calm my nerves.")
    assert compatible_node is not None
    assert model.delete_node(compatible_node)
    # 4. Optionally add a hard `never_store` boundary after the backup.
    if with_never_store_rule:
        model.add_boundary("never_store", "salary")

    # Sanity check before restore: Node A and Node D are both blocked by live tombstones.
    assert model.upsert_node("pattern", "Morning walks calm my nerves.", session_id="s-pre") is None
    assert model.upsert_node("pattern", "Post-backup deleted note.", session_id="s-pre") is None

    # Restore the older backup (Decision 01: Restore wins!).
    outcome = sovereignty.restore_snapshot(snapshot)
    assert int(outcome["rows_restored"]) > 0

    restored_model = UserModel(data_dir)
    restored_statements = {str(n["statement"]) for n in restored_model.nodes()}
    assert "Morning walks calm my nerves." in restored_statements
    assert "Sleep before eleven." in restored_statements
    assert any(
        str(e["statement"]) == "Morning walks help me sleep earlier."
        for e in restored_model.edges()
    )

    # No split-brain: re-observing/upserting the restored node and edge SUCCEEDS!
    re_a = restored_model.upsert_node(
        "pattern",
        "Morning walks calm my nerves.",
        quotes=[{"text": "Went on another morning walk.", "language": "en", "session_id": "s-after"}],
        session_id="s-after",
    )
    assert re_a is not None
    # Compatible-type tombstone was also cleared so compatible resolution isn't poisoned.
    assert not restored_model.candidate_blocked_for_resolution(
        "pattern", "Morning walks calm my nerves.", []
    )
    assert not restored_model.candidate_blocked_for_resolution(
        "thread", "Morning walks calm my nerves.", []
    )

    restored_b = next(
        int(n["id"]) for n in restored_model.nodes() if n["statement"] == "Sleep before eleven."
    )
    re_edge = restored_model.upsert_edge(
        re_a,
        restored_b,
        "supports",
        statement="Morning walks help me sleep earlier.",
        session_id="s-after",
    )
    assert re_edge is not None

    # Unrelated post-backup tombstone (not in restored backup) stays intact!
    assert (
        restored_model.upsert_node("pattern", "Post-backup deleted note.", session_id="s-after")
        is None
    )

    # Hard `never_store` boundary ALWAYS wins over the older backup!
    if with_never_store_rule:
        assert f"Discussed salary {canary}." not in restored_statements
        assert (
            restored_model.upsert_node("pattern", f"Discussed salary {canary}.", session_id="s-after")
            is None
        )
        sovereignty.store.checkpoint()
        assert canary.encode("utf-8") not in sovereignty.db_path.read_bytes()
    else:
        assert f"Discussed salary {canary}." in restored_statements
