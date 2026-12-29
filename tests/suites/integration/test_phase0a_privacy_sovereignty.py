"""Regression tests for Track A PR 0A: outreach live permission joins & Decision 01 restore."""

from __future__ import annotations

import sqlite3
import threading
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
    store.add_turn(sid, "user", "text", "en", "I want to start slowly.")
    store.add_turn(sid, "user", "text", "en", "Weekends work best.")
    store.end_session(sid, summary="Discussed marathon training plan.")
    store.set_auto_title(sid, "Marathon training plan")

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

    if not omit_tombstone_key:
        # Seed both an unrelated pre-backup tombstone (creating `tombstone.key` in the archive)
        # AND an archived compatible-type tombstone (`thread`) for Node A while Node A (`pattern`)
        # remains active in the archive (P1 #3 + P2 #8).
        pre_deleted = model.add_user_statement("pattern", "Pre-backup deleted note.")
        assert pre_deleted is not None
        assert model.delete_node(pre_deleted)
        archived_compat = model.add_user_statement("thread", "Morning walks calm my nerves.")
        assert archived_compat is not None
        assert model.delete_node(archived_compat)

    snapshot = sovereignty.export_snapshot()
    raw_files = snapshot["files"]
    assert isinstance(raw_files, list)
    has_archive_key = any(
        isinstance(entry, dict)
        and cast(dict[str, object], entry).get("path") == TOMBSTONE_KEY_FILE
        for entry in cast(list[object], raw_files)
    )
    if not omit_tombstone_key:
        assert has_archive_key, "fixture must actually include tombstone.key when not omitted"
    else:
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
    if omit_tombstone_key:
        live_compat = model.add_user_statement("thread", "Morning walks calm my nerves.")
        assert live_compat is not None
        assert model.delete_node(live_compat)
    # 3. Optionally add a hard `never_store` boundary after the backup.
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
    if not omit_tombstone_key:
        # Unrelated pre-backup archived tombstone also survived restore.
        assert (
            restored_model.upsert_node("pattern", "Pre-backup deleted note.", session_id="s-after")
            is None
        )


def test_jobs_ledger_and_get_job_redact_hidden_reflection_and_muted_grounding(
    tmp_path: Path,
) -> None:
    """P0 #1 + P0 #2: jobs ledger and already-pushed memory-grounded cards enforce live privacy."""
    now = datetime.now(UTC)
    model = UserModel(tmp_path)
    node_id, _insight_id = _seed_proposed_node(model, "Evening walks ease tension.")
    sent: list[str] = []

    def accept_push(
        _subscription: dict[str, object],
        payload: str,
        *,
        urgency: str = "normal",
        ttl: int = 0,
    ) -> None:
        del urgency, ttl
        sent.append(payload)

    service = ProactivityService(tmp_path, model=model, push_sender=accept_push)
    service.subscribe("https://push.example/phone", "key-1", "auth-1")
    _enable_channel(service, "check_in", topic=None)

    # 1. Insight-backed check-in pushed, then muted -> hidden in BOTH in_app_messages and jobs ledger.
    job_id = service.enqueue("check_in", now, idempotency_key="ledger-hide-insight")
    assert service.deliver(job_id, now=now)["state"] == "delivered"
    assert len(sent) == 1
    assert model.edit_node(node_id, never_initiate=True)
    assert service.in_app_messages() == []
    job_after = service.get_job(job_id)
    assert job_after is not None
    assert job_after["message"] is None
    listed = next(j for j in service.jobs() if j["id"] == job_id)
    assert listed["message"] is None
    assert listed.get("message_id") is None

    # 2. Memory/session-grounded check-in ALREADY pushed to phone, then topic muted -> hidden!
    store = MemoryStore(tmp_path)
    sid = store.create_session()
    store.add_turn(sid, "user", "text", "en", "Talked about marathon prep today.")
    store.add_turn(sid, "user", "text", "en", "I want to start slowly.")
    store.add_turn(sid, "user", "text", "en", "Weekends work best.")
    store.end_session(sid, summary="Discussed marathon training plan.")
    store.set_auto_title(sid, "Marathon training plan")

    grounded_job_id = service.enqueue(
        "check_in", now + timedelta(minutes=5), idempotency_key="pushed-grounded-mute"
    )
    assert service.deliver(grounded_job_id, now=now + timedelta(minutes=5))["state"] == "delivered"
    assert len(sent) == 2
    assert any(
        m["notified"] is True and "marathon" in str(m["message"]).casefold()
        for m in service.in_app_messages()
    )

    service.suppress_topic("marathon")
    assert service.in_app_messages() == []
    grounded_after = service.get_job(grounded_job_id)
    assert grounded_after is not None
    assert grounded_after["message"] is None
    assert grounded_after.get("message_id") is None
    assert "grounding" not in grounded_after["payload"]
    assert service.in_app_messages(job_id=grounded_job_id) == []


def test_mixed_digest_hides_withdrawn_entry_in_digests_and_jobs_and_hides_card_when_empty(
    tmp_path: Path,
) -> None:
    """P0 #1: withdrawing one entry from a mixed digest removes its prose from digests & jobs."""
    now = datetime.now(UTC)
    model = UserModel(tmp_path)
    node_a, _ins_a = _seed_proposed_node(model, "Secret coffee ritual calms mornings.")
    node_b, _ins_b = _seed_proposed_node(model, "Evening stretches help sleep.")
    sent: list[str] = []

    def withdraw_a_after_first_device(
        _subscription: dict[str, object],
        payload: str,
        *,
        urgency: str = "normal",
        ttl: int = 0,
    ) -> None:
        del urgency, ttl
        sent.append(payload)
        if len(sent) == 1:
            assert model.edit_node(node_a, never_initiate=True)

    service = ProactivityService(
        tmp_path, model=model, push_sender=withdraw_a_after_first_device
    )
    service.subscribe("https://push.example/phone", "key-1", "auth-1")
    service.subscribe("https://push.example/tablet", "key-2", "auth-2")
    _enable_channel(service, "digest")
    _enable_channel(service, "push")

    job_id = service.enqueue("digest", now, idempotency_key="mixed-digest-privacy")
    assert service.deliver(job_id, now=now)["state"] == "delivered"
    # Entry B stayed live, so device 2 still received the digest notification.
    assert len(sent) == 2

    # Reading digests or jobs ledger MUST NOT expose withdrawn entry A, while keeping live B!
    digests = service.digests()
    assert len(digests) == 1
    content = str(digests[0]["content"])
    assert "Secret coffee ritual" not in content
    assert "Evening stretches help sleep." in content
    job = service.get_job(job_id)
    assert job is not None
    assert "Secret coffee ritual" not in str(job["message"] or "")
    assert "Evening stretches help sleep." in str(job["message"] or "")

    # Withdrawing entry B as well hides the digest, jobs prose, AND queued digest notice card!
    assert model.edit_node(node_b, never_initiate=True)
    assert service.digests() == []
    job_empty = service.get_job(job_id)
    assert job_empty is not None
    assert job_empty["message"] is None
    assert service.in_app_messages() == []


def test_restore_filters_stored_digests_and_outreach_under_active_never_store(
    tmp_path: Path,
) -> None:
    """P0 #1: restoring under active `never_store` drops matching digests, messages, and jobs."""
    now = datetime.now(UTC)
    data_dir = tmp_path / "restore-outreach"
    sovereignty = DataSovereignty(data_dir)
    model = UserModel(data_dir)
    canary = "SALARY_DIGEST_CANARY_7771"
    _seed_proposed_node(model, f"Discussed salary {canary} during review.")
    service = ProactivityService(data_dir, model=model, push_sender=_discard_push)
    _enable_channel(service, "digest")
    _enable_channel(service, "check_in", topic=f"Salary {canary} prep")
    d_job = service.enqueue("digest", now, idempotency_key="digest-canary")
    assert service.deliver(d_job, now=now)["state"] == "delivered"
    assert len(service.digests()) == 1
    c_job = service.enqueue(
        "check_in", now, idempotency_key="checkin-canary", topic=f"Salary {canary} prep"
    )
    assert service.deliver(c_job, now=now)["state"] == "delivered"

    snapshot = sovereignty.export_snapshot()

    # Add hard `never_store: "salary"` on live DB before restoring the older backup.
    model.add_boundary("never_store", "salary")
    sovereignty.restore_snapshot(snapshot)

    restored_service = ProactivityService(data_dir, push_sender=_discard_push)
    assert restored_service.digests() == []
    assert restored_service.in_app_messages() == []
    assert all(canary not in str(j.get("message") or "") for j in restored_service.jobs())
    assert restored_service.channel_settings("check_in")["topic"] is None
    sovereignty.store.checkpoint()
    assert canary.encode("utf-8") not in sovereignty.db_path.read_bytes()


def test_check_in_retry_after_topic_change_replaces_stale_queued_card(tmp_path: Path) -> None:
    """P1 #4: changing check-in topic before retry updates the queued card instead of leaving old text."""
    now = datetime.now(UTC)
    attempts = 0

    def flaky_push(
        _subscription: dict[str, object],
        _payload: str,
        *,
        urgency: str = "normal",
        ttl: int = 0,
    ) -> None:
        nonlocal attempts
        del urgency, ttl
        attempts += 1
        if attempts == 1:
            raise RuntimeError("transient 503")

    service = ProactivityService(tmp_path, push_sender=flaky_push)
    service.subscribe("https://push.example/phone", "key-1", "auth-1")
    _enable_channel(service, "check_in", topic="Café routine")

    job_id = service.enqueue("check_in", now, idempotency_key="retry-topic-swap", topic="Café routine")
    first = service.deliver(job_id, now=now)
    assert first["state"] == "retry"
    assert "Café routine" in str(service.in_app_messages()[0]["message"])

    _enable_channel(service, "check_in", topic="Evening walks")
    retry_at = datetime.fromisoformat(str(first["next_attempt_at"]))
    second = service.deliver(job_id, now=retry_at)
    assert second["state"] == "delivered"
    waiting = service.in_app_messages()
    assert len(waiting) == 1
    assert "Evening walks" in str(waiting[0]["message"])
    assert "Café routine" not in str(waiting[0]["message"])
    job_after = service.get_job(job_id)
    assert job_after is not None
    assert job_after["about"] == "Evening walks"
    assert "Café routine" not in str(job_after["message"] or "")


def test_suppress_topic_normalized_immediately_cancels_pending_jobs(tmp_path: Path) -> None:
    """P1 #5: muting `cafe` immediately retires pending `Café routine` jobs from the ledger."""
    now = datetime(2026, 7, 15, 12, tzinfo=UTC)
    service = ProactivityService(tmp_path, push_sender=_discard_push)
    _enable_channel(service, "check_in", topic="Café routine")
    job_id = service.enqueue(
        "check_in", now + timedelta(hours=2), idempotency_key="norm-mute", topic="Café routine"
    )
    assert service.jobs(state="pending")[0]["id"] == job_id

    cancelled = service.suppress_topic("cafe", now=now)
    assert cancelled == 1
    assert service.jobs(state="pending") == []
    job = service.get_job(job_id)
    assert job is not None
    assert job["state"] == "suppressed"


def test_per_device_push_admission_rereads_clock_between_devices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P1 #6: per-device admission checks revalidation deadline against live clock, not dispatch time."""
    from therapy.dialogue import outreach as outreach_mod

    t0 = datetime(2026, 7, 15, 12, 0, tzinfo=UTC)
    clock_now = [t0]
    monkeypatch.setattr(outreach_mod, "_utc_now", lambda: clock_now[0])

    model = UserModel(tmp_path)
    node_id, _insight_id = _seed_proposed_node(model, "Short naps recharge afternoon focus.")
    sent: list[str] = []

    def advance_clock_on_first_device(
        _subscription: dict[str, object],
        payload: str,
        *,
        urgency: str = "normal",
        ttl: int = 0,
    ) -> None:
        del urgency, ttl
        sent.append(payload)
        clock_now[0] = t0 + timedelta(hours=1)

    service = ProactivityService(
        tmp_path, model=model, push_sender=advance_clock_on_first_device
    )
    with sqlite3.connect(service.db_path) as db, db:
        db.execute(
            "UPDATE nodes SET revalidation_due_at = ? WHERE id = ?",
            ((t0 + timedelta(minutes=30)).isoformat(), node_id),
        )
    service.subscribe("https://push.example/phone", "key-1", "auth-1")
    service.subscribe("https://push.example/tablet", "key-2", "auth-2")
    _enable_channel(service, "push", schedule_time="15:00")

    job_id = service.enqueue("push", t0, idempotency_key="clock-drift-push")
    assert service.deliver(job_id)["state"] == "delivered"
    assert len(sent) == 1, "second device must not be notified after claim expired mid-dispatch"

    # Also verify `tick()` with now=None does not freeze the per-device admission clock.
    clock_now[0] = t0
    sent.clear()
    service.enqueue("push", t0, idempotency_key="clock-drift-tick")
    assert service.tick() >= 1
    assert len(sent) == 1, "tick() must also re-read clock per device before notifying tablet"


def test_cli_restore_warns_about_returning_forgotten_memories(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """P1 #7: CLI restore help and refusal explicitly state Decision 01 warning."""
    from therapy.memory.__main__ import main as memory_cli_main

    monkeypatch.setenv("THERAPY_DATA_DIR", str(tmp_path))
    dummy_archive = tmp_path / "export.json"
    dummy_archive.write_text("{}", encoding="utf-8")

    # 1. Missing --yes refusal includes explicit Decision 01 warning.
    rc = memory_cli_main(["restore", "--input", str(dummy_archive)])
    assert rc == 2
    err = " ".join(capsys.readouterr().err.split()).casefold()
    assert "refusing destructive restore without --yes." in err
    assert "memories forgotten after that backup may return" in err
    assert "never-store rules still apply" in err

    # 2. `restore --help` includes explicit Decision 01 warning.
    with pytest.raises(SystemExit) as exc_info:
        memory_cli_main(["restore", "--help"])
    assert exc_info.value.code == 0
    help_out = " ".join(capsys.readouterr().out.split()).casefold()
    assert "memories forgotten after that backup may return" in help_out
    assert "never-store rules still apply" in help_out


def test_legacy_digest_without_insight_ids_hides_dismissed_reflection_and_notice(
    tmp_path: Path,
) -> None:
    """Sol R2 P0 #1a: dismissing a reflection hides it in legacy digests lacking insight_ids_json."""
    now = datetime.now(UTC)
    model = UserModel(tmp_path)
    _node_id, insight_id = _seed_proposed_node(model, "Quiet walks settle racing thoughts.")
    service = ProactivityService(tmp_path, model=model, push_sender=_discard_push)
    _enable_channel(service, "digest")

    job_id = service.enqueue("digest", now, idempotency_key="legacy-digest-dismiss")
    assert service.deliver(job_id, now=now)["state"] == "delivered"
    # Simulate a legacy digest row stored before `insight_ids_json` existed.
    with sqlite3.connect(service.db_path) as db, db:
        db.execute("UPDATE digests SET insight_ids_json = NULL WHERE job_id = ?", (job_id,))

    assert len(service.digests()) == 1
    assert len(service.in_app_messages()) == 1

    assert InsightService(model).dismiss(insight_id)
    assert service.digests() == []
    assert service.in_app_messages() == []
    job_after = service.get_job(job_id)
    assert job_after is not None
    assert job_after["message"] is None


def test_multiline_digest_quote_cannot_spoof_suggested_reading_after_withdrawal(
    tmp_path: Path,
) -> None:
    """Sol R2 P0 #1b: multiline quote containing `Suggested reading\\n• ...` cannot survive withdrawal."""
    now = datetime.now(UTC)
    model = UserModel(tmp_path)
    spoof_quote = "I wrote down:\n\nSuggested reading\n• Spoofed secret bullet"
    node_id: int | None = None
    for index in range(3):
        node_id = model.upsert_node(
            "pattern",
            "Journaling before bed helps.",
            quotes=[{"text": spoof_quote, "language": "en", "session_id": f"mq-{index}"}],
            session_id=f"mq-{index}",
        )
    assert node_id is not None
    assert model.propose(node_id)
    insights = InsightService(model)
    insights.sync_proposals()
    insights.ensure_reflection_payloads()
    insight_id = str(insights.list()[0]["id"])

    service = ProactivityService(tmp_path, model=model, push_sender=_discard_push)
    _enable_channel(service, "digest")
    job_id = service.enqueue("digest", now, idempotency_key="multiline-spoof-digest")
    assert service.deliver(job_id, now=now)["state"] == "delivered"

    # Also test pre-existing unflattened stored content written before this patch.
    with sqlite3.connect(service.db_path) as db, db:
        db.execute(
            "UPDATE digests SET content = ? WHERE job_id = ?",
            (f"Reflection digest\n• {spoof_quote}", job_id),
        )

    assert insights.dismiss(insight_id)
    assert service.digests() == []
    assert service.in_app_messages() == []
    job_after = service.get_job(job_id)
    assert job_after is not None
    assert job_after["message"] is None


def test_already_orphaned_digest_notice_cleared_on_session_delete_and_restore(
    tmp_path: Path,
) -> None:
    """Sol R2 P0 #1c: orphaned digest notices vanish on session delete, get_job(), and restore."""
    now = datetime.now(UTC)
    data_dir = tmp_path / "orphan-digest"
    sovereignty = DataSovereignty(data_dir)
    model = UserModel(data_dir)
    _node_id, _insight_id = _seed_proposed_node(model, "Evening walks help me decompress.")
    service = ProactivityService(data_dir, model=model, push_sender=_discard_push)
    _enable_channel(service, "digest")
    job_id = service.enqueue("digest", now, idempotency_key="orphan-digest-job")
    assert service.deliver(job_id, now=now)["state"] == "delivered"
    assert len(service.digests()) == 1

    # 1. Deleting source session removes BOTH the digest and its paired in-app notice.
    model.delete_session_evidence("s-0", remove_derived=False)
    assert service.digests() == []
    assert service.in_app_messages() == []
    job_deleted = service.get_job(job_id)
    assert job_deleted is not None
    assert job_deleted["message"] is None

    # 2. Even if an older archive already contained an orphaned digest notice (no digest row),
    # restoring under an active `never_store` rule scrubs it from SQLite and get_job() returns None.
    with sqlite3.connect(service.db_path) as db, db:
        db.execute(
            "INSERT INTO in_app_messages (id, job_id, channel, message, state, created_at) "
            "VALUES ('orphan-notice-1', ?, 'digest', 'A written reflection digest is ready when you want it.', 'queued', ?)",
            (job_id, now.isoformat()),
        )
    # Before restore, get_job() already refuses to report a missing digest as ready.
    orphan_job_before = service.get_job(job_id)
    assert orphan_job_before is not None
    assert orphan_job_before["message"] is None

    snapshot = sovereignty.export_snapshot()
    model.add_boundary("never_store", "salary")
    sovereignty.restore_snapshot(snapshot)

    with sqlite3.connect(sovereignty.db_path) as db:
        remaining_notices = db.execute(
            "SELECT id FROM in_app_messages WHERE channel = 'digest'"
        ).fetchall()
    assert remaining_notices == []
    restored_service = ProactivityService(data_dir, push_sender=_discard_push)
    restored_job = restored_service.get_job(job_id)
    assert restored_job is not None
    assert restored_job["message"] is None
    assert restored_service.in_app_messages() == []


def test_overlapping_concurrent_deliveries_keep_independent_live_admission_clocks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sol R2 P1 #6: overlapping deliver() calls on two threads never clobber admission clocks."""
    from therapy.dialogue import outreach as outreach_mod

    t0 = datetime(2026, 7, 15, 12, 0, tzinfo=UTC)
    clock_now = [t0]
    monkeypatch.setattr(outreach_mod, "_utc_now", lambda: clock_now[0])

    model = UserModel(tmp_path)
    node_id, _insight_id = _seed_proposed_node(model, "Short naps recharge afternoon focus.")

    a_entered = threading.Event()
    b_entered = threading.Event()
    a_exited = threading.Event()
    sent_by_job: dict[str, int] = {}
    lock = threading.Lock()

    def overlapping_sender(
        _subscription: dict[str, object],
        payload: str,
        *,
        urgency: str = "normal",
        ttl: int = 0,
    ) -> None:
        del urgency, ttl
        import json as _json

        jid = str(_json.loads(payload).get("job_id") or "")
        with lock:
            sent_by_job[jid] = sent_by_job.get(jid, 0) + 1
            count = sent_by_job[jid]
        if jid == job_a and count == 1:
            # A entered first; hold until B also enters its delivery context, then let A finish & exit first!
            a_entered.set()
            assert b_entered.wait(timeout=5.0)
        elif jid == job_b and count == 1:
            # B entered second; signal A to finish and exit, then advance clock before B's device 2 check!
            b_entered.set()
            assert a_exited.wait(timeout=5.0)
            clock_now[0] = t0 + timedelta(hours=1)

    service = ProactivityService(tmp_path, model=model, push_sender=overlapping_sender)
    with sqlite3.connect(service.db_path) as db, db:
        db.execute(
            "UPDATE nodes SET revalidation_due_at = ? WHERE id = ?",
            ((t0 + timedelta(minutes=30)).isoformat(), node_id),
        )
    service.subscribe("https://push.example/phone", "key-1", "auth-1")
    service.subscribe("https://push.example/tablet", "key-2", "auth-2")
    _enable_channel(service, "push", schedule_time="15:00")

    job_a = service.enqueue("push", t0, idempotency_key="overlap-a")
    job_b = service.enqueue("push", t0, idempotency_key="overlap-b")

    errors: list[BaseException] = []

    def run_a() -> None:
        try:
            service.deliver(job_a)
        except BaseException as exc:
            errors.append(exc)
        finally:
            a_exited.set()

    thread_a = threading.Thread(target=run_a)
    thread_a.start()
    try:
        assert a_entered.wait(timeout=5.0)
        service.deliver(job_b)
    finally:
        thread_a.join(timeout=10.0)

    assert not errors, errors
    assert sent_by_job.get(job_b) == 1, (
        "job_b's live admission clock was clobbered when earlier-started job_a exited!"
    )


def test_blocking_one_suggested_reading_preserves_other_authorized_reading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sol R3 P0 #1: blocking one suggested reading keeps other authorized readings visible."""
    from tests.suites.unit.test_research_digest import ConceptEmbedder
    from therapy.knowledge import research
    from therapy.knowledge.research import ResearchKB

    backend = ConceptEmbedder()

    def _backend(_dir: Path) -> ConceptEmbedder:
        return backend

    monkeypatch.setattr(research, "backend_for", _backend)

    now = datetime(2026, 7, 15, 20, tzinfo=UTC)
    model = UserModel(tmp_path)
    model.add_user_statement("pattern", "Starting a task is easier alongside someone.")
    kb = ResearchKB(tmp_path)
    kb.ingest("Body doubling guide", "Brown 2021", "Task initiation with company.")
    kb.ingest("Checklist handbook", "Silva 2022", "Task initiation with checklists.")

    service = ProactivityService(tmp_path, model=model, push_sender=_discard_push)
    _enable_channel(service, "digest")
    job_id = service.enqueue(
        "digest", now, idempotency_key="two-readings", payload={"period": "2026-W29"}
    )
    assert service.deliver(job_id, now=now)["state"] == "delivered"
    initial = str(service.digests(now=now)[0]["content"])
    assert "Body doubling guide" in initial
    assert "Checklist handbook" in initial

    # Block ONLY one reading source: the other reading and the notice MUST survive!
    model.add_boundary("never_initiate", "Body doubling")
    after_digests = service.digests(now=now)
    assert len(after_digests) == 1
    after_content = str(after_digests[0]["content"])
    assert "Body doubling guide" not in after_content
    assert "Checklist handbook" in after_content
    assert len(service.in_app_messages(now=now)) == 1
    job_after = service.get_job(job_id, now=now)
    assert job_after is not None
    assert "Checklist handbook" in str(job_after["message"] or "")
    assert "Body doubling guide" not in str(job_after["message"] or "")

    # Blocking the second reading as well hides the digest cleanly.
    model.add_boundary("never_initiate", "Checklist handbook")
    assert service.digests(now=now) == []
    assert service.in_app_messages(now=now) == []


def test_legacy_digest_stays_visible_overnight_across_relative_date_change(
    tmp_path: Path,
) -> None:
    """Sol R3 P0 #2: legacy digests rendered as 'Earlier today' remain visible the next day."""
    import json as _json

    from therapy.knowledge.reflection_writer import ReflectionPayload, render_reflection

    day1 = datetime(2026, 7, 15, 18, 0, tzinfo=UTC)
    day2 = day1 + timedelta(days=1)
    quote_ts = (day1 - timedelta(hours=2)).isoformat()
    model = UserModel(tmp_path)
    store = MemoryStore(tmp_path)
    sid = store.create_session()
    with sqlite3.connect(store.db_path) as db, db:
        db.execute("UPDATE sessions SET started_at = ? WHERE id = ?", (quote_ts, sid))
    node_id: int | None = None
    for index in range(3):
        node_id = model.upsert_node(
            "pattern",
            "Morning stretches keep my shoulders loose.",
            quotes=[
                {
                    "text": f"Quote {index}: stretching helped today",
                    "language": "en",
                    "session_id": sid,
                }
            ],
            session_id=sid if index == 0 else f"other-{index}",
        )
    assert node_id is not None
    with sqlite3.connect(store.db_path) as db, db:
        db.execute(
            "UPDATE claim_evidence SET observed_at = ? WHERE claim_kind = 'node' AND claim_id = ?",
            (quote_ts, node_id),
        )
    assert model.propose(node_id)
    insights = InsightService(model)
    insights.sync_proposals()
    insights.ensure_reflection_payloads()
    rec = insights.list()[0]
    insight_id = str(rec["id"])
    with sqlite3.connect(store.db_path) as db:
        raw_payload = str(
            db.execute(
                "SELECT note_payload_json FROM pending_insights WHERE id = ?",
                (insight_id,),
            ).fetchone()[0]
        )
    payload_obj = cast(ReflectionPayload, _json.loads(raw_payload))
    assert "Earlier today" in render_reflection(payload_obj, now=day1)
    assert "Yesterday" in render_reflection(payload_obj, now=day2)

    service = ProactivityService(tmp_path, model=model, push_sender=_discard_push)
    _enable_channel(service, "digest")
    job_id = service.enqueue("digest", day1, idempotency_key="legacy-overnight")
    assert service.deliver(job_id, now=day1)["state"] == "delivered"
    with sqlite3.connect(service.db_path) as db, db:
        db.execute("UPDATE digests SET insight_ids_json = NULL WHERE job_id = ?", (job_id,))

    day1_digests = service.digests(now=day1)
    assert len(day1_digests) == 1
    assert "Earlier today" in str(day1_digests[0]["content"])

    # Next day, without any permission change, the legacy digest MUST still be visible!
    day2_digests = service.digests(now=day2)
    assert len(day2_digests) == 1
    assert "Earlier today" in str(day2_digests[0]["content"])
    assert len(service.in_app_messages(now=day2)) == 1
    day2_job = service.get_job(job_id, now=day2)
    assert day2_job is not None
    assert "Earlier today" in str(day2_job["message"] or "")

    # Dismissing the reflection on day 2 STILL immediately hides it!
    assert insights.dismiss(insight_id)
    assert service.digests(now=day2) == []
    assert service.in_app_messages(now=day2) == []
    day2_dismissed = service.get_job(job_id, now=day2)
    assert day2_dismissed is not None
    assert day2_dismissed["message"] is None


def test_legacy_multiline_quote_with_live_citation_and_unmatched_bullet_cannot_spoof_readings(
    tmp_path: Path,
) -> None:
    """Sol R4 P0: a legacy quote embedding a live citation + unmatched bullet never passes as readings."""
    from therapy.knowledge.research import ResearchKB

    now = datetime(2026, 7, 15, 20, tzinfo=UTC)
    model = UserModel(tmp_path)
    kb = ResearchKB(tmp_path)
    kb.ingest("Body doubling guide", "Brown 2021", "Task initiation with company.")
    live_citation = "• [Body doubling guide, #section-document-block-1], Brown 2021"

    _node_id, insight_id = _seed_proposed_node(model, "Evening journaling clears my head.")
    service = ProactivityService(tmp_path, model=model, push_sender=_discard_push)
    _enable_channel(service, "digest")
    job_id = service.enqueue("digest", now, idempotency_key="legacy-mixed-spoof")
    assert service.deliver(job_id, now=now)["state"] == "delivered"

    # Legacy digest (insight_ids_json=NULL) whose multiline quote embeds BOTH a real live citation
    # AND an unmatched bullet after a spoofed `Suggested reading` line.
    spoofed_content = (
        "Reflection digest\n"
        "• Evening journaling clears my head.\n\n"
        "Suggested reading\n"
        f"{live_citation}\n"
        "• Unmatched private line from quote"
    )
    with sqlite3.connect(service.db_path) as db, db:
        db.execute(
            "UPDATE digests SET insight_ids_json = NULL, content = ? WHERE job_id = ?",
            (spoofed_content, job_id),
        )

    assert InsightService(model).dismiss(insight_id)
    assert service.digests(now=now) == []
    assert service.in_app_messages(now=now) == []
    job_after = service.get_job(job_id, now=now)
    assert job_after is not None
    assert job_after["message"] is None
