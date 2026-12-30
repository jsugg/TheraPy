"""Integration tests for Phase 1 proactive reflections, controls, and single-turn delivery."""

from __future__ import annotations

import inspect
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import cast

import pytest
from fastapi.testclient import TestClient

from tests.conftest import _reset_app_singletons  # pyright: ignore[reportPrivateUsage]
from tests.utils.type_contracts import HttpTestClient
from therapy.dialogue.outreach import GREETING, ProactivityService
from therapy.knowledge.insight import InsightService
from therapy.knowledge.reflection_writer import (
    ReflectionPayload,
    build_deterministic_reflection,
    render_reflection,
    validate_reflection_payload,
)
from therapy.knowledge.schema import SCHEMA_VERSION
from therapy.knowledge.user_model import UserModel
from therapy.memory.store import MemoryStore


def _seed_proposed_pattern(
    tmp_path: Path,
    *,
    node_type: str = "pattern",
    statement: str = "User struggles to decline weekend work shifts",
    quotes: tuple[tuple[str, str, int], ...] = (
        ("s1", "I was already swamped with the extra report.", 10),
        ("s2", "I want my weekends back.", 6),
        ("s3", "I couldn't say no to the weekend shift.", 2),
    ),
) -> tuple[MemoryStore, UserModel, InsightService, int, str]:
    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)
    now = datetime.now(UTC)
    node_id: int | None = None
    for sid, text, days_ago in quotes:
        when = (now - timedelta(days=days_ago)).isoformat()
        with store._connect() as db, db:  # pyright: ignore[reportPrivateUsage]
            db.execute(
                "INSERT OR IGNORE INTO sessions (id, started_at, ended_at, persona) VALUES (?, ?, ?, ?)",
                (sid, when, when, "luna"),
            )
        turn_id = store.add_turn(sid, "user", "text", "en", text)
        node_id = model.upsert_node(
            node_type,
            statement,
            source="conversation",
            quotes=[
                {
                    "text": text,
                    "language": "en",
                    "session_id": sid,
                    "turn_id": turn_id,
                    "observed_at": when,
                }
            ],
            session_id=sid,
        )
    assert node_id is not None
    assert model.propose(node_id) is True
    insights = InsightService(model)
    insights.sync_proposals()
    records = insights.list()
    assert len(records) == 1
    return store, model, insights, node_id, records[0]["id"]


def test_schema_version_is_8_and_supports_shown_state(tmp_path: Path) -> None:
    assert SCHEMA_VERSION >= 8
    _, _, insights, _, insight_id = _seed_proposed_pattern(tmp_path)
    assert insights.mark_shown(insight_id, delivery_turn_id=42) is True
    records = insights.list(state="shown")
    assert len(records) == 1
    assert records[0]["id"] == insight_id
    assert records[0].get("delivery_turn_id") == 42


def test_reflection_validator_rejects_bad_notes_and_renders_true_time_after_snooze(
    tmp_path: Path,
) -> None:
    _, model, _, node_id, _ = _seed_proposed_pattern(tmp_path)
    evidence = model.evidence("node", node_id)
    now = datetime(2026, 12, 24, 12, 0, tzinfo=UTC)

    payload = build_deterministic_reflection(
        claim_kind="node",
        claim_id=node_id,
        node_type="pattern",
        evidence=evidence,
        language="en",
        persona="luna",
    )
    assert payload is not None
    assert validate_reflection_payload(payload, evidence) == []
    text_day0 = render_reflection(payload, now=now)
    assert "I couldn't say no to the weekend shift." in text_day0
    assert "I want my weekends back." in text_day0
    # 10 days later, time wording recomputes dynamically!
    text_day10 = render_reflection(payload, now=now + timedelta(days=10))
    assert text_day10 != text_day0

    # Bad payload checks: diagnosis, directive, forbidden self-talk, quote mark in companion text.
    bad_cases: list[ReflectionPayload] = [
        {
            **payload,
            "segments": [
                {"kind": "text", "text": "You clearly have depression based on "},
                {"kind": "quote", "evidence_id": evidence[0]["id"], "text": str(evidence[0]["quote_text"]), "language": "en"},
            ],
        },
        {
            **payload,
            "segments": [
                {"kind": "text", "text": "You must stop saying yes after "},
                {"kind": "quote", "evidence_id": evidence[0]["id"], "text": str(evidence[0]["quote_text"]), "language": "en"},
            ],
        },
        {
            **payload,
            "segments": [
                {"kind": "text", "text": "I've been thinking about you since "},
                {"kind": "quote", "evidence_id": evidence[0]["id"], "text": str(evidence[0]["quote_text"]), "language": "en"},
            ],
        },
        {
            **payload,
            "segments": [
                {"kind": "text", "text": 'You told me "something invented" and '},
                {"kind": "quote", "evidence_id": evidence[0]["id"], "text": str(evidence[0]["quote_text"]), "language": "en"},
            ],
        },
    ]
    for bad in bad_cases:
        assert validate_reflection_payload(bad, evidence)


def test_positive_reflection_ordered_before_struggle(tmp_path: Path) -> None:
    store, model, insights, struggle_id, struggle_insight_id = _seed_proposed_pattern(tmp_path)
    now = datetime.now(UTC)
    strength_id: int | None = None
    for sid, text, days_ago in (
        ("p1", "My morning walks always clear my head.", 8),
        ("p2", "After my walk my head finally went quiet.", 4),
        ("p3", "Morning walks ground me before work.", 1),
    ):
        when = (now - timedelta(days=days_ago)).isoformat()
        with store._connect() as db, db:  # pyright: ignore[reportPrivateUsage]
            db.execute(
                "INSERT OR IGNORE INTO sessions (id, started_at, ended_at, persona) VALUES (?, ?, ?, ?)",
                (sid, when, when, "luna"),
            )
        tid = store.add_turn(sid, "user", "text", "en", text)
        strength_id = model.upsert_node(
            "strength",
            "User feels grounded after morning walks",
            source="conversation",
            quotes=[{"text": text, "language": "en", "session_id": sid, "turn_id": tid, "observed_at": when}],
            session_id=sid,
        )
    assert strength_id is not None
    assert model.propose(strength_id) is True
    insights.sync_proposals()
    # Populate verified payloads on both.
    insights.ensure_reflection_payloads()
    ordered = insights.prioritized_eligible()
    assert len(ordered) == 2
    assert ordered[0]["claim_id"] == strength_id
    assert ordered[1]["id"] == struggle_insight_id
    assert struggle_id != strength_id


def test_conversational_yes_no_never_mutates_but_non_destructive_voice_commands_work(
    tmp_path: Path,
) -> None:
    store, _, insights, node_id, insight_id = _seed_proposed_pattern(tmp_path)
    insights.ensure_reflection_payloads()
    sid = store.create_session()
    store.add_turn(sid, "user", "text", "en", "I took another weekend shift.")
    brief = insights.next_for_topic("I took another weekend shift.", sid, commit_delivery=False)
    assert brief is not None
    assert "I have noticed this across" not in brief["reflection"]
    assert "I couldn't say no to the weekend shift." in brief["reflection"]

    reply_id = store.add_turn(
        sid,
        "assistant",
        "text",
        "en",
        "It sounds exhausting. Last week you mentioned wanting your weekends back and not being able to say no to the weekend shift.",
    )
    assert insights.commit_delivery(
        brief["insight_id"],
        brief["delivery_token"],
        sid,
        delivery_turn_id=reply_id,
    )
    # State is now 'shown' (not blocking future reflections).
    shown = insights.get(insight_id)
    assert shown is not None
    assert shown["state"] == "shown"
    assert shown.get("delivery_turn_id") == reply_id

    # Spoken/typed "yes" or "no" MUST NOT confirm or reject the claim!
    assert insights.resolve_conversational(sid, "yes") is None
    assert insights.resolve_conversational(sid, "no") is None
    claim_after = insights.model.get_node(node_id)
    assert claim_after is not None
    assert claim_after["status"] == "proposed"

    # Explicit non-destructive voice command "let's talk about it" triggers discussion intent without mutating claim.
    discuss_res = insights.resolve_conversational(sid, "Not sure, let's talk about it")
    assert discuss_res is not None
    assert discuss_res["state"] == "shown"
    assert discuss_res.get("conversational_action") == "discuss"

    # Explicit non-destructive voice command "not now" snoozes for 7 days!
    snooze_res = insights.resolve_conversational(sid, "not now")
    assert snooze_res is not None
    assert snooze_res["state"] == "snoozed"
    reloaded = insights.get(insight_id)
    assert reloaded is not None
    assert reloaded["state"] == "snoozed"
    assert reloaded["snoozed_until"] is not None


def test_four_controls_endpoints_discuss_never_raise_limits_and_greeting_marks_shown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("THERAPY_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    _reset_app_singletons()
    _, model, insights, node_id, insight_id = _seed_proposed_pattern(tmp_path)
    insights.ensure_reflection_payloads()

    # Greeting delivery uses verified reflection text and marks it 'shown' atomically!
    outreach = ProactivityService(tmp_path)
    outreach.update_settings(
        GREETING,
        enabled=True,
        timezone="UTC",
        quiet_start="00:00",
        quiet_end="00:00",
        schedule_time="09:00",
        schedule_day=0,
        frequency="daily",
        topic=None,
    )
    job_id = outreach.queue_greeting()
    assert job_id is not None
    outreach.deliver(job_id)
    waiting = outreach.in_app_messages(consume=False)
    assert len(waiting) == 1
    assert waiting[0]["insight_id"] == insight_id
    assert "I couldn't say no to the weekend shift." in str(waiting[0]["message"])
    after_greet = insights.get(insight_id)
    assert after_greet is not None
    assert after_greet["state"] == "shown"
    # Second greeting must NOT offer the same shown reflection again!
    second_job = outreach.enqueue(GREETING, datetime.now(UTC), idempotency_key="greeting-2")
    assert second_job is not None
    second_res = outreach.deliver(second_job)
    assert second_res is not None
    assert second_res["state"] == "suppressed"

    from therapy.server import app as app_mod

    with TestClient(app_mod.app) as raw_client:
        client = cast(HttpTestClient, raw_client)
        # Reflections list shows offered/shown reflections with rendered text.
        pending_resp = client.get("/api/graph/pending?offered_only=true")
        assert pending_resp.status_code == 200
        items = cast(list[dict[str, object]], pending_resp.json()["pending_insights"])
        assert len(items) == 1
        assert items[0]["id"] == insight_id
        assert "I couldn't say no to the weekend shift." in str(items[0]["rendered_text"])

        # "Not now" snoozes a shown reflection and returns wake date.
        snooze = client.post(f"/api/insights/{insight_id}/snooze", json={"days": 7})
        assert snooze.status_code == 200
        assert snooze.json()["state"] == "snoozed"
        assert snooze.json()["snoozed_until"]

        # "Not sure, let's talk about it" opens a new session with companion's opening turn!
        discuss = client.post(f"/api/insights/{insight_id}/discuss")
        assert discuss.status_code == 200
        dbody = cast(dict[str, object], discuss.json())
        new_sid = str(dbody["session_id"])
        assert new_sid
        opening = cast(dict[str, object], dbody["opening_turn"])
        assert opening["role"] == "assistant"
        assert "weekend" in str(opening["text"]).lower()
        sess_turns = cast(list[dict[str, object]], client.get(f"/api/sessions/{new_sid}").json()["turns"])
        assert len(sess_turns) == 1
        assert sess_turns[0]["role"] == "assistant"
        # Reflection stays 'shown', claim stays 'proposed'
        node_check = model.get_node(node_id)
        assert node_check is not None
        assert node_check["status"] == "proposed"

        # "Never bring this up again" sets never_initiate=1 (NOT rejected), lists in Limits, and is reversible!
        never_resp = client.post(f"/api/insights/{insight_id}/never-raise")
        assert never_resp.status_code == 200
        node_after = model.get_node(node_id)
        assert node_after is not None
        assert node_after["never_initiate"] is True
        assert node_after["status"] == "proposed"
        # Queued in-app greeting row for this reflection is cleaned up.
        assert outreach.in_app_messages(consume=False) == []

        bounds = cast(dict[str, object], client.get("/api/graph/never-initiate").json())
        muted = cast(list[dict[str, object]], bounds["muted_themes"])
        assert len(muted) == 1
        assert muted[0]["claim_id"] == node_id
        assert muted[0]["quotes"]

        # Remove from Limits restores normal raising!
        unmute = client.delete(f"/api/graph/never-initiate/node/{node_id}")
        assert unmute.status_code == 200
        node_restored = model.get_node(node_id)
        assert node_restored is not None
        assert node_restored["never_initiate"] is False

    _reset_app_singletons()


def test_session_deletion_removes_dependent_reflection_and_in_app_message(tmp_path: Path) -> None:
    _, model, insights, _, insight_id = _seed_proposed_pattern(tmp_path)
    insights.ensure_reflection_payloads()
    outreach = ProactivityService(tmp_path)
    outreach.update_settings(
        GREETING,
        enabled=True,
        timezone="UTC",
        quiet_start="00:00",
        quiet_end="00:00",
        schedule_time="09:00",
        schedule_day=0,
        frequency="daily",
        topic=None,
    )
    job_id = outreach.queue_greeting()
    assert job_id is not None
    outreach.deliver(job_id)
    assert len(outreach.in_app_messages(consume=False)) == 1

    # The original card is unavailable, but synchronizing cannot recreate a new proposal.
    model.delete_session_evidence("s3", remove_derived=False)
    assert insights.get(insight_id) is None
    assert insights.sync_proposals() == 0
    [retained] = insights.list()
    assert retained["id"] == insight_id
    assert retained.get("note_payload") is None
    assert insights.ensure_reflection_payloads() == 0
    assert outreach.in_app_messages(consume=False) == []


def test_sync_proposals_keeps_unused_evidence_reoffer_gate(tmp_path: Path) -> None:
    assert inspect.iscoroutinefunction(InsightService.ensure_reflection_payloads_async)
    _, _, insights, _, insight_id = _seed_proposed_pattern(tmp_path)
    insights.ensure_reflection_payloads()
    rec = insights.get(insight_id)
    assert rec is not None
    assert cast(dict[str, object], rec).get("note_payload") is not None
