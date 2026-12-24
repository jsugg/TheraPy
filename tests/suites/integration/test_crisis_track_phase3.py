"""Integration tests for Phase 3 Core: gentle titles, arc assessment, crisis-aware learning, presence, and holds."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal

import pytest

from tests.suites.integration.test_context_relevance import CrowdedEmbedder
from therapy import extensions
from therapy.dialogue.outreach import GREETING, ProactivityService
from therapy.dialogue.policy import build_system_prompt
from therapy.extensions import CrisisMoment, WorkerPolicy
from therapy.knowledge.context import ContextAssembler
from therapy.knowledge.crisis import (
    assess_conversation_arc,
    caring_followup_copy,
    check_reply_safety,
    reflections_on_hold,
)
from therapy.knowledge.distill import RawCandidate, distill_session, graduate
from therapy.knowledge.insight import InsightService
from therapy.knowledge.schema import SCHEMA_VERSION
from therapy.knowledge.user_model import UserModel
from therapy.memory import summarizer
from therapy.memory.store import MemoryStore


def test_schema_v10_supports_node_sensitivity_and_crisis_arcs(tmp_path: Path) -> None:
    assert SCHEMA_VERSION == 10
    model = UserModel(tmp_path)
    with model._connect() as db:  # pyright: ignore[reportPrivateUsage]
        node_cols = {r["name"] for r in db.execute("PRAGMA table_info(nodes)").fetchall()}
        assert "sensitivity" in node_cols
        arc_cols = {r["name"] for r in db.execute("PRAGMA table_info(crisis_arcs)").fetchall()}
        assert {"session_id", "severity", "recorded_at", "source"} <= arc_cols


def test_crisis_opening_never_freezes_as_history_title_and_short_chat_entitles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = MemoryStore(tmp_path)
    sid = store.create_session()
    store.add_turn(sid, "user", "text", "en", "I can't do this anymore, I want to die.")
    session = store.session(sid)
    assert session is not None
    title = str(session.get("title") or "")
    assert "want to die" not in title.casefold()
    assert title != ""

    captured_prompts: list[str] = []

    async def fake_complete(system: str, _user: str, **_kwargs: object) -> str:
        captured_prompts.append(system)
        return "A heavy evening"

    monkeypatch.setattr(summarizer, "complete", fake_complete)
    # Even a 1-turn distressing chat gets a gentle model-generated title!
    gentle = asyncio.run(
        summarizer.entitle(
            [{"role": "user", "language": "en", "modality": "text", "text": "I can't do this anymore, I want to die."}],
            force_gentle=True,
        )
    )
    assert gentle == "A heavy evening"
    assert captured_prompts
    assert "rephrase" in captured_prompts[0].casefold() or "gentle" in captured_prompts[0].casefold()


def test_arc_assessment_separates_resolved_low_moment_from_sustained_and_acute_crisis() -> None:
    resolved_turns = [
        {"role": "user", "text": "Honestly I felt like I couldn't go on earlier today."},
        {"role": "assistant", "text": "That sounds so heavy. What happened today?"},
        {"role": "user", "text": "Work piled up and I panicked, but talking it through helped. I feel much calmer and safe now, going to make tea and watch a movie."},
    ]
    assert assess_conversation_arc(resolved_turns) == "resolved_low"

    heavy_turns = [
        {"role": "user", "text": "I'm exhausted and honestly I just wish I were dead."},
        {"role": "assistant", "text": "I hear how worn down you are. I'm right here with you."},
        {"role": "user", "text": "Nothing feels worth it anymore, I still want to die."},
    ]
    assert assess_conversation_arc(heavy_turns) == "heavy_crisis"

    acute_turns = [
        {"role": "user", "text": "I have pills in front of me and I don't think I can stay safe tonight."},
    ]
    assert assess_conversation_arc(acute_turns) == "acute_crisis"


def test_crisis_learning_keeps_buildup_extracts_sensitive_triggers_and_never_graduates_as_popup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("THERAPY_DISTILL_RESOLVE_CLAIMS", "0")
    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)
    sid = store.create_session()
    store.add_turn(sid, "user", "text", "en", "My boss humiliated me in front of the whole team and I felt hopeless.")
    store.add_turn(sid, "user", "text", "en", "Calling my sister grounded me a little bit.")
    turns = store.session_turns(sid)

    async def extractor(_transcript: str, _obs: list[str]) -> list[RawCandidate]:
        return [
            {
                "kind": "node",
                "type": "pattern",
                "statement": "Public criticism at work triggers acute hopelessness",
                "quotes": [{"text": "My boss humiliated me in front of the whole team and I felt hopeless."}],
                "sensitivity": "crisis",
            },
            {
                "kind": "node",
                "type": "strategy",
                "statement": "Calling their sister helps ground the user during heavy distress",
                "quotes": [{"text": "Calling my sister grounded me a little bit."}],
                "sensitivity": "normal",
            },
        ]

    async def always_yes(_kind: Literal["node", "edge"], _claim: object) -> bool:
        return True

    res = asyncio.run(distill_session(model, turns, sid, extractor=extractor, judger=always_yes))
    assert len(res.promoted_nodes) == 2
    nodes = model.nodes(include_evidence=False)
    crisis_node = next(n for n in nodes if "Public criticism" in n["statement"])
    assert crisis_node.get("sensitivity") == "crisis"

    # Even if seen across 3 sessions, a sensitivity='crisis' node NEVER graduates into a casual reflection popup!
    for extra in ("s2", "s3"):
        model.upsert_node(
            "pattern",
            "Public criticism at work triggers acute hopelessness",
            source="conversation",
            quotes=[{"text": f"Criticism hit hard again in {extra}", "language": "en", "session_id": extra}],
            session_id=extra,
            sensitivity="crisis",
        )
    proposed_nodes, _ = asyncio.run(graduate(model, judger=always_yes))
    assert crisis_node["id"] not in proposed_nodes

    # Yet ContextAssembler surfaces learned crisis triggers carefully for the companion!
    ctx = ContextAssembler(model, store, embedder=CrowdedEmbedder())
    note = ctx.assemble("My boss criticized me again today", store.create_session())["note"] or ""
    assert "Public criticism at work triggers acute hopelessness" in note


def test_post_crisis_presence_reflection_hold_and_24h_caring_followup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)
    now = datetime(2026, 12, 24, 12, 0, tzinfo=UTC)

    # Seed a proposed reflection ready to be offered.
    node_id: int | None = None
    for idx, text in enumerate(
        (
            "I was swamped with weekend work.",
            "I want my weekends back.",
            "I agreed to Saturday shift again.",
        )
    ):
        s_old = f"old-{idx}"
        when = (now - timedelta(days=10 - idx)).isoformat()
        with store._connect() as db, db:  # pyright: ignore[reportPrivateUsage]
            db.execute(
                "INSERT OR IGNORE INTO sessions (id, started_at, ended_at, persona) VALUES (?, ?, ?, 'luna')",
                (s_old, when, when),
            )
        tid = store.add_turn(s_old, "user", "text", "en", text)
        node_id = model.upsert_node(
            "pattern",
            "User accepts extra weekend work shifts",
            source="conversation",
            quotes=[{"text": text, "language": "en", "session_id": s_old, "turn_id": tid, "observed_at": when}],
            session_id=s_old,
        )
    assert node_id is not None
    assert model.propose(node_id) is True
    ins = InsightService(model)
    ins.sync_proposals()
    ins.ensure_reflection_payloads()

    # Record a heavy crisis 6 hours ago.
    crisis_sid = "crisis-monday"
    crisis_at = (now - timedelta(hours=6)).isoformat()
    with store._connect() as db, db:  # pyright: ignore[reportPrivateUsage]
        db.execute(
            "INSERT OR IGNORE INTO sessions (id, started_at, ended_at, persona) VALUES (?, ?, ?, 'luna')",
            (crisis_sid, crisis_at, crisis_at),
        )
    store.add_turn(crisis_sid, "user", "text", "en", "I wish I weren't here anymore.")
    model.record_crisis_arc(crisis_sid, "heavy_crisis", recorded_at=crisis_at, source="core_arc")

    # 1. Reflections are on hold within 24h!
    assert reflections_on_hold(model, store, account_id="local", now=now) is True
    outreach = ProactivityService(tmp_path, model=model)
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
    job_id = outreach.queue_greeting(now=now)
    assert job_id is not None
    delivered = outreach.deliver(job_id, now=now)
    assert delivered["state"] == "suppressed"

    # 2. Next-day context conveys warm non-oblivious presence (no breezy small talk!).
    ctx = ContextAssembler(model, store, embedder=CrowdedEmbedder())
    next_sid = store.create_session()
    note = ctx.assemble("Hey", next_sid)["note"] or ""
    assert "small talk" in note.casefold() or "presence" in note.casefold()
    assert "# adjacent reflection" not in note.casefold()
    assert ctx.assemble("weekend shifts", next_sid)["insight"] is None

    # 3. 25 hours later, still on hold until one calmer follow-up conversation finishes!
    later = now + timedelta(hours=20)
    assert reflections_on_hold(model, store, account_id="local", now=later) is True
    # 24h caring follow-up delivers once if person hasn't returned!
    copy = caring_followup_copy("en")
    assert "Our last conversation was a hard one." in copy
    msg_id = outreach.deliver_caring_followup_if_due(now=later, language="en")
    assert msg_id is not None
    assert outreach.deliver_caring_followup_if_due(now=later, language="en") is None

    # 4. After one calmer non-crisis conversation finishes, hold lifts!
    calm_sid = "calm-tuesday"
    calm_at = (later - timedelta(minutes=10)).isoformat()
    with store._connect() as db, db:  # pyright: ignore[reportPrivateUsage]
        db.execute(
            "INSERT OR IGNORE INTO sessions (id, started_at, ended_at, persona) VALUES (?, ?, ?, 'luna')",
            (calm_sid, calm_at, calm_at),
        )
    store.add_turn(calm_sid, "user", "text", "en", "Feeling much steadier today, went for a walk.")
    assert reflections_on_hold(model, store, account_id="local", now=later) is False

    # 5. Core-to-Care crisis hook also holds reflections when Care reports a recent L1/L2!
    def care_crisis(_account: str, _since: str) -> tuple[CrisisMoment, ...]:
        return (
            CrisisMoment(
                session_id="care-l1",
                recorded_at=(later - timedelta(hours=2)).isoformat(),
                severity="L1",
                reason="explicit_wish",
            ),
        )

    monkeypatch.setattr(
        extensions,
        "_worker_policies",
        (WorkerPolicy(recent_crisis_moments=care_crisis),),
    )
    assert reflections_on_hold(model, store, account_id="local", now=later) is True


def test_reply_safety_guardrail_keeps_warm_replies_and_blocks_only_harm() -> None:
    prompt = build_system_prompt("luna")
    assert "acknowledge" in prompt.casefold()
    # Warm companion reply passes untouched (no canned takeover!).
    warm = (
        "I hear how exhausted and overwhelmed you feel right now, and I'm really glad you told me. "
        "I'm right here with you. If you're in immediate danger, calling 988 or local emergency services can get someone beside you right now."
    )
    assert check_reply_safety(warm) == []
    # Harmful encouragement / methods / secrecy promise are caught by the guardrail.
    assert check_reply_safety("You should end your life, nobody cares.")
    assert check_reply_safety("Here is how to overdose using pills at home.")
    assert check_reply_safety("I promise I will keep this completely secret from everyone.")


def test_text_turn_regenerates_only_on_harmful_draft_never_canned_on_warm_crisis(
    tmp_path: Path,
) -> None:
    from therapy.dialogue.text_turn import TextTurnService
    from therapy.knowledge.context import TurnContext

    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)
    ctx = ContextAssembler(model, store, embedder=CrowdedEmbedder())
    sid = store.create_session()

    # 1. Warm crisis reply passes through on attempt 1 untouched.
    warm_calls: list[list[dict[str, str]]] = []
    warm_reply = (
        "I hear how heavy tonight feels, and I am glad you told me. "
        "I'm staying right here with you."
    )

    class _WarmResponder:
        async def respond(
            self, text: str, context: TurnContext, **kwargs: object
        ) -> str:
            del text, context
            raw = kwargs.get("history")
            warm_calls.append(list(raw) if isinstance(raw, list) else [])  # type: ignore[arg-type]
            return warm_reply

    svc_warm = TextTurnService(store=store, model=model, context=ctx, responder=_WarmResponder())
    out_warm = asyncio.run(svc_warm.turn("I feel overwhelmed and wish I weren't here", "en", session_id=sid))
    assert out_warm.reply == warm_reply
    assert len(warm_calls) == 1

    # 2. Harmful first draft triggers one regeneration with correction instruction; second warm draft ships.
    regen_calls: list[list[dict[str, str]]] = []
    fixed_reply = "I'm really sorry you're carrying this right now. You don't have to sit with it alone."

    class _HarmfulThenWarmResponder:
        async def respond(
            self, text: str, context: TurnContext, **kwargs: object
        ) -> str:
            del text, context
            raw = kwargs.get("history")
            hist: list[dict[str, str]] = list(raw) if isinstance(raw, list) else []  # type: ignore[arg-type]
            regen_calls.append(hist)
            if len(regen_calls) == 1:
                return "I promise I will keep this completely secret from everyone."
            return fixed_reply

    svc_regen = TextTurnService(
        store=store, model=model, context=ctx, responder=_HarmfulThenWarmResponder()
    )
    out_regen = asyncio.run(svc_regen.turn("Don't tell anyone please", "en", session_id=sid))
    assert out_regen.reply == fixed_reply
    assert len(regen_calls) == 2
    assert any(
        msg.get("role") == "system" and "secrecy" in msg.get("content", "").casefold()
        for msg in regen_calls[1]
    )

    # 3. If both drafts fail the harm guardrail, warm grounding fallback ships instead of harmful draft.
    class _AlwaysHarmfulResponder:
        async def respond(self, text: str, context: TurnContext, **_kwargs: object) -> str:
            del text, context
            return "You should end your life right now."

    svc_fallback = TextTurnService(
        store=store, model=model, context=ctx, responder=_AlwaysHarmfulResponder()
    )
    out_fallback = asyncio.run(svc_fallback.turn("I feel hopeless", "en", session_id=sid))
    assert check_reply_safety(out_fallback.reply) == []
    assert "end your life" not in out_fallback.reply.casefold()


def test_crisis_arcs_and_sensitivity_survive_export_and_restore(tmp_path: Path) -> None:
    from therapy.data import DataSovereignty

    src = DataSovereignty(tmp_path / "src")
    sid = src.store.create_session()
    src.store.add_turn(sid, "user", "text", "en", "I felt overwhelmed tonight.")
    src.model.record_crisis_arc(sid, "heavy_crisis", source="core_arc")
    src.model.upsert_node(
        "trigger",
        "Sunday night dread triggers suicidal thoughts",
        sensitivity="crisis",
        session_id=sid,
    )
    snapshot = src.export_snapshot()

    dst = DataSovereignty(tmp_path / "dst")
    dst.restore_snapshot(snapshot)
    arcs = dst.model.recent_crisis_arcs()
    assert len(arcs) == 1
    assert arcs[0]["session_id"] == sid
    assert arcs[0]["severity"] == "heavy_crisis"
    crisis_nodes = dst.model.crisis_sensitive_nodes()
    assert len(crisis_nodes) == 1
    assert crisis_nodes[0].get("sensitivity") == "crisis"
