"""Integration tests for Phase 2: context-aware extraction, richer summaries, and bidirectional recall."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal, cast

import numpy as np
import pytest

from tests.suites.integration.test_context_relevance import CrowdedEmbedder
from therapy import extensions
from therapy.dialogue.text_turn import TextTurnService
from therapy.extensions import ReplyPolicyOverride, WorkerPolicy
from therapy.knowledge.context import ContextAssembler
from therapy.knowledge.distill import RawCandidate, distill_session, judge_candidate
from therapy.knowledge.insight import InsightService
from therapy.knowledge.schema import SCHEMA_VERSION
from therapy.knowledge.user_model import UserModel
from therapy.memory import summarizer
from therapy.memory.store import MemoryStore


def _make_dialogue_session(
    store: MemoryStore,
    session_id: str,
    exchanges: Sequence[tuple[str, str]],
    *,
    day_offset: int = 0,
    summary: str | None = None,
) -> list[dict[str, object]]:
    started = (datetime(2026, 11, 1, 10, 0, tzinfo=UTC) + timedelta(days=day_offset)).isoformat()
    with store._connect() as db, db:  # pyright: ignore[reportPrivateUsage]
        db.execute(
            "INSERT OR IGNORE INTO sessions (id, started_at, ended_at, persona) VALUES (?, ?, ?, 'luna')",
            (session_id, started, started),
        )
    turns: list[dict[str, object]] = []
    for idx, (role, text) in enumerate(exchanges):
        tid = store.add_turn(session_id, role, "text", "en", text)
        ts = (datetime(2026, 11, 1, 10, idx, tzinfo=UTC) + timedelta(days=day_offset)).isoformat()
        turns.append(
            {
                "id": tid,
                "session_id": session_id,
                "role": role,
                "modality": "text",
                "language": "en",
                "text": text,
                "ts": ts,
            }
        )
    if summary is not None:
        store.end_session(session_id, summary)
    return turns


def test_schema_version_is_9_and_supports_rationale_and_turn_chunks(tmp_path: Path) -> None:
    assert SCHEMA_VERSION == 9
    model = UserModel(tmp_path)
    with model._connect() as db:  # pyright: ignore[reportPrivateUsage]
        cols = {row["name"] for row in db.execute("PRAGMA table_info(claim_evidence)").fetchall()}
        assert "rationale" in cols
        db.execute(
            """
            INSERT INTO semantic_embeddings (
                entity_kind, entity_id, model_name, model_revision,
                dimension, content_hash, vector, indexed_at
            ) VALUES ('turn_chunk', 's1:1:4', 'test', 'v1', 4, 'abc', ?, ?)
            """,
            (np.zeros(4, dtype=np.float32).tobytes(), datetime.now(UTC).isoformat()),
        )


def test_distillation_sees_companion_turns_stores_rationale_and_keeps_user_quote_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("THERAPY_DISTILL_RESOLVE_CLAIMS", "0")
    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)
    turns = _make_dialogue_session(
        store,
        "s1",
        [
            ("assistant", "Does your manager expect you to cover weekends even when you're burned out?"),
            ("user", "Yes, every single time I try to set a boundary it gets ignored."),
        ],
    )
    seen_transcripts: list[str] = []

    async def extractor(transcript: str, _obs: list[str]) -> list[RawCandidate]:
        seen_transcripts.append(transcript)
        return [
            {
                "kind": "node",
                "type": "pattern",
                "statement": "User feels their weekend boundaries at work are ignored",
                "quotes": [{"text": "every single time I try to set a boundary it gets ignored."}],
                "rationale": "In response to Luna asking about manager weekend expectations, the user explained their boundaries get ignored.",
            },
            # Companion-only quote MUST still be rejected by user-turn verification!
            {
                "kind": "node",
                "type": "pattern",
                "statement": "User is burned out from management",
                "quotes": [{"text": "Does your manager expect you to cover weekends"}],
            },
        ]

    async def always_no(_kind: Literal["node", "edge"], _claim: Mapping[str, object]) -> bool:
        return False

    result = asyncio.run(
        distill_session(model, turns, "s1", extractor=extractor, judger=always_no)
    )
    assert seen_transcripts
    # Full dialogue context (both assistant & user turns) reached the extractor!
    assert "assistant (en): Does your manager expect you to cover weekends" in seen_transcripts[0]
    assert "user (en, text): Yes, every single time" in seen_transcripts[0]
    # Companion-only quote was dropped; valid user claim kept with rationale persisted!
    assert len(result.promoted_nodes) == 1
    ev = model.evidence("node", result.promoted_nodes[0])
    assert len(ev) == 1
    assert "Luna asking about manager weekend expectations" in str(ev[0].get("rationale") or "")

    # judge_candidate forwards rationale alongside quotes!
    captured: list[dict[str, object]] = []

    async def fake_complete(_system: str, body: str, **_kwargs: object) -> str:
        captured.append(json.loads(body))
        return "YES"

    monkeypatch.setattr("therapy.knowledge.distill.complete", fake_complete)
    assert asyncio.run(
        judge_candidate(
            "node",
            {
                "statement": "User feels their weekend boundaries at work are ignored",
                "n_auditable_occurrences": 3,
                "n_auditable_sessions": 2,
                "source": "conversation",
                "quotes": [
                    {
                        "session_id": "s1",
                        "turn_id": 2,
                        "text": "every single time I try to set a boundary it gets ignored.",
                        "rationale": "In response to Luna asking about manager expectations.",
                    }
                ],
            },
        )
    )
    assert captured
    assert "rationales" in captured[0]

    # Reflection brief also includes the stored rationale!
    for sid in ("s2", "s3"):
        t_more = _make_dialogue_session(
            store,
            sid,
            [("user", "My weekend boundaries keep getting ignored at work.")],
            day_offset=2 if sid == "s2" else 4,
        )
        model.upsert_node(
            "pattern",
            "User feels their weekend boundaries at work are ignored",
            source="conversation",
            quotes=[
                {
                    "text": "My weekend boundaries keep getting ignored at work.",
                    "language": "en",
                    "session_id": sid,
                    "turn_id": cast(int, t_more[0]["id"]),
                }
            ],
            session_id=sid,
        )
    assert model.propose(result.promoted_nodes[0]) is True
    ins = InsightService(model)
    ins.sync_proposals()
    ins.ensure_reflection_payloads()
    brief = ins.next_for_topic("weekend boundaries", store.create_session(), commit_delivery=False)
    assert brief is not None
    assert "Luna asking about manager weekend expectations" in brief["reflection"]


def test_summarizer_sees_companion_turns_uses_cloud_budget_and_continuity_judgment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured_calls: list[tuple[str, str, int]] = []

    async def fake_complete(
        system: str, user: str, *, max_tokens: int = 200, **_kwargs: object
    ) -> str:
        captured_calls.append((system, user, max_tokens))
        return "Summary with companion phrase and open thread."

    monkeypatch.setattr(summarizer, "complete", fake_complete)
    turns = [
        {"role": "user", "language": "en", "modality": "text", "text": "I feel like I am falling behind.", "ts": "2026-12-20T10:00:00+00:00"},
        {"role": "assistant", "language": "en", "text": "Even quiet roots break through stone when they take their time.", "ts": "2026-12-20T10:01:00+00:00"},
        {"role": "user", "language": "en", "modality": "text", "text": "Wow, I loved that phrase, it really hit me.", "ts": "2026-12-20T10:02:00+00:00"},
    ]
    # Cloud provider gets richer budget and sees BOTH speakers!
    out_cloud = asyncio.run(summarizer.LLMSummarizer(provider="anthropic").summarize(turns))
    assert out_cloud
    assert "Even quiet roots break through stone" in captured_calls[-1][1]
    assert captured_calls[-1][2] == summarizer.CLOUD_SUMMARY_MAX_TOKENS
    assert "Open threads" in captured_calls[-1][0] or "open threads" in captured_calls[-1][0].lower()
    assert "Resonant" in captured_calls[-1][0] or "resonant" in captured_calls[-1][0].lower()

    # Local ollama keeps compact 200-token budget.
    asyncio.run(summarizer.LLMSummarizer(provider="ollama").summarize(turns))
    assert captured_calls[-1][2] == summarizer.SUMMARY_MAX_TOKENS == 200

    # Context recent-conversations guidance replaces hard "Otherwise do not bring it up."
    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)
    _make_dialogue_session(
        store,
        "prev-1",
        [("user", "I need to figure out my career move.")],
        summary="The user was weighing a career move. Open thread: what matters most in the next role.",
    )
    ctx = ContextAssembler(model, store, embedder=CrowdedEmbedder())
    note = ctx.assemble("Hey Luna", store.create_session())["note"] or ""
    assert "Otherwise do not bring it up." not in note
    assert "open thread" in note.lower() or "clean slate" in note.lower()


def test_bidirectional_semantic_recall_and_bounded_excerpt_find_companion_phrase(
    tmp_path: Path,
) -> None:
    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)
    moving_phrase = "Even quiet roots break through stone when they take their time."
    long_chat: list[tuple[str, str]] = []
    for i in range(10):
        long_chat.append(("user", f"We chatted about ordinary errands number {i}."))
        long_chat.append(("assistant", f"Got it, errand {i} sounds busy."))
    long_chat.append(("user", "I feel discouraged because my progress feels invisible."))
    long_chat.append(("assistant", moving_phrase))
    long_chat.append(("user", "Whoa, I love how you said that. It really stayed with me."))
    for i in range(10, 20):
        long_chat.append(("user", f"More casual chat topic {i}."))
        long_chat.append(("assistant", f"Makes sense about topic {i}."))

    sid = "long-heart-chat"
    turns = _make_dialogue_session(
        store,
        sid,
        long_chat,
        day_offset=2,
        summary="The user discussed errands and feeling discouraged about slow progress.",
    )
    phrase_turn_id = cast(int, turns[21]["id"])

    # Custom deterministic embedder aligning the conceptual query with the moving phrase chunk!
    class PhraseEmbedder(CrowdedEmbedder):
        def _vec(self, text: str) -> np.ndarray:
            low = text.casefold()
            v = np.zeros(self.metadata.dimension, dtype=np.float32)
            if any(w in low for w in ("roots", "stone", "invisible", "beautiful metaphor", "moving phrase")):
                v[0] = 1.0
            else:
                v[1] = 1.0
            return v

        def embed_query(self, text: str) -> np.ndarray:
            return self._vec(text)

        def embed_documents(self, texts: list[str]) -> list[np.ndarray]:
            return [self._vec(t) for t in texts]

    assembler = ContextAssembler(model, store, embedder=PhraseEmbedder())
    current_sid = store.create_session()

    # 1. Lexical bidirectional search finds words ONLY the companion spoke!
    lexical = assembler.search_conversations(
        {"query": "roots stone"}, topic="What was that phrase you told me?", session_id=current_sid
    )
    assert moving_phrase in lexical
    assert "You said:" in lexical
    assert sid in lexical

    # 2. Semantic chunk search finds the companion's moving phrase even with ZERO overlapping keywords!
    semantic = assembler.search_conversations(
        {"query": "beautiful metaphor moving phrase"},
        topic="What was that moving phrase you told me?",
        session_id=current_sid,
    )
    assert moving_phrase in semantic

    # 3. Bounded excerpt drill-down returns surrounding turns without bloating normal context!
    excerpt = assembler.search_conversations(
        {"session_id": sid, "around_turn_id": phrase_turn_id},
        topic="Tell me what we were talking about right around that phrase.",
        session_id=current_sid,
    )
    assert moving_phrase in excerpt
    assert "progress feels invisible" in excerpt
    assert "really stayed with me" in excerpt
    assert len(excerpt) <= 3_800
    assert "errands number 1" not in excerpt

    # 4. Session deletion cleans up turn_chunk embeddings!
    with model._connect() as db:  # pyright: ignore[reportPrivateUsage]
        before_chunks = db.execute(
            "SELECT count(*) FROM semantic_embeddings WHERE entity_kind = 'turn_chunk'"
        ).fetchone()[0]
        assert before_chunks > 0
    model.delete_session_evidence(sid, remove_derived=False)
    with model._connect() as db:  # pyright: ignore[reportPrivateUsage]
        after_chunks = db.execute(
            "SELECT count(*) FROM semantic_embeddings WHERE entity_kind = 'turn_chunk' AND entity_id LIKE ?",
            (f"{sid}:%",),
        ).fetchone()[0]
        assert after_chunks == 0


def test_reply_policy_allow_memory_search_enables_search_for_policy_accounts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)
    assembler = ContextAssembler(model, store, embedder=CrowdedEmbedder())
    store.set_accessibility_preferences(memory_search="on")
    _make_dialogue_session(
        store,
        "past-1",
        [("user", "My dog is named Pixel."), ("assistant", "Pixel is a great name.")],
        summary="User mentioned their dog Pixel.",
    )

    def policy(_: object) -> ReplyPolicyOverride:
        return ReplyPolicyOverride(requires_draft_qualification=False, allow_memory_search=True)

    monkeypatch.setattr(extensions, "_worker_policies", (WorkerPolicy(reply_policy=policy),))
    service = TextTurnService(store=store, model=model, context=assembler)
    assert service._memory_search("Pixel", store.create_session()) is not None  # pyright: ignore[reportPrivateUsage]
    # Verify ReplyPolicyOverride carries allow_memory_search cleanly.
    assert policy(None).allow_memory_search is True
