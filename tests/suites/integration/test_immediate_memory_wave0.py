"""Regression tests for Wave 0 immediate-memory and voice-reassembly fixes."""

from __future__ import annotations

import asyncio
import hmac
import json
import os
import sqlite3
import subprocess
import sys
from collections.abc import Mapping
from contextlib import closing
from pathlib import Path
from typing import Any, cast

import pytest

from tests.utils.type_contracts import HttpTestClient
from therapy.data import DataSovereignty
from therapy.dialogue.policy import rehydrated_turns
from therapy.knowledge.user_model import UserModel
from therapy.memory import MemoryStore
from therapy.memory.store import OBSERVATION_SEAL_VERSION


def _msg_content(message: object) -> str:
    if isinstance(message, dict):
        return str(cast(dict[str, object], message).get("content", ""))
    return ""


def _msg_role(message: object) -> str:
    if isinstance(message, dict):
        return str(cast(dict[str, object], message).get("role", ""))
    return ""


def test_stored_deadline_reply_settles_coalesced_members_for_http_history_and_admission(
    tmp_path: Path,
) -> None:
    """W0-5: binding a stored deadline reply settles covered_by_reply on earlier pieces."""
    store = MemoryStore(tmp_path)
    sid = store.create_session()
    pcm = b"\x01\x02" * 1600
    assert store.accept_voice_intake(sid, "ct-1", pcm, 16000) is not None
    assert store.accept_voice_intake(sid, "ct-2", pcm, 16000) is not None
    c1 = store.claim_voice_intake("ct-1", claimant="worker-1", lease_seconds=60.0)
    assert c1 is not None
    assert c1.claim_token is not None
    store.add_turn_once(
        sid,
        "user",
        "voice",
        "pt",
        "Cláusula C (deadline)",
        client_turn_id="ct-1",
        voice_intake_claim=c1.claim_token,
    )
    claimed_list = store.claim_pending_voice_intakes(
        sid,
        claimant="worker-1",
        lease_seconds=60.0,
        allow_behind_claims={"ct-1": c1.claim_token},
    )
    assert len(claimed_list) == 1
    c2 = claimed_list[0]
    assert c2 is not None
    assert c2.claim_token is not None
    store.add_turn_once(
        sid,
        "user",
        "voice",
        "pt",
        "Cláusula D (deadline)",
        client_turn_id="ct-2",
        voice_intake_claim=c2.claim_token,
    )
    # Pre-stored deadline note before binding to t1+t2.
    note_id = store.add_turn(sid, "assistant", "text", "pt", "Estou ouvindo, pode continuar.")
    res = store.answer_with_stored_reply(
        sid,
        note_id,
        {"ct-1": c1.claim_token, "ct-2": c2.claim_token},
    )
    assert res.verdict == "won"

    # Follow-up HTTP turn Q5 must be admissible (not blocked by unsettled t1)
    # AND its resolved_http_history must include BOTH t1 and t2!
    gen = store.transcript_generation()
    _, q5, _, _ = store.accept_http_turn(
        sid,
        "Qual foi a cláusula C?",
        "pt",
        submission_id="http-q5",
        expected_generation=gen,
    )
    admitted = store.admit_reconnect_answer(
        sid,
        q5.turn_id,
        "attempt-q5",
        hold_seconds=30.0,
        expected_generation=gen,
        oldest_first=True,
    )
    assert admitted is True, "t1 left unsettled by stored reply deadlocked HTTP admission"
    history_texts = [
        str(turn["text"]) for turn in store.resolved_http_history(sid, q5.turn_id)
    ]
    assert "Cláusula C (deadline)" in history_texts
    assert "Cláusula D (deadline)" in history_texts


def test_rehydrated_turns_never_splits_a_coalesced_voice_group_at_limit() -> None:
    """W0-6a: reconnect rehydration keeps all pieces of a covered_by_reply group together."""
    turns: list[dict[str, object]] = []
    tid = 1
    # 15 two-piece exchanges = 45 rows (> limit=40). Row index 5 (turns[-40]) lands on Piece B
    # of exchange #2 (leaving Piece A at index 4 just before the slice!).
    for ex in range(1, 16):
        p1_id = tid
        p2_id = tid + 1
        a_id = tid + 2
        tid += 3
        turns.append(
            {
                "id": p1_id,
                "role": "user",
                "text": f"Exchange {ex} Piece A",
                "covered_by_reply": a_id,
                "answers_turn_id": None,
            }
        )
        turns.append(
            {
                "id": p2_id,
                "role": "user",
                "text": f"Exchange {ex} Piece B",
                "covered_by_reply": None,
                "answers_turn_id": None,
            }
        )
        turns.append(
            {
                "id": a_id,
                "role": "assistant",
                "text": f"Reply {ex}",
                "covered_by_reply": None,
                "answers_turn_id": p2_id,
            }
        )
    # 45 rows; naive turns[-40:] starts at index 5 = "Exchange 2 Piece B" (splitting Exchange 2!).
    kept = rehydrated_turns(turns, limit=40)
    kept_texts = [str(t["text"]) for t in kept]
    assert "Exchange 2 Piece B" in kept_texts
    assert "Exchange 2 Piece A" in kept_texts, "rehydrated_turns split Exchange 2 across cutoff"


def test_coalesced_voice_prompt_keeps_all_notes_before_first_piece_on_anthropic_and_ollama() -> None:
    """W0-1: memory, language, plain-text, and single continuation note stay before Piece 1."""
    from pipecat.adapters.services.anthropic_adapter import AnthropicLLMAdapter
    from pipecat.processors.aggregators.llm_context import LLMContext

    from therapy.dialogue.language_choice import ReplyLanguage
    from therapy.dialogue.modality import ReplyModality
    from therapy.integrations.pipecat import pipeline
    from therapy.integrations.pipecat.dialogue_context import DialogueContext
    from therapy.knowledge.context import MEMORY_MARKER

    base = LLMContext(
        messages=[
            {"role": "system", "content": "You are Luna."},
            {"role": "user", "content": "Oi"},
            {"role": "assistant", "content": "Oi! Como você está?"},
            # Simulate TurnRelay injecting MEMORY_MARKER before the new user pieces arrived.
            {"role": "system", "content": f"{MEMORY_MARKER}\n- Confirmed: lives in Porto."},
        ]
    )
    ctx = DialogueContext(base)
    ctx.identify_tail([1, 2])
    ctx.install_words(3, "user", "Hoje eu acordei muito ansiosa por causa da apresentação")
    ctx.install_words(4, "user", "porque meu chefe pediu para mudar todos os slides")
    ctx.install_words(5, "user", "e eu só tenho até meio-dia para terminar tudo.")

    # Simulate two successive FloorHoldPark takeovers (Piece 1 held -> Piece 2 -> Piece 3).
    held_ctx_1 = DialogueContext(ctx)
    held_ctx_1.restrict(3)
    held_1 = pipeline._ReplyRequestFrame(  # pyright: ignore[reportPrivateUsage]
        context=held_ctx_1,
        history_through_row=3,
        voice_turns=(
            pipeline._VoiceReplyTurn(3, "ct-p1", "Hoje eu acordei muito ansiosa por causa da apresentação", "pt"),  # pyright: ignore[reportPrivateUsage]
        ),
    )
    held_1.metadata["therapy.client_turn_ids"] = ("ct-p1",)

    held_ctx_2 = DialogueContext(ctx)
    held_ctx_2.restrict(4)
    held_2 = pipeline._ReplyRequestFrame(  # pyright: ignore[reportPrivateUsage]
        context=held_ctx_2,
        history_through_row=4,
        voice_turns=(
            pipeline._VoiceReplyTurn(3, "ct-p1", "Hoje eu acordei muito ansiosa por causa da apresentação", "pt"),  # pyright: ignore[reportPrivateUsage]
            pipeline._VoiceReplyTurn(4, "ct-p2", "porque meu chefe pediu para mudar todos os slides", "pt"),  # pyright: ignore[reportPrivateUsage]
        ),
    )
    held_2.metadata["therapy.client_turn_ids"] = ("ct-p2",)
    pipeline._carry_the_held_notes(held_2, held_1, notes_allowed=True)  # pyright: ignore[reportPrivateUsage]

    final_req = pipeline._ReplyRequestFrame(  # pyright: ignore[reportPrivateUsage]
        context=ctx,
        history_through_row=5,
        voice_turns=(
            pipeline._VoiceReplyTurn(3, "ct-p1", "Hoje eu acordei muito ansiosa por causa da apresentação", "pt"),  # pyright: ignore[reportPrivateUsage]
            pipeline._VoiceReplyTurn(4, "ct-p2", "porque meu chefe pediu para mudar todos os slides", "pt"),  # pyright: ignore[reportPrivateUsage]
            pipeline._VoiceReplyTurn(5, "ct-p3", "e eu só tenho até meio-dia para terminar tudo.", "pt"),  # pyright: ignore[reportPrivateUsage]
        ),
    )
    final_req.metadata["therapy.client_turn_ids"] = ("ct-p3",)
    pipeline._carry_the_held_notes(final_req, held_2, notes_allowed=True)  # pyright: ignore[reportPrivateUsage]

    relay = pipeline.TurnRelay(
        reply_language=ReplyLanguage("pt"),
        modality=ReplyModality(),
        persona="luna",
        defer_voice_reply=True,
    )
    relay.prepare_voice_reply(final_req)
    provider_frame = pipeline._provider_request(final_req)  # pyright: ignore[reportPrivateUsage]
    msgs = provider_frame.context.get_messages()

    def _idx(needle: str) -> int:
        for i, m in enumerate(msgs):
            if needle in _msg_content(m):
                return i
        raise AssertionError(f"Missing {needle!r} in {msgs}")

    p1 = _idx("Hoje eu acordei muito ansiosa")
    p2 = _idx("porque meu chefe pediu")
    p3 = _idx("até meio-dia para terminar")
    assert p1 < p2 < p3
    # Zero system/memory/language/continuation messages may appear between Piece 1 and Piece 3!
    between = [m for m in msgs[p1 + 1 : p3] if _msg_role(m) != "user"]
    assert between == [], f"System notes injected mid-utterance: {between}"
    # Exactly ONE continuation note, placed before Piece 1.
    cont_indices = [
        i for i, m in enumerate(msgs)
        if pipeline._CONTINUATION_NOTE in _msg_content(m)  # pyright: ignore[reportPrivateUsage]
    ]
    assert len(cont_indices) == 1, f"Expected 1 continuation note, saw {cont_indices}"
    assert cont_indices[0] < p1
    # Memory note sits AFTER Turn 1 assistant reply and BEFORE Piece 1.
    a1 = _idx("Oi! Como você está?")
    mem_idx = _idx(MEMORY_MARKER)
    assert a1 < mem_idx < p1

    # Verify Anthropic wire payload keeps all 3 pieces contiguous after directives.
    anthropic_params = AnthropicLLMAdapter().get_llm_invocation_params(
        provider_frame.context, enable_prompt_caching=False
    )
    wire_msgs = anthropic_params["messages"]
    last_user_content = wire_msgs[-1]["content"]
    if isinstance(last_user_content, list):
        blocks = [
            str(cast(dict[str, object], b).get("text", ""))
            for b in last_user_content
            if isinstance(b, dict)
        ]
    else:
        blocks = [str(last_user_content)]
    b_p1 = next(i for i, t in enumerate(blocks) if "Hoje eu acordei" in t)
    b_p2 = next(i for i, t in enumerate(blocks) if "porque meu chefe" in t)
    b_p3 = next(i for i, t in enumerate(blocks) if "até meio-dia" in t)
    assert (b_p1, b_p2, b_p3) == (b_p1, b_p1 + 1, b_p1 + 2), (
        f"Anthropic blocks split coalesced utterance: {blocks}"
    )


def test_http_turn_without_submission_id_gets_durable_client_turn_id(
    tmp_path: Path,
) -> None:
    """W0-2: accept_http_turn without submission_id still stamps client_turn_id for reconciliation."""
    store = MemoryStore(tmp_path)
    sid = store.create_session()
    gen = store.transcript_generation()
    _, written, _, _ = store.accept_http_turn(
        sid,
        "Meu número secreto é 7492.",
        "pt",
        submission_id=None,
        expected_generation=gen,
    )
    rows = store.session_turns(sid)
    turn = next(r for r in rows if r["id"] == written.turn_id)
    assert isinstance(turn["client_turn_id"], str)
    assert turn["client_turn_id"].strip() != ""


def test_reconnect_courtesy_takeover_keeps_prior_user_message_in_prompt() -> None:
    """W0-3: replacing an in-flight reconnect courtesy does NOT omit U1 from V2's LLM prompt."""
    import asyncio

    from pipecat.frames.frames import Frame, LLMContextFrame
    from pipecat.processors.aggregators.llm_context import LLMContext
    from pipecat.processors.frame_processor import FrameDirection

    from therapy.integrations.pipecat import pipeline
    from therapy.integrations.pipecat.dialogue_context import DialogueContext

    ctx = DialogueContext(LLMContext(messages=[{"role": "system", "content": "Luna."}]))
    ctx.install_words(1, "user", "O nome do meu cardiologista é Dr. Henrique Vasconcelos.")
    ctx.install_words(2, "user", "Qual é o nome do cardiologista que eu acabei de dizer?")

    pushed: list[Frame] = []

    class _StubFinalizer:
        dispatch_epoch = 1
        replaced_generation = 1
        replacement_withdrawn_row = 1
        taken_from_the_floor = None
        voice_reply_language: str | None = None

        async def begin(self, *_args: object, **_kwargs: object) -> bool:
            return True

        def dispatch_provider(self, _epoch: int) -> bool:
            return True

        async def withdraw_dispatch(self, _epoch: int) -> None:
            return None

    async def noop_reconcile(_frame: LLMContextFrame) -> None:
        return None

    deadline = pipeline._ForegroundReplyDeadline(  # pyright: ignore[reportPrivateUsage]
        _StubFinalizer(),  # type: ignore[arg-type]
        reconcile=noop_reconcile,
    )

    async def capture_push(frame: Frame, _direction: FrameDirection = FrameDirection.DOWNSTREAM) -> None:
        pushed.append(frame)

    deadline.push_frame = capture_push  # type: ignore[method-assign]
    req = pipeline._ReplyRequestFrame(context=ctx, history_through_row=2)  # pyright: ignore[reportPrivateUsage]
    req.metadata[pipeline._REPLY_GENERATION] = 2  # pyright: ignore[reportPrivateUsage]

    asyncio.run(deadline.process_frame(req, FrameDirection.DOWNSTREAM))
    llm_frames = [f for f in pushed if isinstance(f, LLMContextFrame)]
    assert len(llm_frames) == 1
    contents = [_msg_content(m) for m in llm_frames[0].context.get_messages()]
    assert any("Dr. Henrique Vasconcelos" in c for c in contents), (
        f"U1 was omitted from V2 prompt after courtesy takeover: {contents}"
    )


def test_unheard_barge_in_reply_stays_omitted_on_subsequent_turn() -> None:
    """W0-6b: unheard (<500ms) barged-in reply does not resurrect verbatim on Turn N+1."""
    from pipecat.processors.aggregators.llm_context import LLMContext

    from therapy.integrations.pipecat import pipeline
    from therapy.integrations.pipecat.dialogue_context import DialogueContext

    barge_ins = pipeline._BargeIns()  # pyright: ignore[reportPrivateUsage]
    unheard = pipeline._BargedInReply(  # pyright: ignore[reportPrivateUsage]
        assistant_turn_id=2,
        words="Entendo. Vamos fazer um exercício de respiração 4-7-8 agora, ok?",
        heard_ms=150,
    )
    barge_ins.note("ct-t3", (unheard,))

    shared = DialogueContext(LLMContext(messages=[{"role": "system", "content": "Luna."}]))
    shared.install_words(1, "user", "Estou ansiosa.")
    shared.install_words(2, "assistant", unheard.words)
    shared.install_words(3, "user", "Espera, esqueci de dizer uma coisa.")

    # Turn N (barge-in turn): unheard reply omitted + cut-off system note present.
    taken = barge_ins.take(("ct-t3",))
    req_n = pipeline._ReplyRequestFrame(  # pyright: ignore[reportPrivateUsage]
        context=DialogueContext(shared),
        history_through_row=3,
        barged_in=taken,
    )
    out_n = pipeline._provider_request(req_n, prior_barged_in=barge_ins.remembered())  # pyright: ignore[reportPrivateUsage]
    msgs_n = [_msg_content(m) for m in out_n.context.get_messages()]
    assert all("4-7-8" not in m for m in msgs_n)
    assert any(pipeline._UNHEARD_CUT_OFF_NOTE in m for m in msgs_n)  # pyright: ignore[reportPrivateUsage]

    # Turn N+1 (after the barge-in turn resolved): conversation keeps the stored
    # reply whole on subsequent turns, while synchronous `never_entered` ensures
    # cut-off replies are immediately eligible for reconciliation (S25).
    shared.install_words(4, "assistant", "Pode dizer.")
    shared.install_words(5, "user", "Era sobre meu chefe.")
    req_next = pipeline._ReplyRequestFrame(  # pyright: ignore[reportPrivateUsage]
        context=DialogueContext(shared),
        history_through_row=5,
    )
    out_next = pipeline._provider_request(req_next)  # pyright: ignore[reportPrivateUsage]
    msgs_next = [_msg_content(m) for m in out_next.context.get_messages()]
    assert any("4-7-8" in m for m in msgs_next)
    assert all(pipeline._UNHEARD_CUT_OFF_NOTE not in m for m in msgs_next)  # pyright: ignore[reportPrivateUsage]
    replies_in_ctx = pipeline._RepliesInContext()  # pyright: ignore[reportPrivateUsage]
    replies_in_ctx.on_its_way(2)
    assert 2 in replies_in_ctx
    replies_in_ctx.never_entered(2)
    assert 2 not in replies_in_ctx


def test_dialogue_context_orders_and_bounds_by_presentation_seq_not_row_id() -> None:
    """W0-4a: V1(id=2, pseq=1) is never stripped by Q2(id=1, pseq=2) and stays ordered before Q2."""
    from pipecat.processors.aggregators.llm_context import LLMContext

    from therapy.integrations.pipecat.dialogue_context import (
        DialogueContext,
        DialogueRow,
    )

    # 1. Happy path: Q2 stored first (id=1, pseq=2), V1 finishes STT second (id=2, pseq=1).
    ctx = DialogueContext(LLMContext(messages=[{"role": "system", "content": "Luna."}]))
    q2_order = (10**18, 0, 2, 1)
    v1_order = (10**18, 0, 1, 2)
    ctx.install_words(1, "user", "Qual é o nome do meu cachorro?", order_key=q2_order)
    ctx.install_words(2, "user", "Meu cachorro se chama Thor.", order_key=v1_order)
    ctx.restrict(1, through_order=q2_order)

    assert ctx.holds(2), "restrict(through_order) stripped earlier presentation_seq V1!"
    assert ctx.holds(1)
    dialogue = [
        _msg_content(m)
        for m in ctx.get_messages()
        if _msg_role(m) in ("user", "assistant")
    ]
    assert dialogue == [
        "Meu cachorro se chama Thor.",
        "Qual é o nome do meu cachorro?",
    ]

    # 2. Merge with through_order keeps V1(id=2, pseq=1) before Q2(id=1, pseq=2).
    ctx2 = DialogueContext(LLMContext(messages=[{"role": "system", "content": "Luna."}]))
    ctx2.install_words(1, "user", "Qual é o nome do meu cachorro?", order_key=q2_order)
    rows = [
        DialogueRow(1, "user", "Qual é o nome do meu cachorro?", order_key=q2_order),
        DialogueRow(2, "user", "Meu cachorro se chama Thor.", order_key=v1_order),
    ]
    ctx2.merge(rows, through=1, through_order=q2_order)
    assert ctx2.holds(2)
    dialogue2 = [
        _msg_content(m)
        for m in ctx2.get_messages()
        if _msg_role(m) in ("user", "assistant")
    ]
    assert dialogue2 == [
        "Meu cachorro se chama Thor.",
        "Qual é o nome do meu cachorro?",
    ]


def test_store_detects_earlier_pending_voice_intakes_for_typed_hold(
    tmp_path: Path,
) -> None:
    """W0-4b: store reports earlier pending/transcribing voice intakes ahead of Q2's presentation_seq."""
    store = MemoryStore(tmp_path)
    sid = store.create_session()
    pcm = b"\x01\x02" * 1600
    intake = store.accept_voice_intake(sid, "ct-v1", pcm, 16000)
    assert intake is not None
    q2_id = store.add_turn(
        sid,
        "user",
        "text",
        "pt",
        "Qual é o nome do meu cachorro?",
        client_turn_id="webrtc-text:q2",
    )
    q2_pseq = store.turn_presentation_seq(sid, q2_id)
    assert q2_pseq is not None
    # V1 is pending_transcription with presentation_seq < q2_pseq.
    assert store.has_earlier_pending_voice_intakes(sid, q2_pseq) is True

    # Still True while V1 is transcribing.
    claimed = store.claim_voice_intake("ct-v1", claimant="w1", lease_seconds=60.0)
    assert claimed is not None
    assert claimed.claim_token is not None
    assert store.has_earlier_pending_voice_intakes(sid, q2_pseq) is True

    # Becomes False immediately once V1 transitions to transcribed (row inserted).
    store.add_turn_once(
        sid,
        "user",
        "voice",
        "pt",
        "Meu cachorro se chama Thor.",
        client_turn_id="ct-v1",
        voice_intake_claim=claimed.claim_token,
    )
    assert store.has_earlier_pending_voice_intakes(sid, q2_pseq) is False


def test_causal_turn_orders_preserve_happy_path_and_timeout_causality() -> None:
    """W0-4: co-covered V1+Q2 stay in presentation_seq order; late V1 after A_Q2 stays causal."""
    from therapy.integrations.pipecat import pipeline
    from therapy.memory.store import RowDict

    # Happy path: A1 (id=3, answers=1) covers V1 (id=2, pseq=1) and answers Q2 (id=1, pseq=2).
    happy_turns: list[RowDict] = [
        {"id": 1, "role": "user", "text": "Qual o nome?", "presentation_seq": 2, "covered_by_reply": None, "answers_turn_id": None},
        {"id": 2, "role": "user", "text": "Meu cachorro é Thor.", "presentation_seq": 1, "covered_by_reply": 3, "answers_turn_id": None},
        {"id": 3, "role": "assistant", "text": "Seu cachorro é Thor!", "presentation_seq": 3, "covered_by_reply": None, "answers_turn_id": 1},
        {"id": 4, "role": "user", "text": "E a idade dele?", "presentation_seq": 4, "covered_by_reply": None, "answers_turn_id": None},
    ]
    orders_happy = pipeline._causal_turn_orders(happy_turns)  # pyright: ignore[reportPrivateUsage]
    ordered_happy = sorted(happy_turns, key=lambda t: orders_happy[cast(int, t["id"])])
    assert [t["id"] for t in ordered_happy] == [2, 1, 3, 4]

    # Timeout path: Q2 (id=1, pseq=2) answered by A_Q2 (id=2); late V1 (id=3, pseq=1) unanswered.
    timeout_turns: list[RowDict] = [
        {"id": 1, "role": "user", "text": "Qual o nome?", "presentation_seq": 2, "covered_by_reply": None, "answers_turn_id": None},
        {"id": 2, "role": "assistant", "text": "Ainda transcrevendo seu áudio.", "presentation_seq": 3, "covered_by_reply": None, "answers_turn_id": 1},
        {"id": 3, "role": "user", "text": "Meu cachorro é Thor.", "presentation_seq": 1, "covered_by_reply": None, "answers_turn_id": None},
    ]
    orders_timeout = pipeline._causal_turn_orders(timeout_turns)  # pyright: ignore[reportPrivateUsage]
    ordered_timeout = sorted(timeout_turns, key=lambda t: orders_timeout[cast(int, t["id"])])
    assert [t["id"] for t in ordered_timeout] == [1, 2, 3]


def test_reply_ledger_prune_unseen_claims_enforces_hard_settlement_invariant() -> None:
    """W0-4: a reply cannot take over or settle a voice claim absent from its request context."""
    from therapy.integrations.pipecat import pipeline

    ledger = pipeline._ReplyLedger()  # pyright: ignore[reportPrivateUsage]
    # Generation 1 holds V1's voice claim; Generation 2 is Q2 (typed turn id=1).
    g1 = ledger.register(pipeline.ReplyTarget(claims=(("ct-v1", "claim-v1"),)))
    g2 = ledger.register(pipeline.ReplyTarget(answers_turn_id=1))
    # Suppose Gen 2 took over Gen 1.
    assert ledger.take_over(g2, g1) is None
    # Hard invariant: Gen 2's context did NOT include ct-v1 (seen_client_ids=set()).
    seen: set[str] = set()
    dropped = ledger.prune_unseen_claims(g2, seen)
    assert dropped == (("ct-v1", "claim-v1"),)
    obligation = ledger.obligation(g2)
    assert obligation is not None
    assert obligation.target.claims == ()
    assert obligation.taken_over == ()


def test_provider_request_adds_still_transcribing_and_late_voice_notes() -> None:
    """W0-4: timeout Q2 receives still-transcribing note; late V1 receives late-voice note."""
    from pipecat.processors.aggregators.llm_context import LLMContext

    from therapy.integrations.pipecat import pipeline
    from therapy.integrations.pipecat.dialogue_context import DialogueContext

    ctx_q2 = DialogueContext(LLMContext(messages=[{"role": "system", "content": "Luna."}]))
    ctx_q2.install_words(1, "user", "Qual é o nome do meu cachorro?")
    req_q2 = pipeline._ReplyRequestFrame(context=ctx_q2, history_through_row=1)  # pyright: ignore[reportPrivateUsage]
    req_q2.metadata[pipeline._ANSWERED_TURN] = 1  # pyright: ignore[reportPrivateUsage]
    req_q2.metadata[pipeline._VOICE_STILL_TRANSCRIBING] = True  # pyright: ignore[reportPrivateUsage]
    out_q2 = pipeline._provider_request(req_q2)  # pyright: ignore[reportPrivateUsage]
    msgs_q2 = [_msg_content(m) for m in out_q2.context.get_messages()]
    assert any(pipeline._VOICE_STILL_TRANSCRIBING_NOTE in m for m in msgs_q2)  # pyright: ignore[reportPrivateUsage]

    ctx_v1 = DialogueContext(LLMContext(messages=[{"role": "system", "content": "Luna."}]))
    ctx_v1.install_words(1, "user", "Qual é o nome do meu cachorro?")
    ctx_v1.install_words(2, "assistant", "Ainda estou transcrevendo seu áudio.")
    ctx_v1.install_words(3, "user", "Meu cachorro se chama Thor.")
    req_v1 = pipeline._ReplyRequestFrame(  # pyright: ignore[reportPrivateUsage]
        context=ctx_v1,
        history_through_row=3,
        voice_turns=(
            pipeline._VoiceReplyTurn(3, "ct-v1", "Meu cachorro se chama Thor.", "pt"),  # pyright: ignore[reportPrivateUsage]
        ),
    )
    req_v1.metadata[pipeline._LATE_VOICE_TURN] = True  # pyright: ignore[reportPrivateUsage]
    out_v1 = pipeline._provider_request(req_v1)  # pyright: ignore[reportPrivateUsage]
    msgs_v1 = [_msg_content(m) for m in out_v1.context.get_messages()]
    assert any(pipeline._LATE_VOICE_TRANSCRIBED_NOTE in m for m in msgs_v1)  # pyright: ignore[reportPrivateUsage]


def test_e2e_typed_q2_waits_for_earlier_voice_v1_and_sends_v1_before_q2(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    """W0-4 e2e happy path (S1a/S23): held V1 finishes before cap -> winning prompt has [V1, Q2]."""
    from tests.suites.integration.test_voice_turn_pipeline import (
        _AppMessageHandler,  # pyright: ignore[reportPrivateUsage]
        _deliver_audio_turn,  # pyright: ignore[reportPrivateUsage]
        _record_dispatches,  # pyright: ignore[reportPrivateUsage]
        _RecordingTransport,  # pyright: ignore[reportPrivateUsage]
        _run_bot_with_delivery,  # pyright: ignore[reportPrivateUsage]
        _simulate_stt_on_release,  # pyright: ignore[reportPrivateUsage]
        _until,  # pyright: ignore[reportPrivateUsage]
    )
    from tests.utils.voice_pipeline_scenario import finalizing_runner
    from therapy.integrations.pipecat import pipeline

    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setenv("THERAPY_RECONNECT_GRACE_SECS", "0.05")
    monkeypatch.setattr(pipeline, "SmallWebRTCTransport", _RecordingTransport)
    monkeypatch.setattr(pipeline, "_TYPED_VOICE_HOLD_DEADLINE_S", 4.0)

    v1_text = "Meu cachorro se chama Thor."
    q2_text = "Qual é o nome do meu cachorro?"
    release_stt: asyncio.Event | None = None
    dispatched = _record_dispatches(monkeypatch)
    waiting_reasons: list[object] = []

    def _capture_waiting(
        transport: _RecordingTransport,
    ) -> list[dict[str, object]]:
        return [
            cast(dict[str, object], msg)
            for msg in transport.output_processor.messages
            if isinstance(msg, dict)
            and cast(dict[str, object], msg).get("type") == "turn_waiting"
        ]

    async def deliver(handler: _AppMessageHandler, transport: object) -> None:
        nonlocal release_stt
        assert release_stt is not None
        store = MemoryStore(data_dir)
        try:
            await _deliver_audio_turn(handler, transport, "w0-v1-happy")
            await _until(
                lambda: store.voice_intake("w0-v1-happy", include_pcm=False) is not None,
                "V1 voice intake accepted",
                3.0,
            )
            await handler(
                transport, {"type": "user_text", "text": q2_text}, "test-client"
            )
            await _until(
                lambda: any(
                    m.get("reason") == "voice_transcribing"
                    for m in _capture_waiting(cast(_RecordingTransport, transport))
                ),
                "turn_waiting voice_transcribing sent",
                3.0,
            )
            assert not dispatched, "Q2 must wait for earlier pending V1 before LLM dispatch"
            release_stt.set()
            await _until(
                lambda: any(
                    v1_text in d.said("user") and q2_text in d.said("user")
                    for d in dispatched
                ),
                "combined [V1, Q2] dispatch",
                5.0,
            )
            await _until(
                lambda: (
                    (intake := store.voice_intake("w0-v1-happy", include_pcm=False))
                    is not None
                    and intake.state == "completed"
                ),
                "V1 settled as completed",
                5.0,
            )
            waiting_reasons.extend(
                m.get("reason")
                for m in _capture_waiting(cast(_RecordingTransport, transport))
            )
        finally:
            release_stt.set()

    with finalizing_runner(15.0) as runner:

        async def _setup_and_run() -> None:
            nonlocal release_stt
            release_stt = asyncio.Event()
            _simulate_stt_on_release(
                monkeypatch, [v1_text], blocked_until=release_stt
            )

        runner.run(_setup_and_run())
        _run_bot_with_delivery(monkeypatch, deliver, runner=runner)

    combined = [
        d for d in dispatched if v1_text in d.said("user") and q2_text in d.said("user")
    ]
    assert combined, f"Expected a dispatch containing both V1 and Q2; got {dispatched}"
    users = combined[-1].said("user")
    assert users.index(v1_text) < users.index(q2_text), (
        f"V1 must precede Q2 in presentation_seq order, got {users}"
    )
    assert "voice_transcribing" in waiting_reasons
    assert None in waiting_reasons


def test_e2e_typed_q2_timeout_keeps_v1_unsettled_then_answers_late_v1_cleanly(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    """W0-4 e2e timeout path (S32): after cap, Q2 answers with note, V1 stays unsettled, late V1 gets its own reply."""
    from tests.suites.integration.test_voice_turn_pipeline import (
        _AppMessageHandler,  # pyright: ignore[reportPrivateUsage]
        _deliver_audio_turn,  # pyright: ignore[reportPrivateUsage]
        _record_dispatches,  # pyright: ignore[reportPrivateUsage]
        _RecordingTransport,  # pyright: ignore[reportPrivateUsage]
        _run_bot_with_delivery,  # pyright: ignore[reportPrivateUsage]
        _simulate_stt_on_release,  # pyright: ignore[reportPrivateUsage]
        _until,  # pyright: ignore[reportPrivateUsage]
    )
    from tests.utils.voice_pipeline_scenario import finalizing_runner
    from therapy.integrations.pipecat import pipeline

    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setenv("THERAPY_RECONNECT_GRACE_SECS", "0.05")
    monkeypatch.setattr(pipeline, "SmallWebRTCTransport", _RecordingTransport)
    monkeypatch.setattr(pipeline, "_TYPED_VOICE_HOLD_DEADLINE_S", 0.2)

    v1_text = "Meu cachorro se chama Thor."
    q2_text = "Qual é o nome do meu cachorro?"
    release_stt: asyncio.Event | None = None
    dispatched = _record_dispatches(monkeypatch)
    v1_state_after_q2: list[str] = []

    async def deliver(handler: _AppMessageHandler, transport: object) -> None:
        nonlocal release_stt
        assert release_stt is not None
        store = MemoryStore(data_dir)
        try:
            await _deliver_audio_turn(handler, transport, "w0-v1-timeout")
            await _until(
                lambda: store.voice_intake("w0-v1-timeout", include_pcm=False) is not None,
                "V1 voice intake accepted",
                3.0,
            )
            intake_initial = store.voice_intake("w0-v1-timeout", include_pcm=False)
            assert intake_initial is not None
            session_id = intake_initial.session_id
            await handler(
                transport, {"type": "user_text", "text": q2_text}, "test-client"
            )
            await _until(
                lambda: any(q2_text in d.said("user") for d in dispatched),
                "Q2 dispatched after timeout",
                5.0,
            )
            await _until(
                lambda: any(
                    t["role"] == "assistant"
                    for t in store.session_turns(session_id)
                ),
                "A_Q2 committed",
                5.0,
            )
            intake_mid = store.voice_intake("w0-v1-timeout", include_pcm=False)
            assert intake_mid is not None
            v1_state_after_q2.append(intake_mid.state)
            release_stt.set()
            await _until(
                lambda: any(v1_text in d.said("user") for d in dispatched),
                "late V1 dispatched",
                5.0,
            )
            await _until(
                lambda: (
                    (intake := store.voice_intake("w0-v1-timeout", include_pcm=False))
                    is not None
                    and intake.state == "completed"
                ),
                "late V1 completed",
                5.0,
            )
        finally:
            release_stt.set()

    with finalizing_runner(15.0) as runner:

        async def _setup_and_run() -> None:
            nonlocal release_stt
            release_stt = asyncio.Event()
            _simulate_stt_on_release(
                monkeypatch, [v1_text], blocked_until=release_stt
            )

        runner.run(_setup_and_run())
        _run_bot_with_delivery(monkeypatch, deliver, runner=runner)

    assert v1_state_after_q2
    assert v1_state_after_q2[0] != "completed"
    q2_dispatches = [d for d in dispatched if q2_text in d.said("user") and v1_text not in d.said("user")]
    assert q2_dispatches
    q2_sys = q2_dispatches[0].said("system")
    assert any(pipeline._VOICE_STILL_TRANSCRIBING_NOTE in s for s in q2_sys)  # pyright: ignore[reportPrivateUsage]
    v1_dispatches = [d for d in dispatched if v1_text in d.said("user")]
    assert v1_dispatches
    v1_sys = v1_dispatches[-1].said("system")
    assert any(pipeline._LATE_VOICE_TRANSCRIBED_NOTE in s for s in v1_sys)  # pyright: ignore[reportPrivateUsage]


def test_r2_excluded_typed_primary_never_settles_and_tone_anchors_use_identity(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    """R2 P0 + P2: excluded primary typed row never settles; repeated-word and leading-note anchors stay bound."""
    from pipecat.processors.aggregators.llm_context import LLMContext

    from tests.suites.integration.test_voice_turn_pipeline import (
        _AppMessageHandler,  # pyright: ignore[reportPrivateUsage]
        _record_dispatches,  # pyright: ignore[reportPrivateUsage]
        _RecordingTransport,  # pyright: ignore[reportPrivateUsage]
        _run_bot_with_delivery,  # pyright: ignore[reportPrivateUsage]
    )
    from tests.utils.voice_pipeline_scenario import finalizing_runner
    from therapy.dialogue.modality import ReplyModality
    from therapy.integrations.pipecat import pipeline as p
    from therapy.integrations.pipecat.dialogue_context import (
        DialogueContext,
        DialogueRow,
    )

    # 1. P0: excluded primary typed row produces zero provider calls and zero stored replies.
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setenv("THERAPY_RECONNECT_GRACE_SECS", "0.05")
    monkeypatch.setattr(p, "SmallWebRTCTransport", _RecordingTransport)
    store = MemoryStore(data_dir)
    sid = store.create_session()
    observed = _record_dispatches(monkeypatch)
    orig_process = p._ForegroundReplyDeadline.process_frame  # pyright: ignore[reportPrivateUsage]

    async def filter_primary(
        self: p._ForegroundReplyDeadline, frame: object, direction: object  # pyright: ignore[reportPrivateUsage]
    ) -> None:
        if isinstance(frame, p._ReplyRequestFrame) and frame.metadata.get(p._TYPED_REQUEST):  # pyright: ignore[reportPrivateUsage]
            answered = frame.metadata.get(p._ANSWERED_TURN)  # pyright: ignore[reportPrivateUsage]
            if isinstance(answered, int):
                frame.history_excluding_rows = frame.history_excluding_rows | {answered}
        await orig_process(self, frame, direction)  # type: ignore[arg-type]

    monkeypatch.setattr(p._ForegroundReplyDeadline, "process_frame", filter_primary)  # pyright: ignore[reportPrivateUsage]

    async def send_q(handler: _AppMessageHandler, transport: object) -> None:
        await handler(transport, {"type": "user_text", "text": "What was my dog's name?"}, "client")
        await asyncio.sleep(0.5)

    with finalizing_runner(10.0) as runner:
        _run_bot_with_delivery(
            monkeypatch, send_q, new_session=False, resume_session_id=sid, runner=runner
        )
    rows = store.session_turns_with_causal_fields(sid)
    assert observed == []
    assert not any(r["answers_turn_id"] == rows[0]["id"] for r in rows)

    # 2. P2: relocate_notes uses object identity (repeated words) and reorder_by_orders moves leading anchored notes.
    ctx = DialogueContext(LLMContext(messages=[{"role": "system", "content": "Persona."}]))
    for rid, role, words in [
        (1, "user", "I know"),
        (2, "assistant", "What happened?"),
        (3, "user", "I know"),
        (4, "user", "It's tomorrow."),
    ]:
        ctx.install_words(rid, role, words)
    tone_line = "Voice-tone estimate for the user's next message: distressed."
    ctx.note_before(4, {"role": "system", "content": tone_line})
    voice_turns = tuple(
        p._VoiceReplyTurn(row, str(row), ctx.words_for(row, "user") or "", "en")  # pyright: ignore[reportPrivateUsage]
        for row in (3, 4)
    )
    req = p._ReplyRequestFrame(context=ctx, history_through_row=4, voice_turns=voice_turns)  # pyright: ignore[reportPrivateUsage]
    relay = p.TurnRelay(
        reply_language=p.ReplyLanguage("en"),
        modality=ReplyModality(),
        persona="luna",
        defer_voice_reply=True,
    )
    relay.prepare_voice_reply(req)
    handoff = p._provider_request(req).context  # pyright: ignore[reportPrivateUsage]
    contents = [str(m.get("content")) for m in handoff.get_messages() if isinstance(m, dict)]
    assert contents.index("What happened?") < contents.index(tone_line)

    ctx2 = DialogueContext(LLMContext(messages=[{"role": "system", "content": "Persona."}]))
    ctx2.install_words(1, "user", "later", order_key=(1,))
    ctx2.note_before(1, {"role": "system", "content": "Tone of later."})
    ctx2.install_words(2, "user", "earlier", order_key=(2,))
    ctx2.merge([DialogueRow(1, "user", "later", (3,)), DialogueRow(2, "user", "earlier", (1,))])
    assert [str(m.get("content")) for m in ctx2.get_messages() if isinstance(m, dict)] == [
        "Persona.",
        "earlier",
        "Tone of later.",
        "later",
    ]


def test_r2_batch_reentrancy_takeover_overlap_and_http_live_coordination(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    """R2 P1: reentrant Q3 during Q2 recall, takeover keeps Q2 covered, late V1 sees A_Q2 live/reconnect/HTTP, and HTTP+voice share one reply."""
    import threading

    from tests.suites.integration.test_voice_turn_pipeline import (
        _answers_by_name,  # pyright: ignore[reportPrivateUsage]
        _AppMessageHandler,  # pyright: ignore[reportPrivateUsage]
        _deliver_audio_turn,  # pyright: ignore[reportPrivateUsage]
        _RecordingTransport,  # pyright: ignore[reportPrivateUsage]
        _run_bot_with_delivery,  # pyright: ignore[reportPrivateUsage]
        _simulate_stt_on_release,  # pyright: ignore[reportPrivateUsage]
        _until,  # pyright: ignore[reportPrivateUsage]
    )
    from tests.utils.voice_pipeline_scenario import finalizing_runner
    from therapy.integrations.pipecat import pipeline as p
    from therapy.knowledge.context import ContextAssembler

    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setenv("THERAPY_RECONNECT_GRACE_SECS", "0.05")
    monkeypatch.setattr(p, "SmallWebRTCTransport", _RecordingTransport)

    # 1. Reentrant Q3 arriving during Q2's slow memory recall gets its own answer without misbinding Q2.
    store = MemoryStore(data_dir)
    stt = asyncio.Event()
    began = threading.Event()
    allow = threading.Event()
    sid: str | None = None
    monkeypatch.setattr(p, "_TYPED_VOICE_HOLD_DEADLINE_S", 0.25)
    _simulate_stt_on_release(monkeypatch, ["I named the dog Thor."], blocked_until=stt)
    orig_assemble = ContextAssembler.assemble

    def delayed_q2_recall(
        self: ContextAssembler, topic: str, *args: object, **kwargs: object
    ) -> object:
        if topic == "What was my dog's name?":
            began.set()
            assert allow.wait(4.0)
        return orig_assemble(self, topic, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(ContextAssembler, "assemble", delayed_q2_recall)
    _answers_by_name(monkeypatch)

    async def deliver_reentrant(handler: _AppMessageHandler, transport: object) -> None:
        nonlocal sid
        await _deliver_audio_turn(handler, transport, "w0-r2-reentrant")
        await _until(lambda: store.voice_intake("w0-r2-reentrant") is not None, "V1", 3.0)
        intake = store.voice_intake("w0-r2-reentrant")
        assert intake is not None
        session_id = intake.session_id
        sid = session_id
        try:
            await handler(transport, {"type": "user_text", "text": "What was my dog's name?"}, "c")
            await _until(began.is_set, "Q2 entered recall", 3.0)
            await handler(transport, {"type": "user_text", "text": "How old is he?"}, "c")
            allow.set()
            await _until(
                lambda: len([r for r in store.session_turns(session_id) if r["role"] == "assistant"]) >= 2,
                "both Q2 and Q3 answered",
                5.0,
            )
        finally:
            allow.set()
            stt.set()

    with finalizing_runner(15.0) as runner:
        _run_bot_with_delivery(monkeypatch, deliver_reentrant, runner=runner)

    assert sid is not None
    rows = store.session_turns_with_causal_fields(sid)
    q2_row = next(r for r in rows if r["text"] == "What was my dog's name?")
    q3_row = next(r for r in rows if r["text"] == "How old is he?")
    a_q2 = next(r for r in rows if r["answers_turn_id"] == q2_row["id"])
    assert "What was my dog's name?" in str(a_q2["text"])
    assert any(r["answers_turn_id"] == q3_row["id"] for r in rows) or q3_row["covered_by_reply"] is not None


def test_r3_causal_order_scaling_co_covered_late_group_and_http_409_race(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    """R3 P1/P2: O(N) causal ordering, co-covered late V1+Q3 group, HTTP 409 handoff race, and delivery gap."""
    import time

    from therapy.dialogue.text_turn import TextTurnService
    from therapy.integrations.pipecat import pipeline as p
    from therapy.knowledge.context import ContextAssembler
    from therapy.knowledge.user_model import UserModel
    from therapy.memory.store import RowDict

    # 1. P2 #10: O(N log N) ordering stays bounded on 5,000 user/assistant pairs.
    big_turns: list[RowDict] = []
    for i in range(5000):
        u = i * 2 + 1
        big_turns.append({"role": "user", "id": u, "presentation_seq": u})
        big_turns.append(
            {"role": "assistant", "id": u + 1, "answers_turn_id": u, "presentation_seq": u + 1}
        )
    started = time.perf_counter()
    orders = p._causal_turn_orders(big_turns)  # pyright: ignore[reportPrivateUsage]
    elapsed_ms = (time.perf_counter() - started) * 1000
    assert len(orders) == 10000
    assert elapsed_ms < 250.0, f"_causal_turn_orders regressed to O(N^2): {elapsed_ms:.1f} ms"

    # 2. P1 #5: Co-covered late V1 + Q3 group after separate Q2/A_Q2 stays ordered [Q2, A_Q2, V1, Q3, A_combined].
    group_turns: list[RowDict] = [
        {"id": 1, "role": "user", "presentation_seq": 2, "text": "Q2"},
        {"id": 2, "role": "assistant", "answers_turn_id": 1, "presentation_seq": 2, "text": "A_Q2"},
        {"id": 3, "role": "user", "presentation_seq": 3, "text": "Q3"},
        {"id": 4, "role": "user", "presentation_seq": 1, "covered_by_reply": 5, "text": "V1"},
        {"id": 5, "role": "assistant", "answers_turn_id": 3, "presentation_seq": 4, "text": "A_combined"},
    ]
    g_orders = p._causal_turn_orders(group_turns)  # pyright: ignore[reportPrivateUsage]
    ordered_texts = [t["text"] for t in sorted(group_turns, key=lambda r: g_orders[int(r["id"])])]  # type: ignore[arg-type]
    assert ordered_texts == ["Q2", "A_Q2", "V1", "Q3", "A_combined"]

    # 3. P1 #3: HTTP re-checks resolved_http_reply instead of raising 409 if worker committed between reads.
    store = MemoryStore(data_dir)
    model = UserModel(data_dir)
    sid = store.create_session()
    orig_resolved = MemoryStore.resolved_http_reply
    committed_between: list[bool] = []

    def commit_between_reads(
        self: MemoryStore, session_id: str, turn_id: int, generation: str
    ) -> object:
        res = orig_resolved(self, session_id, turn_id, generation)
        if session_id == sid and res[0] is None and not committed_between:
            committed_between.append(True)
            self.commit_answer(sid, turn_id, "text", "en", "Combined live answer.")
        return res

    monkeypatch.setattr(MemoryStore, "resolved_http_reply", commit_between_reads)
    svc = TextTurnService(store=store, model=model, context=ContextAssembler(model, store))
    outcome = asyncio.run(svc.turn("What was my dog's name?", "en", session_id=sid))
    assert committed_between == [True]
    assert outcome.reply == "Combined live answer."


def test_r4_observation_delete_safety_deadline_note_cutoff_and_grouped_order_scaling(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    """R4 P1/P2: delayed observation never resurrects after session delete, cutoff retains pre-stored deadline note, and 6000-member group sorts linearly."""
    import time

    from therapy.dialogue.policy import rehydrated_turns
    from therapy.integrations.pipecat import pipeline as p
    from therapy.knowledge.user_model import UserModel
    from therapy.memory.store import RowDict

    # 1. P1 #2: add_observation(require_stored_session=True) skips inserting after session deletion.
    store = MemoryStore(data_dir)
    model = UserModel(data_dir)
    sid = store.create_session()
    gen = store.transcript_generation()
    assert store.delete_session(sid, mode="remove_derived")
    assert (
        model.add_observation(
            "Deleted turn text.",
            session_id=sid,
            language="en",
            require_stored_session=True,
            expected_generation=gen,
        )
        is None
    )
    assert model.pending_observations(sid, include_processed=True) == []

    # 2. P2 #6: rehydrated_turns retains pre-stored deadline note answering voice rows at the 40-row boundary.
    turns: list[RowDict] = [
        {"id": 1, "role": "assistant", "text": "Deadline note.", "answers_turn_id": None, "covered_by_reply": None},
        {"id": 2, "role": "user", "text": "First piece.", "answers_turn_id": None, "covered_by_reply": 1},
        {"id": 3, "role": "user", "text": "Second piece.", "answers_turn_id": None, "covered_by_reply": 1},
    ]
    next_id = 4
    for i in range(19):
        uid = next_id
        aid = next_id + 1
        next_id += 2
        turns.append({"id": uid, "role": "user", "text": f"Q{i}", "answers_turn_id": None, "covered_by_reply": None})
        turns.append({"id": aid, "role": "assistant", "text": f"A{i}", "answers_turn_id": uid, "covered_by_reply": None})
    selected = rehydrated_turns(turns, limit=40)
    selected_ids = [int(t["id"]) for t in selected]  # type: ignore[arg-type]
    assert 1 in selected_ids
    assert 2 in selected_ids
    assert 3 in selected_ids

    # 3. P2 #7: Single 6,000-member co-covered reply group sorts in linear time (< 100 ms).
    big_group: list[RowDict] = [
        {"id": i, "role": "user", "presentation_seq": 6001 - i, "covered_by_reply": 6001}
        for i in range(1, 6001)
    ]
    big_group.append({"id": 6001, "role": "assistant", "answers_turn_id": 6000, "presentation_seq": 6001})
    started = time.perf_counter()
    orders = p._causal_turn_orders(big_group)  # pyright: ignore[reportPrivateUsage]
    elapsed_ms = (time.perf_counter() - started) * 1000
    assert len(orders) == 6001
    assert elapsed_ms < 100.0, f"grouped _causal_turn_orders regressed to O(N^2): {elapsed_ms:.1f} ms"


def test_r5_wave0_read_resilience_snapshot_cutoff_boundary_and_merge(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    """R5 P1/P2 regressions: atomic boundary check, single-snapshot causal read, cutoff primary expansion, and O(N log N) merge."""
    import time

    from therapy.dialogue.policy import rehydrated_turns
    from therapy.integrations.pipecat import pipeline as p
    from therapy.integrations.pipecat.dialogue_context import (
        DialogueContext,
        DialogueRow,
        LLMContext,
    )
    from therapy.knowledge.user_model import UserModel
    from therapy.memory.store import MemoryStore, RowDict

    # 1. R5 P1 #5: add_observation checks never_store inside the BEGIN IMMEDIATE write transaction.
    store = MemoryStore(data_dir)
    sid = store.create_session()
    model = UserModel(data_dir)
    traced: list[tuple[str, bool]] = []
    with model._connect() as conn:  # pyright: ignore[reportPrivateUsage]
        def _trace(stmt: str) -> None:
            low = stmt.lower()
            if "from boundaries" in low:
                traced.append(("boundary", conn.in_transaction))
            if "insert into observation_inbox" in low:
                traced.append(("observation", conn.in_transaction))

        conn.set_trace_callback(_trace)
        try:
            obs_id = model.add_observation(
                "Today was sunny.",
                session_id=sid,
                require_stored_session=True,
                expected_generation=store.transcript_generation(),
            )
        finally:
            conn.set_trace_callback(None)
    assert obs_id is not None
    assert ("boundary", True) in traced
    assert ("observation", True) in traced

    # 2. R5 P2 #8: session_turns_with_causal_fields reads a single SQLite snapshot.
    reader = MemoryStore(data_dir)
    writer = MemoryStore(data_dir)
    snap_sid = writer.create_session()
    u1 = writer.add_turn(snap_sid, "user", "text", "en", "First", client_turn_id="snap-1")
    u2 = writer.add_turn(snap_sid, "user", "text", "en", "Second", client_turn_id="snap-2")
    orig_rows = MemoryStore._session_turn_rows  # pyright: ignore[reportPrivateUsage]
    committed: list[int] = []

    def _commit_after_read(
        self: MemoryStore, query: str, session_id: str, **kwargs: object
    ) -> list[RowDict]:
        rows = orig_rows(self, query, session_id, **kwargs)  # type: ignore[arg-type]
        if session_id == snap_sid and not committed:
            committed.append(
                writer.commit_answer(
                    snap_sid, u2, "text", "en", "Answer", covered_turn_ids=[u1]
                ).turn_id
            )
        return rows

    with monkeypatch.context() as mp:
        mp.setattr(MemoryStore, "_session_turn_rows", _commit_after_read)
        snap_rows = reader.session_turns_with_causal_fields(snap_sid)
    snap_ids = {int(r["id"]) for r in snap_rows}  # type: ignore[arg-type]
    assert committed
    for row in snap_rows:
        cov = row.get("covered_by_reply")
        if isinstance(cov, int):
            assert cov in snap_ids

    # 3. R5 P2 #6: rehydrated_turns expands a 4-piece late-bound deadline group when only the primary survives the cutoff.
    cutoff_turns: list[RowDict] = [
        {"id": 1, "role": "assistant", "text": "Deadline note.", "answers_turn_id": 5, "covered_by_reply": None},
        {"id": 2, "role": "user", "text": "Piece 0.", "answers_turn_id": None, "covered_by_reply": 1},
        {"id": 3, "role": "user", "text": "Piece 1.", "answers_turn_id": None, "covered_by_reply": 1},
        {"id": 4, "role": "user", "text": "Piece 2.", "answers_turn_id": None, "covered_by_reply": 1},
        {"id": 5, "role": "user", "text": "Piece 3.", "answers_turn_id": None, "covered_by_reply": None},
    ]
    next_id = 6
    for i in range(19):
        uid = next_id
        aid = next_id + 1
        next_id += 2
        cutoff_turns.append({"id": uid, "role": "user", "text": f"Q{i}", "answers_turn_id": None, "covered_by_reply": None})
        cutoff_turns.append({"id": aid, "role": "assistant", "text": f"A{i}", "answers_turn_id": uid, "covered_by_reply": None})
    cutoff_turns.append({"id": next_id, "role": "assistant", "text": "Tail note.", "answers_turn_id": None, "covered_by_reply": None})
    kept = rehydrated_turns(cutoff_turns, limit=40)
    kept_ids = {int(t["id"]) for t in kept}  # type: ignore[arg-type]
    assert {1, 2, 3, 4, 5} <= kept_ids

    # 4. R5 catchup: DialogueContext.merge scales in O(N log N) for 2,000 unseen rows (< 100 ms).
    n = 2000
    rid = n + 1
    synth_turns: list[RowDict] = [
        {"role": "user", "id": k, "presentation_seq": k, "covered_by_reply": rid}
        for k in range(1, n + 1)
    ]
    synth_turns.append({"role": "assistant", "id": rid, "answers_turn_id": n})
    synth_orders = p._causal_turn_orders(synth_turns)  # pyright: ignore[reportPrivateUsage]
    synth_rows = [
        DialogueRow(int(t["id"]), str(t["role"]), str(t["id"]), synth_orders[int(t["id"])])  # type: ignore[arg-type]
        for t in synth_turns
    ]
    ctx = DialogueContext(LLMContext(messages=[]))
    t0 = time.perf_counter()
    merged = ctx.merge(synth_rows)
    merge_ms = (time.perf_counter() - t0) * 1000
    assert len(merged) == n + 1
    assert merge_ms < 100.0, f"DialogueContext.merge regressed to O(N^2): {merge_ms:.1f} ms"
    assert [m["content"] for m in ctx.get_messages()] == [str(i) for i in range(1, rid + 1)]  # type: ignore[index]

    # 5. R6 P2 #8 & P3 #10: bulk merge preserves trailing system notes relative to known dialogue
    #    and stays O(N log N) even when an untracked dialogue message is present.
    note_ctx = DialogueContext(
        LLMContext(messages=[{"role": "system", "content": "Opening instructions"}])
    )
    note_ctx.install_words(20, "assistant", "The earlier reply", order_key=(20, 1, 20, 20))
    note_ctx.add_message({"role": "system", "content": "Use Portuguese for the next reply."})
    note_batch = (
        DialogueRow(10, "user", "The earlier question", (10, 0, 10, 10)),
        DialogueRow(30, "user", "The next question", (30, 0, 30, 30)),
    )
    assert note_ctx.merge(note_batch) == note_batch
    assert [m["content"] for m in note_ctx.get_messages()] == [  # type: ignore[index]
        "Opening instructions",
        "The earlier question",
        "The earlier reply",
        "Use Portuguese for the next reply.",
        "The next question",
    ]
    untracked_ctx = DialogueContext(
        LLMContext(messages=[{"role": "user", "content": "Untracked user"}])
    )
    t_untracked = time.perf_counter()
    assert len(untracked_ctx.merge(synth_rows)) == n + 1
    untracked_ms = (time.perf_counter() - t_untracked) * 1000
    assert untracked_ms < 100.0, f"untracked merge regressed to O(N^2): {untracked_ms:.1f} ms"
    assert [m["content"] for m in untracked_ctx.get_messages()[1:]] == [  # type: ignore[index]
        str(i) for i in range(1, rid + 1)
    ]

    # 6. R7 P2 #6 & #7: coalesced barge-in targets the actual interrupting recording,
    #    and rekey + bulk merge preserves untracked opening dialogue while reordering tracked rows.
    for interrupter in ("early", "late"):
        b_ctx = DialogueContext(LLMContext(messages=[]))
        b_ctx.install_words(1, "user", "How did the appointment go?")
        b_ctx.install_words(2, "assistant", "It was difficult to get started.")
        b_ctx.install_words(3, "user", "The earlier recording.")
        b_ctx.install_words(4, "user", "The later recording.")
        v_turns = (
            p._VoiceReplyTurn(3, "early", "The earlier recording.", "en", 3),  # pyright: ignore[reportPrivateUsage]
            p._VoiceReplyTurn(4, "late", "The later recording.", "en", 4),  # pyright: ignore[reportPrivateUsage]
        )
        barges = p._BargeIns()  # pyright: ignore[reportPrivateUsage]
        barges.note(
            interrupter,
            (p._BargedInReply(2, "It was difficult to get started.", 300),),  # pyright: ignore[reportPrivateUsage]
        )
        b_req = p._ReplyRequestFrame(  # pyright: ignore[reportPrivateUsage]
            context=b_ctx,
            voice_turns=v_turns,
            barged_in=barges.take(t.client_turn_id for t in v_turns),
        )
        proj_words = [
            str(m["content"])  # type: ignore[index]
            for m in p._provider_request(b_req).context.get_messages()  # pyright: ignore[reportPrivateUsage]
        ]
        addressed = proj_words[proj_words.index(p._UNHEARD_CUT_OFF_NOTE) + 1]  # pyright: ignore[reportPrivateUsage]
        expected_voice = next(t.text for t in v_turns if t.client_turn_id == interrupter)
        assert addressed == expected_voice

    rk_ctx = DialogueContext(LLMContext(messages=[{"role": "assistant", "content": "Hello."}]))
    rk_ctx.install_words(1, "user", "Typed question")
    rk_ctx.install_words(2, "user", "Earlier recording")
    rk_ctx.note_before(1, {"role": "system", "content": "Question note"})
    rk_ctx.merge(
        [
            DialogueRow(1, "user", "Typed question", (1, 0, 2, 1)),
            DialogueRow(2, "user", "Earlier recording", (1, 0, 1, 2)),
            DialogueRow(3, "assistant", "Their combined answer", (1, 1, 3, 3)),
            DialogueRow(4, "user", "Next question", (4, 0, 4, 4)),
        ]
    )
    assert [m["content"] for m in rk_ctx.get_messages()] == [  # type: ignore[index]
        "Hello.",
        "Earlier recording",
        "Question note",
        "Typed question",
        "Their combined answer",
        "Next question",
    ]


def test_r7_two_recordings_preserve_answer_ownership(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    """R7 P1 ownership oracle: with V1, V2, and typed Q, V1 finishing first never answers unabsorbed Q."""
    import asyncio

    from tests.suites.integration import test_voice_turn_pipeline as vp
    from tests.utils.voice_pipeline_scenario import finalizing_runner
    from therapy.integrations.pipecat import pipeline as p
    from therapy.memory.store import MemoryStore

    monkeypatch.setattr(p, "SmallWebRTCTransport", vp._RecordingTransport)  # pyright: ignore[reportPrivateUsage]
    monkeypatch.setenv("THERAPY_RECONNECT_GRACE_SECS", "0.05")
    v1_text = "My dog is called Thor."
    v2_text = "The second recording."
    q_text = "What is the name of my dog?"

    store = MemoryStore(data_dir)
    sid = store.create_session()
    first_gate = asyncio.Event()
    second_gate = asyncio.Event()

    class _TwoDecodes:
        calls = 0

        async def wait(self) -> None:
            self.calls += 1
            await (first_gate if self.calls == 1 else second_gate).wait()

    vp._simulate_stt_on_release(  # pyright: ignore[reportPrivateUsage]
        monkeypatch, [v1_text, v2_text], blocked_until=cast(asyncio.Event, _TwoDecodes())
    )
    requests = vp._answers_by_name(monkeypatch)  # pyright: ignore[reportPrivateUsage]

    async def deliver_two(handler: vp._AppMessageHandler, tr: object) -> None:  # pyright: ignore[reportPrivateUsage]
        await vp._deliver_audio_turn(handler, tr, "v1")  # pyright: ignore[reportPrivateUsage]
        await vp._until(lambda: store.voice_intake("v1") is not None, "V1", 4)  # pyright: ignore[reportPrivateUsage]
        await vp._deliver_audio_turn(handler, tr, "v2")  # pyright: ignore[reportPrivateUsage]
        await vp._until(lambda: store.voice_intake("v2") is not None, "V2", 4)  # pyright: ignore[reportPrivateUsage]
        await handler(tr, {"type": "user_text", "text": q_text}, "client")
        try:
            first_gate.set()
            await vp._until(  # pyright: ignore[reportPrivateUsage]
                lambda: (i := store.voice_intake("v1")) is not None and i.state == "completed",
                "V1 answered",
                6,
            )
            rows_after_v1 = store.session_turns_with_causal_fields(sid)
            first_prompt = requests[0].said("user")
            own_id = next(r["answers_turn_id"] for r in rows_after_v1 if r["role"] == "assistant")
            own_text = next(r["text"] for r in rows_after_v1 if r["id"] == own_id)
            assert first_prompt[-1] == own_text
            assert first_prompt == [v1_text]
        finally:
            first_gate.set()
            second_gate.set()
        await vp._until(  # pyright: ignore[reportPrivateUsage]
            lambda: (i := store.voice_intake("v2")) is not None and i.state == "completed",
            "V2 answered",
            8,
        )

    with finalizing_runner(20) as runner:
        vp._run_bot_with_delivery(  # pyright: ignore[reportPrivateUsage]
            monkeypatch, deliver_two, new_session=False, resume_session_id=sid, runner=runner
        )
    final_rows = store.session_turns_with_causal_fields(sid)
    q_id = next(r["id"] for r in final_rows if r["text"] == q_text)
    assert sum(1 for r in final_rows if r["role"] == "assistant" and r["answers_turn_id"] == q_id) == 1


def test_r6_exhausted_absorb_preserves_answer_ownership(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    """R6 P1 ownership oracle: exhausted unanswered_later_text_turns reads isolate V1 from an accepted HTTP Q."""
    import asyncio
    import sqlite3

    from tests.suites.integration import test_voice_turn_pipeline as vp
    from tests.utils.voice_pipeline_scenario import finalizing_runner
    from therapy.integrations.pipecat import pipeline as p
    from therapy.memory.store import MemoryStore, RowDict

    monkeypatch.setattr(p, "SmallWebRTCTransport", vp._RecordingTransport)  # pyright: ignore[reportPrivateUsage]
    monkeypatch.setenv("THERAPY_RECONNECT_GRACE_SECS", "0.05")
    v1_text = "My dog is called Thor."
    q_text = "What is the name of my dog?"
    store = MemoryStore(data_dir)
    sid = store.create_session()
    stt = asyncio.Event()
    orig_unanswered = MemoryStore.unanswered_later_text_turns
    fault_hits: list[int] = []

    def busy_three(self: MemoryStore, session_id: str, after_pseq: int) -> list[RowDict]:
        if session_id == sid and len(fault_hits) < 3:
            fault_hits.append(after_pseq)
            raise sqlite3.OperationalError("database is locked")
        return orig_unanswered(self, session_id, after_pseq)

    monkeypatch.setattr(MemoryStore, "unanswered_later_text_turns", busy_three)
    vp._simulate_stt_on_release(monkeypatch, [v1_text], blocked_until=stt)  # pyright: ignore[reportPrivateUsage]
    requests = vp._answers_by_name(monkeypatch)  # pyright: ignore[reportPrivateUsage]

    async def deliver_fault(handler: vp._AppMessageHandler, tr: object) -> None:  # pyright: ignore[reportPrivateUsage]
        await vp._deliver_audio_turn(handler, tr, "v-fault")  # pyright: ignore[reportPrivateUsage]
        await vp._until(lambda: store.voice_intake("v-fault") is not None, "V-fault", 4)  # pyright: ignore[reportPrivateUsage]
        store.add_turn(sid, "user", "text", "en", q_text, client_turn_id="http-q-fault")
        stt.set()
        await vp._until(  # pyright: ignore[reportPrivateUsage]
            lambda: (i := store.voice_intake("v-fault")) is not None and i.state == "completed",
            "V-fault answered",
            6,
        )

    with finalizing_runner(15) as runner:
        vp._run_bot_with_delivery(  # pyright: ignore[reportPrivateUsage]
            monkeypatch, deliver_fault, new_session=False, resume_session_id=sid, runner=runner
        )
    rows = store.session_turns_with_causal_fields(sid)
    assert len(fault_hits) == 3
    own_id = next(r["answers_turn_id"] for r in rows if r["role"] == "assistant")
    own_text = next(r["text"] for r in rows if r["id"] == own_id)
    assert requests[-1].said("user")[-1] == own_text
    assert requests[-1].said("user") == [v1_text]


def test_r8_takeover_commit_position_and_voice_publish_without_postcommit_read(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    """R8 P1 #1, #2, #4: reply takeover retains inherited questions and voice commits return session position without post-commit reads."""
    import asyncio
    import sqlite3

    from tests.suites.integration import test_voice_turn_pipeline as vp
    from tests.utils.voice_pipeline_scenario import finalizing_runner
    from therapy.integrations.pipecat import pipeline as p
    from therapy.memory.store import MemoryStore

    # 1. R8 P1 #1: Taking over an unfinished typed-batch reply retains Q2 and Q3 in the replacement request and SQLite.
    d1 = data_dir / "takeover"
    d1.mkdir()
    with monkeypatch.context() as mp:
        mp.setenv("THERAPY_DATA_DIR", str(d1))
        mp.setattr(p, "SmallWebRTCTransport", vp._RecordingTransport)  # pyright: ignore[reportPrivateUsage]
        mp.setattr(p, "_TYPED_VOICE_HOLD_DEADLINE_S", 0.35)
        mp.setenv("THERAPY_RECONNECT_GRACE_SECS", "0.05")
        store1 = MemoryStore(d1)
        sid1: str | None = None
        stt1 = asyncio.Event()
        gate1 = asyncio.Event()
        first1 = asyncio.Event()
        calls1: list[list[str]] = []
        v_text = "I named the dog Thor."
        q2, q3, q4 = "What was my dog's name?", "How old is he?", "One more thought."
        vp._simulate_stt_on_release(mp, [v_text], blocked_until=stt1)  # pyright: ignore[reportPrivateUsage]
        orig_llm = p.DeterministicTestLLM.process_frame

        async def _delay_first(
            self: p.DeterministicTestLLM, frame: object, direction: object
        ) -> None:
            if isinstance(frame, p.LLMContextFrame):
                calls1.append(
                    [
                        str(cast(dict[str, object], m).get("content", ""))
                        for m in frame.context.get_messages()
                        if isinstance(m, dict) and cast(dict[str, object], m).get("role") == "user"
                    ]
                )
                if len(calls1) == 1:
                    first1.set()
                    await gate1.wait()
            await orig_llm(self, frame, direction)  # type: ignore[arg-type]

        mp.setattr(p.DeterministicTestLLM, "process_frame", _delay_first)

        async def _deliver_takeover(
            handler: vp._AppMessageHandler, tr: object  # pyright: ignore[reportPrivateUsage]
        ) -> None:
            nonlocal sid1
            await vp._deliver_audio_turn(handler, tr, "takeover-v1")  # pyright: ignore[reportPrivateUsage]
            await vp._until(lambda: store1.voice_intake("takeover-v1") is not None, "V1", 4)  # pyright: ignore[reportPrivateUsage]
            intake1 = store1.voice_intake("takeover-v1")
            assert intake1 is not None
            sid1 = intake1.session_id
            try:
                for q in (q2, q3):
                    await handler(tr, {"type": "user_text", "text": q}, "client")
                await asyncio.wait_for(first1.wait(), 5)
                await handler(tr, {"type": "user_text", "text": q4}, "client")
                stt1.set()
                await vp._until(lambda: len(calls1) >= 2, "replacement request", 4)  # pyright: ignore[reportPrivateUsage]
                await vp._until(  # pyright: ignore[reportPrivateUsage]
                    lambda: (i := store1.voice_intake("takeover-v1")) is not None
                    and i.state == "completed",
                    "takeover completed",
                    5,
                )
            finally:
                gate1.set()
                stt1.set()

        with finalizing_runner(15) as runner1:
            vp._run_bot_with_delivery(mp, _deliver_takeover, runner=runner1)  # pyright: ignore[reportPrivateUsage]

        assert sid1 is not None
        assert calls1[0] == [q2, q3]
        assert calls1[1] == [v_text, q2, q3, q4]
        rows1 = store1.session_turns_with_causal_fields(sid1)
        for text_item in (q2, q3, q4, v_text):
            row = next(r for r in rows1 if r["text"] == text_item)
            assert row["covered_by_reply"] is not None or any(
                a["answers_turn_id"] == row["id"] for a in rows1
            )

    # 2. R8 P1 #2 & #4: With prior conversation rows (global ID != session position) AND
    #    turn_presentation_seq failing unconditionally, voice commits carry exact presentation_seq
    #    from add_turn_once, publish immediately, and preserve two-recording answer ownership.
    d2 = data_dir / "commit-pseq"
    d2.mkdir()
    with monkeypatch.context() as mp:
        mp.setenv("THERAPY_DATA_DIR", str(d2))
        mp.setattr(p, "SmallWebRTCTransport", vp._RecordingTransport)  # pyright: ignore[reportPrivateUsage]
        mp.setenv("THERAPY_RECONNECT_GRACE_SECS", "0.05")
        store2 = MemoryStore(d2)
        prior = store2.create_session()
        store2.add_turn(prior, "user", "text", "en", "prior one")
        store2.add_turn(prior, "user", "text", "en", "prior two")
        sid2 = store2.create_session()
        import inspect

        pseq_calls: list[int] = []

        def _fail_pseq(self: MemoryStore, session_id: str, turn_id: int) -> int | None:
            del self, session_id
            frame = inspect.currentframe()
            caller = frame.f_back.f_code.co_name if frame and frame.f_back else ""
            if caller == "record_user_voice":
                pseq_calls.append(turn_id)
            raise sqlite3.OperationalError("database is locked")

        mp.setattr(MemoryStore, "turn_presentation_seq", _fail_pseq)
        g1, g2 = asyncio.Event(), asyncio.Event()

        class _Gates:
            n = 0

            async def wait(self) -> None:
                self.n += 1
                await (g1 if self.n == 1 else g2).wait()

        v1_t, v2_t, q_t = "My dog is called Thor.", "Second recording.", "What is my dog's name?"
        vp._simulate_stt_on_release(  # pyright: ignore[reportPrivateUsage]
            mp, [v1_t, v2_t], blocked_until=cast(asyncio.Event, _Gates())
        )
        reqs2 = vp._answers_by_name(mp)  # pyright: ignore[reportPrivateUsage]

        async def _deliver_two_fault(
            handler: vp._AppMessageHandler, tr: object  # pyright: ignore[reportPrivateUsage]
        ) -> None:
            await vp._deliver_audio_turn(handler, tr, "v1-pseq")  # pyright: ignore[reportPrivateUsage]
            await vp._until(lambda: store2.voice_intake("v1-pseq") is not None, "v1", 4)  # pyright: ignore[reportPrivateUsage]
            await vp._deliver_audio_turn(handler, tr, "v2-pseq")  # pyright: ignore[reportPrivateUsage]
            await vp._until(lambda: store2.voice_intake("v2-pseq") is not None, "v2", 4)  # pyright: ignore[reportPrivateUsage]
            await handler(tr, {"type": "user_text", "text": q_t}, "client")
            try:
                g1.set()
                await vp._until(  # pyright: ignore[reportPrivateUsage]
                    lambda: (i := store2.voice_intake("v1-pseq")) is not None
                    and i.state == "completed",
                    "v1 answered",
                    6,
                )
                assert reqs2[0].said("user") == [v1_t]
                raw_wire = cast(
                    list[object], tr.output_processor.messages  # type: ignore[attr-defined]
                )
                wire_texts: list[object] = [
                    cast(dict[str, object], m).get("text")
                    for m in raw_wire
                    if isinstance(m, dict)
                    and cast(dict[str, object], m).get("type") == "transcript"
                ]
                assert v1_t in wire_texts
            finally:
                g1.set()
                g2.set()
            await vp._until(  # pyright: ignore[reportPrivateUsage]
                lambda: (i := store2.voice_intake("v2-pseq")) is not None
                and i.state == "completed",
                "v2 answered",
                8,
            )

        with finalizing_runner(20) as runner2:
            vp._run_bot_with_delivery(  # pyright: ignore[reportPrivateUsage]
                mp, _deliver_two_fault, new_session=False, resume_session_id=sid2, runner=runner2
            )
        final2 = store2.session_turns_with_causal_fields(sid2)
        q_row2 = next(r for r in final2 if r["text"] == q_t)
        assert (
            sum(1 for r in final2 if r["role"] == "assistant" and r["answers_turn_id"] == q_row2["id"])
            == 1
        )
        # R9 P2 #6: record_user_voice must never invoke a post-commit turn_presentation_seq read.
        assert pseq_calls == []


def test_r8_http_pending_note_conflict_offloop_and_bounded_reads(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    """R8 P1 #3, P2 #7, #8 & R7 mutation coverage: HTTP pending-note/conflict/off-loop and bounded live batch/absorb reads."""
    import asyncio
    import sqlite3
    import threading
    import time
    from collections.abc import Awaitable, Callable
    from concurrent.futures import ThreadPoolExecutor

    import httpx
    from fastapi.testclient import TestClient

    from tests.conftest import (
        _reset_app_singletons,  # pyright: ignore[reportPrivateUsage]
    )
    from tests.suites.integration import test_voice_turn_pipeline as vp
    from tests.utils.voice_pipeline_scenario import finalizing_runner
    from therapy.dialogue import responder, text_turn
    from therapy.integrations.pipecat import pipeline as p
    from therapy.memory.store import MemoryStore
    from therapy.server import app as server_app

    # 1. R8 P1 #3 & R7 HTTP conflict: persistent pseq/pending busy errors return HTTP 200
    #    at hold cap WITH pending-recording note (when pending) and quickly without 409 (when idle).
    for mode in ("idle-pseq", "pending-pseq", "pending-busy"):
        sub = data_dir / f"http-{mode}"
        sub.mkdir()
        with monkeypatch.context() as mp:
            mp.setenv("THERAPY_DATA_DIR", str(sub))
            mp.setenv("THERAPY_TEST_MODE", "1")
            mp.setattr(text_turn, "_HTTP_VOICE_HOLD_DEADLINE_S", 0.35)
            mp.setattr(text_turn, "recognized_reply_observation_s", lambda: 2.0)
            _reset_app_singletons()
            store = MemoryStore(sub)
            sid = store.create_session()
            if mode.startswith("pending"):
                store.accept_voice_intake(sid, f"rec-{mode}", b"\x01\x02" * 1600, 16000)
            seen_history: list[dict[str, str]] = []
            orig_respond = responder._DeterministicResponder.respond  # pyright: ignore[reportPrivateUsage]

            async def _rec(
                self: responder._DeterministicResponder,  # pyright: ignore[reportPrivateUsage]
                text: str,
                context: object,
                *,
                _hist: list[dict[str, str]] = seen_history,
                _orig: Callable[..., Awaitable[str]] = orig_respond,
                **kwargs: object,
            ) -> str:
                raw_hist = kwargs.get("history")
                if isinstance(raw_hist, list):
                    _hist.extend(cast(list[dict[str, str]], raw_hist))
                return await _orig(self, text, context, **kwargs)

            def _busy(*_args: object, **_kwargs: object) -> object:
                raise sqlite3.OperationalError("database is locked")

            mp.setattr(responder._DeterministicResponder, "respond", _rec)  # pyright: ignore[reportPrivateUsage]
            if mode in ("idle-pseq", "pending-pseq"):
                mp.setattr(MemoryStore, "turn_presentation_seq", _busy)
            if mode == "pending-busy":
                mp.setattr(MemoryStore, "has_earlier_pending_voice_intakes", _busy)
            with TestClient(server_app.app, raise_server_exceptions=False) as client:
                t0 = time.monotonic()
                resp = cast(
                    httpx.Response,
                    client.post(  # pyright: ignore[reportUnknownMemberType]
                        "/api/turn",
                        json={
                            "text": "Did you get my recording?",
                            "session_id": sid,
                            "language": "en",
                        },
                    ),
                )
                dt = time.monotonic() - t0
            assert resp.status_code == 200, (mode, resp.status_code, resp.text)
            assert dt < 1.8, (mode, dt)
            has_note = any(
                m.get("content") == text_turn._HTTP_VOICE_STILL_TRANSCRIBING_NOTE  # pyright: ignore[reportPrivateUsage]
                for m in seen_history
            )
            assert has_note is mode.startswith("pending"), (mode, seen_history)

    # 2. R8 P2 #8: slow optional turn_presentation_seq runs off the event loop so /health responds < 0.5s.
    sub_loop = data_dir / "http-loop"
    sub_loop.mkdir()
    with monkeypatch.context() as mp:
        mp.setenv("THERAPY_DATA_DIR", str(sub_loop))
        mp.setenv("THERAPY_TEST_MODE", "1")
        _reset_app_singletons()
        store_l = MemoryStore(sub_loop)
        sid_l = store_l.create_session()
        entered_l, release_l = threading.Event(), threading.Event()
        orig_pseq_l = MemoryStore.turn_presentation_seq

        def _slow_pseq(self: MemoryStore, session_id: str, turn_id: int) -> int | None:
            if session_id == sid_l:
                entered_l.set()
                release_l.wait(1.5)
            return orig_pseq_l(self, session_id, turn_id)

        mp.setattr(MemoryStore, "turn_presentation_seq", _slow_pseq)
        with TestClient(server_app.app) as client_l:
            def _post_turn() -> httpx.Response:
                return cast(
                    httpx.Response,
                    client_l.post(  # pyright: ignore[reportUnknownMemberType]
                        "/api/turn",
                        json={
                            "text": "Good morning",
                            "session_id": sid_l,
                            "language": "en",
                        },
                    ),
                )

            with ThreadPoolExecutor(1) as pool:
                post_fut = pool.submit(_post_turn)
                try:
                    assert entered_l.wait(4.0)
                    t_h = time.monotonic()
                    health = cast(
                        httpx.Response,
                        client_l.get("/health"),  # pyright: ignore[reportUnknownMemberType]
                    )
                    health_dt = time.monotonic() - t_h
                finally:
                    release_l.set()
                assert health.status_code == 200
                assert post_fut.result(timeout=5.0).status_code == 200
                assert health_dt < 0.5, health_dt

    # 3. R8 P2 #7 + R7 typed/absorb in-flight read bounds:
    #    (a) 6-question typed batch with 650 ms owed_reconnect_reply reads shares one 0.5s deadline.
    sub_batch = data_dir / "batch-deadline"
    sub_batch.mkdir()
    with monkeypatch.context() as mp:
        mp.setenv("THERAPY_DATA_DIR", str(sub_batch))
        mp.setattr(p, "SmallWebRTCTransport", vp._RecordingTransport)  # pyright: ignore[reportPrivateUsage]
        mp.setattr(p, "_TYPED_VOICE_HOLD_DEADLINE_S", 0.35)
        mp.setenv("THERAPY_RECONNECT_GRACE_SECS", "0.05")
        store_b = MemoryStore(sub_batch)
        sid_b = store_b.create_session()
        stt_b = asyncio.Event()
        vp._simulate_stt_on_release(mp, ["Background recording."], blocked_until=stt_b)  # pyright: ignore[reportPrivateUsage]
        calls_b = vp._answers_by_name(mp)  # pyright: ignore[reportPrivateUsage]
        orig_run = p.run_in_thread
        slow_release = threading.Event()

        async def _slow_owed(
            kind: object, fn: Callable[..., object], *args: object, **kwargs: object
        ) -> object:
            if getattr(fn, "__name__", "") == "owed_reconnect_reply":
                def _blocked() -> object:
                    slow_release.wait(1.0)
                    return fn(*args, **kwargs)

                return await orig_run(kind, _blocked)  # type: ignore[arg-type]
            return await orig_run(kind, fn, *args, **kwargs)  # type: ignore[arg-type]

        mp.setattr(p, "run_in_thread", _slow_owed)

        async def _deliver_batch(
            handler: vp._AppMessageHandler, tr: object  # pyright: ignore[reportPrivateUsage]
        ) -> None:
            await vp._deliver_audio_turn(handler, tr, "batch-v1")  # pyright: ignore[reportPrivateUsage]
            await vp._until(lambda: store_b.voice_intake("batch-v1") is not None, "v1", 4)  # pyright: ignore[reportPrivateUsage]
            t_start = time.monotonic()
            for q in ("Q1", "Q2", "Q3", "Q4", "Q5", "Q6"):
                await handler(tr, {"type": "user_text", "text": q}, "client")
            try:
                await vp._until(lambda: bool(calls_b), "batch provider", 4)  # pyright: ignore[reportPrivateUsage]
                batch_dt = time.monotonic() - t_start
                assert batch_dt < 1.5, batch_dt
                assert calls_b[0].said("user") == ["Q1", "Q2", "Q3", "Q4", "Q5", "Q6"]
            finally:
                slow_release.set()
                stt_b.set()

        with finalizing_runner(15) as runner_b:
            vp._run_bot_with_delivery(  # pyright: ignore[reportPrivateUsage]
                mp, _deliver_batch, new_session=False, resume_session_id=sid_b, runner=runner_b
            )

    #    (b) Blocked voice-absorb has_earlier_pending_voice_intakes read is bounded so voice answers promptly.
    sub_abs = data_dir / "absorb-deadline"
    sub_abs.mkdir()
    with monkeypatch.context() as mp:
        mp.setenv("THERAPY_DATA_DIR", str(sub_abs))
        mp.setattr(p, "SmallWebRTCTransport", vp._RecordingTransport)  # pyright: ignore[reportPrivateUsage]
        mp.setenv("THERAPY_RECONNECT_GRACE_SECS", "0.05")
        store_a = MemoryStore(sub_abs)
        sid_a = store_a.create_session()
        abs_release = threading.Event()
        orig_pending_a = MemoryStore.has_earlier_pending_voice_intakes

        def _block_absorb(
            self: MemoryStore, session_id: str, before_pseq: int
        ) -> bool:
            if session_id == sid_a:
                abs_release.wait(10.0)
            return orig_pending_a(self, session_id, before_pseq)

        mp.setattr(MemoryStore, "has_earlier_pending_voice_intakes", _block_absorb)
        vp._simulate_stt_on_release(mp, ["I named the dog Thor."])  # pyright: ignore[reportPrivateUsage]
        calls_a = vp._answers_by_name(mp)  # pyright: ignore[reportPrivateUsage]

        async def _deliver_abs(
            handler: vp._AppMessageHandler, tr: object  # pyright: ignore[reportPrivateUsage]
        ) -> None:
            t_start = time.monotonic()
            await vp._deliver_audio_turn(handler, tr, "abs-v1")  # pyright: ignore[reportPrivateUsage]
            try:
                await vp._until(  # pyright: ignore[reportPrivateUsage]
                    lambda: (i := store_a.voice_intake("abs-v1")) is not None
                    and i.state == "completed",
                    "voice answered despite blocked absorb read",
                    8,
                )
                assert time.monotonic() - t_start < 7.5
                assert calls_a
                assert calls_a[0].said("user") == ["I named the dog Thor."]
            finally:
                abs_release.set()

        with finalizing_runner(15) as runner_a:
            vp._run_bot_with_delivery(  # pyright: ignore[reportPrivateUsage]
                mp, _deliver_abs, new_session=False, resume_session_id=sid_a, runner=runner_a
            )


def test_r9_http_cancellation_accurate_pending_note_and_blocked_worker_bounds(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    """R9 P1 #1, #2 & P2 #4, #6: HTTP reservation refund on cancel, accurate pending-voice state, and mutation-sensitive worker bounds."""
    import asyncio
    import sqlite3
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    import httpx
    from fastapi.testclient import TestClient

    from tests.conftest import (
        _reset_app_singletons,  # pyright: ignore[reportPrivateUsage]
    )
    from tests.suites.integration import test_voice_turn_pipeline as vp
    from tests.utils.voice_pipeline_scenario import finalizing_runner
    from therapy.dialogue import responder, text_turn
    from therapy.integrations.pipecat import pipeline as p
    from therapy.memory.store import MemoryStore, RowDict
    from therapy.server import app as server_app

    # 1. R9 P1 #1: Cancelling after admission during post-admission advisory read OR provider wait
    #    immediately releases the reservation and allows instant retry of the same submission_id.
    for edge in ("advisory", "provider"):
        d_can = data_dir / f"r9-cancel-{edge}"
        d_can.mkdir()
        with monkeypatch.context() as mp:
            mp.setenv("THERAPY_DATA_DIR", str(d_can))
            mp.setenv("THERAPY_TEST_MODE", "1")
            mp.setattr(text_turn, "_HTTP_VOICE_HOLD_DEADLINE_S", 0.25)
            _reset_app_singletons()
            svc = server_app._text_turn_service()  # pyright: ignore[reportPrivateUsage]
            store = svc.store
            sid = store.create_session()
            store.accept_voice_intake(sid, f"rec-{edge}", b"\x01\x02" * 1600, 16000)
            entered, release = threading.Event(), threading.Event()
            if edge == "advisory":
                def _block_adv(
                    _sid: str,
                    _pseq: int,
                    *,
                    _ent: threading.Event = entered,
                    _rel: threading.Event = release,
                ) -> bool:
                    _ent.set()
                    _rel.wait(4.0)
                    return True

                mp.setattr(store, "has_earlier_pending_voice_intakes", _block_adv)
            else:
                async def _wait_prov(
                    self: responder._DeterministicResponder,  # pyright: ignore[reportPrivateUsage]
                    *_a: object,
                    _ent: threading.Event = entered,
                    **_kw: object,
                ) -> str:
                    del self
                    _ent.set()
                    await asyncio.Event().wait()
                    return ""

                mp.setattr(responder._DeterministicResponder, "respond", _wait_prov)  # pyright: ignore[reportPrivateUsage]

            async def _cancel_turn(
                _svc: text_turn.TextTurnService = svc,
                _sid: str = sid,
                _ent: threading.Event = entered,
                _rel: threading.Event = release,
            ) -> None:
                task = asyncio.create_task(
                    _svc.turn("Could we talk?", "en", session_id=_sid, submission_id="same-sub")
                )
                try:
                    assert await asyncio.to_thread(_ent.wait, 5.0)
                    task.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await task
                finally:
                    _rel.set()

            asyncio.run(_cancel_turn())
            user_row = store.session_turns(sid)[0]
            assert store.reconnect_lease_expiry(sid, cast(int, user_row["id"])) is None

    # 2. R9 P1 #2 (a) & P2 #4: Two concurrent typed POSTs across hold cap with busy pending-intake
    #    read never invent a recording AND never call reconnect_lease_expiry on denied admission.
    d_two = data_dir / "r9-two-typed"
    d_two.mkdir()
    with monkeypatch.context() as mp:
        mp.setenv("THERAPY_DATA_DIR", str(d_two))
        mp.setenv("THERAPY_TEST_MODE", "1")
        mp.setattr(text_turn, "_HTTP_VOICE_HOLD_DEADLINE_S", 0.35)
        _reset_app_singletons()
        store2 = MemoryStore(d_two)
        sid2 = store2.create_session()
        first_in = threading.Event()
        denied_ev = threading.Event()
        rel_first = threading.Event()
        seen_hist: dict[str, list[dict[str, str]]] = {}
        lease_calls: list[int] = []
        orig_admit = MemoryStore.admit_reconnect_answer
        orig_resp = responder._DeterministicResponder.respond  # pyright: ignore[reportPrivateUsage]
        orig_lease = MemoryStore.reconnect_lease_expiry

        def _track_admit(
            self: MemoryStore, *args: object, **kw: object
        ) -> bool:
            res = orig_admit(self, *args, **kw)  # type: ignore[arg-type]
            if not res and not kw.get("allow_earlier_pending_voice") and first_in.is_set():
                denied_ev.set()
            return res

        def _track_lease(
            self: MemoryStore, session_id: str, turn_id: int
        ) -> float | None:
            if session_id == sid2:
                lease_calls.append(turn_id)
            return orig_lease(self, session_id, turn_id)

        async def _hold_first(
            self: responder._DeterministicResponder,  # pyright: ignore[reportPrivateUsage]
            words: str,
            ctx: object,
            **kw: object,
        ) -> str:
            raw_h = kw.get("history")
            if isinstance(raw_h, list):
                seen_hist[words] = list(cast(list[dict[str, str]], raw_h))
            if words == "First typed question":
                first_in.set()
                await asyncio.to_thread(rel_first.wait, 5.0)
            return await orig_resp(self, words, ctx, **kw)  # type: ignore[arg-type]

        def _busy_pending(*_a: object, **_kw: object) -> bool:
            raise sqlite3.OperationalError("database is locked")

        mp.setattr(MemoryStore, "admit_reconnect_answer", _track_admit)
        mp.setattr(MemoryStore, "reconnect_lease_expiry", _track_lease)
        mp.setattr(responder._DeterministicResponder, "respond", _hold_first)  # pyright: ignore[reportPrivateUsage]
        mp.setattr(MemoryStore, "has_earlier_pending_voice_intakes", _busy_pending)

        with TestClient(server_app.app) as cl2:
            def _post_q(words: str) -> httpx.Response:
                return cast(
                    httpx.Response,
                    cl2.post(  # pyright: ignore[reportUnknownMemberType]
                        "/api/turn",
                        json={"text": words, "language": "en", "session_id": sid2},
                    ),
                )

            with ThreadPoolExecutor(2) as pool:
                f1 = pool.submit(_post_q, "First typed question")
                assert first_in.wait(5.0)
                f2 = pool.submit(_post_q, "Second typed question")
                try:
                    assert denied_ev.wait(5.0)
                    time.sleep(0.45)
                finally:
                    rel_first.set()
                assert f1.result(timeout=5.0).status_code == 200
                assert f2.result(timeout=5.0).status_code == 200
        assert lease_calls == []
        assert not any(
            m.get("content") == text_turn._HTTP_VOICE_STILL_TRANSCRIBING_NOTE  # pyright: ignore[reportPrivateUsage]
            for m in seen_hist["Second typed question"]
        )

    # 3. R9 P1 #2 (b): Recording transcribing just before hold cap with busy pending-intake read
    #    supplies the recording's words AND omits any false "still transcribing" instruction.
    d_bnd = data_dir / "r9-boundary"
    d_bnd.mkdir()
    with monkeypatch.context() as mp:
        mp.setenv("THERAPY_DATA_DIR", str(d_bnd))
        mp.setenv("THERAPY_TEST_MODE", "1")
        mp.setattr(text_turn, "_HTTP_VOICE_HOLD_DEADLINE_S", 0.45)
        _reset_app_singletons()
        store_b = MemoryStore(d_bnd)
        sid_b = store_b.create_session()
        store_b.accept_voice_intake(sid_b, "v-bnd", b"\x01\x02" * 1600, 16000)
        claim_b = store_b.claim_voice_intake("v-bnd", claimant="r9", lease_seconds=30)
        assert claim_b is not None
        assert claim_b.claim_token is not None
        claim_token_b = claim_b.claim_token
        acc_ev = threading.Event()
        acc_at: list[float] = []
        orig_acc = MemoryStore.accept_http_turn

        def _obs_acc(self: MemoryStore, *a: object, **kw: object) -> object:
            res: object = orig_acc(self, *a, **kw)  # type: ignore[arg-type]
            acc_at.append(time.monotonic())
            acc_ev.set()
            return res

        hist_b: list[dict[str, str]] = []
        orig_resp_b = responder._DeterministicResponder.respond  # pyright: ignore[reportPrivateUsage]

        async def _rec_b(
            self: responder._DeterministicResponder,  # pyright: ignore[reportPrivateUsage]
            words: str,
            ctx: object,
            **kw: object,
        ) -> str:
            raw_h = kw.get("history")
            if isinstance(raw_h, list):
                hist_b.extend(cast(list[dict[str, str]], raw_h))
            return await orig_resp_b(self, words, ctx, **kw)  # type: ignore[arg-type]

        mp.setattr(MemoryStore, "accept_http_turn", _obs_acc)
        mp.setattr(responder._DeterministicResponder, "respond", _rec_b)  # pyright: ignore[reportPrivateUsage]
        mp.setattr(MemoryStore, "has_earlier_pending_voice_intakes", _busy_pending)
        with TestClient(server_app.app) as cl_b:
            def _post_b() -> httpx.Response:
                return cast(
                    httpx.Response,
                    cl_b.post(  # pyright: ignore[reportUnknownMemberType]
                        "/api/turn",
                        json={
                            "session_id": sid_b,
                            "language": "en",
                            "text": "Did you hear the recording?",
                        },
                    ),
                )

            with ThreadPoolExecutor(1) as pool:
                fut_b = pool.submit(_post_b)
                assert acc_ev.wait(5.0)
                time.sleep(max(0.0, acc_at[0] + 0.32 - time.monotonic()))
                store_b.add_turn_once(
                    sid_b, "user", "voice", "en", "I named him Thor.",
                    client_turn_id="v-bnd", voice_intake_claim=claim_token_b,
                )
                time.sleep(0.18)
                store_b.commit_voice_reply(
                    sid_b, ["v-bnd"], {"v-bnd": claim_token_b},
                    "text", "en", "You named him Thor.",
                )
                resp_b = fut_b.result(timeout=5.0)
        assert resp_b.status_code == 200
        assert any(m.get("content") == "I named him Thor." for m in hist_b)
        assert not any(
            m.get("content") == text_turn._HTTP_VOICE_STILL_TRANSCRIBING_NOTE  # pyright: ignore[reportPrivateUsage]
            for m in hist_b
        )

    # 4. R9 P2 #6 mutation checks (all 4):
    #    (a) HTTP optional reads (turn_presentation_seq & has_earlier_pending_voice_intakes) finish
    #        POST 200 & durable assistant row WHILE the blocked worker is STILL held.
    for field_name in ("turn_presentation_seq", "has_earlier_pending_voice_intakes"):
        d_inf = data_dir / f"r9-inflight-{field_name}"
        d_inf.mkdir()
        with monkeypatch.context() as mp:
            mp.setenv("THERAPY_DATA_DIR", str(d_inf))
            mp.setenv("THERAPY_TEST_MODE", "1")
            mp.setattr(text_turn, "_HTTP_VOICE_HOLD_DEADLINE_S", 0.3)
            _reset_app_singletons()
            st_i = MemoryStore(d_inf)
            sid_i = st_i.create_session()
            if field_name == "has_earlier_pending_voice_intakes":
                st_i.accept_voice_intake(sid_i, "rec-inf", b"\x01\x02" * 1600, 16000)
            orig_fn = getattr(MemoryStore, field_name)
            st_ev, rel_ev = threading.Event(), threading.Event()

            def _stall_http(
                self: MemoryStore,
                *args: object,
                _orig: object = orig_fn,
                _st: threading.Event = st_ev,
                _rl: threading.Event = rel_ev,
            ) -> object:
                _st.set()
                _rl.wait(8.0)
                assert callable(_orig)
                return _orig(self, *args)

            mp.setattr(MemoryStore, field_name, _stall_http)
            with TestClient(server_app.app) as cl_i:
                def _post_i(
                    _cl: TestClient = cl_i, _sid: str = sid_i
                ) -> httpx.Response:
                    return cast(
                        httpx.Response,
                        _cl.post(  # pyright: ignore[reportUnknownMemberType]
                            "/api/turn",
                            json={"session_id": _sid, "language": "en", "text": "Hello"},
                        ),
                    )

                with ThreadPoolExecutor(1) as pool:
                    pfut = pool.submit(_post_i)
                    try:
                        assert st_ev.wait(5.0)
                        wait_until = time.monotonic() + 2.0
                        while not pfut.done() and time.monotonic() < wait_until:
                            time.sleep(0.02)
                        done_while_blocked = pfut.done()
                        roles_while_blocked = [r["role"] for r in st_i.session_turns(sid_i)]
                    finally:
                        rel_ev.set()
                    assert done_while_blocked
                    assert pfut.result(timeout=5.0).status_code == 200
                    assert roles_while_blocked == ["user", "assistant"]

    #    (b) Lone voice scan for later unanswered text (`unanswered_later_text_turns`) is bounded
    #        while worker remains blocked until AFTER voice completes and provider answers.
    d_scan = data_dir / "r9-absorb-scan"
    d_scan.mkdir()
    with monkeypatch.context() as mp:
        mp.setenv("THERAPY_DATA_DIR", str(d_scan))
        mp.setattr(p, "SmallWebRTCTransport", vp._RecordingTransport)  # pyright: ignore[reportPrivateUsage]
        mp.setenv("THERAPY_RECONNECT_GRACE_SECS", "0.05")
        st_s = MemoryStore(d_scan)
        sid_s = st_s.create_session()
        scan_entered, scan_rel = threading.Event(), threading.Event()
        orig_scan = MemoryStore.unanswered_later_text_turns

        def _stall_scan(
            self: MemoryStore, session_id: str, after_pseq: int
        ) -> list[RowDict]:
            if session_id == sid_s:
                scan_entered.set()
                scan_rel.wait(10.0)
            return orig_scan(self, session_id, after_pseq)

        mp.setattr(MemoryStore, "unanswered_later_text_turns", _stall_scan)
        vp._simulate_stt_on_release(mp, ["Lone voice recording."])  # pyright: ignore[reportPrivateUsage]
        calls_s = vp._answers_by_name(mp)  # pyright: ignore[reportPrivateUsage]

        async def _deliver_scan(
            handler: vp._AppMessageHandler, tr: object  # pyright: ignore[reportPrivateUsage]
        ) -> None:
            await vp._deliver_audio_turn(handler, tr, "scan-v1")  # pyright: ignore[reportPrivateUsage]
            try:
                assert await asyncio.to_thread(scan_entered.wait, 5.0)
                await vp._until(  # pyright: ignore[reportPrivateUsage]
                    lambda: (i := st_s.voice_intake("scan-v1")) is not None
                    and i.state == "completed",
                    "lone voice answered while unanswered_later_text_turns still blocked",
                    8.0,
                )
                assert calls_s
                assert calls_s[0].said("user") == ["Lone voice recording."]
            finally:
                scan_rel.set()

        with finalizing_runner(15.0) as runner_s:
            vp._run_bot_with_delivery(  # pyright: ignore[reportPrivateUsage]
                mp, _deliver_scan, new_session=False, resume_session_id=sid_s, runner=runner_s
            )

    #    (c) Live typed hold path bounds in-flight worker stalls on BOTH turn_presentation_seq
    #        and has_earlier_pending_voice_intakes while workers remain blocked.
    def _run_typed_worker_case(typed_field: str) -> None:
        d_tp = data_dir / f"r9-typed-{typed_field}"
        d_tp.mkdir()
        with monkeypatch.context() as mp:
            mp.setenv("THERAPY_DATA_DIR", str(d_tp))
            mp.setattr(p, "SmallWebRTCTransport", vp._RecordingTransport)  # pyright: ignore[reportPrivateUsage]
            mp.setattr(p, "_TYPED_VOICE_HOLD_DEADLINE_S", 0.35)
            mp.setenv("THERAPY_RECONNECT_GRACE_SECS", "0.05")
            st_t = MemoryStore(d_tp)
            sid_t = st_t.create_session()
            tp_ent, tp_rel = threading.Event(), threading.Event()
            orig_tf = getattr(MemoryStore, typed_field)

            def _stall_typed(self: MemoryStore, *args: object) -> object:
                if args and args[0] == sid_t and not tp_ent.is_set():
                    tp_ent.set()
                    tp_rel.wait(16.0)
                assert callable(orig_tf)
                return orig_tf(self, *args)

            mp.setattr(MemoryStore, typed_field, _stall_typed)
            stt_t = asyncio.Event()
            vp._simulate_stt_on_release(mp, ["Background voice."], blocked_until=stt_t)  # pyright: ignore[reportPrivateUsage]
            calls_t = vp._answers_by_name(mp)  # pyright: ignore[reportPrivateUsage]

            async def _deliver_tp(
                handler: vp._AppMessageHandler,  # pyright: ignore[reportPrivateUsage]
                tr: object,
            ) -> None:
                await vp._deliver_audio_turn(handler, tr, "tp-v1")  # pyright: ignore[reportPrivateUsage]
                await vp._until(lambda: st_t.voice_intake("tp-v1") is not None, "tp-v1", 4.0)  # pyright: ignore[reportPrivateUsage]
                # Start user_text concurrently so the assertion proves the answer
                # arrives BEFORE the blocked worker is released (kills typed-read mutants).
                send_task = asyncio.create_task(
                    handler(tr, {"type": "user_text", "text": "Typed question"}, "client")
                )
                try:
                    assert await asyncio.to_thread(tp_ent.wait, 5.0)
                    await vp._until(  # pyright: ignore[reportPrivateUsage]
                        lambda: any(
                            r["role"] == "assistant" for r in st_t.session_turns(sid_t)
                        ),
                        "typed question answered while worker still blocked",
                        5.0,
                    )
                    assert calls_t
                    assert calls_t[0].said("user") == ["Typed question"]
                finally:
                    tp_rel.set()
                    stt_t.set()
                    await send_task

            with finalizing_runner(15.0) as runner_t:
                vp._run_bot_with_delivery(  # pyright: ignore[reportPrivateUsage]
                    mp, _deliver_tp, new_session=False, resume_session_id=sid_t, runner=runner_t
                )

    for typed_field_name in ("turn_presentation_seq", "has_earlier_pending_voice_intakes"):
        _run_typed_worker_case(typed_field_name)


def test_r10_cancellation_retry_observation_snapshot_and_absorb_contracts(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    """Permanent regressions for Wave 0 R10 Findings #1, #2, #3, #7, and #10."""
    import asyncio
    import inspect
    import sqlite3
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    from fastapi.testclient import TestClient

    from tests.conftest import (
        _reset_app_singletons,  # pyright: ignore[reportPrivateUsage]
    )
    from tests.suites.integration import test_voice_turn_pipeline as vp
    from tests.utils.type_contracts import HttpTestClient
    from tests.utils.voice_pipeline_scenario import finalizing_runner
    from therapy.dialogue import responder, text_turn
    from therapy.integrations.pipecat import pipeline as p
    from therapy.memory.store import MemoryStore
    from therapy.server import app as server_app

    # 1. R10/R11 P1 #1/#2 & P2 #6 & P3 #7:
    #    (a) Cancelling after durable HTTP acceptance with a failed first observation
    #        write repairs the observation on retry (fails if retry repair is disabled);
    #    (b) A single POST whose observation hits transient SQLite contention still
    #        persists the observation via background retry;
    #    (c) Retrying a pre-upgrade submission that already stored a null-client_turn_id
    #        observation adopts the existing row without duplicating it.
    d_obs = data_dir / "r10-obs-cancel"
    d_obs.mkdir()
    with monkeypatch.context() as mp:
        mp.setenv("THERAPY_DATA_DIR", str(d_obs))
        mp.setenv("THERAPY_TEST_MODE", "1")
        _reset_app_singletons()
        svc_obs = server_app._text_turn_service()  # pyright: ignore[reportPrivateUsage]
        st_obs = svc_obs.store
        sid_obs = st_obs.create_session()
        words = "My dog is named Lyra."
        obs_ent, obs_rel = threading.Event(), threading.Event()
        orig_seq = st_obs.turn_presentation_seq
        orig_add_obs = svc_obs.model.add_observation
        obs_attempt = 0

        def _hold_seq(session_id: str, turn_id: int) -> int | None:
            obs_ent.set()
            obs_rel.wait(5.0)
            return orig_seq(session_id, turn_id)

        def _fail_first_obs(*args: object, **kwargs: object) -> int | None:
            nonlocal obs_attempt
            obs_attempt += 1
            if obs_attempt == 1:
                raise sqlite3.OperationalError("database is locked")
            return orig_add_obs(*args, **kwargs)  # type: ignore[arg-type]

        mp.setattr(st_obs, "turn_presentation_seq", _hold_seq)
        mp.setattr(svc_obs.model, "add_observation", _fail_first_obs)

        async def _exercise_obs() -> None:
            # First request cancelled with its observation task failing; verify
            # both background retry and same-ID retry leave exactly one row.
            first = asyncio.create_task(
                svc_obs.turn(words, "en", session_id=sid_obs, submission_id="same-obs")
            )
            try:
                assert await asyncio.to_thread(obs_ent.wait, 4.0)
                first.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await first
            finally:
                obs_rel.set()
            reply = await svc_obs.turn(
                words, "en", session_id=sid_obs, submission_id="same-obs"
            )
            assert reply.answer_id > 0
            for _ in range(50):
                if svc_obs.model.pending_observations(sid_obs, include_processed=True):
                    break
                await asyncio.sleep(0.02)
            obs = svc_obs.model.pending_observations(sid_obs, include_processed=True)
            rows = st_obs.session_turns(sid_obs)
            assert [r["role"] for r in rows] == ["user", "assistant"]
            assert [r["text"] for r in obs] == [words]
            assert obs_attempt >= 2

        asyncio.run(_exercise_obs())

    # Sub-check 1b: Force the initial request's observation to fail silently
    # (simulating an abandoned pre-retry write) so ONLY the same-ID retry can
    # repair it, killing any mutation that disables retry-side observation enqueue.
    d_rep = data_dir / "r11-obs-repair"
    d_rep.mkdir()
    with monkeypatch.context() as mp:
        mp.setenv("THERAPY_DATA_DIR", str(d_rep))
        mp.setenv("THERAPY_TEST_MODE", "1")
        _reset_app_singletons()
        svc_rep = server_app._text_turn_service()  # pyright: ignore[reportPrivateUsage]
        sid_rep = svc_rep.store.create_session()
        orig_rep_obs = svc_rep.model.add_observation
        allow_write = False

        def _gated_obs(*args: object, **kwargs: object) -> int | None:
            if not allow_write:
                return None
            return orig_rep_obs(*args, **kwargs)  # type: ignore[arg-type]

        mp.setattr(svc_rep.model, "add_observation", _gated_obs)

        async def _exercise_repair() -> None:
            nonlocal allow_write
            r1 = await svc_rep.turn(
                "My cat is named Mochi.", "en", session_id=sid_rep, submission_id="rep-1"
            )
            assert r1.answer_id > 0
            assert svc_rep.model.pending_observations(sid_rep, include_processed=True) == []
            allow_write = True
            r2 = await svc_rep.turn(
                "My cat is named Mochi.", "en", session_id=sid_rep, submission_id="rep-1"
            )
            assert r2.answer_id == r1.answer_id
            for _ in range(50):
                if svc_rep.model.pending_observations(sid_rep, include_processed=True):
                    break
                await asyncio.sleep(0.02)
            assert [
                r["text"]
                for r in svc_rep.model.pending_observations(sid_rep, include_processed=True)
            ] == ["My cat is named Mochi."]

        asyncio.run(_exercise_repair())

    # Sub-check 1c: Pre-upgrade unkeyed observation row (client_turn_id IS NULL) is
    # adopted on retry rather than duplicated.
    d_upg = data_dir / "r11-obs-upgrade"
    d_upg.mkdir()
    with monkeypatch.context() as mp:
        mp.setenv("THERAPY_DATA_DIR", str(d_upg))
        mp.setenv("THERAPY_TEST_MODE", "1")
        _reset_app_singletons()
        svc_upg = server_app._text_turn_service()  # pyright: ignore[reportPrivateUsage]
        sid_upg = svc_upg.store.create_session()
        gen_upg = svc_upg.store.transcript_generation()
        _, acc_upg, _, _ = svc_upg.store.accept_http_turn(
            sid_upg, "My dog is named Lyra.", "en", submission_id="upg-1", expected_generation=gen_upg
        )
        with svc_upg.store._connect() as conn_upg:  # pyright: ignore[reportPrivateUsage]
            with conn_upg:
                conn_upg.execute(
                    "UPDATE turns SET observation_state = NULL WHERE id = ?",
                    (acc_upg.turn_id,),
                )
        svc_upg.model.add_observation(
            "My dog is named Lyra.", session_id=sid_upg, language="en", client_turn_id=None
        )
        reply_upg = asyncio.run(
            svc_upg.turn("My dog is named Lyra.", "en", session_id=sid_upg, submission_id="upg-1")
        )
        assert reply_upg.answer_id > 0
        obs_upg = svc_upg.model.pending_observations(sid_upg, include_processed=True)
        assert [r["text"] for r in obs_upg] == ["My dog is named Lyra."]

    # 2. R10 P2 #7 & R11 P2 #5: Contended SQLite acceptance AND admission run off-loop
    #    so /health stays responsive during both transactions.
    d_acc = data_dir / "r11-accept-health"
    d_acc.mkdir()
    with monkeypatch.context() as mp:
        mp.setenv("THERAPY_DATA_DIR", str(d_acc))
        mp.setenv("THERAPY_TEST_MODE", "1")
        _reset_app_singletons()
        st_acc = MemoryStore(d_acc)
        sid_acc = st_acc.create_session()
        acc_ent, acc_go, acc_try = (
            threading.Event(),
            threading.Event(),
            threading.Event(),
        )
        orig_acc = MemoryStore.accept_http_turn

        def _obs_acc(self: MemoryStore, *args: object, **kwargs: object) -> object:
            if args and args[0] == sid_acc:
                acc_ent.set()
                assert acc_go.wait(4.0)
                acc_try.set()
            return orig_acc(self, *args, **kwargs)  # type: ignore[arg-type]

        mp.setattr(MemoryStore, "accept_http_turn", _obs_acc)
        lock_acc = sqlite3.connect(st_acc._db_path)  # pyright: ignore[reportPrivateUsage]
        try:
            with TestClient(server_app.app) as raw_acc, ThreadPoolExecutor(2) as pool:
                client_acc = cast(HttpTestClient, raw_acc)
                assert client_acc.get("/health").status_code == 200
                post_acc = pool.submit(
                    client_acc.post,
                    "/api/turn",
                    json={"session_id": sid_acc, "text": "Is anyone there?", "language": "en"},
                )
                assert acc_ent.wait(5.0)
                lock_acc.execute("BEGIN IMMEDIATE")
                acc_go.set()
                assert acc_try.wait(3.0)
                t_acc = time.monotonic()
                health_acc = pool.submit(client_acc.get, "/health").result(timeout=0.8)
                assert health_acc.status_code == 200
                assert time.monotonic() - t_acc < 0.8
                lock_acc.rollback()
                assert post_acc.result(timeout=12.0).status_code == 200
        finally:
            acc_go.set()
            if lock_acc.in_transaction:
                lock_acc.rollback()
            lock_acc.close()

    d_adm = data_dir / "r10-admit-health"
    d_adm.mkdir()
    with monkeypatch.context() as mp:
        mp.setenv("THERAPY_DATA_DIR", str(d_adm))
        mp.setenv("THERAPY_TEST_MODE", "1")
        _reset_app_singletons()
        st_adm = MemoryStore(d_adm)
        sid_adm = st_adm.create_session()
        adm_ent, adm_go, adm_try = (
            threading.Event(),
            threading.Event(),
            threading.Event(),
        )
        orig_seq_adm = MemoryStore.turn_presentation_seq
        orig_admit_adm = MemoryStore.admit_reconnect_answer

        def _seq_adm(self: MemoryStore, s: str, tid: int) -> int | None:
            if s == sid_adm:
                adm_ent.set()
                assert adm_go.wait(4.0)
            return orig_seq_adm(self, s, tid)

        def _admit_adm(self: MemoryStore, *args: object, **kwargs: object) -> bool:
            if args and args[0] == sid_adm:
                adm_try.set()
            return orig_admit_adm(self, *args, **kwargs)  # type: ignore[arg-type]

        mp.setattr(MemoryStore, "turn_presentation_seq", _seq_adm)
        mp.setattr(MemoryStore, "admit_reconnect_answer", _admit_adm)
        lock_db = sqlite3.connect(st_adm._db_path)  # pyright: ignore[reportPrivateUsage]
        try:
            with TestClient(server_app.app) as raw_client_adm, ThreadPoolExecutor(2) as pool:
                client_adm = cast(HttpTestClient, raw_client_adm)
                post = pool.submit(
                    client_adm.post,
                    "/api/turn",
                    json={"session_id": sid_adm, "text": "A question", "language": "en"},
                )
                assert adm_ent.wait(5.0)
                lock_db.execute("BEGIN IMMEDIATE")
                adm_go.set()
                assert adm_try.wait(3.0)
                t0 = time.monotonic()
                health = pool.submit(client_adm.get, "/health")
                health_resp = health.result(timeout=0.8)
                assert health_resp.status_code == 200
                assert time.monotonic() - t0 < 0.8
                lock_db.rollback()
                post_resp = post.result(timeout=12.0)
                assert post_resp.status_code == 200
        finally:
            adm_go.set()
            if lock_db.in_transaction:
                lock_db.rollback()
            lock_db.close()

    # 3. R10 P1 #1: Cancellation during SQLite writer lock returns CancelledError
    #    promptly and retries background release past transient OperationalError.
    d_cln = data_dir / "r10-cleanup-retry"
    d_cln.mkdir()
    with monkeypatch.context() as mp:
        mp.setenv("THERAPY_DATA_DIR", str(d_cln))
        mp.setenv("THERAPY_TEST_MODE", "1")
        mp.setattr(text_turn, "_HTTP_VOICE_HOLD_DEADLINE_S", 0.2)
        _reset_app_singletons()
        svc_cln = server_app._text_turn_service()  # pyright: ignore[reportPrivateUsage]
        st_cln = svc_cln.store
        sid_cln = st_cln.create_session()
        st_cln.accept_voice_intake(sid_cln, "v-cln", b"\x01\x02" * 1600, 16000)
        cln_ent, cln_rel, cln_done = (
            threading.Event(),
            threading.Event(),
            threading.Event(),
        )
        rel_attempts = 0
        orig_rel_cln = st_cln.release_reconnect_answer

        def _block_adv(_s: str, _p: int) -> bool:
            cln_ent.set()
            cln_rel.wait(5.0)
            return True

        def _flaky_rel(*args: object, **kwargs: object) -> tuple[int, str] | None:
            nonlocal rel_attempts
            rel_attempts += 1
            if rel_attempts == 1:
                raise sqlite3.OperationalError("database is locked")
            try:
                return orig_rel_cln(*args, **kwargs)  # type: ignore[arg-type]
            finally:
                cln_done.set()

        mp.setattr(st_cln, "has_earlier_pending_voice_intakes", _block_adv)
        mp.setattr(st_cln, "release_reconnect_answer", _flaky_rel)

        async def _exercise_cleanup() -> None:
            t_task = asyncio.create_task(
                svc_cln.turn(
                    "Could we talk?", "en", session_id=sid_cln, submission_id="same-cln"
                )
            )
            try:
                assert await asyncio.to_thread(cln_ent.wait, 5.0)
                row_id = cast(int, st_cln.session_turns(sid_cln)[0]["id"])
                assert st_cln.reconnect_lease_expiry(sid_cln, row_id) is not None
                t_cancel = time.monotonic()
                t_task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await t_task
                assert time.monotonic() - t_cancel < 0.8
            finally:
                cln_rel.set()
            assert await asyncio.to_thread(cln_done.wait, 5.0)
            await asyncio.sleep(0.05)
            assert rel_attempts >= 2
            assert st_cln.reconnect_lease_expiry(sid_cln, row_id) is None
            retry_reply = await svc_cln.turn(
                "Could we talk?", "en", session_id=sid_cln, submission_id="same-cln"
            )
            assert retry_reply.answer_id > 0

        asyncio.run(_exercise_cleanup())

    # 4. R10 P1 #3: A failed voice intake retried between the advisory check and
    #    the canonical history snapshot still supplies the pending-recording note.
    d_ret = data_dir / "r10-retry-note"
    d_ret.mkdir()
    with monkeypatch.context() as mp:
        mp.setenv("THERAPY_DATA_DIR", str(d_ret))
        mp.setenv("THERAPY_TEST_MODE", "1")
        mp.setattr(text_turn, "_HTTP_VOICE_HOLD_DEADLINE_S", 0.25)
        _reset_app_singletons()
        st_ret = MemoryStore(d_ret)
        sid_ret = st_ret.create_session()
        st_ret.accept_voice_intake(sid_ret, "earlier", b"\x01\x02" * 1600, 16000)
        claim = st_ret.claim_voice_intake("earlier", claimant="init", lease_seconds=30.0)
        assert claim is not None
        assert claim.claim_token is not None
        assert st_ret.finish_voice_intake("earlier", "failed", claim_token=claim.claim_token)
        intake_row = st_ret.voice_intake("earlier")
        assert intake_row is not None
        revision = intake_row.revision
        adv_ev, allow_snap = threading.Event(), threading.Event()
        prompts: dict[str, list[dict[str, object]]] = {}
        orig_pend_ret = MemoryStore.has_earlier_pending_voice_intakes
        orig_resp_ret = responder._DeterministicResponder.respond  # pyright: ignore[reportPrivateUsage]

        def _pend_ret(self: MemoryStore, s: str, pseq: int) -> bool:
            val = orig_pend_ret(self, s, pseq)
            if s == sid_ret:
                adv_ev.set()
                assert allow_snap.wait(5.0)
            return val

        async def _rec_resp(
            self: responder._DeterministicResponder,  # pyright: ignore[reportPrivateUsage]
            words_arg: str,
            ctx: object,
            **kw: object,
        ) -> str:
            hist = kw.get("history")
            if isinstance(hist, list):
                prompts[words_arg] = list(hist)  # type: ignore[arg-type]
            return await orig_resp_ret(self, words_arg, ctx, **kw)  # type: ignore[arg-type]

        mp.setattr(MemoryStore, "has_earlier_pending_voice_intakes", _pend_ret)
        mp.setattr(
            responder._DeterministicResponder,  # pyright: ignore[reportPrivateUsage]
            "respond",
            _rec_resp,
        )
        post_cap_ev = threading.Event()
        orig_admit_ret = MemoryStore.admit_reconnect_answer

        def _track_cap_admit(self: MemoryStore, *args: object, **kwargs: object) -> bool:
            ok = orig_admit_ret(self, *args, **kwargs)  # type: ignore[arg-type]
            if args and args[0] == sid_ret and kwargs.get("allow_earlier_pending_voice"):
                post_cap_ev.set()
            return ok

        mp.setattr(MemoryStore, "admit_reconnect_answer", _track_cap_admit)
        with TestClient(server_app.app) as raw_client_ret, ThreadPoolExecutor(1) as pool:
            client_ret = cast(HttpTestClient, raw_client_ret)
            st_ret.accept_voice_intake(sid_ret, "short", b"\x01\x02" * 1600, 16000)
            c2 = st_ret.claim_voice_intake("short", claimant="c2", lease_seconds=30.0)
            assert c2 is not None
            assert c2.claim_token is not None
            post_ret = pool.submit(
                client_ret.post,
                "/api/turn",
                json={"session_id": sid_ret, "text": "Did you hear it?", "language": "en"},
            )
            # Synchronize on actual post-cap admission rather than a wall-clock sleep.
            assert post_cap_ev.wait(5.0)
            assert st_ret.finish_voice_intake("short", "failed", claim_token=c2.claim_token)
            assert adv_ev.wait(5.0)
            assert st_ret.retry_failed_voice_intake(sid_ret, "earlier", revision=revision) == "queued"
            allow_snap.set()
            resp_ret = post_ret.result(timeout=10.0)
            assert resp_ret.status_code == 200
        assert any(
            m.get("content") == text_turn._HTTP_VOICE_STILL_TRANSCRIBING_NOTE  # pyright: ignore[reportPrivateUsage]
            for m in prompts["Did you hear it?"]
        )

    # 4b. R11 P2 #4: Requeueing a failed recording AFTER early admission (before the
    #     8s cap) and BEFORE the provider-history snapshot still supplies the note.
    d_early = data_dir / "r11-early-requeue"
    d_early.mkdir()
    with monkeypatch.context() as mp:
        mp.setenv("THERAPY_DATA_DIR", str(d_early))
        mp.setenv("THERAPY_TEST_MODE", "1")
        _reset_app_singletons()
        st_e = MemoryStore(d_early)
        sid_e = st_e.create_session()
        st_e.accept_voice_intake(sid_e, "old-rec", b"\x01\x02" * 1600, 16000)
        cl_e = st_e.claim_voice_intake("old-rec", claimant="c1", lease_seconds=30.0)
        assert cl_e is not None
        assert cl_e.claim_token is not None
        assert st_e.finish_voice_intake("old-rec", "failed", claim_token=cl_e.claim_token)
        rec_e = st_e.voice_intake("old-rec")
        assert rec_e is not None
        rev_e = rec_e.revision
        arr_e, go_e = threading.Event(), threading.Event()
        notes_e: list[bool] = []
        orig_snap_e = MemoryStore.resolved_http_history_with_pending_voice
        orig_resp_e = responder._DeterministicResponder.respond  # pyright: ignore[reportPrivateUsage]

        def _hold_snap_e(
            self: MemoryStore, *args: object, **kwargs: object
        ) -> tuple[list[dict[str, object]], bool]:
            if args and args[0] == sid_e:
                arr_e.set()
                assert go_e.wait(5.0)
            return orig_snap_e(self, *args, **kwargs)  # type: ignore[arg-type,return-value]

        async def _rec_resp_e(
            self: responder._DeterministicResponder,  # pyright: ignore[reportPrivateUsage]
            words_arg: str,
            ctx: object,
            **kw: object,
        ) -> str:
            hist = kw.get("history")
            if isinstance(hist, list):
                entries = cast(list[dict[str, object]], hist)
                notes_e.append(
                    any(
                        m.get("content")
                        == text_turn._HTTP_VOICE_STILL_TRANSCRIBING_NOTE  # pyright: ignore[reportPrivateUsage]
                        for m in entries
                    )
                )
            return await orig_resp_e(self, words_arg, ctx, **kw)  # type: ignore[arg-type]

        mp.setattr(MemoryStore, "resolved_http_history_with_pending_voice", _hold_snap_e)
        mp.setattr(responder._DeterministicResponder, "respond", _rec_resp_e)  # pyright: ignore[reportPrivateUsage]
        with TestClient(server_app.app) as raw_e, ThreadPoolExecutor(1) as pool:
            client_e = cast(HttpTestClient, raw_e)
            fut_e = pool.submit(
                client_e.post,
                "/api/turn",
                json={"session_id": sid_e, "text": "Did you hear my recording?", "language": "en"},
            )
            try:
                assert arr_e.wait(5.0)
                assert st_e.retry_failed_voice_intake(sid_e, "old-rec", revision=rev_e) == "queued"
            finally:
                go_e.set()
            assert fut_e.result(timeout=10.0).status_code == 200
        assert notes_e == [True]

    # 5. R10 P2 #10: Held typed question + blocked absorb_pending_check still lets
    #    the voice turn reach the provider BEFORE the blocked absorb worker releases.
    d_abs = data_dir / "r10-absorb-held"
    d_abs.mkdir()
    with monkeypatch.context() as mp:
        mp.setenv("THERAPY_DATA_DIR", str(d_abs))
        mp.setattr(p, "SmallWebRTCTransport", vp._RecordingTransport)  # pyright: ignore[reportPrivateUsage]
        mp.setenv("THERAPY_RECONNECT_GRACE_SECS", "0.05")
        st_a = MemoryStore(d_abs)
        sid_a = st_a.create_session()
        gate_a = asyncio.Event()
        abs_ent, abs_rel = threading.Event(), threading.Event()
        voice_words = "I named the dog Thor."
        vp._simulate_stt_on_release(mp, [voice_words], blocked_until=gate_a)  # pyright: ignore[reportPrivateUsage]
        calls_a = vp._answers_by_name(mp)  # pyright: ignore[reportPrivateUsage]
        orig_rit = p.run_in_thread

        async def _stall_absorb(
            kind: object, fn: object, *args: object, **kwargs: object
        ) -> object:
            frame = inspect.currentframe()
            caller = frame.f_back if frame is not None else None
            if (
                caller is not None
                and caller.f_locals.get("operation") == "absorb_pending_check"
            ):
                def _held() -> object:
                    abs_ent.set()
                    abs_rel.wait(16.0)
                    return fn(*args, **kwargs)  # type: ignore[operator]

                return await orig_rit(kind, _held)  # type: ignore[arg-type]
            return await orig_rit(kind, fn, *args, **kwargs)  # type: ignore[arg-type]

        mp.setattr(p, "run_in_thread", _stall_absorb)

        async def _deliver_held(
            handler: vp._AppMessageHandler,  # pyright: ignore[reportPrivateUsage]
            tr: object,
        ) -> None:
            await vp._deliver_audio_turn(handler, tr, "abs-v1")  # pyright: ignore[reportPrivateUsage]
            await vp._until(lambda: st_a.voice_intake("abs-v1") is not None, "abs-v1", 4.0)  # pyright: ignore[reportPrivateUsage]
            await handler(tr, {"type": "user_text", "text": "Did you catch his name?"}, "client")
            gate_a.set()
            try:
                assert await asyncio.to_thread(abs_ent.wait, 5.0)
                await vp._until(  # pyright: ignore[reportPrivateUsage]
                    lambda: any(voice_words in req.said("user") for req in calls_a),
                    "voice reaches provider while absorb worker is still blocked",
                    6.0,
                )
            finally:
                abs_rel.set()

        with finalizing_runner(20.0) as runner_a:
            vp._run_bot_with_delivery(  # pyright: ignore[reportPrivateUsage]
                mp, _deliver_held, new_session=False, resume_session_id=sid_a, runner=runner_a
            )


def test_r12_durable_observation_recovery_single_post_retry_and_distinct_upgrade(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    """Permanent regressions for Wave 0 R12 P1 #1, P2 #3, and P3 #5."""
    import asyncio
    import sqlite3
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from fastapi.testclient import TestClient

    from tests.conftest import (
        _reset_app_singletons,  # pyright: ignore[reportPrivateUsage]
    )
    from tests.utils.type_contracts import HttpTestClient
    from therapy.data import DataSovereignty
    from therapy.server import app as server_app

    # 1. R12 P3 #5: Single POST whose first add_observation fails with OperationalError
    #    still persists the observation via automatic background retry (no second POST;
    #    kills r12-no-background-retry mutation).
    d_one = data_dir / "r12-single-post-retry"
    d_one.mkdir()
    with monkeypatch.context() as mp:
        mp.setenv("THERAPY_DATA_DIR", str(d_one))
        mp.setenv("THERAPY_TEST_MODE", "1")
        _reset_app_singletons()
        svc_one = server_app._text_turn_service()  # pyright: ignore[reportPrivateUsage]
        sid_one = svc_one.store.create_session()
        orig_one = svc_one.model.add_observation
        calls_one = 0

        def _flaky_single(*args: object, **kwargs: object) -> int | None:
            nonlocal calls_one
            calls_one += 1
            if calls_one == 1:
                raise sqlite3.OperationalError("database is locked")
            return orig_one(*args, **kwargs)  # type: ignore[arg-type]

        mp.setattr(svc_one.model, "add_observation", _flaky_single)

        async def _run_single() -> None:
            res = await svc_one.turn(
                "My guitar is named Sol.",
                "en",
                session_id=sid_one,
                submission_id="single-post-1",
            )
            assert res.answer_id > 0
            for _ in range(80):
                if svc_one.model.pending_observations(sid_one, include_processed=True):
                    break
                await asyncio.sleep(0.025)
            obs = svc_one.model.pending_observations(sid_one, include_processed=True)
            assert [r["text"] for r in obs] == ["My guitar is named Sol."]
            assert calls_one >= 2

        asyncio.run(_run_single())

    # 2. R12 P1 #1: Durable pending observation obligation survives process restart
    #    or retry exhaustion without the client resending the original turn.
    d_rec = data_dir / "r12-durable-obligation"
    d_rec.mkdir()
    with monkeypatch.context() as mp:
        mp.setenv("THERAPY_DATA_DIR", str(d_rec))
        mp.setenv("THERAPY_TEST_MODE", "1")
        _reset_app_singletons()
        svc_rec = server_app._text_turn_service()  # pyright: ignore[reportPrivateUsage]
        sid_rec = svc_rec.store.create_session()
        gen_rec = svc_rec.store.transcript_generation()
        # Accept turn atomically with observation_state='pending' without running in-memory worker.
        _, acc_rec, _, _ = svc_rec.store.accept_http_turn(
            sid_rec,
            "My violin is named Lyra.",
            "en",
            submission_id="crash-1",
            expected_generation=gen_rec,
        )
        assert acc_rec.inserted is True
        assert svc_rec.model.pending_observations(sid_rec, include_processed=True) == []
        # Fresh service after restart: next unrelated turn drains prior pending turn.
        _reset_app_singletons()
        with TestClient(server_app.app) as raw_rec:
            client_rec = cast(HttpTestClient, raw_rec)
            next_resp = client_rec.post(
                "/api/turn", json={"text": "Hello again.", "language": "en"}
            )
            assert next_resp.status_code == 200
            obs_rec = server_app._text_turn_service().model.pending_observations(  # pyright: ignore[reportPrivateUsage]
                sid_rec, include_processed=True
            )
            assert [r["text"] for r in obs_rec] == ["My violin is named Lyra."]
            snap = DataSovereignty(d_rec).export_snapshot()
            inbox_rows = cast(
                list[dict[str, object]],
                cast(dict[str, object], snap["tables"])["observation_inbox"],
            )
            assert any(
                r.get("session_id") == sid_rec
                and r.get("text") == "My violin is named Lyra."
                for r in inbox_rows
            )

    # 3. R12 P2 #3: Retrying a fresh turn with identical words never steals an
    #    unrelated pre-migration R10 unkeyed observation row.
    d_dist = data_dir / "r12-distinct-upgrade"
    d_dist.mkdir()
    with monkeypatch.context() as mp:
        mp.setenv("THERAPY_DATA_DIR", str(d_dist))
        mp.setenv("THERAPY_TEST_MODE", "1")
        _reset_app_singletons()
        with TestClient(server_app.app) as raw_dist:
            client_dist = cast(HttpTestClient, raw_dist)
            svc_dist = server_app._text_turn_service()  # pyright: ignore[reportPrivateUsage]
            sid_dist = svc_dist.store.create_session()
            # Seed a legacy pre-R13 answered turn (observation_state IS NULL) + unkeyed observation.
            legacy_tid = svc_dist.store.add_turn(
                sid_dist, "user", "text", "en", "Rio.", client_turn_id="old-submit"
            )
            svc_dist.store.commit_answer(sid_dist, legacy_tid, "text", "en", "OK.")
            with svc_dist.store._connect() as conn:  # pyright: ignore[reportPrivateUsage]
                with conn:
                    conn.execute(
                        "UPDATE turns SET observation_state = NULL WHERE id = ?",
                        (legacy_tid,),
                    )
            svc_dist.model.add_observation(
                "Rio.", session_id=sid_dist, language="en", client_turn_id=None
            )
            first_ev, rel_ev, done_ev = (
                threading.Event(),
                threading.Event(),
                threading.Event(),
            )
            orig_dist_obs = svc_dist.model.add_observation

            def _delayed_obs(*args: object, **kwargs: object) -> int | None:
                if not first_ev.is_set():
                    first_ev.set()
                    assert rel_ev.wait(8.0)
                    try:
                        return orig_dist_obs(*args, **kwargs)  # type: ignore[arg-type]
                    finally:
                        done_ev.set()
                return orig_dist_obs(*args, **kwargs)  # type: ignore[arg-type]

            mp.setattr(svc_dist.model, "add_observation", _delayed_obs)
            body_pt = {
                "session_id": sid_dist,
                "text": "Rio.",
                "language": "pt",
                "client_turn_id": "new-submit",
            }
            with ThreadPoolExecutor(2) as pool:
                post_fut = pool.submit(client_dist.post, "/api/turn", json=body_pt)
                try:
                    assert first_ev.wait(5.0)
                    r_orig = post_fut.result(timeout=6.0)
                    r_retry = client_dist.post("/api/turn", json=body_pt)
                    assert r_orig.status_code == 200
                    assert r_retry.status_code == 200
                    assert r_orig.json()["answer_id"] == r_retry.json()["answer_id"]
                finally:
                    rel_ev.set()
            assert done_ev.wait(5.0)
            all_obs = svc_dist.model.pending_observations(sid_dist, include_processed=True)
            assert [(r["text"], r["language"]) for r in all_obs] == [
                ("Rio.", "en"),
                ("Rio.", "pt"),
            ]


def test_r13_export_restore_generation_replay_suppression_legacy_pair_and_wire_key(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    """Permanent regressions for Wave 0 R13 P1 #1/#2, P2 #4/#5, and P3 #6."""
    import json
    import sqlite3
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from fastapi.testclient import TestClient

    from tests.conftest import (
        _reset_app_singletons,  # pyright: ignore[reportPrivateUsage]
    )
    from tests.suites.integration import test_voice_turn_pipeline as vp
    from tests.utils.type_contracts import HttpTestClient
    from tests.utils.voice_pipeline_scenario import finalizing_runner
    from therapy.integrations.pipecat import pipeline as pipe_mod
    from therapy.knowledge.user_model import UserModel
    from therapy.memory.store import MemoryStore
    from therapy.server import app as server_app

    def _restore_json(client: HttpTestClient, archive: dict[str, object]) -> None:
        resp = client.post(
            "/api/data/restore",
            files={
                "file": (
                    "archive.json",
                    json.dumps(archive).encode("utf-8"),
                    "application/json",
                )
            },
        )
        assert resp.status_code == 200, resp.text

    def _post_pending(
        client: HttpTestClient, sid: str, mp: pytest.MonkeyPatch, text: str
    ) -> None:
        orig_add = UserModel.add_observation

        def _fail_request_write(
            self: UserModel, *args: object, **kwargs: object
        ) -> int | None:
            if (
                args
                and args[0] == text
                and kwargs.get("expected_generation") is not None
                and not kwargs.get("require_pending_source_turn")
            ):
                raise sqlite3.OperationalError("writer held")
            return orig_add(self, *args, **kwargs)  # type: ignore[arg-type]

        mp.setattr(UserModel, "add_observation", _fail_request_write)
        r = client.post(
            "/api/turn",
            json={
                "text": text,
                "session_id": sid,
                "client_turn_id": f"pending-{sid[:6]}",
                "language": "en",
            },
        )
        assert r.status_code == 200, r.text
        assert not server_app._text_turn_service().model.pending_observations(sid)  # pyright: ignore[reportPrivateUsage]

    # 1. R13 P1 #1: An in-flight export paused between drain's read and its inbox write
    #    must never write discarded pre-restore data back into a restored session with the same ID.
    d1 = data_dir / "r13-export-vs-restore"
    d1.mkdir()
    with monkeypatch.context() as mp:
        mp.setenv("THERAPY_DATA_DIR", str(d1))
        mp.setenv("THERAPY_TEST_MODE", "1")
        _reset_app_singletons()
        with TestClient(server_app.app) as raw_c1:
            c1 = cast(HttpTestClient, raw_c1)
            sid1 = server_app._text_turn_service().store.create_session()  # pyright: ignore[reportPrivateUsage]
            baseline1 = cast(dict[str, object], c1.get("/api/data/export").json())
            fact1 = "My violin is named Lyra."
            _post_pending(c1, sid1, mp, fact1)
            read_ev, resume_ev = threading.Event(), threading.Event()
            orig_add1 = UserModel.add_observation

            def _pause_drain_write(
                self: UserModel, *args: object, **kwargs: object
            ) -> int | None:
                if kwargs.get("source_turn_id") and kwargs.get(
                    "require_pending_source_turn"
                ):
                    read_ev.set()
                    assert resume_ev.wait(30.0)
                return orig_add1(self, *args, **kwargs)  # type: ignore[arg-type]

            mp.setattr(UserModel, "add_observation", _pause_drain_write)
            with ThreadPoolExecutor(1) as ex:
                exp_fut = ex.submit(c1.get, "/api/data/export")
                try:
                    assert read_ev.wait(8.0)
                    _restore_json(c1, baseline1)
                finally:
                    resume_ev.set()
                assert exp_fut.result(timeout=15.0).status_code == 200
            after1 = cast(
                dict[str, list[dict[str, object]]],
                c1.get("/api/data/export").json()["tables"],
            )
            assert [r["text"] for r in after1["turns"] if r["session_id"] == sid1] == []
            assert [
                r["text"]
                for r in after1["observation_inbox"]
                if r["session_id"] == sid1
            ] == []

    # 2a. R13 P1 #2 (locked export): exporting while a SQLite writer holds BEGIN IMMEDIATE
    #     preserves the accepted turn's observation across restore + subsequent turn.
    d2a = data_dir / "r13-locked-export"
    d2a.mkdir()
    with monkeypatch.context() as mp:
        mp.setenv("THERAPY_DATA_DIR", str(d2a))
        mp.setenv("THERAPY_TEST_MODE", "1")
        _reset_app_singletons()
        with TestClient(server_app.app) as raw_c2a:
            c2a = cast(HttpTestClient, raw_c2a)
            svc2a = server_app._text_turn_service()  # pyright: ignore[reportPrivateUsage]
            sid2a = svc2a.store.create_session()
            assert c2a.get("/api/data/export").status_code == 200
            fact2a = "My violin is named Lyra."
            _post_pending(c2a, sid2a, mp, fact2a)
            with sqlite3.connect(svc2a.store._db_path) as lock_db:  # pyright: ignore[reportPrivateUsage]
                lock_db.execute("BEGIN IMMEDIATE")
                exp2a = c2a.get("/api/data/export")
                lock_db.rollback()
            assert exp2a.status_code == 200, exp2a.text
            arch2a = cast(dict[str, object], exp2a.json())
            _restore_json(c2a, arch2a)
            assert (
                c2a.post("/api/turn", json={"text": "Hi.", "language": "en"}).status_code
                == 200
            )
            cur2a = cast(
                dict[str, list[dict[str, object]]],
                c2a.get("/api/data/export").json()["tables"],
            )
            assert [
                r["text"]
                for r in cur2a["turns"]
                if r["session_id"] == sid2a and r["role"] == "user"
            ] == [fact2a]
            assert [
                r["text"]
                for r in cur2a["observation_inbox"]
                if r["session_id"] == sid2a
            ] == [fact2a]

    # 2b. R13 P1 #2 (post-drain interleaving): a turn committing after export's drain
    #     and before export's BEGIN snapshot still round-trips its observation on restore.
    d2b = data_dir / "r13-post-drain-export"
    d2b.mkdir()
    with monkeypatch.context() as mp:
        mp.setenv("THERAPY_DATA_DIR", str(d2b))
        mp.setenv("THERAPY_TEST_MODE", "1")
        _reset_app_singletons()
        with TestClient(server_app.app) as raw_c2b:
            c2b = cast(HttpTestClient, raw_c2b)
            sid2b = server_app._text_turn_service().store.create_session()  # pyright: ignore[reportPrivateUsage]
            drained_ev, go_ev = threading.Event(), threading.Event()
            orig_drain = UserModel.drain_pending_turn_observations

            def _pause_after_drain(
                self: UserModel,
                *,
                before_turn_id: int | None = None,
                expected_generation: str | None = None,
                busy_timeout_ms: int | None = None,
            ) -> int:
                count = orig_drain(
                    self,
                    before_turn_id=before_turn_id,
                    expected_generation=expected_generation,
                    busy_timeout_ms=busy_timeout_ms,
                )
                if before_turn_id is None:
                    drained_ev.set()
                    assert go_ev.wait(30.0)
                return count

            mp.setattr(UserModel, "drain_pending_turn_observations", _pause_after_drain)
            fact2b = "My violin is named Lyra."
            with ThreadPoolExecutor(1) as ex:
                exp_fut2b = ex.submit(c2b.get, "/api/data/export")
                try:
                    assert drained_ev.wait(10.0)
                    _post_pending(c2b, sid2b, mp, fact2b)
                finally:
                    go_ev.set()
                resp2b = exp_fut2b.result(timeout=15.0)
                assert resp2b.status_code == 200
            snap2b = cast(dict[str, object], resp2b.json())
            _restore_json(c2b, snap2b)
            assert (
                c2b.post(
                    "/api/turn", json={"text": "Hello again.", "language": "en"}
                ).status_code
                == 200
            )
            cur2b = cast(
                dict[str, list[dict[str, object]]],
                c2b.get("/api/data/export").json()["tables"],
            )
            assert [
                r["text"]
                for r in cur2b["observation_inbox"]
                if r["session_id"] == sid2b
            ] == [fact2b]

    # 3. R13 P2 #4: Replaying a previously never_store-suppressed submission after removing
    #    the boundary (both directly and after export/restore) stays suppressed, while a fresh
    #    distinct submission after removal is recorded normally.
    d3 = data_dir / "r13-replay-suppressed"
    d3.mkdir()
    with monkeypatch.context() as mp:
        mp.setenv("THERAPY_DATA_DIR", str(d3))
        mp.setenv("THERAPY_TEST_MODE", "1")
        _reset_app_singletons()
        with TestClient(server_app.app) as raw_c3:
            c3 = cast(HttpTestClient, raw_c3)
            sid3 = server_app._text_turn_service().store.create_session()  # pyright: ignore[reportPrivateUsage]
            bnd = {"kind": "never_store", "value": "Lyra"}
            assert c3.post("/api/graph/boundaries", json=bnd).status_code == 200
            body3 = {
                "session_id": sid3,
                "language": "en",
                "text": "My violin is named Lyra.",
                "client_turn_id": "suppressed-1",
            }
            first3 = c3.post("/api/turn", json=body3)
            assert first3.status_code == 200
            snap3 = cast(dict[str, object], c3.get("/api/data/export").json())
            assert (
                c3.request("DELETE", "/api/graph/boundaries", json=bnd).status_code
                == 200
            )
            replay3 = c3.post("/api/turn", json=body3)
            assert replay3.status_code == 200
            assert replay3.json()["answer_id"] == first3.json()["answer_id"]
            notes3 = [
                r["text"]
                for r in cast(
                    list[dict[str, object]],
                    cast(dict[str, object], c3.get("/api/data/export").json()["tables"])[
                        "observation_inbox"
                    ],
                )
                if r["session_id"] == sid3
            ]
            assert notes3 == []
            # Restore suppressed backup, remove boundary again, replay same submission: still suppressed.
            _restore_json(c3, snap3)
            assert (
                c3.request("DELETE", "/api/graph/boundaries", json=bnd).status_code
                == 200
            )
            replay3_restored = c3.post("/api/turn", json=body3)
            assert replay3_restored.status_code == 200
            notes3_restored = [
                r["text"]
                for r in cast(
                    list[dict[str, object]],
                    cast(dict[str, object], c3.get("/api/data/export").json()["tables"])[
                        "observation_inbox"
                    ],
                )
                if r["session_id"] == sid3
            ]
            assert notes3_restored == []
            # A new distinct submission after boundary removal records normally.
            fresh3 = c3.post("/api/turn", json={**body3, "client_turn_id": "fresh-2"})
            assert fresh3.status_code == 200
            notes3_fresh = [
                r["text"]
                for r in cast(
                    list[dict[str, object]],
                    cast(dict[str, object], c3.get("/api/data/export").json()["tables"])[
                        "observation_inbox"
                    ],
                )
                if r["session_id"] == sid3
            ]
            assert notes3_fresh == ["My violin is named Lyra."]

    # 4. R13 P2 #5: Legacy migration adoption matches stored language AND accounts for
    #    earlier indistinguishable legacy turns before adopting an unkeyed inbox row.
    for second_lang in ("pt", "en"):
        d4 = data_dir / f"r13-legacy-{second_lang}"
        d4.mkdir()
        with monkeypatch.context() as mp:
            mp.setenv("THERAPY_DATA_DIR", str(d4))
            mp.setenv("THERAPY_TEST_MODE", "1")
            _reset_app_singletons()
            with TestClient(server_app.app) as raw_c4:
                c4 = cast(HttpTestClient, raw_c4)
                svc4 = server_app._text_turn_service()  # pyright: ignore[reportPrivateUsage]
                sid4 = svc4.store.create_session()
                # Create t1 first (keeping its real earlier unkeyed observation timestamp),
                # then create t2 with its observation missing so t1.ts <= obs1.created_at < t2.ts,
                # matching genuine R10 history before upgrade.
                seed1 = c4.post(
                    "/api/turn",
                    json={
                        "session_id": sid4,
                        "text": "Rio.",
                        "language": "en",
                        "client_turn_id": "legacy-one",
                    },
                )
                assert seed1.status_code == 200
                with svc4.store._connect() as conn4:  # pyright: ignore[reportPrivateUsage]
                    with conn4:
                        conn4.execute(
                            "UPDATE turns SET observation_state = NULL WHERE session_id = ?",
                            (sid4,),
                        )
                        conn4.execute(
                            "UPDATE observation_inbox SET client_turn_id = NULL WHERE session_id = ?",
                            (sid4,),
                        )
                seed2 = c4.post(
                    "/api/turn",
                    json={
                        "session_id": sid4,
                        "text": "Rio.",
                        "language": second_lang,
                        "client_turn_id": "legacy-two",
                    },
                )
                assert seed2.status_code == 200
                with svc4.store._connect() as conn4:  # pyright: ignore[reportPrivateUsage]
                    t_rows4 = conn4.execute(
                        "SELECT id FROM turns WHERE session_id = ? AND role = 'user' ORDER BY id ASC",
                        (sid4,),
                    ).fetchall()
                    t1_id, t2_id = int(t_rows4[0]["id"]), int(t_rows4[1]["id"])
                    with conn4:
                        conn4.execute(
                            "UPDATE turns SET observation_state = NULL WHERE id = ?",
                            (t2_id,),
                        )
                        conn4.execute(
                            "DELETE FROM observation_inbox WHERE client_turn_id = ?",
                            (f"http-turn:{sid4}:{t2_id}",),
                        )
                # Replay t2 first: must NOT steal t1's unkeyed row (verify IMMEDIATELY before t1 replay).
                r4_two = c4.post(
                    "/api/turn",
                    json={
                        "session_id": sid4,
                        "text": "Rio.",
                        "language": second_lang,
                        "client_turn_id": "legacy-two",
                    },
                )
                assert r4_two.status_code == 200
                assert r4_two.json()["answer_id"] == seed2.json()["answer_id"]
                with svc4.store._connect() as conn4:  # pyright: ignore[reportPrivateUsage]
                    mid_obs4 = [
                        (str(r["text"]), str(r["language"]), r["client_turn_id"])
                        for r in conn4.execute(
                            "SELECT text, language, client_turn_id FROM observation_inbox WHERE session_id = ? ORDER BY id ASC",
                            (sid4,),
                        ).fetchall()
                    ]
                assert mid_obs4 == [
                    ("Rio.", "en", None),
                    ("Rio.", second_lang, f"http-turn:{sid4}:{t2_id}"),
                ]
                # Replaying t1 afterward adopts t1's own unkeyed row without duplicating.
                r4_one = c4.post(
                    "/api/turn",
                    json={
                        "session_id": sid4,
                        "text": "Rio.",
                        "language": "en",
                        "client_turn_id": "legacy-one",
                    },
                )
                assert r4_one.status_code == 200
                assert r4_one.json()["answer_id"] == seed1.json()["answer_id"]
                with svc4.store._connect() as conn4:  # pyright: ignore[reportPrivateUsage]
                    end_obs4 = [
                        (str(r["text"]), str(r["language"]), r["client_turn_id"])
                        for r in conn4.execute(
                            "SELECT text, language, client_turn_id FROM observation_inbox WHERE session_id = ? ORDER BY id ASC",
                            (sid4,),
                        ).fetchall()
                    ]
                assert end_obs4 == [
                    ("Rio.", "en", f"http-turn:{sid4}:{t1_id}"),
                    ("Rio.", second_lang, f"http-turn:{sid4}:{t2_id}"),
                ]

    # 5. R13 P3 #6: Real Pipecat user_text handler preserves the client-supplied
    #    webrtc-text:* client_turn_id into BOTH SQLite turns and the emitted RTC echo
    #    (kills r13-ignore-wire-id mutation).
    d5 = data_dir / "r13-wire-key"
    d5.mkdir()
    with monkeypatch.context() as mp:
        mp.setenv("THERAPY_DATA_DIR", str(d5))
        mp.setenv("THERAPY_TEST_MODE", "1")
        mp.setenv("THERAPY_RECONNECT_GRACE_SECS", "0.05")
        _reset_app_singletons()
        st5 = MemoryStore(d5)
        sid5 = st5.create_session()
        client_key = "webrtc-text:aabbccddeeff00112233445566778899"
        mp.setattr(pipe_mod, "SmallWebRTCTransport", vp._RecordingTransport)  # pyright: ignore[reportPrivateUsage]
        vp._answers_by_name(mp)  # pyright: ignore[reportPrivateUsage]
        captured_echo: list[dict[str, object]] = []

        async def _deliver_wire(handler: vp._AppMessageHandler, tr: object) -> None:  # pyright: ignore[reportPrivateUsage]
            await handler(
                tr,
                {
                    "type": "user_text",
                    "text": "Keep this submission distinct.",
                    "client_turn_id": client_key,
                },
                "local-peer",
            )
            out_proc = cast(vp._RecordingTransport, tr).output_processor  # pyright: ignore[reportPrivateUsage]

            def _echoes() -> list[dict[str, object]]:
                found: list[dict[str, object]] = []
                for m in out_proc.messages:
                    if not isinstance(m, dict):
                        continue
                    msg = cast(dict[str, object], m)
                    if (
                        msg.get("type") == "transcript"
                        and msg.get("modality") == "text"
                        and msg.get("role") == "user"
                    ):
                        found.append(msg)
                return found

            await vp._until(lambda: bool(_echoes()), "production user_text echo", 10.0)  # pyright: ignore[reportPrivateUsage]
            captured_echo.append(_echoes()[0])

        with finalizing_runner(25.0) as runner5:
            vp._run_bot_with_delivery(  # pyright: ignore[reportPrivateUsage]
                mp,
                _deliver_wire,
                new_session=False,
                resume_session_id=sid5,
                runner=runner5,
            )
        assert captured_echo
        assert captured_echo[0].get("client_turn_id") == client_key
        stored5 = [
            r
            for r in st5.session_turns(sid5)
            if r["role"] == "user" and r["modality"] == "text"
        ]
        assert len(stored5) == 1
        assert stored5[0]["client_turn_id"] == client_key


def test_r14_purge_pending_legacy_restore_same_session_crash_and_boundary_order(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    """Permanent regressions for Wave 0 R14 P1 #1-#3, P2 #4, and unkeyed-voice guard."""
    import json

    from fastapi.testclient import TestClient

    from tests.conftest import (
        _reset_app_singletons,  # pyright: ignore[reportPrivateUsage]
    )
    from tests.utils.type_contracts import HttpTestClient
    from therapy.server import app as server_app

    def _restore(client: HttpTestClient, archive: dict[str, object]) -> None:
        resp = client.post(
            "/api/data/restore",
            files={
                "file": (
                    "archive.json",
                    json.dumps(archive).encode("utf-8"),
                    "application/json",
                )
            },
        )
        assert resp.status_code == 200, resp.text

    # 1. R14 P1 #1: Both (a) an active never_store rule at turn acceptance and
    #    (b) adding never_store while a turn is still pending retire the obligation
    #    so deleting the boundary after restart never restores the purged fact.
    for existing_rule in (False, True):
        d1 = data_dir / f"r14-purge-{existing_rule}"
        d1.mkdir()
        with monkeypatch.context() as mp:
            mp.setenv("THERAPY_DATA_DIR", str(d1))
            mp.setenv("THERAPY_TEST_MODE", "1")
            _reset_app_singletons()
            bnd = {"kind": "never_store", "value": "Lyra"}
            with TestClient(server_app.app) as raw_c1:
                c1 = cast(HttpTestClient, raw_c1)
                svc1 = server_app._text_turn_service()  # pyright: ignore[reportPrivateUsage]
                if existing_rule:
                    assert c1.post("/api/graph/boundaries", json=bnd).status_code == 200
                sid1 = svc1.store.create_session()
                gen1 = svc1.store.transcript_generation()
                # Accept directly (simulating crash before in-memory observation worker runs).
                _, acc1, _, _ = svc1.store.accept_http_turn(
                    sid1,
                    "My violin is named Lyra.",
                    "en",
                    submission_id="purge-crash-1",
                    expected_generation=gen1,
                )
                assert acc1.inserted is True
                assert acc1.observation_completed is existing_rule
            # Simulate process restart.
            _reset_app_singletons()
            with TestClient(server_app.app) as raw_c1b:
                c1b = cast(HttpTestClient, raw_c1b)
                if not existing_rule:
                    assert c1b.post("/api/graph/boundaries", json=bnd).status_code == 200
                assert (
                    c1b.request("DELETE", "/api/graph/boundaries", json=bnd).status_code
                    == 200
                )
                assert (
                    c1b.post(
                        "/api/turn", json={"text": "Hello again.", "language": "en"}
                    ).status_code
                    == 200
                )
                inbox1 = cast(
                    list[dict[str, object]],
                    cast(dict[str, object], c1b.get("/api/data/export").json()["tables"])[
                        "observation_inbox"
                    ],
                )
                assert [r["text"] for r in inbox1 if r["session_id"] == sid1] == []

    # 2. R14 P1 #2: Restoring an older backup (no recorded_turn_ids) or an export of
    #    unresolved legacy turns still lets replay repair a missing observation.
    for strip_recorded_key in (True, False):
        d2 = data_dir / f"r14-legacy-restore-{strip_recorded_key}"
        d2.mkdir()
        with monkeypatch.context() as mp:
            mp.setenv("THERAPY_DATA_DIR", str(d2))
            mp.setenv("THERAPY_TEST_MODE", "1")
            _reset_app_singletons()
            with TestClient(server_app.app) as raw_c2:
                c2 = cast(HttpTestClient, raw_c2)
                svc2 = server_app._text_turn_service()  # pyright: ignore[reportPrivateUsage]
                sid2 = svc2.store.create_session()
                s1 = c2.post(
                    "/api/turn",
                    json={
                        "session_id": sid2,
                        "text": "Rio.",
                        "language": "en",
                        "client_turn_id": "one",
                    },
                )
                assert s1.status_code == 200
                with svc2.store._connect() as conn2:  # pyright: ignore[reportPrivateUsage]
                    with conn2:
                        conn2.execute(
                            "UPDATE turns SET observation_state = NULL WHERE session_id = ?",
                            (sid2,),
                        )
                        conn2.execute(
                            "UPDATE observation_inbox SET client_turn_id = NULL WHERE session_id = ?",
                            (sid2,),
                        )
                s2 = c2.post(
                    "/api/turn",
                    json={
                        "session_id": sid2,
                        "text": "Porto.",
                        "language": "pt",
                        "client_turn_id": "two",
                    },
                )
                assert s2.status_code == 200
                with svc2.store._connect() as conn2:  # pyright: ignore[reportPrivateUsage]
                    t2_row = conn2.execute(
                        "SELECT id FROM turns WHERE session_id = ? AND role = 'user' ORDER BY id DESC LIMIT 1",
                        (sid2,),
                    ).fetchone()
                    assert t2_row is not None
                    t2_pk = int(t2_row["id"])
                    with conn2:
                        conn2.execute(
                            "UPDATE turns SET observation_state = NULL WHERE id = ?",
                            (t2_pk,),
                        )
                        conn2.execute(
                            "DELETE FROM observation_inbox WHERE client_turn_id = ?",
                            (f"http-turn:{sid2}:{t2_pk}",),
                        )
                snap2 = cast(dict[str, object], c2.get("/api/data/export").json())
                if strip_recorded_key:
                    snap2.pop("recorded_turn_ids", None)
                _restore(c2, snap2)
                rep2 = c2.post(
                    "/api/turn",
                    json={
                        "session_id": sid2,
                        "text": "Porto.",
                        "language": "pt",
                        "client_turn_id": "two",
                    },
                )
                assert rep2.status_code == 200
                assert rep2.json()["answer_id"] == s2.json()["answer_id"]
                tbl2 = cast(
                    dict[str, list[dict[str, object]]],
                    c2.get("/api/data/export").json()["tables"],
                )
                notes2 = [(r["text"], r["language"]) for r in tbl2["observation_inbox"]]
                turns2 = [
                    (r["text"], r["language"])
                    for r in tbl2["turns"]
                    if r["role"] == "user"
                ]
                assert notes2 == turns2 == [("Rio.", "en"), ("Porto.", "pt")]

    # 3. R14 P1 #3: After a crash between HTTP turn commit and reply, posting a new
    #    message in the SAME session recovers the orphaned earlier turn and answers
    #    both turns in order promptly (HTTP 200, never 375s / 409).
    d3 = data_dir / "r14-same-session-crash"
    d3.mkdir()
    with monkeypatch.context() as mp:
        mp.setenv("THERAPY_DATA_DIR", str(d3))
        mp.setenv("THERAPY_TEST_MODE", "1")
        _reset_app_singletons()
        with TestClient(server_app.app):
            svc3 = server_app._text_turn_service()  # pyright: ignore[reportPrivateUsage]
            sid3 = svc3.store.create_session()
            gen3 = svc3.store.transcript_generation()
            _, acc3, _, _ = svc3.store.accept_http_turn(
                sid3,
                "My violin is named Lyra.",
                "en",
                submission_id="http/orphaned-before-reply",
                expected_generation=gen3,
            )
            assert acc3.inserted is True
        # Restart process and send a brand-new message in the SAME session without original ID.
        _reset_app_singletons()
        with TestClient(server_app.app) as raw_c3b:
            c3b = cast(HttpTestClient, raw_c3b)
            next3 = c3b.post(
                "/api/turn",
                json={
                    "session_id": sid3,
                    "text": "Did you hear me?",
                    "language": "en",
                    "client_turn_id": "ordinary-next",
                },
            )
            assert next3.status_code == 200, next3.text
            sess_turns = cast(
                list[dict[str, object]],
                c3b.get(f"/api/sessions/{sid3}").json()["turns"],
            )
            assert [str(r["role"]) for r in sess_turns] == [
                "user",
                "user",
                "assistant",
                "assistant",
            ]
            exp3 = cast(
                dict[str, list[dict[str, object]]],
                c3b.get("/api/data/export").json()["tables"],
            )
            turns3 = [r for r in exp3["turns"] if r["session_id"] == sid3]
            assert [
                r["answers_turn_id"] for r in turns3 if r["role"] == "assistant"
            ] == [turns3[0]["id"], turns3[1]["id"]]
            inbox3 = exp3["observation_inbox"]
            assert [r["text"] for r in inbox3 if r["session_id"] == sid3] == [
                "My violin is named Lyra.",
                "Did you hear me?",
            ]

    # 4. R14 P2 #4: Replaying a recorded legacy submission after an earlier suppressed
    #    identical submission adopts the existing observation instead of duplicating it.
    d4 = data_dir / "r14-suppressed-then-recorded"
    d4.mkdir()
    with monkeypatch.context() as mp:
        mp.setenv("THERAPY_DATA_DIR", str(d4))
        mp.setenv("THERAPY_TEST_MODE", "1")
        _reset_app_singletons()
        with TestClient(server_app.app) as raw_c4:
            c4 = cast(HttpTestClient, raw_c4)
            svc4 = server_app._text_turn_service()  # pyright: ignore[reportPrivateUsage]
            bnd4 = {"kind": "never_store", "value": "Rio"}
            assert c4.post("/api/graph/boundaries", json=bnd4).status_code == 200
            first4 = c4.post(
                "/api/turn",
                json={"text": "Rio.", "language": "en", "client_turn_id": "first"},
            )
            assert first4.status_code == 200
            sid4 = str(first4.json()["session_id"])
            assert (
                c4.request("DELETE", "/api/graph/boundaries", json=bnd4).status_code
                == 200
            )
            second4 = c4.post(
                "/api/turn",
                json={
                    "session_id": sid4,
                    "text": "Rio.",
                    "language": "en",
                    "client_turn_id": "second",
                },
            )
            assert second4.status_code == 200
            # Rewrite into pre-migration R10 state (observation_state=NULL, obs2 unkeyed).
            # The suppressed first turn stays recorded: acceptance and every seal
            # path record it, and an unresolved earlier twin would be ambiguous.
            with svc4.store._connect() as conn4:  # pyright: ignore[reportPrivateUsage]
                with conn4:
                    conn4.execute(
                        "UPDATE turns SET observation_state = NULL "
                        "WHERE session_id = ? AND client_turn_id = 'second'",
                        (sid4,),
                    )
                    conn4.execute(
                        "UPDATE observation_inbox SET client_turn_id = NULL WHERE session_id = ?",
                        (sid4,),
                    )
            rep4 = c4.post(
                "/api/turn",
                json={
                    "session_id": sid4,
                    "text": "Rio.",
                    "language": "en",
                    "client_turn_id": "second",
                },
            )
            assert rep4.status_code == 200
            assert rep4.json()["answer_id"] == second4.json()["answer_id"]
            inbox4 = cast(
                list[dict[str, object]],
                cast(dict[str, object], c4.get("/api/data/export").json()["tables"])[
                    "observation_inbox"
                ],
            )
            assert [r["text"] for r in inbox4 if r["session_id"] == sid4] == ["Rio."]

    # 5. Unkeyed-voice mutation guard (kills r13-adopt-fresh): retrying a fresh HTTP
    #    turn with equal words never steals an earlier settled unkeyed voice observation.
    d5 = data_dir / "r14-fresh-after-voice"
    d5.mkdir()
    with monkeypatch.context() as mp:
        mp.setenv("THERAPY_DATA_DIR", str(d5))
        mp.setenv("THERAPY_TEST_MODE", "1")
        _reset_app_singletons()
        with TestClient(server_app.app) as raw_c5:
            c5 = cast(HttpTestClient, raw_c5)
            svc5 = server_app._text_turn_service()  # pyright: ignore[reportPrivateUsage]
            sid5 = svc5.store.create_session()
            words5 = "My violin is named Lyra."
            v_tid = svc5.store.add_turn(
                sid5, "user", "voice", "en", words5, audio=bytes(3200), sample_rate=16000
            )
            svc5.store.commit_answer(sid5, v_tid, "text", "en", "I understand.")
            svc5.model.add_observation(words5, session_id=sid5, language="en")
            orig_acc5 = svc5.store.accept_http_turn

            class _StopAfterCommit(RuntimeError):
                pass

            def _stop_after_accept(*args: object, **kwargs: object) -> object:
                res_acc = orig_acc5(*args, **kwargs)  # type: ignore[arg-type]
                assert res_acc[1].inserted
                raise _StopAfterCommit("interrupted after commit")

            body5 = {
                "session_id": sid5,
                "text": words5,
                "language": "en",
                "client_turn_id": "fresh-after-voice",
            }
            with monkeypatch.context() as mp5:
                mp5.setattr(svc5.store, "accept_http_turn", _stop_after_accept)
                with pytest.raises(_StopAfterCommit):
                    c5.post("/api/turn", json=body5)
            r5 = c5.post("/api/turn", json=body5)
            assert r5.status_code == 200, r5.text
            inbox5 = cast(
                list[dict[str, object]],
                cast(dict[str, object], c5.get("/api/data/export").json()["tables"])[
                    "observation_inbox"
                ],
            )
            notes5 = [
                (r["text"], r["client_turn_id"])
                for r in inbox5
                if r["session_id"] == sid5
            ]
            assert len(notes5) == 2
            assert notes5[0] == (words5, None)
            assert notes5[1][0] == words5
            assert notes5[1][1] is not None


def test_r15_legacy_purge_r14_restore_orphan_delivery_rtc_exhausted_voice_window_and_order(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    """Permanent regressions for Wave 0 R15 P1 #1-#4, P2 #5/#6, and four missed mutations."""
    import json
    import time
    from collections.abc import Awaitable, Callable

    from fastapi.testclient import TestClient

    from tests.conftest import (
        _reset_app_singletons,  # pyright: ignore[reportPrivateUsage]
    )
    from tests.utils.type_contracts import HttpTestClient
    from therapy.dialogue import responder
    from therapy.server import app as server_app
    from therapy.voice.recovery_policy import VOICE_RECOVERY_ATTEMPTS

    class _StopAfterCommit(RuntimeError):
        pass

    def _tables(client: HttpTestClient) -> dict[str, list[dict[str, object]]]:
        return cast(
            dict[str, list[dict[str, object]]],
            client.get("/api/data/export").json()["tables"],
        )

    def _inbox(client: HttpTestClient, sid: str) -> list[dict[str, object]]:
        return [r for r in _tables(client)["observation_inbox"] if r["session_id"] == sid]

    def _restore(client: HttpTestClient, archive: dict[str, object]) -> None:
        resp = client.post(
            "/api/data/restore",
            files={
                "file": (
                    "archive.json",
                    json.dumps(archive).encode("utf-8"),
                    "application/json",
                )
            },
        )
        assert resp.status_code == 200, resp.text

    def _wait_observed(sid: str, count: int) -> None:
        model = server_app._text_turn_service().model  # pyright: ignore[reportPrivateUsage]
        for _ in range(200):
            if len(model.pending_observations(sid, include_processed=True)) >= count:
                return
            time.sleep(0.025)
        raise AssertionError(f"session {sid} never reached {count} observations")

    def _make_legacy(sid: str, *, drop_observations: bool) -> None:
        store = server_app._text_turn_service().store  # pyright: ignore[reportPrivateUsage]
        with store._connect() as conn:  # pyright: ignore[reportPrivateUsage]
            with conn:
                conn.execute(
                    "UPDATE turns SET observation_state = NULL WHERE session_id = ?",
                    (sid,),
                )
                if drop_observations:
                    conn.execute(
                        "DELETE FROM observation_inbox WHERE session_id = ?", (sid,)
                    )
                else:
                    conn.execute(
                        "UPDATE observation_inbox SET client_turn_id = NULL WHERE session_id = ?",
                        (sid,),
                    )

    def _post_then_crash(client: HttpTestClient, body: Mapping[str, object]) -> None:
        store = server_app._text_turn_service().store  # pyright: ignore[reportPrivateUsage]
        accept = store.accept_http_turn

        def _stop(*args: object, **kwargs: object) -> object:
            accepted = accept(*args, **kwargs)  # type: ignore[arg-type]
            assert accepted[1].inserted
            raise _StopAfterCommit("process ended after the turn commit")

        with monkeypatch.context() as stop_mp:
            stop_mp.setattr(store, "accept_http_turn", _stop)
            with pytest.raises(_StopAfterCommit):
                client.post("/api/turn", json=body)

    def _fresh(mp: pytest.MonkeyPatch, name: str) -> None:
        directory = data_dir / name
        directory.mkdir()
        mp.setenv("THERAPY_DATA_DIR", str(directory))
        mp.setenv("THERAPY_TEST_MODE", "1")
        _reset_app_singletons()

    # 1. R15 P1 #1: a never_store purge, and the removal of a rule, seal matching
    #    legacy turns of every transport, with case folding (Straße / STRASSE), so
    #    an HTTP replay, a WebRTC resend or a voice repair never brings the fact back.
    with monkeypatch.context() as mp:
        _fresh(mp, "r15-legacy-purge")
        with TestClient(server_app.app) as raw_c1:
            c1 = cast(HttpTestClient, raw_c1)
            svc1 = server_app._text_turn_service()  # pyright: ignore[reportPrivateUsage]
            words1 = "I moved to Straße Rio."
            body1 = {"text": words1, "language": "en", "client_turn_id": "legacy-street"}
            first1 = c1.post("/api/turn", json=body1)
            assert first1.status_code == 200
            sid1 = str(first1.json()["session_id"])
            _wait_observed(sid1, 1)
            voice1 = svc1.store.add_turn(
                sid1, "user", "voice", "en", words1, audio=bytes(3200), sample_rate=16000
            )
            svc1.store.commit_answer(sid1, voice1, "text", "en", "Noted.")
            rtc_key1 = "webrtc-text:r15street"
            rtc1 = svc1.store.add_turn(
                sid1, "user", "text", "en", words1, client_turn_id=rtc_key1
            )
            svc1.store.commit_answer(sid1, rtc1, "text", "en", "Noted.")
            assert svc1.model.add_observation(
                words1, session_id=sid1, language="en", source_turn_id=voice1
            ) is not None
            assert svc1.model.add_observation(
                words1,
                session_id=sid1,
                language="en",
                client_turn_id=rtc_key1,
                source_turn_id=rtc1,
            ) is not None
            _make_legacy(sid1, drop_observations=False)
            assert len(_inbox(c1, sid1)) == 3
            upper = {"kind": "never_store", "value": "STRASSE"}
            assert c1.post("/api/graph/boundaries", json=upper).status_code == 200
            assert _inbox(c1, sid1) == []
            exp_after_purge = cast(dict[str, object], c1.get("/api/data/export").json())
            user_turn_ids1 = {
                cast(int, row["id"])
                for row in cast(
                    list[dict[str, object]],
                    cast(dict[str, object], exp_after_purge["tables"])["turns"],
                )
                if row["session_id"] == sid1 and row["role"] == "user"
            }
            assert len(user_turn_ids1) == 3
            assert user_turn_ids1 <= set(
                cast(list[int], exp_after_purge["recorded_turn_ids"])
            )
            assert c1.request("DELETE", "/api/graph/boundaries", json=upper).status_code == 200
            replay1 = c1.post("/api/turn", json=body1)
            assert replay1.status_code == 200
            assert replay1.json()["answer_id"] == first1.json()["answer_id"]
            assert svc1.model.add_observation(
                words1, session_id=sid1, language="en", client_turn_id=rtc_key1
            ) is None
            assert svc1.model.add_observation(
                words1, session_id=sid1, language="en", source_turn_id=voice1
            ) is None
            assert c1.post(
                "/api/turn", json={"text": "Hello again.", "language": "en"}
            ).status_code == 200
            assert _inbox(c1, sid1) == []

            # Removing a rule seals a matching turn still unobserved under it
            # (a turn restored from an older archive while the rule was active).
            folded = {"kind": "never_store", "value": "Straße"}
            assert c1.post("/api/graph/boundaries", json=folded).status_code == 200
            body1b = {
                "session_id": sid1,
                "text": "Meet me at STRASSE Lyra.",
                "language": "en",
                "client_turn_id": "street-later",
            }
            later1 = c1.post("/api/turn", json=body1b)
            assert later1.status_code == 200
            _make_legacy(sid1, drop_observations=False)
            assert c1.request("DELETE", "/api/graph/boundaries", json=folded).status_code == 200
            replay1b = c1.post("/api/turn", json=body1b)
            assert replay1b.status_code == 200
            assert replay1b.json()["answer_id"] == later1.json()["answer_id"]
            assert _inbox(c1, sid1) == []

    # 2. R15 P1 #2: an archive without `recorded_turn_ids` taken after a purge keeps
    #    its suppression after restore and replay, with the rule still active or
    #    removed before export; a clean older archive still repairs a missing
    #    observation; a current export always carries the key, even when empty.
    for when in ("active", "removed"):
        with monkeypatch.context() as mp:
            _fresh(mp, f"r15-r14-archive-{when}")
            with TestClient(server_app.app) as raw_c2:
                c2 = cast(HttpTestClient, raw_c2)
                rule2 = {"kind": "never_store", "value": "Lyra"}
                assert c2.post("/api/graph/boundaries", json=rule2).status_code == 200
                body2 = {
                    "text": "My violin is named Lyra.",
                    "language": "en",
                    "client_turn_id": "violin",
                }
                first2 = c2.post("/api/turn", json=body2)
                assert first2.status_code == 200
                sid2 = str(first2.json()["session_id"])
                if when == "removed":
                    assert c2.request("DELETE", "/api/graph/boundaries", json=rule2).status_code == 200
                snap2 = cast(dict[str, object], c2.get("/api/data/export").json())
                assert "recorded_turn_ids" in snap2
                snap2.pop("recorded_turn_ids")
                tables2 = cast(dict[str, list[dict[str, object]]], snap2["tables"])
                assert tables2["privacy_purge_events"]
                assert [r for r in tables2["observation_inbox"] if r["session_id"] == sid2] == []
                _restore(c2, snap2)
                if when == "active":
                    assert c2.request("DELETE", "/api/graph/boundaries", json=rule2).status_code == 200
                replay2 = c2.post("/api/turn", json={**body2, "session_id": sid2})
                assert replay2.status_code == 200
                assert replay2.json()["answer_id"] == first2.json()["answer_id"]
                assert _inbox(c2, sid2) == []

    with monkeypatch.context() as mp:
        _fresh(mp, "r15-r10-archive")
        with TestClient(server_app.app) as raw_c2c:
            c2c = cast(HttpTestClient, raw_c2c)
            body2c = {"text": "Rio.", "language": "en", "client_turn_id": "one"}
            first2c = c2c.post("/api/turn", json=body2c)
            assert first2c.status_code == 200
            sid2c = str(first2c.json()["session_id"])
            _wait_observed(sid2c, 1)
            _make_legacy(sid2c, drop_observations=True)
            snap2c = cast(dict[str, object], c2c.get("/api/data/export").json())
            assert snap2c["recorded_turn_ids"] == []
            tables2c = cast(dict[str, list[dict[str, object]]], snap2c["tables"])
            assert tables2c["privacy_purge_events"] == []
            assert [r for r in tables2c["boundaries"] if r["kind"] == "never_store"] == []
            snap2c.pop("recorded_turn_ids")
            _restore(c2c, snap2c)
            replay2c = c2c.post("/api/turn", json={**body2c, "session_id": sid2c})
            assert replay2c.status_code == 200
            assert replay2c.json()["answer_id"] == first2c.json()["answer_id"]
            assert [r["text"] for r in _inbox(c2c, sid2c)] == ["Rio."]

    # 3. R15 P1 #3 + P2 #6: after a crash right after the HTTP commit, the next
    #    message in the same session gets its own words promptly (no 60 s display
    #    stall, not deferred) with and without display receipts; replays return
    #    each question's own answer; the inbox keeps the conversation order.
    for receipts in (False, True):
        with monkeypatch.context() as mp:
            _fresh(mp, f"r15-orphan-delivery-{receipts}")
            t1_text, t2_text = "My violin is named Lyra.", "Did you hear me?"
            with TestClient(server_app.app) as raw_c3:
                c3 = cast(HttpTestClient, raw_c3)
                sid3 = server_app._text_turn_service().store.create_session()  # pyright: ignore[reportPrivateUsage]
                body_t1 = {
                    "session_id": sid3,
                    "text": t1_text,
                    "language": "en",
                    "client_turn_id": "lost-reply",
                    "display_receipts": receipts,
                }
                _post_then_crash(c3, body_t1)
            _reset_app_singletons()
            with TestClient(server_app.app) as raw_c3b:
                c3b = cast(HttpTestClient, raw_c3b)
                body_t2 = {**body_t1, "text": t2_text, "client_turn_id": "next"}
                started3 = time.monotonic()
                res_t2 = c3b.post("/api/turn", json=body_t2)
                elapsed3 = time.monotonic() - started3
                assert res_t2.status_code == 200, res_t2.text
                assert elapsed3 < 10.0, elapsed3
                assert str(res_t2.json()["reply"]).strip()
                assert not res_t2.json().get("deferred")
                turns3 = [r for r in _tables(c3b)["turns"] if r["session_id"] == sid3]
                users3 = [r for r in turns3 if r["role"] == "user"]
                assert [r["text"] for r in users3] == [t1_text, t2_text]
                answers3 = {
                    r["answers_turn_id"]: r for r in turns3 if r["role"] == "assistant"
                }
                t1_answer, t2_answer = answers3[users3[0]["id"]], answers3[users3[1]["id"]]
                assert res_t2.json()["answer_id"] == t2_answer["id"]
                replay_t1 = c3b.post("/api/turn", json=body_t1)
                assert replay_t1.status_code == 200, replay_t1.text
                assert replay_t1.json()["answer_id"] == t1_answer["id"]
                assert replay_t1.json()["reply"] == t1_answer["text"]
                assert not replay_t1.json().get("deferred")
                replay_t2 = c3b.post("/api/turn", json=body_t2)
                assert replay_t2.status_code == 200, replay_t2.text
                assert replay_t2.json()["answer_id"] == t2_answer["id"]
                assert replay_t2.json()["reply"] == t2_answer["text"]
                assert [r["text"] for r in _inbox(c3b, sid3)] == [t1_text, t2_text]

    # 4. R15 P1 #4: an unhosted orphaned WebRTC typed question and an exhausted
    #    third-attempt HTTP question (expired lease token, or a restored NULL
    #    expiry) settle promptly; the follow-up gets its own words and the
    #    exhausted replay reads processing_failed without a fourth provider call.
    with monkeypatch.context() as mp:
        _fresh(mp, "r15-rtc-orphan")
        with TestClient(server_app.app):
            svc4 = server_app._text_turn_service()  # pyright: ignore[reportPrivateUsage]
            sid4 = svc4.store.create_session()
            rtc4 = svc4.store.add_turn(
                sid4, "user", "text", "en", "First question.",
                client_turn_id="webrtc-text:r15orphan",
            )
        _reset_app_singletons()
        with TestClient(server_app.app) as raw_c4:
            c4 = cast(HttpTestClient, raw_c4)
            started4 = time.monotonic()
            res4 = c4.post(
                "/api/turn",
                json={
                    "session_id": sid4,
                    "text": "Did you hear me?",
                    "language": "en",
                    "client_turn_id": "after-rtc",
                },
            )
            elapsed4 = time.monotonic() - started4
            assert res4.status_code == 200, res4.text
            assert elapsed4 < 10.0, elapsed4
            assert str(res4.json()["reply"]).strip()
            assert not res4.json().get("deferred")
            turns4 = [r for r in _tables(c4)["turns"] if r["session_id"] == sid4]
            users4 = [r["id"] for r in turns4 if r["role"] == "user"]
            assert users4[0] == rtc4
            assert [
                r["answers_turn_id"] for r in turns4 if r["role"] == "assistant"
            ] == users4
            assert [r["text"] for r in _inbox(c4, sid4)] == [
                "First question.",
                "Did you hear me?",
            ]

    for variant in ("expired-token", "restored-null"):
        with monkeypatch.context() as mp:
            _fresh(mp, f"r15-exhausted-{variant}")
            asked: list[str] = []
            orig_respond = responder._DeterministicResponder.respond  # pyright: ignore[reportPrivateUsage]

            async def _counting(
                self: responder._DeterministicResponder,  # pyright: ignore[reportPrivateUsage]
                text: str,
                context: object,
                *,
                _asked: list[str] = asked,
                _orig: Callable[..., Awaitable[str]] = orig_respond,
                **kwargs: object,
            ) -> str:
                _asked.append(text)
                return await _orig(self, text, context, **kwargs)

            mp.setattr(responder._DeterministicResponder, "respond", _counting)  # pyright: ignore[reportPrivateUsage]
            with TestClient(server_app.app) as raw_c4x:
                c4x = cast(HttpTestClient, raw_c4x)
                svc4x = server_app._text_turn_service()  # pyright: ignore[reportPrivateUsage]
                sid4x = svc4x.store.create_session()
                body_first = {
                    "session_id": sid4x,
                    "text": "First question.",
                    "language": "en",
                    "client_turn_id": "first",
                }
                _post_then_crash(c4x, body_first)
                lease = (
                    ("dead-worker", time.time() - 1.0)
                    if variant == "expired-token"
                    else (None, None)
                )
                with svc4x.store._connect() as conn4x:  # pyright: ignore[reportPrivateUsage]
                    with conn4x:
                        conn4x.execute(
                            "UPDATE turns SET reconnect_attempt_count = ?, "
                            "reconnect_attempt_token = ?, reconnect_attempt_expires = ? "
                            "WHERE session_id = ? AND role = 'user'",
                            (VOICE_RECOVERY_ATTEMPTS, *lease, sid4x),
                        )
            _reset_app_singletons()
            with TestClient(server_app.app) as raw_c4y:
                c4y = cast(HttpTestClient, raw_c4y)

                def _replay_exhausted(
                    client: HttpTestClient = c4y,
                    body: Mapping[str, object] = body_first,
                ) -> None:
                    started = time.monotonic()
                    failed = client.post("/api/turn", json=body)
                    assert time.monotonic() - started < 10.0
                    assert failed.status_code == 503, failed.text
                    assert failed.json().get("processing_failed") is True
                    assert str(failed.json()["reply"]).strip()

                if variant == "restored-null":
                    _replay_exhausted()
                started4x = time.monotonic()
                follow = c4y.post(
                    "/api/turn",
                    json={**body_first, "text": "Did you hear me?", "client_turn_id": "next"},
                )
                assert follow.status_code == 200, follow.text
                assert time.monotonic() - started4x < 10.0
                assert str(follow.json()["reply"]).strip()
                assert not follow.json().get("deferred")
                if variant == "expired-token":
                    _replay_exhausted()
            assert "First question." not in asked
            assert "Did you hear me?" in asked

    # 5. R15 P2 #5: repairing an older legacy HTTP turn never takes the unkeyed
    #    observation of a later voice turn with the same words and language.
    with monkeypatch.context() as mp:
        _fresh(mp, "r15-later-voice")
        with TestClient(server_app.app) as raw_c5:
            c5 = cast(HttpTestClient, raw_c5)
            svc5 = server_app._text_turn_service()  # pyright: ignore[reportPrivateUsage]
            words5 = "My violin is named Lyra."
            body5 = {"text": words5, "language": "en", "client_turn_id": "before-voice"}
            first5 = c5.post("/api/turn", json=body5)
            assert first5.status_code == 200
            sid5 = str(first5.json()["session_id"])
            _wait_observed(sid5, 1)
            _make_legacy(sid5, drop_observations=True)
            voice5 = svc5.store.add_turn(
                sid5, "user", "voice", "en", words5, audio=bytes(3200), sample_rate=16000
            )
            svc5.store.commit_answer(sid5, voice5, "text", "en", "I understand.")
            voice_obs5 = svc5.model.add_observation(words5, session_id=sid5, language="en")
            assert voice_obs5 is not None
            _make_legacy(sid5, drop_observations=False)
            replay5 = c5.post("/api/turn", json={**body5, "session_id": sid5})
            assert replay5.status_code == 200
            assert replay5.json()["answer_id"] == first5.json()["answer_id"]
            notes5 = [(r["id"], r["client_turn_id"]) for r in _inbox(c5, sid5)]
            assert len(notes5) == 2
            assert notes5[0] == (voice_obs5, None)
            assert notes5[1][1] is not None

    # 6. Mutation guard r13-adopt-fresh: a voice turn committed before a fresh HTTP
    #    turn records its unkeyed observation after the HTTP commit; retrying the
    #    HTTP turn leaves that voice row unkeyed and writes its own keyed row.
    with monkeypatch.context() as mp:
        _fresh(mp, "r15-adopt-fresh")
        with TestClient(server_app.app) as raw_c6:
            c6 = cast(HttpTestClient, raw_c6)
            svc6 = server_app._text_turn_service()  # pyright: ignore[reportPrivateUsage]
            sid6 = svc6.store.create_session()
            words6 = "My violin is named Lyra."
            voice6 = svc6.store.add_turn(
                sid6, "user", "voice", "en", words6, audio=bytes(3200), sample_rate=16000
            )
            svc6.store.commit_answer(sid6, voice6, "text", "en", "I understand.")
            body6 = {
                "session_id": sid6,
                "text": words6,
                "language": "en",
                "client_turn_id": "fresh-before-voice-note",
            }
            _post_then_crash(c6, body6)
            voice_obs6 = svc6.model.add_observation(
                words6, session_id=sid6, language="en", source_turn_id=voice6
            )
            assert voice_obs6 is not None
            retry6 = c6.post("/api/turn", json=body6)
            assert retry6.status_code == 200, retry6.text
            notes6 = [(r["id"], r["client_turn_id"]) for r in _inbox(c6, sid6)]
            assert len(notes6) == 2
            assert notes6[0] == (voice_obs6, None)
            assert notes6[1][1] is not None

    # 7. Mutation guard on the timestamp upper bound: of two identical legacy turns,
    #    the first lost its observation and the second kept one; replaying the
    #    first leaves the second's row unkeyed and writes a keyed row of its own.
    with monkeypatch.context() as mp:
        _fresh(mp, "r15-upper-bound")
        with TestClient(server_app.app) as raw_c7:
            c7 = cast(HttpTestClient, raw_c7)
            body7 = {"text": "Rio.", "language": "en", "client_turn_id": "first"}
            first7 = c7.post("/api/turn", json=body7)
            assert first7.status_code == 200
            sid7 = str(first7.json()["session_id"])
            _wait_observed(sid7, 1)
            _make_legacy(sid7, drop_observations=True)
            second7 = c7.post(
                "/api/turn", json={**body7, "session_id": sid7, "client_turn_id": "second"}
            )
            assert second7.status_code == 200
            _wait_observed(sid7, 1)
            _make_legacy(sid7, drop_observations=False)
            [second_obs7] = [r["id"] for r in _inbox(c7, sid7)]
            replay7 = c7.post("/api/turn", json={**body7, "session_id": sid7})
            assert replay7.status_code == 200
            assert replay7.json()["answer_id"] == first7.json()["answer_id"]
            notes7 = [(r["id"], r["client_turn_id"]) for r in _inbox(c7, sid7)]
            assert len(notes7) == 2
            assert notes7[0] == (second_obs7, None)
            assert notes7[1][1] is not None

    # 8. Mutation guard on the language predicate: an unkeyed observation in another
    #    language (or none) inside an English legacy turn's open window stays
    #    unkeyed, and the English turn writes a keyed row of its own.
    for foreign in ("pt", None):
        with monkeypatch.context() as mp:
            _fresh(mp, f"r15-language-{foreign or 'none'}")
            with TestClient(server_app.app) as raw_c8:
                c8 = cast(HttpTestClient, raw_c8)
                svc8 = server_app._text_turn_service()  # pyright: ignore[reportPrivateUsage]
                body8 = {"text": "Rio.", "language": "en", "client_turn_id": "english"}
                first8 = c8.post("/api/turn", json=body8)
                assert first8.status_code == 200
                sid8 = str(first8.json()["session_id"])
                _wait_observed(sid8, 1)
                _make_legacy(sid8, drop_observations=True)
                foreign_obs8 = svc8.model.add_observation(
                    "Rio.", session_id=sid8, language=foreign
                )
                assert foreign_obs8 is not None
                replay8 = c8.post("/api/turn", json={**body8, "session_id": sid8})
                assert replay8.status_code == 200
                assert replay8.json()["answer_id"] == first8.json()["answer_id"]
                notes8 = [
                    (r["id"], r["language"], r["client_turn_id"]) for r in _inbox(c8, sid8)
                ]
                assert len(notes8) == 2
                assert notes8[0] == (foreign_obs8, foreign, None)
                assert notes8[1][1] == "en"
                assert notes8[1][2] is not None


def test_r16_intermediate_seal_version_live_mic_voice_durability_and_delayed_r10(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    """Permanent regressions for Wave 0 R16 P1 #1/#2 and P2 #3/#4."""
    import json
    import time
    from hashlib import sha256

    from fastapi.testclient import TestClient

    from tests.conftest import (
        _reset_app_singletons,  # pyright: ignore[reportPrivateUsage]
    )
    from tests.utils.type_contracts import HttpTestClient
    from therapy.dialogue import text_turn
    from therapy.knowledge.user_model import UserModel
    from therapy.memory.store import AnswerMembershipConflict
    from therapy.server import app as server_app

    def _tables(client: HttpTestClient) -> dict[str, list[dict[str, object]]]:
        return cast(
            dict[str, list[dict[str, object]]],
            client.get("/api/data/export").json()["tables"],
        )

    def _inbox(client: HttpTestClient, sid: str) -> list[dict[str, object]]:
        return [r for r in _tables(client)["observation_inbox"] if r["session_id"] == sid]

    def _post_restore(client: HttpTestClient, archive: Mapping[str, object]) -> int:
        resp = client.post(
            "/api/data/restore",
            files={
                "file": (
                    "archive.json",
                    json.dumps(archive).encode("utf-8"),
                    "application/json",
                )
            },
        )
        return resp.status_code

    def _wait_observed(sid: str, count: int) -> None:
        model = server_app._text_turn_service().model  # pyright: ignore[reportPrivateUsage]
        for _ in range(200):
            if len(model.pending_observations(sid, include_processed=True)) >= count:
                return
            time.sleep(0.025)
        raise AssertionError(f"session {sid} never reached {count} observations")

    def _states(store: MemoryStore, sid: str) -> dict[int, object]:
        with store._connect() as conn:  # pyright: ignore[reportPrivateUsage]
            return {
                int(row["id"]): row["observation_state"]
                for row in conn.execute(
                    "SELECT id, observation_state FROM turns "
                    "WHERE session_id = ? AND role = 'user'",
                    (sid,),
                )
            }

    def _seal(store: MemoryStore) -> object:
        with store._connect() as conn:  # pyright: ignore[reportPrivateUsage]
            row = conn.execute("SELECT version FROM observation_seal WHERE id = 1").fetchone()
        return None if row is None else row[0]

    def _http_key(client_turn_id: str) -> str:
        identity = json.dumps(
            (server_app.OWNER_PRINCIPAL, client_turn_id), separators=(",", ":")
        )
        return "http/" + sha256(identity.encode()).hexdigest()

    def _turn_id(store: MemoryStore, client_turn_id: str) -> int:
        stored = store.stored_client_turn(_http_key(client_turn_id))
        assert stored is not None
        assert stored.turn_id is not None
        return stored.turn_id

    def _fresh(mp: pytest.MonkeyPatch, name: str) -> None:
        directory = data_dir / name
        directory.mkdir()
        mp.setenv("THERAPY_DATA_DIR", str(directory))
        mp.setenv("THERAPY_TEST_MODE", "1")
        _reset_app_singletons()

    rio, city, lyra = "Rio.", "Rio is my city.", "My violin is named Lyra."

    # 1. R16 P1 #1: a database from a build that added observation_state but never
    #    stamped the seal (R14/R15), with purge history, seals its unresolved legacy,
    #    pending and suppressed voice turns when it is reopened, before any export.
    with monkeypatch.context() as mp:
        _fresh(mp, "r16-intermediate")
        body_rio = {"text": rio, "language": "en", "client_turn_id": "r10-rio"}
        with TestClient(server_app.app) as raw_c1:
            c1 = cast(HttpTestClient, raw_c1)
            svc1 = server_app._text_turn_service()  # pyright: ignore[reportPrivateUsage]
            first1 = c1.post("/api/turn", json=body_rio)
            assert first1.status_code == 200
            sid1 = str(first1.json()["session_id"])
            _wait_observed(sid1, 1)
            rio1 = _turn_id(svc1.store, "r10-rio")
            _, pending1, _, _ = svc1.store.accept_http_turn(
                sid1,
                city,
                "en",
                submission_id=_http_key("r14-pending"),
                expected_generation=svc1.store.transcript_generation(),
            )
            voice1 = svc1.store.add_turn(
                sid1, "user", "voice", "en", lyra, audio=bytes(3200), sample_rate=16000,
                client_turn_id="rec-lyra",
            )
            svc1.store.commit_answer(sid1, voice1, "text", "en", "Noted.")
            for value in ("Rio", "Lyra"):
                rule1 = {"kind": "never_store", "value": value}
                assert c1.post("/api/graph/boundaries", json=rule1).status_code == 200
                assert c1.request("DELETE", "/api/graph/boundaries", json=rule1).status_code == 200
            assert _tables(c1)["privacy_purge_events"]
            assert _inbox(c1, sid1) == []
            with svc1.store._connect() as conn1:  # pyright: ignore[reportPrivateUsage]
                with conn1:
                    conn1.execute(
                        "UPDATE turns SET observation_state = NULL WHERE id IN (?, ?)",
                        (rio1, voice1),
                    )
                    conn1.execute(
                        "UPDATE turns SET observation_state = 'pending' WHERE id = ?",
                        (pending1.turn_id,),
                    )
                    conn1.execute("DROP TABLE IF EXISTS observation_seal")
        _reset_app_singletons()
        reopened1 = MemoryStore()
        assert _states(reopened1, sid1) == {
            rio1: "recorded",
            pending1.turn_id: "recorded",
            voice1: "recorded",
        }
        assert _seal(reopened1) == OBSERVATION_SEAL_VERSION
        with TestClient(server_app.app) as raw_c1b:
            c1b = cast(HttpTestClient, raw_c1b)
            svc1b = server_app._text_turn_service()  # pyright: ignore[reportPrivateUsage]
            replay1 = c1b.post("/api/turn", json={**body_rio, "session_id": sid1})
            assert replay1.status_code == 200, replay1.text
            assert replay1.json()["answer_id"] == first1.json()["answer_id"]
            replay1b = c1b.post(
                "/api/turn",
                json={
                    "session_id": sid1,
                    "text": city,
                    "language": "en",
                    "client_turn_id": "r14-pending",
                },
            )
            assert replay1b.status_code == 200, replay1b.text
            assert svc1b.model.add_observation(
                lyra,
                session_id=sid1,
                language="en",
                client_turn_id="rec-lyra",
                source_turn_id=voice1,
            ) is None
            assert _inbox(c1b, sid1) == []

    # 1b. Restore follows the archive's own semantics: an R15 archive (an ID list
    #     naming only a newer turn, no seal version) restored into a database that
    #     is already sealed still seals the unresolved turn; a boolean seal version
    #     is refused; a seal version without the ID list falls back the same way.
    with monkeypatch.context() as mp:
        _fresh(mp, "r16-r15-archive")
        body2 = {"text": rio, "language": "en", "client_turn_id": "r10-rio"}
        with TestClient(server_app.app) as raw_c2:
            c2 = cast(HttpTestClient, raw_c2)
            svc2 = server_app._text_turn_service()  # pyright: ignore[reportPrivateUsage]
            first2 = c2.post("/api/turn", json=body2)
            assert first2.status_code == 200
            sid2 = str(first2.json()["session_id"])
            _wait_observed(sid2, 1)
            rio2 = _turn_id(svc2.store, "r10-rio")
            rule2 = {"kind": "never_store", "value": "Rio"}
            assert c2.post("/api/graph/boundaries", json=rule2).status_code == 200
            assert c2.request("DELETE", "/api/graph/boundaries", json=rule2).status_code == 200
            newer2 = c2.post(
                "/api/turn",
                json={"text": "New unrelated question.", "language": "en", "client_turn_id": "new"},
            )
            assert newer2.status_code == 200
            _wait_observed(str(newer2.json()["session_id"]), 1)
            with svc2.store._connect() as conn2:  # pyright: ignore[reportPrivateUsage]
                with conn2:
                    conn2.execute(
                        "UPDATE turns SET observation_state = NULL WHERE id = ?", (rio2,)
                    )
            snap2 = cast(dict[str, object], c2.get("/api/data/export").json())
            assert snap2["observation_seal_version"] == 2
            recorded2 = cast(list[int], snap2["recorded_turn_ids"])
            assert recorded2
            assert rio2 not in recorded2
            assert cast(dict[str, list[object]], snap2["tables"])["privacy_purge_events"]
            r15_archive = {k: v for k, v in snap2.items() if k != "observation_seal_version"}
            assert _seal(svc2.store) == OBSERVATION_SEAL_VERSION
            assert _post_restore(c2, r15_archive) == 200
            assert _states(svc2.store, sid2)[rio2] == "recorded"
            replay2 = c2.post("/api/turn", json={**body2, "session_id": sid2})
            assert replay2.status_code == 200, replay2.text
            assert replay2.json()["answer_id"] == first2.json()["answer_id"]
            assert _inbox(c2, sid2) == []

            assert _post_restore(c2, {**snap2, "observation_seal_version": True}) == 422
            no_ids = {k: v for k, v in snap2.items() if k != "recorded_turn_ids"}
            assert _post_restore(c2, no_ids) == 200
            assert _states(svc2.store, sid2)[rio2] == "recorded"
            replay2b = c2.post("/api/turn", json={**body2, "session_id": sid2})
            assert replay2b.status_code == 200, replay2b.text
            assert _inbox(c2, sid2) == []

    # 1c. A sealed archive with no purge history still lets replay repair a
    #     legacy turn whose observation was never written.
    with monkeypatch.context() as mp:
        _fresh(mp, "r16-clean-archive")
        body3 = {"text": rio, "language": "en", "client_turn_id": "clean"}
        with TestClient(server_app.app) as raw_c3:
            c3 = cast(HttpTestClient, raw_c3)
            svc3 = server_app._text_turn_service()  # pyright: ignore[reportPrivateUsage]
            first3 = c3.post("/api/turn", json=body3)
            assert first3.status_code == 200
            sid3 = str(first3.json()["session_id"])
            _wait_observed(sid3, 1)
            with svc3.store._connect() as conn3:  # pyright: ignore[reportPrivateUsage]
                with conn3:
                    conn3.execute(
                        "UPDATE turns SET observation_state = NULL WHERE session_id = ?",
                        (sid3,),
                    )
                    conn3.execute("DELETE FROM observation_inbox WHERE session_id = ?", (sid3,))
            snap3 = cast(dict[str, object], c3.get("/api/data/export").json())
            assert snap3["observation_seal_version"] == 2
            assert snap3["recorded_turn_ids"] == []
            assert cast(dict[str, list[object]], snap3["tables"])["privacy_purge_events"] == []
            assert _post_restore(c3, snap3) == 200
            replay3 = c3.post("/api/turn", json={**body3, "session_id": sid3})
            assert replay3.status_code == 200, replay3.text
            assert replay3.json()["answer_id"] == first3.json()["answer_id"]
            assert [r["text"] for r in _inbox(c3, sid3)] == [rio]

    # 2. R16 P1 #2 + P2 #3: after a crash right after an unnamed live-mic transcript
    #    commit, with no peer hosting the session, the HTTP follow-up answers the
    #    spoken question without queuing its display, then gets its own words fast;
    #    the voice observation drains first, unkeyed.
    with monkeypatch.context() as mp:
        _fresh(mp, "r16-unhosted-voice")
        with TestClient(server_app.app):
            svc4 = server_app._text_turn_service()  # pyright: ignore[reportPrivateUsage]
            sid4 = svc4.store.create_session()
            voice4 = svc4.store.add_turn(
                sid4, "user", "voice", "en", lyra, audio=bytes(3200), sample_rate=16000,
                pending_observation=True,
            )
            assert _states(svc4.store, sid4) == {voice4: "pending"}
        _reset_app_singletons()
        with TestClient(server_app.app) as raw_c4:
            c4 = cast(HttpTestClient, raw_c4)
            svc4b = server_app._text_turn_service()  # pyright: ignore[reportPrivateUsage]
            started4 = time.monotonic()
            res4 = c4.post(
                "/api/turn",
                json={
                    "session_id": sid4,
                    "text": "Did you hear me?",
                    "language": "en",
                    "client_turn_id": "after-voice",
                },
            )
            elapsed4 = time.monotonic() - started4
            assert res4.status_code == 200, res4.text
            assert elapsed4 < 5.0, elapsed4
            assert str(res4.json()["reply"]).strip()
            assert not res4.json().get("deferred")
            follow4 = _turn_id(svc4b.store, "after-voice")
            turns4 = [r for r in _tables(c4)["turns"] if r["session_id"] == sid4]
            answers4 = {r["answers_turn_id"]: r for r in turns4 if r["role"] == "assistant"}
            assert set(answers4) == {voice4, follow4}
            assert res4.json()["answer_id"] == answers4[follow4]["id"]
            with svc4b.store._connect() as conn4:  # pyright: ignore[reportPrivateUsage]
                voice_display4 = conn4.execute(
                    "SELECT 1 FROM answer_display_outbox WHERE answer_id = ?",
                    (answers4[voice4]["id"],),
                ).fetchone()
            assert voice_display4 is None
            _wait_observed(sid4, 2)
            assert [(r["text"], r["client_turn_id"]) for r in _inbox(c4, sid4)] == [
                (lyra, None),
                ("Did you hear me?", f"http-turn:{sid4}:{follow4}"),
            ]

    #    A hosted live-mic turn, or a recording its intake recovery owns, is not
    #    answered by the HTTP follow-up.
    def _short_window() -> float:
        return 2.0

    def _hosted_here(_owner: str, _session_id: str) -> bool:
        return True

    for owner in ("hosted", "intake"):
        with monkeypatch.context() as mp:
            _fresh(mp, f"r16-voice-{owner}")
            mp.setattr(text_turn, "recognized_reply_observation_s", _short_window)
            svc5 = server_app._text_turn_service()  # pyright: ignore[reportPrivateUsage]
            if owner == "hosted":
                mp.setattr(svc5, "_is_session_hosted", _hosted_here)
            sid5 = svc5.store.create_session()
            key5 = None
            if owner == "intake":
                key5 = "rec-owned"
                svc5.store.accept_voice_intake(sid5, key5, bytes(3200), 16000)
            voice5 = svc5.store.add_turn(
                sid5, "user", "voice", "en", lyra, audio=bytes(3200), sample_rate=16000,
                client_turn_id=key5, pending_observation=True,
            )
            with pytest.raises(AnswerMembershipConflict):
                asyncio.run(
                    svc5.turn(
                        "Did you hear me?", "en", session_id=sid5,
                        submission_id=f"after-{owner}",
                    )
                )
            with svc5.store._connect() as conn5:  # pyright: ignore[reportPrivateUsage]
                answered5 = conn5.execute(
                    "SELECT 1 FROM turns WHERE answers_turn_id = ?", (voice5,)
                ).fetchone()
            assert answered5 is None

    # 3. R16 P2 #3: a named recording committed right before a crash keeps a pending
    #    observation keyed by its own client ID; export drains it once, and the
    #    live writer's repair and snapshot synthesis never duplicate it.
    with monkeypatch.context() as mp:
        _fresh(mp, "r16-named-voice")
        with TestClient(server_app.app):
            svc6 = server_app._text_turn_service()  # pyright: ignore[reportPrivateUsage]
            sid6 = svc6.store.create_session()
            named6 = svc6.store.add_turn(
                sid6, "user", "voice", "en", lyra, audio=bytes(3200), sample_rate=16000,
                client_turn_id="rec-r16", pending_observation=True,
            )
            svc6.store.commit_answer(sid6, named6, "text", "en", "Noted.")
            with svc6.store._connect() as conn6:  # pyright: ignore[reportPrivateUsage]
                raw6 = [
                    {key: row[key] for key in row.keys()}
                    for row in conn6.execute("SELECT * FROM turns WHERE id = ?", (named6,))
                ]
            assert raw6[0]["observation_state"] == "pending"
            synthesized6 = UserModel.synthesize_pending_turn_observations(raw6, [], [])
            assert [(r["text"], r["client_turn_id"]) for r in synthesized6] == [
                (lyra, "rec-r16")
            ]
            assert UserModel.synthesize_pending_turn_observations(
                raw6, [{"id": 1, "client_turn_id": "rec-r16"}], []
            ) == []
        _reset_app_singletons()
        with TestClient(server_app.app) as raw_c6:
            c6 = cast(HttpTestClient, raw_c6)
            svc6b = server_app._text_turn_service()  # pyright: ignore[reportPrivateUsage]
            snap6 = cast(dict[str, object], c6.get("/api/data/export").json())
            assert named6 in cast(list[int], snap6["recorded_turn_ids"])
            inbox6 = [
                r
                for r in cast(dict[str, list[dict[str, object]]], snap6["tables"])[
                    "observation_inbox"
                ]
                if r["session_id"] == sid6
            ]
            assert [(r["text"], r["client_turn_id"]) for r in inbox6] == [(lyra, "rec-r16")]
            assert svc6b.model.add_observation(
                lyra,
                session_id=sid6,
                language="en",
                client_turn_id="rec-r16",
                source_turn_id=named6,
            ) == inbox6[0]["id"]
            assert [(r["id"], r["client_turn_id"]) for r in _inbox(c6, sid6)] == [
                (inbox6[0]["id"], "rec-r16")
            ]

    # 4. R16 P2 #4: an earlier R10 turn's observation that landed after a later
    #    identical turn is never taken by the later turn's repair. Either turn may
    #    have written it, so it keeps no owner; replaying the earlier turn after
    #    that leaves one row per turn.
    words7 = "I live in Porto."
    with monkeypatch.context() as mp:
        _fresh(mp, "r16-delayed-two")
        with TestClient(server_app.app) as raw_c7:
            c7 = cast(HttpTestClient, raw_c7)
            svc7 = server_app._text_turn_service()  # pyright: ignore[reportPrivateUsage]
            sid7 = svc7.store.create_session()
            turn7: dict[str, int] = {}
            for name in ("first", "second"):
                turn7[name] = svc7.store.add_turn(
                    sid7, "user", "text", "en", words7, client_turn_id=_http_key(name)
                )
                svc7.store.commit_answer(sid7, turn7[name], "text", "en", "Noted.")
            late7 = svc7.model.add_observation(words7, session_id=sid7, language="en")
            assert late7 is not None
            replay7 = c7.post(
                "/api/turn",
                json={"session_id": sid7, "text": words7, "language": "en", "client_turn_id": "second"},
            )
            assert replay7.status_code == 200, replay7.text
            _wait_observed(sid7, 2)
            keyed7 = f"http-turn:{sid7}:{turn7['second']}"
            notes7 = [(r["id"], r["client_turn_id"]) for r in _inbox(c7, sid7)]
            assert notes7[0] == (late7, None)
            assert [key for _, key in notes7] == [None, keyed7]
            replay7b = c7.post(
                "/api/turn",
                json={"session_id": sid7, "text": words7, "language": "en", "client_turn_id": "first"},
            )
            assert replay7b.status_code == 200, replay7b.text
            assert [(r["id"], r["client_turn_id"]) for r in _inbox(c7, sid7)] == notes7
            assert set(_states(svc7.store, sid7).values()) == {"recorded"}

    #    Three turns: B's row landed before C, A's after C, C's write failed.
    with monkeypatch.context() as mp:
        _fresh(mp, "r16-delayed-three")
        with TestClient(server_app.app) as raw_c8:
            c8 = cast(HttpTestClient, raw_c8)
            svc8 = server_app._text_turn_service()  # pyright: ignore[reportPrivateUsage]
            sid8 = svc8.store.create_session()
            turn8: dict[str, int] = {}
            rows8: dict[str, int | None] = {}
            for name in ("a", "b", "c"):
                turn8[name] = svc8.store.add_turn(
                    sid8, "user", "text", "en", words7, client_turn_id=_http_key(name)
                )
                svc8.store.commit_answer(sid8, turn8[name], "text", "en", "Noted.")
                if name == "b":
                    rows8["b"] = svc8.model.add_observation(
                        words7, session_id=sid8, language="en"
                    )
            rows8["a"] = svc8.model.add_observation(words7, session_id=sid8, language="en")
            assert rows8["a"] is not None
            assert rows8["b"] is not None
            replay8 = c8.post(
                "/api/turn",
                json={"session_id": sid8, "text": words7, "language": "en", "client_turn_id": "c"},
            )
            assert replay8.status_code == 200, replay8.text
            _wait_observed(sid8, 3)
            notes8 = [(r["id"], r["client_turn_id"]) for r in _inbox(c8, sid8)]
            assert notes8[:2] == [(rows8["b"], None), (rows8["a"], None)]
            assert [key for _, key in notes8] == [None, None, f"http-turn:{sid8}:{turn8['c']}"]


# Wave 0 R17 findings: the seal names its generation and purge history, archives
# say sealed only under this version with a validated list, observations keep the
# turn that wrote them, and legacy cohorts keep rows no turn provably owns.

_PORTO = "I live in Porto."
_ORDERS = ("cba", "cab", "abc", "bac", "bca", "acb")


def _owner_db(root: Path) -> sqlite3.Connection:
    from therapy.database import database_path

    connection = sqlite3.connect(database_path(root))
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys=ON")
    return connection


def _seal_row(root: Path) -> tuple[object, ...]:
    with closing(_owner_db(root)) as connection:
        return tuple(
            connection.execute(
                "SELECT version, generation, max_purge_id FROM observation_seal WHERE id = 1"
            ).fetchone()
        )


def _user_states(root: Path, sid: str) -> dict[int, object]:
    with closing(_owner_db(root)) as connection:
        return {
            int(row["id"]): row["observation_state"]
            for row in connection.execute(
                "SELECT id, observation_state FROM turns WHERE session_id = ? AND role = 'user'",
                (sid,),
            )
        }


def _notes(root: Path, sid: str) -> list[tuple[int, object]]:
    with closing(_owner_db(root)) as connection:
        return [
            (int(row["id"]), row["client_turn_id"])
            for row in connection.execute(
                "SELECT id, client_turn_id FROM observation_inbox WHERE session_id = ? ORDER BY id",
                (sid,),
            )
        ]


def _exported_notes(snapshot: Mapping[str, object], sid: str) -> list[tuple[object, object]]:
    tables = cast(Mapping[str, list[Mapping[str, object]]], snapshot["tables"])
    return [
        (row["text"], row["client_turn_id"])
        for row in tables["observation_inbox"]
        if row["session_id"] == sid
    ]


def _purge(model: UserModel, value: str) -> None:
    model.add_boundary("never_store", value)
    assert model.remove_boundary("never_store", value)


def _legacy_and_owed(data: DataSovereignty) -> tuple[str, int, int]:
    """A turn an earlier build stored without an observation state, and a fresh owed one."""
    sid = data.store.create_session()
    legacy = data.store.add_turn(sid, "user", "text", "en", "Old words.", client_turn_id="http/old")
    owed = data.store.add_turn(
        sid, "user", "voice", "en", "Remember my boat.", client_turn_id="boat",
        pending_observation=True,
    )
    return sid, legacy, owed


def _replay_legacy(model: UserModel, sid: str, turn: int, words: str = _PORTO) -> int | None:
    """The write an HTTP retry of an earlier build's turn makes."""
    return model.add_observation(
        words,
        session_id=sid,
        language="en",
        client_turn_id=f"http-turn:{sid}:{turn}",
        require_stored_session=True,
        adopt_unkeyed=True,
        source_turn_id=turn,
    )


def _r10_cohort(data: DataSovereignty, plan: str) -> tuple[str, dict[str, int], list[int]]:
    """Identical turns and unowned rows in `plan` order, as an R10 build left them."""
    import time

    sid = data.store.create_session()
    turns: dict[str, int] = {}
    rows: list[int] = []
    for step in plan:
        time.sleep(0.002)
        if step == "r":
            row = data.model.add_observation(_PORTO, session_id=sid, language="en")
            assert row is not None
            rows.append(row)
        else:
            turns[step] = data.store.add_turn(
                sid, "user", "text", "en", _PORTO, client_turn_id=f"http/{step}"
            )
            data.store.commit_answer(sid, turns[step], "text", "en", "Noted.")
    assert set(_user_states(data.data_dir, sid).values()) == {None}
    return sid, turns, rows


def test_r17_seal_reapplies_after_an_older_restore_or_purge_only(tmp_path: Path) -> None:
    """R17 P1 #1: the seal names the generation and purge history it vouched for."""
    # An older build's restore after this one sealed brings back turns it cannot
    # vouch for; the next open seals them, and a retry stays out of memory.
    root = tmp_path / "older-restore"
    data = DataSovereignty(root)
    sid = data.store.create_session()
    rio = data.store.add_turn(sid, "user", "text", "en", "Rio.", client_turn_id="http/rio")
    assert data.model.add_observation(
        "Rio.", session_id=sid, language="en",
        client_turn_id=f"http-turn:{sid}:{rio}", source_turn_id=rio,
    ) is not None
    _purge(data.model, "Rio")
    sealed = _seal_row(root)
    assert sealed == (OBSERVATION_SEAL_VERSION, "original", 1)
    data.restore_snapshot(data.export_snapshot())
    with closing(_owner_db(root)) as connection, connection:
        connection.execute(
            "UPDATE observation_seal SET version = ?, generation = ?, max_purge_id = ?", sealed
        )
        connection.execute("UPDATE turns SET observation_state = NULL")
    reopened = DataSovereignty(root)
    assert _user_states(root, sid) == {rio: "recorded"}
    assert _seal_row(root)[1] == reopened.store.transcript_generation() != "original"
    assert _replay_legacy(reopened.model, sid, rio, "Rio.") is None
    assert _notes(root, sid) == []

    # An R17 seal (version 1, no generation or purge) is widened in place; only the
    # turns it could not vouch for are sealed, and the owed turn survives a later
    # purge and reopen.
    root = tmp_path / "r17-upgrade"
    data = DataSovereignty(root)
    _purge(data.model, "obsolete")
    sid, legacy, owed = _legacy_and_owed(data)
    with closing(_owner_db(root)) as connection, connection:
        connection.execute("DROP TABLE observation_seal")
        connection.execute(
            "CREATE TABLE observation_seal (id INTEGER PRIMARY KEY CHECK(id = 1), version INTEGER NOT NULL)"
        )
        connection.execute("INSERT INTO observation_seal (id, version) VALUES (1, 1)")
    upgraded = DataSovereignty(root)
    assert _user_states(root, sid) == {legacy: "recorded", owed: "pending"}
    assert _seal_row(root) == (OBSERVATION_SEAL_VERSION, "original", 1)
    _purge(upgraded.model, "unrelated")
    reopened = DataSovereignty(root)
    assert _user_states(root, sid) == {legacy: "recorded", owed: "pending"}
    assert _exported_notes(reopened.export_snapshot(), sid) == [("Remember my boat.", "boat")]

    # A purge an older build ran (its event, no seal update) seals the turns left
    # unresolved beside it; the owed turn keeps its obligation.
    root = tmp_path / "older-purge"
    data = DataSovereignty(root)
    sid, legacy, owed = _legacy_and_owed(data)
    _r14_purge_event(data, "Zebra")
    reopened = DataSovereignty(root)
    assert _user_states(root, sid) == {legacy: "recorded", owed: "pending"}
    assert _replay_legacy(reopened.model, sid, legacy, "Old words.") is None
    assert _exported_notes(reopened.export_snapshot(), sid) == [("Remember my boat.", "boat")]

    # This build's own purge keeps the seal current in the same write: an
    # unrelated legacy turn and an owed turn both survive the reopen.
    root = tmp_path / "own-purge"
    data = DataSovereignty(root)
    sid, legacy, owed = _legacy_and_owed(data)
    _purge(data.model, "Zebra")
    assert _seal_row(root) == (OBSERVATION_SEAL_VERSION, "original", 1)
    reopened = DataSovereignty(root)
    assert _user_states(root, sid) == {legacy: None, owed: "pending"}
    assert _replay_legacy(reopened.model, sid, legacy, "Old words.") is not None
    assert sorted(_exported_notes(reopened.export_snapshot(), sid), key=str) == sorted(
        [("Old words.", f"http-turn:{sid}:{legacy}"), ("Remember my boat.", "boat")], key=str
    )

    # Delete All leaves the original generation with no purge history, sealed.
    root = tmp_path / "delete-all"
    data = DataSovereignty(root)
    _purge(data.model, "Zebra")
    data.restore_snapshot(data.export_snapshot())
    assert _seal_row(root)[1] != "original"
    data.delete_all()
    assert _seal_row(root) == (OBSERVATION_SEAL_VERSION, "original", 0)
    sid, legacy, owed = _legacy_and_owed(data)
    reopened = DataSovereignty(root)
    assert _user_states(root, sid) == {legacy: None, owed: "pending"}
    assert _exported_notes(reopened.export_snapshot(), sid) == [("Remember my boat.", "boat")]


def test_r17_archive_seal_authority_and_validation(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    """R17 P1 #2 and P2 #7: an archive's ID list counts only under this seal version,
    and a malformed list or provenance map is refused before anything changes."""
    import json

    from fastapi.testclient import TestClient

    from tests.conftest import (
        _reset_app_singletons,  # pyright: ignore[reportPrivateUsage]
    )
    from tests.utils.type_contracts import HttpTestClient
    from therapy.server import app as server_app

    def _restore(client: HttpTestClient, archive: Mapping[str, object]) -> int:
        return client.post(
            "/api/data/restore",
            files={"file": ("archive.json", json.dumps(archive).encode("utf-8"), "application/json")},
        ).status_code

    def _fresh(mp: pytest.MonkeyPatch, name: str) -> Path:
        directory = data_dir / name
        directory.mkdir()
        mp.setenv("THERAPY_DATA_DIR", str(directory))
        mp.setenv("THERAPY_TEST_MODE", "1")
        _reset_app_singletons()
        return directory

    def _observed(root: Path, sid: str, count: int) -> None:
        import time

        for _ in range(200):
            if len(_notes(root, sid)) >= count:
                return
            time.sleep(0.025)
        raise AssertionError(f"session {sid} never reached {count} observations")

    def _texts(client: HttpTestClient, sid: str) -> list[object]:
        snapshot = cast(Mapping[str, object], client.get("/api/data/export").json())
        return [text for text, _ in _exported_notes(snapshot, sid)]

    archive_seal = 2
    untrusted: list[object] = ["missing", 0, 1, archive_seal + 1]

    def _with_seal(snapshot: Mapping[str, object], seal: object) -> dict[str, object]:
        archive = {k: v for k, v in snapshot.items() if k != "observation_seal_version"}
        if seal != "missing":
            archive["observation_seal_version"] = seal
        return archive

    # A clean archive whose turn missed its observation: an ID list the seal does
    # not vouch for is ignored, so the retry repairs the observation; under this
    # version's seal the list is honored.
    for seal in [*untrusted, archive_seal]:
        with monkeypatch.context() as mp:
            root = _fresh(mp, f"clean-{seal}")
            with TestClient(server_app.app) as raw:
                client = cast(HttpTestClient, raw)
                body = {"text": "Rio.", "language": "en", "client_turn_id": "one"}
                first = client.post("/api/turn", json=body)
                assert first.status_code == 200, first.text
                sid = str(first.json()["session_id"])
                _observed(root, sid, 1)
                with closing(_owner_db(root)) as connection, connection:
                    connection.execute("UPDATE turns SET observation_state = NULL")
                    connection.execute("DELETE FROM observation_inbox")
                snapshot = cast(dict[str, object], client.get("/api/data/export").json())
                assert snapshot["observation_seal_version"] == archive_seal
                assert snapshot["recorded_turn_ids"] == []
                [turn] = list(_user_states(root, sid))
                archive = _with_seal({**snapshot, "recorded_turn_ids": [turn]}, seal)
                assert _restore(client, archive) == 200
                replay = client.post("/api/turn", json={**body, "session_id": sid})
                assert replay.status_code == 200, replay.text
                if seal != archive_seal:
                    _observed(root, sid, 1)
                expected = [] if seal == archive_seal else ["Rio."]
                assert _texts(client, sid) == expected, seal

    # After a purge, an archive whose seal is not this version takes the fallback:
    # every unresolved turn is done and the retry stays out of memory.
    for seal in untrusted:
        with monkeypatch.context() as mp:
            _fresh(mp, f"purged-{seal}")
            with TestClient(server_app.app) as raw:
                client = cast(HttpTestClient, raw)
                body = {"text": "My boat is named Wren.", "language": "en", "client_turn_id": "boat"}
                first = client.post("/api/turn", json=body)
                assert first.status_code == 200, first.text
                sid = str(first.json()["session_id"])
                rule = {"kind": "never_store", "value": "Wren"}
                assert client.post("/api/graph/boundaries", json=rule).status_code == 200
                assert client.request("DELETE", "/api/graph/boundaries", json=rule).status_code == 200
                snapshot = cast(dict[str, object], client.get("/api/data/export").json())
                assert _restore(client, _with_seal({**snapshot, "recorded_turn_ids": []}, seal)) == 200
                replay = client.post("/api/turn", json={**body, "session_id": sid})
                assert replay.status_code == 200, replay.text
                assert _texts(client, sid) == [], seal

    # Malformed metadata is refused with 422 before staging: rows and generation
    # stay as they were.
    with monkeypatch.context() as mp:
        root = _fresh(mp, "malformed")
        with TestClient(server_app.app) as raw:
            client = cast(HttpTestClient, raw)
            body = {"text": "My boat is named Wren.", "language": "en", "client_turn_id": "boat"}
            first = client.post("/api/turn", json=body)
            assert first.status_code == 200, first.text
            sid = str(first.json()["session_id"])
            _observed(root, sid, 1)
            assert _restore(client, client.get("/api/data/export").json()) == 200
            snapshot = cast(dict[str, object], client.get("/api/data/export").json())
            links = cast(dict[str, int], snapshot["observation_source_turns"])
            [(observation, turn)] = links.items()
            store = server_app._text_turn_service().store  # pyright: ignore[reportPrivateUsage]
            generation = store.transcript_generation()
            before = (_user_states(root, sid), _notes(root, sid), _seal_row(root))
            assistant = next(
                cast(int, row["id"])
                for row in cast(Mapping[str, list[Mapping[str, object]]], snapshot["tables"])["turns"]
                if row["role"] == "assistant"
            )
            malformed: list[tuple[str, object]] = [
                ("recorded_turn_ids", None),
                ("recorded_turn_ids", str(turn)),
                ("recorded_turn_ids", [True]),
                ("recorded_turn_ids", [str(turn)]),
                ("recorded_turn_ids", [turn + 1000]),
                ("recorded_turn_ids", [assistant]),
                ("observation_seal_version", None),
                ("observation_seal_version", True),
                ("observation_seal_version", "2"),
                ("observation_source_turns", None),
                ("observation_source_turns", [[observation, turn]]),
                ("observation_source_turns", {observation: str(turn)}),
                ("observation_source_turns", {f"0{observation}": turn}),
                ("observation_source_turns", {observation: assistant}),
                ("observation_source_turns", {str(int(observation) + 1000): turn}),
                ("ambiguous_observation_turns", [assistant]),
                ("ambiguous_observation_turns", [True]),
                ("ambiguous_observations", [int(observation)]),
                ("ambiguous_observations", [int(observation) + 1000]),
                ("ambiguous_observations", None),
            ]
            for key, value in malformed:
                assert _restore(client, {**snapshot, key: value}) == 422, (key, value)
                assert store.transcript_generation() == generation, (key, value)
                assert (_user_states(root, sid), _notes(root, sid), _seal_row(root)) == before


def test_r17_clean_older_archive_and_long_id_lists(tmp_path: Path) -> None:
    """A clean R15 archive (no seal, no provenance) dedups keyed rows on retry, and
    a sealed archive applies an ID list longer than one statement binds."""
    data = DataSovereignty(tmp_path)
    sid = data.store.create_session()
    keyed: list[tuple[int, str]] = []
    for modality, key, words in (
        ("text", None, "Typed words."),
        ("text", "webrtc-text:k", "Data channel words."),
        ("voice", "rec-1", "Recorded words."),
    ):
        turn = data.store.add_turn(
            sid, "user", modality, "en", words, client_turn_id=key or "http/typed"
        )
        observation_key = key or f"http-turn:{sid}:{turn}"
        assert data.model.add_observation(
            words, session_id=sid, language="en", client_turn_id=observation_key,
            source_turn_id=turn,
        ) is not None
        keyed.append((turn, observation_key))
    rows = _notes(tmp_path, sid)
    snapshot = data.export_snapshot()
    older = {
        k: v for k, v in snapshot.items()
        if k not in {"observation_seal_version", "observation_source_turns"}
    }
    data.restore_snapshot(older)
    assert set(_user_states(tmp_path, sid).values()) == {None}
    for (turn, key), words in zip(
        keyed, ("Typed words.", "Data channel words.", "Recorded words."), strict=True
    ):
        assert data.model.add_observation(
            words, session_id=sid, language="en", client_turn_id=key,
            require_stored_session=True, adopt_unkeyed=True, source_turn_id=turn,
        ) is not None
    assert _notes(tmp_path, sid) == rows
    assert set(_user_states(tmp_path, sid).values()) == {"recorded"}

    many = data.store.create_session()
    with closing(_owner_db(tmp_path)) as connection, connection:
        connection.executemany(
            "INSERT INTO turns (session_id, ts, role, modality, language, text, observation_state) "
            "VALUES (?, '2026-01-01T00:00:00+00:00', 'user', 'text', 'en', ?, 'recorded')",
            [(many, f"Line {index}.") for index in range(1200)],
        )
    snapshot = data.export_snapshot()
    assert len(cast(list[int], snapshot["recorded_turn_ids"])) >= 1200
    data.restore_snapshot(snapshot)
    assert set(_user_states(tmp_path, many).values()) == {"recorded"}
    assert len(_user_states(tmp_path, many)) == 1200


@pytest.mark.parametrize("order", _ORDERS)
@pytest.mark.parametrize("plan", ["abrcr", "abrrc"], ids=["delayed", "asymmetric"])
def test_r17_legacy_cohort_keeps_unowned_rows_and_one_row_per_turn(
    tmp_path: Path, plan: str, order: str
) -> None:
    """R17 P2 #5: whatever order three identical R10 turns replay in, across an
    export/restore and repeated replays, the rows nobody provably owns keep their
    ids and no owner, and the inbox ends with one row per turn."""
    data = DataSovereignty(tmp_path)
    sid, turns, rows = _r10_cohort(data, plan)
    first, *rest = order
    _replay_legacy(data.model, sid, turns[first])
    data.restore_snapshot(data.export_snapshot())
    for name in rest:
        _replay_legacy(data.model, sid, turns[name])
    for name in order:
        _replay_legacy(data.model, sid, turns[name])
    notes = _notes(tmp_path, sid)
    assert notes[:2] == [(rows[0], None), (rows[1], None)]
    assert len(notes) == 3
    assert set(_user_states(tmp_path, sid).values()) == {"recorded"}
    if plan == "abrrc":
        assert notes[2][1] == f"http-turn:{sid}:{turns['c']}"


@pytest.mark.parametrize("order", ["ab", "ba"])
def test_r17_two_turn_cohorts_adopt_only_a_provable_row(tmp_path: Path, order: str) -> None:
    """A row written between the first turn and the second can only be the first's;
    one written after both stays unowned while each turn still ends with a row."""
    data = DataSovereignty(tmp_path / "forced")
    sid, turns, [row] = _r10_cohort(data, "arb")
    for name in order:
        _replay_legacy(data.model, sid, turns[name])
    notes = _notes(data.data_dir, sid)
    assert notes[0] == (row, f"http-turn:{sid}:{turns['a']}")
    assert notes[1:] == [(notes[1][0], f"http-turn:{sid}:{turns['b']}")]

    data = DataSovereignty(tmp_path / "late")
    sid, turns, [row] = _r10_cohort(data, "abr")
    for name in order:
        _replay_legacy(data.model, sid, turns[name])
    notes = _notes(data.data_dir, sid)
    assert notes[0] == (row, None)
    assert [key for _, key in notes[1:]] == [f"http-turn:{sid}:{turns[order[0]]}"]
    assert set(_user_states(data.data_dir, sid).values()) == {"recorded"}
    snapshot = data.export_snapshot()
    assert snapshot["ambiguous_observations"] == [row]
    assert snapshot["ambiguous_observation_turns"] == [turns[order[1]]]
    data.restore_snapshot(snapshot)
    restored = data.export_snapshot()
    assert restored["ambiguous_observations"] == [row]
    assert restored["ambiguous_observation_turns"] == [turns[order[1]]]


@pytest.mark.parametrize("roundtrip", [False, True], ids=["in-place", "restored"])
@pytest.mark.parametrize("linked", [True, False], ids=["r18-voice", "r17-voice"])
def test_r17_legacy_http_retry_never_takes_a_live_mic_row(
    tmp_path: Path, linked: bool, roundtrip: bool
) -> None:
    """R17 P2 #4: an R10 HTTP turn whose write failed, then the same words spoken on
    the live mic; the HTTP retry writes its own row and the voice row stays unkeyed."""
    data = DataSovereignty(tmp_path)
    sid = data.store.create_session()
    http = data.store.add_turn(sid, "user", "text", "en", _PORTO, client_turn_id="http/first")
    voice = data.store.add_turn(sid, "user", "voice", "en", _PORTO, pending_observation=True)
    voice_row = data.model.add_observation(
        _PORTO, session_id=sid, language="en", source_turn_id=voice
    )
    assert voice_row is not None
    with closing(_owner_db(tmp_path)) as connection, connection:
        assert [
            (int(row[0]), int(row[1]))
            for row in connection.execute(
                "SELECT observation_id, turn_id FROM observation_sources"
            ).fetchall()
        ] == [(voice_row, voice)]
        if not linked:
            connection.execute("DELETE FROM observation_sources")
    if roundtrip:
        data.restore_snapshot(data.export_snapshot())
    _replay_legacy(data.model, sid, http)
    notes = _notes(tmp_path, sid)
    assert notes == [(voice_row, None), (notes[1][0], f"http-turn:{sid}:{http}")]
    assert _user_states(tmp_path, sid) == {http: "recorded", voice: "recorded"}


def test_r17_prune_keeps_a_row_a_legacy_turn_may_still_settle(tmp_path: Path) -> None:
    """A processed unowned row outlives retention while a legacy turn of its words is
    unresolved; keyed rows and rows with no such turn are pruned."""
    data = DataSovereignty(tmp_path)
    sid, turns, [row] = _r10_cohort(data, "ar")
    other = data.store.create_session()
    pruned = [
        data.model.add_observation("Unrelated words.", session_id=other, language="en"),
        data.model.add_observation(
            "Keyed words.", session_id=other, language="en", client_turn_id="keyed"
        ),
    ]
    with closing(_owner_db(tmp_path)) as connection, connection:
        connection.execute("UPDATE observation_inbox SET processed_at = '2000-01-01T00:00:00+00:00'")
    assert data.model.prune_processed_observations(older_than_days=1) == len(pruned)
    assert _notes(tmp_path, sid) == [(row, None)]
    assert _notes(tmp_path, other) == []
    assert _replay_legacy(data.model, sid, turns["a"]) == row
    assert _notes(tmp_path, sid) == [(row, f"http-turn:{sid}:{turns['a']}")]


def test_r17_transport_keys_match_across_live_drain_and_locked_export(tmp_path: Path) -> None:
    """Each transport's observation key is the same literal from the drain and from
    an export that has to materialize the rows while a writer holds the lock."""
    data = DataSovereignty(tmp_path)
    store, model = data.store, data.model
    sid = store.create_session()
    _, http, _, _ = store.accept_http_turn(
        sid, "HTTP words.", "en", submission_id="http/internal",
        expected_generation=store.transcript_generation(),
    )
    live = store.add_turn(sid, "user", "voice", "en", "Live words.", pending_observation=True)
    rtc = store.add_turn(sid, "user", "text", "en", "RTC words.", client_turn_id="webrtc-text:z")
    recording = store.add_turn(
        sid, "user", "voice", "en", "Recording words.", client_turn_id="recording",
        pending_observation=True,
    )
    assert http.turn_id is not None
    expected = [
        ("HTTP words.", f"http-turn:{sid}:{http.turn_id}"),
        ("Live words.", None),
        ("RTC words.", "webrtc-text:z"),
        ("Recording words.", "recording"),
    ]
    lock = _owner_db(tmp_path)
    try:
        lock.execute("BEGIN IMMEDIATE")
        locked = data.export_snapshot()
    finally:
        lock.rollback()
        lock.close()
    assert _exported_notes(locked, sid) == expected
    observations = {
        cast(int, row["id"]): row
        for row in cast(Mapping[str, list[Mapping[str, object]]], locked["tables"])["observation_inbox"]
    }
    links = {
        int(observation): turn
        for observation, turn in cast(dict[str, int], locked["observation_source_turns"]).items()
    }
    assert sorted(links.values()) == [http.turn_id, live, rtc, recording]
    assert all(observations[observation]["session_id"] == sid for observation in links)
    with closing(_owner_db(tmp_path)) as connection:
        assert connection.execute("SELECT COUNT(*) FROM observation_inbox").fetchone()[0] == 0
    model.drain_pending_turn_observations()
    with closing(_owner_db(tmp_path)) as connection:
        drained = [
            (row["text"], row["client_turn_id"])
            for row in connection.execute(
                "SELECT text, client_turn_id FROM observation_inbox ORDER BY id"
            )
        ]
    assert drained == expected


def test_r17_a_stale_earlier_voice_commit_retries_the_followup(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    """When the earlier live-mic answer loses its claim once, the HTTP follow-up
    retries and returns its own answer, one answer per turn."""
    from fastapi.testclient import TestClient

    from tests.conftest import (
        _reset_app_singletons,  # pyright: ignore[reportPrivateUsage]
    )
    from tests.utils.type_contracts import HttpTestClient
    from therapy.memory.store import StaleVoiceIntakeClaimError
    from therapy.server import app as server_app

    del data_dir
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    _reset_app_singletons()
    with TestClient(server_app.app) as raw:
        client = cast(HttpTestClient, raw)
        service = server_app._text_turn_service()  # pyright: ignore[reportPrivateUsage]
        sid = service.store.create_session()
        voice = service.store.add_turn(
            sid, "user", "voice", "en", "Earlier live words.", pending_observation=True
        )
        original = service.store.commit_answer
        failures: list[int] = []

        def lose_the_claim_once(session: str, turn_id: int, *args: Any, **kwargs: Any) -> Any:
            if turn_id == voice and not failures:
                failures.append(turn_id)
                raise StaleVoiceIntakeClaimError("earlier voice writer changed")
            return original(session, turn_id, *args, **kwargs)

        monkeypatch.setattr(service.store, "commit_answer", lose_the_claim_once)
        reply = client.post(
            "/api/turn",
            json={"text": "Did you hear me?", "language": "en", "session_id": sid, "client_turn_id": "next"},
        )
        assert reply.status_code == 200, reply.text
        assert str(reply.json()["reply"]).strip()
        tables = cast(
            Mapping[str, list[Mapping[str, object]]], client.get("/api/data/export").json()["tables"]
        )
    _reset_app_singletons()
    answers = [row for row in tables["turns"] if row["role"] == "assistant" and row["session_id"] == sid]
    follow = next(
        row["id"] for row in tables["turns"]
        if row["role"] == "user" and row["session_id"] == sid and row["id"] != voice
    )
    assert failures == [voice]
    assert sorted(cast(int, row["answers_turn_id"]) for row in answers) == sorted([voice, cast(int, follow)])
    assert answers[-1]["id"] == reply.json()["answer_id"]


def _r14_purge_event(
    data: DataSovereignty, rule: str, *, created_at: str = "2099-01-01T00:00:00+00:00",
) -> None:
    # R14 left only the event after rule removal, without updating the seal.
    with closing(_owner_db(data.data_dir)) as connection, connection:
        connection.execute(
            "INSERT INTO privacy_purge_events (boundary_digest, graph_claims_removed, "
            "inbox_rows_removed, summaries_removed, research_documents_removed, created_at) "
            "VALUES (?, 0, 0, 0, 0, ?)",
            (data.model.digest(f"boundary:{rule.strip()}"), created_at),
        )


@pytest.mark.parametrize(
    ("rule", "key_available", "repaired_state"),
    [
        ("remembered", True, "recorded"),
        ("member", True, "recorded"),
        ("my remembered words", True, "purge_unresolved"),
        ("Zebra", True, "pending"),
        ("Zebra", False, "recorded"),
    ],
    ids=["word", "substring", "phrase", "unrelated", "missing-key"],
)
def test_r14_purge_since_seal_keeps_pending_voice_out_of_memory(
    tmp_path: Path, rule: str, key_available: bool, repaired_state: str,
) -> None:
    from therapy.knowledge.schema import TOMBSTONE_KEY_FILE

    data = DataSovereignty(tmp_path)
    sid = data.store.create_session()
    words = "These are my remembered words."
    turn = data.store.add_turn(sid, "user", "voice", "en", words, pending_observation=True)
    assert _seal_row(tmp_path) == (OBSERVATION_SEAL_VERSION, "original", 0)
    assert _user_states(tmp_path, sid) == {turn: "pending"}
    assert _notes(tmp_path, sid) == []

    _r14_purge_event(data, rule)
    if not key_available:
        (tmp_path / TOMBSTONE_KEY_FILE).unlink()

    reopened = DataSovereignty(tmp_path)
    assert _user_states(tmp_path, sid) == {turn: repaired_state}
    assert _seal_row(tmp_path) == (OBSERVATION_SEAL_VERSION, "original", 1)
    archive = reopened.export_snapshot()
    delivered = repaired_state == "pending"
    assert _exported_notes(archive, sid) == ([(words, None)] if delivered else [])
    assert _user_states(tmp_path, sid) == {turn: "recorded" if delivered else repaired_state}
    assert archive.get("unresolved_purge_turn_ids") == (
        [turn] if repaired_state == "purge_unresolved" else None
    )


def test_startup_delivers_completed_members_pending_voice(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi.testclient import TestClient

    from tests.conftest import (
        _reset_app_singletons,  # pyright: ignore[reportPrivateUsage]
    )
    from tests.utils.accounts_mode import accounts_required
    from therapy.accounts.catalog import catalog_for
    from therapy.server import app as server_app

    catalog = catalog_for(data_dir)
    invite, _ = catalog.create_invitation(ttl_seconds=3600)
    member = catalog.sign_in_with_provider("https://issuer.test", "memory-member", None, invitation=invite)
    member_root = catalog.account_root(member)
    assert member_root is not None
    outstanding: list[tuple[Path, str, int, str]] = []
    for label, root in [("owner", data_dir), ("member", member_root)]:
        data = DataSovereignty(root)
        sid = data.store.create_session()
        words = f"My {label} recording."
        tid = data.store.add_turn(
            sid, "user", "voice", "en", words, client_turn_id="my-recording",
            pending_observation=True,
        )
        data.store.commit_answer(sid, tid, "voice", "en", "I heard you.")
        assert _user_states(root, sid) == {tid: "pending"}
        assert _notes(root, sid) == []
        outstanding.append((root, sid, tid, words))
        data.store.invalidate_connections()
        data.model.invalidate_connections()

    _reset_app_singletons()
    with accounts_required(monkeypatch), TestClient(server_app.app):
        for root, sid, tid, words in outstanding:
            assert _user_states(root, sid) == {tid: "recorded"}
            with closing(_owner_db(root)) as connection:
                assert [tuple(row) for row in connection.execute(
                    "SELECT text, client_turn_id FROM observation_inbox WHERE session_id = ?", (sid,)
                )] == [(words, "my-recording")]
    _reset_app_singletons()


@pytest.mark.parametrize("field", ["text", "language", "client_turn_id"])
def test_restore_refuses_a_contradictory_source_link(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch, field: str
) -> None:
    import json

    from fastapi.testclient import TestClient

    from tests.conftest import (
        _reset_app_singletons,  # pyright: ignore[reportPrivateUsage]
    )
    from tests.utils.type_contracts import HttpTestClient
    from therapy.server import app as server_app

    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    _reset_app_singletons()
    data = DataSovereignty(data_dir)
    sid, turns, _ = _r10_cohort(data, "ab")
    assert _replay_legacy(data.model, sid, turns["a"]) is not None
    data.store.end_session(sid, summary="done")
    archive = data.export_snapshot()
    [observation] = cast(dict[str, list[dict[str, object]]], archive["tables"])["observation_inbox"]
    observation["client_turn_id"] = f"http-turn:{sid}:{turns['b']}"
    observation[field] = {
        "text": "I sail a boat.",
        "language": "pt",
        "client_turn_id": f"http-turn:{sid}:{turns['a']}",
    }[field]
    archive["observation_source_turns"] = {str(observation["id"]): turns["b"]}
    generation = data.store.transcript_generation()

    with TestClient(server_app.app) as raw:
        client = cast(HttpTestClient, raw)
        before = cast(dict[str, object], client.get("/api/data/export").json())
        response = client.post(
            "/api/data/restore",
            files={"file": ("archive.json", json.dumps(archive).encode(), "application/json")},
        )
        assert response.status_code == 422, response.text
        after = cast(dict[str, object], client.get("/api/data/export").json())
        assert data.store.transcript_generation() == generation
        assert after["tables"] == before["tables"]
        assert after["observation_source_turns"] == before["observation_source_turns"]


def test_legacy_replay_discards_a_stale_source_link_and_records_the_missing_fact(tmp_path: Path) -> None:
    data = DataSovereignty(tmp_path)
    sid = data.store.create_session()
    apples = data.store.add_turn(sid, "user", "text", "en", "I grow apples.", client_turn_id="apple")
    boat = data.store.add_turn(sid, "user", "text", "en", "I sail a boat.", client_turn_id="boat")
    row = _replay_legacy(data.model, sid, apples, "I grow apples.")
    assert row is not None
    with closing(_owner_db(tmp_path)) as connection, connection:
        connection.execute(
            "UPDATE observation_sources SET turn_id = ? WHERE observation_id = ?", (boat, row),
        )
    replay = _replay_legacy(data.model, sid, boat, "I sail a boat.")
    assert replay is not None
    assert replay != row
    snapshot = data.export_snapshot()
    assert snapshot["observation_source_turns"] == {str(replay): boat}
    assert _exported_notes(snapshot, sid) == [
        ("I grow apples.", f"http-turn:{sid}:{apples}"),
        ("I sail a boat.", f"http-turn:{sid}:{boat}"),
    ]


@pytest.mark.parametrize("plan", ["arbr", "arbcr"], ids=["r17-pruned-key", "r18-pruned-adoption"])
def test_retention_does_not_make_a_settled_turn_compete_for_unowned_rows(
    tmp_path: Path, plan: str
) -> None:
    data = DataSovereignty(tmp_path)
    sid, turns, [first, remaining] = _r10_cohort(data, plan)
    if plan == "arbr":
        # R17 kept the key on the adopted row and marked the turn recorded.
        with closing(_owner_db(tmp_path)) as connection, connection:
            connection.execute(
                "UPDATE observation_inbox SET client_turn_id = ? WHERE id = ?",
                (f"http-turn:{sid}:{turns['a']}", first),
            )
            connection.execute("UPDATE turns SET observation_state = 'recorded' WHERE id = ?", (turns["a"],))
    else:
        assert _replay_legacy(data.model, sid, turns["a"]) == first
    assert _notes(tmp_path, sid) == [(first, f"http-turn:{sid}:{turns['a']}"), (remaining, None)]

    with closing(_owner_db(tmp_path)) as connection, connection:
        connection.execute(
            "UPDATE observation_inbox SET processed_at = '2001-01-01T00:00:00+00:00' WHERE id = ?",
            (first,),
        )
    assert data.model.prune_processed_observations() == 1
    for name in plan.replace("r", "")[1:]:
        _replay_legacy(data.model, sid, turns[name])
    notes = _notes(tmp_path, sid)
    if plan == "arbr":
        assert notes == [(remaining, f"http-turn:{sid}:{turns['b']}")]
    else:
        assert notes[0] == (remaining, None)
        assert len(notes) == 2
    assert set(_user_states(tmp_path, sid).values()) == {"recorded"}


def _r10_four_turn_history(
    data: DataSovereignty, original_writers: str,
) -> tuple[str, dict[str, int], list[int]]:
    import time

    sid = data.store.create_session()
    turns: dict[str, int] = {}
    submitted: dict[str, str] = {}
    original: list[int] = []
    for name in "abcd":
        time.sleep(0.002)
        submitted[name] = _PORTO
        turns[name] = data.store.add_turn(
            sid, "user", "text", "en", submitted[name], client_turn_id=f"http/{name}",
        )
        data.store.commit_answer(sid, turns[name], "text", "en", "Noted.")
        if name in "bd":
            # Either earlier identical message could have supplied each legacy write.
            writer = original_writers[len(original)]
            row = data.model.add_observation(submitted[writer], session_id=sid, language="en")
            assert row is not None
            original.append(row)

    return sid, turns, original


@pytest.mark.parametrize("original_writers", ["ac", "bd"])
def test_four_legacy_turns_keep_ambiguous_rows_unkeyed_in_every_replay_order(
    tmp_path: Path, original_writers: str
) -> None:
    from itertools import permutations

    data = DataSovereignty(tmp_path)
    sid, turns, original = _r10_four_turn_history(data, original_writers)
    seed = data.export_snapshot()
    expected = [(row, None) for row in original]
    for order in permutations("abcd"):
        data.restore_snapshot(seed)
        for index, name in enumerate(order):
            _replay_legacy(data.model, sid, turns[name])
            if index == 0:
                data.restore_snapshot(data.export_snapshot())
        notes = _notes(tmp_path, sid)
        assert notes[:2] == expected, order
        assert len(notes) == 4, order
        assert set(_user_states(tmp_path, sid).values()) == {"recorded"}, order


@pytest.mark.parametrize(
    ("words", "rule", "delivered"),
    [
        (
            'Before I left, she said, "The spare key is on the small shelf beside '
            'the blue lamp in the upstairs hallway."',
            '  "THE SPARE KEY IS ON THE SMALL SHELF BESIDE THE BLUE LAMP IN THE UPSTAIRS HALLWAY."  ',
            False,
        ),
        ("我今天买了茶和咖啡。", "茶", False),
        ("I re-signed the lease last week.", "resigned", True),
        ("x " * 700 + "Straße?! beside the window.", "STRASSE?! BESIDE THE WIN", False),
    ],
    ids=["quoted-sentence", "cjk-character", "hyphenated-control", "late-casefolded-match"],
)
def test_r14_removed_boundary_matches_literal_recording_in_export(
    tmp_path: Path, words: str, rule: str, delivered: bool,
) -> None:
    data = DataSovereignty(tmp_path)
    sid = data.store.create_session()
    turn = data.store.add_turn(
        sid, "user", "voice", "en", words, client_turn_id="recording",
        pending_observation=True,
    )
    assert _user_states(tmp_path, sid) == {turn: "pending"}
    assert _notes(tmp_path, sid) == []
    _r14_purge_event(data, rule)
    assert data.model.never_store_topics() == []
    data.store.invalidate_connections()
    data.model.invalidate_connections()

    snapshot = DataSovereignty(tmp_path).export_snapshot()
    tables = cast(Mapping[str, list[object]], snapshot["tables"])
    assert len(tables["observation_inbox"]) == int(delivered)
    assert _exported_notes(snapshot, sid) == ([(words, "recording")] if delivered else [])


def test_cli_export_retries_stale_seal_and_round_trips_pending_observation(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    import json

    from therapy.memory.__main__ import main

    data = DataSovereignty(data_dir)
    sid = data.store.create_session()
    words = "I bought a new cello."
    turn = data.store.add_turn(sid, "user", "voice", "en", words, pending_observation=True)
    data.store.commit_answer(sid, turn, "voice", "en", "Thanks.")
    output = data_dir / "owner-export.json"
    export = DataSovereignty.export_snapshot

    def export_during_older_purge(service: DataSovereignty) -> dict[str, object]:
        _r14_purge_event(service, "Zebra")
        with closing(_owner_db(data_dir)) as writer:
            writer.execute("BEGIN IMMEDIATE")
            return export(service)

    with monkeypatch.context() as patch:
        patch.setattr(DataSovereignty, "export_snapshot", export_during_older_purge)
        assert main(["export", "--output", str(output)]) != 0
    assert "retry" in capsys.readouterr().err.casefold()
    assert not output.exists()
    assert _user_states(data_dir, sid) == {turn: "pending"}

    assert main(["export", "--output", str(output)]) == 0
    snapshot = cast(Mapping[str, object], json.loads(output.read_text(encoding="utf-8")))
    assert snapshot["observation_seal_version"] == 2
    assert _exported_notes(snapshot, sid) == [(words, None)]
    assert main(["restore", "--input", str(output), "--yes"]) == 0
    assert _exported_notes(DataSovereignty(data_dir).export_snapshot(), sid) == [(words, None)]


def test_http_export_retries_when_the_seal_goes_stale_after_the_repair_check(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fastapi.testclient import TestClient

    from tests.conftest import (
        _reset_app_singletons,  # pyright: ignore[reportPrivateUsage]
    )
    from tests.utils.type_contracts import HttpTestClient
    from therapy.server import app as server_app

    _reset_app_singletons()
    data = DataSovereignty(data_dir)
    try:
        with TestClient(server_app.app) as raw:
            client = cast(HttpTestClient, raw)
            assert client.get("/api/data/export").status_code == 200

            sid = data.store.create_session()
            words = "I bought a cello."
            turn = data.store.add_turn(sid, "user", "voice", "en", words, pending_observation=True)
            repair = DataSovereignty._repair_observation_seal  # pyright: ignore[reportPrivateUsage]
            with closing(sqlite3.connect(data.db_path, check_same_thread=False)) as writer:
                def purge_after_check(service: DataSovereignty) -> None:
                    repair(service)
                    _r14_purge_event(service, "Zebra")
                    writer.execute("BEGIN IMMEDIATE")

                with monkeypatch.context() as patch:
                    patch.setattr(DataSovereignty, "_repair_observation_seal", purge_after_check)
                    failed = client.get("/api/data/export")
                    assert failed.status_code == 503
                    assert "retry" in failed.text.casefold()
            assert _user_states(data_dir, sid) == {turn: "pending"}
            retried = client.get("/api/data/export")
            assert retried.status_code == 200
            assert _exported_notes(cast(Mapping[str, object], retried.json()), sid) == [(words, None)]
    finally:
        _reset_app_singletons()


def test_restore_refuses_an_incomplete_unsealed_export_after_an_unrelated_purge(
    tmp_path: Path,
) -> None:
    data = DataSovereignty(tmp_path)
    _purge(data.model, "Zebra")
    sid = data.store.create_session()
    words = "I bought a new cello."
    turn = data.store.add_turn(sid, "user", "voice", "en", words, pending_observation=True)
    snapshot = data.export_snapshot()
    assert _exported_notes(snapshot, sid) == [(words, None)]
    snapshot.pop("observation_seal_version")
    snapshot["recorded_turn_ids"] = []
    snapshot["observation_source_turns"] = {}
    cast(dict[str, object], snapshot["tables"])["observation_inbox"] = []
    generation = data.store.transcript_generation()

    with pytest.raises(ValueError, match="export.*again"):
        data.restore_snapshot(snapshot)
    assert data.store.transcript_generation() == generation
    assert _user_states(tmp_path, sid) == {turn: "recorded"}
    assert _exported_notes(data.export_snapshot(), sid) == [(words, None)]


@pytest.mark.parametrize("original_writers", ["ac", "bd"])
def test_r18_keyed_retry_cannot_prove_another_legacy_turn_owned_an_earlier_row(
    tmp_path: Path, original_writers: str,
) -> None:
    data = DataSovereignty(tmp_path)
    sid, turns, original = _r10_four_turn_history(data, original_writers)

    # R18 left both older rows unkeyed and linked its new row to A.
    a = turns["a"]
    keyed = f"http-turn:{sid}:{a}"
    retry = data.model.add_observation(_PORTO, session_id=sid, language="en", client_turn_id=keyed)
    assert retry is not None
    with closing(_owner_db(tmp_path)) as connection, connection:
        connection.execute("UPDATE turns SET observation_state = 'recorded' WHERE id = ?", (a,))
        connection.execute(
            "INSERT INTO observation_sources (observation_id, turn_id) VALUES (?, ?)", (retry, a),
        )
    expected = [(row, None) for row in original]
    assert _notes(tmp_path, sid) == [*expected, (retry, keyed)]

    for name in "bcd":
        _replay_legacy(data.model, sid, turns[name])
        assert _notes(tmp_path, sid)[:2] == expected
    assert len(_notes(tmp_path, sid)) == 4
    assert set(_user_states(tmp_path, sid).values()) == {"recorded"}
    links = cast(dict[str, int], data.export_snapshot()["observation_source_turns"])
    assert links[str(retry)] == a
    assert all(str(row) not in links for row in original)


def test_legacy_retry_adopts_new_observation_after_ambiguous_rows_expire(tmp_path: Path) -> None:
    data = DataSovereignty(tmp_path)
    sid, turns, original = _r10_cohort(data, "abrr")
    for name in "ab":
        _replay_legacy(data.model, sid, turns[name])
    assert _notes(tmp_path, sid) == [(row, None) for row in original]
    assert data.export_snapshot()["ambiguous_observation_turns"] == list(turns.values())

    with closing(_owner_db(tmp_path)) as connection, connection:
        connection.execute("UPDATE observation_inbox SET processed_at = '2001-01-01T00:00:00+00:00'")
    assert data.model.prune_processed_observations() == 2
    assert _notes(tmp_path, sid) == []

    turn = data.store.add_turn(sid, "user", "text", "en", _PORTO, client_turn_id="http/c")
    data.store.commit_answer(sid, turn, "text", "en", "Noted.")
    row = data.model.add_observation(_PORTO, session_id=sid, language="en")
    assert row == original[-1] + 1
    assert _replay_legacy(data.model, sid, turn) == row
    assert _notes(tmp_path, sid) == [(row, f"http-turn:{sid}:{turn}")]
    assert data.export_snapshot()["observation_source_turns"] == {str(row): turn}


def _pending_recording(data: DataSovereignty, sid: str, words: str, *, audio: bytes | None = None) -> int:
    turn = data.store.add_turn(sid, "user", "voice", "en", words, audio=audio, pending_observation=True)
    data.store.commit_answer(sid, turn, "voice", "en", "Thanks.")
    return turn


@pytest.mark.parametrize("missing", ["linked-twin", "unlinked-twins", "older-purge"])
def test_http_restore_rejects_unsealed_archive_without_distinct_current_evidence(
    data_dir: Path, missing: str,
) -> None:
    import json
    import time

    from fastapi.testclient import TestClient

    from tests.conftest import (
        _reset_app_singletons,  # pyright: ignore[reportPrivateUsage]
    )
    from tests.utils.type_contracts import HttpTestClient
    from therapy.server import app as server_app

    data = DataSovereignty(data_dir)
    if missing == "older-purge":
        _purge(data.model, "violin")
        time.sleep(0.002)
    sid = data.store.create_session()
    words = "I started playing the violin today."
    first = _pending_recording(data, sid, words)
    if missing != "older-purge":
        _pending_recording(data, sid, words)
        if missing == "unlinked-twins":
            _pending_recording(data, sid, words)
    _r14_purge_event(data, "Zebra")
    _reset_app_singletons()
    try:
        with TestClient(server_app.app) as raw:
            client = cast(HttpTestClient, raw)
            response = client.get("/api/data/export")
            assert response.status_code == 200
            backup = cast(dict[str, object], response.json())
            before = _exported_notes(backup, sid)
            expected_count = {"linked-twin": 2, "unlinked-twins": 3, "older-purge": 1}[missing]
            assert before == [(words, None)] * expected_count
            generation = data.store.transcript_generation()
            backup.pop("observation_seal_version")
            backup["recorded_turn_ids"] = [first] if missing == "linked-twin" else []
            tables = cast(dict[str, list[dict[str, object]]], backup["tables"])
            rows = tables["observation_inbox"]
            if missing == "older-purge":
                for event in tables["privacy_purge_events"]:
                    event.pop("withdrawn_at", None)
            tables["observation_inbox"] = rows[:1] if missing != "older-purge" else []
            backup["observation_source_turns"] = (
                {str(rows[0]["id"]): first} if missing == "linked-twin" else {}
            )
            rejected = client.post(
                "/api/data/restore",
                files={"file": ("backup.json", json.dumps(backup).encode("utf-8"), "application/json")},
            )
            assert rejected.status_code == 422
            assert data.store.transcript_generation() == generation
            after = client.get("/api/data/export")
            assert after.status_code == 200
            assert cast(dict[str, object], after.json())["observation_source_turns"] == (
                cast(dict[str, object], response.json())["observation_source_turns"]
            )
            assert _exported_notes(cast(dict[str, object], after.json()), sid) == before
    finally:
        _reset_app_singletons()


@pytest.mark.parametrize("original_writers", ["ac", "bd"])
def test_pruned_r18_retry_keeps_earlier_same_text_observations_unassigned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, original_writers: str,
) -> None:
    from therapy.knowledge import user_model

    data = DataSovereignty(tmp_path)
    sid, turns, original = _r10_four_turn_history(data, original_writers)
    a = turns["a"]
    key = f"http-turn:{sid}:{a}"
    retry = data.model.add_observation(_PORTO, session_id=sid, language="en", client_turn_id=key)
    assert retry is not None
    with closing(_owner_db(tmp_path)) as connection, connection:
        connection.execute("UPDATE turns SET observation_state = 'recorded' WHERE id = ?", (a,))
        connection.execute(
            "INSERT INTO observation_sources (observation_id, turn_id) VALUES (?, ?)", (retry, a),
        )
    expected = [(row, None) for row in original]
    assert _notes(tmp_path, sid) == [*expected, (retry, key)]
    with monkeypatch.context() as patch:
        patch.setattr(user_model, "_utc_now", lambda: "2001-01-01T00:00:00+00:00")
        data.model.mark_observations_processed([*original, retry])
    assert data.model.prune_processed_observations() == 1
    assert _notes(tmp_path, sid) == expected

    data.restore_snapshot(data.export_snapshot())
    for name in "bcd":
        _replay_legacy(data.model, sid, turns[name])
        assert _notes(tmp_path, sid)[:2] == expected
    assert set(_user_states(tmp_path, sid).values()) == {"recorded"}
    links = cast(dict[str, int], data.export_snapshot()["observation_source_turns"])
    assert all(str(row) not in links for row in original)


def test_cold_cli_export_reports_sqlite_contention(
    data_dir: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    import json
    import time

    from therapy.memory.__main__ import main

    data = DataSovereignty(data_dir)
    sid = data.store.create_session()
    words = "I walk along the river."
    _pending_recording(data, sid, words)
    _r14_purge_event(data, "Zebra")
    path = data_dir / "owner-backup.json"
    with closing(_owner_db(data_dir)) as writer:
        writer.execute("BEGIN IMMEDIATE")
        started = time.monotonic()
        assert main(["export", "--output", str(path)]) != 0
        assert time.monotonic() - started < 8
    error = capsys.readouterr().err
    assert "retry" in error.casefold()
    assert "Traceback" not in error
    assert not path.exists()
    assert main(["export", "--output", str(path)]) == 0
    assert _exported_notes(cast(dict[str, object], json.loads(path.read_bytes())), sid) == [(words, None)]


@pytest.mark.parametrize("normal_services", [False, True], ids=["deterministic", "normal"])
def test_first_http_export_reports_sqlite_contention(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch, normal_services: bool,
) -> None:
    import time

    from fastapi.testclient import TestClient

    from tests.conftest import (
        _reset_app_singletons,  # pyright: ignore[reportPrivateUsage]
    )
    from tests.utils.type_contracts import HttpTestClient
    from therapy.server import app as server_app

    _reset_app_singletons()
    try:
        with TestClient(server_app.app, raise_server_exceptions=False) as raw:
            client = cast(HttpTestClient, raw)
            if normal_services:
                monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)
            data = DataSovereignty(data_dir)
            sid = data.store.create_session()
            words = "I walk along the river."
            _pending_recording(data, sid, words)
            _r14_purge_event(data, "Zebra")
            with closing(_owner_db(data_dir)) as writer:
                writer.execute("BEGIN IMMEDIATE")
                started = time.monotonic()
                busy = client.get("/api/data/export")
                assert busy.status_code == 503
                assert "retry" in busy.text.casefold()
                assert time.monotonic() - started < 8
            exported = client.get("/api/data/export")
            assert exported.status_code == 200
            assert _exported_notes(cast(dict[str, object], exported.json()), sid) == [(words, None)]
    finally:
        _reset_app_singletons()


def test_cold_export_keeps_real_sqlite_error_distinct(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fastapi.testclient import TestClient

    from tests.conftest import (
        _reset_app_singletons,  # pyright: ignore[reportPrivateUsage]
    )
    from tests.utils.type_contracts import HttpTestClient
    from therapy import control_format
    from therapy.control_format import ControlFormatError
    from therapy.data import export_database_access
    from therapy.database import database_path
    from therapy.memory import __main__ as memory_cli
    from therapy.server import app as server_app

    invalid = data_dir / "invalid"
    invalid.mkdir()
    database_path(invalid).write_bytes(b"not a SQLite database" * 32)

    _reset_app_singletons()
    try:
        with TestClient(server_app.app, raise_server_exceptions=False) as raw:
            client = cast(HttpTestClient, raw)
            with monkeypatch.context() as patch:
                patch.setenv("THERAPY_DATA_DIR", str(invalid))
                output = invalid / "backup.json"
                cli = _run_memory_export(output)
                assert cli.returncode == 1
                assert "Unreadable data control format migration record" in cli.stderr
                assert "retry" not in cli.stderr.casefold()
                assert not output.exists()

                response = client.get("/api/data/export")
                assert response.status_code == 500
                assert "retry" not in response.text.casefold()
                with export_database_access(), pytest.raises(
                    ControlFormatError, match="Unreadable data control format"
                ):
                    DataSovereignty(invalid).export_json()

                def _zero_format(_directory: Path) -> int:
                    return 0

                patch.setattr(control_format, "_database_format", _zero_format)
                with pytest.raises(sqlite3.DatabaseError, match="file is not a database"):
                    memory_cli.main(["export", "--output", str(output)])
                with export_database_access(), pytest.raises(
                    sqlite3.DatabaseError, match="file is not a database"
                ):
                    DataSovereignty(invalid).export_json()
                response = client.get("/api/data/export")
                assert response.status_code == 500
                assert "retry" not in response.text.casefold()
    finally:
        _reset_app_singletons()


def _reopen_purge_replay(data: DataSovereignty, turn: int) -> None:
    # Replay the new event against a pending turn whose older seal predates it.
    with closing(_owner_db(data.data_dir)) as connection, connection:
        connection.execute("UPDATE observation_seal SET max_purge_id = 0")
        connection.execute("UPDATE turns SET observation_state = 'pending' WHERE id = ?", (turn,))


@pytest.mark.parametrize(
    ("rule", "words", "literal_match"),
    [
        ("blue  bird", "We saw a blue bird today.", False),
        ("blue bird", "We saw a blue\tbird today.", False),
        ("blue  bird", "We saw a blue  bird today.", True),
        ("blue\tbird", "We saw a blue\tbird today.", True),
    ],
)
def test_new_purge_events_replay_literal_whitespace(
    tmp_path: Path, rule: str, words: str, literal_match: bool,
) -> None:
    data = DataSovereignty(tmp_path)
    sid = data.store.create_session()
    turn = _pending_recording(data, sid, words)
    _purge(data.model, rule)
    _reopen_purge_replay(data, turn)
    archive = data.export_snapshot()
    assert "unresolved_purge_turn_ids" not in archive
    assert _exported_notes(archive, sid) == ([] if literal_match else [(words, None)])


@pytest.mark.parametrize(
    ("rule", "words"),
    [
        ("blue  bird", "We saw a blue bird today."),
        ("blue bird", "We saw a blue\tbird today."),
        ("blue bird", "We saw a blue bird today."),
    ],
    ids=["double-space-rule", "tab-in-recording", "possible-exact-match"],
)
def test_legacy_purge_whitespace_preserves_unresolved_recording_in_backup(
    tmp_path: Path, rule: str, words: str,
) -> None:
    data = DataSovereignty(tmp_path)
    sid = data.store.create_session()
    turn = _pending_recording(data, sid, words)
    _r14_purge_event(data, rule)
    for _ in range(2):
        data.model.drain_pending_turn_observations()
        data.model.add_observation(words, session_id=sid, language="en", source_turn_id=turn)
        archive = data.export_snapshot()
        assert archive["unresolved_purge_turn_ids"] == [turn]
        assert "whitespace" in str(archive["observation_warning"]).casefold()
        assert turn not in cast(list[int], archive["recorded_turn_ids"])
        assert _exported_notes(archive, sid) == []
        tables = cast(dict[str, list[dict[str, object]]], archive["tables"])
        assert [(row["id"], row["text"]) for row in tables["turns"] if row["role"] == "user"] == [
            (turn, words),
        ]
        data.restore_snapshot(archive)


def test_long_purge_repair_allows_concurrent_session_creation_and_rechecks_watermark(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from collections.abc import Collection
    from concurrent.futures import ThreadPoolExecutor
    from random import Random
    from threading import Event

    from therapy.memory import store

    data = DataSovereignty(tmp_path)
    sid = data.store.create_session()
    rng = Random(42)
    vocabulary = "walking station neighbor afternoon important dinner yesterday".split()
    words = " ".join(rng.choices(vocabulary, k=2000))[:7999] + "茶"
    assert len(words) == 8000
    _pending_recording(data, sid, words)
    for rule in ("Zebra", "trombone", "cactus"):
        _r14_purge_event(data, rule)
    started, release = Event(), Event()
    match_purge = store.matches_purge_digest

    def pause_matching(
        text: str, key: bytes, digests: Collection[str],
    ) -> store.PurgeDigestMatch | None:
        if not started.is_set():
            started.set()
            assert release.wait(15)
        return match_purge(text, key, digests)

    monkeypatch.setattr(store, "matches_purge_digest", pause_matching)
    with ThreadPoolExecutor(max_workers=2) as pool:
        export = pool.submit(data.export_snapshot)
        try:
            assert started.wait(5)
            assert pool.submit(data.store.create_session).result(timeout=3)
            _r14_purge_event(data, "茶")
        finally:
            release.set()
        archive = export.result(timeout=60)
    assert _exported_notes(archive, sid) == []
    assert "unresolved_purge_turn_ids" not in archive


@pytest.mark.parametrize("historical", [True, False], ids=["legacy-digest", "literal-digest"])
@pytest.mark.parametrize("match", [True, False], ids=["expanded-match", "expanded-near-miss"])
def test_purge_replay_preserves_late_threefold_literal_match(
    tmp_path: Path, match: bool, historical: bool,
) -> None:
    data = DataSovereignty(tmp_path)
    sid = data.store.create_session()
    rule = "ﬃ" * 1000
    suffix = rule if match else rule[:-1] + "ﬂ"
    words = "x" * 7000 + suffix
    turn = _pending_recording(data, sid, words)
    if historical:
        _r14_purge_event(data, rule)
    else:
        _purge(data.model, rule)
        _reopen_purge_replay(data, turn)
    archive = data.export_snapshot()
    assert _exported_notes(archive, sid) == ([] if match else [(words, None)])


def test_purge_repair_rechecks_generation_with_reused_event_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from collections.abc import Collection
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from therapy.knowledge.schema import TOMBSTONE_KEY_FILE
    from therapy.memory import store

    data = DataSovereignty(tmp_path)
    sid = data.store.create_session()
    _pending_recording(data, sid, "I bought some tea.")
    _r14_purge_event(data, "Zebra")
    started, release = Event(), Event()
    match_purge = store.matches_purge_digest

    def pause_matching(
        text: str, key: bytes, digests: Collection[str],
    ) -> store.PurgeDigestMatch | None:
        if not started.is_set():
            started.set()
            assert release.wait(15)
        return match_purge(text, key, digests)

    monkeypatch.setattr(store, "matches_purge_digest", pause_matching)
    token = "a" * 32
    key_root = tmp_path / ".owner-keys" / token
    key_root.mkdir(parents=True)
    (key_root / TOMBSTONE_KEY_FILE).write_bytes((tmp_path / TOMBSTONE_KEY_FILE).read_bytes())
    with ThreadPoolExecutor(max_workers=1) as pool:
        export = pool.submit(data.export_snapshot)
        try:
            assert started.wait(5)
            with closing(_owner_db(tmp_path)) as connection, connection:
                connection.execute(
                    "CREATE TABLE IF NOT EXISTS owner_restore_generation "
                    "(id INTEGER PRIMARY KEY, token TEXT NOT NULL)"
                )
                connection.execute("INSERT INTO owner_restore_generation VALUES (1, ?)", (token,))
                connection.execute(
                    "UPDATE privacy_purge_events SET boundary_digest = ?",
                    (data.model.digest("boundary:tea"),),
                )
        finally:
            release.set()
        archive = export.result(timeout=15)
    assert data.store.transcript_generation() == token
    assert _exported_notes(archive, sid) == []


@pytest.mark.parametrize("active_at_accept", [False, True], ids=["before-rule", "during-rule"])
@pytest.mark.parametrize("include_key", [True, False], ids=["with-key", "missing-key"])
def test_r20_archive_restore_recovers_withheld_observation_warning(
    data_dir: Path, client: object, include_key: bool, active_at_accept: bool,
) -> None:
    import json

    from tests.utils.type_contracts import HttpTestClient
    from therapy.knowledge.schema import TOMBSTONE_KEY_FILE

    http = cast(HttpTestClient, client)
    source = DataSovereignty(data_dir / "source")
    sid = source.store.create_session()
    words = "We saw a blue bird today."
    turn = _pending_recording(source, sid, words, audio=b"\x01\x02\x03\x04" * 320)
    if active_at_accept:
        _r14_purge_event(source, "bird", created_at="2000-01-01T00:00:00+00:00")
    else:
        _r14_purge_event(source, "blue  bird")
    snapshot = source.export_snapshot()
    warning = "withdrawal time" if active_at_accept else "whitespace"
    assert snapshot["observation_seal_version"] == 3
    assert snapshot["unresolved_purge_turn_ids"] == [turn]
    assert warning in str(snapshot["observation_warning"]).casefold()
    assert snapshot["recorded_turn_ids"] == []
    assert _exported_notes(snapshot, sid) == []
    audio = [
        file["content_base64"] for file in cast(list[dict[str, object]], snapshot["files"])
        if str(file["path"]).startswith("audio/")
    ]
    assert len(audio) == 1

    # R20 exported the transcripts and purge events but omitted the new state.
    snapshot.pop("unresolved_purge_turn_ids")
    snapshot.pop("observation_warning")
    snapshot.pop("observation_repair_version", None)
    snapshot["observation_seal_version"] = 2
    events = cast(dict[str, list[dict[str, object]]], snapshot["tables"])["privacy_purge_events"]
    for event in events:
        event.pop("withdrawn_at", None)
    target = MemoryStore(data_dir)
    generation = target.transcript_generation()
    if not include_key:
        files = cast(list[dict[str, object]], snapshot["files"])
        snapshot["files"] = [file for file in files if file["path"] != TOMBSTONE_KEY_FILE]
    restored = http.post(
        "/api/data/restore",
        files={"file": ("r20.json", json.dumps(snapshot).encode(), "application/json")},
    )
    if not include_key:
        assert restored.status_code == 422, restored.text
        assert "key needed to check old privacy rules" in restored.text
        assert target.transcript_generation() == generation
        return
    assert restored.status_code == 200, restored.text

    model = UserModel(data_dir)
    model.drain_pending_turn_observations()
    assert model.add_observation(words, session_id=sid, language="en", source_turn_id=turn) is None
    response = http.get("/api/data/export")
    assert response.status_code == 200, response.text
    result = cast(dict[str, object], response.json())
    assert result["observation_seal_version"] == 3
    assert result["unresolved_purge_turn_ids"] == [turn]
    assert warning in str(result["observation_warning"]).casefold()
    assert _exported_notes(result, sid) == []
    tables = cast(dict[str, list[dict[str, object]]], result["tables"])
    assert [(row["id"], row["text"]) for row in tables["turns"] if row["role"] == "user"] == [
        (turn, words),
    ]
    assert [
        file["content_base64"] for file in cast(list[dict[str, object]], result["files"])
        if str(file["path"]).startswith("audio/")
    ] == audio


@pytest.mark.parametrize("entry", ["export", "http-retry"])
def test_withdrawn_boundary_repair_respects_purge_chronology(
    data_dir: Path, client: object, monkeypatch: pytest.MonkeyPatch, entry: str,
) -> None:
    from tests.utils.type_contracts import HttpTestClient
    from therapy.knowledge import user_model

    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    http = cast(HttpTestClient, client)
    data = DataSovereignty(data_dir)
    sid = data.store.create_session()
    words = "I started playing the violin today."
    earlier = _pending_recording(data, sid, words)
    timestamps = iter(("2026-12-15T01:00:00.123456+01:00",) * 2 + ("2026-12-15T00:00:00.123458+00:00",))

    def next_timestamp() -> str:
        return next(timestamps)

    with monkeypatch.context() as clock:
        clock.setattr(user_model, "_utc_now", next_timestamp)
        data.model.add_boundary("never_store", "violin")
        during = _pending_recording(data, sid, "My violin has four strings.")
        assert data.model.remove_boundary("never_store", "violin")
    after = _accept_interrupted_text(data, sid, words, "violin")
    # Reconstruct pending markers left by the interrupted older writer.
    with closing(_owner_db(data_dir)) as connection, connection:
        connection.executemany(
            "UPDATE turns SET ts = ?, observation_state = 'pending' WHERE id = ?",
            [
                ("2026-12-15T00:00:00.123455Z", earlier),
                ("2026-12-14T19:00:00.123458-05:00", during),
                ("2026-12-15T00:00:00.123459Z", after),
            ],
        )
        connection.execute("UPDATE observation_seal SET max_purge_id = 0")
    assert _notes(data_dir, sid) == []
    assert data.model.never_store_topics() == []

    if entry == "http-retry":
        reply = http.post(
            "/api/turn", json={
                "session_id": sid, "text": words, "language": "en", "client_turn_id": "violin",
            },
        )
        assert reply.status_code == 200, reply.text
        assert _notes(data_dir, sid)
        response = http.get("/api/data/export")
        assert response.status_code == 200, response.text
        snapshot = cast(dict[str, object], response.json())
    else:
        snapshot = DataSovereignty(data_dir).export_snapshot()
    assert _exported_notes(snapshot, sid) == [(words, f"http-turn:{sid}:{after}")]
    links = cast(dict[str, int], snapshot["observation_source_turns"])
    assert list(links.values()) == [after]
    assert _user_states(data_dir, sid) == {turn: "recorded" for turn in (earlier, during, after)}
    events = cast(dict[str, list[dict[str, object]]], snapshot["tables"])["privacy_purge_events"]
    assert [event["withdrawn_at"] for event in events] == ["2026-12-15T00:00:00.123458+00:00"]
    restored = DataSovereignty(data_dir / "restored")
    restored.restore_snapshot(snapshot)
    restored_tables = cast(dict[str, list[dict[str, object]]], restored.export_snapshot()["tables"])
    assert restored_tables["privacy_purge_events"] == events


def test_withdrawing_legacy_boundary_keeps_shared_digest_open_until_last_rule(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from therapy.knowledge import user_model

    data = DataSovereignty(tmp_path)
    created = "2026-12-15T00:00:00+00:00"
    withdrawn = "2026-12-15T01:00:00+00:00"
    with closing(_owner_db(tmp_path)) as connection, connection:
        connection.executemany(
            "INSERT INTO boundaries (kind, value, created_at) VALUES ('never_store', ?, ?)",
            [("blue bird", created), ("blue  bird", created)],
        )
    _r14_purge_event(data, "blue bird", created_at=created)
    _r14_purge_event(data, "blue  bird", created_at=created)
    monkeypatch.setattr(user_model, "_utc_now", lambda: withdrawn)

    assert data.model.remove_boundary("never_store", "blue bird")
    with closing(_owner_db(tmp_path)) as connection:
        assert [row[0] for row in connection.execute("SELECT withdrawn_at FROM privacy_purge_events")] == [None, None]
    assert data.model.remove_boundary("never_store", "blue  bird")
    with closing(_owner_db(tmp_path)) as connection:
        assert [row[0] for row in connection.execute("SELECT withdrawn_at FROM privacy_purge_events")] == [
            withdrawn, withdrawn,
        ]


def _accept_interrupted_text(data: DataSovereignty, sid: str, words: str, client_turn_id: str) -> int:
    import json
    from hashlib import sha256

    from therapy.server.app import OWNER_PRINCIPAL

    identity = json.dumps((OWNER_PRINCIPAL, client_turn_id), separators=(",", ":"))
    _, accepted, _, _ = data.store.accept_http_turn(
        sid, words, "en",
        submission_id="http/" + sha256(identity.encode()).hexdigest(),
        expected_generation=data.store.transcript_generation(),
    )
    return accepted.turn_id


@pytest.mark.parametrize("entry", ["export", "http-retry"])
@pytest.mark.parametrize("preseal", [False, True], ids=["older-writer", "first-upgrade"])
@pytest.mark.parametrize(
    ("rule", "words", "withheld"),
    [
        ("violin", "I started playing the violin today.", True),
        ("blue  bird", "We saw a blue bird today.", True),
        ("violin", "I planted a maple tree.", False),
    ],
    ids=["exact", "whitespace", "unrelated"],
)
def test_legacy_purge_with_unknown_withdrawal(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch, entry: str, preseal: bool,
    rule: str, words: str, withheld: bool,
) -> None:
    from fastapi.testclient import TestClient

    from tests.conftest import (
        _reset_app_singletons,  # pyright: ignore[reportPrivateUsage]
    )
    from tests.utils.type_contracts import HttpTestClient
    from therapy.server import app as server_app

    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    root = data_dir / "legacy"
    data = DataSovereignty(root)
    sid = data.store.create_session()
    _r14_purge_event(data, rule, created_at="2000-01-01T00:00:00+00:00")
    legacy_turn: int | None = None
    if preseal:
        legacy_turn = data.store.add_turn(sid, "user", "text", "en", "An older untracked message.")
        data.store.commit_answer(sid, legacy_turn, "text", "en", "Noted.")
    turn = _accept_interrupted_text(data, sid, words, "legacy-rule")
    states_before = _user_states(root, sid)
    assert states_before[turn] == "pending"
    if preseal:
        assert legacy_turn is not None
        assert states_before[legacy_turn] is None
        with closing(_owner_db(root)) as connection, connection:
            connection.execute("DROP TABLE observation_seal")
            columns = {row["name"] for row in connection.execute("PRAGMA table_info(privacy_purge_events)")}
            if "withdrawn_at" in columns:
                connection.execute("ALTER TABLE privacy_purge_events DROP COLUMN withdrawn_at")

    body = {"session_id": sid, "text": words, "language": "en", "client_turn_id": "legacy-rule"}
    monkeypatch.setenv("THERAPY_DATA_DIR", str(root))
    _reset_app_singletons()
    try:
        with TestClient(server_app.app) as raw:
            http = cast(HttpTestClient, raw)
            if entry == "http-retry":
                reply = http.post("/api/turn", json=body)
                assert reply.status_code == 200, reply.text
                assert bool(_notes(root, sid)) is not withheld

            response = http.get("/api/data/export")
            assert response.status_code == 200, response.text
            snapshot = cast(dict[str, object], response.json())
            expected = [] if withheld else [(words, f"http-turn:{sid}:{turn}")]
            assert _exported_notes(snapshot, sid) == expected
            assert snapshot.get("unresolved_purge_turn_ids") == ([turn] if withheld else None)
            if withheld:
                assert "withdrawal time" in str(snapshot["observation_warning"]).casefold()
                reply = http.post("/api/turn", json=body)
                assert reply.status_code == 200, reply.text
                assert UserModel(root).add_observation(words, session_id=sid, language="en", source_turn_id=turn) is None
                assert _notes(root, sid) == []
            visible = http.get(f"/api/sessions/{sid}")
            assert visible.status_code == 200, visible.text
            turns = cast(list[dict[str, object]], visible.json()["turns"])
            assert any(row["id"] == turn and row["text"] == words for row in turns)
    finally:
        _reset_app_singletons()
    expected_states = {turn: "purge_unresolved" if withheld else "recorded"}
    if legacy_turn is not None:
        expected_states[legacy_turn] = "recorded"
    assert _user_states(root, sid) == expected_states


@pytest.mark.parametrize("entry", ["export", "http-retry"])
@pytest.mark.parametrize("startup", [False, True], ids=["without-startup", "with-startup"])
def test_version_two_seal_rechecks_unknown_withdrawal(
    data_dir: Path, clean_app_singletons: None, monkeypatch: pytest.MonkeyPatch, entry: str, startup: bool,
) -> None:
    from fastapi.testclient import TestClient

    from tests.utils.type_contracts import HttpTestClient
    from therapy.server import app as server_app

    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    data = DataSovereignty(data_dir)
    violin_sid = data.store.create_session()
    maple_sid = data.store.create_session()
    violin_words = "I play the violin."
    maple_words = "I planted a maple tree."
    _r14_purge_event(data, "violin", created_at="2000-01-01T00:00:00+00:00")
    violin = _accept_interrupted_text(data, violin_sid, violin_words, "violin")
    maple = _accept_interrupted_text(data, maple_sid, maple_words, "maple")
    generation = data.store.transcript_generation()
    with closing(_owner_db(data_dir)) as connection, connection:
        event = connection.execute("SELECT id, created_at, withdrawn_at FROM privacy_purge_events").fetchone()
        assert event["withdrawn_at"] is None
        assert all(
            row["ts"] > event["created_at"]
            for row in connection.execute("SELECT ts FROM turns WHERE id IN (?, ?)", (violin, maple))
        )
        connection.execute(
            "UPDATE observation_seal SET version = 2, max_purge_id = ? WHERE id = 1", (event["id"],),
        )
    assert _seal_row(data_dir) == (2, generation, 1)
    assert _user_states(data_dir, violin_sid) == {violin: "pending"}
    assert _user_states(data_dir, maple_sid) == {maple: "pending"}

    violin_body = {"session_id": violin_sid, "text": violin_words, "language": "en", "client_turn_id": "violin"}
    maple_body = {"session_id": maple_sid, "text": maple_words, "language": "en", "client_turn_id": "maple"}
    raw = TestClient(server_app.app)
    with (raw if startup else closing(raw)):
        http = cast(HttpTestClient, raw)
        if entry == "http-retry":
            reply = http.post("/api/turn", json=violin_body)
            assert reply.status_code == 200, reply.text
            assert _notes(data_dir, violin_sid) == []
            assert _user_states(data_dir, violin_sid) == {violin: "purge_unresolved"}
            reply = http.post("/api/turn", json=maple_body)
            assert reply.status_code == 200, reply.text
            assert _user_states(data_dir, maple_sid) == {maple: "recorded"}

        response = http.get("/api/data/export")
        assert response.status_code == 200, response.text
        snapshot = cast(dict[str, object], response.json())
        assert _exported_notes(snapshot, violin_sid) == []
        assert snapshot["unresolved_purge_turn_ids"] == [violin]
        assert "withdrawal time" in str(snapshot["observation_warning"])
        assert snapshot["observation_seal_version"] == 3
        assert _exported_notes(snapshot, maple_sid) == [(maple_words, f"http-turn:{maple_sid}:{maple}")]
        tables = cast(dict[str, list[dict[str, object]]], snapshot["tables"])
        [note] = tables["observation_inbox"]
        assert snapshot["observation_source_turns"] == {str(note["id"]): maple}
        assert any(row["id"] == violin and row["text"] == violin_words for row in tables["turns"])

        for _ in range(2):
            reply = http.post("/api/turn", json=violin_body)
            assert reply.status_code == 200, reply.text
            assert _notes(data_dir, violin_sid) == []
            assert _user_states(data_dir, violin_sid) == {violin: "purge_unresolved"}
    assert _seal_row(data_dir) == (OBSERVATION_SEAL_VERSION, generation, 1)


def _run_memory_export(output: Path) -> subprocess.CompletedProcess[str]:
    return _run_memory_cli("export", "--output", str(output))


def _run_memory_cli(*args: str) -> subprocess.CompletedProcess[str]:
    source = str(Path(__file__).resolve().parents[3] / "src")
    inherited = os.environ.get("PYTHONPATH")
    python_path = os.pathsep.join((source, inherited)) if inherited else source
    return subprocess.run(
        [sys.executable, "-B", "-m", "therapy.memory", *args],
        env={**os.environ, "PYTHONPATH": python_path},
        capture_output=True, text=True, timeout=8, check=False,
    )


@pytest.mark.parametrize("command", ["--help", "export"])
def test_memory_cli_refuses_newer_control_format(
    data_dir: Path, command: str,
) -> None:
    from therapy.control_format import FORMAT_MARKER

    marker = data_dir / FORMAT_MARKER
    original = '{"format_version":1}'
    marker.write_text(original)
    before = set(data_dir.iterdir())
    output = data_dir / "archive.json"
    run = _run_memory_cli(command, "--output", str(output)) if command == "export" else _run_memory_cli(command)
    assert run.returncode == 1
    assert run.stderr.strip() == "error: Data control format 1 requires a newer executable"
    assert not run.stdout
    assert set(data_dir.iterdir()) == before
    assert marker.read_text() == original


def test_unreadable_database_export_reports_error_without_write_retry(
    data_dir: Path, clean_app_singletons: None, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json
    from stat import S_IMODE

    from fastapi.testclient import TestClient

    from tests.utils.type_contracts import HttpTestClient
    from therapy.server import app as server_app

    root = data_dir / "owner"
    data = DataSovereignty(root)
    sid = data.store.create_session()
    words = "My garden has a pear tree."
    _pending_recording(data, sid, words)
    expected = [(words, None)]
    assert _exported_notes(data.export_snapshot(), sid) == expected
    data.store.invalidate_connections()
    data.model.invalidate_connections()
    database = data.db_path
    mode = S_IMODE(database.stat().st_mode)
    output = root / "archive.json"
    with TestClient(server_app.app, raise_server_exceptions=False) as raw, monkeypatch.context() as env:
        http = cast(HttpTestClient, raw)
        env.setenv("THERAPY_DATA_DIR", str(root))
        assert not database.with_name(database.name + "-wal").exists()
        database.chmod(0)
        try:
            assert not os.access(database, os.R_OK)
            cli = _run_memory_export(output)
            assert cli.returncode == 1
            assert cli.stderr.strip() == "error: Data control format header is unreadable"
            assert "waiting for a write" not in cli.stderr
            assert not output.exists()
            response = http.get("/api/data/export")
            assert response.status_code == 500, response.text
            assert "waiting for a write" not in response.text
        finally:
            database.chmod(mode)
        response = http.get("/api/data/export")
        assert response.status_code == 200, response.text
        assert _exported_notes(cast(dict[str, object], response.json()), sid) == expected
        cli = _run_memory_export(output)
        assert cli.returncode == 0, cli.stderr
        assert _exported_notes(cast(dict[str, object], json.loads(output.read_bytes())), sid) == expected


@pytest.mark.parametrize("recovery", ["cli-export", "http-export", "http-retry"])
def test_unreadable_tombstone_key_leaves_pending_observation_for_recovery(
    data_dir: Path, clean_app_singletons: None, monkeypatch: pytest.MonkeyPatch, recovery: str,
) -> None:
    import json
    from stat import S_IMODE

    from fastapi.testclient import TestClient

    from tests.utils.type_contracts import HttpTestClient
    from therapy.knowledge.schema import TOMBSTONE_KEY_FILE
    from therapy.server import app as server_app

    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    data = DataSovereignty(data_dir)
    sid = data.store.create_session()
    words = "I planted a maple tree."
    _r14_purge_event(data, "violin", created_at="2000-01-01T00:00:00+00:00")
    turn = _accept_interrupted_text(data, sid, words, "maple")
    with closing(_owner_db(data_dir)) as connection, connection:
        connection.execute("DELETE FROM observation_seal")
    key = data_dir / TOMBSTONE_KEY_FILE
    assert len(original_key := key.read_bytes()) == 32
    mode = S_IMODE(key.stat().st_mode)
    output = data_dir / "archive.json"
    body = {"session_id": sid, "text": words, "language": "en", "client_turn_id": "maple"}

    def assert_pending_and_unsealed() -> None:
        assert _user_states(data_dir, sid) == {turn: "pending"}
        assert _notes(data_dir, sid) == []
        with closing(_owner_db(data_dir)) as connection:
            assert connection.execute("SELECT 1 FROM observation_seal").fetchone() is None

    assert_pending_and_unsealed()
    with closing(TestClient(server_app.app, raise_server_exceptions=False)) as raw:
        http = cast(HttpTestClient, raw)
        key.chmod(0)
        try:
            with pytest.raises(PermissionError):
                key.read_bytes()
            cli = _run_memory_export(output)
            assert cli.returncode == 1
            assert cli.stderr.strip() == "error: PermissionError"
            assert not output.exists()
            assert_pending_and_unsealed()
            response = http.get("/api/data/export")
            assert response.status_code == 500, response.text
            assert "waiting for a write" not in response.text
            assert_pending_and_unsealed()
            reply = http.post("/api/turn", json=body)
            assert reply.status_code == 500, reply.text
            assert_pending_and_unsealed()
        finally:
            key.chmod(mode)

        assert key.read_bytes() == original_key
        snapshot: dict[str, object]
        if recovery == "cli-export":
            cli = _run_memory_export(output)
            assert cli.returncode == 0, cli.stderr
            snapshot = cast(dict[str, object], json.loads(output.read_bytes()))
        else:
            if recovery == "http-retry":
                reply = http.post("/api/turn", json=body)
                assert reply.status_code == 200, reply.text
                assert _user_states(data_dir, sid) == {turn: "recorded"}
            response = http.get("/api/data/export")
            assert response.status_code == 200, response.text
            snapshot = cast(dict[str, object], response.json())

        assert snapshot["observation_seal_version"] == 2
        assert _exported_notes(snapshot, sid) == [(words, f"http-turn:{sid}:{turn}")]
        tables = cast(dict[str, list[dict[str, object]]], snapshot["tables"])
        [note] = tables["observation_inbox"]
        assert snapshot["observation_source_turns"] == {str(note["id"]): turn}
        assert "unresolved_purge_turn_ids" not in snapshot
        assert _seal_row(data_dir) == (OBSERVATION_SEAL_VERSION, "original", 1)


@pytest.mark.parametrize("entry", ["cli", "http"])
def test_cold_export_retries_exclusive_delete_journal_lock(
    data_dir: Path, client: object, monkeypatch: pytest.MonkeyPatch, entry: str,
) -> None:
    import json
    import time

    from tests.utils.type_contracts import HttpTestClient

    http = cast(HttpTestClient, client)
    root = data_dir / "exclusive"
    data = DataSovereignty(root)
    sid = data.store.create_session()
    words = "The river is quiet."
    _pending_recording(data, sid, words)
    assert _exported_notes(data.export_snapshot(), sid) == [(words, None)]
    data.store.invalidate_connections()
    data.model.invalidate_connections()

    monkeypatch.setenv("THERAPY_DATA_DIR", str(root))
    output = root / "archive.json"
    with closing(_owner_db(root)) as writer:
        assert tuple(writer.execute("PRAGMA journal_mode=DELETE").fetchone()) == ("delete",)
        writer.execute("BEGIN EXCLUSIVE")
        started = time.monotonic()
        if entry == "cli":
            busy_cli = _run_memory_export(output)
            assert busy_cli.returncode == 1
            assert "retry" in busy_cli.stderr.casefold()
            assert "Traceback" not in busy_cli.stderr
            assert not output.exists()
        else:
            busy_http = http.get("/api/data/export")
            assert busy_http.status_code == 503
            assert "retry" in busy_http.text.casefold()
        assert time.monotonic() - started < 5

    if entry == "cli":
        cli = _run_memory_export(output)
        assert cli.returncode == 0, cli.stderr
        snapshot = cast(dict[str, object], json.loads(output.read_bytes()))
    else:
        response = http.get("/api/data/export")
        assert response.status_code == 200, response.text
        snapshot = cast(dict[str, object], response.json())
    assert _exported_notes(snapshot, sid) == [(words, None)]


_R25_VIOLIN = "I play the violin."
_R25_MAPLE = "I planted a maple tree."


def _r25_submission_id() -> str:
    from hashlib import sha256

    from therapy.server.app import OWNER_PRINCIPAL

    identity = json.dumps((OWNER_PRINCIPAL, "violin"), separators=(",", ":"))
    return "http/" + sha256(identity.encode()).hexdigest()


def _r25_export(http: HttpTestClient) -> dict[str, object]:
    response = http.get("/api/data/export")
    assert response.status_code == 200, response.text
    return cast(dict[str, object], response.json())


def _r25_retry(http: HttpTestClient, sid: str) -> None:
    response = http.post("/api/turn", json={
        "session_id": sid, "text": _R25_VIOLIN, "language": "en", "client_turn_id": "violin",
    })
    assert response.status_code == 200, response.text


def _r25_audio(snapshot: Mapping[str, object]) -> list[object]:
    return [
        file["content_base64"] for file in cast(list[dict[str, object]], snapshot["files"])
        if str(file["path"]).startswith("audio/")
    ]


def _assert_r25_reconciled(
    snapshot: Mapping[str, object], sid: str, violin: int, maple: int | None = None,
) -> None:
    assert snapshot["unresolved_purge_turn_ids"] == [violin]
    assert "withdrawal time" in str(snapshot["observation_warning"])
    tables = cast(dict[str, list[dict[str, object]]], snapshot["tables"])
    assert any(row["id"] == violin and row["text"] == _R25_VIOLIN for row in tables["turns"])
    notes = [row for row in tables["observation_inbox"] if row["session_id"] == sid]
    assert [row["text"] for row in notes] == ([] if maple is None else [_R25_MAPLE])
    assert snapshot["observation_source_turns"] == (
        {} if maple is None else {str(notes[0]["id"]): maple}
    )


@pytest.mark.parametrize("entry", ["cli", "http-export", "http-retry"])
def test_r25_older_writer_invalidates_current_turn_watermark(
    data_dir: Path, clean_app_singletons: None, monkeypatch: pytest.MonkeyPatch, entry: str,
) -> None:
    from fastapi.testclient import TestClient

    from therapy.server import app as server_app

    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    data = DataSovereignty(data_dir)
    sid = data.store.create_session()
    _r14_purge_event(data, "violin", created_at="2000-01-01T00:00:00+00:00")
    with closing(_owner_db(data_dir)) as connection, connection:
        connection.execute(
            "INSERT INTO boundaries (kind, value, created_at) VALUES "
            "('never_store', 'violin', '2000-01-01T00:00:00+00:00')"
        )
    data.export_snapshot()
    before = _seal_row(data_dir)

    with closing(_owner_db(data_dir)) as connection, connection:
        turn = connection.execute(
            "INSERT INTO turns (session_id, ts, role, modality, language, text, "
            "client_turn_id, presentation_seq, observation_state) "
            "VALUES (?, '2020-01-01T00:00:00+00:00', 'user', 'text', 'en', ?, ?, 1, 'pending') "
            "RETURNING id",
            (sid, _R25_VIOLIN, _r25_submission_id()),
        ).fetchone()
        violin = cast(int, turn[0])
        connection.execute("DELETE FROM boundaries WHERE kind = 'never_store'")
        assert connection.execute("SELECT withdrawn_at FROM privacy_purge_events").fetchone()[0] is None
    assert _seal_row(data_dir) == before
    with closing(_owner_db(data_dir)) as connection:
        fields = {row[1] for row in connection.execute("PRAGMA table_info(observation_seal)")}
        if "max_turn_id" in fields:
            assert connection.execute("SELECT max_turn_id FROM observation_seal").fetchone()[0] == 0
    data.store.commit_answer(sid, violin, "text", "en", "Noted.")

    with closing(TestClient(server_app.app)) as raw:
        http = cast(HttpTestClient, raw)
        if entry == "cli":
            output = data_dir / "r25-interleave.json"
            cli = _run_memory_export(output)
            assert cli.returncode == 0, cli.stderr
            first = cast(dict[str, object], json.loads(output.read_bytes()))
        else:
            if entry == "http-retry":
                _r25_retry(http, sid)
                assert _notes(data_dir, sid) == []
                assert _user_states(data_dir, sid) == {violin: "purge_unresolved"}
            first = _r25_export(http)
        _assert_r25_reconciled(first, sid, violin)
        _r25_retry(http, sid)
        _assert_r25_reconciled(_r25_export(http), sid, violin)


def _r25_materialized_pair(data: DataSovereignty) -> tuple[str, int, int, dict[str, object]]:
    sid = data.store.create_session()
    violin = data.store.add_turn(
        sid, "user", "text", "en", _R25_VIOLIN, client_turn_id=_r25_submission_id(),
        audio=b"\x01\x02\x03\x04" * 320, pending_observation=True,
    )
    data.store.commit_answer(sid, violin, "text", "en", "Noted.")
    maple = _pending_recording(data, sid, _R25_MAPLE)
    data.model.digest("boundary:violin")
    before = data.export_snapshot()
    assert _exported_notes(before, sid) == [
        (_R25_VIOLIN, f"http-turn:{sid}:{violin}"), (_R25_MAPLE, None),
    ]
    assert len(_r25_audio(before)) == 1
    return sid, violin, maple, before


def _r25_legacy_event(data: DataSovereignty) -> None:
    _r14_purge_event(data, "violin", created_at="2000-01-01T00:00:00+00:00")
    with closing(_owner_db(data.data_dir)) as connection, connection:
        connection.execute("UPDATE observation_seal SET version = 2, max_purge_id = 1")
        connection.execute("DROP TABLE IF EXISTS tombstone_key_identity")


@pytest.mark.parametrize("entry", [
    "live", "restore", "restore-without-key", "live-unlinked", "restore-unlinked",
    "restore-unsealed", "inbox-first",
])
def test_r25_rechecks_previously_materialized_observations(
    data_dir: Path, clean_app_singletons: None, monkeypatch: pytest.MonkeyPatch, entry: str,
) -> None:
    from fastapi.testclient import TestClient

    from therapy.knowledge.schema import TOMBSTONE_KEY_FILE
    from therapy.server import app as server_app

    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    restoring = entry.startswith("restore")
    data = DataSovereignty(data_dir / "source" if restoring else data_dir)
    sid, violin, maple, before = _r25_materialized_pair(data)
    _r25_legacy_event(data)
    with closing(_owner_db(data.data_dir)) as connection, connection:
        [event] = connection.execute("SELECT * FROM privacy_purge_events")
        if entry.endswith("unlinked"):
            connection.execute("DELETE FROM observation_sources WHERE turn_id = ?", (violin,))

    with closing(TestClient(server_app.app)) as raw:
        http = cast(HttpTestClient, raw)
        if restoring:
            generation = MemoryStore(data_dir).transcript_generation()
            tables = cast(dict[str, list[dict[str, object]]], before["tables"])
            tables["privacy_purge_events"] = [dict(cast(Mapping[str, object], event))]
            links = cast(dict[str, int], before["observation_source_turns"])
            if entry.endswith("unlinked"):
                before["observation_source_turns"] = {
                    note: turn for note, turn in links.items() if turn != violin
                }
            if entry == "restore-unsealed":
                before.pop("observation_seal_version")
            if entry == "restore-without-key":
                before["files"] = [
                    file for file in cast(list[dict[str, object]], before["files"])
                    if file["path"] != TOMBSTONE_KEY_FILE
                ]
            restored = http.post("/api/data/restore", files={
                "file": ("r20.json", json.dumps(before), "application/json"),
            })
            if entry == "restore-without-key":
                assert restored.status_code == 422, restored.text
                assert "key needed to check old privacy rules" in restored.text
                assert MemoryStore(data_dir).transcript_generation() == generation
                return
            assert restored.status_code == 200, restored.text
        if entry == "inbox-first":
            assert [row["text"] for row in data.model.pending_observations(sid)] == [_R25_MAPLE]
        first = _r25_export(http)
        _r25_retry(http, sid)
        for snapshot in (first, _r25_export(http)):
            _assert_r25_reconciled(snapshot, sid, violin, maple)
            assert _r25_audio(snapshot) == _r25_audio(before)
    assert _user_states(data_dir, sid) == {violin: "purge_unresolved", maple: "recorded"}


@pytest.mark.parametrize("entry", ["boundaries", "retry", "startup", "production-boundaries"])
def test_r25_missing_key_stays_missing_during_repair(
    data_dir: Path, clean_app_singletons: None, monkeypatch: pytest.MonkeyPatch, entry: str,
) -> None:
    from fastapi.testclient import TestClient

    from therapy.knowledge.schema import TOMBSTONE_KEY_FILE
    from therapy.server import app as server_app

    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    data = DataSovereignty(data_dir)
    sid = data.store.create_session()
    violin = _accept_interrupted_text(data, sid, _R25_VIOLIN, "violin")
    data.store.commit_answer(sid, violin, "text", "en", "Noted.")
    _r25_legacy_event(data)
    key = data_dir / TOMBSTONE_KEY_FILE
    key.unlink()
    if entry == "production-boundaries":
        monkeypatch.delenv("THERAPY_TEST_MODE")
    raw = TestClient(server_app.app)
    with (raw if entry == "startup" else closing(raw)):
        http = cast(HttpTestClient, raw)
        if entry.endswith("boundaries"):
            response = http.get("/api/graph/boundaries")
            assert response.status_code == 200, response.text
        elif entry == "retry":
            _r25_retry(http, sid)
            assert _notes(data_dir, sid) == []
        assert not key.exists()
        assert _exported_notes(_r25_export(http), sid) == []
        assert _user_states(data_dir, sid) == {violin: "recorded"}
        assert not key.exists()


@pytest.mark.parametrize("creator", ["standalone", "boundary", "boundary-rollback"])
def test_r25_replacement_key_is_created_after_repair(tmp_path: Path, creator: str) -> None:
    from therapy.knowledge.schema import (
        TOMBSTONE_KEY_FILE,
        load_or_create_tombstone_key,
    )

    data = DataSovereignty(tmp_path)
    sid = data.store.create_session()
    materialized_sid, _, _, _ = _r25_materialized_pair(data)
    pending = _accept_interrupted_text(data, sid, _R25_VIOLIN, "another-violin")
    _r25_legacy_event(data)
    key = tmp_path / TOMBSTONE_KEY_FILE
    original = key.read_bytes()
    key.unlink()
    if creator == "standalone":
        assert load_or_create_tombstone_key(tmp_path) != original
    elif creator == "boundary":
        data.model.add_boundary("never_store", "trombone")
    else:
        with closing(_owner_db(tmp_path)) as connection, connection:
            connection.execute(
                "CREATE TRIGGER fail_new_rule BEFORE INSERT ON privacy_purge_events "
                "BEGIN SELECT RAISE(ABORT, 'new purge rejected'); END"
            )
        with pytest.raises(sqlite3.IntegrityError, match="new purge rejected"):
            data.model.add_boundary("never_store", "trombone")
    assert key.read_bytes() != original
    assert _user_states(tmp_path, sid) == {pending: "recorded"}
    assert _exported_notes(data.export_snapshot(), materialized_sid) == []


@pytest.mark.parametrize("authoritative", [False, True], ids=["legacy", "established"])
def test_r25_same_length_key_change_reconciles_or_refuses(
    data_dir: Path, authoritative: bool,
) -> None:
    from therapy.knowledge.schema import TOMBSTONE_KEY_FILE

    data = DataSovereignty(data_dir)
    if authoritative:
        sid = data.store.create_session()
        data.model.add_boundary("never_store", "violin")
        assert data.model.remove_boundary("never_store", "violin")
        turn = _accept_interrupted_text(data, sid, _R25_MAPLE, "maple")
        maple = turn
    else:
        sid, turn, maple, _ = _r25_materialized_pair(data)
        _r25_legacy_event(data)

    original_states = _user_states(data_dir, sid)
    original_seal = _seal_row(data_dir)
    key = data_dir / TOMBSTONE_KEY_FILE
    original = key.read_bytes()
    key.write_bytes(bytes([original[0] ^ 1]) + original[1:])
    output = data_dir / "r25-key.json"
    cli = _run_memory_export(output)
    if authoritative:
        assert cli.returncode == 1
        assert not output.exists()
        assert _user_states(data_dir, sid) == original_states
        assert _seal_row(data_dir) == original_seal
        assert _notes(data_dir, sid) == []
    else:
        assert cli.returncode == 0, cli.stderr
        corrupted = cast(dict[str, object], json.loads(output.read_bytes()))
        assert any(text == _R25_VIOLIN for text, _ in _exported_notes(corrupted, sid))

    key.write_bytes(original)
    restored = data.export_snapshot()
    if authoritative:
        assert _exported_notes(restored, sid) == [(_R25_MAPLE, f"http-turn:{sid}:{turn}")]
    else:
        _assert_r25_reconciled(restored, sid, turn, maple)
    with closing(_owner_db(data_dir)) as connection:
        assert connection.execute(
            "SELECT authoritative FROM tombstone_key_identity WHERE generation = 'original'"
        ).fetchone()[0] == 1


@pytest.mark.parametrize(("purge_id", "turn_offset"), [(2, 0), (1, 1), (-1, 0), (1, -100)])
def test_r25_impossible_seal_watermark_rechecks_all_events(
    data_dir: Path, purge_id: int, turn_offset: int,
) -> None:
    data = DataSovereignty(data_dir)
    sid, violin, maple, before = _r25_materialized_pair(data)
    _r25_legacy_event(data)
    with closing(_owner_db(data_dir)) as connection, connection:
        # An R24 database has no turn or key watermark columns.
        fields = {row[1] for row in connection.execute("PRAGMA table_info(observation_seal)")}
        if "max_turn_id" not in fields:
            connection.execute("ALTER TABLE observation_seal ADD COLUMN max_turn_id INTEGER DEFAULT 0")
            connection.execute("ALTER TABLE observation_seal ADD COLUMN key_fingerprint TEXT DEFAULT ''")
        fingerprint = hmac.new(
            (data_dir / "tombstone.key").read_bytes(), b"tombstone-key-check", "sha256",
        ).hexdigest()
        connection.execute(
            "UPDATE observation_seal SET version = ?, max_purge_id = ?, "
            "max_turn_id = ?, key_fingerprint = ?",
            (OBSERVATION_SEAL_VERSION, purge_id, maple + turn_offset, fingerprint),
        )
    output = data_dir / "r25-watermark.json"
    cli = _run_memory_export(output)
    assert cli.returncode == 0, cli.stderr
    snapshot = cast(dict[str, object], json.loads(output.read_bytes()))
    _assert_r25_reconciled(snapshot, sid, violin, maple)
    assert _r25_audio(snapshot) == _r25_audio(before)


@pytest.mark.parametrize("modality", ["text", "voice"])
def test_r25_current_writer_keeps_post_withdrawal_observation_through_restore(
    tmp_path: Path, modality: str,
) -> None:
    source = DataSovereignty(tmp_path / "source")
    sid = source.store.create_session()
    _r14_purge_event(source, "violin", created_at="2000-01-01T00:00:00+00:00")
    source.export_snapshot()

    # The current writer sees no active rule, even though R14 left no withdrawal time.
    if modality == "text":
        turn = _accept_interrupted_text(source, sid, _R25_VIOLIN, "violin")
        expected_key = f"http-turn:{sid}:{turn}"
    else:
        turn = _pending_recording(source, sid, _R25_VIOLIN)
        expected_key = None
    extra = source.store.create_session()
    _pending_recording(source, extra, _R25_MAPLE)
    assert source.store.delete_session(extra)

    snapshot = source.export_snapshot()
    assert snapshot["observation_seal_version"] == 2
    assert _exported_notes(snapshot, sid) == [(_R25_VIOLIN, expected_key)]
    target = DataSovereignty(tmp_path / "target")
    target.restore_snapshot(snapshot)
    after = target.export_snapshot()
    assert _exported_notes(after, sid) == [(_R25_VIOLIN, expected_key)]
    assert after["observation_source_turns"] == snapshot["observation_source_turns"]


_DELETED_NODE = "I collect old maps."
_DELETED_EDGE = "Cycling helps me explore my neighborhood."
_REPHRASED_EDGE = "I explore nearby streets by bike."
_VISIBLE_NODE = "I play the cello."
_KEY_RECOVERY_DETAIL = "Restore this owner's original tombstone key."


def _shipped_graph_fixture(
    root: Path,
) -> tuple[dict[str, object], bytes, str, int, int, int, int]:
    from therapy.knowledge.schema import TOMBSTONE_KEY_FILE

    data = DataSovereignty(root)
    session = data.store.create_session()
    data.store.add_turn(session, "assistant", "text", "en", "Welcome.")
    removed = data.model.add_user_statement("preference", _DELETED_NODE)
    src = data.model.add_user_statement("strategy", "I ride my bike.")
    dst = data.model.add_user_statement("goal", "I explore my neighborhood.")
    visible = data.model.add_user_statement("preference", _VISIBLE_NODE)
    assert removed is not None
    assert src is not None
    assert dst is not None
    assert visible is not None
    edge = data.model.add_user_edge(src, dst, "supports", _DELETED_EDGE)
    kept_edge = data.model.add_user_edge(src, visible, "about", "Two of my hobbies.")
    assert edge is not None
    assert kept_edge is not None
    assert data.model.delete_node(removed)
    assert data.model.delete_edge(edge)
    archive = data.export_snapshot()
    key = (root / TOMBSTONE_KEY_FILE).read_bytes()

    # Match shipped 3924bb9e's v7 database and version-2 archive shape.
    assert archive["knowledge_schema_version"] == 7
    assert archive["version"] == 2
    archive = {
        name: archive[name]
        for name in ("format", "version", "knowledge_schema_version", "exported_at", "tables", "files")
    }
    with closing(_owner_db(root)) as connection, connection:
        assert connection.execute("SELECT COUNT(*) FROM tombstones").fetchone()[0] == 3
        connection.execute("ALTER TABLE turns DROP COLUMN observation_state")
        connection.execute("ALTER TABLE privacy_purge_events DROP COLUMN withdrawn_at")
        for table in (
            "observation_seal", "tombstone_key_identity", "observation_sources",
            "ambiguous_observation_turns", "ambiguous_observations",
        ):
            connection.execute(f"DROP TABLE IF EXISTS {table}")
    data.model.invalidate_connections()
    data.store.invalidate_connections()
    return archive, key, session, src, dst, visible, kept_edge


def _graph_rows(root: Path) -> dict[str, list[tuple[object, ...]]]:
    with closing(_owner_db(root)) as connection:
        return {
            table: [tuple(row) for row in connection.execute(f"SELECT * FROM {table} ORDER BY rowid")]
            for table in (
                "nodes", "edges", "claim_evidence", "tombstones", "boundaries", "privacy_purge_events",
                "tombstone_key_identity",
            )
            if connection.execute(
                "SELECT 1 FROM sqlite_schema WHERE type = 'table' AND name = ?", (table,),
            ).fetchone() is not None
        }


@pytest.mark.parametrize("key_on_disk", ["missing", "mismatched", "short"])
def test_shipped_graph_tombstones_block_writes_until_original_key_returns(
    data_dir: Path, clean_app_singletons: None, monkeypatch: pytest.MonkeyPatch, key_on_disk: str,
) -> None:
    from fastapi.testclient import TestClient

    from tests.conftest import (
        _reset_app_singletons,  # pyright: ignore[reportPrivateUsage]
    )
    from therapy.knowledge.schema import (
        TOMBSTONE_KEY_FILE,
        load_or_create_tombstone_key,
    )
    from therapy.memory.store import record_tombstone_key_identity
    from therapy.server import app as server_app

    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    _, original, session, src, dst, visible, kept_edge = _shipped_graph_fixture(data_dir)
    key = data_dir / TOMBSTONE_KEY_FILE
    if key_on_disk == "missing":
        key.unlink()
        bad_key = None
    else:
        if key_on_disk == "mismatched":
            with closing(_owner_db(data_dir)) as connection, connection:
                record_tombstone_key_identity(connection, original)
            bad_key = bytes([original[0] ^ 1]) + original[1:]
        else:
            bad_key = b"short"
        key.write_bytes(bad_key)
    before = _graph_rows(data_dir)
    assert len(before["tombstones"]) == 3

    for _ in range(2):
        _reset_app_singletons()
        server_app._recover_voice_intakes()  # pyright: ignore[reportPrivateUsage]
        with closing(TestClient(server_app.app)) as raw:
            http = cast(HttpTestClient, raw)
            graph = http.get("/api/graph")
            assert graph.status_code == 200, graph.text
            nodes = cast(list[dict[str, object]], graph.json()["nodes"])
            assert {node["id"] for node in nodes} == {src, dst, visible}
            assert _VISIBLE_NODE in {node["statement"] for node in nodes}
            edges = cast(list[dict[str, object]], graph.json()["edges"])
            assert [edge["id"] for edge in edges] == [kept_edge]
            boundaries = http.get("/api/graph/boundaries")
            assert boundaries.status_code == 200, boundaries.text
            assert boundaries.json() == {"boundaries": []}
            if bad_key is None:
                assert not key.exists()

            for response in (
                http.post("/api/graph/boundaries", json={"kind": "never_store", "value": "cello"}),
                http.delete(f"/api/graph/nodes/{visible}"),
                http.delete(f"/api/graph/edges/{kept_edge}"),
                http.patch(f"/api/graph/nodes/{visible}", json={"statement": "I play two instruments."}),
            ):
                assert response.status_code == 503, response.text
                assert response.json() == {"detail": _KEY_RECOVERY_DETAIL}

        from therapy.knowledge.schema import TombstoneKeyUnavailable

        model = UserModel(data_dir)
        with pytest.raises(TombstoneKeyUnavailable, match=_KEY_RECOVERY_DETAIL):
            load_or_create_tombstone_key(data_dir)
        with pytest.raises(TombstoneKeyUnavailable, match=_KEY_RECOVERY_DETAIL):
            model.upsert_node("preference", _DELETED_NODE)
        for statement in (_DELETED_EDGE, _REPHRASED_EDGE):
            with pytest.raises(TombstoneKeyUnavailable, match=_KEY_RECOVERY_DETAIL):
                model.upsert_edge(src, dst, "supports", statement=statement)
        with pytest.raises(TombstoneKeyUnavailable, match=_KEY_RECOVERY_DETAIL):
            model.apply_distillation(
                session_id=session,
                extractor_version="shipped-tombstone-retry",
                candidates=[{"kind": "node", "type": "preference", "statement": _DELETED_NODE}],
                inbox_ids=[],
            )
        assert _graph_rows(data_dir) == before
        assert (key.read_bytes() if key.exists() else None) == bad_key
        model.invalidate_connections()

    key.write_bytes(original)
    model = UserModel(data_dir)
    assert model.upsert_node("preference", _DELETED_NODE) is None
    assert model.upsert_edge(src, dst, "supports", statement=_DELETED_EDGE) is None
    assert model.upsert_edge(src, dst, "supports", statement=_REPHRASED_EDGE) is None
    _, nodes, edges = model.apply_distillation(
        session_id=session,
        extractor_version="shipped-tombstone-retry",
        candidates=[{"kind": "node", "type": "preference", "statement": _DELETED_NODE}],
        inbox_ids=[],
    )
    assert nodes == edges == []
    assert _graph_rows(data_dir) == before


def test_restore_shipped_graph_tombstones_requires_archived_key(
    data_dir: Path, clean_app_singletons: None, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import base64

    from fastapi.testclient import TestClient

    from therapy.database import owner_key_directory
    from therapy.knowledge.schema import TOMBSTONE_KEY_FILE
    from therapy.server import app as server_app

    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    archive, original, _, src, dst, _, _ = _shipped_graph_fixture(data_dir / "source")
    target = DataSovereignty(data_dir)
    assert target.model.add_user_statement("goal", "I am studying biology.") is not None
    target_key = data_dir / TOMBSTONE_KEY_FILE
    target_key.write_bytes(original)
    generation = target.store.transcript_generation()
    target.store.invalidate_connections()
    target.model.invalidate_connections()
    before = _graph_rows(data_dir)
    database = target.db_path.read_bytes()
    paths = set(data_dir.iterdir())
    short_key = {
        "path": TOMBSTONE_KEY_FILE, "size": 3, "content_base64": base64.b64encode(b"bad").decode(),
    }

    with closing(TestClient(server_app.app)) as raw:
        http = cast(HttpTestClient, raw)
        for files in ([], [short_key]):
            response = http.post("/api/data/restore", files={
                "file": ("shipped.json", json.dumps({**archive, "files": files}), "application/json"),
            })
            assert response.status_code == 422, response.text
            assert "tombstone key" in response.text
            assert target.db_path.read_bytes() == database
            assert set(data_dir.iterdir()) == paths
            assert target_key.read_bytes() == original

        assert _graph_rows(data_dir) == before
        assert target.store.transcript_generation() == generation
        response = http.post("/api/data/restore", files={
            "file": ("shipped.json", json.dumps(archive), "application/json"),
        })
        assert response.status_code == 200, response.text
        assert http.get("/api/graph").status_code == 200
        assert http.get("/api/graph/boundaries").status_code == 200

    model = UserModel(data_dir)
    assert (owner_key_directory(data_dir) / TOMBSTONE_KEY_FILE).read_bytes() == original
    assert model.upsert_node("preference", _DELETED_NODE) is None
    assert model.upsert_edge(src, dst, "supports", statement=_REPHRASED_EDGE) is None


def test_restore_rejects_same_length_wrong_key_before_opening_destination(
    data_dir: Path, clean_app_singletons: None, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import base64

    from fastapi.testclient import TestClient

    from therapy.knowledge.schema import TOMBSTONE_KEY_FILE
    from therapy.server import app as server_app

    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    source = DataSovereignty(data_dir / "source")
    node = source.model.add_user_statement("preference", _DELETED_NODE)
    assert node is not None
    assert source.model.delete_node(node)
    archive = source.export_snapshot()
    original = (source.data_dir / TOMBSTONE_KEY_FILE).read_bytes()
    wrong_key = bytes([original[0] ^ 1]) + original[1:]
    target = data_dir / "unopened"
    monkeypatch.setenv("THERAPY_DATA_DIR", str(target))
    assert isinstance(archive["tombstone_key_fingerprint"], str)
    archive["files"] = [{
        "path": TOMBSTONE_KEY_FILE,
        "size": len(wrong_key),
        "content_base64": base64.b64encode(wrong_key).decode(),
    }]
    with closing(TestClient(server_app.app)) as raw:
        response = cast(HttpTestClient, raw).post("/api/data/restore", files={
            "file": ("key-changed.json", json.dumps(archive), "application/json"),
        })
    assert response.status_code == 422, response.text
    assert "tombstone key does not match" in response.text
    assert not target.exists()


def test_restore_keyless_fresh_graph_stays_lazy_until_first_keyed_write(tmp_path: Path) -> None:
    from therapy.database import owner_key_directory
    from therapy.knowledge.schema import TOMBSTONE_KEY_FILE

    source = DataSovereignty(tmp_path / "source")
    node = source.model.add_user_statement("goal", "I am learning to sail.")
    assert node is not None
    assert not (source.data_dir / TOMBSTONE_KEY_FILE).exists()
    archive = source.export_snapshot()
    assert archive["files"] == []
    target = DataSovereignty(tmp_path / "target")
    target.restore_snapshot(archive)
    key = owner_key_directory(target.data_dir) / TOMBSTONE_KEY_FILE
    assert target.model.add_user_statement("goal", "I am learning to swim.") is not None
    assert not key.exists()
    assert target.model.delete_node(node)
    assert len(key.read_bytes()) == 32
