"""Regression tests for Wave 0 immediate-memory and voice-reassembly fixes."""

from __future__ import annotations

from pathlib import Path

from therapy.dialogue.policy import rehydrated_turns
from therapy.memory import MemoryStore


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
            if needle in str(m.get("content", "")):
                return i
        raise AssertionError(f"Missing {needle!r} in {msgs}")

    p1 = _idx("Hoje eu acordei muito ansiosa")
    p2 = _idx("porque meu chefe pediu")
    p3 = _idx("até meio-dia para terminar")
    assert p1 < p2 < p3
    # Zero system/memory/language/continuation messages may appear between Piece 1 and Piece 3!
    between = [m for m in msgs[p1 + 1 : p3] if m.get("role") != "user"]
    assert between == [], f"System notes injected mid-utterance: {between}"
    # Exactly ONE continuation note, placed before Piece 1.
    cont_indices = [
        i for i, m in enumerate(msgs)
        if pipeline._CONTINUATION_NOTE in str(m.get("content", ""))  # pyright: ignore[reportPrivateUsage]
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
        blocks = [str(b.get("text", "")) for b in last_user_content if isinstance(b, dict)]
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
    contents = [str(m.get("content", "")) for m in llm_frames[0].context.get_messages()]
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
    msgs_n = [str(m.get("content", "")) for m in out_n.context.get_messages()]
    assert all("4-7-8" not in m for m in msgs_n)
    assert any(pipeline._UNHEARD_CUT_OFF_NOTE in m for m in msgs_n)  # pyright: ignore[reportPrivateUsage]

    # Turn N+1: shared context still holds row 2, but private request MUST NOT resurrect row 2!
    shared.install_words(4, "assistant", "Pode dizer.")
    shared.install_words(5, "user", "Era sobre meu chefe.")
    req_next = pipeline._ReplyRequestFrame(  # pyright: ignore[reportPrivateUsage]
        context=DialogueContext(shared),
        history_through_row=5,
    )
    out_next = pipeline._provider_request(req_next, prior_barged_in=barge_ins.remembered())  # pyright: ignore[reportPrivateUsage]
    msgs_next = [str(m.get("content", "")) for m in out_next.context.get_messages()]
    assert all("4-7-8" not in m for m in msgs_next), (
        f"Unheard reply resurrected on Turn N+1: {msgs_next}"
    )
    assert all(pipeline._UNHEARD_CUT_OFF_NOTE not in m for m in msgs_next)  # pyright: ignore[reportPrivateUsage]
