# ruff: noqa: F403, F405
from __future__ import annotations

import logging

import pytest

pytest.importorskip("pipecat")

from tests.utils.pipecat_frames_harness import *


def test_pending_departure_observes_every_terminal_admission_disposition(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A rejected sibling cannot leave accepted departure work waiting forever."""
    relay_type = vars(pipeline).get("_DurableAcceptanceRelay")
    assert isinstance(relay_type, type)
    terminal_turns: list[str] = []
    relay = cast(FrameProcessor, relay_type(terminal_turns.append))
    _capture(monkeypatch, relay)

    async def drive() -> None:
        for turn_id, status in (
            ("accepted-turn", "accepted"),
            ("rejected-turn", "rejected"),
            ("retryable-turn", "retryable"),
        ):
            await relay.process_frame(
                OutputTransportMessageUrgentFrame(
                    message={
                        "type": "audio_turn_ack",
                        "turn_id": turn_id,
                        "status": status,
                    }
                ),
                DOWN,
            )

    asyncio.run(drive())

    assert terminal_turns == [
        "accepted-turn",
        "rejected-turn",
        "retryable-turn",
    ], "departure admission stayed open after a terminal non-accepted ACK"
def test_audio_turn_ack_emits_admission_timing_when_it_reaches_the_relay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A relayed ACK names its turn, disposition, and server admission wait."""
    relay_type = vars(pipeline).get("_DurableAcceptanceRelay")
    assert isinstance(relay_type, type)
    turn_id = "d0dbe3e1-51ca-4e22-8c86-0158ea966d95"
    end_received_at = {turn_id: 41.0}
    events: list[tuple[str, dict[str, object]]] = []

    def record(name: str, **fields: object) -> None:
        events.append((name, fields))

    def accept(_turn_id: str) -> None:
        pass

    monkeypatch.setattr(pipeline, "emit_event", record)
    monkeypatch.setattr(pipeline.time, "monotonic", lambda: 41.12346)
    relay = cast(
        FrameProcessor,
        relay_type(
            accept,
            end_received_at=end_received_at,
        ),
    )
    _capture(monkeypatch, relay)

    asyncio.run(
        relay.process_frame(
            OutputTransportMessageUrgentFrame(
                message={
                    "type": "audio_turn_ack",
                    "turn_id": turn_id,
                    "status": "accepted",
                }
            ),
            DOWN,
        )
    )

    assert events == [
        (
            "voice.turn_admission_sent",
            {
                "component": "voice",
                "operation": "admission",
                "outcome": "accepted",
                "turn_id": turn_id,
                "duration_ms": 123.5,
                "reason": None,
            },
        )
    ]
    assert turn_id not in end_received_at


def test_a_refused_turn_logs_why_it_was_refused(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Field, 2026-12-07: "Your message didn't reach me" left only outcome=rejected in the log."""
    relay_type = vars(pipeline).get("_DurableAcceptanceRelay")
    assert isinstance(relay_type, type)
    def accept(_turn_id: str) -> None:
        pass

    relay = cast(FrameProcessor, relay_type(accept))
    _capture(monkeypatch, relay)

    with caplog.at_level(logging.INFO, logger="therapy.broad"):
        asyncio.run(
            relay.process_frame(
                OutputTransportMessageUrgentFrame(
                    message={
                        "type": "audio_turn_ack",
                        "turn_id": "refused-turn",
                        "status": "rejected",
                        "reason": "empty",
                    }
                ),
                DOWN,
            )
        )

    assert [
        getattr(record, "reason", None)
        for record in caplog.records
        if getattr(record, "event_name", None) == "voice.turn_admission_sent"
    ] == ["empty"]
def test_turnrelay_supported_switch_emits_tts_and_switch_note(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    relay = TurnRelay(ReplyModality(), ReplyLanguage())
    pushed = _capture(monkeypatch, relay)
    asyncio.run(
        relay.process_frame(
            _transcription(
                "Hola, hoy me siento cansado y con poca energía.", Language.ES
            ),
            DOWN,
        )
    )
    assert _of_type(pushed, TTSUpdateSettingsFrame), "supported switch re-voices TTS"
    assert language_switch_note("es") in _system_notes(pushed)
def test_tts_settings_carry_the_personas_voice() -> None:
    """The per-turn re-voice frame speaks in the persona's voice, not a global one.

    `tts_settings_for` is the one place a language change becomes a Kokoro voice.
    If it ignores the persona, every conversation switches into the same voice
    and the persona is silent — audible only in the avatar, never in the reply.
    """
    luna = tts_settings_for("es", "luna")
    alder = tts_settings_for("es", "alder")

    assert _voice(luna) == persona_for("luna").voices["es"]
    assert _voice(alder) == persona_for("alder").voices["es"]
    assert _voice(luna) != _voice(alder), "the switch ignored the persona"
def test_turnrelay_revoices_in_its_conversations_persona(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A language switch inside an Alder conversation re-voices as Alder.

    The relay carries the conversation's persona, so the voice it switches to on
    a Spanish turn is Alder's Spanish voice — the persona reaches the wire, not
    just the frame builder it happens to call.
    """
    relay = TurnRelay(ReplyModality(), ReplyLanguage(), persona="alder")
    pushed = _capture(monkeypatch, relay)

    asyncio.run(
        relay.process_frame(
            _transcription("Hola, hoy me siento cansado.", Language.ES), DOWN
        )
    )

    revoice = _of_type(pushed, TTSUpdateSettingsFrame)
    assert revoice, "supported switch re-voices TTS"
    assert _voice(revoice[0]) == persona_for("alder").voices["es"]


@pytest.mark.parametrize("stream", [True, False], ids=["opening", "buffered"])
def test_reply_revoices_after_model_answers_in_previous_language(
    monkeypatch: pytest.MonkeyPatch, stream: bool,
) -> None:
    reply_language = ReplyLanguage()
    turn_relay = TurnRelay(ReplyModality(), reply_language)
    gate = BotTextRelay(get_language=lambda: reply_language.language, may_stream=lambda: stream)
    pushed = _capture(monkeypatch, gate)

    async def forward(frame: Frame, direction: FrameDirection = DOWN) -> None:
        await gate.process_frame(frame, direction)

    monkeypatch.setattr(turn_relay, "push_frame", forward)
    spanish_input = "Hola, hoy me siento cansado y con poca energía."
    spanish_reply = "Entiendo que hoy te sientes cansado y necesitas descansar."
    english_input = "I want to talk about how I have been feeling lately."
    english_reply = "I understand how you are feeling and we can talk about it."

    def output() -> list[tuple[Language, str] | str]:
        voice_and_words: list[tuple[Language, str] | str] = []
        for frame, _ in pushed:
            if isinstance(frame, TTSUpdateSettingsFrame):
                assert isinstance(frame.delta, KokoroTTSSettings)
                assert isinstance(frame.delta.language, Language)
                voice_and_words.append((frame.delta.language, _voice(frame)))
            elif isinstance(frame, LLMTextFrame):
                voice_and_words.append(frame.text)
        return voice_and_words

    async def turn(
        words: str, language: Language, answer: str,
    ) -> list[tuple[Language, str] | str]:
        pushed.clear()
        await turn_relay.process_frame(_transcription(words, language), DOWN)
        await gate.process_frame(LLMFullResponseStartFrame(), DOWN)
        await gate.process_frame(LLMTextFrame(text=answer), DOWN)
        before_end = output()
        assert (answer in before_end) == stream
        await gate.process_frame(LLMFullResponseEndFrame(), DOWN)
        return output()

    async def drive() -> None:
        es = (Language.ES, persona_for(None).voices["es"])
        en = (Language.EN, persona_for(None).voices["en"])
        assert await turn(spanish_input, Language.ES, spanish_reply) == [es, spanish_reply]
        assert await turn(english_input, Language.EN, spanish_reply) == [en, es, spanish_reply]
        assert await turn(english_input, Language.EN, english_reply) == [en, english_reply]

    asyncio.run(drive())


@pytest.mark.parametrize("trailing_text", [" I am here with you.", ""], ids=["tail", "flush"])
def test_streamed_reply_keeps_its_voice_after_upstream_revoice(
    monkeypatch: pytest.MonkeyPatch, trailing_text: str,
) -> None:
    gate = BotTextRelay(get_language=lambda: "es")
    pushed = _capture(monkeypatch, gate)

    async def drive() -> None:
        await gate.process_frame(tts_settings_for("es"), DOWN)
        await gate.process_frame(LLMFullResponseStartFrame(), DOWN)
        await gate.process_frame(
            LLMTextFrame(text="Entiendo que hoy te sientes cansado y necesitas descansar."), DOWN,
        )
        assert _of_type(pushed, LLMTextFrame), "the opening must already be streaming"
        await gate.process_frame(tts_settings_for("en"), DOWN)
        pushed.clear()
        if trailing_text:
            await gate.process_frame(LLMTextFrame(text=trailing_text), DOWN)
        await gate.process_frame(LLMFullResponseEndFrame(), DOWN)

    asyncio.run(drive())

    first, _ = pushed[0]
    assert isinstance(first, TTSUpdateSettingsFrame), "TTS will finish the Spanish reply in English"
    assert isinstance(first.delta, KokoroTTSSettings)
    assert first.delta.language == Language.ES
    assert _voice(first) == persona_for(None).voices["es"]


def test_turnrelay_unsupported_language_keeps_tag_without_steering_reply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reply_language = ReplyLanguage()  # auto, defaults to "en"
    buffer = UserTurnBuffer()
    relay = TurnRelay(ReplyModality(), reply_language, turn_buffer=buffer)
    relay.note_language("en")  # already established at en → no switch on this turn
    pushed = _capture(monkeypatch, relay)
    asyncio.run(
        relay.process_frame(
            _transcription("Ich fühle mich heute sehr müde.", Language.DE), DOWN
        )
    )
    drained = buffer.drain()
    assert drained is not None
    assert drained.language == "de"  # honest tag kept
    assert reply_language.language == "en"  # 'de' did not steer the reply
    assert not _of_type(
        pushed, TTSUpdateSettingsFrame
    )  # no re-voice to unsupported lang
def test_turnrelay_portuguese_with_spanish_cognates_keeps_the_portuguese_reply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Field defect 2026-12-10: this Portuguese sentence switched the reply to
    # Spanish ("— switched to Spanish —", answered in Spanish).
    reply_language = ReplyLanguage(initial="pt", established=True)
    relay = TurnRelay(ReplyModality(), reply_language)
    relay.note_language("pt")
    pushed = _capture(monkeypatch, relay)
    asyncio.run(
        relay.process_frame(
            _transcription(
                "Não, acho que vai-- ela vai instalar daqui a pouco, já, já.", Language.PT
            ),
            DOWN,
        )
    )
    assert reply_language.language == "pt"
    assert not _of_type(pushed, TTSUpdateSettingsFrame)
    assert language_switch_note("es") not in _system_notes(pushed)

    pushed.clear()
    asyncio.run(
        relay.process_frame(
            _transcription("Che, la verdad que no sé qué hacer con esto.", Language.ES), DOWN
        )
    )
    assert reply_language.language == "es"
    assert language_switch_note("es") in _system_notes(pushed)
    revoices = _of_type(pushed, TTSUpdateSettingsFrame)
    assert revoices
    assert _voice(revoices[0]) == persona_for(None).voices["es"]


def test_turnrelay_pinned_reply_language_emits_pin_note(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reply_language = ReplyLanguage()
    reply_language.set_pin("en")
    relay = TurnRelay(ReplyModality(), reply_language)
    relay.note_language("en")  # reply pins en and we are at en → no switch
    pushed = _capture(monkeypatch, relay)
    asyncio.run(
        relay.process_frame(
            _transcription("Hola, me siento cansado hoy.", Language.ES), DOWN
        )
    )
    assert language_pin_note("en") in _system_notes(pushed)
def test_turnrelay_reply_reminder_anchors_after_4s_and_dedupes_within(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = _Clock(100.0)
    # Patched on `pipeline.clock`, not on `pipeline.time`. The code under test
    # reads its clock through `therapy.observability.clock` now, so patching
    # the `time` module as `pipeline` sees it substitutes a name nothing
    # consults -- the script silently stops arriving and the test runs on the
    # real clock, failing later as a wrong value rather than at the seam.
    monkeypatch.setattr(pipeline.clock, "now", clock)
    relay = TurnRelay(ReplyModality(), ReplyLanguage())
    relay.note_language("en")  # established → English input causes no switch
    pushed = _capture(monkeypatch, relay)
    frame = _transcription("I feel pretty tired today and low on energy.", Language.EN)

    # last_note_at=0, clock=100 → 100 s elapsed > 4 s → anchor emitted.
    asyncio.run(relay.process_frame(frame, DOWN))
    assert reply_language_reminder("en") in _system_notes(pushed)
    assert plain_text_reply_note() in _system_notes(pushed)

    # +2 s (within the 4 s window) → suppressed (the field-test dedupe).
    clock.value = 102.0
    pushed.clear()
    asyncio.run(relay.process_frame(frame, DOWN))
    assert _system_notes(pushed) == [plain_text_reply_note()]

    # +7 s from the last note → anchored again.
    clock.value = 107.0
    pushed.clear()
    asyncio.run(relay.process_frame(frame, DOWN))
    assert reply_language_reminder("en") in _system_notes(pushed)
    assert plain_text_reply_note() in _system_notes(pushed)
@pytest.mark.parametrize(("override", "expected_skip"), [(None, False), (False, True)])
def test_turnrelay_honors_only_explicit_mute_for_skip_tts(
    monkeypatch: pytest.MonkeyPatch, override: bool | None, expected_skip: bool
) -> None:
    modality = ReplyModality()
    if override is not None:
        modality.set_override(override)
    relay = TurnRelay(modality, ReplyLanguage())
    relay.note_language("en")
    pushed = _capture(monkeypatch, relay)
    asyncio.run(
        relay.process_frame(_transcription("I feel tired today.", Language.EN), DOWN)
    )
    config = _of_type(pushed, LLMConfigureOutputFrame)[0]
    assert config.skip_tts is expected_skip
    assert (plain_text_reply_note() in _system_notes(pushed)) is (not expected_skip)
def test_turnrelay_buffers_transcript_text_without_emitting_per_fragment(
    monkeypatch: pytest.MonkeyPatch, metric_calls: list[MetricCall]
) -> None:
    """TurnRelay no longer ships one client transcript per VAD fragment: it holds
    the fragment's text and language in the turn buffer, and UserTurnAssembler
    sends the whole turn once. So the relay emits no transcript and counts no
    data-channel send — that moved downstream, to the turn boundary."""
    buffer = UserTurnBuffer()
    relay = TurnRelay(ReplyModality(), ReplyLanguage(), turn_buffer=buffer)
    relay.note_language("en")
    pushed = _capture(monkeypatch, relay)
    asyncio.run(
        relay.process_frame(_transcription("I feel tired today.", Language.EN), DOWN)
    )
    assert not _of_type(
        pushed, OutputTransportMessageUrgentFrame
    )  # nothing shipped yet
    drained = buffer.drain()  # held for the turn, not shipped per fragment
    assert drained is not None
    assert (drained.text, drained.language, drained.audio, drained.had_rejection) == (
        "I feel tired today.",
        "en",
        b"",
        False,
    )
    assert {"type_class": "transcript", "outcome": "sent"} not in _named(
        metric_calls, "therapy_data_channel_messages_total"
    )
def test_userturnassembler_joins_a_paused_turn_into_one_transcript_and_record(
    monkeypatch: pytest.MonkeyPatch, metric_calls: list[MetricCall]
) -> None:
    """The buffer's whole purpose: two fragments of one paused message become one
    client transcript (joined text, the turn's language) and one stored turn whose
    audio is the fragments concatenated — sent once, at the turn boundary the
    LLMContextFrame marks. This is the storage half of the "one whole turn" fix:
    one record, not one row per VAD segment."""
    buffer = UserTurnBuffer()
    buffer.add_text("I have been thinking about", "en")
    buffer.add_audio(b"\x01\x02")
    buffer.add_text("what you said last week.", "en")
    buffer.add_audio(b"\x03\x04")
    stored: list[tuple[bytes, str, str]] = []
    assembler = UserTurnAssembler(
        buffer,
        persist=_persisting_to(stored),
    )
    pushed = _capture(monkeypatch, assembler)

    asyncio.run(assembler.process_frame(LLMContextFrame(context=LLMContext()), DOWN))

    whole = "I have been thinking about what you said last week."
    assert _messages(pushed) == [
        {
            "type": "transcript",
            "role": "user",
            "modality": "voice",
            "language": "en",
            "text": whole,
            "pc_id": "",
            "id": 1,
            "session_id": "session-1",
            "has_audio": True,
        }
    ]
    assert stored == [(b"\x01\x02\x03\x04", whole, "en")]
    assert {"type_class": "transcript", "outcome": "sent"} in _named(
        metric_calls, "therapy_data_channel_messages_total"
    )
    assert _of_type(pushed, LLMContextFrame)  # the turn still flows on to the LLM
def test_user_voice_transcript_publishes_only_after_audio_is_durable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A live player never points at a turn whose WAV has not committed."""
    buffer = UserTurnBuffer()
    buffer.add_text("I need to hear this again.", "en")
    buffer.add_audio(b"\x01\x02")
    order: list[str] = []

    def persist(
        audio: bytes,
        text: str,
        language: str,
        client_turn_id: str | None,
        claim_token: str | None = None,
    ) -> PersistedVoiceTurn:
        assert (audio, text, language, client_turn_id) == (
            b"\x01\x02",
            "I need to hear this again.",
            "en",
            "client-turn",
        )
        order.append("persisted")
        return PersistedVoiceTurn(id=41, session_id="session-1")

    assembler = UserTurnAssembler(
        buffer,
        persist_client_turn=persist,
        on_persisted=lambda _turn, _claim=None: OutputTransportMessageUrgentFrame(
            message={"type": "audio_turn_ack", "status": "accepted"}
        ),
    )

    async def capture(frame: Frame, direction: FrameDirection = DOWN) -> None:
        if isinstance(frame, OutputTransportMessageUrgentFrame):
            order.append(str(frame.message["type"]))

    monkeypatch.setattr(assembler, "push_frame", capture)
    buffer.align_client_turn("client-turn")

    asyncio.run(assembler.process_frame(LLMContextFrame(context=LLMContext()), DOWN))

    assert order == ["persisted", "transcript", "audio_turn_ack"]
def test_user_voice_transcript_is_not_published_when_persist_declines(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A turn the fence declines to store has no durable row to point at.

    The bare words must not reach the client as a settled message: without
    id/session/has_audio on the frame, the voice bubble renders forever as
    plain text with no player (the AC-4 playback-control red).
    """
    buffer = UserTurnBuffer()
    buffer.add_text("words for a conversation that moved on", "en")
    buffer.add_audio(b"\x01\x02")

    def persist(
        audio: bytes,
        text: str,
        language: str,
        client_turn_id: str | None,
        claim_token: str | None = None,
    ) -> PersistedVoiceTurn | None:
        return None

    assembler = UserTurnAssembler(buffer, persist_client_turn=persist)
    pushed = _capture(monkeypatch, assembler)
    buffer.align_client_turn("client-turn")

    asyncio.run(assembler.process_frame(LLMContextFrame(context=LLMContext()), DOWN))

    assert not _messages(pushed)
def test_userturnassembler_drops_a_buffered_turn_on_teardown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancelled or ended before the turn closed, the held fragments are dropped:
    a later turn boundary must not resurrect a half-captured message."""
    buffer = UserTurnBuffer()
    buffer.add_text("half a thought", "en")
    stored: list[tuple[bytes, str, str]] = []
    assembler = UserTurnAssembler(
        buffer,
        persist=lambda audio, text, language: stored.append((audio, text, language)),
    )
    pushed = _capture(monkeypatch, assembler)

    asyncio.run(assembler.process_frame(CancelFrame(), DOWN))
    asyncio.run(assembler.process_frame(LLMContextFrame(context=LLMContext()), DOWN))

    assert stored == []  # teardown cleared the buffer
    assert not _messages(pushed)  # nothing shipped to the client
    assert _of_type(pushed, CancelFrame)  # teardown still propagates
def test_userturnassembler_recovers_a_rejected_quiet_opening_by_redecode(
    monkeypatch: pytest.MonkeyPatch, metric_calls: list[MetricCall]
) -> None:
    """When a fragment was dropped, the assembler re-decodes the whole turn's audio
    so the quiet opening rides back in with the loud remainder. The owner sees and
    stores the whole message — not just the last few words."""
    buffer = UserTurnBuffer()
    buffer.add_text(
        "what you said last week.", "en"
    )  # the loud remainder that survived
    buffer.add_audio(b"\x00\x01")  # the quiet opening, whose decode was rejected
    buffer.add_audio(b"\x02\x03")  # the loud remainder
    buffer.note_rejection()
    whole = "I have been thinking about what you said last week."
    recovered = DecodedUtterance(
        text=whole,
        language="en",
        language_probability=0.95,
        segments=3,
        implausible=1,
        rejected=False,
    )
    seen: list[bytes] = []

    async def redecode(turn: DrainedTurn) -> DecodedUtterance:
        seen.append(turn.audio)
        return recovered

    stored: list[tuple[bytes, str, str]] = []
    assembler = UserTurnAssembler(
        buffer,
        persist=_persisting_to(stored),
        redecode=redecode,
    )
    pushed = _capture(monkeypatch, assembler)

    asyncio.run(assembler.process_frame(LLMContextFrame(context=LLMContext()), DOWN))

    assert seen == [b"\x00\x01\x02\x03"]  # the whole turn, re-decoded once
    assert _messages(pushed) == [
        {
            "type": "transcript",
            "role": "user",
            "modality": "voice",
            "language": "en",
            "text": whole,
            "pc_id": "",
            "id": 1,
            "session_id": "session-1",
            "has_audio": True,
        }
    ]
    assert stored == [(b"\x00\x01\x02\x03", whole, "en")]
    assert {"reason": "quiet_recovery"} in _named(
        metric_calls, "therapy_stt_redecode_total"
    )
def test_recovery_boundary_drains_only_its_original_rejected_recording(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    buffer = UserTurnBuffer()
    buffer.add_text("An unrelated earlier turn.", "en", "earlier")
    buffer.file_under("recording", "current")
    pcm = b"\x10\x27\xf0\xd8"
    buffer.add_audio(pcm, "recording")
    buffer.note_rejection("recording")
    decoded: list[DrainedTurn] = []
    writes: list[tuple[bytes, str, str | None, str | None]] = []
    words = "My quiet words."

    async def recover(turn: DrainedTurn) -> DecodedUtterance:
        decoded.append(turn)
        return DecodedUtterance(words, "en", 0.99, 1, 0, False)

    def persist(
        audio: bytes, text: str, _language: str, turn_id: str | None, claim: str | None,
    ) -> PersistedVoiceTurn:
        writes.append((audio, text, turn_id, claim))
        return PersistedVoiceTurn(1, "session")

    assembler = UserTurnAssembler(buffer, redecode=recover, persist_client_turn=persist)
    pushed = _capture(monkeypatch, assembler)

    async def exercise() -> None:
        for claim in ("old", "current", "current"):
            frame = pipeline._RejectedTurnContextFrame(  # pyright: ignore[reportPrivateUsage]
                LLMContext(), ("recording", claim),
            )
            await assembler.process_frame(frame, DOWN)
            if claim == "old":
                assert not decoded, "a superseded recovery boundary drained replacement work"

    asyncio.run(exercise())
    assert [(row.client_turn_id, row.claim_token) for row in decoded] == [
        ("recording", "current"),
    ], "recovery boundary drained the wrong work or drained it twice"
    assert writes == [(pcm, words, "recording", "current")]
    assert len(_of_type(pushed, LLMContextFrame)) == 1
    earlier = buffer.drain()
    assert earlier is not None
    assert earlier.client_turn_id == "earlier"
    assert earlier.text == "An unrelated earlier turn."
def test_userturnassembler_does_not_redecode_a_clean_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No fragment was dropped, so the whole-turn re-decode — the expensive path —
    is skipped and the joined fragment text is shipped as-is. Gating keeps the
    common turn as fast as it was before recovery existed."""
    buffer = UserTurnBuffer()
    buffer.add_text("I have been thinking about", "en")
    buffer.add_text("what you said last week.", "en")
    buffer.add_audio(b"\x01\x02")
    calls: list[bytes] = []

    async def redecode(turn: DrainedTurn) -> DecodedUtterance:
        calls.append(turn.audio)
        return DecodedUtterance(
            text="unused",
            language="en",
            language_probability=0.9,
            segments=1,
            implausible=0,
            rejected=False,
        )

    stored: list[tuple[bytes, str, str]] = []
    assembler = UserTurnAssembler(
        buffer,
        persist=_persisting_to(stored),
        redecode=redecode,
    )
    pushed = _capture(monkeypatch, assembler)

    asyncio.run(assembler.process_frame(LLMContextFrame(context=LLMContext()), DOWN))

    assert calls == []  # no rejection → no re-decode
    whole = "I have been thinking about what you said last week."
    assert stored == [(b"\x01\x02", whole, "en")]
    assert _messages(pushed) == [
        {
            "type": "transcript",
            "role": "user",
            "modality": "voice",
            "language": "en",
            "text": whole,
            "pc_id": "",
            "id": 1,
            "session_id": "session-1",
            "has_audio": True,
        }
    ]
def test_turnrelay_memory_refresher_pushes_transform_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[str] = []

    async def refresher(text: str) -> str | None:
        seen.append(text)
        return "a bounded memory note"

    relay = TurnRelay(ReplyModality(), ReplyLanguage(), memory_refresher=refresher)
    relay.note_language("en")
    pushed = _capture(monkeypatch, relay)
    asyncio.run(
        relay.process_frame(_transcription("I feel tired today.", Language.EN), DOWN)
    )
    assert seen == ["I feel tired today."]
    assert _of_type(pushed, LLMMessagesTransformFrame)
def test_turnrelay_says_the_owner_ended_a_turn_they_ended_themselves(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A held turn's words are followed by the news that the message is over.

    The audio of a held turn stops dead at the last spoken sample, and the
    endpointing model reads that as somebody cut off mid-thought. It is not
    wrong about the audio; it is answering a question that does not need
    asking, because the owner let go of the button. Without something saying
    so, the only thing that ends the turn is a five-second watchdog, and the
    owner sits through those five seconds after every held message.

    The marker rides behind the transcript, never in front of it: arriving
    first, it would end a turn that has no words in it yet.
    """
    from therapy.integrations.pipecat.pipeline import HeldTurnFinishedFrame

    relay = TurnRelay(ReplyModality(), ReplyLanguage())
    relay.note_language("en")
    pushed = _capture(monkeypatch, relay)

    asyncio.run(relay.process_frame(_release_audio(), DOWN))
    asyncio.run(
        relay.process_frame(_transcription("I had a long day.", Language.EN), DOWN)
    )

    kinds = [type(frame) for frame, _ in pushed]
    assert HeldTurnFinishedFrame in kinds, (
        "nothing told the pipeline the owner had finished, so the turn waits "
        "for a watchdog that knows less than the owner does"
    )
    assert kinds.index(TranscriptionFrame) < kinds.index(HeldTurnFinishedFrame), (
        "the turn was declared over before its words arrived"
    )
def test_turnrelay_leaves_an_open_mic_turn_to_be_endpointed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Hands-free has nobody letting go of anything, so nothing may claim it did.

    With the microphone left open, the end of a turn genuinely is a guess, and
    the endpointing model is the thing that makes it. Asserting an end here
    would cut the owner off mid-sentence every time they paused.
    """
    from therapy.integrations.pipecat.pipeline import HeldTurnFinishedFrame

    relay = TurnRelay(ReplyModality(), ReplyLanguage())
    relay.note_language("en")
    pushed = _capture(monkeypatch, relay)

    asyncio.run(
        relay.process_frame(_transcription("I had a long day.", Language.EN), DOWN)
    )

    assert not _of_type(pushed, HeldTurnFinishedFrame), (
        "an open-mic turn was declared finished by something that cannot know"
    )


@pytest.mark.parametrize("streams", [True, False])
def test_turnrelay_reanchors_when_the_last_reply_came_back_in_another_language(
    monkeypatch: pytest.MonkeyPatch, streams: bool
) -> None:
    """A reply in the wrong language must not leave the next English turn unanchored.

    Field test, real phone: the owner switched to English, the model answered in
    Spanish, and the owner said it again in English. The relay's language was
    already "en", so nothing marked that turn as a switch and the model, which
    ignores the mild per-turn reminder, answered in Spanish a second time.
    """
    reply_language = ReplyLanguage()
    turn_relay = TurnRelay(ReplyModality(), reply_language)
    turn_relay.note_language("en")
    bot_relay = BotTextRelay(
        get_language=lambda: "en",
        on_reply_language=reply_language.note_reply,
        may_stream=lambda: streams,
    )
    _capture(monkeypatch, bot_relay)
    asyncio.run(bot_relay.process_frame(LLMFullResponseStartFrame(), DOWN))
    asyncio.run(
        bot_relay.process_frame(
            LLMTextFrame(
                text="¡Qué interesante! Me alegra que estés probando el cambio de idioma. "
            ),
            DOWN,
        )
    )
    asyncio.run(bot_relay.process_frame(LLMFullResponseEndFrame(), DOWN))

    pushed = _capture(monkeypatch, turn_relay)
    asyncio.run(
        turn_relay.process_frame(
            _transcription(
                "Yeah, nope, actually I spoke in English and then this thing "
                "switched to Spanish.",
                Language.EN,
            ),
            DOWN,
        )
    )

    assert language_switch_note("en") in _system_notes(pushed)
