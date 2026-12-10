# ruff: noqa: F403, F405
from __future__ import annotations

import pytest

pytest.importorskip("pipecat")

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from faster_whisper import WhisperModel  # noqa: F401

from tests.utils.pipecat_frames_harness import *  # noqa: F403, F405


def test_run_stt_buffers_a_rejected_fragments_audio_for_recovery(
    monkeypatch: pytest.MonkeyPatch, metric_calls: list[MetricCall]
) -> None:
    """A quiet opening Whisper rejects whole (every segment implausible) yields no
    transcript — but its audio, and the fact a fragment was dropped, must still
    reach the turn buffer, or the owner's first words are lost from the recording
    and cannot be recovered. Names the "last few words" defect at the decoder."""
    fake = _FakeWhisper(
        [
            _Segment(
                "뵐게요.", no_speech_prob=0.9, avg_logprob=-2.0, compression_ratio=3.0
            )
        ],
        _TranscriptionInfo("en", 0.9),
    )

    def fake_load(service: MultilingualWhisperSTTService) -> None:
        monkeypatch.setattr(service, "_model", cast("WhisperModel", fake))

    monkeypatch.setattr(MultilingualWhisperSTTService, "_load", fake_load)
    buffer = UserTurnBuffer()
    service = MultilingualWhisperSTTService(turn_buffer=buffer)
    audio = np.full(1_600, 400, dtype=np.int16).tobytes()

    async def collect() -> list[TranscriptionFrame]:
        return [frame async for frame in service.run_stt(audio)]

    frames = asyncio.run(collect())

    assert frames == []  # all-implausible → dropped whole, no transcript
    # Held as (audio, turn id); no client turn named this one, so the id is None.
    assert vars(buffer).get("_audio") == [
        (audio, None)
    ]  # kept for recording + recovery
    drained = buffer.drain()
    assert drained is not None
    assert drained.had_rejection  # the drop is remembered so the turn can recover
    assert drained.audio == audio
def test_transcribe_utterance_keeps_every_segment_and_preserves_language() -> None:
    """Whole-decode rejection changed what "discard" means here: the utterance
    is the unit now.

    The middle segment still fails the plausibility thresholds, and is still the
    user's speech, so it stays in the transcript and the verdict rides back as a
    count instead. A decode is only emptied when *every* segment is implausible
    — see `test_stt_segments.py` for that case and why it has to stay.
    """
    fake = _FakeWhisper(
        [
            _Segment(" Hola "),
            _Segment("qué tal", no_speech_prob=0.99, avg_logprob=-4.0),
            _Segment(" mundo"),
        ],
        _TranscriptionInfo("es", 0.94),
    )
    audio = np.array([0.0, 0.5, -0.5], dtype=np.float32)

    decode = _transcribe_boundary()(cast("WhisperModel", fake), audio, None, 0.6)

    assert decode.text == "Hola qué tal mundo"
    assert decode.language == "es"
    assert decode.language_probability == 0.94
    assert (decode.segments, decode.implausible, decode.rejected) == (3, 1, False)
    assert fake.calls == [(None, False)]
def test_the_decode_searches_one_candidate_and_not_five() -> None:
    """The point: the width of the search is time the owner spends waiting.

    A beam of five decodes the utterance five ways and keeps the likeliest.
    That is most of the decode, and on one person speaking clearly into their
    own microphone it returns the same sentence the greedy path does. The
    seconds it costs are not spent anywhere the owner can see them — they are
    spent in the gap between finishing a sentence and hearing an answer. This
    pins the narrow search so nobody widens it back without meaning to.
    """
    fake = _FakeWhisper([_Segment("Hola")], _TranscriptionInfo("es", 0.94))
    audio = np.array([0.0, 0.5, -0.5], dtype=np.float32)

    _transcribe_boundary()(cast("WhisperModel", fake), audio, None, 0.6)

    assert fake.beam_sizes == [1], (
        "I want one candidate decoded, not a beam of them; searching wider buys "
        f"nothing on my own voice and I wait for it every turn: {fake.beam_sizes}"
    )
def test_run_stt_decodes_in_worker_thread_and_buffers_turn_audio(
    monkeypatch: pytest.MonkeyPatch, metric_calls: list[MetricCall]
) -> None:
    """STT decodes off the event loop and hands the turn buffer this segment's
    audio only. The transcript text and language reach the buffer from TurnRelay,
    so a paused message that VAD split into several segments is stored once, as
    one turn, instead of one persisted row per segment."""
    fake = _FakeWhisper(
        [_Segment("Hoy me siento cansado.")],
        _TranscriptionInfo("es", 0.97),
    )

    def fake_load(service: MultilingualWhisperSTTService) -> None:
        monkeypatch.setattr(service, "_model", cast("WhisperModel", fake))

    monkeypatch.setattr(MultilingualWhisperSTTService, "_load", fake_load)
    buffer = UserTurnBuffer()
    service = MultilingualWhisperSTTService(turn_buffer=buffer)
    audio = np.full(1_600, 500, dtype=np.int16).tobytes()
    event_loop_thread = threading.get_ident()

    async def collect() -> list[TranscriptionFrame]:
        return [frame async for frame in service.run_stt(audio)]

    frames = asyncio.run(collect())

    assert len(frames) == 1
    assert frames[0].text == "Hoy me siento cansado."
    assert frames[0].language is Language.ES
    # Held as (audio, turn id); no client turn named this one, so the id is None.
    assert vars(buffer).get("_audio") == [(audio, None)]  # this segment's raw audio
    assert (
        vars(buffer).get("_texts") == []
    )  # text is TurnRelay's job, not the decoder's
    assert fake.calls == [(None, False)]
    assert fake.thread_ids
    assert fake.thread_ids[0] != event_loop_thread
    assert _named(metric_calls, "therapy_stt_realtime_factor") == [
        {"outcome": "success"}
    ]
@pytest.mark.parametrize(
    ("live", "priority"), [(True, "live_stt"), (False, "departing")]
)
def test_a_delegated_decode_is_asked_for_at_its_conversations_priority(
    live: bool, priority: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A departing conversation's decode yields to the live one's, as its reply does.

    Both requests a segment can make carry the mapping synthesis already uses
    (`run_tts`): the decode, and the re-decode an unsupported detection whose
    words died in the filter asks for.
    """
    from therapy.inference import client as inference_client_module

    recognition = _DelegatedRecognition(
        [
            DecodedUtterance(
                text="",
                language="ko",
                language_probability=0.9,
                segments=1,
                implausible=1,
                rejected=True,
            ),
            DecodedUtterance(
                text="Hola.",
                language="es",
                language_probability=0.9,
                segments=1,
                implausible=0,
                rejected=False,
            ),
        ]
    )
    monkeypatch.setattr(pipeline, "_uses_inference_service", lambda: True)
    monkeypatch.setattr(
        inference_client_module, "inference_client", lambda: recognition
    )
    service = MultilingualWhisperSTTService()
    audio = np.full(1_600, 500, dtype=np.int16).tobytes()

    async def collect() -> list[TranscriptionFrame]:
        return [frame async for frame in service.run_stt(audio)]

    with fenced_session(lambda: live):
        asyncio.run(collect())

    assert recognition.priorities == [priority, priority], (
        "a decode was not asked for at its conversation's priority: "
        f"{recognition.priorities}"
    )
def test_stt_load_caches_one_model_for_later_services(
    monkeypatch: pytest.MonkeyPatch, metric_calls: list[MetricCall]
) -> None:
    fake = _FakeWhisper([], _TranscriptionInfo("en", 1.0))
    load = _load_boundary()

    def skip_load(_service: MultilingualWhisperSTTService) -> None:
        return None

    monkeypatch.setattr(MultilingualWhisperSTTService, "_load", skip_load)
    first = MultilingualWhisperSTTService()
    second = MultilingualWhisperSTTService()
    monkeypatch.setattr(pipeline, "_whisper_model", None)

    def base_load(service: WhisperSTTService) -> None:
        monkeypatch.setattr(service, "_model", cast("WhisperModel", fake))

    monkeypatch.setattr(WhisperSTTService, "_load", base_load)

    load(first)
    load(second)

    assert vars(first).get("_model") is fake
    assert vars(second).get("_model") is fake
    assert _named(metric_calls, "therapy_stt_model_load_seconds") == [
        {"outcome": "success"}
    ]
@pytest.mark.parametrize(
    ("language", "voice", "enum"),
    [
        ("en", "af_heart", Language.EN),
        ("es", "ef_dora", Language.ES),
        ("pt", "pf_dora", Language.PT),
    ],
)
def test_tts_settings_revoice_each_supported_language(
    language: str, voice: str, enum: Language
) -> None:
    settings = tts_settings_for(language).delta
    assert isinstance(settings, KokoroTTSSettings)
    assert settings.voice == voice
    assert settings.language is enum
def test_vad_params_use_defaults_and_env_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    defaults = vad_params()
    assert defaults.confidence == 0.6
    assert defaults.start_secs == 0.2
    assert defaults.stop_secs == 1.2
    assert defaults.min_volume == 0.3

    monkeypatch.setenv("THERAPY_VAD_CONFIDENCE", "0.72")
    monkeypatch.setenv("THERAPY_VAD_STOP_SECS", "0.85")
    monkeypatch.setenv("THERAPY_VAD_MIN_VOLUME", "0.15")
    overridden = vad_params()
    assert overridden.confidence == 0.72
    assert overridden.stop_secs == 0.85
    assert overridden.min_volume == 0.15
def test_bottextrelay_revoices_a_reply_that_came_out_in_another_language(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The point: the voice I hear speaks the language the words are actually in.

    Nothing is pinned, so the language I was assumed to be speaking was only a
    guess, and the reply is relayed as it came rather than replaced. But the
    voice was chosen from that guess before a word of it existed — so the right
    Spanish sentence arrives read aloud in an English accent, which sounds less
    like my companion than the wrong sentence did. Relaying the words means
    relaying them in their own voice.
    """
    relay = BotTextRelay(get_language=lambda: "en", get_modality=lambda: "voice")
    pushed = _capture(monkeypatch, relay)

    asyncio.run(relay.process_frame(LLMFullResponseStartFrame(), DOWN))
    asyncio.run(
        relay.process_frame(
            LLMTextFrame(text="Estoy contigo. ¿Qué te sería más útil ahora mismo?"),
            DOWN,
        )
    )
    asyncio.run(relay.process_frame(LLMFullResponseEndFrame(), DOWN))

    messages = _messages(pushed)
    assert messages, "my companion said nothing back"
    transcript = cast("dict[str, object]", messages[0])
    assert transcript["language"] == "es", (
        "the reply came out in Spanish and was filed under another language"
    )
    revoiced = _of_type(pushed, TTSUpdateSettingsFrame)
    assert revoiced, "my companion answered me in Spanish while still voiced as English"
def test_a_reply_that_reaches_the_wire_says_so_in_its_own_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The point: separate "we replied" from "they could have heard it".

    A reply is counted sent where it is handed to the pipeline, five processors
    upstream of the channel. When the server logged a reply and the browser
    showed none, that log could not say which of the two happened, because the
    only event at the channel itself fires when the gate is SHUT. The open gate
    is the branch the question turns on and it was the silent one.
    """
    client, events = _send_one(monkeypatch, open_gate=True)

    assert client.forwarded, "an open gate must still deliver the message"
    written = [event for event in events if event.get("outcome") == "written"]
    assert len(written) == 1, f"the wire write was not reported once: {events!r}"
    assert written[0]["event_name"] == "voice.dc_send"
    assert written[0]["message_class"] == "transcript", (
        "an event that cannot say which message reached the wire cannot answer "
        "the question it exists for"
    )
def test_a_message_the_gate_refuses_names_the_class_it_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, events = _send_one(monkeypatch, open_gate=False)

    assert not client.forwarded, "a closed gate must keep dropping the message"
    refused = [event for event in events if event.get("outcome") == "gate_closed"]
    assert len(refused) == 1, f"the refusal was not reported once: {events!r}"
    assert refused[0]["message_class"] == "transcript"
def test_the_wire_event_survives_the_log_schema(broad_log: io.StringIO) -> None:
    """The point: an allowlisted field set drops anything not named in it.

    `emit_event` accepting a field is not the same as that field reaching
    stdout — `_ALLOWED_EVENT_FIELDS` decides the second, and this repository has
    already lost a whole instrument that way once (`stalled_in`, and every stall
    it named reached the log as a duration with nothing attached). Asserting on
    the call rather than on the line is how that goes unnoticed twice.
    """
    _put_through_the_gate(
        {"type": "transcript", "role": "assistant", "text": "hi"}, open_gate=True
    )

    lines = [
        json.loads(line) for line in broad_log.getvalue().splitlines() if line.strip()
    ]
    written = [line for line in lines if line.get("event.name") == "voice.dc_send"]
    assert len(written) == 1, f"the wire write did not reach the log: {lines!r}"
    assert written[0].get("message_class") == "transcript", (
        f"the event reached the log without the field it exists for: {written[0]!r}"
    )
def test_the_log_carries_the_reply_and_the_counter_carries_the_rest(
    broad_log: io.StringIO, metric_calls: list[MetricCall]
) -> None:
    """A per-message wire line turns an epoch's log into a transport trace.

    Measured 2026-08-29 on a real E2E epoch: 982 of 2188 lines. The counter is
    already the census and costs a label, so successes are logged only for the
    message a person is waiting on; refusals are logged whatever they were.
    """
    _put_through_the_gate({"type": "presence", "state": "speaking"}, open_gate=True)

    assert not broad_log.getvalue().strip(), (
        f"every delivered message wrote a log line: {broad_log.getvalue()!r}"
    )
    assert _named(metric_calls, "therapy_data_channel_messages_total") == [
        {"type_class": "presence", "outcome": "written"}
    ], "a delivered message that is not logged must still be counted"
def test_the_wire_event_names_the_peer_it_was_written_to(
    broad_log: io.StringIO,
) -> None:
    """A reply that was written and never arrived is asked "on which peer?".

    One epoch launched three pipelines in six seconds, and the send events from
    that epoch cannot say which of them they belonged to. Asserted on the
    FORMATTED record, not the call: `_ALLOWED_EVENT_FIELDS` has silently dropped
    a field of this instrument once already.
    """
    _send_from_peer(_FakePeer("cam-abc123"))

    written = _dc_lines(broad_log)
    assert len(written) == 1, f"the wire write did not reach the log: {written!r}"
    assert written[0].get("pc_id") == "cam-abc123", (
        f"the event reached the log without the peer it names: {written[0]!r}"
    )
def test_the_peer_id_is_read_from_the_path_pipecat_actually_uses() -> None:
    """A pin on the vendor's shape, because the double cannot see a rename.

    `_live_pc_id` walks `client._webrtc_connection.pc_id`. Every other test here
    walks that path through a fake, so a pipecat release that moves or renames
    either hop would leave them green while every real send reported no peer at
    all — a silent `None` from a `getattr` chain, which is the failure mode this
    instrument was drafted with and shipped without.
    """
    import inspect

    from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection
    from pipecat.transports.smallwebrtc.transport import (
        SmallWebRTCClient,
        SmallWebRTCTransport,
    )

    assert "self._client = " in inspect.getsource(SmallWebRTCTransport.__init__), (
        "the transport no longer holds `_client`; `_live_pc_id` takes the client "
        "from the wrapper, so check what `_wrap_data_channel_send` resolves"
    )
    assert "self._webrtc_connection = " in inspect.getsource(
        SmallWebRTCClient.__init__
    ), "the client no longer holds `_webrtc_connection`: `_live_pc_id` is blind"
    assert isinstance(SmallWebRTCConnection.pc_id, property), (
        "`pc_id` is no longer a property on the connection: `_live_pc_id` is blind"
    )
def test_a_transport_with_no_connection_still_reports_the_send(
    broad_log: io.StringIO,
) -> None:
    """Unknown peer must not cost the event itself.

    The connection is read per send, so it can be absent -- during teardown, or
    behind a test double. An instrument that raises there would delete the
    evidence it exists to produce.
    """
    _send_from_peer(None)

    written = _dc_lines(broad_log)
    assert len(written) == 1, f"the wire write did not reach the log: {written!r}"
    assert "pc_id" not in written[0], (
        f"an unknown peer was reported as a real one: {written[0]!r}"
    )
def test_a_decode_says_it_started_before_it_says_what_it_heard(
    broad_log: io.StringIO,
) -> None:
    """The pair is the point, and the order is half of it.

    `voice.recording_heard_out` is emitted in a `finally`, so a turn with no
    decode event at all reads identically whether no audio ever arrived or audio
    arrived and nothing was asked to listen to it. Those are different defects in
    different components. Asserted on the FORMATTED record: `_ALLOWED_EVENT_FIELDS`
    has silently dropped a field of a new instrument twice in this repository.
    """
    with pipeline._hearing_someone_out(  # pyright: ignore[reportPrivateUsage]
        _A_TURN, "recogniser", samples=16000
    ):
        pass

    names = [
        record.get("event.name")
        for record in _voice_lines(broad_log, "voice.")
        if record.get("event.name")
        in {"voice.decode_started", "voice.recording_heard_out"}
    ]
    assert names == ["voice.decode_started", "voice.recording_heard_out"], (
        f"the decode did not bracket itself in order: {names!r}"
    )

    started = _voice_lines(broad_log, "voice.decode_started")[0]
    assert started.get("count") == 16000, (
        f"the start reached the log without the audio it was given: {started!r}"
    )
    assert started.get("turn_id") == _A_TURN, (
        f"the start reached the log without the turn it belongs to: {started!r}"
    )
def test_a_decode_that_never_runs_leaves_no_start_behind(
    broad_log: io.StringIO,
) -> None:
    """The absence has to stay meaningful, or the new event proves nothing.

    RED 4's whole epoch carried zero decode events. That reading only holds if
    nothing else in the module emits a start.
    """
    assert _voice_lines(broad_log, "voice.decode_started") == []
def test_a_delegated_decode_says_how_long_ago_its_speech_ended(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """D2: a decode is due when the person stopped speaking. The turn clock opens
    then (`TurnClock.start`, at the detector's end of speech), and the request
    says how long ago that was."""
    from therapy.inference import client as inference_client_module

    recognition = _DelegatedRecognition(
        [
            DecodedUtterance(
                text="Hola.",
                language="es",
                language_probability=0.9,
                segments=1,
                implausible=0,
                rejected=False,
            )
        ]
    )
    monkeypatch.setattr(pipeline, "_uses_inference_service", lambda: True)
    monkeypatch.setattr(
        inference_client_module, "inference_client", lambda: recognition
    )
    clock = pipeline.TurnClock()
    service = MultilingualWhisperSTTService(clock=clock)
    audio = np.full(1_600, 500, dtype=np.int16).tobytes()
    #: How long before the decode is asked for the speech ended: the stimulus.
    ended_before_s = 0.2

    async def decode() -> tuple[float, float]:
        loop = asyncio.get_running_loop()
        opened = loop.time()
        clock.start()
        await asyncio.sleep(ended_before_s)
        [_ async for _ in service.run_stt(audio)]
        return opened, loop.time()

    with fenced_session(lambda: True):
        opened, asked = asyncio.run(decode())

    print(f"[sw2-r3 ended] ended_ms_ago={recognition.ended_ms_ago}")
    # Reddening values: not said (None), or outside the time the test measured.
    [ended_ms_ago] = recognition.ended_ms_ago
    assert ended_ms_ago is not None, "the decode did not say when its speech ended"
    assert ended_before_s * 1000 <= ended_ms_ago <= (asked - opened) * 1000, (
        ended_ms_ago,
        (asked - opened) * 1000,
    )
