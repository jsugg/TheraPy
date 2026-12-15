"""A voice message through the real bot with SER switched on, against a fake analyser."""

import asyncio
import base64
import json
import logging
import re
import sqlite3
import threading
import time
from collections.abc import AsyncGenerator, Callable, Hashable, Sequence
from contextlib import AbstractAsyncContextManager, AsyncExitStack, asynccontextmanager
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
from httpx import Client as HttpTestClient
from loguru import logger as vendor_logger
from pipecat.frames.frames import Frame, LLMContextFrame
from pipecat.processors.frame_processor import FrameDirection

from tests.suites.integration import test_voice_turn_pipeline as voice
from tests.utils.fake_ser import FakeAnalyser, ser_record
from tests.utils.type_contracts import MetricCall
from therapy.integrations.pipecat import pipeline
from therapy.knowledge.user_model import UserModel
from therapy.memory import MemoryStore
from therapy.memory.store import EmotionAnchor, RowDict
from therapy.perception.ser_adapter import SWITCH, Analyser, EmotionReadings, Reading

WORDS = "Voice path words."
PCM = b"\x10\x27\xf0\xd8" * 800
#: Words that only a tone note contains, whatever its reading, and the label.
NOTE_WORDS = (r"voice-tone estimate", r"voice may sound", r"\bsad\b")


def _stub_whisper(
    monkeypatch: pytest.MonkeyPatch,
    data_dir: Path,
    utterances: Sequence[tuple[str, str | None, float]],
    *,
    decoded_pcm: bytes = PCM,
    blocked_until: asyncio.Event | None = None,
    ser_entered: threading.Event | None = None,
) -> None:
    # Drive the real language decision from the pinned STT service's decoded
    # result. The model and the transport speech bracket are the test doubles.
    voice._simulate_stt_on_release(  # pyright: ignore[reportPrivateUsage]
        monkeypatch, [text for text, _, _ in utterances],
    )
    values = iter(utterances)
    buffers: list[pipeline.UserTurnBuffer] = []
    buffer_type = pipeline.UserTurnBuffer
    vad_type = pipeline._DeterministicTestAudioInput  # pyright: ignore[reportPrivateUsage]
    fake_release = vad_type.process_frame

    def buffer(**kwargs: Any) -> pipeline.UserTurnBuffer:
        value = buffer_type(**kwargs)
        buffers.append(value)
        return value

    async def process(
        processor: pipeline._DeterministicTestAudioInput,  # pyright: ignore[reportPrivateUsage]
        frame: Frame,
        direction: FrameDirection,
    ) -> None:
        if isinstance(frame, pipeline._ReleaseAudioFrame):  # pyright: ignore[reportPrivateUsage]
            if blocked_until is not None:
                await blocked_until.wait()
            words, language, probability = next(values)
            stt = pipeline.MultilingualWhisperSTTService(turn_buffer=buffers[-1])
            monkeypatch.setattr(stt, "_model", object())
            monkeypatch.setattr(stt, "_sample_rate", 16_000)
            monkeypatch.setattr(stt, "push_frame", AsyncMock())
            monkeypatch.setattr(
                stt, "_decode_audio", AsyncMock(return_value=pipeline.DecodedUtterance(
                    text=words, language=language, language_probability=probability,
                    segments=1, implausible=0, rejected=False,
                )),
            )
            stt._recordings_awaiting_a_decode.append(  # pyright: ignore[reportPrivateUsage]
                pipeline._HeardRecording(  # pyright: ignore[reportPrivateUsage]
                    frame.client_turn_id, frame.provenance, frame.claim_token,
                )
            )
            assert [decoded.text async for decoded in stt.run_stt(decoded_pcm)] == [words]
            readings = pipeline._emotion_readings[str(data_dir)]  # pyright: ignore[reportPrivateUsage]
            if ser_entered is None:
                assert await asyncio.to_thread(readings.wait_idle, 5)
            else:
                assert await asyncio.to_thread(ser_entered.wait, 5)
        await fake_release(processor, frame, direction)

    monkeypatch.setattr(pipeline, "UserTurnBuffer", buffer)
    def skip_load(_stt: pipeline.MultilingualWhisperSTTService) -> None:
        pass

    monkeypatch.setattr(pipeline.MultilingualWhisperSTTService, "_load", skip_load)
    monkeypatch.setattr(vad_type, "process_frame", process)


def _voice_turn(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, analyser: Analyser,
    *,
    utterances: Sequence[tuple[str, str | None, float]] = ((WORDS, "en", 0.99),),
    decoded_pcm: bytes = PCM,
    redact_before_reconcile: str | None = None,
    pin_writer: bool = False,
    ser_entered: threading.Event | None = None,
    on_dispatch: Callable[[], None] | None = None,
    fault: Callable[[str], AbstractAsyncContextManager[None]] | None = None,
) -> tuple[list[list[dict[str, object]]], str]:
    """One named voice message, answered; the requests the model was given."""
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setenv(SWITCH, "1")

    def from_environment(env: object) -> Analyser:
        return analyser

    monkeypatch.setattr(pipeline, "analyser_from_environment", from_environment)
    monkeypatch.setattr(pipeline, "SmallWebRTCTransport", voice._RecordingTransport)  # pyright: ignore[reportPrivateUsage]
    stt = asyncio.Event()
    _stub_whisper(monkeypatch, data_dir, utterances, decoded_pcm=decoded_pcm, blocked_until=stt, ser_entered=ser_entered)
    if redact_before_reconcile is not None:
        read = MemoryStore.session_turns_with_emotion_anchors

        def redact(store: MemoryStore, session: str, anchors: tuple[EmotionAnchor, ...]) -> tuple[list[RowDict], frozenset[int]]:
            assert len(anchors) == 1
            with sqlite3.connect(data_dir / "therapy-v2.db") as conn:
                conn.execute("UPDATE turns SET text = ? WHERE id = ?", (redact_before_reconcile, anchors[0].turn_id))
            return read(store, session, anchors)

        monkeypatch.setattr(MemoryStore, "session_turns_with_emotion_anchors", redact)
    seen: list[list[dict[str, object]]] = []
    locked: list[sqlite3.Connection] = []
    writer_released = asyncio.Event()
    if pin_writer:
        boundary = EmotionReadings.at_boundary

        def claim_with_locked_writer(
            readings: EmotionReadings, key: Hashable | None, anchor: object,
        ) -> Reading:
            connection = sqlite3.connect(data_dir / "therapy-v2.db", timeout=0.5)
            connection.execute("BEGIN IMMEDIATE")
            locked.append(connection)
            return boundary(readings, key, anchor)

        monkeypatch.setattr(EmotionReadings, "at_boundary", claim_with_locked_writer)

        def late_lookup(*_args: object) -> None:
            pytest.fail("reply dispatch attempted a fresh anchor lookup")

        monkeypatch.setattr(MemoryStore, "emotion_anchor", late_lookup)

    class Capture(pipeline.DeterministicTestLLM):
        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            if isinstance(frame, LLMContextFrame):
                if on_dispatch is not None:
                    on_dispatch()
                seen.append(json.loads(json.dumps(frame.context.get_messages())))
                if pin_writer:
                    connection = locked.pop()
                    assert connection.in_transaction
                    connection.close()
                    writer_released.set()
            await super().process_frame(frame, direction)

    monkeypatch.setattr(pipeline, "DeterministicTestLLM", Capture)
    session: list[str] = []

    async def deliver(handler: object, transport: object) -> None:
        async with AsyncExitStack() as resources:
            for number, _ in enumerate(utterances, 1):
                await voice._deliver_audio_turn(handler, transport, f"emotion-voice-{number}")  # type: ignore[arg-type]
                assert await voice._await_acks(number) == number  # pyright: ignore[reportPrivateUsage]
                if not session:
                    ack = voice._recorded_acks()[0]  # pyright: ignore[reportPrivateUsage]
                    session.append(ack["session_id"])  # type: ignore[index]
                    if fault is not None:
                        await resources.enter_async_context(fault(session[0]))
                    stt.set()
                async with asyncio.timeout(5):
                    if pin_writer:
                        # The reply poll initializes a store, which starts a write transaction.
                        await writer_released.wait()
                    assert await voice._await_assistant_turns(session[0], number)  # pyright: ignore[reportPrivateUsage]
            readings = pipeline._emotion_readings[str(data_dir)]  # pyright: ignore[reportPrivateUsage]
            assert await asyncio.to_thread(readings.wait_idle, 5)

    try:
        voice._run_bot_with_delivery(monkeypatch, deliver)  # type: ignore[arg-type]
    finally:
        for connection in locked:
            connection.close()
        readings = pipeline._emotion_readings.pop(str(data_dir), None)  # pyright: ignore[reportPrivateUsage]
        if readings is not None:
            readings.close()
    asyncio.run(pipeline.drain_session_finalizers(5.0))
    return seen, session[0]


def _journal_text(data_dir: Path) -> str:
    """Every row of the interaction journal, once the reply's interaction is in it."""
    path = data_dir / "interaction-journal.sqlite3"
    for _ in range(100):
        if path.exists():
            with sqlite3.connect(path, timeout=3) as conn:
                done = conn.execute(
                    "SELECT count(*) FROM interactions WHERE provider_request_json IS NOT NULL"
                ).fetchone()[0]
            if done:
                break
        time.sleep(0.05)
    with sqlite3.connect(path, timeout=3) as conn:
        tables = [
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
        ]
        rows = [
            repr(row)
            for name in tables
            for row in conn.execute(f'SELECT * FROM "{name}"')
        ]
    return "\n".join(rows).lower()


def _note_words_in(text: str) -> list[str]:
    return [words for words in NOTE_WORDS if re.search(words, text.lower())]


def test_the_tone_note_reaches_the_model_and_no_observability_copy(
    monkeypatch: pytest.MonkeyPatch,
    data_dir: Path,
    client: object,  # the app is running, so the interaction journal is too
    caplog: pytest.LogCaptureFixture,
) -> None:
    from opentelemetry.exporter.otlp.proto.http import trace_exporter
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )

    from therapy.observability.journal import JournalStore
    from therapy.observability.telemetry import PhoenixInteractionExporter

    vendor_lines: list[str] = []
    sink = vendor_logger.add(lambda message: vendor_lines.append(str(message)), level=0)
    caplog.set_level(logging.DEBUG)
    try:
        seen, _ = _voice_turn(monkeypatch, data_dir, FakeAnalyser(["ok"]))
    finally:
        vendor_logger.remove(sink)

    assert len(seen) == 1
    notes = [m for m in seen[0] if "voice may sound sad" in str(m.get("content"))]
    assert len(notes) == 1
    assert notes[0]["role"] == "system"
    assert seen[0][-1] == {"role": "user", "content": WORDS}

    journal = _journal_text(data_dir)
    assert WORDS.lower() in journal
    assert _note_words_in(journal) == []

    path = data_dir / "interaction-journal.sqlite3"
    with sqlite3.connect(path) as conn:
        (interaction,) = [
            row[0] for row in conn.execute("SELECT interaction_id FROM interactions")
        ]
    memory = InMemorySpanExporter()

    def exporter(**_: object) -> InMemorySpanExporter:
        return memory

    monkeypatch.setattr(trace_exporter, "OTLPSpanExporter", exporter)
    loaded = JournalStore(path).load(interaction)
    assert loaded is not None
    PhoenixInteractionExporter("http://unused.invalid")._export_sync(loaded)  # pyright: ignore[reportPrivateUsage]
    spans = memory.get_finished_spans()
    assert spans
    attributes = json.dumps(
        [dict(span.attributes or {}) for span in spans], default=str
    ).lower()
    assert WORDS.lower() in attributes
    assert _note_words_in(attributes) == []

    logs = "\n".join([*vendor_lines, caplog.text])
    assert _note_words_in(logs) == []


def test_no_tone_label_or_probability_reaches_anything_the_user_sees(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, client: HttpTestClient,
) -> None:
    """The reading goes to the model only: not to the client, not to the transcript the UI reads."""
    record = ser_record("ok", top_label="disgust", confidence=0.95)

    class Disgust(FakeAnalyser):
        def analyze(
            self, pcm16: bytes, sample_rate_hz: int, *, language: str | None = None,
        ) -> dict[str, object]:
            return record

    seen, session = _voice_turn(monkeypatch, data_dir, Disgust())
    assert [m for m in seen[0] if "may sound disgusted (about 95%)" in str(m.get("content"))]

    transport = voice._RecordingTransport.current  # pyright: ignore[reportPrivateUsage]
    assert transport is not None
    pages = [client.get("/api/sessions"), client.get(f"/api/sessions/{session}")]
    assert [page.status_code for page in pages] == [200, 200]
    assert WORDS in pages[1].text
    shown = "\n".join(
        [json.dumps(transport.output_processor.messages, default=str), *(p.text for p in pages)]
    ).lower()
    for words in (
        *NOTE_WORDS, r"disgust", r"\b95\b", r"0\.95", r"top_label", r"label_set",
        r"ser\.utterance", r"emotion(?!-voice-)",
    ):
        assert not re.search(words, shown), words


#: Modules that turn a reading into words for the user, so nothing may serve them yet:
#: the SER ML Lead's rule is no tone label shown to users until the model is fixed.
_LABELS_FOR_USERS = ("therapy.dialogue.rehearsal", "therapy.session.emotion_timeline")


def test_nothing_the_app_runs_imports_a_module_that_shows_the_user_a_tone_label() -> None:
    import ast

    import therapy

    root = Path(therapy.__file__).parent
    importers: list[str] = []
    for path in root.rglob("*.py"):
        module = "therapy." + ".".join(path.relative_to(root).with_suffix("").parts)
        if module in _LABELS_FOR_USERS:
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = (
                [alias.name for alias in node.names] if isinstance(node, ast.Import)
                else [node.module or ""] if isinstance(node, ast.ImportFrom) else []
            )
            if any(name.startswith(_LABELS_FOR_USERS) for name in names):
                importers.append(module)
    assert importers == []


@pytest.mark.parametrize(
    "durable_voice", [True, False], ids=["durable", "older-client"]
)
def test_a_voice_message_is_analysed_and_its_reading_stored_with_it(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, durable_voice: bool
) -> None:
    """Through the real intake: the message's own audio is analysed once, and kept with it."""
    analyser = FakeAnalyser(["ok"])
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setenv(SWITCH, "1")

    def from_environment(env: object) -> FakeAnalyser:
        return analyser

    monkeypatch.setattr(pipeline, "analyser_from_environment", from_environment)
    monkeypatch.setattr(pipeline, "SmallWebRTCTransport", voice._RecordingTransport)  # pyright: ignore[reportPrivateUsage]
    _stub_whisper(monkeypatch, data_dir, [(WORDS, "en", 0.99)])

    async def deliver(handler: object, transport: object) -> None:
        await voice._deliver_audio_turn(handler, transport, "emotion-intake")  # type: ignore[arg-type]
        for _ in range(100):
            if WORDS in voice._stored_user_turn_texts():  # pyright: ignore[reportPrivateUsage]
                break
            await asyncio.sleep(0.05)
        readings = pipeline._emotion_readings.get(str(data_dir))  # pyright: ignore[reportPrivateUsage]
        assert readings is not None
        assert await asyncio.to_thread(readings.wait_idle, 5)

    try:
        voice._run_bot_with_delivery(monkeypatch, deliver, durable_voice=durable_voice)  # type: ignore[arg-type]
    finally:
        held = pipeline._emotion_readings.pop(str(data_dir), None)  # pyright: ignore[reportPrivateUsage]
        if held is not None:
            held.close()
    asyncio.run(pipeline.drain_session_finalizers(5.0))

    assert analyser.calls == ([(PCM, 16_000)] if durable_voice else [])
    store = MemoryStore(data_dir)
    (turn,) = [
        row["id"]
        for session in store.sessions()
        for row in store.session_transcript(str(session["id"]))
        if row["role"] == "user" and row["text"] == WORDS
    ]
    assert isinstance(turn, int)
    assert [reading["status"] for reading in store.emotion_readings(turn)] == (["ok"] if durable_voice else [])


def test_a_voice_message_without_a_turn_id_is_answered_but_not_analysed(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    """With no client turn id there is no identity to bind a reading to, so none is made."""
    analyser = FakeAnalyser(["ok"])
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setenv(SWITCH, "1")

    def from_environment(env: object) -> FakeAnalyser:
        return analyser

    monkeypatch.setattr(pipeline, "analyser_from_environment", from_environment)
    monkeypatch.setattr(pipeline, "SmallWebRTCTransport", voice._RecordingTransport)  # pyright: ignore[reportPrivateUsage]
    voice._simulate_stt_on_release(monkeypatch, WORDS)  # pyright: ignore[reportPrivateUsage]
    pcm = base64.b64encode(PCM).decode("ascii")

    async def deliver(handler: Any, transport: object) -> None:
        for piece in (
            {"phase": "begin", "seq": 0},
            {"phase": "chunk", "seq": 1, "pcm": pcm},
            {"phase": "end", "seq": 2},
        ):
            await handler(
                transport,
                {"type": "audio_turn", "rate": 16_000, **piece},
                "test-client",
            )
        for _ in range(100):
            if WORDS in voice._stored_user_turn_texts():  # pyright: ignore[reportPrivateUsage]
                break
            await asyncio.sleep(0.05)
        assert WORDS in voice._stored_user_turn_texts()  # pyright: ignore[reportPrivateUsage]

    try:
        voice._run_bot_with_delivery(monkeypatch, deliver, durable_voice=False)  # pyright: ignore[reportPrivateUsage]
    finally:
        held = pipeline._emotion_readings.pop(str(data_dir), None)  # pyright: ignore[reportPrivateUsage]
        if held is not None:
            held.close()
    asyncio.run(pipeline.drain_session_finalizers(5.0))

    assert analyser.calls == []


def test_only_detected_english_from_the_same_session_gets_a_note(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path,
) -> None:
    monkeypatch.setenv("THERAPY_SER_LANGUAGE", "en")
    analyser = FakeAnalyser()
    utterances = (
        (WORDS, "en", 0.99),
        ("Estoy contento porque hoy salió el sol.", "es", 0.99),
        ("Hoje eu quero caminhar com os meus amigos.", "pt", 0.99),
        ("These words do not prove the language.", "en", 0.4),
    )
    seen, session = _voice_turn(monkeypatch, data_dir, analyser, utterances=utterances)
    assert analyser.languages == ["en"]
    assert [any(_note_words_in(str(message)) for message in request) for request in seen] == [
        True, False, False, False,
    ]
    store = MemoryStore(data_dir)
    user_rows = [row["id"] for row in store.session_turns(session) if row["role"] == "user"]
    assert len(user_rows) == 4
    assert [len(store.emotion_readings(row)) for row in user_rows if isinstance(row, int)] == [1, 0, 0, 0]


@pytest.mark.parametrize("reason", ["other_pcm", "redacted"])
def test_a_ready_note_cannot_follow_replacement_audio_or_words(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, reason: str,
) -> None:
    analyser = FakeAnalyser()
    seen, session = _voice_turn(
        monkeypatch, data_dir, analyser,
        decoded_pcm=b"\x20\x03\xe0\xfc" * 800 if reason == "other_pcm" else PCM,
        redact_before_reconcile="[redacted]" if reason == "redacted" else None,
    )
    assert [any(_note_words_in(str(message)) for message in request) for request in seen] == [False]
    store = MemoryStore(data_dir)
    (row,) = [row["id"] for row in store.session_turns(session) if row["role"] == "user"]
    assert isinstance(row, int)
    assert store.emotion_readings(row) == []


@pytest.mark.parametrize("pin_writer", [False, True], ids=["available", "held"])
def test_a_ready_note_dispatches_while_a_writer_holds_the_committed_database(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, pin_writer: bool,
) -> None:
    goal = "Plant orange tulips in the garden"
    assert UserModel(data_dir).add_user_statement("goal", goal) is not None

    seen, _ = _voice_turn(monkeypatch, data_dir, FakeAnalyser(), pin_writer=pin_writer)

    (messages,) = seen
    assert any("voice may sound sad" in str(message) for message in messages)
    assert messages[-1] == {"role": "user", "content": WORDS}
    assert any(goal in str(message.get("content")) for message in messages) is (not pin_writer)


def test_a_failed_anchor_read_preserves_the_reply_without_the_note(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path,
) -> None:
    attempted: list[EmotionAnchor] = []

    def fail_confirmation(
        _store: MemoryStore, _session: str, anchors: tuple[EmotionAnchor, ...],
    ) -> None:
        attempted.extend(anchors)
        raise sqlite3.OperationalError("emotion anchor read is busy")

    def fail_write(*_args: object, **_kwargs: object) -> None:
        raise sqlite3.OperationalError("emotion write is busy")

    monkeypatch.setattr(MemoryStore, "session_turns_with_emotion_anchors", fail_confirmation)
    monkeypatch.setattr(MemoryStore, "add_emotion_reading", fail_write)
    requests, session = _voice_turn(monkeypatch, data_dir, FakeAnalyser(["ok"]))

    (anchor,) = attempted
    assert anchor.session_id == session
    (messages,) = requests
    assert messages[-1] == {"role": "user", "content": WORDS}
    assert not _note_words_in(json.dumps(messages))
    assert MemoryStore(data_dir).emotion_readings(anchor.turn_id) == []


def test_verified_recording_dispatches_while_stream_result_is_held(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path,
) -> None:
    from therapy.memory.store import EmotionRecording

    release = threading.Event()
    claimed: list[tuple[str, EmotionRecording, str | None]] = []

    class AcceptedStream(FakeAnalyser):
        def analyze_recording(
            self, account_id: str, recording: EmotionRecording, pcm: bytes, language: str | None,
        ) -> tuple[str, dict[str, object]]:
            assert recording.audio_from(pcm, recording.sample_rate) == PCM
            claimed.append((account_id, recording, language))
            self.entered.set()
            assert release.wait(5)
            return "stream", ser_record("language_unproven")

    analyser = AcceptedStream()

    def dispatched() -> None:
        assert claimed
        assert not release.is_set()
        release.set()

    requests, session = _voice_turn(
        monkeypatch, data_dir, analyser, pin_writer=True,
        ser_entered=analyser.entered, on_dispatch=dispatched,
    )
    assert len(requests) == 1
    assert analyser.calls == []
    (account_id, recording, language), = claimed
    assert account_id == pipeline.DEFAULT_ACCOUNT_ID
    assert language == "en"
    assert recording.session_id == session
    store = MemoryStore(data_dir)
    (row,) = [row["id"] for row in store.session_turns(session) if row["role"] == "user"]
    assert isinstance(row, int)
    assert [r["status"] for r in store.emotion_readings(row)] == ["language_unproven"]

@pytest.mark.parametrize("failure", ["held_socket", "held_hop", "fallback_full"])
def test_llm_dispatches_while_sidecar_fault_is_held(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, failure: str, metric_calls: list[MetricCall],
) -> None:
    import hashlib

    from tests.utils.fake_ser import StreamingModel
    from therapy.perception.ser_client import SidecarAnalyser
    from therapy.perception.ser_streaming import StreamingService
    from therapy.perception.ser_wire import SerClient

    socket_path = tmp_path / "fault.sock"
    monkeypatch.setenv("THERAPY_SER_SOCKET", str(socket_path))
    entered = threading.Event()
    release = threading.Event()
    model = StreamingModel()
    saturated: list[asyncio.Task[dict[str, Any]]] = []

    @asynccontextmanager
    async def held(session: str) -> AsyncGenerator[None]:
        async with AsyncExitStack() as stack:
            if failure == "held_socket":
                async def hang(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
                    try:
                        assert await reader.read(1)
                        entered.set()
                        await asyncio.to_thread(release.wait, 5)
                    finally:
                        writer.close()
                        await writer.wait_closed()

                server = await asyncio.start_unix_server(hang, path=socket_path)
                await stack.enter_async_context(server)
            else:
                await stack.enter_async_context(StreamingService(model).listen(socket_path))
                if failure == "held_hop":
                    client = await stack.enter_async_context(SerClient(socket_path))
                    key = (pipeline.DEFAULT_ACCOUNT_ID, session, "emotion-voice-1", MemoryStore(data_dir).transcript_generation())
                    assert (await client.request("open", key, rate=16_000))["state"] == "open"
                    await client.request("push_pcm", key, seq=0, pcm=PCM)
                    await client.request("accepted_end", key, rate=16_000, samples=len(PCM)//2, digest=hashlib.sha256(PCM).hexdigest())
                else:
                    for i in range(3):
                        client = await stack.enter_async_context(SerClient(socket_path))
                        key = ("other-account", "conversation", str(i), "gen")
                        saturated.append(asyncio.create_task(client.request("fallback", key, pcm=PCM, rate=16_000, language="en")))
                    async with asyncio.timeout(4):
                        while not any(n == "therapy_ser_fallback_queue_depth" and v == 2 for n, v, _ in metric_calls):
                            await asyncio.sleep(0.005)
            try:
                yield
            finally:
                release.set()
                model.release.set()
                await asyncio.gather(*saturated, return_exceptions=True)

    def dispatched() -> None:
        assert not release.is_set()
        if failure == "fallback_full":
            assert len(saturated) == 3
            assert all(not task.done() for task in saturated)
        release.set()
        model.release.set()

    analyser = SidecarAnalyser({"THERAPY_SER_SOCKET": str(socket_path)})
    requests, _ = _voice_turn(
        monkeypatch, data_dir, analyser, fault=held, on_dispatch=dispatched,
        ser_entered=entered if failure == "held_socket" else model.entered,
    )
    assert len(requests) == 1
    durations = [v for n, v, _ in metric_calls if n == "therapy_ser_boundary_seconds"]
    assert len(durations) == 1
    assert durations[0] < 0.1
    if failure == "fallback_full":
        assert any(n == "therapy_ser_shed_total" and a == {"reason": "queue_full"} for n, _, a in metric_calls)
        outcomes = [a for n, _, a in metric_calls if n == "therapy_ser_turns_total"]
        assert outcomes == [{"path": "offline", "status": "shed"}]
