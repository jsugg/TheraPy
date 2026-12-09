# ruff: noqa: F403, F405
from __future__ import annotations

import pytest

pytest.importorskip("pipecat")

from tests.utils.pipecat_frames_harness import *


def test_run_bot_drives_typed_turn_without_raw_audio_reaching_llm(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    del data_dir
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setattr(pipeline, "SmallWebRTCTransport", _FakeTransport)

    real_runner = WorkerRunner

    class _DrivingRunner:
        """Queue one app turn, microphone frame, and terminal frame."""

        def __init__(self, *, handle_sigint: bool) -> None:
            self._runner = real_runner(handle_sigint=handle_sigint)
            self._worker: PipelineWorker | None = None

        async def add_workers(self, worker: PipelineWorker) -> None:
            self._worker = worker
            await self._runner.add_workers(worker)

        async def run(self) -> None:
            worker = self._worker
            transport = _FakeTransport.current
            assert worker is not None
            assert transport is not None
            handler_value = transport.handlers["on_app_message"]
            assert callable(handler_value)
            handler = cast(_AppMessageHandler, handler_value)
            await handler(transport, {"type": "client_ready"}, "test-client")
            await handler(
                transport,
                {"type": "voice_replies", "enabled": False},
                "test-client",
            )
            await handler(
                transport,
                {"type": "reply_language", "language": "es"},
                "test-client",
            )
            await handler(
                transport,
                {"type": "user_text", "text": "Hoy me siento cansado y sin energía."},
                "test-client",
            )
            await worker.queue_frames(
                [
                    InputAudioRawFrame(
                        audio=b"\x00\x00", sample_rate=16_000, num_channels=1
                    ),
                    EndFrame(),
                ]
            )
            await self._runner.run()

    monkeypatch.setattr(pipeline, "WorkerRunner", _DrivingRunner)

    add_turn_calls: list[tuple[str, str, str]] = []
    real_add_turn = pipeline.MemoryStore.add_turn

    def add_turn_spy(
        store: pipeline.MemoryStore,
        session_id: str,
        role: str,
        modality: str,
        language: str,
        text: str,
        *,
        audio: bytes | None = None,
        sample_rate: int = 16_000,
    ) -> int:
        add_turn_calls.append((role, modality, language))
        return real_add_turn(
            store,
            session_id,
            role,
            modality,
            language,
            text,
            audio=audio,
            sample_rate=sample_rate,
        )

    monkeypatch.setattr(pipeline.MemoryStore, "add_turn", add_turn_spy)
    real_commit_answer = pipeline.MemoryStore.commit_answer

    def commit_answer_spy(
        store: pipeline.MemoryStore,
        session_id: str,
        answers_turn_id: int,
        modality: str,
        language: str,
        text: str,
        *,
        claims: Mapping[str, str] | None = None,
        covered_turn_ids: tuple[int, ...] = (),
        reconnect_token: str | None = None,
    ) -> VoiceReplyWriteResult:
        add_turn_calls.append(("assistant", modality, language))
        return real_commit_answer(
            store, session_id, answers_turn_id, modality, language, text, claims=claims,
            covered_turn_ids=covered_turn_ids, reconnect_token=reconnect_token,
        )

    monkeypatch.setattr(pipeline.MemoryStore, "commit_answer", commit_answer_spy)

    llm_frames: list[type[Frame]] = []
    real_process = pipeline.DeterministicTestLLM.process_frame

    async def process_spy(
        llm: pipeline.DeterministicTestLLM,
        frame: Frame,
        direction: FrameDirection,
    ) -> None:
        llm_frames.append(type(frame))
        await real_process(llm, frame, direction)

    monkeypatch.setattr(pipeline.DeterministicTestLLM, "process_frame", process_spy)

    connection = cast(SmallWebRTCConnection, _FakeConnection())
    with finalizing_runner(5.0) as scenario_runner:
        scenario_runner.run(pipeline.run_bot(connection, new_session=True))

    assert ("user", "text", "es") in add_turn_calls
    assert ("assistant", "text", "es") in add_turn_calls
    assert llm_frames
    assert InputAudioRawFrame not in llm_frames
def test_run_bot_does_not_persist_session_until_user_turn(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setattr(pipeline, "SmallWebRTCTransport", _FakeTransport)
    store = pipeline.MemoryStore(data_dir)
    real_runner = WorkerRunner

    class _ConnectOnlyRunner:
        """Open the data channel, then disconnect without a user turn."""

        def __init__(self, *, handle_sigint: bool) -> None:
            self._runner = real_runner(handle_sigint=handle_sigint)
            self._worker: PipelineWorker | None = None

        async def add_workers(self, worker: PipelineWorker) -> None:
            self._worker = worker
            await self._runner.add_workers(worker)

        async def run(self) -> None:
            worker = self._worker
            transport = _FakeTransport.current
            assert worker is not None
            assert transport is not None
            handler_value = transport.handlers["on_app_message"]
            assert callable(handler_value)
            handler = cast(_AppMessageHandler, handler_value)

            assert store.sessions() == []
            await handler(transport, {"type": "client_ready"}, "test-client")
            assert store.sessions() == []
            await worker.queue_frames([EndFrame()])
            await self._runner.run()

    monkeypatch.setattr(pipeline, "WorkerRunner", _ConnectOnlyRunner)

    connection = cast(SmallWebRTCConnection, _FakeConnection())
    with finalizing_runner(5.0) as scenario_runner:
        scenario_runner.run(pipeline.run_bot(connection, new_session=True))

    assert store.sessions() == []
def test_run_bot_sends_one_transcript_for_a_paused_spoken_turn(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    """One spoken message, split by a thinking pause, must reach the client whole.

    A pause mid-sentence makes VAD cut the utterance into two segments, so STT
    decodes it in two pieces and pushes two `TranscriptionFrame`s. `TurnRelay`
    emits one transcript message per frame, so the owner sees two fragments of
    the one thing they said once — the "just some pieces arrive" report. The
    user aggregator already rejoins the pieces for the LLM (the smart-turn
    safety-net window), but nothing rejoins them for the client.

    Drives the real `run_bot` pipeline in test mode. A scripted stop analyzer
    (INCOMPLETE at the pause, COMPLETE at the end) makes the two segments one
    turn deterministically instead of asking the ONNX model to judge synthetic
    audio. Contract: one spoken turn yields exactly one user transcript carrying
    the whole message. Fails on HEAD, where two fragments reach the client.
    """
    del data_dir
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setattr(pipeline, "SmallWebRTCTransport", _FakeTransport)

    # Flipped by the runner once both fragments have aggregated; the scripted
    # analyzer holds the turn open until then. See `_scripted_one_turn_params`.
    turn_end = {"ready": False}
    monkeypatch.setattr(
        pipeline, "user_aggregator_params", lambda: _scripted_one_turn_params(turn_end)
    )
    all_transcriptions_processed = _wait_for_user_aggregator_transcriptions(
        monkeypatch, 2
    )

    real_runner = WorkerRunner
    messages: list[object] = []

    class _SplitTurnRunner:
        """One utterance VAD splits into two segments across a thinking pause."""

        def __init__(self, *, handle_sigint: bool) -> None:
            self._runner = real_runner(handle_sigint=handle_sigint)
            self._worker: PipelineWorker | None = None

        async def add_workers(self, worker: PipelineWorker) -> None:
            self._worker = worker
            await self._runner.add_workers(worker)

        async def run(self) -> None:
            worker = self._worker
            transport = _FakeTransport.current
            assert worker is not None
            assert transport is not None
            handler_value = transport.handlers["on_app_message"]
            assert callable(handler_value)
            handler = cast(_AppMessageHandler, handler_value)
            await handler(transport, {"type": "client_ready"}, "test-client")
            await handler(
                transport,
                {"type": "voice_replies", "enabled": False},
                "test-client",
            )

            output = transport.output()
            base_process = type(output).process_frame

            async def observe(frame: Frame, direction: FrameDirection) -> None:
                if isinstance(frame, OutputTransportMessageUrgentFrame):
                    messages.append(frame.message)
                await base_process(output, frame, direction)

            monkeypatch.setattr(output, "process_frame", observe)

            async def inject() -> None:
                try:
                    # SystemFrames can overtake ordinary frames in processor queues.
                    await worker.queue_frames([VADUserStartedSpeakingFrame()])
                    await asyncio.sleep(0.1)
                    await worker.queue_frames(
                        [_transcription("I have been thinking about", Language.EN)]
                    )
                    await worker.queue_frames(
                        [_transcription("what you said last week.", Language.EN)]
                    )
                    await asyncio.wait_for(
                        all_transcriptions_processed.wait(), timeout=5.0
                    )
                    turn_end["ready"] = True
                    await worker.queue_frames([VADUserStoppedSpeakingFrame()])
                    await asyncio.sleep(0.2)
                finally:
                    await worker.queue_frames([EndFrame()])

            inject_task = asyncio.create_task(inject())
            try:
                await self._runner.run()
            finally:
                await inject_task

    monkeypatch.setattr(pipeline, "WorkerRunner", _SplitTurnRunner)

    connection = cast(SmallWebRTCConnection, _FakeConnection())
    with finalizing_runner(5.0) as scenario_runner:
        scenario_runner.run(pipeline.run_bot(connection, new_session=True))

    user_transcripts: list[Mapping[str, object]] = []
    for message in messages:
        if not isinstance(message, Mapping):
            continue
        payload = cast("Mapping[str, object]", message)
        if payload.get("type") == "transcript" and payload.get("role") == "user":
            user_transcripts.append(payload)
    assert len(user_transcripts) == 1, (
        "a paused message that decoded into two fragments within one turn reached "
        f"the client as {len(user_transcripts)} separate transcripts, not one whole "
        f"message: {[payload.get('text') for payload in user_transcripts]}"
    )
    whole = user_transcripts[0].get("text")
    assert isinstance(whole, str)
    assert "I have been thinking about" in whole
    assert "what you said last week." in whole
def test_run_bot_delivers_a_long_many_fragment_spoken_turn_whole_and_replies(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    """A long spoken message, split by VAD into many fragments, is the owner's
    real complaint ("just some pieces arrive"). The happy path must hold at
    length, not only across a single two-fragment pause: one paragraph spoken as
    six fragments within one turn must reach the client as exactly one transcript
    carrying the whole paragraph, persist as exactly one voice turn (not six), and
    complete the turn with a reply — the full round trip.

    Drives the real ``run_bot`` pipeline in test mode with the shared scripted
    stop analyzer, so the six fragments aggregate into one turn deterministically
    instead of asking the ONNX model to judge synthetic audio.
    """
    del data_dir
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setattr(pipeline, "SmallWebRTCTransport", _FakeTransport)

    # Flipped by the runner once every fragment has aggregated; the scripted
    # analyzer holds the turn open until then. See `_scripted_one_turn_params`.
    turn_end = {"ready": False}
    monkeypatch.setattr(
        pipeline, "user_aggregator_params", lambda: _scripted_one_turn_params(turn_end)
    )

    fragments = [
        "I have been carrying something heavy this week",
        "and I did not know how to put it into words.",
        "Every night I lie awake replaying the same conversation,",
        "wondering whether I could have handled it differently.",
        "I think what I really need right now",
        "is to feel like someone is actually listening.",
    ]
    all_transcriptions_processed = _wait_for_user_aggregator_transcriptions(
        monkeypatch, len(fragments)
    )

    add_turn_calls: list[tuple[str, str, str]] = []
    real_add_turn = pipeline.MemoryStore.add_turn

    def add_turn_spy(
        store: pipeline.MemoryStore,
        session_id: str,
        role: str,
        modality: str,
        language: str,
        text: str,
        *,
        audio: bytes | None = None,
        sample_rate: int = 16_000,
    ) -> int:
        add_turn_calls.append((role, modality, language))
        return real_add_turn(
            store,
            session_id,
            role,
            modality,
            language,
            text,
            audio=audio,
            sample_rate=sample_rate,
        )

    monkeypatch.setattr(pipeline.MemoryStore, "add_turn", add_turn_spy)

    real_runner = WorkerRunner
    messages: list[object] = []

    class _LongTurnRunner:
        """One paragraph VAD splits into six fragments across thinking pauses."""

        def __init__(self, *, handle_sigint: bool) -> None:
            self._runner = real_runner(handle_sigint=handle_sigint)
            self._worker: PipelineWorker | None = None

        async def add_workers(self, worker: PipelineWorker) -> None:
            self._worker = worker
            await self._runner.add_workers(worker)

        async def run(self) -> None:
            worker = self._worker
            transport = _FakeTransport.current
            assert worker is not None
            assert transport is not None
            handler_value = transport.handlers["on_app_message"]
            assert callable(handler_value)
            handler = cast(_AppMessageHandler, handler_value)
            await handler(transport, {"type": "client_ready"}, "test-client")
            await handler(
                transport,
                {"type": "voice_replies", "enabled": False},
                "test-client",
            )

            output = transport.output()
            base_process = type(output).process_frame

            async def observe(frame: Frame, direction: FrameDirection) -> None:
                if isinstance(frame, OutputTransportMessageUrgentFrame):
                    messages.append(frame.message)
                await base_process(output, frame, direction)

            monkeypatch.setattr(output, "process_frame", observe)

            async def inject() -> None:
                try:
                    # Close only after every transcript crosses the real aggregator.
                    await worker.queue_frames([VADUserStartedSpeakingFrame()])
                    await asyncio.sleep(0.1)
                    for fragment in fragments:
                        await worker.queue_frames(
                            [_transcription(fragment, Language.EN)]
                        )
                    await asyncio.wait_for(
                        all_transcriptions_processed.wait(), timeout=5.0
                    )
                    turn_end["ready"] = True
                    await worker.queue_frames([VADUserStoppedSpeakingFrame()])
                    await asyncio.sleep(0.2)
                finally:
                    await worker.queue_frames([EndFrame()])

            inject_task = asyncio.create_task(inject())
            try:
                await self._runner.run()
            finally:
                await inject_task

    monkeypatch.setattr(pipeline, "WorkerRunner", _LongTurnRunner)

    connection = cast(SmallWebRTCConnection, _FakeConnection())
    with finalizing_runner(5.0) as scenario_runner:
        scenario_runner.run(pipeline.run_bot(connection, new_session=True))

    user_transcripts: list[Mapping[str, object]] = []
    for message in messages:
        if not isinstance(message, Mapping):
            continue
        payload = cast("Mapping[str, object]", message)
        if payload.get("type") == "transcript" and payload.get("role") == "user":
            user_transcripts.append(payload)
    assert len(user_transcripts) == 1, (
        "a long message split into six fragments within one turn reached the client "
        f"as {len(user_transcripts)} transcripts, not one whole message: "
        f"{[payload.get('text') for payload in user_transcripts]}"
    )
    whole = user_transcripts[0].get("text")
    assert isinstance(whole, str)
    for fragment in fragments:
        assert fragment in whole, f"the whole message dropped a fragment: {fragment!r}"

    user_voice_turns = [
        call for call in add_turn_calls if call[:2] == ("user", "voice")
    ]
    assert user_voice_turns == [("user", "voice", "en")], (
        "a long spoken turn must persist once, as one voice turn, not per fragment: "
        f"{add_turn_calls}"
    )
    [user] = user_transcripts
    store = pipeline.MemoryStore()
    with sqlite3.connect(store.db_path) as connection:
        [(answer_id,)] = connection.execute(
            "SELECT id FROM turns WHERE session_id = ? AND answers_turn_id = ?",
            (user["session_id"], user["id"]),
        ).fetchall()
    assert any(
        isinstance(message, dict)
        and cast(dict[str, object], message).get("role") == "assistant"
        and cast(dict[str, object], message).get("id") == answer_id
        for message in messages
    ), "the reply keyed to the long spoken turn was not published"
