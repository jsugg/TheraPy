# ruff: noqa: F403, F405, F722, UP037
from __future__ import annotations

import pytest

pytest.importorskip("pipecat")

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pipecat.frames.frames import OutputAudioRawFrame
    from pipecat.transports.smallwebrtc.transport import SmallWebRTCClient  # noqa: F401

    from therapy.inference.protocol import JobState

from tests.utils.pipecat_frames_harness import *


def test_shared_kokoro_skips_pipecats_redundant_ttfa_scan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Owned TTFA must not pay for Pipecat's discarded PCM rescan."""

    async def inherited_scan(
        _service: KokoroTTSService, _frame: TTSAudioRawFrame
    ) -> None:
        raise AssertionError("the inherited TTFA scanner ran")

    monkeypatch.setattr(KokoroTTSService, "process_ttfa_metrics", inherited_scan)
    service_type = pipeline._SharedVoiceKokoroTTSService  # pyright: ignore[reportPrivateUsage]
    service = object.__new__(service_type)
    frame = TTSAudioRawFrame(
        audio=b"\x00\x00" * 160, sample_rate=16_000, num_channels=1
    )

    asyncio.run(service.process_ttfa_metrics(frame))
def test_production_kokoro_uses_one_execution_for_a_multisentence_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stock synthesis retains one context across every sentence aggregate."""
    first_audio = np.array([0.1, -0.1], dtype=np.float32)
    second_audio = np.array([0.2, -0.2], dtype=np.float32)

    class _StubTokenizer:
        def phonemize(self, text: str, lang: str) -> str:
            del lang
            return text.strip()

    class _StubNativeKokoro:
        def __init__(self) -> None:
            self.calls: list[str] = []
            self.tokenizer = _StubTokenizer()
            self.completed = threading.Event()

        def _note_call(self, text: str) -> None:
            self.calls.append(text.strip())
            if len(self.calls) == 2:
                self.completed.set()

        def get_voice_style(self, name: str) -> NDArray[np.float32]:
            del name
            return np.array([1.0], dtype=np.float32)

        def _split_phonemes(self, phonemes: str) -> list[str]:
            return [phonemes]

        def _create_audio(
            self, phonemes: str, voice: NDArray[np.float32], speed: float
        ) -> tuple[NDArray[np.float32], int]:
            del voice, speed
            self._note_call(phonemes)
            return (
                second_audio if phonemes == "Second sentence." else first_audio,
                24_000,
            )

        def create_stream(
            self, text: str, *, voice: object, lang: object, speed: float
        ) -> AsyncGenerator[tuple[NDArray[np.float32], int], None]:
            del voice, lang, speed
            self._note_call(text)

            async def generate() -> AsyncGenerator[
                tuple[NDArray[np.float32], int], None
            ]:
                yield (
                    second_audio if text.strip() == "Second sentence." else first_audio,
                    24_000,
                )

            return generate()

    native = _StubNativeKokoro()

    def initialize_without_native_model(
        service: KokoroTTSService,
        *,
        settings: KokoroTTSSettings,
        stop_frame_timeout_s: float,
    ) -> None:
        TTSService.__init__(  # pyright: ignore[reportUnknownMemberType]
            service,
            push_start_frame=True,
            push_stop_frames=True,
            settings=settings,
            stop_frame_timeout_s=stop_frame_timeout_s,
        )
        vars(service)["_kokoro"] = native

    monkeypatch.setattr(KokoroTTSService, "__init__", initialize_without_native_model)
    service = pipeline._SharedVoiceKokoroTTSService(  # pyright: ignore[reportPrivateUsage]
        settings=KokoroTTSSettings(model=None, voice="af_heart", language=Language.EN)
    )
    attempts: list[str] = []

    async def note_started(
        execution: pipeline._SynthesisExecutionFrame,  # pyright: ignore[reportPrivateUsage]
    ) -> bool:
        attempts.append(execution.execution_id)
        return True

    archived: list[bytes] = []

    def archive(_turn_id: int, _claim: str | None, audio: bytes, _rate: int) -> bool:
        archived.append(audio)
        return True

    archiver = AssistantVoiceArchiver(persist=archive)
    supervisor = pipeline._SynthesisExecutionSupervisor(  # pyright: ignore[reportPrivateUsage]
        note_started
    )

    class _Collector(FrameProcessor):
        def __init__(self) -> None:
            FrameProcessor.__init__(self)  # pyright: ignore[reportUnknownMemberType]
            self.frames: list[Frame] = []

        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            await super().process_frame(frame, direction)
            self.frames.append(frame)
            await self.push_frame(frame, direction)

    collector = _Collector()
    two_audio_frames = asyncio.Event()
    collected_audio_count = 0
    real_collector_process = collector.process_frame

    async def observe_audio(frame: Frame, direction: FrameDirection) -> None:
        nonlocal collected_audio_count
        await real_collector_process(frame, direction)
        if isinstance(frame, TTSAudioRawFrame):
            collected_audio_count += 1
            if collected_audio_count == 2:
                two_audio_frames.set()

    monkeypatch.setattr(collector, "process_frame", observe_audio)

    async def scenario() -> None:
        worker = PipelineWorker(
            Pipeline([service, supervisor, archiver, collector]),
            enable_rtvi=False,
        )
        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(worker)
        running = asyncio.create_task(runner.run())
        execution = pipeline._SynthesisExecutionFrame(  # pyright: ignore[reportPrivateUsage]
            turn_id=71,
            claim_token="claim-71",
            execution_id="execution-71",
        )
        await worker.queue_frames(
            [
                execution,
                LLMFullResponseStartFrame(),
                LLMTextFrame(text="First sentence. Second sentence."),
                LLMFullResponseEndFrame(),
            ]
        )
        assert await asyncio.to_thread(native.completed.wait, 1.0), (
            "the producer did not attempt both sentence aggregates"
        )
        try:
            await asyncio.wait_for(two_audio_frames.wait(), timeout=1.0)
        except TimeoutError:
            await worker.cancel()
            await running
            return
        await worker.queue_frames([EndFrame()])
        await running

    asyncio.run(scenario())

    audio_frames = _of_type(
        [(frame, DOWN) for frame in collector.frames], TTSAudioRawFrame
    )
    contexts = {frame.context_id for frame in audio_frames}
    assert native.calls == ["First sentence.", "Second sentence."]
    assert attempts == ["execution-71"]
    assert (
        len(_of_type([(frame, DOWN) for frame in collector.frames], TTSStartedFrame))
        == 1
    )
    assert len(contexts) == 1
    played = b"".join(frame.audio for frame in audio_frames)
    expected = b"".join(
        (samples * 32767).astype(np.int16).tobytes()
        for samples in (first_audio, second_audio)
    )
    assert played == expected, "live output omitted or duplicated sentence PCM"
    assert archived == [expected], "the archive omitted or duplicated sentence PCM"
    assert (
        _of_type([(frame, DOWN) for frame in collector.frames], InterruptionFrame) == []
    )
@pytest.mark.parametrize(
    "response_boundary",
    [LLMFullResponseEndFrame(), InterruptionFrame()],
    ids=["response-end", "interruption"],
)
def test_production_kokoro_cancels_one_context_and_synthesizes_the_next(
    response_boundary: Frame,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancellation fences its response and leaves the next response usable."""
    first_audio = np.array([0.1, -0.1], dtype=np.float32)
    later_audio = np.array([0.3, -0.3], dtype=np.float32)

    class _StubTokenizer:
        def phonemize(self, text: str, lang: str) -> str:
            del lang
            return text.strip()

    class _BlockingNativeKokoro:
        def __init__(self) -> None:
            self.tokenizer = _StubTokenizer()
            self.blocked_started = asyncio.Event()
            self.blocked_finished = asyncio.Event()
            self.cancelled_tail_started = asyncio.Event()
            self.defect_release = threading.Event()
            self.loop: asyncio.AbstractEventLoop | None = None
            self.requests: list[str] = []

        def get_voice_style(self, name: str) -> NDArray[np.float32]:
            del name
            return np.array([1.0], dtype=np.float32)

        def _split_phonemes(self, phonemes: str) -> list[str]:
            return [phonemes]

        def _create_audio(
            self, phonemes: str, voice: NDArray[np.float32], speed: float
        ) -> tuple[NDArray[np.float32], int]:
            del voice, speed
            assert self.loop is not None
            sentence = phonemes.strip()
            self.requests.append(sentence)
            if sentence == "Blocked sentence.":
                self.loop.call_soon_threadsafe(self.blocked_started.set)
                self.defect_release.wait()
                self.loop.call_soon_threadsafe(self.blocked_finished.set)
            elif sentence == "Cancelled tail.":
                self.loop.call_soon_threadsafe(self.cancelled_tail_started.set)
                self.defect_release.wait()
            samples = first_audio if sentence == "First sentence." else later_audio
            return samples, 24_000

    native = _BlockingNativeKokoro()

    def initialize_without_native_model(
        service: KokoroTTSService,
        *,
        settings: KokoroTTSSettings,
        stop_frame_timeout_s: float,
    ) -> None:
        TTSService.__init__(  # pyright: ignore[reportUnknownMemberType]
            service,
            push_start_frame=True,
            push_stop_frames=True,
            settings=settings,
            stop_frame_timeout_s=stop_frame_timeout_s,
        )
        vars(service)["_kokoro"] = native

    monkeypatch.setattr(KokoroTTSService, "__init__", initialize_without_native_model)
    service = pipeline._SharedVoiceKokoroTTSService(  # pyright: ignore[reportPrivateUsage]
        settings=KokoroTTSSettings(model=None, voice="af_heart", language=Language.EN)
    )
    attempts: list[str] = []
    degraded: list[str] = []
    degraded_event = asyncio.Event()

    async def note_started(
        execution: pipeline._SynthesisExecutionFrame,  # pyright: ignore[reportPrivateUsage]
    ) -> bool:
        attempts.append(execution.execution_id)
        return True

    def note_wedged(
        execution: pipeline._SynthesisExecutionFrame,  # pyright: ignore[reportPrivateUsage]
    ) -> None:
        degraded.append(execution.execution_id)
        degraded_event.set()

    supervisor = pipeline._SynthesisExecutionSupervisor(  # pyright: ignore[reportPrivateUsage]
        note_started,
        note_wedged,
    )
    expected_first = (first_audio * 32767).astype(np.int16).tobytes()
    expected_later = (later_audio * 32767).astype(np.int16).tobytes()
    later_played = asyncio.Event()

    class _Collector(FrameProcessor):
        def __init__(self) -> None:
            FrameProcessor.__init__(self)  # pyright: ignore[reportUnknownMemberType]
            self.frames: list[Frame] = []
            self.later_audio_frames = 0

        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            await super().process_frame(frame, direction)
            self.frames.append(frame)
            if isinstance(frame, TTSAudioRawFrame) and frame.audio == expected_later:
                self.later_audio_frames += 1
                if self.later_audio_frames == 2:
                    later_played.set()
            await self.push_frame(frame, direction)

    collector = _Collector()
    context_closed = asyncio.Event()
    real_context_completed = service.on_audio_context_completed

    async def note_context_closed(context_id: str) -> None:
        await real_context_completed(context_id)
        context_closed.set()

    monkeypatch.setattr(service, "on_audio_context_completed", note_context_closed)
    active_worker: PipelineWorker | None = None
    active_run: asyncio.Task[None] | None = None

    async def scenario() -> None:
        nonlocal active_worker, active_run
        native.loop = asyncio.get_running_loop()
        worker = PipelineWorker(
            Pipeline([service, supervisor, collector]), enable_rtvi=False
        )
        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(worker)
        running = asyncio.create_task(runner.run())
        active_worker = worker
        active_run = running
        blocked = pipeline._SynthesisExecutionFrame(  # pyright: ignore[reportPrivateUsage]
            turn_id=72,
            claim_token="claim-72",
            execution_id="execution-72",
        )
        await worker.queue_frames(
            [
                blocked,
                LLMFullResponseStartFrame(),
                LLMTextFrame(text="First sentence. Blocked sentence. Cancelled tail."),
            ]
        )
        await asyncio.wait_for(native.blocked_started.wait(), timeout=1.0)
        try:
            await worker.queue_frames(
                [
                    pipeline._CancelSynthesisFrame(  # pyright: ignore[reportPrivateUsage]
                        execution_id=blocked.execution_id
                    )
                ]
            )
            await asyncio.wait_for(degraded_event.wait(), timeout=1.0)
            assert not native.blocked_finished.is_set(), (
                "deadline cancellation waited for native synthesis to finish"
            )
        finally:
            native.defect_release.set()
            await asyncio.wait_for(native.blocked_finished.wait(), timeout=1.0)
        await asyncio.wait_for(context_closed.wait(), timeout=1.0)
        assert service.get_audio_contexts() == []
        await worker.queue_frames([response_boundary])

        later = pipeline._SynthesisExecutionFrame(  # pyright: ignore[reportPrivateUsage]
            turn_id=73,
            claim_token="claim-73",
            execution_id="execution-73",
        )
        await worker.queue_frames(
            [
                later,
                LLMFullResponseStartFrame(),
                LLMTextFrame(text="Later first sentence. Later second sentence."),
                LLMFullResponseEndFrame(),
            ]
        )
        cancelled_tail_started = asyncio.create_task(
            native.cancelled_tail_started.wait()
        )
        next_response_played = asyncio.create_task(later_played.wait())
        done, pending = await asyncio.wait(
            {cancelled_tail_started, next_response_played},
            timeout=1.0,
            return_when=asyncio.FIRST_COMPLETED,
        )
        for task in pending:
            task.cancel()
        if native.cancelled_tail_started.is_set():
            await worker.queue_frames([EndFrame()])
            await running
            assert not native.cancelled_tail_started.is_set(), (
                "the cancelled response synthesized a later sentence"
            )
        if not done:
            await worker.cancel()
            await running
        assert done, "the service did not process the execution after cancellation"
        assert later_played.is_set(), (
            "the service did not process the execution after cancellation"
        )
        await worker.queue_frames([EndFrame()])
        await running

    async def run_scenario_with_cleanup() -> None:
        try:
            await scenario()
        finally:
            native.defect_release.set()
            if active_worker is not None and active_run is not None:
                if not active_run.done():
                    await active_worker.cancel()
                await active_run

    asyncio.run(run_scenario_with_cleanup())

    played = b"".join(
        frame.audio
        for frame in _of_type(
            [(frame, DOWN) for frame in collector.frames], TTSAudioRawFrame
        )
    )
    assert attempts == ["execution-72", "execution-73"]
    assert degraded == ["execution-72"], (
        "the blocked native synthesis did not degrade exactly its execution"
    )
    assert native.requests == [
        "First sentence.",
        "Blocked sentence.",
        "Later first sentence.",
        "Later second sentence.",
    ]
    assert played == expected_first + expected_later + expected_later, (
        "the kept sentences did not synthesize exactly once"
    )
def test_interrupted_canonical_reply_terminates_its_consumer_and_runs_the_next(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An interrupted recovery cannot strand the serial frame-processing task."""
    blocked_audio = np.array([0.1, -0.1], dtype=np.float32)
    later_audio = np.array([0.3, -0.3], dtype=np.float32)
    blocked_started: asyncio.Event | None = None
    blocked_native_finished: asyncio.Event | None = None
    release_blocked_native = threading.Event()
    loop: asyncio.AbstractEventLoop | None = None
    native_calls = 0

    def create_audio(
        _phonemes: str, _voice: NDArray[np.float32], _speed: float
    ) -> tuple[NDArray[np.float32], int]:
        nonlocal native_calls
        native_calls += 1
        if native_calls == 1:
            assert loop is not None
            assert blocked_started is not None
            assert blocked_native_finished is not None
            loop.call_soon_threadsafe(blocked_started.set)
            release_blocked_native.wait()
            loop.call_soon_threadsafe(blocked_native_finished.set)
            return blocked_audio, 24_000
        return later_audio, 24_000

    service = _service_with_native_kokoro(monkeypatch, create_audio)
    monkeypatch.setattr(
        service,
        "append_to_audio_context",
        TTSService.append_to_audio_context.__get__(service, TTSService),
    )

    async def note_started(
        _execution: pipeline._SynthesisExecutionFrame,  # pyright: ignore[reportPrivateUsage]
    ) -> bool:
        return True

    supervisor = pipeline._SynthesisExecutionSupervisor(  # pyright: ignore[reportPrivateUsage]
        note_started, lambda _execution: None
    )
    archived: list[tuple[int, bytes, int]] = []
    later_archived: asyncio.Event | None = None
    later_published: asyncio.Event | None = None
    scenario_loop: asyncio.AbstractEventLoop | None = None

    def archive(turn_id: int, _claim: str | None, pcm: bytes, sample_rate: int) -> bool:
        archived.append((turn_id, pcm, sample_rate))
        if turn_id == 92:
            assert scenario_loop is not None
            assert later_archived is not None
            scenario_loop.call_soon_threadsafe(later_archived.set)
        return True

    archiver = AssistantVoiceArchiver(persist=archive, text_hold_s=60.0)

    class _Collector(FrameProcessor):
        def __init__(self) -> None:
            FrameProcessor.__init__(self)  # pyright: ignore[reportUnknownMemberType]
            self.frames: list[Frame] = []
            self.audio: list[bytes] = []
            self.messages: list[dict[str, object]] = []

        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            await super().process_frame(frame, direction)
            self.frames.append(frame)
            if isinstance(frame, TTSAudioRawFrame):
                self.audio.append(frame.audio)
            elif isinstance(frame, OutputTransportMessageUrgentFrame):
                self.messages.append(frame.message)
                if frame.message.get("id") == 92:
                    assert later_published is not None
                    later_published.set()
            await self.push_frame(frame, direction)

    collector = _Collector()

    def recovery(turn_id: int, text: str) -> VoiceReplyRecovery:
        return VoiceReplyRecovery(
            assistant_turn_id=turn_id,
            session_id="canonical-session",
            client_turn_ids=(f"client-{turn_id}",),
            claim_token=f"claim-{turn_id}",
            synthesis_attempts=1,
            language="en",
            text=text,
        )

    def execution(turn_id: int) -> pipeline._SynthesisExecutionFrame:  # pyright: ignore[reportPrivateUsage]
        return pipeline._SynthesisExecutionFrame(  # pyright: ignore[reportPrivateUsage]
            turn_id=turn_id,
            claim_token=f"claim-{turn_id}",
            execution_id=f"execution-{turn_id}",
        )

    def transcript(turn_id: int, text: str) -> OutputTransportMessageUrgentFrame:
        return OutputTransportMessageUrgentFrame(
            message={
                "type": "transcript",
                "role": "assistant",
                "text": text,
                "language": "en",
                "id": turn_id,
                "session_id": "canonical-session",
                "audio_pending": True,
                "_synthesis_id": f"execution-{turn_id}",
            }
        )

    async def scenario() -> None:
        nonlocal blocked_started, blocked_native_finished, later_archived, loop
        nonlocal later_published, scenario_loop
        loop = asyncio.get_running_loop()
        scenario_loop = loop
        blocked_started = asyncio.Event()
        blocked_native_finished = asyncio.Event()
        later_archived = asyncio.Event()
        later_published = asyncio.Event()
        worker = PipelineWorker(
            Pipeline([service, supervisor, archiver, collector]), enable_rtvi=False
        )
        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(worker)
        running = asyncio.create_task(runner.run())
        consumer_a: asyncio.Task[bool] | None = None
        producer_a: asyncio.Task[None] | None = None
        call_a: asyncio.Future[tuple[NDArray[np.float32], int]] | None = None
        try:
            recovery_a = recovery(91, "Canonical response A. Blocked tail.")
            start_a, text_a, _end_a = pipeline._canonical_reply_response_frames(  # pyright: ignore[reportPrivateUsage]
                recovery_a
            )
            await worker.queue_frames(
                [execution(91), transcript(91, recovery_a.text), start_a, text_a]
            )
            blocked_result = asyncio.create_task(blocked_started.wait())
            started, _pending = await asyncio.wait({blocked_result}, timeout=1.0)
            assert blocked_result in started, (
                "canonical response A never entered native synthesis; "
                f"frames={[type(frame).__name__ for frame in collector.frames]!r}, "
                f"consumers={list(service._context_consumers)!r}, "  # pyright: ignore[reportPrivateUsage]
                f"native={list(service._context_native_work)!r}"  # pyright: ignore[reportPrivateUsage]
            )
            [consumer_a] = service._context_consumers.values()  # pyright: ignore[reportPrivateUsage]
            [work_a] = service._context_native_work.values()  # pyright: ignore[reportPrivateUsage]
            [producer_a] = work_a.producers
            [call_a] = work_a.calls
            producer_stopped = asyncio.Event()
            producer_a.add_done_callback(lambda _task: producer_stopped.set())

            await worker.queue_frame(InterruptionFrame())
            await asyncio.wait_for(producer_stopped.wait(), timeout=1.0)
            assert producer_a.cancelled(), (
                "the interrupted native producer kept running"
            )

            recovery_b = recovery(92, "Canonical response B.")
            await worker.queue_frames(
                [
                    execution(92),
                    transcript(92, recovery_b.text),
                    *pipeline._canonical_reply_response_frames(  # pyright: ignore[reportPrivateUsage]
                        recovery_b
                    ),
                ]
            )
            later_result = asyncio.create_task(later_archived.wait())
            done, _pending = await asyncio.wait({later_result}, timeout=1.0)
            assert later_result in done, (
                "response B never archived after response A's producer was cancelled; "
                f"consumer_a_done={consumer_a.done()}"
            )
            await asyncio.wait_for(later_published.wait(), timeout=1.0)

            expected_b = (later_audio * 32767).astype(np.int16).tobytes()
            assert archived == [(92, expected_b, 24_000)]
            assert collector.audio == [expected_b]
            assert [
                message
                for message in collector.messages
                if message.get("id") == recovery_b.assistant_turn_id
            ] == [
                {
                    "type": "transcript",
                    "role": "assistant",
                    "text": recovery_b.text,
                    "language": "en",
                    "id": recovery_b.assistant_turn_id,
                    "session_id": recovery_b.session_id,
                    "has_audio": True,
                }
            ]
            assert not call_a.done(), (
                "producer cancellation falsely released response A's native call"
            )
            assert call_a in work_a.calls

            release_blocked_native.set()
            await asyncio.wait_for(blocked_native_finished.wait(), timeout=1.0)
            call_finished = asyncio.Event()
            call_a.add_done_callback(lambda _future: call_finished.set())
            await asyncio.wait_for(call_finished.wait(), timeout=1.0)

            await worker.queue_frame(EndFrame())
            run_done, _pending = await asyncio.wait({running}, timeout=1.0)
            assert running in run_done, "EndFrame did not complete the pipeline worker"
            await running

            assert consumer_a.done()
            assert producer_a.done()
            assert not service._context_consumers  # pyright: ignore[reportPrivateUsage]
            assert all(
                not work.producers
                for work in service._context_native_work.values()  # pyright: ignore[reportPrivateUsage]
            )
            unfinished_tts_tasks = [
                task.get_name()
                for task in asyncio.all_tasks()
                if not task.done()
                and task is not asyncio.current_task()
                and task.get_name().startswith(
                    ("therapy-tts-context-", "therapy-tts-native-")
                )
            ]
            assert unfinished_tts_tasks == []
        finally:
            release_blocked_native.set()
            if not running.done():
                await worker.cancel()
            await running

    asyncio.run(scenario())
def test_pre_start_cancelled_native_producer_terminates_its_consumer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A producer cancelled at ownership cannot strand the serial worker."""
    later_audio = np.array([0.3, -0.3], dtype=np.float32)
    native_calls = 0

    def create_audio(
        _phonemes: str, _voice: NDArray[np.float32], _speed: float
    ) -> tuple[NDArray[np.float32], int]:
        nonlocal native_calls
        native_calls += 1
        return later_audio, 24_000

    service = _service_with_native_kokoro(monkeypatch, create_audio)
    monkeypatch.setattr(
        service,
        "append_to_audio_context",
        TTSService.append_to_audio_context.__get__(service, TTSService),
    )

    async def note_started(
        _execution: pipeline._SynthesisExecutionFrame,  # pyright: ignore[reportPrivateUsage]
    ) -> bool:
        return True

    supervisor = pipeline._SynthesisExecutionSupervisor(  # pyright: ignore[reportPrivateUsage]
        note_started, lambda _execution: None
    )
    archived: list[tuple[int, bytes, int]] = []

    def archive(turn_id: int, _claim: str | None, pcm: bytes, sample_rate: int) -> bool:
        archived.append((turn_id, pcm, sample_rate))
        return True

    archiver = AssistantVoiceArchiver(persist=archive, text_hold_s=60.0)

    class _Collector(FrameProcessor):
        def __init__(self) -> None:
            FrameProcessor.__init__(self)  # pyright: ignore[reportUnknownMemberType]
            self.audio: list[bytes] = []
            self.messages: list[dict[str, object]] = []
            self.later_published: asyncio.Event | None = None

        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            await super().process_frame(frame, direction)
            if isinstance(frame, TTSAudioRawFrame):
                self.audio.append(frame.audio)
            elif isinstance(frame, OutputTransportMessageUrgentFrame):
                self.messages.append(frame.message)
                if frame.message.get("id") == 102:
                    assert self.later_published is not None
                    self.later_published.set()
            await self.push_frame(frame, direction)

    collector = _Collector()

    def execution(turn_id: int) -> pipeline._SynthesisExecutionFrame:  # pyright: ignore[reportPrivateUsage]
        return pipeline._SynthesisExecutionFrame(  # pyright: ignore[reportPrivateUsage]
            turn_id=turn_id,
            claim_token=f"claim-{turn_id}",
            execution_id=f"execution-{turn_id}",
        )

    def recovery(turn_id: int, text: str) -> VoiceReplyRecovery:
        return VoiceReplyRecovery(
            assistant_turn_id=turn_id,
            session_id="pre-start-cancel-session",
            client_turn_ids=(f"client-{turn_id}",),
            claim_token=f"claim-{turn_id}",
            synthesis_attempts=1,
            language="en",
            text=text,
        )

    def transcript(recovery: VoiceReplyRecovery) -> OutputTransportMessageUrgentFrame:
        return OutputTransportMessageUrgentFrame(
            message={
                "type": "transcript",
                "role": "assistant",
                "text": recovery.text,
                "language": recovery.language,
                "id": recovery.assistant_turn_id,
                "session_id": recovery.session_id,
                "audio_pending": True,
                "_synthesis_id": f"execution-{recovery.assistant_turn_id}",
            }
        )

    original_create_task = asyncio.create_task

    async def scenario() -> None:
        producer_owned = asyncio.Event()
        consumer_finished = asyncio.Event()
        collector.later_published = asyncio.Event()
        producer_a: asyncio.Task[object] | None = None
        consumer_a: asyncio.Task[bool] | None = None

        def create_task(
            coroutine: Coroutine[object, object, object], name: str | None = None
        ) -> asyncio.Task[object]:
            nonlocal consumer_a, producer_a
            task = original_create_task(coroutine, name=name)
            if name is not None and name.startswith("therapy-tts-native-"):
                if producer_a is None:
                    producer_a = task
                    [consumer_a] = service._context_consumers.values()  # pyright: ignore[reportPrivateUsage]
                    consumer_a.add_done_callback(lambda _task: consumer_finished.set())
                    task.cancel()
                    producer_owned.set()
            return task

        monkeypatch.setattr(asyncio, "create_task", create_task)
        worker = PipelineWorker(
            Pipeline([service, supervisor, archiver, collector]), enable_rtvi=False
        )
        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(worker)
        running = original_create_task(runner.run())
        try:
            recovery_a = recovery(
                101, "Cancelled before native synthesis. This tail remains pending."
            )
            start_a, text_a, _end_a = pipeline._canonical_reply_response_frames(  # pyright: ignore[reportPrivateUsage]
                recovery_a
            )
            await worker.queue_frames(
                [execution(101), transcript(recovery_a), start_a, text_a]
            )
            await asyncio.wait_for(producer_owned.wait(), timeout=1.0)
            await worker.queue_frame(InterruptionFrame())
            await asyncio.wait_for(consumer_finished.wait(), timeout=1.0)

            recovery_b = recovery(102, "The next response completes.")
            await worker.queue_frames(
                [
                    execution(102),
                    transcript(recovery_b),
                    *pipeline._canonical_reply_response_frames(  # pyright: ignore[reportPrivateUsage]
                        recovery_b
                    ),
                ]
            )
            await asyncio.wait_for(collector.later_published.wait(), timeout=1.0)

            await worker.queue_frame(EndFrame())
            await asyncio.wait_for(running, timeout=1.0)
        finally:
            if not running.done():
                await worker.cancel()
            await running

        assert producer_a is not None
        assert producer_a.cancelled()
        assert consumer_a is not None
        assert consumer_a.done()

    asyncio.run(scenario())

    expected_b = (later_audio * 32767).astype(np.int16).tobytes()
    assert native_calls == 1, "the pre-start-cancelled producer entered native code"
    assert archived == [(102, expected_b, 24_000)]
    assert collector.audio == [expected_b]
    assert [message for message in collector.messages if message.get("id") == 102] == [
        {
            "type": "transcript",
            "role": "assistant",
            "text": "The next response completes.",
            "language": "en",
            "id": 102,
            "session_id": "pre-start-cancel-session",
            "has_audio": True,
        }
    ]
def test_ttfa_monitor_records_ttfa_exactly_once_per_turn(
    monkeypatch: pytest.MonkeyPatch, metric_calls: list[MetricCall]
) -> None:
    clock = _Clock(10.0)
    # Patched on `pipeline.clock`, not on `pipeline.time`. The code under test
    # reads its clock through `therapy.observability.clock` now, so patching
    # the `time` module as `pipeline` sees it substitutes a name nothing
    # consults -- the script silently stops arriving and the test runs on the
    # real clock, failing later as a wrong value rather than at the seam.
    monkeypatch.setattr(pipeline.clock, "now", clock)
    monitor = TTFAMonitor()
    _capture(monkeypatch, monitor)
    asyncio.run(monitor.process_frame(UserStoppedSpeakingFrame(), DOWN))  # turn starts
    clock.value = 10.5
    audio = TTSAudioRawFrame(audio=b"\x00\x00", sample_rate=16_000, num_channels=1)
    asyncio.run(monitor.process_frame(audio, DOWN))  # first audio → record once
    clock.value = 11.0
    asyncio.run(monitor.process_frame(audio, DOWN))  # second audio → no re-record
    ttfa = _named(metric_calls, "therapy_turn_ttfa_seconds")
    assert len(ttfa) == 1
    assert ttfa[0]["mode"] == "cold"  # first reply pays warm-up honestly
def test_archiver_does_not_advertise_audio_when_publication_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A fenced stale generation cannot publish a nonexistent player."""
    events: list[tuple[str, dict[str, object]]] = []

    def record_event(name: str, **attrs: object) -> None:
        events.append((name, attrs))

    monkeypatch.setattr(pipeline, "emit_event", record_event)
    archiver = AssistantVoiceArchiver(
        persist=lambda _turn_id, _claim, _audio, _rate: False,
    )
    pushed = _capture(monkeypatch, archiver)

    asyncio.run(_start_synthesis(archiver, "stale"))
    asyncio.run(
        archiver.process_frame(_tts_audio(b"\x01\x02", context_id="stale"), DOWN)
    )
    asyncio.run(archiver.process_frame(_assistant_transcript(), DOWN))
    asyncio.run(archiver.process_frame(TTSStoppedFrame(context_id="stale"), DOWN))

    transcript = _of_type(pushed, OutputTransportMessageUrgentFrame)[0]
    assert "has_audio" not in transcript.message
    assert [
        (name, attrs.get("outcome"))
        for name, attrs in events
        if name == "voice.reply_archived"
    ] == [("voice.reply_archived", "archive_failed")]
def test_archiver_attaches_a_spoken_reply_to_its_turn(
    monkeypatch: pytest.MonkeyPatch, metric_calls: list[MetricCall]
) -> None:
    """The reply is already recorded as turn 7 upstream; its speech arrives here
    as two TTS chunks and is flushed as one utterance, keyed to that turn, when
    the output reports the bot stopped speaking."""
    archiver, archived, pushed, _ = _recording_archiver(monkeypatch)

    asyncio.run(_start_synthesis(archiver, "reply-1"))
    asyncio.run(archiver.process_frame(_tts_audio(b"\x01\x02"), DOWN))
    asyncio.run(archiver.process_frame(_tts_audio(b"\x03\x04"), DOWN))
    source_transcript = _assistant_transcript()
    asyncio.run(archiver.process_frame(source_transcript, DOWN))
    assert archived == []  # nothing persists until the utterance is complete
    # AC-4: the reply is not shown before the control it needs can exist.
    assert _of_type(pushed, OutputTransportMessageUrgentFrame) == []
    asyncio.run(archiver.process_frame(TTSStoppedFrame(context_id="reply-1"), DOWN))

    assert archived == [(7, b"\x01\x02\x03\x04", 24_000)]
    transcripts = _of_type(pushed, OutputTransportMessageUrgentFrame)
    assert len(transcripts) == 1
    assert transcripts[0].message["type"] == "transcript"
    assert transcripts[0].message.get("id") == source_transcript.message.get("id")
    assert transcripts[0].message["has_audio"] is True
    assert "audio_pending" not in transcripts[0].message
    # The archiver only observes — every frame still flows on to the transport.
    assert len(_of_type(pushed, TTSAudioRawFrame)) == 2
    assert _of_type(pushed, TTSStoppedFrame)
    assert [
        type(frame)
        for frame, _ in pushed
        if isinstance(frame, (TTSStartedFrame, TTSAudioRawFrame, TTSStoppedFrame))
    ] == [TTSStartedFrame, TTSAudioRawFrame, TTSAudioRawFrame, TTSStoppedFrame]


@dataclass
class LivePlayout:
    messages: list[dict[str, object]]
    received: bytes
    archived: list[tuple[bytes, int]]
    events: list[str]
    ended_before_teardown: bool
    stream_samples: int | None


def run_live_playout(pcm: bytes, stop: str) -> LivePlayout:
    archived: list[tuple[bytes, int]] = []

    def persist(_turn: int, _claim: str | None, audio: bytes, rate: int) -> bool:
        archived.append((audio, rate))
        return True

    received = bytearray()
    events: list[str] = []
    ended_before_teardown = False

    class Client(_InMemorySmallWebRTCClient):
        async def send_message(self, frame: OutputTransportMessageUrgentFrame) -> None:
            await super().send_message(frame)
            if frame.message.get("type") == "answer_playout":
                events.append(str(frame.message.get("phase")))

        async def write_audio_frame(self, frame: OutputAudioRawFrame) -> bool:
            if isinstance(frame, TTSAudioRawFrame):
                events.append("audio")
                if stop == "dropped" or (stop == "last_dropped" and len(received) + len(frame.audio) >= len(pcm)):
                    return False
                received.extend(frame.audio)
            return True

    client = Client()
    output = SmallWebRTCOutputTransport(
        cast("SmallWebRTCClient", client),
        TransportParams(audio_out_enabled=True, audio_out_sample_rate=24_000),
    )
    archiver = AssistantVoiceArchiver(persist=persist)
    archiver.bind_live_playout(output, lambda: "original")

    async def scenario() -> None:
        nonlocal ended_before_teardown
        client.disconnected = asyncio.Event()
        client.message_sent = asyncio.Event()
        worker = PipelineWorker(Pipeline([archiver, output]), enable_rtvi=False)
        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(worker)
        running = asyncio.create_task(runner.run())
        try:
            await worker.queue_frames([
                _assistant_transcript(),
                pipeline._SynthesisExecutionFrame(  # pyright: ignore[reportPrivateUsage]
                    turn_id=7, claim_token=None, execution_id="execution-7",
                    stream_id="stream-7" if stop == "streamed" else None,
                ),
                TTSStartedFrame(context_id="live"),
                _tts_audio(pcm[:330], context_id="live"),
                _tts_audio(pcm[330:], context_id="live"),
            ])

            async def wait_for_event(event: str) -> None:
                while event not in events:
                    await asyncio.sleep(0.005)

            if len(pcm) >= 1920:
                await asyncio.wait_for(wait_for_event("audio"), timeout=2)
            if stop == "interrupted":
                await worker.queue_frame(InterruptionFrame())
            elif stop == "cancelled":
                await worker.queue_frame(
                    pipeline._CancelSynthesisFrame("execution-7")  # pyright: ignore[reportPrivateUsage]
                )
            elif stop != "source_timeout":
                if stop == "truncated":
                    await worker.queue_frame(
                        pipeline._SynthesisTruncatedFrame(context_id="live")  # pyright: ignore[reportPrivateUsage]
                    )
                await worker.queue_frame(TTSStoppedFrame(context_id="live"))
            try:
                await asyncio.wait_for(wait_for_event("end"), timeout=0.5)
            except TimeoutError:
                pass
            ended_before_teardown = "end" in events
            await worker.queue_frame(EndFrame())
            await asyncio.wait_for(running, timeout=2)
        finally:
            if not running.done():
                await worker.cancel()
                await running

    asyncio.run(scenario())
    stream = archiver._stream_playouts.get("execution-7")  # pyright: ignore[reportPrivateUsage]
    return LivePlayout(
        client.messages, bytes(received), archived, events, ended_before_teardown,
        stream.played_samples if stream else None,
    )


@pytest.mark.parametrize(
    "stop", [
        "clean", "dropped", "partial_tail", "one_word", "last_dropped", "sub_chunk", "streamed",
        "interrupted", "cancelled", "source_timeout", "truncated",
    ],
)
def test_live_playout_reports_only_pcm_flushed_to_webrtc(
    stop: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Run the actual output media sender and observe its app messages and PCM."""
    # The one-word staging reply lasted 661 ms, between two 40 ms writes.
    samples = {
        "partial_tail": 961, "one_word": 15_872, "last_dropped": 15_872,
        "sub_chunk": 400, "streamed": 15_872,
    }.get(stop, 960)
    pcm = np.arange(1, samples + 1, dtype="<i2").tobytes()
    if stop == "source_timeout":
        monkeypatch.setattr("pipecat.transports.base_output.BOT_VAD_STOP_FALLBACK_SECS", 0.05)
    result = run_live_playout(pcm, stop)
    identity = {
        "type": "answer_playout", "session_id": "session-1",
        "answer_turn_id": 7, "owner_generation": "original",
    }
    if stop == "streamed":
        identity.update(stream_id="stream-7", execution_id="execution-7")
        assert result.stream_samples == samples
    complete = stop in {"clean", "partial_tail", "one_word", "sub_chunk", "streamed"}
    if complete or stop == "last_dropped":
        assert result.archived == [(pcm, 24_000)]
    padded = pcm + bytes(-len(pcm) % 1920)
    expected = {"dropped": b"", "last_dropped": padded[:-1920]}.get(stop, padded)
    assert result.received == expected
    assert [m for m in result.messages if m.get("type") == "answer_playout"] == [
        {**identity, "phase": "start"},
        {**identity, "phase": "end", "completed": complete, "audio_ms": round(samples / 24)},
    ]
    assert result.ended_before_teardown
    assert result.events == ["start", *(["audio"] * (len(padded) // 1920)), "end"]


def test_archiver_completion_keeps_the_archived_execution_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Audio archival reports the reply identity it just removed from storage maps."""
    completed: list[pipeline._SynthesisExecutionFrame | None] = []  # pyright: ignore[reportPrivateUsage]
    archiver = AssistantVoiceArchiver(
        persist=lambda _turn_id, _claim, _audio, _rate: True,
        answer_completed=completed.append,
        text_hold_s=60.0,
    )
    _capture(monkeypatch, archiver)

    async def scenario() -> None:
        execution = pipeline._SynthesisExecutionFrame(  # pyright: ignore[reportPrivateUsage]
            turn_id=7,
            claim_token="claim-7",
            execution_id="execution-7",
            client_turn_id="client-turn-7",
        )
        await archiver.process_frame(execution, DOWN)
        await archiver.process_frame(TTSStartedFrame(context_id="reply-7"), DOWN)
        await archiver.process_frame(
            _tts_audio(b"\x01\x02", context_id="reply-7"), DOWN
        )
        await archiver.process_frame(_assistant_transcript(), DOWN)
        await archiver.process_frame(TTSStoppedFrame(context_id="reply-7"), DOWN)

    asyncio.run(scenario())

    assert len(completed) == 1
    execution = completed[0]
    assert execution is not None
    assert execution.turn_id == 7
    assert execution.client_turn_id == "client-turn-7"
@pytest.mark.parametrize(
    ("later_text", "preserve_on_supersede"),
    [(True, False), (True, True), (False, False)],
    ids=["hung-live", "hung-owner-left", "buffered-audio"],
)
def test_cancel_publishes_terminal_transcripts_before_real_output_stops(
    later_text: bool,
    preserve_on_supersede: bool,
) -> None:
    """Cancel reaches the real output only after ordered text dispositions."""
    urgent_bound_s = 0.2
    release_persist = threading.Event()
    archived: list[ArchivedAudio] = []
    completed: list[bool] = []
    loop: asyncio.AbstractEventLoop | None = None
    persist_entered: asyncio.Event | None = None
    persist_finished: asyncio.Event | None = None
    a_entered: asyncio.Event | None = None
    b_entered: asyncio.Event | None = None

    def persist(turn_id: int, _claim: str | None, pcm: bytes, rate: int) -> bool:
        assert loop is not None
        assert persist_entered is not None
        assert persist_finished is not None
        loop.call_soon_threadsafe(persist_entered.set)
        release_persist.wait()
        archived.append((turn_id, pcm, rate))
        loop.call_soon_threadsafe(persist_finished.set)
        return True

    archiver = AssistantVoiceArchiver(
        persist=persist,
        answer_completed=lambda _execution: completed.append(True),
        preserve_on_supersede=lambda: preserve_on_supersede,
        text_hold_s=60.0,
    )

    def note_transcript(_processor: FrameProcessor, frame: Frame) -> None:
        if not isinstance(frame, OutputTransportMessageUrgentFrame):
            return
        if frame.message.get("id") == 7:
            assert a_entered is not None
            a_entered.set()
        elif frame.message.get("id") == 8:
            assert b_entered is not None
            b_entered.set()

    archiver.add_event_handler(  # pyright: ignore[reportUnknownMemberType]
        "on_after_process_frame", note_transcript
    )

    client = _InMemorySmallWebRTCClient()
    output = SmallWebRTCOutputTransport(
        cast("SmallWebRTCClient", client), TransportParams()
    )

    async def scenario() -> None:
        nonlocal loop, persist_entered, persist_finished, a_entered, b_entered
        loop = asyncio.get_running_loop()
        persist_entered = asyncio.Event()
        persist_finished = asyncio.Event()
        a_entered = asyncio.Event()
        b_entered = asyncio.Event()
        client.disconnected = asyncio.Event()
        worker = PipelineWorker(Pipeline([archiver, output]), enable_rtvi=False)
        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(worker)
        running = asyncio.create_task(runner.run())
        disconnect_wait: asyncio.Task[bool] | None = None
        expected_ids = [7, 8] if later_text else [7]
        try:
            frames: list[Frame] = [
                pipeline._SynthesisExecutionFrame(  # pyright: ignore[reportPrivateUsage]
                    turn_id=7,
                    claim_token=None,
                    execution_id="execution-7",
                ),
                TTSStartedFrame(context_id="context-7"),
                _tts_audio(b"\x07\x07", context_id="context-7"),
                _assistant_transcript(7),
            ]
            if later_text:
                frames.append(TTSStoppedFrame(context_id="context-7"))
            await worker.queue_frames(frames)
            await asyncio.wait_for(a_entered.wait(), timeout=1.0)
            if later_text:
                await asyncio.wait_for(persist_entered.wait(), timeout=1.0)
                archiver.expect_answer()
                await worker.queue_frame(_text_only_assistant_transcript(8))
                await asyncio.wait_for(b_entered.wait(), timeout=1.0)

            started_at = loop.time()
            await worker.queue_frame(CancelFrame())
            disconnect_wait = asyncio.create_task(client.disconnected.wait())
            done, _pending = await asyncio.wait(
                {disconnect_wait}, timeout=urgent_bound_s
            )
            elapsed_s = loop.time() - started_at
            ids = [message.get("id") for message in client.messages]
            print(
                "cancel terminal delivery: "
                f"elapsed={elapsed_s:.6f}s bound={urgent_bound_s:.6f}s "
                f"expected_ids={expected_ids!r} ids={ids!r}"
            )
            assert disconnect_wait in done, (
                "CancelFrame did not promptly reach the real output transport: "
                f"elapsed={elapsed_s:.6f}s bound={urgent_bound_s:.6f}s"
            )
            assert ids == expected_ids, (
                "CancelFrame stopped the real output before terminal transcripts: "
                f"elapsed={elapsed_s:.6f}s ids={ids!r} expected={expected_ids!r}"
            )
            assert all(
                message.get("has_audio") is not True for message in client.messages
            )

            release_persist.set()
            if later_text:
                await asyncio.wait_for(persist_finished.wait(), timeout=1.0)
            await asyncio.wait_for(running, timeout=1.0)
            delivered = tuple(client.messages)
            barrier: asyncio.Future[None] = loop.create_future()
            loop.call_soon(barrier.set_result, None)
            await barrier
            assert tuple(client.messages) == delivered
            assert completed == []
        finally:
            release_persist.set()
            if disconnect_wait is not None:
                disconnect_wait.cancel()
                await asyncio.gather(disconnect_wait, return_exceptions=True)
            if not running.done():
                await worker.cancel()
            await running

    asyncio.run(scenario())
@pytest.mark.parametrize(
    "preserve_on_supersede", [False, True], ids=["live", "owner-left"]
)
def test_cancel_does_not_repeat_preview_while_attachment_is_publishing(
    preserve_on_supersede: bool,
) -> None:
    """Cancel publishes known audio without repeating an observed transcript."""
    urgent_bound_s = 0.2
    archived: list[ArchivedAudio] = []
    completed: list[bool] = []
    publishing: asyncio.Event | None = None
    release_publication: asyncio.Event | None = None

    def persist(turn_id: int, _claim: str | None, pcm: bytes, rate: int) -> bool:
        archived.append((turn_id, pcm, rate))
        return True

    archiver = AssistantVoiceArchiver(
        persist=persist,
        answer_completed=lambda _execution: completed.append(True),
        preserve_on_supersede=lambda: preserve_on_supersede,
        text_hold_s=0.0,
    )

    async def block_first_attachment(_processor: FrameProcessor, frame: Frame) -> None:
        if (
            not isinstance(frame, OutputTransportMessageUrgentFrame)
            or frame.message.get("type") != "transcript_audio"
        ):
            return
        assert publishing is not None
        assert release_publication is not None
        if publishing.is_set():
            return
        publishing.set()
        await release_publication.wait()

    archiver.add_event_handler(  # pyright: ignore[reportUnknownMemberType]
        "on_before_push_frame", block_first_attachment
    )

    client = _InMemorySmallWebRTCClient()
    output = SmallWebRTCOutputTransport(
        cast("SmallWebRTCClient", client), TransportParams()
    )

    async def scenario() -> None:
        nonlocal publishing, release_publication
        loop = asyncio.get_running_loop()
        publishing = asyncio.Event()
        release_publication = asyncio.Event()
        client.disconnected = asyncio.Event()
        client.message_sent = asyncio.Event()
        worker = PipelineWorker(Pipeline([archiver, output]), enable_rtvi=False)
        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(worker)
        running = asyncio.create_task(runner.run())
        disconnect_wait: asyncio.Task[bool] | None = None
        try:
            await worker.queue_frames(
                [
                    pipeline._SynthesisExecutionFrame(  # pyright: ignore[reportPrivateUsage]
                        turn_id=7,
                        claim_token=None,
                        execution_id="execution-7",
                    ),
                    TTSStartedFrame(context_id="context-7"),
                    _tts_audio(b"\x07\x07", context_id="context-7"),
                    _assistant_transcript(7),
                ]
            )
            await asyncio.wait_for(client.message_sent.wait(), timeout=1.0)
            assert client.messages == [{**_expected_archived_transcript(has_audio=False), "audio_pending": True}]
            client.message_sent.clear()

            await worker.queue_frame(TTSStoppedFrame(context_id="context-7"))
            await asyncio.wait_for(publishing.wait(), timeout=1.0)
            assert archived == [(7, b"\x07\x07", 24_000)]

            started_at = loop.time()
            await worker.queue_frame(CancelFrame())
            disconnect_wait = asyncio.create_task(client.disconnected.wait())
            done, _pending = await asyncio.wait(
                {disconnect_wait}, timeout=urgent_bound_s
            )
            elapsed_s = loop.time() - started_at
            print(
                "cancel during attachment publication: "
                f"elapsed={elapsed_s:.6f}s bound={urgent_bound_s:.6f}s "
                f"messages={client.messages!r}"
            )
            assert disconnect_wait in done, (
                "CancelFrame waited for a blocked attachment publication: "
                f"elapsed={elapsed_s:.6f}s bound={urgent_bound_s:.6f}s"
            )
            await asyncio.wait_for(running, timeout=1.0)

            replies = [
                message
                for message in client.messages
                if message.get("type") == "transcript"
            ]
            attachments = [
                message
                for message in client.messages
                if message.get("type") == "transcript_audio"
            ]
            assert replies == [{**_expected_archived_transcript(has_audio=False), "audio_pending": True}]
            assert len(attachments) == 1
            assert attachments[0].get("has_audio") is True
            assert completed == [True]

            delivered = tuple(client.messages)
            release_publication.set()
            barrier: asyncio.Future[None] = loop.create_future()
            loop.call_soon(barrier.set_result, None)
            await barrier
            assert tuple(client.messages) == delivered
        finally:
            release_publication.set()
            if disconnect_wait is not None:
                disconnect_wait.cancel()
                await asyncio.gather(disconnect_wait, return_exceptions=True)
            if not running.done():
                await worker.cancel()
            await running

    asyncio.run(scenario())
@pytest.mark.parametrize(
    ("boundary", "disposition", "preserve_on_supersede", "b_persistence"),
    [
        pytest.param(
            "interruption", "text-only", False, "known", id="live-text-interruption"
        ),
        pytest.param("cancel", "text-only", False, "known", id="live-text-cancel"),
        pytest.param(
            "interruption",
            "unflushed-audio",
            False,
            "known",
            id="live-audio-interruption",
        ),
        pytest.param(
            "cancel", "unflushed-audio", False, "known", id="live-audio-cancel"
        ),
        pytest.param(
            "interruption",
            "text-only",
            True,
            "known",
            id="owner-left-text-interruption",
        ),
        pytest.param("cancel", "text-only", True, "known", id="owner-left-text-cancel"),
        pytest.param(
            "interruption",
            "unflushed-audio",
            True,
            "known",
            id="owner-left-audio-interruption",
        ),
        pytest.param(
            "cancel",
            "unflushed-audio",
            True,
            "known",
            id="owner-left-audio-cancel-known",
        ),
        pytest.param(
            "cancel",
            "unflushed-audio",
            True,
            "in-flight",
            id="owner-left-audio-cancel-in-flight",
        ),
        pytest.param(
            "cancel",
            "unflushed-audio",
            True,
            "admission-delayed",
            id="owner-left-audio-cancel-before-write-starts",
        ),
    ],
)
def test_ordered_publication_does_not_block_urgent_frames(
    boundary: Literal["interruption", "cancel"],
    disposition: _LaterDisposition,
    preserve_on_supersede: bool,
    b_persistence: Literal["known", "in-flight", "admission-delayed"],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Urgent dispatch stays independent of a predecessor's archive wait.

    The window opens when B has entered the archiver and the boundary is queued,
    and closes when that boundary reaches a normal downstream collector.
    Interruption leaves A's archive ownership intact. Cancellation disposes A
    and B before the collector accepts the terminal frame, retaining audio only
    when its persistence outcome is already known.
    """
    urgent_bound_s = 0.2
    # 200ms allows scheduler slack but is five times below the 1s archive wait.
    assert urgent_bound_s < pipeline._ASSISTANT_ARCHIVE_DRAIN_TIMEOUT_S / 4  # pyright: ignore[reportPrivateUsage]
    release_a = threading.Event()
    release_b = threading.Event()
    if b_persistence in ("known", "admission-delayed"):
        release_b.set()
    archived: list[ArchivedAudio] = []
    completed: list[bool] = []
    events: list[tuple[str, dict[str, object]]] = []
    messages: list[dict[str, object]] = []
    loop: asyncio.AbstractEventLoop | None = None
    persist_entered: asyncio.Event | None = None
    b_persist_entered: asyncio.Event | None = None
    b_audio_seen: asyncio.Event | None = None
    b_entered: asyncio.Event | None = None
    boundary_seen: asyncio.Event | None = None
    two_messages: asyncio.Event | None = None

    def persist(turn_id: int, _claim: str | None, pcm: bytes, rate: int) -> bool:
        assert loop is not None
        assert persist_entered is not None
        if turn_id == 7:
            loop.call_soon_threadsafe(persist_entered.set)
            release_a.wait()
        elif turn_id == 8:
            assert b_persist_entered is not None
            loop.call_soon_threadsafe(b_persist_entered.set)
            release_b.wait()
        archived.append((turn_id, pcm, rate))
        return True

    def record_event(name: str, **attrs: object) -> None:
        events.append((name, attrs))

    monkeypatch.setattr(pipeline, "emit_event", record_event)

    archiver = AssistantVoiceArchiver(
        persist=persist,
        answer_completed=lambda _execution: completed.append(True),
        preserve_on_supersede=lambda: preserve_on_supersede,
        text_hold_s=60.0,
    )
    known_b_during_cancel = (
        boundary == "cancel"
        and disposition == "unflushed-audio"
        and preserve_on_supersede
        and b_persistence == "known"
    )
    persist_returned = _witness_archive_returns(
        monkeypatch,
        archiver,
        (7, 8),
        inline_turn_ids=frozenset({8}) if known_b_during_cancel else frozenset(),
    )
    # B's write is still waiting for an executor slot when the cancel lands: the
    # container's slower executor produced exactly this, and the cancel then
    # killed the flush before its write ever started.
    b_admission: asyncio.Event | None = None
    witnessed_run_in_thread = pipeline.run_in_thread

    async def run_after_b_admission[**P, R](
        workload_class: WorkloadClass,
        func: Callable[P, R],
        /,
        *args: P.args,
        **kwargs: P.kwargs,
    ) -> R:
        if b_admission is not None and args and args[0] == 8:
            await b_admission.wait()
        return await witnessed_run_in_thread(workload_class, func, *args, **kwargs)

    if b_persistence == "admission-delayed":
        monkeypatch.setattr(pipeline, "run_in_thread", run_after_b_admission)

    def before_frame(_processor: FrameProcessor, frame: Frame) -> None:
        if isinstance(frame, OutputTransportMessageUrgentFrame):
            if frame.message.get("id") == 8:
                assert b_entered is not None
                b_entered.set()

    def after_frame(_processor: FrameProcessor, frame: Frame) -> None:
        if isinstance(frame, TTSAudioRawFrame) and frame.context_id == "context-8":
            assert b_audio_seen is not None
            b_audio_seen.set()

    archiver.add_event_handler(  # pyright: ignore[reportUnknownMemberType]
        "on_before_process_frame", before_frame
    )
    archiver.add_event_handler(  # pyright: ignore[reportUnknownMemberType]
        "on_after_process_frame", after_frame
    )

    class _Collector(FrameProcessor):
        def __init__(self) -> None:
            FrameProcessor.__init__(self)  # pyright: ignore[reportUnknownMemberType]

        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            await super().process_frame(frame, direction)
            if isinstance(frame, (InterruptionFrame, CancelFrame)):
                assert boundary_seen is not None
                boundary_seen.set()
            elif isinstance(frame, OutputTransportMessageUrgentFrame):
                messages.append(frame.message)
                if len(messages) == 2:
                    assert two_messages is not None
                    two_messages.set()
            await self.push_frame(frame, direction)

    async def scenario() -> None:
        nonlocal loop, persist_entered, b_persist_entered, b_audio_seen, b_entered
        nonlocal boundary_seen, two_messages, b_admission
        loop = asyncio.get_running_loop()
        persist_entered = asyncio.Event()
        if b_persistence == "admission-delayed":
            b_admission = asyncio.Event()
        b_persist_entered = asyncio.Event()
        b_audio_seen = asyncio.Event()
        b_entered = asyncio.Event()
        boundary_seen = asyncio.Event()
        two_messages = asyncio.Event()
        worker = PipelineWorker(Pipeline([archiver, _Collector()]), enable_rtvi=False)
        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(worker)
        running = asyncio.create_task(runner.run())
        boundary_wait: asyncio.Task[bool] | None = None
        try:
            await worker.queue_frames(
                [
                    pipeline._SynthesisExecutionFrame(  # pyright: ignore[reportPrivateUsage]
                        turn_id=7, claim_token=None, execution_id="execution-7"
                    ),
                    TTSStartedFrame(context_id="context-7"),
                    _tts_audio(b"\x07\x07", context_id="context-7"),
                    _assistant_transcript(7),
                    TTSStoppedFrame(context_id="context-7"),
                ]
            )
            await asyncio.wait_for(persist_entered.wait(), timeout=1.0)
            if disposition == "unflushed-audio":
                await worker.queue_frames(
                    [
                        pipeline._SynthesisExecutionFrame(  # pyright: ignore[reportPrivateUsage]
                            turn_id=8, claim_token=None, execution_id="execution-8"
                        ),
                        TTSStartedFrame(context_id="context-8"),
                        _tts_audio(b"\x08\x08", context_id="context-8"),
                    ]
                )
                await asyncio.wait_for(b_audio_seen.wait(), timeout=1.0)
                await worker.queue_frame(_assistant_transcript(8))
            else:
                archiver.expect_answer()
                await worker.queue_frame(_text_only_assistant_transcript(8))
            await asyncio.wait_for(b_entered.wait(), timeout=1.0)
            assert messages == []
            started_at = loop.time()
            await worker.queue_frame(
                InterruptionFrame() if boundary == "interruption" else CancelFrame()
            )
            boundary_wait = asyncio.create_task(boundary_seen.wait())
            done, _pending = await asyncio.wait({boundary_wait}, timeout=urgent_bound_s)
            elapsed_s = loop.time() - started_at
            print(
                f"urgent {boundary} {disposition}: {elapsed_s:.6f}s < {urgent_bound_s}s"
            )
            assert boundary_wait in done, (
                f"ordered publication blocked urgent {boundary}: "
                f"elapsed={elapsed_s:.6f}s bound={urgent_bound_s:.6f}s"
            )
            assert not release_a.is_set()
            assert all(turn_id != 7 for turn_id, _pcm, _rate in archived)
            if boundary == "cancel":
                assert [message.get("id") for message in messages] == [7, 8]
            if (
                boundary == "cancel"
                and disposition == "unflushed-audio"
                and preserve_on_supersede
            ):
                assert persist_returned[8].is_set() is (b_persistence == "known")
                if b_persistence == "in-flight":
                    await asyncio.wait_for(b_persist_entered.wait(), timeout=1.0)
                    published_at_cancel = tuple(messages)
                    release_b.set()
                    await asyncio.wait_for(persist_returned[8].wait(), timeout=1.0)
                    assert tuple(messages) == published_at_cancel
                if b_persistence == "admission-delayed":
                    assert b_admission is not None
                    assert not b_persist_entered.is_set()
                    published_at_cancel = tuple(messages)
                    b_admission.set()
                    await asyncio.wait_for(b_persist_entered.wait(), timeout=1.0)
                    await asyncio.wait_for(persist_returned[8].wait(), timeout=1.0)
                    assert tuple(messages) == published_at_cancel
            release_a.set()
            await asyncio.wait_for(persist_returned[7].wait(), timeout=1.0)
            if boundary == "interruption":
                await asyncio.wait_for(two_messages.wait(), timeout=1.0)
            assert [message.get("id") for message in messages] == [7, 8]
            if boundary == "interruption":
                await worker.queue_frame(EndFrame())
            await asyncio.wait_for(running, timeout=1.0)
            assert archiver._direct_release_tasks == set()  # pyright: ignore[reportPrivateUsage]
            assert archiver._ordered_release_tasks == {}  # pyright: ignore[reportPrivateUsage]
            assert archiver._flush_tasks == {}  # pyright: ignore[reportPrivateUsage]
            assert archiver._cancel_drain_task is None  # pyright: ignore[reportPrivateUsage]
            assert not archiver.answer_pending
        finally:
            release_a.set()
            release_b.set()
            if boundary_wait is not None:
                boundary_wait.cancel()
                await asyncio.gather(boundary_wait, return_exceptions=True)
            if not running.done():
                await worker.cancel()
            await running

    asyncio.run(scenario())
    assert [message.get("id") for message in messages] == [7, 8]
    assert (messages[0].get("has_audio") is True) is (boundary == "interruption")
    b_was_archived = disposition == "unflushed-audio" and preserve_on_supersede
    expected_b_audio = b_was_archived and not (
        boundary == "cancel" and b_persistence != "known"
    )
    assert (messages[1].get("has_audio") is True) is expected_b_audio
    expected_completions = (
        int(expected_b_audio)
        if boundary == "cancel"
        else (2 if disposition == "text-only" or preserve_on_supersede else 1)
    )
    assert completed == [True] * expected_completions
    expected_archived = [(7, b"\x07\x07", 24_000)]
    if b_was_archived:
        expected_archived.append((8, b"\x08\x08", 24_000))
    assert sorted(archived) == expected_archived
    if boundary == "cancel" and b_was_archived:
        assert [
            attrs.get("outcome")
            for name, attrs in events
            if name == "voice.reply_archived"
        ] == (
            ["archived", "archive_timeout"]
            if expected_b_audio
            else ["archive_timeout", "archive_timeout"]
        )
def test_teardown_fences_a_blocked_direct_publication(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """EndFrame fences a blocked publication and its late unblock."""
    drain_bound_s = 0.05
    shutdown_margin_s = 0.15
    monkeypatch.setattr(pipeline, "_ASSISTANT_ARCHIVE_DRAIN_TIMEOUT_S", drain_bound_s)
    messages: list[dict[str, object]] = []
    publishing: asyncio.Event | None = None
    release_publication: asyncio.Event | None = None

    def persist(_turn_id: int, _claim: str | None, _pcm: bytes, _rate: int) -> bool:
        return True

    archiver = AssistantVoiceArchiver(persist=persist)

    async def block_publication(_processor: FrameProcessor, frame: Frame) -> None:
        if isinstance(frame, OutputTransportMessageUrgentFrame):
            assert publishing is not None
            assert release_publication is not None
            publishing.set()
            await release_publication.wait()

    archiver.add_event_handler(  # pyright: ignore[reportUnknownMemberType]
        "on_before_push_frame", block_publication
    )

    class _Collector(FrameProcessor):
        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            await super().process_frame(frame, direction)
            if isinstance(frame, OutputTransportMessageUrgentFrame):
                messages.append(frame.message)
            await self.push_frame(frame, direction)

    async def scenario() -> None:
        nonlocal publishing, release_publication
        loop = asyncio.get_running_loop()
        publishing = asyncio.Event()
        release_publication = asyncio.Event()
        worker = PipelineWorker(Pipeline([archiver, _Collector()]), enable_rtvi=False)
        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(worker)
        running = asyncio.create_task(runner.run())
        try:
            await worker.queue_frame(_text_only_assistant_transcript(8))
            await asyncio.wait_for(publishing.wait(), timeout=1.0)
            started_at = loop.time()
            await worker.queue_frame(EndFrame())
            done, _pending = await asyncio.wait(
                {running}, timeout=drain_bound_s + shutdown_margin_s
            )
            assert running in done, "blocked publication exceeded the teardown bound"
            await running
            assert loop.time() - started_at < drain_bound_s + shutdown_margin_s
            assert archiver._direct_release_tasks == set(), (  # pyright: ignore[reportPrivateUsage]
                "a direct publication task outlived archiver teardown"
            )
            assert not archiver.answer_pending
            assert archiver._cancel_drain_task is None  # pyright: ignore[reportPrivateUsage]
            assert [
                task.get_name()
                for task in asyncio.all_tasks()
                if task.get_name().startswith("therapy-assistant-release-")
            ] == []
            release_publication.set()
            barrier: asyncio.Future[None] = loop.create_future()
            loop.call_soon(barrier.set_result, None)
            await barrier
            assert messages == []
        finally:
            release_publication.set()
            if not running.done():
                await worker.cancel()
            await running

    asyncio.run(scenario())
def test_live_archive_waits_past_the_teardown_drain_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The teardown budget cannot downgrade a slow successful in-call write."""
    result = _run_slow_live_archive(monkeypatch)
    publish_s = result.published_at - result.persist_started_at
    persist_s = result.persist_finished_at - result.persist_started_at

    assert result.published_at >= result.persist_finished_at, (
        "live transcript published before its successful archive finished: "
        f"publish={publish_s:.6f}s persist={persist_s:.6f}s"
    )
    assert result.archived == ((7, b"\x01\x02", 24_000),)
    assert result.messages == (_expected_archived_transcript(has_audio=True),)
    assert result.completed == 1
    assert [
        (name, attrs.get("outcome"))
        for name, attrs in result.events
        if attrs.get("outcome") == "archive_timeout"
    ] == []
@pytest.mark.parametrize(
    ("disposition", "preserve_on_supersede"),
    [
        ("unflushed-audio", False),
        ("text-only", False),
        ("text-only", True),
    ],
    ids=["unowned-live", "text-only-live", "text-only-owner-left"],
)
def test_every_later_transcript_disposition_waits_for_earlier_archive(
    disposition: _LaterDisposition,
    preserve_on_supersede: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unowned and text-only releases share the owned archive's order gate."""
    result = _run_ordered_later_disposition(
        monkeypatch,
        disposition=disposition,
        preserve_on_supersede=preserve_on_supersede,
    )

    assert [message.get("id") for message in result.messages] == [7, 8], (
        "later transcript overtook its predecessor: "
        f"first_publish={result.first_publish_delay_s:.6f}s "
        f"ids={[message.get('id') for message in result.messages]!r}"
    )
    assert result.messages[0].get("has_audio") is True
    expected_b_audio = disposition == "unflushed-audio" and preserve_on_supersede
    assert (result.messages[1].get("has_audio") is True) is expected_b_audio
def test_later_disposition_bounds_its_wait_without_fencing_predecessor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A hung in-call predecessor yields order after the bound, not ownership."""
    result = _run_bounded_later_disposition(monkeypatch)
    drain_bound_s = 0.04

    assert result.disposition_delay_s >= drain_bound_s, (
        "later transcript bypassed the ordered-wait bound: "
        f"duration={result.disposition_delay_s:.6f}s bound={drain_bound_s:.6f}s"
    )
    assert [message.get("id") for message in result.messages_when_later_published] == [
        8
    ], (
        "the hung predecessor was disposed while only B's bounded wait expired: "
        f"duration={result.disposition_delay_s:.6f}s "
        f"messages={result.messages_when_later_published!r}"
    )
    assert [message.get("id") for message in result.messages] == [8, 7]
    assert result.messages[1].get("has_audio") is True
    assert result.archived == ((7, b"\x07\x07", 24_000),)
    assert [
        (name, attrs.get("outcome"))
        for name, attrs in result.events
        if attrs.get("outcome") == "archive_timeout"
    ] == []
def test_live_interruption_waits_for_owned_archive_before_releasing_transcript(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A real interruption cannot cancel archive ownership with the frame task."""
    result = _run_blocked_archive_race(monkeypatch, boundary="interruption")

    assert result.archived == ((7, b"\x01\x02", 24_000),)
    assert result.messages == (_expected_archived_transcript(has_audio=True),)
def test_owner_left_interruption_archives_and_signals_answer_completion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The owner-left path keeps both durable audio and its completion signal."""
    result = _run_blocked_archive_race(
        monkeypatch,
        boundary="interruption",
        preserve_on_supersede=True,
    )

    assert result.archived == ((7, b"\x01\x02", 24_000),)
    assert result.messages == (_expected_archived_transcript(has_audio=True),)
    assert result.completed == 1
def test_archive_failure_releases_text_once_and_reports_the_exception(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Persistence failure has an observable text-only terminal disposition."""
    caplog.set_level(logging.ERROR, logger=pipeline.__name__)
    result = _run_blocked_archive_race(
        monkeypatch,
        boundary="interruption",
        preserve_on_supersede=True,
        persist_raises=True,
    )

    assert result.archived == ()
    assert result.messages == (_expected_archived_transcript(has_audio=False),)
    assert [
        (name, attrs.get("outcome"))
        for name, attrs in result.events
        if attrs.get("outcome") == "archive_failed"
    ] == [("voice.reply_archived", "archive_failed")]
    failures = [
        record
        for record in caplog.records
        if record.getMessage() == "assistant voice archive persistence failed"
    ]
    assert len(failures) == 1
    assert failures[0].exc_info is not None
@pytest.mark.parametrize("boundary", ["end", "cancel"])
def test_teardown_leaves_no_pending_archive_work(
    boundary: Literal["end", "cancel"],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End drains its write; cancel retains the outcome known before it arrives."""
    result = _run_blocked_archive_race(monkeypatch, boundary=boundary)

    assert result.archived == ((7, b"\x01\x02", 24_000),)
    assert result.messages == (_expected_archived_transcript(has_audio=True),)
    outcomes = [
        attrs.get("outcome")
        for name, attrs in result.events
        if name == "voice.reply_archived"
    ]
    assert outcomes.count("archived") == 1
    assert "archive_timeout" not in outcomes
    assert result.archiver._pending_transcripts == {}  # pyright: ignore[reportPrivateUsage]
    assert result.archiver._preview_tasks == {}  # pyright: ignore[reportPrivateUsage]
    assert result.archiver._flush_tasks == {}  # pyright: ignore[reportPrivateUsage]
    assert result.unfinished_owned_flushes == ()
@pytest.mark.parametrize("boundary", ["end", "cancel"])
def test_teardown_times_out_owned_archive_and_fences_late_completion(
    boundary: Literal["end", "cancel"],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stuck local write cannot hold shutdown or publish after its timeout."""
    result = _run_timed_out_archive_shutdown(monkeypatch, boundary=boundary)

    assert result.archived_after_late_persist == ((7, b"\x01\x02", 24_000),)
    assert result.messages_after_late_persist == (
        _expected_archived_transcript(has_audio=False),
    )
    assert result.messages_at_shutdown == result.messages_after_late_persist
    assert [
        (name, attrs.get("outcome"))
        for name, attrs in result.events
        if name == "voice.reply_archived"
    ] == [("voice.reply_archived", "archive_timeout")]
    assert result.events_at_shutdown == result.events
    assert result.completed == 0
    assert result.archiver._pending_transcripts == {}  # pyright: ignore[reportPrivateUsage]
    assert result.archiver._flush_tasks == {}  # pyright: ignore[reportPrivateUsage]
@pytest.mark.parametrize(
    "preserve_on_supersede", [False, True], ids=["live", "owner-left"]
)
def test_owned_archive_releases_transcripts_in_response_order(
    preserve_on_supersede: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A later reply cannot overtake an earlier reply's owned archive."""
    archived: list[ArchivedAudio] = []
    release_a = threading.Event()
    persist_a_entered: asyncio.Event | None = None
    persist_a_finished: asyncio.Event | None = None
    persist_b_finished: asyncio.Event | None = None
    loop: asyncio.AbstractEventLoop | None = None

    def persist(turn_id: int, _claim: str | None, pcm: bytes, sample_rate: int) -> bool:
        assert loop is not None
        if turn_id == 7:
            assert persist_a_entered is not None
            assert persist_a_finished is not None
            loop.call_soon_threadsafe(persist_a_entered.set)
            release_a.wait()
            archived.append((turn_id, pcm, sample_rate))
            loop.call_soon_threadsafe(persist_a_finished.set)
            return True
        assert persist_b_finished is not None
        archived.append((turn_id, pcm, sample_rate))
        loop.call_soon_threadsafe(persist_b_finished.set)
        return True

    archiver = AssistantVoiceArchiver(
        persist=persist,
        preserve_on_supersede=lambda: preserve_on_supersede,
        text_hold_s=60.0,
    )

    class _Collector(FrameProcessor):
        def __init__(self) -> None:
            FrameProcessor.__init__(self)  # pyright: ignore[reportUnknownMemberType]
            self.interrupted: asyncio.Event | None = None
            self.two_messages: asyncio.Event | None = None
            self.messages: list[dict[str, object]] = []

        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            await super().process_frame(frame, direction)
            if isinstance(frame, InterruptionFrame):
                assert self.interrupted is not None
                self.interrupted.set()
            elif isinstance(frame, OutputTransportMessageUrgentFrame):
                self.messages.append(frame.message)
                if len(self.messages) == 2:
                    assert self.two_messages is not None
                    self.two_messages.set()
            await self.push_frame(frame, direction)

    collector = _Collector()

    def response_frames(turn_id: int) -> list[Frame]:
        return [
            pipeline._SynthesisExecutionFrame(  # pyright: ignore[reportPrivateUsage]
                turn_id=turn_id,
                claim_token=None,
                execution_id=f"execution-{turn_id}",
            ),
            TTSStartedFrame(context_id=f"context-{turn_id}"),
            _tts_audio(bytes([turn_id, turn_id]), context_id=f"context-{turn_id}"),
            _assistant_transcript(turn_id),
            TTSStoppedFrame(context_id=f"context-{turn_id}"),
        ]

    async def scenario() -> None:
        nonlocal loop, persist_a_entered, persist_a_finished, persist_b_finished
        loop = asyncio.get_running_loop()
        persist_a_entered = asyncio.Event()
        persist_a_finished = asyncio.Event()
        persist_b_finished = asyncio.Event()
        collector.interrupted = asyncio.Event()
        collector.two_messages = asyncio.Event()
        worker = PipelineWorker(Pipeline([archiver, collector]), enable_rtvi=False)
        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(worker)
        running = asyncio.create_task(runner.run())
        try:
            await worker.queue_frames(response_frames(7))
            await asyncio.wait_for(persist_a_entered.wait(), timeout=1.0)
            await worker.queue_frame(InterruptionFrame())
            await asyncio.wait_for(collector.interrupted.wait(), timeout=1.0)

            await worker.queue_frames(response_frames(8))
            await asyncio.wait_for(persist_b_finished.wait(), timeout=1.0)
            release_a.set()
            await asyncio.wait_for(persist_a_finished.wait(), timeout=1.0)
            await asyncio.wait_for(collector.two_messages.wait(), timeout=1.0)

            await worker.queue_frame(EndFrame())
            await asyncio.wait_for(running, timeout=1.0)
        finally:
            release_a.set()
            if not running.done():
                await worker.cancel()
            await running

    asyncio.run(scenario())

    assert [message.get("id") for message in collector.messages] == [7, 8]
    assert collector.messages == [
        _expected_archived_transcript(has_audio=True),
        {
            **_expected_archived_transcript(has_audio=True),
            "id": 8,
        },
    ]
    assert archived == [
        (8, b"\x08\x08", 24_000),
        (7, b"\x07\x07", 24_000),
    ]
def test_a_spoken_reply_sends_one_transcript_and_one_audio_attachment(
    monkeypatch: pytest.MonkeyPatch, metric_calls: list[MetricCall]
) -> None:
    """One reply is one `transcript` on the wire, however late its audio lands.

    Text is held for its audio; only when the audio outlasts the hold bound does
    the text go out alone and the durable audio follow as an attachment. Both
    halves carry the same turn id, so a second `transcript` would be
    indistinguishable from a second reply to every consumer that counts replies
    off the wire. The attachment is its own type.
    """
    archiver, archived, pushed, _ = _recording_archiver(monkeypatch, text_hold_s=0.01)

    async def late_audio() -> None:
        await _start_synthesis(archiver, "reply-1")
        await archiver.process_frame(_tts_audio(b"\x01\x02"), DOWN)
        await archiver.process_frame(source_transcript, DOWN)
        await _until_published(pushed)
        await archiver.process_frame(TTSStoppedFrame(context_id="reply-1"), DOWN)

    source_transcript = _assistant_transcript()
    asyncio.run(late_audio())

    assert archived == [(7, b"\x01\x02", 24_000)]
    messages = [
        frame.message for frame in _of_type(pushed, OutputTransportMessageUrgentFrame)
    ]
    replies = [message for message in messages if message.get("type") == "transcript"]
    attachments = [
        message for message in messages if message.get("type") == "transcript_audio"
    ]
    assert len(replies) == 1, (
        f"one reply put {len(replies)} transcripts on the wire: {messages!r}"
    )
    assert len(attachments) == 1, (
        f"the durable audio was not announced as an attachment: {messages!r}"
    )
    assert replies[0].get("id") == source_transcript.message.get("id")
    assert replies[0].get("text") == source_transcript.message.get("text")
    assert "has_audio" not in replies[0]
    assert attachments[0].get("id") == source_transcript.message.get("id")
    assert attachments[0].get("session_id") == source_transcript.message.get(
        "session_id"
    )
    assert attachments[0].get("role") == "assistant"
    assert attachments[0]["has_audio"] is True
    assert "audio_pending" not in attachments[0]
def test_words_sent_ahead_of_a_voice_still_being_made_say_it_is_coming(
    monkeypatch: pytest.MonkeyPatch, metric_calls: list[MetricCall]
) -> None:
    """The page asks for a reply's voice by name only while that voice is owed.

    Words released by the hold while their synthesis is open carry
    `audio_pending`; the voice then lands as an attachment the page may never
    receive, and the page's later reads of the conversation must name the reply
    to see it. Words released with no synthesis open (skipped TTS) carry none.
    """
    archiver, _, pushed, _ = _recording_archiver(monkeypatch, text_hold_s=0.01)

    async def words_before_voice() -> None:
        await _start_synthesis(archiver, "reply-1")
        await archiver.process_frame(_tts_audio(b"\x01\x02"), DOWN)
        await archiver.process_frame(_assistant_transcript(), DOWN)
        await _until_published(pushed)

    asyncio.run(words_before_voice())

    [preview] = [
        frame.message for frame in _of_type(pushed, OutputTransportMessageUrgentFrame)
    ]
    assert preview.get("type") == "transcript"
    assert preview.get("audio_pending") is True
    assert "_synthesis_id" not in preview
    assert "_audio_claim" not in preview


def test_a_timely_archive_cancels_the_text_hold_in_the_same_loop(
    monkeypatch: pytest.MonkeyPatch, metric_calls: list[MetricCall]
) -> None:
    """Audio that lands inside the hold publishes once; the bound never fires."""
    archiver, archived, pushed, _ = _recording_archiver(monkeypatch, text_hold_s=0.05)

    async def lifecycle() -> None:
        await _start_synthesis(archiver, "reply-1")
        await archiver.process_frame(_tts_audio(b"\x01\x02"), DOWN)
        await archiver.process_frame(_assistant_transcript(), DOWN)
        hold = archiver._preview_tasks[  # pyright: ignore[reportPrivateUsage]
            "execution-7"
        ]
        assert hold is not None, "the reply text was not held for its audio"
        await archiver.process_frame(TTSStoppedFrame(context_id="reply-1"), DOWN)
        await asyncio.gather(hold, return_exceptions=True)
        assert hold.cancelled(), "the hold timer outlived the published reply"

    asyncio.run(lifecycle())
    assert archived == [(7, b"\x01\x02", 24_000)]
    messages = [f.message for f in _of_type(pushed, OutputTransportMessageUrgentFrame)]
    assert [m["type"] for m in messages] == ["transcript"]
    assert messages[0]["has_audio"] is True
def test_cleanup_stops_a_held_reply_timer(
    monkeypatch: pytest.MonkeyPatch, metric_calls: list[MetricCall]
) -> None:
    """A processor torn down mid-hold publishes nothing afterwards."""
    archiver, _, pushed, _ = _recording_archiver(monkeypatch, text_hold_s=0.05)

    async def lifecycle() -> None:
        await archiver.process_frame(_assistant_transcript(), DOWN)
        task = archiver._preview_tasks[  # pyright: ignore[reportPrivateUsage]
            "execution-7"
        ]
        assert task is not None
        await archiver.cleanup()
        assert task.cancelled(), "cleanup left the hold timer running"

    asyncio.run(lifecycle())
    assert _of_type(pushed, OutputTransportMessageUrgentFrame) == []
def test_archiver_leaves_a_silent_reply_as_text(
    monkeypatch: pytest.MonkeyPatch, metric_calls: list[MetricCall]
) -> None:
    """The other polarity: a reply with TTS suppressed (voice_replies=false)
    produces no audio frames, so the bot-stopped frame flushes nothing and the
    turn is left as text — a silent reply has no voice to attach."""
    archiver, archived, pushed, _ = _recording_archiver(monkeypatch)

    asyncio.run(archiver.process_frame(TTSStoppedFrame(context_id="silent"), DOWN))

    assert archived == []
    assert _of_type(pushed, TTSStoppedFrame) == []
def test_archiver_never_calls_the_answer_complete_before_the_audio_it_expects(
    monkeypatch: pytest.MonkeyPatch, metric_calls: list[MetricCall]
) -> None:
    """The empty-reply path pushes text AND the end frame back to back, so TTS
    has not started when LLMFullResponseEndFrame arrives. Declaring completion
    there unblocks the detach waiter and the pipeline teardown ahead of the
    fallback's own synthesis — the turn then stays durable-text-NULL-audio
    forever (gate #3 shard-7 red, 2026-09-02)."""
    archiver, archived, pushed, completed = _recording_archiver(monkeypatch)

    asyncio.run(archiver.process_frame(_assistant_transcript(), DOWN))
    asyncio.run(archiver.process_frame(LLMFullResponseEndFrame(), DOWN))
    assert completed == [], "completion fired before any audio existed"
    assert archived == []

    # The fallback's synthesis arrives only now — on a loaded host tens of
    # seconds after the end frame — and THIS is what completes the answer.
    asyncio.run(_start_synthesis(archiver, "reply-9", turn_id=7))
    asyncio.run(
        archiver.process_frame(_tts_audio(b"\x05\x06", context_id="reply-9"), DOWN)
    )
    asyncio.run(archiver.process_frame(TTSStoppedFrame(context_id="reply-9"), DOWN))

    assert archived == [(7, b"\x05\x06", 24_000)]
    assert len(completed) == 1
    transcripts = _of_type(pushed, OutputTransportMessageUrgentFrame)
    assert len(transcripts) == 1
    assert transcripts[0].message["has_audio"] is True
def test_archiver_releases_a_reply_when_tts_emits_no_frames(
    monkeypatch: pytest.MonkeyPatch, metric_calls: list[MetricCall]
) -> None:
    """Skipped/passthrough TTS forwards text without inventing archived audio.

    No stop frame ever comes for a reply whose TTS never starts, so the held
    text is released by the hold bound rather than stranded.
    """
    archiver, archived, pushed, _ = _recording_archiver(monkeypatch, text_hold_s=0.01)

    source_transcript = _assistant_transcript()

    async def no_audio() -> None:
        await archiver.process_frame(source_transcript, DOWN)
        await archiver.process_frame(LLMFullResponseEndFrame(), DOWN)
        await _until_published(pushed)
        await archiver.process_frame(BotStoppedSpeakingFrame(), UP)

    asyncio.run(no_audio())
    transcripts = _of_type(pushed, OutputTransportMessageUrgentFrame)
    assert transcripts[0].message.get("id") == source_transcript.message.get("id")

    assert archived == []
    transcripts = _of_type(pushed, OutputTransportMessageUrgentFrame)
    assert len(transcripts) == 1
    assert "audio_pending" not in transcripts[0].message
    assert "has_audio" not in transcripts[0].message
def test_archiver_still_stores_a_voice_that_starts_after_its_words_were_final(
    monkeypatch: pytest.MonkeyPatch, metric_calls: list[MetricCall]
) -> None:
    """A voice that only starts after the hold is not lost: the reply was
    already finished as text, and its audio still lands on the same turn."""
    archiver, archived, pushed, completed = _recording_archiver(
        monkeypatch, text_hold_s=0.01
    )

    async def late_start() -> None:
        await archiver.process_frame(_assistant_transcript(), DOWN)
        await _until_published(pushed)
        await _start_synthesis(archiver, "late")
        await archiver.process_frame(_tts_audio(b"\x03\x04", context_id="late"), DOWN)
        await archiver.process_frame(TTSStoppedFrame(context_id="late"), DOWN)

    asyncio.run(late_start())

    messages = [f.message for f in _of_type(pushed, OutputTransportMessageUrgentFrame)]
    assert archived == [(7, b"\x03\x04", 24_000)], messages
    assert [m.get("type") for m in messages] == ["transcript", "transcript_audio"]
    assert completed == [True], "one reply is one finished answer"
    assert not archiver.answer_pending
def test_a_reply_that_was_not_stored_is_not_handed_on_as_an_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only a stored reply is an answer someone can be told is waiting."""

    def handed_on(stored: PersistedVoiceTurn | None) -> list[bool]:
        handed: list[bool] = []
        relay = BotTextRelay(
            get_language=lambda: "en",
            recorder=lambda text, _recovery, _answers, _covered, _safety: stored,
            answer_handed_on=lambda: handed.append(True),
        )
        _capture(monkeypatch, relay)
        asyncio.run(relay.process_frame(LLMFullResponseStartFrame(), DOWN))
        asyncio.run(relay.process_frame(LLMTextFrame(text="I am here with you."), DOWN))
        asyncio.run(relay.process_frame(LLMFullResponseEndFrame(), DOWN))
        return handed

    assert handed_on(PersistedVoiceTurn(id=3, session_id="session-1")) == [True]
    assert handed_on(None) == []
def test_unarchived_owner_scoped_reply_is_delivered_live(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A truthful first-turn apology speaks without inventing a stored turn."""

    def reject_archive(
        _turn_id: int, _claim: str | None, _audio: bytes, _rate: int
    ) -> bool:
        return False

    relay = BotTextRelay(
        get_language=lambda: "en",
        recorder=lambda _text, _recovery, _answers, _covered, _safety: pipeline._ParkedReply(  # pyright: ignore[reportPrivateUsage]
            expects_audio=True
        ),
        pc_id="owner-connection",
    )
    relay_frames = _capture(monkeypatch, relay)
    asyncio.run(relay.process_frame(LLMFullResponseStartFrame(), DOWN))
    asyncio.run(relay.process_frame(LLMTextFrame(text="Please try that again."), DOWN))
    asyncio.run(relay.process_frame(LLMFullResponseEndFrame(), DOWN))

    [execution] = _of_type(
        relay_frames,
        pipeline._SynthesisExecutionFrame,  # pyright: ignore[reportPrivateUsage]
    )
    assert execution.turn_id is None
    assert execution.live_owner_id == "owner-connection"

    archiver = AssistantVoiceArchiver(persist=reject_archive)
    pushed = _capture(monkeypatch, archiver)
    asyncio.run(archiver.process_frame(execution, DOWN))
    asyncio.run(archiver.process_frame(TTSStartedFrame(context_id="live"), DOWN))
    asyncio.run(
        archiver.process_frame(_tts_audio(b"\x31\x32", context_id="live"), DOWN)
    )
    asyncio.run(archiver.process_frame(TTSStoppedFrame(context_id="live"), DOWN))

    assert [frame.audio for frame in _of_type(pushed, TTSAudioRawFrame)] == [
        b"\x31\x32"
    ]
def test_unaddressed_tts_frames_follow_one_identified_live_execution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pipecat helper frames without context use the sole owned generation."""

    def reject_archive(
        _turn_id: int, _claim: str | None, _audio: bytes, _rate: int
    ) -> bool:
        return False

    archiver = AssistantVoiceArchiver(persist=reject_archive)
    pushed = _capture(monkeypatch, archiver)
    execution = pipeline._SynthesisExecutionFrame(  # pyright: ignore[reportPrivateUsage]
        turn_id=None,
        claim_token=None,
        execution_id="live:owner-connection:1",
        live_owner_id="owner-connection",
    )

    asyncio.run(archiver.process_frame(execution, DOWN))
    asyncio.run(archiver.process_frame(TTSStartedFrame(context_id="owned-live"), DOWN))
    asyncio.run(
        archiver.process_frame(
            TTSAudioRawFrame(
                audio=b"\x41\x42",
                sample_rate=24_000,
                num_channels=1,
                context_id=None,
            ),
            DOWN,
        )
    )
    asyncio.run(archiver.process_frame(TTSStoppedFrame(context_id=None), DOWN))

    assert [frame.audio for frame in _of_type(pushed, TTSAudioRawFrame)] == [
        b"\x41\x42"
    ]
def test_unaddressed_tts_policy_is_shared_by_supervisor_and_archiver(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One owned unaddressed lifecycle survives both downstream guards."""
    started: list[str] = []

    async def note_started(
        execution: pipeline._SynthesisExecutionFrame,  # pyright: ignore[reportPrivateUsage]
    ) -> bool:
        started.append(execution.execution_id)
        return True

    supervisor = pipeline._SynthesisExecutionSupervisor(  # pyright: ignore[reportPrivateUsage]
        note_started
    )
    archiver = AssistantVoiceArchiver(
        persist=lambda _turn_id, _claim, _audio, _rate: False
    )
    pushed = _capture(monkeypatch, archiver)
    monkeypatch.setattr(supervisor, "push_frame", archiver.process_frame)
    execution = pipeline._SynthesisExecutionFrame(  # pyright: ignore[reportPrivateUsage]
        turn_id=None,
        claim_token=None,
        execution_id="live:owner-connection:shared-policy",
        live_owner_id="owner-connection",
    )

    asyncio.run(supervisor.process_frame(execution, DOWN))
    asyncio.run(
        supervisor.process_frame(TTSStartedFrame(context_id="owned-live"), DOWN)
    )
    asyncio.run(supervisor.process_frame(TTSStartedFrame(context_id=None), DOWN))
    asyncio.run(
        supervisor.process_frame(
            TTSAudioRawFrame(
                audio=b"\x45\x46",
                sample_rate=24_000,
                num_channels=1,
                context_id=None,
            ),
            DOWN,
        )
    )
    asyncio.run(supervisor.process_frame(TTSStoppedFrame(context_id=None), DOWN))

    assert started == [execution.execution_id]
    assert [frame.audio for frame in _of_type(pushed, TTSAudioRawFrame)] == [
        b"\x45\x46"
    ]
def test_unaddressed_start_cannot_claim_a_queued_durable_execution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stale unidentified audio cannot spend or speak for the queued reply."""
    started: list[str] = []
    archived: list[bytes] = []

    async def note_started(
        execution: pipeline._SynthesisExecutionFrame,  # pyright: ignore[reportPrivateUsage]
    ) -> bool:
        started.append(execution.execution_id)
        return True

    supervisor = pipeline._SynthesisExecutionSupervisor(  # pyright: ignore[reportPrivateUsage]
        note_started
    )
    archiver = AssistantVoiceArchiver(
        persist=lambda _turn_id, _claim, audio, _rate: not archived.append(audio)
    )
    pushed = _capture(monkeypatch, archiver)
    monkeypatch.setattr(supervisor, "push_frame", archiver.process_frame)
    execution = pipeline._SynthesisExecutionFrame(  # pyright: ignore[reportPrivateUsage]
        turn_id=81,
        claim_token="claim-81",
        execution_id="execution-81",
    )

    asyncio.run(supervisor.process_frame(execution, DOWN))
    asyncio.run(supervisor.process_frame(TTSStartedFrame(context_id=None), DOWN))
    asyncio.run(
        supervisor.process_frame(
            TTSAudioRawFrame(
                audio=b"stale-audio",
                sample_rate=24_000,
                num_channels=1,
                context_id=None,
            ),
            DOWN,
        )
    )
    asyncio.run(supervisor.process_frame(TTSStoppedFrame(context_id=None), DOWN))

    assert started == [], "an unidentified start spent the queued generation's attempt"
    assert archived == [], "stale unidentified audio was archived as the queued reply"

    asyncio.run(
        supervisor.process_frame(TTSStartedFrame(context_id="context-81"), DOWN)
    )
    asyncio.run(
        supervisor.process_frame(
            _tts_audio(b"owned-audio", context_id="context-81"), DOWN
        )
    )
    asyncio.run(
        supervisor.process_frame(TTSStoppedFrame(context_id="context-81"), DOWN)
    )

    assert started == [execution.execution_id]
    assert archived == [b"owned-audio"]
    assert [frame.audio for frame in _of_type(pushed, TTSAudioRawFrame)] == [
        b"owned-audio"
    ]
def test_unaddressed_tts_frames_without_an_owner_are_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unidentified speech cannot leak into live playback or archival."""

    def accept_archive(
        _turn_id: int, _claim: str | None, _audio: bytes, _rate: int
    ) -> bool:
        return True

    archiver = AssistantVoiceArchiver(persist=accept_archive)
    pushed = _capture(monkeypatch, archiver)

    asyncio.run(archiver.process_frame(TTSStartedFrame(context_id=None), DOWN))
    asyncio.run(
        archiver.process_frame(
            TTSAudioRawFrame(
                audio=b"\x51\x52",
                sample_rate=24_000,
                num_channels=1,
                context_id=None,
            ),
            DOWN,
        )
    )
    asyncio.run(archiver.process_frame(TTSStoppedFrame(context_id=None), DOWN))

    assert _of_type(pushed, TTSAudioRawFrame) == []
def test_synthesis_attempt_begins_at_addressed_tts_start_not_queue_entry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Queued generations spend no attempt until TTS reports execution."""
    started: list[str] = []

    async def note_started(
        execution: pipeline._SynthesisExecutionFrame,  # pyright: ignore[reportPrivateUsage]
    ) -> bool:
        started.append(execution.execution_id)
        return True

    observer = pipeline._SynthesisExecutionSupervisor(  # pyright: ignore[reportPrivateUsage]
        note_started
    )
    pushed = _capture(monkeypatch, observer)
    first = pipeline._SynthesisExecutionFrame(  # pyright: ignore[reportPrivateUsage]
        turn_id=1, claim_token="claim-1", execution_id="execution-1"
    )
    second = pipeline._SynthesisExecutionFrame(  # pyright: ignore[reportPrivateUsage]
        turn_id=2, claim_token="claim-2", execution_id="execution-2"
    )

    asyncio.run(observer.process_frame(first, DOWN))
    asyncio.run(observer.process_frame(second, DOWN))
    assert started == []
    asyncio.run(observer.process_frame(TTSStartedFrame(context_id="context-1"), DOWN))
    assert started == ["execution-1"]
    asyncio.run(
        observer.process_frame(
            pipeline._CancelSynthesisFrame(  # pyright: ignore[reportPrivateUsage]
                execution_id="execution-1"
            ),
            DOWN,
        )
    )
    assert _of_type(pushed, pipeline.InterruptionFrame) == []
    asyncio.run(observer.process_frame(TTSStartedFrame(context_id="context-2"), DOWN))
    assert started == ["execution-1", "execution-2"]
def test_delegated_synthesis_phases_reach_the_execution_they_report_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The delegated variant: an attempt counts when the service runs it, so each
    job-state phase must reach the execution its context belongs to. A phase
    that overtakes its TTSStartedFrame waits for it; phases apply in the order
    reported, a stale one never; none goes further downstream."""
    started: list[str] = []
    phases: list[tuple[str, str]] = []

    async def note_started(
        execution: pipeline._SynthesisExecutionFrame,  # pyright: ignore[reportPrivateUsage]
    ) -> bool:
        started.append(execution.execution_id)
        return True

    def note_phase(
        execution: pipeline._SynthesisExecutionFrame,  # pyright: ignore[reportPrivateUsage]
        phase: str,
    ) -> None:
        phases.append((execution.execution_id, phase))

    observer = pipeline._SynthesisExecutionSupervisor(  # pyright: ignore[reportPrivateUsage]
        note_started, on_phase=note_phase
    )
    pushed = _capture(monkeypatch, observer)
    for turn_id in (1, 2):
        asyncio.run(
            observer.process_frame(
                pipeline._SynthesisExecutionFrame(  # pyright: ignore[reportPrivateUsage]
                    turn_id=turn_id,
                    claim_token=f"claim-{turn_id}",
                    execution_id=f"execution-{turn_id}",
                ),
                DOWN,
            )
        )

    # Reported before the start pipecat queues behind the context's audio.
    asyncio.run(observer.process_frame(_phase("context-1", "queued", 1), DOWN))
    assert (started, phases) == ([], [])
    asyncio.run(observer.process_frame(TTSStartedFrame(context_id="context-1"), DOWN))
    assert started == ["execution-1"]
    assert phases == [("execution-1", "queued")]
    asyncio.run(observer.process_frame(_phase("context-1", "running", 3), DOWN))
    asyncio.run(observer.process_frame(_phase("context-1", "queued", 2), DOWN))
    assert phases == [("execution-1", "queued"), ("execution-1", "running")], (
        "a phase reported before the one already applied was applied after it"
    )
    asyncio.run(observer.process_frame(_phase("context-2", "held", 4), DOWN))
    asyncio.run(observer.process_frame(TTSStartedFrame(context_id="context-2"), DOWN))
    asyncio.run(observer.process_frame(_phase("context-2", "running", 5), DOWN))
    assert started == ["execution-1", "execution-2"]
    assert phases[2:] == [("execution-2", "held"), ("execution-2", "running")]
    assert _of_type(pushed, pipeline._SynthesisPhaseFrame) == []  # pyright: ignore[reportPrivateUsage]
def test_claim_fenced_reply_publishes_nothing_before_persistence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stale model result cannot speak or publish before its claim is checked."""

    def reject_stale(
        _text: str, _recovery: VoiceReplyRecovery | None, _generation: int | None,
        _covered: tuple[int, ...], _safety: bool,
    ) -> PersistedVoiceTurn | None:
        raise RuntimeError("stale durable reply claim")

    relay = BotTextRelay(
        get_language=lambda: "en",
        recorder=reject_stale,
        may_stream=lambda: False,
    )
    pushed = _capture(monkeypatch, relay)

    asyncio.run(relay.process_frame(LLMFullResponseStartFrame(), DOWN))
    asyncio.run(
        relay.process_frame(
            LLMTextFrame(text="A stale sentence that is long enough to stream."),
            DOWN,
        )
    )
    assert _of_type(pushed, LLMTextFrame) == []
    assert _messages(pushed) == []

    with pytest.raises(RuntimeError, match="stale durable reply claim"):
        asyncio.run(relay.process_frame(LLMFullResponseEndFrame(), DOWN))

    assert _of_type(pushed, LLMTextFrame) == []
    assert _messages(pushed) == []
def test_archiver_owns_a_reply_from_the_moment_it_is_handed_on(
    monkeypatch: pytest.MonkeyPatch, metric_calls: list[MetricCall]
) -> None:
    """Between the relay handing a reply on and its transcript reaching me, the
    reply is mine to finish; a text-only transcript then finishes it."""
    archiver, archived, _, completed = _recording_archiver(monkeypatch)

    archiver.expect_answer()
    assert archiver.answer_pending

    text_only = _assistant_transcript()
    text_only.message.pop("audio_pending")
    asyncio.run(archiver.process_frame(text_only, DOWN))

    assert archived == []
    assert completed == [True]
    assert not archiver.answer_pending
@pytest.mark.parametrize("consumer_state", ["absent", "done"])
def test_cancel_without_running_consumer_releases_synthesis(
    consumer_state: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An idle context cannot hold native synthesis or degrade later replies."""
    service = object.__new__(pipeline._SharedVoiceKokoroTTSService)  # pyright: ignore[reportPrivateUsage]
    service._execution_contexts = {"execution-81": "context-81"}  # pyright: ignore[reportPrivateUsage]
    service._context_consumers = {}  # pyright: ignore[reportPrivateUsage]
    service._context_native_work = {}  # pyright: ignore[reportPrivateUsage]
    service._cancelled_executions = pipeline._CancelledExecutions()  # pyright: ignore[reportPrivateUsage]
    service._first_audio_metrics = {}  # pyright: ignore[reportPrivateUsage]
    service._first_audio_context = None  # pyright: ignore[reportPrivateUsage]
    service._speech_aborts = {}  # pyright: ignore[reportPrivateUsage]
    service._speech_cutoffs = set()  # pyright: ignore[reportPrivateUsage]
    service._external_spoke_contexts = set()  # pyright: ignore[reportPrivateUsage]
    service._local_spoke_contexts = set()  # pyright: ignore[reportPrivateUsage]
    service._interrupted_contexts = pipeline._CancelledExecutions()  # pyright: ignore[reportPrivateUsage]
    service._turn_context_id = None  # pyright: ignore[reportPrivateUsage]
    with monkeypatch.context() as delegated:
        delegated.setattr(pipeline, "_uses_inference_service", lambda: True)
        fresh = pipeline._SharedVoiceKokoroTTSService(  # pyright: ignore[reportPrivateUsage]
            settings=KokoroTTSSettings(voice="af_heart", language=Language.EN)
        )
    fields = (
        "_first_audio_metrics",
        "_first_audio_context",
        "_speech_aborts",
        "_speech_cutoffs",
        "_external_spoke_contexts",
        "_local_spoke_contexts",
    )
    assert all(vars(service)[field] == vars(fresh)[field] for field in fields)
    pushed = _capture(monkeypatch, service)
    cancellation = pipeline._CancelSynthesisFrame(  # pyright: ignore[reportPrivateUsage]
        execution_id="execution-81"
    )

    async def scenario() -> None:
        async def finished() -> bool:
            return True

        if consumer_state == "done":
            consumer = asyncio.create_task(finished())
            await consumer
            service._context_consumers["context-81"] = consumer  # pyright: ignore[reportPrivateUsage]
            assert consumer.done()
        await service.process_frame(cancellation, DOWN)

    asyncio.run(scenario())
    assert pushed == [(cancellation, DOWN)]
    assert cancellation.synthesis_released, "idle synthesis was reported unreleased"
def test_shared_kokoro_tracing_records_synthesized_character_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The shared-service override retains Pipecat's stock TTS trace attributes."""

    def create_audio(
        _phonemes: str, _voice: NDArray[np.float32], _speed: float
    ) -> tuple[NDArray[np.float32], int]:
        return np.array([0.25, -0.25], dtype=np.float32), 24_000

    service = _service_with_native_kokoro(monkeypatch, create_audio)
    monkeypatch.setattr(
        service,
        "append_to_audio_context",
        TTSService.append_to_audio_context.__get__(service, TTSService),
    )

    class _Started(FrameProcessor):
        def __init__(self) -> None:
            FrameProcessor.__init__(self)  # pyright: ignore[reportUnknownMemberType]
            self.ready: asyncio.Event | None = None

        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            await super().process_frame(frame, direction)
            if isinstance(frame, StartFrame):
                assert self.ready is not None
                self.ready.set()
            await self.push_frame(frame, direction)

    started = _Started()

    async def scenario() -> list[Frame | None]:
        started.ready = asyncio.Event()
        worker = PipelineWorker(
            Pipeline([service, started]), enable_rtvi=False, enable_tracing=True
        )
        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(worker)
        running = asyncio.create_task(runner.run())
        try:
            await asyncio.wait_for(started.ready.wait(), timeout=1.0)
            context_id = "traced-shared-kokoro"
            await service.create_audio_context(context_id)
            frames = [frame async for frame in service.run_tts("Hello", context_id)]
            await service.remove_audio_context(context_id)
            await worker.queue_frame(EndFrame())
            await running
            return frames
        finally:
            if not running.done():
                await worker.cancel()
            await running

    with tracing_enabled() as exporter:
        frames = asyncio.run(scenario())
        spans = [span for span in exporter.get_finished_spans() if span.name == "tts"]

    assert any(isinstance(frame, TTSAudioRawFrame) for frame in frames)
    assert len(spans) == 1, "the TTS tracing seam emitted no unique synthesis span"
    attributes = spans[0].attributes
    assert attributes is not None
    assert attributes.get("metrics.character_count") == 5
def test_finished_native_synthesis_releases_without_degrading_execution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A completed native producer is released when its deadline cancel arrives."""

    def create_audio(
        _phonemes: str, _voice: NDArray[np.float32], _speed: float
    ) -> tuple[NDArray[np.float32], int]:
        return np.array([0.25, -0.25], dtype=np.float32), 24_000

    service = _service_with_native_kokoro(monkeypatch, create_audio)
    degraded: list[str] = []

    async def note_started(
        _execution: pipeline._SynthesisExecutionFrame,  # pyright: ignore[reportPrivateUsage]
    ) -> bool:
        return True

    supervisor = pipeline._SynthesisExecutionSupervisor(  # pyright: ignore[reportPrivateUsage]
        note_started, lambda execution: degraded.append(execution.execution_id)
    )
    _capture(monkeypatch, supervisor)
    monkeypatch.setattr(service, "push_frame", supervisor.process_frame)
    execution = pipeline._SynthesisExecutionFrame(  # pyright: ignore[reportPrivateUsage]
        turn_id=81, claim_token="claim-81", execution_id="finished-execution-81"
    )
    cancellation = pipeline._CancelSynthesisFrame(  # pyright: ignore[reportPrivateUsage]
        execution_id=execution.execution_id
    )

    async def scenario() -> None:
        consumer = await _start_service_synthesis(
            service, supervisor, execution, "finished-context-81"
        )
        await consumer
        await service.process_frame(cancellation, DOWN)

    asyncio.run(scenario())

    assert cancellation.synthesis_released
    assert degraded == []
def test_deadline_cancel_reports_running_native_synthesis_and_degrades_only_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A deadline cancel cannot report release while Kokoro's executor is running."""
    loop_ready: asyncio.AbstractEventLoop | None = None
    entered: asyncio.Event | None = None
    release = threading.Event()
    finished: asyncio.Event | None = None

    def blocked_native_synthesis(
        _phonemes: str, _voice: NDArray[np.float32], _speed: float
    ) -> tuple[NDArray[np.float32], int]:
        assert loop_ready is not None
        assert entered is not None
        assert finished is not None
        loop_ready.call_soon_threadsafe(entered.set)
        release.wait()
        loop_ready.call_soon_threadsafe(finished.set)
        return np.array([0.25, -0.25], dtype=np.float32), 24_000

    service = _service_with_native_kokoro(monkeypatch, blocked_native_synthesis)
    degraded: list[str] = []

    async def note_started(
        _execution: pipeline._SynthesisExecutionFrame,  # pyright: ignore[reportPrivateUsage]
    ) -> bool:
        return True

    supervisor = pipeline._SynthesisExecutionSupervisor(  # pyright: ignore[reportPrivateUsage]
        note_started, lambda execution: degraded.append(execution.execution_id)
    )
    _capture(monkeypatch, supervisor)
    monkeypatch.setattr(service, "push_frame", supervisor.process_frame)
    execution = pipeline._SynthesisExecutionFrame(  # pyright: ignore[reportPrivateUsage]
        turn_id=81, claim_token="claim-81", execution_id="native-execution-81"
    )
    cancellation = pipeline._CancelSynthesisFrame(  # pyright: ignore[reportPrivateUsage]
        execution_id=execution.execution_id
    )

    async def scenario() -> None:
        nonlocal loop_ready, entered, finished
        loop_ready = asyncio.get_running_loop()
        entered = asyncio.Event()
        finished = asyncio.Event()
        consumer = await _start_service_synthesis(
            service, supervisor, execution, "native-context-81"
        )
        await entered.wait()
        native_settled = asyncio.Event()
        native_work = service._context_native_work[  # pyright: ignore[reportPrivateUsage]
            "native-context-81"
        ]
        assert len(native_work.calls) == 1
        next(iter(native_work.calls)).add_done_callback(
            lambda _finished: native_settled.set()
        )
        try:
            await service.process_frame(cancellation, DOWN)
            assert not cancellation.synthesis_released
            assert degraded == [execution.execution_id]
            assert not finished.is_set(), (
                "deadline cancellation blocked until native work finished"
            )
        finally:
            release.set()
            await finished.wait()
            await native_settled.wait()
        await consumer
        assert service._context_native_work == {}  # pyright: ignore[reportPrivateUsage]

    asyncio.run(scenario())
def test_deadline_cancel_reports_native_work_after_consumer_is_gone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A vanished consumer does not hide its still-running Kokoro executor call."""
    loop_ready: asyncio.AbstractEventLoop | None = None
    entered: asyncio.Event | None = None
    release = threading.Event()
    finished: asyncio.Event | None = None

    def blocked_native_synthesis(
        _phonemes: str, _voice: NDArray[np.float32], _speed: float
    ) -> tuple[NDArray[np.float32], int]:
        assert loop_ready is not None
        assert entered is not None
        assert finished is not None
        loop_ready.call_soon_threadsafe(entered.set)
        release.wait()
        loop_ready.call_soon_threadsafe(finished.set)
        return np.array([0.25, -0.25], dtype=np.float32), 24_000

    service = _service_with_native_kokoro(monkeypatch, blocked_native_synthesis)
    degraded: list[str] = []

    async def note_started(
        _execution: pipeline._SynthesisExecutionFrame,  # pyright: ignore[reportPrivateUsage]
    ) -> bool:
        return True

    supervisor = pipeline._SynthesisExecutionSupervisor(  # pyright: ignore[reportPrivateUsage]
        note_started, lambda execution: degraded.append(execution.execution_id)
    )
    _capture(monkeypatch, supervisor)
    monkeypatch.setattr(service, "push_frame", supervisor.process_frame)
    execution = pipeline._SynthesisExecutionFrame(  # pyright: ignore[reportPrivateUsage]
        turn_id=82, claim_token="claim-82", execution_id="native-execution-82"
    )
    cancellation = pipeline._CancelSynthesisFrame(  # pyright: ignore[reportPrivateUsage]
        execution_id=execution.execution_id
    )

    async def scenario() -> None:
        nonlocal loop_ready, entered, finished
        loop_ready = asyncio.get_running_loop()
        entered = asyncio.Event()
        finished = asyncio.Event()
        consumer = await _start_service_synthesis(
            service, supervisor, execution, "native-context-82"
        )
        await entered.wait()
        native_settled = asyncio.Event()
        native_work = service._context_native_work[  # pyright: ignore[reportPrivateUsage]
            "native-context-82"
        ]
        assert len(native_work.calls) == 1
        next(iter(native_work.calls)).add_done_callback(
            lambda _finished: native_settled.set()
        )
        consumer.cancel()
        with pytest.raises(asyncio.CancelledError):
            await consumer
        assert "native-context-82" not in service._context_consumers  # pyright: ignore[reportPrivateUsage]
        try:
            await service.process_frame(cancellation, DOWN)
            assert not cancellation.synthesis_released
            assert degraded == [execution.execution_id]
            assert not finished.is_set()
        finally:
            release.set()
            await finished.wait()
            await native_settled.wait()
        assert service._context_native_work == {}  # pyright: ignore[reportPrivateUsage]

    asyncio.run(scenario())
@pytest.mark.parametrize(
    ("has_audio", "fails"), [(False, True), (True, False), (True, True), (False, False)]
)
def test_a_synthesis_stream_reports_first_audio_only_when_it_produces_pcm(
    has_audio: bool,
    fails: bool,
    monkeypatch: pytest.MonkeyPatch,
    metric_calls: list[MetricCall],
) -> None:
    from pipecat.observers.base_observer import FramePushed

    from therapy.integrations.pipecat.observability import MetricsFrameAdapter

    synthesis = _DelegatedSynthesis()
    service = _delegated_voice(monkeypatch, synthesis)
    vars(service)["_enable_metrics"] = True
    adapter = MetricsFrameAdapter()
    monkeypatch.setattr(
        "pipecat.processors.metrics.frame_processor_metrics.time.time", lambda: 100.25
    )

    async def observe(
        frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM
    ) -> None:
        await adapter.on_push_frame(
            FramePushed(
                source=service,
                destination=service,
                frame=frame,
                direction=direction,
                timestamp=0,
            )
        )

    monkeypatch.setattr(service, "push_frame", observe)

    async def scenario() -> list[Frame | None]:
        await service.create_audio_context("metric-context")
        await service.start_ttfb_metrics(start_time=100.0)

        async def consume() -> list[Frame | None]:
            return [frame async for frame in service.run_tts("Hello.", "metric-context")]

        consumer = asyncio.create_task(consume())
        await asyncio.wait_for(synthesis.started.wait(), 1.0)
        [stream] = synthesis.streams
        if has_audio:
            for sequence in range(2):
                stream.deliver(
                    _service_audio(sequence, np.asarray([0.25, -0.25], dtype=np.float32))
                )
        stream.deliver(InferenceUnavailable("synthesize") if fails else _SERVICE_DONE)
        frames = await asyncio.wait_for(consumer, 1.0)
        await service.remove_audio_context("metric-context")
        await service.stop_all_metrics()
        assert stream.released
        return frames

    frames = asyncio.run(scenario())
    assert any(isinstance(frame, ErrorFrame) for frame in frames) == fails
    assert sum(isinstance(frame, TTSAudioRawFrame) for frame in frames) == (
        2 if has_audio else 0
    )
    samples = [
        call for call in metric_calls if call[0] == "therapy_tts_time_to_first_audio_seconds"
    ]
    assert samples == (
        [
            (
                "therapy_tts_time_to_first_audio_seconds",
                0.25,
                {"language_group": "unknown", "outcome": "success"},
            )
        ]
        if has_audio
        else []
    )


@pytest.mark.parametrize(
    ("live", "priority"), [(True, "live_tts"), (False, "departing")]
)
def test_a_delegated_voice_speaks_each_service_batch_as_it_arrives(
    live: bool, priority: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The serving process only converts the batches the service streams back."""
    synthesis = _DelegatedSynthesis()
    service = _delegated_voice(monkeypatch, synthesis)
    ttfb_stops: list[int] = []
    yielded: list[Frame | None] = []

    async def stop_context_ttfb_metrics(context_id: str) -> None:
        assert context_id == "delegated-context"
        ttfb_stops.append(len(yielded))

    monkeypatch.setattr(service, "_stop_context_ttfb_metrics", stop_context_ttfb_metrics)
    first = np.asarray([0.25, -0.25], dtype=np.float32)
    second = np.asarray([0.5], dtype=np.float32)

    async def scenario() -> None:
        frames = service.run_tts("Hello there.", "delegated-context")

        async def receive() -> Frame | None:
            frame = await anext(frames)
            yielded.append(frame)
            return frame

        with fenced_session(lambda: live):
            receiving = asyncio.create_task(receive())
        await synthesis.started.wait()
        assert synthesis.requests == [
            {
                "text": "Hello there.",
                "language": "en-us",
                "voice": "af_heart",
                "priority": priority,
            }
        ]
        await asyncio.sleep(0.05)
        assert not receiving.done(), "a frame was emitted before any audio arrived"
        [stream] = synthesis.streams
        stream.deliver(_service_audio(0, first))
        await asyncio.wait_for(receiving, 1.0)
        receiving = asyncio.create_task(receive())
        await asyncio.sleep(0.05)
        assert not receiving.done(), "the second frame did not wait for its batch"
        stream.deliver(_service_audio(1, second))
        await asyncio.wait_for(receiving, 1.0)
        stream.deliver(_SERVICE_DONE)
        rest = [frame async for frame in frames]
        assert rest == []
        assert stream.released

    asyncio.run(scenario())

    audio = [frame for frame in yielded if isinstance(frame, TTSAudioRawFrame)]
    assert [frame.audio for frame in audio] == [
        b"resampled:" + (samples * 32767).astype(np.int16).tobytes()
        for samples in (first, second)
    ]
    assert {(frame.sample_rate, frame.context_id) for frame in audio} == {
        (16_000, "delegated-context")
    }
    assert ttfb_stops[0] == 0, "time to first byte was not stopped at the first audio"
    assert service._context_remote_work == {}  # pyright: ignore[reportPrivateUsage]
@pytest.mark.parametrize("executing", [True, False], ids=["executing", "queued"])
def test_a_deadline_cancel_reports_a_delegated_batch_still_executing(
    executing: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cancelled mid-batch in the service, the synthesis is not released (AC-6).
    Delegated, it is never a wedge (D5): once, and only once the grace passes
    without the service letting the batch go, it is reported a suspected hang."""
    synthesis = _DelegatedSynthesis(
        on_cancel=_acknowledge_cancel(released=not executing)
    )
    decisions = _WedgeDecisions()
    service, supervisor = _supervised_delegated_voice(monkeypatch, synthesis, decisions)
    suspicions = _HangSuspicions(monkeypatch)
    client_turn_id = "0b6f8f86-6a4e-4d70-9f39-2b1c3f0d8a83"
    execution = pipeline._SynthesisExecutionFrame(  # pyright: ignore[reportPrivateUsage]
        turn_id=83,
        claim_token="claim-83",
        execution_id="remote-execution-83",
        client_turn_id=client_turn_id,
    )
    cancellation = pipeline._CancelSynthesisFrame(  # pyright: ignore[reportPrivateUsage]
        execution_id=execution.execution_id
    )

    async def scenario() -> None:
        consumer = await _start_service_synthesis(
            service, supervisor, execution, "remote-context-83"
        )
        await synthesis.started.wait()
        cancelled_at = asyncio.get_running_loop().time()
        await service.process_frame(cancellation, DOWN)
        assert synthesis.cancels == 1, "the service was never told to cancel"
        assert cancellation.synthesis_released is not executing
        assert decisions.declared == [], "a wedge was declared at the cancel itself"
        remote = service._context_remote_work  # pyright: ignore[reportPrivateUsage]
        if executing:
            assert "remote-context-83" in remote
            # Window: the grace plus slack from the cancel; the service is silent.
            # Reddening value: no report in it, or one at < grace.
            assert await suspicions.any_within(
                _TEST_WEDGE_GRACE_S + _WEDGE_DECISION_SLACK_S
            ), "a batch held through the whole grace was never reported suspected"
            [(report, reported_at)] = suspicions.reported
            assert report.get("turn_id") == client_turn_id, report
            assert report.get("severity") == logging.WARNING, report
            assert reported_at - cancelled_at >= _TEST_WEDGE_GRACE_S, (
                f"reported {reported_at - cancelled_at:.3f} s after the cancel, "
                f"inside the {_TEST_WEDGE_GRACE_S} s grace"
            )
            waited_ms = report.get("duration_ms")
            assert isinstance(waited_ms, float)
            assert waited_ms >= _TEST_WEDGE_GRACE_S * 1000, report
            # The executing batch returns; only then is the context let go.
            synthesis.streams[0].deliver(_SERVICE_DONE)
        assert remote == {}
        assert await consumer is False
        # Reddening value (HEAD): the held batch declared a wedge (degraded).
        assert decisions.executions == [], (
            f"a delegated batch degraded the synthesizer: {decisions.executions}"
        )
        assert suspicions.turn_ids == ([client_turn_id] if executing else []), (
            "not exactly one suspected hang for a batch held through its grace"
        )

    asyncio.run(scenario())
def test_a_delegated_batch_that_returns_inside_the_grace_is_not_a_wedge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A batch still executing at the cancel and finished by the service inside
    the grace was slow, not hung; a sibling held through it is the control. In
    inference-service mode neither is a wedge (D5)."""
    synthesis = _DelegatedSynthesis(on_cancel=_acknowledge_cancel(released=False))
    decisions = _WedgeDecisions()
    service, supervisor = _supervised_delegated_voice(monkeypatch, synthesis, decisions)
    suspicions = _HangSuspicions(monkeypatch)
    returning_turn = "5a0c8f1e-3d2b-4c6a-8e9f-1b2c3d4e5f85"
    held_turn = "7c1d9e2f-4e3a-4d7b-9f0a-2c3d4e5f6a86"
    returning = pipeline._SynthesisExecutionFrame(  # pyright: ignore[reportPrivateUsage]
        turn_id=85,
        claim_token="claim-85",
        execution_id="returning-execution-85",
        client_turn_id=returning_turn,
    )
    held = pipeline._SynthesisExecutionFrame(  # pyright: ignore[reportPrivateUsage]
        turn_id=86,
        claim_token="claim-86",
        execution_id="held-execution-86",
        client_turn_id=held_turn,
    )

    async def scenario() -> None:
        consumers: list[asyncio.Task[bool]] = []
        for execution in (returning, held):
            synthesis.started.clear()
            consumers.append(
                await _start_service_synthesis(
                    service, supervisor, execution, f"context-{execution.turn_id}"
                )
            )
            await synthesis.started.wait()
        returning_stream, held_stream = synthesis.streams
        cancellations = [
            pipeline._CancelSynthesisFrame(  # pyright: ignore[reportPrivateUsage]
                execution_id=execution.execution_id
            )
            for execution in (returning, held)
        ]
        for cancellation in cancellations:
            await service.process_frame(cancellation, DOWN)
        assert [cancellation.synthesis_released for cancellation in cancellations] == [
            False,
            False,
        ], "precondition: both batches were executing at their cancel"
        assert decisions.declared == [], "a wedge was declared at the cancel itself"
        returning_stream.deliver(_SERVICE_DONE)
        assert returning_stream.released, "precondition: the service's done let it go"
        # Window: until the held sibling's grace ends (plus slack). The returning
        # one's grace ends first, so a report for it lands before this.
        # Reddening value: the returning turn anywhere in the reports.
        assert await suspicions.any_within(
            _TEST_WEDGE_GRACE_S + _WEDGE_DECISION_SLACK_S
        ), "control: the held sibling was never reported a suspected hang"
        assert suspicions.turn_ids == [held_turn], (
            f"suspected hangs reported: {suspicions.turn_ids}"
        )
        assert decisions.executions == [], (
            f"a delegated batch degraded the synthesizer: {decisions.executions}"
        )
        held_stream.deliver(_SERVICE_DONE)
        assert [await consumer for consumer in consumers] == [False, False]
        assert service._context_remote_work == {}  # pyright: ignore[reportPrivateUsage]

    asyncio.run(scenario())
def test_the_clients_own_give_up_is_not_word_that_a_delegated_batch_returned(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The client stops waiting on a service that acknowledged the batch as
    still executing and then said nothing: that expiry is no release."""
    grace_s = 1.5
    # Inside the grace, and long enough that the stream's own read deadline
    # (the same value) cannot beat the cancel this test sends.
    client_expiry_s = 0.5
    synthesis = _DelegatedSynthesis(
        on_cancel=_acknowledge_cancel(released=False), deadline_s=client_expiry_s
    )
    decisions = _WedgeDecisions()
    service, supervisor = _supervised_delegated_voice(
        monkeypatch, synthesis, decisions, grace_s=grace_s
    )
    suspicions = _HangSuspicions(monkeypatch)
    client_turn_id = "9d2e0f3a-5f4b-4e8c-a01b-3d4e5f6a7b87"
    execution = pipeline._SynthesisExecutionFrame(  # pyright: ignore[reportPrivateUsage]
        turn_id=87,
        claim_token="claim-87",
        execution_id="expired-execution-87",
        client_turn_id=client_turn_id,
    )
    cancellation = pipeline._CancelSynthesisFrame(  # pyright: ignore[reportPrivateUsage]
        execution_id=execution.execution_id
    )

    async def scenario() -> None:
        loop = asyncio.get_running_loop()
        consumer = await _start_service_synthesis(
            service, supervisor, execution, "expired-context-87"
        )
        await synthesis.started.wait()
        [stream] = synthesis.streams
        expired = asyncio.Event()
        stream.add_release_callback(expired.set)
        cancelled_at = loop.time()
        await service.process_frame(cancellation, DOWN)
        assert not cancellation.synthesis_released, "precondition: batch executing"
        assert await consumer is False, "precondition: the cancel ended the consumer"
        assert decisions.declared == [], "a wedge was declared at the cancel itself"
        # Precondition window: the expiry, the stream's only release here, fires
        # inside the grace.
        await asyncio.wait_for(expired.wait(), grace_s)
        assert stream.abandoned, "precondition: the stream gave up, unanswered"
        assert not stream.released, "an abandoned request claimed it holds nothing"
        # Window: the grace plus slack from the cancel. Reddening values: no
        # report in it, or one before the grace.
        assert await suspicions.any_within(grace_s + _WEDGE_DECISION_SLACK_S), (
            "the client's give-up expiry was taken for the batch's release"
        )
        [(report, reported_at)] = suspicions.reported
        assert report.get("turn_id") == client_turn_id, report
        assert reported_at - cancelled_at >= grace_s, (
            f"reported {reported_at - cancelled_at:.3f} s after the cancel, "
            f"inside the {grace_s} s grace"
        )
        assert decisions.declared == [], (
            f"a delegated batch degraded the synthesizer: {decisions.executions}"
        )
        assert service._context_remote_work == {}  # pyright: ignore[reportPrivateUsage]

    asyncio.run(scenario())
def test_a_wedge_decision_still_pending_ends_with_its_supervisor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Torn down inside the grace, the supervisor declares nothing afterwards,
    leaves no task of its own behind, and says which reply it never decided."""
    synthesis = _DelegatedSynthesis(on_cancel=_acknowledge_cancel(released=False))
    decisions = _WedgeDecisions()
    service, supervisor = _supervised_delegated_voice(monkeypatch, synthesis, decisions)
    events: list[tuple[str, dict[str, object]]] = []

    def record(event_name: str, **fields: object) -> None:
        events.append((event_name, fields))

    monkeypatch.setattr(pipeline, "emit_event", record)
    client_turn_id = "6f1d3c0e-2a4b-4c8d-9e7f-0a1b2c3d4e5f"
    execution = pipeline._SynthesisExecutionFrame(  # pyright: ignore[reportPrivateUsage]
        turn_id=88,
        claim_token="claim-88",
        execution_id="torn-down-execution-88",
        client_turn_id=client_turn_id,
    )
    cancellation = pipeline._CancelSynthesisFrame(  # pyright: ignore[reportPrivateUsage]
        execution_id=execution.execution_id
    )

    async def scenario() -> None:
        consumer = await _start_service_synthesis(
            service, supervisor, execution, "torn-down-context-88"
        )
        await synthesis.started.wait()
        before_cancel = asyncio.all_tasks()
        await service.process_frame(cancellation, DOWN)
        assert not cancellation.synthesis_released, "precondition: batch executing"
        assert await consumer is False, "precondition: the cancel ended the consumer"
        assert decisions.declared == [], "a wedge was declared at the cancel itself"
        awaiting_grace = asyncio.all_tasks() - before_cancel
        assert awaiting_grace, "precondition: nothing was awaiting the grace"
        await supervisor.cleanup()
        left = asyncio.all_tasks() - before_cancel
        assert left == set(), f"tasks outlived the supervisor: {left}"
        # Window: the whole grace plus slack after teardown.
        # Reddening value: any declaration or suspected hang in it.
        assert not await decisions.any_within(
            _TEST_WEDGE_GRACE_S + _WEDGE_DECISION_SLACK_S
        ), f"declared after teardown: {decisions.executions}"
        suspected = [name for name, _ in events if name == _HANG_SUSPECTED_EVENT]
        assert suspected == [], f"reported after teardown: {events}"
        synthesis.streams[0].deliver(_SERVICE_DONE)
        assert service._context_remote_work == {}  # pyright: ignore[reportPrivateUsage]

    asyncio.run(scenario())

    undecided = [
        fields for name, fields in events if name == "voice.synthesis_wedge_undecided"
    ]
    assert len(undecided) == 1, f"teardown left no trace of the open decision: {events}"
    [report] = undecided
    assert report.get("severity") == logging.WARNING
    assert report.get("turn_id") == client_turn_id
    waited_ms = report.get("duration_ms")
    assert isinstance(waited_ms, float)
    assert 0.0 <= waited_ms < _TEST_WEDGE_GRACE_S * 1000, report
def test_a_delegated_request_the_client_gave_up_on_is_still_held_at_the_cancel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A request the client stopped waiting on before the deadline's cancel may
    still be executing in the service: it is not released, and nothing will
    ever say it let go, so the cancel is a suspected hang at once. Delegated, it
    is never a wedge (D5): the service judges its own hangs."""
    client_expiry_s = 0.2
    # The stand-in service never answers: not the batch, not the cancel.
    synthesis = _DelegatedSynthesis(deadline_s=client_expiry_s)
    decisions = _WedgeDecisions()
    service, supervisor = _supervised_delegated_voice(monkeypatch, synthesis, decisions)
    suspicions = _HangSuspicions(monkeypatch)
    client_turn_id = "2f3a4b5c-6d7e-4f80-91a2-b3c4d5e6f789"
    execution = pipeline._SynthesisExecutionFrame(  # pyright: ignore[reportPrivateUsage]
        turn_id=89,
        claim_token="claim-89",
        execution_id="abandoned-execution-89",
        client_turn_id=client_turn_id,
    )
    cancellation = pipeline._CancelSynthesisFrame(  # pyright: ignore[reportPrivateUsage]
        execution_id=execution.execution_id
    )

    async def scenario() -> None:
        consumer = await _start_service_synthesis(
            service, supervisor, execution, "abandoned-context-89"
        )
        await synthesis.started.wait()
        [stream] = synthesis.streams
        gave_up = asyncio.Event()
        stream.add_release_callback(gave_up.set)
        # The read deadline cancels; that cancel then expires unanswered.
        await asyncio.wait_for(
            gave_up.wait(), 2 * client_expiry_s + _WEDGE_DECISION_SLACK_S
        )
        assert synthesis.cancels == 1, "precondition: the stream cancelled itself"
        assert stream.abandoned, "precondition: the stream gave up, unanswered"
        await asyncio.wait_for(consumer, _WEDGE_DECISION_SLACK_S)
        await service.process_frame(cancellation, DOWN)
        assert not cancellation.synthesis_released, (
            "a request abandoned unanswered was reported released"
        )
        # Reddening value (HEAD): the cancel declared a wedge (degraded) at once.
        assert decisions.executions == [], (
            f"a delegated request degraded the synthesizer: {decisions.executions}"
        )
        assert suspicions.turn_ids == [client_turn_id], (
            f"suspected hangs reported: {suspicions.reported}"
        )
        [(report, _)] = suspicions.reported
        assert report.get("duration_ms") == 0.0, report

    asyncio.run(scenario())
def test_each_delegated_batch_restarts_the_reply_audio_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Delivered audio is progress, batch by batch, wherever it is synthesized."""
    synthesis = _DelegatedSynthesis()
    service = _delegated_voice(monkeypatch, synthesis)
    progress: list[str] = []

    async def note_started(
        _execution: pipeline._SynthesisExecutionFrame,  # pyright: ignore[reportPrivateUsage]
    ) -> bool:
        return True

    supervisor = pipeline._SynthesisExecutionSupervisor(  # pyright: ignore[reportPrivateUsage]
        note_started,
        None,
        lambda execution: progress.append(execution.execution_id),
    )
    _capture(monkeypatch, supervisor)

    async def forward_audio(
        context_id: str, frame: Frame | tuple[str, float, str | None, bool] | None
    ) -> None:
        del context_id
        if isinstance(frame, TTSAudioRawFrame):
            await supervisor.process_frame(frame, DOWN)

    monkeypatch.setattr(service, "append_to_audio_context", forward_audio)
    execution = pipeline._SynthesisExecutionFrame(  # pyright: ignore[reportPrivateUsage]
        turn_id=84, claim_token="claim-84", execution_id="remote-execution-84"
    )

    async def scenario() -> None:
        consumer = await _start_service_synthesis(
            service, supervisor, execution, "remote-context-84"
        )
        await synthesis.started.wait()
        [stream] = synthesis.streams
        for sequence in range(2):
            stream.deliver(_service_audio(sequence, np.ones(4, dtype=np.float32)))
            expected = [execution.execution_id] * (sequence + 1)
            deadline = asyncio.get_running_loop().time() + 1.0
            while progress != expected:
                assert asyncio.get_running_loop().time() < deadline, (
                    f"batch {sequence} did not count as progress: {progress}"
                )
                await asyncio.sleep(0.01)
        stream.deliver(_SERVICE_DONE)
        await asyncio.wait_for(consumer, 1.0)
        assert progress == [execution.execution_id] * 2

    asyncio.run(scenario())
def test_a_delegated_voice_hands_each_job_state_to_its_supervisor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """What the service says of the request reaches the reply clock's owner:
    the voice turns each change its stream hears into a phase frame, which the
    supervisor applies to the execution the context belongs to."""
    synthesis = _DelegatedSynthesis()
    service = _delegated_voice(monkeypatch, synthesis)
    phases: list[tuple[str, str]] = []

    async def note_started(
        _execution: pipeline._SynthesisExecutionFrame,  # pyright: ignore[reportPrivateUsage]
    ) -> bool:
        return True

    def note_phase(
        execution: pipeline._SynthesisExecutionFrame,  # pyright: ignore[reportPrivateUsage]
        phase: str,
    ) -> None:
        phases.append((execution.execution_id, phase))

    supervisor = pipeline._SynthesisExecutionSupervisor(  # pyright: ignore[reportPrivateUsage]
        note_started, on_phase=note_phase
    )
    _capture(monkeypatch, supervisor)
    monkeypatch.setattr(service, "push_frame", supervisor.process_frame)
    execution = pipeline._SynthesisExecutionFrame(  # pyright: ignore[reportPrivateUsage]
        turn_id=90, claim_token="claim-90", execution_id="remote-execution-90"
    )
    reported: list[tuple[JobState, int, str | None]] = [
        ("queued", 0, None),
        ("held", 0, "live_speech"),
        ("held", 0, "live_recall"),
        ("running", 0, None),
    ]

    async def scenario() -> None:
        consumer = await _start_service_synthesis(
            service, supervisor, execution, "remote-context-90"
        )
        await synthesis.started.wait()
        [stream] = synthesis.streams
        expected: list[tuple[str, str]] = []
        for state, unit, reason in reported:
            stream.deliver(_service_state(state, unit, reason))
            if not expected or expected[-1][1] != state:
                expected.append((execution.execution_id, state))
            deadline = asyncio.get_running_loop().time() + 1.0
            while phases != expected:
                assert asyncio.get_running_loop().time() < deadline, (
                    f"{state} never reached the supervisor: {phases}"
                )
                await asyncio.sleep(0.01)
        stream.deliver(_service_audio(0, np.ones(4, dtype=np.float32)))
        stream.deliver(_SERVICE_DONE)
        await asyncio.wait_for(consumer, 1.0)

    asyncio.run(scenario())

    # Reddening values: a phase missing, out of order, or one per report rather
    # than per change (the held-for-another-reason report is no new phase).
    assert phases == [
        (execution.execution_id, "queued"),
        (execution.execution_id, "held"),
        (execution.execution_id, "running"),
    ]
@pytest.mark.parametrize(
    ("kind", "outage"),
    [
        ("wedged", True),
        ("unavailable", True),
        ("socket", True),
        ("connect", True),
        ("synthesize", False),
        ("deadline", False),
    ],
)
def test_a_delegated_reply_that_its_service_fails_reports_the_failure(
    kind: str, outage: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """D6: a request the service ended by failing as a whole (wedged, its
    socket lost, unreachable, unavailable) reports the phase `failed`, which the
    reply's clock owner retries once the service answers warm. A failure of
    the request itself (its synthesis, its deadline) does not."""
    synthesis = _UnreachableSynthesis() if kind == "connect" else _DelegatedSynthesis()
    service = _delegated_voice(monkeypatch, synthesis)
    phases: list[tuple[str, str]] = []

    async def note_started(
        _execution: pipeline._SynthesisExecutionFrame,  # pyright: ignore[reportPrivateUsage]
    ) -> bool:
        return True

    def note_phase(
        execution: pipeline._SynthesisExecutionFrame,  # pyright: ignore[reportPrivateUsage]
        phase: str,
    ) -> None:
        phases.append((execution.execution_id, phase))

    supervisor = pipeline._SynthesisExecutionSupervisor(  # pyright: ignore[reportPrivateUsage]
        note_started, on_phase=note_phase
    )
    _capture(monkeypatch, supervisor)
    monkeypatch.setattr(service, "push_frame", supervisor.process_frame)
    execution = pipeline._SynthesisExecutionFrame(  # pyright: ignore[reportPrivateUsage]
        turn_id=91, claim_token="claim-91", execution_id="remote-execution-91"
    )

    async def scenario() -> None:
        consumer = await _start_service_synthesis(
            service, supervisor, execution, "remote-context-91"
        )
        await synthesis.started.wait()
        [stream] = synthesis.streams
        if kind == "socket":
            stream.deliver(_service_state("running", 0, None))
            stream.deliver(InferenceUnavailable("socket"))
        elif kind != "connect":
            stream.deliver(_service_state("running", 0, None))
            stream.deliver(
                InferenceFrame(
                    header={"type": "error", "id": "remote", "kind": kind},
                    payload=b"",
                )
            )
        await asyncio.wait_for(consumer, 1.0)
        # Window: the phase pushes the voice started before its stream ended.
        for _ in range(50):
            if phases and phases[-1][1] == "failed":
                break
            await asyncio.sleep(0.01)

    asyncio.run(scenario())

    print(f"[sw2-r2 failed phase] kind={kind} phases={phases}")
    failed = [phase for _, phase in phases if phase == "failed"]
    # Reddening values: no `failed` for an outage (HEAD), or one for a failure
    # of the request itself.
    assert failed == (["failed"] if outage else []), phases
    if outage:
        assert phases[-1] == (execution.execution_id, "failed"), phases
def test_a_delegated_voice_keeps_its_context_open_while_the_service_reports_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """D3a: every report the service sends, unchanged or not, refreshes the
    reply's audio context, so a reply held past pipecat's gap keeps the context
    its audio will land in; once the reports stop, the gap ends it as before."""
    gap_s = 0.3
    synthesis = _DelegatedSynthesis(deadline_s=10.0)
    service = _delegated_voice(monkeypatch, synthesis)
    vars(service)["_stop_frame_timeout_s"] = gap_s
    pushed = _capture(monkeypatch, service)
    context_id = "held-context"

    async def scenario() -> tuple[float, int]:
        loop = asyncio.get_running_loop()
        contexts = cast(
            "dict[str, asyncio.Queue[object]]", vars(service)["_audio_contexts"]
        )
        contexts[context_id] = asyncio.Queue()
        await contexts[context_id].put(TTSStartedFrame(context_id=context_id))
        handler = asyncio.create_task(
            service._handle_audio_context(context_id)  # pyright: ignore[reportPrivateUsage]
        )
        frames = service.run_tts("Held reply.", context_id)
        receiving = asyncio.create_task(anext(frames))
        await synthesis.started.wait()
        [stream] = synthesis.streams
        reported_from = last_report = loop.time()
        # The service's heartbeat: the same report three times a gap, for four
        # gaps. Reddening value: the context closing inside them.
        while loop.time() - reported_from < 4 * gap_s:
            stream.deliver(_service_state("held", 0, "live_speech"))
            last_report = loop.time()
            await asyncio.sleep(gap_s / 3)
            assert not handler.done(), (
                f"the context closed {loop.time() - reported_from:.2f} s into a "
                "hold the service kept reporting"
            )
        assert _of_type(pushed, TTSStoppedFrame) == []
        # Positive witness: once the reports stop, the gap (from the last one)
        # still ends it.
        await asyncio.wait_for(handler, 3 * gap_s)
        closed_after = loop.time() - last_report
        stream.deliver(_SERVICE_DONE)
        with suppress(StopAsyncIteration):
            await asyncio.wait_for(receiving, 1.0)
        return closed_after, len(_of_type(pushed, TTSStoppedFrame))

    closed_after, stopped = asyncio.run(scenario())

    assert stopped == 1
    assert gap_s * 0.9 <= closed_after <= 2 * gap_s, closed_after
@pytest.mark.parametrize("delegated", [False, True], ids=["local", "delegated"])
def test_the_per_connection_voice_build_is_reported_where_it_happens(
    delegated: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """AC-14's witness: reported when this process builds the voice, else not."""
    events: list[tuple[str, dict[str, object]]] = []

    def record(event_name: str, **fields: object) -> None:
        events.append((event_name, fields))

    def initialize_without_native_model(
        service: KokoroTTSService,
        *,
        settings: KokoroTTSSettings,
        stop_frame_timeout_s: float,
    ) -> None:
        TTSService.__init__(  # pyright: ignore[reportUnknownMemberType]
            service,
            push_start_frame=True,
            push_stop_frames=True,
            settings=settings,
            stop_frame_timeout_s=stop_frame_timeout_s,
        )

    monkeypatch.setattr(pipeline, "_uses_inference_service", lambda: delegated)
    monkeypatch.setattr(KokoroTTSService, "__init__", initialize_without_native_model)
    monkeypatch.setattr(pipeline, "emit_event", record)

    voice = pipeline._bind_connection_voice(  # pyright: ignore[reportPrivateUsage]
        KokoroTTSSettings(voice="af_heart", language=Language.EN)
    )

    assert isinstance(voice, pipeline._SharedVoiceKokoroTTSService)  # pyright: ignore[reportPrivateUsage]
    loads = [fields for name, fields in events if name == "tts.voice.load"]
    if delegated:
        assert loads == []
    else:
        [load] = loads
        assert (load["operation"], load["outcome"], load["artifact"]) == (
            "connection",
            "success",
            "voices-v1.0.bin",
        )
def test_a_delegating_server_builds_no_voice_session_and_reports_the_services(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In production the voice is warm when the inference service says it is."""
    import onnxruntime

    def refuse(*args: object, **kwargs: object) -> None:
        del args, kwargs
        raise AssertionError("the serving process built a voice session")

    monkeypatch.setattr(pipeline, "_uses_inference_service", lambda: True)
    monkeypatch.setattr(pipeline, "_kokoro_session", None)
    monkeypatch.setattr(pipeline, "_remote_tts_warm", False)
    monkeypatch.setattr(onnxruntime, "InferenceSession", refuse)

    pipeline.prewarm_tts()

    assert pipeline._kokoro_session is None  # pyright: ignore[reportPrivateUsage]
    assert not pipeline.tts_is_warm()
    pipeline.set_remote_tts_warm(True)
    assert pipeline.tts_is_warm()
    pipeline.set_remote_tts_warm(False)
    assert not pipeline.tts_is_warm()
@pytest.mark.parametrize(
    "boundary",
    [
        "interruption-before-first-start",
        "interruption-mid-response",
        "cancel-then-interruption",
        "cancel-frame",
        "normal-end",
        "end-frame",
    ],
)
@pytest.mark.parametrize("execution_state", ["queued", "started", "cancelled"])
def test_tts_path_boundaries_cannot_transfer_an_execution_to_the_next_response(
    boundary: str,
    execution_state: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real synthesis and every TTS-path owner fence the following response."""

    def initialize_without_native_model(
        service: KokoroTTSService,
        *,
        settings: KokoroTTSSettings,
        stop_frame_timeout_s: float,
    ) -> None:
        TTSService.__init__(  # pyright: ignore[reportUnknownMemberType]
            service,
            push_start_frame=True,
            push_stop_frames=True,
            settings=settings,
            stop_frame_timeout_s=stop_frame_timeout_s,
        )

    monkeypatch.setattr(KokoroTTSService, "__init__", initialize_without_native_model)
    service = pipeline._SharedVoiceKokoroTTSService(  # pyright: ignore[reportPrivateUsage]
        settings=KokoroTTSSettings(model=None, voice="af_heart", language=Language.EN)
    )
    deterministic = pipeline._DeterministicTestTTS()  # pyright: ignore[reportPrivateUsage]
    charged: list[str] = []
    degraded: list[str] = []

    async def charge(
        execution: pipeline._SynthesisExecutionFrame,  # pyright: ignore[reportPrivateUsage]
    ) -> bool:
        charged.append(execution.execution_id)
        return True

    supervisor = pipeline._SynthesisExecutionSupervisor(  # pyright: ignore[reportPrivateUsage]
        charge,
        lambda execution: degraded.append(execution.execution_id),
    )
    archived: list[tuple[int, bytes]] = []

    def archive(turn_id: int, _claim: str | None, pcm: bytes, _rate: int) -> bool:
        archived.append((turn_id, pcm))
        return True

    archiver = AssistantVoiceArchiver(
        persist=archive,
        text_hold_s=60.0,
    )
    archive_returned = _witness_archive_returns(monkeypatch, archiver, (81, 82))
    live: list[bytes] = []
    published: list[dict[str, object]] = []
    transcript_published = {turn_id: asyncio.Event() for turn_id in (81, 82)}
    audio_a = asyncio.Event()
    audio_b = asyncio.Event()
    stopped_a = asyncio.Event()
    release_cancelled_a = asyncio.Event()
    deterministic_audio_a = asyncio.Event()
    context_a: str | None = None
    synthesized_texts: list[str] = []
    pcm_b = (b"sentence-b-one", b"sentence-b-two")

    async def collect(frame: Frame, direction: FrameDirection) -> None:
        if isinstance(frame, TTSAudioRawFrame):
            live.append(frame.audio)
            if frame.audio == b"response-a":
                audio_a.set()
            elif frame.audio == pcm_b[-1]:
                audio_b.set()
        elif isinstance(frame, TTSStoppedFrame) and frame.context_id == context_a:
            stopped_a.set()

        if isinstance(frame, OutputTransportMessageUrgentFrame):
            published.append(frame.message)
            turn_id = frame.message.get("id")
            if isinstance(turn_id, int) and turn_id in transcript_published:
                transcript_published[turn_id].set()

    async def collect_deterministic(frame: Frame, _direction: FrameDirection) -> None:
        """Hold A's real deterministic synthesis open for boundary coverage."""
        if (
            isinstance(frame, TTSAudioRawFrame)
            and frame.context_id == "test-tts-1"
            and execution_state in {"started", "cancelled"}
            and not (execution_state == "started" and boundary == "normal-end")
        ):
            deterministic_audio_a.set()
            await asyncio.Event().wait()

    async def no_processor_task_reset() -> None:
        """The direct chain has no worker-owned frame-processing task."""

    async def push_service_output(
        frame: Frame, direction: FrameDirection = DOWN
    ) -> None:
        await supervisor.process_frame(frame, direction)

    monkeypatch.setattr(service, "push_frame", push_service_output)
    monkeypatch.setattr(supervisor, "push_frame", archiver.process_frame)
    monkeypatch.setattr(archiver, "push_frame", collect)
    monkeypatch.setattr(deterministic, "push_frame", collect_deterministic)
    for processor in (service, supervisor, archiver, deterministic):
        monkeypatch.setattr(processor, "_start_interruption", no_processor_task_reset)

    execution_a = pipeline._SynthesisExecutionFrame(  # pyright: ignore[reportPrivateUsage]
        turn_id=81,
        claim_token="claim-a",
        execution_id="execution-81",
    )
    execution_b = pipeline._SynthesisExecutionFrame(  # pyright: ignore[reportPrivateUsage]
        turn_id=82,
        claim_token="claim-b",
        execution_id="execution-82",
    )
    cancel_a = pipeline._CancelSynthesisFrame(  # pyright: ignore[reportPrivateUsage]
        execution_id=execution_a.execution_id,
    )

    async def scenario() -> None:
        nonlocal context_a

        synthesis_a: asyncio.Task[None] | None = None
        deterministic_synthesis_a: asyncio.Task[None] | None = None

        def create_task(
            coroutine: Coroutine[object, object, object], name: str | None = None
        ) -> asyncio.Task[object]:
            return asyncio.create_task(coroutine, name=name)

        async def cancel_task(
            task: asyncio.Task[object], timeout: float | None = None
        ) -> None:
            del timeout
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        async def synthesize(
            text: str, context_id: str
        ) -> AsyncGenerator[Frame | None, None]:
            nonlocal context_a
            synthesized_texts.append(text)
            if text.strip() == "Another A.":
                yield TTSAudioRawFrame(
                    audio=b"response-a-tail",
                    sample_rate=24_000,
                    num_channels=1,
                    context_id=context_id,
                )
                return
            if text.strip() == "Response A.":
                context_a = context_id
                yield TTSAudioRawFrame(
                    audio=b"response-a",
                    sample_rate=24_000,
                    num_channels=1,
                    context_id=context_id,
                )
                if execution_state == "cancelled":
                    await release_cancelled_a.wait()
            else:
                for pcm in pcm_b:
                    yield TTSAudioRawFrame(
                        audio=pcm,
                        sample_rate=24_000,
                        num_channels=1,
                        context_id=context_id,
                    )

        for processor in (service, supervisor, archiver):
            monkeypatch.setattr(processor, "create_task", create_task)
            monkeypatch.setattr(processor, "cancel_task", cancel_task)
        clock = SystemClock()
        clock.start()
        for processor in (service, supervisor, archiver):
            vars(processor)["_clock"] = clock
        monkeypatch.setattr(service, "run_tts", synthesize)

        await service.process_frame(StartFrame(), DOWN)
        await service.process_frame(execution_a, DOWN)
        await deterministic.process_frame(execution_a, DOWN)
        if execution_state in {"started", "cancelled"}:
            await service.process_frame(LLMFullResponseStartFrame(), DOWN)
            synthesis_a = asyncio.create_task(
                service.process_frame(LLMTextFrame(text="Response A. Another A."), DOWN)
            )
            await asyncio.wait_for(audio_a.wait(), timeout=1.0)
            await archiver.process_frame(_assistant_transcript(81), DOWN)
            if execution_state == "started":
                await synthesis_a
            await deterministic.process_frame(LLMTextFrame(text="Response A."), DOWN)
            deterministic_synthesis_a = asyncio.create_task(
                deterministic.process_frame(LLMFullResponseEndFrame(), DOWN)
            )
            if not (execution_state == "started" and boundary == "normal-end"):
                await asyncio.wait_for(deterministic_audio_a.wait(), timeout=1.0)
            else:
                await deterministic_synthesis_a
        if execution_state == "cancelled":
            await service.process_frame(cancel_a, DOWN)
            await deterministic.process_frame(cancel_a, DOWN)
            assert synthesis_a is not None
            await synthesis_a
            assert deterministic_synthesis_a is not None
            await deterministic_synthesis_a

        if boundary == "interruption-mid-response":
            boundary_frame: Frame = InterruptionFrame()
        elif boundary == "cancel-then-interruption":
            await service.process_frame(cancel_a, DOWN)
            boundary_frame = InterruptionFrame()
        elif boundary == "cancel-frame":
            boundary_frame = CancelFrame()
        elif boundary == "normal-end":
            boundary_frame = LLMFullResponseEndFrame()
        elif boundary == "end-frame":
            boundary_frame = EndFrame()
        else:
            boundary_frame = InterruptionFrame()
        if boundary == "cancel-frame" and execution_state == "cancelled":
            await asyncio.wait_for(transcript_published[81].wait(), timeout=1.0)
        if isinstance(boundary_frame, EndFrame):
            if execution_state == "started":
                await service.process_frame(LLMFullResponseEndFrame(), DOWN)
                await asyncio.wait_for(stopped_a.wait(), timeout=1.0)
            end_frame_probe = pipeline._SynthesisExecutionFrame(  # pyright: ignore[reportPrivateUsage]
                turn_id=80,
                claim_token="end-frame-probe",
                execution_id="execution-end-frame-probe",
            )
            await service.process_frame(end_frame_probe, DOWN)
            if not supervisor._execution_queue:  # pyright: ignore[reportPrivateUsage]
                await supervisor.process_frame(end_frame_probe, DOWN)
            if not archiver._execution_queue:  # pyright: ignore[reportPrivateUsage]
                await archiver.process_frame(end_frame_probe, DOWN)
            await deterministic.process_frame(end_frame_probe, DOWN)
            assert service._execution_queue  # pyright: ignore[reportPrivateUsage]
            assert supervisor._execution_queue  # pyright: ignore[reportPrivateUsage]
            assert archiver._execution_queue  # pyright: ignore[reportPrivateUsage]
            assert deterministic._execution_queue  # pyright: ignore[reportPrivateUsage]
        await service.process_frame(boundary_frame, DOWN)
        if not (
            boundary == "normal-end" and execution_state in {"started", "cancelled"}
        ):
            await deterministic.process_frame(boundary_frame, DOWN)
        if deterministic_synthesis_a is not None and deterministic_synthesis_a.done():
            await deterministic_synthesis_a
        if boundary == "normal-end" and execution_state == "started":
            await asyncio.wait_for(stopped_a.wait(), timeout=1.0)

        assert not service._execution_queue  # pyright: ignore[reportPrivateUsage]
        assert not supervisor._execution_queue  # pyright: ignore[reportPrivateUsage]
        assert not archiver._execution_queue  # pyright: ignore[reportPrivateUsage]
        assert not deterministic._execution_queue  # pyright: ignore[reportPrivateUsage]
        assert deterministic._active_synthesis is None  # pyright: ignore[reportPrivateUsage]
        assert deterministic._active_execution_id is None  # pyright: ignore[reportPrivateUsage]
        assert not deterministic._text_streamed  # pyright: ignore[reportPrivateUsage]
        if boundary != "normal-end":
            assert not supervisor._contexts  # pyright: ignore[reportPrivateUsage]
            assert not archiver._contexts  # pyright: ignore[reportPrivateUsage]

        if context_a is not None:
            await supervisor.process_frame(
                TTSAudioRawFrame(
                    audio=b"late-response-a",
                    sample_rate=24_000,
                    num_channels=1,
                    context_id=context_a,
                ),
                DOWN,
            )
        assert b"late-response-a" not in live, (
            "late response A audio crossed its response boundary"
        )

        charged_before_b = len(charged)
        if isinstance(boundary_frame, (CancelFrame, EndFrame)):
            await service.process_frame(StartFrame(), DOWN)
        await service.process_frame(execution_b, DOWN)
        await deterministic.process_frame(execution_b, DOWN)
        assert list(deterministic._execution_queue) == [execution_b]  # pyright: ignore[reportPrivateUsage]
        await deterministic.process_frame(LLMTextFrame(text="Response B."), DOWN)
        await service.process_frame(LLMFullResponseStartFrame(), DOWN)
        await service.process_frame(LLMTextFrame(text="Response B."), DOWN)
        await archiver.process_frame(_assistant_transcript(82), DOWN)
        await service.process_frame(LLMFullResponseEndFrame(), DOWN)
        try:
            await asyncio.wait_for(audio_b.wait(), timeout=1.0)
        except TimeoutError:
            pytest.fail(
                "response B was suppressed after the boundary: "
                f"cancelled={service._response_cancelled!r}, "  # pyright: ignore[reportPrivateUsage]
                f"synthesized={synthesized_texts!r}"
            )
        await deterministic.process_frame(LLMFullResponseEndFrame(), DOWN)
        await asyncio.wait_for(archive_returned[82].wait(), timeout=1.0)
        await asyncio.wait_for(transcript_published[82].wait(), timeout=1.0)

        a_was_archived = execution_state == "started" and boundary in {
            "normal-end",
            "end-frame",
        }
        if a_was_archived:
            await asyncio.wait_for(archive_returned[81].wait(), timeout=1.0)
        if execution_state != "queued":
            await asyncio.wait_for(transcript_published[81].wait(), timeout=1.0)

        assert charged[charged_before_b:] == [execution_b.execution_id]

        if not isinstance(boundary_frame, EndFrame):
            await service.process_frame(EndFrame(), DOWN)

    asyncio.run(scenario())

    a_was_archived = execution_state == "started" and boundary in {
        "normal-end",
        "end-frame",
    }
    expected_a_pcm = (
        b"response-aresponse-a-tail"
        if execution_state == "started" and boundary in {"normal-end", "end-frame"}
        else b"response-a"
    )
    expected_archived = (
        [(execution_a.turn_id, expected_a_pcm)] if a_was_archived else []
    ) + [(execution_b.turn_id, b"".join(pcm_b))]
    expected_live = (
        ([b"response-a"] if execution_state != "queued" else [])
        + (
            [b"response-a-tail"]
            if execution_state == "started" and boundary in {"normal-end", "end-frame"}
            else []
        )
        + list(pcm_b)
    )
    expected_transcript_disposition = (
        [] if execution_state == "queued" else [(81, a_was_archived)]
    ) + [(82, True)]

    assert archived == expected_archived
    assert live == expected_live
    assert degraded == [], "finished or cancellable synthesis is not a native wedge"
    assert [
        (message.get("id"), message.get("has_audio") is True)
        for message in published
        if message.get("type") == "transcript"
    ] == expected_transcript_disposition
    assert not archiver._pending_transcripts  # pyright: ignore[reportPrivateUsage]
    assert not archiver._preview_tasks  # pyright: ignore[reportPrivateUsage]
    assert not archiver._preview_sent  # pyright: ignore[reportPrivateUsage]
def test_archiver_drops_a_barged_fragment_rather_than_misattach(
    monkeypatch: pytest.MonkeyPatch, metric_calls: list[MetricCall]
) -> None:
    """A barge-in starts a new reply before the last one flushed. When the turn
    the audio belongs to changes, the archiver drops the stale fragment instead
    of gluing it onto the new turn — so turn 8 gets only its own speech."""
    archiver, archived, _, _ = _recording_archiver(monkeypatch)

    asyncio.run(_start_synthesis(archiver, "old"))
    asyncio.run(archiver.process_frame(_tts_audio(b"\x07\x07", context_id="old"), DOWN))
    asyncio.run(archiver.process_frame(_assistant_transcript(7), DOWN))
    asyncio.run(_start_synthesis(archiver, "new", turn_id=8))
    asyncio.run(archiver.process_frame(_tts_audio(b"\x08\x08", context_id="new"), DOWN))
    asyncio.run(archiver.process_frame(_assistant_transcript(8), DOWN))
    asyncio.run(archiver.process_frame(TTSStoppedFrame(context_id="new"), DOWN))

    assert archived == [(8, b"\x08\x08", 24_000)]
def test_archiver_discards_audio_when_torn_down(
    monkeypatch: pytest.MonkeyPatch, metric_calls: list[MetricCall]
) -> None:
    """Cancelled or ended mid-utterance, the buffered speech is dropped: a
    later bot-stopped frame must not resurrect a half-spoken reply."""
    archiver, archived, pushed, _ = _recording_archiver(monkeypatch)

    asyncio.run(_start_synthesis(archiver, "reply"))
    asyncio.run(
        archiver.process_frame(_tts_audio(b"\x01\x02", context_id="reply"), DOWN)
    )
    asyncio.run(archiver.process_frame(_assistant_transcript(), DOWN))
    asyncio.run(archiver.process_frame(CancelFrame(), DOWN))
    asyncio.run(archiver.process_frame(BotStoppedSpeakingFrame(), UP))

    assert archived == []
    assert _of_type(pushed, CancelFrame)  # teardown still propagates
    transcript = _of_type(pushed, OutputTransportMessageUrgentFrame)[0]
    assert "has_audio" not in transcript.message
def test_archiver_preserves_a_superseded_reply_when_owner_left(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AC-8: the owner backgrounded and a resend/replay supersedes the in-flight
    reply before its TTSStoppedFrame. The buffered audio is the answer that has
    to survive — the archiver must flush it to the turn and complete, not drop it."""
    archiver, archived, completed, _ = _recording_archiver_with_preserve(monkeypatch)

    asyncio.run(_start_synthesis(archiver, "reply-1"))
    asyncio.run(archiver.process_frame(_tts_audio(b"\x01\x02"), DOWN))
    asyncio.run(archiver.process_frame(_assistant_transcript(), DOWN))
    # Owner left; a resend/replay opens a fresh reply before this one flushed.
    asyncio.run(_start_synthesis(archiver, "reply-2", turn_id=8))
    asyncio.run(
        archiver.process_frame(_tts_audio(b"\x08\x08", context_id="reply-2"), DOWN)
    )
    asyncio.run(archiver.process_frame(_assistant_transcript(8), DOWN))
    asyncio.run(archiver.process_frame(TTSStoppedFrame(context_id="reply-2"), DOWN))

    # reply-1's buffered audio was archived when superseded, then reply-2 flushed.
    assert (7, b"\x01\x02", 24_000) in archived
    assert (8, b"\x08\x08", 24_000) in archived
    assert completed, (
        "the owner-left detached reply was never reported as finished and durable"
    )
def test_archiver_preserves_a_superseded_reply_on_interruption_when_owner_left(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AC-8 variant: the supersede arrives as a CancelFrame (teardown) while the
    owner-left detach wait is active. Persist the buffered audio, don't discard."""
    archiver, archived, completed, pushed = _recording_archiver_with_preserve(
        monkeypatch
    )

    asyncio.run(_start_synthesis(archiver, "reply"))
    asyncio.run(
        archiver.process_frame(_tts_audio(b"\x01\x02", context_id="reply"), DOWN)
    )
    asyncio.run(archiver.process_frame(_assistant_transcript(), DOWN))
    asyncio.run(archiver.process_frame(CancelFrame(), DOWN))
    asyncio.run(archiver.process_frame(BotStoppedSpeakingFrame(), UP))

    assert archived == [(7, b"\x01\x02", 24_000)]
    assert completed, "the owner-left cancelled answer was not reported finished"
    assert _of_type(pushed, CancelFrame)  # teardown still propagates
    transcripts = _of_type(pushed, OutputTransportMessageUrgentFrame)
    assert len(transcripts) == 1  # one reply, published with its preserved audio
    assert transcripts[-1].message.get("has_audio") is True
def test_bottextrelay_accumulates_and_ships_full_reply(
    monkeypatch: pytest.MonkeyPatch, metric_calls: list[MetricCall]
) -> None:
    recorded: list[str] = []
    relay = BotTextRelay(
        get_language=lambda: "es",
        get_modality=lambda: "voice",
        recorder=lambda text, _recovery, _answers, _covered, _safety: recorded.append(text),
    )
    pushed = _capture(monkeypatch, relay)
    asyncio.run(relay.process_frame(LLMTextFrame(text="Hola "), DOWN))
    asyncio.run(relay.process_frame(LLMTextFrame(text="mundo"), DOWN))
    asyncio.run(relay.process_frame(LLMFullResponseEndFrame(), DOWN))
    assert recorded == ["Hola mundo"]
    assert _messages(pushed) == [
        {
            "type": "transcript",
            "role": "assistant",
            "language": "es",
            "text": "Hola mundo",
            "pc_id": "",
        }
    ]
    turns = _named(metric_calls, "therapy_conversation_turns_total")
    assert turns
    assert turns[0]["outcome"] == "success"
def test_bottextrelay_carries_canonical_recovery_identity_to_persistence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Recovery response frames name their immutable canonical assistant row."""
    recovery = VoiceReplyRecovery(
        assistant_turn_id=71,
        session_id="canonical-session",
        client_turn_ids=("canonical-client-turn",),
        claim_token="canonical-claim",
        synthesis_attempts=1,
        language="en",
        text="Canonical recovery answer.",
    )
    recorded: list[tuple[str, VoiceReplyRecovery | None]] = []

    def record(
        text: str, identity: VoiceReplyRecovery | None, _generation: int | None,
        _covered: tuple[int, ...], _safety: bool,
    ) -> PersistedVoiceTurn:
        recorded.append((text, identity))
        return PersistedVoiceTurn(
            id=recovery.assistant_turn_id,
            session_id=recovery.session_id,
            text=recovery.text,
            language=recovery.language,
        )

    relay = BotTextRelay(get_language=lambda: "en", recorder=record)
    _capture(monkeypatch, relay)

    for frame in pipeline._canonical_reply_response_frames(  # pyright: ignore[reportPrivateUsage]
        recovery
    ):
        asyncio.run(relay.process_frame(frame, DOWN))

    assert recorded == [(recovery.text, recovery)]
def test_the_assembler_says_which_conversation_it_heard_me_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The point: the words under my own bubble belong to one conversation too.

    The companion's replies are not the only thing that can arrive late. This
    is where the words under the owner's own bubble come from — the server
    saying what it made of a recording — and a decode that lands after they
    gave up and started again would open the new conversation with a sentence
    they spoke into the old one. A conversation they have not said anything in
    yet, already showing them saying something.

    The client drops what does not belong to the conversation it is showing,
    but it can only do that if it is told, and an untagged message is one it
    has no grounds to refuse.
    """
    buffer = UserTurnBuffer()
    buffer.add_text("I had a long day.", "en")
    stored: list[tuple[bytes, str, str]] = []
    assembler = UserTurnAssembler(
        buffer,
        persist=_persisting_to(stored),
        pc_id="the-one-I-walked-out-of",
    )
    pushed = _capture(monkeypatch, assembler)

    asyncio.run(assembler.process_frame(LLMContextFrame(context=LLMContext()), DOWN))

    quoted = [cast(dict[str, object], m) for m in _messages(pushed)]
    assert quoted, "the assembler said nothing at all"
    assert quoted[0].get("pc_id") == "the-one-I-walked-out-of", (
        f"what I said went out without saying which conversation I said it "
        f"in, so nothing downstream can keep it out of the wrong one: "
        f"{quoted[0]!r}"
    )
def test_bottextrelay_says_which_conversation_it_is_speaking_into(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The point: every reply says which conversation it belongs to.

    Replies are not always wanted by the time they are ready. The refusal of a
    turn nothing came of waits for the server to genuinely stop working before
    it speaks, which can be twenty seconds — and the owner who spoke into
    silence has often given up and opened a new conversation by then. The
    client can only keep that apology out of the new conversation if it can
    tell which one it was meant for, and this is where it is told.

    Held here rather than only in the browser: the empty default is what the
    other tests in this file see, and an empty default that is never filled in
    anywhere is indistinguishable from this working.
    """
    relay = BotTextRelay(get_language=lambda: "en", pc_id="the-one-I-walked-out-of")
    pushed = _capture(monkeypatch, relay)

    asyncio.run(relay.process_frame(LLMTextFrame(text="Say that again?"), DOWN))
    asyncio.run(relay.process_frame(LLMFullResponseEndFrame(), DOWN))

    spoken = [cast(dict[str, object], m) for m in _messages(pushed)]
    assert spoken, "the relay said nothing at all"
    assert spoken[0].get("pc_id") == "the-one-I-walked-out-of", (
        f"a reply went out without saying which conversation it belongs to, "
        f"so nothing downstream can keep it out of the wrong one: {spoken[0]!r}"
    )
def test_bottextrelay_speaks_the_first_sentence_before_the_rest_is_written(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The point: my companion starts answering instead of waiting to finish.

    Measured on the real pipeline: the model produced its first word 21 s after
    the turn closed and its last one 6 s after that, and nothing was spoken
    until the whole reply existed. Those 6 s are silence the owner sits in for
    no reason — the first sentence was ready and speakable the moment it was
    written, and every sentence after it only makes the wait longer.

    A person who has just said something hard out loud reads that silence as
    not being heard. It is the same wound as the dropped turn, arrived at by a
    slower road.
    """
    relay = BotTextRelay(get_language=lambda: "en", get_modality=lambda: "voice")
    pushed = _capture(monkeypatch, relay)

    asyncio.run(relay.process_frame(LLMFullResponseStartFrame(), DOWN))
    asyncio.run(
        relay.process_frame(
            LLMTextFrame(text="That sounds heavy, but also necessary. "), DOWN
        )
    )

    spoken = _of_type(pushed, LLMTextFrame)
    assert spoken, (
        "the first sentence was finished and my companion was still not saying it"
    )
    assert spoken[0].text.startswith("That sounds heavy"), (
        f"something other than my companion's first sentence went out: {spoken[0].text!r}"
    )
    assert _of_type(pushed, LLMFullResponseStartFrame), (
        "the words were sent to be spoken without the frame that opens a reply"
    )
def test_bottextrelay_speaking_early_still_delivers_the_whole_reply(
    monkeypatch: pytest.MonkeyPatch, metric_calls: list[MetricCall]
) -> None:
    """The point: starting sooner must not cost me the end of the sentence.

    The reply is released in pieces now, so the risk is a piece going missing —
    the last one especially, which is where a companion's questions live. What
    is written down and what is said aloud both have to be the whole thing.
    """
    recorded: list[str] = []
    relay = BotTextRelay(
        get_language=lambda: "en",
        get_modality=lambda: "voice",
        recorder=lambda text, _recovery, _answers, _covered, _safety: recorded.append(text),
    )
    pushed = _capture(monkeypatch, relay)

    asyncio.run(relay.process_frame(LLMFullResponseStartFrame(), DOWN))
    for piece in ("That sounds heavy, but also necessary. ", "How did your day start?"):
        asyncio.run(relay.process_frame(LLMTextFrame(text=piece), DOWN))
    asyncio.run(relay.process_frame(LLMFullResponseEndFrame(), DOWN))

    whole = "That sounds heavy, but also necessary. How did your day start?"
    said = "".join(frame.text for frame in _of_type(pushed, LLMTextFrame)).strip()
    assert said == whole, f"what my companion spoke was not the whole reply: {said!r}"
    assert recorded == [whole], (
        f"what my history kept was not the whole reply: {recorded!r}"
    )
    assert _messages(pushed) == [
        {
            "type": "transcript",
            "role": "assistant",
            "language": "en",
            "text": whole,
            "pc_id": "",
        }
    ], "the reply on screen is not the reply that was spoken"
    assert len(_of_type(pushed, LLMFullResponseStartFrame)) == 1, (
        "one reply was framed as more than one, which reads as two answers"
    )
    assert len(_of_type(pushed, LLMFullResponseEndFrame)) == 1, (
        "the reply was never closed off, so the next one runs into it"
    )
def test_bottextrelay_names_the_reply_by_all_of_it_not_by_its_opening(
    monkeypatch: pytest.MonkeyPatch, metric_calls: list[MetricCall]
) -> None:
    """A reply that opens in one language and answers in another is named by the answer.

    Speaking starts before the reply is finished, so the opening decides which
    voice speaks — it cannot also decide what the finished reply was. This model
    opens with an English stage direction and then answers wholly in Spanish;
    judged on its opening the entire Spanish reply reached the client tagged
    `en`, while the text itself reads as Spanish at confidence 1.000.
    """
    relay = BotTextRelay(
        get_language=lambda: "es",
        get_modality=lambda: "voice",
    )
    pushed = _capture(monkeypatch, relay)

    # Long enough on its own to be judged, and English enough to be judged
    # wrongly — the detector calls it `en` at 0.713, just over its threshold.
    opening = "Listening... (pauses for 30 seconds) "
    answer = "Hoy tuvo que ser bastante intenso en muchos aspectos, grandes y pequeños."
    asyncio.run(relay.process_frame(LLMFullResponseStartFrame(), DOWN))
    for piece in (opening, answer):
        asyncio.run(relay.process_frame(LLMTextFrame(text=piece), DOWN))
    asyncio.run(relay.process_frame(LLMFullResponseEndFrame(), DOWN))

    assert [message["language"] for message in _transcript_messages(pushed)] == [
        "es"
    ], (
        "the reply was named by its opening stage direction rather than by the "
        f"answer that followed it: {_messages(pushed)}"
    )
def test_bottextrelay_still_answers_when_the_model_produced_nothing(
    monkeypatch: pytest.MonkeyPatch, metric_calls: list[MetricCall]
) -> None:
    """The point: I told my companion something and it did not go unanswered.

    A model that returns an empty response is a failure on my side of the glass,
    not theirs — but from where the owner sits it is indistinguishable from
    being ignored, which is the one thing this app must never do to someone who
    has just said something hard out loud. So the turn is still reported as
    incomplete, because it was, and the owner still gets an answer, in the
    language they were being spoken to in.
    """
    recorded: list[str] = []
    relay = BotTextRelay(
        get_language=lambda: "es",
        recorder=lambda text, _recovery, _answers, _covered, _safety: recorded.append(text),
    )
    pushed = _capture(monkeypatch, relay)
    asyncio.run(relay.process_frame(LLMFullResponseEndFrame(), DOWN))

    messages = _of_type(pushed, OutputTransportMessageUrgentFrame)
    assert messages, "I spoke and my companion said nothing back at all"
    assert messages[0].message["text"], (
        "my companion answered with an empty message, which reads as silence"
    )
    assert messages[0].message["language"] == "es", (
        "my companion lost its words and then found them in the wrong language"
    )
    assert recorded == [messages[0].message["text"]], (
        "the answer I was shown is not the one my history kept"
    )
    turns = _named(metric_calls, "therapy_conversation_turns_total")
    assert turns
    assert turns[0]["outcome"] == "incomplete", (
        "a turn the model failed to answer must still be reported as incomplete, "
        "or the dashboards will show a healthy conversation that was not one"
    )
def test_bottextrelay_replaces_unsupported_language_with_supported_fallback(
    monkeypatch: pytest.MonkeyPatch, metric_calls: list[MetricCall]
) -> None:
    relay = BotTextRelay(
        get_language=lambda: "pt",
        get_pinned=lambda: "pt",
        get_modality=lambda: "voice",
    )
    pushed = _capture(monkeypatch, relay)

    asyncio.run(relay.process_frame(LLMFullResponseStartFrame(), DOWN))
    asyncio.run(
        relay.process_frame(LLMTextFrame(text="This answer stayed in English."), DOWN)
    )
    assert not _of_type(pushed, LLMTextFrame)  # buffered until language validation
    asyncio.run(relay.process_frame(LLMFullResponseEndFrame(), DOWN))

    assert _messages(pushed) == [
        {
            "type": "transcript",
            "role": "assistant",
            "language": "pt",
            "text": "Só posso responder em inglês, espanhol ou português.",
            "pc_id": "",
        }
    ]
    assert _of_type(pushed, LLMTextFrame)[0].text.startswith("Só posso")
    assert {"kind": "reply_output", "outcome": "mismatch"} in _named(
        metric_calls, "therapy_language_transitions_total"
    )
def test_bottextrelay_keeps_a_supported_reply_the_guess_did_not_predict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A reply is not wrong for arriving in a language nobody pinned.

    With no pin the expected language is inferred from what the owner was heard
    saying, and that inference is the unreliable half of the comparison —
    Spanish reaches the transcript tagged Portuguese often enough to matter.
    Replacing the companion's real Spanish words with a refusal written in
    Portuguese, on a conversation held entirely in Spanish, throws away a good
    reply and says something untrue about what the app can do.
    """
    relay = BotTextRelay(get_language=lambda: "pt", get_modality=lambda: "voice")
    pushed = _capture(monkeypatch, relay)
    spanish = (
        "Claro que sí, entiendo perfectamente lo que me estás contando, "
        "y quiero acompañarte en esto con toda la calma que necesites."
    )

    asyncio.run(relay.process_frame(LLMFullResponseStartFrame(), DOWN))
    asyncio.run(relay.process_frame(LLMTextFrame(text=spanish), DOWN))
    asyncio.run(relay.process_frame(LLMFullResponseEndFrame(), DOWN))

    assert _transcript_messages(pushed)[0]["text"] == spanish, (
        "the companion's own words were thrown away for a refusal it did not need"
    )
    assert _transcript_messages(pushed)[0]["language"] == "es", (
        "the reply reached the owner tagged as a language it was not written in"
    )
def test_bottextrelay_replaces_arabic_output_when_english_is_expected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    relay = BotTextRelay(get_language=lambda: "en")
    pushed = _capture(monkeypatch, relay)
    asyncio.run(relay.process_frame(LLMFullResponseStartFrame(), DOWN))
    asyncio.run(relay.process_frame(LLMTextFrame(text="هذا رد عربي."), DOWN))
    asyncio.run(relay.process_frame(LLMFullResponseEndFrame(), DOWN))
    assert _transcript_messages(pushed)[0]["language"] == "en"
    assert _transcript_messages(pushed)[0]["text"].startswith("I can reply only")
def test_bottextrelay_validates_provider_without_response_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    relay = BotTextRelay(get_language=lambda: "en")
    pushed = _capture(monkeypatch, relay)
    asyncio.run(relay.process_frame(LLMTextFrame(text="Sehr gut, vielen Dank."), DOWN))
    assert not _of_type(pushed, LLMTextFrame)
    asyncio.run(relay.process_frame(LLMFullResponseEndFrame(), DOWN))
    assert _transcript_messages(pushed)[0]["language"] == "en"
    assert _transcript_messages(pushed)[0]["text"].startswith("I can reply only")
def test_regression_german_reply_never_reaches_transcript_or_tts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """German model output must not appear when auto mode expects English."""
    relay = BotTextRelay(get_language=lambda: "en", get_modality=lambda: "voice")
    pushed = _capture(monkeypatch, relay)
    german = (
        "Sehr gut, vielen Dank für deine Frage! Du fühlst dich hier verstanden "
        "und an der rechten Stelle."
    )
    asyncio.run(relay.process_frame(LLMFullResponseStartFrame(), DOWN))
    asyncio.run(relay.process_frame(LLMTextFrame(text=german), DOWN))
    asyncio.run(relay.process_frame(LLMFullResponseEndFrame(), DOWN))
    transcripts = _transcript_messages(pushed)
    assert german not in [message["text"] for message in transcripts]
    assert transcripts[0]["language"] == "en"
    assert transcripts[0]["text"].startswith("I can reply only")
    assert german not in [frame.text for frame in _of_type(pushed, LLMTextFrame)]
@pytest.mark.parametrize("client_turn_id", [None, "held-recording"])
@pytest.mark.parametrize("live_start", ["vad", "transcript"])
def test_live_speech_still_interrupts_after_a_recording_replay(
    client_turn_id: str | None, live_start: str
) -> None:
    """Replay keeps its start boundary without disabling the next live barge-in."""
    starts: list[UserStartedSpeakingFrame] = []
    interruptions: list[InterruptionFrame] = []

    async def scenario() -> None:
        stopped = asyncio.Event()
        interrupted = asyncio.Event()

        class _Collector(FrameProcessor):
            def __init__(self) -> None:
                pipeline._initialize_frame_processor(self)  # pyright: ignore[reportPrivateUsage]

            async def process_frame(
                self, frame: Frame, direction: FrameDirection
            ) -> None:
                await super().process_frame(frame, direction)
                if isinstance(frame, UserStartedSpeakingFrame):
                    starts.append(frame)
                elif isinstance(frame, UserStoppedSpeakingFrame):
                    stopped.set()
                elif isinstance(frame, InterruptionFrame):
                    interruptions.append(frame)
                    interrupted.set()
                await self.push_frame(frame, direction)

        gate = pipeline._HeldTurnVADGate()  # pyright: ignore[reportPrivateUsage]
        aggregator = LLMUserAggregator(
            LLMContext(), params=pipeline.user_aggregator_params()
        )
        worker = PipelineWorker(
            Pipeline([gate, aggregator, _Collector()]), enable_rtvi=False
        )
        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(worker)
        running = asyncio.create_task(runner.run())
        try:
            lease = pipeline.TurnHoldLease(None, vad_params())
            held = lease.acquire_for_replay(provenance="scheduler")
            audio = pipeline._HeldTurnAudioFrame(  # pyright: ignore[reportPrivateUsage]
                audio=b"\x11\x00" * 800,
                sample_rate=16_000,
                num_channels=1,
                client_turn_id=client_turn_id,
                provenance="scheduler",
            )
            release = pipeline._ReleaseAudioFrame(  # pyright: ignore[reportPrivateUsage]
                audio=b"\x00\x00",
                sample_rate=16_000,
                num_channels=1,
                client_turn_id=client_turn_id,
                provenance="scheduler",
            )
            await worker.queue_frames(
                [
                    BotStartedSpeakingFrame(),
                    held,
                    audio,
                    release,
                    pipeline.HeldTurnFinishedFrame(),
                ]
            )
            await asyncio.wait_for(stopped.wait(), timeout=1)
            assert len(starts) == 1
            assert not interruptions, "a held recording's VAD start caused barge-in"
            frame: Frame = (
                VADUserStartedSpeakingFrame(start_secs=0.0)
                if live_start == "vad"
                else pipeline._DecodedTurnTranscriptionFrame(  # pyright: ignore[reportPrivateUsage]
                    text="Live owner speech.", user_id="owner", timestamp="now"
                )
            )
            await worker.queue_frame(frame)
            await asyncio.wait_for(interrupted.wait(), timeout=1)
            assert len(starts) == 2
            assert len(interruptions) == 1
        finally:
            await worker.queue_frame(EndFrame())
            await running

    asyncio.run(scenario())
@pytest.mark.parametrize(
    ("live_start", "client_turn_id"),
    [("vad", None), ("vad", "named-live-turn"), ("transcript", "named-live-turn")],
)
def test_live_held_turn_start_interrupts_reply(
    live_start: str, client_turn_id: str | None
) -> None:
    """A live PTT release retains the interruption fallback from 4dc2cfc."""
    interruptions: list[InterruptionFrame] = []

    async def scenario() -> None:
        observed = asyncio.Event()

        class _Collector(FrameProcessor):
            def __init__(self) -> None:
                pipeline._initialize_frame_processor(self)  # pyright: ignore[reportPrivateUsage]

            async def process_frame(
                self, frame: Frame, direction: FrameDirection
            ) -> None:
                await super().process_frame(frame, direction)
                if isinstance(frame, InterruptionFrame):
                    interruptions.append(frame)
                if isinstance(frame, (UserStoppedSpeakingFrame, TranscriptionFrame)):
                    observed.set()
                await self.push_frame(frame, direction)

        gate = pipeline._HeldTurnVADGate()  # pyright: ignore[reportPrivateUsage]
        aggregator = LLMUserAggregator(
            LLMContext(), params=pipeline.user_aggregator_params()
        )
        worker = PipelineWorker(
            Pipeline([gate, aggregator, _Collector()]), enable_rtvi=False
        )
        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(worker)
        running = asyncio.create_task(runner.run())
        try:
            frames: list[Frame]
            if live_start == "vad":
                lease = pipeline.TurnHoldLease(None, vad_params())
                frames = [
                    lease.acquire_for_replay(),
                    pipeline._HeldTurnAudioFrame(  # pyright: ignore[reportPrivateUsage]
                        audio=b"\x11\x00" * 800,
                        sample_rate=16_000,
                        num_channels=1,
                        client_turn_id=client_turn_id,
                    ),
                    pipeline._ReleaseAudioFrame(  # pyright: ignore[reportPrivateUsage]
                        audio=b"\x00\x00",
                        sample_rate=16_000,
                        num_channels=1,
                        client_turn_id=client_turn_id,
                    ),
                    pipeline.HeldTurnFinishedFrame(),
                ]
            else:
                frames = [
                    pipeline._DecodedTurnTranscriptionFrame(  # pyright: ignore[reportPrivateUsage]
                        text="Live owner speech.",
                        user_id="owner",
                        timestamp="now",
                        client_turn_id=client_turn_id,
                    )
                ]
            await worker.queue_frames([BotStartedSpeakingFrame(), *frames])
            await asyncio.wait_for(observed.wait(), timeout=1)
            assert len(interruptions) == 1, (
                "live PTT release did not interrupt the reply in flight"
            )
        finally:
            await worker.queue_frame(EndFrame())
            await running

    asyncio.run(scenario())
def test_scheduler_replay_preserves_presence_until_live_barge_in() -> None:
    """Historical replay cannot clear playback state used by fresh PTT ingress."""
    interruptions: list[InterruptionFrame] = []

    async def scenario() -> None:
        replay_stopped = asyncio.Event()
        live_interrupted = asyncio.Event()

        class _Collector(FrameProcessor):
            def __init__(self) -> None:
                pipeline._initialize_frame_processor(self)  # pyright: ignore[reportPrivateUsage]

            async def process_frame(
                self, frame: Frame, direction: FrameDirection
            ) -> None:
                await super().process_frame(frame, direction)
                if isinstance(frame, UserStoppedSpeakingFrame):
                    replay_stopped.set()
                elif isinstance(frame, InterruptionFrame):
                    interruptions.append(frame)
                    live_interrupted.set()
                await self.push_frame(frame, direction)

        gate = pipeline._HeldTurnVADGate()  # pyright: ignore[reportPrivateUsage]
        aggregator = pipeline._ReplayAwareLLMUserAggregator(  # pyright: ignore[reportPrivateUsage]
            LLMContext(), params=pipeline.user_aggregator_params()
        )
        presence = PresenceRelay(ReplyModality())
        worker = PipelineWorker(
            Pipeline([gate, aggregator, presence, _Collector()]), enable_rtvi=False
        )
        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(worker)
        running = asyncio.create_task(runner.run())
        try:
            lease = pipeline.TurnHoldLease(None, vad_params())
            held = lease.acquire_for_replay(provenance="scheduler")
            audio = pipeline._HeldTurnAudioFrame(  # pyright: ignore[reportPrivateUsage]
                audio=b"\x11\x00" * 800,
                sample_rate=16_000,
                num_channels=1,
                client_turn_id="scheduled-turn",
                provenance="scheduler",
            )
            release = pipeline._ReleaseAudioFrame(  # pyright: ignore[reportPrivateUsage]
                audio=b"\x00\x00",
                sample_rate=16_000,
                num_channels=1,
                client_turn_id="scheduled-turn",
                provenance="scheduler",
            )
            await worker.queue_frames(
                [
                    BotStartedSpeakingFrame(),
                    held,
                    audio,
                    release,
                    pipeline.HeldTurnFinishedFrame(),
                ]
            )
            await asyncio.wait_for(replay_stopped.wait(), timeout=1)
            assert presence.bot_speaking, (
                "scheduler replay cleared presence while playback was still active"
            )
            assert not interruptions

            await worker.queue_frame(VADUserStartedSpeakingFrame(start_secs=0.0))
            await asyncio.wait_for(live_interrupted.wait(), timeout=1)
            assert len(interruptions) == 1
            assert not presence.bot_speaking
        finally:
            await worker.queue_frame(EndFrame())
            await running

    asyncio.run(scenario())
def test_idle_scheduler_replay_enters_thinking_and_holds_the_floor() -> None:
    """A stored turn waits for its answer just as a live turn does."""

    async def scenario() -> None:
        replay_stopped = asyncio.Event()
        thinking_seen = asyncio.Event()

        class _Collector(FrameProcessor):
            def __init__(self) -> None:
                pipeline._initialize_frame_processor(self)  # pyright: ignore[reportPrivateUsage]

            async def process_frame(
                self, frame: Frame, direction: FrameDirection
            ) -> None:
                await super().process_frame(frame, direction)
                if isinstance(frame, UserStoppedSpeakingFrame):
                    replay_stopped.set()
                elif isinstance(
                    frame, OutputTransportMessageUrgentFrame
                ) and frame.message == presence_message("thinking"):
                    thinking_seen.set()
                await self.push_frame(frame, direction)

        gate = pipeline._HeldTurnVADGate()  # pyright: ignore[reportPrivateUsage]
        aggregator = pipeline._ReplayAwareLLMUserAggregator(  # pyright: ignore[reportPrivateUsage]
            LLMContext(), params=pipeline.user_aggregator_params()
        )
        presence = PresenceRelay(ReplyModality())
        worker = PipelineWorker(
            Pipeline([gate, aggregator, presence, _Collector()]), enable_rtvi=False
        )
        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(worker)
        running = asyncio.create_task(runner.run())
        try:
            lease = pipeline.TurnHoldLease(None, vad_params())
            await worker.queue_frames(
                [
                    lease.acquire_for_replay(provenance="scheduler"),
                    pipeline._HeldTurnAudioFrame(  # pyright: ignore[reportPrivateUsage]
                        audio=b"\x11\x00" * 800,
                        sample_rate=16_000,
                        num_channels=1,
                        client_turn_id="scheduled-turn",
                        provenance="scheduler",
                    ),
                    pipeline._ReleaseAudioFrame(  # pyright: ignore[reportPrivateUsage]
                        audio=b"\x00\x00",
                        sample_rate=16_000,
                        num_channels=1,
                        client_turn_id="scheduled-turn",
                        provenance="scheduler",
                    ),
                    pipeline.HeldTurnFinishedFrame(),
                ]
            )
            await asyncio.wait_for(replay_stopped.wait(), timeout=1)
            assert thinking_seen.is_set(), (
                "idle scheduler replay did not enter thinking while awaiting its answer"
            )
            assert floor.owner_is_waiting(), (
                "idle scheduler replay did not hold housekeeping off the model"
            )
        finally:
            await worker.queue_frame(EndFrame())
            await running

    floor.forget_everyone()
    try:
        asyncio.run(scenario())
    finally:
        floor.forget_everyone()
def test_idle_scheduler_replay_holds_the_floor_while_it_is_decoded() -> None:
    """The floor is held from the replay's start, not only once it stops.

    Decoding sits between the two; releasing the floor there let background
    housekeeping onto the model while the owner waited for this turn.
    """

    async def scenario() -> None:
        replay_started = asyncio.Event()
        thinking_seen = asyncio.Event()

        class _Collector(FrameProcessor):
            def __init__(self) -> None:
                pipeline._initialize_frame_processor(self)  # pyright: ignore[reportPrivateUsage]

            async def process_frame(
                self, frame: Frame, direction: FrameDirection
            ) -> None:
                await super().process_frame(frame, direction)
                if isinstance(frame, UserStartedSpeakingFrame):
                    replay_started.set()
                elif isinstance(
                    frame, OutputTransportMessageUrgentFrame
                ) and frame.message == presence_message("thinking"):
                    thinking_seen.set()
                await self.push_frame(frame, direction)

        gate = pipeline._HeldTurnVADGate()  # pyright: ignore[reportPrivateUsage]
        aggregator = pipeline._ReplayAwareLLMUserAggregator(  # pyright: ignore[reportPrivateUsage]
            LLMContext(), params=pipeline.user_aggregator_params()
        )
        presence = PresenceRelay(ReplyModality())
        worker = PipelineWorker(
            Pipeline([gate, aggregator, presence, _Collector()]), enable_rtvi=False
        )
        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(worker)
        running = asyncio.create_task(runner.run())
        try:
            lease = pipeline.TurnHoldLease(None, vad_params())
            # No release yet: the recording is still being taken in.
            await worker.queue_frames(
                [
                    lease.acquire_for_replay(provenance="scheduler"),
                    pipeline._HeldTurnAudioFrame(  # pyright: ignore[reportPrivateUsage]
                        audio=b"\x11\x00" * 800,
                        sample_rate=16_000,
                        num_channels=1,
                        client_turn_id="scheduled-turn",
                        provenance="scheduler",
                    ),
                ]
            )
            await asyncio.wait_for(replay_started.wait(), timeout=1)
            assert thinking_seen.is_set(), (
                "idle scheduler replay was not thinking while it was decoded"
            )
            assert floor.owner_is_waiting(), (
                "idle scheduler replay released the floor while it was decoded"
            )
        finally:
            await worker.queue_frame(EndFrame())
            await running

    floor.forget_everyone()
    try:
        asyncio.run(scenario())
    finally:
        floor.forget_everyone()
def test_slow_scheduler_decode_preserves_playback_until_live_barge_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A replay's watchdog boundaries cannot impersonate fresh owner speech."""
    model_entered = threading.Event()
    release_model = threading.Event()
    archive_complete = threading.Event()
    archived: list[ArchivedAudio] = []
    interruptions: list[InterruptionFrame] = []
    reply_pcm = b"\x31\x00" * 1200 + b"\x32\x00" * 1200

    monkeypatch.setattr(pipeline, "_whisper_model", object())

    def delayed_decode(*args: object, **kwargs: object) -> DecodedUtterance:
        del args, kwargs
        model_entered.set()
        assert release_model.wait(timeout=10), "test did not release the STT model"
        return DecodedUtterance(
            text="A scheduled recording.",
            language="en",
            language_probability=0.99,
            segments=1,
            implausible=0,
            rejected=False,
        )

    monkeypatch.setattr(pipeline, "_transcribe_utterance", delayed_decode)

    def persist(turn_id: int, _text: str | None, pcm: bytes, rate: int) -> bool:
        archived.append((turn_id, pcm, rate))
        archive_complete.set()
        return True

    async def scenario() -> None:
        watchdog_stopped = asyncio.Event()
        replay_finished = asyncio.Event()
        live_interrupted = asyncio.Event()
        stops = 0

        class _Collector(FrameProcessor):
            def __init__(self) -> None:
                pipeline._initialize_frame_processor(self)  # pyright: ignore[reportPrivateUsage]

            async def process_frame(
                self, frame: Frame, direction: FrameDirection
            ) -> None:
                nonlocal stops
                await super().process_frame(frame, direction)
                if isinstance(frame, UserStoppedSpeakingFrame):
                    stops += 1
                    if stops == 1:
                        watchdog_stopped.set()
                    elif stops == 2:
                        replay_finished.set()
                elif isinstance(frame, InterruptionFrame):
                    interruptions.append(frame)
                    live_interrupted.set()
                await self.push_frame(frame, direction)

        stt = MultilingualWhisperSTTService()
        gate = pipeline._HeldTurnVADGate()  # pyright: ignore[reportPrivateUsage]
        aggregator = pipeline._ReplayAwareLLMUserAggregator(  # pyright: ignore[reportPrivateUsage]
            LLMContext(), params=pipeline.user_aggregator_params()
        )
        archiver = AssistantVoiceArchiver(persist)
        presence = PresenceRelay(ReplyModality())
        worker = PipelineWorker(
            Pipeline([gate, stt, aggregator, archiver, presence, _Collector()]),
            enable_rtvi=False,
        )
        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(worker)
        running = asyncio.create_task(runner.run())
        lease = pipeline.TurnHoldLease(None, vad_params())
        try:
            await worker.queue_frames(
                [
                    pipeline._SynthesisExecutionFrame(  # pyright: ignore[reportPrivateUsage]
                        turn_id=1,
                        claim_token=None,
                        execution_id="u1",
                    ),
                    TTSStartedFrame(context_id="u1"),
                    BotStartedSpeakingFrame(),
                    _tts_audio(reply_pcm, context_id="u1"),
                    lease.acquire_for_replay(provenance="scheduler"),
                    pipeline._HeldTurnAudioFrame(  # pyright: ignore[reportPrivateUsage]
                        audio=b"\x11\x01" * 800,
                        sample_rate=16_000,
                        num_channels=1,
                        client_turn_id="scheduled-turn",
                        provenance="scheduler",
                    ),
                    pipeline._ReleaseAudioFrame(  # pyright: ignore[reportPrivateUsage]
                        audio=b"\x00\x00",
                        sample_rate=16_000,
                        num_channels=1,
                        client_turn_id="scheduled-turn",
                        provenance="scheduler",
                    ),
                    pipeline.HeldTurnFinishedFrame(),
                ]
            )
            assert await asyncio.to_thread(model_entered.wait, 1), (
                "scheduler audio never reached the STT model"
            )
            await asyncio.wait_for(watchdog_stopped.wait(), timeout=7)
            release_model.set()
            await asyncio.wait_for(replay_finished.wait(), timeout=2)

            assert presence.bot_speaking, (
                "late scheduler boundaries cleared presence before playback ended"
            )
            assert not interruptions

            await worker.queue_frame(TTSStoppedFrame(context_id="u1"))
            assert await asyncio.to_thread(archive_complete.wait, 1), (
                "reply audio was not archived"
            )
            assert archived == [(1, reply_pcm, 24_000)]
            await worker.queue_frame(BotStoppedSpeakingFrame())

            await worker.queue_frames(
                [
                    BotStartedSpeakingFrame(),
                    lease.acquire_for_replay(),
                    pipeline._HeldTurnAudioFrame(  # pyright: ignore[reportPrivateUsage]
                        audio=b"\x21\x01" * 800,
                        sample_rate=16_000,
                        num_channels=1,
                        client_turn_id="fresh-named-turn",
                    ),
                    pipeline._ReleaseAudioFrame(  # pyright: ignore[reportPrivateUsage]
                        audio=b"\x00\x00",
                        sample_rate=16_000,
                        num_channels=1,
                        client_turn_id="fresh-named-turn",
                    ),
                    pipeline.HeldTurnFinishedFrame(),
                ]
            )
            await asyncio.wait_for(live_interrupted.wait(), timeout=2)
            assert len(interruptions) == 1
        finally:
            release_model.set()
            await worker.queue_frame(EndFrame())
            await running

    asyncio.run(scenario())
def test_input_audio_probe_accumulates_and_passes_through(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    probe = InputAudioProbe()
    pushed = _capture(monkeypatch, probe)
    half_second = np.zeros(8_000, dtype=np.int16).tobytes()
    one_second = np.full(16_000, 500, dtype=np.int16).tobytes()
    asyncio.run(
        probe.process_frame(
            InputAudioRawFrame(audio=half_second, sample_rate=16_000, num_channels=1),
            DOWN,
        )
    )
    asyncio.run(
        probe.process_frame(
            InputAudioRawFrame(audio=one_second, sample_rate=16_000, num_channels=1),
            DOWN,
        )
    )
    # Both frames pass through untouched; the 1 s RMS-report branch is crossed.
    assert len(_of_type(pushed, InputAudioRawFrame)) == 2
def test_archiver_reports_archived_with_byte_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A completed spoken reply says ARCHIVED and how much audio it carried."""
    calls: list[tuple[str, dict[str, object]]] = []

    def record(name: str, **kwargs: object) -> None:
        calls.append((name, kwargs))

    monkeypatch.setattr(pipeline, "emit_event", record)
    archiver, *_ = _recording_archiver(monkeypatch)

    asyncio.run(_start_synthesis(archiver, "reply-1"))
    asyncio.run(archiver.process_frame(_tts_audio(b"\x01\x02"), DOWN))
    asyncio.run(archiver.process_frame(_assistant_transcript(), DOWN))
    asyncio.run(archiver.process_frame(TTSStoppedFrame(context_id="reply-1"), DOWN))

    events = [kw for name, kw in calls if name == "voice.reply_archived"]
    assert len(events) == 1
    assert events[0]["outcome"] == "archived"
    assert events[0]["count"] == 2
def test_archives_keep_reply_identity_when_the_next_reply_starts_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each archive names its reply even when two archive lifecycles overlap."""
    first_turn_id = "e36d7b08-d05d-4647-8ea4-14600e26f4a7"
    second_turn_id = "1c30c43f-3161-4883-b078-ca5f0294278a"
    calls: list[tuple[str, dict[str, object]]] = []
    first_release = threading.Event()
    first_entered: asyncio.Event | None = None
    second_entered: asyncio.Event | None = None
    loop: asyncio.AbstractEventLoop | None = None

    def record(name: str, **kwargs: object) -> None:
        calls.append((name, kwargs))

    def persist(turn_id: int, _claim: str | None, _audio: bytes, _rate: int) -> bool:
        assert loop is not None
        if turn_id == 7:
            assert first_entered is not None
            loop.call_soon_threadsafe(first_entered.set)
            first_release.wait()
        else:
            assert second_entered is not None
            loop.call_soon_threadsafe(second_entered.set)
        return True

    monkeypatch.setattr(pipeline, "emit_event", record)
    archiver = AssistantVoiceArchiver(persist=persist, text_hold_s=60.0)
    _capture(monkeypatch, archiver)

    def execution(turn_id: int, client_turn_id: str) -> Frame:
        frame = pipeline._SynthesisExecutionFrame(  # pyright: ignore[reportPrivateUsage]
            turn_id=turn_id,
            claim_token=None,
            execution_id=f"execution-{turn_id}",
            client_turn_id=client_turn_id,
        )
        return frame

    async def scenario() -> None:
        nonlocal first_entered, loop, second_entered
        loop = asyncio.get_running_loop()
        first_entered = asyncio.Event()
        second_entered = asyncio.Event()

        await archiver.process_frame(execution(7, first_turn_id), DOWN)
        await archiver.process_frame(TTSStartedFrame(context_id="reply-7"), DOWN)
        await archiver.process_frame(
            _tts_audio(b"\x07\x07", context_id="reply-7"), DOWN
        )
        await archiver.process_frame(_assistant_transcript(7), DOWN)
        first_stop = asyncio.create_task(
            archiver.process_frame(TTSStoppedFrame(context_id="reply-7"), DOWN)
        )
        await first_entered.wait()

        await archiver.process_frame(execution(8, second_turn_id), DOWN)
        await archiver.process_frame(TTSStartedFrame(context_id="reply-8"), DOWN)
        await archiver.process_frame(
            _tts_audio(b"\x08\x08", context_id="reply-8"), DOWN
        )
        await archiver.process_frame(_assistant_transcript(8), DOWN)
        second_stop = asyncio.create_task(
            archiver.process_frame(TTSStoppedFrame(context_id="reply-8"), DOWN)
        )
        await second_entered.wait()

        first_release.set()
        await asyncio.gather(first_stop, second_stop)

    try:
        asyncio.run(scenario())
    finally:
        first_release.set()

    archives = [attrs for name, attrs in calls if name == "voice.reply_archived"]
    assert [(event["outcome"], event.get("turn_id")) for event in archives] == [
        ("archived", first_turn_id),
        ("archived", second_turn_id),
    ]
def test_a_cancelled_synthesis_releases_its_held_answer_without_audio() -> None:
    """A deadline-cancelled synthesis cannot leave its answer pending forever.

    The owner-left push waits while the archiver reports a pending answer; a
    cancelled synthesis never sends `TTSStoppedFrame`, so unless the cancel
    itself settles the answer, a stored reply is never pushed. Observation
    window: 1 s after the cancel is queued.
    """
    archived: list[int] = []
    completed: list[str | None] = []

    def archive(turn_id: int, _claim: str | None, _pcm: bytes, _rate: int) -> bool:
        archived.append(turn_id)
        return True

    archiver = AssistantVoiceArchiver(
        persist=archive,
        answer_completed=lambda execution: completed.append(
            execution.execution_id if execution is not None else None
        ),
        text_hold_s=60.0,
    )

    class _Collector(FrameProcessor):
        def __init__(self) -> None:
            FrameProcessor.__init__(self)  # pyright: ignore[reportUnknownMemberType]
            self.messages: list[dict[str, object]] = []

        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            await super().process_frame(frame, direction)
            if isinstance(frame, OutputTransportMessageUrgentFrame):
                self.messages.append(frame.message)
            await self.push_frame(frame, direction)

    collector = _Collector()

    async def scenario() -> None:
        worker = PipelineWorker(Pipeline([archiver, collector]), enable_rtvi=False)
        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(worker)
        running = asyncio.create_task(runner.run())
        try:
            await worker.queue_frames(
                [
                    pipeline._SynthesisExecutionFrame(  # pyright: ignore[reportPrivateUsage]
                        turn_id=93, claim_token="claim-93", execution_id="execution-93"
                    ),
                    OutputTransportMessageUrgentFrame(
                        message={
                            "type": "transcript",
                            "role": "assistant",
                            "text": "Stored answer whose voice never finished.",
                            "language": "en",
                            "id": 93,
                            "session_id": "cancelled-session",
                            "audio_pending": True,
                            "_synthesis_id": "execution-93",
                        }
                    ),
                    TTSStartedFrame(context_id="context-93"),
                    TTSAudioRawFrame(
                        audio=b"\x01\x00" * 160,
                        sample_rate=24_000,
                        num_channels=1,
                        context_id="context-93",
                    ),
                ]
            )
            deadline = asyncio.get_running_loop().time() + 1.0
            while not archiver.answer_pending:
                assert asyncio.get_running_loop().time() < deadline
                await asyncio.sleep(0)
            await worker.queue_frames(
                [
                    pipeline._CancelSynthesisFrame(  # pyright: ignore[reportPrivateUsage]
                        execution_id="execution-93"
                    )
                ]
            )
            deadline = asyncio.get_running_loop().time() + 1.0
            while (
                archiver.answer_pending and asyncio.get_running_loop().time() < deadline
            ):
                await asyncio.sleep(0.01)
            assert not archiver.answer_pending, "the cancelled answer stayed pending"
            released = [m for m in collector.messages if m.get("id") == 93]
            assert len(released) == 1, collector.messages
            assert completed == ["execution-93"]
            assert archived == [], "a cancelled synthesis archived partial audio"
        finally:
            await worker.queue_frame(EndFrame())
            await asyncio.wait_for(running, timeout=5.0)

    asyncio.run(scenario())
@pytest.mark.parametrize(
    "execution_first", [False, True], ids=["transcript-first", "execution-first"]
)
def test_a_transcript_that_follows_its_executions_cancel_is_settled_as_text_at_once(
    monkeypatch: pytest.MonkeyPatch, execution_first: bool
) -> None:
    """R4ft6c item 4: a reply's cancel reaches the archiver before its transcript
    (the supervisor forwards cancels since 91d5cea), so the cancel finds nothing to
    settle. The execution it names is dropped upstream and here, so no audio and no
    `TTSStoppedFrame` ever follows the transcript: unless the transcript's own
    arrival settles it, it is held for good and `answer_pending` never clears.

    Observation window: the archiver alone, each frame handed to `process_frame` in
    turn (its release awaited inside, no worker), then its state read once; the text
    hold is 60 s, so no preview fires in it. Positive witness: a transcript of an
    execution nobody cancelled, sent last, is held (`answer_pending` true again).
    Reddening values: `answer_pending` true after the cancelled reply's transcript,
    and no transcript published for it, as at HEAD `91d5cea`. Mutation: the
    transcript branch not reading the cancelled executions -> RED."""
    archived: list[int] = []
    completed: list[str | None] = []

    def archive(turn_id: int, _claim: str | None, _pcm: bytes, _rate: int) -> bool:
        archived.append(turn_id)
        return True

    archiver = AssistantVoiceArchiver(
        persist=archive,
        answer_completed=lambda execution: completed.append(
            execution.execution_id if execution is not None else None
        ),
        text_hold_s=60.0,
    )
    pushed = _capture(monkeypatch, archiver)

    def transcript(
        turn_id: int, execution_id: str
    ) -> OutputTransportMessageUrgentFrame:
        return OutputTransportMessageUrgentFrame(
            message={
                "type": "transcript",
                "role": "assistant",
                "text": f"Stored answer {turn_id}.",
                "language": "en",
                "id": turn_id,
                "session_id": "cancel-first-session",
                "audio_pending": True,
                "_synthesis_id": execution_id,
            }
        )

    execution = pipeline._SynthesisExecutionFrame(  # pyright: ignore[reportPrivateUsage]
        turn_id=94, claim_token="claim-94", execution_id="execution-94"
    )
    after_the_cancel: list[Frame] = [transcript(94, "execution-94")]
    after_the_cancel.insert(0 if execution_first else 1, execution)
    observed: dict[str, object] = {}

    async def scenario() -> None:
        await archiver.process_frame(
            pipeline._CancelSynthesisFrame(  # pyright: ignore[reportPrivateUsage]
                execution_id="execution-94"
            ),
            DOWN,
        )
        observed["pending_after_the_cancel"] = archiver.answer_pending
        for frame in after_the_cancel:
            await archiver.process_frame(frame, DOWN)
        observed["pending_after_its_transcript"] = archiver.answer_pending
        observed["published"] = [
            dict(frame.message)
            for frame, _direction in pushed
            if isinstance(frame, OutputTransportMessageUrgentFrame)
        ]
        await archiver.process_frame(transcript(95, "execution-95"), DOWN)
        observed["pending_with_an_uncancelled_transcript"] = archiver.answer_pending

    asyncio.run(scenario())

    print(
        f"[R4ft6c item 4 {'execution' if execution_first else 'transcript'}-first] "
        f"{observed} completed={completed} archived={archived} "
        "reddening=(pending_after_its_transcript=True, published=[])"
    )
    assert observed["pending_after_the_cancel"] is False
    assert observed["pending_with_an_uncancelled_transcript"] is True, (
        "the archiver held nothing at all (witness)"
    )
    assert observed["pending_after_its_transcript"] is False, (
        "a transcript that followed its cancel stayed pending"
    )
    assert observed["published"] == [
        {
            "type": "transcript",
            "role": "assistant",
            "text": "Stored answer 94.",
            "language": "en",
            "id": 94,
            "session_id": "cancel-first-session",
        }
    ], observed["published"]
    assert completed == [None], f"answers reported finished: {completed}"
    assert archived == [], "a cancelled synthesis archived audio"
def test_a_contexts_first_request_is_due_now_and_a_later_one_after_its_runway(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """D2: a reply's first request is due at once (`due_in_ms` 0); a later one in
    the same context is due once the audio already delivered has played: that
    audio's length less the time since it began."""
    synthesis = _DelegatedSynthesis()
    service = _delegated_voice(monkeypatch, synthesis)
    #: One second of audio at the service's rate.
    one_second = np.zeros(24_000, dtype=np.float32)

    async def scenario() -> tuple[float, float]:
        loop = asyncio.get_running_loop()
        first = service.run_tts("First sentence.", "runway-context")
        with fenced_session(lambda: True):
            receiving = asyncio.create_task(anext(first))
        await asyncio.wait_for(synthesis.started.wait(), 2.0)
        [stream] = synthesis.streams
        stream.deliver(_service_audio(0, one_second))
        await asyncio.wait_for(receiving, 1.0)
        delivered = loop.time()
        stream.deliver(_SERVICE_DONE)
        assert [frame async for frame in first] == []
        synthesis.started.clear()
        second = service.run_tts("Second sentence.", "runway-context")
        with fenced_session(lambda: True):
            waiting = asyncio.create_task(anext(second))
        await asyncio.wait_for(synthesis.started.wait(), 2.0)
        asked = loop.time()
        _, again = synthesis.streams
        again.deliver(_SERVICE_DONE)
        with suppress(StopAsyncIteration):
            await asyncio.wait_for(waiting, 1.0)
        return delivered, asked

    delivered, asked = asyncio.run(scenario())

    print(f"[sw2-r3 runway] due_in_ms={synthesis.due_in_ms}")
    first_due, later_due = synthesis.due_in_ms
    assert first_due == 0, synthesis.due_in_ms
    assert later_due is not None, "a later request did not say when it is due"
    # Reddening values: absent, zero, or more than the audio delivered.
    assert 1000.0 - (asked - delivered) * 1000 - 50.0 <= later_due <= 1000.0, (
        later_due,
        (asked - delivered) * 1000,
    )
    assert synthesis.shown_ms_ago == [None, None]
def test_a_reply_whose_words_show_while_its_voice_waits_is_expedited(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """D2 tier 0 from the worker: once a reply's words are on screen, its request
    still waiting in the service is expedited, and a request asked for it after
    (another attempt of the same reply) says how long its words have shown."""
    synthesis = _DelegatedSynthesis()
    service = _delegated_voice(monkeypatch, synthesis)

    async def note_started(
        _execution: pipeline._SynthesisExecutionFrame,  # pyright: ignore[reportPrivateUsage]
    ) -> bool:
        return True

    supervisor = pipeline._SynthesisExecutionSupervisor(  # pyright: ignore[reportPrivateUsage]
        note_started
    )
    _capture(monkeypatch, supervisor)
    monkeypatch.setattr(service, "push_frame", supervisor.process_frame)
    first_attempt = pipeline._SynthesisExecutionFrame(  # pyright: ignore[reportPrivateUsage]
        turn_id=91, claim_token="claim-a", execution_id="91:claim-a"
    )
    second_attempt = pipeline._SynthesisExecutionFrame(  # pyright: ignore[reportPrivateUsage]
        turn_id=91, claim_token="claim-b", execution_id="91:claim-b"
    )

    async def scenario() -> tuple[float, float]:
        loop = asyncio.get_running_loop()
        with fenced_session(lambda: True):
            consumer = await _start_service_synthesis(
                service, supervisor, first_attempt, "context-91a"
            )
        await asyncio.wait_for(synthesis.started.wait(), 2.0)
        [stream] = synthesis.streams
        stream.deliver(_service_state("queued", 0, None))
        shown = loop.time()
        service.note_words_shown(91, first_attempt.execution_id)
        stream.deliver(_SERVICE_DONE)
        await asyncio.wait_for(consumer, 1.0)
        synthesis.started.clear()
        with fenced_session(lambda: True):
            retried = await _start_service_synthesis(
                service, supervisor, second_attempt, "context-91b"
            )
        await asyncio.wait_for(synthesis.started.wait(), 2.0)
        asked = loop.time()
        _, again = synthesis.streams
        again.deliver(_SERVICE_DONE)
        await asyncio.wait_for(retried, 1.0)
        return shown, asked

    shown, asked = asyncio.run(scenario())

    print(
        f"[sw2-r3 shown] expedited={synthesis.expedited} "
        f"shown_ms_ago={synthesis.shown_ms_ago}"
    )
    # Reddening values: no expedite for the waiting request; the retry silent
    # about its words, or claiming more than the time since they showed.
    [(index, expedited_ms)] = synthesis.expedited
    assert index == 0, synthesis.expedited
    assert expedited_ms >= 0.0, synthesis.expedited
    first_shown, retry_shown = synthesis.shown_ms_ago
    assert first_shown is None, synthesis.shown_ms_ago
    assert retry_shown is not None, "the retry did not say its words already show"
    assert 0.0 <= retry_shown <= (asked - shown) * 1000 + 50.0, (
        retry_shown,
        (asked - shown) * 1000,
    )
def test_a_reply_whose_voice_runs_when_its_words_show_is_expedited(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """D2 clarification: the worker expedites a reply's request whatever its
    phase. One the service is running when its words show still has later
    batches to come, and those go first as words on screen."""
    synthesis = _DelegatedSynthesis()
    service = _delegated_voice(monkeypatch, synthesis)

    async def note_started(
        _execution: pipeline._SynthesisExecutionFrame,  # pyright: ignore[reportPrivateUsage]
    ) -> bool:
        return True

    supervisor = pipeline._SynthesisExecutionSupervisor(  # pyright: ignore[reportPrivateUsage]
        note_started
    )
    _capture(monkeypatch, supervisor)
    monkeypatch.setattr(service, "push_frame", supervisor.process_frame)
    execution = pipeline._SynthesisExecutionFrame(  # pyright: ignore[reportPrivateUsage]
        turn_id=92, claim_token="claim-92", execution_id="92:claim-92"
    )

    async def scenario() -> None:
        with fenced_session(lambda: True):
            consumer = await _start_service_synthesis(
                service, supervisor, execution, "context-92"
            )
        await asyncio.wait_for(synthesis.started.wait(), 2.0)
        [stream] = synthesis.streams
        stream.deliver(_service_state("running", 0, None))
        service.note_words_shown(92, execution.execution_id)
        stream.deliver(_SERVICE_DONE)
        await asyncio.wait_for(consumer, 1.0)

    asyncio.run(scenario())

    # Precondition: the stream heard it was running when its words showed.
    assert synthesis.streams[0].phase == "running"
    # Reddening value: no expedite for the running request.
    [(index, expedited_ms)] = synthesis.expedited
    assert index == 0, synthesis.expedited
    assert expedited_ms >= 0.0, synthesis.expedited
def test_a_replys_words_shown_alone_are_reported_as_that_replys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """D2 tier 0 starts where the words go on screen: the text hold expires and
    the archiver shows a reply's words without its voice; it says whose they
    are (turn and execution). Words that go out with their voice need no word."""
    shown: list[tuple[int | None, str]] = []
    archiver = AssistantVoiceArchiver(
        persist=lambda _turn_id, _claim, _audio, _rate: True,
        text_hold_s=0.01,
        words_shown=lambda turn_id, execution_id: shown.append((turn_id, execution_id)),
    )
    pushed = _capture(monkeypatch, archiver)
    timely = AssistantVoiceArchiver(
        persist=lambda _turn_id, _claim, _audio, _rate: True,
        text_hold_s=60.0,
        words_shown=lambda turn_id, execution_id: shown.append((turn_id, execution_id)),
    )
    timely_pushed = _capture(monkeypatch, timely)

    async def scenario() -> None:
        await _start_synthesis(archiver, "reply-7")
        await archiver.process_frame(_assistant_transcript(7), DOWN)
        await _until_published(pushed)
        await _start_synthesis(timely, "reply-8", turn_id=8)
        await timely.process_frame(_tts_audio(b"\x08\x08", context_id="reply-8"), DOWN)
        await timely.process_frame(_assistant_transcript(8), DOWN)
        await timely.process_frame(TTSStoppedFrame(context_id="reply-8"), DOWN)
        await _until_published(timely_pushed)

    asyncio.run(scenario())

    previews = [
        frame.message for frame in _of_type(pushed, OutputTransportMessageUrgentFrame)
    ]
    print(f"[sw2-r3 words shown] shown={shown} previews={previews}")
    # Positive witness: reply 7's words went out alone, reply 8's with voice.
    assert [message.get("id") for message in previews] == [7]
    assert "has_audio" not in previews[0]
    assert _of_type(timely_pushed, OutputTransportMessageUrgentFrame)[0].message.get(
        "has_audio"
    )
    assert shown == [(7, "execution-7")]
