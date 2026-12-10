"""Frame-processor harness for the live voice pipeline (P0 wave 1).

The pipeline's own processors are pure and injectable: each `process_frame`
is driven directly with `push_frame` monkeypatched to a collector, so the
field-hardened logic (4 s language-anchor dedupe, unsupported-language honesty,
modality mirroring, barge-in, time-to-first-audio) is pinned in-suite instead
of only by out-of-band scripts and manual phone tests. Container-only: the
the container is the supported runtime for the `pipecat` realtime stack, and
`make test` routes this file there. The host can import it, at older pinned
versions, so a host run would answer for a stack that is not the shipped one.
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
import sqlite3
import threading
from collections.abc import AsyncGenerator, Callable, Coroutine, Mapping
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Literal, Protocol, TypedDict, cast

import numpy as np
import pytest
from kokoro_onnx import Kokoro
from numpy.typing import NDArray

if TYPE_CHECKING:
    from faster_whisper import WhisperModel  # noqa: F401
    from pipecat.transports.smallwebrtc.transport import (
        SmallWebRTCTransport,  # noqa: F401
    )

    from therapy.inference.protocol import JobState  # noqa: F401


from pipecat.clocks.system_clock import SystemClock
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    CancelFrame,
    EndFrame,
    ErrorFrame,
    Frame,
    InputAudioRawFrame,
    InterruptionFrame,
    LLMConfigureOutputFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMMessagesAppendFrame,
    LLMMessagesTransformFrame,
    LLMTextFrame,
    OutputTransportMessageUrgentFrame,
    StartFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    TTSUpdateSettingsFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import WorkerRunner
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMUserAggregator,
)
from pipecat.processors.frame_processor import (
    FrameDirection,
    FrameProcessor,
)
from pipecat.services.kokoro.tts import (
    KokoroTTSService,
    KokoroTTSSettings,
)
from pipecat.services.tts_service import TTSService
from pipecat.services.whisper.stt import WhisperSTTService
from pipecat.transcriptions.language import Language
from pipecat.transports.base_transport import TransportParams
from pipecat.transports.smallwebrtc.connection import (
    SmallWebRTCConnection,
)
from pipecat.transports.smallwebrtc.transport import SmallWebRTCOutputTransport

from tests.utils.otel import tracing_enabled
from tests.utils.type_contracts import MetricCall
from tests.utils.voice_pipeline_scenario import finalizing_runner
from therapy.dialogue.language_choice import ReplyLanguage
from therapy.dialogue.modality import ReplyModality
from therapy.dialogue.persona import persona_for
from therapy.dialogue.policy import (
    language_pin_note,
    language_switch_note,
    plain_text_reply_note,
    reply_language_reminder,
)
from therapy.inference.client import InferenceUnavailable, SynthesisStream
from therapy.inference.protocol import Frame as InferenceFrame
from therapy.integrations.pipecat import pipeline
from therapy.integrations.pipecat.pipeline import (
    AssistantVoiceArchiver,
    BotTextRelay,
    DecodedUtterance,
    DrainedTurn,
    InputAudioProbe,
    MultilingualWhisperSTTService,
    PersistedVoiceTurn,
    PresenceRelay,
    TTFAMonitor,
    TurnRelay,
    TurnStateRelay,
    UserTurnAssembler,
    UserTurnBuffer,
    tts_settings_for,
    vad_params,
)
from therapy.memory.store import VoiceReplyRecovery, VoiceReplyWriteResult
from therapy.observability.model import WorkloadClass
from therapy.voice import floor
from therapy.voice.fence import fenced_session
from therapy.voice.protocol import (
    presence_message,
    turn_message,
)

DOWN = FrameDirection.DOWNSTREAM

# --- harness ---------------------------------------------------------------

type Pushed = list[tuple[Frame, FrameDirection]]


def _capture(monkeypatch: pytest.MonkeyPatch, processor: FrameProcessor) -> Pushed:
    """Replace `push_frame` with a collector so `process_frame` can be driven
    in isolation (the base processor's own `process_frame` stays real)."""
    pushed: Pushed = []

    async def _push(frame: Frame, direction: FrameDirection = DOWN) -> None:
        pushed.append((frame, direction))

    monkeypatch.setattr(processor, "push_frame", _push)
    return pushed






def _of_type[T: Frame](pushed: Pushed, cls: type[T]) -> list[T]:
    return [frame for frame, _ in pushed if isinstance(frame, cls)]


def _voice(frame: TTSUpdateSettingsFrame) -> str:
    """The Kokoro voice a re-voice frame carries.

    `delta` is typed as the base settings union and `voice` carries a not-given
    sentinel default; the pipeline only ever puts a `KokoroTTSSettings` with a
    concrete voice there, so narrow to the string the switch actually chose.
    """
    voice = cast("KokoroTTSSettings", frame.delta).voice
    assert isinstance(voice, str), "a re-voice frame carried no concrete voice"
    return voice


def _system_notes(pushed: Pushed) -> list[str]:
    """Content strings of every `LLMMessagesAppendFrame` pushed (system notes)."""
    notes: list[str] = []
    for frame in _of_type(pushed, LLMMessagesAppendFrame):
        for message in frame.messages:
            if isinstance(message, Mapping):
                content = message.get("content")
                if isinstance(content, str):
                    notes.append(content)
    return notes


def _messages(pushed: Pushed) -> list[object]:
    """`.message` payload of every urgent data-channel frame pushed."""
    return [
        frame.message for frame in _of_type(pushed, OutputTransportMessageUrgentFrame)
    ]


class _TranscriptMessage(TypedDict):
    type: str
    role: str
    language: str
    text: str


def _transcript_messages(pushed: Pushed) -> list[_TranscriptMessage]:
    """Validate urgent payloads before tests inspect transcript fields."""
    result: list[_TranscriptMessage] = []
    for message in _messages(pushed):
        assert isinstance(message, Mapping)
        raw = cast(Mapping[object, object], message)
        assert all(
            isinstance(raw.get(key), str)
            for key in _TranscriptMessage.__required_keys__
        )
        result.append(cast(_TranscriptMessage, raw))
    return result


def _persisting_to(
    records: list[tuple[bytes, str, str]],
) -> Callable[[bytes, str, str], PersistedVoiceTurn]:
    """A persist double that stores, so the transcript may publish.

    The assembler suppresses a transcript whose turn was never persisted —
    publishing it rendered voice bubbles as permanent text-only messages
    (the AC-4 playback-control defect) — so tests that assert on transcript
    payloads must persist for real.
    """

    def persist(audio: bytes, text: str, language: str) -> PersistedVoiceTurn:
        records.append((audio, text, language))
        return PersistedVoiceTurn(id=len(records), session_id="session-1")

    return persist


def _release_audio() -> Frame:
    """The pipeline's private held-turn release marker, without a private import."""
    from therapy.integrations.pipecat import pipeline

    value: object = vars(pipeline).get("_ReleaseAudioFrame")
    if not isinstance(value, type):
        raise TypeError("release marker frame class is unavailable")
    return cast("Frame", value(audio=b"\x00\x00", sample_rate=16000, num_channels=1))


def _transcription(text: str, language: Language) -> TranscriptionFrame:
    return TranscriptionFrame(
        text=text, user_id="user", timestamp="2026-07-17T00:00:00Z", language=language
    )


class _Clock:
    """Deterministic monotonic clock for the 4 s dedupe window."""

    def __init__(self, value: float) -> None:
        self.value = value

    def __call__(self) -> float:
        return self.value


def _named(calls: list[MetricCall], name: str) -> list[dict[str, str]]:
    return [attributes for metric_name, _, attributes in calls if metric_name == name]


# --- T3.1 TurnRelay --------------------------------------------------------








































# --- T3.2 PresenceRelay ----------------------------------------------------
























# --- T3.3 TTFAMonitor / BotTextRelay / InputAudioProbe ---------------------














# --- AssistantVoiceArchiver -------------------------------------------------
#
# Owner report: assistant messages appear text-only while the user's own turns
# carry a voice player. The reply text is recorded upstream at BotTextRelay,
# before any audio exists; the archiver sits just after Kokoro TTS and pairs the
# synthesized speech back onto that turn so the reply reads back as voice+text.
# The two halves arrive from opposite directions: the audio flows DOWN from TTS
# through the archiver; the BotStopped frame the output transport emits travels
# back UP through it, and is the flush trigger.

UP = FrameDirection.UPSTREAM


def _tts_audio(
    pcm: bytes, sample_rate: int = 24_000, *, context_id: str = "reply-1"
) -> TTSAudioRawFrame:
    return TTSAudioRawFrame(
        audio=pcm,
        sample_rate=sample_rate,
        num_channels=1,
        context_id=context_id,
    )


async def _start_synthesis(
    archiver: AssistantVoiceArchiver,
    context_id: str,
    *,
    turn_id: int = 7,
) -> None:
    execution_id = f"execution-{turn_id}"
    await archiver.process_frame(
        pipeline._SynthesisExecutionFrame(  # pyright: ignore[reportPrivateUsage]
            turn_id=turn_id,
            claim_token=None,
            execution_id=execution_id,
        ),
        DOWN,
    )
    await archiver.process_frame(TTSStartedFrame(context_id=context_id), DOWN)


type ArchivedAudio = tuple[int, bytes, int]


def _witness_archive_returns(
    monkeypatch: pytest.MonkeyPatch,
    archiver: AssistantVoiceArchiver,
    turn_ids: tuple[int, ...],
    *,
    inline_turn_ids: frozenset[int] = frozenset(),
) -> dict[int, asyncio.Event]:
    """Expose when an archiver persist call has returned to its async owner."""
    persist = archiver._persist  # pyright: ignore[reportPrivateUsage]
    original_run_in_thread = pipeline.run_in_thread
    returned = {turn_id: asyncio.Event() for turn_id in turn_ids}

    async def run_with_witness[**P, R](
        workload_class: WorkloadClass,
        func: Callable[P, R],
        /,
        *args: P.args,
        **kwargs: P.kwargs,
    ) -> R:
        if func is not persist:
            return await original_run_in_thread(workload_class, func, *args, **kwargs)
        assert args
        assert isinstance(args[0], int)
        turn_id = args[0]
        event = returned[turn_id]
        loop = asyncio.get_running_loop()

        def call_and_witness() -> R:
            try:
                return func(*args, **kwargs)
            finally:
                loop.call_soon_threadsafe(event.set)

        if turn_id in inline_turn_ids:
            return call_and_witness()
        return await original_run_in_thread(workload_class, call_and_witness)

    monkeypatch.setattr(pipeline, "run_in_thread", run_with_witness)
    return returned


def _recording_archiver(
    monkeypatch: pytest.MonkeyPatch, text_hold_s: float = 60.0
) -> tuple[AssistantVoiceArchiver, list[ArchivedAudio], Pushed, list[bool]]:
    archived: list[ArchivedAudio] = []
    completed: list[bool] = []

    def persist(turn_id: int, claim: str | None, audio: bytes, rate: int) -> bool:
        del claim
        archived.append((turn_id, audio, rate))
        return True

    archiver = AssistantVoiceArchiver(
        persist=persist,
        answer_completed=lambda _execution: completed.append(True),
        text_hold_s=text_hold_s,
    )
    pushed = _capture(monkeypatch, archiver)
    return archiver, archived, pushed, completed


async def _until_published(pushed: Pushed, count: int = 1) -> None:
    """Wait on the observed publication, bounded so a broken timer fails fast."""

    async def published() -> None:
        while len(_of_type(pushed, OutputTransportMessageUrgentFrame)) < count:
            await asyncio.sleep(0.005)

    await asyncio.wait_for(published(), timeout=2.0)




def _assistant_transcript(turn_id: int = 7) -> OutputTransportMessageUrgentFrame:
    """Build the delayed live transcript that binds TTS audio to storage."""
    return OutputTransportMessageUrgentFrame(
        message={
            "type": "transcript",
            "role": "assistant",
            "text": "I am here.",
            "language": "en",
            "id": turn_id,
            "session_id": "session-1",
            "audio_pending": True,
            "_synthesis_id": f"execution-{turn_id}",
        }
    )






type _ArchiveBoundary = Literal["interruption", "end", "cancel"]


@dataclass(frozen=True)
class _ArchiveRaceResult:
    archiver: AssistantVoiceArchiver
    archived: tuple[ArchivedAudio, ...]
    completed: int
    messages: tuple[dict[str, object], ...]
    events: tuple[tuple[str, dict[str, object]], ...]
    unfinished_owned_flushes: tuple[str, ...]


@dataclass(frozen=True)
class _TimedOutArchiveResult:
    archiver: AssistantVoiceArchiver
    archived_after_late_persist: tuple[ArchivedAudio, ...]
    completed: int
    events_at_shutdown: tuple[tuple[str, dict[str, object]], ...]
    events: tuple[tuple[str, dict[str, object]], ...]
    messages_at_shutdown: tuple[dict[str, object], ...]
    messages_after_late_persist: tuple[dict[str, object], ...]
    shutdown_duration_s: float


@dataclass(frozen=True)
class _SlowLiveArchiveResult:
    archived: tuple[ArchivedAudio, ...]
    completed: int
    events: tuple[tuple[str, dict[str, object]], ...]
    messages: tuple[dict[str, object], ...]
    persist_finished_at: float
    persist_started_at: float
    published_at: float


type _LaterDisposition = Literal["unflushed-audio", "text-only"]


@dataclass(frozen=True)
class _OrderedDispositionResult:
    archived: tuple[ArchivedAudio, ...]
    first_publish_delay_s: float
    messages: tuple[dict[str, object], ...]


@dataclass(frozen=True)
class _BoundedDispositionResult:
    archived: tuple[ArchivedAudio, ...]
    disposition_delay_s: float
    events: tuple[tuple[str, dict[str, object]], ...]
    messages: tuple[dict[str, object], ...]
    messages_when_later_published: tuple[dict[str, object], ...]


def _run_blocked_archive_race(
    monkeypatch: pytest.MonkeyPatch,
    *,
    boundary: _ArchiveBoundary,
    preserve_on_supersede: bool = False,
    persist_raises: bool = False,
) -> _ArchiveRaceResult:
    """Drive a blocked archive through Pipecat's real frame-task lifecycle."""
    archived: list[ArchivedAudio] = []
    completed: list[bool] = []
    events: list[tuple[str, dict[str, object]]] = []
    persist_release = threading.Event()
    persist_entered: asyncio.Event | None = None
    boundary_started: asyncio.Event | None = None
    loop: asyncio.AbstractEventLoop | None = None

    def persist(turn_id: int, _claim: str | None, pcm: bytes, sample_rate: int) -> bool:
        assert loop is not None
        assert persist_entered is not None
        loop.call_soon_threadsafe(persist_entered.set)
        persist_release.wait()
        if persist_raises:
            raise RuntimeError("archive-persist-canary")
        archived.append((turn_id, pcm, sample_rate))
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
    persist_returned = _witness_archive_returns(monkeypatch, archiver, (7,))

    def note_boundary_started(_processor: FrameProcessor, frame: Frame) -> None:
        if isinstance(frame, (InterruptionFrame, CancelFrame)):
            assert boundary_started is not None
            boundary_started.set()

    archiver.add_event_handler(  # pyright: ignore[reportUnknownMemberType]
        "on_before_process_frame", note_boundary_started
    )

    class _Collector(FrameProcessor):
        def __init__(self) -> None:
            FrameProcessor.__init__(self)  # pyright: ignore[reportUnknownMemberType]
            self.boundary_seen: asyncio.Event | None = None
            self.message_seen: asyncio.Event | None = None
            self.messages: list[dict[str, object]] = []

        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            await super().process_frame(frame, direction)
            if isinstance(frame, OutputTransportMessageUrgentFrame):
                self.messages.append(frame.message)
                assert self.message_seen is not None
                self.message_seen.set()
            if isinstance(frame, (InterruptionFrame, CancelFrame)):
                assert self.boundary_seen is not None
                self.boundary_seen.set()
            await self.push_frame(frame, direction)

    collector = _Collector()
    unfinished_owned_flushes: tuple[str, ...] = ()

    async def scenario() -> None:
        nonlocal boundary_started, loop, persist_entered
        nonlocal unfinished_owned_flushes
        loop = asyncio.get_running_loop()
        persist_entered = asyncio.Event()
        boundary_started = asyncio.Event()
        collector.boundary_seen = asyncio.Event()
        collector.message_seen = asyncio.Event()
        worker = PipelineWorker(
            Pipeline([archiver, collector]),
            enable_rtvi=False,
        )
        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(worker)
        running = asyncio.create_task(runner.run())
        execution = pipeline._SynthesisExecutionFrame(  # pyright: ignore[reportPrivateUsage]
            turn_id=7,
            claim_token=None,
            execution_id="execution-7",
        )
        try:
            await worker.queue_frames(
                [
                    execution,
                    TTSStartedFrame(context_id="in-flight"),
                    _tts_audio(b"\x01\x02", context_id="in-flight"),
                    _assistant_transcript(),
                    TTSStoppedFrame(context_id="in-flight"),
                ]
            )
            await asyncio.wait_for(persist_entered.wait(), timeout=1.0)
            if boundary == "cancel":
                persist_release.set()
                await asyncio.wait_for(persist_returned[7].wait(), timeout=1.0)
                await asyncio.wait_for(collector.message_seen.wait(), timeout=1.0)
            if boundary == "interruption":
                await worker.queue_frame(InterruptionFrame())
            elif boundary == "cancel":
                await worker.queue_frame(CancelFrame())
            else:
                await worker.queue_frame(EndFrame())
            if boundary == "interruption":
                boundary_wait = asyncio.create_task(collector.boundary_seen.wait())
                done, _pending = await asyncio.wait({boundary_wait}, timeout=1.0)
                assert boundary_wait in done, (
                    f"{boundary} did not traverse the pipeline"
                )
            elif boundary == "cancel":
                boundary_wait = asyncio.create_task(boundary_started.wait())
                done, _pending = await asyncio.wait({boundary_wait}, timeout=1.0)
                assert boundary_wait in done, "cancel did not reach the archiver"
            if boundary != "cancel":
                persist_release.set()
                await asyncio.wait_for(persist_returned[7].wait(), timeout=1.0)
            if boundary == "interruption":
                await worker.queue_frame(EndFrame())
            await asyncio.wait_for(running, timeout=1.0)
            unfinished_owned_flushes = tuple(
                task.get_name()
                for task in asyncio.all_tasks()
                if not task.done()
                and task is not asyncio.current_task()
                and task.get_name().startswith("therapy-assistant-")
            )
        finally:
            persist_release.set()
            if not running.done():
                await worker.cancel()
            await running

    asyncio.run(scenario())
    return _ArchiveRaceResult(
        archiver=archiver,
        archived=tuple(archived),
        completed=len(completed),
        messages=tuple(collector.messages),
        events=tuple(events),
        unfinished_owned_flushes=unfinished_owned_flushes,
    )


def _expected_archived_transcript(*, has_audio: bool) -> dict[str, object]:
    message: dict[str, object] = {
        "type": "transcript",
        "role": "assistant",
        "text": "I am here.",
        "language": "en",
        "id": 7,
        "session_id": "session-1",
    }
    if has_audio:
        message["has_audio"] = True
    return message


def _run_timed_out_archive_shutdown(
    monkeypatch: pytest.MonkeyPatch,
    *,
    boundary: Literal["end", "cancel"],
) -> _TimedOutArchiveResult:
    """Hold persistence past the archive drain bound in a real worker."""
    drain_bound_s = 0.05
    shutdown_margin_s = 0.15
    monkeypatch.setattr(
        pipeline,
        "_ASSISTANT_ARCHIVE_DRAIN_TIMEOUT_S",
        drain_bound_s,
        raising=False,
    )
    archived: list[ArchivedAudio] = []
    completed: list[bool] = []
    events: list[tuple[str, dict[str, object]]] = []
    persist_release = threading.Event()
    persist_entered: asyncio.Event | None = None
    persist_finished: asyncio.Event | None = None
    boundary_started: asyncio.Event | None = None
    loop: asyncio.AbstractEventLoop | None = None

    def persist(turn_id: int, _claim: str | None, pcm: bytes, sample_rate: int) -> bool:
        assert loop is not None
        assert persist_entered is not None
        assert persist_finished is not None
        loop.call_soon_threadsafe(persist_entered.set)
        persist_release.wait()
        archived.append((turn_id, pcm, sample_rate))
        loop.call_soon_threadsafe(persist_finished.set)
        return True

    def record_event(name: str, **attrs: object) -> None:
        events.append((name, attrs))

    monkeypatch.setattr(pipeline, "emit_event", record_event)
    archiver = AssistantVoiceArchiver(
        persist=persist,
        answer_completed=lambda _execution: completed.append(True),
        text_hold_s=60.0,
    )

    def note_boundary_started(_processor: FrameProcessor, frame: Frame) -> None:
        if isinstance(frame, CancelFrame):
            assert boundary_started is not None
            boundary_started.set()

    archiver.add_event_handler(  # pyright: ignore[reportUnknownMemberType]
        "on_before_process_frame", note_boundary_started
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
    shutdown_duration_s = 0.0
    events_at_shutdown: tuple[tuple[str, dict[str, object]], ...] = ()
    messages_at_shutdown: tuple[dict[str, object], ...] = ()

    async def scenario() -> None:
        nonlocal boundary_started, loop, persist_entered, persist_finished
        nonlocal events_at_shutdown, messages_at_shutdown, shutdown_duration_s
        loop = asyncio.get_running_loop()
        persist_entered = asyncio.Event()
        persist_finished = asyncio.Event()
        boundary_started = asyncio.Event()
        worker = PipelineWorker(Pipeline([archiver, collector]), enable_rtvi=False)
        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(worker)
        running = asyncio.create_task(runner.run())
        execution = pipeline._SynthesisExecutionFrame(  # pyright: ignore[reportPrivateUsage]
            turn_id=7,
            claim_token=None,
            execution_id="execution-7",
        )
        try:
            await worker.queue_frames(
                [
                    execution,
                    TTSStartedFrame(context_id="in-flight"),
                    _tts_audio(b"\x01\x02", context_id="in-flight"),
                    _assistant_transcript(),
                    TTSStoppedFrame(context_id="in-flight"),
                ]
            )
            await asyncio.wait_for(persist_entered.wait(), timeout=1.0)
            started_at = loop.time()
            await worker.queue_frame(
                CancelFrame() if boundary == "cancel" else EndFrame()
            )
            if boundary == "cancel":
                await asyncio.wait_for(boundary_started.wait(), timeout=1.0)
            done, _pending = await asyncio.wait({running}, timeout=0.5)
            shutdown_duration_s = loop.time() - started_at
            assert running in done, (
                f"{boundary} shutdown exceeded the archive drain bound: "
                f"duration={shutdown_duration_s:.6f}s bound={drain_bound_s:.6f}s"
            )
            assert shutdown_duration_s < drain_bound_s + shutdown_margin_s, (
                f"{boundary} shutdown exceeded bound plus the 150ms worker margin: "
                f"duration={shutdown_duration_s:.6f}s bound={drain_bound_s:.6f}s"
            )
            await running
            events_at_shutdown = tuple(events)
            messages_at_shutdown = tuple(collector.messages)

            persist_release.set()
            await asyncio.wait_for(persist_finished.wait(), timeout=1.0)
            barrier = loop.create_future()
            loop.call_soon(barrier.set_result, None)
            await barrier
        finally:
            persist_release.set()
            if not running.done():
                await worker.cancel()
            await running

    asyncio.run(scenario())
    return _TimedOutArchiveResult(
        archiver=archiver,
        archived_after_late_persist=tuple(archived),
        completed=len(completed),
        events_at_shutdown=events_at_shutdown,
        events=tuple(events),
        messages_at_shutdown=messages_at_shutdown,
        messages_after_late_persist=tuple(collector.messages),
        shutdown_duration_s=shutdown_duration_s,
    )


def _run_slow_live_archive(
    monkeypatch: pytest.MonkeyPatch,
) -> _SlowLiveArchiveResult:
    """Release a successful live write only after the teardown drain bound."""
    drain_bound_s = 0.02
    release_delay_s = 0.06
    monkeypatch.setattr(
        pipeline,
        "_ASSISTANT_ARCHIVE_DRAIN_TIMEOUT_S",
        drain_bound_s,
        raising=False,
    )
    archived: list[ArchivedAudio] = []
    completed: list[bool] = []
    events: list[tuple[str, dict[str, object]]] = []
    messages: list[dict[str, object]] = []
    persist_release = threading.Event()
    persist_entered: asyncio.Event | None = None
    persist_finished: asyncio.Event | None = None
    message_published: asyncio.Event | None = None
    loop: asyncio.AbstractEventLoop | None = None
    persist_finished_at = 0.0
    persist_started_at = 0.0
    published_at = 0.0

    def note_persist_finished() -> None:
        nonlocal persist_finished_at
        assert loop is not None
        assert persist_finished is not None
        persist_finished_at = loop.time()
        persist_finished.set()

    def persist(turn_id: int, _claim: str | None, pcm: bytes, sample_rate: int) -> bool:
        assert loop is not None
        assert persist_entered is not None
        loop.call_soon_threadsafe(persist_entered.set)
        persist_release.wait()
        archived.append((turn_id, pcm, sample_rate))
        loop.call_soon_threadsafe(note_persist_finished)
        return True

    def record_event(name: str, **attrs: object) -> None:
        events.append((name, attrs))

    monkeypatch.setattr(pipeline, "emit_event", record_event)
    archiver = AssistantVoiceArchiver(
        persist=persist,
        answer_completed=lambda _execution: completed.append(True),
        text_hold_s=60.0,
    )

    class _Collector(FrameProcessor):
        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            nonlocal published_at
            await super().process_frame(frame, direction)
            if isinstance(frame, OutputTransportMessageUrgentFrame):
                assert loop is not None
                assert message_published is not None
                messages.append(frame.message)
                published_at = loop.time()
                message_published.set()
            await self.push_frame(frame, direction)

    collector = _Collector()

    async def scenario() -> None:
        nonlocal loop, message_published, persist_entered, persist_finished
        nonlocal persist_started_at
        loop = asyncio.get_running_loop()
        persist_entered = asyncio.Event()
        persist_finished = asyncio.Event()
        message_published = asyncio.Event()
        worker = PipelineWorker(Pipeline([archiver, collector]), enable_rtvi=False)
        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(worker)
        running = asyncio.create_task(runner.run())
        try:
            await worker.queue_frames(
                [
                    pipeline._SynthesisExecutionFrame(  # pyright: ignore[reportPrivateUsage]
                        turn_id=7,
                        claim_token=None,
                        execution_id="execution-7",
                    ),
                    TTSStartedFrame(context_id="in-flight"),
                    _tts_audio(b"\x01\x02", context_id="in-flight"),
                    _assistant_transcript(),
                    TTSStoppedFrame(context_id="in-flight"),
                ]
            )
            await asyncio.wait_for(persist_entered.wait(), timeout=1.0)
            persist_started_at = loop.time()
            loop.call_later(release_delay_s, persist_release.set)
            await asyncio.wait_for(message_published.wait(), timeout=1.0)
            await asyncio.wait_for(persist_finished.wait(), timeout=1.0)
            await worker.queue_frame(EndFrame())
            await asyncio.wait_for(running, timeout=1.0)
        finally:
            persist_release.set()
            if not running.done():
                await worker.cancel()
            await running

    asyncio.run(scenario())
    return _SlowLiveArchiveResult(
        archived=tuple(archived),
        completed=len(completed),
        events=tuple(events),
        messages=tuple(messages),
        persist_finished_at=persist_finished_at,
        persist_started_at=persist_started_at,
        published_at=published_at,
    )


def _text_only_assistant_transcript(turn_id: int) -> OutputTransportMessageUrgentFrame:
    """Build a final assistant transcript with no audio disposition pending."""
    message = dict(_assistant_transcript(turn_id).message)
    message.pop("audio_pending")
    message.pop("_synthesis_id")
    return OutputTransportMessageUrgentFrame(message=message)


class _InMemorySmallWebRTCClient:
    """Keep the real output transport's delivery and disconnect boundary in memory."""

    def __init__(self) -> None:
        self.connected = False
        self.disconnected: asyncio.Event | None = None
        self.message_sent: asyncio.Event | None = None
        self.messages: list[dict[str, object]] = []

    async def setup(self, _params: TransportParams, _frame: StartFrame) -> None:
        return None

    async def connect(self) -> None:
        self.connected = True

    async def disconnect(self) -> None:
        self.connected = False
        assert self.disconnected is not None
        self.disconnected.set()

    async def send_message(self, frame: OutputTransportMessageUrgentFrame) -> None:
        if self.connected:
            self.messages.append(frame.message)
            if self.message_sent is not None:
                self.message_sent.set()










def _run_ordered_later_disposition(
    monkeypatch: pytest.MonkeyPatch,
    *,
    disposition: _LaterDisposition,
    preserve_on_supersede: bool,
) -> _OrderedDispositionResult:
    """Try to release B while A still owns a blocked archive write."""
    archived: list[ArchivedAudio] = []
    messages: list[dict[str, object]] = []
    release_a = threading.Event()
    persist_a_entered: asyncio.Event | None = None
    disposition_b_started: asyncio.Event | None = None
    two_messages: asyncio.Event | None = None
    first_interruption_seen: asyncio.Event | None = None
    loop: asyncio.AbstractEventLoop | None = None
    disposition_started_at = 0.0
    first_published_at = 0.0
    interruption_count = 0

    def persist(turn_id: int, _claim: str | None, pcm: bytes, sample_rate: int) -> bool:
        assert loop is not None
        if turn_id == 7:
            assert persist_a_entered is not None
            loop.call_soon_threadsafe(persist_a_entered.set)
            release_a.wait()
        archived.append((turn_id, pcm, sample_rate))
        return True

    archiver = AssistantVoiceArchiver(
        persist=persist,
        preserve_on_supersede=lambda: preserve_on_supersede,
        text_hold_s=60.0,
    )

    def note_disposition_started(_processor: FrameProcessor, frame: Frame) -> None:
        nonlocal disposition_started_at, interruption_count
        if isinstance(frame, InterruptionFrame):
            interruption_count += 1
            if interruption_count == 2 and disposition == "unflushed-audio":
                assert disposition_b_started is not None
                assert loop is not None
                disposition_started_at = loop.time()
                disposition_b_started.set()
            return
        if (
            disposition == "text-only"
            and isinstance(frame, OutputTransportMessageUrgentFrame)
            and frame.message.get("id") == 8
        ):
            assert disposition_b_started is not None
            assert loop is not None
            disposition_started_at = loop.time()
            disposition_b_started.set()

    archiver.add_event_handler(  # pyright: ignore[reportUnknownMemberType]
        "on_before_process_frame", note_disposition_started
    )

    class _Collector(FrameProcessor):
        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            nonlocal first_published_at
            await super().process_frame(frame, direction)
            if isinstance(frame, InterruptionFrame) and interruption_count == 1:
                assert first_interruption_seen is not None
                first_interruption_seen.set()
            elif isinstance(frame, OutputTransportMessageUrgentFrame):
                messages.append(frame.message)
                if len(messages) == 1:
                    assert loop is not None
                    first_published_at = loop.time()
                if len(messages) == 2:
                    assert two_messages is not None
                    two_messages.set()
            await self.push_frame(frame, direction)

    collector = _Collector()

    async def scenario() -> None:
        nonlocal disposition_b_started, first_interruption_seen, loop
        nonlocal persist_a_entered, two_messages
        loop = asyncio.get_running_loop()
        persist_a_entered = asyncio.Event()
        disposition_b_started = asyncio.Event()
        first_interruption_seen = asyncio.Event()
        two_messages = asyncio.Event()
        worker = PipelineWorker(Pipeline([archiver, collector]), enable_rtvi=False)
        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(worker)
        running = asyncio.create_task(runner.run())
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
                    TTSStoppedFrame(context_id="context-7"),
                ]
            )
            await asyncio.wait_for(persist_a_entered.wait(), timeout=1.0)
            await worker.queue_frame(InterruptionFrame())
            await asyncio.wait_for(first_interruption_seen.wait(), timeout=1.0)

            if disposition == "unflushed-audio":
                await worker.queue_frames(
                    [
                        pipeline._SynthesisExecutionFrame(  # pyright: ignore[reportPrivateUsage]
                            turn_id=8,
                            claim_token=None,
                            execution_id="execution-8",
                        ),
                        TTSStartedFrame(context_id="context-8"),
                        _tts_audio(b"\x08\x08", context_id="context-8"),
                        _assistant_transcript(8),
                        InterruptionFrame(),
                    ]
                )
            else:
                await worker.queue_frame(_text_only_assistant_transcript(8))
            await asyncio.wait_for(disposition_b_started.wait(), timeout=1.0)
            release_a.set()
            messages_wait = asyncio.create_task(two_messages.wait())
            done, _pending = await asyncio.wait({messages_wait}, timeout=1.0)
            assert messages_wait in done, (
                "ordered dispositions did not both publish: "
                f"messages={messages!r} archived={archived!r}"
            )
            if disposition == "text-only":
                await worker.queue_frame(InterruptionFrame())
            await worker.queue_frame(EndFrame())
            await asyncio.wait_for(running, timeout=1.0)
        finally:
            release_a.set()
            if not running.done():
                await worker.cancel()
            await running

    asyncio.run(scenario())
    return _OrderedDispositionResult(
        archived=tuple(archived),
        first_publish_delay_s=first_published_at - disposition_started_at,
        messages=tuple(messages),
    )


def _run_bounded_later_disposition(
    monkeypatch: pytest.MonkeyPatch,
) -> _BoundedDispositionResult:
    """Let B pass a hung in-call A, then prove A retains archive ownership."""
    drain_bound_s = 0.04
    upper_margin_s = 0.15
    monkeypatch.setattr(
        pipeline,
        "_ASSISTANT_ARCHIVE_DRAIN_TIMEOUT_S",
        drain_bound_s,
        raising=False,
    )
    archived: list[ArchivedAudio] = []
    events: list[tuple[str, dict[str, object]]] = []
    messages: list[dict[str, object]] = []
    messages_when_later_published: tuple[dict[str, object], ...] = ()
    release_a = threading.Event()
    persist_a_entered: asyncio.Event | None = None
    first_interruption_seen: asyncio.Event | None = None
    disposition_b_started: asyncio.Event | None = None
    b_published: asyncio.Event | None = None
    two_messages: asyncio.Event | None = None
    loop: asyncio.AbstractEventLoop | None = None
    disposition_started_at = 0.0
    disposition_delay_s = 0.0

    def persist(turn_id: int, _claim: str | None, pcm: bytes, sample_rate: int) -> bool:
        assert loop is not None
        assert persist_a_entered is not None
        loop.call_soon_threadsafe(persist_a_entered.set)
        release_a.wait()
        archived.append((turn_id, pcm, sample_rate))
        return True

    def record_event(name: str, **attrs: object) -> None:
        events.append((name, attrs))

    monkeypatch.setattr(pipeline, "emit_event", record_event)
    archiver = AssistantVoiceArchiver(persist=persist, text_hold_s=60.0)

    def note_disposition_started(_processor: FrameProcessor, frame: Frame) -> None:
        nonlocal disposition_started_at
        if (
            isinstance(frame, OutputTransportMessageUrgentFrame)
            and frame.message.get("id") == 8
        ):
            assert loop is not None
            assert disposition_b_started is not None
            disposition_started_at = loop.time()
            disposition_b_started.set()

    archiver.add_event_handler(  # pyright: ignore[reportUnknownMemberType]
        "on_before_process_frame", note_disposition_started
    )

    class _Collector(FrameProcessor):
        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            nonlocal disposition_delay_s, messages_when_later_published
            await super().process_frame(frame, direction)
            if isinstance(frame, InterruptionFrame):
                assert first_interruption_seen is not None
                first_interruption_seen.set()
            elif isinstance(frame, OutputTransportMessageUrgentFrame):
                messages.append(frame.message)
                if frame.message.get("id") == 8:
                    assert b_published is not None
                    assert loop is not None
                    disposition_delay_s = loop.time() - disposition_started_at
                    messages_when_later_published = tuple(messages)
                    b_published.set()
                if len(messages) == 2:
                    assert two_messages is not None
                    two_messages.set()
            await self.push_frame(frame, direction)

    collector = _Collector()

    async def scenario() -> None:
        nonlocal b_published, disposition_b_started, first_interruption_seen, loop
        nonlocal persist_a_entered, two_messages
        loop = asyncio.get_running_loop()
        persist_a_entered = asyncio.Event()
        first_interruption_seen = asyncio.Event()
        disposition_b_started = asyncio.Event()
        b_published = asyncio.Event()
        two_messages = asyncio.Event()
        worker = PipelineWorker(Pipeline([archiver, collector]), enable_rtvi=False)
        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(worker)
        running = asyncio.create_task(runner.run())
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
                    TTSStoppedFrame(context_id="context-7"),
                ]
            )
            await asyncio.wait_for(persist_a_entered.wait(), timeout=1.0)
            await worker.queue_frame(InterruptionFrame())
            await asyncio.wait_for(first_interruption_seen.wait(), timeout=1.0)
            await worker.queue_frame(_text_only_assistant_transcript(8))
            await asyncio.wait_for(disposition_b_started.wait(), timeout=1.0)
            await asyncio.wait_for(
                b_published.wait(), timeout=drain_bound_s + upper_margin_s
            )
            release_a.set()
            await asyncio.wait_for(two_messages.wait(), timeout=1.0)
            await worker.queue_frame(EndFrame())
            await asyncio.wait_for(running, timeout=1.0)
        finally:
            release_a.set()
            if not running.done():
                await worker.cancel()
            await running

    asyncio.run(scenario())
    assert disposition_delay_s < drain_bound_s + upper_margin_s, (
        "later disposition exceeded the ordered-wait budget: "
        f"duration={disposition_delay_s:.6f}s bound={drain_bound_s:.6f}s"
    )
    return _BoundedDispositionResult(
        archived=tuple(archived),
        disposition_delay_s=disposition_delay_s,
        events=tuple(events),
        messages=tuple(messages),
        messages_when_later_published=messages_when_later_published,
    )
















































def _phase(
    context_id: str, phase: JobState, sequence: int
) -> pipeline._SynthesisPhaseFrame:  # pyright: ignore[reportPrivateUsage]
    return pipeline._SynthesisPhaseFrame(  # pyright: ignore[reportPrivateUsage]
        context_id=context_id, phase=phase, sequence=sequence
    )










class _IdentityKokoroTokenizer:
    """Return test text as phonemes without loading espeak."""

    def phonemize(self, text: str, language: str) -> str:
        del language
        return text


class _PassthroughStreamResampler:
    """Keep native test samples unchanged at Kokoro's output rate."""

    async def resample(self, audio: bytes, input_rate: int, output_rate: int) -> bytes:
        assert input_rate == output_rate == 24_000
        return audio


def _service_with_native_kokoro(
    monkeypatch: pytest.MonkeyPatch,
    create_audio: Callable[
        [str, NDArray[np.float32], float], tuple[NDArray[np.float32], int]
    ],
    *,
    batches: tuple[str, ...] = ("native batch",),
) -> pipeline._SharedVoiceKokoroTTSService:  # pyright: ignore[reportPrivateUsage]
    """Build the shared service around Kokoro's real streaming implementation."""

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
    native = object.__new__(Kokoro)
    vars(native)["voices"] = {
        "af_heart": np.ones((1, 1), dtype=np.float32),
    }
    vars(native)["tokenizer"] = _IdentityKokoroTokenizer()

    def split_phonemes(_phonemes: str) -> list[str]:
        return list(batches)

    monkeypatch.setattr(native, "_split_phonemes", split_phonemes)
    monkeypatch.setattr(native, "_create_audio", create_audio)
    vars(service)["_kokoro"] = native
    vars(service)["_resampler"] = _PassthroughStreamResampler()
    vars(service)["_sample_rate"] = 24_000

    async def discard_audio_context_frame(
        context_id: str, frame: Frame | tuple[str, float, str | None, bool] | None
    ) -> None:
        del context_id, frame

    monkeypatch.setattr(service, "append_to_audio_context", discard_audio_context_frame)
    return service


async def _start_service_synthesis(
    service: pipeline._SharedVoiceKokoroTTSService,  # pyright: ignore[reportPrivateUsage]
    supervisor: pipeline._SynthesisExecutionSupervisor,  # pyright: ignore[reportPrivateUsage]
    execution: pipeline._SynthesisExecutionFrame,  # pyright: ignore[reportPrivateUsage]
    context_id: str,
) -> asyncio.Task[bool]:
    """Bind one execution and start its real Kokoro stream consumer."""
    await service.process_frame(execution, DOWN)
    await supervisor.process_frame(execution, DOWN)
    await supervisor.process_frame(TTSStartedFrame(context_id=context_id), DOWN)
    return asyncio.create_task(
        service.tts_process_generator(
            context_id,
            service.run_tts("Native synthesis carrier.", context_id),
        )
    )










# --- synthesis delegated to the inference service ---------------------------


class _RecordingResampler:
    """Mark resampled audio so a test can see the conversion happened."""

    async def resample(self, audio: bytes, input_rate: int, output_rate: int) -> bytes:
        assert (input_rate, output_rate) == (24_000, 16_000)
        return b"resampled:" + audio


class _DelegatedSynthesis:
    """Stand in for the inference client, handing out real synthesis streams.

    The test plays the service: it delivers each stream's responses itself, and
    ``on_cancel`` answers the cancel the stream sends when its caller gives up.
    """

    def __init__(
        self,
        on_cancel: Callable[[SynthesisStream], None] | None = None,
        *,
        deadline_s: float = 5.0,
    ) -> None:
        self.requests: list[dict[str, str]] = []
        #: When each request said it is due and since when its words show (D2),
        #: apart from `requests`, in the order they were asked for.
        self.due_in_ms: list[float | None] = []
        self.shown_ms_ago: list[float | None] = []
        #: Each `expedite` a stream sent: (its index in `streams`, shown ms ago).
        self.expedited: list[tuple[int, float]] = []
        self.streams: list[SynthesisStream] = []
        self.cancels = 0
        self.started = asyncio.Event()
        self._on_cancel = on_cancel
        self._deadline_s = deadline_s

    def synthesize(
        self, text: str, *, language: str, voice: str, priority: str
    ) -> SynthesisStream:
        index = len(self.streams)

        async def start() -> None:
            self.requests.append(
                {
                    "text": text,
                    "language": language,
                    "voice": voice,
                    "priority": priority,
                }
            )
            self.due_in_ms.append(stream.due_in_ms)
            self.shown_ms_ago.append(stream.shown_ms_ago)
            self.started.set()

        def cancel() -> None:
            self.cancels += 1
            if self._on_cancel is not None:
                self._on_cancel(stream)

        def expedite(shown_ms: float) -> None:
            self.expedited.append((index, shown_ms))

        stream = SynthesisStream(
            deadline_s=self._deadline_s, start=start, cancel=cancel, expedite=expedite
        )
        self.streams.append(stream)
        return stream


def _service_audio(sequence: int, samples: NDArray[np.float32]) -> InferenceFrame:
    return InferenceFrame(
        header={
            "type": "audio",
            "id": "remote",
            "seq": sequence,
            "sample_rate": 24_000,
        },
        payload=samples.astype("<f4").tobytes(),
    )


_SERVICE_DONE = InferenceFrame(header={"type": "done", "id": "remote"}, payload=b"")


def _delegated_voice(
    monkeypatch: pytest.MonkeyPatch, synthesis: _DelegatedSynthesis
) -> pipeline._SharedVoiceKokoroTTSService:  # pyright: ignore[reportPrivateUsage]
    """Build the voice as a delegating server does, with no local engine at all."""
    from therapy.inference import client as inference_client_module

    def refuse(*args: object, **kwargs: object) -> None:
        del args, kwargs
        raise AssertionError("a local synthesis engine was built")

    monkeypatch.setattr(pipeline, "_uses_inference_service", lambda: True)
    monkeypatch.setattr(KokoroTTSService, "__init__", refuse)
    monkeypatch.setattr(Kokoro, "from_session", refuse)
    monkeypatch.setattr(pipeline, "create_stream_resampler", _RecordingResampler)
    monkeypatch.setattr(inference_client_module, "inference_client", lambda: synthesis)
    service = pipeline._SharedVoiceKokoroTTSService(  # pyright: ignore[reportPrivateUsage]
        settings=KokoroTTSSettings(voice="af_heart", language=Language.EN)
    )
    vars(service)["_sample_rate"] = 16_000

    async def discard_audio_context_frame(
        context_id: str, frame: Frame | tuple[str, float, str | None, bool] | None
    ) -> None:
        del context_id, frame

    monkeypatch.setattr(service, "append_to_audio_context", discard_audio_context_frame)
    return service




#: A wedge grace a test can wait out, long beside the stand-in service's 0.05 s
#: acknowledgement, so "declared before the grace" stays measurable.
_TEST_WEDGE_GRACE_S = 0.5
#: Scheduling slack past a grace before a decision it owes counts as missing.
_WEDGE_DECISION_SLACK_S = 2.0


class _WedgeDecisions:
    """Record every wedge a supervisor declares, with the loop time it did."""

    def __init__(self) -> None:
        self.declared: list[tuple[str, float]] = []
        self._any = asyncio.Event()

    def __call__(
        self,
        execution: pipeline._SynthesisExecutionFrame,  # pyright: ignore[reportPrivateUsage]
    ) -> None:
        now = asyncio.get_running_loop().time()
        self.declared.append((execution.execution_id, now))
        self._any.set()

    @property
    def executions(self) -> list[str]:
        """The wedged executions, in the order they were declared."""
        return [execution_id for execution_id, _ in self.declared]

    async def any_within(self, seconds: float) -> bool:
        """Whether a wedge has been declared, waiting at most ``seconds``."""
        try:
            await asyncio.wait_for(self._any.wait(), seconds)
        except TimeoutError:
            return False
        return True


_HANG_SUSPECTED_EVENT = "voice.inference_hang_suspected"


class _HangSuspicions:
    """Record each suspected inference hang the worker reports, with its loop time.

    In inference-service mode this observation is all a wedge decision may
    leave (D5): the service detects its own hangs and is replaced.
    """

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.reported: list[tuple[dict[str, object], float]] = []
        self._any = asyncio.Event()
        emit = pipeline.emit_event

        def record(event_name: str, **fields: object) -> None:
            if event_name == _HANG_SUSPECTED_EVENT:
                self.reported.append((fields, asyncio.get_running_loop().time()))
                self._any.set()
            emit(event_name, **fields)  # pyright: ignore[reportArgumentType]

        monkeypatch.setattr(pipeline, "emit_event", record)

    @property
    def turn_ids(self) -> list[object]:
        """The turns reported, in the order they were."""
        return [fields.get("turn_id") for fields, _ in self.reported]

    async def any_within(self, seconds: float) -> bool:
        """Whether a suspected hang has been reported, waiting at most ``seconds``."""
        try:
            await asyncio.wait_for(self._any.wait(), seconds)
        except TimeoutError:
            return False
        return True


def _acknowledge_cancel(*, released: bool) -> Callable[[SynthesisStream], None]:
    """Answer a cancel after a round trip, as the service would: never synchronously."""

    def acknowledge(stream: SynthesisStream) -> None:
        answer = InferenceFrame(
            header={"type": "cancelled", "id": "remote", "released": released},
            payload=b"",
        )
        asyncio.get_running_loop().call_later(0.05, stream.deliver, answer)

    return acknowledge


def _supervised_delegated_voice(
    monkeypatch: pytest.MonkeyPatch,
    synthesis: _DelegatedSynthesis,
    decisions: _WedgeDecisions,
    *,
    grace_s: float = _TEST_WEDGE_GRACE_S,
) -> tuple[
    pipeline._SharedVoiceKokoroTTSService,  # pyright: ignore[reportPrivateUsage]
    pipeline._SynthesisExecutionSupervisor,  # pyright: ignore[reportPrivateUsage]
]:
    """A delegating voice feeding its supervisor, which reports wedges to ``decisions``."""
    service = _delegated_voice(monkeypatch, synthesis)

    async def note_started(
        _execution: pipeline._SynthesisExecutionFrame,  # pyright: ignore[reportPrivateUsage]
    ) -> bool:
        return True

    supervisor = pipeline._SynthesisExecutionSupervisor(  # pyright: ignore[reportPrivateUsage]
        note_started, decisions, wedge_grace_s=grace_s
    )
    _capture(monkeypatch, supervisor)
    monkeypatch.setattr(service, "push_frame", supervisor.process_frame)
    return service, supervisor














def _service_state(state: JobState, unit: int, reason: str | None) -> InferenceFrame:
    return InferenceFrame(
        header={
            "type": "state",
            "id": "remote",
            "state": state,
            "unit": unit,
            "reason": reason,
        },
        payload=b"",
    )




class _UnreachableSynthesis(_DelegatedSynthesis):
    """A client that cannot reach the service at all: every request fails to send."""

    def synthesize(
        self, text: str, *, language: str, voice: str, priority: str
    ) -> SynthesisStream:
        async def start() -> None:
            self.started.set()
            raise InferenceUnavailable("connect")

        stream = SynthesisStream(deadline_s=5.0, start=start, cancel=lambda: None)
        self.streams.append(stream)
        return stream
















def _recording_archiver_with_preserve(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[AssistantVoiceArchiver, list[ArchivedAudio], list[bool], Pushed]:
    """Archiver wired so `preserve_on_supersede` is true (owner-left active)."""
    archived: list[ArchivedAudio] = []
    completed: list[bool] = []

    def persist(turn_id: int, claim: str | None, audio: bytes, rate: int) -> bool:
        del claim
        archived.append((turn_id, audio, rate))
        return True

    archiver = AssistantVoiceArchiver(
        persist=persist,
        answer_completed=lambda _execution: completed.append(True),
        preserve_on_supersede=lambda: True,
    )
    pushed = _capture(monkeypatch, archiver)
    return archiver, archived, completed, pushed














































# --- T3.4 run_bot assembly -------------------------------------------------


class _AppMessageHandler(Protocol):
    async def __call__(
        self, transport: object, message: object, sender: str
    ) -> None: ...


class _Passthrough(FrameProcessor):
    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)


@dataclass(frozen=True)
class _FakeConnection:
    """Stands in for the signaling-complete connection `run_bot` is handed.

    A bare `object()` used to do, because nothing in the pipeline read anything
    off it. Turn states are addressed to a peer, so it does now, and a double
    missing a field the real connection always carries fails as an
    `AttributeError` deep inside the build rather than as anything readable.
    """

    pc_id: str = "test-pc"


class _FakeTransport:
    """Minimal transport boundary retaining run_bot's real pipeline stages."""

    current: ClassVar[_FakeTransport | None] = None

    def __init__(self, *, webrtc_connection: object, params: object) -> None:
        del webrtc_connection, params
        self.handlers: dict[str, object] = {}
        self._input = _Passthrough()
        self._output = _Passthrough()
        type(self).current = self

    def input(self) -> FrameProcessor:
        return self._input

    def output(self) -> FrameProcessor:
        return self._output

    def event_handler[T](self, event: str) -> Callable[[T], T]:
        def register(handler: T) -> T:
            self.handlers[event] = handler
            return handler

        return register

    def remove_event_handler(self, event: str, handler: object) -> None:
        if self.handlers.get(event) == handler:
            self.handlers.pop(event, None)






def _scripted_one_turn_params(
    turn_end: dict[str, bool],
) -> pipeline.LLMUserAggregatorParams:
    """Aggregator params whose stop strategy holds one spoken turn open until the
    driving runner flips ``turn_end['ready']``.

    The real end-of-turn analyzer is a 5 MB ONNX model; asking it to judge
    synthetic audio-less frames would make a test assert on a prediction. Gating
    the verdict on the runner instead keeps every fragment of the message in one
    aggregation deterministically — the case the smart-turn safety-net window
    produces in production — without depending on wall-clock timing. Shared by the
    paused two-fragment repro and the long many-fragment happy-path capstone.
    """
    from pipecat.audio.turn.base_turn_analyzer import (
        BaseTurnAnalyzer,
        BaseTurnParams,
        EndOfTurnState,
    )
    from pipecat.metrics.metrics import MetricsData
    from pipecat.turns.user_stop import TurnAnalyzerUserTurnStopStrategy
    from pipecat.turns.user_turn_strategies import (
        UserTurnStrategies,
        default_user_turn_start_strategies,
    )

    class _TurnEnds(BaseTurnAnalyzer):
        """A scripted analyzer: COMPLETE only once the runner says so.

        The aggregator asks the analyzer on turn start, before any transcript
        lands, so the verdict stays INCOMPLETE until the runner has queued every
        fragment and flipped the flag.
        """

        def __init__(self) -> None:
            super().__init__(sample_rate=16_000)
            self._params = BaseTurnParams()

        @property
        def speech_triggered(self) -> bool:
            return True

        @property
        def params(self) -> BaseTurnParams:
            return self._params

        def append_audio(self, buffer: bytes, is_speech: bool) -> EndOfTurnState:
            del buffer, is_speech
            return EndOfTurnState.INCOMPLETE

        async def analyze_end_of_turn(
            self,
        ) -> tuple[EndOfTurnState, MetricsData | None]:
            if turn_end["ready"]:
                return EndOfTurnState.COMPLETE, None
            return EndOfTurnState.INCOMPLETE, None

        def clear(self) -> None:
            return None

    return pipeline.LLMUserAggregatorParams(
        user_turn_strategies=UserTurnStrategies(
            start=default_user_turn_start_strategies(),
            stop=[TurnAnalyzerUserTurnStopStrategy(turn_analyzer=_TurnEnds())],
        )
    )


def _wait_for_user_aggregator_transcriptions(
    monkeypatch: pytest.MonkeyPatch, expected: int
) -> asyncio.Event:
    """Signal after the real user aggregator consumes expected transcripts."""
    processed = 0
    completed = asyncio.Event()
    real_process_frame = LLMUserAggregator.process_frame

    async def observe(
        aggregator: LLMUserAggregator,
        frame: Frame,
        direction: FrameDirection,
    ) -> None:
        nonlocal processed
        await real_process_frame(aggregator, frame, direction)
        if (
            isinstance(frame, TranscriptionFrame)
            and direction == FrameDirection.DOWNSTREAM
        ):
            processed += 1
            if processed == expected:
                completed.set()

    monkeypatch.setattr(LLMUserAggregator, "process_frame", observe)
    return completed






# --- T4 STT boundary -------------------------------------------------------


@dataclass(frozen=True)
class _Segment:
    text: str
    no_speech_prob: float = 0.05
    avg_logprob: float = -0.1
    compression_ratio: float = 1.0


@dataclass(frozen=True)
class _TranscriptionInfo:
    language: str | None
    language_probability: float


class _FakeWhisper:
    """Small faster-whisper behavioral fake; decoding stays lazy-compatible."""

    def __init__(self, segments: list[_Segment], info: _TranscriptionInfo) -> None:
        self._segments = segments
        self._info = info
        self.calls: list[tuple[str | None, bool]] = []
        self.thread_ids: list[int] = []
        self.beam_sizes: list[int] = []

    def transcribe(
        self,
        audio: NDArray[np.float32],
        *,
        language: str | None,
        condition_on_previous_text: bool,
        beam_size: int,
        best_of: int,
    ) -> tuple[list[_Segment], _TranscriptionInfo]:
        assert audio.dtype == np.float32
        self.calls.append((language, condition_on_previous_text))
        self.thread_ids.append(threading.get_ident())
        self.beam_sizes.append(beam_size)
        return self._segments, self._info


class _TranscribeUtterance(Protocol):
    def __call__(
        self,
        model: WhisperModel,
        audio: NDArray[np.float32],
        language: str | None,
        no_speech_threshold: float,
    ) -> DecodedUtterance: ...


class _LoadWhisper(Protocol):
    def __call__(self, service: MultilingualWhisperSTTService) -> None: ...


def _transcribe_boundary() -> _TranscribeUtterance:
    value = vars(pipeline).get("_transcribe_utterance")
    assert callable(value)
    return cast(_TranscribeUtterance, value)


def _load_boundary() -> _LoadWhisper:
    value = vars(MultilingualWhisperSTTService).get("_load")
    assert callable(value)
    return cast(_LoadWhisper, value)








class _DelegatedRecognition:
    """Stand in for the inference client's recogniser, answering in order."""

    def __init__(self, decodes: list[DecodedUtterance]) -> None:
        self.priorities: list[str] = []
        #: How long ago each decode's speech ended, as asked (D2).
        self.ended_ms_ago: list[float | None] = []
        self._decodes = decodes

    async def transcribe(
        self,
        audio_int16: bytes,
        *,
        no_speech: float,
        priority: str,
        language: str | None = None,
        ended_ms_ago: float | None = None,
        turn_id: str | None = None,
    ) -> DecodedUtterance:
        del audio_int16, no_speech, language, turn_id
        self.priorities.append(priority)
        self.ended_ms_ago.append(ended_ms_ago)
        return self._decodes.pop(0)












# --- the data-channel wire boundary ----------------------------------------


class _FakeSendGate:
    """Stands in for the vendored `SmallWebRTCClient` send gate."""

    def __init__(self, *, open_gate: bool) -> None:
        self._open_gate = open_gate
        self.forwarded: list[object] = []
        # Mirrors `SmallWebRTCClient`'s shape: the connection hangs off the
        # client, and a send can happen before one is attached.
        self._webrtc_connection: object | None = None

    def _can_send(self) -> bool:
        return self._open_gate

    async def send_message(self, frame: OutputTransportMessageUrgentFrame) -> None:
        self.forwarded.append(frame.message)


class _FakeWebRTCTransport:
    """A transport that owns nothing but the client being instrumented."""

    def __init__(self, client: _FakeSendGate) -> None:
        self._client = client


def _dc_send_events(
    monkeypatch: pytest.MonkeyPatch,
) -> list[dict[str, object]]:
    """Capture the owned events the send wrapper emits."""
    events: list[dict[str, object]] = []

    def _record(event_name: str, **fields: object) -> None:
        events.append({"event_name": event_name, **fields})

    monkeypatch.setattr(pipeline, "emit_event", _record)
    return events


def _put_through_the_gate(
    message: dict[str, object], *, open_gate: bool
) -> _FakeSendGate:
    """Instrument a client and put one message through the wrapped gate."""
    client = _FakeSendGate(open_gate=open_gate)
    transport = cast("SmallWebRTCTransport", _FakeWebRTCTransport(client))
    pipeline._wrap_data_channel_send(transport)  # pyright: ignore[reportPrivateUsage]
    asyncio.run(client.send_message(OutputTransportMessageUrgentFrame(message=message)))
    return client


def _send_one(
    monkeypatch: pytest.MonkeyPatch, *, open_gate: bool
) -> tuple[_FakeSendGate, list[dict[str, object]]]:
    """Instrument a client, put one transcript through it, report both sides."""
    events = _dc_send_events(monkeypatch)
    client = _put_through_the_gate(
        {"type": "transcript", "role": "assistant", "text": "hi"},
        open_gate=open_gate,
    )
    return client, events










class _FakePeer:
    """A peer connection that knows only its own id."""

    def __init__(self, pc_id: str) -> None:
        self.pc_id = pc_id


class _FakeConnectedTransport:
    """A transport shaped like pipecat's: the connection hangs off the client.

    `SmallWebRTCTransport` holds `_client`; `SmallWebRTCClient` holds
    `_webrtc_connection`. A double that flattens those two levels passes against
    a lookup that can never find anything in production, which is what the first
    draft of this did.
    """

    def __init__(self, client: _FakeSendGate, connection: object) -> None:
        client._webrtc_connection = connection  # pyright: ignore[reportPrivateUsage]
        self._client = client


def _send_from_peer(connection: object, *, open_gate: bool = True) -> None:
    """Put one transcript through a gate owned by a named peer."""
    client = _FakeSendGate(open_gate=open_gate)
    transport = cast(
        "SmallWebRTCTransport", _FakeConnectedTransport(client, connection)
    )
    pipeline._wrap_data_channel_send(transport)  # pyright: ignore[reportPrivateUsage]
    asyncio.run(
        client.send_message(
            OutputTransportMessageUrgentFrame(
                message={"type": "transcript", "role": "assistant", "text": "hi"}
            )
        )
    )


def _dc_lines(broad_log: io.StringIO) -> list[dict[str, object]]:
    return [
        json.loads(line)
        for line in broad_log.getvalue().splitlines()
        if line.strip() and json.loads(line).get("event.name") == "voice.dc_send"
    ]








#: `emit_event` bounds `turn_id` by parsing it as a UUID (`logging.py:419-421`),
#: so a made-up id is dropped from the record rather than logged.
_A_TURN = "d0dbe3e1-51ca-4e22-8c86-0158ea966d95"


def _voice_lines(broad_log: io.StringIO, prefix: str) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    for line in broad_log.getvalue().splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if str(record.get("event.name", "")).startswith(prefix):
            out.append(record)
    return out
















# --- what the worker tells the inference service of when a unit is due (SW2 R3) ---

__all__ = [
    'asyncio',
    'io',
    'json',
    'logging',
    'sqlite3',
    'threading',
    'AsyncGenerator',
    'Callable',
    'Coroutine',
    'Mapping',
    'suppress',
    'dataclass',
    'Path',
    'ClassVar',
    'Literal',
    'Protocol',
    'TypedDict',
    'cast',
    'np',
    'pytest',
    'Kokoro',
    'NDArray',
    'SystemClock',
    'BotStartedSpeakingFrame',
    'BotStoppedSpeakingFrame',
    'CancelFrame',
    'EndFrame',
    'ErrorFrame',
    'Frame',
    'InputAudioRawFrame',
    'InterruptionFrame',
    'LLMConfigureOutputFrame',
    'LLMContextFrame',
    'LLMFullResponseEndFrame',
    'LLMFullResponseStartFrame',
    'LLMMessagesAppendFrame',
    'LLMMessagesTransformFrame',
    'LLMTextFrame',
    'OutputTransportMessageUrgentFrame',
    'StartFrame',
    'TranscriptionFrame',
    'TTSAudioRawFrame',
    'TTSStartedFrame',
    'TTSStoppedFrame',
    'TTSUpdateSettingsFrame',
    'UserStartedSpeakingFrame',
    'UserStoppedSpeakingFrame',
    'VADUserStartedSpeakingFrame',
    'VADUserStoppedSpeakingFrame',
    'Pipeline',
    'WorkerRunner',
    'PipelineWorker',
    'LLMContext',
    'LLMUserAggregator',
    'FrameDirection',
    'FrameProcessor',
    'KokoroTTSService',
    'KokoroTTSSettings',
    'TTSService',
    'WhisperSTTService',
    'Language',
    'TransportParams',
    'SmallWebRTCConnection',
    'SmallWebRTCOutputTransport',
    'tracing_enabled',
    'MetricCall',
    'finalizing_runner',
    'ReplyLanguage',
    'ReplyModality',
    'persona_for',
    'language_pin_note',
    'language_switch_note',
    'plain_text_reply_note',
    'reply_language_reminder',
    'InferenceUnavailable',
    'SynthesisStream',
    'InferenceFrame',
    'pipeline',
    'AssistantVoiceArchiver',
    'BotTextRelay',
    'DecodedUtterance',
    'DrainedTurn',
    'InputAudioProbe',
    'MultilingualWhisperSTTService',
    'PersistedVoiceTurn',
    'PresenceRelay',
    'TTFAMonitor',
    'TurnRelay',
    'TurnStateRelay',
    'UserTurnAssembler',
    'UserTurnBuffer',
    'tts_settings_for',
    'vad_params',
    'VoiceReplyRecovery',
    'VoiceReplyWriteResult',
    'WorkloadClass',
    'floor',
    'presence_message',
    'turn_message',
    'fenced_session',
    'DOWN',
    'Pushed',
    '_capture',
    '_of_type',
    '_voice',
    '_system_notes',
    '_messages',
    '_TranscriptMessage',
    '_transcript_messages',
    '_persisting_to',
    '_release_audio',
    '_transcription',
    '_Clock',
    '_named',
    'UP',
    '_tts_audio',
    '_start_synthesis',
    'ArchivedAudio',
    '_witness_archive_returns',
    '_recording_archiver',
    '_until_published',
    '_assistant_transcript',
    '_ArchiveBoundary',
    '_ArchiveRaceResult',
    '_TimedOutArchiveResult',
    '_SlowLiveArchiveResult',
    '_LaterDisposition',
    '_OrderedDispositionResult',
    '_BoundedDispositionResult',
    '_run_blocked_archive_race',
    '_expected_archived_transcript',
    '_run_timed_out_archive_shutdown',
    '_run_slow_live_archive',
    '_text_only_assistant_transcript',
    '_InMemorySmallWebRTCClient',
    '_run_ordered_later_disposition',
    '_run_bounded_later_disposition',
    '_phase',
    '_IdentityKokoroTokenizer',
    '_PassthroughStreamResampler',
    '_service_with_native_kokoro',
    '_start_service_synthesis',
    '_RecordingResampler',
    '_DelegatedSynthesis',
    '_service_audio',
    '_SERVICE_DONE',
    '_delegated_voice',
    '_TEST_WEDGE_GRACE_S',
    '_WEDGE_DECISION_SLACK_S',
    '_WedgeDecisions',
    '_HANG_SUSPECTED_EVENT',
    '_HangSuspicions',
    '_acknowledge_cancel',
    '_supervised_delegated_voice',
    '_service_state',
    '_UnreachableSynthesis',
    '_recording_archiver_with_preserve',
    '_AppMessageHandler',
    '_Passthrough',
    '_FakeConnection',
    '_FakeTransport',
    '_scripted_one_turn_params',
    '_wait_for_user_aggregator_transcriptions',
    '_Segment',
    '_TranscriptionInfo',
    '_FakeWhisper',
    '_TranscribeUtterance',
    '_LoadWhisper',
    '_transcribe_boundary',
    '_load_boundary',
    '_DelegatedRecognition',
    '_FakeSendGate',
    '_FakeWebRTCTransport',
    '_dc_send_events',
    '_put_through_the_gate',
    '_send_one',
    '_FakePeer',
    '_FakeConnectedTransport',
    '_send_from_peer',
    '_dc_lines',
    '_A_TURN',
    '_voice_lines',
]
