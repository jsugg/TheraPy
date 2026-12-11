"""A held voice turn, delivered whole over the data channel, replays as one turn.

This is the server half of the field fix. The live media path drops whatever is
spoken before the peer connects — the opening seconds of a held turn — so the
client captures the held press in full and sends it as ordered ``audio_turn``
chunks instead. The server buffers those chunks and, when the turn ends, replays
them into the pipeline with endpointing suppressed across the whole message and
restored only once the last spoken sample is through.

The governing requirement is that a long message arrives entirely, "no matter if
they have short or long silences between utterances". So the load-bearing test
walks the exact sequence the data-channel dispatch runs — buffer the chunks,
suppress endpointing, replay the frames through the VAD stage — for a message
with a three-second silence in its middle, well past the 1.2 s that would
ordinarily end a turn, and asserts every sample arrives, in order, under one
unbroken hold that lets go only after the speech, never during it.

Container-only: the container is the supported runtime for the ``pipecat``
realtime stack. The host can import it, at older pinned versions, so a host
run would answer for a stack that is not the shipped one.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import wave
from collections.abc import AsyncGenerator, Callable, Coroutine
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol, cast

import numpy as np
import pytest
from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzerV3
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import (
    EndFrame,
    Frame,
    InputAudioRawFrame,
    TranscriptionFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import WorkerRunner
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import (
    FrameDirection,
    FrameProcessor,
)

from therapy.integrations.pipecat import pipeline
from therapy.integrations.pipecat.pipeline import (
    HeldTurnBuffer,
    TurnHoldLease,
)

if TYPE_CHECKING:
    from faster_whisper import WhisperModel

_RATE = 16_000
_BASE_STOP_SECS = 1.2
_DOWN = FrameDirection.DOWNSTREAM
type _ReplayProvenance = Literal["live", "scheduler"]


class _PcmDecoder(Protocol):
    def __call__(self, value: object) -> bytes | None: ...


class _ReplayReleaseStageFactory(Protocol):
    def __call__(self, on_release: Callable[[], None]) -> FrameProcessor: ...


class _WaitUntil(Protocol):
    def __call__(self, predicate: Callable[[], bool], timeout: float = 3.0) -> None: ...


def _pipeline_private(name: str) -> object:
    """A private pipeline name, reached without a private import."""
    value: object = vars(pipeline).get(name)
    if value is None:
        raise TypeError(f"{name} is unavailable in the pipeline module")
    return value


def _release_frame_type() -> type[InputAudioRawFrame]:
    value = _pipeline_private("_ReleaseAudioFrame")
    if not (isinstance(value, type) and issubclass(value, InputAudioRawFrame)):
        raise TypeError("release marker frame class is unavailable")
    return value


_release_frame = _release_frame_type()
_decode_pcm_chunk = cast(_PcmDecoder, _pipeline_private("_decode_pcm_chunk"))
_test_vad_stage = cast(
    _ReplayReleaseStageFactory,
    _pipeline_private("_DeterministicTestAudioInput"),
)


def _run(coroutine: Coroutine[Any, Any, None]) -> None:
    asyncio.run(coroutine)


def _pcm(seconds: float, level: int) -> bytes:
    """`seconds` of 16 kHz mono PCM16 at a constant level (0 for silence)."""
    return np.full(int(_RATE * seconds), level, dtype=np.int16).tobytes()


class _RecordingAnalyzer:
    """Stands in for SileroVADAnalyzer; records every stop_secs the lease sets."""

    def __init__(self) -> None:
        self.applied: list[float] = []

    def set_params(self, params: VADParams) -> None:
        self.applied.append(params.stop_secs)


def _lease() -> tuple[_RecordingAnalyzer, TurnHoldLease]:
    analyzer = _RecordingAnalyzer()
    base = VADParams(
        confidence=0.6, start_secs=0.2, stop_secs=_BASE_STOP_SECS, min_volume=0.3
    )
    return analyzer, TurnHoldLease(analyzer, base)


def _real_audio(frames: list[Frame]) -> bytes:
    """The spoken audio the gate forwarded, up to the release marker."""
    out = bytearray()
    for frame in frames:
        if isinstance(frame, _release_frame):
            break
        if isinstance(frame, InputAudioRawFrame):
            out += frame.audio
    return bytes(out)


def _strip_burst_lead_in(frames: list[Frame]) -> list[Frame]:
    """Drop the cold-VAD warm-up silence a burst replay prepends (7205fbf).

    These tests inject chunks synchronously, which is exactly the burst shape,
    so `end()` leads with 100 silent 20ms frames. The lead-in is pure leading
    zeros BEFORE any speech — the mid-turn silence under hold is untouched.
    """
    lead = 0
    for frame in frames:
        if isinstance(frame, _release_frame):
            break
        # Only an audio frame can carry the silence this is counting; anything
        # else is already past the lead-in, and reading `.audio` off it would
        # have raised rather than answered.
        if not isinstance(frame, InputAudioRawFrame) or set(frame.audio) != {0}:
            break
        lead += 1
    return frames[lead:]


def test_a_long_held_turn_replays_whole_under_one_unbroken_hold() -> None:
    """Speech, a three-second pause, more speech — all one turn, none of it lost.

    The pause is the split hazard: at the configured 1.2 s it reads as the end of
    the turn, and the companion would answer over the rest. Under the hold it
    cannot, and the hold covers every spoken frame and lets go only at the
    release marker the source appends after the last one.
    """
    analyzer, lease = _lease()
    buffer = HeldTurnBuffer()
    forwarded: list[Frame] = []
    stop_secs_after_each: list[float] = []
    released_after_forwarding: list[int] = []
    release_frame_index: int | None = None
    replay_frames: list[Frame] = []

    async def capture(frame: Frame, direction: FrameDirection = _DOWN) -> None:
        del direction
        forwarded.append(frame)

    def release_after_replay() -> None:
        released_after_forwarding.append(len(forwarded))
        lease.release_after_replay()

    vad = _test_vad_stage(release_after_replay)
    vad.push_frame = capture

    speech_a = _pcm(0.4, 3000)
    long_silence = _pcm(3.0, 0)  # far past stop_secs — the split hazard
    speech_b = _pcm(0.4, 3000)

    async def scenario() -> None:
        nonlocal release_frame_index
        # Exactly what the audio_turn dispatch does: buffer, queue a hold, replay.
        buffer.begin()
        for chunk in (speech_a, long_silence, speech_b):
            buffer.add_chunk(chunk)
        replay_frames.extend(buffer.end())
        held = lease.acquire_for_replay()
        assert not lease.held, "replay state leaked into the live lease"
        assert analyzer.applied == [], "queueing changed VAD before its turn"
        analyzer.set_params(held.params)  # the queued frame reaches VAD first
        for index, frame in enumerate(replay_frames):
            await vad.process_frame(frame, _DOWN)
            stop_secs_after_each.append(analyzer.applied[-1])
            if isinstance(frame, _release_frame):
                release_frame_index = index
        lease.close()

    _run(scenario())

    # Every spoken sample arrived, in order, as one contiguous stream — the
    # long internal silence included, not truncated at it.
    assert _real_audio(_strip_burst_lead_in(replay_frames)) == (
        speech_a + long_silence + speech_b
    )

    # The queued hold spans the whole message, then the marker restores base.
    assert release_frame_index is not None
    assert all(
        stop_secs >= TurnHoldLease.HELD_STOP_SECS
        for stop_secs in stop_secs_after_each[:release_frame_index]
    ), "the hold let go mid-message"
    assert all(
        stop_secs == _BASE_STOP_SECS
        for stop_secs in stop_secs_after_each[release_frame_index:]
    ), "endpointing stayed suppressed past the message"
    assert analyzer.applied[-1] == _BASE_STOP_SECS, "endpointing was not restored"
    assert len(forwarded) == 1
    assert isinstance(forwarded[0], _release_frame)
    assert released_after_forwarding == [1]


def test_the_vad_stage_lets_ordinary_audio_by_without_releasing() -> None:
    """Only the marker restores endpointing; spoken audio must never trip it.

    If any ordinary audio frame released the hold, the first pause after it would
    end the turn — the very failure the hold exists to prevent.
    """
    analyzer, lease = _lease()
    forwarded: list[Frame] = []

    async def capture(frame: Frame, direction: FrameDirection = _DOWN) -> None:
        del direction
        forwarded.append(frame)

    vad = _test_vad_stage(lease.release_after_replay)
    vad.push_frame = capture

    async def scenario() -> None:
        held = lease.acquire_for_replay()
        analyzer.set_params(held.params)
        for _ in range(5):
            await vad.process_frame(
                InputAudioRawFrame(
                    audio=_pcm(0.1, 2000), sample_rate=_RATE, num_channels=1
                ),
                _DOWN,
            )
            assert analyzer.applied[-1] >= TurnHoldLease.HELD_STOP_SECS, (
                "ordinary audio released the hold"
            )
        lease.close()

    _run(scenario())

    assert forwarded == [], "the VAD stage must not forward ordinary input audio"


def test_rapid_buffered_turns_only_change_vad_in_queued_order() -> None:
    """A later replay cannot change VAD before the earlier replay reaches it."""
    analyzer, lease = _lease()
    first = HeldTurnBuffer()
    second = HeldTurnBuffer()

    for buffer, level in ((first, 3000), (second, 1500)):
        buffer.begin()
        buffer.add_chunk(_pcm(0.1, level))

    first_frames = first.end()
    second_frames = second.end()
    vad = _test_vad_stage(lease.release_after_replay)

    async def scenario() -> None:
        first_held = lease.acquire_for_replay()
        second_held = lease.acquire_for_replay()

        assert analyzer.applied == []
        assert not lease.held

        analyzer.set_params(first_held.params)
        for frame in first_frames:
            await vad.process_frame(frame, _DOWN)
        analyzer.set_params(second_held.params)
        for frame in second_frames:
            await vad.process_frame(frame, _DOWN)
        lease.close()

    _run(scenario())

    assert analyzer.applied == [
        TurnHoldLease.HELD_STOP_SECS,
        _BASE_STOP_SECS,
        TurnHoldLease.HELD_STOP_SECS,
        _BASE_STOP_SECS,
    ]


def test_a_replay_release_does_not_end_a_live_hold() -> None:
    """A replay marker cannot release an independently active live hold."""
    analyzer, lease = _lease()

    async def scenario() -> None:
        live_hold = lease.acquire()
        assert live_hold is not None

        replay_hold = lease.acquire_for_replay()
        analyzer.set_params(replay_hold.params)
        lease.release_after_replay()

        assert lease.held, "a replay release ended the active live hold"
        assert analyzer.applied == [
            TurnHoldLease.HELD_STOP_SECS,
            TurnHoldLease.HELD_STOP_SECS,
        ], "a replay release restored base while the live hold was active"

        lease.release()
        assert not lease.held
        assert analyzer.applied[-1] == _BASE_STOP_SECS

    _run(scenario())


def test_an_empty_turn_replays_nothing() -> None:
    """A begin/end with no chunks yields no frames, so nothing is queued or held."""
    buffer = HeldTurnBuffer()
    buffer.begin()
    assert buffer.end() == []


def test_a_fresh_begin_abandons_a_half_sent_turn() -> None:
    """A new turn never inherits the tail of one that never ended."""
    buffer = HeldTurnBuffer()
    buffer.begin()
    buffer.add_chunk(_pcm(0.2, 3000))
    buffer.begin()  # the previous turn is abandoned, not spliced on
    buffer.add_chunk(_pcm(0.1, 1500))

    assert _real_audio(_strip_burst_lead_in(buffer.end())) == _pcm(0.1, 1500)


def test_a_turn_carries_all_its_chunks_then_a_marker_then_silence() -> None:
    """The replayed shape: every chunk, one release marker, trailing silence."""
    buffer = HeldTurnBuffer()
    buffer.begin()
    chunks = [_pcm(0.2, 3000), _pcm(0.2, 0), _pcm(0.2, 3000)]
    for chunk in chunks:
        buffer.add_chunk(chunk)

    frames = _strip_burst_lead_in(buffer.end())

    markers = [i for i, f in enumerate(frames) if isinstance(f, _release_frame)]
    assert len(markers) == 1, "there must be exactly one release marker"
    marker = markers[0]
    assert marker == len(chunks), "the marker must follow the last spoken chunk"
    assert frames[marker + 1 :], "trailing silence must follow the marker"
    assert _real_audio(frames) == b"".join(chunks)


def test_replay_coalesces_synthetic_silence_without_changing_duration() -> None:
    """Replay keeps 400 ms of lead-in and 1.5 s of endpoint silence."""
    buffer = HeldTurnBuffer()
    buffer.begin()
    pcm = _pcm(0.2, 3000)
    buffer.add_chunk(pcm)

    frames = buffer.end(client_turn_id="coalesced-silence")
    marker = next(
        i for i, frame in enumerate(frames) if isinstance(frame, _release_frame)
    )
    held = [
        i
        for i, frame in enumerate(frames)
        if type(frame).__name__ == "_HeldTurnAudioFrame"
    ]
    assert len(held) == 1

    warm_up = frames[: held[0]]
    trailing = frames[marker + 1 :]
    assert len(warm_up) == 1
    assert len(trailing) == 2
    assert (
        sum(len(cast(InputAudioRawFrame, frame).audio) // 2 for frame in warm_up)
        == 6_400
    )
    assert (
        sum(len(cast(InputAudioRawFrame, frame).audio) // 2 for frame in trailing)
        == 24_000
    )
    assert cast(InputAudioRawFrame, trailing[0]).audio == _pcm(0.02, 0)
    assert cast(InputAudioRawFrame, trailing[1]).audio == _pcm(1.48, 0)


@pytest.mark.parametrize(
    ("scenario", "duration_seconds", "whole_turn_chunk", "provenance"),
    [
        pytest.param("short", 0.75, False, "live", id="short-live-chunks"),
        pytest.param("typical", 4.0, False, "live", id="typical-live-chunks"),
        pytest.param("long", 30.0, False, "live", id="long-live-chunks"),
        pytest.param("scheduler", 4.0, True, "scheduler", id="scheduler-whole-turn"),
    ],
)
def test_coalesced_silence_is_equivalent_through_real_turn_detection(
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
    duration_seconds: float,
    whole_turn_chunk: bool,
    provenance: _ReplayProvenance,
) -> None:
    """Coalescing preserves real Silero, STT, and turn-assembly results."""
    pipeline.prewarm_turn_detection()

    with wave.open("tests/data/audio/dia-largo.wav") as recording:
        fixture = recording.readframes(recording.getnframes())
    if scenario == "short":
        pcm = fixture[int(0.5 * _RATE) * 2 : int(1.25 * _RATE) * 2]
    elif scenario == "long":
        repeats = int(duration_seconds * _RATE * 2 / len(fixture)) + 1
        pcm = (fixture * repeats)[: int(duration_seconds * _RATE) * 2]
    else:
        pcm = fixture[: int(duration_seconds * _RATE) * 2]
    chunk_bytes = len(pcm) if whole_turn_chunk else int(0.375 * _RATE) * 2
    chunks = [
        pcm[start : start + chunk_bytes] for start in range(0, len(pcm), chunk_bytes)
    ]
    turn_id = f"equivalence-{scenario}"

    def fake_transcribe(*_args: object, **_kwargs: object) -> object:
        return pipeline.DecodedUtterance(
            text="I had a long day.",
            language="en",
            language_probability=1.0,
            segments=1,
            implausible=0,
            rejected=False,
        )

    monkeypatch.setattr(pipeline, "_transcribe_utterance", fake_transcribe)

    # Every pipeline build owns its analyzer, so the trace goes on the class
    # each build instantiates, not on one instance.
    predict_value = vars(LocalSmartTurnAnalyzerV3).get("_predict_endpoint")
    if not callable(predict_value):
        raise TypeError("smart-turn endpoint predictor is unavailable")
    real_predict = cast("Callable[[object, np.ndarray], dict[str, Any]]", predict_value)
    active_model_trace: list[tuple[str, int, str, float]] | None = None

    def trace_prediction(analyzer: object, audio_array: np.ndarray) -> dict[str, Any]:
        result = real_predict(analyzer, audio_array)
        prediction = result.get("prediction")
        probability = result.get("probability")
        if not isinstance(prediction, int) or isinstance(prediction, bool):
            raise TypeError("smart-turn prediction must be an integer")
        if not isinstance(probability, (int, float)) or isinstance(probability, bool):
            raise TypeError("smart-turn probability must be numeric")
        trace = active_model_trace
        if trace is None:
            raise RuntimeError("smart-turn prediction escaped its observation run")
        trace.append(
            (
                hashlib.sha256(audio_array.tobytes()).hexdigest(),
                prediction,
                "complete" if prediction == 1 else "incomplete",
                float(probability),
            )
        )
        return result

    monkeypatch.setattr(LocalSmartTurnAnalyzerV3, "_predict_endpoint", trace_prediction)

    def replay_frames(*, coalesced: bool) -> list[Frame]:
        frames: list[Frame] = []
        warm_up = _pcm(0.4, 0)
        if coalesced:
            frames.append(
                InputAudioRawFrame(audio=warm_up, sample_rate=_RATE, num_channels=1)
            )
        else:
            frames.extend(
                InputAudioRawFrame(
                    audio=_pcm(0.02, 0), sample_rate=_RATE, num_channels=1
                )
                for _ in range(20)
            )
        frames.extend(
            pipeline._HeldTurnAudioFrame(  # pyright: ignore[reportPrivateUsage]
                audio=chunk,
                sample_rate=_RATE,
                num_channels=1,
                client_turn_id=turn_id,
                provenance=provenance,
            )
            for chunk in chunks
        )
        frames.append(
            pipeline._ReleaseAudioFrame(  # pyright: ignore[reportPrivateUsage]
                audio=_pcm(0.02, 0),
                sample_rate=_RATE,
                num_channels=1,
                client_turn_id=turn_id,
                provenance=provenance,
            )
        )
        if coalesced:
            # The first post-release 20 ms preserves Silero's observable stop
            # position; only the remaining 1.48 s can be one larger frame.
            frames.extend(
                [
                    InputAudioRawFrame(
                        audio=_pcm(0.02, 0),
                        sample_rate=_RATE,
                        num_channels=1,
                    ),
                    InputAudioRawFrame(
                        audio=_pcm(1.48, 0),
                        sample_rate=_RATE,
                        num_channels=1,
                    ),
                ]
            )
        else:
            frames.extend(
                InputAudioRawFrame(
                    audio=_pcm(0.02, 0), sample_rate=_RATE, num_channels=1
                )
                for _ in range(75)
            )
        return frames

    async def observe(
        frames: list[Frame],
    ) -> tuple[
        list[tuple[str, int]],
        list[bytes],
        list[tuple[str | None, str | None]],
        list[tuple[bytes, str | None]],
        list[tuple[str, int, str, float]],
        list[str],
    ]:
        nonlocal active_model_trace
        sample_cursor = 0
        release_at: int | None = None
        vad_transitions: list[tuple[str, int]] = []
        transcript_identities: list[tuple[str | None, str | None]] = []
        persisted_turns: list[tuple[bytes, str | None]] = []
        model_trace: list[tuple[str, int, str, float]] = []
        turn_boundaries: list[str] = []
        active_model_trace = model_trace
        persisted = asyncio.Event()

        class _VADTrace(FrameProcessor):
            def __init__(self) -> None:
                pipeline._initialize_frame_processor(self)  # pyright: ignore[reportPrivateUsage]

            async def process_frame(
                self, frame: Frame, direction: FrameDirection
            ) -> None:
                nonlocal release_at, sample_cursor
                await super().process_frame(frame, direction)
                if isinstance(frame, InputAudioRawFrame):
                    sample_cursor += len(frame.audio) // 2
                    if isinstance(frame, _release_frame):
                        release_at = sample_cursor
                elif isinstance(
                    frame, (VADUserStartedSpeakingFrame, VADUserStoppedSpeakingFrame)
                ):
                    vad_transitions.append((type(frame).__name__, sample_cursor))
                await self.push_frame(frame, direction)

        class _CapturingSTT(pipeline.MultilingualWhisperSTTService):
            def __init__(self, turn_buffer: pipeline.UserTurnBuffer) -> None:
                self.segments: list[bytes] = []
                super().__init__(turn_buffer=turn_buffer)

            def _load(self) -> None:
                self._model = cast("WhisperModel", object())

            async def run_stt(
                self, audio: bytes
            ) -> AsyncGenerator[
                pipeline._DecodedTurnTranscriptionFrame,  # pyright: ignore[reportPrivateUsage]
                None,
            ]:
                self.segments.append(audio)
                async for frame in super().run_stt(audio):
                    yield frame

        class _STTTrace(FrameProcessor):
            def __init__(self) -> None:
                pipeline._initialize_frame_processor(self)  # pyright: ignore[reportPrivateUsage]

            async def process_frame(
                self, frame: Frame, direction: FrameDirection
            ) -> None:
                await super().process_frame(frame, direction)
                if isinstance(frame, TranscriptionFrame):
                    transcript_identities.append(
                        (
                            getattr(frame, "client_turn_id", None),
                            getattr(frame, "provenance", None),
                        )
                    )
                await self.push_frame(frame, direction)

        class _Sink(FrameProcessor):
            def __init__(self) -> None:
                pipeline._initialize_frame_processor(self)  # pyright: ignore[reportPrivateUsage]

            async def process_frame(
                self, frame: Frame, direction: FrameDirection
            ) -> None:
                await super().process_frame(frame, direction)
                if isinstance(
                    frame,
                    (
                        VADUserStartedSpeakingFrame,
                        VADUserStoppedSpeakingFrame,
                        UserStartedSpeakingFrame,
                        UserStoppedSpeakingFrame,
                        pipeline.HeldTurnFinishedFrame,
                    ),
                ):
                    turn_boundaries.append(type(frame).__name__)
                await self.push_frame(frame, direction)

        loop = asyncio.get_running_loop()

        def persist_turn(
            audio: bytes,
            text: str,
            language: str,
            client_turn_id: str | None,
            claim_token: str | None = None,
        ) -> pipeline.PersistedVoiceTurn:
            del text, language, claim_token
            persisted_turns.append((audio, client_turn_id))
            loop.call_soon_threadsafe(persisted.set)
            return pipeline.PersistedVoiceTurn(id=1, session_id="equivalence")

        analyzer = pipeline._VerdictVADAnalyzer(  # pyright: ignore[reportPrivateUsage]
            params=pipeline.vad_params()
        )
        lease = pipeline.TurnHoldLease(analyzer, pipeline.vad_params())
        vad = pipeline._ReplayReleasingVADProcessor(  # pyright: ignore[reportPrivateUsage]
            analyzer, lease.release_after_replay
        )
        buffer = pipeline.UserTurnBuffer()
        stt = _CapturingSTT(buffer)
        relay = pipeline.TurnRelay(
            pipeline.ReplyModality(),
            pipeline.ReplyLanguage(initial="en", established=False),
            turn_buffer=buffer,
        )
        aggregator = pipeline._ReplayAwareLLMUserAggregator(  # pyright: ignore[reportPrivateUsage]
            LLMContext(), params=pipeline.user_aggregator_params()
        )
        assembler = pipeline.UserTurnAssembler(
            buffer,
            persist_client_turn=persist_turn,
        )
        worker = PipelineWorker(
            Pipeline(
                [
                    vad,
                    _VADTrace(),
                    pipeline._HeldTurnVADGate(),  # pyright: ignore[reportPrivateUsage]
                    stt,
                    _STTTrace(),
                    relay,
                    aggregator,
                    assembler,
                    _Sink(),
                ]
            ),
            enable_rtvi=False,
        )
        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(worker)
        running = asyncio.create_task(runner.run())
        try:
            held = lease.acquire_for_replay(provenance=provenance)
            await worker.queue_frames([held, *frames])
            await asyncio.wait_for(persisted.wait(), timeout=5.0)
        finally:
            await worker.queue_frame(EndFrame())
            await running
            lease.close()
            pipeline._no_longer_with_the_model(turn_id)  # pyright: ignore[reportPrivateUsage]
            active_model_trace = None
        assert release_at is not None
        return (
            [(name, position - release_at) for name, position in vad_transitions],
            stt.segments,
            transcript_identities,
            persisted_turns,
            model_trace,
            turn_boundaries,
        )

    legacy = asyncio.run(observe(replay_frames(coalesced=False)))
    coalesced = asyncio.run(observe(replay_frames(coalesced=True)))

    assert coalesced == legacy
    transitions, segments, identities, persisted_turns, model_trace, boundaries = (
        coalesced
    )
    if not whole_turn_chunk:
        assert transitions, "the real Silero path emitted no speech transitions"
    assert segments == [_pcm(0.4, 0) + pcm]
    assert identities == [(turn_id, provenance)]
    assert persisted_turns == [(_pcm(0.4, 0) + pcm, turn_id)]
    assert model_trace, "the smart-turn model received no endpoint prediction"
    assert boundaries, "the pipeline emitted no turn-boundary frames"


@pytest.mark.parametrize(
    "value",
    [
        pytest.param(None, id="not a string"),
        pytest.param(123, id="not a string, a number"),
        pytest.param("not base64 !!!", id="not valid base64"),
        pytest.param("", id="empty"),
        pytest.param(
            base64.b64encode(b"\x00").decode(), id="odd-length (truncated) PCM16"
        ),
    ],
)
def test_a_malformed_chunk_is_rejected_not_replayed_as_noise(value: object) -> None:
    """Anything that is not clean PCM16 base64 decodes to None and is dropped."""
    assert _decode_pcm_chunk(value) is None


def test_a_clean_chunk_decodes_to_its_bytes() -> None:
    """The happy path the rejections are defined against."""
    pcm = _pcm(0.1, 1234)
    assert _decode_pcm_chunk(base64.b64encode(pcm).decode()) == pcm


def test_a_replayed_turn_reports_its_payload(monkeypatch: pytest.MonkeyPatch) -> None:
    """The next no-decode red must name itself: what replayed, and how loud."""
    calls: list[tuple[str, dict[str, object]]] = []

    def record(name: str, **kwargs: object) -> None:
        calls.append((name, kwargs))

    monkeypatch.setattr(pipeline, "emit_event", record)
    buffer = HeldTurnBuffer()
    buffer.begin()
    buffer.add_chunk(_pcm(0.2, 3000))
    buffer.add_chunk(_pcm(0.1, 0))

    assert buffer.end() != []

    replayed = [kw for name, kw in calls if name == "voice.held_turn_replayed"]
    assert len(replayed) == 1
    payload = replayed[0]
    assert payload["held_bytes"] == int(0.3 * _RATE * 2)
    seconds = payload["audio_seconds"]
    assert isinstance(seconds, float)
    assert abs(seconds - 0.3) < 1e-6
    assert payload["peak_abs"] == 3000
    profile = payload["rms_profile"]
    assert isinstance(profile, str)
    assert len(profile.split(",")) == 40
    # First two thirds carry the speech level, the trailing third flat silence —
    # the shape is recoverable without the recording.
    buckets = [int(v) for v in profile.split(",")]
    # 0.3 s over 40 buckets = 7.5 ms each; 0.2 s of speech fills 26 whole
    # buckets, straddles one, and leaves 13 silent.
    assert all(v == 3000 for v in buckets[:26])
    assert all(v == 0 for v in buckets[27:])


def test_the_pipeline_edge_says_what_replay_it_forwarded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The gate between transport and VAD says what replay payload crossed it."""
    calls: list[tuple[str, dict[str, object]]] = []

    def record(name: str, **kwargs: object) -> None:
        calls.append((name, kwargs))

    monkeypatch.setattr(pipeline, "emit_event", record)

    probe = pipeline.InputAudioProbe()
    captured: list[Frame] = []

    async def capture(frame: Frame, direction: object = None) -> None:
        del direction
        captured.append(frame)

    probe.push_frame = capture

    async def run() -> None:
        buffer = HeldTurnBuffer()
        buffer.begin()
        buffer.add_chunk(_pcm(0.3, 3000))
        buffer.add_chunk(_pcm(0.1, 0))
        for frame in buffer.end(client_turn_id="turn-1"):
            await probe.process_frame(frame, _DOWN)

    _run(run())

    witnesses = [kw for name, kw in calls if name == "voice.replay_at_vad_threshold"]
    assert len(witnesses) == 1
    seen = witnesses[0]["audio_seconds"]
    assert isinstance(seen, float)
    assert abs(seen - 0.4) < 1e-6
    assert witnesses[0]["peak_abs"] == 3000
    captured_types = [type(f).__name__ for f in captured]
    assert captured_types.count("_ReleaseAudioFrame") == 1


def test_vad_verdict_analyzer_reports_speaking_then_quiet(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The analyzer names when it reached SPEAKING and when it came back."""
    calls: list[tuple[str, dict[str, object]]] = []

    def record(name: str, **kwargs: object) -> None:
        calls.append((name, kwargs))

    monkeypatch.setattr(pipeline, "emit_event", record)

    import wave

    import numpy as _np

    with wave.open("tests/data/audio/one_sentence_16k.wav") as wav:
        pcm = _np.frombuffer(wav.readframes(wav.getnframes()), dtype=_np.int16)

    class _VerdictAnalyzer(Protocol):
        def set_sample_rate(self, rate: int) -> None: ...
        async def analyze_audio(self, buffer: bytes) -> object: ...
        def snapshot(self) -> tuple[str, int, float]: ...

    analyzer = cast(
        "_VerdictAnalyzer",
        cast(Callable[..., object], _pipeline_private("_VerdictVADAnalyzer"))(
            params=VADParams()
        ),
    )
    analyzer.set_sample_rate(_RATE)

    async def run() -> None:
        for i in range(0, len(pcm) - 320 + 1, 320):
            await analyzer.analyze_audio(pcm[i : i + 320].tobytes())
        for _ in range(100):
            await analyzer.analyze_audio(b"\x00" * 640)

    _run(run())

    outcomes = [kw["outcome"] for name, kw in calls if name == "voice.vad_verdict"]
    assert "speaking" in outcomes
    assert "quiet" in outcomes
    verdict, call_count, heard_seconds = analyzer.snapshot()
    assert verdict == "quiet"
    assert call_count > 0
    # Wav is 3.4 s + 2 s of test silence tail; the witness must track the
    # actual bytes, not invent them (frame-truncation residue tolerated <75ms).
    assert abs(heard_seconds - (len(pcm) + 100 * 320) / _RATE) < 0.05


def test_a_dump_flag_writes_the_replay_payload_as_wav(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    wait_until: _WaitUntil,
) -> None:
    """The dump is exact and its safe name identifies the client turn."""
    monkeypatch.setenv("THERAPY_DUMP_HELD_TURNS", str(tmp_path))
    monkeypatch.setattr(pipeline.time, "monotonic_ns", lambda: 41)
    buffer = HeldTurnBuffer()
    buffer.begin()
    expected = _pcm(0.2, 3000) + _pcm(0.1, 0)
    buffer.add_chunk(_pcm(0.2, 3000))
    buffer.add_chunk(_pcm(0.1, 0))
    client_turn_id = "../../owner/turn?one"

    assert buffer.end(client_turn_id=client_turn_id) != []

    token = hashlib.sha256(client_turn_id.encode("utf-8")).hexdigest()
    wait_until(lambda: len(list(tmp_path.glob(f"held-{token}-*.wav"))) == 1)
    written = list(tmp_path.glob(f"held-{token}-*.wav"))
    assert len(written) == 1
    assert written[0].name == f"held-{token}-41.wav"
    assert written[0].parent == tmp_path
    assert client_turn_id not in written[0].name
    with wave.open(str(written[0]), "rb") as out:
        assert out.getnchannels() == 1
        assert out.getsampwidth() == 2
        assert out.getframerate() == _RATE
        assert out.readframes(out.getnframes()) == expected


def test_dump_names_correlate_distinct_turn_ids_without_clock_collisions(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    wait_until: _WaitUntil,
) -> None:
    """Distinct turn IDs remain distinguishable at one monotonic timestamp."""
    monkeypatch.setenv("THERAPY_DUMP_HELD_TURNS", str(tmp_path))
    monkeypatch.setattr(pipeline.time, "monotonic_ns", lambda: 42)

    for client_turn_id in ("turn-a", "turn-b"):
        buffer = HeldTurnBuffer()
        buffer.begin()
        buffer.add_chunk(_pcm(0.1, 1000))
        assert buffer.end(client_turn_id=client_turn_id) != []

    expected_names = {
        f"held-{hashlib.sha256(turn_id.encode('utf-8')).hexdigest()}-42.wav"
        for turn_id in ("turn-a", "turn-b")
    }
    wait_until(
        lambda: (
            len(list(tmp_path.glob("*.wav"))) == 2 and not any(tmp_path.glob(".*.part"))
        )
    )
    assert {path.name for path in tmp_path.iterdir()} == expected_names


def test_dump_names_remain_unique_for_a_replayed_turn_at_one_clock_tick(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    wait_until: _WaitUntil,
) -> None:
    """A duplicate turn cannot overwrite or break an earlier dump."""
    monkeypatch.setenv("THERAPY_DUMP_HELD_TURNS", str(tmp_path))
    monkeypatch.setattr(pipeline.time, "monotonic_ns", lambda: 43)
    client_turn_id = "same-turn"

    for _ in range(2):
        buffer = HeldTurnBuffer()
        buffer.begin()
        buffer.add_chunk(_pcm(0.1, 1000))
        assert buffer.end(client_turn_id=client_turn_id) != []

    token = hashlib.sha256(client_turn_id.encode("utf-8")).hexdigest()
    wait_until(
        lambda: (
            len(list(tmp_path.glob("*.wav"))) == 2 and not any(tmp_path.glob(".*.part"))
        )
    )
    assert {path.name for path in tmp_path.iterdir()} == {
        f"held-{token}-43.wav",
        f"held-{token}-43-1.wav",
    }


def test_a_failed_diagnostic_dump_does_not_interrupt_replay(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    wait_until: _WaitUntil,
) -> None:
    """Diagnostic I/O failure is reported without changing turn delivery."""
    not_a_directory = tmp_path / "occupied"
    not_a_directory.write_text("keep", encoding="utf-8")
    monkeypatch.setenv("THERAPY_DUMP_HELD_TURNS", str(not_a_directory))
    buffer = HeldTurnBuffer()
    buffer.begin()
    expected = _pcm(0.1, 1000)
    buffer.add_chunk(expected)

    frames = buffer.end(client_turn_id="turn-still-replays")

    wait_until(lambda: "held-turn diagnostic dump failed" in caplog.text)
    assert frames
    assert any(getattr(frame, "audio", None) == expected for frame in frames)
    assert "held-turn diagnostic dump failed" in caplog.text
    assert not_a_directory.read_text(encoding="utf-8") == "keep"


def test_a_partial_diagnostic_dump_is_removed_without_interrupting_replay(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    wait_until: _WaitUntil,
) -> None:
    """A failure after temp creation leaves no artifact and cannot block replay."""

    def fail_after_creation(*_args: object, **_kwargs: object) -> object:
        raise OSError("write denied")

    monkeypatch.setenv("THERAPY_DUMP_HELD_TURNS", str(tmp_path))
    monkeypatch.setattr(wave, "open", fail_after_creation)
    buffer = HeldTurnBuffer()
    buffer.begin()
    expected = _pcm(0.1, 1200)
    buffer.add_chunk(expected)

    frames = buffer.end(client_turn_id="turn-partial")

    wait_until(lambda: "held-turn diagnostic dump failed" in caplog.text)
    assert frames
    assert any(getattr(frame, "audio", None) == expected for frame in frames)
    assert list(tmp_path.iterdir()) == []
