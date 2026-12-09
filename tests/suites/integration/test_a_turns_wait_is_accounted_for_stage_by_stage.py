"""Every second between a finished sentence and an answer belongs to a stage.

`therapy_turn_ttfa_seconds` says how long the owner waited. Until now almost
nothing said what they waited *for*: the stage histogram was filled from
Pipecat's per-processor timings, which carry no turn identity and name a stage
by matching a third-party class name, so most of a twenty-second wait was
attributed to nothing at all — and a stage that reports nothing looks, on a
dashboard, exactly like a stage that was never wired up.

`TurnClock` replaces that with landmarks this app stamps itself. One cursor
moves forward through the turn and each landmark reports the whole distance
from the last one, which is what makes the stages a partition rather than a
sample: they add up to the wait, with nothing between them and nothing counted
twice.

These pin each landmark to the place in the pipeline that owns it, the two
paths out of the boundary drain that do no work but still cost the owner time,
and the three properties whose absence is silent — no negative interval, no
absurd one, and no turn bleeding into the next.

The same landmarks are published as one trace per finished turn, and the last
pins here are on that: a histogram says how long a stage usually takes, but the
question asked of a bad turn is which part of *that* turn was slow, and only a
trace of it answers. The partition is therefore asserted a second time on the
published timestamps, since a shape that is a partition in the histogram and
overlapping spans in the trace store is worse than no trace at all.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, cast, get_args

import numpy as np
import pytest
from numpy.typing import NDArray
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)

from tests.utils.otel import tracing_enabled
from tests.utils.type_contracts import MetricCall

if TYPE_CHECKING:
    from faster_whisper import WhisperModel


from pipecat.frames.frames import (
    CancelFrame,
    Frame,
    LLMContextFrame,
    LLMTextFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    UserStoppedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import (
    FrameDirection,
    FrameProcessor,
)

from therapy.dialogue.language_choice import ReplyLanguage
from therapy.dialogue.modality import ReplyModality
from therapy.integrations.pipecat import pipeline
from therapy.integrations.pipecat.pipeline import (
    BotTextRelay,
    MultilingualWhisperSTTService,
    TTFAMonitor,
    TurnClock,
    TurnRelay,
    TurnStage,
    TurnStateRelay,
    UserTurnAssembler,
    UserTurnBuffer,
)

pytestmark = pytest.mark.integration

#: The instrument every one of these reads. Named once so a rename fails here
#: loudly rather than by quietly matching nothing.
STAGE_DURATION = "therapy_turn_stage_duration_seconds"

#: Long enough that an interval containing it is unmistakable from one that
#: does not, and short enough to spend on every turn boundary in the suite.
#: Asserted against rather than against two monotonic readings being distinct:
#: under a container's clock two calls either side of instant work really can
#: return the same reading.
A_NOTICEABLE_PAUSE_S = 0.05


def stages(calls: list[MetricCall]) -> list[dict[str, str]]:
    """Just the stage observations, as the exact label dicts they carried."""
    return [attributes for name, _, attributes in calls if name == STAGE_DURATION]


def durations(calls: list[MetricCall]) -> list[float]:
    """Just the stage observations' values."""
    return [float(value) for name, value, _ in calls if name == STAGE_DURATION]


def observations(calls: list[MetricCall]) -> list[tuple[str, str, float]]:
    """Every stage observation as `(stage, outcome, seconds)`, in ONE snapshot.

    `stages` and `durations` each walk the list themselves, so a test that
    calls both describes two different instants. The list they walk is appended
    to by a process-global patch of `record_metric`, which reaches every
    producer alive in the process — including one an earlier test left running.
    An observation arriving between the two walks is therefore visible to the
    second assertion and invisible to the first, which is indistinguishable in
    the output from the app having emitted it. Taking the snapshot once removes
    that reading, and carrying the labels alongside the value is what lets a
    failure name which stage it is complaining about.
    """
    return [
        (str(attributes["stage"]), str(attributes["outcome"]), float(value))
        for name, value, attributes in calls
        if name == STAGE_DURATION
    ]


def swallow(processor: FrameProcessor, monkeypatch: pytest.MonkeyPatch) -> list[Frame]:
    """Collect what the processor pushes instead of pushing it at a pipeline."""
    pushed: list[Frame] = []

    async def capture(
        frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM
    ) -> None:
        del direction
        pushed.append(frame)

    monkeypatch.setattr(processor, "push_frame", capture)
    return pushed


class _ScriptedClock:
    """Stands in for `time` inside the pipeline module, reading a fixed script.

    Substituted for the MODULE rather than for `time.monotonic` itself, because
    the global one is read by pytest, by asyncio and by anything else awake in
    this process: scripting it would hand this test's readings to whoever asked
    first and leave the arithmetic below describing a run that never happened.

    A read past the end of the script repeats the last value instead of raising,
    so a miscount shows up as a wrong number in an assertion rather than as an
    exception from somewhere unrelated. `taken` is asserted on for that reason —
    the script is only a valid instrument if it was consumed exactly as written.
    """

    def __init__(self, readings: list[float]) -> None:
        self._readings = readings
        self.taken = 0

    def monotonic(self) -> float:
        reading = self._readings[min(self.taken, len(self._readings) - 1)]
        self.taken += 1
        return reading

    def time_ns(self) -> int:
        # A fixed anchor: nothing here reads the wall clock for a duration.
        return 1_700_000_000_000_000_000


def _a_scripted_clock(
    monkeypatch: pytest.MonkeyPatch, readings: list[float]
) -> _ScriptedClock:
    """Hand the pipeline a clock that reads `readings` in order, and nothing else.

    Every stage whose two readings straddle a thread hop — `stt` around the
    decode, `persist_user` around the drain — measures across a reschedule of
    the event loop onto another vCPU, and this guest is offered `tsc` read
    per-vCPU with neither `tsc_reliable` nor `tsc_adjust`. Measured in this
    container at **831 backward pairs in 20 000 hops (4.2%), worst step
    -4.32 ms**, against **0 in 20 000** for the same reading pair with no hop
    between them. `TurnClock.mark` refuses a reading that comes back behind its
    cursor, so the stage is dropped from the duration histogram, and a test
    asserting a stage partition off that clock is describing this platform's
    timekeeping rather than the behaviour it names — one run in three, on
    whichever test the coin happened to land on. That is why those reds moved
    between nodes, passed in isolation, and clustered under load.

    Scripting removes the platform from the path and weakens nothing: the
    refusal behaviour has its own test, with the backward step written into the
    script rather than waited for — see
    `test_a_stage_whose_clock_ran_backwards_is_refused_and_counted`.

    Only the tests that cross a hop take one. The frame-processor tests below
    keep the real clock deliberately: the control arm above puts them at 0 in
    20 000, and if one of them ever reds this way it is that measurement that
    has been falsified, which is worth being told.
    """
    scripted = _ScriptedClock(readings)
    monkeypatch.setattr(pipeline, "time", scripted)
    return scripted


# --------------------------------------------------------------------------
# The recogniser: the endpointing wait, and the decode itself.
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class _Segment:
    """One faster-whisper segment. Defaults describe confident, ordinary speech."""

    text: str
    no_speech_prob: float = 0.05
    avg_logprob: float = -0.1
    compression_ratio: float = 1.0


@dataclass(frozen=True)
class _TranscriptionInfo:
    language: str | None
    language_probability: float


class _FakeWhisper:
    """Returns a fixed decode; `transcribe` stays lazy-compatible."""

    def __init__(self, segments: list[_Segment], info: _TranscriptionInfo) -> None:
        self._segments = segments
        self._info = info

    def transcribe(
        self,
        audio: NDArray[np.float32],
        *,
        language: str | None,
        condition_on_previous_text: bool,
        beam_size: int,
        best_of: int,
    ) -> tuple[list[_Segment], _TranscriptionInfo]:
        del audio, language, condition_on_previous_text, beam_size
        return self._segments, self._info


class _WhisperLoader(Protocol):
    def __call__(self, service: MultilingualWhisperSTTService) -> None: ...


def _recogniser(
    monkeypatch: pytest.MonkeyPatch,
    clock: TurnClock,
    segments: list[_Segment],
    language: str = "en",
    probability: float = 0.95,
) -> MultilingualWhisperSTTService:
    """A service whose decode is fixed, wired to the turn clock under test."""
    fake = _FakeWhisper(segments, _TranscriptionInfo(language, probability))

    def fake_load(service: MultilingualWhisperSTTService) -> None:
        monkeypatch.setattr(service, "_model", cast("WhisperModel", fake))

    monkeypatch.setattr(
        MultilingualWhisperSTTService, "_load", cast(_WhisperLoader, fake_load)
    )
    return MultilingualWhisperSTTService(clock=clock)


def _decode_one_utterance(service: MultilingualWhisperSTTService) -> None:
    """Run one utterance through the real `run_stt`, discarding its frames."""
    audio = np.full(1_600, 500, dtype=np.int16).tobytes()

    async def drive() -> None:
        async for _ in service.run_stt(audio):
            pass

    asyncio.run(drive())


def test_the_wait_before_the_decode_and_the_decode_are_two_named_stages(
    monkeypatch: pytest.MonkeyPatch, metric_calls: list[MetricCall]
) -> None:
    """A pin: `endpoint` is what endpointing cost, `stt` is the decode itself.

    Both come from the recogniser, and in that order: the turn's clock opens
    when the detector calls the speech over, and the first thing anyone waits
    through is getting from there into the model.
    """
    # The decode is a thread hop, so `stt` is measured across it — see
    # `_a_scripted_clock`. Unscripted, this assertion reds as `stt` going
    # missing, which says nothing about the partition it is here to pin.
    scripted = _a_scripted_clock(monkeypatch, [100.0, 100.01, 100.02])

    clock = TurnClock()
    service = _recogniser(monkeypatch, clock, [_Segment("I have been thinking.")])
    clock.start()

    _decode_one_utterance(service)

    assert scripted.taken == 3, (
        "one reading opens the turn and one closes each of the two stages; "
        f"reads taken: {scripted.taken}"
    )

    observed = observations(metric_calls)

    assert [(stage, outcome) for stage, outcome, _ in observed] == [
        ("endpoint", "success"),
        ("stt", "success"),
    ], f"stage observations: {observed!r}"
    # `not (seconds >= 0.0)` rather than `seconds < 0.0`, because a non-finite
    # reading is the other way this invariant breaks and `<` would pass it.
    # Enumerated rather than folded through `all`, so the red says which stage
    # and what value: the sign and the magnitude are the whole diagnosis, and a
    # bare `all(...)` red spent a twelve-minute suite run to buy a boolean.
    backwards = [entry for entry in observed if not entry[2] >= 0.0]
    assert backwards == [], (
        f"every stage is a forward interval; these are not: {backwards!r} "
        f"(all observations: {observed!r})"
    )


def test_a_second_decode_of_the_same_audio_is_still_the_recogniser(
    monkeypatch: pytest.MonkeyPatch, metric_calls: list[MetricCall]
) -> None:
    """A pin: the retry is more `stt`, not a stage that vanishes.

    An unsupported detection whose decode died in the plausibility filter is
    re-decoded anchored to the conversation. That is a second full pass over
    the same audio; charging it to whatever stage happens to end next would
    hide the most expensive thing the recogniser ever does.
    """
    # Two hops, so two exposed stages — see `_a_scripted_clock`.
    scripted = _a_scripted_clock(monkeypatch, [100.0, 100.01, 100.02, 100.03])

    clock = TurnClock()
    # Nothing survives the filter, so the text is empty and the detection —
    # Korean, the hallucination signature — is what triggers the re-decode.
    # Both measures are degenerate together because that is what the filter
    # actually asks: a high no-speech score alone is ordinary speech going
    # quiet, and on its own the decode would be kept and never re-run.
    service = _recogniser(
        monkeypatch,
        clock,
        [_Segment("....", no_speech_prob=0.99, avg_logprob=-1.9)],
        language="ko",
    )
    clock.start()

    _decode_one_utterance(service)

    # Three of these are the landmarks below; the fourth is what makes the
    # second decode a second decode. Three reads would mean the re-decode never
    # ran and the assertion below was about to pass for the wrong reason.
    assert scripted.taken == 4, (
        f"one read opens the turn and one closes each landmark; got {scripted.taken}"
    )

    assert stages(metric_calls) == [
        {"stage": "endpoint", "outcome": "success"},
        {"stage": "stt", "outcome": "success"},
        {"stage": "stt", "outcome": "success"},
    ]


def test_the_recogniser_opens_the_turn_when_the_speech_is_called_over(
    monkeypatch: pytest.MonkeyPatch, metric_calls: list[MetricCall]
) -> None:
    """A pin: the detector's verdict opens the turn, and nothing else can.

    The turn cannot be opened where the wait is read. The TTFA monitor sits
    past TTS, and the frame it opens on — the aggregator's own turn-stop —
    fires only once a finalized transcript exists, which is *after* the decode.
    A clock opened there would leave `endpoint`, `stt` and `context` marking
    against a turn that had not started yet: three of eight stages producing
    nothing, indistinguishable from three that were never wired up.

    So the recogniser opens it, on the frame that triggers the decode, before
    the call that runs it. Without that frame nothing is measured at all.
    """
    # Seven readings: the first decode takes two and they are thrown away with
    # the landmarks that asked for them, since no turn is open to measure
    # against. The end of speech then opens one, its decode's ingress hold is
    # taken and discharged with two more, and the second decode closes its two
    # stages. See `_a_scripted_clock` for why they are scripted at all.
    scripted = _a_scripted_clock(
        monkeypatch, [100.0, 100.01, 100.02, 100.03, 100.04, 100.05, 100.06]
    )

    clock = TurnClock()
    service = _recogniser(monkeypatch, clock, [_Segment("I have been thinking.")])
    swallow(service, monkeypatch)

    _decode_one_utterance(service)
    measured_without_an_end_of_speech = stages(metric_calls)

    # The same frame opens the turn and runs the decode, in that order.
    asyncio.run(
        service.process_frame(VADUserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    )

    # Two of the seven belong to landmarks that measured nothing, which is the
    # claim: the reading is taken and discarded, not skipped.
    assert scripted.taken == 7, (
        "two landmarks before the turn opens, then the turn, its decode's ingress"
        f" hold taken and discharged, and its two landmarks; got {scripted.taken}"
    )

    assert measured_without_an_end_of_speech == []
    assert stages(metric_calls) == [
        {"stage": "endpoint", "outcome": "success"},
        {"stage": "stt", "outcome": "success"},
    ]


# --------------------------------------------------------------------------
# The frame path: the memory lookup, and the boundary drain.
# --------------------------------------------------------------------------


def _spoken_words(text: str = "I have been thinking about it.") -> TranscriptionFrame:
    return TranscriptionFrame(user_id="", text=text, timestamp="")


def test_the_memory_lookup_on_the_frame_path_is_the_context_stage(
    monkeypatch: pytest.MonkeyPatch, metric_calls: list[MetricCall]
) -> None:
    """A pin: the lookup between the words and the model is named `context`."""
    clock = TurnClock()

    async def slow_lookup(text: str) -> str | None:
        del text
        await asyncio.sleep(0.02)
        return "what we talked about before"

    relay = TurnRelay(ReplyModality(), ReplyLanguage(), slow_lookup, clock=clock)
    swallow(relay, monkeypatch)
    clock.start()

    asyncio.run(relay.process_frame(_spoken_words(), FrameDirection.DOWNSTREAM))

    assert stages(metric_calls) == [{"stage": "context", "outcome": "success"}]
    assert durations(metric_calls)[0] >= 0.02


def test_a_turn_with_no_lookup_to_do_still_reports_the_context_stage(
    monkeypatch: pytest.MonkeyPatch, metric_calls: list[MetricCall]
) -> None:
    """A pin: no work is `incomplete`, not silence.

    A stage that reports only when it had something to do is indistinguishable
    on a dashboard from one nobody ever wired up — the exact failure this whole
    clock exists to stop happening again.
    """
    clock = TurnClock()
    relay = TurnRelay(ReplyModality(), ReplyLanguage(), None, clock=clock)
    swallow(relay, monkeypatch)
    clock.start()

    asyncio.run(relay.process_frame(_spoken_words(), FrameDirection.DOWNSTREAM))

    assert stages(metric_calls) == [{"stage": "context", "outcome": "incomplete"}]


def _assembler(buffer: UserTurnBuffer, clock: TurnClock) -> UserTurnAssembler:
    stored: list[tuple[str, str]] = []

    def persist(audio: bytes, text: str, language: str) -> None:
        del audio
        stored.append((text, language))

    return UserTurnAssembler(buffer, persist=persist, clock=clock)


def _drain_at_the_turn_boundary(assembler: UserTurnAssembler) -> None:
    """Send the frame the aggregator sends when the whole message is in."""

    async def drive() -> None:
        await assembler.process_frame(
            LLMContextFrame(context=LLMContext()), FrameDirection.DOWNSTREAM
        )

    asyncio.run(drive())


def test_a_stored_turn_reports_the_drain_that_stored_it(
    monkeypatch: pytest.MonkeyPatch, metric_calls: list[MetricCall]
) -> None:
    """A pin: showing, storing and confirming the turn is one named stage."""
    # The drain persists off the loop, so `persist_user` is measured across a
    # thread hop — see `_a_scripted_clock`.
    scripted = _a_scripted_clock(monkeypatch, [100.0, 100.01])

    clock = TurnClock()
    buffer = UserTurnBuffer()
    buffer.add_text("I have been thinking about it.", "en")
    buffer.add_audio(b"\0" * 32)
    assembler = _assembler(buffer, clock)
    swallow(assembler, monkeypatch)
    clock.start()

    _drain_at_the_turn_boundary(assembler)

    assert scripted.taken == 2, (
        f"the turn opens once and the boundary marks once; got {scripted.taken}"
    )
    assert stages(metric_calls) == [{"stage": "persist_user", "outcome": "success"}]


def test_a_boundary_that_drains_nothing_still_reports_what_it_cost(
    monkeypatch: pytest.MonkeyPatch, metric_calls: list[MetricCall]
) -> None:
    """A pin: the early return out of the drain is `incomplete`, not silence."""
    scripted = _a_scripted_clock(monkeypatch, [100.0, 100.01])

    clock = TurnClock()
    assembler = _assembler(UserTurnBuffer(), clock)
    swallow(assembler, monkeypatch)
    clock.start()

    _drain_at_the_turn_boundary(assembler)

    assert scripted.taken == 2, (
        f"the turn opens once and the boundary marks once; got {scripted.taken}"
    )
    assert stages(metric_calls) == [{"stage": "persist_user", "outcome": "incomplete"}]


def test_a_turn_the_recogniser_made_nothing_of_still_reports_its_drain(
    monkeypatch: pytest.MonkeyPatch, metric_calls: list[MetricCall]
) -> None:
    """A pin: a refused turn is `rejected` — it still took the owner's time."""
    scripted = _a_scripted_clock(monkeypatch, [100.0, 100.01])

    clock = TurnClock()
    buffer = UserTurnBuffer()
    # Held by a client turn id, so the drain happens and finds no words.
    buffer.align_client_turn("turn-1")
    assembler = _assembler(buffer, clock)
    swallow(assembler, monkeypatch)
    clock.start()

    _drain_at_the_turn_boundary(assembler)

    assert scripted.taken == 2, (
        f"the turn opens once and the boundary marks once; got {scripted.taken}"
    )
    assert stages(metric_calls) == [{"stage": "persist_user", "outcome": "rejected"}]


def test_a_drain_that_raises_says_so_rather_than_saying_nothing(
    monkeypatch: pytest.MonkeyPatch, metric_calls: list[MetricCall]
) -> None:
    """A pin: a stage that ends in an error reports the error, and re-raises."""
    scripted = _a_scripted_clock(monkeypatch, [100.0, 100.01])

    clock = TurnClock()
    buffer = UserTurnBuffer()
    buffer.add_text("I have been thinking about it.", "en")

    def refuse(audio: bytes, text: str, language: str) -> None:
        del audio, text, language
        raise RuntimeError("private-persist-canary")

    assembler = UserTurnAssembler(buffer, persist=refuse, clock=clock)
    swallow(assembler, monkeypatch)
    clock.start()

    with pytest.raises(RuntimeError, match="private-persist-canary"):
        _drain_at_the_turn_boundary(assembler)

    assert scripted.taken == 2, (
        f"the turn opens once and the boundary marks once; got {scripted.taken}"
    )
    assert stages(metric_calls) == [{"stage": "persist_user", "outcome": "error"}]
    assert "private-persist-canary" not in repr(metric_calls)


# --------------------------------------------------------------------------
# The reply: the model's first word, the hold after it, and the audio.
# --------------------------------------------------------------------------


def test_the_models_first_word_and_the_hold_after_it_are_separate_stages(
    monkeypatch: pytest.MonkeyPatch, metric_calls: list[MetricCall]
) -> None:
    """A pin: waiting for the model and waiting for a whole sentence are not one thing.

    The relay holds the reply back until there is a finished sentence to read
    the language off. That hold is this app's own choice and is paid by the
    owner on every turn, so it is charged to `reply_gate` rather than folded
    into the model's own time to first word.
    """
    clock = TurnClock()
    relay = BotTextRelay(lambda: "en", lambda: "voice", clock=clock)
    swallow(relay, monkeypatch)
    clock.start()

    async def a_reply_arriving_in_pieces() -> None:
        # Too short to judge: the hold is still on.
        await relay.process_frame(
            LLMTextFrame("That sounds"), FrameDirection.DOWNSTREAM
        )
        await asyncio.sleep(0.02)
        await relay.process_frame(
            LLMTextFrame(" like a hard week to sit through."),
            FrameDirection.DOWNSTREAM,
        )

    asyncio.run(a_reply_arriving_in_pieces())

    assert stages(metric_calls) == [
        {"stage": "llm", "outcome": "success"},
        {"stage": "reply_gate", "outcome": "success"},
    ]
    assert durations(metric_calls)[1] >= 0.02


def test_only_the_first_word_of_a_reply_is_the_model_stage(
    monkeypatch: pytest.MonkeyPatch, metric_calls: list[MetricCall]
) -> None:
    """A pin: `llm` is the wait for the model to start, not one mark per token."""
    clock = TurnClock()
    relay = BotTextRelay(lambda: "en", lambda: "voice", clock=clock)
    swallow(relay, monkeypatch)
    clock.start()

    async def a_reply_arriving_in_pieces() -> None:
        for piece in ("That", " sounds", " like", " a hard week to sit through."):
            await relay.process_frame(LLMTextFrame(piece), FrameDirection.DOWNSTREAM)

    asyncio.run(a_reply_arriving_in_pieces())

    assert [attributes["stage"] for attributes in stages(metric_calls)].count(
        "llm"
    ) == 1


def test_the_first_audio_and_its_last_hop_close_the_turn(
    monkeypatch: pytest.MonkeyPatch, metric_calls: list[MetricCall]
) -> None:
    """A pin: synthesis is `tts`, and the hop to the peer is `output`.

    The whole reply is many audio frames; only the first one is the turn
    ending. The rest must not read as eight more turns' worth of stages.
    """
    clock = TurnClock()
    monitor = TTFAMonitor(clock=clock)
    relay = TurnStateRelay("pc-1", clock=clock)
    swallow(monitor, monkeypatch)
    swallow(relay, monkeypatch)
    clock.start()

    async def a_reply_being_spoken() -> None:
        await monitor.process_frame(
            UserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM
        )
        for _ in range(3):
            audio = TTSAudioRawFrame(
                audio=b"\0" * 320, sample_rate=16_000, num_channels=1
            )
            await monitor.process_frame(audio, FrameDirection.DOWNSTREAM)
            await relay.process_frame(audio, FrameDirection.DOWNSTREAM)

    asyncio.run(a_reply_being_spoken())

    assert stages(metric_calls) == [
        {"stage": "tts", "outcome": "success"},
        {"stage": "output", "outcome": "success"},
    ]


# --------------------------------------------------------------------------
# The three properties whose absence is silent.
# --------------------------------------------------------------------------


def test_the_stages_of_a_turn_add_up_to_the_turn(
    monkeypatch: pytest.MonkeyPatch, metric_calls: list[MetricCall]
) -> None:
    """A pin: the stages are a partition of the wait, not a sample of it.

    This is the whole point of owning the landmarks. Borrowed per-processor
    timings could not be added up — they overlapped, skipped the gaps between
    processors, and left most of a twenty-second wait attributed to nothing.
    """
    clock = TurnClock()
    relay = BotTextRelay(lambda: "en", lambda: "voice", clock=clock)
    monitor = TTFAMonitor(clock=clock)
    state = TurnStateRelay("pc-1", clock=clock)
    for processor in (relay, monitor, state):
        swallow(processor, monkeypatch)

    async def one_whole_reply() -> float:
        import time

        started = time.monotonic()
        clock.start()
        await asyncio.sleep(0.01)
        await relay.process_frame(
            LLMTextFrame("That sounds like a hard week to sit through."),
            FrameDirection.DOWNSTREAM,
        )
        await asyncio.sleep(0.01)
        await monitor.process_frame(
            UserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM
        )
        audio = TTSAudioRawFrame(audio=b"\0" * 320, sample_rate=16_000, num_channels=1)
        await monitor.process_frame(audio, FrameDirection.DOWNSTREAM)
        await state.process_frame(audio, FrameDirection.DOWNSTREAM)
        return time.monotonic() - started

    whole = asyncio.run(one_whole_reply())

    assert [attributes["stage"] for attributes in stages(metric_calls)] == [
        "llm",
        "reply_gate",
        "tts",
        "output",
    ]
    accounted = sum(durations(metric_calls))
    assert accounted <= whole
    # Nothing between the landmarks is lost: what the stages do not name is
    # only the sliver before the first one and after the last.
    assert accounted >= whole - 0.02


def test_a_landmark_with_no_turn_behind_it_measures_nothing(
    metric_calls: list[MetricCall],
) -> None:
    """A pin: an out-of-order landmark reports nothing rather than something wrong.

    Each processor runs its own task, so a landmark really can arrive with no
    turn open — after a teardown, or before the first end of speech. Measuring
    it against whatever reading is lying around is how a histogram grows a tail
    nobody can explain.
    """
    clock = TurnClock()

    clock.mark("llm")
    clock.mark("output")

    assert stages(metric_calls) == []


def test_a_turn_nobody_is_waiting_on_does_not_pay_for_the_next_ones_stages(
    monkeypatch: pytest.MonkeyPatch, metric_calls: list[MetricCall]
) -> None:
    """A pin: an abandoned turn's clock stops, rather than running into the next.

    A cut-off turn is the common case, not the exotic one — barge-in, a
    reconnect, a teardown. Left running, its clock would hand the next turn's
    first stage every second of the gap between the two, which is the owner
    thinking rather than the app working.
    """
    clock = TurnClock()
    monitor = TTFAMonitor(clock=clock)
    swallow(monitor, monkeypatch)
    clock.start()

    async def a_turn_that_was_cut_off_then_a_fresh_one() -> None:
        await monitor.process_frame(CancelFrame(), FrameDirection.DOWNSTREAM)
        # Nothing opened a new turn, so nothing downstream may measure one.
        await monitor.process_frame(
            UserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM
        )
        await monitor.process_frame(
            TTSAudioRawFrame(audio=b"\0" * 320, sample_rate=16_000, num_channels=1),
            FrameDirection.DOWNSTREAM,
        )

    asyncio.run(a_turn_that_was_cut_off_then_a_fresh_one())

    assert stages(metric_calls) == []


def test_a_message_split_into_fragments_stays_one_turn(
    monkeypatch: pytest.MonkeyPatch, metric_calls: list[MetricCall]
) -> None:
    """A pin: a paused sentence is one turn, so its clock is not rebased mid-way.

    The detector splits a long message wherever the speaker breathes, and each
    fragment is endpointed and decoded on its own. Re-opening the turn on the
    second fragment would throw away everything the first one waited through.
    """
    # The breath between the fragments is in the SCRIPT, not in a real sleep:
    # the reading the second `start()` takes is placed a whole pause after the
    # first fragment's last one. That is what makes the assertion below
    # discriminating rather than merely satisfied — see the comment on it — and
    # it removes this test's dependence on a clock this container has been
    # measured to run backwards on, which is what reddened it under full-suite
    # load while it passed alone.
    opened, endpoint_at, stt_at = 100.0, 100.01, 100.02
    resumed = stt_at + A_NOTICEABLE_PAUSE_S  # the speaker taking a breath
    scripted = _a_scripted_clock(
        monkeypatch, [opened, endpoint_at, stt_at, resumed, 100.08, 100.09]
    )

    clock = TurnClock()
    service = _recogniser(monkeypatch, clock, [_Segment("I have been thinking.")])

    clock.start()
    _decode_one_utterance(service)
    clock.start()
    _decode_one_utterance(service)

    assert scripted.taken == 6, (
        "one reading per fragment's `start` and one per landmark it passes; "
        f"reads taken: {scripted.taken}"
    )

    assert [attributes["stage"] for attributes in stages(metric_calls)] == [
        "endpoint",
        "stt",
        "endpoint",
        "stt",
    ]
    # The pause is the message's own, and the second fragment's endpointing is
    # what it was spent on. A clock rebased here would have dropped it: the
    # second fragment's endpoint would be measured from `resumed` and come back
    # 0.01 s, so this is the assertion the rebasing bug fails, not one that any
    # implementation letting real time pass would satisfy.
    assert durations(metric_calls)[2] >= A_NOTICEABLE_PAUSE_S


def test_a_new_message_after_the_model_had_the_last_one_opens_a_new_turn(
    monkeypatch: pytest.MonkeyPatch, metric_calls: list[MetricCall]
) -> None:
    """A pin: a turn the model already has cannot swallow the next message.

    The counterpart to the fragment case. Once the drain has handed the turn to
    the model, the next end of speech is a new message however that turn ended
    — including when it ended by going nowhere at all.
    """
    # The owner's silence is in the SCRIPT, not in a real sleep: the reading the
    # second `start()` takes is placed a whole pause after the drain's. Both
    # stages here also straddle a thread hop — see `_a_scripted_clock`.
    drained_at = 100.01
    resumed = drained_at + A_NOTICEABLE_PAUSE_S  # the owner sitting with the answer
    scripted = _a_scripted_clock(
        monkeypatch, [100.0, drained_at, resumed, 100.07, 100.08]
    )

    clock = TurnClock()
    buffer = UserTurnBuffer()
    assembler = _assembler(buffer, clock)
    swallow(assembler, monkeypatch)
    service = _recogniser(monkeypatch, clock, [_Segment("I have been thinking.")])

    clock.start()
    _drain_at_the_turn_boundary(assembler)
    clock.start()
    _decode_one_utterance(service)

    assert scripted.taken == 5, (
        "one read per `start` and one per landmark the two turns pass; "
        f"reads taken: {scripted.taken}"
    )

    assert [attributes["stage"] for attributes in stages(metric_calls)] == [
        "persist_user",
        "endpoint",
        "stt",
    ]
    # The silence between the two messages is the owner's, not the app's, and
    # the new turn's first stage is not charged for it. Scripted, this is the
    # assertion a clock that failed to rebase fails: `endpoint` would be
    # measured from the drain's reading and come back 0.06 s, not 0.01 s.
    assert durations(metric_calls)[1] < A_NOTICEABLE_PAUSE_S


def test_each_pipeline_stamps_only_its_own_turns(
    monkeypatch: pytest.MonkeyPatch, metric_calls: list[MetricCall]
) -> None:
    """A pin: the clock is per pipeline, so concurrent sessions cannot cross.

    Sessions overlap — the old pipeline drains while the replacement is built —
    and one clock shared between them would have each stamping the other's
    landmarks into a histogram nobody could read apart. A processor built
    without one gets its own rather than reaching for a shared default.
    """
    theirs = TurnClock()
    mine = TurnClock()
    monitor_of_theirs = TTFAMonitor(clock=theirs)
    monitor_of_mine = TTFAMonitor(clock=mine)
    unwired = TTFAMonitor()
    for processor in (monitor_of_theirs, monitor_of_mine, unwired):
        swallow(processor, monkeypatch)
    # Only their session has a turn in flight.
    theirs.start()

    async def both_sessions_speak() -> None:
        for monitor in (monitor_of_mine, unwired, monitor_of_theirs):
            await monitor.process_frame(
                UserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM
            )
            await monitor.process_frame(
                TTSAudioRawFrame(audio=b"\0" * 320, sample_rate=16_000, num_channels=1),
                FrameDirection.DOWNSTREAM,
            )

    asyncio.run(both_sessions_speak())

    assert stages(metric_calls) == [{"stage": "tts", "outcome": "success"}]


def test_every_stage_the_clock_can_name_is_one_the_manifest_declares() -> None:
    """A pin: a stage the manifest has not heard of is dropped, silently.

    `record_metric` clamps an undeclared label to "unknown", or drops the whole
    observation where no such bucket exists. Both leave a correctly-wired call
    site producing nothing at all, which is why the two spellings are compared
    here rather than discovered on a dashboard.
    """
    from typing import get_args

    from therapy.observability.metrics import INSTRUMENT_INDEX

    declared = INSTRUMENT_INDEX[STAGE_DURATION].attributes
    assert set(get_args(pipeline.TurnStage)) == set(declared["stage"])
    assert set(get_args(pipeline.StageOutcome)) <= set(declared["outcome"])


# --------------------------------------------------------------------------
# The turn as one trace: what a histogram cannot answer about a single turn.
# --------------------------------------------------------------------------


def _turn_traces(exporter: InMemorySpanExporter) -> list[ReadableSpan]:
    """The roots published for finished turns, in the order they were closed."""
    return [span for span in exporter.get_finished_spans() if span.name == "voice.turn"]


def _stages_under(
    exporter: InMemorySpanExporter, root: ReadableSpan
) -> list[ReadableSpan]:
    """The stage spans hung under `root`, earliest first."""
    identity = root.get_span_context()
    assert identity is not None
    children = [
        span
        for span in exporter.get_finished_spans()
        if span.parent is not None and span.parent.span_id == identity.span_id
    ]
    return sorted(children, key=lambda span: span.start_time or 0)


def _span_extent(span: ReadableSpan) -> tuple[int, int]:
    """A span's `[start, end]`, insisting it has both."""
    assert span.start_time is not None
    assert span.end_time is not None
    return span.start_time, span.end_time


def test_a_finished_turns_stages_are_published_as_one_trace_of_that_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A pin: one root per answered turn, with the stages it passed through under it.

    The histogram cannot be asked about a turn. "This one took forty seconds,
    which part of it?" is a question about a single wait, and an aggregate over
    every wait of that shape is not an answer to it. So the landmarks are also
    published as a trace — and as *one* trace: two unrelated roots, which is
    what independently-opened spans on per-task processors produce, leave the
    question exactly as unanswerable as no trace did.

    The stages are asserted to tile the root here as well as in the histogram.
    A partition that survives being turned into timestamps is the only version
    of it an SRE ever reads.
    """
    clock = TurnClock()
    context_lookup = TurnRelay(ReplyModality(), ReplyLanguage(), None, clock=clock)
    reply = BotTextRelay(lambda: "en", lambda: "voice", clock=clock)
    monitor = TTFAMonitor(clock=clock)
    state = TurnStateRelay("pc-1", clock=clock)
    for processor in (context_lookup, reply, monitor, state):
        swallow(processor, monkeypatch)

    async def one_whole_turn() -> None:
        await context_lookup.process_frame(_spoken_words(), FrameDirection.DOWNSTREAM)
        await reply.process_frame(
            LLMTextFrame("That sounds like a hard week to sit through."),
            FrameDirection.DOWNSTREAM,
        )
        await monitor.process_frame(
            UserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM
        )
        audio = TTSAudioRawFrame(audio=b"\0" * 320, sample_rate=16_000, num_channels=1)
        await monitor.process_frame(audio, FrameDirection.DOWNSTREAM)
        await state.process_frame(audio, FrameDirection.DOWNSTREAM)

    with tracing_enabled() as exporter:
        clock.start()
        asyncio.run(one_whole_turn())
        roots = _turn_traces(exporter)
        assert len(roots) == 1
        root = roots[0]
        # A root, not a child of whatever span happened to be active on the
        # task that closed the turn.
        assert root.parent is None
        assert root.attributes is not None
        assert root.attributes["component"] == "voice"
        assert root.attributes["operation"] == "turn"

        marked = _stages_under(exporter, root)
        assert [span.name for span in marked] == [
            "voice.turn.context",
            "voice.turn.llm",
            "voice.turn.reply_gate",
            "voice.turn.tts",
            "voice.turn.output",
        ]
        assert [(span.attributes or {}).get("stage") for span in marked] == [
            "context",
            "llm",
            "reply_gate",
            "tts",
            "output",
        ]
        # The lookup had nothing to look up, and says so here as it does in the
        # histogram: a stage with no work is still a stage the owner waited on.
        assert [(span.attributes or {}).get("outcome") for span in marked] == [
            "incomplete",
            "success",
            "success",
            "success",
            "success",
        ]

        opened, answered = _span_extent(root)
        extents = [_span_extent(span) for span in marked]
        assert extents[0][0] >= opened
        assert extents[-1][1] <= answered
        # No gap and no overlap: where one stage ends is where the next begins,
        # which is the partition the whole clock exists to keep.
        assert [end for _, end in extents[:-1]] == [start for start, _ in extents[1:]]
        assert all(start <= end for start, end in extents)


def test_a_turn_that_never_reached_an_answer_publishes_no_trace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A pin: only a wait somebody sat through gets a root of its own.

    A cut-off turn — barge-in, a reconnect, a teardown — is let go rather than
    ended, and it is let go without knowing when: the clock's own ceiling is
    two minutes. Publishing one anyway would put a two-minute span in the trace
    store for a turn nobody was waiting on, and there are far more of those
    than there are slow answers to go looking for.
    """
    clock = TurnClock()
    monitor = TTFAMonitor(clock=clock)
    swallow(monitor, monkeypatch)

    async def a_turn_cut_off_before_its_answer() -> None:
        await monitor.process_frame(
            UserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM
        )
        await monitor.process_frame(
            TTSAudioRawFrame(audio=b"\0" * 320, sample_rate=16_000, num_channels=1),
            FrameDirection.DOWNSTREAM,
        )
        await monitor.process_frame(CancelFrame(), FrameDirection.DOWNSTREAM)

    with tracing_enabled() as exporter:
        clock.start()
        asyncio.run(a_turn_cut_off_before_its_answer())

        assert _turn_traces(exporter) == []


# --------------------------------------------------------------------------
# The clock this app reads is not always monotonic. What the turn does about it.
# --------------------------------------------------------------------------

#: What a stage says when it could not be measured at all. Named once, for the
#: same reason `STAGE_DURATION` is.
STAGE_CLOCK_INCOHERENT = "therapy_turn_stage_clock_incoherent_total"


def refusals(calls: list[MetricCall]) -> list[tuple[str, str, float]]:
    """Every refused-reading count as `(stage, outcome, value)`, in ONE snapshot.

    Same single-snapshot discipline as `observations`, and for the same reason.
    """
    return [
        (str(attributes["stage"]), str(attributes["outcome"]), float(value))
        for name, value, attributes in calls
        if name == STAGE_CLOCK_INCOHERENT
    ]


def test_a_stage_whose_clock_ran_backwards_is_refused_and_counted(
    monkeypatch: pytest.MonkeyPatch, metric_calls: list[MetricCall]
) -> None:
    """A pin: an unmeasurable stage is dropped and counted, never published.

    `time.monotonic` is monotonic by the standard and is not on the host this
    runs on — the guest is offered `tsc` as its only clocksource, read per-vCPU
    through the vDSO, with neither `tsc_reliable` nor `tsc_adjust`. Measured in
    this container at 13 backward steps in 177M reads free-running against 0 in
    177M pinned to one vCPU, worst step -1.6 ms, which is larger than most of
    the stages this clock times. It is far too rare to gate on by waiting for
    it, so the reading is scripted and the arithmetic is exact.

    Three claims, and the second is the one that costs something to get right:

    * the refused stage reaches neither the histogram nor the trace;
    * the NEXT stage is not inflated by the refusal. The cursor stays on the
      last trustworthy reading, so `llm` measures the 0.05 s it really took and
      not 0.05 s plus the backward step. Moving the cursor to the bad reading
      would keep the partition summing correctly while charging one stage for
      another's time, which is the mis-attribution this whole class exists to
      end;
    * the loss is countable, so a histogram missing observations cannot look
      complete. `metric_calls` validates against the manifest, so this last
      assertion also proves the counter is declared in `metrics.py` — an
      undeclared name is dropped on the floor by the real recorder.
    """
    opened, endpoint_at, backwards_at, llm_at = 100.0, 100.05, 100.05 - 0.00075, 100.10
    scripted = _a_scripted_clock(
        monkeypatch, [opened, endpoint_at, backwards_at, llm_at]
    )

    clock = TurnClock()
    with tracing_enabled() as exporter:
        clock.start()
        clock.mark("endpoint")
        clock.mark("stt")  # the reading comes back BEHIND the cursor
        clock.mark("llm")

    assert scripted.taken == 4, (
        "the script is only an instrument if it was read exactly as written; "
        f"reads taken: {scripted.taken}"
    )

    observed = observations(metric_calls)
    assert [stage for stage, _, _ in observed] == ["endpoint", "llm"], (
        f"the unmeasurable stage must not be published; observations: {observed!r}"
    )
    # Pre-declared, and the reason this test is not satisfied by a green tick:
    # 0.05 exactly. 0.05075 would mean the cursor moved onto the bad reading and
    # `llm` was charged for `stt`'s missing time.
    assert [round(seconds, 6) for _, _, seconds in observed] == [0.05, 0.05], (
        f"a refused reading must not inflate the next stage; observations: {observed!r}"
    )

    assert refusals(metric_calls) == [("stt", "success", 1.0)], (
        f"the refusal must be counted exactly once; refusals: {refusals(metric_calls)!r}"
    )

    # The trace is the second place a negative interval lands, and a span whose
    # end precedes its start is not a slow stage — it is an unreadable one.
    spans = [
        span
        for span in exporter.get_finished_spans()
        if span.name.startswith("voice.turn.")
    ]
    assert [span.name for span in spans] == [], (
        f"no answer was reached, so no turn trace is due; spans: {[s.name for s in spans]!r}"
    )


def test_a_finished_turns_partition_is_also_written_where_it_can_be_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A pin: the breakdown of the wait reaches the log, not only the trace store.

    The trace is the better instrument and stays the primary one, but it only
    answers to somebody who can reach the collector — and on the host this runs
    on the collector's OTLP ports are not published. So the one question an
    owner's complaint actually raises, "which part of *that* wait was slow",
    was unanswerable from the artifact every other phase of a turn writes to,
    while `voice.negotiate` had carried exactly this field for its own phases
    all along. The `context` stage in particular — the memory lookup, the place
    a turn sits longest — had no line anywhere a reader could get at.

    Every stage is named every time, zeros included, which is the property that
    makes the field readable: a stage that was fast and a stage the turn never
    reached are different findings, and a breakdown that omits both cannot tell
    them apart. Their sum against `duration_ms` is the second reading it
    affords — an unaccounted remainder is time spent *between* the stages,
    which is a different defect from any one of them being slow.
    """
    written: list[tuple[str, dict[str, object]]] = []

    def record(name: str, **fields: object) -> None:
        written.append((name, fields))

    monkeypatch.setattr(pipeline, "emit_event", record)
    # Scripted so the published milliseconds are the ones this test chose. The
    # turn is a message the detector split in two, so `endpoint` and `stt` are
    # each reached twice — and `persist_user` costs nothing, which is the case
    # a breakdown that only reports what was slow would drop on the floor.
    _a_scripted_clock(
        monkeypatch,
        [
            100.0,
            100.01,  # endpoint, first fragment
            100.02,  # stt, first fragment
            100.03,  # endpoint, second fragment
            100.05,  # stt, second fragment
            100.10,  # context: the memory lookup
            100.10,  # persist_user: nothing to do, and it says so
            100.11,  # llm
            100.12,  # reply_gate
            100.13,  # tts
            100.14,  # output
        ],
    )

    clock = TurnClock()
    clock.start()
    for stage in ("endpoint", "stt", "endpoint", "stt"):
        clock.mark(cast("TurnStage", stage))
    for stage in ("context", "persist_user", "llm", "reply_gate", "tts", "output"):
        clock.mark(cast("TurnStage", stage))

    turns = [fields for name, fields in written if name == "voice.turn"]
    assert len(turns) == 1, (
        f"the finished turn wrote {len(turns)} breakdowns, not one: {written!r}"
    )
    turn = turns[0]
    assert turn["component"] == "voice"
    assert turn["operation"] == "turn"

    phase_ms = turn["phase_ms"]
    assert isinstance(phase_ms, str), f"phase_ms went out as {type(phase_ms).__name__}"
    named = [pair.split("=")[0] for pair in phase_ms.split(",")]
    assert named == list(get_args(TurnStage)), (
        f"the breakdown named {named}, not every stage in the order a turn "
        "passes through them — a stage missing here is a stage nobody can ask about"
    )

    spent = {
        pair.split("=")[0]: float(pair.split("=")[1]) for pair in phase_ms.split(",")
    }
    assert spent["context"] == 50.0, (
        f"the memory lookup was published as {spent['context']}ms, not the 50ms it cost"
    )
    # A stage the message reached twice cost the turn both visits. Overwriting
    # would report the second one as the whole of it.
    assert spent["stt"] == 30.0, (
        f"the two decodes of one split message were published as {spent['stt']}ms, "
        "not the 30ms they cost together"
    )
    assert spent["endpoint"] == 20.0, (
        f"the two endpointing waits were published as {spent['endpoint']}ms, not 20ms"
    )
    # The zero is the point: a stage with nothing to do is still a stage the
    # owner waited on, and dropping it makes it indistinguishable from a stage
    # the turn never reached at all.
    assert spent["persist_user"] == 0.0, (
        f"the stage that had nothing to do was published as "
        f"{spent['persist_user']}ms, not as the zero it was"
    )

    duration_ms = turn["duration_ms"]
    assert isinstance(duration_ms, float)
    # The partition tiles the wait: nothing between the stages, nothing twice.
    assert abs(sum(spent.values()) - duration_ms) <= 1.0, (
        f"the stages sum to {sum(spent.values())}ms against a turn of "
        f"{duration_ms}ms — the remainder is time spent between them"
    )
