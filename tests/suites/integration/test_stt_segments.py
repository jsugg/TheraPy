"""A multi-segment decode loses its middle, and says nothing about it.

`_transcribe_utterance` reduces a decode to a string by filtering segments out
and joining the survivors. Whisper splits long speech into many segments, and
`plausible_segment` rejects exactly the ones long-form therapeutic speech
produces: continuation segments score lower than openings, people get quieter
when the subject is hard, and people repeat themselves — which the compression
ratio reads as hallucination. Drop the middle and the owner sees "only the first
and last sentences"; drop all but the tail and they see "only the last phrase".
Both are the reported symptom, and neither leaves a trace: `therapy_stt_empty_total`
fires only when the *whole* decode is empty, so a partial deletion emits no
metric, no log and no span event.

The thresholds are borrowed from Whisper, and the borrowing is the error.
Whisper uses them to decide whether to *re-decode a segment at a higher
temperature*, never to delete it from a transcript it still returns.

Three of these pin the fix. The fourth is the inverse, and it is the reason the
fix could not simply be "keep everything": the empty text a fully-rejected decode
produces is load-bearing downstream, where `genuine_foreign_speech` uses it to
tell a user speaking German from degraded audio hallucinating Korean.
"""

from __future__ import annotations

import asyncio
import threading
import time
import unicodedata
from contextlib import suppress
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, cast

import numpy as np
import pytest
from numpy.typing import NDArray

from tests.utils.otel import tracing_enabled
from tests.utils.type_contracts import MetricCall
from therapy.observability.telemetry import PlaneRoutingSpanProcessor

if TYPE_CHECKING:
    from faster_whisper import WhisperModel
    from opentelemetry.sdk.trace import ReadableSpan


from therapy.integrations.pipecat import pipeline
from therapy.integrations.pipecat.pipeline import (
    DecodedUtterance,
    MultilingualWhisperSTTService,
)

pytestmark = pytest.mark.integration


@dataclass(frozen=True)
class _Segment:
    """One faster-whisper segment. Defaults describe confident, ordinary speech."""

    text: str
    no_speech_prob: float = 0.05
    avg_logprob: float = -0.1
    compression_ratio: float = 1.0


class _RecordingProcessor:
    """One plane's exporter, kept only long enough to read what reached it."""

    def __init__(self) -> None:
        self.ended: list[ReadableSpan] = []

    def on_start(self, span: object, parent_context: object | None = None) -> None:
        pass

    def on_end(self, span: ReadableSpan) -> None:
        self.ended.append(span)

    def shutdown(self) -> None:
        pass

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return True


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
        assert audio.dtype == np.float32
        return self._segments, self._info


class _TranscribeUtterance(Protocol):
    def __call__(
        self,
        model: WhisperModel,
        audio_float: NDArray[np.float32],
        language: str | None,
        no_speech_threshold: float,
    ) -> DecodedUtterance: ...


def _transcribe_boundary() -> _TranscribeUtterance:
    """The module-private decode, reached the way the sibling suite reaches it."""
    value = vars(pipeline).get("_transcribe_utterance")
    assert callable(value)
    return cast(_TranscribeUtterance, value)


def _decode(
    segments: list[_Segment],
    language: str = "en",
    no_speech_threshold: float = 0.6,
) -> str:
    """Run one utterance through the real decode path and return its text.

    The threshold is a parameter because the number in force is not the number
    in the signature: pipecat hardcodes 0.4 and our settings never override it,
    so a test that judges at 0.6 is not judging the way production does.
    """
    fake = _FakeWhisper(segments, _TranscriptionInfo(language, 0.95))
    audio = np.array([0.0, 0.5, -0.5], dtype=np.float32)
    return _transcribe_boundary()(
        cast("WhisperModel", fake), audio, None, no_speech_threshold
    ).text


def _install(monkeypatch: pytest.MonkeyPatch, fake: _FakeWhisper) -> None:
    """Make every service built afterwards decode with `fake`."""

    def fake_load(service: MultilingualWhisperSTTService) -> None:
        monkeypatch.setattr(service, "_model", cast("WhisperModel", fake))

    monkeypatch.setattr(MultilingualWhisperSTTService, "_load", fake_load)


def _run_stt(
    monkeypatch: pytest.MonkeyPatch, segments: list[_Segment], language: str = "en"
) -> list[str]:
    """Drive the service end to end, returning the transcript text per frame."""
    _install(monkeypatch, _FakeWhisper(segments, _TranscriptionInfo(language, 0.95)))
    service = MultilingualWhisperSTTService()
    audio = np.full(1_600, 500, dtype=np.int16).tobytes()

    async def collect() -> list[str]:
        return [str(frame.text) async for frame in service.run_stt(audio)]

    return asyncio.run(collect())


def test_usable_whisper_words_carry_low_confidence_to_transcription(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    words = "Some less certain words."
    _install(monkeypatch, _FakeWhisper([_Segment(words, avg_logprob=-1.0)], _TranscriptionInfo("en", 0.95)))
    service = MultilingualWhisperSTTService()
    audio = np.full(1_600, 500, dtype=np.int16).tobytes()

    async def collect() -> list[tuple[str, str]]:
        return [(frame.text, frame.quality) async for frame in service.run_stt(audio)]

    assert asyncio.run(collect()) == [(words, "low")]


@pytest.mark.parametrize("pause", ["before_decode_started_handoff", "native"])
def test_reply_retry_prestart_does_not_count_time_in_the_live_vad_decode(
    monkeypatch: pytest.MonkeyPatch, pause: str,
) -> None:
    """A real VAD-stop handler holds the retry's route to speech until decode returns."""
    from pipecat.frames.frames import Frame, VADUserStoppedSpeakingFrame
    from pipecat.processors.frame_processor import FrameDirection
    from pipecat.services.stt_service import STTService

    from therapy.inference import client as inference_client_module
    from therapy.voice.fence import fenced_session

    _install(monkeypatch, _FakeWhisper([], _TranscriptionInfo("en", 0.95)))
    monkeypatch.setattr(pipeline, "_uses_inference_service", lambda: True)
    service = MultilingualWhisperSTTService()
    monkeypatch.setattr(service, "_audio_buffer", bytearray(np.full(1600, 500, dtype=np.int16).tobytes()))

    async def process_transport(_self: STTService, _frame: Frame, _direction: FrameDirection) -> None:
        # Keep the installed SegmentedSTTService's VAD handling, not its transport.
        pass

    monkeypatch.setattr(STTService, "process_frame", process_transport)

    async def exercise() -> None:
        entered, finish = asyncio.Event(), asyncio.Event()
        native_called = False

        async def discard(frame: Frame, _direction: FrameDirection = FrameDirection.DOWNSTREAM) -> None:
            if pause == "before_decode_started_handoff" and isinstance(
                frame, pipeline._DecodeStartedFrame,  # pyright: ignore[reportPrivateUsage]
            ):
                entered.set()
                await finish.wait()

        class Recogniser:
            async def transcribe(self, _audio: bytes, **_options: object) -> DecodedUtterance:
                nonlocal native_called
                native_called = True
                if pause == "native":
                    entered.set()
                    await finish.wait()
                return DecodedUtterance("Words for the second turn.", "en", 0.95, 1, 0, False)

        monkeypatch.setattr(service, "push_frame", discard)
        monkeypatch.setattr(inference_client_module, "inference_client", Recogniser)
        service_clock = pipeline._ReplyClock  # pyright: ignore[reportPrivateUsage]
        prestart = pipeline._VOICE_REPLY_PRESTART_DEADLINE_S  # pyright: ignore[reportPrivateUsage]
        with fenced_session(lambda: True):
            vad = asyncio.create_task(service.process_frame(VADUserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM))
            seen = asyncio.create_task(entered.wait())
            try:
                async with asyncio.timeout(pipeline._decode_deadline_s()):  # pyright: ignore[reportPrivateUsage]
                    completed, _ = await asyncio.wait({vad, seen}, return_when=asyncio.FIRST_COMPLETED)
                if vad in completed:
                    raise AssertionError(f"the VAD stop did not enter the fake decoder: {await vad}")
                now = time.monotonic()
                assert native_called == (pause == "native")
                blocker = service.decode_blocking_ingress(now)
                assert blocker is not None, "the actual VAD decode was invisible to a reply queued behind it"
                retry = service_clock.pending(now, behind_decode=blocker)
                assert not retry.expired(now + prestart + 1, quiet_limit_s=prestart)
                holds = pipeline._ClaimHolds()  # pyright: ignore[reportPrivateUsage]
                voice_hold = pipeline._VOICE_HOLD_S  # pyright: ignore[reportPrivateUsage]
                subject = ("voice", 1)
                holds.hold(
                    subject, (("retry", "claim"),), "voice",
                    for_s=blocker.deadline_at - now + voice_hold,
                )
                # An audio callback from the earlier reply offers only its ordinary hold.
                holds.hold_again("voice", subjects=(subject,), for_s=voice_hold)
                assert holds.due(now + voice_hold + prestart)[0] == ("claim",)
            finally:
                finish.set()
                seen.cancel()
                await asyncio.gather(seen, return_exceptions=True)
                if not entered.is_set():
                    vad.cancel()
                    await asyncio.gather(vad, return_exceptions=True)
                else:
                    await vad
        assert service.decode_blocking_ingress(time.monotonic()) is None

    asyncio.run(exercise())


# A long answer, told the way people actually tell one: it opens clearly, sags
# in the middle where the subject is hard, and recovers at the end. Segments 2–4
# fail a threshold each — quiet, unconfident, repetitive — and every one of them
# is the user's speech.
LONG_UTTERANCE = [
    _Segment("I have been thinking about what you said last week."),
    _Segment(" It is hard to explain.", avg_logprob=-1.35),
    _Segment(" I keep coming back to it, coming back to it.", compression_ratio=2.9),
    _Segment(" Sorry, I need a moment.", no_speech_prob=0.72),
    _Segment(" Anyway, what I mean is that it scared me."),
    _Segment(" That is the part I could not say out loud."),
]


def test_a_long_utterance_keeps_its_middle_sentences() -> None:
    """A pin: the decode keeps every sentence, not just the first and the last."""
    text = _decode(LONG_UTTERANCE)

    missing = [
        segment.text.strip()
        for segment in LONG_UTTERANCE
        if segment.text.strip() not in text
    ]
    assert not missing, f"the user said this and it is not in the transcript: {missing}"
    # Order matters as much as presence: a transcript that reassembles the
    # sentences in the wrong order is a different kind of wrong.
    assert text.index("thinking about") < text.index("could not say out loud")


def test_repeated_words_are_not_treated_as_hallucination() -> None:
    """A pin: genuine repetition inside a real utterance is not a stock phrase.

    `compression_ratio > 2.4` is a repetition detector, and repetition is what
    someone does when they are circling something they cannot say directly. It
    is the single worst threshold to point at this room's speech.
    """
    text = _decode(LONG_UTTERANCE)

    assert "coming back to it, coming back to it" in text


def test_a_dropped_segment_is_always_counted(
    monkeypatch: pytest.MonkeyPatch, metric_calls: list[MetricCall]
) -> None:
    """A pin: a partial deletion is always counted on some plane, never silent.

    Whatever the policy ends up being, discarding a piece of what the owner
    said cannot be something the system does without saying so — that is what
    made this survive to a field report instead of showing up on a dashboard.
    """
    _run_stt(monkeypatch, LONG_UTTERANCE)

    dropped = [
        attributes
        for name, _, attributes in metric_calls
        if name == "therapy_stt_segments_dropped_total"
    ]
    kept = [
        name for name, _, _ in metric_calls if name == "therapy_stt_segments_kept_total"
    ]
    assert dropped or kept, (
        "segments were judged implausible and nothing counted it; a partial "
        f"deletion leaves no trace at all. metrics seen: {sorted({n for n, _, _ in metric_calls})}"
    )


def test_what_the_policy_decided_survives_the_broad_planes_scrub(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The counted deletion has to reach a trace backend, not just a counter.

    It did not. The policy said what it decided in span *events*, and the broad
    plane's envelope presents `events == ()` for every span without exception —
    it must, because FastAPI records exception messages and stacktraces as
    events. So the per-turn half of this signal was written and dropped, and the
    only surviving trace of a partial deletion was an aggregate counter that
    cannot say which turn lost its middle.

    Driven through the real routing processor rather than read off the raw span,
    because the raw span was never the question: it always held the data. What
    is being pinned is that the plane the data has to cross does not take it
    away again.
    """
    with tracing_enabled() as spans:
        _run_stt(monkeypatch, LONG_UTTERANCE)
        recorded = [
            span
            for span in spans.get_finished_spans()
            if span.name == "voice.stt_decode"
        ]

    assert len(recorded) == 1, f"expected one decode span, got {len(recorded)}"
    broad, restricted = _RecordingProcessor(), _RecordingProcessor()
    PlaneRoutingSpanProcessor(broad=broad, restricted=restricted).on_end(recorded[0])

    assert restricted.ended == [], (
        "a content-free decode span is not restricted traffic"
    )
    assert len(broad.ended) == 1, "the decode span never reached the broad plane"
    shipped = dict(broad.ended[0].attributes or {})
    assert shipped["stt.segments"] == len(LONG_UTTERANCE)
    # Zero, and that is the fix: three of the six sag on one measure each, and
    # every one of them is real speech. Under Whisper's conjunction a single
    # sagging measure is not a verdict, so nothing here is implausible. The
    # non-zero path is pinned by `test_a_true_hallucination_is_still_suppressed`.
    assert shipped["stt.implausible_segments"] == 0
    # Present and false, not absent: a reader needs the decodes that kept
    # everything as the denominator, or "how often does this happen" has no
    # answer. Absence would also be indistinguishable from the scrub eating it.
    assert shipped["stt.decode_rejected"] is False
    assert broad.ended[0].events == (), (
        "the envelope now ships span events, so the attribute detour above is "
        "no longer necessary — but it is also no longer a guarantee"
    )


def test_a_true_hallucination_is_still_suppressed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The inverse: the fix must not become "keep everything".

    Degraded audio makes Whisper emit a repeated stock phrase in an unrelated
    language — a Korean "뵐게요. 뵐게요." surfaced mid-English-sentence in field
    testing. Every segment of such a decode is implausible at once, which is
    what distinguishes it from long-form speech that merely sags in the middle.
    The empty text is load-bearing: `run_stt` reads it to tell this case from a
    user genuinely speaking an unsupported language, and re-decodes anchored to
    the conversation rather than transcribing the hallucination as Korean.
    """
    hallucination = [
        _Segment(
            " 뵐게요.", no_speech_prob=0.81, avg_logprob=-1.9, compression_ratio=3.4
        ),
        _Segment(
            " 뵐게요.", no_speech_prob=0.79, avg_logprob=-2.1, compression_ratio=3.6
        ),
    ]

    assert _decode(hallucination, language="ko") == ""

    frames = _run_stt(monkeypatch, hallucination, language="ko")
    assert "뵐게요" not in "".join(frames)


@pytest.mark.parametrize(
    "garbage",
    [
        "\u1793" + "\u17d2" * 7,  # field turn 91: a throat-clear, tagged es
        "ご視聴ありがとうございました",
        "สวัสดีครับ",
        "شكرا لكم",
        "Спасибо.",
        "...",
    ],
)
@pytest.mark.parametrize("language", ["es", "km"])
def test_a_decode_with_no_latin_words_in_it_is_heard_as_nothing(
    monkeypatch: pytest.MonkeyPatch, garbage: str, language: str
) -> None:
    """TheraPy hears en, es and pt, all Latin script; anything else is Whisper inventing."""
    assert _run_stt(monkeypatch, [_Segment(garbage)], language=language) == []


@pytest.mark.parametrize(
    "words",
    [
        "Sí",
        unicodedata.normalize("NFD", "Sí"),
        "OK",
        "No",
        "14",
        "Hola, Luna.",
        "Okay, thanks.",
        "¿Cómo estás?",
        "não",
    ],
)
def test_latin_words_pass_through_untouched(
    monkeypatch: pytest.MonkeyPatch, words: str
) -> None:
    assert _run_stt(monkeypatch, [_Segment(words)], language="es") == [words]


def test_a_rejected_fragment_is_filed_before_its_silence_watch_ends_the_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The release marker can reach the relay ahead of the decode it closes. A
    rejected fragment's audio and rejection must be filed before that watch ends
    the turn, or the whole-turn redecode that would recover its words never runs.
    """
    from pipecat.frames.frames import Frame
    from pipecat.processors.frame_processor import FrameDirection

    monkeypatch.setattr(pipeline, "_turns_heard_out_empty", {})
    monkeypatch.setattr(pipeline, "_decodes_by_turn", {})
    monkeypatch.setattr(pipeline, "_turns_with_the_model", {})
    monkeypatch.setattr(pipeline, "_turns_being_taken_in", {})
    _install(monkeypatch, _FakeWhisper([], _TranscriptionInfo("es", 0.95)))
    turn, claim = "a-rejected-fragment", "claim-1"
    buffer = pipeline.UserTurnBuffer()
    service = MultilingualWhisperSTTService(turn_buffer=buffer)
    relay = pipeline.TurnRelay(
        pipeline.ReplyModality(),
        pipeline.ReplyLanguage(initial="es", established=False),
        turn_buffer=buffer,
    )
    filed_when_ended: list[object] = []

    async def at_the_relay(frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM) -> None:
        del direction
        if isinstance(frame, pipeline.HeldTurnFinishedFrame):
            filed_when_ended.append(buffer.rejected_recording(turn))

    async def past_the_recogniser(frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM) -> None:
        del frame, direction

    async def rejected(*args: object, **kwargs: object) -> DecodedUtterance:
        del args, kwargs
        return DecodedUtterance("", "es", 0.95, 1, 1, True)

    stop_metrics = service.stop_processing_metrics

    async def slow_stop_metrics() -> None:
        await asyncio.sleep(pipeline._TURN_PROGRESS_POLL_S * 3)  # pyright: ignore[reportPrivateUsage]
        await stop_metrics()

    monkeypatch.setattr(relay, "push_frame", at_the_relay)
    monkeypatch.setattr(service, "push_frame", past_the_recogniser)
    monkeypatch.setattr(service, "_decode_audio", rejected)
    monkeypatch.setattr(service, "stop_processing_metrics", slow_stop_metrics)

    async def exercise() -> None:
        await relay.process_frame(
            pipeline._ReleaseAudioFrame(  # pyright: ignore[reportPrivateUsage]
                audio=b"\x00\x00", sample_rate=16_000, num_channels=1,
                client_turn_id=turn, claim_token=claim,
            ),
            FrameDirection.DOWNSTREAM,
        )
        service._recordings_awaiting_a_decode.append(  # pyright: ignore[reportPrivateUsage]
            pipeline._HeardRecording(turn, "scheduler", claim)  # pyright: ignore[reportPrivateUsage]
        )
        audio = np.full(1_600, 500, dtype=np.int16).tobytes()
        assert [frame async for frame in service.run_stt(audio)] == []
        started = time.monotonic()
        while not filed_when_ended and time.monotonic() - started < 2.0:
            await asyncio.sleep(0.05)
        for watch in list(vars(relay)["_watching_for_silence"].values()):
            watch.cancel()

    asyncio.run(exercise())

    assert filed_when_ended == [(turn, claim)], (
        "the turn was ended before its rejected fragment was filed for a whole-turn redecode"
    )


# The scores of a decode the filter actually discarded, read off its span in
# Tempo (trace b4b287db394de33bdde6db8cd70124ab, 2026-08-04) rather than
# invented: one segment, a marginal no-speech score, and a decoder that was
# confident and unrepetitive. The text is a stand-in — Whisper's verdict is a
# function of the three numbers, and the numbers are the evidence.
FIELD_FALSE_POSITIVE = _Segment(
    " I wanted to talk about how the week went.",
    no_speech_prob=0.4493899941444397,
    avg_logprob=-0.1724060242374738,
    compression_ratio=1.596774193548387,
)


def test_a_confident_segment_survives_a_marginal_no_speech_score() -> None:
    """A pin on the connective: Whisper's rule is AND, and ours was OR.

    `faster_whisper/transcribe.py:1215-1224` skips a segment only when
    `no_speech_prob` is over the line *and* the logprob is also bad — a healthy
    logprob vetoes the no-speech verdict, in Whisper's own words, "don't skip if
    the logprob is high enough, despite the no_speech_prob". We borrowed the
    three numbers and dropped the veto, so either measure alone could condemn.

    Judged at 0.4, the threshold pipecat hardcodes and we never override, this
    segment is 0.0494 over the no-speech line while sitting a full point above
    the logprob floor and well under the repetition ceiling. Whisper keeps it.
    We deleted it, and the owner got an empty transcript for a sentence they
    actually said.
    """
    text = _decode([FIELD_FALSE_POSITIVE], no_speech_threshold=0.4)

    assert "how the week went" in text, (
        "real speech was discarded: one marginal no-speech score outvoted a "
        "healthy avg_logprob, which Whisper's own rule says it cannot do"
    )


def test_a_single_repetitive_segment_is_not_deleted_for_repeating() -> None:
    """The same defect's other face, and the reason the fix is the connective.

    The compression ratio is never a deletion criterion in Whisper: at
    `transcribe.py:1481-1489` a ratio over 2.4 sets `needs_fallback` — re-decode
    this hotter — and Whisper has already done that, and already returned this
    segment, by the time we see it. Re-reading its fallback trigger as a verdict
    deletes the one thing this room's speech does most: circling something the
    speaker cannot say directly.

    Single-segment because that is where it bites. `keep_whole_decode` saves a
    repetitive segment inside a longer answer, so the multi-segment case above
    passes today and hides this.
    """
    circling = _Segment(
        " I keep coming back to it, I keep coming back to it, coming back to it.",
        compression_ratio=2.9,
    )

    assert "coming back to it" in _decode([circling], no_speech_threshold=0.4)


def test_the_decode_runs_off_the_event_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    """The inverse that guards the fix's blast radius, not its policy.

    Counting segments is cheap, but it is being added to the one function that
    must stay entirely inside the worker thread: consuming the lazy generator on
    the event loop blocked it for the length of the decode and dropped the
    connection mid-turn (field test 2026-07-10). A fix that moves any of this
    work back onto the loop reintroduces that, and would otherwise be invisible
    until the next long utterance in the field.
    """
    seen: list[int] = []

    class _ThreadWatchingWhisper(_FakeWhisper):
        def transcribe(
            self,
            audio: NDArray[np.float32],
            *,
            language: str | None,
            condition_on_previous_text: bool,
            beam_size: int,
            best_of: int,
        ) -> tuple[list[_Segment], _TranscriptionInfo]:
            seen.append(threading.get_ident())
            return super().transcribe(
                audio,
                language=language,
                condition_on_previous_text=condition_on_previous_text,
                beam_size=beam_size,
                best_of=best_of,
            )

    _install(
        monkeypatch,
        _ThreadWatchingWhisper(LONG_UTTERANCE, _TranscriptionInfo("en", 0.95)),
    )
    service = MultilingualWhisperSTTService()
    audio = np.full(1_600, 500, dtype=np.int16).tobytes()

    async def collect() -> tuple[list[str], int]:
        frames = [str(frame.text) async for frame in service.run_stt(audio)]
        return frames, threading.get_ident()

    _, loop_thread = asyncio.run(collect())

    assert seen, "the decode never ran"
    assert all(thread != loop_thread for thread in seen)


def test_a_recording_with_no_signal_is_not_decoded_into_words(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Silence cannot hold speech, and the recogniser can still invent some.

    Real-e2e (`~/.claude/tmp/quiet-e2e-run1.log`, gate at `778b9ab`, server
    `.e2e-tmp/real-voice-y9g10i7z`): a held recording of exact digital silence
    (57,856 samples, peak 0) took 52.5 s to decode and came back as
    "ეელᐂეე, ეეეე, ეეე, ეეაეე", which passed the plausibility filter and was
    answered in kind instead of with the unheard reply. Offline the same audio
    decodes to nothing, so the invention is not reproducible; only the signal is.
    Observation window: one `run_stt` over zero samples; reddens if any text
    reaches a transcript.
    """
    invented = [
        _Segment(
            " ეეეე, ეეეე, ეეაეე.",
            no_speech_prob=0.2,
            avg_logprob=-0.6,
            compression_ratio=3.1,
        )
    ]
    _install(monkeypatch, _FakeWhisper(invented, _TranscriptionInfo("ka", 0.6)))
    service = MultilingualWhisperSTTService()
    silence = np.zeros(57_856, dtype=np.int16).tobytes()

    async def collect() -> list[str]:
        return [str(frame.text) async for frame in service.run_stt(silence)]

    transcribed = "".join(asyncio.run(collect()))
    assert "ეეეე" not in transcribed, (
        f"a recording with no signal at all was turned into words: {transcribed!r}"
    )


def _clip_peaking_at(peak: int, seconds: float = 2.1) -> bytes:
    """A 16 kHz PCM16 clip of low hum whose loudest sample is exactly `peak`."""
    count = int(16_000 * seconds)
    wave = np.sin(np.linspace(0.0, 2 * np.pi * 50 * seconds, count))
    clip = np.round(wave * peak).astype(np.int16)
    assert int(np.abs(clip.astype(np.int32)).max()) == peak
    return clip.tobytes()


@pytest.mark.parametrize("remote", [False, True], ids=["in_process", "inference_service"])
@pytest.mark.parametrize(
    ("peak", "decoded"),
    [(0, False), (26, False), (149, False), (150, True), (16_844, True)],
)
def test_only_a_clip_loud_enough_to_hold_speech_reaches_whisper(
    monkeypatch: pytest.MonkeyPatch, remote: bool, peak: int, decoded: bool,
) -> None:
    """Field 2026-12-09, turn edc59531: 2.1 s peaking at 26 spent 29.9 s in the
    inference service's transcribe and came back empty, past the phone's 25 s
    budget. A clip below the silent-clip peak is settled as heard-out empty
    without a decode; whispered speech from 150 up is still decoded.

    Observation window: one `run_stt` per clip; reddens on any dispatch below 150
    or none from 150 up."""
    from therapy.inference import client as inference_client_module

    dispatched: list[int] = []

    class _CountingWhisper(_FakeWhisper):
        def transcribe(
            self,
            audio: NDArray[np.float32],
            *,
            language: str | None,
            condition_on_previous_text: bool,
            beam_size: int,
            best_of: int,
        ) -> tuple[list[_Segment], _TranscriptionInfo]:
            dispatched.append(peak)
            return super().transcribe(
                audio,
                language=language,
                condition_on_previous_text=condition_on_previous_text,
                beam_size=beam_size,
                best_of=best_of,
            )

    class _CountingService:
        async def transcribe(self, _audio: bytes, **_options: object) -> DecodedUtterance:
            dispatched.append(peak)
            return DecodedUtterance("", None, 0.0, 0, 0, False)

    _install(monkeypatch, _CountingWhisper([], _TranscriptionInfo("en", 0.95)))
    monkeypatch.setattr(pipeline, "_uses_inference_service", lambda: remote)
    monkeypatch.setattr(inference_client_module, "inference_client", _CountingService)
    events: list[tuple[str, dict[str, object]]] = []

    def record_event(name: str, **fields: object) -> None:
        events.append((name, fields))

    monkeypatch.setattr(pipeline, "emit_event", record_event)
    service = MultilingualWhisperSTTService()

    async def collect() -> list[str]:
        return [str(frame.text) async for frame in service.run_stt(_clip_peaking_at(peak))]

    started = time.monotonic()
    assert asyncio.run(collect()) == []
    assert bool(dispatched) == decoded, (
        f"peak {peak}: whisper {'was not' if decoded else 'was'} asked to decode"
    )
    skipped = [fields for name, fields in events if name == "voice.decode_skipped"]
    if decoded:
        assert skipped == []
    else:
        assert time.monotonic() - started < 1.0
        assert skipped == [
            {
                "component": "voice",
                "operation": "recogniser",
                "outcome": "silent_clip",
                "count": 33_600,
                "peak_abs": peak,
                "turn_id": None,
            }
        ]


def test_an_in_process_decode_is_bounded_by_the_configured_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C3 R3 follow-through 5 §2: the in-process decode is bounded by the deadline the
    inference service's decodes are given (`THERAPY_INFERENCE_DEADLINE_S`), so a claim's
    hold derived from it covers a decode made here as well. With no service, a decode
    that would never end on its own is given up at that deadline.

    Observation window: one `run_stt` under a 0.3 s deadline, bounded 5 s; the decode's
    thread is let go after. Reddening value: still decoding at 5 s, as at `c4aa583`,
    where nothing bounds the in-process decode."""
    let_go = threading.Event()

    class _DecodeThatNeverEnds(_FakeWhisper):
        def transcribe(
            self,
            audio: NDArray[np.float32],
            *,
            language: str | None,
            condition_on_previous_text: bool,
            beam_size: int,
            best_of: int,
        ) -> tuple[list[_Segment], _TranscriptionInfo]:
            let_go.wait(30.0)
            return super().transcribe(
                audio,
                language=language,
                condition_on_previous_text=condition_on_previous_text,
                beam_size=beam_size,
                best_of=best_of,
            )

    monkeypatch.delenv("THERAPY_INFERENCE_SOCKET", raising=False)
    monkeypatch.setenv("THERAPY_INFERENCE_DEADLINE_S", "0.3")
    _install(
        monkeypatch,
        _DecodeThatNeverEnds(LONG_UTTERANCE, _TranscriptionInfo("en", 0.95)),
    )
    service = MultilingualWhisperSTTService()
    audio = np.full(1_600, 500, dtype=np.int16).tobytes()

    async def decode() -> tuple[bool, BaseException | None, float]:
        async def collect() -> list[str]:
            return [str(frame.text) async for frame in service.run_stt(audio)]

        started = time.monotonic()
        task = asyncio.create_task(collect())
        done, _pending = await asyncio.wait({task}, timeout=5.0)
        elapsed = time.monotonic() - started
        if not done:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
            return False, None, elapsed
        return True, task.exception(), elapsed

    try:
        ended, error, elapsed = asyncio.run(decode())
    finally:
        let_go.set()

    print(f"[bounded in-process decode] ended={ended} error={error!r} {elapsed:.2f}s")
    assert ended, "the in-process decode was still running at 5 s"
    assert isinstance(error, TimeoutError), f"the decode ended with {error!r}"
