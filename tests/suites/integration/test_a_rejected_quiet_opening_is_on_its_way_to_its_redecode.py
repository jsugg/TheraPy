"""A quiet opening the recogniser rejects is not an empty turn — it is waiting
on the whole-turn redecode, and nothing spoke for it in between.

When Whisper splits a turn and the plausibility filter rejects a fragment whole
— the classic case is the owner opening quietly, the subject hard — that
fragment's words are dropped from the per-segment transcript and the decode
comes back empty. The turn is not lost: its audio is buffered, and at the turn
boundary the assembler decodes the whole recording together so the plausible
remainder pulls the quiet opening back in. The words arrive; they just arrive
from the redecode, seconds later.

But nothing marks the turn as being worked on across that wait. The per-segment
decode yielded no words, so the handoff mark that rides on a transcript never
fires. The redecode that will recover them has not run yet — it runs in the
assembler, at the boundary, after a context frame arrives. So between the
segment coming back empty and the redecode returning, every signal the backstop
reads is false, and the turn is one it is about to answer.

Caught in the voice e2e suite run ALONE, uncontended, 2026-07-28 — so this is
not the loaded-box story, it is the turn path itself:

    13:54:04.935  voice.recording_heard_out  ok 5.59 s   <- segment decode, rejected empty
    13:54:19.088  voice.turn_refused  no_progress  8000 ms
    13:54:19.425  llm.attempt  reply  success           <- 337 ms later, redecode recovered it

The segment came back empty, the whole-turn redecode recovered the owner's words
and answered a third of a second after the refusal, and in the fourteen seconds
between them the backstop gave up on a turn nobody had actually failed to hear.

So a rejected fragment marks its turn on its way the moment it is set aside for
the redecode — because that rejection is itself the promise the redecode is
coming — not once the redecode has already returned.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
from numpy.typing import NDArray

if TYPE_CHECKING:
    from faster_whisper import WhisperModel


from therapy.integrations.pipecat.pipeline import (
    MultilingualWhisperSTTService,
    UserTurnBuffer,
    _no_longer_with_the_model,  # pyright: ignore[reportPrivateUsage]
    _still_on_its_way_to_the_model,  # pyright: ignore[reportPrivateUsage]
)

pytestmark = pytest.mark.integration

MY_TURN = "the-message-that-opened-too-quietly-to-decode-in-pieces"


@pytest.fixture(autouse=True)
def leave_no_handoff_behind() -> Iterator[None]:
    """The handoff register is process-wide; never let a test leak one into the next."""
    _no_longer_with_the_model(MY_TURN)
    yield
    _no_longer_with_the_model(MY_TURN)


@dataclass(frozen=True)
class _Segment:
    """One faster-whisper segment. These defaults describe an implausible one."""

    text: str
    no_speech_prob: float
    avg_logprob: float
    compression_ratio: float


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


def _service_whose_decode_is_rejected(
    monkeypatch: pytest.MonkeyPatch, buffer: UserTurnBuffer
) -> MultilingualWhisperSTTService:
    """A recogniser whose per-segment decode is implausible-whole in a supported
    language — the quiet-opening case, rejected empty rather than a hallucination."""
    # Every segment fails plausibility (unconfident, quiet, repetitive), so
    # `keep_whole_decode` drops the lot: text empty, `rejected` true. English,
    # confidently detected, so run_stt does NOT take the unsupported-language
    # redecode detour — this is a supported turn set aside for the whole-turn pass.
    rejected = [
        _Segment(
            " mm...", no_speech_prob=0.84, avg_logprob=-2.0, compression_ratio=3.5
        ),
        _Segment(
            " mm...", no_speech_prob=0.82, avg_logprob=-2.1, compression_ratio=3.6
        ),
    ]
    fake = _FakeWhisper(rejected, _TranscriptionInfo("en", 0.95))

    def fake_load(service: MultilingualWhisperSTTService) -> None:
        monkeypatch.setattr(service, "_model", cast("WhisperModel", fake))

    monkeypatch.setattr(MultilingualWhisperSTTService, "_load", fake_load)
    return MultilingualWhisperSTTService(turn_buffer=buffer)


def test_a_rejected_fragment_marks_its_turn_on_its_way(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The point: setting a fragment aside for the redecode is work on the turn.

    Driving the recogniser alone reproduces the uncontended field trace: the
    per-segment decode is rejected whole and yields no words, and the whole-turn
    redecode that will recover them runs later, in the assembler. If only a
    transcript marks the handoff, this turn reads as quiet for the whole wait —
    and that is the fourteen seconds the backstop refused it in. The rejection
    is the promise the redecode is coming; the turn is on its way from here.
    """
    buffer = UserTurnBuffer()
    buffer.align_client_turn(MY_TURN)
    service = _service_whose_decode_is_rejected(monkeypatch, buffer)
    audio = np.full(1_600, 500, dtype=np.int16).tobytes()

    async def hear_it_out() -> list[str]:
        return [str(frame.text) async for frame in service.run_stt(audio)]

    texts = asyncio.run(hear_it_out())

    assert texts == [], (
        "the quiet opening was supposed to be rejected whole, with no words yet; "
        "if the recogniser yielded a transcript here the test is not exercising "
        "the redecode wait at all"
    )
    assert _still_on_its_way_to_the_model(MY_TURN), (
        "my message opened too quietly for the piece-by-piece decode and was set "
        "aside for the whole-turn pass that recovers it — and still nothing said "
        "my turn was being worked on, so the backstop was free to give up on me "
        "in the seconds before that pass answered"
    )
