"""A turn is on its way from the moment its words exist, not once a starved
processor gets round to them.

The handoff signal — "the transcript is written and stored, memory is refreshed,
the context is assembled, the request goes out" — is the one thing that speaks
for a turn across the frameless stretch between a decode finishing and the
model's first token. It is set in `TurnRelay`, the moment the transcript frame
is handled. But `TurnRelay` is a processor downstream of the recogniser, and
under load it is exactly the processor that does not get scheduled: the decode
finishes on its worker thread, the "still being understood" signal drops with
it, and the transcript frame sits in the pipeline queue behind everything else
the saturated event loop owes. Nothing speaks for the turn until the relay is
finally run — and by then the backstop has counted the queue wait as quiet.

Caught in the full browser lane, 2026-07-28, against the real pipeline:

    13:14:39.475  voice.recording_heard_out  ok 10.95 s  <- decode done
    13:14:47.910  voice.turn_refused  no_progress  8000 ms
    13:14:48.112  llm.attempt  reply  success           <- 202 ms later

The decode landed, the frame it produced spent eight seconds in a starved
queue, the turn was refused as unheard, and its answer arrived a fifth of a
second under the apology. The window this time is not the memory lookup; it is
the queue hop before the relay ever sees the words.

So the turn is marked on its way the instant the decode yields words — in the
recogniser that produced them, before the frame is handed to a queue that may
not be drained for seconds — not once a downstream processor is scheduled to
notice.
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

MY_TURN = "the-message-whose-words-just-came-out-of-the-decoder"


@pytest.fixture(autouse=True)
def leave_no_handoff_behind() -> Iterator[None]:
    """The handoff register is process-wide; never let a test leak one into the next."""
    _no_longer_with_the_model(MY_TURN)
    yield
    _no_longer_with_the_model(MY_TURN)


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
        assert audio.dtype == np.float32
        return self._segments, self._info


def _service_that_hears(
    monkeypatch: pytest.MonkeyPatch, buffer: UserTurnBuffer, words: str
) -> MultilingualWhisperSTTService:
    """A recogniser wired to decode any audio to `words`, on `buffer`'s turn."""
    fake = _FakeWhisper([_Segment(words)], _TranscriptionInfo("en", 0.95))

    def fake_load(service: MultilingualWhisperSTTService) -> None:
        monkeypatch.setattr(service, "_model", cast("WhisperModel", fake))

    monkeypatch.setattr(MultilingualWhisperSTTService, "_load", fake_load)
    return MultilingualWhisperSTTService(turn_buffer=buffer)


def test_a_decode_that_yields_words_marks_its_turn_on_its_way(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The point: the moment the words exist, the backstop must see work on the turn.

    Driving the recogniser alone, with no relay behind it, is the loaded box
    with the pipeline queue frozen: the decode has finished and produced a
    transcript, but nothing downstream has run. If only the relay marks the
    handoff, the turn reads as quiet here — the frame is sitting in a queue —
    and that is the window the backstop gave up in. The words are out; the turn
    is on its way; the recogniser that produced them is the one place that knows
    it before the frame moves.
    """
    buffer = UserTurnBuffer()
    buffer.align_client_turn(MY_TURN)
    service = _service_that_hears(monkeypatch, buffer, "I had a long day")
    audio = np.full(1_600, 500, dtype=np.int16).tobytes()

    seen_on_its_way: list[bool] = []

    async def hear_it_out() -> list[str]:
        texts: list[str] = []
        async for frame in service.run_stt(audio):
            # Read the instant the transcript exists, before anything downstream
            # is scheduled — the exact state the starved queue leaves the turn in.
            seen_on_its_way.append(_still_on_its_way_to_the_model(MY_TURN))
            texts.append(str(frame.text))
        return texts

    texts = asyncio.run(hear_it_out())

    assert texts == ["I had a long day"], (
        "the decode was supposed to yield my words, and the test cannot speak to "
        "the handoff if the recogniser produced nothing to hand off"
    )
    assert seen_on_its_way == [True], (
        "my words came out of the decoder and still nothing said my turn was "
        "being worked on — so while the frame waited its turn in the queue, the "
        "only thing speaking for me was the backstop that exists to give up"
    )
