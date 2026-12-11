"""A message whose words are in still gets its answer when an interruption lands.

The relay files a named turn's words, then looks up what it knows about the
owner, and only after that ends the turn. An interruption arriving during the
lookup cancels that handling: the words stay filed, nothing ends the turn, and it
is refused 60 s later as making no progress. Real-e2e
(`.e2e-tmp/sctpdiag-2.log`, server `.e2e-tmp/real-voice-cocu9tfw/server.log`):
`voice.turn_words_filed count=17` at 15:36:24.485, `voice.turn_interrupted` at
.487 while the previous reply was still being spoken, `voice.turn_words_lost`
at .489, no `voice.turn_ended`, `voice.turn_refused no_progress` at 15:37:32.
"""

from __future__ import annotations

import asyncio
from typing import cast

import pytest
from pipecat.frames.frames import Frame, InterruptionFrame
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.transcriptions.language import Language

from therapy.integrations.pipecat import pipeline
from therapy.integrations.pipecat.pipeline import (
    HeldTurnFinishedFrame,
    ReplyLanguage,
    ReplyModality,
    TurnRelay,
    UserTurnBuffer,
    _no_longer_with_the_model,  # pyright: ignore[reportPrivateUsage]
)

pytestmark = pytest.mark.integration

MY_TURN = "the-message-interrupted-during-its-lookup"
WORDS = "I had a long day and I would like to talk about it"


def _release_marker(client_turn_id: str) -> Frame:
    marker = vars(pipeline)["_ReleaseAudioFrame"]
    return cast(
        "Frame",
        marker(
            audio=b"\x00\x00",
            sample_rate=16000,
            num_channels=1,
            client_turn_id=client_turn_id,
        ),
    )


def _my_words() -> Frame:
    decoded = vars(pipeline)["_DecodedTurnTranscriptionFrame"]
    return cast(
        "Frame",
        decoded(
            text=WORDS,
            user_id="owner",
            timestamp="2026-10-14T15:36:24Z",
            language=Language.EN,
            client_turn_id=MY_TURN,
        ),
    )


def test_an_interruption_during_the_memory_lookup_still_ends_my_turn() -> None:
    """Observation window: from my words reaching the relay until the pipeline
    ends; reddens if no `HeldTurnFinishedFrame` leaves the relay, or my words are
    held other than exactly once."""
    lookups: list[str] = []

    async def a_lookup_the_interruption_lands_in(text: str) -> str | None:
        lookups.append(text)
        if len(lookups) == 1:
            await asyncio.sleep(5.0)
        return None

    buffer = UserTurnBuffer()
    relay = TurnRelay(
        ReplyModality(),
        ReplyLanguage(),
        a_lookup_the_interruption_lands_in,
        turn_buffer=buffer,
    )
    try:
        down, _ = asyncio.run(
            run_test(
                relay,
                frames_to_send=[
                    _release_marker(MY_TURN),
                    _my_words(),
                    SleepFrame(sleep=0.1),
                    InterruptionFrame(),
                    SleepFrame(sleep=0.3),
                ],
            )
        )
    finally:
        _no_longer_with_the_model(MY_TURN)

    assert any(isinstance(frame, HeldTurnFinishedFrame) for frame in down), (
        "my words were in and an interruption landed during the lookup, and "
        "nothing ended my turn — it waits to be refused as making no progress"
    )
    drained = buffer.drain()
    assert drained is not None, "my turn's words were not held for its answer"
    assert drained.text.split() == WORDS.split(), (
        f"my words were not held exactly once: {drained.text!r}"
    )
