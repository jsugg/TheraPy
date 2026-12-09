"""The pause where I look up what I know about the owner is work on their turn.

The handoff signal was meant to cover the frameless stretch between a decode
finishing and the model's first token — "the transcript is written and stored,
memory is refreshed, the context is assembled, the request goes out". It is set
in the turn assembler, at the point the context frame is drained. But the memory
refresh does not happen there: it happens one processor earlier, in `TurnRelay`,
the moment the transcript arrives and *before* anything is handed anywhere. So
the one lookup the handoff signal names as the reason it exists is the one part
of the turn it does not actually cover.

That lookup is the slow one — it embeds the phrase, and an embedding backend
that has to warm its weights takes over a second even when nothing else is
competing for the machine. On a loaded box, with the event loop stalling, the
gap between the decode landing and the refresh returning stretches past the
eight seconds the backstop counts. Caught in the full browser lane, 2026-07-28,
against the real pipeline:

    09:34:19.026  voice.recording_heard_out  ok 4.68 s   <- decode done
    09:34:33.003  voice.turn_refused  no_progress  8000 ms  held_by=""
    09:34:33.490  llm.attempt  reply  success            <- 487 ms later

The turn was refused as unheard while its own memory lookup was still running,
and the answer arrived under the apology half a second afterwards. This is the
same defect the handoff signal was written to fix, reached through the one
window the signal's call site sits downstream of.

So the turn is marked on its way to the model when the transcript lands in the
relay, before the memory lookup — not when the assembler drains it afterwards.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from typing import cast

import pytest
from pipecat.frames.frames import Frame, TranscriptionFrame
from pipecat.processors.frame_processor import (
    FrameDirection,
    FrameProcessor,
)
from pipecat.transcriptions.language import Language

from therapy.integrations.pipecat.pipeline import (
    ReplyLanguage,
    ReplyModality,
    TurnRelay,
    UserTurnBuffer,
    _no_longer_with_the_model,  # pyright: ignore[reportPrivateUsage]
    _still_on_its_way_to_the_model,  # pyright: ignore[reportPrivateUsage]
)

pytestmark = pytest.mark.integration

DOWN = FrameDirection.DOWNSTREAM
MY_TURN = "the-message-whose-memory-i-am-looking-up"


@pytest.fixture(autouse=True)
def leave_no_handoff_behind() -> Iterator[None]:
    """The handoff register is process-wide; never let a test leak one into the next."""
    _no_longer_with_the_model(MY_TURN)
    yield
    _no_longer_with_the_model(MY_TURN)


def _captured(
    monkeypatch: pytest.MonkeyPatch, processor: FrameProcessor
) -> list[Frame]:
    """Collect what the processor pushes, so one processor can be driven alone."""
    pushed: list[Frame] = []

    async def _push(frame: Frame, direction: FrameDirection = DOWN) -> None:
        pushed.append(frame)

    monkeypatch.setattr(processor, "push_frame", _push)
    return pushed


def _release_marker(client_turn_id: str | None) -> Frame:
    """The pipeline's own held-turn release marker, without a private import."""
    from therapy.integrations.pipecat import pipeline

    marker = vars(pipeline).get("_ReleaseAudioFrame")
    if not isinstance(marker, type):
        raise TypeError("the held-turn release marker is unavailable")
    return cast(
        "Frame",
        marker(
            audio=b"\x00\x00",
            sample_rate=16000,
            num_channels=1,
            client_turn_id=client_turn_id,
        ),
    )


def _words(text: str) -> TranscriptionFrame:
    return TranscriptionFrame(
        text=text,
        user_id="owner",
        timestamp="2026-07-28T09:34:19Z",
        language=Language.EN,
    )


def test_the_memory_lookup_runs_with_the_turn_marked_on_its_way(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The point: while I look up what I know, the backstop must see work happening.

    This is the defect. The transcript lands, the relay embeds it to refresh
    what the conversation carries forward, and every signal the backstop reads
    is false throughout — the decode is done, no reply is being written, none is
    being spoken. So a lookup that runs long, as it does on a loaded machine,
    reads as a turn nobody is working on, and the turn is refused a breath
    before its own answer arrives.
    """
    seen_on_its_way: list[bool] = []

    async def refresh_what_i_know(_text: str) -> str | None:
        # Read at the exact moment the lookup is asked for — the window the
        # backstop was mid-counting when it gave up in the field.
        seen_on_its_way.append(_still_on_its_way_to_the_model(MY_TURN))
        return None

    relay = TurnRelay(
        ReplyModality(),
        ReplyLanguage(),
        refresh_what_i_know,
        turn_buffer=UserTurnBuffer(),
    )
    _captured(monkeypatch, relay)

    async def a_held_turn_with_words_in_it() -> None:
        await relay.process_frame(_release_marker(MY_TURN), DOWN)
        await relay.process_frame(_words("I had a long day"), DOWN)

    asyncio.run(a_held_turn_with_words_in_it())

    assert seen_on_its_way == [True], (
        "the app looked up what it knows about me with nothing telling the "
        "backstop that was work on my turn, so it is about to give up on me "
        "and then answer me half a second later"
    )


def test_a_held_turn_with_words_is_on_its_way_before_the_assembler_drains_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The point: the relay covers the window, not only the assembler after it.

    The handoff used to be marked only where the context frame is drained, one
    processor downstream of here. Everything the relay does with a transcript
    first — the memory lookup above all — sat outside it. Driving the relay
    alone, with no assembler behind it, the turn must already read as on its way
    the instant the words have been handled.
    """
    relay = TurnRelay(
        ReplyModality(),
        ReplyLanguage(),
        turn_buffer=UserTurnBuffer(),
    )
    _captured(monkeypatch, relay)

    async def a_held_turn_with_words_in_it() -> None:
        await relay.process_frame(_release_marker(MY_TURN), DOWN)
        await relay.process_frame(_words("I had a long day"), DOWN)

    asyncio.run(a_held_turn_with_words_in_it())

    assert _still_on_its_way_to_the_model(MY_TURN), (
        "my words had been made out and the relay had them in hand, and still "
        "nothing said my turn was being worked on — so the only thing left to "
        "speak for it was the backstop that exists to give up on it"
    )
