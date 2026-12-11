"""A reply that fails partway through has to stop being a reply in progress.

The backstop that promises every turn gets *something* back waits while work is
happening, and one of the things it counts as work is a reply being written.
That is right: a reply takes as long as it takes, and cutting one off to say it
was never heard is the worse failure of the two.

It reads that from a flag the relay sets when the model starts speaking and
clears when it finishes. Only two things clear it — the reply ending, and the
turn being cancelled or interrupted. A reply that *fails* does neither. The
model's connection drops, pipecat pushes an error down the pipeline, and the
flag stays set for the life of the session.

From the owner's side: they spoke, the app said it had the recording, and then
nothing. Not a reply, and not the apology that exists precisely so there is
always something. Nor is it only their turn — the flag is the session's, so
every turn they take afterwards is told a reply is still being written and
waits behind a sentence that died minutes ago.

Seen in the browser lane as a turn still unanswered 75 s after it was accepted,
against a server log carrying `llm.attempt outcome=incomplete` at 59.7 s with a
connection error in front of it.
"""

from __future__ import annotations

import asyncio

import pytest
from pipecat.frames.frames import (
    ErrorFrame,
    Frame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
)
from pipecat.processors.frame_processor import FrameDirection

from therapy.integrations.pipecat.pipeline import BotTextRelay

pytestmark = [pytest.mark.integration]

DOWN = FrameDirection.DOWNSTREAM


def _mute_pushing(monkeypatch: pytest.MonkeyPatch, relay: BotTextRelay) -> None:
    """Let `process_frame` be driven without a pipeline attached downstream."""

    async def _push(frame: Frame, direction: FrameDirection = DOWN) -> None:
        del frame, direction

    monkeypatch.setattr(relay, "push_frame", _push)


def _a_reply_that_starts_and_then_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> BotTextRelay:
    """The model begins answering, says a few words, and its connection dies."""
    relay = BotTextRelay(get_language=lambda: "en")
    _mute_pushing(monkeypatch, relay)
    asyncio.run(relay.process_frame(LLMFullResponseStartFrame(), DOWN))
    asyncio.run(relay.process_frame(LLMTextFrame(text="That sounds like"), DOWN))
    asyncio.run(
        relay.process_frame(
            ErrorFrame(error="the model's connection dropped mid-sentence"), DOWN
        )
    )
    return relay


def test_a_reply_whose_model_died_is_no_longer_a_reply_in_progress(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The point: nothing is still being written for me once the writing failed.

    This is the whole defect in one flag. While it stays set the backstop is
    told, every quarter second, that my answer is on its way — so it keeps
    deciding to wait longer, and the turn it exists to settle is the one turn
    it will never settle.
    """
    relay = _a_reply_that_starts_and_then_fails(monkeypatch)

    assert not relay.reply_in_flight, (
        "the model's connection died in the middle of my answer and the app "
        "still believes it is writing one, so the thing that exists to always "
        "tell me something is waiting for a sentence that will never arrive"
    )


def test_the_next_thing_i_say_is_not_held_open_by_the_reply_that_died(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The point: one failed answer does not cost me the rest of the session.

    The flag belongs to the conversation, not to the turn that set it, which
    is what turns a single dropped connection into an app that has stopped
    working. Every turn afterwards is told an answer is still being written
    and waits behind it — so the owner's second message, and their third, are
    lost to a sentence that failed before either was spoken.
    """
    relay = _a_reply_that_starts_and_then_fails(monkeypatch)

    # Speaking again is the ordinary thing to do when nothing came back.
    asyncio.run(relay.process_frame(LLMFullResponseStartFrame(), DOWN))
    asyncio.run(relay.process_frame(LLMTextFrame(text="Tell me more"), DOWN))
    asyncio.run(relay.process_frame(ErrorFrame(error="dropped again"), DOWN))

    assert not relay.reply_in_flight, (
        "a reply failed earlier in this conversation and every message I have "
        "sent since is queued behind it, so the app has quietly stopped "
        "answering me for as long as I keep it open"
    )


def test_a_reply_still_being_written_is_left_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The point: the fix above must not clear the flag that is doing its job.

    Clearing on failure is one mistake away from clearing on everything, and
    that mistake is the older, worse bug: the backstop stops seeing a reply in
    progress, gives up on a turn that is being answered right now, and tells
    the owner their message was never heard — underneath the answer to it.
    """
    relay = BotTextRelay(get_language=lambda: "en")
    _mute_pushing(monkeypatch, relay)

    asyncio.run(relay.process_frame(LLMFullResponseStartFrame(), DOWN))
    asyncio.run(relay.process_frame(LLMTextFrame(text="That sounds like"), DOWN))

    assert relay.reply_in_flight, (
        "my answer is being written right now and the app does not think so, "
        "so it is about to tell me I was never heard and then say the answer"
    )
