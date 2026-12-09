"""A recording with no words in it is still a message I have to answer.

The app already knows how to say "sorry, I could not make that out": the turn
assembler drains at the turn boundary, finds no text, and hands the client back
a rejection so it can stop holding its copy of the recording. That path is only
reachable if something *ends the turn*, and for a held turn the only thing that
does is `HeldTurnFinishedFrame` — which this relay pushes from inside the branch
that handles a transcript. No transcript, no frame, no boundary, no answer.

The recogniser yields a `TranscriptionFrame` only when words came out of it, so
a held turn that decodes to silence goes quiet at exactly the point where the
app was supposed to speak. Caught in the browser lane on 2026-07-28:

    07:50:01.591  the turn is taken in, and the owner is owed an answer
    07:50:01.906  the recogniser starts on it
    07:50:11.234  voice.recording_heard_out  ok, 9.33 s   <- and no words
    07:50:13.591  the intake grace runs out; nothing at all is working now
    07:50:21.591  voice.turn_refused  no_progress  8000 ms  held_by=""

`held_by` empty is the relay's own instrumentation saying the eight seconds were
real: nothing was being taken in, understood, handed over, written or spoken.
The turn had simply stopped, and the owner sat through eight seconds of silence
before the backstop apologised on its behalf — an apology the assembler was
ready to give the moment the decode came back empty.

So: a held turn ends when its audio has been heard out, whether or not that
produced anything to say.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager
from typing import cast

import pytest
from pipecat.frames.frames import Frame, TranscriptionFrame
from pipecat.processors.frame_processor import (
    FrameDirection,
    FrameProcessor,
)
from pipecat.transcriptions.language import Language

from therapy.integrations.pipecat.pipeline import (
    HeldTurnFinishedFrame,
    ReplyLanguage,
    ReplyModality,
    TurnRelay,
    UserTurnBuffer,
)
from therapy.voice import attention

pytestmark = pytest.mark.integration

DOWN = FrameDirection.DOWNSTREAM
MY_TURN = "the-message-I-just-let-go-of"
#: Long enough that a turn being ended late still counts as ended, short enough
#: that the suite is not paying for the app's patience out of its own clock.
#: Raised from 5.0 when the wait learned to count quiet rather than sample it:
#: a recording that really did contain nothing is now refused a settling window
#: after the decode rather than a second, so 5.0 left one second of headroom on
#: a host that has none to spare. Nothing here asserts less than it did.
PATIENCE_S = 8.0
#: How long to insist nothing happened, when nothing happening is the point.
A_MOMENT_S = 0.4


@pytest.fixture(autouse=True)
def nobody_waiting() -> Iterator[None]:
    """Start and end with no turn owed an answer anywhere in the process."""
    attention.the_owner_was_answered()
    yield
    attention.the_owner_was_answered()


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


def _hearing_someone_out(client_turn_id: str | None) -> AbstractContextManager[None]:
    """The recogniser's own in-flight marker, so a test can hold a decode open."""
    from therapy.integrations.pipecat import pipeline

    marker = vars(pipeline).get("_hearing_someone_out")
    if not callable(marker):
        raise TypeError("the recogniser's decode marker is unavailable")
    return cast("AbstractContextManager[None]", marker(client_turn_id))


def _words(text: str) -> TranscriptionFrame:
    return TranscriptionFrame(
        text=text,
        user_id="owner",
        timestamp="2026-07-28T07:50:11Z",
        language=Language.EN,
    )


async def _within(patience_s: float, condition: Callable[[], bool]) -> None:
    """Give a background decision that long to be made, and no longer."""
    waited = 0.0
    while waited < patience_s and not condition():
        await asyncio.sleep(0.05)
        waited += 0.05


def test_a_held_turn_that_decoded_to_nothing_still_reaches_its_boundary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The point: silence ends the turn too, so the app can say it heard nothing.

    This is the defect. The whole message went in, the recogniser heard it out
    and found no words, and because no transcript came back nothing closed the
    turn. The assembler's rejection — the thing that tells the client to let go
    of the recording — sits behind that boundary and is never reached.
    """
    relay = TurnRelay(ReplyModality(), ReplyLanguage())
    pushed = _captured(monkeypatch, relay)

    async def the_recording_had_nothing_in_it() -> None:
        await relay.process_frame(_release_marker(MY_TURN), DOWN)
        await _within(
            PATIENCE_S,
            lambda: any(isinstance(frame, HeldTurnFinishedFrame) for frame in pushed),
        )

    asyncio.run(the_recording_had_nothing_in_it())

    assert [frame for frame in pushed if isinstance(frame, HeldTurnFinishedFrame)], (
        "my recording was heard out and had no words in it, and the app never "
        "ended the turn — so instead of telling me it could not make that out, "
        "it left me holding the phone in silence until a backstop gave up"
    )


def test_a_turn_still_being_understood_is_not_ended_as_silent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The point: a slow decode is not an empty one.

    The same mistake, from the other side, and the one this pipeline has made
    three times already: deciding a turn is finished while the recogniser is
    still working on it. Ending it here would refuse a perfectly good recording
    and answer a message the owner has not finished having heard.
    """
    relay = TurnRelay(ReplyModality(), ReplyLanguage())
    pushed = _captured(monkeypatch, relay)

    async def the_recogniser_is_still_working() -> None:
        with _hearing_someone_out(MY_TURN):
            await relay.process_frame(_release_marker(MY_TURN), DOWN)
            await asyncio.sleep(A_MOMENT_S)

    asyncio.run(the_recogniser_is_still_working())

    assert not [
        frame for frame in pushed if isinstance(frame, HeldTurnFinishedFrame)
    ], (
        "the app ended my turn while it was still working out what I said, "
        "which is how a message I spoke perfectly clearly comes back as one "
        "it could not make out"
    )


def test_words_end_the_turn_once_and_not_twice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The point: the ordinary turn is untouched by any of this.

    A held turn with words in it is already ended by the transcript branch. If
    the silent path fires as well, the turn closes twice and the model is asked
    about the same message a second time — a reply the owner never asked for,
    spoken over the one they did.
    """
    relay = TurnRelay(ReplyModality(), ReplyLanguage())
    pushed = _captured(monkeypatch, relay)

    async def the_recording_had_words_in_it() -> None:
        await relay.process_frame(_release_marker(MY_TURN), DOWN)
        await relay.process_frame(_words("I had a hard morning."), DOWN)
        await asyncio.sleep(A_MOMENT_S)

    asyncio.run(the_recording_had_words_in_it())

    endings = [frame for frame in pushed if isinstance(frame, HeldTurnFinishedFrame)]
    assert len(endings) == 1, (
        f"one message I spoke ended the turn {len(endings)} times, so the "
        "companion answers me twice over for something I said once"
    )


def test_a_recording_of_pure_silence_is_still_a_turn_somebody_is_holding() -> None:
    """The point: an empty turn with an owner waiting on it must still drain.

    The layer under the one above, and the reason four of these still fired in
    the full browser lane after that fix. The buffer throws an empty turn away —
    "a turn of pure silence persists and shows nothing" — which is right for an
    open microphone, where nobody asked for anything and there is nothing to
    answer. A held turn is not that. Its owner pressed a button, is holding a
    copy of the recording, and is waiting to be told it landed. Dropping it here
    means the assembler never drains, so it never says "I could not make that
    out", so the client keeps holding and the owner gets eight seconds of
    silence and then a backstop.

    Per-trace evidence from the full lane, four times a run, identical every
    time — a whole conversation containing nothing but this:

        08:53:41.320  voice.negotiate     success
        08:54:03.187  voice.turn_refused  no_progress  8000 ms  held_by=""
    """
    buffer = UserTurnBuffer()
    buffer.align_client_turn(MY_TURN)

    drained = buffer.drain()

    assert drained is not None, (
        "I held the button, said something the recogniser made nothing of, and "
        "the app dropped the whole turn on the floor — so it never told me it "
        "could not make it out, and my phone went on holding the recording"
    )
    assert drained.client_turn_id == MY_TURN, (
        "the turn drained without saying which message it was, so nothing can "
        "tell me the one I am still holding is the one that was answered"
    )
    assert drained.text == "", (
        "a recording with no words in it came back with words in it, which "
        "would put something I never said into my own conversation"
    )


def test_an_open_microphone_that_heard_nothing_is_still_dropped() -> None:
    """The point: this changes held turns only, not the live path.

    Nobody is waiting on silence from an open microphone — there is no button
    press, no held copy, no promise outstanding. Draining that would show an
    empty turn in the conversation and apologise for a message that was never
    sent.
    """
    buffer = UserTurnBuffer()

    assert buffer.drain() is None, (
        "the app answered a message I never spoke, so my conversation now has "
        "an apology in it for a silence it decided was mine"
    )


#: Longer than the window in which a decode may not have started yet, so the
#: wait is past the unconditional sit-through and is relying on the recogniser's
#: own in-flight marker to know work is happening.
THE_DECODE_RUNS_PAST_ITS_STARTING_WINDOW_S = 1.25
#: How long the words may still be on their way after the decode that produced
#: them has finished. The decode's bookkeeping clears the moment it returns, but
#: the words it found still have a push out of the recogniser and a frame hop to
#: make before they reach this relay. Measured on the four held turns of one
#: loaded run: 0.187, 0.208, 0.800 and 2.578 s. This is well inside that.
THE_WORDS_ARE_STILL_TRAVELLING_S = 0.75


def test_the_moment_between_a_decode_ending_and_its_words_arriving_is_not_silence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The point: a decode finishing is not the same as it finding nothing.

    The same mistake as the two above, from the third and last side. Those cover
    a decode that never ran and a decode still running; this is the seam between
    them. The recogniser's in-flight marker clears in the `finally` that ends the
    decode, but the words it found are not here yet — they still have a push out
    of the recogniser and a frame hop to make. A wait that asks "is anything
    happening right now" gets the answer "no" at exactly that instant, which is
    true of the end of every piece of work ever done.

    Caught in the browser lane on 2026-08-29 under host load. Four held turns,
    all four given up on as silent, all four with words already on their way:

        turn      decode ended   words arrived   the app gave up at
        a1b49edd     12.372          12.580          12.090
        d411e050     16.025          16.825          16.592
        7f68b451     12.216          14.794          14.350
        cf300f3f      9.612           9.799           9.896

    Every `voice.turn_ended` in that run reads `operation=silence_watch` and not
    one reads `operation=words`: the transcript branch ended no turn at all,
    because the watch had closed every one of them first. On `cf300f3f` the
    words were filed 97 ms before the watch declared the turn wordless.

    Downstream the owner pays twice. The turn is refused, and then the late
    words re-enter on a turn that no longer exists and start a second one, so
    the model is asked about the same sentence again and answers it over its own
    first reply.
    """
    relay = TurnRelay(ReplyModality(), ReplyLanguage())
    pushed = _captured(monkeypatch, relay)

    async def the_words_were_still_on_their_way() -> None:
        with _hearing_someone_out(MY_TURN):
            await relay.process_frame(_release_marker(MY_TURN), DOWN)
            await asyncio.sleep(THE_DECODE_RUNS_PAST_ITS_STARTING_WINDOW_S)
        # The decode is over and the words are in transit. Nothing is "happening"
        # anywhere the wait can see, and this is the whole window the defect
        # lives in.
        await asyncio.sleep(THE_WORDS_ARE_STILL_TRAVELLING_S)
        gave_up_early = [
            frame for frame in pushed if isinstance(frame, HeldTurnFinishedFrame)
        ]
        assert not gave_up_early, (
            "the app gave up on my turn in the moment between the recogniser "
            "finishing with my recording and the words it found reaching the "
            "rest of the app — so a sentence it had already made out perfectly "
            "came back as one it could not make out, and then arrived anyway"
        )
        await relay.process_frame(_words("I had a long day."), DOWN)
        await _within(
            PATIENCE_S,
            lambda: any(isinstance(frame, HeldTurnFinishedFrame) for frame in pushed),
        )

    asyncio.run(the_words_were_still_on_their_way())

    boundaries = [frame for frame in pushed if isinstance(frame, HeldTurnFinishedFrame)]
    assert len(boundaries) == 1, (
        "my turn should end exactly once, on its own words — instead it ended "
        f"{len(boundaries)} times, which is how one sentence gets answered twice"
    )


def test_a_decode_that_never_comes_back_does_not_hold_a_turn_open_for_ever(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The point: waiting on the recogniser is still a bounded wait.

    The fix for the seam above is to stop treating an instantaneous "nothing is
    happening" as silence. Done carelessly that hands the turn to the recogniser
    unconditionally, and a decode that hangs would hold the owner for ever —
    trading a turn wrongly refused for a turn never answered, which is the worse
    of the two. The bound is wall clock, and it is sized against the promise the
    client makes its owner, not against anything in this process.
    """
    from therapy.integrations.pipecat import pipeline

    monkeypatch.setattr(pipeline, "_A_TURN_MAY_BE_HELD_OPEN_FOR_S", 1.0)
    relay = TurnRelay(ReplyModality(), ReplyLanguage())
    pushed = _captured(monkeypatch, relay)

    async def the_recogniser_never_came_back() -> None:
        with _hearing_someone_out(MY_TURN):
            await relay.process_frame(_release_marker(MY_TURN), DOWN)
            await _within(
                PATIENCE_S,
                lambda: any(
                    isinstance(frame, HeldTurnFinishedFrame) for frame in pushed
                ),
            )

    asyncio.run(the_recogniser_never_came_back())

    assert [frame for frame in pushed if isinstance(frame, HeldTurnFinishedFrame)], (
        "the recogniser never came back and the app waited on it for ever, so "
        "my message was never answered and never refused either — I was left "
        "holding the phone with no way to know anything had gone wrong"
    )
