"""A turn waiting to be answered is not kept waiting by an unrelated recording.

Every turn taken in gets a backstop: if nothing is working on it for long
enough, the app says so out loud rather than leaving the owner holding a bubble
that never stops saying it is waiting. What ends that wait is quiet, and the
backstop is careful about what counts as quiet — a decode makes no frames move,
so a backstop that only watched frames once refused the very sentence it was in
the middle of understanding.

The fix for that counted decodes. It counted *all* of them, in one number for
the whole process, and asked "is anything being understood right now?" — which
is a different question from the one the backstop needs answered. The machine
being busy is not the same as the machine being busy with *this* turn.

So a turn nothing will ever answer stays open for as long as any other
recording anywhere is being decoded. That needs no unusual load: an owner who
speaks again while waiting supplies it themselves, and so does a reconnect that
leaves the previous pipeline decoding. The turn the app has quietly given up on
is exactly the one most likely to have another recording arriving behind it.

The owner's version of this is the whole point of the app failing: they spoke,
the app said it had the recording, and then nothing — no answer, and not even
the apology that exists so there is always something.
"""

from __future__ import annotations

import pytest

# Reached for by their private names on purpose. They are the pipeline's own
# bookkeeping about work in progress, and the alternative — publishing them so
# a test can call them — would be this file dictating the shape of the module
# it is watching.
from therapy.integrations.pipecat.pipeline import (
    _hearing_someone_out,  # pyright: ignore[reportPrivateUsage]
    _still_being_understood,  # pyright: ignore[reportPrivateUsage]
)

pytestmark = [pytest.mark.integration]

MY_TURN = "the-turn-I-am-waiting-on"
SOMEONE_ELSES = "a-recording-that-has-nothing-to-do-with-me"


def test_my_turn_is_not_held_open_by_a_recording_that_is_not_mine() -> None:
    """The point: another turn's decode does not count as progress on mine.

    This is the whole defect in two lines. While that other decode runs, my
    turn's backstop is told work is happening and resets its patience — every
    quarter second, for as long as anything else is being understood. A turn
    nothing is ever going to answer is held open by traffic it has no
    relationship to, and the guarantee that every turn gets *something* back
    quietly stops being one.
    """
    with _hearing_someone_out(SOMEONE_ELSES):
        assert not _still_being_understood(MY_TURN), (
            "the app was busy understanding a recording that was not mine, and "
            "counted that as progress on my message — so the backstop that "
            "exists to always tell me something kept deciding to wait longer"
        )


def test_my_own_recording_still_counts_as_work_on_my_turn() -> None:
    """The point: the fix above must not bring back the bug it is built on.

    Narrowing "is anything being decoded" to "is *this* turn being decoded" is
    one mistake away from narrowing it to nothing, and that mistake restores
    the original failure exactly: the backstop refuses the sentence it is in
    the middle of understanding, the words arrive a moment later anyway, and
    the owner is shown their message twice — once as a failure.
    """
    with _hearing_someone_out(MY_TURN):
        assert _still_being_understood(MY_TURN), (
            "my own recording was being turned into words and the app did not "
            "count that as working on my message, so it is about to tell me it "
            "could not make out the sentence it is still reading"
        )


def test_a_recording_nobody_has_named_still_holds_every_turn_open() -> None:
    """The point: where the app cannot tell whose recording it is, it waits.

    Not every decode is aligned to a client turn — an utterance can reach the
    recogniser before anything has said which message it belongs to. Guessing
    "not mine" there would refuse a turn that is being understood right now,
    which is the original bug arrived at from the other side, so an unnamed
    recording keeps its old meaning and holds everything open.

    Waiting too long is a bubble that settles late. Refusing too early is the
    owner being told their sentence was not heard while it is being read.
    """
    with _hearing_someone_out(None):
        assert _still_being_understood(MY_TURN), (
            "a recording was being understood and the app could not tell whose "
            "it was, so it guessed it was not mine and got ready to tell me I "
            "had not been heard"
        )


def test_nothing_is_being_understood_once_the_recording_is_done() -> None:
    """The point: the count comes back down, including for the named turns.

    A register that only ever grows holds every turn open for the rest of the
    process's life, which is the same outage as the one above and harder to
    see — it starts working and then stops, hours in.
    """
    with _hearing_someone_out(MY_TURN):
        pass

    assert not _still_being_understood(MY_TURN), (
        "the recording finished and the app still thinks it is being "
        "understood, so my turn will never be settled by the backstop"
    )
