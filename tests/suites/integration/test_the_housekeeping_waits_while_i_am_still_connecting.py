"""Waiting to connect is waiting, and the tidying up has to respect it too.

The rule already written down next door is that the owner comes first: nothing
offline runs while somebody sits in silence waiting to be answered. What counts
as waiting, though, is a turn that has been *spoken* — and there is a stretch
before that where the owner is just as stuck and the app cannot see it at all.

Starting a conversation finalizes the last one, and finalizing means four
generations on the one model server this machine has. The owner then waits for
the new conversation to come up. Nothing has been said into it yet, so no turn
is owed an answer, so the gate looks at an empty set and calls it silence — and
lets a hundred seconds of summarising onto the machine at the exact moment the
app needs to answer ICE and DTLS on time.

Caught in the browser lane, where it moves between tests because it belongs to
none of them:

    03:49:11  the summary of the previous conversation starts (99.8 s)
    03:49:12  a conversation negotiates ... 03:49:58  "Connection failed"
    03:50:09  a conversation negotiates ... 03:50:39  "Connection failed"
    03:50:51  the summary finishes
    03:50:41  the next conversation negotiates, and is fine

Every conversation begun inside that window failed to come up; the ones on
either side of it were untouched. The server had answered the offer in each
case, so from its own side the negotiation succeeded and nothing was wrong.

From where the owner sits this is the app simply not starting: they open it,
and it says the network is at fault when the fault is that the app is busy
writing about the conversation they just finished.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Iterator

import pytest

from therapy.memory import summarizer
from therapy.voice import attention

pytestmark = pytest.mark.integration

#: Long enough to be sure the work really is being held rather than merely slow.
A_MOMENT_S = 0.3
#: Nothing here waits on real work, so anything approaching this is a hang.
PATIENCE_S = 10.0

MY_CONNECTION = "the-conversation-I-am-opening"


@pytest.fixture(autouse=True)
def nobody_waiting() -> Iterator[None]:
    """Start and end with an idle app, whatever the test does in between."""
    attention.the_owner_was_answered()
    attention.the_owner_is_connected()
    yield
    attention.the_owner_was_answered()
    attention.the_owner_is_connected()


def _record_dispatch(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Note the moment the completion actually reaches the model, and no more."""
    dispatched: list[float] = []

    async def note_the_dispatch(*args: object, **kwargs: object) -> str:
        dispatched.append(time.monotonic())
        return "a tidy summary"

    monkeypatch.setattr(summarizer, "_complete_openai_style", note_the_dispatch)
    return dispatched


async def _housekeeping() -> str:
    """One offline completion of the kind that runs when a conversation ends."""
    return await summarizer.complete("tidy this up", "we talked", provider="ollama")


def test_the_summary_of_my_last_chat_waits_while_my_next_one_connects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The point: opening a conversation is not the app's idle moment.

    This is the defect whole. The owner has said nothing yet — they cannot,
    there is no connection — so the gate sees no turn owed and treats the busiest
    moment in the app as its quietest. What it lets through is the work that
    stops the connection coming up at all.
    """
    dispatched = _record_dispatch(monkeypatch)
    # This test is about the connecting gate letting go, and a conversation
    # that has just come up is also held by the quiet gate beside it — for
    # ninety seconds, deliberately, since somebody who just opened a
    # conversation is about to speak into it. That second hold has its own two
    # tests; measuring both here would only make this one slower and vaguer
    # about which of them it caught.
    monkeypatch.setattr(attention, "_QUIET_MID_CONVERSATION_S", 0.0)

    async def open_a_conversation_and_tidy_up_at_once() -> None:
        attention.the_owner_is_connecting(MY_CONNECTION)
        tidying = asyncio.create_task(_housekeeping())
        await asyncio.sleep(A_MOMENT_S)
        held = list(dispatched)
        attention.the_owner_is_connected(MY_CONNECTION)
        await asyncio.wait_for(tidying, PATIENCE_S)
        assert not held, (
            "I was still waiting for my conversation to come up and the app "
            "started summarising the last one, so the connection I am waiting "
            "on is competing with a hundred seconds of writing and will tell me "
            "to check a network that is working perfectly well"
        )

    asyncio.run(open_a_conversation_and_tidy_up_at_once())

    assert dispatched, (
        "my conversation came up and the tidying never went ahead at all, so "
        "the app has stopped writing anything down about my last conversation"
    )


def test_a_conversation_coming_up_counts_as_me_waiting() -> None:
    """The point: the signal says so plainly, before anything acts on it.

    The gate reads one question — is somebody sitting in silence waiting on this
    app — and the honest answer while a conversation is being established is
    yes. Someone waiting to speak is waiting.
    """
    attention.the_owner_is_connecting(MY_CONNECTION)

    assert attention.the_owner_is_waiting(), (
        "I am sitting here watching it say connecting and the app does not "
        "count me as waiting for anything, so it is about to start work that "
        "will keep me here"
    )


def test_once_i_am_through_the_paperwork_is_free_to_go_ahead() -> None:
    """The point: this holds work back, it does not cancel it.

    The tidying still has to happen — a conversation nobody ever writes down is
    one the app has forgotten. Connecting is a moment, and the signal has to end
    with it rather than outlast it.
    """
    attention.the_owner_is_connecting(MY_CONNECTION)
    attention.the_owner_is_connected(MY_CONNECTION)

    assert not attention.the_owner_is_waiting(), (
        "my conversation is up and running and the app still thinks I am "
        "waiting to connect, so it will never write down the last one"
    )


def test_a_connection_that_never_comes_up_does_not_hold_the_paperwork_for_ever(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The point: bounded, because this is the third flag of its kind.

    Twice already a note meaning "something is happening" has had no path back
    to false and quietly stopped part of this app for the life of the process.
    A connection that fails is exactly the case where nothing arrives to clear
    it — the owner walks away, and the app must still tidy up eventually.
    """
    attention.the_owner_is_connecting(MY_CONNECTION)
    # Pushed rather than waited out: the allowance is generous by design and the
    # suite should not pay for the app's patience out of its own wall clock.
    monkeypatch.setattr(attention, "_CONNECTING_MAY_TAKE_S", 0.0)

    assert not attention.the_owner_is_waiting(), (
        "a conversation that never came up is still counted as me waiting, so "
        "the app will not write down another word about anything until it is "
        "restarted"
    )
