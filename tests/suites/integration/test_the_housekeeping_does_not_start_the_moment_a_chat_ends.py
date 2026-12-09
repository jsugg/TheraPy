"""The moment a conversation ends is the worst moment to start writing about it.

The gate next door holds housekeeping back while the owner is waiting, and it now
counts a conversation coming up as waiting. It can only ever decide that at the
moment a job asks to start, though, and there is one ordering it cannot help
with: the tidying begins first, and the owner opens the next conversation a
second or two later. By then the machine is already gone.

Measured in the browser lane, with the summary's start recovered from its own
duration:

    07:08:00.556  the summary of the conversation just ended begins (14.65 s)
    07:08:02.261  the next conversation negotiates    <- 1.7 s later
    07:08:15.208  the summary finishes
    07:08:32.742  the conversation gives up: "Connection failed"

The overlap is 12.9 s of a thirty-second budget, and the only model work running
during that failed connect was housekeeping — no reply to anybody. It does not
recover once the machine frees up, either, because the client's own recovery
budget is twelve seconds and it spent all of them inside the contention; by the
time the summary ended it had already stopped trying.

So the rule here is about *when*, not about who is waiting: after a conversation
ends, leave the machine alone for a while. This app is used a few minutes a day
and nobody is waiting on a summary, whereas the owner opening another
conversation straight away is the single most likely thing to happen next.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Iterator

import pytest

from therapy.memory import summarizer
from therapy.voice import attention

pytestmark = pytest.mark.integration

#: Long enough to be sure the work is being held rather than merely slow.
A_MOMENT_S = 0.3
#: Nothing here waits on real work, so anything approaching this is a hang.
PATIENCE_S = 10.0


@pytest.fixture(autouse=True)
def a_quiet_machine() -> Iterator[None]:
    """Start and end with nothing waiting and no conversation just ended."""
    attention.the_owner_was_answered()
    attention.the_owner_is_connected()
    attention.forget_the_last_conversation_ending()
    yield
    attention.the_owner_was_answered()
    attention.the_owner_is_connected()
    attention.forget_the_last_conversation_ending()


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


def test_the_summary_does_not_start_the_instant_the_conversation_does(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The point: the app leaves the machine alone for a moment afterwards.

    This is the defect. Nobody is waiting yet when the tidying starts — the
    owner has not opened the next conversation, so there is nothing for the gate
    to see — and a second later they do, into a machine that is already busy for
    the next fifteen seconds. Deciding at the start is too early to help; the
    only thing that does is not starting so soon.
    """
    dispatched = _record_dispatch(monkeypatch)

    async def a_conversation_ends_and_the_owner_opens_another() -> None:
        attention.the_conversation_ended()
        tidying = asyncio.create_task(_housekeeping())
        await asyncio.sleep(A_MOMENT_S)
        started_straight_away = list(dispatched)
        # What the owner does next, a moment later, into whatever is left of the
        # machine — which is the whole point of holding the tidying back.
        attention.forget_the_last_conversation_ending()
        await asyncio.wait_for(tidying, PATIENCE_S)
        assert not started_straight_away, (
            "my conversation had barely ended and the app was already spending "
            "the machine writing about it, so the one I open next has to fight "
            "it for the cores and tells me to check my network instead"
        )

    asyncio.run(a_conversation_ends_and_the_owner_opens_another())

    assert dispatched, (
        "the quiet came and the tidying still never ran, so nothing about my "
        "last conversation was ever written down"
    )


def test_nothing_is_held_back_when_no_conversation_has_just_ended(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The point: this delays the work that follows a chat, not all work.

    Housekeeping runs for other reasons than a conversation ending, and a
    blanket wait would make the app slow to write anything down at all — the
    failure this whole gate was built to avoid, arrived at from the other side.
    """
    dispatched = _record_dispatch(monkeypatch)

    async def nothing_has_ended_recently() -> None:
        await asyncio.wait_for(_housekeeping(), PATIENCE_S)

    asyncio.run(nothing_has_ended_recently())

    assert dispatched, (
        "no conversation had just ended and the app held the tidying back "
        "anyway, so it is now slow to write down everything it ever learns"
    )


def test_the_settling_gives_up_rather_than_never_tidying_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The point: bounded, like every other wait in this module.

    A conversation that ends and is never followed by another must still get
    written down. The wait is a courtesy to the owner's next conversation, not a
    condition for doing the work at all.
    """
    dispatched = _record_dispatch(monkeypatch)
    attention.the_conversation_ended()
    # Pushed rather than waited out: the settle is generous by design and the
    # suite should not pay for the app's patience out of its own wall clock.
    monkeypatch.setattr(attention, "_SETTLE_AFTER_A_CONVERSATION_S", 0.0)

    asyncio.run(asyncio.wait_for(_housekeeping(), PATIENCE_S))

    assert dispatched, (
        "the settling period never ended and the summary of my conversation "
        "is still waiting to be written, which is how the app quietly forgets "
        "whole conversations"
    )
