"""Tidying up after an old conversation must not slow down the live one.

There is one machine here and one model server on it. Answering a voice message
costs it fifteen to thirty seconds of generation; writing the summary, recap,
title and facts of a conversation that has just ended costs it about the same
again, four times over. Nothing coordinates the two, so they simply share the
CPU — and the moment they overlap is not a rare one, it is the most ordinary
moment in the app: the owner starts a new conversation, which finalizes the old
one, and then immediately speaks into the new one.

That is what the real-pipeline browser lane keeps catching. Run alone, a turn is
answered in about half a minute. Run in a lane where each test finalizes the
previous conversation first, the same turn takes longer than the owner would
ever wait, and the tests that assert an answer arrives at all time out. Neither
side is broken on its own; they are only both running.

So the rule this file holds the app to: the owner comes first. Housekeeping is
work with nobody waiting on it, and it can happen in the silence afterwards —
of which this app has a great deal, being used a few minutes a day.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Iterator

import pytest

from therapy.memory import summarizer
from therapy.voice import attention

pytestmark = pytest.mark.integration

#: Long enough to be sure the call really is being held rather than merely slow.
A_MOMENT_S = 0.3
#: Nothing here waits on real work, so anything approaching this is a hang.
PATIENCE_S = 10.0


@pytest.fixture(autouse=True)
def nobody_waiting() -> Iterator[None]:
    """Start and end with an idle app, whatever the test does in between."""
    attention.the_owner_was_answered()
    yield
    attention.the_owner_was_answered()


def _record_dispatch(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Note the moment the completion actually reaches the model, and no more.

    Stopping at the provider boundary on purpose: what is being asserted is
    *when* the machine is asked to do the work, and a real request would make
    that the model server's answer rather than this app's.
    """
    dispatched: list[float] = []

    async def note_the_dispatch(*args: object, **kwargs: object) -> str:
        dispatched.append(time.monotonic())
        return "a tidy summary"

    monkeypatch.setattr(summarizer, "_complete_openai_style", note_the_dispatch)
    return dispatched


async def _housekeeping() -> str:
    """One offline completion of the kind that runs when a conversation ends."""
    return await summarizer.complete("tidy this up", "we talked", provider="ollama")


def test_the_summary_of_my_last_chat_waits_until_i_have_my_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The point: my answer is not made slower by yesterday's paperwork.

    From where the owner sits this is the whole of it — they pressed the button
    and are holding a phone in silence. Whatever else the app has decided to do
    with itself, it can do afterwards.
    """
    dispatched = _record_dispatch(monkeypatch)

    async def scenario() -> bool:
        attention.the_owner_spoke("turn-1")
        tidying = asyncio.create_task(_housekeeping())
        await asyncio.sleep(A_MOMENT_S)
        held_back = not dispatched

        attention.the_owner_was_answered("turn-1")
        await asyncio.wait_for(tidying, timeout=PATIENCE_S)
        return held_back

    held_back = asyncio.run(scenario())

    assert held_back, (
        "I was waiting for an answer and the app started summarising an old "
        "conversation on the same machine instead"
    )
    assert dispatched, "the summary was postponed and then never written at all"


def test_the_paperwork_still_gets_done_when_a_turn_never_settles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The point: a turn that goes wrong must not stop the app tidying up for ever.

    Waiting for the owner is a courtesy, not a lock. A turn that is never
    answered — the connection dropped, the recogniser fell over — would
    otherwise leave every summary, title and recap unwritten from then on, and
    the owner would find out days later as a history with no titles in it.
    """
    monkeypatch.setattr(attention, "_HOUSEKEEPING_MAY_WAIT_S", A_MOMENT_S)
    dispatched = _record_dispatch(monkeypatch)

    async def scenario() -> None:
        attention.the_owner_spoke("turn-that-never-settles")
        await asyncio.wait_for(_housekeeping(), timeout=PATIENCE_S)

    asyncio.run(scenario())

    assert dispatched, (
        "one turn was left unanswered and the app stopped doing its housekeeping"
    )


def test_nothing_is_held_up_when_i_am_not_waiting_for_anything(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The point: the quiet hours are when this work is supposed to happen.

    A gate that also fires when nobody is waiting would turn every summary into
    a delay, which is the same bill paid at a different time. This app is used a
    few minutes a day; the rest of it is exactly the room this work needs.
    """
    dispatched = _record_dispatch(monkeypatch)

    async def scenario() -> float:
        started = time.monotonic()
        await asyncio.wait_for(_housekeeping(), timeout=PATIENCE_S)
        return time.monotonic() - started

    took = asyncio.run(scenario())

    assert dispatched, "the housekeeping never reached the model"
    assert took < A_MOMENT_S, (
        f"nobody was waiting for anything and the app still sat on its own "
        f"housekeeping for {took:.2f}s"
    )


def test_the_paperwork_is_done_one_job_at_a_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The point: ending a conversation must not start four generations at once.

    Finalizing dispatches the summary, the recap, the title and the facts
    together. There is one model server, and four generations on it are not
    four times slower than one — they are worse than that, because they take
    the machine away from each other in turns. Whatever is left running when
    the owner starts talking is then competing with their reply.

    Doing them one after another costs nobody anything: no one is waiting on
    any of them, and the app has hours of quiet to spend.
    """
    at_the_machine = 0
    most_at_once = 0

    async def a_slow_summary(*args: object, **kwargs: object) -> str:
        nonlocal at_the_machine, most_at_once
        at_the_machine += 1
        most_at_once = max(most_at_once, at_the_machine)
        await asyncio.sleep(A_MOMENT_S)
        at_the_machine -= 1
        return "a tidy summary"

    monkeypatch.setattr(summarizer, "_complete_openai_style", a_slow_summary)

    async def scenario() -> list[str]:
        finishing_up = [_housekeeping() for _ in range(4)]
        return await asyncio.wait_for(asyncio.gather(*finishing_up), timeout=PATIENCE_S)

    written = asyncio.run(scenario())

    assert written == ["a tidy summary"] * 4, (
        "the app queued up its paperwork and then left some of it undone"
    )
    assert most_at_once == 1, (
        f"finishing a conversation put {most_at_once} generations on the one "
        f"model server at the same time, and they only slow each other down"
    )


def test_one_piece_of_paperwork_going_wrong_does_not_stop_the_rest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The point: a failed summary must not take the queue down with it.

    Everything after it in the queue is waiting for its turn. If a job that
    raises never gives that turn up, the app stops writing anything down from
    then on — the same silent, days-later failure as waiting for a turn that
    never settles, arrived at from the other side.
    """
    dispatched: list[str] = []

    async def one_that_blows_up(*args: object, **kwargs: object) -> str:
        dispatched.append("boom")
        raise RuntimeError("the model server was not there")

    monkeypatch.setattr(summarizer, "_complete_openai_style", one_that_blows_up)

    async def scenario() -> None:
        with pytest.raises(RuntimeError):
            await asyncio.wait_for(_housekeeping(), timeout=PATIENCE_S)
        monkeypatch.setattr(summarizer, "_complete_openai_style", _a_tidy_summary)
        await asyncio.wait_for(_housekeeping(), timeout=PATIENCE_S)

    asyncio.run(scenario())

    assert dispatched == ["boom"], "the failing job was not the one that failed"


async def _a_tidy_summary(*args: object, **kwargs: object) -> str:
    """A completion that works, for use after one that did not."""
    return "a tidy summary"


def test_the_app_waits_out_a_slow_answer_rather_than_a_short_clock() -> None:
    """The point: the courtesy must outlast the reply, or it is worst when it counts.

    The wait has a ceiling so that a turn which never settles cannot stop the
    app tidying up for the rest of its life. That ceiling used to be 45s, on
    the reasoning that a turn still owed after 45s is not slow but stuck,
    because the backstop would have spoken for it by then.

    That reasoning is wrong, and the browser lane shows how: the backstop
    counts *quiet*, not age, and a reply being written resets it on every
    token. A turn can be legitimately owed for a minute and more while the
    model works — which is precisely when the machine is busiest, and exactly
    the moment the old ceiling chose to start a second generation alongside it.

    So the ceiling has to sit beyond the longest answer the app is willing to
    wait for, or it fires only in the cases it was meant to protect.
    """
    #: What the browser lane gives a real answer before calling it a failure.
    #: The two numbers are not related by anything but this rule, which is why
    #: it is written down: lower the ceiling under it and the housekeeping goes
    #: back to competing with the slowest replies, silently.
    the_longest_answer_worth_waiting_for_s = 75.0

    # Read by its private name on purpose. The ceiling is the app's own business
    # and publishing it so a test could read it would be this test dictating the
    # shape of the module it is watching.
    assert (
        attention._HOUSEKEEPING_MAY_WAIT_S > the_longest_answer_worth_waiting_for_s  # pyright: ignore[reportPrivateUsage]
    ), (
        f"the app gives up on waiting for my answer after "
        f"{attention._HOUSEKEEPING_MAY_WAIT_S:.0f}s and starts summarising an "  # pyright: ignore[reportPrivateUsage]
        f"old conversation on the same machine, while an answer I would still "
        f"have waited {the_longest_answer_worth_waiting_for_s:.0f}s for is "
        f"being written"
    )
