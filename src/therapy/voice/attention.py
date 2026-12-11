"""Whether somebody is waiting on this app right now, so slow work can wait too.

Everything here runs on one machine: the recogniser, the model and the voice
all queue behind the same handful of cores, and so does every piece of tidying
up the app decides to do for itself. Nothing coordinated them, so they simply
overlapped — and the overlap is not exotic. Starting a new conversation
finalizes the old one, which sets four separate completions going; speaking
into the new conversation a second later puts the owner's reply behind all of
them, and they sit in silence holding a phone for the sum of the two.

The rule is only that the owner comes first. This module is the one place that
knows they are waiting, kept deliberately small: the voice pipeline says when a
turn is owed an answer, offline work asks before spending the machine, and
nothing here decides anything else.

It is a courtesy, not a lock. Waiting is bounded, because a turn that never
settles must not stop the app writing summaries for the rest of its life.
"""

from __future__ import annotations

import asyncio
import contextlib
import threading
from collections.abc import AsyncGenerator
from typing import TYPE_CHECKING

from therapy.observability import clock
from therapy.voice import foreground

if TYPE_CHECKING:
    from therapy.voice.workers.arbitration import ArbitrationBounds

#: How long the housekeeping defers to a turn before going ahead regardless.
#: Only a guard against a pipeline that died without settling its turn, so it
#: sits well beyond the longest answer the app is willing to wait for. It was
#: 45s, on the reasoning that a turn owed that long is stuck rather than slow —
#: but the backstop that would have spoken for it counts quiet, not age, and a
#: reply resets that count on every token. A turn is legitimately owed for a
#: minute and more while the model writes, and firing then put a second
#: generation on the machine at the busiest moment there is.
_HOUSEKEEPING_MAY_WAIT_S = 300.0
#: How often the wait looks up. Coarse on purpose: nobody is waiting on the
#: work being held back, and this costs nothing between checks.
_LOOK_AGAIN_S = 0.05

#: How long a job queues behind another before going ahead anyway. Generous,
#: because the thing it is queueing behind is a whole generation and there is
#: no harm in waiting out several of them; it is here so that one job wedged
#: open cannot silently stop the app tidying up ever again.
_HOUSEKEEPING_MAY_QUEUE_S = 300.0

#: How long a conversation may be coming up before housekeeping stops waiting
#: for it. Bounded, and deliberately so: this is the third note of its kind in
#: the voice path, and the two before it both had no way back to false and both
#: ended up stopping part of the app for the life of the process. A connection
#: is the case where nothing arrives to clear the note — it fails, the owner
#: walks away, and the tidying still has to happen eventually. The client gives
#: up on its own around thirty seconds (two ten-second offers, then a
#: twelve-second recovery), so anything still marked as coming up well past that
#: is not a conversation anybody is still waiting for.
_CONNECTING_MAY_TAKE_S = 45.0

#: How long the machine is left alone after a conversation ends. The gate can
#: only decide at the moment a job asks to start, and there is one ordering it
#: cannot help with: the tidying begins first and the owner opens the next
#: conversation a second later, into a machine already spoken for. Nothing is
#: waiting on a summary and this app is used a few minutes a day, so the cost of
#: waiting is nil; the cost of not waiting was a conversation that could not be
#: opened at all. Comfortably longer than the client's own twelve-second
#: recovery budget, because a connection that spends that budget inside the
#: contention has already given up by the time the machine comes back.
_SETTLE_AFTER_A_CONVERSATION_S = 30.0

#: How quiet an open conversation must go before housekeeping will start into
#: it. The gates above ask whether a turn is owed *right now*, which is true
#: only while the owner is actually waiting — so between two turns, while they
#: are reading the last answer or thinking about the next thing to say, the
#: machine reads as free and the tidying starts. It is then evicted a few
#: seconds later when they speak, and the generation it had begun is thrown
#: away. Nothing is broken by that, but nothing is gained either: the work is
#: paid for twice and the owner still meets a busy machine.
#:
#: So an open conversation counts as somebody being around, not merely somebody
#: mid-sentence, and the tidying waits for a real lull rather than a gap. It is
#: measured from the last turn, or from the moment the conversation opened when
#: nothing has been said in it yet — a conversation just opened is the most
#: likely thing there is to be spoken into.
#:
#: Bounded like everything else here, and by the same wait that bounds the rest
#: (`_HOUSEKEEPING_MAY_WAIT_S`): a conversation whose ending is never announced
#: — a crash, a connection that dies unnoticed — would otherwise be a note with
#: no way back to false, and this module has been bitten by exactly that twice.
_QUIET_MID_CONVERSATION_S = 90.0

_turns_owed_an_answer: set[str] = set()
#: Conversations currently open, against the moment each came up. Distinct from
#: `_connections_coming_up`, which covers only the establishing phase and is
#: cleared the instant a conversation is up.
_conversations_open: dict[str, float] = {}
#: When a turn last began or ended, so a lull can be measured from it.
_the_last_turn_stirred_at: float | None = None
#: When the last conversation ended, or None if none has this run.
_the_last_conversation_ended_at: float | None = None
#: Conversations being established, against the moment each was begun. Waiting
#: to speak is waiting: until this was here, the gate read an empty set of owed
#: turns during a connection — when by definition nothing has been said yet —
#: and called the busiest moment in the app its quietest.
_connections_coming_up: dict[str, float] = {}
_lock = threading.Lock()
#: Set between taking a turn at the machine and giving it back. A plain flag
#: rather than an asyncio primitive: these jobs are started from more than one
#: event loop over the life of the process, and a lock belongs to the loop it
#: was first awaited on.
_a_job_is_under_way = False


def the_owner_spoke(turn_id: str) -> None:
    """Note that a voice message is owed an answer, from now until it gets one.

    Words arriving are also the proof that the conversation came up, so this is
    where the note about connecting comes off. Nothing else observes the moment
    the peer is really established — the answer goes back long before ICE and
    DTLS finish — and a turn now owed keeps the machine clear anyway, so the two
    hand over cleanly rather than both holding.
    """
    global _the_last_turn_stirred_at
    with _lock:
        _turns_owed_an_answer.add(turn_id)
        _connections_coming_up.clear()
        _the_last_turn_stirred_at = clock.now()
    _tell_the_arbiter("spoke", turn_id)


def the_owner_was_answered(turn_id: str | None = None) -> None:
    """Note that a turn is settled — or, with no id, that none is outstanding.

    The clear-all is the honest form for the end of a reply: the pipeline knows
    it has finished answering, and not always which of the turns it just
    answered. Forgetting a turn twice is fine; remembering one for ever is not,
    which is why every path out of a turn comes through here.
    """
    global _the_last_turn_stirred_at
    with _lock:
        if turn_id is None:
            _turns_owed_an_answer.clear()
        else:
            _turns_owed_an_answer.discard(turn_id)
        _the_last_turn_stirred_at = clock.now()
    _tell_the_arbiter("answered", turn_id)


def the_owner_is_connecting(connection_id: str) -> None:
    """Note that a conversation is being established, and somebody is watching it."""
    with _lock:
        _connections_coming_up[connection_id] = clock.now()
    _tell_the_arbiter("connecting", None)


def the_owner_is_connected(connection_id: str | None = None) -> None:
    """Note that a conversation is up — or, with no id, that none is coming up.

    The clear-all is for the same reason the answered side has one: a shutdown
    knows it has no conversations left without knowing which ids it had.
    """
    with _lock:
        if connection_id is None:
            _connections_coming_up.clear()
            _conversations_open.clear()
        else:
            _connections_coming_up.pop(connection_id, None)
            _conversations_open[connection_id] = clock.now()
    _tell_the_arbiter("connected", None)


def the_conversation_ended() -> None:
    """Note that a conversation just finished, so its tidying can wait a while."""
    global _the_last_conversation_ended_at
    with _lock:
        _the_last_conversation_ended_at = clock.now()
        _conversations_open.clear()
    _tell_the_arbiter("conversation_ended", None)


def forget_the_last_conversation_ending() -> None:
    """Drop the settling period — the machine is free as far as this is concerned."""
    global _the_last_conversation_ended_at
    with _lock:
        _the_last_conversation_ended_at = None


def the_dust_is_still_settling() -> bool:
    """Did a conversation end recently enough that the next one may be opening?"""
    with _lock:
        ended_at = _the_last_conversation_ended_at
    if ended_at is None:
        return False
    return clock.now() - ended_at < _SETTLE_AFTER_A_CONVERSATION_S


async def after_the_dust_has_settled() -> None:
    """Leave the machine alone for a moment after a conversation ends."""
    waited = 0.0
    while the_dust_is_still_settling() and waited < _SETTLE_AFTER_A_CONVERSATION_S:
        await asyncio.sleep(_LOOK_AGAIN_S)
        waited += _LOOK_AGAIN_S


def the_owner_is_waiting() -> bool:
    """Is somebody sitting in silence waiting for this app to say something?

    Asked of the arbiter too when there is one: the owner may be waiting in another
    process (C2 LD22). This process's own turns still count before it echoes them,
    so a lost echo cannot let housekeeping here run through one.
    """
    arbiter = foreground.current()
    if arbiter is not None and arbiter.owner_waiting:
        return True
    with _lock:
        if _turns_owed_an_answer:
            return True
        # Read against the clock rather than merely counted, so that a
        # conversation which never came up stops holding the tidying back.
        now = clock.now()
        return any(
            now - begun_at < _CONNECTING_MAY_TAKE_S
            for begun_at in _connections_coming_up.values()
        )


def a_conversation_is_stirring() -> bool:
    """Is a conversation open and too recently active to start work into?

    Deliberately not the same question as `the_owner_is_waiting`. That one is
    about this instant — a turn owed an answer right now. This one is about
    whether somebody is *around*: a conversation is open, and either a turn
    moved in it lately or it only just came up.
    """
    with _lock:
        if not _conversations_open:
            return False
        stirred_at = max(_conversations_open.values())
        if _the_last_turn_stirred_at is not None:
            stirred_at = max(stirred_at, _the_last_turn_stirred_at)
    return clock.now() - stirred_at < _QUIET_MID_CONVERSATION_S


async def after_the_conversation_has_gone_quiet(
    *, at_most_s: float | None = None
) -> float:
    """Hold housekeeping out of an open conversation until it has gone quiet.

    Returns how long it held. Bounded by the same limit as the wait for a turn,
    and for a stronger reason: a conversation is closed by an announcement, and
    an announcement is a thing that can fail to arrive. A pipeline that dies
    without saying so would otherwise leave a conversation open for the life of
    the process, and this app would never write another summary.
    """
    limit = _HOUSEKEEPING_MAY_WAIT_S if at_most_s is None else at_most_s
    waited = 0.0
    while a_conversation_is_stirring() and waited < limit:
        await asyncio.sleep(_LOOK_AGAIN_S)
        waited += _LOOK_AGAIN_S
    return waited


async def after_the_owner_has_been_answered(*, at_most_s: float | None = None) -> float:
    """Hold slow, unwatched work until the owner has their answer.

    Returns how long it held, so a caller that cares can say so. Polling rather
    than waiting on an event, because the turns being tracked are started and
    finished from a pipeline that does not share this module's loop, and a
    twentieth of a second of lateness on work nobody is waiting for is not
    worth the machinery of getting that right.
    """
    limit = _HOUSEKEEPING_MAY_WAIT_S if at_most_s is None else at_most_s
    waited = 0.0
    while the_owner_is_waiting() and waited < limit:
        await asyncio.sleep(_LOOK_AGAIN_S)
        waited += _LOOK_AGAIN_S
    return waited


@contextlib.asynccontextmanager
async def my_turn_at_the_machine(kind: str = "housekeeping") -> AsyncGenerator[None]:
    """Hold one piece of housekeeping back until the machine is free for it.

    Two rules, in that order: one job at a time, and not while the owner is
    waiting. The queue is the half that the gate on its own could not do
    anything about — finalizing a conversation sets summary, recap, title and
    facts going at the same moment, and four generations on one model server
    are worse than four times one, because they take it away from each other in
    turns. Whatever of that is still running when the owner speaks is then
    competing with their reply, and no amount of deferring the *start* of these
    jobs helps once they have all started.

    Dropping a job already under way was the other thing I tried, and it is
    worse: cancelling a local generation does not give the machine back
    anywhere near as fast as starting it again takes it, so the work doubles,
    and a job longer than the gap between two turns never finishes at all.
    Queueing wastes nothing. Nobody is waiting on any of this.

    With an arbiter, all of the above is its decision, for every process at once
    (C2 I14): `kind` names the call in its queue.
    """
    global _a_job_is_under_way
    arbiter = foreground.current()
    if arbiter is not None:
        async with arbiter.turn_at_the_machine(kind):
            yield
        return
    queued_at = clock.now()
    while _a_job_is_under_way and clock.now() - queued_at < _HOUSEKEEPING_MAY_QUEUE_S:
        await asyncio.sleep(_LOOK_AGAIN_S)
    _a_job_is_under_way = True
    try:
        # Asked again here, and not only before queueing: waiting for a turn of
        # its own is exactly when the owner is most likely to have started
        # talking, and a job that queued in silence must not walk straight into
        # the reply it was meant to keep out of the way of.
        # Settling first, then the owner: a conversation that just ended is the
        # likeliest thing there is to be followed by another one opening, and
        # deciding only at the moment a job starts is too early to catch it.
        # Once the wait is over, the owner may well have arrived during it, so
        # the second question is asked after the first and not instead of it.
        await after_the_dust_has_settled()
        await after_the_owner_has_been_answered()
        # Last, and about a longer span than either of the two above: they ask
        # whether this instant is busy, and between two turns it is not. An
        # open conversation is somebody sitting there, so the tidying waits for
        # a lull in it rather than for the gap while they think.
        await after_the_conversation_has_gone_quiet()
        yield
    finally:
        # Even when the job raised. Everything behind it in the queue is
        # waiting on this line; a turn never given up would stop the app
        # writing anything down for the rest of the day.
        _a_job_is_under_way = False


def arbitration_bounds() -> ArbitrationBounds:
    """Each wait above, as main applies it to every process (C2 §6.6)."""
    from therapy.voice.workers.arbitration import ArbitrationBounds

    return ArbitrationBounds(
        connecting_s=_CONNECTING_MAY_TAKE_S,
        settle_s=_SETTLE_AFTER_A_CONVERSATION_S,
        quiet_s=_QUIET_MID_CONVERSATION_S,
        wait_s=_HOUSEKEEPING_MAY_WAIT_S,
        queue_s=_HOUSEKEEPING_MAY_QUEUE_S,
    )


def _tell_the_arbiter(activity: foreground.Activity, turn_id: str | None) -> None:
    arbiter = foreground.current()
    if arbiter is not None:
        arbiter.report(activity, turn_id)
