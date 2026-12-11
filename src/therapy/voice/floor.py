"""Who the machine is working for right now: the owner, or the housekeeping.

The reply model runs on one server that answers one request at a time, and the
recogniser and the voice share the same handful of cores. Everything the owner
waits on goes through that queue — and so does everything this app does for
itself once a conversation ends: a summary, a distillation, a recap, a title,
each of them tens of seconds of the same model.

Measured on the owner's machine: a sentence spoken into a fresh conversation
came back in thirteen seconds with nothing else running, and in sixty-nine with
the previous conversation being written up behind it. Nothing had failed. The
owner was standing in a queue behind their own paperwork.

This module is the one fact that fixes it: whether somebody is waiting to be
answered. The pipeline says so the moment a turn stops being spoken and stops
saying so once the answer is out; the finalizer reads it and stays out of the
way. Framework-free runtime state, single event loop, like `live` beside it.

Once more than one process shares the machine, the owner may be waiting in another
one, so a hold is also told to the arbiter and the question is asked of it
(`therapy.voice.foreground`, C2 LD22). A hold of this process's own still counts
before the arbiter has echoed it: a lost echo must not let housekeeping here run
through a turn waited on here.
"""

from __future__ import annotations

from therapy.observability import clock
from therapy.voice import foreground

#: When somebody took the floor, one entry per turn being waited on.
_waiting: dict[object, float] = {}

#: Past this, a hold is not a turn any more — it is a connection that died
#: holding one. The owner cannot still be waiting on a sentence from two
#: minutes ago: either it was answered, or they have put the phone down and
#: gone. A pocketed phone must not stop this app ever writing another title,
#: so the floor lets itself go rather than trusting every path to give it back.
_LONGEST_ANY_TURN_TAKES_S = 120.0


def take() -> object:
    """Say that somebody is now waiting to be answered; keep the receipt."""
    token = object()
    _waiting[token] = clock.now()
    arbiter = foreground.current()
    if arbiter is not None:
        arbiter.hold_taken(token, _LONGEST_ANY_TURN_TAKES_S)
    return token


def give_back(token: object) -> None:
    """Say that the turn this receipt stands for has been answered."""
    _waiting.pop(token, None)
    arbiter = foreground.current()
    if arbiter is not None:
        arbiter.hold_given_back(token)


def owner_is_waiting() -> bool:
    """Whether anybody is currently waiting on this machine for an answer."""
    arbiter = foreground.current()
    if arbiter is not None and arbiter.floor_held:
        return True
    if not _waiting:
        return False
    cutoff = clock.now() - _LONGEST_ANY_TURN_TAKES_S
    for token, taken_at in tuple(_waiting.items()):
        if taken_at <= cutoff:
            del _waiting[token]
    return bool(_waiting)


def forget_everyone() -> None:
    """Drop every hold — for shutdown, and for tests that want a clear floor."""
    _waiting.clear()
