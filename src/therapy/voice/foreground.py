"""Who decides whether the machine is the owner's, once more than one process shares it.

`attention` and `floor` answer that inside one process. With conversations in
workers, each process sees only its own owner, so a closing in one worker ran its
model calls through a turn waited on in another (C2 LD22). Main is then the arbiter:
every process reports its foreground to it, reads its word back, and runs
housekeeping only on its grant (I14).

An `Arbiter` is how a process does that, and the work a call belongs to chooses it:
a worker's conversations carry their own in the context (`arbitrating`), and anything
else gets the one installed for the process. With neither, `attention` and `floor`
decide alone, as one process always did.
"""

from __future__ import annotations

from collections.abc import Generator
from contextlib import AbstractAsyncContextManager, contextmanager
from contextvars import ContextVar
from typing import Final, Literal, Protocol

type Activity = Literal[
    "connecting", "connected", "spoke", "answered", "conversation_ended"
]

#: Every kind of `activity` a process reports (C2 §6.6).
ACTIVITIES: Final[frozenset[Activity]] = frozenset(
    {"connecting", "connected", "spoke", "answered", "conversation_ended"}
)


class Arbiter(Protocol):
    """What `attention` and `floor` defer to, for one piece of work."""

    def report(self, activity: Activity, turn_id: str | None) -> None:
        """Tell the arbiter what the owner just did; never awaits."""
        ...

    def hold_taken(self, hold: object, ttl_s: float) -> None:
        """Somebody now waits on this machine for an answer, until given back."""
        ...

    def hold_given_back(self, hold: object) -> None: ...

    @property
    def owner_waiting(self) -> bool:
        """`attention`'s question: a turn owed an answer, or a connection coming up."""
        ...

    @property
    def floor_held(self) -> bool:
        """`floor`'s question: somebody waiting from their last word to the answer."""
        ...

    def turn_at_the_machine(self, kind: str) -> AbstractAsyncContextManager[None]:
        """Hold one model call of housekeeping until the arbiter grants it."""
        ...


_installed: Arbiter | None = None
_IN_CONTEXT: ContextVar[Arbiter | None] = ContextVar(
    "therapy_voice_arbiter", default=None
)


def install(arbiter: Arbiter | None) -> None:
    """The process's arbiter from now on; None leaves the process to decide alone."""
    global _installed
    _installed = arbiter


def current() -> Arbiter | None:
    """The arbiter the calling work answers to, if any."""
    return _IN_CONTEXT.get() or _installed


@contextmanager
def arbitrating(arbiter: Arbiter) -> Generator[None]:
    """Everything started inside this block answers to `arbiter`."""
    token = _IN_CONTEXT.set(arbiter)
    try:
        yield
    finally:
        _IN_CONTEXT.reset(token)
