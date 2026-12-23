"""Whether a built pipeline becomes the conversation (C2 §2 T4-T6, R1).

A pipeline starts beside whichever one holds its session and takes nothing until
it is told to. `PromotionControl` is all it sees of that: it reports `built`,
waits for commit or cancel, runs its transaction, and reports `committed` in the
step that took ownership. Who decides is behind `PromotionAuthority`: this process
at once, or main over IPC.

The control travels as a context variable, as the fence does (`voice/fence.py`):
`asyncio.create_task` hands it to the pipeline with no runner signature to change.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Final, Protocol

if TYPE_CHECKING:
    from therapy.memory.lease import LeaseSource
    from therapy.voice.push import ConversationReports

#: A peer that never connects is held pending for this long before it is reaped.
#: Exceeds the client's wait for its relay (`OFFER_BUDGET_MS`, 10 s) and is under the
#: silence it gives an attempt before replacing it (`Reconnect.STALL_MS`, 15 s), so
#: the client never throws away a peer this server would still promote. Under
#: trickle the client posts its offer immediately and gathers afterwards, so a
#: pending peer is expected to spend real seconds attached to an in-flight
#: gathering before its `pc` reaches `connected`.
PENDING_PEER_BUDGET_S: Final = 12.0
#: Longer than the client's 10 s ACK wait, so a live client always disconnects first.
SOFT_OWNER_LEFT_S: Final = 12.0
#: `Promotion.failure` of a pipeline that ended with nothing to report.
_ENDED: Final = "PipelineEnded"
_CANCELLED: Final = "CancelledError"

type RetireLive = Callable[[], Awaitable[bool]]


class PromotionCancelled(Exception):
    """Told not to commit (T6): this start ends here, having moved nothing."""


class SessionCommitLost(Exception):
    """A newer commit overtook this one's compare-and-set: nothing moved (R1)."""


class PromotionControl(Protocol):
    """What a pipeline start sees of its promotion."""

    @property
    def reports(self) -> ConversationReports | None:
        """Who hears of this conversation; None leaves it to this process's ledger."""
        ...

    async def built(self) -> LeaseSource | None:
        """Say the pipeline is built and wait: main's lease, or None to mint one.

        Raises `PromotionCancelled` if the answer is cancel.
        """
        ...

    def may_take_ownership(self) -> bool:
        """Asked in the no-await step, with the transaction just landed."""
        ...

    def committed(self) -> None:
        """The transaction landed and this start took the session. Never awaits."""
        ...


class Promotion:
    """One attempt's promotion, from both of its ends.

    The pipeline holds it as a `PromotionControl`. Whoever decides commits or
    cancels it, and reads how it went from `until_built` and `until_settled`,
    which answer the failure, if there was one. A pipeline that ends without
    committing is the only failure, so every way of ending reports it
    (`pipeline_ended`), after its teardown has waited out any commit in flight.

    A cancel, or the peer going, is honoured up to the step that takes the session
    and no further: from `committed` on, this attempt is the conversation.
    """

    def __init__(self, reports: ConversationReports | None = None) -> None:
        self.reports = reports
        self._built = asyncio.Event()
        self._decided = asyncio.Event()
        self._settled = asyncio.Event()
        self._lease: LeaseSource | None = None
        self._cancelled = False
        self._peer_gone: Callable[[], bool] | None = None
        self._on_committed: Callable[[], None] | None = None
        self.failure: str | None = None

    @classmethod
    def at_once(cls) -> Promotion:
        """The in-process adapter: nobody else to ask, so a built start commits."""
        promotion = cls()
        promotion.commit()
        return promotion

    def watch(
        self, peer_gone: Callable[[], bool], on_committed: Callable[[], None]
    ) -> None:
        """Who ends an uncommitted attempt, and who takes over from a committed one."""
        self._peer_gone = peer_gone
        self._on_committed = on_committed

    @property
    def given_up(self) -> bool:
        """Told to cancel, or nobody left to connect to."""
        return self._cancelled or (self._peer_gone is not None and self._peer_gone())

    async def built(self) -> LeaseSource | None:
        self._built.set()
        await self._decided.wait()
        if self.given_up:
            raise PromotionCancelled
        return self._lease

    def may_take_ownership(self) -> bool:
        return not self.given_up

    def committed(self) -> None:
        self._settled.set()
        on_committed, self._on_committed, self._peer_gone = (
            self._on_committed,
            None,
            None,
        )
        if on_committed is not None:
            on_committed()

    def commit(self, lease: LeaseSource | None = None) -> None:
        """T5a, under `lease`, or under a lease of the pipeline's own when None."""
        self._lease = lease
        self._decided.set()

    def cancel(self) -> None:
        """T6: the pipeline ends without touching what the session's holder has."""
        self._cancelled = True
        self._decided.set()

    async def until_built(self) -> str | None:
        await self._built.wait()
        return self.failure

    async def until_settled(self) -> str | None:
        await self._settled.wait()
        return self.failure

    def fail(self, error_type: str) -> None:
        """This attempt is over. A commit already reported stands."""
        if self._settled.is_set():
            return
        self.failure = error_type
        self._on_committed = self._peer_gone = None
        self._built.set()
        self._settled.set()

    def pipeline_ended(self, task: asyncio.Task[None]) -> None:
        """The pipeline's task ended; a done-callback, so no ending goes unheard."""
        if task.cancelled():
            self.fail(_CANCELLED)
            return
        failure = task.exception()
        self.fail(_ENDED if failure is None else type(failure).__name__)


class PromotionAuthority(Protocol):
    """Who lets a connected peer take the conversation, as the gateway asks it."""

    def promotion_for(self, pc_id: str) -> Promotion:
        """The promotion of this peer's attempt."""
        ...

    async def granted(self, pc_id: str) -> None:
        """Wait until this connected peer may start its pipeline (T4)."""
        ...

    @property
    def times_promotions(self) -> bool:
        """Whether a build's budget is this authority's, not the gateway's (R7)."""
        ...

    @property
    def times_soft_left(self) -> bool:
        """Whether a soft owner-left's 12 s are this authority's (C2 §4)."""
        ...

    def peer_over(self, pc_id: str) -> None:
        """Nothing of this peer runs here any more, however it ended."""
        ...

    def decide(self, promotion: Promotion) -> None:
        """A build finished and is still current (T5a): commit it, or leave it."""
        ...

    async def vacate(self, pc_id: str, retire: RetireLive) -> None:
        """This peer committed: wait until the live slot is free for it (T5b)."""
        ...


class PromotesAtOnce:
    """One process, so one that asks and answers: nothing is ever waited for."""

    def promotion_for(self, pc_id: str) -> Promotion:
        del pc_id
        return Promotion()

    async def granted(self, pc_id: str) -> None:
        del pc_id

    @property
    def times_promotions(self) -> bool:
        return False

    @property
    def times_soft_left(self) -> bool:
        return False

    def peer_over(self, pc_id: str) -> None:
        del pc_id

    def decide(self, promotion: Promotion) -> None:
        promotion.commit()

    async def vacate(self, pc_id: str, retire: RetireLive) -> None:
        del pc_id
        await retire()


_CONTROL: ContextVar[PromotionControl | None] = ContextVar(
    "therapy_voice_promotion", default=None
)


@contextmanager
def promoting(control: PromotionControl) -> Generator[None]:
    """Everything started inside this block answers to `control`."""
    token = _CONTROL.set(control)
    try:
        yield
    finally:
        _CONTROL.reset(token)


def current_promotion() -> PromotionControl | None:
    """The promotion the caller's pipeline answers to; None when started directly."""
    return _CONTROL.get()
