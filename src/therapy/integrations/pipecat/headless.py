"""A conversation with no peer: what a recovery job runs its pipeline over (C3 Part 5).

A worker's death can leave a session's accepted turns with nobody to answer them, and
the page that sent them may never come back for them. Main then has a worker run that
session's own pipeline with no media at all: the same intake scheduler, decode,
reply, voice and store writes as a live conversation, so nothing of it is a second
implementation, over a transport whose input and output carry the pipeline's own
frames through and reach nobody.

Nothing here pretends to be WebRTC. The endpoint is a logical recovery job: its id is
the claimant main minted for it, which names every store claim it takes, and it has no
peer to connect, close or add a candidate to.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Final, Literal, Protocol, cast

from pipecat.frames.frames import Frame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.transports.base_transport import BaseTransport

#: The events a peer's transport raises, registered so a handler can be attached;
#: with no peer, nothing ever raises them.
_PEER_EVENTS: Final = ("on_app_message", "on_client_disconnected")


type RecoveryPhase = Literal["working", "idle", "phase_expired"]
type RecoveryRetirement = Literal["phase_deadline", "claim_fenced"]


@dataclass(eq=False, slots=True, weakref_slot=True)
class HeadlessEndpoint:
    """A recovery job where a pipeline expects its connection; identity, not value.

    Weakly referenceable: the pipeline's registries are keyed by connection weakly.
    """

    pc_id: str
    _recovery_phase: Callable[[], RecoveryPhase] | None = field(default=None, init=False, repr=False)
    _fenced_claim: Callable[[], Awaitable[str | None]] | None = field(default=None, init=False, repr=False)
    _retirement: asyncio.Event = field(default_factory=asyncio.Event, init=False, repr=False)
    recovery_started_at: float | None = field(default=None, init=False)
    retirement_reason: RecoveryRetirement | None = field(default=None, init=False)

    def watch_recovery(
        self, phase: Callable[[], RecoveryPhase], *,
        fenced_claim: Callable[[], Awaitable[str | None]] | None = None,
    ) -> None:
        """Publish the live phase reader only once the scheduler can begin."""
        if self.recovery_started_at is None:
            self.recovery_started_at = asyncio.get_running_loop().time()
        self._recovery_phase = phase
        self._fenced_claim = fenced_claim

    async def monitor_claim_fences(self, poll_s: float) -> None:
        """Read fenced generations independently of the scheduler and local phase clock."""
        reported = False
        while self.retirement_reason is None:
            read = self._fenced_claim
            if read is not None:
                try:
                    if await read() is not None:
                        self.retire_recovery("claim_fenced")
                        return
                except Exception:
                    if not reported:
                        logging.getLogger(__name__).warning(
                            "Could not read the recovery slot's claim fence", exc_info=True,
                        )
                    reported = True
                else:
                    reported = False
            await asyncio.sleep(poll_s)

    def recovery_phase(self) -> RecoveryPhase | None:
        """Report whether bounded work holds the slot, or startup is unfinished."""
        return None if self._recovery_phase is None else self._recovery_phase()

    def retire_recovery(self, reason: RecoveryRetirement) -> None:
        """Ask the gateway to fence and release this exact recovery slot."""
        if self.retirement_reason is None:
            self.retirement_reason = reason
            self._retirement.set()

    async def wait_for_retirement(self) -> None:
        """Wake the gateway immediately for a lost or expired claim."""
        await self._retirement.wait()

    @property
    def pc(self) -> None:
        """No peer connection: the runtime treats a missing one as never terminated."""
        return None

    async def disconnect(self) -> None:
        """Nothing to close."""

    async def add_ice_candidate(self, candidate: object) -> None:
        del candidate
        raise ValueError("a recovery job has no peer to add a candidate to")


class _FrameProcessorInitializer(Protocol):
    def __call__(self, processor: FrameProcessor) -> None: ...


class _PassThrough(FrameProcessor):
    """A transport end with no media behind it: every frame goes on unchanged."""

    def __init__(self) -> None:
        # Pipecat's constructor is partially typed; called as the pipeline's are.
        initializer = vars(FrameProcessor).get("__init__")
        if not callable(initializer):
            raise TypeError("Pipecat FrameProcessor constructor is not callable")
        cast(_FrameProcessorInitializer, initializer)(self)

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)


class HeadlessTransport(BaseTransport):
    """The two ends of a pipeline with nobody on the other side of either."""

    def __init__(self) -> None:
        super().__init__(name="headless")
        for event in _PEER_EVENTS:
            self._register_event_handler(event)
        self._input = _PassThrough()
        self._output = _PassThrough()

    def input(self) -> FrameProcessor:
        return self._input

    def output(self) -> FrameProcessor:
        return self._output
