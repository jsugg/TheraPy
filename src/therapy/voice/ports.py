"""Application-facing port for voice signaling and runtime lifecycle."""

from collections.abc import Iterable, Sequence
from typing import Protocol, runtime_checkable

from therapy.voice.contracts import (
    EphemeralSession,
    HostLanes,
    LaneCounts,
    OfferOrderingToken,
    PageRef,
    SessionTarget,
    WebRTCAnswer,
    WebRTCIceCandidate,
    WebRTCOffer,
)
from therapy.voice.fence import DEFAULT_ACCOUNT_ID


class VoiceGateway(Protocol):
    """Negotiate voice connections without exposing framework-owned objects."""

    async def negotiate(
        self,
        offer: WebRTCOffer,
        target: SessionTarget,
        ordering: OfferOrderingToken | None = None,
    ) -> WebRTCAnswer: ...

    async def add_ice_candidate(
        self,
        peer_id: str,
        candidate: WebRTCIceCandidate,
        *,
        account_id: str = DEFAULT_ACCOUNT_ID,
    ) -> bool: ...

    async def disconnect(
        self,
        peer_id: str | None,
        *,
        owner_left: bool = False,
        pending_turn_ids: tuple[str, ...] = (),
        wait_for_departure: bool = True,
        page: PageRef | None = None,
        account_id: str = DEFAULT_ACCOUNT_ID,
    ) -> bool: ...

    async def close(self) -> None: ...


@runtime_checkable
class ReportsLanes(Protocol):
    """A gateway that can say what it hosts, for readiness (C2 H7)."""

    def lane_counts(self) -> LaneCounts: ...


@runtime_checkable
class ReportsHosts(Protocol):
    """A gateway with several hosts behind it, each reported on its own (C2 H7)."""

    def host_lanes(self) -> Sequence[HostLanes]: ...


@runtime_checkable
class ReportsReach(Protocol):
    """A gateway that can say which warm workers it has given up reaching (C2 R24)."""

    def unreachable_workers(self) -> Sequence[int]: ...


@runtime_checkable
class ReportsSessions(Protocol):
    """A gateway that knows which sessions are held with no row yet (C2 G3)."""

    def ephemeral_session(
        self, session_id: str, *, account_id: str = DEFAULT_ACCOUNT_ID
    ) -> EphemeralSession | None: ...


@runtime_checkable
class ForgetsSessions(Protocol):
    """A gateway that remembers sessions it bound, told when the store drops them.

    On its event loop (R11).
    """

    def forget_sessions(
        self, session_ids: Iterable[str] | None = None, *, account_id: str = DEFAULT_ACCOUNT_ID,
    ) -> None: ...


@runtime_checkable
class EvictsAccounts(Protocol):
    """A gateway that can end every call of one account at once. On its event loop."""

    def disconnect_account(self, account_id: str) -> int: ...


@runtime_checkable
class ReenablesAccounts(Protocol):
    """A gateway that resumes session closing when an account is switched back on."""

    def enable_account(self, account_id: str) -> None: ...


@runtime_checkable
class ReportsSlots(Protocol):
    """A gateway that knows which conversations it holds, wherever they run (C2 LD15).

    Metadata is confined to its event loop (R11): a thread asks through that loop.
    """

    def hosts_session(self, account_id: str, session_id: str) -> bool: ...

    def closes_session(self, account_id: str, session_id: str) -> bool: ...

    def closes_any_session(self) -> bool: ...


@runtime_checkable
class NamesPeerSessions(Protocol):
    """A gateway that knows which conversation a peer is in."""

    def session_of_peer(self, account_id: str, peer_id: str) -> str | None: ...
