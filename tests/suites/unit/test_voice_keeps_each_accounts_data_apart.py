"""Voice work for an invited account reaches that account's data root and nothing else.

Main knows an invited account's sessions under its catalog id, the owner's under
``DEFAULT_ACCOUNT_ID``. Every seam where voice picks a data root, a peer, a push
or a store callback is checked here with two accounts side by side.
"""

from __future__ import annotations

import asyncio
import inspect
import sqlite3
from collections.abc import Callable, Collection, Coroutine, Mapping
from functools import partial
from pathlib import Path
from typing import Final, cast

import pytest

from tests.utils.hosted_session import NoFinalizer
from therapy.accounts.catalog import catalog_for
from therapy.accounts.scope import voice_data_dir
from therapy.memory.finalizer import SessionStanding
from therapy.memory.lease import LeaseClock
from therapy.voice.contracts import (
    EphemeralSession,
    SessionTarget,
    WebRTCAnswer,
    WebRTCIceCandidate,
    WebRTCOffer,
)
from therapy.voice.fence import DEFAULT_ACCOUNT_ID
from therapy.voice.push import Attendance, Landing, PushLedger
from therapy.voice.stream_ingest import IngestHub, LiveTurnStream
from therapy.voice.workers import host as host_module
from therapy.voice.workers.dispatch_state import (
    AccountId,
    DispatchState,
    Incarnation,
    Offer,
    PcId,
    Reserved,
    SessionId,
    SlotAddress,
    SlotId,
    WorkerIndex,
)
from therapy.voice.workers.dispatcher import WorkerDispatcher
from therapy.voice.workers.finalization import SessionClosings
from therapy.voice.workers.host import WorkerHost
from therapy.voice.workers.protocol import ControlEnvelope
from therapy.voice.workers.recovery import SessionRecoveries
from therapy.voice.workers.service import CommandExecutor

ISSUER: Final = "https://issuer.test"
OWNER: Final = AccountId(DEFAULT_ACCOUNT_ID)
CANDIDATE: Final = WebRTCIceCandidate(
    candidate="candidate:1 1 udp 1 192.0.2.1 9 typ host", sdp_mid="0"
)


def _member(data_dir: Path) -> tuple[str, Path]:
    catalog = catalog_for(data_dir)
    owner_invite, _ = catalog.create_invitation(ttl_seconds=3600, owner=True)
    catalog.sign_in_with_provider(ISSUER, "owner", None, invitation=owner_invite)
    invite, _ = catalog.create_invitation(ttl_seconds=3600)
    member = catalog.sign_in_with_provider(ISSUER, "member", None, invitation=invite)
    root = catalog.account_root(member)
    assert root is not None
    return member, root


# -- The data root voice resolves for an account ------------------------------


def test_voice_resolves_the_owner_to_the_legacy_root_and_a_member_to_its_own(
    data_dir: Path,
) -> None:
    member, root = _member(data_dir)

    assert voice_data_dir(DEFAULT_ACCOUNT_ID) is None
    assert voice_data_dir(member) == root
    assert root != data_dir


def test_voice_refuses_an_account_the_catalog_does_not_know_and_the_owners_catalog_id(
    data_dir: Path,
) -> None:
    _member(data_dir)
    owner_catalog_id = catalog_for(data_dir).owner_account()
    assert owner_catalog_id is not None

    with pytest.raises(KeyError):
        voice_data_dir("nobody")
    # The owner's voice is DEFAULT_ACCOUNT_ID: a second id for the same root would
    # split one person's conversations across two dispatch namespaces.
    with pytest.raises(KeyError):
        voice_data_dir(owner_catalog_id)


def test_voice_refuses_a_disabled_member_but_its_erase_still_finds_the_root(
    data_dir: Path,
) -> None:
    member, root = _member(data_dir)
    catalog = catalog_for(data_dir)
    catalog.disable_account(member)

    with pytest.raises(KeyError):
        voice_data_dir(member)
    assert catalog.account_root(member) == root


def test_voice_refuses_a_member_whose_erase_is_pending(data_dir: Path) -> None:
    member, root = _member(data_dir)
    catalog = catalog_for(data_dir)
    assert catalog.suspend_account(member)

    with pytest.raises(KeyError):
        voice_data_dir(member)
    assert catalog.account_root(member) == root


def test_voice_refuses_an_erase_pending_member_even_if_not_disabled(
    data_dir: Path,
) -> None:
    member, _root = _member(data_dir)
    catalog = catalog_for(data_dir)
    assert catalog.suspend_account(member)
    with sqlite3.connect(catalog.path) as connection:
        connection.execute("UPDATE accounts SET disabled_at = NULL WHERE id = ?", (member,))

    with pytest.raises(KeyError):
        voice_data_dir(member)


def test_a_member_session_target_cannot_fall_back_to_the_owners_root() -> None:
    with pytest.raises(ValueError, match="data root"):
        SessionTarget(session_id=None, new_session=True, account_id="member")

    SessionTarget(session_id=None, new_session=True)
    SessionTarget(
        session_id=None, new_session=True, account_id="member", data_dir=Path("/m")
    )


@pytest.mark.parametrize("method", ["add_ice_candidate", "disconnect"])
def test_the_in_worker_gateway_takes_the_callers_account_as_the_port_names_it(
    method: str,
) -> None:
    from therapy.integrations.pipecat.runtime import PipecatVoiceGateway
    from therapy.voice.ports import VoiceGateway

    port = inspect.signature(getattr(VoiceGateway, method)).parameters
    gateway = inspect.signature(getattr(PipecatVoiceGateway, method)).parameters

    assert list(gateway) == list(port)
    assert gateway["account_id"].kind is inspect.Parameter.KEYWORD_ONLY
    assert gateway["account_id"].default == DEFAULT_ACCOUNT_ID


# -- Peers and unstored conversations, per account, in main ------------------


def _dispatcher(*, worker_count: int = 1, **extra: object) -> WorkerDispatcher:
    return WorkerDispatcher(
        worker_count=worker_count,
        leases=LeaseClock(1),
        ledger=PushLedger(lambda _session: 0),
        resume_grace_s=5.0,
        release_claims=lambda _claimant: (),
        owes_work=lambda _session: (),
        owing_sessions=lambda _after, _cursor, _limit: (),
        close_attempts=lambda _incarnation: 0,
        finalizer=NoFinalizer(),
        **extra,  # pyright: ignore[reportArgumentType]
    )


def _answered(state: DispatchState, account: AccountId, pc_id: str) -> SlotId:
    offer = state.offer(
        Offer(
            account=account, session=None, pc_id=None,
            ordering=None, shows_ack=False, now=0,
        )
    )
    assert isinstance(offer, Reserved)
    assert state.answered(offer.slot, PcId(pc_id), v=1) == ()
    return offer.slot


def test_another_accounts_candidate_or_hang_up_never_reaches_a_peer() -> None:
    async def scenario() -> None:
        main = _dispatcher()
        state = main._state  # pyright: ignore[reportPrivateUsage]
        state.worker_warm(WorkerIndex(1), Incarnation("worker"))
        slot = _answered(state, OWNER, "owner-peer")
        asked: list[str] = []

        class _Attached:
            header: Mapping[str, object] = {"type": "attached", "body": {"attached": True}}

        async def answered(worker: object, intent: object) -> _Attached:
            del worker
            asked.append(repr(intent))
            return _Attached()

        main._workers[WorkerIndex(1)] = object()  # pyright: ignore[reportPrivateUsage,reportArgumentType]
        main._asked = answered  # pyright: ignore[reportPrivateUsage,reportAttributeAccessIssue]
        assert await main.add_ice_candidate("owner-peer", CANDIDATE)
        asked.clear()

        fed = await main.add_ice_candidate("owner-peer", CANDIDATE, account_id="member")
        ended = await main.disconnect("owner-peer", account_id="member")

        assert (fed, ended) == (False, False)
        assert asked == []
        del main._workers[WorkerIndex(1)]  # pyright: ignore[reportPrivateUsage]
        held = state.slot(slot)
        assert held is not None
        assert held.state.name == "PENDING"
        await main.close()

    asyncio.run(scenario())


def test_the_owner_still_ends_his_own_peer() -> None:
    async def scenario() -> None:
        main = _dispatcher()
        state = main._state  # pyright: ignore[reportPrivateUsage]
        state.worker_warm(WorkerIndex(1), Incarnation("worker"))
        slot = _answered(state, OWNER, "owner-peer")

        assert await main.disconnect("owner-peer")
        held = state.slot(slot)
        assert held is None or held.state.name != "PENDING"
        await main.close()

    asyncio.run(scenario())


def test_an_unstored_conversation_is_resumable_only_by_its_own_account() -> None:
    async def scenario() -> None:
        main = _dispatcher()
        bound = main._bound  # pyright: ignore[reportPrivateUsage]
        from therapy.voice.workers.dispatcher import (
            _BoundSession,  # pyright: ignore[reportPrivateUsage]
        )

        bound[OWNER, SessionId("owner-unstored")] = _BoundSession(
            persona="owner-persona", persisted=False
        )

        assert main.ephemeral_session("owner-unstored") == EphemeralSession(
            "owner-persona"
        )
        assert main.ephemeral_session("owner-unstored", account_id="member") is None
        await main.close()

    asyncio.run(scenario())


def test_first_voice_stream_needs_the_live_owners_committed_lease() -> None:
    from therapy.voice.workers.dispatcher import (
        _BoundSession,  # pyright: ignore[reportPrivateUsage]
    )

    async def scenario() -> None:
        main = _dispatcher(worker_count=2)
        state = main._state  # pyright: ignore[reportPrivateUsage]
        state.worker_warm(WorkerIndex(1), Incarnation("worker"))
        slot = _answered(state, OWNER, "first-peer")
        session = SessionId("a" * 32)
        state.session_bound(slot, session)
        bound = main._bound  # pyright: ignore[reportPrivateUsage]
        bound[OWNER, session] = _BoundSession(persona="nico", persisted=False)
        state.peer_connected(slot, v=2)
        state.built(slot, g=1, v=3, lease_g=47)
        assert main.first_turn_binding(session, account_id=OWNER) is None
        state.committed(slot, v=4)
        assert main.first_turn_binding(session, account_id="member") is None
        member = AccountId("member")
        state.worker_warm(WorkerIndex(2), Incarnation("worker-2"))
        other = _answered(state, member, "member-peer")
        state.session_bound(other, session)
        bound[member, session] = _BoundSession(persona="luna", persisted=False)
        state.peer_connected(other, v=2)
        state.built(other, g=1, v=3, lease_g=55)
        state.committed(other, v=4)
        assert main.first_turn_binding(session, account_id=member) == ("luna", 55)
        assert main.first_turn_binding(session, account_id=OWNER) == ("nico", 47)
        main.forget_sessions([session], account_id=member)
        assert main.first_turn_binding(session, account_id=member) is None
        assert main.first_turn_binding(session, account_id=OWNER) == ("nico", 47)
        state.retired(slot, now=1)
        assert main.first_turn_binding(session, account_id=OWNER) is None
        await main.close()

    asyncio.run(scenario())


# -- Pushes ------------------------------------------------------------------


def test_a_members_answer_is_pushed_to_the_member_and_never_to_the_owner() -> None:
    async def scenario() -> None:
        owners: list[str] = []
        members: list[tuple[str, str]] = []

        def notify_member(account: str, session: str) -> int:
            members.append((account, session))
            return 1

        ledger = PushLedger(
            lambda session: owners.append(session) or 1, notify_member=notify_member
        )
        unattended = Attendance(legacy=(), showing=())
        ledger.land(
            Landing("m-slot", 1, "member-session", assistant_turn_ids=(7,),
                    account_id="member"),
            unattended,
        )
        ledger.land(
            Landing("o-slot", 1, "owner-session", assistant_turn_ids=(7,)),
            unattended,
        )
        await asyncio.wait_for(ledger.settled("m-slot"), 2.0)
        await asyncio.wait_for(ledger.settled("o-slot"), 2.0)

        # Stored turn 7 of one account's database is not turn 7 of another's.
        assert members == [("member", "member-session")]
        assert owners == ["owner-session"]

    asyncio.run(scenario())


def test_a_members_answer_is_not_pushed_when_main_cannot_reach_members() -> None:
    async def scenario() -> None:
        owners: list[str] = []
        ledger = PushLedger(lambda session: owners.append(session) or 1)
        ledger.land(
            Landing("m-slot", 1, "member-session", assistant_turn_ids=(7,),
                    account_id="member"),
            Attendance(legacy=(), showing=()),
        )
        await asyncio.wait_for(ledger.settled("m-slot"), 2.0)

        assert owners == []

    asyncio.run(scenario())


def test_main_stamps_each_landing_with_the_account_that_reported_it() -> None:
    async def scenario() -> None:
        landed: list[Landing] = []
        main = _dispatcher()
        ledger = main._ledger  # pyright: ignore[reportPrivateUsage]

        def land(landing: Landing, attendance: Attendance, **_: object) -> bool:
            del attendance
            landed.append(landing)
            return False

        ledger.land = land
        main._land(AccountId("member"), Landing("s", 1, "x"))  # pyright: ignore[reportPrivateUsage]

        assert [landing.account_id for landing in landed] == ["member"]
        await main.close()

    asyncio.run(scenario())


# -- Main's store callbacks for recovery and closings -------------------------


class _Workers:
    def live_conversation(self, account: AccountId, session: SessionId) -> None:
        del account, session

    def wake(self, slot: SlotId) -> None:
        del slot

    def start_recovery(self, *args: object) -> None:
        del args


def test_a_members_recovery_reads_the_members_store_and_not_the_owners() -> None:
    async def scenario() -> None:
        owner_reads: list[str] = []
        member_reads: list[tuple[str, str]] = []
        owner_releases: list[str] = []
        member_releases: list[tuple[str, str]] = []

        def owes(session: str) -> Collection[str]:
            owner_reads.append(session)
            return ()

        def member_owes(account: AccountId, session: str) -> Collection[str]:
            member_reads.append((account, session))
            return ()

        def release(claimant: str) -> tuple[str, ...]:
            owner_releases.append(claimant)
            return ()

        def member_release(account: AccountId, claimant: str) -> tuple[str, ...]:
            member_releases.append((account, claimant))
            return ()

        recoveries = SessionRecoveries(
            release_claims=release,
            owes_work=owes,
            workers=cast("object", _Workers()),  # pyright: ignore[reportArgumentType]
            changed=lambda: None,
            report=lambda _what, exc: (_ for _ in ()).throw(exc),
            member_release_claims=member_release,
            member_owes_work=member_owes,
        )
        recoveries.claimant_ended(
            AccountId("member"), SessionId("m-session"), PcId("m-peer"), died=True
        )
        recoveries.requested(AccountId("member"), SessionId("m-session"))
        for _ in range(50):
            if member_reads:
                break
            await asyncio.sleep(0.01)
        recoveries.close()

        assert member_releases == [("member", "m-peer")]
        assert member_reads
        assert set(member_reads) == {("member", "m-session")}
        assert owner_reads == []
        assert owner_releases == []

    asyncio.run(scenario())


class _Home:
    def __init__(self, label: str, standings: list[str]) -> None:
        self.label = label
        self.standings = standings
        self.started: list[str] = []

    def session_standing(self, session_id: str) -> SessionStanding:
        self.standings.append(f"{self.label}:{session_id}")
        return SessionStanding(lease_g=3, is_open=True)

    def start(self, session_id: str, done: object) -> None:
        del done
        self.started.append(session_id)

    def cancel(self, session_id: str) -> bool:
        del session_id
        return False


class _ClosingWorkers:
    def session_slots(self, account: AccountId, session: SessionId) -> tuple[()]:
        del account, session
        return ()

    def finalize_start(self, to: SlotAddress, session: SessionId, lease_g: int) -> bool:
        del to, session, lease_g
        return False

    def finalize_revoke(self, to: SlotAddress, session: SessionId) -> None:
        del to, session

    def recovering(self, account: AccountId, session: SessionId) -> bool:
        del account, session
        return False


def test_a_members_closing_reads_and_finalizes_in_the_members_store() -> None:
    async def scenario() -> None:
        standings: list[str] = []
        owner_home = _Home("owner", standings)
        member_home = _Home("member", standings)
        homes: dict[AccountId, _Home] = {}

        def home_of(account: AccountId) -> _Home:
            homes[account] = member_home
            return member_home

        closings = SessionClosings(
            grace_s=0.0,
            home=owner_home,
            workers=_ClosingWorkers(),
            report=lambda _what, exc: (_ for _ in ()).throw(exc),
            member_home=home_of,
        )
        address = SlotAddress(
            AccountId("member"), WorkerIndex(1), Incarnation("w"), SlotId(1)
        )
        closings.requested(AccountId("member"), SessionId("m-session"), address)
        for _ in range(100):
            if member_home.started:
                break
            await asyncio.sleep(0.01)
        closings.close()

        assert standings == ["member:m-session"]
        assert member_home.started == ["m-session"]
        assert owner_home.started == []
        assert list(homes) == ["member"]

    asyncio.run(scenario())


# -- The worker opens the account's own root ---------------------------------


class _Gateway:
    def __init__(self) -> None:
        self.targets: list[SessionTarget] = []

    async def negotiate(
        self, offer: WebRTCOffer, target: SessionTarget, ordering: object = None
    ) -> WebRTCAnswer:
        del offer, ordering
        self.targets.append(target)
        return WebRTCAnswer(sdp="answer", type="answer", pc_id=f"pc-{len(self.targets)}")


def _negotiate_body() -> Mapping[str, object]:
    return {
        "target": {
            "session_id": None,
            "new_session": True,
            "persona": None,
            "materialization_grant": None,
            "session_personas": {},
            "sign_in": None,
        },
        "offer": {"sdp": "offer"},
        "page": {"client_id": None, "seq": None},
    }


def _hosted_targets(
    monkeypatch: pytest.MonkeyPatch, account: str
) -> list[SessionTarget]:
    gateway = _Gateway()

    async def build(_authority: object) -> _Gateway:
        return gateway

    def no_refill(_host: WorkerHost) -> None:
        return None

    monkeypatch.setattr(WorkerHost, "_refill_certificates", no_refill)
    executor = CommandExecutor(
        ControlEnvelope("b" * 32, 1, "c" * 32), worker_count=1
    )
    host = WorkerHost(executor, gateway=build)  # pyright: ignore[reportArgumentType]
    slot = host_module._Slot("1", account, v=1)  # pyright: ignore[reportPrivateUsage]
    asyncio.run(host._negotiated(slot, _negotiate_body()))  # pyright: ignore[reportPrivateUsage]
    return gateway.targets


def test_a_worker_runs_a_members_conversation_on_the_members_root(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    member, root = _member(data_dir)

    (target,) = _hosted_targets(monkeypatch, member)

    assert (target.account_id, target.data_dir) == (member, root)


def test_a_worker_runs_the_owners_conversation_on_the_legacy_root(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _member(data_dir)

    (target,) = _hosted_targets(monkeypatch, DEFAULT_ACCOUNT_ID)

    assert (target.account_id, target.data_dir) == (DEFAULT_ACCOUNT_ID, None)


def test_a_worker_refuses_an_account_it_cannot_place(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _member(data_dir)

    with pytest.raises(Exception, match="account"):
        _hosted_targets(monkeypatch, "nobody")


def test_a_worker_finalizes_a_members_session_in_the_members_stores(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from therapy.memory import finalizer

    member, root = _member(data_dir)
    asked: list[Path | None] = []

    async def stores_at(directory: Path | None) -> tuple[object, object]:
        asked.append(directory)
        return object(), object()

    def on_mains_word(session_id: str, **kwargs: object) -> None:
        del session_id
        stores = cast("Callable[[], Coroutine[object, object, object]]", kwargs["stores"])
        asyncio.run(stores())

    monkeypatch.setattr(finalizer, "finalize_on_mains_word", on_mains_word)
    executor = CommandExecutor(ControlEnvelope("b" * 32, 1, "c" * 32), worker_count=1)
    host = WorkerHost(
        executor,
        stores=partial(stores_at, None),  # pyright: ignore[reportArgumentType]
        account_stores=stores_at,  # pyright: ignore[reportArgumentType]
    )
    for account in (member, DEFAULT_ACCOUNT_ID):
        host._finalize_start(  # pyright: ignore[reportPrivateUsage]
            {
                "account_id": account,
                "body": {"slot": "9", "session_id": "s", "lease_g": 1},
            }
        )

    assert asked == [root, None]


# -- The upstream stream keeps each account's turns apart --------------------


def test_a_streamed_turn_says_whose_it_is() -> None:
    assert LiveTurnStream("s", "t").account_id == DEFAULT_ACCOUNT_ID
    assert LiveTurnStream("s", "t", account_id="member").account_id == "member"


def test_a_post_from_one_account_does_not_discard_anothers_open_turn() -> None:
    class _Acceptor:
        async def accept(self, *args: object) -> dict[str, object]:
            raise AssertionError(args)

        async def stored(self, turn_id: str) -> None:
            del turn_id

    hub = IngestHub(_Acceptor())  # pyright: ignore[reportArgumentType]
    from therapy.voice.stream_ingest import _Turn  # pyright: ignore[reportPrivateUsage]

    turn = _Turn(("s", "t"), True, LiveTurnStream("s", "t"), account_id=DEFAULT_ACCOUNT_ID)
    hub._turns[turn.key] = turn  # pyright: ignore[reportPrivateUsage]

    hub.discard("s", "t", account_id="member")

    assert hub.turn(("s", "t")) is turn
