"""Every dispatcher branch a report or a reply takes, read off both ends (C2 §3, §5.4).

The real dispatcher and the real host over real sockets (`hosted_workers`). A branch
here had only the pure state or a scripted main behind it, so deleting it stayed
green.

Each test names the mutation that reds it.
"""

from __future__ import annotations

import asyncio
import io
import json
import threading
import time
import uuid
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import pytest
from fastapi import HTTPException

from tests.suites.integration.test_pipecat_runtime import (
    FakeConnection,
    FakePeerEmits,
)
from tests.utils.hosted_workers import (
    BOOT_ID,
    Conversation,
    HostedWorker,
    Rig,
    heard,
    hosted_workers,
    lose_on_the_way,
    said,
    state_of,
    until,
)
from therapy.integrations.pipecat import pipeline
from therapy.voice import attention, lifecycle_seams
from therapy.voice.contracts import (
    ConnectionConflict,
    InvalidOffer,
    VoiceUnavailable,
    WebRTCIceCandidate,
)
from therapy.voice.fence import DEFAULT_ACCOUNT_ID
from therapy.voice.push import Landing
from therapy.voice.workers.dispatch_state import AccountId, PcId, SessionId, SlotId
from therapy.voice.workers.host import _Slot  # pyright: ignore[reportPrivateUsage]
from therapy.voice.workers.service import Admission, CommandExecutor

pytestmark = [
    pytest.mark.integration,
    pytest.mark.needs_pipecat,
    pytest.mark.raw_metrics,
]

_PAGE_A, _PAGE_B = "page-a", "page-b"
_BARRIER_S = 10.0
_LINE = "candidate:1 1 udp 2122260223 192.0.2.1 54321 typ host"


@pytest.fixture(autouse=True)
def nothing_left_connecting() -> Iterator[None]:
    yield
    attention.the_owner_is_connected()


@pytest.fixture(autouse=True)
def seams_switched_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(lifecycle_seams.LIFECYCLE_FAULT_ENV, "1")


def _run(
    data_dir: Path,
    scenario: Callable[[Rig], asyncio.Future[None] | object],
    *,
    count: int = 2,
) -> None:
    async def run() -> None:
        async with hosted_workers(data_dir, count=count) as rig:
            await cast("asyncio.Future[None]", scenario(rig))

    asyncio.run(run())


def _connect(worker: HostedWorker, pc_id: str) -> None:
    cast(FakePeerEmits, worker.handler.connections[pc_id].pc).connect()


def _slot_id(rig: Rig, pc_id: str) -> SlotId:
    state = rig.dispatcher._state  # pyright: ignore[reportPrivateUsage]
    route = state.route(AccountId(DEFAULT_ACCOUNT_ID), PcId(pc_id))
    assert route is not None
    return route.slot


def _lanes(rig: Rig) -> dict[int, dict[str, object]]:
    return {
        cast(int, host["index"]): host
        for host in (lane.as_readiness() for lane in rig.dispatcher.host_lanes())
    }


def _landing(conversation: Conversation, sequence: int = 1) -> None:
    conversation.reports.landed(
        Landing(
            slot="the-pipelines-own-name",
            sequence=sequence,
            session_id=conversation.session_id,
        )
    )


def _pushed(rig: Rig, slot: SlotId) -> list[int]:
    """The ledger's own record: which of this slot's landings an attempt covered."""
    ledger = rig.dispatcher._ledger  # pyright: ignore[reportPrivateUsage]
    return [s.landing.sequence for s in ledger.landings(str(slot)) if s.pushed]


def _last_landing(rig: Rig, slot: SlotId) -> int | None:
    ledger = rig.dispatcher._ledger  # pyright: ignore[reportPrivateUsage]
    heard = [standing.landing.sequence for standing in ledger.landings(str(slot))]
    return max(heard, default=None)


# T6 across the real pair (F4).


def test_a_replacement_that_fails_to_build_leaves_the_conversation_and_its_own_lane_free(
    data_dir: Path,
) -> None:
    """Mutation: drop `promote_failed` from `_event` -> PROMOTING until the budget,
    the lane held -> RED."""

    async def scenario(rig: Rig) -> None:
        a = await rig.live("a", page=_PAGE_A)
        await rig.seam("fail_promotion", "arm", page=_PAGE_B, deadline_s=_BARRIER_S)
        b = await rig.offered("b", page=_PAGE_B)
        worker = rig.hosting(b.pc_id)
        assert worker.index != rig.hosting(a.connection.pc_id).index
        _connect(worker, b.pc_id)
        await until(lambda: state_of(rig, b.pc_id) is None, "B let go")
        await until(lambda: _lanes(rig)[worker.index]["lane"] == "free", "B's lane")
        assert state_of(rig, a.connection.pc_id) == "live"
        assert not a.peer.disconnected

    _run(data_dir, scenario)


def test_a_replacement_whose_commit_fails_leaves_the_conversation_and_its_own_lane_free(
    data_dir: Path,
) -> None:
    """Its timer is disarmed at `commit`, so only `promote_failed` can end it. Mutation:
    drop it from `_event` -> COMMITTING for good, the lane held -> RED."""

    async def scenario(rig: Rig) -> None:
        a = await rig.live("a", page=_PAGE_A)
        await rig.seam("barrier", "arm", page=_PAGE_B, deadline_s=_BARRIER_S)
        b = await rig.offered("b", page=_PAGE_B)
        worker = rig.hosting(b.pc_id)
        _connect(worker, b.pc_id)
        await until(
            lambda: bool(rig.armed_in(worker.index)[0].held), "B held at its commit"
        )
        peer = worker.handler.connections[b.pc_id]
        cast(FakePeerEmits, peer.pc).connectionState = "closed"
        await rig.seam("barrier", "release", page=_PAGE_B)
        await until(lambda: state_of(rig, b.pc_id) is None, "B let go")
        await until(lambda: _lanes(rig)[worker.index]["lane"] == "free", "B's lane")
        assert state_of(rig, a.connection.pc_id) == "live"
        assert not a.peer.disconnected

    _run(data_dir, scenario)


# `quiet` (F5, R3).


def test_a_quiet_departure_pushes_the_answer_that_landed_just_before_it(
    data_dir: Path,
) -> None:
    """LD6's backstop. Mutation: `_departure_started` reads `quiet` as False -> the
    owner left and nothing tells them -> RED."""

    async def scenario(rig: Rig) -> None:
        a = await rig.live("a")
        slot = _slot_id(rig, a.connection.pc_id)
        _landing(a)
        a.undecided = asyncio.Event()
        await rig.dispatcher.disconnect(None, owner_left=True)
        await until(lambda: _last_landing(rig, slot) == 1, "the landing reached main")
        a.undecided.set()
        await until(lambda: state_of(rig, a.connection.pc_id) is None, "A finished")
        # The push is sent off the loop, so it may land after A's end.
        await until(lambda: rig.pushed == [a.session_id], "the departure's push")
        assert rig.pushed == [a.session_id]
        assert _pushed(rig, slot) == [1]

    _run(data_dir, scenario)


def test_a_departure_with_an_answer_in_flight_holds_the_older_one_back(
    data_dir: Path,
) -> None:
    """R3: the newer answer pushes as it lands, and once. Mutation: `_departure_started`
    reads `quiet` as True -> an old answer pushed with a new one coming -> RED."""

    async def scenario(rig: Rig) -> None:
        a = await rig.live("a")
        slot = _slot_id(rig, a.connection.pc_id)
        _landing(a)
        a.in_flight = asyncio.Event()
        await rig.dispatcher.disconnect(None, owner_left=True)
        await until(
            lambda: state_of(rig, a.connection.pc_id) == "departing", "A departing"
        )
        assert _last_landing(rig, slot) == 1
        assert _pushed(rig, slot) == [], "the older answer was pushed"
        _landing(a, sequence=2)
        await until(lambda: rig.pushed == [a.session_id], "the newer answer's push")
        assert _pushed(rig, slot) == [1, 2]
        a.in_flight.set()

    _run(data_dir, scenario)


def test_an_owner_left_stopped_outright_pushes_the_answer_that_landed_before_it(
    data_dir: Path,
) -> None:
    """R3: no departure to wait out, so `stopped` is `departing` then `departed`, and
    nothing else reports it. Mutation: drop that branch -> nothing tells them -> RED."""

    async def scenario(rig: Rig) -> None:
        a = await rig.live("a")
        slot = _slot_id(rig, a.connection.pc_id)
        del pipeline._owner_left_deliverers[a.connection]  # pyright: ignore[reportPrivateUsage]
        _landing(a)
        assert await rig.dispatcher.disconnect(None, owner_left=True)
        await until(lambda: rig.pushed == [a.session_id], "the backstop push")
        assert _pushed(rig, slot) == [1]

    _run(data_dir, scenario)


# A cancel held behind a command (F10, §2 lanes).


def test_a_cancel_held_behind_a_commit_counts_as_sent_once_it_goes(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its reply frees the slot's line a step after `_perform` looks, so a held cancel
    read unsent until RETIRED: `/ready` counted an attempt nobody holds, and the next
    `negotiate` listed it again. Mutation: mark nothing when the line frees it -> RED."""

    async def scenario(rig: Rig) -> None:
        await rig.seam("barrier", "arm", page=_PAGE_A, deadline_s=_BARRIER_S)
        b = await rig.offered("b", page=_PAGE_A)
        worker = rig.hosting(b.pc_id)
        _connect(worker, b.pc_id)
        await until(
            lambda: bool(rig.armed_in(worker.index)[0].held), "B held at its commit"
        )
        ending = asyncio.Event()
        end_attempt = worker.host._end_attempt  # pyright: ignore[reportPrivateUsage]

        async def held(slot: object) -> object:
            await ending.wait()
            return await end_attempt(cast("_Slot", slot))

        monkeypatch.setattr(worker.host, "_end_attempt", held)
        cancels, negotiates = heard(worker, "cancel"), heard(worker, "negotiate")
        assert await rig.dispatcher.disconnect(b.pc_id)
        assert state_of(rig, b.pc_id) == "cancelling"
        await rig.seam("barrier", "release", page=_PAGE_A)
        await until(lambda: bool(cancels), "the cancel reached the worker")
        assert state_of(rig, b.pc_id) == "cancelling"
        assert _lanes(rig)[worker.index]["attempts"] == 0
        next_offer = asyncio.create_task(rig.offered("next", page=_PAGE_B, sequence=2))
        await until(lambda: bool(negotiates), "the next offer reached the worker")
        ending.set()
        await next_offer
        (negotiate,) = negotiates
        assert negotiate["supersedes"] == []

    _run(data_dir, scenario, count=1)


def test_a_cancel_that_goes_at_once_frees_its_attempt_while_the_slot_ends(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """§2 lanes: CANCELLING's capacity moves when its cancel is on the wire. Mutation:
    `_perform` marks nothing -> an attempt nobody holds is counted -> RED."""

    async def scenario(rig: Rig) -> None:
        attempt = await rig.offered("a")
        worker = rig.hosting(attempt.pc_id)
        ending = asyncio.Event()
        end_attempt = worker.host._end_attempt  # pyright: ignore[reportPrivateUsage]

        async def held(slot: object) -> object:
            await ending.wait()
            return await end_attempt(cast("_Slot", slot))

        monkeypatch.setattr(worker.host, "_end_attempt", held)
        assert await rig.dispatcher.disconnect(attempt.pc_id)
        assert state_of(rig, attempt.pc_id) == "cancelling"
        assert _lanes(rig)[worker.index]["attempts"] == 0
        ending.set()
        await until(lambda: state_of(rig, attempt.pc_id) is None, "the attempt ended")

    _run(data_dir, scenario, count=1)


# Trickled candidates (§4).


def _attached_candidates(
    connection: FakeConnection, monkeypatch: pytest.MonkeyPatch
) -> list[object]:
    attached: list[object] = []

    async def add_ice_candidate(candidate: object) -> None:
        attached.append(candidate)

    monkeypatch.setattr(connection, "add_ice_candidate", add_ice_candidate, False)
    return attached


def _candidate() -> WebRTCIceCandidate:
    return WebRTCIceCandidate(candidate=_LINE, sdp_mid="0", sdp_mline_index=0)


def test_a_candidate_behind_the_workers_version_is_sent_again_and_attached(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A grant's prefix moves `v` before main hears: a candidate during a build always
    starts stale. Mutation: `_CANDIDATE_TRIES = 1` -> it is dropped -> RED."""

    async def scenario(rig: Rig) -> None:
        rig.builds.held = asyncio.Event()
        answer = await rig.offered("a")
        worker = rig.hosting(answer.pc_id)
        attached = _attached_candidates(
            worker.handler.connections[answer.pc_id], monkeypatch
        )
        _connect(worker, answer.pc_id)
        await until(lambda: answer.pc_id in worker.conversations, "the build began")
        await until(lambda: state_of(rig, answer.pc_id) == "promoting", "promoting")
        asked = heard(worker, "candidate")
        attaching = asyncio.create_task(
            rig.dispatcher.add_ice_candidate(answer.pc_id, _candidate())
        )
        await until(lambda: len(asked) == 2, "asked again at the reported version")
        rig.builds.held.set()
        assert await attaching
        assert len(attached) == 1

    _run(data_dir, scenario, count=1)


def test_a_candidate_for_a_slot_the_worker_has_ended_stops_at_its_first_answer(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Main has not heard yet: `stale` at RETIRED is final, and asks nothing again.
    Mutation: `_add_ice_candidate` ignores RETIRED -> three asks for no peer -> RED."""

    async def scenario(rig: Rig) -> None:
        a = await rig.live("a")
        pc_id = a.connection.pc_id
        worker = rig.hosting(pc_id)
        lose_on_the_way(worker, "pipeline_ended", monkeypatch)
        a.task.cancel()
        held = worker.host._slots  # pyright: ignore[reportPrivateUsage]
        await until(lambda: not held, "the worker let go")
        assert state_of(rig, pc_id) == "live"
        candidates = heard(worker, "candidate")
        assert not await rig.dispatcher.add_ice_candidate(pc_id, _candidate())
        assert len(candidates) == 1

    _run(data_dir, scenario, count=1)


# What a worker refused, as the route's failures (§4).


@pytest.mark.parametrize(
    ("status", "failure"),
    [(409, ConnectionConflict), (422, InvalidOffer), (500, VoiceUnavailable)],
)
def test_a_worker_refusing_an_offer_reaches_the_route_as_the_same_failure(
    data_dir: Path, status: int, failure: type[Exception]
) -> None:
    """409 and 422 are not 503, which the client would retry. Mutation:
    `_refused_by_worker` always unavailable -> RED."""

    async def scenario(rig: Rig) -> None:
        rig.workers[1].handler.failure = HTTPException(status, detail="no")
        with pytest.raises(failure):
            await rig.offered("refused")
        await until(lambda: rig.dispatcher.lane_counts().quiescent, "the lane free")

    _run(data_dir, scenario, count=1)


# A plain disconnect (§4).


def test_a_plain_disconnect_naming_a_turn_waits_for_it_and_one_naming_none_does_not(
    data_dir: Path,
) -> None:
    """A turn the client sent and has no answer for departs. Mutation: `retire` carries
    no named turns -> a plain stop cuts the turn off -> RED."""

    async def scenario(rig: Rig) -> None:
        a = await rig.live("a", session="0" * 32)
        a.in_flight = asyncio.Event()
        assert await rig.dispatcher.disconnect(
            a.connection.pc_id, pending_turn_ids=("turn-1",)
        )
        await until(
            lambda: state_of(rig, a.connection.pc_id) == "departing", "A departing"
        )
        a.in_flight.set()
        await until(lambda: state_of(rig, a.connection.pc_id) is None, "A finished")
        b = await rig.live("b", sequence=2, session="1" * 32)
        assert await rig.dispatcher.disconnect(b.connection.pc_id)
        await until(lambda: state_of(rig, b.connection.pc_id) is None, "B stopped")

    _run(data_dir, scenario)


# Attaching (F3's `_attach`, R19).


def test_a_worker_gone_before_its_stream_opened_is_never_attached(
    data_dir: Path,
) -> None:
    """The supervisor's word beats the socket's. Mutation: drop the `_gone` check -> a
    dead incarnation is assignable -> RED."""

    async def scenario(rig: Rig) -> None:
        worker = rig.workers[1]
        rig.dispatcher.worker_gone(worker.index, worker.incarnation)
        rig.dispatcher.worker_warm(
            worker.index,
            "next-incarnation",
            worker.socket_path,
            BOOT_ID,
            said_warm=True,
        )
        rig.dispatcher.worker_gone(worker.index, "next-incarnation")
        background = rig.dispatcher._background  # pyright: ignore[reportPrivateUsage]
        await until(lambda: not background, "the attach ended")
        assert not rig.dispatcher.host_lanes()

    _run(data_dir, scenario, count=1)


# `intake_foreign` with no owner yet (spec:424, §6.2).


def test_a_turn_for_a_session_whose_owner_went_wakes_the_departure_still_holding_it(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """§6.2's wake: else every entry of the session. A's replacement took the session
    and was replaced in turn, which leaves A finishing with no owner. Mutation: wake
    the owner alone -> A sleeps and the resent turn waits for the next one -> RED."""
    session, other = "0" * 32, "1" * 32
    woken: list[str] = []

    def wake(session_id: str) -> bool:
        woken.append(session_id)
        return True

    monkeypatch.setattr(pipeline, "wake_voice_intake_owner", wake)

    async def scenario(rig: Rig) -> None:
        a = await rig.live("a", session=session)
        a.in_flight = asyncio.Event()
        await rig.dispatcher.disconnect(None, owner_left=True)
        await until(
            lambda: state_of(rig, a.connection.pc_id) == "departing", "A departing"
        )
        b = await rig.live("b", session=session, sequence=2)
        c = await rig.live("c", session=other, sequence=3)
        await until(lambda: state_of(rig, b.connection.pc_id) is None, "B replaced")
        state = rig.dispatcher._state  # pyright: ignore[reportPrivateUsage]
        assert (
            state.session_owner(AccountId(DEFAULT_ACCOUNT_ID), SessionId(session))
            is None
        )
        c.reports.intake_foreign(session, "turn-1")
        await until(lambda: woken == [session], "A woke")
        a.in_flight.set()

    _run(data_dir, scenario)


# §5.5 move-on: what an ended holder owned, its session's live conversation claims.


@dataclass(frozen=True, slots=True)
class _Woken:
    """One `wake_intake` as a worker heard it, and the store as it stood then."""

    worker: int
    slot: str
    released: tuple[str, ...]
    claim_token: str | None


def _woken(rig: Rig, turn_id: str) -> list[_Woken]:
    """Every `wake_intake` any worker hears, with U's claim read as it arrives."""
    woken: list[_Woken] = []
    for worker in rig.workers.values():
        executor = worker.service.executor
        carry_out = executor._prefixes["wake_intake"]  # pyright: ignore[reportPrivateUsage]

        def prefix(
            header: Mapping[str, object],
            index: int = worker.index,
            carry_out: Callable[[Mapping[str, object]], Admission] = carry_out,
        ) -> Admission:
            body = cast("Mapping[str, object]", header["body"])
            intake = rig.store.voice_intake(turn_id, include_pcm=False)
            woken.append(
                _Woken(
                    index,
                    str(body["slot"]),
                    tuple(rig.released),
                    None if intake is None else intake.claim_token,
                )
            )
            return carry_out(header)

        executor.register("wake_intake", prefix)
    return woken


@pytest.mark.parametrize("end", ["retired", "died"])
def test_an_ended_owner_wakes_its_sessions_live_conversation_once_its_claims_are_back(
    data_dir: Path, end: str
) -> None:
    """§5.5 move-on (Sol `4d7a1fa` #1) across the real pair. A owns U: its scheduler
    dispatched U under a store claim of A's. The page returns on B, of the same
    session; then A ends, retired by B's commit or with its worker dead. Main releases
    A's claims and only then sends B `wake_intake`, so B's scheduler finds U claimable
    at once rather than at its next pass, or never if B's peer closes first.

    Observation window: from A's end until a worker hears a wake, bounded by the rig's
    5 s; U's claim is read as the wake arrives. Reddening value: no wake (as at
    `4d7a1fa`, whose `_move_on` only deletes), a wake to anyone but B, or one that
    arrives with U still claimed by A. Mutation: `_move_on` deletes only -> RED."""
    turn_id = str(uuid.uuid4())

    async def scenario(rig: Rig) -> None:
        session = rig.store.create_session()
        a = await rig.live("a", session=session)
        a_pc = a.connection.pc_id
        rig.store.accept_voice_intake(
            session, turn_id, b"\x10\x27\xf0\xd8" * 800, 16_000, persona="luna"
        )
        [claim] = rig.store.claim_pending_voice_intakes(
            session, claimant=f"{a_pc}:{uuid.uuid4().hex}"
        )
        assert claim.claim_token is not None
        a.reports.intake_dispatched(session, (turn_id,))
        state = rig.dispatcher._state  # pyright: ignore[reportPrivateUsage]
        account = AccountId(DEFAULT_ACCOUNT_ID)
        await until(
            lambda: state.turn_owner(account, turn_id) is not None, "U owned by A"
        )
        home = rig.hosting(a_pc)
        if end == "died":
            rig.dispatcher.worker_retiring(home.index, home.incarnation)
        woken = _woken(rig, turn_id)
        b = await rig.live("b", session=session, sequence=2)
        b_pc = b.connection.pc_id
        b_slot = str(_slot_id(rig, b_pc))
        if end == "died":
            assert rig.hosting(b_pc).index != home.index, "B shares A's dying worker"
            rig.dispatcher.worker_gone(home.index, home.incarnation)
        await until(lambda: state_of(rig, a_pc) is None, "A over")
        deadline = time.monotonic() + 5.0
        while not woken and time.monotonic() < deadline:
            await asyncio.sleep(0.005)
        print(
            f"[move-on {end}] a={a_pc} b={b_pc} b_slot={b_slot} "
            f"b_worker={rig.hosting(b_pc).index} woken={woken} "
            f"owner={state.turn_owner(account, turn_id)}"
        )
        assert [(w.worker, w.slot) for w in woken] == [
            (rig.hosting(b_pc).index, b_slot)
        ], woken
        assert a_pc in woken[0].released, f"woken before A's claims went: {woken}"
        assert woken[0].claim_token is None, f"U still claimed at the wake: {woken}"
        assert state.turn_owner(account, turn_id) is None

    _run(data_dir, scenario)


# An attempt's end reports as that attempt's (R25).


def _outcomes_logged(log: io.StringIO, event_name: str) -> list[object]:
    return [
        record.get("outcome")
        for record in map(json.loads, log.getvalue().splitlines())
        if record.get("event.name") == event_name
    ]


def test_a_replaced_attempts_end_reports_under_its_own_slot(
    data_dir: Path, broad_log: io.StringIO, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R25 (merge review P3-6): B is still pending when a reload's C replaces it, so B's
    end runs inside C's `negotiate`, and what B's peer reports as it closes must reach
    main keyed to B's slot. The close makes the note a transport's handlers make.
    Window (G-17): from C's offer to B's slot ending, which follows the close on the
    stream. RED if the close's `activity` names another slot, or a `worker.arbitration`
    reads `unattributed`. Mutation: `_end_in_background` without B's arbiter -> RED."""

    async def scenario(rig: Rig) -> None:
        b = await rig.offered("b", page=_PAGE_A)
        slot_b = str(_slot_id(rig, b.pc_id))
        worker = rig.hosting(b.pc_id)
        activities = said(worker, "activity", monkeypatch)
        on_close: list[Mapping[str, object]] = []

        async def the_transports_note() -> None:
            before = len(activities)
            attention.the_owner_is_connected(b.pc_id)
            on_close.extend(activities[before:])

        worker.handler.connections[b.pc_id].disconnect_hook = the_transports_note
        c = await rig.offered("c", page=_PAGE_A, sequence=2)
        slot_c = str(_slot_id(rig, c.pc_id))
        assert rig.hosting(c.pc_id).index == worker.index
        await until(lambda: state_of(rig, b.pc_id) is None, "B's slot ended")
        keyed = [(body["slot"], body["kind"]) for body in on_close]
        print(f"[r25] b={slot_b} c={slot_c} on_close={keyed}")
        assert on_close, "B's peer closed reporting nothing: the window was not reached"
        assert [body["slot"] for body in on_close] == [slot_b], "keyed to another slot"

    _run(data_dir, scenario, count=1)
    negotiated = _outcomes_logged(broad_log, "voice.negotiate")
    arbitration = _outcomes_logged(broad_log, "worker.arbitration")
    print(f"[r25] negotiated={negotiated} arbitration={arbitration}")
    assert negotiated, "the log caught nothing of the run, so its silence says nothing"
    assert "unattributed" not in arbitration, "an attempt's end reported as nobody's"


# Threads and faults on the stream.


def test_a_row_written_on_a_store_thread_is_reported_from_the_loop(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The stream's `seq` has one order only if one thread writes it. Mutation: call
    `_emit` directly -> `seq` is taken and written off the loop -> RED."""
    threads: list[int] = []
    emit = CommandExecutor.emit

    def noted(self: CommandExecutor, message_type: str, **fields: object) -> None:
        if message_type == "session_bound":
            threads.append(threading.get_ident())
        emit(self, message_type, **fields)  # type: ignore[arg-type]

    monkeypatch.setattr(CommandExecutor, "emit", noted)

    async def scenario(rig: Rig) -> None:
        a = await rig.live("a")
        threads.clear()
        await asyncio.to_thread(a.reports.session_persisted)
        await until(
            lambda: rig.dispatcher.ephemeral_session(a.session_id) is None, "revoked"
        )
        assert threads == [threading.get_ident()]

    _run(data_dir, scenario)


def test_a_failure_applying_a_report_leaves_the_stream_to_the_rest(
    data_dir: Path, broad_log: io.StringIO, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The stream's reader applies events, so an exception there would end the stream
    and every conversation on it. Mutation: no `except` in `_guarded` -> RED."""

    async def scenario(rig: Rig) -> None:
        rig.builds.held = asyncio.Event()
        lost = await rig.offered("lost")
        worker = rig.hosting(lost.pc_id)

        def refused() -> int:
            raise RuntimeError("no lease to give")

        leases = rig.dispatcher._leases  # pyright: ignore[reportPrivateUsage]
        with monkeypatch.context() as patch:
            patch.setattr(leases, "mint", refused)
            _connect(worker, lost.pc_id)
            await until(lambda: lost.pc_id in worker.conversations, "the build began")
            rig.builds.held.set()
            await until(
                lambda: '"operation": "event"' in broad_log.getvalue(), "the report"
            )
        answer = await rig.offered("next", sequence=2)
        assert state_of(rig, answer.pc_id) == "pending"

    _run(data_dir, scenario, count=1)
    records = map(json.loads, broad_log.getvalue().splitlines())
    (failure,) = [
        record
        for record in records
        if record.get("event.name") == "voice.dispatch"
        and record.get("operation") == "event"
    ]
    assert failure["error.type"] == "RuntimeError"
