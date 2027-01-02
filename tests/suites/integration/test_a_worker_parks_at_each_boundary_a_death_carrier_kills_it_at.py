"""A worker parks a connection at each boundary a worker-death carrier kills it at (C3).

C3 Part 1 kills a worker at a connection's setup boundaries, so each needs a barrier
that the carrier can trust: it parks only that step, and its `held` record names the
process to kill (incarnation and pid) once the boundary is reached, never at arming.
`barrier` is before the commit already (C2 H6); these are the three around it:
before the answer leaves (`hold_before_answer`), once main has routed the peer and it
connects (`hold_before_peer_connected`), and after the commit, before `committed`
leaves (`hold_before_committed`).

The real dispatcher, control streams and hosts over real sockets (`hosted_workers`).

**Observation windows (G-17).** From arming to the `held` record, bounded by `until`;
then main's view of the slot is read once while it is held, and again once released.

**Reddening values.** Never held (the hook is gone); main's slot past the boundary
while held (`pending`, `live`), a stale candidate's report included; a `held` record
naming another incarnation or pid.

Each test names the mutation that reds it.
"""

from __future__ import annotations

import asyncio
import io
import json
import os
from collections.abc import Callable, Coroutine
from pathlib import Path
from typing import Final, cast

import pytest

from tests.suites.integration.test_pipecat_runtime import FakePeerEmits
from tests.utils.hosted_workers import Rig, hosted_workers, state_of, until
from therapy.voice.contracts import WebRTCIceCandidate
from therapy.voice.fence import DEFAULT_ACCOUNT_ID
from therapy.voice.workers.dispatch_state import AccountId, WorkerIndex

pytestmark = [pytest.mark.integration, pytest.mark.needs_pipecat]

_ENV: Final = "THERAPY_E2E_LIFECYCLE_FAULT"
_PAGE: Final = "page-B"
_HOLD_S: Final = 10.0


@pytest.fixture(autouse=True)
def seams_switched_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(_ENV, "1")


def _run(
    data_dir: Path,
    scenario: Callable[[Rig], Coroutine[object, object, None]],
    *,
    count: int = 1,
) -> None:
    async def run() -> None:
        async with hosted_workers(data_dir, count=count) as rig:
            await scenario(rig)

    asyncio.run(run())


def _holding(rig: Rig, name: str) -> tuple[str, ...]:
    return tuple(
        pc_id for seam in rig.armed_in(1) if seam.name == name for pc_id in seam.held
    )


def _held_records(stream: io.StringIO, name: str) -> list[dict[str, object]]:
    records = [
        cast("dict[str, object]", json.loads(line))
        for line in stream.getvalue().splitlines()
        if line.strip()
    ]
    return [
        record
        for record in records
        if record.get("event.name") == "test_seam"
        and record.get("operation") == name
        and record.get("outcome") == "held"
    ]


def _assert_names_the_worker(
    stream: io.StringIO, rig: Rig, name: str, pc_id: str
) -> None:
    (held,) = _held_records(stream, name)
    measured = {key: held.get(key) for key in ("incarnation", "pid", "pc_id")}
    expected = {"incarnation": rig.workers[1].incarnation, "pid": os.getpid()}
    print(f"[{name}] held={measured}", flush=True)
    assert measured == {**expected, "pc_id": pc_id}, (
        f"the {name} record does not name the process holding {pc_id!r}: {measured!r}"
    )


def _connect(rig: Rig, pc_id: str) -> None:
    peer = cast(FakePeerEmits, rig.hosting(pc_id).handler.connections[pc_id].pc)
    peer.connect()


def test_an_answer_is_held_in_its_worker_before_it_leaves(
    data_dir: Path, broad_log: io.StringIO
) -> None:
    """Main has reserved the slot and has no route for it while the answer is held.
    Mutation: no `hold_before_answer` in `_negotiated` -> never held -> RED."""

    async def scenario(rig: Rig) -> None:
        await rig.seam("hold_before_answer", "arm", page=_PAGE, deadline_s=_HOLD_S)
        offer = asyncio.create_task(rig.offered("held-answer", page=_PAGE))
        await until(
            lambda: bool(_holding(rig, "hold_before_answer")), "the answer held"
        )
        state = rig.dispatcher._state  # pyright: ignore[reportPrivateUsage]
        attempt = state.current_attempt(AccountId(DEFAULT_ACCOUNT_ID))
        slot = None if attempt is None else state.slot(attempt)
        reserved = None if slot is None else (slot.state.value, slot.pc_id)
        print(f"[hold_before_answer] main={reserved} offer_done={offer.done()}")
        assert not offer.done(), "the offer was answered while its answer was held"
        assert reserved == ("reserved", None), f"main moved past T1: {reserved!r}"
        released = await rig.seam("hold_before_answer", "release", page=_PAGE)
        answer = await asyncio.wait_for(offer, timeout=5.0)
        assert released == (answer.pc_id,)
        assert state_of(rig, answer.pc_id) == "pending"
        _assert_names_the_worker(broad_log, rig, "hold_before_answer", answer.pc_id)

    _run(data_dir, scenario)


def test_a_routed_peer_that_connects_is_held_before_main_hears_of_it(
    data_dir: Path, broad_log: io.StringIO
) -> None:
    """T2 is done (main routes the peer), T4 not begun while it is held.
    Mutation: no `hold_before_peer_connected` in `granted` -> never held -> RED."""

    async def scenario(rig: Rig) -> None:
        answer = await rig.offered("held-connect", page=_PAGE)
        await rig.seam(
            "hold_before_peer_connected", "arm", page=_PAGE, deadline_s=_HOLD_S
        )
        _connect(rig, answer.pc_id)
        await until(
            lambda: _holding(rig, "hold_before_peer_connected") == (answer.pc_id,),
            "the connected peer held",
        )
        held_state = state_of(rig, answer.pc_id)
        print(f"[hold_before_peer_connected] main={held_state}")
        assert held_state == "pending", f"main moved past T2: {held_state!r}"
        await rig.seam("hold_before_peer_connected", "release", page=_PAGE)
        await until(lambda: state_of(rig, answer.pc_id) == "live", "it went live")
        _assert_names_the_worker(
            broad_log, rig, "hold_before_peer_connected", answer.pc_id
        )

    _run(data_dir, scenario)


def test_a_commit_the_worker_made_is_held_before_main_hears_of_it(
    data_dir: Path, broad_log: io.StringIO
) -> None:
    """The worker's commit has landed and it still reports the slot COMMITTING, as main
    has it: a report while held (a stale candidate's) must not land the commit (R13).
    Mutation: no `hold_before_committed` in `_run_commit` -> never held -> RED."""

    async def scenario(rig: Rig) -> None:
        await rig.seam("hold_before_committed", "arm", page=_PAGE, deadline_s=_HOLD_S)
        answer = await rig.offered("held-commit", page=_PAGE)
        _connect(rig, answer.pc_id)
        await until(
            lambda: _holding(rig, "hold_before_committed") == (answer.pc_id,),
            "the committed slot held",
        )
        # A trickled candidate is answered `stale` with the slot's state, which main
        # adopts (R13): while held, that state must not say the commit landed.
        await rig.dispatcher.add_ice_candidate(
            answer.pc_id,
            WebRTCIceCandidate(
                candidate="candidate:1 1 UDP 2122260223 192.0.2.1 54400 typ host",
                sdp_mid="0",
                sdp_mline_index=0,
            ),
        )
        host = rig.workers[1].host
        worker_slots = host._slots  # pyright: ignore[reportPrivateUsage]
        in_worker = [slot.state for slot in worker_slots.values()]
        in_main = state_of(rig, answer.pc_id)
        print(f"[hold_before_committed] main={in_main} worker={in_worker}")
        assert (in_main, in_worker) == ("committing", ["COMMITTING"]), (
            f"not held unreported in the worker and unheard in main: "
            f"{(in_main, in_worker)!r}"
        )
        await rig.seam("hold_before_committed", "release", page=_PAGE)
        await until(lambda: state_of(rig, answer.pc_id) == "live", "main heard it")
        _assert_names_the_worker(broad_log, rig, "hold_before_committed", answer.pc_id)

    _run(data_dir, scenario)


def test_a_seam_is_let_go_in_every_living_worker_as_another_dies(
    data_dir: Path,
) -> None:
    """A carrier lets its barrier go straight after the kill, before main has heard
    of the death: the stream to the dead worker has ended, and the release still goes
    to every living worker and answers. Reddening value: the release raising
    `WorkerUnavailable`, or the living worker still armed. Mutation:
    `_asked_every_worker` lets a dead stream's failure through -> RED."""

    async def scenario(rig: Rig) -> None:
        await rig.seam("hold_before_committed", "arm", page=_PAGE, deadline_s=_HOLD_S)
        armed = [len(rig.armed_in(index)) for index in (1, 2)]
        workers = rig.dispatcher._workers  # pyright: ignore[reportPrivateUsage]
        dying = workers[WorkerIndex(1)].control
        dying.end()
        released = await rig.seam("hold_before_committed", "release", page=_PAGE)
        living = rig.armed_in(2)
        print(
            f"[release as one dies] armed={armed} released={released} living={living}"
        )
        assert armed == [1, 1], f"the seam was not armed in both workers: {armed!r}"
        assert released == (), f"a release with nothing held let go of {released!r}"
        assert living == [], f"the living worker kept the seam: {living!r}"

    _run(data_dir, scenario, count=2)


def test_first_recording_does_not_take_the_previous_lease_during_reconnect(data_dir: Path) -> None:
    from therapy.voice.stream_ingest import StoreAcceptor

    async def scenario(rig: Rig) -> None:
        session = (await rig.live("first", persona="nico")).session_id
        await rig.caught_up()
        binding = rig.dispatcher.first_turn_binding

        def owner(sid: str) -> tuple[str | None, int] | None:
            return binding(sid, account_id=DEFAULT_ACCOUNT_ID)

        previous = owner(session)
        assert previous is not None
        acceptor = StoreAcceptor(lambda: rig.store, lambda _: None, first_turn=owner)
        pcm = b"\x10\x00" * 1600
        await rig.seam("hold_before_committed", "arm", page=_PAGE, deadline_s=_HOLD_S)
        answer = await rig.offered("replacement", page=_PAGE, session=session, persona="nico", capability=object())
        _connect(rig, answer.pc_id)
        await until(lambda: _holding(rig, "hold_before_committed") == (answer.pc_id,), "commit held")
        try:
            assert not rig.store.has_session(session)
            ack = await acceptor.accept(session, "opening", pcm, {"existing": True})
            assert ack.get("reason") == "session_not_stored", ack
            assert not rig.store.has_session(session)
        finally:
            await rig.seam("hold_before_committed", "release", page=_PAGE)
        await until(lambda: state_of(rig, answer.pc_id) == "live", "new lease committed")
        current = owner(session)
        assert current is not None
        assert current[1] > previous[1]
        ack = await acceptor.accept(session, "opening", pcm, {"existing": True})
        assert ack["status"] == "accepted", ack
        assert rig.store.session_lease(session) == current[1]
        assert rig.store.session_persona(session) == "nico"

    _run(data_dir, scenario)
