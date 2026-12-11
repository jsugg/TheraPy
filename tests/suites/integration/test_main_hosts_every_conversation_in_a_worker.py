"""Main hosts nothing: it reserves, routes and pushes, and workers converse (C2 S7f).

The real dispatcher over real worker hosts on real sockets (`hosted_workers`), with
the pipeline reduced to what main can see of it, so each decision below is read off
both ends. `test_a_message_sent_just_before_leaving…` is the same path in a browser.

Each test names the mutation that reds it.
"""

from __future__ import annotations

import asyncio
import io
import json
import tempfile
import uuid
from collections.abc import Callable, Coroutine, Iterator, Mapping
from pathlib import Path
from typing import cast

import httpx
import pytest

from tests.suites.integration.test_pipecat_runtime import FakePeerEmits
from tests.utils import hosted_workers as hosted_workers_module
from tests.utils.hosted_workers import (
    ACCOUNT_B,
    BOOT_ID,
    WITHIN_S,
    Rig,
    heard,
    hosted_workers,
    state_of,
    until,
)
from therapy.inference.protocol import MAX_HEADER_BYTES, Frame
from therapy.integrations.pipecat import pipeline
from therapy.memory.store import MemoryStore
from therapy.voice import attention, lifecycle_seams, live
from therapy.voice.contracts import (
    ConnectionConflict,
    EphemeralSession,
    InvalidOffer,
    SessionTarget,
    VoiceUnavailable,
    VoiceWarming,
    WebRTCOffer,
)
from therapy.voice.fence import DEFAULT_ACCOUNT_ID
from therapy.voice.push import Landing
from therapy.voice.workers import dispatcher as dispatcher_module
from therapy.voice.workers.client import Intent, WorkerControl, WorkerUnavailable
from therapy.voice.workers.dispatch_state import AccountId, PcId
from therapy.voice.workers.protocol import landing_id
from therapy.voice.workers.service import Admission, CommandBody, CommandExecutor, Reply

pytestmark = [pytest.mark.integration, pytest.mark.raw_metrics]

_PAGE_A, _PAGE_B = "page-a", "page-b"

type _Scenario = Callable[[Rig], Coroutine[object, object, None]]


def test_offer_receipt_is_observed_before_its_body_and_signaling_before_build(
    data_dir: Path, broad_log: io.StringIO, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The real command stream carries the offer trace before any queued work."""
    from therapy.server import app as server

    forwarded: list[str] = []
    enqueue = CommandExecutor._enqueue  # pyright: ignore[reportPrivateUsage]

    def stages(offer_trace: str) -> list[str]:
        events = (cast(dict[str, object], json.loads(line)) for line in broad_log.getvalue().splitlines())
        return [
            str(row["operation"]) for row in events
            if row.get("event.name") == "voice.offer_timing" and row.get("trace_id") == offer_trace
        ]

    def checked(self: CommandExecutor, body: CommandBody, frame: Frame) -> None:
        if frame.header["type"] == "negotiate":
            trace = frame.header["trace"]
            assert isinstance(trace, str), "no HTTP offer trace reached the worker"
            forwarded.append(trace)
            # A later dequeue/answer cannot be credited as receipt.
            assert stages(trace) == ["worker_received"]
        enqueue(self, body, frame)

    async def scenario(rig: Rig) -> None:
        rig.builds.held = asyncio.Event()
        in_signaling = asyncio.Event()
        finish_signaling = asyncio.Event()

        async def hold_signaling() -> None:
            in_signaling.set()
            await finish_signaling.wait()

        for worker in rig.workers.values():
            worker.handler.inside = hold_signaling
        monkeypatch.setattr(server, "_voice_gateway", rig.dispatcher)
        monkeypatch.setattr(server, "_prewarm_done", True)
        monkeypatch.setattr(server, "_prewarm_task_failed", False, raising=False)
        transport = httpx.ASGITransport(app=server.app)
        try:
            async with httpx.AsyncClient(transport=transport, base_url="http://therapy") as client:
                offer = asyncio.create_task(
                    client.post("/api/offer?new_session=1", json={"type": "offer", "sdp": "test"})
                )
                reached = asyncio.create_task(in_signaling.wait())
                try:
                    done, _ = await asyncio.wait({offer, reached}, return_when=asyncio.FIRST_COMPLETED)
                    if offer in done:
                        raise AssertionError(f"offer ended before signaling: {await offer}")
                    assert len(forwarded) == 1
                    assert stages(forwarded[0]) == ["worker_received"]
                finally:
                    finish_signaling.set()
                    reached.cancel()
                    await asyncio.gather(reached, return_exceptions=True)
                response = await offer
            assert response.status_code == 200
            trace = response.headers["X-Therapy-Offer-Trace"]
            assert forwarded == [trace]
            assert stages(trace) == [
                "worker_received", "signaling_complete", "handler_complete",
                "response_started", "response_complete",
            ]
            pc_id = cast(str, response.json()["pc_id"])
            hosts = [worker for worker in rig.workers.values() if pc_id in worker.handler.connections]
            assert len(hosts) == 1
            assert pc_id not in hosts[0].conversations
        finally:
            rig.builds.held.set()

    monkeypatch.setattr(CommandExecutor, "_enqueue", checked)
    _run(data_dir, scenario, count=1)


@pytest.fixture(autouse=True)
def nothing_left_connecting() -> Iterator[None]:
    yield
    attention.the_owner_is_connected()


@pytest.fixture(autouse=True)
def fresh_seams(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lifecycle_seams, "SEAMS", lifecycle_seams.LifecycleSeams())


def _run(data_dir: Path, scenario: _Scenario, *, count: int = 2) -> None:
    async def run() -> None:
        async with hosted_workers(data_dir, count=count) as rig:
            await scenario(rig)

    asyncio.run(run())


def _hosts(rig: Rig) -> list[dict[str, object]]:
    return [host.as_readiness() for host in rig.dispatcher.host_lanes()]


def _on_worker(rig: Rig, pc_id: str) -> int:
    return rig.hosting(pc_id).index


# Assignment, across accounts (spec S7f, "two accounts"; R11).


def test_an_offer_with_no_worker_warm_is_told_to_wait(data_dir: Path) -> None:
    """Rule 5, from the moment the gateway exists (R19). Mutation: raise plain
    `VoiceUnavailable` -> the client gives up instead of retrying -> RED."""

    async def scenario(rig: Rig) -> None:
        for worker in rig.workers.values():
            rig.dispatcher.worker_gone(worker.index, worker.incarnation)
        with pytest.raises(VoiceWarming):
            await rig.offered("cold")

    _run(data_dir, scenario)


def test_two_accounts_offering_at_once_for_one_lane_reserve_it_once(
    data_dir: Path,
) -> None:
    """Mutation: an await between `assign` and `reserve` -> both get the lane -> RED."""

    async def scenario(rig: Rig) -> None:
        outcomes = await asyncio.gather(
            rig.offered("mine"),
            rig.offered("theirs", account=ACCOUNT_B, page=_PAGE_B),
            return_exceptions=True,
        )
        assert sorted(type(outcome).__name__ for outcome in outcomes) == [
            "VoiceWarming",
            "WebRTCAnswer",
        ]

    _run(data_dir, scenario, count=1)


def test_another_accounts_offer_never_preempts_a_live_conversation(
    data_dir: Path,
) -> None:
    """I5. Mutation: rule 4 ignores the lane's account -> B joins A's lane -> RED."""

    async def scenario(rig: Rig) -> None:
        a = await rig.live("a")
        b = await rig.live("b", account=ACCOUNT_B, page=_PAGE_B)
        pc_a, pc_b = a.connection.pc_id, b.connection.pc_id
        assert _on_worker(rig, pc_a) != _on_worker(rig, pc_b)
        assert state_of(rig, pc_a) == "live"
        assert not a.peer.disconnected

    _run(data_dir, scenario)


def test_a_resume_never_enters_a_lane_another_account_holds(
    data_dir: Path,
) -> None:
    """Rule 2. Mutation: drop its lane check -> the offer lands beside B -> RED."""

    async def scenario(rig: Rig) -> None:
        a = await rig.live("a")
        worker = _on_worker(rig, a.connection.pc_id)
        await rig.dispatcher.disconnect(a.connection.pc_id)
        await until(lambda: state_of(rig, a.connection.pc_id) is None, "A retired")
        taken = await rig.live("b", account=ACCOUNT_B, page=_PAGE_B)
        assert _on_worker(rig, taken.connection.pc_id) == worker
        resumed = await rig.offered("a2", session=a.session_id, sequence=2)
        assert _on_worker(rig, resumed.pc_id) != worker

    _run(data_dir, scenario)


def test_a_build_that_lost_its_slot_is_stopped_and_gets_no_commit(
    data_dir: Path,
) -> None:
    """T6, §4 step 8. Mutation: `built` commits a CANCELLING slot -> two owners."""

    async def scenario(rig: Rig) -> None:
        rig.builds.held = asyncio.Event()
        first = await rig.offered("first")
        worker = rig.hosting(first.pc_id)
        cast(FakePeerEmits, worker.handler.connections[first.pc_id].pc).connect()
        await until(lambda: first.pc_id in worker.conversations, "the build began")
        await until(lambda: state_of(rig, first.pc_id) == "promoting", "promoting")
        later = await rig.offered("later", sequence=2)
        assert _on_worker(rig, later.pc_id) == worker.index
        rig.builds.held.set()
        await until(lambda: state_of(rig, first.pc_id) is None, "the first let go")
        assert worker.handler.connections[first.pc_id].disconnected
        assert worker.conversations[first.pc_id].task.done()
        assert state_of(rig, later.pc_id) == "pending"

    _run(data_dir, scenario)


def test_an_offer_older_than_one_already_seen_is_refused(data_dir: Path) -> None:
    """Main's stale-seq check. Mutation: skip it -> the older attempt mints -> RED."""

    async def scenario(rig: Rig) -> None:
        await rig.offered("newer", sequence=5)
        with pytest.raises(ConnectionConflict):
            await rig.offered("older", sequence=4)

    _run(data_dir, scenario)


def test_an_offer_no_control_frame_can_carry_is_refused_cleanly(
    data_dir: Path,
) -> None:
    """HTTP takes 256 KiB, a frame 64: nothing is reserved for one that cannot go."""

    async def scenario(rig: Rig) -> None:
        with pytest.raises(InvalidOffer):
            await rig.dispatcher.negotiate(
                WebRTCOffer(sdp="v" * MAX_HEADER_BYTES, type="offer"),
                SessionTarget(session_id=None, new_session=True),
            )
        assert all(host["attempts"] == 0 for host in _hosts(rig))

    _run(data_dir, scenario)


# T5b, across workers.


def test_a_commit_retires_the_old_conversation_in_its_own_worker(
    data_dir: Path,
) -> None:
    """T5b. Mutation: run no `Retire` -> A stays live beside B -> RED."""

    async def scenario(rig: Rig) -> None:
        a = await rig.live("a")
        b = await rig.live("b", sequence=2)
        pc_a, pc_b = a.connection.pc_id, b.connection.pc_id
        assert _on_worker(rig, pc_a) != _on_worker(rig, pc_b)
        await until(lambda: a.peer.disconnected, "A was retired")
        await until(lambda: state_of(rig, pc_a) is None, "A's slot ended")
        assert state_of(rig, pc_b) == "live"

    _run(data_dir, scenario)


def test_a_commit_in_one_worker_installs_only_once_the_old_conversation_goes(
    data_dir: Path,
) -> None:
    """One worker: `vacate` waits for main's `retire` and is released by it."""

    async def scenario(rig: Rig) -> None:
        a = await rig.live("a")
        b = await rig.live("b", sequence=2)
        assert _on_worker(rig, a.connection.pc_id) == _on_worker(
            rig, b.connection.pc_id
        )
        await until(lambda: a.peer.disconnected, "A was retired")
        assert not b.peer.disconnected

    _run(data_dir, scenario, count=1)


def test_a_plain_disconnect_of_an_attempt_and_of_a_conversation(data_dir: Path) -> None:
    """§4. A stale id is `False` with no IPC, as a tombstoned route must be."""

    async def scenario(rig: Rig) -> None:
        attempt = await rig.offered("attempt")
        assert await rig.dispatcher.disconnect(attempt.pc_id)
        await until(lambda: state_of(rig, attempt.pc_id) is None, "the attempt ended")
        assert not await rig.dispatcher.disconnect(attempt.pc_id)
        a = await rig.live("a", sequence=2)
        assert await rig.dispatcher.disconnect(a.connection.pc_id)
        await until(lambda: state_of(rig, a.connection.pc_id) is None, "A retired")
        assert _hosts(rig) == [
            {
                "host": "worker",
                "index": 1,
                "lane": "free",
                "attempts": 0,
                "departures": 0,
            },
            {
                "host": "worker",
                "index": 2,
                "lane": "free",
                "attempts": 0,
                "departures": 0,
            },
        ]

    _run(data_dir, scenario)


def test_two_offers_racing_for_one_lane_leave_the_newest(data_dir: Path) -> None:
    """§5.3: a `supersedes` and the `close_peer` its late answer owes. Mutation:
    answer an old slot as PENDING -> it holds the lane beside the newest -> RED."""

    async def scenario(rig: Rig) -> None:
        older, newer = await asyncio.gather(
            rig.offered("older", sequence=1), rig.offered("newer", sequence=2)
        )
        await until(lambda: state_of(rig, older.pc_id) is None, "the older let go")
        assert state_of(rig, newer.pc_id) == "pending"
        worker = rig.hosting(older.pc_id)
        assert worker.handler.connections[older.pc_id].disconnected
        assert not worker.handler.connections[newer.pc_id].disconnected

    _run(data_dir, scenario)


def test_a_commit_that_crosses_its_cancel_leaves_the_conversation_it_would_replace(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R2, in one worker: B committed, A stays, and B is stopped where it waits.
    Mutation: `stop_peer` waits for the takeover -> it waits for A for good -> RED."""
    monkeypatch.setenv(lifecycle_seams.LIFECYCLE_FAULT_ENV, "1")

    async def scenario(rig: Rig) -> None:
        a = await rig.live("a", page=_PAGE_A)
        await rig.seam("barrier", "arm", page=_PAGE_B, deadline_s=10.0)
        b = await rig.offered("b", page=_PAGE_B)
        worker = rig.hosting(b.pc_id)
        cast(FakePeerEmits, worker.handler.connections[b.pc_id].pc).connect()
        await until(lambda: state_of(rig, b.pc_id) == "committing", "committing")
        assert await rig.dispatcher.disconnect(b.pc_id)
        assert state_of(rig, b.pc_id) == "cancelling"
        await rig.seam("barrier", "release", page=_PAGE_B)
        await until(lambda: state_of(rig, b.pc_id) is None, "B stopped")
        assert worker.handler.connections[b.pc_id].disconnected
        assert state_of(rig, a.connection.pc_id) == "live"
        assert not a.peer.disconnected

    _run(data_dir, scenario, count=1)


def test_a_command_past_its_deadline_is_probed_and_its_state_adopted(
    data_dir: Path,
) -> None:
    """§3, R13, LD10: late is asked about, never failed. Mutation: no probe -> main
    reads RETIRING while the worker has long been DEPARTING -> RED."""

    async def scenario(rig: Rig) -> None:
        a = await rig.live("a")
        a.undecided = asyncio.Event()
        await rig.dispatcher.disconnect(None, owner_left=True, pending_turn_ids=("t",))
        await until(lambda: state_of(rig, a.connection.pc_id) == "soft_left", "soft")
        assert await rig.dispatcher.disconnect(a.connection.pc_id)
        await until(
            lambda: state_of(rig, a.connection.pc_id) == "departing",
            "the probe's report adopted",
        )
        a.undecided.set()
        await until(lambda: state_of(rig, a.connection.pc_id) is None, "A finished")

    async def run() -> None:
        async with hosted_workers(data_dir, deadlines={"retire": 0.01}) as rig:
            await scenario(rig)

    asyncio.run(run())


def test_a_reset_from_before_the_owner_left_is_answered_stale(data_dir: Path) -> None:
    """Spec's two-account list: an arm/reset inversion. The reset reaches the worker
    behind the arm that moved the slot on, and does nothing; the one sent against what
    the slot is now does (T11). Mutation: no version guard -> it undoes the arm -> RED."""

    async def scenario(rig: Rig) -> None:
        a = await rig.live("a")
        pc_id = a.connection.pc_id
        state = rig.dispatcher._state  # pyright: ignore[reportPrivateUsage]
        route = state.route(AccountId(DEFAULT_ACCOUNT_ID), PcId(pc_id))
        assert route is not None
        worker = rig.dispatcher._workers[route.worker]  # pyright: ignore[reportPrivateUsage]
        slot = str(route.slot)

        async def reported() -> Mapping[str, object]:
            frame = await worker.control.submit(
                Intent("slot_status", DEFAULT_ACCOUNT_ID, {"slot": slot})
            )
            return cast("Mapping[str, object]", frame.header["body"])

        async def reset(version: object) -> Frame:
            return await worker.control.submit(
                Intent(
                    "reset_delivery",
                    DEFAULT_ACCOUNT_ID,
                    {"slot": slot, "expect_v": version},
                )
            )

        before_the_arm = (await reported())["v"]
        await rig.dispatcher.disconnect(None, owner_left=True, pending_turn_ids=("t",))
        await until(lambda: state_of(rig, pc_id) == "soft_left", "soft")
        armed = await reported()
        assert armed["state"] == "SOFT_LEFT"

        inverted = await reset(before_the_arm)
        assert inverted.header["type"] == "stale"
        assert (await reported()) == armed, "a stale reset moved the slot"

        applied = await reset(armed["v"])
        assert applied.header["type"] == "accepted"
        assert (await reported())["state"] == "LIVE"

    _run(data_dir, scenario)


def test_a_held_commands_version_is_read_again_when_it_goes(data_dir: Path) -> None:
    """S7c: `submit` holds, and a held `expect_v` goes stale. Mutation: send it as
    it was held -> the worker answers `stale` and the command is lost -> RED."""

    async def scenario(rig: Rig) -> None:
        a = await rig.live("a")
        route = rig.dispatcher._state.route(  # pyright: ignore[reportPrivateUsage]
            AccountId(DEFAULT_ACCOUNT_ID), PcId(a.connection.pc_id)
        )
        assert route is not None
        slot = route.slot
        held = Intent("close_peer", "owner", {"slot": str(slot), "expect_v": 0})
        answered = Frame({"body": {"slot": str(slot), "v": 40}}, b"")
        reevaluated = rig.dispatcher._reevaluated(held, answered)  # pyright: ignore[reportPrivateUsage]
        assert reevaluated is not None
        assert reevaluated.body["expect_v"] == 40
        gone = Intent("close_peer", "owner", {"slot": "999", "expect_v": 0})
        assert rig.dispatcher._reevaluated(gone, answered) is None  # pyright: ignore[reportPrivateUsage]

    _run(data_dir, scenario)


def test_a_held_command_goes_at_the_version_the_reply_it_waited_for_reported(
    data_dir: Path,
) -> None:
    """S7c, over the wire: `owner_left` moves `v` in its prefix, so what waited behind
    it would be `stale` and lost. Mutation: no `reevaluate` -> A's peer stays -> RED."""

    async def scenario(rig: Rig) -> None:
        a = await rig.live("a")
        pc_id = a.connection.pc_id
        state = rig.dispatcher._state  # pyright: ignore[reportPrivateUsage]
        route = state.route(AccountId(DEFAULT_ACCOUNT_ID), PcId(pc_id))
        assert route is not None
        slot = state.slot(route.slot)
        assert slot is not None
        control = rig.dispatcher._workers[route.worker].control  # pyright: ignore[reportPrivateUsage]
        control.submit(
            Intent(
                "owner_left",
                slot.account,
                {
                    "slot": str(slot.id),
                    "expect_state": "non_terminal",
                    "page_seq": None,
                    "named_turn_ids": ["turn-1"],
                    "route_unseen": True,
                },
            )
        )
        closed = control.submit(
            Intent(
                "close_peer", slot.account, {"slot": str(slot.id), "expect_v": slot.v}
            )
        )
        reply = await asyncio.wait_for(closed, WITHIN_S)
        assert reply.header["type"] == "departure_started", reply.header
        await until(lambda: a.peer.disconnected, "A closed")

    _run(data_dir, scenario)


def test_a_command_held_for_a_slot_main_has_let_go_of_is_withdrawn(
    data_dir: Path,
) -> None:
    """Nothing is sent for a slot that is over. Mutation: `_reevaluated` never
    withdraws -> a command for a slot nobody holds goes out -> RED."""

    async def scenario(rig: Rig) -> None:
        a = await rig.live("a")
        pc_id = a.connection.pc_id
        state = rig.dispatcher._state  # pyright: ignore[reportPrivateUsage]
        route = state.route(AccountId(DEFAULT_ACCOUNT_ID), PcId(pc_id))
        assert route is not None
        slot = state.slot(route.slot)
        assert slot is not None
        control = rig.dispatcher._workers[route.worker].control  # pyright: ignore[reportPrivateUsage]
        closes = heard(rig.hosting(pc_id), "close_peer")
        control.submit(
            Intent(
                "owner_left",
                slot.account,
                {
                    "slot": str(slot.id),
                    "expect_state": "non_terminal",
                    "page_seq": None,
                    "named_turn_ids": ["turn-1"],
                    "route_unseen": False,
                },
            )
        )
        held = control.submit(
            Intent(
                "close_peer", slot.account, {"slot": str(slot.id), "expect_v": slot.v}
            )
        )
        state.retired(slot.id, now=0.0)
        with pytest.raises(WorkerUnavailable, match="withdrawn"):
            await asyncio.wait_for(held, WITHIN_S)
        assert closes == []

    _run(data_dir, scenario)


# Readiness.


def test_a_retiring_slot_keeps_its_lane_held_until_its_worker_answers(
    data_dir: Path,
) -> None:
    """Lane counts omit RETIRING; quiescence must not (S7d). Mutation: `held` from
    `committed` alone -> a retiring lane reads free -> RED."""

    async def scenario(rig: Rig) -> None:
        a = await rig.live("a")
        assert await rig.dispatcher.disconnect(a.connection.pc_id)
        assert state_of(rig, a.connection.pc_id) == "retiring"
        assert not rig.dispatcher.lane_counts().quiescent
        await until(lambda: rig.dispatcher.lane_counts().quiescent, "A went")

    _run(data_dir, scenario)


def test_readiness_counts_a_departure_until_it_completes(data_dir: Path) -> None:
    """H7. Mutation: `departure_complete` ignored -> a quiet lane reads busy -> RED."""

    async def scenario(rig: Rig) -> None:
        a = await rig.live("a")
        a.in_flight = asyncio.Event()
        slot = _on_worker(rig, a.connection.pc_id)
        await rig.dispatcher.disconnect(None, owner_left=True)
        await until(
            lambda: state_of(rig, a.connection.pc_id) == "departing", "A departing"
        )
        hosts = {cast(int, host["index"]): host for host in _hosts(rig)}
        assert hosts[slot]["departures"] == 1
        assert not rig.dispatcher.lane_counts().quiescent
        a.in_flight.set()
        await until(lambda: rig.dispatcher.lane_counts().quiescent, "A finished")

    _run(data_dir, scenario)


# Push (R3, R4, LD17).


def test_an_answer_landing_on_a_departure_is_pushed_once_under_mains_slot(
    data_dir: Path,
) -> None:
    """R3, R4, §5.4: a departure attends nothing, so its landing is pushed as it
    lands. Mutation: a DEPARTING slot counts as attending -> no push -> RED."""

    async def scenario(rig: Rig) -> None:
        a = await rig.live("a")
        state = rig.dispatcher._state  # pyright: ignore[reportPrivateUsage]
        route = state.route(AccountId(DEFAULT_ACCOUNT_ID), PcId(a.connection.pc_id))
        assert route is not None
        a.in_flight = asyncio.Event()
        await rig.dispatcher.disconnect(None, owner_left=True)
        await until(
            lambda: state_of(rig, a.connection.pc_id) == "departing", "departing"
        )
        a.reports.landed(
            Landing(
                slot="the-pipelines-own-name",
                sequence=1,
                session_id=a.session_id,
                assistant_turn_ids=(7,),
                turn_ids=("turn-1",),
            )
        )
        await until(lambda: rig.pushed == [a.session_id], "the push")
        a.in_flight.set()
        await until(lambda: state_of(rig, a.connection.pc_id) is None, "done")
        worker = rig.hosting(a.connection.pc_id)
        ledger = rig.dispatcher._ledger  # pyright: ignore[reportPrivateUsage]
        attempts = [s.landing for s in ledger.landings(str(route.slot)) if s.pushed]
        (landing,) = attempts
        assert landing.slot != "the-pipelines-own-name"
        assert landing.landing_id == landing_id(
            BOOT_ID, worker.incarnation, landing.slot, 1
        )
        assert landing.turn_ids == ("turn-1",)
        assert landing.assistant_turn_ids == (7,)

    _run(data_dir, scenario)


def test_a_landing_nobody_left_behind_is_not_pushed(data_dir: Path) -> None:
    """The ledger's record, in the same window: `pushed` alone is an attempt's thread
    not having run yet. The page watching it is why (LD4: `inferred_shown`).
    Mutation: main ignores who attends -> a watched answer pushes -> RED."""

    async def scenario(rig: Rig) -> None:
        a = await rig.live("a")
        state = rig.dispatcher._state  # pyright: ignore[reportPrivateUsage]
        route = state.route(AccountId(DEFAULT_ACCOUNT_ID), PcId(a.connection.pc_id))
        assert route is not None
        a.reports.landed(Landing(slot="x", sequence=1, session_id=a.session_id))
        await rig.live("b", sequence=2)
        # A's `retired` follows its landing on one stream: the landing has been read.
        await until(lambda: state_of(rig, a.connection.pc_id) is None, "A retired")
        assert rig.pushed == []
        ledger = rig.dispatcher._ledger  # pyright: ignore[reportPrivateUsage]
        standings = ledger.landings(str(route.slot))
        assert standings, "the ledger never heard of the landing"
        assert [s.pushed for s in standings] == [False], (
            "an attempt was made for a watched answer"
        )
        assert [s.inferred_shown for s in standings] == [True]

    _run(data_dir, scenario)


def test_a_peer_gone_quiet_just_after_a_landing_gets_the_backstop_push(
    data_dir: Path,
) -> None:
    """LD6, R3: `peer_terminal` is `departing` then `departed`. Mutation: drop it
    -> the recent landing never pushes -> RED."""

    async def scenario(rig: Rig) -> None:
        a = await rig.live("a")
        a.reports.landed(Landing(slot="x", sequence=1, session_id=a.session_id))
        await until(lambda: state_of(rig, a.connection.pc_id) == "live", "landed")
        a.reports.departing("x", quiet=True)
        a.reports.departed("x")
        await until(lambda: rig.pushed == [a.session_id], "the backstop push")

    _run(data_dir, scenario)


# The session-bound table (G3, R19).


def test_a_session_with_no_row_can_be_resumed_from_another_worker(
    data_dir: Path,
) -> None:
    """G3, preflight table 3 row 1, the case that needs it: its worker died, so rule 2
    has none and the resume lands where no lineage is held. Mutation: no grant on
    `negotiate` -> refused; `materialization_authority` hands back only what this
    process holds -> the worker drops the grant -> RED."""

    async def scenario(rig: Rig) -> None:
        a = await rig.live("a")
        dead = rig.hosting(a.connection.pc_id)
        rig.dispatcher.worker_gone(dead.index, dead.incarnation)
        lease = rig.dispatcher.ephemeral_session(a.session_id)
        assert lease == EphemeralSession(None)
        resumed = await rig.offered(
            "a2", session=a.session_id, sequence=2, capability=lease
        )
        worker = rig.hosting(resumed.pc_id)
        assert worker is not dead
        cast(FakePeerEmits, worker.handler.connections[resumed.pc_id].pc).connect()
        await until(lambda: resumed.pc_id in worker.targets, "the resume began")
        authority = worker.targets[resumed.pc_id].materialization_capability
        assert authority is not None, "the worker dropped main's grant"
        with rig.inside(worker.index):
            assert live.consume_materialization(a.session_id, authority)

    _run(data_dir, scenario)


def test_a_session_stored_since_is_no_longer_ephemeral(data_dir: Path) -> None:
    """A row that exists takes no authority, so it can never be re-created."""

    async def scenario(rig: Rig) -> None:
        a = await rig.live("a")
        a.reports.session_persisted()
        await until(
            lambda: rig.dispatcher.ephemeral_session(a.session_id) is None, "revoked"
        )

    _run(data_dir, scenario)


def test_a_session_is_kept_through_its_grace_and_forgotten_after_it(
    data_dir: Path,
) -> None:
    """As `live` lets go. Mutation: never expire -> a grant for a dead session."""
    now = [0.0]

    async def scenario(rig: Rig) -> None:
        a = await rig.live("a")
        await rig.dispatcher.disconnect(a.connection.pc_id)
        await until(lambda: state_of(rig, a.connection.pc_id) is None, "A retired")
        assert rig.dispatcher.ephemeral_session(a.session_id) is not None
        now[0] = rig.dispatcher._resume_grace_s + 1.0  # pyright: ignore[reportPrivateUsage]
        assert rig.dispatcher.ephemeral_session(a.session_id) is None

    async def run() -> None:
        async with hosted_workers(data_dir, clock=lambda: now[0]) as rig:
            await scenario(rig)

    asyncio.run(run())


def test_a_new_conversations_late_session_id_decides_the_retire_cause(
    data_dir: Path, broad_log: io.StringIO
) -> None:
    """Preflight table 3 row 5: its id arrives by `session_bound`, and rule 2 and
    the cause read it. Mutation: ignore `session_bound` -> `preempted` -> RED."""

    async def scenario(rig: Rig) -> None:
        a = await rig.live("a")
        b = await rig.live("b", session=a.session_id, sequence=2)
        await until(lambda: a.peer.disconnected, "A went")
        assert state_of(rig, b.connection.pc_id) == "live"
        assert _on_worker(rig, a.connection.pc_id) == _on_worker(
            rig, b.connection.pc_id
        )

    _run(data_dir, scenario)
    (retirement,) = [
        record
        for record in map(json.loads, broad_log.getvalue().splitlines())
        if record.get("event.name") == "voice.retirement"
        and record.get("cause") != "shutdown"
    ]
    assert retirement["cause"] == "same_session"


# Foreign intake (spec:424).


def test_a_turn_admitted_beside_its_session_wakes_that_sessions_owner(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Spec:424. Mutation: drop `intake_foreign` -> the owner in the other worker
    sleeps until its next turn -> RED."""
    woken: list[str] = []

    def wake(session: str) -> bool:
        woken.append(session)
        return True

    monkeypatch.setattr(pipeline, "wake_voice_intake_owner", wake)

    async def scenario(rig: Rig) -> None:
        a = await rig.live("a")
        wakes = heard(rig.hosting(a.connection.pc_id), "wake_intake")
        rig.builds.held = asyncio.Event()
        b = await rig.offered("b", sequence=2)
        assert _on_worker(rig, b.pc_id) != _on_worker(rig, a.connection.pc_id)
        worker = rig.hosting(b.pc_id)
        cast(FakePeerEmits, worker.handler.connections[b.pc_id].pc).connect()
        await until(lambda: b.pc_id in worker.conversations, "B began")
        worker.conversations[b.pc_id].reports.intake_foreign(a.session_id, "turn-1")
        await until(lambda: woken == [a.session_id], "A's owner woke")
        assert len(wakes) == 1, "woken in the wrong worker: one process can't tell"

    _run(data_dir, scenario)


def test_a_resent_turn_can_store_a_session_held_in_another_worker_as_it_was_opened(
    data_dir: Path,
) -> None:
    """Table 3 row 6: `negotiate` carries what `live` cannot from another process.
    Mutation: send `session_personas` empty -> the default persona -> RED."""

    async def scenario(rig: Rig) -> None:
        a = await rig.live("a", persona="alder")
        rig.builds.held = asyncio.Event()
        b = await rig.offered("b", sequence=2)
        worker = rig.hosting(b.pc_id)
        assert worker.index != _on_worker(rig, a.connection.pc_id)
        cast(FakePeerEmits, worker.handler.connections[b.pc_id].pc).connect()
        await until(lambda: b.pc_id in worker.targets, "B began")
        assert worker.targets[b.pc_id].session_personas == {a.session_id: "alder"}

    _run(data_dir, scenario)


# Clocks (R7, §4).


def test_the_soft_owner_left_timer_is_mains_and_retires_the_conversation(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """T9, T10(b). Mutation: arm nothing -> the conversation never leaves -> RED."""
    monkeypatch.setattr(dispatcher_module, "SOFT_OWNER_LEFT_S", 0.05)

    async def scenario(rig: Rig) -> None:
        a = await rig.live("a")
        assert await rig.dispatcher.disconnect(
            None, owner_left=True, pending_turn_ids=("turn-1",)
        )
        assert state_of(rig, a.connection.pc_id) in ("soft_left", "retiring")
        gateway = rig.hosting(a.connection.pc_id).host._gateway  # pyright: ignore[reportPrivateUsage]
        assert gateway is not None
        await until(lambda: not gateway.is_soft_left(a.connection.pc_id), "timed out")

    _run(data_dir, scenario)


def test_a_silent_workers_pending_peer_is_cancelled_by_mains_backstop(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R7. Mutation: no backstop -> the slot holds its lane for good -> RED."""
    monkeypatch.setattr(dispatcher_module, "_PENDING_BACKSTOP_S", 0.05)

    async def scenario(rig: Rig) -> None:
        answer = await rig.offered("never-connects")
        await until(lambda: state_of(rig, answer.pc_id) is None, "the backstop")
        assert rig.hosting(answer.pc_id).handler.connections[answer.pc_id].disconnected

    _run(data_dir, scenario)


def test_a_build_past_its_budget_is_cancelled_by_main(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R7: PROMOTING is main's. Mutation: no budget -> a stuck build keeps its lane."""
    monkeypatch.setattr(dispatcher_module, "_PROMOTING_BUDGET_S", 0.0)

    async def scenario(rig: Rig) -> None:
        answer = await rig.offered("slow")
        worker = rig.hosting(answer.pc_id)
        cast(FakePeerEmits, worker.handler.connections[answer.pc_id].pc).connect()
        await until(lambda: state_of(rig, answer.pc_id) is None, "the budget")

    _run(data_dir, scenario)


# Seams (H6, R19).


def _recording_seams(
    rig: Rig, refusals: Mapping[int, str]
) -> dict[int, list[Mapping[str, object]]]:
    """Each worker's `test_seam`, heard: in one process they share one registry."""
    seen: dict[int, list[Mapping[str, object]]] = {index: [] for index in rig.workers}

    def recorder(index: int) -> Callable[[Mapping[str, object]], Admission]:
        def prefix(header: Mapping[str, object]) -> Admission:
            seen[index].append(cast("Mapping[str, object]", header["body"]))
            kind = refusals.get(index)
            if kind is not None:
                return Admission(reply=Reply("error", {"kind": kind}))
            return Admission(reply=Reply("accepted", {"held": [f"held-{index}"]}))

        return prefix

    for index, worker in rig.workers.items():
        worker.service.executor.register("test_seam", recorder(index))
    return seen


def test_a_seam_reaches_every_warm_worker_before_its_target_is_known(
    data_dir: Path,
) -> None:
    """R19. Mutation: send it to one worker -> the other never arms -> RED."""

    async def scenario(rig: Rig) -> None:
        seen = _recording_seams(rig, {})
        held = await rig.dispatcher.drive_seam(
            "fail_promotion",
            "release",
            client_id=_PAGE_A,
            session_id=None,
            deadline_s=None,
        )
        assert sorted(held) == ["held-1", "held-2"]
        assert all(len(bodies) == 1 for bodies in seen.values())
        assert seen[1][0]["params"] == {"client_id": _PAGE_A}

    _run(data_dir, scenario)


def test_a_worker_without_the_switch_refuses_through_main(data_dir: Path) -> None:
    """Each worker's own environment decides (H6)."""

    async def scenario(rig: Rig) -> None:
        _recording_seams(rig, {1: "seam_disabled"})
        with pytest.raises(lifecycle_seams.SeamDisabled):
            await rig.dispatcher.drive_seam(
                "barrier", "arm", client_id=_PAGE_A, session_id=None, deadline_s=1.5
            )

    _run(data_dir, scenario)


def test_the_barrier_holds_a_commit_in_the_worker_until_it_is_released(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """H6: main's word lands in the worker. Mutation: no hold in `_run_commit`
    -> the commit goes through the barrier -> RED."""
    monkeypatch.setenv(lifecycle_seams.LIFECYCLE_FAULT_ENV, "1")

    async def scenario(rig: Rig) -> None:
        await rig.seam("barrier", "arm", page=_PAGE_A, deadline_s=10.0)
        answer = await rig.offered("a", page=_PAGE_A)
        worker = rig.hosting(answer.pc_id)
        cast(FakePeerEmits, worker.handler.connections[answer.pc_id].pc).connect()
        await until(lambda: state_of(rig, answer.pc_id) == "committing", "committing")
        await until(
            lambda: rig.armed_in(worker.index)[0].held == (answer.pc_id,), "held"
        )
        assert state_of(rig, answer.pc_id) == "committing"
        await rig.seam("barrier", "release", page=_PAGE_A)
        await until(lambda: state_of(rig, answer.pc_id) == "live", "released")

    _run(data_dir, scenario)


# Shutdown (R19, preflight list 2 row 5).


def test_closing_main_closes_every_conversation_in_every_worker(data_dir: Path) -> None:
    """Mutation: skip `shutdown` -> a peer is cut by the pool's TERM -> RED; refuse
    with `VoiceWarming` -> the client keeps retrying a server going away -> RED."""

    async def scenario(rig: Rig) -> None:
        a = await rig.live("a")
        await rig.dispatcher.close()
        assert a.peer.disconnected
        with pytest.raises(VoiceUnavailable) as refused:
            await rig.offered("late", sequence=2)
        assert not isinstance(refused.value, VoiceWarming), "shutdown reads retryable"

    _run(data_dir, scenario)


# T14 (G9).


def test_a_foreign_lease_reaper_does_not_leave_work_on_the_stalled_incumbent(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The other worker reaps first; main starts recovery while A is still live."""
    from types import SimpleNamespace

    from therapy.memory import store as memory
    from therapy.voice.recovery_policy import voice_commit_wait_s

    now = 100.0
    monkeypatch.setattr(memory, "time", SimpleNamespace(time=lambda: now))

    async def scenario(rig: Rig) -> None:
        nonlocal now
        # Put the foreign account on the first warm worker; A resides on the other.
        b = await rig.live("b", account=ACCOUNT_B, page=_PAGE_B)
        session = rig.store.create_session()
        a = await rig.live("a", session=session, page=_PAGE_A)
        a_peer, b_peer = a.connection.pc_id, b.connection.pc_id
        foreign = rig.hosting(b_peer).index
        assert foreign != rig.hosting(a_peer).index
        turn, pcm = str(uuid.uuid4()), b"\x01\x00" * 16
        rig.store.accept_voice_intake(session, turn, pcm, 16_000)
        old = rig.store.claim_voice_intake(turn, claimant=a_peer)
        assert old is not None
        now += memory.VOICE_INTAKE_CLAIM_LEASE_S + voice_commit_wait_s(memory.CONNECT_TIMEOUT_S)
        with rig.inside(foreign):
            assert rig.store.release_expired_voice_intake_claims() == 1
        await until(lambda: bool(rig.recoveries.running), "recovery of the foreign-fenced turn")
        [job] = rig.recoveries.running
        assert job.session_id == session
        assert job.worker == foreign
        assert state_of(rig, a_peer) == "live"
        successor = rig.store.voice_intake(turn)
        assert successor is not None
        assert successor.claim_token is not None
        assert successor.claim_token.startswith(f"{job.claimant}:")
        assert (successor.pcm, successor.attempts) == (pcm, 2)

    _run(data_dir, scenario)


def test_a_dead_workers_claims_are_released_by_its_peers_prefix(
    data_dir: Path, broad_log: io.StringIO,
) -> None:
    """T14: the exact claim was released by the dead worker's prefix."""
    store = MemoryStore(data_dir)
    session = store.create_session()
    pcm = b"\0\0" * 1600
    turn = str(uuid.uuid4())
    store.accept_voice_intake(session, turn, pcm, 16_000)

    async def scenario(rig: Rig) -> None:
        a = await rig.live("a", session=session)
        pc_id = a.connection.pc_id
        worker = rig.hosting(pc_id)
        claimed = rig.store.claim_pending_voice_intakes(
            session, claimant=f"{pc_id}:{uuid.uuid4().hex}"
        )
        assert claimed
        assert not rig.store.claim_pending_voice_intakes(session, claimant="other")
        rig.dispatcher.worker_gone(worker.index, worker.incarnation)
        assert state_of(rig, pc_id) is None
        await until(lambda: pc_id in rig.released, "the release")

        def death_receipt() -> bool:
            return any(
                event.get("event.name") == "voice.recovery"
                and event.get("operation") == "death_release"
                and event.get("outcome") == "released"
                and event.get("pc_id") == pc_id
                and event.get("turn_ids") == turn
                for event in (
                    cast(dict[str, object], json.loads(line))
                    for line in broad_log.getvalue().splitlines()
                )
            )

        await until(death_receipt, "the exact death-release receipt")

        def taken_by_another() -> bool:
            # A recovery job may be that other claimant (C3 Part 5).
            [intake] = rig.store.session_voice_intakes(session)
            claim = rig.store.voice_intake(str(intake["turn_id"]), include_pcm=False)
            assert claim is not None
            if claim.claim_token is not None:
                return not claim.claim_token.startswith(f"{pc_id}:")
            return bool(
                rig.store.claim_pending_voice_intakes(session, claimant="other")
            )

        await until(
            taken_by_another,
            "another claimant took it",
        )

    _run(data_dir, scenario)


def test_a_dead_worker_takes_only_its_own_slots_and_offers_go_on(
    data_dir: Path,
) -> None:
    """LD10, T14. Mutation: every worker's slots die -> the survivor's A -> RED; the
    dead lane stays assignable -> the offer after it goes nowhere -> RED."""

    async def scenario(rig: Rig) -> None:
        a = await rig.live("a")
        survivor = rig.hosting(a.connection.pc_id)
        other = next(w for w in rig.workers.values() if w is not survivor)
        rig.dispatcher.worker_gone(other.index, other.incarnation)
        assert state_of(rig, a.connection.pc_id) == "live"
        assert [host["index"] for host in _hosts(rig)] == [survivor.index]
        after = await rig.offered("after", sequence=2)
        assert rig.hosting(after.pc_id) is survivor
        assert state_of(rig, after.pc_id) == "pending"

    _run(data_dir, scenario)


# The rig itself (audit F18).


def test_a_rig_whose_workers_never_attach_leaves_nothing_behind(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failure in setup used to skip the teardown, leaking servers and `/tmp`."""
    monkeypatch.setattr(hosted_workers_module, "WITHIN_S", 0.05)

    async def refused(_self: WorkerControl) -> None:
        raise WorkerUnavailable("connect")

    monkeypatch.setattr(WorkerControl, "connect", refused)
    directories: list[str] = []
    servers: list[asyncio.Server] = []
    mkdtemp, start_server = tempfile.mkdtemp, asyncio.start_unix_server

    def noted_directory(**kwargs: str) -> str:
        directories.append(mkdtemp(**kwargs))
        return directories[-1]

    async def noted_server(*args: object, **kwargs: object) -> asyncio.Server:
        servers.append(await start_server(*args, **kwargs))  # type: ignore[arg-type]
        return servers[-1]

    monkeypatch.setattr(tempfile, "mkdtemp", noted_directory)
    monkeypatch.setattr(asyncio, "start_unix_server", noted_server)

    async def run() -> None:
        with pytest.raises(AssertionError, match="the workers attached"):
            async with hosted_workers(data_dir):
                pass
        assert len(servers) == 2
        assert not any(server.is_serving() for server in servers)

    asyncio.run(run())
    (directory,) = directories
    assert not Path(directory).exists()


def test_a_browsers_crisis_country_reaches_the_workers_pipeline(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from therapy.server import app as server

    async def scenario(rig: Rig) -> None:
        monkeypatch.setattr(server, "_voice_gateway", rig.dispatcher)
        monkeypatch.setattr(server, "_prewarm_done", True)
        monkeypatch.setattr(server, "_prewarm_task_failed", False, raising=False)
        transport = httpx.ASGITransport(app=server.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://therapy") as client:
            report = await client.post("/api/timezone", json={"timezone": "America/Manaus"})
            assert report.status_code == 200
            response = await client.post(
                "/api/offer?new_session=1", json={"type": "offer", "sdp": "test"},
            )
        assert response.status_code == 200
        pc_id = response.json()["pc_id"]
        worker = next(worker for worker in rig.workers.values() if pc_id in worker.handler.connections)
        cast(FakePeerEmits, worker.handler.connections[pc_id].pc).connect()
        await until(lambda: pc_id in worker.targets, "the worker started its pipeline")
        assert worker.targets[pc_id].crisis_country == "BR"

    _run(data_dir, scenario)
