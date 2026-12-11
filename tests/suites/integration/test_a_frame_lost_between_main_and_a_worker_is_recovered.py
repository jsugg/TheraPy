"""A frame lost between main and a worker is recovered by resync and replay (C2 §3, LD21).

`seq` is gap-free per incarnation, so the frame after a lost one shows main the gap.
Main then asks `resync`, the worker answers with a `snapshot` of every slot it holds,
and replays every obligation main has not acked, retired slots' included. Main adopts
the snapshot, applies each obligation once by its `event_id`, and asks again, later
each time, while no snapshot comes, without ever calling the worker dead (LD10).

The real dispatcher and real hosts over real sockets (`hosted_workers`). A frame is
lost by the `drop_frame` seam, at the worker's end of the stream, as a broken stream
loses one. Whatever a test says as the worker's own code would say it is said inside
that worker (`rig.inside`), where the seam is armed. Each test names the mutation
that reds it.

**Observation windows (G-17).** Every recovery opens at the frame that shows the gap
and closes at `until`'s bound, `WITHIN_S`. What must not happen meanwhile is read once
main has caught up on everything the worker sent (`rig.caught_up`).
"""

from __future__ import annotations

import asyncio
import io
import json
import time
import uuid
from collections.abc import Callable, Iterator, Mapping
from contextlib import suppress
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace
from typing import Final, cast

import pytest

from tests.suites.integration.test_main_decides_when_a_session_closes_and_who_closes_it import (
    _a_stored_session,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.integration.test_pipecat_runtime import FakePeerEmits
from tests.utils.hosted_workers import (
    WITHIN_S,
    Conversation,
    HostedWorker,
    Rig,
    heard,
    hosted_workers,
    state_of,
    until,
)
from therapy.voice import attention, lifecycle_seams
from therapy.voice.fence import DEFAULT_ACCOUNT_ID
from therapy.voice.push import Landing
from therapy.voice.workers import dispatcher as dispatcher_module
from therapy.voice.workers import service as service_module
from therapy.voice.workers.arbitration import ArbitrationBounds
from therapy.voice.workers.dispatch_state import (
    AccountId,
    Commit,
    Effect,
    PcId,
    PromoteGrant,
    SessionId,
    SlotId,
    WorkerIndex,
)
from therapy.voice.workers.mirror import SlotRef
from therapy.voice.workers.service import Admission, Reply

pytestmark = [pytest.mark.integration, pytest.mark.needs_pipecat]

#: A slot no worker hosts: main drops a foreground report of it, so saying it has no
#: effect but its place in the stream.
_NOBODYS_SLOT: Final = "9000"
#: A closing grace past the end of every test here: an armed closing stays armed.
_GRACE_S: Final = 600.0
#: The snapshot's deadline and main's pauses before asking again, short for a test.
_RESYNC_DEADLINE_S: Final = 0.05
_BACKOFF_S: Final = (0.05, 0.1, 0.2)
#: Asks enough to see the pause grow and then stop growing at its ceiling.
_ASKS: Final = 5
#: Only main's queue in the way of main's own housekeeping, and its bound far off.
_QUEUE_ONLY: Final = ArbitrationBounds(
    connecting_s=0.2, settle_s=0.2, quiet_s=0.2, wait_s=300.0, queue_s=300.0
)


@pytest.fixture(autouse=True)
def nothing_left_connecting() -> Iterator[None]:
    yield
    attention.the_owner_is_connected()


@pytest.fixture(autouse=True)
def seams_switched_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(lifecycle_seams.LIFECYCLE_FAULT_ENV, "1")


def _run(
    data_dir: Path,
    scenario: Callable[[Rig], object],
    *,
    deadlines: Mapping[str, float] | None = None,
    arbitration: ArbitrationBounds | None = None,
    grace_s: float = _GRACE_S,
) -> None:
    async def run() -> None:
        async with hosted_workers(
            data_dir,
            count=1,
            grace_s=grace_s,
            deadlines=deadlines,
            arbitration=arbitration,
        ) as rig:
            await cast("asyncio.Future[None]", scenario(rig))

    asyncio.run(run())


async def _drop(rig: Rig, op: str, frame_type: str) -> tuple[str, ...]:
    """Arm or release `drop_frame` in every worker; a release returns what it dropped."""
    return await rig.dispatcher.drive_seam(
        "drop_frame",
        op,
        client_id=None,
        session_id=None,
        deadline_s=None,
        frame_type=frame_type,
    )


def _dropped_so_far(rig: Rig, worker: HostedWorker) -> tuple[str, ...]:
    return tuple(frame for seam in rig.armed_in(worker.index) for frame in seam.held)


def _next_frame(worker: HostedWorker) -> None:
    """Whatever the worker says next on its stream: what shows main a gap."""
    worker.service.executor.emit(
        "activity",
        account_id=DEFAULT_ACCOUNT_ID,
        body={"slot": _NOBODYS_SLOT, "v": 0, "kind": "answered"},
    )


def _slot_id(rig: Rig, pc_id: str) -> SlotId:
    state = rig.dispatcher._state  # pyright: ignore[reportPrivateUsage]
    route = state.route(AccountId(DEFAULT_ACCOUNT_ID), PcId(pc_id))
    assert route is not None
    return route.slot


def _landing(conversation: Conversation) -> None:
    conversation.reports.landed(
        Landing(
            slot="the-pipelines-own-name",
            sequence=1,
            session_id=conversation.session_id,
        )
    )


def _pushed(rig: Rig, slot: SlotId) -> list[int]:
    """The ledger's own record: which of this slot's landings an attempt covered."""
    ledger = rig.dispatcher._ledger  # pyright: ignore[reportPrivateUsage]
    return [s.landing.sequence for s in ledger.landings(str(slot)) if s.pushed]


async def _departing(rig: Rig, conversation: Conversation) -> None:
    """The owner left while an answer was on its way: A departs, waiting for it."""
    conversation.in_flight = asyncio.Event()
    assert await rig.dispatcher.disconnect(None, owner_left=True)
    await until(
        lambda: state_of(rig, conversation.connection.pc_id) == "departing",
        "A departing",
    )


def _unacked_types(worker: HostedWorker, slot: SlotId) -> list[object]:
    return [header["type"] for header in worker.service.executor.unacked(str(slot))]


def _replayed_duplicates(log: io.StringIO) -> list[object]:
    """Main's own record of each replayed obligation it had applied already."""
    return [
        record.get("artifact")
        for record in map(json.loads, log.getvalue().splitlines())
        if record.get("event.name") == "voice.dispatch"
        and record.get("operation") == "replay"
        and record.get("outcome") == "duplicate"
    ]


def _resyncs_heard(worker: HostedWorker) -> list[float]:
    """When each `resync` reaches the worker, still answered as it would be."""
    heard: list[float] = []
    executor = worker.service.executor
    prefixes = executor._prefixes  # pyright: ignore[reportPrivateUsage]
    carry_out = prefixes.get("resync")

    def prefix(header: Mapping[str, object]) -> Admission:
        heard.append(time.monotonic())
        if carry_out is None:
            return Admission(reply=Reply("error", {"kind": "unavailable"}))
        return carry_out(header)

    executor.register("resync", prefix)
    return heard


def _resync_pending(rig: Rig, worker: HostedWorker) -> bool:
    attached = rig.dispatcher._workers[WorkerIndex(worker.index)]  # pyright: ignore[reportPrivateUsage]
    return attached.control.resync_pending


def _resyncs_refused_first(worker: HostedWorker) -> list[float]:
    """When each `resync` reaches the worker; the first is answered `unavailable`, as a
    worker answers a prefix that failed, and every later one as it would be."""
    heard_at: list[float] = []
    executor = worker.service.executor
    carry_out = executor._prefixes["resync"]  # pyright: ignore[reportPrivateUsage]

    def prefix(header: Mapping[str, object]) -> Admission:
        heard_at.append(time.monotonic())
        if len(heard_at) == 1:
            return Admission(reply=Reply("error", {"kind": "unavailable"}))
        return carry_out(header)

    executor.register("resync", prefix)
    return heard_at


def _connect(worker: HostedWorker, pc_id: str) -> None:
    """The browser's half of T4: its transport connects, and the worker hears it."""
    cast(FakePeerEmits, worker.handler.connections[pc_id].pc).connect()


def _grants_heard(worker: HostedWorker) -> list[str]:
    """Each `admission_grant` that reaches the worker, still carried out."""
    granted: list[str] = []
    executor = worker.service.executor
    carry_out = executor._notices["admission_grant"]  # pyright: ignore[reportPrivateUsage]

    def noted(header: Mapping[str, object]) -> None:
        granted.append(
            cast(str, cast("Mapping[str, object]", header["body"])["job_id"])
        )
        carry_out(header)

    executor.register_notice("admission_grant", noted)
    return granted


def _decided(
    rig: Rig,
    monkeypatch: pytest.MonkeyPatch,
    slot: SlotId,
    decision: type[PromoteGrant] | type[Commit],
) -> list[str]:
    """Each `decision` main makes for `slot` from now on, as it makes it, still made."""
    decided: list[str] = []
    perform = rig.dispatcher._perform  # pyright: ignore[reportPrivateUsage]

    def noted(effects: tuple[Effect, ...]) -> None:
        decided.extend(
            type(effect).__name__
            for effect in effects
            if isinstance(effect, decision) and effect.to.slot == slot
        )
        perform(effects)

    monkeypatch.setattr(rig.dispatcher, "_perform", noted)
    return decided


async def _gap_shown(rig: Rig, worker: HostedWorker) -> None:
    """A frame lost on the way, and the next one, so main sees the gap and resyncs."""
    await _drop(rig, "arm", "activity")
    with rig.inside(worker.index):
        _next_frame(worker)
    assert await _drop(rig, "release", "activity") == ("activity",)
    _next_frame(worker)
    await until(lambda: _resync_pending(rig, worker), "main resyncing")


# 1. A seq gap makes the snapshot converge.


def test_a_slot_whose_end_was_lost_is_tombstoned_by_the_snapshot(
    data_dir: Path,
) -> None:
    """`pipeline_ended` is no obligation, so nothing replays it: only the snapshot can
    say the worker let A go. RED at HEAD: nothing past a gap is ever applied, so A
    stays live in main. Mutation: no tombstone in the adoption -> RED."""

    async def scenario(rig: Rig) -> None:
        a = await rig.live("a")
        pc_id = a.connection.pc_id
        worker = rig.hosting(pc_id)
        await _drop(rig, "arm", "pipeline_ended")
        a.task.cancel()
        held = worker.host._slots  # pyright: ignore[reportPrivateUsage]
        await until(lambda: not held, "the worker let go of A")
        assert await _drop(rig, "release", "pipeline_ended") == ("pipeline_ended",)
        assert state_of(rig, pc_id) == "live", "main heard of A's end without a resync"
        _next_frame(worker)
        await until(lambda: state_of(rig, pc_id) is None, "the snapshot tombstoned A")
        await until(lambda: rig.dispatcher.lane_counts().quiescent, "A's lane free")

    _run(data_dir, scenario)


def test_a_slot_main_no_longer_knows_is_cancelled_by_the_snapshot(
    data_dir: Path,
) -> None:
    """Main forgets a slot only through a fault, so one is arranged. RED at HEAD: no
    resync, so the worker holds A for good. Mutation: no cancel for an unknown slot in
    the adoption -> RED."""

    async def scenario(rig: Rig) -> None:
        a = await rig.live("a")
        pc_id = a.connection.pc_id
        worker = rig.hosting(pc_id)
        slot = _slot_id(rig, pc_id)
        rig.dispatcher._state.retired(slot, now=0.0)  # pyright: ignore[reportPrivateUsage]
        await _drop(rig, "arm", "activity")
        with rig.inside(worker.index):
            _next_frame(worker)
        assert await _drop(rig, "release", "activity") == ("activity",)
        _next_frame(worker)
        held = worker.host._slots  # pyright: ignore[reportPrivateUsage]
        await until(lambda: str(slot) not in held, "the worker let go of A")
        await until(lambda: a.peer.disconnected, "A's peer closed")

    _run(data_dir, scenario)


# 2. A missed snapshot is asked for again, later each time, and kills nothing.


def test_a_missed_snapshot_is_asked_for_again_later_each_time_and_kills_nothing(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """§3, LD10: while it is pending the slots keep their last known state. RED at
    HEAD: no resync is ever asked. Mutation: DEAD on a missed snapshot -> A gone, its
    claims released -> RED; no backoff -> asks closer than their floor -> RED."""
    monkeypatch.setattr(
        dispatcher_module, "_RESYNC_BACKOFF_S", _BACKOFF_S, raising=False
    )
    # Each ask waits out the last one's deadline and then its own pause: the pause
    # alone is the bound no latency between the two ends can cut into.
    floors = [_BACKOFF_S[min(index, len(_BACKOFF_S) - 1)] for index in range(_ASKS - 1)]

    async def scenario(rig: Rig) -> None:
        a = await rig.live("a")
        pc_id = a.connection.pc_id
        worker = rig.hosting(pc_id)
        asked = _resyncs_heard(worker)
        await _drop(rig, "arm", "snapshot")
        await _drop(rig, "arm", "activity")
        with rig.inside(worker.index):
            _next_frame(worker)
        assert await _drop(rig, "release", "activity") == ("activity",)
        _next_frame(worker)
        await until(
            lambda: len(asked) >= _ASKS or state_of(rig, pc_id) != "live",
            "main asking again after each miss, or changing A",
        )
        pending = (
            state_of(rig, pc_id),
            list(rig.released),
            [lane.index for lane in rig.dispatcher.host_lanes()],
            rig.dispatcher.lane_counts().held,
        )
        intervals = [round(later - earlier, 3) for earlier, later in pairwise(asked)]
        missed = await _drop(rig, "release", "snapshot")
        print(
            f"[resync] pending={pending} intervals={intervals[: _ASKS - 1]} "
            f"red_below={floors} missed={len(missed)}"
        )
        assert pending == ("live", [], [worker.index], True), (
            "a missed snapshot changed main's slots"
        )
        assert len(asked) >= _ASKS, "main stopped asking for a snapshot"
        assert all(
            interval >= floor
            for interval, floor in zip(intervals, floors, strict=False)
        ), "main asked again before its backoff"
        assert set(missed) == {"snapshot"}
        assert len(missed) >= _ASKS
        await until(
            lambda: not _resync_pending(rig, worker), "a later snapshot applied"
        )
        asked_until_then = len(asked)
        await rig.caught_up()
        assert len(asked) == asked_until_then, "main asked again past a snapshot"
        assert state_of(rig, pc_id) == "live"

    _run(data_dir, scenario, deadlines={"resync": _RESYNC_DEADLINE_S})


def test_a_resync_answered_with_an_error_is_asked_again_after_its_backoff(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """§3: an answer that is no snapshot is a missed one, asked again after its backoff.
    RED at HEAD: the error settles the ask and its deadline with it, so nothing asks
    again and the resync stays pending for good. Mutation: no new ask on an answer that
    is no snapshot -> RED."""
    monkeypatch.setattr(
        dispatcher_module, "_RESYNC_BACKOFF_S", _BACKOFF_S, raising=False
    )

    async def scenario(rig: Rig) -> None:
        a = await rig.live("a")
        pc_id = a.connection.pc_id
        worker = rig.hosting(pc_id)
        asked = _resyncs_refused_first(worker)
        await _drop(rig, "arm", "activity")
        with rig.inside(worker.index):
            _next_frame(worker)
        assert await _drop(rig, "release", "activity") == ("activity",)
        _next_frame(worker)
        await until(
            lambda: len(asked) >= 2 and not _resync_pending(rig, worker),
            "main asking again after an answer that was no snapshot, and its snapshot",
        )
        await rig.caught_up()
        interval = round(asked[1] - asked[0], 3)
        print(
            f"[resync_error] asks={len(asked)} interval={interval} red_below={_BACKOFF_S[0]}"
        )
        assert len(asked) == 2, "main asked again past a snapshot"
        assert interval >= _BACKOFF_S[0], "main asked again before its backoff"
        assert state_of(rig, pc_id) == "live"

    _run(data_dir, scenario)


def test_a_command_held_behind_one_answered_during_a_resync_waits_for_the_snapshot(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """§3: no state-changing command goes out while a resync is pending, including one
    held behind a command whose reply comes meanwhile. A's commit is held in its worker
    and main's cancel waits behind it; the commit's reply lands during the resync. RED
    at HEAD: that reply frees A's line and sends the cancel at once. Mutation: freeing a
    line sends what it holds during a resync -> RED."""
    monkeypatch.setattr(
        dispatcher_module, "_RESYNC_BACKOFF_S", _BACKOFF_S, raising=False
    )

    async def scenario(rig: Rig) -> None:
        await rig.seam("barrier", "arm", page="page")
        answer = await rig.offered("a")
        pc_id = answer.pc_id
        worker = rig.hosting(pc_id)
        slot = str(_slot_id(rig, pc_id))
        cancels = heard(worker, "cancel")
        _connect(worker, pc_id)
        await until(lambda: state_of(rig, pc_id) == "committing", "A's commit held")
        assert await rig.dispatcher.disconnect(pc_id)
        await rig.caught_up()
        assert cancels == [], "the cancel went out past A's outstanding commit"
        await _drop(rig, "arm", "snapshot")
        await _gap_shown(rig, worker)
        await rig.seam("barrier", "release", page="page")
        held = worker.host._slots  # pyright: ignore[reportPrivateUsage]
        # Answered, and already ended if the cancel went out behind the answer.
        await until(
            lambda: slot not in held or held[slot].state == "LIVE",
            "A's commit answered in its worker",
        )
        await rig.caught_up()
        sent_during = len(cancels)
        pending = _resync_pending(rig, worker)
        await _drop(rig, "release", "snapshot")
        await until(lambda: not _resync_pending(rig, worker), "a snapshot applied")
        await until(lambda: len(cancels) == 1, "the held cancel sent past the snapshot")
        await until(lambda: state_of(rig, pc_id) is None, "A ended by the cancel")
        await rig.caught_up()
        print(
            f"[held] sent_during_resync={sent_during} pending={pending} total={len(cancels)}"
        )
        assert pending, "the resync ended before A's commit was answered"
        assert sent_during == 0, "a held command went out while the resync was pending"
        assert len(cancels) == 1

    _run(data_dir, scenario, deadlines={"resync": _RESYNC_DEADLINE_S})


# 6. Obligation replay (LD21).


def test_a_lost_provisional_replay_keeps_its_presentation_age(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A replay at +2 s cannot make a departure at +30.5 s newly recent."""
    now = [1000.0]
    worker_time = SimpleNamespace(**vars(time))
    worker_time.monotonic = lambda: now[0]
    monkeypatch.setattr(service_module, "time", worker_time)

    async def scenario(rig: Rig) -> None:
        ledger = rig.dispatcher._ledger  # pyright: ignore[reportPrivateUsage]
        monkeypatch.setattr(ledger, "_clock", lambda: now[0])
        a = await rig.live("a")
        worker = rig.hosting(a.connection.pc_id)
        slot = _slot_id(rig, a.connection.pc_id)
        await until(
            lambda: not _unacked_types(worker, slot), "initial obligations acked"
        )
        await _drop(rig, "arm", "answer_landed")
        with rig.inside(worker.index):
            a.reports.landed(Landing("pipeline", 1, a.session_id, provisional=True))
        await until(lambda: bool(_dropped_so_far(rig, worker)), "provisional lost")
        assert await _drop(rig, "release", "answer_landed") == ("answer_landed",)
        assert ledger.landings(str(slot)) == ()
        await _drop(rig, "arm", "ack")
        now[0] += 2.0
        _next_frame(worker)
        await until(lambda: bool(ledger.landings(str(slot))), "provisional replayed")
        await until(lambda: bool(_dropped_so_far(rig, worker)), "provisional ack lost")
        assert await _drop(rig, "release", "ack") == ("ack",)
        for elapsed in (1.0, 2.0):
            await _drop(rig, "arm", "ack")
            now[0] += elapsed
            with rig.inside(worker.index):
                worker.service.executor._replay()  # pyright: ignore[reportPrivateUsage]
            await until(
                lambda: bool(_dropped_so_far(rig, worker)),
                "replayed provisional ack lost again",
            )
            assert await _drop(rig, "release", "ack") == ("ack",)
            assert _unacked_types(worker, slot) == ["answer_landed"]
        with rig.inside(worker.index):
            worker.service.executor._replay()  # pyright: ignore[reportPrivateUsage]
        await until(lambda: not _unacked_types(worker, slot), "replay acked")
        assert worker.service.executor._presented_at == {}  # pyright: ignore[reportPrivateUsage]
        await rig.caught_up()
        assert rig.pushed == []
        assert a.shows == []
        now[0] += 25.5
        a.reports.landed(Landing("pipeline", 1, a.session_id, assistant_turn_ids=(7,)))
        await until(
            lambda: not ledger.landings(str(slot))[0].landing.provisional, "note bound"
        )
        assert await rig.dispatcher.disconnect(None, owner_left=True)
        await until(lambda: state_of(rig, a.connection.pc_id) is None, "late departure")
        await rig.caught_up()
        await ledger.settled(str(slot))
        assert rig.pushed == [], "replay restarted the presentation's recency clock"

    _run(data_dir, scenario)


def test_a_lost_landing_is_replayed_and_pushed_exactly_once(data_dir: Path) -> None:
    """A departure's landing pushes as it lands, so a lost one is a lost push. RED at
    HEAD: never replayed, never pushed. Mutation: no replay -> no push -> RED."""

    async def scenario(rig: Rig) -> None:
        a = await rig.live("a")
        pc_id = a.connection.pc_id
        worker = rig.hosting(pc_id)
        slot = _slot_id(rig, pc_id)
        await _departing(rig, a)
        await _drop(rig, "arm", "answer_landed")
        with rig.inside(worker.index):
            _landing(a)
        await until(lambda: bool(_dropped_so_far(rig, worker)), "the landing lost")
        assert await _drop(rig, "release", "answer_landed") == ("answer_landed",)
        assert rig.pushed == [], "the lost landing was pushed without a replay"
        cast(asyncio.Event, a.in_flight).set()
        await until(lambda: rig.pushed == [a.session_id], "the replayed landing's push")
        await until(lambda: state_of(rig, pc_id) is None, "A finished")
        await until(lambda: not _unacked_types(worker, slot), "the replay acked")
        await rig.caught_up()
        print(f"[replay] pushed={rig.pushed} pushed_landings={_pushed(rig, slot)}")
        assert rig.pushed == [a.session_id]
        assert _pushed(rig, slot) == [1]

    _run(data_dir, scenario)


def test_a_landing_whose_ack_was_lost_is_replayed_and_still_pushed_once(
    data_dir: Path, broad_log: io.StringIO
) -> None:
    """LD18, LD21: the worker keeps an obligation until its ack arrives, so a lost ack
    replays one main has applied. A's end is lost too, and shown by the frame after it,
    once only the two are owed. Mutation: no dedup by `event_id` -> applied again ->
    RED at the duplicates; no dedup at all -> two attempts -> RED."""

    async def scenario(rig: Rig) -> None:
        a = await rig.live("a")
        pc_id = a.connection.pc_id
        worker = rig.hosting(pc_id)
        slot = _slot_id(rig, pc_id)
        await _departing(rig, a)
        await until(lambda: not _unacked_types(worker, slot), "the departure acked")
        await _drop(rig, "arm", "ack")
        with rig.inside(worker.index):
            _landing(a)
        await until(lambda: rig.pushed == [a.session_id], "the landing's push")
        await until(lambda: bool(_dropped_so_far(rig, worker)), "its ack lost")
        assert await _drop(rig, "release", "ack") == ("ack",)
        assert _unacked_types(worker, slot) == ["answer_landed"]
        await _drop(rig, "arm", "departure_complete")
        cast(asyncio.Event, a.in_flight).set()
        await until(lambda: bool(_dropped_so_far(rig, worker)), "A's end lost")
        dropped = await _drop(rig, "release", "departure_complete")
        assert dropped == ("departure_complete",)
        await until(
            lambda: (
                _unacked_types(worker, slot) == ["answer_landed", "departure_complete"]
            ),
            "only the landing and A's end owed",
        )
        _next_frame(worker)
        await until(lambda: state_of(rig, pc_id) is None, "A finished")
        await until(lambda: not _unacked_types(worker, slot), "the replay acked")
        await rig.caught_up()
        duplicates = _replayed_duplicates(broad_log)
        print(
            f"[dedup] duplicates={duplicates} pushed={rig.pushed} "
            f"pushed_landings={_pushed(rig, slot)}"
        )
        assert duplicates == ["answer_landed"], "main applied a replayed landing again"
        assert rig.pushed == [a.session_id], "a replayed landing was pushed again"
        assert _pushed(rig, slot) == [1]

    _run(data_dir, scenario)


def test_a_closing_request_lost_for_a_slot_retired_since_is_replayed_and_armed(
    data_dir: Path,
) -> None:
    """LD21: a retired slot's outbox is kept until acked, so its request survives it.
    RED at HEAD: nothing past the gap is applied, and no closing is ever armed.
    Mutation: replay only slots the worker still holds -> RED."""

    async def scenario(rig: Rig) -> None:
        a = await rig.live("a")
        pc_id = a.connection.pc_id
        worker = rig.hosting(pc_id)
        account, session = AccountId(DEFAULT_ACCOUNT_ID), SessionId(a.session_id)
        await _drop(rig, "arm", "finalize_request")
        assert await rig.dispatcher.disconnect(pc_id)
        await until(lambda: state_of(rig, pc_id) is None, "A retired")
        assert await _drop(rig, "release", "finalize_request") == ("finalize_request",)
        assert not rig.dispatcher.closes_session(account, session), (
            "main armed a closing nobody asked for"
        )
        _next_frame(worker)
        await until(
            lambda: rig.dispatcher.closes_session(account, session),
            "the replayed request armed A's closing",
        )

    _run(data_dir, scenario)


# R28: every event that obliges main to act is an obligation.


def test_a_lost_connect_is_replayed_and_granted_exactly_once(data_dir: Path) -> None:
    """A lost `peer_connected` left A's connect to be reaped at 12-14 s. RED at HEAD: no
    obligation, so nothing replays it and A is never promoted. Mutation: `peer_connected`
    a plain event again -> RED."""

    async def scenario(rig: Rig) -> None:
        await _drop(rig, "arm", "peer_connected")
        answer = await rig.offered("a")
        pc_id = answer.pc_id
        worker = rig.hosting(pc_id)
        slot = _slot_id(rig, pc_id)
        grants = heard(worker, "promote_grant")
        _connect(worker, pc_id)
        await until(lambda: bool(_dropped_so_far(rig, worker)), "the connect lost")
        assert await _drop(rig, "release", "peer_connected") == ("peer_connected",)
        assert state_of(rig, pc_id) == "pending", "main heard of a connect it never got"
        _next_frame(worker)
        await until(lambda: state_of(rig, pc_id) == "live", "A promoted on the replay")
        await until(lambda: not _unacked_types(worker, slot), "the replay acked")
        await rig.caught_up()
        print(f"[r28_connect] grants={len(grants)}")
        assert len(grants) == 1, "main granted a replayed connect twice"

    _run(data_dir, scenario)


def test_a_lost_build_report_is_replayed_and_committed_exactly_once(
    data_dir: Path,
) -> None:
    """A lost `built` left A's build to be reaped at its 12 s budget. RED at HEAD: no
    obligation, so nothing replays it and A never commits. Mutation: `built` a plain
    event again -> RED."""

    async def scenario(rig: Rig) -> None:
        await _drop(rig, "arm", "built")
        answer = await rig.offered("a")
        pc_id = answer.pc_id
        worker = rig.hosting(pc_id)
        slot = _slot_id(rig, pc_id)
        commits = heard(worker, "commit")
        _connect(worker, pc_id)
        await until(lambda: bool(_dropped_so_far(rig, worker)), "the build report lost")
        assert await _drop(rig, "release", "built") == ("built",)
        assert state_of(rig, pc_id) == "promoting", "main heard of a build it never got"
        _next_frame(worker)
        await until(lambda: state_of(rig, pc_id) == "live", "A committed on the replay")
        await until(lambda: not _unacked_types(worker, slot), "the replay acked")
        await rig.caught_up()
        print(f"[r28_built] commits={len(commits)}")
        assert len(commits) == 1, "main committed a replayed build twice"

    _run(data_dir, scenario)


def test_a_lost_closing_end_is_replayed_and_the_closing_finished_once(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch, broad_log: io.StringIO
) -> None:
    """A lost `finalize_done` pinned the closing: `closes_any_session()` stayed true, and
    data restore/delete answered 409 until the worker recycled. RED at HEAD: no
    obligation, so the closing is never finished. Mutation: `finalize_done` a plain
    event again -> RED."""
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")

    async def scenario(rig: Rig) -> None:
        session = _a_stored_session(rig.store)
        a = await rig.live("a", session=session)
        pc_id = a.connection.pc_id
        worker = rig.hosting(pc_id)
        slot = _slot_id(rig, pc_id)
        starts = heard(worker, "finalize_start")
        await _drop(rig, "arm", "finalize_done")
        assert await rig.dispatcher.disconnect(pc_id)
        await until(
            lambda: bool(_dropped_so_far(rig, worker)), "the closing's end lost"
        )
        assert await _drop(rig, "release", "finalize_done") == ("finalize_done",)
        assert rig.dispatcher.closes_any_session(), "main finished an unheard closing"
        _next_frame(worker)
        await until(
            lambda: not rig.dispatcher.closes_any_session(),
            "the replayed end finished A's closing",
        )
        await until(lambda: not _unacked_types(worker, slot), "the replay acked")
        await rig.caught_up()
        duplicates = _replayed_duplicates(broad_log)
        print(f"[r28_done] starts={len(starts)} duplicates={duplicates}")
        assert len(starts) == 1, "main started the closing again"
        assert "finalize_done" not in duplicates, "main heard the replayed end twice"

    _run(data_dir, scenario, grace_s=0.05)


def test_a_lost_admission_request_is_replayed_and_granted_exactly_once(
    data_dir: Path,
) -> None:
    """The worker awaits its grant with no bound (`ArbitrationMirror.admitted`), so a
    lost `admission_request` hung its job, and a closing's summary was never written.
    RED at HEAD: no obligation, so the job is never granted. Mutation:
    `admission_request` a plain event again -> RED."""

    async def scenario(rig: Rig) -> None:
        worker = rig.workers[1]
        mirror = worker.host._mirror  # pyright: ignore[reportPrivateUsage]
        grants = _grants_heard(worker)
        ran: list[str] = []

        async def housekeeping() -> None:
            async with mirror.admitted(
                SlotRef(_NOBODYS_SLOT, DEFAULT_ACCOUNT_ID), "summary"
            ):
                ran.append("summary")

        await _drop(rig, "arm", "admission_request")
        with rig.inside(worker.index):
            job = asyncio.create_task(housekeeping())
        try:
            await until(lambda: bool(_dropped_so_far(rig, worker)), "the request lost")
            dropped = await _drop(rig, "release", "admission_request")
            assert dropped == ("admission_request",)
            assert not ran, "a job ran that main never admitted"
            _next_frame(worker)
            await until(lambda: ran == ["summary"], "the job admitted on the replay")
            await asyncio.wait_for(asyncio.shield(job), WITHIN_S)
        finally:
            job.cancel()
        await until(
            lambda: not _unacked_types(worker, SlotId(int(_NOBODYS_SLOT))),
            "the replay and the job's release acked",
        )
        await rig.caught_up()
        print(f"[r28_admission] grants={len(grants)}")
        assert len(grants) == 1, "main granted a replayed request twice"

    _run(data_dir, scenario)


@pytest.mark.parametrize(
    ("lost", "reaper", "command", "decision"),
    [
        ("peer_connected", "_reap_pending", "promote_grant", PromoteGrant),
        ("built", "_reap_build", "commit", Commit),
    ],
)
def test_a_replay_main_has_moved_past_is_ignored(
    data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    lost: str,
    reaper: str,
    command: str,
    decision: type[PromoteGrant] | type[Commit],
) -> None:
    """R28: a replay arriving after main moved the slot on is never applied. Main's own
    clock ends A's attempt while the resync is pending, the cancel waits for the
    snapshot, and the replay lands on a slot main is cancelling. The clock is fired by
    hand, as its timer would, at the one moment that shows this. What main decides is
    read as it decides it: a grant or commit decided now would wait behind the cancel
    and be withdrawn, so the worker alone could never show it. RED at HEAD: no
    obligation, nothing kept to replay. G-14: that report applied whatever main holds of
    the slot (its guard deleted) -> main decides a grant or a commit -> RED."""
    monkeypatch.setattr(
        dispatcher_module, "_RESYNC_BACKOFF_S", _BACKOFF_S, raising=False
    )

    async def scenario(rig: Rig) -> None:
        await _drop(rig, "arm", lost)
        answer = await rig.offered("a")
        pc_id = answer.pc_id
        worker = rig.hosting(pc_id)
        slot = _slot_id(rig, pc_id)
        sent = heard(worker, command)
        before = len(sent)
        _connect(worker, pc_id)
        await until(lambda: bool(_dropped_so_far(rig, worker)), f"the {lost} lost")
        assert await _drop(rig, "release", lost) == (lost,)
        await _drop(rig, "arm", "snapshot")
        _next_frame(worker)
        await until(lambda: _resync_pending(rig, worker), "main resyncing")
        cast("Callable[[SlotId], None]", getattr(rig.dispatcher, reaper))(slot)
        assert state_of(rig, pc_id) == "cancelling"
        assert lost in _unacked_types(worker, slot), f"the lost {lost} was not kept"
        decided = _decided(rig, monkeypatch, slot, decision)
        await _drop(rig, "release", "snapshot")
        await until(lambda: not _resync_pending(rig, worker), "a snapshot applied")
        await until(lambda: state_of(rig, pc_id) is None, "A ended by main's cancel")
        await until(lambda: not _unacked_types(worker, slot), "the replay acked")
        await rig.caught_up()
        print(
            f"[r28_stale] lost={lost} decided={decided} "
            f"{command}_after={len(sent) - before}"
        )
        assert decided == [], f"main acted on a replayed {lost} it had moved past"
        assert len(sent) == before, f"a replayed {lost} main had moved past was applied"

    _run(data_dir, scenario, deadlines={"resync": _RESYNC_DEADLINE_S})


# 7. The S7h follow-up (R25): resync releases a dead stream's jobs.


def test_a_job_whose_release_was_lost_stops_holding_the_machine_once_resynced(
    data_dir: Path,
) -> None:
    """The observable: a worker's finished job whose `admission_release` fell in a gap
    stops holding main's one queue once the resync lands, so main's own housekeeping
    queued behind it is granted at once. RED at HEAD: the release is never applied, and
    main's job waits out `queue_s` (300 s here). Mutation: no replay -> RED."""

    async def scenario(rig: Rig) -> None:
        worker = rig.workers[1]
        executor = worker.service.executor
        granted: list[str] = []

        def grant_heard(header: Mapping[str, object]) -> None:
            granted.append(
                cast(str, cast("Mapping[str, object]", header["body"])["job_id"])
            )

        executor.register_notice("admission_grant", grant_heard)
        job = uuid.uuid4().hex
        executor.emit(
            "admission_request",
            account_id=DEFAULT_ACCOUNT_ID,
            body={"slot": _NOBODYS_SLOT, "v": 0, "job_id": job, "kind": "summary"},
        )
        await until(lambda: granted == [job], "the worker's job granted")

        async def mains_housekeeping() -> None:
            async with rig.dispatcher.arbiter.turn_at_the_machine("summary"):
                return

        mains = asyncio.create_task(mains_housekeeping())
        table = rig.dispatcher.arbiter._table  # pyright: ignore[reportPrivateUsage]
        await until(
            lambda: len(table._queued) == 1,  # pyright: ignore[reportPrivateUsage]
            "main's housekeeping queued behind the worker's job",
        )
        await _drop(rig, "arm", "admission_release")
        with rig.inside(worker.index):
            executor.emit(
                "admission_release",
                account_id=DEFAULT_ACCOUNT_ID,
                body={"slot": _NOBODYS_SLOT, "v": 0, "job_id": job},
            )
        dropped = await _drop(rig, "release", "admission_release")
        assert dropped == ("admission_release",)
        assert not mains.done(), "main's housekeeping went past a job it never saw end"
        resynced_at = time.monotonic()
        _next_frame(worker)
        try:
            await asyncio.wait_for(asyncio.shield(mains), WITHIN_S)
        except TimeoutError:
            mains.cancel()
            raise AssertionError(
                "main's housekeeping still waits behind a job its worker ended"
            ) from None
        print(f"[jobs] granted_after={time.monotonic() - resynced_at:.3f}s")

    _run(data_dir, scenario, arbitration=_QUEUE_ONLY)


def test_a_scenario_starts_with_each_worker_holding_mains_stream(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The rig's own promise (`hosted_workers`), which the node above starts on: main
    publishes a worker's lanes once it has written its first frame, and the worker can
    write back only once it has read it; what it says before is not sent, and nothing
    in the rig says it again (gate 2026-11-19: a job asked for then was never granted).
    Here each worker reads main's first frame only once the rig has seen main's lanes,
    and the scenario says its first word with no await before it. RED at HEAD: the rig
    starts the scenario on main's word alone. Mutation: it waits for main's lanes
    only -> RED."""
    reading = asyncio.Event()
    real_answer = service_module.WorkerService._answer  # pyright: ignore[reportPrivateUsage]

    async def read_once_main_is_seen(
        service: service_module.WorkerService,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        await reading.wait()
        await real_answer(service, reader, writer)

    monkeypatch.setattr(service_module.WorkerService, "_answer", read_once_main_is_seen)
    real_lanes = dispatcher_module.WorkerDispatcher.host_lanes

    def lanes_seen(dispatcher: dispatcher_module.WorkerDispatcher) -> object:
        lanes = real_lanes(dispatcher)
        if lanes:
            # After this reading: a rig that goes by it alone has started by then.
            asyncio.get_running_loop().call_soon(reading.set)
        return lanes

    monkeypatch.setattr(dispatcher_module.WorkerDispatcher, "host_lanes", lanes_seen)

    async def scenario(rig: Rig) -> None:
        executor = rig.workers[1].service.executor
        granted: list[str] = []

        def grant_heard(header: Mapping[str, object]) -> None:
            granted.append(
                cast(str, cast("Mapping[str, object]", header["body"])["job_id"])
            )

        executor.register_notice("admission_grant", grant_heard)
        job = uuid.uuid4().hex
        executor.emit(
            "admission_request",
            account_id=DEFAULT_ACCOUNT_ID,
            body={"slot": _NOBODYS_SLOT, "v": 0, "job_id": job, "kind": "summary"},
        )
        await until(lambda: granted == [job], "the worker's job granted")
        print(f"[first_word] granted={granted == [job]}")

    _run(data_dir, scenario, arbitration=_QUEUE_ONLY)


# Sol review of S8: a report completes main's state machine, not just the command.


def _resyncs_outstanding(rig: Rig, worker: HostedWorker) -> int:
    """`resync` asks main still holds open: each with its future and its callback."""
    attached = rig.dispatcher._workers[WorkerIndex(worker.index)]  # pyright: ignore[reportPrivateUsage]
    requests = attached.control._requests  # pyright: ignore[reportPrivateUsage]
    return sum(request.intent.type == "resync" for request in requests.values())


def test_a_commit_whose_reply_was_lost_is_completed_by_the_snapshot(
    data_dir: Path,
) -> None:
    """R13 for T5b: a snapshot that shows B past its commit runs main's own `committed`,
    not only the command's future, so B goes LIVE and A, which B replaces, retires.
    RED at HEAD: the snapshot ends the command and leaves B COMMITTING with its lease
    pending, so A is never retired. Mutation: no commit reconciliation in the adoption
    -> RED."""

    async def scenario(rig: Rig) -> None:
        a = await rig.live("a")
        await _drop(rig, "arm", "committed")
        answer = await rig.offered("b", sequence=2)
        b = answer.pc_id
        worker = rig.hosting(b)
        _connect(worker, b)
        await until(lambda: bool(_dropped_so_far(rig, worker)), "B's commit reply lost")
        assert await _drop(rig, "release", "committed") == ("committed",)
        assert state_of(rig, b) == "committing", (
            "main heard a commit reply it never got"
        )
        await _drop(rig, "arm", "activity")
        with rig.inside(worker.index):
            _next_frame(worker)
        assert await _drop(rig, "release", "activity") == ("activity",)
        _next_frame(worker)
        await until(lambda: state_of(rig, b) == "live", "B live from the snapshot")
        await until(
            lambda: state_of(rig, a.connection.pc_id) is None, "A retired for B"
        )
        print(
            f"[lost_commit] b={state_of(rig, b)} a={state_of(rig, a.connection.pc_id)}"
        )

    _run(data_dir, scenario)


def test_a_grant_whose_answer_was_lost_still_promotes(data_dir: Path) -> None:
    """R13: `promote_grant` is answered by its prefix, so a probe showing its slot past
    the grant's version ends it, and the `commit` held behind it goes. The `accepted`
    reply is lost inside the worker, where `drop_frame` loses every one while armed, so
    the seam is armed and released there: its own answer would be lost too. RED at
    HEAD: the command has no row, no report ends it, and the commit waits behind it.
    Mutation: drop the `promote_grant` row -> RED."""

    async def scenario(rig: Rig) -> None:
        worker = rig.workers[1]
        key = lifecycle_seams.SeamKey(frame_type="accepted")
        with rig.inside(worker.index):
            lifecycle_seams.SEAMS.arm("drop_frame", key)
        try:
            answer = await rig.offered("a")
            _connect(worker, answer.pc_id)
            await until(
                lambda: state_of(rig, answer.pc_id) == "live",
                "A promoted past its grant's lost answer",
            )
        finally:
            with rig.inside(worker.index):
                dropped = lifecycle_seams.SEAMS.release("drop_frame", key)
        print(f"[lost_grant] dropped={dropped}")
        assert dropped is not None, "the seam was never armed"
        assert "accepted" in dropped, "no grant answer was lost"

    _run(data_dir, scenario, deadlines={"promote_grant": 0.05})


def test_an_answer_lost_in_a_gap_stops_holding_the_machine_once_resynced(
    data_dir: Path,
) -> None:
    """LD22 across a gap: the snapshot carries each slot's foreground, and main rebuilds
    its table from it. A's owner spoke, and the answer that settled it was lost. RED at
    HEAD: the snapshot has no foreground, so main reports the owner waiting for as long
    as A lives. Mutation: main ignores the snapshot's foreground -> RED."""

    async def scenario(rig: Rig) -> None:
        a = await rig.live("a")
        worker = rig.hosting(a.connection.pc_id)
        arbiter = rig.dispatcher.arbiter
        await rig.seam("turn", "spoke", page="page")
        await until(lambda: arbiter.owner_waiting, "main hearing A's owner spoke")
        await _drop(rig, "arm", "activity")
        await rig.seam("turn", "answered", page="page")
        assert await _drop(rig, "release", "activity") == ("activity",)
        assert arbiter.owner_waiting, "main heard an answer it never got"
        _next_frame(worker)
        await until(
            lambda: not _resync_pending(rig, worker) and not arbiter.owner_waiting,
            "the snapshot's foreground settling A's turn",
        )

    _run(data_dir, scenario)


def test_a_turn_and_a_hold_lost_in_a_gap_are_restored_by_the_snapshot(
    data_dir: Path,
) -> None:
    """LD22 across a gap: A's owner spoke and took the floor, and both reports were lost,
    so main must learn them from the snapshot or let housekeeping run while an answer is
    owed. RED at HEAD: neither is ever heard. Mutation: the snapshot carries no
    foreground -> RED."""

    async def scenario(rig: Rig) -> None:
        a = await rig.live("a")
        worker = rig.hosting(a.connection.pc_id)
        arbiter = rig.dispatcher.arbiter
        # A turn answered: words prove the peer came up, so nothing is left connecting.
        await rig.seam("turn", "spoke", page="page")
        await rig.seam("turn", "answered", page="page")
        await until(lambda: not arbiter.owner_waiting, "A's owner answered")
        await _drop(rig, "arm", "activity")
        await _drop(rig, "arm", "hold_acquire")
        try:
            await rig.seam("turn", "spoke", page="page")
            await rig.seam("floor", "take", page="page", deadline_s=30.0)
            assert await _drop(rig, "release", "activity") == ("activity",)
            assert await _drop(rig, "release", "hold_acquire") == ("hold_acquire",)
            assert not arbiter.owner_waiting, "main heard a turn it never got"
            assert not arbiter.floor_held, "main heard a hold it never got"
            _next_frame(worker)
            await until(
                lambda: arbiter.owner_waiting and arbiter.floor_held,
                "the snapshot's foreground restoring A's turn and hold",
            )
        finally:
            await rig.seam("turn", "answered", page="page")
            await rig.seam("floor", "give_back", page="page")

    _run(data_dir, scenario)


def test_a_snapshot_retires_every_resync_asked_before_it(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """§3: one snapshot answers every ask that went before it. Several snapshots are
    lost, then one lands. RED at HEAD: each missed ask stays registered, with its
    future and callback, until the incarnation ends, so recovery after recovery grows
    main. Mutation: the snapshot retires only its own ask -> RED."""
    monkeypatch.setattr(
        dispatcher_module, "_RESYNC_BACKOFF_S", _BACKOFF_S, raising=False
    )

    async def scenario(rig: Rig) -> None:
        a = await rig.live("a")
        worker = rig.hosting(a.connection.pc_id)
        asked = _resyncs_heard(worker)
        await _drop(rig, "arm", "snapshot")
        await _gap_shown(rig, worker)
        await until(lambda: len(asked) >= 3, "main asking again after missed snapshots")
        missed = await _drop(rig, "release", "snapshot")
        await until(lambda: not _resync_pending(rig, worker), "a snapshot applied")
        await rig.caught_up()
        left = _resyncs_outstanding(rig, worker)
        print(
            f"[resync_asks] asked={len(asked)} missed={len(missed)} outstanding={left}"
        )
        assert len(missed) >= 2
        assert left == 0, "a resync asked before the snapshot is still outstanding"

    _run(data_dir, scenario, deadlines={"resync": _RESYNC_DEADLINE_S})


def test_a_frame_lost_last_is_shown_by_the_next_pulse(data_dir: Path) -> None:
    """§3: a frame lost with nothing after it shows main no gap until the worker says
    something, so the worker pulses. A's closing request is lost last. RED by G-14: no
    pulse -> nothing ever shows the gap, and the closing is never armed."""

    async def scenario(rig: Rig) -> None:
        a = await rig.live("a")
        pc_id = a.connection.pc_id
        worker = rig.hosting(pc_id)
        account, session = AccountId(DEFAULT_ACCOUNT_ID), SessionId(a.session_id)
        await _drop(rig, "arm", "finalize_request")
        assert await rig.dispatcher.disconnect(pc_id)
        await until(lambda: state_of(rig, pc_id) is None, "A retired")
        assert await _drop(rig, "release", "finalize_request") == ("finalize_request",)
        await rig.caught_up()
        assert not rig.dispatcher.closes_session(account, session), (
            "main armed a closing nobody asked for"
        )
        with rig.inside(worker.index):
            pulsing = asyncio.create_task(worker.service.executor.pulse(every_s=0.05))
        try:
            await until(
                lambda: rig.dispatcher.closes_session(account, session),
                "the pulse showing the gap, and the replay arming A's closing",
            )
        finally:
            pulsing.cancel()
            with suppress(asyncio.CancelledError):
                await pulsing

    _run(data_dir, scenario)


def test_an_outbox_main_never_acks_ends_the_stream_at_its_bound(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """LD21's outbox keeps what main has not acked, and re-sends it, so it grows only
    while main is not reading. At its bound the worker ends the stream, which is main
    lost (§3): fenced, its conversations closed, and main's T14 takes what it held,
    never an obligation dropped unsaid. Every ack is lost here. RED by G-14: no bound
    -> the outbox grows on and the stream lives."""
    monkeypatch.setattr(service_module, "_OUTBOX_CAP", 3)

    async def scenario(rig: Rig) -> None:
        worker = rig.workers[1]
        executor = worker.service.executor
        await _drop(rig, "arm", "ack")
        for job in range(4):
            with rig.inside(worker.index):
                executor.emit(
                    "admission_release",
                    account_id=DEFAULT_ACCOUNT_ID,
                    body={"slot": _NOBODYS_SLOT, "v": 0, "job_id": f"job-{job}"},
                )
            if job < 3:
                await until(
                    lambda job=job: len(_dropped_so_far(rig, worker)) > job,
                    f"main's ack of job {job} lost",
                )
        lost = worker.service._main_lost  # pyright: ignore[reportPrivateUsage]
        await until(lost.is_set, "the worker ending the stream at its outbox's bound")
        unacked = len(executor.unacked(_NOBODYS_SLOT))
        with rig.inside(worker.index):
            lifecycle_seams.SEAMS.release(
                "drop_frame", lifecycle_seams.SeamKey(frame_type="ack")
            )
        print(f"[outbox_bound] unacked={unacked}")
        assert unacked == 3, "the outbox grew past its bound"

    _run(data_dir, scenario)


def test_a_snapshot_restores_every_slots_foreground_before_any_grant(
    data_dir: Path,
) -> None:
    """§6.6 past a gap, atomically: the whole snapshot's foreground is restored before
    main's queue moves. A's answer and B's new turn and hold were all lost; main still
    holds A's old turn, which keeps its own housekeeping queued. The snapshot has A
    first (answered), then B (a turn and a hold). RED at HEAD: restoring A settles at
    once and grants the housekeeping before B's blockers are back. Mutation: settle
    per slot -> RED."""

    async def scenario(rig: Rig) -> None:
        a = await rig.live("a", page="page-a")
        worker = rig.hosting(a.connection.pc_id)
        arbiter = rig.dispatcher.arbiter
        _owing(rig, a.connection.pc_id)
        a.in_flight = asyncio.Event()
        await rig.seam("turn", "spoke", page="page-a")
        await until(lambda: arbiter.owner_waiting, "main hearing A's owner spoke")
        b = await rig.live("b", page="page-b")
        assert rig.homes[b.connection.pc_id] == worker.index
        await until(
            lambda: state_of(rig, a.connection.pc_id) == "departing",
            "A departing beside B, its foreground still held",
        )
        granted: list[str] = []

        async def mains_housekeeping() -> None:
            async with arbiter.turn_at_the_machine("summary"):
                granted.append("summary")

        mains = asyncio.create_task(mains_housekeeping())
        try:
            await _drop(rig, "arm", "activity")
            await _drop(rig, "arm", "hold_acquire")
            await rig.seam("turn", "answered", page="page-a")
            await rig.seam("turn", "spoke", page="page-b")
            await rig.seam("floor", "take", page="page-b", deadline_s=30.0)
            assert await _drop(rig, "release", "activity") == ("activity", "activity")
            assert await _drop(rig, "release", "hold_acquire") == ("hold_acquire",)
            assert not granted, "main's housekeeping ran while A's turn was owed"
            # The stimulus: every lull (`_QUEUE_ONLY`, 0.2 s) runs out, so only the
            # turns and the hold the snapshot restores still hold the queue.
            await asyncio.sleep(0.5)
            assert not granted, "main's housekeeping ran while A's turn was owed"
            _next_frame(worker)
            await until(
                lambda: not _resync_pending(rig, worker) and arbiter.floor_held,
                "the snapshot restored",
            )
            await rig.caught_up()
            print(
                f"[atomic_restore] granted={granted} waiting={arbiter.owner_waiting} "
                f"held={arbiter.floor_held}"
            )
            assert granted == [], "housekeeping was granted mid-restore"
            assert arbiter.owner_waiting
        finally:
            mains.cancel()
            with suppress(asyncio.CancelledError):
                await mains
            await rig.seam("turn", "answered", page="page-b")
            await rig.seam("floor", "give_back", page="page-b")
            a.in_flight.set()

    _run(data_dir, scenario, arbitration=_QUEUE_ONLY)


def _owing(rig: Rig, pc_id: str) -> None:
    """A's pipeline owes an answer still being written, so its retirement departs."""
    from therapy.integrations.pipecat import pipeline

    pipeline.register_owed_turns_query(
        rig.conversation(pc_id).connection,
        lambda: pipeline.OwedTurns(frozenset(), frozenset({"x"})),
    )
