"""An owner-left reaches its page's conversations, and each one's worker decides (C2 §5.1-5.3).

The real dispatcher and real worker hosts over real sockets (`hosted_workers`), with
the pipeline reduced to what main can see of it. Each test names the mutation that
reds it.

- **T5d**: a conversation being promoted when its page leaves commits only to
  depart. Told while PROMOTING, the worker defers it to the commit; told after
  a commit it waited behind (I9), it departs from there. Either way the other
  device's conversation is never preempted.
- **§5.3 `owes()`**: owing nothing, such an attempt just stops.
- **SOFT_LEFT/DEPARTING**: a departure merges what a later owner-left names, and
  awaits it even once its first wait has ended.
- **T6**: a cancelled attempt that took the session departs for what it owes.
- **§7 item 2**: a plain hang-up from another page ends nothing.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import cast

import pytest

from tests.suites.integration.test_pipecat_runtime import (
    FakePeerEmits,
    FakeRequestHandler,
    make_gateway,
)
from tests.utils.hosted_workers import (
    HostedWorker,
    Rig,
    heard,
    hosted_workers,
    state_of,
    until,
)
from therapy.integrations.pipecat import pipeline
from therapy.integrations.pipecat.runtime import Connection
from therapy.voice import attention, lifecycle_seams
from therapy.voice.contracts import (
    OfferOrderingToken,
    PageRef,
    SessionTarget,
    WebRTCOffer,
)
from therapy.voice.push import Landing
from therapy.voice.workers.service import Admission, Reply

pytestmark = [pytest.mark.integration, pytest.mark.needs_pipecat]

_FIRST, _SECOND = "first-device", "second-device"
_BARRIER_S = 10.0


@pytest.fixture(autouse=True)
def nothing_left_connecting() -> Iterator[None]:
    yield
    attention.the_owner_is_connected()


@pytest.fixture(autouse=True)
def seams_switched_on(monkeypatch: pytest.MonkeyPatch) -> None:
    """The `barrier` seam parks a commit, as the lifecycle lane's switch allows."""
    monkeypatch.setenv(lifecycle_seams.LIFECYCLE_FAULT_ENV, "1")


def _run(data_dir: Path, scenario: Callable[[Rig], object]) -> None:
    async def run() -> None:
        async with hosted_workers(data_dir, count=2) as rig:
            await cast("asyncio.Future[None]", scenario(rig))

    asyncio.run(run())


def _connect(worker: HostedWorker, pc_id: str) -> None:
    cast(FakePeerEmits, worker.handler.connections[pc_id].pc).connect()


def _holds_departure(worker: HostedWorker, pc_id: str) -> bool:
    gateway = worker.host._gateway  # pyright: ignore[reportPrivateUsage]
    assert gateway is not None
    return gateway.holds_departure(pc_id)


def _departing_turns(worker: HostedWorker, pc_id: str) -> set[str]:
    gateway = worker.host._gateway  # pyright: ignore[reportPrivateUsage]
    assert gateway is not None
    departure = gateway._departures[pc_id]  # pyright: ignore[reportPrivateUsage]
    return departure.pending_turn_ids


def _leave(
    rig: Rig, page: str, sequence: int, pc_id: str | None, *turns: str
) -> asyncio.Future[bool]:
    return asyncio.ensure_future(
        rig.dispatcher.disconnect(
            pc_id,
            owner_left=True,
            pending_turn_ids=turns,
            page=PageRef(page, sequence),
        )
    )


@pytest.mark.parametrize("beside_a", [False, True], ids=["elsewhere", "beside_a"])
def test_a_page_that_leaves_while_its_conversation_commits_never_preempts_another_device(
    data_dir: Path, beside_a: bool
) -> None:
    """T5d at COMMITTING: the owner-left waits behind the commit (I9), and goes with
    `deferred`, so the commit departs: no T5b, the other device's A stays live.
    Beside A (the same session, so A's worker), B's takeover waits for A, which
    main never retires, so B leaves from that wait. Mutation: main runs T5b for a
    deferred slot -> A retired -> RED."""

    async def scenario(rig: Rig) -> None:
        a = await rig.live("a", page=_FIRST)
        await rig.seam("barrier", "arm", page=_SECOND, deadline_s=_BARRIER_S)
        b = await rig.offered(
            "b", page=_SECOND, session=a.session_id if beside_a else None
        )
        assert (rig.homes[b.pc_id] == rig.homes[a.connection.pc_id]) is beside_a
        worker_b = rig.hosting(b.pc_id)
        leaving = _body_held(worker_b, "owner_left")
        told = heard(worker_b, "owner_left")
        retires = heard(rig.hosting(a.connection.pc_id), "retire")
        _connect(worker_b, b.pc_id)
        await until(lambda: state_of(rig, b.pc_id) == "committing", "B committing")
        conversation = worker_b.conversations[b.pc_id]
        conversation.in_flight = asyncio.Event()

        assert await _leave(rig, _SECOND, 1, b.pc_id, "u")
        assert told == [], "an owner-left crossed the commit it must wait behind"
        await rig.seam("barrier", "release", page=_SECOND)

        await until(lambda: told != [], "B told, once committed")
        assert told[0]["deferred"] is True
        await until(lambda: state_of(rig, b.pc_id) == "departing", "B departing")
        # Main's word, from the commit's answer; B's worker departs it only on being
        # told, so its own gateway is what says the turns are awaited.
        leaving.set()
        await until(
            lambda: _holds_departure(worker_b, b.pc_id), "B departing in its worker"
        )
        assert _departing_turns(worker_b, b.pc_id) == {"u"}
        conversation.in_flight.set()
        await until(lambda: state_of(rig, b.pc_id) is None, "B departed and ended")
        assert state_of(rig, a.connection.pc_id) == "live"
        assert retires == [], "the other device's conversation was preempted"

    _run(data_dir, scenario)


def test_a_conversation_told_while_promoted_departs_at_its_commit(
    data_dir: Path,
) -> None:
    """T5d at PROMOTING: the worker defers it there and then, owing U, and it never
    goes live. Mutation: `owes()` = ∅ while promoted -> B stops -> RED."""

    async def scenario(rig: Rig) -> None:
        a = await rig.live("a", page=_FIRST)
        rig.builds.held = asyncio.Event()
        b = await rig.offered("b", page=_SECOND)
        worker_b = rig.hosting(b.pc_id)
        _connect(worker_b, b.pc_id)
        await until(lambda: state_of(rig, b.pc_id) == "promoting", "B promoting")
        # Main reads PROMOTING before the gateway has started B's pipeline task.
        await until(lambda: b.pc_id in worker_b.conversations, "B's pipeline began")
        conversation = worker_b.conversations[b.pc_id]
        conversation.in_flight = asyncio.Event()

        assert await _leave(rig, _SECOND, 1, b.pc_id, "u")
        assert state_of(rig, b.pc_id) == "promoting"
        rig.builds.held.set()

        await until(lambda: state_of(rig, b.pc_id) == "departing", "B departing")
        assert _departing_turns(worker_b, b.pc_id) == {"u"}
        assert state_of(rig, a.connection.pc_id) == "live"
        conversation.in_flight.set()
        await until(lambda: state_of(rig, b.pc_id) is None, "B's departure ended")

    _run(data_dir, scenario)


def test_a_conversation_promoted_owing_nothing_just_stops(data_dir: Path) -> None:
    """§5.3: PROMOTING with `owes()` = ∅ is T6, not a departure. Mutation: always
    defer -> B departs -> RED."""

    async def scenario(rig: Rig) -> None:
        await rig.live("a", page=_FIRST)
        rig.builds.held = asyncio.Event()
        b = await rig.offered("b", page=_SECOND)
        worker_b = rig.hosting(b.pc_id)
        departures = heard(worker_b, "commit")
        _connect(worker_b, b.pc_id)
        await until(lambda: state_of(rig, b.pc_id) == "promoting", "B promoting")

        assert await _leave(rig, _SECOND, 1, None)
        rig.builds.held.set()

        await until(lambda: state_of(rig, b.pc_id) is None, "B stopped")
        assert departures == [], "a conversation owing nothing was committed"

    _run(data_dir, scenario)


def test_a_departure_awaits_what_a_later_owner_left_names(data_dir: Path) -> None:
    """§5.3 DEPARTING: merged into its pending set, and awaited even after its first
    wait ended. Mutation: no merge (the frozenset) -> `late` never awaited -> RED."""

    async def scenario(rig: Rig) -> None:
        a = await rig.live("a", page=_FIRST)
        worker = rig.hosting(a.connection.pc_id)
        awaited: list[frozenset[str]] = []
        admitted = asyncio.Event()

        async def waiter(turn_ids: frozenset[str]) -> None:
            awaited.append(turn_ids)
            await admitted.wait()

        pipeline.register_pending_turn_acceptance_waiter(a.connection, waiter)
        a.in_flight = asyncio.Event()
        assert await _leave(rig, _FIRST, 1, a.connection.pc_id)
        await until(
            lambda: state_of(rig, a.connection.pc_id) == "departing", "A departing"
        )
        assert awaited == [], "a departure owing nothing waited on admission"

        assert await _leave(rig, _FIRST, 1, a.connection.pc_id, "late")
        assert _departing_turns(worker, a.connection.pc_id) == {"late"}
        a.in_flight.set()
        await until(lambda: awaited == [frozenset({"late"})], "late awaited")
        assert state_of(rig, a.connection.pc_id) == "departing"
        admitted.set()
        await until(lambda: state_of(rig, a.connection.pc_id) is None, "A ended")

    _run(data_dir, scenario)


def test_a_cancelled_attempt_that_took_the_session_departs_for_what_it_owes(
    data_dir: Path,
) -> None:
    """T6 with `owes()`: a commit that crossed its cancel (R2) owes U, so it departs
    rather than stopping. Beside A, its takeover waits for A, whom R2 keeps, so
    stopping it would take U down with it. Mutation: T6 ignores `owes()` -> B
    stops -> RED."""

    async def scenario(rig: Rig) -> None:
        a = await rig.live("a", page=_FIRST)
        await rig.seam("barrier", "arm", page=_SECOND, deadline_s=_BARRIER_S)
        b = await rig.offered("b", page=_SECOND, session=a.session_id)
        worker = rig.hosting(b.pc_id)
        _connect(worker, b.pc_id)
        await until(lambda: state_of(rig, b.pc_id) == "committing", "B committing")
        conversation = worker.conversations[b.pc_id]
        pipeline.register_owed_turns_query(
            conversation.connection,
            lambda: pipeline.OwedTurns(frozenset(), frozenset({"u"})),
        )
        conversation.in_flight = asyncio.Event()

        assert await rig.dispatcher.disconnect(b.pc_id, page=PageRef(_SECOND))
        assert state_of(rig, b.pc_id) == "cancelling"
        await rig.seam("barrier", "release", page=_SECOND)

        await until(lambda: state_of(rig, b.pc_id) == "departing", "B departing")
        assert state_of(rig, a.connection.pc_id) == "live"
        conversation.in_flight.set()
        await until(lambda: state_of(rig, b.pc_id) is None, "B's departure ended")

    _run(data_dir, scenario)


def test_a_hang_up_from_another_page_ends_nothing(data_dir: Path) -> None:
    """§7 item 2's cross-check. Mutation: ignore `page` -> A ended -> RED."""

    async def scenario(rig: Rig) -> None:
        a = await rig.live("a", page=_FIRST)
        pc_id = a.connection.pc_id

        assert not await rig.dispatcher.disconnect(pc_id, page=PageRef(_SECOND))
        assert state_of(rig, pc_id) == "live"
        assert await rig.dispatcher.disconnect(pc_id, page=PageRef(_FIRST))
        await until(lambda: state_of(rig, pc_id) is None, "A ended by its own page")

    _run(data_dir, scenario)


def test_an_owner_left_from_a_page_that_never_offered_ends_nothing(
    data_dir: Path,
) -> None:
    """The second device that only read, then closed. Mutation: an unknown page
    resolved as LD2 -> A departs -> RED."""

    async def scenario(rig: Rig) -> None:
        a = await rig.live("a", page=_FIRST)
        worker = rig.hosting(a.connection.pc_id)
        told = heard(worker, "owner_left")

        assert not await _leave(rig, _SECOND, 0, None)
        await rig.caught_up()
        assert told == []
        assert state_of(rig, a.connection.pc_id) == "live"

    _run(data_dir, scenario)


def test_one_process_ends_no_peer_another_page_offered_either() -> None:
    """§7 item 2 in a worker's own gateway, as the port has it. Mutation: ignore
    `page` -> page B ends page A's peer -> RED."""

    async def scenario() -> None:
        handler = FakeRequestHandler()
        gateway = make_gateway(handler, _never_ends)
        answer = await gateway.negotiate(
            WebRTCOffer("a", "offer"),
            SessionTarget(session_id=None, new_session=True),
            OfferOrderingToken(_FIRST, 1),
        )
        try:
            assert not await gateway.disconnect(answer.pc_id, page=PageRef(_SECOND))
            assert not handler.connections[answer.pc_id].disconnected
            assert await gateway.disconnect(answer.pc_id, page=PageRef(_FIRST))
            assert handler.connections[answer.pc_id].disconnected
        finally:
            await gateway.close()

    asyncio.run(scenario())


async def _never_ends(connection: Connection, target: SessionTarget) -> None:
    del connection, target
    await asyncio.Event().wait()


# Sol review of S9: an answer owed is never cut off on its way to the owner.


def _landing(rig: Rig, pc_id: str) -> str:
    """The answer this conversation was owing lands, as its pipeline reports it."""
    conversation = rig.conversation(pc_id)
    conversation.reports.landed(
        Landing(
            slot="the-pipelines-own-name",
            sequence=1,
            session_id=conversation.session_id,
        )
    )
    return conversation.session_id


def _owing(rig: Rig, pc_id: str, *answering: str) -> None:
    """The pipeline owes these turns their answers, still being written (§5.3)."""
    pipeline.register_owed_turns_query(
        rig.conversation(pc_id).connection,
        lambda: pipeline.OwedTurns(frozenset(), frozenset(answering)),
    )


def test_a_conversation_departing_at_its_commit_reports_the_answer_it_owes(
    data_dir: Path,
) -> None:
    """T5d: B's page left while B was promoted, owing U. At its commit B departs, and
    that departure runs the owner-left delivery, which tells main a departure began
    and waits for U's answer, so the answer that lands then is pushed once. G-14: the
    departure starts without the delivery -> main never hears it, no push -> RED."""

    async def scenario(rig: Rig) -> None:
        await rig.live("a", page=_FIRST)
        rig.builds.held = asyncio.Event()
        b = await rig.offered("b", page=_SECOND)
        worker_b = rig.hosting(b.pc_id)
        _connect(worker_b, b.pc_id)
        await until(lambda: state_of(rig, b.pc_id) == "promoting", "B promoting")
        # Main reads PROMOTING before the gateway has started B's pipeline task.
        await until(lambda: b.pc_id in worker_b.conversations, "B's pipeline began")
        conversation = worker_b.conversations[b.pc_id]
        conversation.in_flight = asyncio.Event()

        assert await _leave(rig, _SECOND, 1, b.pc_id, "u")
        rig.builds.held.set()
        await until(lambda: state_of(rig, b.pc_id) == "departing", "B departing")
        session = _landing(rig, b.pc_id)
        await until(lambda: rig.pushed == [session], "U's answer pushed")
        conversation.in_flight.set()
        await until(lambda: state_of(rig, b.pc_id) is None, "B's departure ended")
        print(f"[t5d_delivery] pushed={rig.pushed}")
        assert rig.pushed == [session]

    _run(data_dir, scenario)


def _body_held(worker: HostedWorker, message_type: str) -> asyncio.Event:
    """Each such command this worker runs is admitted, and its body waits until set."""
    released = asyncio.Event()
    executor = worker.service.executor
    carry_out = executor._prefixes[message_type]  # pyright: ignore[reportPrivateUsage]

    def prefix(header: Mapping[str, object]) -> Admission:
        admission = carry_out(header)
        body = admission.body
        if body is None:
            return admission

        async def held() -> Reply | None:
            await released.wait()
            return await body()

        return Admission(reply=admission.reply, body=held)

    executor.register(message_type, prefix)
    return released


def _retire_held(worker: HostedWorker) -> asyncio.Event:
    """Each `retire` this worker runs waits until set, as a slow teardown does."""
    return _body_held(worker, "retire")


def test_an_owner_left_before_a_committed_takeover_installs_departs_once_it_does(
    data_dir: Path,
) -> None:
    """B's commit is answered, so main holds B live, but B's takeover still waits for
    A's slow retirement when B's page leaves owing U. The owner-left waits for that
    takeover, then departs B for U, and U's answer is pushed. RED at HEAD: it checks
    the installed pipeline first, finds A, and calls B stopped, so B goes on to serve
    U as an attended conversation and nothing reaches the owner. Mutation: check
    before awaiting the takeover -> RED."""

    async def scenario(rig: Rig) -> None:
        a = await rig.live("a", page=_FIRST)
        worker = rig.hosting(a.connection.pc_id)
        retiring = _retire_held(worker)
        b = await rig.offered("b", page=_SECOND, session=a.session_id)
        assert rig.homes[b.pc_id] == worker.index
        _connect(worker, b.pc_id)
        await until(lambda: state_of(rig, b.pc_id) == "live", "B committed in main")
        assert state_of(rig, a.connection.pc_id) == "retiring"
        _owing(rig, b.pc_id, "u")
        rig.conversation(b.pc_id).in_flight = asyncio.Event()

        leaving = _leave(rig, _SECOND, 1, b.pc_id)
        await rig.caught_up()
        retiring.set()
        await leaving
        await until(lambda: state_of(rig, b.pc_id) == "departing", "B departing")
        session = _landing(rig, b.pc_id)
        await until(lambda: rig.pushed == [session], "U's answer pushed")
        cast(asyncio.Event, rig.conversation(b.pc_id).in_flight).set()
        await until(lambda: state_of(rig, b.pc_id) is None, "B's departure ended")

    _run(data_dir, scenario)


def test_a_conversation_superseded_after_its_commit_departs_for_what_it_owes(
    data_dir: Path,
) -> None:
    """§5.3 for `supersedes`: C replaces B while B's commit is outstanding, so C's
    `negotiate` waits behind it and then lists B, which by then owes U. B departs for
    U rather than stopping, exactly as a `cancel` would have it. RED at HEAD: only
    `cancel` reckons `owes()`, so the supersede stops B and U's answer with it.
    Mutation: no `owes()` on a supersede -> RED."""

    async def scenario(rig: Rig) -> None:
        a = await rig.live("a", page=_FIRST)
        await rig.seam("barrier", "arm", page=_SECOND, deadline_s=_BARRIER_S)
        b = await rig.offered("b", page=_SECOND, session=a.session_id)
        worker = rig.hosting(b.pc_id)
        _connect(worker, b.pc_id)
        await until(lambda: state_of(rig, b.pc_id) == "committing", "B committing")
        _owing(rig, b.pc_id, "u")
        rig.conversation(b.pc_id).in_flight = asyncio.Event()

        replacing = asyncio.ensure_future(
            rig.offered("c", page=_SECOND, sequence=2, session=a.session_id)
        )
        await until(lambda: state_of(rig, b.pc_id) == "cancelling", "B superseded")
        await rig.seam("barrier", "release", page=_SECOND)
        c = await asyncio.wait_for(replacing, 10.0)
        await until(lambda: state_of(rig, b.pc_id) == "departing", "B departing for U")
        cast(asyncio.Event, rig.conversation(b.pc_id).in_flight).set()
        await until(lambda: state_of(rig, b.pc_id) is None, "B's departure ended")
        assert state_of(rig, c.pc_id) is not None

    _run(data_dir, scenario)


def test_a_legacy_owner_left_awaits_every_turn_it_names(data_dir: Path) -> None:
    """LD2 (R29): no page id, so the account's committed conversation B awaits every
    named turn, as before pages existed: B goes soft for U, though A, retained beside
    it in the same worker, has seen U and B has not. RED at HEAD: LD2 rides on the
    unseen-turn routing, which drops a turn another pipeline here has seen, so B owes
    nothing named and departs. Mutation: LD2 routes as an ordinary named peer -> RED."""

    async def scenario(rig: Rig) -> None:
        a = await rig.live("a", page=_FIRST)
        pipeline.register_seen_turns_query(a.connection, lambda: frozenset({"u"}))
        _owing(rig, a.connection.pc_id, "x")
        a.in_flight = asyncio.Event()
        # A's departure is kept from reporting, so B's retire of it stays outstanding
        # and A's hand-off waits behind it (T12): A is retained beside B.
        a.undecided = asyncio.Event()
        b = await rig.live("b", page=_FIRST, sequence=2, session=a.session_id)
        assert rig.homes[b.connection.pc_id] == rig.homes[a.connection.pc_id]
        await rig.caught_up()
        assert state_of(rig, a.connection.pc_id) == "retiring", "A not retained"

        assert await rig.dispatcher.disconnect(
            None, owner_left=True, pending_turn_ids=("u",)
        )
        await rig.caught_up()
        b_state = state_of(rig, b.connection.pc_id)
        a.undecided.set()
        a.in_flight.set()
        print(f"[ld2_all_turns] b={b_state}")
        assert b_state == "soft_left", "a legacy owner-left left a named turn unawaited"

    _run(data_dir, scenario)
