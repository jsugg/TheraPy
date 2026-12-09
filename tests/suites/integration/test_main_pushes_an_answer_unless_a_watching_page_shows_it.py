"""Main pushes an answer that lands unless a page watching it shows it (C2 §5.4, S10).

The real dispatcher and the real host over real sockets (`hosted_workers`), with
stand-in pipelines that report landings and receive what main shows their page. Who
attends the answer's session decides: a LIVE slot whose page has not left. A page
that never declared `answer_shown` is taken to have seen it (LD4); one that did is
shown it and must ack within T_show, here shortened; nobody attending is a push now.

**Observation windows (G-17).** Each test waits on observed state, bounded by
`until`: a landing heard by main (its ledger standing), a `show` reaching the page,
an ack reaching main, a push recorded. An absence is read only after a positive
witness in the same window says the path that would have pushed has run.

Each test names the mutation that reds it.
"""

from __future__ import annotations

import asyncio
import io
import json
import uuid
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

import pytest

from tests.utils.hosted_workers import (
    Conversation,
    Rig,
    hosted_workers,
    state_of,
    until,
)
from therapy.memory.store import PushEligibleReply
from therapy.voice import attention
from therapy.voice.contracts import PageRef
from therapy.voice.fence import DEFAULT_ACCOUNT_ID
from therapy.voice.push import Landing, LandingStanding
from therapy.voice.workers.dispatch_state import AccountId, PcId, SlotId

pytestmark = [pytest.mark.integration, pytest.mark.needs_pipecat]

#: T_show shortened, so a deadline is reached in a test's time; the rule is the same.
_SHOW_WITHIN_S = 0.3
#: Client turn ids are UUIDs; the log keeps no other kind.
_TWO_TURNS = (str(uuid.uuid4()), str(uuid.uuid4()))


@pytest.fixture(autouse=True)
def nothing_left_connecting() -> Iterator[None]:
    yield
    attention.the_owner_is_connected()


def _run(data_dir: Path, scenario: Callable[[Rig], object]) -> None:
    async def run() -> None:
        async with hosted_workers(
            data_dir, count=2, show_within_s=_SHOW_WITHIN_S
        ) as rig:
            await cast("asyncio.Future[None]", scenario(rig))

    asyncio.run(run())


def _slot(rig: Rig, conversation: Conversation) -> SlotId:
    state = rig.dispatcher._state  # pyright: ignore[reportPrivateUsage]
    route = state.route(
        AccountId(DEFAULT_ACCOUNT_ID), PcId(conversation.connection.pc_id)
    )
    assert route is not None
    return route.slot


def _standings(rig: Rig, slot: SlotId) -> tuple[LandingStanding, ...]:
    ledger = rig.dispatcher._ledger  # pyright: ignore[reportPrivateUsage]
    return ledger.landings(str(slot))


def _land(
    conversation: Conversation,
    sequence: int = 1,
    *,
    assistant: tuple[int, ...] | None = None,
    turns: tuple[str, ...] = ("turn-1",),
) -> None:
    """A landing of `conversation`'s; unless named, the n-th writes stored turn 6 + n,
    one per answer, as stored turn ids are (the first, 7)."""
    conversation.reports.landed(
        Landing(
            slot="the-pipelines-own-name",
            sequence=sequence,
            session_id=conversation.session_id,
            assistant_turn_ids=(6 + sequence,) if assistant is None else assistant,
            turn_ids=turns,
        )
    )


def _pushes(stream: io.StringIO) -> list[dict[str, object]]:
    records = [
        cast("dict[str, object]", json.loads(line))
        for line in stream.getvalue().splitlines()
    ]
    return [r for r in records if r.get("event.name") == "voice.answer_push"]


def test_a_provisional_landing_binds_without_stored_ids_across_worker_frames(
    data_dir: Path,
) -> None:
    """Only the explicit marker delays delivery, on both sides of the worker wire."""

    async def scenario(rig: Rig) -> None:
        a = await rig.live("a", shows_ack=True)
        slot = _slot(rig, a)
        a.reports.landed(
            Landing(
                slot="pipeline", sequence=1, session_id=a.session_id, provisional=True
            )
        )
        await until(lambda: bool(_standings(rig, slot)), "main heard the provisional")
        await rig.caught_up()
        (presented,) = _standings(rig, slot)
        assert presented.landing.provisional
        assert not presented.pushed
        assert a.shows == []
        assert rig.pushed == []

        a.in_flight = asyncio.Event()
        await rig.dispatcher.disconnect(None, owner_left=True)
        await until(
            lambda: state_of(rig, a.connection.pc_id) == "departing", "A departing"
        )
        await rig.caught_up()
        assert rig.pushed == []

        binding = Landing(slot="pipeline", sequence=1, session_id=a.session_id)
        a.reports.landed(binding)
        await until(lambda: rig.pushed == [a.session_id], "the bound landing's push")
        a.reports.landed(binding)
        await rig.caught_up()
        (bound,) = _standings(rig, slot)
        assert bound.landing.landing_id == presented.landing.landing_id
        assert not bound.landing.provisional
        assert bound.landing.assistant_turn_ids == ()
        assert bound.pushed
        assert a.shows == []
        assert rig.pushed == [a.session_id]
        a.in_flight.set()
        await until(lambda: state_of(rig, a.connection.pc_id) is None, "A done")

    _run(data_dir, scenario)


@pytest.mark.parametrize("acked", [False, True])
def test_a_provisional_report_after_its_binding_never_relands(
    data_dir: Path, acked: bool
) -> None:
    """Reordered worker reports cannot reopen an acked or already pushed answer."""

    async def scenario(rig: Rig) -> None:
        a = await rig.live("a", shows_ack=True)
        slot = _slot(rig, a)
        _land(a)
        await until(lambda: len(a.shows) == 1, "binding shown before presentation")
        identity = cast(str, a.shows[0]["landing_id"])
        if acked:
            a.reports.shown(identity)
            await until(lambda: _standings(rig, slot)[0].acked, "binding acked")
        else:
            await until(lambda: rig.pushed == [a.session_id], "binding pushed")
        for _ in range(2):
            a.reports.landed(Landing("pipeline", 1, a.session_id, provisional=True))
        await rig.caught_up()
        (standing,) = _standings(rig, slot)
        assert not standing.landing.provisional
        assert standing.landing.landing_id == identity
        assert standing.landing.assistant_turn_ids == (7,)
        assert standing.acked is acked
        assert standing.pushed is not acked
        assert len(a.shows) == 1
        assert rig.pushed == ([] if acked else [a.session_id])

    _run(data_dir, scenario)


@pytest.mark.parametrize("first", ["scan", "bind"])
@pytest.mark.parametrize("ack", [False, True])
def test_scanning_and_binding_show_each_fresh_identity_once(
    data_dir: Path, first: str, ack: bool
) -> None:
    """Scans decide immediately; binding a pending canonical can show its wire id."""
    async def scenario(rig: Rig) -> None:
        a = await rig.live("a", shows_ack=True)
        slot = _slot(rig, a)
        a.reports.landed(Landing("pipeline", 1, a.session_id, provisional=True))
        await until(lambda: bool(_standings(rig, slot)), "presentation heard")

        def scan() -> None:
            rig.dispatcher._published_found(  # pyright: ignore[reportPrivateUsage]
                PushEligibleReply(7, a.session_id, ("turn-1",), datetime.now(UTC).isoformat(), a.connection.pc_id)
            )

        if first == "scan":
            scan()
            await rig.caught_up()
            assert len(a.shows) == 1, "the scan must decide without waiting for binding"
            assert a.shows[0]["landing_id"] == "publication-scan:7"
        _land(a)
        expected_shows = 2 if first == "scan" else 1
        await until(lambda: len(a.shows) == expected_shows, "bound identity delivered")
        if first == "bind":
            scan()
        if ack:
            a.reports.shown(cast(str, a.shows[-1]["landing_id"]))
            await until(lambda: any(s.acked for s in _standings(rig, slot)), "bound show acked")
        else:
            await until(lambda: rig.pushed == [a.session_id], "bound show deadline pushed")
        scan()
        _land(a)
        await rig.caught_up()
        assert len(a.shows) == expected_shows
        assert len({show["landing_id"] for show in a.shows}) == expected_shows
        assert all(show["assistant_turn_ids"] == [7] for show in a.shows)
        assert rig.pushed == ([] if ack else [a.session_id])

    _run(data_dir, scenario)


def test_a_legacy_page_watching_its_answer_land_is_pushed_nothing(
    data_dir: Path,
) -> None:
    """LD4: a page that never said it acks, watching, is taken to have seen it, and is
    neither pushed nor shown anything. Its owner then leaving inside 30 s is pushed
    (LD6), the positive witness that the push path was there all along.
    Mutation: main ignores who attends -> pushed as it lands -> RED."""

    async def scenario(rig: Rig) -> None:
        a = await rig.live("a")
        slot = _slot(rig, a)
        _land(a)
        await until(lambda: bool(_standings(rig, slot)), "main heard the landing")
        await rig.caught_up()
        (standing,) = _standings(rig, slot)
        print(f"[legacy] standing={standing} shows={a.shows} pushed={rig.pushed}")
        assert standing.inferred_shown
        assert (standing.pushed, rig.pushed, a.shows) == (False, [], [])
        await rig.dispatcher.disconnect(None, owner_left=True)
        await until(lambda: rig.pushed == [a.session_id], "the backstop push")

    _run(data_dir, scenario)


def test_a_page_that_acks_what_it_is_shown_is_pushed_nothing(data_dir: Path) -> None:
    """LD3: a page that declared `answer_shown` is shown each landing, and one it acks
    within T_show is never pushed. A second landing it does not ack is pushed at the
    deadline, in the same window: the positive witness that the deadline ran.
    Mutation: drop the ack in main -> the first is pushed too -> RED."""

    async def scenario(rig: Rig) -> None:
        a = await rig.live("a", shows_ack=True)
        slot = _slot(rig, a)
        _land(a)
        await until(lambda: len(a.shows) == 1, "the page shown the first landing")
        first = cast(str, a.shows[0]["landing_id"])
        a.reports.shown(first)
        await until(
            lambda: [s.acked for s in _standings(rig, slot)] == [True],
            "main heard the ack",
        )
        _land(a, sequence=2, turns=("turn-2",))
        await until(lambda: len(a.shows) == 2, "the page shown the second landing")
        await until(lambda: rig.pushed == [a.session_id], "the second one's deadline")
        await rig.caught_up()
        pushed = [(s.landing.sequence, s.pushed) for s in _standings(rig, slot)]
        print(f"[acked] shows={a.shows} pushed={pushed} sessions={rig.pushed}")
        assert pushed == [(1, False), (2, True)]
        assert rig.pushed == [a.session_id]
        assert dict(a.shows[0]) == {
            "type": "answer_landed",
            "landing_id": first,
            "session_id": a.session_id,
            "client_turn_ids": ["turn-1"],
            "assistant_turn_ids": [7],
        }

    _run(data_dir, scenario)


def test_one_landing_covering_several_turns_is_one_push(
    data_dir: Path, broad_log: io.StringIO
) -> None:
    """§5.4: one landing can answer several turns, and its push names them all, once.
    Nobody attends a departure, so it is pushed as it lands. Mutation: one attempt
    per turn -> RED."""

    async def scenario(rig: Rig) -> None:
        a = await rig.live("a")
        slot = _slot(rig, a)
        a.in_flight = asyncio.Event()
        await rig.dispatcher.disconnect(None, owner_left=True)
        await until(
            lambda: state_of(rig, a.connection.pc_id) == "departing", "A departing"
        )
        _land(a, assistant=(7, 8), turns=_TWO_TURNS)
        await until(lambda: rig.pushed == [a.session_id], "the push")
        a.in_flight.set()
        await until(lambda: state_of(rig, a.connection.pc_id) is None, "A done")
        await rig.caught_up()
        pushed = [s.landing for s in _standings(rig, slot) if s.pushed]
        assert [landing.turn_ids for landing in pushed] == [_TWO_TURNS]

    _run(data_dir, scenario)

    named = [
        (r.get("assistant_turn_ids"), r.get("turn_ids"), r.get("turn_id"))
        for r in _pushes(broad_log)
    ]
    print(f"[several] pushes={named}")
    assert named == [("7,8", ",".join(_TWO_TURNS), None)]


def test_a_departures_answer_is_shown_to_the_page_watching_its_session(
    data_dir: Path,
) -> None:
    """§5.4 across slots: A departs with an answer in flight, and the owner is back on
    B, the session's LIVE slot, from a page that acks. A's answer is shown to B, and
    B's ack spares it the push (the interim S7->S11 noise push is gone). A landing
    nobody acks then pushes at its deadline: the witness. Mutation: attendance from
    the landing's own slot only -> pushed as it lands -> RED."""

    async def scenario(rig: Rig) -> None:
        a = await rig.live("a")
        slot_a = _slot(rig, a)
        a.in_flight = asyncio.Event()
        await rig.dispatcher.disconnect(None, owner_left=True)
        await until(
            lambda: state_of(rig, a.connection.pc_id) == "departing", "A departing"
        )
        b = await rig.live("b", sequence=2, session=a.session_id, shows_ack=True)
        _land(a)
        await until(lambda: len(b.shows) == 1, "B's page shown A's landing")
        b.reports.shown(cast(str, b.shows[0]["landing_id"]))
        _land(a, sequence=2, turns=("turn-2",))
        await until(lambda: len(b.shows) == 2, "B's page shown A's second landing")
        await until(lambda: rig.pushed == [a.session_id], "the unacked one's deadline")
        await rig.caught_up()
        standing = [
            (s.landing.sequence, s.pushed, s.acked) for s in _standings(rig, slot_a)
        ]
        print(f"[departure->B] a_shows={a.shows} b_shows={len(b.shows)} {standing}")
        assert a.shows == [], "A's departing page was shown its own answer"
        assert standing == [(1, False, True), (2, True, False)]
        assert rig.pushed == [a.session_id]
        a.in_flight.set()

    _run(data_dir, scenario)


def test_a_legacy_page_that_watched_a_departures_answer_then_left_gets_it_pushed(
    data_dir: Path,
) -> None:
    """LD6 across slots, over the real pair: A departs with an answer in flight, B is
    the session's LIVE slot on a page that never acks, and watches A's answer land:
    no push. B's page then leaves, and A's answer is pushed. Mutation: the backstop
    reads only a slot's own landings -> B's leaving pushes nothing -> RED."""

    async def scenario(rig: Rig) -> None:
        a = await rig.live("a")
        slot_a = _slot(rig, a)
        a.in_flight = asyncio.Event()
        await rig.dispatcher.disconnect(None, owner_left=True)
        await until(
            lambda: state_of(rig, a.connection.pc_id) == "departing", "A departing"
        )
        b = await rig.live("b", page="page-b", session=a.session_id)
        _land(a)
        await until(lambda: bool(_standings(rig, slot_a)), "main heard A's landing")
        await rig.caught_up()
        (watched,) = _standings(rig, slot_a)
        assert (watched.inferred_shown, rig.pushed, b.shows) == (True, [], [])
        await rig.dispatcher.disconnect(
            None, owner_left=True, page=PageRef("page-b", 1)
        )
        await until(lambda: rig.pushed == [a.session_id], "B's leaving pushed it")
        a.in_flight.set()

    _run(data_dir, scenario)


def test_a_worker_dying_after_a_watched_answer_landed_pushes_it_once(
    data_dir: Path,
) -> None:
    """LD6 on a worker's death: it ends every peer it hosted, so it is `peer_terminal`
    for each of their slots. A legacy page's two landings, each taken as seen (LD4),
    the worker dies inside 30 s, before either could reach the page: main pushes the
    session once, covering both (R30 B), and never again (LD18). Positive witness:
    both standings `inferred_shown` and unpushed before the death. Reddening value:
    no push (`pushed=[]`), as when the death only ends the slot, or two.
    Mutation: the death ends the slot without the backstop -> RED."""

    async def scenario(rig: Rig) -> None:
        a = await rig.live("a")
        slot = _slot(rig, a)
        _land(a, 1, assistant=(7,), turns=(_TWO_TURNS[0],))
        _land(a, 2, assistant=(8,), turns=(_TWO_TURNS[1],))
        await until(lambda: len(_standings(rig, slot)) == 2, "main heard both")
        await rig.caught_up()
        before = _standings(rig, slot)
        assert [(s.inferred_shown, s.pushed) for s in before] == [(True, False)] * 2
        assert rig.pushed == []

        dead = rig.hosting(a.connection.pc_id)
        rig.dispatcher.worker_gone(dead.index, dead.incarnation)
        assert state_of(rig, a.connection.pc_id) is None
        await until(lambda: bool(rig.pushed), "a push once the worker died")
        await rig.caught_up()
        after = [(s.inferred_shown, s.pushed) for s in _standings(rig, slot)]
        print(f"[worker died] pushed={rig.pushed} standings={after}")
        assert rig.pushed == [a.session_id]
        assert after == [(True, True)] * 2

    _run(data_dir, scenario)
