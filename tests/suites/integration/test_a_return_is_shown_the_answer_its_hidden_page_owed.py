"""A return leaves the answer its hidden page owed to the conversation writing it (R34).

C2 §5.4 with T12 retired. The real dispatcher and the real host over real sockets
(`hosted_workers`), with stand-in pipelines whose departing answer is their own work:
it lands once the test lets it (`Conversation.answer`), unless something stopped that
work first. The page hides naming U, so its conversation A goes soft owing U; it comes
back on B, of the same session, and B commits (T5b).

- **A finishes and B is shown it:** B's commit retires A, which departs owing U and
  keeps its work; A lands U, and main shows the landing to B, the session's attending
  page, tagged `cross_slot` (B's page never streamed it, R34 c). B acks, so nothing is
  pushed. RED at `ae1acd1`: T12 stops A's work, so A never lands U.
- **A page's own landing:** shown to the page of the conversation that made it, a
  landing is not `cross_slot`.
- **Hiding again (LD18):** hide -> return -> hide, so nobody attends when A lands: U
  is pushed exactly once.

**Observation windows (G-17).** Each test waits on observed state, bounded by `until`:
main's view of a slot, what main shows a page, a push recorded; it reads an absence
only after `caught_up` shows main has read everything the workers sent, behind a
positive witness in the same window.
"""

from __future__ import annotations

import asyncio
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

_PAGE = "the-page"
#: Client turn ids are UUIDs; the log keeps no other kind.
_TURN = str(uuid.uuid4())


@pytest.fixture(autouse=True)
def nothing_left_connecting() -> Iterator[None]:
    yield
    attention.the_owner_is_connected()


def _run(data_dir: Path, scenario: Callable[[Rig], object]) -> None:
    async def run() -> None:
        async with hosted_workers(data_dir, count=2) as rig:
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


def _answer_to_u(conversation: Conversation) -> Landing:
    return Landing(
        slot="the-pipelines-own-name",
        sequence=1,
        session_id=conversation.session_id,
        assistant_turn_ids=(7,),
        turn_ids=(_TURN,),
    )


async def _hidden_owing_u(rig: Rig) -> Conversation:
    """A, on a page that acks, with U's answer in flight; the page hides naming U."""
    a = await rig.live("a", page=_PAGE, sequence=1, shows_ack=True)
    a.in_flight = asyncio.Event()
    a.answer = _answer_to_u(a)
    assert await rig.dispatcher.disconnect(
        a.connection.pc_id,
        owner_left=True,
        pending_turn_ids=(_TURN,),
        page=PageRef(_PAGE, 1),
    )
    await until(
        lambda: state_of(rig, a.connection.pc_id) == "soft_left", "A soft-left on U"
    )
    return a


def test_a_return_lets_the_hidden_conversation_land_its_answer_and_is_shown_it(
    data_dir: Path,
) -> None:
    """R34: at B's commit A departs owing U and keeps its work; A lands U, main shows
    the landing to B tagged `cross_slot`, and B's ack spares it the push. Reddening
    value: B never shown A's landing (A's work stopped, as by T12 at `ae1acd1`), the
    show untagged, or a push."""

    async def scenario(rig: Rig) -> None:
        a = await _hidden_owing_u(rig)
        slot_a = _slot(rig, a)
        b = await rig.live(
            "b", page=_PAGE, sequence=2, session=a.session_id, shows_ack=True
        )
        await until(
            lambda: state_of(rig, a.connection.pc_id) == "departing",
            "A departing owing U",
        )
        assert a.in_flight is not None
        a.in_flight.set()
        await until(lambda: len(b.shows) == 1, "B's page shown A's landing of U")
        b.reports.shown(cast(str, b.shows[0]["landing_id"]))
        await until(
            lambda: [s.acked for s in _standings(rig, slot_a)] == [True],
            "main heard B's ack",
        )
        await rig.caught_up()
        standings = [
            (s.landing.turn_ids, s.pushed, s.acked) for s in _standings(rig, slot_a)
        ]
        tagged = [show.get("cross_slot") for show in b.shows]
        print(
            f"[return, A lands] a_landings={standings} b_shown_cross_slot={tagged} "
            f"a_shows={a.shows} pushed={rig.pushed}"
        )
        assert standings == [((_TURN,), False, True)]
        assert tagged == [True], "B's page was not told it never streamed A's answer"
        assert a.shows == [], "A's hidden page was shown its own answer"
        assert rig.pushed == []

    _run(data_dir, scenario)


def test_a_landing_shown_to_its_own_conversations_page_is_not_cross_slot(
    data_dir: Path,
) -> None:
    """R34 (c): the page of the conversation that made a landing streamed it, so its
    show carries no `cross_slot` (the page's contract from before R34). Reddening
    value: any `cross_slot` key (a show tagged whoever made the landing)."""

    async def scenario(rig: Rig) -> None:
        a = await rig.live("a", page=_PAGE, sequence=1, shows_ack=True)
        a.reports.landed(_answer_to_u(a))
        await until(lambda: len(a.shows) == 1, "A's page shown its own landing")
        tagged = [dict(show) for show in a.shows if "cross_slot" in show]
        print(f"[own landing] tagged={tagged} shows={a.shows}")
        assert tagged == []

    _run(data_dir, scenario)


def test_a_sweep_landing_keeps_the_page_that_published_it(data_dir: Path) -> None:
    """A sweep landing uses the claimant PC's slot, so its own page does not replay it.

    Observation window: from `_published_found` until the live page receives the show,
    bounded by `until`; its ack is then observed after main catches up.
    """

    async def scenario(rig: Rig) -> None:
        a = await rig.live("a", page=_PAGE, sequence=1, shows_ack=True)
        publication = PushEligibleReply(
            assistant_turn_id=7,
            session_id=a.session_id,
            client_turn_ids=(_TURN,),
            eligible_at=datetime.now(UTC).isoformat(),
            publisher=str(a.connection.pc_id),
        )
        rig.dispatcher._published_found(publication)  # pyright: ignore[reportPrivateUsage]
        await until(lambda: len(a.shows) == 1, "publisher page shown sweep landing")
        show = a.shows[0]
        a.reports.shown(cast(str, show["landing_id"]))
        await rig.caught_up()
        print(f"[sweep publisher] show={show} pushed={rig.pushed}")
        assert show.get("cross_slot") is not True
        assert rig.pushed == []

    _run(data_dir, scenario)


def test_hiding_again_after_a_return_pushes_the_first_conversations_answer_once(
    data_dir: Path,
) -> None:
    """LD18 with T12 retired: hide -> return -> hide, so when A lands U no page of the
    session attends: main pushes U once, and shows it to nobody. Reddening value: no
    push, or two."""

    async def scenario(rig: Rig) -> None:
        a = await _hidden_owing_u(rig)
        slot_a = _slot(rig, a)
        b = await rig.live(
            "b", page=_PAGE, sequence=2, session=a.session_id, shows_ack=True
        )
        assert await rig.dispatcher.disconnect(
            b.connection.pc_id,
            owner_left=True,
            pending_turn_ids=(_TURN,),
            page=PageRef(_PAGE, 2),
        )
        await until(
            lambda: state_of(rig, a.connection.pc_id) == "departing",
            "A departing owing U",
        )
        assert a.in_flight is not None
        a.in_flight.set()
        await until(lambda: rig.pushed == [a.session_id], "A's answer pushed")
        await rig.caught_up()
        standings = [(s.landing.turn_ids, s.pushed) for s in _standings(rig, slot_a)]
        print(
            f"[hide-return-hide] pushed={rig.pushed} a_landings={standings} "
            f"b_shows={b.shows}"
        )
        assert rig.pushed == [a.session_id]
        assert standings == [((_TURN,), True)]
        assert b.shows == [], "a page that left was shown the answer"

    _run(data_dir, scenario)
