"""A conversation never stored stays resumable across its worker's death (C3 Part 4b).

AC-3, "in the correct conversation" (spec:544). A conversation with no stored turn
is known only to main's session-bound record, kept for the reconnect grace after its
last slot ends (`THERAPY_RECONNECT_GRACE_SECS`, 5 s). A page whose conversation's
worker died needs longer to come back: it has to notice the death first, then
reconnect within its own recovery budget, so a death-ended conversation is kept for
the worker-death recovery window instead. A page-ended one keeps today's grace.

The real dispatcher over real hosts (`hosted_workers`), with main's clock in the
test's hand; a death is main told so (`worker_gone`).

**Observation window (G-17).** Main's answer for the conversation's id
(`ephemeral_session`, as the offer route reads it) at a moment past the grace and
inside the recovery window, then past the window. Reddening value: None past the
grace for a death-ended conversation, as at `fe26980` (the reconnect then opens a
fresh conversation, and the resent recording lands in one nobody hosts).
**Mutation (G-14):** a death-ended conversation keeps the 5 s grace -> RED.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Coroutine
from pathlib import Path
from typing import Final, cast

import pytest

from tests.suites.integration.test_pipecat_runtime import FakePeerEmits
from tests.utils.hosted_workers import Rig, hosted_workers, state_of, until
from therapy.observability import clock as app_clock

pytestmark = [pytest.mark.integration]

_GRACE_S: Final = 5.0
#: Past the grace, and well inside any recovery window the page's timers allow.
_PAST_THE_GRACE_S: Final = _GRACE_S + 3.0
#: Past AC-5's 30 s, which bounds the recovery window.
_PAST_THE_WINDOW_S: Final = 31.0
#: The latest its page's own timers let it offer again after its worker died, from
#: main's detection, measured over 20 kills (2026-11-10): its first reconnect offer
#: resolved <= 10.95 s after it, the 12 s reconnect budget that answered offer
#: restarts (`Reconnect.progress`), and <= 0.03 s for the last request's resolution.
_LATEST_OFFER_S: Final = 10.95 + 12.0 + 0.03

type _Scenario = Callable[[Rig, "_Clock"], Coroutine[object, object, None]]


class _Clock:
    """Main's clock, moved on by the test: everything else keeps real time."""

    def __init__(self) -> None:
        self.offset_s = 0.0

    def __call__(self) -> float:
        return app_clock.now() + self.offset_s


def _run(data_dir: Path, scenario: _Scenario) -> None:
    clock = _Clock()

    async def run() -> None:
        async with hosted_workers(data_dir, grace_s=_GRACE_S, clock=clock) as rig:
            await scenario(rig, clock)

    asyncio.run(run())


async def _a_new_conversation(rig: Rig) -> tuple[str, str]:
    """A conversation with no stored turn, live, its id bound in main: (peer, id)."""
    conversation = await rig.live("new", page="page-new")
    session_id = conversation.session_id
    assert not rig.store.has_session(session_id)
    await rig.caught_up()
    assert rig.dispatcher.ephemeral_session(session_id) is not None
    return conversation.connection.pc_id, session_id


def test_a_new_conversation_whose_worker_died_is_resumable_past_the_grace(
    data_dir: Path,
) -> None:
    async def scenario(rig: Rig, clock: _Clock) -> None:
        pc_id, session_id = await _a_new_conversation(rig)
        worker = rig.hosting(pc_id)
        rig.dispatcher.worker_gone(worker.index, worker.incarnation)
        await until(lambda: state_of(rig, pc_id) is None, "its slot died")
        clock.offset_s = _PAST_THE_GRACE_S
        resumable = rig.dispatcher.ephemeral_session(session_id)
        clock.offset_s = _PAST_THE_WINDOW_S
        past_the_window = rig.dispatcher.ephemeral_session(session_id)
        print(
            f"[death-ended] at {_PAST_THE_GRACE_S}s={resumable!r} "
            f"at {_PAST_THE_WINDOW_S}s={past_the_window!r}"
        )
        assert resumable is not None, "its page can no longer resume it past 5 s"
        assert past_the_window is None, "kept past the worker-death recovery window"

    _run(data_dir, scenario)


def test_a_new_conversation_its_page_ended_keeps_only_the_grace(
    data_dir: Path,
) -> None:
    async def scenario(rig: Rig, clock: _Clock) -> None:
        pc_id, session_id = await _a_new_conversation(rig)
        assert await rig.dispatcher.disconnect(pc_id)
        await until(lambda: state_of(rig, pc_id) is None, "its slot ended")
        clock.offset_s = _GRACE_S - 1.0
        within = rig.dispatcher.ephemeral_session(session_id)
        clock.offset_s = _PAST_THE_GRACE_S
        past = rig.dispatcher.ephemeral_session(session_id)
        print(f"[page-ended] within={within!r} past={past!r}")
        assert within is not None, "lost inside the reconnect grace"
        assert past is None, "a page-ended conversation outlived its grace"

    _run(data_dir, scenario)


def test_a_reconnect_that_binds_and_fails_keeps_the_death_window(
    data_dir: Path,
) -> None:
    """Sol #6 (review-613a662). A's worker dies at t=0. A reconnect binds A at t=8 and
    fails at t=9 without committing; its page tries again at t=15, still inside the
    window the death opened. A bound attempt that never committed took nothing over,
    so A keeps its death window until a reconnect commits. Observation window: main's
    answer for A's id at t=15. Reddening value: None, as at `613a662` (binding cleared
    the death, and the failed attempt's end started the 5 s grace at t=9)."""

    async def scenario(rig: Rig, clock: _Clock) -> None:
        pc_id, session_id = await _a_new_conversation(rig)
        worker = rig.hosting(pc_id)
        rig.dispatcher.worker_gone(worker.index, worker.incarnation)
        await until(lambda: state_of(rig, pc_id) is None, "its slot died")
        clock.offset_s = 8.0
        rig.builds.held = asyncio.Event()
        try:
            answer = await rig.offered(
                "back", page="page-new", sequence=2, session=session_id
            )
            back_pc = answer.pc_id
            back = rig.hosting(back_pc)
            cast(FakePeerEmits, back.handler.connections[back_pc].pc).connect()
            await until(lambda: back_pc in back.conversations, "the reconnect bound A")
            await rig.caught_up()
            clock.offset_s = 9.0
            assert await rig.dispatcher.disconnect(back_pc)
            await until(lambda: state_of(rig, back_pc) is None, "the reconnect failed")
        finally:
            rig.builds.held.set()
        clock.offset_s = 15.0
        resumable = rig.dispatcher.ephemeral_session(session_id)
        print(f"[bound then failed] at 15s={resumable!r}")
        assert resumable is not None, "a failed reconnect cut A's death window short"

    _run(data_dir, scenario)


def test_a_new_conversation_whose_worker_died_is_resumable_at_its_pages_latest_offer(
    data_dir: Path,
) -> None:
    """Fable P3-margin (review-613a662). The window must hold until the last offer the
    page's timers allow, with room to spare: one answered offer restarts its reconnect
    budget, so a reconnect that binds and fails is retried for 12 s more. Observation
    window: main's answer for A's id `_LATEST_OFFER_S` after the death. Reddening
    value: None, as at `613a662` (20 s, derived without the restarted budget)."""

    async def scenario(rig: Rig, clock: _Clock) -> None:
        pc_id, session_id = await _a_new_conversation(rig)
        worker = rig.hosting(pc_id)
        rig.dispatcher.worker_gone(worker.index, worker.incarnation)
        await until(lambda: state_of(rig, pc_id) is None, "its slot died")
        clock.offset_s = _LATEST_OFFER_S
        resumable = rig.dispatcher.ephemeral_session(session_id)
        print(f"[latest offer] at {_LATEST_OFFER_S:.2f}s={resumable!r}")
        assert resumable is not None, (
            "the page's last offer finds its conversation gone"
        )

    _run(data_dir, scenario)
