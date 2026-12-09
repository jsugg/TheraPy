"""A peer whose close hangs ends no later than its budget, and never holds a lane (R21).

Main's clock can end a CANCELLING slot only on a state the worker reports, so a slot
the worker lost track of holds its lane, and refuses restore and delete-all, until
the worker restarts. Both ways there came through a deadline that cut short the
work that would have reported the end.

The replacement test observes background close; the remaining tests exercise
cancellation and name their mutations.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from tests.utils.hosted_workers import Rig, hosted_workers, until
from therapy.integrations.pipecat import runtime as runtime_module
from therapy.voice.contracts import VoiceUnavailable, WebRTCAnswer
from therapy.voice.workers import host as host_module

pytestmark = [
    pytest.mark.integration,
    pytest.mark.needs_pipecat,
    pytest.mark.raw_metrics,
]


def _what_main_holds(rig: Rig) -> list[tuple[str, str | None]]:
    state = rig.dispatcher._state  # pyright: ignore[reportPrivateUsage]
    return [
        (slot.state.value, None if slot.cancel is None else slot.cancel.value)
        for slot in state._slots.values()  # pyright: ignore[reportPrivateUsage]
    ]


async def _until_every_lane_is_free(rig: Rig) -> None:
    try:
        await until(lambda: rig.dispatcher.lane_counts().quiescent, "the lane free")
    except AssertionError as failure:
        raise AssertionError(
            f"{failure}: slots={_what_main_holds(rig)} "
            f"lanes={rig.dispatcher.lane_counts()}"
        ) from None


def test_a_replaced_peer_whose_close_hangs_cannot_cancel_the_offer_replacing_it(
    data_dir: Path,
) -> None:
    """Y replaces X while both offers are in flight. X's close hangs in background;
    Y must still answer. Observe the hanging close, then disconnect the answered
    replacement and require both worker slots and main's lanes to be released.
    This scenario does not inject an answer deadline or vendor cancellation.
    """

    async def run() -> None:
        async with hosted_workers(data_dir, count=1) as rig:
            worker = rig.workers[1]
            released, closing = asyncio.Event(), asyncio.Event()
            close_started = asyncio.Event()

            async def close_hangs() -> None:
                close_started.set()
                await closing.wait()

            async def signalling() -> None:
                await released.wait()
                for connection in worker.handler.connections.values():
                    connection.disconnect_hook = close_hangs

            worker.handler.inside = signalling
            offers = [
                asyncio.create_task(rig.offered("replaced", sequence=1)),
                asyncio.create_task(rig.offered("replacing", sequence=2)),
            ]
            held = worker.host._slots  # pyright: ignore[reportPrivateUsage]
            await until(lambda: len(held) == 2, "both offers reached the worker")
            released.set()
            results = await asyncio.gather(*offers, return_exceptions=True)
            try:
                # Replies do not join the superseded slot's background close.
                # Use the rig's existing 5s observation bound.
                await until(close_started.is_set, "the replaced peer hung on close")
                assert close_started.is_set(), "the replaced peer never hung on close"
                replacement = results[1]
                assert isinstance(replacement, WebRTCAnswer), (
                    f"the replacement did not answer: {replacement!r}"
                )
                # An answered replacement is legitimately pending until its page
                # connects or hangs up. Only the replaced peer must already end.
                await until(lambda: len(held) == 1, "the replaced worker slot ended")
                assert await rig.dispatcher.disconnect(replacement.pc_id)
                await _until_every_lane_is_free(rig)
                await until(lambda: not held, "the worker let go of both")
            finally:
                closing.set()

    asyncio.run(run())


def test_an_offers_deadline_does_not_cut_the_close_of_the_peer_it_replaced(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review 3 finding 2. Y's deadline cut `stop_peer`, and a `supersedes` has no other
    report: X stayed PENDING with nothing left to end it. Mutation: await the close
    under Y's deadline -> RED."""
    monkeypatch.setattr(host_module, "_NEGOTIATE_WITHIN_S", 0.05)

    async def run() -> None:
        async with hosted_workers(data_dir, count=1) as rig:
            worker = rig.workers[1]
            closing = asyncio.Event()

            async def close_hangs() -> None:
                await closing.wait()

            replaced = await rig.offered("replaced")
            connection = worker.handler.connections[replaced.pc_id]
            connection.disconnect_hook = close_hangs
            with pytest.raises(VoiceUnavailable):
                await rig.offered("replacing", sequence=2)
            held = worker.host._slots  # pyright: ignore[reportPrivateUsage]
            try:
                await _until_every_lane_is_free(rig)
                await until(lambda: not held, "the worker let go of both")
            finally:
                closing.set()

    asyncio.run(run())


def test_a_deadline_inside_a_vendor_call_is_the_vendors_to_read() -> None:
    """Mutation: don't throw the cancellation in -> a bare `CancelledError` -> RED."""

    async def vendor() -> str:
        try:
            async with asyncio.timeout(0.01):
                await asyncio.Event().wait()
        except TimeoutError:
            return "read its deadline"
        return "never"

    async def run() -> object:
        return await runtime_module._await_counting_resumes(vendor(), [0])  # pyright: ignore[reportPrivateUsage]

    assert asyncio.run(run()) == "read its deadline"


def test_a_cancelled_signalling_call_still_unwinds_the_vendor_and_stays_cancelled() -> (
    None
):
    """R21's bound on a `negotiate`: cancelled from outside, the vendor's teardown runs
    and the caller still reads a cancellation. Mutation: as above -> teardown skipped."""
    unwound: list[str] = []

    async def vendor() -> None:
        try:
            await asyncio.Event().wait()
        finally:
            await asyncio.sleep(0)
            unwound.append("the vendor's teardown ran")

    async def run() -> None:
        call = asyncio.create_task(
            runtime_module._await_counting_resumes(vendor(), [0])  # pyright: ignore[reportPrivateUsage]
        )
        await asyncio.sleep(0)
        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await call

    asyncio.run(run())
    assert unwound == ["the vendor's teardown ran"]
