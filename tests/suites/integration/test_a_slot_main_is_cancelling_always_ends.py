"""A slot main is cancelling always ends, whichever path put it there (R21).

CANCELLING with nothing left to end it holds its lane, so restore and delete-all are
refused until a restart. One structure: every such slot has a clock, which asks the
worker and adopts what it reports. The reports that make the clock a backstop are
tested with it off, and the clock with them lost, so neither hides the other.

Each test names the mutation that reds it.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Iterator
from pathlib import Path
from typing import cast

import pytest
from fastapi import HTTPException

from tests.suites.integration.test_pipecat_runtime import FakePeerEmits
from tests.utils.hosted_workers import (
    HostedWorker,
    Rig,
    heard_probes,
    hosted_workers,
    lose_on_the_way,
    signalling_held,
    state_of,
    until,
)
from therapy.integrations.pipecat import runtime as runtime_module
from therapy.integrations.pipecat.runtime import VendorRequest
from therapy.voice import attention, lifecycle_seams
from therapy.voice.contracts import (
    InvalidCandidate,
    VoiceUnavailable,
    WebRTCAnswer,
    WebRTCIceCandidate,
)
from therapy.voice.workers import dispatcher as dispatcher_module
from therapy.voice.workers import host as host_module

pytestmark = [
    pytest.mark.integration,
    pytest.mark.needs_pipecat,
    pytest.mark.raw_metrics,
]

_PAGE_X, _PAGE_Y = "page-x", "page-y"
#: Longer than any test: only the worker's own reports can end a slot.
_NO_CLOCK_S = 3600.0
_SHORT_CLOCK_S = 0.01
_BARRIER_S = 10.0


@pytest.fixture(autouse=True)
def nothing_left_connecting() -> Iterator[None]:
    yield
    attention.the_owner_is_connected()


@pytest.fixture(autouse=True)
def fresh_seams(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lifecycle_seams, "SEAMS", lifecycle_seams.LifecycleSeams())
    monkeypatch.setenv(lifecycle_seams.LIFECYCLE_FAULT_ENV, "1")


def _clock(monkeypatch: pytest.MonkeyPatch, seconds: float) -> None:
    monkeypatch.setattr(dispatcher_module, "_CANCELLING_CLOCK_S", seconds)


def _connect(worker: HostedWorker, pc_id: str) -> None:
    cast(FakePeerEmits, worker.handler.connections[pc_id].pc).connect()


async def _commit_held_then_cancelled_behind_an_offer(
    rig: Rig,
) -> tuple[WebRTCAnswer, asyncio.Task[WebRTCAnswer]]:
    """X held at its commit's barrier, and Y's offer held behind that commit (R12)."""
    await rig.seam("barrier", "arm", page=_PAGE_X, deadline_s=_BARRIER_S)
    x = await rig.offered("x", page=_PAGE_X)
    worker = rig.hosting(x.pc_id)
    _connect(worker, x.pc_id)
    await until(lambda: state_of(rig, x.pc_id) == "committing", "X committing")
    await until(
        lambda: rig.armed_in(worker.index)[0].held == (x.pc_id,), "X at the barrier"
    )
    y = asyncio.create_task(rig.offered("y", page=_PAGE_Y))
    await until(lambda: state_of(rig, x.pc_id) == "cancelling", "X superseded")
    return x, y


async def _fail_the_commit(rig: Rig, x: WebRTCAnswer) -> None:
    """X's peer goes while its commit is held, so the commit fails once released."""
    peer = rig.hosting(x.pc_id).handler.connections[x.pc_id]
    cast(FakePeerEmits, peer.pc).connectionState = "closed"
    await rig.seam("barrier", "release", page=_PAGE_X)


def test_a_slot_a_worker_forgot_is_answered_when_a_supersedes_lists_it(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review 1, R12's failure path: `promote_failed` releases Y with `supersedes=[X]`
    after the worker forgot X. Mutation: answer only the ids it holds -> X stays
    CANCELLING, `lane.held=True` -> RED."""
    _clock(monkeypatch, _NO_CLOCK_S)

    async def run() -> None:
        async with hosted_workers(data_dir, count=1) as rig:
            x, y = await _commit_held_then_cancelled_behind_an_offer(rig)
            await _fail_the_commit(rig, x)
            answer = await y
            await until(lambda: state_of(rig, x.pc_id) is None, "X ended")
            assert state_of(rig, answer.pc_id) == "pending"

    asyncio.run(run())


def test_a_build_failing_as_a_newer_offer_lists_it_ends_its_slot(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review 1's crossing form: whichever of the two main reads first, X ends."""
    _clock(monkeypatch, _NO_CLOCK_S)

    async def run() -> None:
        async with hosted_workers(data_dir, count=1) as rig:
            rig.builds.held = asyncio.Event()
            x = await rig.offered("x", page=_PAGE_X)
            worker = rig.hosting(x.pc_id)
            _connect(worker, x.pc_id)
            await until(lambda: x.pc_id in worker.conversations, "X building")
            await until(lambda: state_of(rig, x.pc_id) == "promoting", "X promoting")
            worker.conversations[x.pc_id].task.cancel()
            answer = await rig.offered("y", page=_PAGE_Y)
            await until(lambda: state_of(rig, x.pc_id) is None, "X ended")
            assert state_of(rig, answer.pc_id) == "pending"

    asyncio.run(run())


def test_a_build_that_never_returns_is_ended_by_its_cancel(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review 3: the cancel's body queues behind the build, and `promotion.cancel()`
    reaches only a start that has built. Mutation: no task cancel -> main stays
    CANCELLING for good with the peer open -> RED."""
    _clock(monkeypatch, _NO_CLOCK_S)
    monkeypatch.setattr(dispatcher_module, "_PROMOTING_BUDGET_S", 0.05)

    async def run() -> None:
        async with hosted_workers(data_dir, count=1) as rig:
            rig.builds.held = asyncio.Event()
            answer = await rig.offered("hung")
            worker = rig.hosting(answer.pc_id)
            _connect(worker, answer.pc_id)
            await until(lambda: answer.pc_id in worker.conversations, "the build")
            await until(lambda: state_of(rig, answer.pc_id) is None, "the slot ended")
            await until(lambda: rig.dispatcher.lane_counts().quiescent, "a free lane")
            assert worker.conversations[answer.pc_id].task.done()
            assert worker.handler.connections[answer.pc_id].disconnected

    asyncio.run(run())


def test_a_refusal_after_the_offer_gave_up_retires_its_slot(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review 4: the POST gave up, then the worker refused. Mutation: only an offer
    still waiting retires -> CANCELLING/HELD for good -> RED."""
    _clock(monkeypatch, _NO_CLOCK_S)
    monkeypatch.setattr(dispatcher_module, "_ANSWER_WITHIN_S", 0.05)

    async def run() -> None:
        async with hosted_workers(data_dir, count=1) as rig:
            worker = rig.workers[1]
            worker.handler.failure = HTTPException(status_code=409, detail="no")
            with signalling_held(worker):
                with pytest.raises(VoiceUnavailable, match="in time"):
                    await rig.offered("refused-late")
                assert not rig.dispatcher.lane_counts().quiescent
            await until(lambda: rig.dispatcher.lane_counts().quiescent, "a free lane")

    asyncio.run(run())


def test_a_refused_candidate_leaves_its_conversation_alone(data_dir: Path) -> None:
    """A candidate's refusal names its slot too, and that slot is answered and alive.
    Mutation: every refusal naming a slot retires it -> a bad line ends a call -> RED."""

    async def run() -> None:
        async with hosted_workers(data_dir, count=1) as rig:
            a = await rig.live("a")
            pc_id = a.connection.pc_id
            with pytest.raises(InvalidCandidate):
                await rig.dispatcher.add_ice_candidate(
                    pc_id,
                    WebRTCIceCandidate(
                        candidate="not a candidate", sdp_mid="0", sdp_mline_index=0
                    ),
                )
            assert state_of(rig, pc_id) == "live"
            assert not a.peer.disconnected

    asyncio.run(run())


def test_a_slot_whose_end_was_never_reported_is_ended_by_its_clock(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R21, R13: with the report lost, the clock asks and the worker says RETIRED.
    Mutation: arm no clock -> nothing ever ends X -> RED."""
    _clock(monkeypatch, _SHORT_CLOCK_S)

    async def run() -> None:
        async with hosted_workers(data_dir, count=1) as rig:
            lose_on_the_way(rig.workers[1], "pipeline_ended", monkeypatch)
            x, y = await _commit_held_then_cancelled_behind_an_offer(rig)
            await _fail_the_commit(rig, x)
            await y
            await until(lambda: state_of(rig, x.pc_id) is None, "the clock ended X")

    asyncio.run(run())


def test_the_clock_asks_again_for_as_long_as_the_slot_is_being_cancelled(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """LD10: a worker still working is left to it, and is never declared dead for
    it. Mutation: ask once -> a report of RESERVED ends the watch -> RED."""
    _clock(monkeypatch, _SHORT_CLOCK_S)
    monkeypatch.setattr(dispatcher_module, "_ANSWER_WITHIN_S", 0.05)

    async def run() -> None:
        async with hosted_workers(data_dir, count=1) as rig:
            worker = rig.workers[1]
            probes = heard_probes(worker)
            worker.handler.failure = HTTPException(status_code=409, detail="no")
            with signalling_held(worker):
                with pytest.raises(VoiceUnavailable, match="in time"):
                    await rig.offered("slow")
                await until(lambda: len(probes) >= 3, "the clock asking again")
                assert len(rig.dispatcher.host_lanes()) == 1
                assert not rig.dispatcher.lane_counts().quiescent
            await until(lambda: rig.dispatcher.lane_counts().quiescent, "a free lane")

    asyncio.run(run())


def test_a_cancel_whose_peer_will_not_close_still_ends_its_slot(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R21, amended: the peer's close raises, and an `error` with no slot ended
    nothing. Mutation: `stop_peer` lets it raise -> CANCELLING, `lane.held=True` ->
    RED; no disposal -> the peer is never closed -> RED."""
    _clock(monkeypatch, _NO_CLOCK_S)

    async def run() -> None:
        async with hosted_workers(data_dir, count=1) as rig:
            answer = await rig.offered("stuck")
            peer = rig.hosting(answer.pc_id).handler.connections[answer.pc_id]
            closing = asyncio.Event()

            async def held() -> None:
                await closing.wait()

            peer.disconnect_hook = held
            monkeypatch.setattr(runtime_module, "_PEER_DISPOSAL_RETRY_S", 0.01)
            try:
                assert await rig.dispatcher.disconnect(answer.pc_id)
                await until(lambda: state_of(rig, answer.pc_id) is None, "it ended")
                await until(
                    lambda: rig.dispatcher.lane_counts().quiescent, "a free lane"
                )
            finally:
                closing.set()
            await until(lambda: peer.disconnected, "the disposal closed the peer")

    asyncio.run(run())


def test_a_negotiate_that_never_returns_ends_its_slot(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R21, amended: main's clock needs a terminal report, so the worker bounds the
    body. Mutation: no deadline -> RESERVED for good, `lane.held=True` -> RED."""
    _clock(monkeypatch, _NO_CLOCK_S)
    monkeypatch.setattr(dispatcher_module, "_ANSWER_WITHIN_S", 0.05)
    monkeypatch.setattr(host_module, "_NEGOTIATE_WITHIN_S", 0.2)

    async def run() -> None:
        async with hosted_workers(data_dir, count=1) as rig:
            with signalling_held(rig.workers[1]):
                with pytest.raises(VoiceUnavailable, match="in time"):
                    await rig.offered("never-answered")
                assert not rig.dispatcher.lane_counts().quiescent
                await until(
                    lambda: rig.dispatcher.lane_counts().quiescent, "a free lane"
                )

    asyncio.run(run())


def test_a_negotiate_given_up_on_after_its_peer_started_closes_that_peer(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cancelling signalling is what the deadline does, and only an `Exception` used
    to abort it. Mutation: no abort on cancellation -> the peer stays open -> RED."""
    _clock(monkeypatch, _NO_CLOCK_S)
    monkeypatch.setattr(dispatcher_module, "_ANSWER_WITHIN_S", 0.2)
    monkeypatch.setattr(host_module, "_NEGOTIATE_WITHIN_S", 0.05)

    async def run() -> None:
        async with hosted_workers(data_dir, count=1) as rig:
            handler = rig.workers[1].handler
            answer = handler.handle_web_request
            stuck = asyncio.Event()

            async def stuck_after_the_peer_started(
                request: VendorRequest,
                webrtc_connection_callback: Callable[[object], Awaitable[None]],
            ) -> dict[str, object] | None:
                await answer(request, webrtc_connection_callback)
                await stuck.wait()
                return None

            monkeypatch.setattr(
                handler, "handle_web_request", stuck_after_the_peer_started
            )
            try:
                with pytest.raises(VoiceUnavailable):
                    await rig.offered("stuck-after-its-peer")
                (peer,) = handler.connections.values()
                await until(lambda: peer.disconnected, "the started peer closed")
                await until(
                    lambda: rig.dispatcher.lane_counts().quiescent, "a free lane"
                )
            finally:
                stuck.set()

    asyncio.run(run())


def test_a_workers_deadline_outlasts_mains_on_an_offer() -> None:
    """A refusal must never beat a slow answer main is still willing to take."""
    deadline = host_module._NEGOTIATE_WITHIN_S  # pyright: ignore[reportPrivateUsage]
    assert deadline > dispatcher_module._ANSWER_WITHIN_S  # pyright: ignore[reportPrivateUsage]
