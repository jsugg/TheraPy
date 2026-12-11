"""A command past its deadline is asked about, and only the slot's state ends it (R13).

A prefix bumps `v` before its body runs, so a version reads "moved past" while the
body is still working: a `negotiate` past 5 s was dropped at its first probe and
refused with a plain 503. Late is not failed (§3, LD10).

Each test names the mutation that reds it.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import cast

import pytest

from tests.utils.hosted_workers import (
    heard_probes,
    hosted_workers,
    signalling_held,
    state_of,
    until,
)
from therapy.voice.contracts import VoiceUnavailable
from therapy.voice.fence import DEFAULT_ACCOUNT_ID
from therapy.voice.workers import dispatcher as dispatcher_module
from therapy.voice.workers.dispatch_state import AccountId, PcId

pytestmark = [
    pytest.mark.integration,
    pytest.mark.needs_pipecat,
    pytest.mark.raw_metrics,
]

_NEGOTIATE_LATE = {"negotiate": 0.01}


def test_a_negotiate_past_its_deadline_is_still_answered(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mutation: `_moved_past` decides by version -> refused at the first probe; no
    re-probe in `_probed` -> the second probe never comes -> RED."""
    monkeypatch.setattr(dispatcher_module, "_PROBE_EVERY_S", 0.01)

    async def run() -> None:
        async with hosted_workers(data_dir, count=1, deadlines=_NEGOTIATE_LATE) as rig:
            probes = heard_probes(rig.workers[1])
            with signalling_held(rig.workers[1]) as released:
                offer = asyncio.create_task(rig.offered("slow"))
                await until(
                    lambda: len(probes) >= 2 or offer.done(), "a second probe or an end"
                )
                assert not offer.done(), "a probe ended a negotiate still working"
                released.set()
                answer = await offer
            assert answer.sdp == "answer-sdp"
            assert state_of(rig, answer.pc_id) == "pending"

    asyncio.run(run())


def test_an_answer_past_the_browsers_limit_closes_the_peer_it_raced(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """T2: the POST gave up, so nobody can use the peer. Mutation: as above -> the
    request ends with no worker asked, and `_ANSWER_WITHIN_S` is unreachable -> RED."""
    monkeypatch.setattr(dispatcher_module, "_PROBE_EVERY_S", 0.01)
    monkeypatch.setattr(dispatcher_module, "_ANSWER_WITHIN_S", 0.05)

    async def run() -> None:
        async with hosted_workers(data_dir, count=1, deadlines=_NEGOTIATE_LATE) as rig:
            with signalling_held(rig.workers[1]):
                with pytest.raises(VoiceUnavailable, match="in time"):
                    await rig.offered("slower-than-the-browser")
            handler = rig.workers[1].handler
            await until(lambda: bool(handler.connections), "the late peer")
            (peer,) = handler.connections.values()
            await until(lambda: peer.disconnected, "the late peer closed")
            await until(lambda: rig.dispatcher.lane_counts().quiescent, "the lane free")

    asyncio.run(run())


def test_a_pending_peer_a_newer_offer_replaced_ends_its_slot(data_dir: Path) -> None:
    """The gateway keeps one pending peer. Replacing it told nobody, so a slot main no
    longer knew of stayed PENDING in the worker for good. Main only forgets a slot
    through a fault, so one is arranged. Mutation: no `peer_over` -> it leaks -> RED."""

    async def run() -> None:
        async with hosted_workers(data_dir, count=1) as rig:
            first = await rig.offered("first")
            state = rig.dispatcher._state  # pyright: ignore[reportPrivateUsage]
            route = state.route(AccountId(DEFAULT_ACCOUNT_ID), PcId(first.pc_id))
            assert route is not None
            state.retired(route.slot, now=0.0)
            await rig.offered("later", sequence=2)
            host = rig.workers[1].host
            held = cast(
                "dict[str, object]",
                host._slots,  # pyright: ignore[reportPrivateUsage]
            )
            await until(lambda: str(route.slot) not in held, "the worker let go")

    asyncio.run(run())
