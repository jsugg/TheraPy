"""A real pool under the real dispatcher: processes that die, and what main makes of it.

`hosted_workers` joins main to its workers in one process, so a death there is a call
to `worker_gone`. Here the pool is the supervisor main runs, each worker is a spawned
test-mode process with a real `run_bot`, aiortc plays the browser over loopback, and a
death is a SIGKILL. Nothing here loads a model.

Each test names the mutation that reds it. Container-half: real workers and pipecat.
"""

from __future__ import annotations

import asyncio
import json
import os
import signal
import time
import uuid
from collections.abc import AsyncGenerator, Callable, Iterator
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
from itertools import count
from pathlib import Path
from typing import Final, cast

import httpx
import pytest
from aiortc import RTCPeerConnection, RTCSessionDescription
from fastapi import FastAPI

from tests.suites.integration.test_a_test_mode_worker_takes_a_scripted_main_through_promotion import (
    _Browser,  # pyright: ignore[reportPrivateUsage]
)
from tests.utils.hosted_session import NoFinalizer
from therapy.inference.supervisor import LivenessSettings
from therapy.memory import MemoryStore
from therapy.memory.lease import LeaseClock
from therapy.server import lifecycle_fault
from therapy.voice import attention
from therapy.voice.contracts import (
    OfferOrderingToken,
    SessionTarget,
    WebRTCAnswer,
    WebRTCOffer,
)
from therapy.voice.fence import DEFAULT_ACCOUNT_ID
from therapy.voice.lifecycle_seams import LIFECYCLE_FAULT_ENV
from therapy.voice.push import PushLedger
from therapy.voice.workers import recovery as recovery_module
from therapy.voice.workers import supervisor as supervisor_module
from therapy.voice.workers.dispatch_state import AccountId, PcId, Slot
from therapy.voice.workers.dispatcher import WorkerDispatcher
from therapy.voice.workers.settings import VOICE_WORKERS_ENV
from therapy.voice.workers.supervisor import WorkerPoolSupervisor

pytestmark = [pytest.mark.integration, pytest.mark.needs_container]

#: One real test-mode warm-up per worker, on a loaded host.
_WARM_WITHIN_S: Final = 120.0
#: A real build, a real connect and a store transaction.
_STEP_WITHIN_S: Final = 30.0
#: Spec S7f, T14: a claim is another claimant's within this of the kill.
_RELEASED_WITHIN_S: Final = 1.0
_POLL_S: Final = 0.01
_LIVENESS: Final = LivenessSettings(interval_s=0.5, deadline_s=5.0, misses=3)


async def _until(
    condition: Callable[[], object], what: str, *, within_s: float = _STEP_WITHIN_S
) -> None:
    deadline = time.monotonic() + within_s
    while not condition():
        assert time.monotonic() < deadline, f"never saw, in {within_s} s: {what}"
        await asyncio.sleep(_POLL_S)


@dataclass(eq=False, slots=True)
class _Main:
    """Main's half: the pool it supervises, its dispatcher, and the page's peers."""

    pool: WorkerPoolSupervisor
    dispatcher: WorkerDispatcher
    store: MemoryStore
    released: list[str]
    browser: _Browser
    sequence: Iterator[int] = field(default_factory=count)

    def slot_of(self, pc_id: str) -> Slot | None:
        state = self.dispatcher._state  # pyright: ignore[reportPrivateUsage]
        route = state.route(AccountId(DEFAULT_ACCOUNT_ID), PcId(pc_id))
        return None if route is None else state.slot(route.slot)

    def hosted_at(self, index: int) -> bool:
        return any(lane.index == index for lane in self.dispatcher.host_lanes())

    async def offered(
        self,
        *,
        page: str = "page",
        session: str | None = None,
        capability: object | None = None,
    ) -> tuple[RTCPeerConnection, WebRTCAnswer]:
        """T1, T2, and the browser taking the answer, so its transport connects."""
        peer, sdp = await self.browser.offer()
        answer = await self.dispatcher.negotiate(
            WebRTCOffer(sdp=sdp, type="offer"),
            SessionTarget(
                session_id=session,
                new_session=session is None,
                materialization_capability=capability,
            ),
            OfferOrderingToken(page, next(self.sequence)),
        )
        await peer.setRemoteDescription(RTCSessionDescription(answer.sdp, "answer"))
        return peer, answer

    async def live(
        self,
        *,
        page: str = "page",
        session: str | None = None,
        capability: object | None = None,
    ) -> tuple[RTCPeerConnection, WebRTCAnswer]:
        peer, answer = await self.offered(
            page=page, session=session, capability=capability
        )
        await self.until_live(answer)
        return peer, answer

    async def until_live(self, answer: WebRTCAnswer) -> None:
        def is_live() -> bool:
            slot = self.slot_of(answer.pc_id)
            return slot is not None and slot.state.value == "live"

        await _until(is_live, f"{answer.pc_id} went live")


def _no_push(session_id: str) -> int:
    del session_id
    return 0


def _no_attempts(incarnation: str) -> int:
    del incarnation
    return 0


@pytest.fixture(autouse=True)
def nothing_left_connecting() -> Iterator[None]:
    yield
    attention.the_owner_is_connected()


@asynccontextmanager
async def _main_over_real_workers(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch, *, workers: int
) -> AsyncGenerator[_Main]:
    for name in ("THERAPY_WORKER_WARMUP_FACTORY", "THERAPY_INFERENCE_SOCKET"):
        monkeypatch.delenv(name, raising=False)
    for name, value in {
        "THERAPY_TEST_MODE": "1",
        "THERAPY_ENVIRONMENT": "test",
        "THERAPY_INTERACTION_BACKEND": "journal",
        "THERAPY_OTEL_ENABLED": "0",
        VOICE_WORKERS_ENV: str(workers),
        LIFECYCLE_FAULT_ENV: "1",
    }.items():
        monkeypatch.setenv(name, value)
    # Before any worker opens it: main runs the migration, once (C2 §6.1).
    store = MemoryStore(data_dir)
    released: list[str] = []

    def release(pc_id: str) -> tuple[str, ...]:
        released.append(pc_id)
        return store.release_voice_intake_claims_with_ids(pc_id)

    dispatcher = WorkerDispatcher(
        worker_count=workers,
        leases=LeaseClock(store.next_boot_epoch()),
        ledger=PushLedger(_no_push),
        resume_grace_s=5.0,
        release_claims=release,
        owes_work=store.session_owes_voice_work,
        owing_sessions=store.sessions_owing_voice_work,
        close_attempts=_no_attempts,
        finalizer=NoFinalizer(),
    )
    pool = WorkerPoolSupervisor(
        worker_count=workers,
        state_changed=lambda _state: None,
        liveness=_LIVENESS,
        warm_timeout_s=_WARM_WITHIN_S,
    )
    pool.observe(dispatcher)
    running = asyncio.create_task(pool.run())
    browser = _Browser()
    try:
        await asyncio.wait_for(pool.wait_warm(), _WARM_WITHIN_S)
        await _until(
            lambda: len(dispatcher.host_lanes()) == workers, "the workers attached"
        )
        yield _Main(pool, dispatcher, store, released, browser)
    finally:
        await browser.close()
        await dispatcher.close()
        await pool.stop()
        running.cancel()
        with suppress(asyncio.CancelledError):
            await running


def test_a_killed_workers_claims_go_at_once_and_its_successor_takes_the_next_offer(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """T14, F3: a real SIGKILL, a real second incarnation on its index, a real offer
    landing on it. Mutation: no prefix release -> the 300 s lease -> RED; a death bars
    its index -> the successor is never attached, with `/ready` ready -> RED."""
    timeline: list[tuple[str, dict[str, object]]] = []

    def observing(emit: Callable[..., None]) -> Callable[..., None]:
        def observe(name: str, **fields: object) -> None:
            emit(name, **fields)
            if name == "worker.process_exited" or fields.get("operation") == "death_release":
                timeline.append((name, fields))

        return observe

    for module in (recovery_module, supervisor_module):
        monkeypatch.setattr(module, "emit_event", observing(module.emit_event))

    async def run() -> None:
        async with _main_over_real_workers(data_dir, monkeypatch, workers=1) as main:
            session = main.store.create_session()
            _, a = await main.offered(session=session)
            # Before the pipeline's own scheduler runs, which would finish the turn.
            intake = str(uuid.uuid4())
            main.store.accept_voice_intake(session, intake, b"\0\0" * 1600, 16_000)
            claimant = f"{a.pc_id}:{uuid.uuid4().hex}"
            assert main.store.claim_pending_voice_intakes(session, claimant=claimant)
            assert not main.store.claim_pending_voice_intakes(session, claimant="other")
            await main.until_live(a)
            (victim,) = main.pool.workers
            assert victim.pid is not None

            killed_at = time.monotonic()
            os.kill(victim.pid, signal.SIGKILL)
            await _until(
                lambda: main.store.claim_pending_voice_intakes(
                    session, claimant="other"
                ),
                "another claimant took the turn",
                within_s=_RELEASED_WITHIN_S,
            )
            elapsed = time.monotonic() - killed_at
            print(f"[t14] released_in={elapsed:.3f}s released={main.released}")
            assert main.slot_of(a.pc_id) is None
            assert main.released == [a.pc_id]
            await _until(
                lambda: len(timeline) >= 2,
                "the worker exit and claim release were both reported",
                within_s=killed_at + _RELEASED_WITHIN_S - time.monotonic(),
            )
            assert [name for name, _fields in timeline] == ["worker.process_exited", "voice.recovery"]
            assert (
                timeline[0][1]["pid"], timeline[0][1]["incarnation"], timeline[0][1]["outcome"]
            ) == (victim.pid, victim.incarnation, "killed")
            assert (timeline[1][1]["pc_id"], timeline[1][1]["turn_ids"]) == (a.pc_id, (intake,))

            await _until(
                lambda: (
                    main.pool.workers[0].warm
                    and main.pool.workers[0].incarnation
                    not in (None, victim.incarnation)
                    and main.hosted_at(1)
                ),
                "a second incarnation attached to its index",
                within_s=_WARM_WITHIN_S,
            )
            _, b = await main.live(session=session)
            slot = main.slot_of(b.pc_id)
            assert slot is not None
            assert slot.incarnation == main.pool.workers[0].incarnation

    asyncio.run(run())


def test_a_session_with_no_row_is_resumed_in_another_worker_after_its_own_dies(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F7, G3: the real case, where rule 2 has no worker left and the one it lands on
    holds no lineage. Mutation: `materialization_authority` hands back only what this
    process already holds -> the worker drops main's grant, `run_bot` refuses -> RED."""

    async def run() -> None:
        async with _main_over_real_workers(data_dir, monkeypatch, workers=2) as main:
            _, a = await main.live()
            first = main.slot_of(a.pc_id)
            assert first is not None
            await _until(
                lambda: cast(Slot, main.slot_of(a.pc_id)).session is not None,
                "the worker named the session",
            )
            session = cast(str, cast(Slot, main.slot_of(a.pc_id)).session)
            assert not main.store.has_session(session)
            victim = main.pool.workers[first.worker - 1]
            assert victim.pid is not None
            os.kill(victim.pid, signal.SIGKILL)
            await _until(lambda: main.slot_of(a.pc_id) is None, "T14 ended A's slot")

            lease = main.dispatcher.ephemeral_session(session)
            assert lease is not None, "main forgot a session still inside its grace"
            _, resumed = await main.live(session=session, capability=lease)
            slot = main.slot_of(resumed.pc_id)
            assert slot is not None
            assert slot.worker != first.worker
            assert slot.session == session

    asyncio.run(run())


def test_the_fault_route_arms_a_seam_where_the_hooks_run(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F9: main's registry answers the route either way, and only a worker's seam can
    fail a promotion. Mutation: `_in_the_workers` returns `()` -> B goes live -> RED."""
    page = "page-b"

    async def run() -> None:
        async with _main_over_real_workers(data_dir, monkeypatch, workers=1) as main:
            app = FastAPI()
            assert lifecycle_fault.install(app, lambda: main.dispatcher)
            transport = httpx.ASGITransport(app=app)
            try:
                async with httpx.AsyncClient(
                    transport=transport, base_url="http://main"
                ) as client:
                    armed = await client.post(
                        lifecycle_fault.LIFECYCLE_SEAM_PATH,
                        content=json.dumps(
                            {"name": "fail_promotion", "op": "arm", "client_id": page}
                        ),
                        headers={"Content-Type": "application/json"},
                    )
                    assert armed.status_code == 200, armed.text
                _, b = await main.offered(page=page)
                await _until(lambda: main.slot_of(b.pc_id) is None, "B's build failed")
                assert main.dispatcher.host_lanes()[0].lanes.quiescent
            finally:
                lifecycle_fault.uninstall(app)

    asyncio.run(run())
