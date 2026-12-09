"""A real test-mode worker goes from T1 to T5b as a scripted main tells it (C2 S7e).

The spec's RED against the real thing: `python -m therapy.voice.workers`, a real
`run_bot` in test mode, and real peers, with aiortc playing the browser over
loopback. `test_a_worker_promotes_a_replacement_only_on_mains_word.py`
is the same script on vendor doubles. The fail-promotion seam produces
`promote_failed`, and A stays LIVE with its own peer still connected. Mutation:
restore the retire before the build -> A's peer closes -> RED.

A worker also writes the shared journal, through the capture `__main__` hands it
(C2 §6.7, G2). Mutation: delete `capture=config` -> no journal, no row -> RED.

Container-only: a real worker process, and the pipecat stack.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import uuid
from collections.abc import Iterator
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import pytest
from aiortc import RTCConfiguration, RTCPeerConnection, RTCSessionDescription

from tests.utils.scripted_main import Attempt, ScriptedMain, body_of, scripted_main
from therapy.memory import MemoryStore
from therapy.memory.lease import LeaseClock
from therapy.observability.model import InteractionOperation, Provider
from therapy.voice.lifecycle_seams import LIFECYCLE_FAULT_ENV
from therapy.voice.workers.client import WorkerClient, WorkerUnavailable
from therapy.voice.workers.dispatch_state import Retire, SlotId
from therapy.voice.workers.protocol import ControlEnvelope

pytestmark = [pytest.mark.integration, pytest.mark.needs_container]

#: One real test-mode warm-up, as `test_a_test_mode_server_warms_its_workers.py`.
_WARM_WITHIN_S = 120.0
#: A real build, a real connect and a store transaction, on a loaded host.
_STEP_WITHIN_S = 30.0
_STOP_WITHIN_S = 10.0
#: A slot long over, as every `finalize_start` names one (R16).
_OVER = SlotId(9_000)
_PAGE_A, _PAGE_B, _PAGE_C = "page-a", "page-b", "page-c"
_NOT_INHERITED = (
    "THERAPY_WORKER_WARMUP_FACTORY",
    "THERAPY_INFERENCE_SOCKET",
    "THERAPY_INTERACTION_JOURNAL",
)
_JOURNALING_WARMUP = "tests.suites.integration.worker_journal_fixture:create_warmup"


@dataclass(frozen=True, slots=True)
class _Worker:
    """A spawned worker: its socket, its log, and the boot it was spawned under."""

    process: subprocess.Popen[bytes]
    socket_path: Path
    log_path: Path
    boot_id: str
    data_dir: Path

    def records(self) -> list[dict[str, object]]:
        found: list[dict[str, object]] = []
        for line in self.log_path.read_text(errors="replace").splitlines():
            try:
                record: object = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(record, dict):
                found.append(cast("dict[str, object]", record))
        return found


def _spawned(extra_environment: dict[str, str]) -> Iterator[_Worker]:
    # A short path of its own: a Unix socket's name has a small limit.
    directory = Path(tempfile.mkdtemp(prefix="therapy-worker-", dir="/tmp"))
    data_dir = directory / "data"
    data_dir.mkdir()
    socket_path = directory / "worker.sock"
    log_path = directory / "worker.log"
    boot_id = uuid.uuid4().hex
    environment = (
        {key: value for key, value in os.environ.items() if key not in _NOT_INHERITED}
        | {
            "THERAPY_DATA_DIR": str(data_dir),
            "THERAPY_TEST_MODE": "1",
            "THERAPY_ENVIRONMENT": "test",
            "THERAPY_VOICE_WORKERS": "1",
            "THERAPY_INTERACTION_BACKEND": "journal",
            "THERAPY_OTEL_ENABLED": "0",
            "THERAPY_RECONNECT_GRACE_SECS": "0.05",
            "PYTHONUNBUFFERED": "1",
            LIFECYCLE_FAULT_ENV: "1",
        }
        | extra_environment
    )
    # Before the worker opens it: main runs the migration, once (C2 §6.1).
    MemoryStore(data_dir)
    with log_path.open("wb") as log:
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "therapy.voice.workers",
                "--index",
                "1",
                "--socket",
                str(socket_path),
                "--boot-id",
                boot_id,
            ],
            env=environment,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    try:
        yield _Worker(process, socket_path, log_path, boot_id, data_dir)
    finally:
        process.terminate()
        try:
            process.wait(_STOP_WITHIN_S)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        shutil.rmtree(directory, ignore_errors=True)


@pytest.fixture
def worker() -> Iterator[_Worker]:
    yield from _spawned({})


@pytest.fixture
def journaling_worker() -> Iterator[_Worker]:
    yield from _spawned({"THERAPY_WORKER_WARMUP_FACTORY": _JOURNALING_WARMUP})


def _named(
    records: list[dict[str, object]], event_name: str
) -> list[dict[str, object]]:
    return [record for record in records if record.get("event.name") == event_name]


def _retirements(worker: _Worker) -> list[dict[str, object]]:
    return _named(worker.records(), "voice.retirement")


async def _warm_envelope(worker: _Worker) -> ControlEnvelope:
    """Hello until warm, as the supervisor does; the incarnation it answers under."""

    async def warm() -> ControlEnvelope:
        while True:
            client = WorkerClient(worker.socket_path, worker_count=1)
            try:
                hello = await client.hello(deadline_s=5.0)
            except WorkerUnavailable:
                hello = {}
            finally:
                await client.close()
            if hello.get("warm") is True:
                return ControlEnvelope(
                    boot_id=worker.boot_id,
                    worker_index=1,
                    incarnation=cast(str, hello["incarnation"]),
                )
            await asyncio.sleep(0.1)

    return await asyncio.wait_for(warm(), _WARM_WITHIN_S)


class _Browser:
    """aiortc as the page: one peer per offer, kept so a test can read its state."""

    def __init__(self) -> None:
        self._peers: list[RTCPeerConnection] = []

    async def offer(self) -> tuple[RTCPeerConnection, str]:
        peer = RTCPeerConnection(RTCConfiguration(iceServers=[]))
        self._peers.append(peer)
        peer.addTransceiver("audio", direction="sendrecv")
        peer.addTransceiver("video", direction="sendrecv")
        peer.createDataChannel("chat")
        await peer.setLocalDescription(await peer.createOffer())
        return peer, peer.localDescription.sdp

    async def close(self) -> None:
        await asyncio.gather(*(peer.close() for peer in self._peers))


async def _connected(
    main: ScriptedMain, browser: _Browser, *, page: str, session: str
) -> tuple[RTCPeerConnection, Attempt]:
    """T1, T2, and the browser taking the answer, so its transport connects."""
    peer, sdp = await browser.offer()
    attempt = await main.answered(sdp, page=page, session=session)
    await peer.setRemoteDescription(RTCSessionDescription(attempt.sdp, "answer"))
    return peer, attempt


def test_a_test_mode_worker_runs_t1_to_t5b_and_a_failed_promotion_leaves_a_live(
    worker: _Worker,
) -> None:
    store = MemoryStore(worker.data_dir)
    session = store.create_session()
    leases = LeaseClock(store.next_boot_epoch())
    # One read: a record renamed or not reaching the log fails, and cannot pass as
    # absent. Taken while main's stream is still open: past it, the worker retires A
    # for main's loss, which is not on its own account.
    records: list[dict[str, object]] = []

    async def scenario() -> tuple[str, str, str, str, object, int]:
        envelope = await _warm_envelope(worker)
        browser = _Browser()
        try:
            async with scripted_main(
                worker.socket_path, envelope, within_s=_STEP_WITHIN_S
            ) as main:
                a_peer, a = await _connected(
                    main, browser, page=_PAGE_A, session=session
                )
                assert await main.live(a, leases.mint()) == ()

                main.send(
                    "test_seam",
                    name="fail_promotion",
                    op="arm",
                    params={"client_id": _PAGE_B, "deadline": 60},
                )
                await main.receive("accepted")
                _, b = await _connected(main, browser, page=_PAGE_B, session=session)
                await main.granted(b)
                failed = await main.receive("promote_failed", "built")
                assert failed.header["type"] == "promote_failed", failed.header
                assert body_of(failed)["error_type"] == "VoiceUnavailable"
                # The worker's own record, at this moment: a closed peer takes the
                # browser's end a while to notice, so that end alone proves little.
                assert _retirements(worker) == [], "A was retired for a failed B"
                state_after_failure = await main.state_of(a)
                peer_after_failure = a_peer.connectionState
                main.state.promote_failed(b.slot, g=cast(int, body_of(failed)["g"]))

                _, c = await _connected(main, browser, page=_PAGE_C, session=session)
                lease_g = leases.mint()
                (retire,) = await main.live(c, lease_g)
                records.extend(worker.records())
                return (
                    a.pc_id,
                    state_after_failure,
                    peer_after_failure,
                    # B's failure and C's commit are both over: a close they caused
                    # has reached the browser, as it may not have by `promote_failed`.
                    a_peer.connectionState,
                    retire,
                    lease_g,
                )
        finally:
            await browser.close()

    a_id, state, peer, peer_at_the_end, retire, lease_g = asyncio.run(scenario())

    retirements = _named(records, "voice.retirement")
    promoted = [
        record.get("pc_id")
        for record in _named(records, "voice.peer_promotion")
        if record.get("operation") == "promoted"
    ]
    print(
        f"[t5b] state={state} peer={peer} at_the_end={peer_at_the_end} "
        f"retire={retire} retired={retirements} promoted={promoted}"
    )
    assert (state, peer) == ("LIVE", "connected"), "A did not survive the failed B"
    assert peer_at_the_end == "connected", "A's peer closed behind its LIVE state"
    assert a_id in promoted, "this log cannot show what the worker did"
    assert isinstance(retire, Retire)
    assert retire.cause == "same_session"
    assert retirements == [], "the worker retired A on its own account"
    assert store.session_lease(session) == lease_g, "not main's lease"


def test_a_real_workers_attempts_name_the_incarnation_that_wrote_them(
    journaling_worker: _Worker,
) -> None:
    """G2, T14: main closes a dead worker's by this. Mutation: the service does not pass
    its incarnation -> the row names nobody -> main can close nothing -> RED."""
    worker = journaling_worker
    envelope = asyncio.run(_warm_envelope(worker))

    journal = worker.data_dir / "interaction-journal.sqlite3"
    with closing(sqlite3.connect(f"file:{journal}?mode=ro", uri=True)) as database:
        rows = database.execute("SELECT incarnation FROM interactions").fetchall()

    print(f"[journal] incarnation={envelope.incarnation} rows={rows}")
    assert rows == [(envelope.incarnation,)]


def test_a_terminated_worker_lets_its_conversations_finalizer_finish(
    worker: _Worker,
) -> None:
    """F8: the only drainer of a worker's finalizers, on the TERM a recycle and a
    shutdown send. A session left open is repaid at the next boot, so nothing else
    shows this. Mutation: no drain in `WorkerHost.close` -> the process exits with the
    session open; no SIGTERM handler -> it is killed where it stands -> RED.

    The pass is main's word (S7g), under the store's lease (R17). A resume B of the
    session is building in the worker and never committed, so the pass stands aside
    for it (LD20) and is still running at the TERM, whose close ends B. Window (G-17): the
    TERM to the worker's exit, `_STOP_WITHIN_S`, around the drain's own bound.
    """
    store = MemoryStore(worker.data_dir)
    session = store.create_session()
    store.add_turn(session, "user", "text", "en", "something worth keeping")

    async def scenario() -> tuple[str, int]:
        envelope = await _warm_envelope(worker)
        browser = _Browser()
        try:
            async with scripted_main(
                worker.socket_path, envelope, within_s=_STEP_WITHIN_S
            ) as main:
                _, b = await _connected(main, browser, page=_PAGE_B, session=session)
                await main.granted(b)
                await main.receive("session_bound", slot=b.slot)
                main.send(
                    "finalize_start",
                    slot=str(_OVER),
                    expect_v=0,
                    session_id=session,
                    lease_g=store.session_lease(session),
                )
                started = await main.receive("accepted", "error", slot=_OVER)
                worker.process.terminate()
                exit_code = await asyncio.to_thread(worker.process.wait, _STOP_WITHIN_S)
                return cast(str, started.header["type"]), exit_code
        finally:
            await browser.close()

    started, exit_code = asyncio.run(scenario())

    stored = store.session(session)
    print(f"[drain] finalize_start={started} exit={exit_code} session={stored}")
    assert started == "accepted", "the worker never ran main's pass"
    assert exit_code == 0, "TERM ended this worker where it stood"
    assert stored is not None
    assert stored["ended_at"] is not None, "the finalizer was cut off by the exit"


def test_a_real_worker_writes_its_attempts_to_the_shared_journal(
    journaling_worker: _Worker,
) -> None:
    worker = journaling_worker
    asyncio.run(_warm_envelope(worker))

    journal = worker.data_dir / "interaction-journal.sqlite3"
    rows: list[tuple[str, str, str]] = []
    if journal.exists():
        with closing(sqlite3.connect(f"file:{journal}?mode=ro", uri=True)) as database:
            rows = database.execute(
                "SELECT operation, provider, status FROM interactions"
            ).fetchall()

    print(f"[journal] rows={rows}")
    assert rows == [
        (InteractionOperation.REPLY.value, Provider.OLLAMA.value, "started")
    ], "a worker's journal took nothing"
