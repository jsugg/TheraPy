"""A worker whose main is gone ends its work unwritten and exits within 2 s (C2 §3).

Main's control stream is the worker's only line to whoever decides for it: a killed
main's end of that stream goes with its process, and the worker reads EOF. Every
fence goes off first, so nothing a conversation or a closing does lands anywhere,
then its peers close, then it exits. A session left open is main's to repay at its
next boot (catch-up), never a dead main's worker's to close.

The real `python -m therapy.voice.workers` in test mode, a scripted main over a real
socket, aiortc as the browser. The worker is spawned by the test, not by main, so
the kernel's parent-death signal (`supervision.die_with_parent`) cannot end it in
EOF's place: what ends it here is EOF alone. Main's end of the stream goes as a
killed process's does, by an abort of its transport.

The durable write the worker must not make is the one F8 shows it makes on TERM
(`test_a_test_mode_worker_takes_a_scripted_main_through_promotion.py`, the drained
finalizer): main's `finalize_start` pass, standing aside for a resume B still
building (LD20), which would close the session once B ends.

**Observation window (G-17).** From the abort to the process's exit, waited for up to
`_OBSERVED_S` so a slow exit is measured rather than cut; the bound is `_EXIT_WITHIN_S`.
The store is read after the exit, when nothing of the worker can write any more.

A change of parent is main gone too (§3), and the only sign of it a worker still warming
has: main opens no stream to a worker before it is warm. That one is spawned by a parent
the test spawns and then ends, with no parent pid passed, so no parent-death signal is
armed even on Linux: what ends it is its own watch on its parent.

Two more run in this process, over real sockets: the hard exit is armed only for a main
that is gone, and a closing a worker runs stops when main's stream ends, where no
interpreter shutdown can end it in the fence's place.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import signal
import sqlite3
import subprocess
import sys
import tempfile
import time
import uuid
from collections.abc import Callable, Generator, Iterator
from contextlib import closing, contextmanager, suppress
from pathlib import Path
from typing import Final, cast

import pytest

from tests.suites.integration.test_a_test_mode_worker_takes_a_scripted_main_through_promotion import (
    _OVER,  # pyright: ignore[reportPrivateUsage]
    _PAGE_B,  # pyright: ignore[reportPrivateUsage]
    _STEP_WITHIN_S,  # pyright: ignore[reportPrivateUsage]
    _Browser,  # pyright: ignore[reportPrivateUsage]
    _connected,  # pyright: ignore[reportPrivateUsage]
    _spawned,  # pyright: ignore[reportPrivateUsage]
    _warm_envelope,  # pyright: ignore[reportPrivateUsage]
    _Worker,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.integration.test_main_decides_when_a_session_closes_and_who_closes_it import (
    _a_stored_session,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.integration.test_pipecat_runtime import FakePeerEmits
from tests.suites.integration.worker_teardown_fixture import TEARDOWN_FIFO_ENV
from tests.utils.hosted_workers import (
    WITHIN_S,
    HostedWorker,
    Rig,
    hosted_workers,
    state_of,
    until,
)
from tests.utils.scripted_main import body_of, scripted_main
from therapy import write_fence
from therapy.inference.protocol import Frame
from therapy.knowledge.research import ResearchKB
from therapy.knowledge.schema import TOMBSTONE_KEY_FILE, load_or_create_tombstone_key
from therapy.knowledge.user_model import UserModel
from therapy.memory import MemoryStore
from therapy.memory import store as store_module
from therapy.memory.finalizer import session_finalizing
from therapy.voice import live
from therapy.voice.fence import DEFAULT_ACCOUNT_ID
from therapy.voice.lifecycle_seams import LIFECYCLE_FAULT_ENV
from therapy.voice.workers.client import (
    Intent,
    WorkerClient,
    WorkerControl,
    WorkerUnavailable,
)
from therapy.voice.workers.dispatch_state import (
    AccountId,
    Incarnation,
    SessionId,
    SlotAddress,
    WorkerIndex,
)
from therapy.voice.workers.host import WorkerHost
from therapy.voice.workers.protocol import ControlEnvelope
from therapy.voice.workers.service import (
    MAIN_LOST_EVENT,
    WARMUP_FACTORY_ENV,
    CommandExecutor,
    WorkerService,
)
from therapy.voice.workers.supervisor import PARENT_PID_ENV
from therapy.write_fence import DurableWritesRevoked, FencedConnection

pytestmark = [pytest.mark.integration, pytest.mark.needs_container]

#: Spec C2 §3, Restart: from main's end of the stream to the worker's exit.
_EXIT_WITHIN_S: Final = 2.0
#: How long the exit is waited for, so a late one is measured, not cut off.
_OBSERVED_S: Final = 10.0
#: The worker's parent: spawns it in a session of its own, says its pid, and exits
#: when its stdin closes.
_PARENT: Final = """
import subprocess, sys
with open(sys.argv[1], "wb") as log:
    child = subprocess.Popen(
        sys.argv[2:], stdout=log, stderr=subprocess.STDOUT, start_new_session=True
    )
print(child.pid, flush=True)
sys.stdin.read()
"""
#: A real worker's start and stand-in warm-up, on a loaded host.
_STARTED_WITHIN_S: Final = 60.0


@pytest.fixture
def worker() -> Iterator[_Worker]:
    yield from _spawned({})


def _exited_within(process: subprocess.Popen[bytes], within_s: float) -> int | None:
    try:
        return process.wait(within_s)
    except subprocess.TimeoutExpired:
        return None


def _observed_exit(
    process: subprocess.Popen[bytes], within_s: float,
) -> tuple[int | None, float]:
    code = _exited_within(process, within_s)
    return code, time.monotonic()


def test_a_worker_whose_main_is_gone_ends_its_work_unwritten_and_exits(
    worker: _Worker,
) -> None:
    """RED at HEAD: EOF is read and nothing else happens, so the worker runs on. Mutation:
    a worker ignores EOF -> it outlives main -> RED; the finalizers go on -> the closing
    lands after main is gone -> RED."""
    store = MemoryStore(worker.data_dir)
    session = store.create_session()
    store.add_turn(session, "user", "text", "en", "something worth keeping")

    async def scenario() -> tuple[str, object, int | None, float]:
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
                # The pass reads its lease and stands aside: it has written nothing.
                before = store.session(session)
                gone_at = time.monotonic()
                main.writer.transport.abort()
                exit_code = await asyncio.to_thread(
                    _exited_within, worker.process, _OBSERVED_S
                )
                return (
                    cast(str, started.header["type"]),
                    before,
                    exit_code,
                    time.monotonic() - gone_at,
                )
        finally:
            await browser.close()

    started, before, exit_code, exited_in = asyncio.run(scenario())

    stored = store.session(session)
    print(
        f"[main_gone] finalize_start={started} exit={exit_code} "
        f"exited_in={exited_in:.3f}s red_above={_EXIT_WITHIN_S}s "
        f"before={before} after={stored}"
    )
    assert started == "accepted", "the worker never took main's pass"
    assert exit_code is not None, f"the worker outlived main by {_OBSERVED_S} s"
    assert exited_in < _EXIT_WITHIN_S, "the worker outlived main by more than 2 s"
    assert exit_code == 0, "the worker died rather than exited"
    assert stored is not None
    assert stored["ended_at"] is None, "the worker closed a session after main was gone"
    assert stored == before, "the worker wrote to the session after main was gone"


@pytest.fixture
def held_in_teardown(tmp_path: Path) -> Iterator[tuple[_Worker, int]]:
    """A worker whose interpreter's teardown waits on a FIFO, and what lets it go."""
    fifo = tmp_path / "teardown"
    os.mkfifo(fifo)
    # Both ends: neither this open nor the worker's waits for the other.
    letting_go = os.open(fifo, os.O_RDWR)
    try:
        for spawned in _spawned(
            {
                WARMUP_FACTORY_ENV: (
                    "tests.suites.integration.worker_teardown_fixture:create_warmup"
                ),
                TEARDOWN_FIFO_ENV: str(fifo),
            }
        ):
            yield spawned, letting_go
    finally:
        os.close(letting_go)


def test_a_worker_held_in_its_interpreters_teardown_still_exits_by_the_bound(
    held_in_teardown: tuple[_Worker, int],
) -> None:
    """C2 §3: the bound holds whatever the interpreter's own teardown costs. That
    teardown stops daemon threads, the hard exit's timer among them, then frees every
    module with nothing to bound it: 3.7 s on a starved host. Here it is held outright
    and let go only once the bound has passed. RED at HEAD: a worker whose main is gone
    returns into it and stays. Mutation: it returns into the teardown -> RED.

    **Observation window (G-17).** From the end of main's stream to the process's exit,
    waited for up to `_EXIT_WITHIN_S`, then, the teardown let go, up to `_OBSERVED_S`."""
    worker, letting_go = held_in_teardown

    async def scenario() -> tuple[int | None, float, bool]:
        envelope = await _warm_envelope(worker)
        control = WorkerControl(worker.socket_path, envelope=envelope, worker_count=1)
        await control.connect()
        control.notify(
            "arbitration_state",
            account_id=None,
            body={"owner_waiting": False, "foreground_holds": [], "generation": 0},
        )
        # Answered once its prefix ran: from here the stream is main's.
        await asyncio.wait_for(control.submit(Intent("resync", None, {})), WITHIN_S)
        gone_at = time.monotonic()
        await control.close()
        exit_code = await asyncio.to_thread(
            _exited_within, worker.process, _EXIT_WITHIN_S
        )
        held = exit_code is None
        if held:
            os.write(letting_go, b"x")
            exit_code = await asyncio.to_thread(
                _exited_within, worker.process, _OBSERVED_S
            )
        return exit_code, time.monotonic() - gone_at, held

    exit_code, exited_in, held = asyncio.run(scenario())

    print(
        f"[teardown_held] exit={exit_code} exited_in={exited_in:.3f}s "
        f"red_above={_EXIT_WITHIN_S}s held_in_teardown={held}"
    )
    assert exit_code is not None, f"the worker outlived main by {_OBSERVED_S} s"
    assert exited_in < _EXIT_WITHIN_S, "the worker outlived main by more than 2 s"
    assert exit_code == 0, "the worker died rather than exited"


def _running(pid: int) -> bool:
    """Whether `pid` still names a live process: one that ended reads as a zombie."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="ascii")
    except OSError:
        return False
    return stat[stat.rindex(")") + 2] != "Z"


def _is_ours(pid: int, socket_path: Path) -> bool:
    """`pid` is still the worker this test spawned: its command line names our socket."""
    try:
        command = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return False
    return str(socket_path).encode() in command.split(b"\0")


async def _gone_within(pid: int, within_s: float) -> float | None:
    """How long `pid` took to end, polled; None if it outlived `within_s`."""
    started = time.monotonic()
    while _running(pid):
        if time.monotonic() - started >= within_s:
            return None
        await asyncio.sleep(0.005)
    return time.monotonic() - started


def _main_lost_outcomes(log_path: Path) -> list[object]:
    """Each `worker.main_lost` outcome the worker logged, in order."""
    outcomes: list[object] = []
    for line in log_path.read_text(errors="replace").splitlines():
        try:
            record: object = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(record, dict):
            fields = cast("dict[str, object]", record)
            if fields.get("event.name") == MAIN_LOST_EVENT:
                outcomes.append(fields.get("outcome"))
    return outcomes


async def _warming(socket_path: Path, pid: int) -> dict[str, object]:
    """The worker's hello once it answers: alive, and not warm yet."""

    async def answered() -> dict[str, object]:
        while True:
            client = WorkerClient(socket_path, worker_count=1)
            try:
                return await client.hello(deadline_s=2.0)
            except WorkerUnavailable:
                await asyncio.sleep(0.05)
            finally:
                await client.close()

    hello = await asyncio.wait_for(answered(), _STARTED_WITHIN_S)
    assert hello["pid"] == pid, "another process answered on the worker's socket"
    return hello


def test_a_warming_worker_whose_parent_is_gone_exits_with_no_stream_to_read() -> None:
    """C2 §3: a change of parent is main gone. The worker is held in its warm-up, so main
    has no stream to it and its EOF can never come. RED at HEAD: nothing watches the
    parent, so the worker warms on alone. Mutation: no watch on the parent -> RED."""
    directory = Path(tempfile.mkdtemp(prefix="therapy-orphan-", dir="/tmp"))
    data_dir = directory / "data"
    data_dir.mkdir()
    socket_path = directory / "worker.sock"
    log_path = directory / "worker.log"
    MemoryStore(data_dir)
    environment = {
        key: value
        for key, value in os.environ.items()
        if key not in ("THERAPY_INFERENCE_SOCKET", PARENT_PID_ENV)
    } | {
        "THERAPY_DATA_DIR": str(data_dir),
        "THERAPY_TEST_MODE": "1",
        "THERAPY_ENVIRONMENT": "test",
        "THERAPY_VOICE_WORKERS": "1",
        "THERAPY_INTERACTION_BACKEND": "journal",
        "THERAPY_OTEL_ENABLED": "0",
        "PYTHONUNBUFFERED": "1",
        "THERAPY_WORKER_WARMUP_FACTORY": (
            "tests.suites.integration.worker_warmup_fixture:create_warmup"
        ),
        "THERAPY_WORKER_FIXTURE_HOLD_INDEX": "1",
        # Never created: the warm-up holds until its own limit.
        "THERAPY_WORKER_FIXTURE_RELEASE_PATH": str(directory / "release"),
    }
    parent = subprocess.Popen(
        [
            sys.executable,
            "-c",
            _PARENT,
            str(log_path),
            sys.executable,
            "-m",
            "therapy.voice.workers",
            "--index",
            "1",
            "--socket",
            str(socket_path),
            "--boot-id",
            uuid.uuid4().hex,
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        env=environment,
    )
    assert parent.stdin is not None
    assert parent.stdout is not None
    worker_pid = int(parent.stdout.readline())
    try:
        hello = asyncio.run(_warming(socket_path, worker_pid))
        parent.stdin.close()
        parent.wait(_OBSERVED_S)
        exited_in = asyncio.run(_gone_within(worker_pid, _OBSERVED_S))
    finally:
        if _running(worker_pid) and _is_ours(worker_pid, socket_path):
            # It leads a session of its own, as the pool spawns one.
            os.killpg(worker_pid, signal.SIGKILL)
        if parent.poll() is None:
            parent.kill()
            parent.wait()
    lost = _main_lost_outcomes(log_path)
    shutil.rmtree(directory, ignore_errors=True)
    print(
        f"[parent_gone] warm={hello['warm']} exited_in={exited_in} "
        f"red_above={_EXIT_WITHIN_S}s main_lost={lost}"
    )
    assert hello["warm"] is False, "the worker was warm: main could have reached it"
    assert exited_in is not None, f"the worker outlived its parent by {_OBSERVED_S} s"
    assert exited_in < _EXIT_WITHIN_S, "the worker outlived its parent by more than 2 s"
    assert "parent_changed" in lost, "the worker never said its parent was gone"


@pytest.mark.parametrize(("ordered", "armed"), [(True, 0), (False, 1)])
def test_only_a_main_that_is_gone_arms_the_hard_exit(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch, ordered: bool, armed: int
) -> None:
    """C2 §3: the 1.8 s hard exit (`__main__._exit_by_the_bound`) cuts short what a
    worker whose main is gone is still unwinding. After an ordered `shutdown`, the
    stream's end is expected, and the process ends its own way, its capture and
    telemetry closed. RED at HEAD: it is armed after `shutdown` too. Mutation: armed
    whatever ended the stream -> RED."""
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    heard: list[str] = []

    async def scenario() -> str | None:
        directory = Path(tempfile.mkdtemp(prefix="therapy-stop-", dir="/tmp"))
        socket_path = directory / "worker.sock"
        service = WorkerService(
            socket_path,
            index=1,
            worker_count=1,
            boot_id=uuid.uuid4().hex,
            host=WorkerHost,
            main_lost=lambda: heard.append("armed"),
        )
        running = asyncio.create_task(service.run())
        try:
            await _warming(socket_path, os.getpid())
            control = WorkerControl(
                socket_path, envelope=service.executor.envelope, worker_count=1
            )
            await control.connect()
            # Main's word on attach: what makes this stream main's (`_tell`).
            control.notify(
                "arbitration_state",
                account_id=None,
                body={"owner_waiting": False, "foreground_holds": [], "generation": 0},
            )
            answer = None
            if ordered:
                reply = control.submit(Intent("shutdown", None, {}))
                answer = cast(
                    str, (await asyncio.wait_for(reply, WITHIN_S)).header["type"]
                )
            await control.close()
            await asyncio.wait_for(asyncio.shield(running), WITHIN_S)
            return answer
        finally:
            running.cancel()
            with suppress(asyncio.CancelledError):
                await running
            shutil.rmtree(directory, ignore_errors=True)

    answer = asyncio.run(scenario())

    print(f"[hard_exit] ordered={ordered} shutdown={answer} armed={heard}")
    if ordered:
        assert answer == "accepted", "the worker never took main's shutdown"
    assert len(heard) == armed, (
        "the hard exit was armed after an ordered stop"
        if ordered
        else "a main that is gone left no hard exit armed"
    )


def test_a_closing_running_when_mains_stream_ends_writes_nothing_after_it(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C2 §3: every closing main granted stops with main's stream, so a pass standing
    aside for a resume B writes nothing once B goes too. In one process, with nothing
    to cut the pass short but the fence: the S8 survivor (host `25f93306…`) passed only
    because a real worker's interpreter shutdown cancelled the pass first. RED by G-14 at
    HEAD: fencing without cancelling the worker's finalizers -> the pass closes the
    session after main's end -> RED."""
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")

    async def scenario() -> tuple[object, object, bool]:
        async with hosted_workers(data_dir, count=1, grace_s=600.0) as rig:
            session = _a_stored_session(rig.store)
            rig.builds.held = asyncio.Event()
            answer = await rig.offered("b", session=session)
            worker = rig.hosting(answer.pc_id)
            cast(FakePeerEmits, worker.handler.connections[answer.pc_id].pc).connect()

            def starting() -> bool:
                with rig.inside(worker.index):
                    return live.is_active(session)

            await until(
                lambda: state_of(rig, answer.pc_id) == "promoting" and starting(),
                "B building, its start held short of `built`",
            )
            address = SlotAddress(
                AccountId(DEFAULT_ACCOUNT_ID),
                WorkerIndex(worker.index),
                Incarnation(worker.incarnation),
                _OVER,
            )
            lease_g = rig.store.session_lease(session)
            assert rig.dispatcher.finalize_start(address, SessionId(session), lease_g)
            await rig.caught_up()
            assert session_finalizing(session), "the worker never took main's pass"
            before = rig.store.session(session)
            attached = rig.dispatcher._workers[WorkerIndex(worker.index)]  # pyright: ignore[reportPrivateUsage]
            await attached.control.close()
            lost = worker.service._main_lost  # pyright: ignore[reportPrivateUsage]
            await until(lost.is_set, "the worker read main's end")
            # What `WorkerService.run` does next: B's peer closes, so B's start ends.
            with rig.inside(worker.index):
                await asyncio.wait_for(worker.host.abandon(), WITHIN_S)
            await until(lambda: not starting(), "B's start over")
            await until(lambda: not session_finalizing(session), "the pass over")
            return before, rig.store.session(session), lost.is_set()

    before, after, lost = asyncio.run(scenario())

    print(f"[closing_at_eof] main_lost={lost} before={before} after={after}")
    assert after is not None
    assert cast("dict[str, object]", after)["ended_at"] is None, (
        "a closing closed the session after main was gone"
    )
    assert after == before, "a closing wrote to the session after main was gone"


# Sol review of S8: nothing durable after main's end, and the hard exit always exits.


@contextmanager
def _the_store_held(data_dir: Path) -> Generator[None]:
    """Another writer holds the store's write lock, as a commit elsewhere does."""
    holder = sqlite3.connect(data_dir / "therapy-v2.db", isolation_level=None)
    try:
        holder.execute("BEGIN IMMEDIATE")
        yield
    finally:
        holder.execute("ROLLBACK")
        holder.close()


async def _mains_end(rig: Rig, worker: HostedWorker) -> None:
    """Main's end of the stream goes, and the worker reads it."""
    attached = rig.dispatcher._workers[WorkerIndex(worker.index)]  # pyright: ignore[reportPrivateUsage]
    await attached.control.close()
    lost = worker.service._main_lost  # pyright: ignore[reportPrivateUsage]
    await until(lost.is_set, "the worker read main's end")


async def _held_across_mains_end(
    rig: Rig, data_dir: Path, write: Callable[[], object]
) -> BaseException | object:
    """`write` starts in the worker while the store is held, main goes, then the store
    is let go: whatever `write` does now, it does after main's end."""
    worker = rig.workers[1]
    with _the_store_held(data_dir):
        with rig.inside(worker.index):
            started = asyncio.ensure_future(asyncio.to_thread(write))
        await _mains_end(rig, worker)
        assert not started.done(), "the write landed while the store was held"
    (outcome,) = await asyncio.wait_for(
        asyncio.gather(started, return_exceptions=True), WITHIN_S
    )
    return outcome


def test_an_accepted_turns_write_under_way_lands_nowhere_after_mains_end(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C2 §3: no durable write after main is gone, accepted work included and a write
    already under way included. An accepted turn's persistence (`add_turn_once`, as the
    pipeline makes it) waits on the store's write lock when main's stream ends. RED at
    HEAD: the fence lets accepted work through and the write's thread runs on, so the
    turn lands after main is gone. Mutation: no re-check of the fence at the commit ->
    RED."""
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")

    async def scenario() -> tuple[list[str], list[str], object]:
        async with hosted_workers(data_dir, count=1, grace_s=600.0) as rig:
            session = _a_stored_session(rig.store)
            before = [str(turn["text"]) for turn in rig.store.session_turns(session)]
            outcome = await _held_across_mains_end(
                rig,
                data_dir,
                lambda: rig.store.add_turn_once(
                    session,
                    "user",
                    "voice",
                    "en",
                    "words main never heard of",
                    client_turn_id="turn-after-main",
                ),
            )
            after = [str(turn["text"]) for turn in rig.store.session_turns(session)]
            return before, after, outcome

    before, after, outcome = asyncio.run(scenario())

    print(
        f"[turn_at_eof] outcome={type(outcome).__name__} before={before} after={after}"
    )
    assert after == before, "an accepted turn was stored after main was gone"


def test_a_closings_write_under_way_lands_nowhere_after_mains_end(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C2 §3: a closing's `end_session` waits on the store's write lock when main's stream
    ends, and the lock is let go after. Cancelling the pass cannot stop a thread already
    in the store, and its lease is still good. RED at HEAD: the write lands and the
    session closes after main is gone, no longer owed to the next boot's catch-up.
    Mutation: no re-check of the fence at the commit -> RED."""
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")

    async def scenario() -> tuple[object, object, object]:
        async with hosted_workers(data_dir, count=1, grace_s=600.0) as rig:
            session = _a_stored_session(rig.store)
            lease_g = rig.store.session_lease(session)
            before = rig.store.session(session)
            outcome = await _held_across_mains_end(
                rig,
                data_dir,
                lambda: rig.store.end_session(
                    session, "a summary main never asked for", lease_g=lease_g
                ),
            )
            return before, rig.store.session(session), outcome

    before, after, outcome = asyncio.run(scenario())

    print(f"[closing_at_eof] outcome={outcome!r} before={before} after={after}")
    assert after is not None
    assert cast("dict[str, object]", after)["ended_at"] is None, (
        "a closing closed the session after main was gone"
    )
    assert after == before, "a closing wrote to the session after main was gone"


#: A worker whose stdout stops being read once it is told to (one byte on stdin): the
#: pipe is filled to the last byte, so the next log line blocks, as a backpressured
#: stdout does. It says so on stderr.
_STDOUT_STOPS: Final = """
import asyncio, os, sys, threading
from pathlib import Path
from therapy.observability.logging import configure_stdout_json_logging
from therapy.voice.workers.__main__ import _exit_by_the_bound
from therapy.voice.workers.service import WorkerService

configure_stdout_json_logging(level="INFO", service_version="test", environment="test")

def stop_stdout_when_told() -> None:
    sys.stdin.buffer.read(1)
    os.set_blocking(1, False)
    for size in (4096, 1):
        try:
            while True:
                os.write(1, b"x" * size)
        except BlockingIOError:
            pass
    os.set_blocking(1, True)
    sys.stderr.write("stopped\\n")
    sys.stderr.flush()


threading.Thread(target=stop_stdout_when_told, daemon=True).start()
service = WorkerService(
    Path(sys.argv[1]),
    index=1,
    worker_count=1,
    boot_id=sys.argv[2],
    main_lost=_exit_by_the_bound,
)
asyncio.run(service.run())
"""


async def _warm(socket_path: Path, pid: int) -> dict[str, object]:
    """The worker's hello once it says it is warm: nothing of its warm-up logs after."""

    async def warm() -> dict[str, object]:
        while True:
            hello = await _warming(socket_path, pid)
            if hello["warm"] is True:
                return hello
            await asyncio.sleep(0.05)

    return await asyncio.wait_for(warm(), _STARTED_WITHIN_S)


def test_a_worker_whose_stdout_has_stopped_still_exits_by_the_bound() -> None:
    """C2 §3: the hard exit must hold whatever logging does. Stdout stops being read, so
    every log line blocks, and then main's stream ends. RED at HEAD: `_lose_main` logs
    before it arms the exit, so it blocks there and nothing ever exits. Mutation: log
    before arming -> RED; the timer logs before `os._exit` -> RED."""
    directory = Path(tempfile.mkdtemp(prefix="therapy-stdout-", dir="/tmp"))
    socket_path = directory / "worker.sock"
    boot_id = uuid.uuid4().hex
    environment = {
        key: value
        for key, value in os.environ.items()
        if key not in ("THERAPY_INFERENCE_SOCKET", PARENT_PID_ENV)
    } | {
        "THERAPY_DATA_DIR": str(directory / "data"),
        "THERAPY_TEST_MODE": "1",
        "THERAPY_ENVIRONMENT": "test",
        "THERAPY_VOICE_WORKERS": "1",
        "THERAPY_OTEL_ENABLED": "0",
        "PYTHONUNBUFFERED": "1",
        "THERAPY_WORKER_WARMUP_FACTORY": (
            "tests.suites.integration.worker_warmup_fixture:create_warmup"
        ),
    }
    process = subprocess.Popen(
        [sys.executable, "-c", _STDOUT_STOPS, str(socket_path), boot_id],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=environment,
        start_new_session=True,
    )
    assert process.stdin is not None
    assert process.stderr is not None
    stdin, stderr = process.stdin, process.stderr

    async def scenario() -> tuple[int | None, float]:
        hello = await _warm(socket_path, process.pid)
        envelope = ControlEnvelope(boot_id, 1, cast(str, hello["incarnation"]))
        control = WorkerControl(socket_path, envelope=envelope, worker_count=1)
        await control.connect()
        control.notify(
            "arbitration_state",
            account_id=None,
            body={"owner_waiting": False, "foreground_holds": [], "generation": 0},
        )
        # Answered once its prefix ran: from here the stream is main's.
        await asyncio.wait_for(control.submit(Intent("resync", None, {})), WITHIN_S)
        stdin.write(b"x")
        stdin.flush()
        said = await asyncio.wait_for(asyncio.to_thread(stderr.readline), WITHIN_S)
        assert said.strip() == b"stopped", f"stdout never stopped: {said!r}"
        observed_exit = asyncio.create_task(
            asyncio.to_thread(_observed_exit, process, _OBSERVED_S)
        )
        await asyncio.sleep(0)
        gone_at = time.monotonic()
        await control.close()
        exit_code, exited_at = await observed_exit
        return exit_code, exited_at - gone_at

    try:
        exit_code, exited_in = asyncio.run(scenario())
    finally:
        if process.poll() is None:
            # It leads a session of its own, as the pool spawns one.
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        stdin.close()
        stderr.close()
        if process.stdout is not None:
            process.stdout.close()
        shutil.rmtree(directory, ignore_errors=True)

    print(
        f"[stdout_stopped] exit={exit_code} exited_in={exited_in:.3f}s "
        f"red_above={_EXIT_WITHIN_S}s"
    )
    assert exit_code is not None, f"the worker outlived main by {_OBSERVED_S} s"
    assert exited_in < _EXIT_WITHIN_S, "the worker outlived main by more than 2 s"
    assert exit_code == 0, "the worker died rather than exited"


def test_a_shutdown_whose_body_never_finished_still_arms_the_hard_exit(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C2 §3: only a shutdown that finished is an ordered stop. Main says `shutdown`
    while that body waits behind another, then its stream ends. RED at HEAD: receiving
    `shutdown` alone counts as ordered, so a worker still unwinding is left without its
    bound. Mutation: receipt counts as completion -> RED."""
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setenv(LIFECYCLE_FAULT_ENV, "1")
    heard: list[str] = []

    async def scenario() -> None:
        directory = Path(tempfile.mkdtemp(prefix="therapy-stop-", dir="/tmp"))
        socket_path = directory / "worker.sock"
        held = asyncio.Event()

        async def stores_never_open() -> tuple[MemoryStore, UserModel]:
            await held.wait()
            raise AssertionError("the store was never meant to open")

        def host(executor: CommandExecutor) -> WorkerHost:
            return WorkerHost(executor, stores=stores_never_open)

        service = WorkerService(
            socket_path,
            index=1,
            worker_count=1,
            boot_id=uuid.uuid4().hex,
            host=host,
            main_lost=lambda: heard.append("armed"),
        )
        running = asyncio.create_task(service.run())
        try:
            await _warming(socket_path, os.getpid())
            control = WorkerControl(
                socket_path, envelope=service.executor.envelope, worker_count=1
            )
            await control.connect()
            control.notify(
                "arbitration_state",
                account_id=None,
                body={"owner_waiting": False, "foreground_holds": [], "generation": 0},
            )
            # A body that waits for good on the queue `shutdown`'s body joins after it.
            control.submit(
                Intent("test_seam", None, {"name": "x", "op": "digest", "params": {}})
            )
            control.submit(Intent("shutdown", None, {}))
            # Answered by its prefix, after both prefixes above ran.
            await asyncio.wait_for(
                control.submit(
                    Intent("slot_status", DEFAULT_ACCOUNT_ID, {"slot": "1"})
                ),
                WITHIN_S,
            )
            await control.close()
            await asyncio.wait_for(asyncio.shield(running), WITHIN_S)
        finally:
            running.cancel()
            with suppress(asyncio.CancelledError):
                await running
            shutil.rmtree(directory, ignore_errors=True)

    asyncio.run(scenario())

    print(f"[shutdown_unfinished] armed={heard}")
    assert heard == ["armed"], "a shutdown whose body never finished passed for ordered"


def test_a_parent_lost_after_an_ordered_stop_still_arms_the_hard_exit() -> None:
    """C2 §3: an ordered stop arms nothing, but the parent going after it still means
    nobody is left to wait on, so the bound applies from then. RED at HEAD: the first
    loss returns every later one early, so the parent's going arms nothing. Mutation:
    any second loss returns early -> RED."""
    heard: list[str] = []
    service = WorkerService(
        Path("/tmp/therapy-unbound.sock"),
        index=1,
        worker_count=1,
        boot_id=uuid.uuid4().hex,
        main_lost=lambda: heard.append("armed"),
    )
    lose_main = service._lose_main  # pyright: ignore[reportPrivateUsage]
    lose_main("after_shutdown")
    ordered = list(heard)
    lose_main("parent_changed")
    lose_main("parent_changed")

    print(f"[parent_after_stop] ordered={ordered} after={heard}")
    assert ordered == [], "an ordered stop armed the hard exit"
    assert heard == ["armed"], "a parent lost after an ordered stop armed no exit"


def test_a_worker_sends_a_pulse_with_nothing_else_to_say(worker: _Worker) -> None:
    """C2 §3: a frame lost last shows main a gap only when the next one comes, so the
    worker always has a next one: a sequenced `pulse`, on a cadence, on an idle stream.
    RED at HEAD: an idle worker says nothing. Mutation: no pulse -> RED."""

    async def scenario() -> list[tuple[int, float]]:
        envelope = await _warm_envelope(worker)
        async with scripted_main(
            worker.socket_path, envelope, within_s=_STEP_WITHIN_S
        ) as main:
            main.send("slot_status", slot="1")
            await main.receive("slot_state")
            pulses: list[tuple[int, float]] = []
            for _ in range(3):
                try:
                    frame = await asyncio.wait_for(main.receive("pulse"), _OBSERVED_S)
                except TimeoutError:
                    raise AssertionError(
                        f"an idle worker said nothing for {_OBSERVED_S} s"
                    ) from None
                pulses.append((cast(int, frame.header["seq"]), time.monotonic()))
            return pulses

    pulses = asyncio.run(scenario())

    seqs = [seq for seq, _ in pulses]
    print(f"[pulse] seqs={seqs}")
    assert seqs == list(range(seqs[0], seqs[0] + 3)), "pulses were not in sequence"


def test_an_obligation_main_never_acked_is_sent_again_with_nothing_else_to_say(
    worker: _Worker,
) -> None:
    """LD21: an obligation stays in its outbox until acked, and a lost ack has no gap to
    show for it, so the worker sends it again once it has waited long enough. Acked, it
    is sent no more. RED at HEAD: it is sent again only behind a snapshot, so it waits
    for good. Mutation: no re-send -> RED."""
    store = MemoryStore(worker.data_dir)
    session = store.create_session()

    async def scenario() -> tuple[Frame, Frame, float, bool]:
        envelope = await _warm_envelope(worker)
        browser = _Browser()
        try:
            async with scripted_main(
                worker.socket_path, envelope, within_s=_STEP_WITHIN_S, acks=False
            ) as main:
                await _connected(main, browser, page=_PAGE_B, session=session)
                first = await main.receive("peer_connected")
                first_at = time.monotonic()
                try:
                    again = await asyncio.wait_for(
                        main.receive("peer_connected"), _OBSERVED_S
                    )
                except TimeoutError:
                    raise AssertionError(
                        f"an obligation main never acked waited {_OBSERVED_S} s unsent"
                    ) from None
                waited = time.monotonic() - first_at
                main.ack(again)
                try:
                    await asyncio.wait_for(main.receive("peer_connected"), _OBSERVED_S)
                except TimeoutError:
                    sent_after_ack = False
                else:
                    sent_after_ack = True
                return first, again, waited, sent_after_ack
        finally:
            await browser.close()

    first, again, waited, sent_after_ack = asyncio.run(scenario())

    print(
        f"[resend] first={first.header['event_id']}@{first.header['seq']} "
        f"again={again.header['event_id']}@{again.header['seq']} waited={waited:.3f}s "
        f"after_ack={sent_after_ack} body={body_of(again)}"
    )
    assert again.header["event_id"] == first.header["event_id"]
    assert cast(int, again.header["seq"]) > cast(int, first.header["seq"])
    assert not sent_after_ack, "an obligation main acked was sent again"


# R31: the fence covers files and initialization, and holds once revoked.


def _tables(directory: Path) -> set[str]:
    with closing(sqlite3.connect(directory / "therapy-v2.db")) as connection:
        rows = connection.execute("SELECT name FROM sqlite_master").fetchall()
    return {str(row[0]) for row in rows}


@pytest.mark.parametrize("archive", ["replaced", "new"])
def test_an_archive_written_across_mains_end_publishes_no_file(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch, archive: str
) -> None:
    """R31: a WAV is published only under the fence, with its row, so one whose
    write passed the pipeline's entry check before main's end publishes nothing after
    it: an existing archive keeps its bytes, and no new one appears. Read on disk, not
    from rows. RED at HEAD: the file is published before the refused commit, and a
    rollback cannot take it back. Mutation: publish without the fence -> RED."""
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")

    async def scenario() -> tuple[dict[str, bytes], dict[str, bytes], object]:
        async with hosted_workers(data_dir, count=1, grace_s=600.0) as rig:
            store = rig.store
            session = _a_stored_session(store)
            reply = store.add_turn(session, "assistant", "voice", "en", "a reply")
            store.set_turn_audio(session, reply, b"\x01\x00" * 1600)
            folder = data_dir / "audio" / session

            def archives() -> dict[str, bytes]:
                return {path.name: path.read_bytes() for path in folder.glob("*.wav")}

            before = archives()

            def write() -> object:
                if archive == "replaced":
                    return store.set_turn_audio(session, reply, b"\x02\x00" * 3200)
                return store.add_turn_once(
                    session,
                    "user",
                    "voice",
                    "en",
                    "words main never heard of",
                    audio=b"\x03\x00" * 1600,
                    client_turn_id="turn-after-main",
                )

            outcome = await _held_across_mains_end(rig, data_dir, write)
            return before, archives(), outcome

    before, after, outcome = asyncio.run(scenario())

    print(
        f"[archive_at_eof] {archive} outcome={type(outcome).__name__} "
        f"before={sorted(before)} after={sorted(after)}"
    )
    assert after == before, "an audio archive was published after main was gone"


@pytest.mark.parametrize("store", ["memory", "knowledge"])
def test_a_store_initialised_across_mains_end_creates_nothing(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, store: str
) -> None:
    """R31: initialization writes too, schema scripts, DDL and migrations among them,
    so a worker's store still opening when main's end is read creates nothing after
    it. RED at HEAD: `executescript`, DDL and the knowledge migrations commit by
    themselves, past the fenced `commit`. Mutation: scripts and DDL unfenced -> RED."""
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    fresh = tmp_path / "fresh"

    async def scenario() -> tuple[set[str], bool, object]:
        async with hosted_workers(data_dir, count=1, grace_s=600.0) as rig:
            worker = rig.workers[1]
            fresh.mkdir()
            # WAL already, as main's migration leaves it: the open then waits on
            # the write lock instead of failing at the journal-mode switch.
            with closing(sqlite3.connect(fresh / "therapy-v2.db")) as setup:
                setup.execute("PRAGMA journal_mode=WAL")
            with _the_store_held(fresh):
                with rig.inside(worker.index):
                    started = asyncio.ensure_future(
                        asyncio.to_thread(
                            MemoryStore if store == "memory" else UserModel, fresh
                        )
                    )
                await _mains_end(rig, worker)
                assert not started.done(), "the store opened while it was held"
            (outcome,) = await asyncio.wait_for(
                asyncio.gather(started, return_exceptions=True), WITHIN_S
            )
            return _tables(fresh), (fresh / TOMBSTONE_KEY_FILE).exists(), outcome

    tables, key_written, outcome = asyncio.run(scenario())

    print(
        f"[init_at_eof] {store} outcome={type(outcome).__name__} tables={sorted(tables)} "
        f"tombstone_key={key_written}"
    )
    assert tables == set(), "a store's schema was written after main was gone"
    assert not key_written, "a tombstone key was written after main was gone"


def _indexes(directory: Path) -> set[str]:
    with closing(sqlite3.connect(directory / "therapy-v2.db")) as connection:
        rows = connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'index'"
        ).fetchall()
    return {str(row[0]) for row in rows}


@pytest.mark.parametrize(
    "index",
    [
        "turns_voice_reply_id_idx",
        "turns_client_turn_id_idx",
        "turns_presentation_seq_idx",
    ],
)
def test_a_store_whose_main_goes_between_initialization_steps_writes_no_later_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, index: str
) -> None:
    """R31: each initialization step is a fenced transaction of its own, so main's end
    between two of them stops every later one. An existing store lacks one index its
    open installs; main goes once the schema script has committed. The same open with
    main still there installs it, the positive witness. RED at HEAD: the reply-id index
    is created in autocommit, past the fence. Mutation: that DDL outside a transaction
    -> RED."""
    MemoryStore(tmp_path)
    with closing(sqlite3.connect(tmp_path / "therapy-v2.db")) as setup:
        setup.execute(f"DROP INDEX {index}")
        setup.commit()
    script = FencedConnection.executescript

    def script_then_mains_end(
        connection: FencedConnection, sql_script: str
    ) -> sqlite3.Cursor:
        cursor = script(connection, sql_script)
        write_fence.WRITES.revoke()
        return cursor

    with monkeypatch.context() as between_steps:
        between_steps.setattr(FencedConnection, "executescript", script_then_mains_end)
        try:
            MemoryStore(tmp_path)
        except DurableWritesRevoked as refused:
            outcome: object = refused
        else:
            outcome = None
    after_mains_end = _indexes(tmp_path)
    write_fence.WRITES = write_fence.WriteFence()
    MemoryStore(tmp_path)
    with_main = _indexes(tmp_path)

    print(
        f"[init_between_steps] {index} outcome={type(outcome).__name__} "
        f"after_mains_end={index in after_mains_end} with_main={index in with_main}"
    )
    assert index in with_main, f"the open never installs {index}: the lever is blind"
    assert index not in after_mains_end, (
        f"an initialization step wrote {index} after main was gone"
    )
    assert isinstance(outcome, DurableWritesRevoked), (
        "a store opened as if main were still there"
    )


def test_once_revoked_no_durable_write_path_lands(tmp_path: Path) -> None:
    """R31: revocation is the boundary, and once `revoke()` has returned nothing
    lands, whatever path it takes: a commit, a context-managed transaction, a script,
    DDL, an archive's publication, a tombstone key, a research artifact. RED at HEAD:
    scripts, DDL and file publication never asked the fence. Mutation: any of them
    unfenced -> RED."""
    database = tmp_path / "therapy-v2.db"
    with closing(sqlite3.connect(database)) as setup:
        setup.execute("CREATE TABLE notes (text TEXT)")
        setup.commit()
    research = ResearchKB(tmp_path / "research-data")
    write_fence.WRITES.revoke()
    connection = sqlite3.connect(database, factory=FencedConnection)
    refused: dict[str, bool] = {}

    def attempt(name: str, write: Callable[[], object]) -> None:
        try:
            write()
        except DurableWritesRevoked:
            refused[name] = True
        else:
            refused[name] = False

    def commit() -> None:
        connection.execute("INSERT INTO notes VALUES ('commit')")
        connection.commit()

    def managed() -> None:
        with connection:
            connection.execute("INSERT INTO notes VALUES ('managed')")

    attempt("commit", commit)
    attempt("context", managed)
    attempt("script", lambda: connection.executescript("CREATE TABLE more (x);"))
    archive = tmp_path / "audio" / "1.wav"
    archive.parent.mkdir()
    attempt(
        "archive",
        lambda: store_module._write_wav(  # pyright: ignore[reportPrivateUsage]
            archive, b"\x01\x00" * 160, 16_000
        ),
    )
    attempt("tombstone_key", lambda: load_or_create_tombstone_key(tmp_path))
    attempt(
        "research_artifact",
        lambda: research._write_artifact(  # pyright: ignore[reportPrivateUsage]
            "f" * 64, "source.txt", b"words"
        ),
    )
    connection.close()

    print(f"[revoked] refused={refused}")
    assert all(refused.values()), f"a write landed after revocation: {refused}"
    assert _tables(tmp_path) == {"notes"}
    with closing(sqlite3.connect(database)) as check:
        assert check.execute("SELECT COUNT(*) FROM notes").fetchone() == (0,)
    assert not archive.exists()
    assert not (tmp_path / TOMBSTONE_KEY_FILE).exists()
    assert not list((tmp_path / "research-data" / "research" / "sources").iterdir())
