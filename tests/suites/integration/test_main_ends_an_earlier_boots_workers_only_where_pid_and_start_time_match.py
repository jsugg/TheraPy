"""Main ends an earlier boot's workers only where pid and start time match (C2 §3).

A worker leads a session of its own, out of reach of a signal to main's group, so a
main that died can leave one running. Main records each worker it spawns by pid and
start time, and at its next start signals each worker an earlier boot left, but only
while that pid still names the process recorded: the kernel hands pids out again,
and a pid now naming someone else's process is skipped.

The real pool, its record in a data directory of its own, real processes. The
earlier boot's record is written through the record itself; its two workers are
stand-ins, since main knows a recorded worker by pid and start time alone. One is
still the process recorded. The other's pid was recorded with another start time,
which is what a pid handed out again looks like. Container-only: start times come
from `/proc`.

**Observation window (G-17).** The pool's start, until its own worker is warm: the
earlier boot's processes are dealt with before any worker of this boot is spawned.
"""

from __future__ import annotations

import asyncio
import io
import json
import os
import signal
import subprocess
import sys
import uuid
from collections.abc import Callable, Coroutine, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from pathlib import Path
from typing import Final, cast

import pytest

from therapy.observability.loop_heartbeat import ProcFs
from therapy.supervision import LivenessSettings
from therapy.voice.workers import boot_record
from therapy.voice.workers.boot_record import (
    BootRecord,
    RecordedWorker,
    end_earlier_boots,
    host_boot_id,
)
from therapy.voice.workers.settings import VOICE_WORKERS_ENV
from therapy.voice.workers.supervisor import WorkerPoolSupervisor

pytestmark = [pytest.mark.integration, pytest.mark.needs_container]

_FAST: Final = LivenessSettings(interval_s=0.05, deadline_s=0.5, misses=3)
_WITHIN_S: Final = 20.0
#: The whole of one lifespan, start and shutdown, on its own thread.
_RUN_WITHIN_S: Final = 120.0
_SLEEPS: Final = "import time; time.sleep(600)"


@pytest.fixture(autouse=True)
def test_mode_workers(monkeypatch: pytest.MonkeyPatch) -> None:
    """No inference service to say hello to: the stand-in warm-up is all there is."""
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setenv(VOICE_WORKERS_ENV, "1")
    monkeypatch.delenv("THERAPY_INFERENCE_SOCKET", raising=False)


@pytest.fixture
def processes() -> Iterator[list[subprocess.Popen[bytes]]]:
    started: list[subprocess.Popen[bytes]] = []
    yield started
    for process in started:
        with suppress(ProcessLookupError):
            process.kill()
        process.wait()


def _leading_its_own_session(
    started: list[subprocess.Popen[bytes]],
) -> subprocess.Popen[bytes]:
    """As the pool spawns a worker: a group of its own, out of main's."""
    process = subprocess.Popen([sys.executable, "-c", _SLEEPS], start_new_session=True)
    started.append(process)
    return process


def _start_time(pid: int) -> int:
    started = ProcFs().starttime(pid)
    assert started is not None, f"no start time for {pid}: is /proc mounted?"
    return started


def test_an_earlier_boots_worker_is_ended_and_a_pid_handed_out_since_is_skipped(
    tmp_path: Path, processes: list[subprocess.Popen[bytes]]
) -> None:
    """RED at HEAD: nothing is recorded or read, so the earlier worker runs on.
    Mutation: match on the pid alone -> the reused pid's process is signalled -> RED."""
    record_path = tmp_path / "voice-workers.json"
    orphan = _leading_its_own_session(processes)
    stranger = _leading_its_own_session(processes)
    earlier = BootRecord(record_path, boot_id=uuid.uuid4().hex)
    assert earlier.claim()
    earlier.start()
    host_boot = host_boot_id()
    earlier.remember(RecordedWorker(1, orphan.pid, _start_time(orphan.pid), host_boot))
    earlier.remember(
        RecordedWorker(2, stranger.pid, _start_time(stranger.pid) - 1, host_boot)
    )
    earlier.release()

    async def exercise() -> tuple[
        int | None, int | None, int | None, tuple[RecordedWorker, ...]
    ]:
        pool = WorkerPoolSupervisor(
            worker_count=1,
            state_changed=lambda _state: None,
            liveness=_FAST,
            warm_timeout_s=60.0,
            record_path=record_path,
        )
        running = asyncio.create_task(pool.run())
        try:
            await asyncio.wait_for(pool.wait_warm(), _WITHIN_S)
            # As the next boot will read it: this boot's, so an earlier one there.
            recorded = BootRecord(record_path, boot_id=uuid.uuid4().hex).earlier()
            return orphan.poll(), stranger.poll(), pool.workers[0].pid, recorded
        finally:
            await pool.stop()
            running.cancel()
            with suppress(asyncio.CancelledError):
                await running

    orphan_exit, stranger_exit, ours, recorded = asyncio.run(exercise())

    print(
        f"[earlier_boot] orphan={orphan.pid}:{orphan_exit} "
        f"stranger={stranger.pid}:{stranger_exit} ours={ours} recorded={recorded}"
    )
    assert orphan_exit == -signal.SIGTERM, "an earlier boot's worker was left running"
    assert stranger_exit is None, "a process that took a recorded pid was signalled"
    assert [(worker.index, worker.pid) for worker in recorded] == [(1, ours)], (
        "this boot did not record the worker it spawned"
    )


#: A process that records itself as an earlier boot's worker, then ends that boot's
#: workers as main would: its own pid, under its own start time.
_RECORDS_ITSELF: Final = """
import asyncio, os, sys, uuid
from pathlib import Path
from therapy.voice.workers.boot_record import BootRecord, end_earlier_boots
path = Path(sys.argv[1])
earlier = BootRecord(path, boot_id=uuid.uuid4().hex)
earlier.claim()
earlier.start()
earlier.spawned(1, os.getpid())
earlier.release()
asyncio.run(end_earlier_boots(BootRecord(path, boot_id=uuid.uuid4().hex)))
print("survived", flush=True)
"""


def test_main_never_signals_itself_whatever_the_record_says(
    tmp_path: Path, processes: list[subprocess.Popen[bytes]]
) -> None:
    """A record naming main's own pid, start time and all, is never main's to act on.
    The process leads a session of its own, as a worker does, so the group a signal
    would reach is its own alone. RED at HEAD: it signals its own group and dies by its
    own TERM. Mutation: no own-pid exclusion -> RED."""
    process = subprocess.Popen(
        [sys.executable, "-c", _RECORDS_ITSELF, str(tmp_path / "voice-workers.json")],
        stdout=subprocess.PIPE,
        start_new_session=True,
    )
    processes.append(process)
    output, _ = process.communicate(timeout=_WITHIN_S)

    print(f"[own_pid] exit={process.returncode} output={output!r}")
    assert process.returncode != -signal.SIGTERM, "main signalled its own process"
    assert process.returncode == 0
    assert output.strip() == b"survived"


def test_a_worker_recorded_under_another_host_boot_is_left_alone(
    tmp_path: Path, processes: list[subprocess.Popen[bytes]]
) -> None:
    """Start times count from the host's boot, so after a reboot a pid and start time
    can match a process that is not the one recorded: a worker recorded under another
    host boot is `gone`. RED at HEAD: the host's boot is not recorded, so the match
    signals it. Mutation: no host boot comparison -> RED."""
    record_path = tmp_path / "voice-workers.json"
    stranger = _leading_its_own_session(processes)
    record_path.write_text(
        json.dumps(
            {
                "boot_id": uuid.uuid4().hex,
                "workers": [
                    {
                        "index": 1,
                        "pid": stranger.pid,
                        "starttime": _start_time(stranger.pid),
                        "host_boot": uuid.uuid4().hex,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    async def exercise() -> None:
        await asyncio.wait_for(
            end_earlier_boots(BootRecord(record_path, boot_id=uuid.uuid4().hex)),
            _WITHIN_S,
        )

    asyncio.run(exercise())

    print(f"[host_boot] stranger={stranger.pid}:{stranger.poll()}")
    assert stranger.poll() is None, (
        "a process recorded under another host boot was signalled"
    )


def _children_of_this_pool(socket_dir: Path) -> list[int]:
    """Every live process this test spawned through the pool: our child, our socket."""
    found: list[int] = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            stat = (entry / "stat").read_text(encoding="ascii")
            command = (entry / "cmdline").read_bytes()
        except OSError:
            continue
        fields = stat[stat.rindex(")") + 2 :].split()
        if (
            fields[0] != "Z"
            and int(fields[1]) == os.getpid()
            and str(socket_dir).encode() in command
        ):
            found.append(int(entry.name))
    return found


@pytest.mark.parametrize("unwritable", ["from_the_start", "before_a_respawn"])
def test_a_record_that_cannot_be_written_never_ends_a_slots_supervision(
    tmp_path: Path, unwritable: str
) -> None:
    """The record is the next boot's aid, never this one's condition: a write that fails
    is reported, and the pool supervises on. Its worker dies and is replaced, and none is
    left outside the pool's hold. RED at HEAD: the write's OSError ends the pool's run
    before any worker (`from_the_start`), or escapes the spawn after the child exists and
    before its supervisor holds it, ending that slot's supervision with an orphan
    (`before_a_respawn`). Mutation: let the OSError out of the record -> RED."""
    records = tmp_path / "records"
    records.mkdir()
    record_path = records / "voice-workers.json"

    def break_the_record() -> None:
        # A directory gone and a file in its place: no write there can succeed.
        records.rename(tmp_path / "records-gone")
        records.write_text("", encoding="utf-8")

    if unwritable == "from_the_start":
        break_the_record()

    async def exercise() -> tuple[
        int | None, int | None, list[int], BaseException | None
    ]:
        pool = WorkerPoolSupervisor(
            worker_count=1,
            state_changed=lambda _state: None,
            liveness=_FAST,
            warm_timeout_s=60.0,
            record_path=record_path,
        )
        socket_dir = pool._socket_dir  # pyright: ignore[reportPrivateUsage]
        running = asyncio.create_task(pool.run())
        orphans: list[int] = []
        failure: BaseException | None = None
        first = second = None
        try:
            warm = asyncio.ensure_future(pool.wait_warm())
            await asyncio.wait(
                {running, warm}, timeout=_WITHIN_S, return_when=asyncio.FIRST_COMPLETED
            )
            warm.cancel()
            first = pool.workers[0].pid
            if first is not None:
                if unwritable == "before_a_respawn":
                    break_the_record()
                # The pool's own child, leading its own group, as it spawned it.
                os.killpg(first, signal.SIGKILL)

                async def replaced() -> int:
                    while True:
                        pid = pool.workers[0].pid
                        if pid not in (None, first) and pool.workers[0].warm:
                            return pid
                        if running.done():
                            raise AssertionError("the pool's run ended")
                        await asyncio.sleep(0.01)

                try:
                    second = await asyncio.wait_for(replaced(), _WITHIN_S)
                except (TimeoutError, AssertionError) as exc:
                    failure = exc
            if running.done() and not running.cancelled():
                failure = failure or running.exception()
        finally:
            await pool.stop()
            running.cancel()
            with suppress(asyncio.CancelledError, OSError):
                await running
            orphans = _children_of_this_pool(socket_dir)
            for pid in orphans:
                with suppress(ProcessLookupError):
                    os.killpg(pid, signal.SIGKILL)
        return first, second, orphans, failure

    first, second, orphans, failure = asyncio.run(exercise())

    print(
        f"[unwritable] when={unwritable} first={first} second={second} "
        f"orphans={orphans} failure={failure!r}"
    )
    assert first is not None, f"no worker was ever supervised: {failure!r}"
    assert second is not None, f"the dead worker was never replaced: {failure!r}"
    assert orphans == [], "a worker was left outside the pool's hold"


# Sol review of S8: no pid reuse window, one main per record, an unknown boot proves nothing.


def _running(pid: int) -> bool:
    """Whether `pid` still names a live process: one that ended reads as a zombie."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="ascii")
    except OSError:
        return False
    return stat[stat.rindex(")") + 2] != "Z"


def _events(log: io.StringIO, name: str) -> list[dict[str, object]]:
    found: list[dict[str, object]] = []
    for line in log.getvalue().splitlines():
        record: object = json.loads(line)
        if not isinstance(record, dict):
            continue
        fields = cast("dict[str, object]", record)
        if fields.get("event.name") == name:
            found.append(fields)
    return found


#: A recorded worker that ignores TERM, as one stuck unwinding does, and a process in
#: its group: one it started, which the leader's signal must not reach on its own.
_LEADS_A_GROUP: Final = """
import signal, subprocess, sys, time
member = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
# After the member is spawned, so it keeps TERM's default and a TERM ends it.
signal.signal(signal.SIGTERM, signal.SIG_IGN)
print(member.pid, flush=True)
time.sleep(600)
"""


def test_only_the_recorded_worker_is_signalled_never_a_group_by_its_number(
    tmp_path: Path, processes: list[subprocess.Popen[bytes]]
) -> None:
    """The recorded worker is pinned by the kernel (a pidfd) before its start time is
    checked, and every signal, the escalation included, goes through that pin: a group
    is a bare number a pid handed out again can take. Its group's members are not
    signalled. RED at HEAD: `killpg` signals the group by number, and the member dies
    with the leader. Mutation: TERM or KILL by group -> the member dies -> RED."""
    record_path = tmp_path / "voice-workers.json"
    leader = subprocess.Popen(
        [sys.executable, "-c", _LEADS_A_GROUP],
        stdout=subprocess.PIPE,
        start_new_session=True,
    )
    processes.append(leader)
    assert leader.stdout is not None
    member = int(leader.stdout.readline())
    try:
        earlier = BootRecord(record_path, boot_id=uuid.uuid4().hex)
        assert earlier.claim()
        earlier.start()
        earlier.remember(
            RecordedWorker(1, leader.pid, _start_time(leader.pid), host_boot_id())
        )
        earlier.release()
        asyncio.run(
            asyncio.wait_for(
                end_earlier_boots(BootRecord(record_path, boot_id=uuid.uuid4().hex)),
                _WITHIN_S,
            )
        )
        leader_exit = leader.wait(_WITHIN_S)
        member_alive = _running(member)
    finally:
        with suppress(ProcessLookupError):
            os.kill(member, signal.SIGKILL)
        leader.stdout.close()

    print(
        f"[leader_only] leader={leader.pid}:{leader_exit} member={member}:{member_alive}"
    )
    assert leader_exit == -signal.SIGKILL, "a worker that ignored TERM was never killed"
    assert member_alive, "a process in the recorded worker's group was signalled"


def test_a_second_main_on_the_same_data_never_signals_the_first_ones_workers(
    tmp_path: Path, broad_log: io.StringIO
) -> None:
    """One main owns the record at a time: it holds an exclusive lock beside it for as
    long as it lives, and acts on the record only once it holds that lock. A second main
    on the same data finds it held, signals nothing and fails at once, saying why. RED
    at HEAD: the second reads the first's record as an earlier boot's, and every pid,
    start time and host boot matches, so it ends the first main's healthy worker.
    Mutation: act on the record without the lock -> RED."""
    record_path = tmp_path / "voice-workers.json"

    def pool() -> WorkerPoolSupervisor:
        return WorkerPoolSupervisor(
            worker_count=1,
            state_changed=lambda _state: None,
            liveness=_FAST,
            warm_timeout_s=60.0,
            record_path=record_path,
        )

    async def exercise() -> tuple[int | None, int | None, bool, BaseException | None]:
        first = pool()
        running_first = asyncio.create_task(first.run())
        try:
            await asyncio.wait_for(first.wait_warm(), _WITHIN_S)
            theirs = first.workers[0].pid
            assert theirs is not None
            second = pool()
            running_second = asyncio.create_task(second.run())
            done, _ = await asyncio.wait({running_second}, timeout=_WITHIN_S)
            failure = (
                running_second.exception()
                if running_second in done and not running_second.cancelled()
                else None
            )
            try:
                await second.stop()
            except boot_record.RecordHeldElsewhere as reported:
                if reported is not failure:
                    raise
            if not running_second.done():
                running_second.cancel()
                with suppress(asyncio.CancelledError):
                    await running_second
            return theirs, first.workers[0].pid, _running(theirs), failure
        finally:
            await first.stop()
            running_first.cancel()
            with suppress(asyncio.CancelledError):
                await running_first

    theirs, now, alive, failure = asyncio.run(exercise())

    held = _events(broad_log, boot_record.RECORD_EVENT)
    print(
        f"[two_mains] theirs={theirs} now={now} alive={alive} failure={failure!r} "
        f"said={[record.get('outcome') for record in held]}"
    )
    assert alive, "the second main signalled the first one's worker"
    assert now == theirs, "the first main's worker was replaced"
    assert failure is not None, "the second main started on a record another holds"
    assert any(record.get("outcome") == "held" for record in held), (
        "the second main never said the record was another main's"
    )


def test_a_worker_is_never_signalled_where_the_hosts_boot_cannot_be_read(
    tmp_path: Path,
    processes: list[subprocess.Popen[bytes]],
    monkeypatch: pytest.MonkeyPatch,
    broad_log: io.StringIO,
) -> None:
    """Start times count from the host's boot, so an unknown boot on either side proves
    nothing: the worker is `unverifiable` and left alone. The host's boot id is made
    unreadable, as on a kernel without it. RED at HEAD: None equals None, so a matching
    pid and start time is signalled. Mutation: compare the two as they are -> RED."""
    monkeypatch.setattr(boot_record, "_HOST_BOOT_ID", tmp_path / "no-boot-id")
    record_path = tmp_path / "voice-workers.json"
    stranger = _leading_its_own_session(processes)
    record_path.write_text(
        json.dumps(
            {
                "boot_id": uuid.uuid4().hex,
                "workers": [
                    {
                        "index": 1,
                        "pid": stranger.pid,
                        "starttime": _start_time(stranger.pid),
                        "host_boot": None,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    async def exercise() -> None:
        await asyncio.wait_for(
            end_earlier_boots(BootRecord(record_path, boot_id=uuid.uuid4().hex)),
            _WITHIN_S,
        )

    asyncio.run(exercise())

    fates = [
        record.get("outcome")
        for record in _events(broad_log, boot_record.EARLIER_BOOT_EVENT)
    ]
    print(f"[unknown_boot] stranger={stranger.pid}:{stranger.poll()} fates={fates}")
    assert stranger.poll() is None, (
        "a worker was signalled with the host's boot unknown"
    )
    assert fates == ["unverifiable"]


def test_a_second_main_on_held_data_aborts_its_startup_before_it_touches_anything(
    data_dir: Path,
    processes: list[subprocess.Popen[bytes]],
    broad_log: io.StringIO,
) -> None:
    """R31: main takes its data directory at startup, before any child, housekeeping
    or `app.ready`. Another main holds it here, with a worker it recorded and a
    session catch-up would close. The second main's startup aborts, saying why, and
    signals nothing, closes nothing, and never says it is ready. RED at HEAD: only the
    pool takes the lock, the app swallows its failure, and startup goes on to
    catch-up and `app.ready`. Mutation: take the lock in the pool alone -> RED."""
    from fastapi.testclient import TestClient

    from therapy.memory import MemoryStore
    from therapy.server import app as app_mod

    def _reset_app_singletons() -> None:
        """As the `client` fixture does: the app's stores read this test's data."""
        for name in ("_store", "_model", "_research", "_insights", "_data"):
            cached = getattr(app_mod, name, None)
            if cached is not None and hasattr(cached, "cache_clear"):
                cached.cache_clear()

    record_path = data_dir / "voice-workers.json"
    first = BootRecord(record_path, boot_id=uuid.uuid4().hex)
    assert first.claim(), "the first main could not take its own data"
    theirs = _leading_its_own_session(processes)
    first.start()
    first.remember(
        RecordedWorker(1, theirs.pid, _start_time(theirs.pid), host_boot_id())
    )
    store = MemoryStore(data_dir)
    session = store.create_session()
    store.add_turn(session, "user", "voice", "en", "a conversation main still owns")
    failure: BaseException | None = None
    _reset_app_singletons()
    try:
        with TestClient(app_mod.app):
            pass
    except Exception as exc:
        failure = exc
    finally:
        _reset_app_singletons()
        first.release()

    stored = store.session(session)
    events = [
        (record.get("event.name"), record.get("outcome"))
        for record in _events(broad_log, boot_record.RECORD_EVENT)
    ]
    ready = _events(broad_log, "app.ready")
    print(
        f"[second_main_app] failure={failure!r} theirs={theirs.pid}:{theirs.poll()} "
        f"said={events} ready={len(ready)} ended_at={stored and stored['ended_at']}"
    )
    assert failure is not None, "a second main started on data another main holds"
    assert ready == [], "a second main said it was ready on another's data"
    assert theirs.poll() is None, "the second main signalled the first one's worker"
    assert stored is not None
    assert stored["ended_at"] is None, "the second main closed the first one's session"
    assert ("worker.boot_record", "held") in events


def _on_its_own_thread[T](scenario: Callable[[], Coroutine[object, object, T]]) -> T:
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(lambda: asyncio.run(scenario())).result(
            timeout=_RUN_WITHIN_S
        )


def test_a_main_whose_startup_failed_leaves_its_data_for_the_next_one(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R31: a main takes its data directory first, and gives it back however it ends,
    a startup that fails included. A startup step after the take fails here; the next
    lifespan in this process, on the same data, then starts. The first failure being
    the injected one is the witness that the take happened. RED at HEAD: the release
    runs only in the teardown after `yield`, so the next start finds the lock held and
    raises `RecordHeldElsewhere`. Mutation: release only after a served lifespan -> RED.
    No worker pool: nothing here needs one. Each lifespan runs on a thread of its own,
    as a test client's does, so neither chains this process's signal handlers."""
    from therapy.server import app as app_mod

    monkeypatch.setattr(app_mod, "_start_the_worker_pool", lambda: None)
    monkeypatch.setenv("THERAPY_ENVIRONMENT", "test")

    class _StartupStepFailed(RuntimeError):
        pass

    def _failing_step() -> None:
        raise _StartupStepFailed("a startup step after the take failed")

    async def lifespan_once() -> BaseException | None:
        try:
            async with app_mod.lifespan(app_mod.app):
                return None
        except Exception as exc:
            return exc

    app_mod._store.cache_clear()  # pyright: ignore[reportPrivateUsage]
    try:
        with monkeypatch.context() as failing:
            failing.setattr(app_mod, "_recover_voice_intakes", _failing_step)
            first = _on_its_own_thread(lifespan_once)
        second = _on_its_own_thread(lifespan_once)
    finally:
        app_mod._let_go_of_the_data_dir()  # pyright: ignore[reportPrivateUsage]
        app_mod._store.cache_clear()  # pyright: ignore[reportPrivateUsage]

    print(f"[startup_failed] first={first!r} second={second!r}")
    assert isinstance(first, _StartupStepFailed), "the failing step never ran"
    assert second is None, f"the next main on the same data did not start: {second!r}"


#: The tasks a test-mode startup has begun by the time its scheduler is built.
_STARTED_BEFORE_THE_SCHEDULER: Final = ("therapy-import", "therapy-worker-pool")


def test_a_main_whose_startup_failed_stops_what_it_started_before_it_lets_go(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R31: a startup that fails after the worker pool and the warm-up have started
    stops both before `lifespan` gives the data directory back, so a main taking it
    next finds nothing of this one still running over it. The step after them fails
    here. What runs is read as it fails, the positive witness, and again as the data
    directory is let go. RED at HEAD: only a served startup reaches the teardown, so
    the data is let go with both still running. Mutation: let go of the data before
    the teardown -> RED."""
    del data_dir  # the fixture's isolation is its effect
    from therapy.server import app as app_mod

    monkeypatch.setenv("THERAPY_ENVIRONMENT", "test")

    class _StartupStepFailed(RuntimeError):
        pass

    running_at_failure: list[asyncio.Task[object]] = []
    running_at_release: list[list[str]] = []
    let_go = app_mod._let_go_of_the_data_dir  # pyright: ignore[reportPrivateUsage]

    def _started_here() -> list[asyncio.Task[object]]:
        return [
            task
            for task in asyncio.all_tasks()
            if task.get_name() in _STARTED_BEFORE_THE_SCHEDULER
        ]

    def _failing_step() -> None:
        running_at_failure.extend(_started_here())
        raise _StartupStepFailed("the step after the pool and the warm-up failed")

    def _letting_go() -> None:
        running_at_release.append(
            sorted(task.get_name() for task in running_at_failure if not task.done())
        )
        let_go()

    async def lifespan_once() -> BaseException | None:
        try:
            async with app_mod.lifespan(app_mod.app):
                return None
        except Exception as exc:
            return exc

    app_mod._store.cache_clear()  # pyright: ignore[reportPrivateUsage]
    try:
        with monkeypatch.context() as failing:
            failing.setattr(app_mod, "proactivity_service", _failing_step)
            failing.setattr(app_mod, "_let_go_of_the_data_dir", _letting_go)
            failure = _on_its_own_thread(lifespan_once)
    finally:
        let_go()
        app_mod._store.cache_clear()  # pyright: ignore[reportPrivateUsage]

    at_failure = sorted(task.get_name() for task in running_at_failure)
    print(
        f"[startup_failed_tasks] failure={failure!r} at_failure={at_failure} "
        f"at_release={running_at_release}"
    )
    assert isinstance(failure, _StartupStepFailed), "the failing step never ran"
    assert at_failure == sorted(_STARTED_BEFORE_THE_SCHEDULER)
    assert running_at_release, "the data directory was never let go"
    assert running_at_release[0] == [], "the data was let go with these running"


@pytest.mark.parametrize("missing", ["os.pidfd_open", "signal.pidfd_send_signal"])
def test_a_python_without_pidfds_leaves_every_earlier_worker_unverifiable(
    tmp_path: Path,
    processes: list[subprocess.Popen[bytes]],
    monkeypatch: pytest.MonkeyPatch,
    broad_log: io.StringIO,
    missing: str,
) -> None:
    """Only a pin proves the process signalled is the one recorded, and a Linux build
    can lack either binding. Without one the worker is `unverifiable` and left alone,
    reported as such, never an `AttributeError` out of startup. RED at HEAD: the pin
    calls `os.pidfd_open` unchecked, and a pin taken with no way to signal through it
    is useless. Mutation: check neither binding -> RED."""
    module_name, attribute = missing.split(".")
    monkeypatch.delattr(os if module_name == "os" else signal, attribute)
    record_path = tmp_path / "voice-workers.json"
    stranger = _leading_its_own_session(processes)
    earlier = BootRecord(record_path, boot_id=uuid.uuid4().hex)
    assert earlier.claim()
    earlier.start()
    earlier.remember(
        RecordedWorker(1, stranger.pid, _start_time(stranger.pid), host_boot_id())
    )
    earlier.release()

    async def exercise() -> BaseException | None:
        try:
            await asyncio.wait_for(
                end_earlier_boots(BootRecord(record_path, boot_id=uuid.uuid4().hex)),
                _WITHIN_S,
            )
        except Exception as exc:
            return exc
        return None

    failure = asyncio.run(exercise())

    fates = [
        record.get("outcome")
        for record in _events(broad_log, boot_record.EARLIER_BOOT_EVENT)
    ]
    print(
        f"[no_pidfd] {missing} failure={failure!r} "
        f"stranger={stranger.pid}:{stranger.poll()} fates={fates}"
    )
    assert failure is None, f"ending earlier boots raised {failure!r}"
    assert stranger.poll() is None, "a worker was signalled with no pidfd to pin it"
    assert fates == ["unverifiable"]
