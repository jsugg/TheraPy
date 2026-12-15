"""Linux ownership and scheduling of the shared model process."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, cast

import pytest

from tests.utils.type_contracts import EventCall, MetricCall, event_recorder
from therapy.observability.health import HealthRegistry
from therapy.perception import ser_supervisor
from therapy.perception.ser_wire import FIRST_HOP_BYTES, SerClient

ROOT = Path(__file__).resolve().parents[3]


def _alive(pid: int) -> bool:
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except (FileNotFoundError, ProcessLookupError):
        return False


def _environment(tmp_path: Path) -> dict[str, str]:
    return {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(map(str, (ROOT / "tests/fixtures/streaming_ser", ROOT / "src"))),
        "THERAPY_SER_PYTHON": sys.executable,
        "THERAPY_SER_ENABLED": "1",
        "THERAPY_SER_PROFILE": "medium",
        "THERAPY_SER_CACHE_DIR": str(tmp_path / "cache"),
    }


@pytest.mark.skipif(sys.platform != "linux", reason="Linux group-reaping and scheduling")
@pytest.mark.parametrize("pipe_only", [False, True], ids=["signal", "stdin-eof"])
def test_owner_death_reaps_the_serving_process_and_native_descendant(
    tmp_path: Path, pipe_only: bool,
) -> None:
    worker_file = tmp_path / "worker"
    env = {**_environment(tmp_path), "FAKE_SER_WORKER": str(worker_file)}
    pid_file = tmp_path / "pids"
    driver = f"""
import asyncio, os, pathlib, signal, subprocess, sys
from therapy.perception.ser_supervisor import SerSupervisor
if {pipe_only!r}:
    signal.pthread_sigmask(signal.SIG_BLOCK, [signal.SIGTERM, signal.SIGUSR1])

async def main():
    service = SerSupervisor.from_environment(os.environ)
    task = asyncio.create_task(service.run())
    await asyncio.wait_for(service.wait_warm(), 25)
    # Keep the writer open past owner death in the signal variant. Only the
    # actual kernel parent-death signal can reap its group in that case.
    pid = 0
    if not {pipe_only!r}:
        holder = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(15)"],
            pass_fds=(service._owner_pipe,), stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True,
        )
        pid = holder.pid
    pathlib.Path({str(pid_file)!r}).write_text(f"{{service.pid}} {{pid}} {{service.socket_path}}")
    await task

asyncio.run(main())
"""
    owner = subprocess.Popen(
        [sys.executable, "-c", driver], env=env,
    )
    pids: list[int] = []
    holder_pid = 0
    try:
        end = time.monotonic() + 30
        while not pid_file.exists() and time.monotonic() < end and owner.poll() is None:
            time.sleep(0.02)
        assert pid_file.exists(), "the owner never reported a warm shared socket"
        child, holder, path = pid_file.read_text().split()
        holder_pid = int(holder)
        pids.append(int(child))
        pids.append(int(worker_file.read_text().strip()))
        assert os.getpgid(pids[0]) == os.getpgid(pids[1]) == pids[0]
        assert all(_alive(pid) for pid in pids)
        assert all(os.sched_getscheduler(pid) == os.SCHED_IDLE for pid in pids)
        owner.kill()
        owner.wait(5)
        end = time.monotonic() + 3
        while any(_alive(pid) for pid in pids) and time.monotonic() < end:
            time.sleep(0.01)
        assert not any(_alive(pid) for pid in pids)
        assert not Path(path).parent.exists(), "orphaned per-boot socket directory"
    finally:
        owner.kill()
        owner.wait(5)
        if holder_pid and _alive(holder_pid):
            os.kill(holder_pid, signal.SIGKILL)
        for pid in pids:
            if _alive(pid):
                os.kill(pid, signal.SIGKILL)

@pytest.mark.skipif(sys.platform != "linux", reason="Linux scheduling")
def test_native_deadline_replaces_a_child_while_hello_still_answers(
    tmp_path: Path, capfd: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch,
    metric_calls: list[MetricCall],
) -> None:
    asyncio.run(_exercise_replacement(tmp_path, capfd, monkeypatch, metric_calls))


async def _exercise_replacement(
    tmp_path: Path, capfd: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch,
    metric_calls: list[MetricCall],
) -> None:
    block = tmp_path / "hold"
    block.touch()
    env = {
        **_environment(tmp_path),
        "FAKE_SER_BLOCK": str(block),
        "FAKE_SER_CLOSED": str(tmp_path / "drained"),
        "THERAPY_SER_HELLO_INTERVAL_S": "0.15",
        "THERAPY_SER_HELLO_DEADLINE_S": "1",
        "THERAPY_SER_HELLO_MISSES": "4",
        "THERAPY_SER_NATIVE_DEADLINE_S": "0.15",
    }
    registry = HealthRegistry()
    events: list[EventCall] = []
    monkeypatch.setattr(ser_supervisor, "registry", lambda: registry)
    monkeypatch.setattr(ser_supervisor, "emit_event", event_recorder(events))
    supervisor = ser_supervisor.SerSupervisor.from_environment(env)
    task = asyncio.create_task(supervisor.run())
    key = ("private-account", "private-session", "private-turn", "generation")
    path = supervisor.socket_path
    try:
        await asyncio.wait_for(supervisor.wait_warm(), 20)
        first = supervisor.pid
        assert first is not None
        # Native pools (including ORT's own threads) already run at SCHED_IDLE.
        tids = tuple(Path(f"/proc/{first}/task").iterdir())
        assert len(tids) > 2
        assert all(os.sched_getscheduler(int(p.name)) == os.SCHED_IDLE for p in tids)
        async with SerClient(path) as source:
            assert (await source.request("open", key, rate=16_000))["state"] == "open"
            hop = asyncio.create_task(source.request("push_pcm", key, pcm=bytes(FIRST_HOP_BYTES), seq=0))
            try:
                async with asyncio.timeout(5):
                    while not Path(str(block) + ".entered").exists():
                        await asyncio.sleep(0.01)
                    while (await SerClient(path).hello())["native_healthy"]:
                        await asyncio.sleep(0.01)
                async with asyncio.timeout(8):
                    while not (supervisor.warm and supervisor.pid and supervisor.pid != first):
                        await asyncio.sleep(0.02)
                assert not _alive(first)
            finally:
                block.unlink(missing_ok=True)
                await asyncio.gather(hop, return_exceptions=True)
        async with SerClient(path) as worker:
            reply = await worker.request("fallback", key, pcm=bytes(FIRST_HOP_BYTES), rate=16_000)
        assert reply["record"]["status"] == "silent"
    finally:
        await supervisor.stop()
        task.cancel()
        await task
    assert not path.exists()
    assert not path.parent.exists()
    assert (tmp_path / "drained").exists(), "a graceful stop never closed the serving model"
    assert [v for n, v, _ in metric_calls if n == "therapy_ser_sidecar_ready"] == [0, 1, 0, 1, 0]
    states = [kwargs["outcome"] for name, kwargs in events if name == "ser.sidecar_state"]
    assert states == ["starting", "ready", "degraded", "ready", "stopped"]
    assert all(kwargs["rate_limited"] is True for _, kwargs in events)
    out, err = capfd.readouterr()
    for token in key[:3]:
        assert token not in out + err + repr(events) + repr(metric_calls)
    logs: list[dict[str, Any]] = [
        json.loads(line) for line in out.splitlines() if line.startswith("{")
    ]
    by_process = {r["service.instance.id"] for r in logs if r.get("service.name") == "therapy-ser"}
    assert len(by_process) == 2
    for instance in by_process:
        rows = [r for r in logs if r.get("service.instance.id") == instance]
        builds = [r["operation"] for r in rows if r["event.name"] == "inference.session.load"]
        assert builds == ["startup", "startup"]
        assert sum(r["event.name"] == "models.serving" for r in rows) == 1


@pytest.mark.skipif(sys.platform != "linux", reason="observes the live worker environments")
def test_server_supplies_one_warm_socket_to_both_conversation_workers(
    tmp_path: Path, tmp_path_factory: pytest.TempPathFactory,
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest,
) -> None:
    from tests.utils.type_contracts import HttpTestClient
    from therapy.server import app as server

    env = _environment(tmp_path)
    for name in ("PYTHONPATH", "THERAPY_SER_ENABLED", "THERAPY_SER_PYTHON",
                 "THERAPY_SER_PROFILE", "THERAPY_SER_CACHE_DIR"):
        monkeypatch.setenv(name, env[name])
    monkeypatch.setenv("THERAPY_SER_CACHE_DIR", str(tmp_path_factory.mktemp("ser-cache")))
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setenv("THERAPY_VOICE_WORKERS", "2")
    native_pids = tmp_path / "native-descendants"
    monkeypatch.setenv("FAKE_SER_WORKER", str(native_pids))
    client = cast(HttpTestClient, request.getfixturevalue("client"))
    end = time.monotonic() + 30
    while True:
        owner = server._ser_supervisor  # pyright: ignore[reportPrivateUsage]
        pool = server._worker_pool  # pyright: ignore[reportPrivateUsage]
        if owner and owner.warm and pool and all(worker.pid for worker in pool.workers):
            break
        assert time.monotonic() < end, "missing worker or SER process"
        time.sleep(0.03)
    assert client.get("/ready").json()["checks"]["component.ser"] == "ready"
    assert len(pool.workers) == 2
    for worker in pool.workers:
        environment = Path(f"/proc/{worker.pid}/environ").read_bytes().split(b"\0")
        assert os.fsencode(f"THERAPY_SER_SOCKET={owner.socket_path}") in environment
    (descendant,) = native_pids.read_text().splitlines()
    assert os.getpgid(int(descendant)) == owner.pid


@pytest.mark.skipif(sys.platform != "linux", reason="Linux process-group ownership")
def test_stop_reaps_a_wedged_native_call_while_its_hold_is_still_in_place(tmp_path: Path) -> None:
    async def run() -> None:
        hold = tmp_path / "native-hold"
        hold.touch()
        descendants = tmp_path / "native-child"
        supervisor = ser_supervisor.SerSupervisor.from_environment({
            **_environment(tmp_path),
            "FAKE_SER_BLOCK": str(hold),
            "FAKE_SER_WORKER": str(descendants),
            "THERAPY_SER_NATIVE_DEADLINE_S": "60",
        })
        owner = asyncio.create_task(supervisor.run())
        try:
            await asyncio.wait_for(supervisor.wait_warm(), 20)
            pid = supervisor.pid
            assert pid is not None
            descendant = int(descendants.read_text())
            key = ("a", "s", "t", "g")
            async with SerClient(supervisor.socket_path) as source:
                await source.request("open", key, rate=16_000)
                hop = asyncio.create_task(source.request("push_pcm", key, pcm=bytes(FIRST_HOP_BYTES), seq=0))
                try:
                    async with asyncio.timeout(4):
                        while not Path(str(hold) + ".entered").exists():
                            await asyncio.sleep(0.01)
                    assert _alive(pid)
                    assert _alive(descendant)
                    await asyncio.wait_for(supervisor.stop(), 8)
                    assert hold.exists()
                    assert not _alive(pid)
                    assert not _alive(descendant)
                finally:
                    hold.unlink(missing_ok=True)
                    await asyncio.gather(hop, return_exceptions=True)
        finally:
            await supervisor.stop()
            owner.cancel()
            await owner
        assert not supervisor.socket_path.parent.exists()

    asyncio.run(run())


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("THERAPY_SER_HELLO_INTERVAL_S", "nan"),
        ("THERAPY_SER_HELLO_DEADLINE_S", "inf"),
        ("THERAPY_SER_NATIVE_DEADLINE_S", "nan"),
        ("THERAPY_SER_MAX_CONCURRENT_STREAMS", "0"),
    ],
)
def test_unbounded_supervision_settings_are_rejected(
    tmp_path: Path, name: str, value: str,
) -> None:
    with pytest.raises(ValueError, match="SER"):
        ser_supervisor.SerSupervisor.from_environment({**_environment(tmp_path), name: value})
