"""The server's side of its conversation workers: readiness, failure, shutdown.

Production lifespans with the lane's stand-ins: the inference child runs stand-in
models (`conftest.py`), the local warm-ups are stubbed out, and no worker loads
anything. What is under test is how the server reads, survives and stops its
worker pool.
"""

from __future__ import annotations

import asyncio
import io
import json
import os
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import httpx
import pytest
from fastapi.testclient import TestClient

from tests.utils.type_contracts import HttpTestClient
from therapy.supervision import LivenessSettings
from therapy.voice.workers import supervisor as workers_supervisor
from therapy.voice.workers.settings import VOICE_WORKERS_ENV
from therapy.voice.workers.supervisor import (
    WorkerPoolSupervisor,
    WorkerProcessState,
    WorkerSupervisor,
)

pytestmark = [pytest.mark.integration, pytest.mark.needs_container]

#: The stand-in inference child warms in about a second; a slow host gets this.
_WITHIN_S = 15.0
#: Two stand-in workers replaced one after the other, on a slow host.
_RECYCLED_WITHIN_S = 30.0


def _stub_the_local_warm_up(monkeypatch: pytest.MonkeyPatch) -> None:
    """A production lifespan whose own warm-up is instant and loads nothing."""
    from therapy.server import app as app_mod
    from therapy.voice.ports import VoiceGateway

    async def ready() -> bool:
        return True

    async def gateway_ready() -> None:
        app_mod._voice_gateway = cast(  # pyright: ignore[reportPrivateUsage]
            "VoiceGateway", object()
        )

    async def heap_ready() -> None:
        return None

    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)
    monkeypatch.setattr(app_mod, "_prewarm_done", False)
    monkeypatch.setattr(app_mod, "_observe_model_builds", lambda: None)
    monkeypatch.setattr(app_mod, "_bring_the_voice_gateway_up", gateway_ready)
    monkeypatch.setattr(app_mod, "_preload_the_language_detector", lambda: None)
    monkeypatch.setattr(app_mod, "_warm_the_sentence_splitter", lambda: None)
    monkeypatch.setattr(app_mod, "_freeze_the_startup_heap", heap_ready)
    for name in (
        "_prewarm_llm",
        "_prewarm_memory",
    ):
        monkeypatch.setattr(app_mod, name, ready)


def _checks(client: HttpTestClient) -> dict[str, object]:
    body = cast("dict[str, object]", client.get("/ready").json())
    return cast("dict[str, object]", body["checks"])


def _until_checks(
    client: HttpTestClient, predicate: str, done: object
) -> dict[str, object]:
    deadline = time.monotonic() + _WITHIN_S
    while True:
        checks = _checks(client)
        if checks.get(predicate) == done:
            return checks
        if time.monotonic() >= deadline:
            raise AssertionError(f"readiness never read {predicate}={done}: {checks}")
        time.sleep(0.02)


def _events(stream: io.StringIO, name: str) -> list[dict[str, object]]:
    found: list[dict[str, object]] = []
    for line in stream.getvalue().splitlines():
        record = json.loads(line)
        if isinstance(record, dict):
            payload = cast("dict[str, object]", record)
            if payload.get("event.name") == name:
                found.append(payload)
    return found


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def test_an_invalid_worker_setting_reads_unavailable_and_says_why(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, broad_log: io.StringIO
) -> None:
    """Like an invalid `THERAPY_VOICE_WORKERS`: loud, and never left "warming"."""
    from therapy.server import app as app_mod

    del data_dir  # the fixture's isolation is its effect
    _stub_the_local_warm_up(monkeypatch)
    monkeypatch.setenv("THERAPY_WORKER_HELLO_MISSES", "0")

    with TestClient(app_mod.app) as started:
        client = cast(HttpTestClient, started)
        checks = _until_checks(client, "inference", "ready")
        deadline = time.monotonic() + _WITHIN_S
        while not app_mod._prewarm_done:  # pyright: ignore[reportPrivateUsage]
            assert time.monotonic() < deadline, "the warm-up never finished"
            time.sleep(0.02)
        checks = _checks(client)

    refusals = _events(broad_log, "worker.configuration")
    print(f"[workers] checks={checks} refusals={refusals}")
    assert (checks["workers"], checks["models"]) == ("unavailable", "unavailable")
    assert [(event.get("severity"), event.get("error.type")) for event in refusals] == [
        ("ERROR", "ValueError")
    ]


def test_a_worker_pool_that_dies_reads_unavailable_and_shutdown_still_completes(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, broad_log: io.StringIO
) -> None:
    """The pool's failure is reported; the inference service is still stopped."""
    from therapy.server import app as app_mod

    del data_dir  # the fixture's isolation is its effect

    class _DyingPool:
        def __init__(self, **_settings: object) -> None:
            return None

        def begin_stopping(self) -> None:
            return None

        async def run(self) -> None:
            raise RuntimeError("the worker pool died")

        async def stop(self) -> None:
            return None

    _stub_the_local_warm_up(monkeypatch)
    monkeypatch.setattr(workers_supervisor, "WorkerPoolSupervisor", _DyingPool)

    with TestClient(app_mod.app) as started:
        client = cast(HttpTestClient, started)
        checks = _until_checks(client, "workers", "unavailable")
        inference = app_mod._inference_supervisor  # pyright: ignore[reportPrivateUsage]
        assert inference is not None
        inference_pid = inference.pid

    failures = _events(broad_log, "worker.pool")
    print(
        f"[workers] checks={checks} inference_pid={inference_pid} failures={failures}"
    )
    assert checks["workers"] == "unavailable"
    assert [(event.get("severity"), event.get("error.type")) for event in failures] == [
        ("ERROR", "RuntimeError")
    ]
    assert app_mod._inference_supervisor is None  # pyright: ignore[reportPrivateUsage]
    assert inference_pid is not None
    assert not _alive(inference_pid), "shutdown stopped before the inference service"


def test_conversations_close_while_the_workers_that_host_them_still_run(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    """R19, preflight list 2 row 5: departures and journal writes are not cut.

    Mutation: stop the pool first -> the gateway closes against dead sockets -> RED.
    """
    from therapy.server import app as app_mod
    from therapy.voice.ports import VoiceGateway

    del data_dir  # the fixture's isolation is its effect
    alive_at_close: list[bool] = []

    class _Closing:
        async def close(self) -> None:
            pool = app_mod._worker_pool  # pyright: ignore[reportPrivateUsage]
            assert pool is not None
            alive_at_close.extend(
                worker.pid is not None and _alive(worker.pid) for worker in pool.workers
            )

    async def gateway_ready() -> None:
        app_mod._voice_gateway = cast(  # pyright: ignore[reportPrivateUsage]
            "VoiceGateway", _Closing()
        )

    _stub_the_local_warm_up(monkeypatch)
    monkeypatch.setattr(app_mod, "_bring_the_voice_gateway_up", gateway_ready)

    with TestClient(app_mod.app) as started:
        _until_checks(cast(HttpTestClient, started), "workers", "ready")

    assert alive_at_close, "the gateway was never closed"
    assert all(alive_at_close), "the pool stopped under its conversations"


def test_a_shutdown_signal_that_lands_while_the_pool_is_built_starts_no_worker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Told nothing (the pool did not exist yet), the pool must still start none."""
    from therapy.server import app as app_mod

    class _WarmInference:
        async def wait_warm(self) -> None:
            return None

    spawned: list[int] = []

    async def refused(self: WorkerSupervisor) -> asyncio.subprocess.Process:
        spawned.append(self.index)
        raise OSError("this test spawns nothing")

    def built_as_the_signal_arrives() -> WorkerPoolSupervisor:
        pool = WorkerPoolSupervisor(
            worker_count=2,
            state_changed=lambda _state: None,
            liveness=LivenessSettings(),
            warm_timeout_s=10.0,
        )
        app_mod._children_stopping = True  # pyright: ignore[reportPrivateUsage]
        return pool

    monkeypatch.setattr(WorkerSupervisor, "_spawn", refused)
    monkeypatch.setattr(app_mod, "_inference_supervisor", _WarmInference())
    monkeypatch.setattr(app_mod, "_children_stopping", False)
    monkeypatch.setattr(app_mod, "_worker_pool", None)

    async def exercise() -> bool:
        try:
            await asyncio.wait_for(
                app_mod._run_the_worker_pool(built_as_the_signal_arrives),  # pyright: ignore[reportPrivateUsage]
                5.0,
            )
        except TimeoutError:
            return False
        finally:
            pool = app_mod._worker_pool  # pyright: ignore[reportPrivateUsage]
            if pool is not None:
                await pool.stop()
        return True

    returned = asyncio.run(exercise())

    print(f"[workers] returned={returned} spawned={spawned}")
    assert spawned == [], "a worker was started after shutdown began"
    assert returned, "the pool kept running after shutdown began"


def test_the_models_line_is_unavailable_once_the_inference_service_is_torn_down(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Shutdown drops the supervisor first; its last report still reads cold."""
    from therapy.server import app as app_mod

    monkeypatch.delitem(
        sys.modules, "therapy.integrations.pipecat.pipeline", raising=False
    )
    monkeypatch.setattr(app_mod, "_inference_readiness_active", True)
    monkeypatch.setattr(app_mod, "_local_models_warm", True)
    monkeypatch.setattr(app_mod, "_inference_warm", True)
    monkeypatch.setattr(app_mod, "_worker_health", "ready")
    monkeypatch.setattr(app_mod, "_model_warmth", "ready")
    monkeypatch.setattr(app_mod, "_inference_supervisor", None)

    app_mod._inference_state_changed(False)  # pyright: ignore[reportPrivateUsage]
    after_inference = app_mod._model_warmth  # pyright: ignore[reportPrivateUsage]
    app_mod._inference_state_changed(True)  # pyright: ignore[reportPrivateUsage]
    app_mod._workers_state_changed("restarting")  # pyright: ignore[reportPrivateUsage]
    after_workers = app_mod._model_warmth  # pyright: ignore[reportPrivateUsage]

    print(f"[models] after_inference={after_inference} after_workers={after_workers}")
    assert after_inference == "unavailable"
    assert after_workers == "unavailable"


def _fresh_data_services() -> None:
    """Drop the app's cached data services, so this test's data directory is read.

    Each is built once per process and pinned to the directory it was built in,
    which is an earlier test's when this one runs after it.
    """
    from therapy.server import app as app_mod

    for name in (
        "_store",
        "_model",
        "_research",
        "_insights",
        "proactivity_service",
        "_data",
    ):
        cached = getattr(app_mod, name, None)
        if cached is not None and hasattr(cached, "cache_clear"):
            cached.cache_clear()


@dataclass(frozen=True, slots=True)
class _Recycle:
    """One destructive request, and the worker pool as it was replaced after it."""

    status: int
    before: tuple[WorkerProcessState, ...]
    after: tuple[WorkerProcessState, ...]
    #: Every `pool.workers` read while the replacement was awaited.
    samples: tuple[tuple[WorkerProcessState, ...], ...]
    #: What the pool reported to readiness from the request on.
    readiness: tuple[str, ...]


def _recycled_by(
    request: Callable[[], httpx.Response],
    pool: WorkerPoolSupervisor,
    reported: list[str],
) -> _Recycle:
    """Send `request`, then wait for every slot to run a fresh, warm incarnation."""
    before = pool.workers
    retired = {worker.incarnation for worker in before}
    reported_from = len(reported)
    status = request().status_code
    samples: list[tuple[WorkerProcessState, ...]] = []
    deadline = time.monotonic() + _RECYCLED_WITHIN_S
    while True:
        now = pool.workers
        samples.append(now)
        if pool.health == "ready" and all(
            worker.warm and worker.incarnation not in retired for worker in now
        ):
            break
        if time.monotonic() >= deadline:
            raise AssertionError(
                f"the workers were never replaced after the request ({status}): "
                f"before={before} now={now} readiness={reported[reported_from:]}"
            )
        time.sleep(0.01)
    return _Recycle(
        status=status,
        before=before,
        after=now,
        samples=tuple(samples),
        readiness=tuple(reported[reported_from:]),
    )


def test_restore_and_delete_all_each_replace_every_worker_by_a_fresh_incarnation(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    """C2 LD14 (S4b): what a worker read before the data changed never serves after.

    A worker keeps per-process copies of what the data says (the tombstone key, a
    cached user model); a restore or a delete-all changes the data in place under
    them. So each successful one retires every worker at once — none is assignable
    again — and replaces them one at a time, the next only once the previous
    replacement is warm; readiness reads `restarting` until the last is.
    """
    from therapy.server import app as app_mod

    del data_dir  # the fixture's isolation is its effect
    _stub_the_local_warm_up(monkeypatch)
    monkeypatch.setenv(VOICE_WORKERS_ENV, "2")
    reported: list[str] = []
    follow_the_pool = app_mod._workers_state_changed  # pyright: ignore[reportPrivateUsage]

    def recorded(state: workers_supervisor.WorkerPoolHealth) -> None:
        reported.append(state)
        follow_the_pool(state)

    monkeypatch.setattr(app_mod, "_workers_state_changed", recorded)

    _fresh_data_services()
    try:
        with TestClient(app_mod.app) as started:
            client = cast(HttpTestClient, started)
            _until_checks(client, "workers", "ready")
            pool = app_mod._worker_pool  # pyright: ignore[reportPrivateUsage]
            assert pool is not None
            snapshot = client.get("/api/data/export").content
            restored = _recycled_by(
                lambda: client.post(
                    "/api/data/restore",
                    files={"file": ("snapshot.json", snapshot, "application/json")},
                ),
                pool,
                reported,
            )
            deleted = _recycled_by(
                lambda: client.request(
                    "DELETE", "/api/data", json={"confirmation": "DELETE EVERYTHING"}
                ),
                pool,
                reported,
            )
            final = _checks(client)
    finally:
        _fresh_data_services()

    for name, recycle in (("restore", restored), ("delete-all", deleted)):
        retired = {worker.incarnation for worker in recycle.before}
        print(
            f"[recycle] {name}: status={recycle.status} "
            f"before={recycle.before} after={recycle.after} "
            f"readiness={recycle.readiness} samples={len(recycle.samples)}"
        )
        assert recycle.status == 200
        assert [
            worker.pid
            for worker in recycle.before
            if worker.pid is not None and _alive(worker.pid)
        ] == [], f"a {name} left a worker started before it running"
        assert all(worker.warm and worker.assignable for worker in recycle.after)
        assert not retired & {worker.incarnation for worker in recycle.after}
        assert [
            worker.incarnation
            for sample in recycle.samples
            for worker in sample
            if worker.incarnation in retired and worker.assignable
        ] == [], f"a worker started before the {name} was assignable after it"
        assert (
            max(sum(not worker.warm for worker in sample) for sample in recycle.samples)
            <= 1
        ), f"the {name} replaced more than one worker at a time"
        assert recycle.readiness == ("restarting", "ready")
    assert final["workers"] == "ready"
