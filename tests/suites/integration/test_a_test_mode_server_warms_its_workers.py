"""A test-mode server warms its conversation workers, as a production one does.

C2 §6.4 and §9 S6. Until S6 test mode started no worker pool, so no test-mode
lane could ever exercise the dispatch that S7 moves every conversation onto.
From S6 a test-mode server runs `THERAPY_VOICE_WORKERS` real worker processes,
each paying every warm step a test-mode connection would otherwise pay on its
first build: the observers, the pipeline import, the hot modules, the DTLS
certificates, the SCTP timers and turn detection. Smart-turn IS built in test
mode (`user_aggregator_params` is unconditional); only Silero is not, because a
test-mode connection hears through a stand-in. Test mode starts no inference
service, so a worker's `inference` check reads `not_applicable` instead of
waiting on a socket nobody configured.

Two shapes. The server: `python -m therapy.server` in test mode with the
environment `e2e_server` gives it (`tests/utils/isolated_server.py`), read from
outside through `/ready`, its log and each worker's control socket. The load
check: a FRESH interpreter, because the smart-turn session (`pipeline.py`
`_smart_turn_session`) and the serving flag (`observability/inference_loads.py`
`_serving`) are process globals that any earlier test in this process may have
set already.

Container-only: real worker processes, and the pipecat stack.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import pytest

from therapy.voice.workers.client import WorkerClient, WorkerUnavailable

pytestmark = [pytest.mark.integration, pytest.mark.needs_container]

#: Set explicitly, so the count asserted is the count configured.
_WORKERS = 2
#: The spec's hang bound for a test-mode start (C2 §6.4); not a budget.
_HANG_BOUND_S = 60.0
#: SIGTERM to exit: shutdown stops each worker, TERM then KILL 5 s on.
_STOP_WITHIN_S = 20.0
#: One fresh interpreter's real test-mode warm-up plus one pipeline build.
_FRESH_WITHIN_S = 120.0
#: Inherited by neither process: the lane's stand-in worker warm-up would
#: replace the real one under test, and test mode configures no inference.
_NOT_INHERITED = ("THERAPY_WORKER_WARMUP_FACTORY", "THERAPY_INFERENCE_SOCKET")
#: The only models a test-mode worker's warm-up may build: the smart-turn
#: session every connection's analyzer runs over, and the sentence splitter.
_ALLOWED_WARM_BUILDS = frozenset(
    {
        ("inference.session.load", "smart-turn"),
        ("nlp.sentence_model.load", "punkt_tab/english"),
    }
)


def _test_mode_environment(data_dir: Path) -> dict[str, str]:
    environment = {
        key: value for key, value in os.environ.items() if key not in _NOT_INHERITED
    }
    return environment | {
        "THERAPY_DATA_DIR": str(data_dir),
        "THERAPY_TEST_MODE": "1",
        "THERAPY_ENVIRONMENT": "test",
        "THERAPY_VOICE_WORKERS": str(_WORKERS),
        "THERAPY_INTERACTION_BACKEND": "journal",
        "THERAPY_OTEL_ENABLED": "0",
        "THERAPY_RECONNECT_GRACE_SECS": "0.05",
        "PYTHONUNBUFFERED": "1",
        "PYTHONFAULTHANDLER": "1",
    }


def _records(log_path: Path) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            decoded = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(decoded, dict):
            records.append(cast("dict[str, object]", decoded))
    return records


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return cast("int", probe.getsockname()[1])


def _readiness(base_url: str) -> tuple[int, dict[str, object]] | None:
    try:
        with urllib.request.urlopen(f"{base_url}/ready", timeout=5) as response:
            status = cast("int", response.status)
            return status, cast("dict[str, object]", json.loads(response.read()))
    except (OSError, ValueError):
        return None


async def _hello(socket_path: Path) -> dict[str, object]:
    client = WorkerClient(socket_path, worker_count=_WORKERS)
    try:
        return await client.hello(deadline_s=5.0)
    except WorkerUnavailable as exc:
        return {"unavailable": exc.kind}
    finally:
        await client.close()


async def _hellos(socket_paths: list[Path]) -> list[dict[str, object]]:
    return [await _hello(path) for path in socket_paths]


@dataclass(frozen=True, slots=True)
class _Server:
    base_url: str
    log_path: Path
    #: The server's TMPDIR: its worker pool's socket directory is made in here.
    socket_root: Path
    process: subprocess.Popen[bytes]
    started: float


@pytest.fixture
def test_mode_server(tmp_path: Path) -> Iterator[_Server]:
    """`python -m therapy.server` in test mode, as `e2e_server` starts it."""
    # Short, so every worker's socket path stays far inside AF_UNIX's 108 bytes.
    socket_root = Path(tempfile.mkdtemp(prefix="s6-", dir="/tmp"))
    port = _free_port()
    environment = _test_mode_environment(tmp_path / "data") | {
        "THERAPY_HOST": "127.0.0.1",
        "THERAPY_PORT": str(port),
        "THERAPY_STALL_THRESHOLD_MS": "100",
        "THERAPY_STALL_POLL_MS": "25",
        # `/ready` probes the relay; nothing listens here, so it fails at once.
        "THERAPY_TURN_PROBE_HOST": "127.0.0.1",
        "TMPDIR": str(socket_root),
    }
    (tmp_path / "data").mkdir()
    log_path = tmp_path / "server.log"
    with log_path.open("wb") as log:
        process = subprocess.Popen(
            [sys.executable, "-m", "therapy.server"],
            env=environment,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    try:
        yield _Server(
            base_url=f"http://127.0.0.1:{port}",
            log_path=log_path,
            socket_root=socket_root,
            process=process,
            started=time.monotonic(),
        )
    finally:
        if process.poll() is None:
            process.send_signal(signal.SIGTERM)
        try:
            process.wait(timeout=_STOP_WITHIN_S)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        shutil.rmtree(socket_root, ignore_errors=True)


def test_a_test_mode_server_reads_ready_once_each_of_its_workers_is_warm(
    test_mode_server: _Server,
) -> None:
    """`THERAPY_VOICE_WORKERS` warm workers, each warm without an inference service.

    Observation window (G-17): opens at the server process's start and closes
    at the first `/ready` that reads `voice: ready` with `workers` settled
    (`ready` or `unavailable`) or absent, or at the 60 s hang bound. Every
    `worker.warm` and `models.serving` record the server's log holds at that
    moment counts. Each worker's `hello` is asked once, over its own control
    socket, right after the window closes. The deciding values are printed
    before anything is asserted, and the time to the window's close is the
    test-mode warm-up the spec asks S6 to record.

    RED at 9a246e1: test mode starts no pool, so `/ready` has no `workers` line
    at all. Mutation: run `_hear_from_inference` in test mode -> every worker
    fails its warm-up with `not_configured`, `workers: unavailable` -> RED.
    """
    server = test_mode_server
    deadline = server.started + _HANG_BOUND_S
    answer: tuple[int, dict[str, object]] | None = None
    checks: dict[str, object] = {}
    while time.monotonic() < deadline and server.process.poll() is None:
        answer = _readiness(server.base_url) or answer
        if answer is not None:
            checks = cast("dict[str, object]", answer[1].get("checks", {}))
            settled = checks.get("workers", "absent") in (
                "ready",
                "unavailable",
                "absent",
            )
            if checks.get("voice") == "ready" and settled:
                break
        time.sleep(0.25)
    elapsed_s = time.monotonic() - server.started
    records = _records(server.log_path)
    sockets = sorted(server.socket_root.glob("therapy-workers-*/worker-*.sock"))
    hellos = asyncio.run(_hellos(sockets))

    warm_records = [r for r in records if r.get("event.name") == "worker.warm"]
    serving = [
        r
        for r in records
        if r.get("event.name") == "models.serving" and r.get("component") == "worker"
    ]
    deciding = {
        "elapsed_s": round(elapsed_s, 1),
        "server_exit": server.process.poll(),
        "ready_status": None if answer is None else answer[0],
        "workers_readiness": checks.get("workers", "absent"),
        "voice_readiness": checks.get("voice"),
        "warm": [
            {
                "index": r.get("index"),
                "outcome": r.get("outcome"),
                "error_type": r.get("error.type"),
                "phase_ms": r.get("phase_ms"),
                "rss_mb": r.get("rss_mb"),
            }
            for r in warm_records
        ],
        "serving_indexes": sorted(str(r.get("index")) for r in serving),
        "hellos": [
            {
                "index": h.get("index"),
                "warm": h.get("warm"),
                "checks": h.get("checks"),
                "unavailable": h.get("unavailable"),
            }
            for h in hellos
        ],
    }
    print("S6_TEST_MODE_WORKERS " + json.dumps(deciding, sort_keys=True), flush=True)

    expected = [str(index) for index in range(1, _WORKERS + 1)]
    assert checks.get("workers", "absent") == "ready", (
        "the test-mode server's workers did not read ready: "
        f"{checks.get('workers', 'absent')}"
    )
    assert [r.get("outcome") for r in warm_records] == ["success"] * _WORKERS, (
        "not exactly one successful warm-up per configured worker"
    )
    assert sorted(str(r.get("index")) for r in warm_records) == expected
    assert all("turn_detection=" in str(r.get("phase_ms")) for r in warm_records), (
        "a test-mode worker skipped turn detection, which every test-mode build needs"
    )
    assert deciding["serving_indexes"] == expected, (
        "a warm test-mode worker never declared it was serving"
    )
    assert len(hellos) == _WORKERS, "not one control socket per configured worker"
    for hello in hellos:
        hello_checks = cast("dict[str, object]", hello.get("checks") or {})
        assert hello.get("warm") is True, f"worker hello not warm: {hello}"
        assert hello_checks.get("inference") == "not_applicable", (
            f"a test-mode worker's inference check is not `not_applicable`: {hello}"
        )
        assert {
            name: state
            for name, state in hello_checks.items()
            if name != "inference" and state != "ready"
        } == {}, f"a warm-up check of a warm test-mode worker is not ready: {hello}"


#: A fresh interpreter: a test-mode worker's real warm-up, then the pipeline a
#: test-mode connection builds, with every observed model build recorded. The
#: transport and runner are the integration lane's stand-ins
#: (`test_a_failed_second_start_leaves_the_first_pipeline_its_session.py`); the
#: runner ends the pipeline as soon as it runs.
_FRESH_TEST_MODE_WORKER = r"""
import asyncio, json, tempfile
from dataclasses import dataclass
from pathlib import Path

from therapy.observability import inference_loads

loads = []
announce = inference_loads.emit_event


def record(name, **fields):
    if name.endswith(".load"):
        loads.append([name, str(fields.get("operation")), str(fields.get("artifact"))])
    announce(name, **fields)


inference_loads.emit_event = record

from therapy.voice.workers.service import WorkerService


async def warm():
    socket_path = Path(tempfile.mkdtemp(prefix="s6-", dir="/tmp")) / "w.sock"
    service = WorkerService(socket_path, index=1, worker_count=1)
    await service._warm_process()
    return service._warm, dict(service._checks)


warm, checks = asyncio.run(warm())
warm_loads = list(loads)
del loads[:]

from pipecat.frames.frames import EndFrame
from pipecat.pipeline.runner import WorkerRunner
from pipecat.processors.frame_processor import FrameProcessor

from therapy.integrations.pipecat import pipeline


class PassThrough(FrameProcessor):
    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)


class Transport:
    def __init__(self, *, webrtc_connection, params):
        self.webrtc_connection = webrtc_connection
        self._input = PassThrough()
        self._output = PassThrough()

    def input(self):
        return self._input

    def output(self):
        return self._output

    def event_handler(self, event):
        return lambda handler: handler

    def remove_event_handler(self, event, handler):
        pass


class EndingRunner:
    def __init__(self, *, handle_sigint):
        self._runner = WorkerRunner(handle_sigint=handle_sigint)
        self._worker = None

    async def add_workers(self, worker):
        self._worker = worker
        await self._runner.add_workers(worker)

    async def run(self):
        async def end():
            await asyncio.sleep(0.2)
            await self._worker.queue_frames([EndFrame()])

        ending = asyncio.create_task(end())
        try:
            await self._runner.run()
        finally:
            await ending


@dataclass(frozen=True, eq=False)
class Connection:
    pc_id: str


analyzers = []
build_analyzer = pipeline._smart_turn_analyzer


def counted_analyzer():
    analyzers.append(1)
    return build_analyzer()


pipeline._smart_turn_analyzer = counted_analyzer
pipeline.SmallWebRTCTransport = Transport
pipeline.WorkerRunner = EndingRunner


async def connect():
    await pipeline.run_bot(Connection("s6-fresh-test-mode-worker"), new_session=True)
    await pipeline.drain_session_finalizers(5.0)


asyncio.run(connect())
print("S6_FRESH_WORKER " + json.dumps({
    "warm": warm,
    "checks": checks,
    "warm_loads": warm_loads,
    "build_loads": loads,
    "analyzers_built": len(analyzers),
}), flush=True)
"""


@pytest.fixture(scope="module")
def fresh_test_mode_worker(
    tmp_path_factory: pytest.TempPathFactory,
) -> dict[str, object]:
    """What one fresh test-mode worker built while warming, then while connecting."""
    data_dir = tmp_path_factory.mktemp("s6-fresh-data")
    done = subprocess.run(
        [sys.executable, "-c", _FRESH_TEST_MODE_WORKER],
        env=_test_mode_environment(data_dir),
        capture_output=True,
        text=True,
        timeout=_FRESH_WITHIN_S,
        check=False,
    )
    lines = [
        line for line in done.stdout.splitlines() if line.startswith("S6_FRESH_WORKER ")
    ]
    assert lines, (
        f"the fresh interpreter reported nothing (exit {done.returncode}): "
        f"{done.stderr[-2000:]}"
    )
    return cast(
        "dict[str, object]", json.loads(lines[-1].removeprefix("S6_FRESH_WORKER "))
    )


def _kind(load: object) -> tuple[str, str]:
    name, _operation, artifact = cast("list[str]", load)
    return name, "smart-turn" if artifact.startswith("smart-turn") else artifact


def test_a_test_mode_connection_builds_no_model_once_its_worker_is_warm(
    fresh_test_mode_worker: dict[str, object],
) -> None:
    """Turn detection is prewarmed in a test-mode worker: its build loads nothing.

    Observation window (G-17): a fresh interpreter, from the end of the worker's
    real test-mode warm-up (serving declared) to the end of one test-mode
    `run_bot` and its finalizer drain. Every observed model build in it counts
    (`inference.session.load`, `nlp.sentence_model.load`); one labelled
    `operation=connection` is one a caller would wait through. The deciding
    values are printed before anything is asserted.

    RED at 9a246e1: the test-mode warm-up fails at the inference hello
    (`not_configured`), so the worker is never warm. Mutation: skip
    `turn_detection` in test mode -> the build constructs the smart-turn
    session on the request path -> `inference.session.load operation=connection`
    -> RED.
    """
    worker = fresh_test_mode_worker
    checks = cast("dict[str, object]", worker["checks"])
    build_loads = cast("list[list[str]]", worker["build_loads"])
    deciding = {
        "warm": worker["warm"],
        "checks": checks,
        "analyzers_built": worker["analyzers_built"],
        "build_loads": build_loads,
    }
    print("S6_FRESH_BUILD " + json.dumps(deciding, sort_keys=True), flush=True)

    assert worker["warm"] is True, f"the test-mode worker never turned warm: {checks}"
    assert checks.get("inference") == "not_applicable"
    assert cast("int", worker["analyzers_built"]) >= 1, (
        "the build never reached the turn analyzer: nothing here was measured"
    )
    assert [load for load in build_loads if load[1] == "connection"] == [], (
        "a test-mode connection built a model its worker should have built warm"
    )


def test_a_test_mode_worker_builds_only_the_models_its_connections_use(
    fresh_test_mode_worker: dict[str, object],
) -> None:
    """Smart-turn and the sentence splitter, and nothing a test-mode build skips.

    Observation window (G-17): the same fresh interpreter, from its start to
    the end of the worker's test-mode warm-up. Every observed model build in it
    counts. The deciding values are printed before anything is asserted.

    RED at 9a246e1: the warm-up builds Silero, which no test-mode connection
    uses (it hears through a stand-in). Mutation: build Silero in test mode
    (`prewarm_turn_detection()` without `silero=False`) -> `silero_vad.onnx`
    -> RED.
    """
    warm_loads = cast("list[list[str]]", fresh_test_mode_worker["warm_loads"])
    kinds = {_kind(load) for load in warm_loads}
    print(
        "S6_FRESH_WARM "
        + json.dumps(
            {"warm_loads": warm_loads, "kinds": sorted(kinds)}, sort_keys=True
        ),
        flush=True,
    )

    assert ("inference.session.load", "smart-turn") in kinds, (
        "the warm-up built no smart-turn session: the observer saw nothing"
    )
    assert kinds <= _ALLOWED_WARM_BUILDS, (
        f"a test-mode worker built {sorted(kinds - _ALLOWED_WARM_BUILDS)}, which no "
        "test-mode connection uses"
    )
    assert {load[1] for load in warm_loads} == {"startup"}
