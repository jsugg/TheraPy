"""The inference child is watched while it serves, and can be frozen on demand.

A warm child is asked `hello` on a cadence; one that stops answering is
reported, made unavailable to readiness from its first miss, killed with its
process group after the configured misses, and replaced. The freeze used here
is `SIGSTOP`: the child's loop stops exactly as a native hold would stop it,
without the test-only switch. The switch's own fault — a GIL hold on the
service's loop thread — is pinned separately, refused and performed. Last, the
supervisor's own monitor finds a frozen inference loop it was never told of.

Container-only: the evidence that a hold ran on the loop thread is its OS
thread id being the pid, and the supervisor finds the inference process through
`/proc` ancestry; both are Linux facts.
"""

from __future__ import annotations

import asyncio
import io
import json
import os
import signal
import socket
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import AsyncGenerator, Callable, Iterator
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import cast

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from scripts.watchdog import Watchdog
from tests.utils.guest_relay_witness import resumed_guest_relay
from tests.utils.inference_warm import warm_hello
from tests.utils.type_contracts import HttpTestClient, WaitUntil
from therapy.inference import supervisor as supervisor_module
from therapy.inference.client import InferenceClient, InferenceUnavailable
from therapy.inference.protocol import Frame, read_frame, write_frame
from therapy.inference.supervisor import (
    UNRESPONSIVE_EVENT,
    InferenceHealth,
    InferenceSupervisor,
    LivenessSettings,
)
from therapy.observability import stall_dump
from therapy.observability.stall_dump import (
    CANARY_EVENT,
    PY_SPY_ENV,
    STALL_DUMP_EVENT,
    StallDumpMonitors,
    StallDumpSettings,
    StallEvent,
)
from therapy.server import stall_fault
from therapy.server.stall_fault import (
    INFERENCE_HELLO_PATH,
    INFERENCE_STALL_FAULT_PATH,
    STALL_FAULT_ENV,
    STALL_FAULT_PATH,
)

pytestmark = [pytest.mark.integration, pytest.mark.needs_container]

_FACTORY = "tests.suites.integration.inference_decoder_fixture:create_decoder"
_SYNTH_FACTORY = "tests.suites.integration.inference_decoder_fixture:create_synthesizer"

#: Three missed `hello`s of 0.3 s each: a frozen child is replaced in about 1 s.
_FAST = LivenessSettings(interval_s=0.1, deadline_s=0.3, misses=3)
_REPLACED_WITHIN_S = 15.0

type _Events = list[tuple[str, dict[str, object]]]


def _socket() -> Path:
    """A socket in a directory of its own: short enough to bind, never symlinked."""
    return Path(tempfile.mkdtemp(prefix="therapy-inference-", dir="/tmp")) / "s.sock"


def _fixture_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Stand-in models for every child; returns where the current child's pid is."""
    monkeypatch.setenv("THERAPY_INFERENCE_DECODER_FACTORY", _FACTORY)
    monkeypatch.setenv("THERAPY_INFERENCE_SYNTHESIZER_FACTORY", _SYNTH_FACTORY)
    monkeypatch.setenv("THERAPY_INFERENCE_FIXTURE_LOG_PATH", str(tmp_path / "log"))
    monkeypatch.setenv("THERAPY_INFERENCE_FIXTURE_RELEASE_PATH", str(tmp_path / "go"))
    pid_path = tmp_path / "child.pid"
    monkeypatch.setenv("THERAPY_INFERENCE_FIXTURE_PID_PATH", str(pid_path))
    return pid_path


def _recorded(monkeypatch: pytest.MonkeyPatch) -> _Events:
    events: _Events = []

    def record(event_name: str, **fields: object) -> None:
        events.append((event_name, fields))

    monkeypatch.setattr(supervisor_module, "emit_event", record)
    return events


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _pid(path: Path) -> int:
    return int(path.read_text())


async def _until(predicate: Callable[[], bool], message: str) -> None:
    deadline = time.monotonic() + _REPLACED_WITHIN_S
    while not predicate():
        if time.monotonic() >= deadline:
            raise AssertionError(message)
        await asyncio.sleep(0.01)


@asynccontextmanager
async def _supervised(
    pid_path: Path, states: list[bool]
) -> AsyncGenerator[tuple[InferenceSupervisor, Path]]:
    socket_path = _socket()
    supervisor = InferenceSupervisor(
        socket_path, state_changed=states.append, liveness=_FAST
    )
    task = asyncio.create_task(supervisor.run())
    try:
        await asyncio.wait_for(supervisor.wait_warm(), _REPLACED_WITHIN_S)
        await _until(pid_path.exists, "the warm child never wrote its pid")
        yield supervisor, socket_path
    finally:
        await supervisor.stop()
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task


def test_replacement_with_failed_recall_keeps_speech_but_not_full_readiness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from therapy.server import app as app_mod

    pid_path = _fixture_env(tmp_path, monkeypatch)
    switch = tmp_path / "no-recall"
    monkeypatch.setenv("THERAPY_INFERENCE_FIXTURE_DISABLE_RECALL_PATH", str(switch))
    monkeypatch.setenv("THERAPY_INFERENCE_EMBEDDER_FACTORY",
                       "tests.suites.integration.inference_recall_fixture:create_embedder_unless_disabled")
    monkeypatch.setenv("THERAPY_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)
    monkeypatch.setattr(app_mod, "_voice_gateway", object())
    monkeypatch.setattr(app_mod, "_worker_health", "ready")
    monkeypatch.setattr(app_mod, "_model_warmth", "warming")
    monkeypatch.setattr(app_mod, "_inference_readiness_active", True)
    monkeypatch.setattr(app_mod, "_local_models_warm", True)
    monkeypatch.setattr(app_mod, "_inference_warm", False)

    async def exercise() -> None:
        socket_path = _socket()
        supervisor = InferenceSupervisor(
            socket_path, liveness=_FAST,
            state_changed=app_mod._inference_state_changed,  # pyright: ignore[reportPrivateUsage]
        )
        monkeypatch.setattr(app_mod, "_inference_supervisor", supervisor)
        running = asyncio.create_task(supervisor.run())
        client = InferenceClient(socket_path)
        try:
            await asyncio.wait_for(supervisor.wait_warm(), _REPLACED_WITHIN_S)
            first = supervisor.pid
            assert first is not None
            assert first == _pid(pid_path)
            assert cast(dict[str, str], app_mod.ready()["checks"])["models"] == "ready"
            switch.touch()
            os.kill(first, signal.SIGKILL)
            await _until(
                lambda: supervisor.warm and supervisor.pid not in {first, None},
                "no speech-capable replacement",
            )
            heard = await client.transcribe(b"heard\0", no_speech=0.6, priority="live_stt")
            assert heard.text == "heard"
            body = app_mod.ready()
            checks = cast(dict[str, str], body["checks"])
            assert (body["status"], checks["models"], checks["inference"]) == (
                "unavailable", "unavailable", "degraded",
            )
        finally:
            await client.close()
            await supervisor.stop()
            running.cancel()
            await asyncio.gather(running, return_exceptions=True)

    asyncio.run(exercise())


def test_a_child_that_stops_answering_is_killed_and_replaced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pid_path = _fixture_env(tmp_path, monkeypatch)
    events = _recorded(monkeypatch)
    states: list[bool] = []
    reported: list[bool] = []

    async def exercise() -> tuple[int, int, list[tuple[InferenceHealth, bool]]]:
        async with _supervised(pid_path, states) as (supervisor, _socket_path):
            first = _pid(pid_path)
            seen: list[tuple[InferenceHealth, bool]] = [
                (supervisor.health, supervisor.unresponsive)
            ]

            async def sample() -> None:
                while True:
                    current = (supervisor.health, supervisor.unresponsive)
                    if current != seen[-1]:
                        seen.append(current)
                    await asyncio.sleep(0.002)

            sampler = asyncio.create_task(sample())
            os.kill(first, signal.SIGSTOP)
            # Waits on the sampler's record, not the live state: cancelling it the
            # moment the supervisor turns ready would drop that last transition.
            await _until(
                lambda: seen[-1] == ("ready", False) and _pid(pid_path) != first,
                "the frozen child was never replaced by a warm one",
            )
            sampler.cancel()
            # Taken before `stop`, which reports the child cold in its turn.
            reported.extend(states)
            return first, _pid(pid_path), seen

    first, second, seen = asyncio.run(exercise())

    liveness = [
        (fields["outcome"], fields["count"])
        for name, fields in events
        if name == UNRESPONSIVE_EVENT
    ]
    print(f"[liveness] first={first} second={second} seen={seen} events={liveness}")
    assert liveness == [("missed", 1), ("missed", 2), ("killed", 3)]
    for name, fields in events:
        if name == UNRESPONSIVE_EVENT:
            endpoint = fields.get("probe_end_ns")
            assert type(endpoint) is int, "the native liveness report omitted its probe endpoint"
            assert endpoint > 0
    assert seen == [
        ("ready", False),
        ("unresponsive", True),
        ("restarting", True),
        ("ready", False),
    ]
    assert second != first
    assert not _alive(first), "the frozen child outlived its replacement"
    # Warm, then cold from the first miss, then warm again with the replacement.
    assert _changes([str(state) for state in reported]) == [
        "False",
        "True",
        "False",
        "True",
    ]


def test_a_request_in_flight_to_a_frozen_child_fails_once_it_is_replaced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pid_path = _fixture_env(tmp_path, monkeypatch)
    _recorded(monkeypatch)

    async def exercise() -> tuple[InferenceUnavailable, float]:
        async with _supervised(pid_path, []) as (_supervisor, socket_path):
            client = InferenceClient(socket_path, deadline_s=15.0)
            os.kill(_pid(pid_path), signal.SIGSTOP)
            started = time.monotonic()
            try:
                await client.transcribe(b"frozen", no_speech=0.6, priority="live_stt")
            except InferenceUnavailable as exc:
                return exc, time.monotonic() - started
            finally:
                await client.close()
            raise AssertionError("a frozen child answered a request")

    failure, waited = asyncio.run(exercise())

    print(f"[liveness] kind={failure.kind} waited_s={waited:.3f}")
    assert failure.kind == "socket", "the request ran out its own deadline instead"
    assert waited < 5.0


def _changes(values: list[str]) -> list[str]:
    """`values` with consecutive repeats collapsed."""
    return [
        value
        for index, value in enumerate(values)
        if values[index - 1 : index] != [value]
    ]


def _ready_line(client: HttpTestClient) -> tuple[str, str, str]:
    body = cast("dict[str, object]", client.get("/ready").json())
    checks = cast("dict[str, object]", body["checks"])
    return (str(checks["inference"]), str(checks["tts"]), str(checks["models"]))


def test_readiness_follows_a_frozen_child_until_its_replacement_is_warm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from therapy.server import app as app_mod
    from therapy.voice.ports import VoiceGateway

    runtime_dir = Path("/tmp") / f"therapy-liveness-{uuid.uuid4().hex}"
    runtime_dir.mkdir()
    pid_path = _fixture_env(runtime_dir, monkeypatch)
    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)
    monkeypatch.setenv("THERAPY_DATA_DIR", str(runtime_dir))
    monkeypatch.setenv("THERAPY_INFERENCE_HELLO_INTERVAL_S", str(_FAST.interval_s))
    monkeypatch.setenv("THERAPY_INFERENCE_HELLO_DEADLINE_S", str(_FAST.deadline_s))
    monkeypatch.setenv("THERAPY_INFERENCE_HELLO_MISSES", str(_FAST.misses))
    monkeypatch.setattr(app_mod, "_prewarm_done", False)

    async def ready() -> bool:
        return True

    async def gateway_ready() -> None:
        app_mod._voice_gateway = cast(  # pyright: ignore[reportPrivateUsage]
            "VoiceGateway", object()
        )

    async def heap_ready() -> None:
        return None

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

    unresponsive_seen = threading.Event()
    restarting_seen = threading.Event()

    class ObservedSupervisor(InferenceSupervisor):
        # Let the real /ready request finish before the next probe or spawn can change its answer.
        async def _ask(self, client: InferenceClient, exited: asyncio.Future[int]) -> str | None:
            if self.health == "unresponsive":
                await _until(unresponsive_seen.is_set, "readiness missed the frozen child")
            return await super()._ask(client, exited)

        async def _spawn(self) -> asyncio.subprocess.Process:
            if self.ever_warm:
                await _until(restarting_seen.is_set, "readiness missed the replacement")
            return await super()._spawn()

    monkeypatch.setattr(supervisor_module, "InferenceSupervisor", ObservedSupervisor)
    monkeypatch.setenv("THERAPY_TURN_PROBE_HOST", "127.0.0.1")

    warm = ("ready", "ready", "ready")
    seen: list[tuple[str, str, str]] = []
    with TestClient(app_mod.app) as started:
        client = cast(HttpTestClient, started)
        deadline = time.monotonic() + _REPLACED_WITHIN_S
        while _ready_line(client) != warm:
            assert time.monotonic() < deadline, "readiness never saw a warm child"
            time.sleep(0.02)
        first = _pid(pid_path)
        seen.append(warm)
        os.kill(first, signal.SIGSTOP)
        deadline = time.monotonic() + _REPLACED_WITHIN_S
        while True:
            line = _ready_line(client)
            if line != seen[-1]:
                seen.append(line)
            if line[0] == "unresponsive":
                unresponsive_seen.set()
            elif line[0] == "restarting":
                restarting_seen.set()
            if line == warm and _pid(pid_path) != first:
                break
            assert time.monotonic() < deadline, f"readiness stalled at {seen}"
            time.sleep(0.01)

    print(f"[liveness] readiness={seen}")
    assert _changes([line[0] for line in seen]) == [
        "ready",
        "unresponsive",
        "restarting",
        "ready",
    ]
    assert ("unresponsive", "unavailable", "unavailable") in seen
    assert ("restarting", "unavailable", "unavailable") in seen
    assert seen[-1] == warm


#: The service's own hang bound for a decode, short enough to wait out here.
_HANG_DECODE_ENV = "THERAPY_INFERENCE_HANG_DECODE_S"
_DECODE_BOUND_S = 0.3
_REPLACED_EVENT = "inference.replaced"


def _broad_records(stream: io.StringIO, name: str) -> list[dict[str, object]]:
    """The formatted `therapy.broad` records called `name`, in order."""
    found: list[dict[str, object]] = []
    for line in stream.getvalue().splitlines():
        record = cast("dict[str, object]", json.loads(line))
        if record.get("event.name") == name:
            found.append(record)
    return found


def test_a_wedged_child_is_replaced_and_its_replacement_says_why(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, broad_log: io.StringIO
) -> None:
    """D4: a child whose decode outlives its bound ends itself as wedged; the
    request fails `wedged`, and the supervisor replaces it saying so, not as
    an unanswered `hello`."""
    pid_path = _fixture_env(tmp_path, monkeypatch)
    monkeypatch.setenv(_HANG_DECODE_ENV, str(_DECODE_BOUND_S))
    states: list[bool] = []

    async def exercise() -> tuple[str, int, int, list[tuple[InferenceHealth, bool]]]:
        async with _supervised(pid_path, states) as (supervisor, socket_path):
            first = _pid(pid_path)
            seen: list[tuple[InferenceHealth, bool]] = [
                (supervisor.health, supervisor.warm)
            ]

            async def sample() -> None:
                while True:
                    current = (supervisor.health, supervisor.warm)
                    if current != seen[-1]:
                        seen.append(current)
                    await asyncio.sleep(0.002)

            sampler = asyncio.create_task(sample())
            client = InferenceClient(socket_path, deadline_s=15.0)
            try:
                # Reddening value (HEAD): nothing bounds the decode, so it fails
                # `decode` at the fixture's own 10 s release timeout.
                await client.transcribe(b"hold", no_speech=0.6, priority="live_stt")
            except InferenceUnavailable as failure:
                kind = failure.kind
            else:
                raise AssertionError("a hung decode answered")
            finally:
                await client.close()
            assert kind == "wedged", f"the hung decode failed {kind!r}, not wedged"
            await _until(
                lambda: seen[-1] == ("ready", True) and _pid(pid_path) != first,
                "the wedged child was never replaced by a warm one",
            )
            sampler.cancel()
            return kind, first, _pid(pid_path), seen

    kind, first, second, seen = asyncio.run(exercise())

    replaced = _broad_records(broad_log, _REPLACED_EVENT)
    liveness = _broad_records(broad_log, UNRESPONSIVE_EVENT)
    print(f"[sw2-r2 replaced] kind={kind} {first}->{second} seen={seen} {replaced}")
    assert kind == "wedged"
    assert second != first
    assert not _alive(first), "the wedged child outlived its replacement"
    # Read off the formatted line: `reason` must be allow-listed to be there.
    assert [(r["outcome"], r.get("reason")) for r in replaced] == [
        ("replacing", "wedged")
    ], replaced
    assert replaced[0]["severity"] == "WARNING"
    assert liveness == [], "the replacement was the liveness check's, not the verdict's"
    # Warm, then restarting from the exit itself, then warm again.
    assert seen == [("ready", True), ("restarting", False), ("ready", True)], seen


def test_readiness_is_not_ready_from_a_wedged_childs_exit_until_its_replacement_is_warm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from therapy.inference.protocol import encode_frame
    from therapy.inference.supervisor import socket_path_for
    from therapy.server import app as app_mod
    from therapy.voice.ports import VoiceGateway

    runtime_dir = Path("/tmp") / f"therapy-wedged-{uuid.uuid4().hex}"
    runtime_dir.mkdir()
    pid_path = _fixture_env(runtime_dir, monkeypatch)
    monkeypatch.setenv(_HANG_DECODE_ENV, str(_DECODE_BOUND_S))
    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)
    monkeypatch.setenv("THERAPY_DATA_DIR", str(runtime_dir))
    monkeypatch.setattr(app_mod, "_prewarm_done", False)

    async def ready() -> bool:
        return True

    async def gateway_ready() -> None:
        app_mod._voice_gateway = cast(  # pyright: ignore[reportPrivateUsage]
            "VoiceGateway", object()
        )

    async def heap_ready() -> None:
        return None

    monkeypatch.setattr(app_mod, "_observe_model_builds", lambda: None)
    monkeypatch.setattr(app_mod, "_bring_the_voice_gateway_up", gateway_ready)
    monkeypatch.setattr(app_mod, "_preload_the_language_detector", lambda: None)
    monkeypatch.setattr(app_mod, "_warm_the_sentence_splitter", lambda: None)
    monkeypatch.setattr(app_mod, "_freeze_the_startup_heap", heap_ready)
    for name in ("_prewarm_llm", "_prewarm_memory"):
        monkeypatch.setattr(app_mod, name, ready)

    warm = ("ready", "ready", "ready")
    seen: list[tuple[str, str, str]] = []
    hung = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        with TestClient(app_mod.app) as started:
            client = cast(HttpTestClient, started)
            deadline = time.monotonic() + _REPLACED_WITHIN_S
            while _ready_line(client) != warm:
                assert time.monotonic() < deadline, "readiness never saw a warm child"
                time.sleep(0.02)
            first = _pid(pid_path)
            seen.append(warm)
            hung.connect(str(socket_path_for(runtime_dir)))
            hung.sendall(
                encode_frame(
                    {
                        "type": "transcribe",
                        "id": "hung",
                        "account_id": "default",
                        "priority": "live_stt",
                        "no_speech": 0.6,
                        "sample_rate": 16_000,
                        "deadline_s": 30.0,
                    },
                    b"hold",
                )
            )
            deadline = time.monotonic() + _REPLACED_WITHIN_S
            while True:
                line = _ready_line(client)
                if line != seen[-1]:
                    seen.append(line)
                if line == warm and _pid(pid_path) != first:
                    break
                assert time.monotonic() < deadline, f"readiness stalled at {seen}"
                time.sleep(0.01)
    finally:
        hung.close()

    print(f"[sw2-r2 readiness] {seen}")
    assert _changes([line[0] for line in seen]) == ["ready", "restarting", "ready"]
    # Reddening value: the first line after the exit still calling the service
    # ready (the replacement's backoff, read as a live child).
    assert seen[1][0] == "restarting", seen
    assert "ready" not in seen[1], f"readiness read ready with no warm child: {seen}"
    assert seen[-1] == warm


@pytest.mark.parametrize("test_mode", [True, False])
def test_the_inference_line_is_reported_in_production_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, test_mode: bool
) -> None:
    from therapy.server import app as app_mod

    class _Unanswering:
        health = "unresponsive"
        unresponsive = True

    monkeypatch.setenv("THERAPY_DATA_DIR", str(tmp_path))
    if test_mode:
        monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    else:
        monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)
    monkeypatch.setattr(app_mod, "_inference_supervisor", _Unanswering())

    checks = cast("dict[str, object]", app_mod.ready()["checks"])

    if test_mode:
        assert "inference" not in checks
        assert checks["tts"] == "disabled"
    else:
        assert (checks["inference"], checks["tts"]) == ("unresponsive", "unavailable")


# --- the test-only hold of the service's loop ---------------------------------------


@asynccontextmanager
async def _service(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> AsyncGenerator[tuple[asyncio.subprocess.Process, Path]]:
    _fixture_env(tmp_path, monkeypatch)
    socket_path = _socket()
    process = await asyncio.create_subprocess_exec(
        sys.executable, "-m", "therapy.inference", "--socket", str(socket_path)
    )
    client = InferenceClient(socket_path, deadline_s=2.0)
    try:
        await warm_hello(client)
        yield process, socket_path
    finally:
        await client.close()
        if process.returncode is None:
            with suppress(ProcessLookupError):
                process.kill()
            await process.wait()


async def _exchange(
    socket_path: Path, header: dict[str, object]
) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
    reader, writer = await asyncio.open_unix_connection(str(socket_path))
    await write_frame(writer, header)
    return reader, writer


def _hold(kind: str, seconds: float) -> dict[str, object]:
    return {"type": "stall_fault", "id": "hold", "kind": kind, "seconds": seconds}


def test_the_loop_hold_is_refused_without_its_switch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A service without the switch refuses the hold and keeps the connection. The
    waits are hang guards and time nothing: a service that held instead answers
    `stall_fault_held`, and that value is the RED. Mutation: the switch on -> RED."""
    monkeypatch.delenv(STALL_FAULT_ENV, raising=False)

    async def exercise() -> tuple[Frame, Frame]:
        async with _service(tmp_path, monkeypatch) as (_process, socket_path):
            reader, writer = await _exchange(socket_path, _hold("sleeping", 2.0))
            try:
                refused = await asyncio.wait_for(read_frame(reader), _REPLACED_WITHIN_S)
                await write_frame(writer, {"type": "hello"})
                hello = await asyncio.wait_for(read_frame(reader), _REPLACED_WITHIN_S)
            finally:
                writer.close()
            return refused, hello

    refused, hello = asyncio.run(exercise())

    assert refused.header == {
        "type": "error",
        "id": "hold",
        "kind": "unsupported",
        "payload_bytes": 0,
    }
    assert hello.header["type"] == "hello", "the refusal cost the connection"


def test_the_switched_on_hold_freezes_the_service_loop_from_a_named_frame(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(STALL_FAULT_ENV, "1")

    async def exercise() -> tuple[int, Frame, int]:
        async with _service(tmp_path, monkeypatch) as (process, socket_path):
            held_reader, held_writer = await _exchange(
                socket_path, _hold("sleeping", 1.0)
            )
            await asyncio.sleep(0.2)
            hello_reader, hello_writer = await _exchange(socket_path, {"type": "hello"})
            try:
                # Hang guards: what is asserted below is read from the witnesses.
                await asyncio.wait_for(read_frame(hello_reader), _REPLACED_WITHIN_S)
                answered_ns = time.monotonic_ns()
                held = await asyncio.wait_for(
                    read_frame(held_reader), _REPLACED_WITHIN_S
                )
            finally:
                held_writer.close()
                hello_writer.close()
            return process.pid, held, answered_ns

    pid, held, answered_ns = asyncio.run(exercise())

    witnesses = held.header
    start_ns = cast("int", witnesses["hold_start_monotonic_ns"])
    end_ns = cast("int", witnesses["hold_end_monotonic_ns"])
    assert (witnesses["type"], witnesses["function"], witnesses["pid"]) == (
        "stall_fault_held",
        "inference_held_in_c_sleeping",
        pid,
    )
    assert end_ns - start_ns >= 1_000_000_000
    assert witnesses["os_thread_id"] == pid, "the hold ran off the service's loop"
    assert witnesses["calls"] == 1
    assert answered_ns >= end_ns, "the loop answered hello while it was held"


# --- the server's test-only routes to the service ------------------------------------


def _routes(app: FastAPI) -> set[str]:
    return {str(getattr(route, "path", "")) for route in app.routes}


def test_the_inference_fault_routes_exist_only_with_their_switch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(STALL_FAULT_ENV, raising=False)
    off = FastAPI()
    assert stall_fault.install(off) is False

    monkeypatch.setenv(STALL_FAULT_ENV, "1")
    on = FastAPI()
    assert stall_fault.install(on) is True

    routes = {INFERENCE_STALL_FAULT_PATH, INFERENCE_HELLO_PATH}
    assert not routes & _routes(off)
    assert routes | {STALL_FAULT_PATH} <= _routes(on)


@pytest.fixture
def served_service(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[tuple[asyncio.subprocess.Process, Path]]:
    """A switched-on service running on a loop of its own thread."""
    monkeypatch.setenv(STALL_FAULT_ENV, "1")
    loop = asyncio.new_event_loop()
    entered: asyncio.Future[tuple[asyncio.subprocess.Process, Path]] = (
        loop.create_future()
    )
    leave = asyncio.Event()

    async def hold_open() -> None:
        async with _service(tmp_path, monkeypatch) as served:
            entered.set_result(served)
            await leave.wait()

    runner = threading.Thread(target=loop.run_until_complete, args=(hold_open(),))
    runner.start()
    try:
        served = asyncio.run_coroutine_threadsafe(_result(entered), loop).result(30)
        monkeypatch.setenv("THERAPY_INFERENCE_SOCKET", str(served[1]))
        yield served
    finally:
        loop.call_soon_threadsafe(leave.set)
        runner.join(timeout=30)
        loop.close()


async def _result(
    future: asyncio.Future[tuple[asyncio.subprocess.Process, Path]],
) -> tuple[asyncio.subprocess.Process, Path]:
    return await future


def test_the_server_route_holds_the_service_loop_and_reads_its_hello(
    served_service: tuple[asyncio.subprocess.Process, Path],
) -> None:
    process, _socket_path = served_service
    app = FastAPI()
    stall_fault.install(app)

    with TestClient(app) as raw_client:
        client = cast("HttpTestClient", raw_client)
        held = client.post(
            INFERENCE_STALL_FAULT_PATH, json={"kind": "on_cpu", "seconds": 0.3}
        )
        hello = client.get(INFERENCE_HELLO_PATH)

    assert held.status_code == 200, held.text
    body = cast("dict[str, object]", held.json())
    assert (body["function"], body["pid"], body["kind"]) == (
        "inference_held_in_c_on_cpu",
        process.pid,
        "on_cpu",
    )
    assert (
        cast("int", body["hold_end_monotonic_ns"])
        - cast("int", body["hold_start_monotonic_ns"])
        >= 300_000_000
    )
    assert hello.status_code == 200, hello.text
    assert cast("dict[str, object]", hello.json())["pid"] == process.pid


def test_a_service_killed_during_a_routed_hold_is_reported_lost(
    served_service: tuple[asyncio.subprocess.Process, Path],
) -> None:
    process, _socket_path = served_service
    app = FastAPI()
    stall_fault.install(app)
    killer = threading.Timer(0.5, os.kill, args=(process.pid, signal.SIGKILL))

    with TestClient(app) as raw_client:
        client = cast("HttpTestClient", raw_client)
        killer.start()
        try:
            lost = client.post(
                INFERENCE_STALL_FAULT_PATH, json={"kind": "sleeping", "seconds": 10.0}
            )
        finally:
            killer.cancel()

    assert lost.status_code == 502, lost.text
    assert cast("dict[str, object]", lost.json())["detail"] == {
        "reason": "inference_lost"
    }


# --- the supervisor's monitor of the inference loop -----------------------------------

#: What `py-spy dump --json` prints for any pid: one thread, holding the GIL.
_FAKE_PY_SPY = """\
import json, sys
args = sys.argv[1:]
pid = int(args[args.index("--pid") + 1])
print(json.dumps([{"thread_id": 1, "os_thread_id": pid, "thread_name": "MainThread",
    "active": True, "owns_gil": True, "frames": [{"name": "frozen",
    "filename": "fake.py", "short_filename": "fake.py", "line": 1}]}]))
"""

#: Keep beating until the driver sees the real canary beside a parked relay.
_FREEZING_INFERENCE_LOOP = """\
import os, sys, time
from therapy.observability.stall_dump import SupervisorChannel
channel = SupervisorChannel.from_env(lambda pid, declaration: None, "inference")
with open(sys.argv[1], "w") as handle:
    handle.write(str(os.getpid()))
while not os.path.exists(sys.argv[2]):
    channel.beat(time.monotonic_ns())
    time.sleep(0.05)
time.sleep(600)
"""

#: The server: it starts the inference process, as the real one does, and
#: beats on time itself.
_SERVER_STARTING_AN_INFERENCE_LOOP = """\
import subprocess, sys, time
from therapy.observability.stall_dump import SupervisorChannel
channel = SupervisorChannel.from_env(lambda pid, declaration: None)
subprocess.Popen([sys.executable, "-c", sys.argv[1], sys.argv[2], sys.argv[3]])
while True:
    channel.beat(time.monotonic_ns())
    time.sleep(0.02)
"""


def test_the_inference_loop_the_server_started_is_dumped_by_its_own_monitor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, wait_until: WaitUntil
) -> None:
    """Dump inference while the relay is parked, then require a newer publication."""
    from therapy.observability.stall_evidence import GuestPulse, read_guest_pulse

    py_spy = tmp_path / "py-spy"
    py_spy.write_text(f"#!{sys.executable}\n{_FAKE_PY_SPY}")
    py_spy.chmod(0o755)
    monkeypatch.setenv(PY_SPY_ENV, str(py_spy))
    pid_file = tmp_path / "inference.pid"
    freeze_inference = tmp_path / "freeze-inference"
    relay = tmp_path / "stall-evidence.json"
    events: list[StallEvent] = []
    parked: list[GuestPulse] = []
    release_relay = threading.Event()
    real_write = stall_dump.write_guest_pulse

    def park_first_complete_sample(path: Path, sample: GuestPulse) -> None:
        if not parked:
            server = sample.loops.get("server")
            inference = sample.loops.get("inference")
            if server is None or inference is None or not inference.beat_ns < server.beat_ns <= sample.observed_ns:
                return
            parked.append(sample)
            release_relay.wait()
        real_write(path, sample)

    monkeypatch.setattr(stall_dump, "write_guest_pulse", park_first_complete_sample)
    monitors = StallDumpMonitors.for_each_loop(
        StallDumpSettings(
            dump_after_s=0.2, native_after_s=30.0, poll_s=0.05, heartbeat_dir=tmp_path
        ),
        emit=events.append,
        first_beat_s=30.0,
        guest_evidence_path=relay,
    )
    watchdog = Watchdog(
        cmd=[
            sys.executable,
            "-c",
            _SERVER_STARTING_AN_INFERENCE_LOOP,
            _FREEZING_INFERENCE_LOOP,
            str(pid_file),
            str(freeze_inference),
        ],
        url="http://127.0.0.1:9/health",
        interval=60.0,
        timeout=0.1,
        max_failures=3,
        grace=60.0,
        stall_dumps=monitors,
    )

    def dumped(pid: int) -> list[StallEvent]:
        return [
            event
            for event in list(events)
            if event.name == STALL_DUMP_EVENT
            and event.outcome == "success"
            and event.fields.get("pid") == pid
        ]

    def canaries(pid: int) -> list[StallEvent]:
        return [event for event in events if event.name == CANARY_EVENT and event.fields.get("pid") == pid]

    evidence: list[GuestPulse] = []

    def saw_a_guest_witness(pid: int) -> bool:
        sample = read_guest_pulse(relay)
        if sample is None or not resumed_guest_relay(parked[0], sample, inference_pid=pid):
            return False
        evidence.append(sample)
        return True

    primary = monitors.monitors[0]

    def primary_polled_a_new_beat() -> bool:
        with primary._lock:  # pyright: ignore[reportPrivateUsage]
            beat = primary._child.last_beat_ns  # pyright: ignore[reportPrivateUsage]
        return bool(parked) and beat is not None and beat > parked[0].loops["server"].beat_ns

    monitors.start()
    try:
        watchdog.start_child()
        child = watchdog.child
        assert child is not None
        wait_until(
            lambda: pid_file.exists() and pid_file.read_text() != "", timeout=10.0
        )
        inference_pid = int(pid_file.read_text())
        # The same dump/relay window covers parking, primary progress and publication.
        witness_deadline = time.monotonic() + 20.0
        wait_until(lambda: bool(parked), timeout=witness_deadline - time.monotonic())
        assert parked[0].loops["inference"].identity[0] == inference_pid
        assert parked[0].loops["server"].identity[0] == child.pid
        wait_until(
            lambda: any(event.outcome == "success" for event in canaries(inference_pid)),
            timeout=witness_deadline - time.monotonic(),
        )
        assert not dumped(inference_pid), "the inference dump preceded the controlled freeze"
        freeze_inference.touch()
        try:
            wait_until(
                lambda: bool(dumped(inference_pid)) and primary_polled_a_new_beat(),
                timeout=witness_deadline - time.monotonic(),
            )
        except AssertionError as exc:
            raise AssertionError("primary did not poll a new heartbeat while the guest relay was parked") from exc
        release_relay.set()
        try:
            wait_until(
                lambda: bool(dumped(inference_pid)) and saw_a_guest_witness(inference_pid),
                timeout=witness_deadline - time.monotonic(),
            )
        except AssertionError as exc:
            raise AssertionError("the relay did not publish a newer sequence and beat after release") from exc
    finally:
        release_relay.set()
        watchdog.stop_child()
        monitors.stop()

    dump = dumped(inference_pid)[0]
    assert inference_pid != child.pid
    assert [(event.outcome, event.fields["role"]) for event in canaries(inference_pid)] == [
        ("success", "inference")
    ]
    assert (dump.fields["role"], dump.fields["reason"]) == ("inference", "threshold")
    assert not dumped(child.pid), "the server beat on time and was dumped anyway"
    assert evidence[-1].loops["server"].identity[0] == child.pid
