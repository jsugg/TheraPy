"""Housekeeping in one worker gives way to an owner waiting in another (C2 LD22, S7h).

The spec's arbitration test, through real processes. Main is the real dispatcher in
this process, with its arbiter; the workers are two `python -m therapy.voice.workers`.
Worker 1 runs in test mode and hosts conversation B, live over aiortc. Worker 2 is a
production worker, warm against a stand-in inference service, and closes a session
on main's `finalize_start`, its model calls reaching a stub this test answers. B's
floor is taken through worker 1's `floor` seam, under B's slot, as B's pipeline
takes it; B's turn is told through its `attention`, the same way.

Each process has its own `floor` and `attention`, so all worker 2 knows of B is
what main told it: that is what each assert here reds on.

**Observation windows (G-17).** Each test's opens at its `finalize_start` and closes
at the model call it waits for, or at that call's end. A deferral's witness is worker
2's own `finalizer.gave_way`; a call held for a grant, main's `voice.arbitration`
`asked`; a call that went, the stub's own record of it. Main's decisions and the
stub's calls are put in order by main's own log, where each call notes its place.

Container-only: real worker processes, and the pipecat stack.
"""

from __future__ import annotations

import asyncio
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from collections.abc import AsyncGenerator, Callable, Mapping
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Final, cast

import pytest
from aiortc import RTCConfiguration, RTCPeerConnection, RTCSessionDescription

from therapy.inference.client import InferenceClient, InferenceUnavailable
from therapy.memory import MemoryStore
from therapy.memory.lease import LeaseClock, SessionStanding
from therapy.memory.summarizer import SUMMARY_PROMPT, complete
from therapy.observability.model import InteractionOperation
from therapy.observability.telemetry import outbound_tls_context
from therapy.voice import attention, foreground
from therapy.voice.contracts import OfferOrderingToken, SessionTarget, WebRTCOffer
from therapy.voice.fence import DEFAULT_ACCOUNT_ID
from therapy.voice.lifecycle_seams import LIFECYCLE_FAULT_ENV
from therapy.voice.push import PushLedger
from therapy.voice.workers.arbitration import ArbitrationBounds
from therapy.voice.workers.client import WorkerClient, WorkerUnavailable
from therapy.voice.workers.dispatch_state import (
    AccountId,
    Incarnation,
    SessionId,
    SlotAddress,
    SlotId,
    WorkerIndex,
)
from therapy.voice.workers.dispatcher import WorkerDispatcher
from therapy.voice.workers.finalization import CLOSING_EVENT

pytestmark = [pytest.mark.integration, pytest.mark.needs_container]

_WORKERS: Final = 2
_CONVERSATION: Final = 1
_CLOSING: Final = 2
#: A real warm-up of each process on a loaded host, as the S7e carrier allows.
_WARM_WITHIN_S: Final = 120.0
#: Liveness only, across the whole scenario after startup. No per-step latency
#: contract: the assertions below test TTL/settle lower bounds and causal order.
_SCENARIO_HANG_GUARD_S: Final = 120.0
_STOP_WITHIN_S: Final = 10.0
#: Long enough that no hold here ends on its own unless a test says so.
_HOLD_S: Final = 60
#: An orphan's TTL: short, and well clear of the steps around it.
_ORPHAN_TTL_S: Final = 2
#: Main's waits, but for a connect's and a settle's, which here would only stand in
#: the way of the one being tested.
_BRIEF: Final = ArbitrationBounds(
    connecting_s=0.2, settle_s=0.2, quiet_s=90.0, wait_s=300.0, queue_s=300.0
)
#: A settle long enough to tell from the steps around it, short enough to wait out.
_SETTLE_S: Final = 3.0
#: A connect window no warm-up on a loaded host can outlast (the real one is 45 s).
_CONNECTING_S: Final = 600.0
_PAGE_B: Final = "page-b"
_OWNER: Final = AccountId(DEFAULT_ACCOUNT_ID)
#: A slot long over, as every `finalize_start` names one (R16).
_OVER: Final = SlotId(9_000)
_NOT_INHERITED: Final = ("THERAPY_TEST_MODE", "THERAPY_INFERENCE_SOCKET")


@dataclass(eq=False, slots=True)
class _Call:
    """One model call as the stub received it."""

    kind: str
    at: float
    #: How far main's own log had got when it arrived: it came after every record
    #: ending at or before this offset (`_logged`).
    logged: int = -1
    answer: asyncio.Event = field(default_factory=asyncio.Event)
    hung_up: asyncio.Event = field(default_factory=asyncio.Event)


class _Model:
    """The model server the closing worker calls; a call waits until let go."""

    def __init__(self) -> None:
        self.calls: list[_Call] = []
        self.answering = True
        self.url = ""
        #: Main's log, which each call notes its place in as it arrives.
        self.log: io.StringIO | None = None
        self._server: asyncio.Server | None = None

    async def start(self) -> str:
        self._server = await asyncio.start_server(self._serve, "127.0.0.1", 0)
        port = cast(tuple[str, int], self._server.sockets[0].getsockname())[1]
        self.url = f"http://127.0.0.1:{port}/v1"
        return self.url

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()

    async def _serve(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            head = await reader.readuntil(b"\r\n\r\n")
            length = next(
                int(line.split(b":", 1)[1])
                for line in head.split(b"\r\n")
                if line.lower().startswith(b"content-length:")
            )
            request = json.loads(await reader.readexactly(length))
            system = cast(str, request["messages"][0]["content"])
            call = _Call(
                "summary" if system == SUMMARY_PROMPT else "later",
                time.monotonic(),
                -1 if self.log is None else len(self.log.getvalue()),
            )
            self.calls.append(call)
            if not self.answering:
                hang_up = asyncio.ensure_future(reader.read(1))
                answered = asyncio.ensure_future(call.answer.wait())
                await asyncio.wait(
                    {hang_up, answered}, return_when=asyncio.FIRST_COMPLETED
                )
                answered.cancel()
                if hang_up.done():
                    call.hung_up.set()
                    return
                hang_up.cancel()
            body = json.dumps(
                {
                    "id": uuid.uuid4().hex,
                    "model": "stub",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "Noted."},
                            "finish_reason": "stop",
                        }
                    ],
                }
            ).encode()
            writer.write(
                b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                + f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode()
                + body
            )
            await writer.drain()
        except (asyncio.IncompleteReadError, ConnectionError):
            return
        finally:
            writer.close()


@dataclass(frozen=True, slots=True)
class _Process:
    process: subprocess.Popen[bytes]
    socket_path: Path
    log_path: Path

    def records(self) -> list[dict[str, object]]:
        found: list[dict[str, object]] = []
        for line in self.log_path.read_text(errors="replace").splitlines():
            with suppress(json.JSONDecodeError):
                record: object = json.loads(line)
                if isinstance(record, dict):
                    found.append(cast("dict[str, object]", record))
        return found

    def stop(self) -> None:
        self.process.terminate()
        try:
            self.process.wait(_STOP_WITHIN_S)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()


def _spawn(
    directory: Path, name: str, argv: list[str], environment: Mapping[str, str]
) -> _Process:
    socket_path, log_path = directory / f"{name}.sock", directory / f"{name}.log"
    with log_path.open("wb") as log:
        process = subprocess.Popen(
            [sys.executable, "-m", *argv, "--socket", str(socket_path)],
            env=dict(environment),
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    return _Process(process, socket_path, log_path)


async def _until(condition: Callable[[], bool], what: str) -> None:
    """Wait for the witness under `_running`'s shared scenario hang guard."""
    try:
        while not condition():
            await asyncio.sleep(0.01)
    except asyncio.CancelledError as exc:
        exc.add_note(f"waiting for: {what}")
        raise


async def _warm(process: _Process, index: int) -> str:
    """Hello until warm, as the supervisor asks; the incarnation it answers as."""
    deadline = time.monotonic() + _WARM_WITHIN_S
    while True:
        client = WorkerClient(process.socket_path, worker_count=_WORKERS)
        try:
            hello = await client.hello(deadline_s=5.0)
        except WorkerUnavailable:
            hello = {}
        finally:
            await client.close()
        if hello.get("warm") is True:
            assert hello["index"] == index
            return cast(str, hello["incarnation"])
        assert process.process.poll() is None, f"worker {index} exited while warming"
        assert time.monotonic() < deadline, f"worker {index} never warmed: {hello!r}"
        await asyncio.sleep(0.1)


async def _inference_warm(process: _Process) -> None:
    deadline = time.monotonic() + _WARM_WITHIN_S
    client = InferenceClient(str(process.socket_path), deadline_s=5.0)
    try:
        while True:
            try:
                hello = await client.hello(deadline_s=5.0)
            except InferenceUnavailable:
                hello = {}
            if hello.get("warm") is True:
                return
            assert time.monotonic() < deadline, "the inference stand-in never warmed"
            await asyncio.sleep(0.1)
    finally:
        await client.close()


class _NoHome:
    """Main's own process closes nothing here: every closing is a worker's."""

    def session_standing(self, session_id: str) -> SessionStanding:
        del session_id
        return SessionStanding(lease_g=0, is_open=True)

    def start(self, session_id: str, done: Callable[[], None]) -> None:
        del session_id, done

    def cancel(self, session_id: str) -> bool:
        del session_id
        return False


def _nothing(_value: str) -> int:
    return 0


@dataclass(eq=False, slots=True)
class _Main:
    """Main, the workers it reaches, and the model the closing worker calls."""

    dispatcher: WorkerDispatcher
    model: _Model
    store: MemoryStore
    boot_id: str
    workers: dict[int, _Process]
    incarnations: dict[int, str] = field(default_factory=dict[int, str])
    peers: list[RTCPeerConnection] = field(default_factory=list[RTCPeerConnection])
    #: What B's page heard on its channel, in order.
    heard: list[str] = field(default_factory=list[str])

    async def attach(self, index: int) -> None:
        process = self.workers[index]
        incarnation = self.incarnations[index]
        self.dispatcher.worker_warm(
            index, incarnation, process.socket_path, self.boot_id, said_warm=True
        )
        await _until(
            lambda: any(host.index == index for host in self.dispatcher.host_lanes()),
            f"main attached worker {index}",
        )
        if index == _CLOSING:
            modules = await self.dispatcher.module_report(
                "therapy.integrations.pipecat.pipeline"
            )
            closing = [entry for entry in modules if entry["index"] == _CLOSING]
            assert closing == [{"index": _CLOSING, "loaded": True}], (
                f"closing worker entered the arbitration window cold: {closing}"
            )

    async def conversation_b(self) -> RTCPeerConnection:
        """B, live in the one worker attached: T1 to T5b, all main's own decisions."""
        peer = RTCPeerConnection(RTCConfiguration(iceServers=[]))
        self.peers.append(peer)
        peer.addTransceiver("audio", direction="sendrecv")
        peer.addTransceiver("video", direction="sendrecv")
        peer.createDataChannel("chat").on("message", self._heard)
        await peer.setLocalDescription(await peer.createOffer())
        answer = await self.dispatcher.negotiate(
            WebRTCOffer(sdp=peer.localDescription.sdp, type="offer"),
            SessionTarget(session_id=None, new_session=True),
            OfferOrderingToken(_PAGE_B, 1),
        )
        await peer.setRemoteDescription(RTCSessionDescription(answer.sdp, "answer"))
        await _until(self._b_is_live, "B live")
        return peer

    def _heard(self, message: str | bytes) -> None:
        self.heard.append(message if isinstance(message, str) else message.decode())

    def pipeline_signalled(self, kind: str) -> bool:
        """Whether B's page heard its pipeline send this signalling message."""
        for message in self.heard:
            with suppress(json.JSONDecodeError):
                signal = cast("dict[str, object]", json.loads(message))
                inner = signal.get("message")
                if signal.get("type") == "signalling" and isinstance(inner, dict):
                    if cast("dict[str, object]", inner).get("type") == kind:
                        return True
        return False

    def _b_is_live(self) -> bool:
        return any(
            host.index == _CONVERSATION and host.lanes.held and not host.lanes.attempts
            for host in self.dispatcher.host_lanes()
        )

    async def seam(self, name: str, op: str, deadline_s: float | None = None) -> float:
        """B's floor or turn, as its pipeline reports it; when it was told."""
        told = time.monotonic()
        await self.dispatcher.drive_seam(
            name, op, client_id=_PAGE_B, session_id=None, deadline_s=deadline_s
        )
        return told

    def close_session(self, session_id: str) -> None:
        """Main's word to the closing worker, for a slot long over (R16)."""
        sent = self.dispatcher.finalize_start(
            SlotAddress(
                _OWNER,
                WorkerIndex(_CLOSING),
                Incarnation(self.incarnations[_CLOSING]),
                _OVER,
            ),
            SessionId(session_id),
            self.store.session_lease(session_id),
        )
        assert sent, "main could not reach the closing worker"

    def gave_way(self, outcome: str) -> bool:
        return any(
            record.get("event.name") == "finalizer.gave_way"
            and record.get("outcome") == outcome
            for record in self.workers[_CLOSING].records()
        )


def _session_to_close(store: MemoryStore) -> str:
    session = store.create_session()
    store.add_turn(session, "user", "voice", "en", "I had a long day and want to talk.")
    store.add_turn(session, "assistant", "voice", "en", "Tell me about it.")
    return session


def _base_environment(data_dir: Path) -> dict[str, str]:
    return {
        key: value for key, value in os.environ.items() if key not in _NOT_INHERITED
    } | {
        "THERAPY_DATA_DIR": str(data_dir),
        "THERAPY_ENVIRONMENT": "test",
        "THERAPY_VOICE_WORKERS": str(_WORKERS),
        "THERAPY_INTERACTION_BACKEND": "journal",
        "THERAPY_OTEL_ENABLED": "0",
        "PYTHONUNBUFFERED": "1",
        LIFECYCLE_FAULT_ENV: "1",
    }


@asynccontextmanager
async def _running(
    *,
    bounds: ArbitrationBounds,
    conversation: bool = True,
    closing: bool = True,
) -> AsyncGenerator[_Main]:
    """Main here, and whichever workers a test needs, spawned fresh and warm."""
    # Main also makes a housekeeping call here without its production lifespan.
    await asyncio.to_thread(outbound_tls_context)
    # A short path of its own: a Unix socket's name has a small limit.
    directory = Path(tempfile.mkdtemp(prefix="therapy-arb-", dir="/tmp"))
    data_dir = directory / "data"
    data_dir.mkdir()
    store = MemoryStore(data_dir)
    model = _Model()
    model_url = await model.start()
    boot_id = uuid.uuid4().hex
    base = _base_environment(data_dir)
    worker = ["therapy.voice.workers", "--boot-id", boot_id, "--index"]
    processes: list[_Process] = []
    workers: dict[int, _Process] = {}
    try:
        if conversation:
            workers[_CONVERSATION] = _spawn(
                directory,
                "conversation",
                [*worker, str(_CONVERSATION)],
                {
                    key: value
                    for key, value in base.items()
                    if key != "THERAPY_WORKER_WARMUP_FACTORY"
                }
                | {"THERAPY_TEST_MODE": "1"},
            )
            processes.append(workers[_CONVERSATION])
        if closing:
            inference = _spawn(directory, "inference", ["therapy.inference"], base)
            processes.append(inference)
            await _inference_warm(inference)
            workers[_CLOSING] = _spawn(
                directory,
                "closing",
                [*worker, str(_CLOSING)],
                base
                | {
                    "THERAPY_INFERENCE_SOCKET": str(inference.socket_path),
                    # Match the closing path's production startup costs before
                    # opening any arbitration observation window.
                    "THERAPY_WORKER_WARMUP_FACTORY": (
                        "tests.suites.integration.worker_warmup_fixture:"
                        "create_finalizer_warmup"
                    ),
                    "THERAPY_LLM": "ollama",
                    "OLLAMA_BASE_URL": model_url,
                    "THERAPY_LLM_MODEL": "stub",
                },
            )
            processes.append(workers[_CLOSING])
        dispatcher = WorkerDispatcher(
            worker_count=_WORKERS,
            leases=LeaseClock(store.next_boot_epoch()),
            ledger=PushLedger(_nothing),
            resume_grace_s=0.05,
            release_claims=lambda _claimant: (),
            owes_work=store.session_owes_voice_work,
            owing_sessions=store.sessions_owing_voice_work,
            close_attempts=_nothing,
            finalizer=_NoHome(),
            arbitration=bounds,
        )
        main = _Main(dispatcher, model, store, boot_id, workers)
        try:
            # Warmth is setup even when a test attaches worker 2 after B takes
            # the floor. That late attachment still tests main's state snapshot.
            for index, process in workers.items():
                main.incarnations[index] = await _warm(process, index)
            async with asyncio.timeout(_SCENARIO_HANG_GUARD_S):
                yield main
        finally:
            await asyncio.gather(*(peer.close() for peer in main.peers))
            await dispatcher.close()
    finally:
        for process in processes:
            process.stop()
        await model.stop()
        shutil.rmtree(directory, ignore_errors=True)


def _logged(broad_log: io.StringIO) -> list[tuple[int, dict[str, object]]]:
    """Main's records, each with where it ends in the log: the order main wrote them."""
    found: list[tuple[int, dict[str, object]]] = []
    end = 0
    for line in broad_log.getvalue().splitlines(keepends=True):
        end += len(line)
        with suppress(json.JSONDecodeError):
            record: object = json.loads(line)
            if isinstance(record, dict):
                found.append((end, cast("dict[str, object]", record)))
    return found


def _first(
    broad_log: io.StringIO,
    after: int,
    operation: str,
    **fields: object,
) -> int | None:
    """Where main's first `voice.arbitration` of this kind past `after` ends, if any."""
    return next(
        (
            end
            for end, record in _logged(broad_log)
            if end > after
            and record.get("event.name") == "voice.arbitration"
            and record.get("operation") == operation
            and all(record.get(name) == value for name, value in fields.items())
        ),
        None,
    )


def _closing_armed(broad_log: io.StringIO) -> bool:
    return any(
        record.get("event.name") == CLOSING_EVENT and record.get("outcome") == "armed"
        for _, record in _logged(broad_log)
    )


def _main_asked(broad_log: io.StringIO, kind: str, *, by_main: bool) -> bool:
    for line in broad_log.getvalue().splitlines():
        with suppress(json.JSONDecodeError):
            record = cast("dict[str, object]", json.loads(line))
            if (
                record.get("event.name") == "voice.arbitration"
                and record.get("outcome") == "asked"
                and record.get("artifact") == kind
                and (record.get("incarnation") is None) == by_main
            ):
                return True
    return False


def test_a_closing_in_one_worker_stands_aside_while_the_floor_is_held_in_another() -> (
    None
):
    """Also: a worker attached after the hold starts from main's word, not its own."""

    async def scenario() -> tuple[float, float, list[_Call], bool]:
        async with _running(bounds=_BRIEF) as main:
            session = _session_to_close(main.store)
            await main.attach(_CONVERSATION)
            await main.conversation_b()
            await _until(lambda: not main.dispatcher.arbiter.owner_waiting, "B up")
            await main.seam("floor", "take", _HOLD_S)
            await _until(lambda: main.dispatcher.arbiter.floor_held, "main heard B")
            await main.attach(_CLOSING)
            main.close_session(session)
            await _until(lambda: main.gave_way("before_start"), "worker 2 stood aside")
            calls_while_held = list(main.model.calls)
            released = await main.seam("floor", "give_back")
            await _until(lambda: bool(main.model.calls), "the summary asked for")
            return released, main.model.calls[0].at, calls_while_held, True

    released, called, while_held, _ = asyncio.run(scenario())
    print(f"[floor] released={released:.3f} called={called:.3f} held={while_held}")
    assert while_held == [], "a model call went while B held the floor"
    assert called > released, "the summary went before B gave the floor back"


def test_a_closing_waits_for_its_grant_and_a_dead_worker_lets_go_of_its_owner(
    broad_log: io.StringIO,
) -> None:
    """B is still coming up, so the summary asked for waits; B's worker dies, and
    B's connect and floor go with it (T14)."""

    async def scenario() -> tuple[bool, list[_Call], float, float, bool, bool]:
        bounds = replace(attention.arbitration_bounds(), connecting_s=_CONNECTING_S)
        async with _running(bounds=bounds) as main:
            session = _session_to_close(main.store)
            await main.attach(_CONVERSATION)
            await main.conversation_b()
            await main.attach(_CLOSING)
            main.close_session(session)
            await _until(
                lambda: _main_asked(broad_log, "summary", by_main=False),
                "the summary asked main",
            )
            calls_while_waiting = list(main.model.calls)
            owner_was_waiting = main.dispatcher.arbiter.owner_waiting
            await main.seam("floor", "take", _HOLD_S)
            await _until(lambda: main.dispatcher.arbiter.floor_held, "main heard B")
            conversation = main.workers[_CONVERSATION].process
            conversation.kill()
            await asyncio.to_thread(conversation.wait, _STOP_WITHIN_S)
            died = time.monotonic()
            main.dispatcher.worker_gone(_CONVERSATION, main.incarnations[_CONVERSATION])
            await _until(lambda: bool(main.model.calls), "the summary asked for")
            arbiter = main.dispatcher.arbiter
            return (
                owner_was_waiting,
                calls_while_waiting,
                died,
                main.model.calls[0].at,
                arbiter.owner_waiting,
                arbiter.floor_held,
            )

    waiting, calls, died, called, still_waiting, still_held = asyncio.run(scenario())
    print(
        f"[grant] waiting={waiting} calls={calls} died={died:.3f} "
        f"called={called:.3f} after={still_waiting},{still_held}"
    )
    assert waiting, "B's connect never reached main"
    assert calls == [], "the summary went while B was coming up"
    assert called > died, "the summary went before B's worker died"
    assert (still_waiting, still_held) == (False, False), "B outlived its worker"


def test_an_orphan_hold_ends_at_its_ttl() -> None:
    """A hold nobody gives back ends when its TTL does, by main's clock alone."""

    async def scenario() -> tuple[float, float, list[_Call], bool]:
        async with _running(bounds=_BRIEF) as main:
            session = _session_to_close(main.store)
            await main.attach(_CONVERSATION)
            await main.conversation_b()
            await _until(lambda: not main.dispatcher.arbiter.owner_waiting, "B up")
            await main.attach(_CLOSING)
            await main.seam("floor", "take", _HOLD_S)
            await _until(lambda: main.dispatcher.arbiter.floor_held, "main heard B")
            main.close_session(session)
            await _until(lambda: main.gave_way("before_start"), "worker 2 stood aside")
            orphaned = await main.seam("floor", "take", _ORPHAN_TTL_S)
            await main.seam("floor", "give_back")
            calls_while_orphaned = list(main.model.calls)
            await _until(lambda: bool(main.model.calls), "the summary asked for")
            return (
                orphaned,
                main.model.calls[0].at,
                calls_while_orphaned,
                main.dispatcher.arbiter.floor_held,
            )

    orphaned, called, early, held = asyncio.run(scenario())
    print(
        f"[ttl] orphaned={orphaned:.3f} called={called:.3f} early={early} held={held}"
    )
    assert early == [], "the summary went before the orphan hold ended"
    assert called - orphaned >= _ORPHAN_TTL_S, "the summary went inside the hold's TTL"
    assert not held, "the orphan hold outlived its TTL"


def test_each_model_call_of_a_closing_asks_main_again(broad_log: io.StringIO) -> None:
    """A grant is one call's: the owner speaking between two calls holds the next.

    In main's own order: `distill`'s grant comes after the state B's answer made, and
    its call after that grant. The window runs from the summary's call to distill's.
    """

    async def scenario() -> tuple[int, list[_Call]]:
        async with _running(bounds=_BRIEF) as main:
            session = _session_to_close(main.store)
            main.model.answering = False
            main.model.log = broad_log
            await main.attach(_CONVERSATION)
            await main.conversation_b()
            await _until(lambda: not main.dispatcher.arbiter.owner_waiting, "B up")
            await main.attach(_CLOSING)
            main.close_session(session)
            await _until(lambda: bool(main.model.calls), "the summary asked for")
            await main.seam("turn", "spoke")
            await _until(lambda: main.dispatcher.arbiter.owner_waiting, "B spoke")
            main.model.calls[0].answer.set()
            await _until(
                lambda: _main_asked(broad_log, "distill", by_main=False),
                "the next call asked main",
            )
            calls_while_waiting = len(main.model.calls)
            await main.seam("turn", "answered")
            await _until(lambda: len(main.model.calls) > 1, "the next call made")
            main.model.calls[1].answer.set()
            return calls_while_waiting, list(main.model.calls)

    while_waiting, calls = asyncio.run(scenario())
    asked = _first(broad_log, 0, "admission", outcome="asked", artifact="distill")
    free = _first(broad_log, asked or 0, "state", outcome="owner_not_waiting")
    granted = _first(broad_log, 0, "grant", outcome="worker", artifact="distill")
    called = calls[1].logged
    print(
        f"[re-ask] while_waiting={while_waiting} log_offsets: asked={asked} "
        f"free={free} granted={granted} called={called} "
        f"calls={[(call.kind, round(call.at, 3)) for call in calls]}"
    )
    assert while_waiting == 1, "the next call went while B waited for an answer"
    assert asked is not None, "main never logged distill's ask"
    assert free is not None, "main never logged B's answer freeing the machine"
    assert granted is not None, "main never logged distill's grant"
    assert granted > free, "main granted distill before B's answer freed the machine"
    assert called >= granted, "distill's call went before main granted it"


def test_a_call_under_way_gives_way_and_a_conversation_that_ends_lets_it_go(
    broad_log: io.StringIO,
) -> None:
    """The floor taken mid-call cuts the call; B ending takes its hold away (§6.6).

    B's end is main's own state with no hold left, logged after B's peer is closed;
    the summary asks again after it. That window closes at the second call.
    """

    async def scenario() -> tuple[bool, bool, int, int, list[_Call]]:
        async with _running(bounds=_BRIEF) as main:
            session = _session_to_close(main.store)
            main.model.answering = False
            main.model.log = broad_log
            await main.attach(_CONVERSATION)
            peer = await main.conversation_b()
            await _until(lambda: not main.dispatcher.arbiter.owner_waiting, "B up")
            await main.attach(_CLOSING)
            main.close_session(session)
            await _until(lambda: bool(main.model.calls), "the summary asked for")
            await main.seam("floor", "take", _HOLD_S)
            first = main.model.calls[0]
            await _until(first.hung_up.is_set, "the summary under way given up")
            gave_way = main.gave_way("mid_call")
            main.model.answering = True
            closing = len(broad_log.getvalue())
            await peer.close()
            await _until(
                lambda: _first(broad_log, closing, "state", count=0) is not None,
                "main let B's hold go once B ended",
            )
            released = _first(broad_log, closing, "state", count=0)
            assert released is not None
            await _until(lambda: len(main.model.calls) > 1, "the summary asked again")
            return (
                first.hung_up.is_set(),
                gave_way,
                closing,
                released,
                list(main.model.calls),
            )

    hung_up, gave_way, closing, released, calls = asyncio.run(scenario())
    print(
        f"[yield] hung_up={hung_up} gave_way={gave_way} log_offsets: "
        f"closing={closing} released={released} called={calls[1].logged} "
        f"calls={[(call.kind, round(call.at, 3)) for call in calls]}"
    )
    assert hung_up, "the summary under way kept the model"
    assert gave_way, "the closing worker never said it gave way"
    assert calls[1].logged >= released, (
        "the summary went again while B still held the floor"
    )


def test_a_closing_in_one_worker_waits_out_the_settle_after_a_conversation_ends_in_another(
    broad_log: io.StringIO,
) -> None:
    """B ends for real in worker 1; a closing worker 2 starts once main has heard of it
    waits `settle_s` from that ending, which worker 2 never saw (§6.6).

    The window opens just before B's peer closes, a lower bound on main hearing of it,
    and closes at the summary's call. `heard` is when the test saw main arm B's own
    closing, an upper bound, printed only.
    """

    async def scenario() -> tuple[float, float, float]:
        async with _running(bounds=replace(_BRIEF, settle_s=_SETTLE_S)) as main:
            session = _session_to_close(main.store)
            await main.attach(_CONVERSATION)
            peer = await main.conversation_b()
            await _until(lambda: not main.dispatcher.arbiter.owner_waiting, "B up")
            await main.attach(_CLOSING)
            # Finish an empty closing before opening the settle window; worker
            # 2's imports and stores are already initialized by its warmup.
            empty = main.store.create_session()
            main.close_session(empty)
            await _until(lambda: not main.store.has_session(empty), "worker 2 warm")
            ended = time.monotonic()
            await peer.close()
            await _until(lambda: _closing_armed(broad_log), "main heard B end")
            heard = time.monotonic()
            main.close_session(session)
            await _until(lambda: bool(main.model.calls), "the summary asked for")
            return ended, heard, main.model.calls[0].at

    ended, heard, called = asyncio.run(scenario())
    print(
        f"[settle] settle_s={_SETTLE_S} ended={ended:.3f} heard={heard:.3f} "
        f"called={called:.3f} waited={called - ended:.3f} red_below={_SETTLE_S}"
    )
    assert called - ended >= _SETTLE_S, (
        "the summary went inside the settle after B ended"
    )


def test_mains_own_housekeeping_queues_behind_a_worker_and_not_a_dead_one(
    monkeypatch: pytest.MonkeyPatch, broad_log: io.StringIO
) -> None:
    """Main asks the same queue (`MAIN`); a dead worker's call leaves it (T14)."""
    from therapy.server import app as app_mod

    async def scenario() -> tuple[list[_Call], float, list[_Call]]:
        async with _running(bounds=_BRIEF, conversation=False) as main:
            session = _session_to_close(main.store)
            main.model.answering = False
            monkeypatch.setenv("THERAPY_LLM", "ollama")
            monkeypatch.setenv("OLLAMA_BASE_URL", main.model.url)
            monkeypatch.setenv("THERAPY_LLM_MODEL", "stub")
            monkeypatch.setattr(app_mod, "_voice_gateway", main.dispatcher)
            app_mod._arbitrate_the_machine()  # pyright: ignore[reportPrivateUsage]
            try:
                await main.attach(_CLOSING)
                main.close_session(session)
                await _until(lambda: bool(main.model.calls), "the worker's call made")
                mains = asyncio.ensure_future(
                    complete(
                        "Say something.",
                        "Anything.",
                        operation=InteractionOperation.TITLE,
                    )
                )
                await _until(
                    lambda: _main_asked(broad_log, "title", by_main=True),
                    "main asked for its own call",
                )
                behind_the_worker = list(main.model.calls)
                closing = main.workers[_CLOSING].process
                closing.kill()
                await asyncio.to_thread(closing.wait, _STOP_WITHIN_S)
                died = time.monotonic()
                main.dispatcher.worker_gone(_CLOSING, main.incarnations[_CLOSING])
                await _until(lambda: len(main.model.calls) > 1, "main's call made")
                main.model.calls[1].answer.set()
                await mains
                return behind_the_worker, died, list(main.model.calls)
            finally:
                foreground.install(None)

    behind, died, calls = asyncio.run(scenario())
    print(
        f"[main] behind={len(behind)} died={died:.3f} "
        f"calls={[(call.kind, round(call.at, 3)) for call in calls]}"
    )
    assert len(behind) == 1, "main's call went beside the worker's"
    assert calls[1].at > died, "main's call went before the worker's was given up"


def _arbitration_logged(process: _Process) -> list[tuple[object, object, object]]:
    """What a worker's arbitration logged, as it logged it: what, how, how loudly."""
    return [
        (record.get("operation"), record.get("outcome"), record.get("severity"))
        for record in process.records()
        if record.get("event.name") == "worker.arbitration"
    ]


def test_a_worker_shut_down_mid_conversation_logs_no_arbitration_error() -> None:
    """Main's `shutdown` finds B live in worker 1, and that worker's close ends it (R19).

    B's end is then told by no slot's work: main is stopping too, so that is expected,
    not an error. Main shuts down once B's page has heard its pipeline renegotiate,
    its connect done: before that, the pipeline's own unwind can end B instead. The
    window opens at main's close and closes at worker 1's own record of B's end;
    every `worker.arbitration` worker 1 logged up to then is read.
    """

    async def scenario() -> list[tuple[object, object, object]]:
        async with _running(bounds=_BRIEF, closing=False) as main:
            await main.attach(_CONVERSATION)
            await main.conversation_b()
            await _until(
                lambda: main.pipeline_signalled("renegotiate"), "B's pipeline connected"
            )
            conversation = main.workers[_CONVERSATION]
            await main.dispatcher.close()
            await _until(
                lambda: any(
                    operation == "conversation_ended"
                    for operation, _, _ in _arbitration_logged(conversation)
                ),
                "worker 1 logged B's end",
            )
            return _arbitration_logged(conversation)

    logged = asyncio.run(scenario())
    print(f"[shutdown] worker 1 arbitration={logged}")
    assert [entry for entry in logged if entry[2] == "ERROR"] == [], (
        f"worker 1 logged an arbitration error on main's shutdown: {logged}"
    )
    assert ("conversation_ended", "after_shutdown", "INFO") in logged, (
        f"B's end on main's shutdown was not logged as expected: {logged}"
    )
