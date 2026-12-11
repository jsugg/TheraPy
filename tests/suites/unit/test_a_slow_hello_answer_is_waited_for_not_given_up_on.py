"""A `hello` answered slower than a start-up poll's patience is still heard.

Since a `hello` answer goes only to the question that asked (R4ft6d item 8), a
question given up on is answered to nobody. A warming child was asked with a
0.5 s deadline (the supervisor's start) or 2 s (`InferenceClient.wait_warm`) and
asked again: one that answers slower than that, as on a starved host, was then
never heard at all, where before its late answer completed the next question.

The real client and supervisor against a socket whose every answer is late: a
question is answered only once the next one has been read, or once the test
releases it. Events order everything; the one timed step is the stated window.
"""

from __future__ import annotations

import asyncio
import os
import tempfile
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final, cast

import pytest

from therapy.inference.client import InferenceClient, InferenceUnavailable
from therapy.inference.protocol import Frame, ProtocolError, read_frame, write_frame
from therapy.inference.supervisor import InferenceSupervisor
from therapy.supervision import LivenessSettings

_GUARD_S: Final = 20.0
_MODELS: Final = dict.fromkeys(("stt", "tts", "recall"), "ready")


@dataclass
class _LatePeer:
    """What the socket saw, and the release of everything it holds back."""

    socket_path: Path
    asked: list[Frame] = field(default_factory=list[Frame])
    asked_again: asyncio.Event = field(default_factory=asyncio.Event)
    release: asyncio.Event = field(default_factory=asyncio.Event)


@asynccontextmanager
async def _a_service_whose_answers_are_late() -> AsyncGenerator[_LatePeer]:
    """Each `hello` is answered warm once its successor was read, or on release."""
    # Short, so the path binds whatever the test is called.
    peer = _LatePeer(Path(tempfile.mkdtemp(prefix="therapy-l-", dir="/tmp")) / "s.sock")

    async def serve(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        held: list[Frame] = []
        writing = asyncio.Lock()

        async def answer_held() -> None:
            async with writing:
                while held:
                    question = held.pop(0)
                    echo = {"id": question.header["id"]} if "id" in question.header else {}
                    await write_frame(
                        writer,
                        {"type": "hello", **echo, "warm": True, "pid": os.getpid(), "models": _MODELS},
                    )

        async def on_release() -> None:
            await peer.release.wait()
            await answer_held()

        releasing = asyncio.ensure_future(on_release())
        try:
            with suppress(ProtocolError, OSError, asyncio.IncompleteReadError):
                while True:
                    question = await read_frame(reader)
                    if question.header["type"] != "hello":
                        continue
                    if not peer.release.is_set():
                        await answer_held()  # its successor has come: now it is late
                    peer.asked.append(question)
                    held.append(question)
                    if len(peer.asked) > 1:
                        peer.asked_again.set()
                    if peer.release.is_set():
                        await answer_held()
        finally:
            releasing.cancel()
            writer.close()

    server = await asyncio.start_unix_server(serve, path=str(peer.socket_path))
    try:
        yield peer
    finally:
        server.close()
        await server.wait_closed()


async def _asked_again_within(peer: _LatePeer, window_s: float) -> bool:
    """Whether a second question arrives inside the window (the absence under test)."""
    try:
        await asyncio.wait_for(peer.asked_again.wait(), window_s)
    except TimeoutError:
        return False
    return True


class _Child:
    """The parts of `asyncio.subprocess.Process` a supervisor reads."""

    def __init__(self) -> None:
        self.pid = 2**30
        self.returncode: int | None = None
        self._exited = asyncio.Event()

    def exit(self) -> None:
        self.returncode = 0
        self._exited.set()

    async def wait(self) -> int:
        await self._exited.wait()
        return 0


class _Supervised(InferenceSupervisor):
    """The real supervisor and client over a child that is the late socket."""

    def __init__(self, socket_path: Path, warm: asyncio.Event) -> None:
        super().__init__(
            socket_path,
            state_changed=lambda is_warm: warm.set() if is_warm else None,
            # Shorter than the window below: the start must not be held to it.
            liveness=LivenessSettings(interval_s=0.05, deadline_s=0.3, misses=3),
        )
        self.child = _Child()

    async def _spawn(self) -> asyncio.subprocess.Process:
        return cast("asyncio.subprocess.Process", self.child)

    async def _cleanup(self) -> None:
        return None


def test_a_starting_child_slow_to_answer_is_waited_for_and_becomes_warm() -> None:
    """Window: 1.0 s from the supervisor's first `hello` reaching the child: twice
    the 0.5 s it once waited before asking again, and over three times its liveness
    deadline here (0.3 s), which a start-up question is not held to. Positive
    witness: that first question was read. Reddening values: a second question
    inside the window (the first given up on, its answer nobody's: with the start
    capped at the liveness deadline, 2 at ~0.35 s, and a child answering slower
    than that starting for ever), or no warmth once the one answer is released.
    Mutation: the start caps its question at the liveness deadline again.
    """

    async def scenario() -> tuple[int, bool, bool, int]:
        async with _a_service_whose_answers_are_late() as peer:
            warm = asyncio.Event()
            supervisor = _Supervised(peer.socket_path, warm)
            running = asyncio.ensure_future(supervisor.run())
            try:
                async with asyncio.timeout(_GUARD_S):
                    while not peer.asked:
                        await asyncio.sleep(0)
                asked_again = await _asked_again_within(peer, 1.0)
                before = (len(peer.asked), warm.is_set())
                peer.release.set()
                try:
                    await asyncio.wait_for(warm.wait(), _GUARD_S)
                except TimeoutError:
                    pass
                return before[0], before[1] or asked_again, warm.is_set(), len(peer.asked)
            finally:
                supervisor.begin_stopping()
                supervisor.child.exit()
                await asyncio.wait_for(running, _GUARD_S)

    asked, given_up, warm, asked_in_all = asyncio.run(scenario())
    print(
        f"[slow hello: start] asked_in_window={asked} asked_again_or_warm_early={given_up} "
        f"warm_after_release={warm} asked_in_all={asked_in_all}"
    )
    assert asked == 1, f"{asked} questions in the window: the first was given up on"
    assert not given_up
    assert warm, "the child's one answer, released, did not make it warm"


def test_a_wait_for_warm_waits_for_a_slow_answer_instead_of_asking_again() -> None:
    """The same for a worker's wait on its service (`wait_warm`): window 2.5 s from
    its first question, past the 2 s it used to wait. Reddening values: a second
    question inside the window, or False once the one answer is released.
    Mutation: `wait_warm` asks with 2 s again.
    """

    async def scenario() -> tuple[int, bool]:
        async with _a_service_whose_answers_are_late() as peer:
            client = InferenceClient(peer.socket_path)
            waiting = asyncio.ensure_future(client.wait_warm(within_s=_GUARD_S))
            try:
                async with asyncio.timeout(_GUARD_S):
                    while not peer.asked:
                        await asyncio.sleep(0)
                await _asked_again_within(peer, 2.5)
                asked = len(peer.asked)
                peer.release.set()
                return asked, await asyncio.wait_for(waiting, _GUARD_S)
            finally:
                waiting.cancel()
                with suppress(asyncio.CancelledError):
                    await waiting
                await client.close()

    asked, warm = asyncio.run(scenario())
    print(f"[slow hello: wait_warm] asked_in_window={asked} warm_after_release={warm}")
    assert asked == 1, f"{asked} questions in the window: the first was given up on"
    assert warm is True


def test_a_child_whose_every_answer_is_late_is_never_heard_by_asking_again() -> None:
    """The stimulus bites (positive witness for the two nodes above): asked with a
    deadline its answers always miss, the client hears nothing, although the
    socket answered every question but the last. Reddening value: an answer heard
    (at e481663: the second and third questions each took their predecessor's).
    """

    async def scenario() -> tuple[list[str], int]:
        async with _a_service_whose_answers_are_late() as peer:
            client = InferenceClient(peer.socket_path)
            heard: list[str] = []
            try:
                for _ in range(3):
                    try:
                        await client.hello(deadline_s=0.05)
                    except Exception as failure:
                        heard.append(type(failure).__name__)
                    else:
                        heard.append("answered")
            finally:
                await client.close()
            return heard, len(peer.asked)

    heard, asked = asyncio.run(scenario())
    assert heard == ["InferenceUnavailable"] * 3, heard
    assert asked == 3


def test_a_start_up_question_ends_with_the_child_that_never_answered_it() -> None:
    """Kept without a deadline, a start-up question must still end when the child
    does, even one whose socket stays open (here: another process's, as a child
    that handed its socket on would leave it).

    Window: from the first question read to the supervisor's `run()` returning
    after the child's exit, under the hang guard. Reddening value: `run()` still
    waiting on the unanswered question (a hang, cut by the guard).
    """

    async def scenario() -> tuple[int, bool]:
        async with _a_service_whose_answers_are_late() as peer:
            supervisor = _Supervised(peer.socket_path, asyncio.Event())
            running = asyncio.ensure_future(supervisor.run())
            async with asyncio.timeout(_GUARD_S):
                while not peer.asked:
                    await asyncio.sleep(0)
            supervisor.begin_stopping()
            supervisor.child.exit()
            ended, _still_waiting = await asyncio.wait({running}, timeout=_GUARD_S)
            if not ended:
                running.cancel()
                with suppress(asyncio.CancelledError):
                    await running
            return len(peer.asked), bool(ended)

    asked, ended = asyncio.run(scenario())
    assert asked == 1
    assert ended, "the supervisor went on waiting for a dead child's answer"


def test_a_workers_actual_startup_wait_keeps_the_one_late_inference_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Window 5.5 s after first question, beyond the old five-second retry.

    RED: two questions before release. The real correlated socket must then
    make the worker ready from the original answer. One 20 s hang guard.
    """
    from therapy.voice.workers import service

    closed: list[bool] = []

    class ObservedClient(InferenceClient):
        async def close(self) -> None:
            await super().close()
            closed.append(True)

    monkeypatch.setattr(service, "InferenceClient", ObservedClient)

    async def scenario() -> tuple[int, bool, dict[str, float], dict[str, str]]:
        async with asyncio.timeout(_GUARD_S), _a_service_whose_answers_are_late() as peer:
            monkeypatch.setenv("THERAPY_INFERENCE_SOCKET", str(peer.socket_path))
            worker = service.WorkerService(peer.socket_path, index=1, worker_count=1)
            durations: dict[str, float] = {}
            waiting = asyncio.create_task(worker._hear_from_inference(durations))  # pyright: ignore[reportPrivateUsage]
            try:
                while not peer.asked:
                    await asyncio.sleep(0)
                await _asked_again_within(peer, 5.5)
                asked, finished = len(peer.asked), waiting.done()
                peer.release.set()
                await waiting
                return asked, finished, durations, worker._checks  # pyright: ignore[reportPrivateUsage]
            finally:
                peer.release.set()
                waiting.cancel()
                with suppress(asyncio.CancelledError):
                    await waiting

    asked, finished, durations, checks = asyncio.run(scenario())
    print(f"WORKER_LATE_HELLO asked_in_5_5s={asked} finished_before_release={finished} "
          f"durations={durations} checks={checks} close_calls={len(closed)}")
    assert asked == 1, f"worker gave up original correlated question: {asked} questions"
    assert not finished
    assert durations["inference"] >= 5500
    assert checks["inference"] == "ready"
    assert closed == [True]


def test_a_workers_not_warm_result_closes_the_client_without_claiming_ready(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """False is the existing bounded not_warm outcome, including client cleanup."""
    from therapy.voice.workers import service

    closed: list[bool] = []
    allowances: list[float] = []

    class NotWarmClient(InferenceClient):
        async def wait_warm(self, *, within_s: float) -> bool:
            allowances.append(within_s)
            return False

        async def close(self) -> None:
            closed.append(True)
            await super().close()

    monkeypatch.setattr(service, "InferenceClient", NotWarmClient)
    monkeypatch.setenv("THERAPY_INFERENCE_SOCKET", "/unused.sock")
    worker = service.WorkerService(Path("/unused-worker.sock"), index=1, worker_count=1)
    durations: dict[str, float] = {}
    with pytest.raises(InferenceUnavailable, match="not_warm"):
        asyncio.run(worker._hear_from_inference(durations))  # pyright: ignore[reportPrivateUsage]
    assert closed == [True]
    assert len(allowances) == 1
    assert allowances[0] > 0
    assert durations == {}
    assert worker._checks["inference"] == "starting"  # pyright: ignore[reportPrivateUsage]
