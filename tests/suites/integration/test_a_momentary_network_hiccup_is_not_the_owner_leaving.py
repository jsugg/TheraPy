"""A blip in the peer connection must not be read as the owner walking away.

pipecat forwards EVERY aiortc connection state through `on_client_disconnected`,
including the transient `disconnected` an ICE consent hiccup produces on a
healthy call. Running the owner-left body for one of those detaches the answer,
schedules finalization and cancels the worker for a conversation that is about
to carry — and doing it while other connections are negotiating is the churn
that pushed their answers past the 500ms budget (gate m41, instance B).

So a transient gets one bounded re-check before anything expensive happens, and
these tests pin the four ways that can end. `voice.owner_left` is the whole
observable: its `client_closed_peer` outcome is emitted at the top of the
expensive body, before any predicate, so its absence is the assertion that
nothing behind it ran.

Container-only, like every pipecat test here: the host can import the stack, at
older pinned versions, so its answer is not the shipped one.
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import ClassVar, Protocol, cast

import pytest
from pipecat.frames.frames import EndFrame, Frame
from pipecat.pipeline.runner import WorkerRunner
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.frame_processor import (
    FrameDirection,
    FrameProcessor,
)
from pipecat.transports.smallwebrtc.connection import (
    SmallWebRTCConnection,
)

from tests.utils.voice_pipeline_scenario import finalizing_runner
from therapy.integrations.pipecat import pipeline

# Long enough that a polling observer reliably flips the peer state inside the
# window, short enough that four tests do not pay four seconds. The production
# value is the module constant; what these tests decide is the branch taken at
# the end of the window, not how long the window is.
_TEST_GRACE_S = 0.5


class _DisconnectHandler(Protocol):
    async def __call__(self, transport: object, connection: object) -> None: ...


class _Passthrough(FrameProcessor):
    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)


class _PeerConnection:
    """The aiortc peer whose `connectionState` the handler re-reads."""

    def __init__(self, state: str) -> None:
        # aiortc's own spelling: the handler reads `pc.connectionState`.
        self.connectionState = state


class _Connection:
    """Signaling-complete connection double with a settable peer state.

    Plain class, not a dataclass: `register_owner_left_deliver` keys a weak map
    by identity, and the peer state has to be mutable mid-handler.
    """

    def __init__(self, state: str) -> None:
        self.pc_id = "hiccup-test"
        self.pc = _PeerConnection(state)


class _DisconnectTransport:
    """Transport boundary that retains the handlers run_bot registers."""

    current: ClassVar[_DisconnectTransport | None] = None

    def __init__(self, *, webrtc_connection: object, params: object) -> None:
        del webrtc_connection, params
        self.handlers: dict[str, object] = {}
        self._input = _Passthrough()
        self._output = _Passthrough()
        type(self).current = self

    def input(self) -> FrameProcessor:
        return self._input

    def output(self) -> FrameProcessor:
        return self._output

    def event_handler[T](self, event: str) -> Callable[[T], T]:
        def register(handler: T) -> T:
            self.handlers[event] = handler
            return handler

        return register

    def remove_event_handler(self, event: str, handler: object) -> None:
        if self.handlers.get(event) is handler:
            del self.handlers[event]


def _owner_left_outcomes(stream: io.StringIO) -> list[str]:
    """Every `voice.owner_left` outcome recorded so far, in order."""
    outcomes: list[str] = []
    for line in stream.getvalue().splitlines():
        event = json.loads(line)
        if not isinstance(event, dict):
            continue
        payload = cast("dict[str, object]", event)
        if payload.get("event.name") == "voice.owner_left":
            outcome = payload.get("outcome")
            if isinstance(outcome, str):
                outcomes.append(outcome)
    return outcomes


async def _await_outcome(stream: io.StringIO, outcome: str) -> None:
    """Wait on the recorded event, not on a guessed number of milliseconds."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + 5.0
    while loop.time() < deadline:
        if outcome in _owner_left_outcomes(stream):
            return
        await asyncio.sleep(0.005)
    raise AssertionError(f"the pipeline never recorded owner_left outcome={outcome}")


def _drive_disconnect(
    monkeypatch: pytest.MonkeyPatch,
    connection: _Connection,
    drive: Callable[[_DisconnectHandler, _Connection, object], Awaitable[None]],
) -> None:
    """Run one test-mode bot while `drive` works its disconnect handler."""
    real_runner = WorkerRunner

    class _DisconnectRunner:
        def __init__(self, *, handle_sigint: bool) -> None:
            self._runner = real_runner(handle_sigint=handle_sigint)
            self._worker: PipelineWorker | None = None

        async def add_workers(self, worker: PipelineWorker) -> None:
            self._worker = worker
            await self._runner.add_workers(worker)

        async def run(self) -> None:
            worker = self._worker
            transport = _DisconnectTransport.current
            assert worker is not None
            assert transport is not None
            handler_value = transport.handlers["on_client_disconnected"]
            assert callable(handler_value)
            handler = cast(_DisconnectHandler, handler_value)

            async def drive_and_stop() -> None:
                await asyncio.sleep(0)
                try:
                    await drive(handler, connection, transport)
                finally:
                    # An owner-left run cancels the worker itself; ending an
                    # already-ended pipeline is not this test's subject.
                    with contextlib.suppress(Exception):
                        await worker.queue_frames([EndFrame()])

            task = asyncio.create_task(drive_and_stop())
            try:
                await self._runner.run()
            finally:
                await task

    monkeypatch.setattr(pipeline, "WorkerRunner", _DisconnectRunner)
    monkeypatch.setattr(pipeline, "_TRANSIENT_OWNER_LEFT_GRACE_S", _TEST_GRACE_S)
    with finalizing_runner(5.0) as scenario_runner:
        scenario_runner.run(
            pipeline.run_bot(cast(SmallWebRTCConnection, connection), new_session=True)
        )


def _test_mode_pipeline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setattr(pipeline, "SmallWebRTCTransport", _DisconnectTransport)


def test_a_hiccup_that_heals_leaves_the_conversation_alone(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, broad_log: io.StringIO
) -> None:
    """The point: my call survived the blip, so nothing of mine was torn down."""
    del data_dir
    _test_mode_pipeline(monkeypatch)
    connection = _Connection("disconnected")

    async def drive(
        handler: _DisconnectHandler, peer: _Connection, transport: object
    ) -> None:
        firing = asyncio.create_task(handler(transport, peer))
        await _await_outcome(broad_log, "deferred_disconnected")
        peer.pc.connectionState = "connected"
        await firing

    _drive_disconnect(monkeypatch, connection, drive)

    assert _owner_left_outcomes(broad_log) == [
        "deferred_disconnected",
        "transient_recovered",
    ], "a healed hiccup was not recorded as the transient it was"


def test_a_hiccup_that_ends_in_failure_defers_to_the_terminal_firing(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, broad_log: io.StringIO
) -> None:
    """The point: one dropped call must not run the teardown twice."""
    del data_dir
    _test_mode_pipeline(monkeypatch)
    connection = _Connection("disconnected")

    async def drive(
        handler: _DisconnectHandler, peer: _Connection, transport: object
    ) -> None:
        firing = asyncio.create_task(handler(transport, peer))
        await _await_outcome(broad_log, "deferred_disconnected")
        # pipecat forwards the terminal state as its own firing; this one must
        # hand the work over rather than duplicate it.
        peer.pc.connectionState = "failed"
        await firing

    _drive_disconnect(monkeypatch, connection, drive)

    assert _owner_left_outcomes(broad_log) == ["deferred_disconnected"], (
        "the transient firing ran the owner-left body the terminal firing owns"
    )


def test_a_drop_that_stays_dropped_is_the_owner_leaving(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, broad_log: io.StringIO
) -> None:
    """The point: a real drop still detaches my answer, one grace later."""
    del data_dir
    _test_mode_pipeline(monkeypatch)
    connection = _Connection("disconnected")

    async def drive(
        handler: _DisconnectHandler, peer: _Connection, transport: object
    ) -> None:
        await handler(transport, peer)

    _drive_disconnect(monkeypatch, connection, drive)

    assert _owner_left_outcomes(broad_log) == [
        "deferred_disconnected",
        "client_closed_peer",
    ], "a drop that never healed was debounced away instead of handled"


def test_a_peer_that_closes_outright_is_not_debounced(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, broad_log: io.StringIO
) -> None:
    """The point: closing the tab hands my answer over now, not a grace later."""
    del data_dir
    _test_mode_pipeline(monkeypatch)
    connection = _Connection("closed")

    async def drive(
        handler: _DisconnectHandler, peer: _Connection, transport: object
    ) -> None:
        await handler(transport, peer)

    _drive_disconnect(monkeypatch, connection, drive)

    assert _owner_left_outcomes(broad_log) == ["client_closed_peer"], (
        "a terminal close was delayed by the transient grace"
    )


async def _heal(
    handler: _DisconnectHandler, peer: _Connection, transport: object
) -> None:
    firing = asyncio.create_task(handler(transport, peer))
    # One loop turn runs the handler up to its grace sleep, past its first emit.
    await asyncio.sleep(0)
    peer.pc.connectionState = "connected"
    await firing


async def _close_while_departing(
    handler: _DisconnectHandler, peer: _Connection, transport: object
) -> None:
    release = pipeline.claim_pipeline_departure(peer)
    try:
        await handler(transport, peer)
    finally:
        release()


async def _close_while_soft_left(
    handler: _DisconnectHandler, peer: _Connection, transport: object
) -> None:
    async def promote() -> bool:
        return True

    release = pipeline.register_soft_owner_left_peer_close(peer, promote)
    try:
        await handler(transport, peer)
    finally:
        release()


@pytest.mark.parametrize(
    ("state", "drive", "outcomes"),
    [
        ("disconnected", _heal, ["deferred_disconnected", "transient_recovered"]),
        (
            "closed",
            _close_while_departing,
            ["client_closed_peer", "deferred_to_departure"],
        ),
        (
            "closed",
            _close_while_soft_left,
            ["client_closed_peer", "deferred_to_departure"],
        ),
    ],
    ids=["healed", "departing", "soft_left"],
)
def test_every_peer_close_outcome_names_the_peer_that_closed(
    monkeypatch: pytest.MonkeyPatch,
    data_dir: Path,
    broad_log: io.StringIO,
    state: str,
    drive: Callable[[_DisconnectHandler, _Connection, object], Awaitable[None]],
    outcomes: list[str],
) -> None:
    """Two conversations can be closing at once; each line must say whose it was."""
    del data_dir
    _test_mode_pipeline(monkeypatch)
    _drive_disconnect(monkeypatch, _Connection(state), drive)

    events: list[dict[str, object]] = []
    for line in broad_log.getvalue().splitlines():
        event: object = json.loads(line)
        if isinstance(event, dict):
            payload = cast("dict[str, object]", event)
            if payload.get("event.name") == "voice.owner_left":
                events.append(payload)
    print(f"[owner_left] {events}")
    assert [event.get("outcome") for event in events] == outcomes
    assert {event.get("pc_id") for event in events} == {"hiccup-test"}
