"""Contract tests for the Pipecat adapter using controlled vendor doubles."""

import asyncio
import contextlib
import gc
import io
import json
import logging
import time
from collections.abc import Awaitable, Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import cast
from uuid import uuid4

import pytest
from fastapi import HTTPException

from therapy.integrations.pipecat import runtime as runtime_module
from therapy.integrations.pipecat.runtime import (
    Connection,
    PipecatVoiceGateway,
    PipelineRunner,
    VendorRequest,
    load_pipecat,
)
from therapy.memory import MemoryStore
from therapy.voice import attention
from therapy.voice.contracts import (
    ConnectionConflict,
    InvalidOffer,
    OfferOrderingToken,
    SessionTarget,
    VoiceUnavailable,
    WebRTCOffer,
)
from therapy.voice.promotion import PENDING_PEER_BUDGET_S


@pytest.fixture(autouse=True)
def no_conversation_left_coming_up() -> Iterator[None]:
    """Leave the housekeeping gate as this file found it, whatever a test does."""
    yield
    attention.the_owner_is_connected()


@dataclass
class FakePeer:
    """The vendor peer object the gateway reads the transport state off.

    aiortc spells it `connectionState`, camelCase, and the gateway reads that
    exact name — so this double spells it the same way rather than the
    snake_case a Python reader would expect. Renaming it here would make the
    promoter fall back to its `"new"` default and hang, which is the bug
    `6bb36f1` already had to fix once on the production side.
    """

    connectionState: str = "connected"


@dataclass(eq=False)
class FakeConnection:
    """Minimal peer connection owned by the fake request handler.

    `eq=False` keeps identity hashing: `pipeline.register_owner_left_deliver`
    keys a WeakKeyDictionary on the connection object, so a value-equality
    double is unhashable and every owner-left test dies in setup.
    """

    pc_id: str
    disconnected: bool = False
    disconnect_calls: int = 0
    disconnect_hook: Callable[[], Awaitable[None]] | None = None
    # Part of the owned `Connection` protocol, not an extra. The promoter gates
    # on the transport, so a double without this raises `AttributeError` inside
    # a background task and every pipeline assertion below fails at one remove
    # from the cause. Connected by default because that is the state these tests
    # are about; a test for the reaper would hold one at `"new"`.
    pc: FakePeer = field(default_factory=FakePeer)

    async def disconnect(self) -> None:
        self.disconnect_calls += 1
        if self.disconnect_hook is not None:
            await self.disconnect_hook()
        self.disconnected = True


@dataclass
class FakePeerEmits(FakePeer):
    """`FakePeer` that emits `connectionstatechange` when it reaches `connected`.

    Lets a test exercise the event-driven promoter (P0-b) instead of the 1s-armed
    fallback poll: `connected` is set by the handler, not by polling. Defaults to
    `new` so the peer is actually pending until the test drives the transition.
    """

    connectionState: str = "new"

    def on(self, _event: str, callback: Callable[[], None]) -> None:
        self._callback = callback

    def connect(self) -> None:
        self.connectionState = "connected"
        callback = getattr(self, "_callback", None)
        if callback is not None:
            callback()


@dataclass
class FakeObservedPeer:
    """Event-emitting peer used to validate server control-plane evidence."""

    connectionState: str = "new"
    iceConnectionState: str = "new"
    callbacks: dict[str, list[Callable[..., None]]] = field(
        default_factory=dict[str, list[Callable[..., None]]]
    )

    def on(self, event: str, callback: Callable[..., None]) -> None:
        self.callbacks.setdefault(event, []).append(callback)

    def emit(self, event: str, *args: object) -> None:
        for callback in self.callbacks.get(event, []):
            callback(*args)


@dataclass
class FakeDataChannel:
    """Minimal public RTCDataChannel surface used by the observer contract."""

    label: str = "chat"
    readyState: str = "open"
    callbacks: dict[str, list[Callable[..., None]]] = field(
        default_factory=dict[str, list[Callable[..., None]]]
    )
    sent: list[str] = field(default_factory=list[str])

    def on(self, event: str, callback: Callable[..., None]) -> None:
        self.callbacks.setdefault(event, []).append(callback)

    def emit(self, event: str) -> None:
        for callback in self.callbacks.get(event, []):
            callback()

    def send(self, data: str) -> None:
        if self.readyState != "open":
            raise RuntimeError("data channel is not open")
        self.sent.append(data)


async def promoted(gateway: PipecatVoiceGateway) -> None:
    """Wait for the answered peer's pipeline to actually be installed.

    Answering an offer no longer starts a pipeline. The gateway parks the peer
    in its pending slot and a background task promotes it once the transport
    reports `connected`, so a test that asserts on the live pipeline the
    instant `negotiate` returns is asserting one scheduling step too early.

    This awaits that task rather than sleeping or polling for it: the task
    returns exactly when promotion is done, so the wait is deterministic and
    costs no wall clock — the fake peer is already connected, so the promoter
    finishes on its first poll. Awaiting it also surfaces anything it raises
    into the calling test, which is the difference between one honest failure
    and nine confusing ones.
    """
    # Reaching for the private task on purpose. The alternative is a sleep long
    # enough to cover a scheduling step, which is a race dressed up as a wait —
    # this is the exact object whose completion the tests are waiting on.
    reaper = gateway._pending_reaper  # pyright: ignore[reportPrivateUsage]
    if reaper is None:
        return
    # A superseding offer cancels the promoter it replaced; that is the design,
    # not a failure, and the replacement's own task is the one worth awaiting.
    with contextlib.suppress(asyncio.CancelledError):
        await reaper


@dataclass
class FakeRequestHandler:
    """Mimic Pipecat's new-connection and renegotiation callback behavior."""

    requests: list[WebRTCOffer] = field(default_factory=list[WebRTCOffer])
    connections: dict[str, FakeConnection] = field(
        default_factory=dict[str, FakeConnection]
    )
    callback_count: int = 0
    closed: bool = False
    failure: HTTPException | None = None
    answer: dict[str, object] | None = None
    # Signaling that takes real time. The gateway holds its lock across the whole
    # of this call, so this is what makes a second offer queue behind a first —
    # the only way to observe the queue-wait report from outside.
    delay: float = 0.0
    # Which peer double the handler builds. Defaults to `FakePeer` (already
    # connected); a P0-b test swaps in `FakePeerEmits` to drive the promoter off
    # aiortc's `connectionstatechange` event instead of the fallback poll.
    peer_cls: type[FakePeer] = FakePeer
    # Work performed INSIDE the signaling window, for a test that needs the phase
    # to spend its time in a particular way rather than merely to take time.
    # `delay` says how long the window is open; this says what happens while it
    # is — which thread burns CPU, or whether anything burns any at all.
    inside: Callable[[], Awaitable[None]] | None = None

    async def handle_web_request(
        self,
        request: VendorRequest,
        webrtc_connection_callback: Callable[[object], Awaitable[None]],
    ) -> dict[str, object] | None:
        offer = request
        assert isinstance(offer, WebRTCOffer)
        # Recorded on arrival rather than on completion, so a test can tell that
        # this handler has the gateway's lock before the slow part starts.
        self.requests.append(offer)
        if self.inside is not None:
            await self.inside()
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.failure is not None:
            raise self.failure
        if offer.pc_id and offer.pc_id in self.connections:
            return {
                "sdp": "renegotiated-answer",
                "type": "answer",
                "pc_id": offer.pc_id,
            }
        connection = FakeConnection(
            pc_id=f"peer-{len(self.connections) + 1}", pc=self.peer_cls()
        )
        self.connections[connection.pc_id] = connection
        self.callback_count += 1
        # Pipecat 1.5 catches callback exceptions and still returns an answer.
        try:
            await webrtc_connection_callback(connection)
        except Exception:
            pass
        return self.answer or {
            "sdp": "answer-sdp",
            "type": "answer",
            "pc_id": connection.pc_id,
        }

    async def close(self) -> None:
        self.closed = True
        for connection in self.connections.values():
            await connection.disconnect()


def make_gateway(
    handler: FakeRequestHandler,
    pipeline_runner: PipelineRunner,
    *,
    cancel_timeout: float = 0.2,
) -> PipecatVoiceGateway:
    """Build an adapter without importing the optional Pipecat distribution."""
    return PipecatVoiceGateway(
        handler=handler,
        request_factory=lambda offer: offer,
        pipeline_runner=pipeline_runner,
        cancel_timeout=cancel_timeout,
    )


def test_default_runner_carries_the_resolved_session_capability(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The adapter must not make the pipeline revalidate an expired lease."""
    seen: dict[str, object] = {}
    personas: list[object] = []

    async def run_bot(
        connection: object,
        *,
        new_session: bool = False,
        resume_session_id: str | None = None,
        resume_session_resolved: bool = False,
        resume_session_materialization: object | None = None,
        persona: str | None = None,
        session_personas: object | None = None,
    ) -> None:
        personas.append(session_personas)
        seen.update(
            connection=connection,
            new_session=new_session,
            resume_session_id=resume_session_id,
            resume_session_resolved=resume_session_resolved,
            resume_session_materialization=resume_session_materialization,
            persona=persona,
        )

    monkeypatch.setattr(runtime_module, "_load_run_bot", lambda: run_bot)
    connection = FakeConnection(pc_id="peer-resolved")
    materialization_capability = object()
    target = SessionTarget(
        session_id="0123456789abcdef0123456789abcdef",
        new_session=False,
        persona="alder",
        materialization_capability=materialization_capability,
        session_personas={"fedcba9876543210fedcba9876543210": "oak"},
    )

    runner_value: object = vars(runtime_module).get("_default_pipeline_runner")
    assert callable(runner_value)
    runner = cast(PipelineRunner, runner_value)
    asyncio.run(runner(cast(Connection, connection), target))

    assert seen == {
        "connection": connection,
        "new_session": False,
        "resume_session_id": target.session_id,
        "resume_session_resolved": True,
        "resume_session_materialization": materialization_capability,
        "persona": "alder",
    }
    assert personas == [target.session_personas], "R19's reader gets nothing"


def _active_pipeline_task(
    gateway: PipecatVoiceGateway,
) -> asyncio.Task[None] | None:
    """Inspect the adapter's task lifecycle without untyped private access."""
    task = getattr(gateway, "_pipeline_task", None)
    assert task is None or isinstance(task, asyncio.Task)
    return cast(asyncio.Task[None] | None, task)


def test_real_pipecat_factory_maps_fields_redacts_and_suppresses_logs() -> None:
    pytest.importorskip("pipecat")
    handler, request_factory = load_pipecat()
    from loguru import logger as vendor_logger
    from pipecat.transports.smallwebrtc import request_handler

    offer = WebRTCOffer(
        sdp="private-sdp",
        type="offer",
        pc_id="peer-1",
        restart_pc=True,
        request_data={"private": "metadata"},
    )

    request = request_factory(offer)

    assert isinstance(request, request_handler.SmallWebRTCRequest)
    assert request.sdp == offer.sdp
    assert request.type == offer.type
    assert request.pc_id == offer.pc_id
    assert request.restart_pc is True
    assert request.request_data == offer.request_data
    assert "private-sdp" not in repr(request)
    assert "metadata" not in repr(request)

    captured: list[str] = []
    sink_id = vendor_logger.add(captured.append, format="{message}")
    try:
        vendor_module = ModuleType("pipecat.private")
        vendor_module.__dict__["logger"] = vendor_logger
        exec(
            "def emit(): logger.warning('private-conversation-content')",
            vendor_module.__dict__,
        )
        cast(Callable[[], None], vendor_module.__dict__["emit"])()
    finally:
        vendor_logger.remove(sink_id)
    assert captured == []
    asyncio.run(handler.close())


def test_adapter_maps_owned_offer_and_answer_without_leaking_vendor_objects() -> None:
    async def scenario() -> None:
        handler = FakeRequestHandler()
        stop = asyncio.Event()
        seen: list[tuple[Connection, SessionTarget]] = []

        async def run_pipeline(connection: Connection, target: SessionTarget) -> None:
            seen.append((connection, target))
            await stop.wait()

        gateway = make_gateway(handler, run_pipeline)
        offer = WebRTCOffer(
            sdp="private-offer",
            type="offer",
            restart_pc=True,
            request_data={"client": "pwa"},
        )
        target = SessionTarget(session_id=None, new_session=True)

        answer = await gateway.negotiate(offer, target)
        await promoted(gateway)

        assert answer.as_payload() == {
            "sdp": "answer-sdp",
            "type": "answer",
            "pc_id": "peer-1",
        }
        assert handler.requests == [offer]
        assert seen == [(handler.connections["peer-1"], target)]
        stop.set()
        await gateway.close()

    asyncio.run(scenario())


def test_disconnect_only_stops_matching_peer_and_gateway_remains_reusable() -> None:
    async def scenario() -> None:
        handler = FakeRequestHandler()
        stopped = asyncio.Event()

        async def run_pipeline(connection: Connection, target: SessionTarget) -> None:
            del connection, target
            try:
                await asyncio.Event().wait()
            finally:
                stopped.set()

        gateway = make_gateway(handler, run_pipeline)
        target = SessionTarget(session_id=None, new_session=True)
        first = await gateway.negotiate(WebRTCOffer(sdp="first", type="offer"), target)
        await promoted(gateway)

        assert await gateway.disconnect("another-peer") is False
        assert await gateway.disconnect(first.pc_id) is True
        assert handler.connections[first.pc_id].disconnected is True

        second = await gateway.negotiate(
            WebRTCOffer(sdp="second", type="offer"), target
        )
        assert second.pc_id != first.pc_id
        await gateway.close()
        assert stopped.is_set()

    asyncio.run(scenario())


def test_disconnect_does_not_wait_for_background_session_finalization() -> None:
    async def scenario() -> None:
        handler = FakeRequestHandler()
        finalizer_drain_called = False

        async def run_pipeline(connection: Connection, target: SessionTarget) -> None:
            del connection, target
            await asyncio.Event().wait()

        async def drain_finalizers(timeout: float) -> None:
            nonlocal finalizer_drain_called
            del timeout
            finalizer_drain_called = True
            await asyncio.Event().wait()

        gateway = PipecatVoiceGateway(
            handler=handler,
            request_factory=lambda offer: offer,
            pipeline_runner=run_pipeline,
            finalizer_drainer=drain_finalizers,
            cancel_timeout=0.2,
        )
        target = SessionTarget(session_id=None, new_session=True)
        answer = await gateway.negotiate(WebRTCOffer(sdp="offer", type="offer"), target)
        await promoted(gateway)

        assert await asyncio.wait_for(gateway.disconnect(answer.pc_id), timeout=0.2)
        assert handler.connections[answer.pc_id].disconnected is True
        assert finalizer_drain_called is False
        await gateway.close()

    asyncio.run(scenario())


def test_disconnecting_a_pending_peer_leaves_the_live_pipeline_alone() -> None:
    async def scenario() -> None:
        handler = FakeRequestHandler()

        async def run_pipeline(connection: Connection, target: SessionTarget) -> None:
            del connection, target
            await asyncio.Event().wait()

        gateway = make_gateway(handler, run_pipeline)
        target = SessionTarget(session_id=None, new_session=True)
        live = await gateway.negotiate(WebRTCOffer(sdp="live", type="offer"), target)
        await promoted(gateway)
        live_task = _active_pipeline_task(gateway)
        assert live_task is not None
        pending = await gateway.negotiate(
            WebRTCOffer(sdp="pending", type="offer"), target
        )

        assert await gateway.disconnect(pending.pc_id) is True
        assert handler.connections[pending.pc_id].disconnected is True
        assert handler.connections[pending.pc_id].disconnect_calls == 1
        assert handler.connections[live.pc_id].disconnected is False
        assert _active_pipeline_task(gateway) is live_task
        await gateway.close()

    asyncio.run(scenario())


def test_an_older_offer_from_the_same_page_cannot_supersede_its_pending_peer(
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def scenario() -> None:
        handler = FakeRequestHandler(peer_cls=FakePeerEmits)

        async def run_pipeline(connection: Connection, target: SessionTarget) -> None:
            del connection, target
            await asyncio.Event().wait()

        gateway = make_gateway(handler, run_pipeline)
        target = SessionTarget(session_id=None, new_session=True)
        newest = await gateway.negotiate(
            WebRTCOffer(sdp="attempt-3", type="offer"),
            target,
            ordering=OfferOrderingToken(client_id="page-X", sequence=3),
        )

        with pytest.raises(ConnectionConflict, match="older connection attempt"):
            await gateway.negotiate(
                WebRTCOffer(sdp="attempt-2", type="offer"),
                target,
                ordering=OfferOrderingToken(client_id="page-X", sequence=2),
            )

        assert handler.connections[newest.pc_id].disconnected is False
        assert handler.connections[newest.pc_id].disconnect_calls == 0
        assert [offer.sdp for offer in handler.requests] == ["attempt-3"]
        await gateway.close()

    with caplog.at_level(logging.INFO, logger="therapy.broad"):
        asyncio.run(scenario())

    stale_events = _broad_events(caplog, "voice.offer")
    assert len(stale_events) == 1
    assert getattr(stale_events[0], "outcome", None) == "stale_attempt"


@pytest.mark.parametrize(
    ("first_order", "second_order"),
    [
        pytest.param(
            OfferOrderingToken(client_id="page-X", sequence=2),
            OfferOrderingToken(client_id="page-X", sequence=3),
            id="newer-attempt",
        ),
        pytest.param(
            OfferOrderingToken(client_id="page-X", sequence=3),
            OfferOrderingToken(client_id="page-Y", sequence=2),
            id="different-page",
        ),
        pytest.param(
            OfferOrderingToken(client_id="page-X", sequence=3),
            OfferOrderingToken(client_id="page-X", sequence=3),
            id="same-attempt-retry",
        ),
    ],
)
def test_an_allowed_offer_keeps_arrival_order_for_pending_peers(
    first_order: OfferOrderingToken,
    second_order: OfferOrderingToken,
) -> None:
    async def scenario() -> None:
        handler = FakeRequestHandler(peer_cls=FakePeerEmits)

        async def run_pipeline(connection: Connection, target: SessionTarget) -> None:
            del connection, target
            await asyncio.Event().wait()

        gateway = make_gateway(handler, run_pipeline)
        target = SessionTarget(session_id=None, new_session=True)
        first = await gateway.negotiate(
            WebRTCOffer(sdp="first", type="offer"), target, ordering=first_order
        )
        second = await gateway.negotiate(
            WebRTCOffer(sdp="second", type="offer"), target, ordering=second_order
        )

        assert handler.connections[first.pc_id].disconnected is True
        assert handler.connections[second.pc_id].disconnected is False
        assert [offer.sdp for offer in handler.requests] == ["first", "second"]
        await gateway.close()

    asyncio.run(scenario())


def test_pending_disconnect_surfaces_peer_close_failure() -> None:
    async def scenario() -> None:
        handler = FakeRequestHandler(peer_cls=FakePeerEmits)

        async def run_pipeline(connection: Connection, target: SessionTarget) -> None:
            del connection, target
            await asyncio.Event().wait()

        gateway = make_gateway(handler, run_pipeline)
        answer = await gateway.negotiate(
            WebRTCOffer(sdp="pending", type="offer"),
            SessionTarget(session_id=None, new_session=True),
        )
        connection = handler.connections[answer.pc_id]

        async def fail_close() -> None:
            raise RuntimeError("close failed")

        connection.disconnect_hook = fail_close
        try:
            with pytest.raises(VoiceUnavailable, match="Voice peer failed to close"):
                await gateway.disconnect(answer.pc_id)
        finally:
            connection.disconnect_hook = None
            await gateway.close()
        assert connection.disconnected is True
        assert connection.disconnect_calls == 2

    asyncio.run(scenario())


def test_pending_peer_retirement_fences_only_that_peer() -> None:
    async def scenario() -> None:
        handler = FakeRequestHandler(peer_cls=FakePeerEmits)

        async def run_pipeline(connection: Connection, target: SessionTarget) -> None:
            del connection, target
            await asyncio.Event().wait()

        gateway = make_gateway(handler, run_pipeline)
        target = SessionTarget(session_id=None, new_session=True)
        pending = await gateway.negotiate(
            WebRTCOffer(sdp="pending", type="offer"), target
        )
        pending_connection = handler.connections[pending.pc_id]
        close_started = asyncio.Event()
        release_close = asyncio.Event()
        unrelated_offer_seen = asyncio.Event()

        async def block_close() -> None:
            close_started.set()
            await release_close.wait()

        async def observe_unrelated_offer() -> None:
            unrelated_offer_seen.set()

        pending_connection.disconnect_hook = block_close
        disconnecting = asyncio.create_task(gateway.disconnect(pending.pc_id))
        await asyncio.wait_for(close_started.wait(), timeout=1.0)
        handler.inside = observe_unrelated_offer
        same_peer = asyncio.create_task(
            gateway.negotiate(
                WebRTCOffer(sdp="same-peer", type="offer", pc_id=pending.pc_id),
                target,
            )
        )
        unrelated = asyncio.create_task(
            gateway.negotiate(WebRTCOffer(sdp="unrelated", type="offer"), target)
        )

        try:
            completed, _ = await asyncio.wait({same_peer}, timeout=0.2)
            assert same_peer in completed, "same-peer offer waited on peer close"
            with pytest.raises(ConnectionConflict):
                await same_peer
            await asyncio.wait_for(unrelated_offer_seen.wait(), timeout=0.2)
            assert (
                await asyncio.wait_for(unrelated, timeout=1.0)
            ).pc_id != pending.pc_id
        finally:
            release_close.set()
            await asyncio.gather(
                disconnecting, same_peer, unrelated, return_exceptions=True
            )
            pending_connection.disconnect_hook = None
            await gateway.close()

    asyncio.run(scenario())


def test_a_retired_pending_peer_id_cannot_be_renegotiated() -> None:
    async def scenario() -> None:
        handler = FakeRequestHandler(peer_cls=FakePeerEmits)

        async def run_pipeline(connection: Connection, target: SessionTarget) -> None:
            del connection, target
            await asyncio.Event().wait()

        gateway = make_gateway(handler, run_pipeline)
        target = SessionTarget(session_id=None, new_session=True)
        retired = await gateway.negotiate(
            WebRTCOffer(sdp="retired", type="offer"), target
        )
        assert await gateway.disconnect(retired.pc_id) is True
        await gateway.negotiate(WebRTCOffer(sdp="replacement", type="offer"), target)

        with pytest.raises(ConnectionConflict):
            await gateway.negotiate(
                WebRTCOffer(
                    sdp="stale-renegotiation",
                    type="offer",
                    pc_id=retired.pc_id,
                ),
                target,
            )

        assert [offer.sdp for offer in handler.requests] == [
            "retired",
            "replacement",
        ]
        await gateway.close()

    asyncio.run(scenario())


def test_cancelling_a_pending_disconnect_waiter_does_not_cancel_peer_close() -> None:
    async def scenario() -> None:
        handler = FakeRequestHandler(peer_cls=FakePeerEmits)

        async def run_pipeline(connection: Connection, target: SessionTarget) -> None:
            del connection, target
            await asyncio.Event().wait()

        gateway = make_gateway(handler, run_pipeline)
        answer = await gateway.negotiate(
            WebRTCOffer(sdp="pending", type="offer"),
            SessionTarget(session_id=None, new_session=True),
        )
        connection = handler.connections[answer.pc_id]
        close_started = asyncio.Event()
        release_close = asyncio.Event()

        async def block_close() -> None:
            close_started.set()
            await release_close.wait()

        connection.disconnect_hook = block_close
        first_waiter = asyncio.create_task(gateway.disconnect(answer.pc_id))
        await asyncio.wait_for(close_started.wait(), timeout=1.0)
        second_waiter = asyncio.create_task(gateway.disconnect(answer.pc_id))
        first_waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first_waiter

        release_close.set()
        assert await asyncio.wait_for(second_waiter, timeout=1.0) is True
        assert connection.disconnect_calls == 1

        connection.disconnect_hook = None
        await gateway.close()

    asyncio.run(scenario())


def test_an_owner_left_delivery_does_not_block_a_concurrent_negotiate() -> None:
    """The hidden-page owner-left signal may wait out a whole answer; an offer
    arriving meanwhile must still be answered.

    The delivery hook can legitimately run for the entire detach budget while
    the reply model finishes writing. That wait is exactly what the next
    connect's answer leg must not pay for: `/api/offer` has a hard 500ms
    budget, and a negotiate that queues behind the delivery fails it without
    anything being wrong with the new conversation.
    """

    async def scenario() -> None:
        handler = FakeRequestHandler()
        delivery_started = asyncio.Event()
        release_delivery = asyncio.Event()
        lifecycle: list[str] = []

        async def run_pipeline(connection: Connection, target: SessionTarget) -> None:
            del connection, target
            await asyncio.Event().wait()

        gateway = make_gateway(handler, run_pipeline)
        target = SessionTarget(session_id=None, new_session=True)
        first = await gateway.negotiate(WebRTCOffer(sdp="first", type="offer"), target)
        await promoted(gateway)

        from therapy.integrations.pipecat.pipeline import register_owner_left_deliver

        # `-> None`, matching the hook the production code registers
        # (`pipeline._deliver_owner_left`) and the `Awaitable[None]` the registry
        # declares. Nothing reads a deliver's result; the earlier `-> bool` was
        # the file's only pyright error.
        async def slow_delivery() -> None:
            lifecycle.append("delivery-started")
            delivery_started.set()
            await release_delivery.wait()
            lifecycle.append("delivery-finished")

        async def record_peer_close() -> None:
            lifecycle.append("peer-close")

        register_owner_left_deliver(handler.connections[first.pc_id], slow_delivery)
        handler.connections[first.pc_id].disconnect_hook = record_peer_close

        disconnecting = asyncio.create_task(
            gateway.disconnect(first.pc_id, owner_left=True)
        )
        await asyncio.wait_for(delivery_started.wait(), timeout=1.0)

        # The delivery is mid-flight; the lock must be free regardless.
        second = await asyncio.wait_for(
            gateway.negotiate(WebRTCOffer(sdp="second", type="offer"), target),
            timeout=1.0,
        )
        assert second.pc_id != first.pc_id
        assert handler.connections[first.pc_id].disconnected is False

        release_delivery.set()
        assert await asyncio.wait_for(disconnecting, timeout=1.0) is True
        assert lifecycle == ["delivery-started", "delivery-finished", "peer-close"]
        handler.connections[first.pc_id].disconnect_hook = None
        await gateway.close()

    asyncio.run(scenario())


def test_disconnect_ack_does_not_wait_for_departure_completion() -> None:
    """The HTTP-facing hang-up completes while answer delivery stays owned."""

    async def scenario() -> None:
        handler = FakeRequestHandler()
        delivery_started = asyncio.Event()
        release_delivery = asyncio.Event()

        async def run_pipeline(connection: Connection, target: SessionTarget) -> None:
            del connection, target
            await asyncio.Event().wait()

        gateway = make_gateway(handler, run_pipeline)
        answer = await gateway.negotiate(
            WebRTCOffer(sdp="departure-ack", type="offer"),
            SessionTarget(session_id="session-a", new_session=False),
        )
        await promoted(gateway)
        connection = handler.connections[answer.pc_id]

        from therapy.integrations.pipecat.pipeline import register_owner_left_deliver

        async def deliver_owner_left() -> None:
            delivery_started.set()
            await release_delivery.wait()

        register_owner_left_deliver(connection, deliver_owner_left)
        disconnecting = asyncio.create_task(
            gateway.disconnect(
                answer.pc_id,
                owner_left=True,
                wait_for_departure=False,
            )
        )
        try:
            await asyncio.wait_for(delivery_started.wait(), timeout=1.0)
            done, _ = await asyncio.wait({disconnecting}, timeout=0.05)
            assert disconnecting in done, (
                "the hang-up acknowledgement waited for departure completion"
            )
            assert disconnecting.result() is True
            assert connection.disconnected is False
        finally:
            release_delivery.set()
            await asyncio.gather(disconnecting, return_exceptions=True)
            await gateway.close()

        assert connection.disconnected is True

    asyncio.run(scenario())


def test_a_cancelled_mid_build_pipeline_is_fenced_and_owned_until_shutdown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A superseding offer cannot orphan a pipeline built before installation."""

    async def scenario() -> None:
        from therapy.voice.fence import session_is_live

        handler = FakeRequestHandler(peer_cls=FakePeerEmits)
        pipeline_tasks: dict[str, asyncio.Task[None]] = {}
        stopped_live: dict[str, bool] = {}

        async def run_pipeline(connection: Connection, target: SessionTarget) -> None:
            del target
            task = asyncio.current_task()
            assert task is not None
            pipeline_tasks[connection.pc_id] = task
            try:
                await asyncio.Event().wait()
            finally:
                stopped_live[connection.pc_id] = session_is_live()

        gateway = make_gateway(handler, run_pipeline, cancel_timeout=1.0)
        real_build = gateway._build_pipeline_unlocked  # pyright: ignore[reportPrivateUsage]
        first_built = asyncio.Event()
        release_first_install = asyncio.Event()
        built_pipelines: list[object] = []
        build_count = 0

        async def pause_first_build(
            connection: Connection, target: SessionTarget, epoch: int
        ) -> object:
            nonlocal build_count
            built = await real_build(connection, target, epoch)
            build_count += 1
            if build_count == 1:
                built_pipelines.append(built)
                first_built.set()
                await release_first_install.wait()
            return built

        monkeypatch.setattr(gateway, "_build_pipeline_unlocked", pause_first_build)
        target = SessionTarget(session_id=None, new_session=True)
        first = await gateway.negotiate(
            WebRTCOffer(sdp="first-build", type="offer"), target
        )
        first_connection = handler.connections[first.pc_id]
        cast(FakePeerEmits, first_connection.pc).connect()
        await asyncio.wait_for(first_built.wait(), timeout=1.0)
        first_promoter = gateway._pending_reaper  # pyright: ignore[reportPrivateUsage]
        assert first_promoter is not None

        second = await gateway.negotiate(
            WebRTCOffer(sdp="superseding-build", type="offer"), target
        )
        assert second.pc_id != first.pc_id
        release_first_install.set()
        with contextlib.suppress(asyncio.CancelledError):
            await first_promoter
        first_task = pipeline_tasks[first.pc_id]
        assert len(built_pipelines) == 1
        first_fence = getattr(built_pipelines[0], "fence", None)
        assert first_fence is not None
        assert getattr(first_fence, "active", None) is False, (
            "the cancelled build retained an active session fence"
        )
        await gateway.close()

        assert first_task.done(), "the cancelled promoter orphaned its built pipeline"
        assert stopped_live[first.pc_id] is False, (
            "the cancelled build retained an active session fence after shutdown"
        )

    asyncio.run(scenario())


def test_rejected_pending_sibling_does_not_suppress_accepted_answer_delivery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every terminal admission releases departure, which delivers exactly once."""
    async def scenario() -> None:
        from pipecat.frames.frames import OutputTransportMessageUrgentFrame
        from pipecat.processors.frame_processor import FrameDirection

        from therapy.integrations.pipecat import pipeline as pipeline_module
        from therapy.integrations.pipecat.pipeline import (
            register_owner_left_deliver,
            register_pending_turn_acceptance_waiter,
        )

        handler = FakeRequestHandler()
        terminal_turns: set[str] = set()
        terminal_changed = asyncio.Event()
        deliveries = 0

        async def wait_for_terminal(turn_ids: frozenset[str]) -> None:
            while not turn_ids.issubset(terminal_turns):
                terminal_changed.clear()
                if turn_ids.issubset(terminal_turns):
                    return
                await terminal_changed.wait()

        def note_terminal(turn_id: str) -> None:
            terminal_turns.add(turn_id)
            terminal_changed.set()

        async def run_pipeline(connection: Connection, target: SessionTarget) -> None:
            nonlocal deliveries
            del target

            async def deliver() -> None:
                nonlocal deliveries
                deliveries += 1

            register_pending_turn_acceptance_waiter(connection, wait_for_terminal)
            register_owner_left_deliver(connection, deliver)
            await asyncio.Event().wait()

        gateway = make_gateway(handler, run_pipeline)
        answer = await gateway.negotiate(
            WebRTCOffer(sdp="mixed-admission", type="offer"),
            SessionTarget(session_id="session-a", new_session=False),
        )
        await promoted(gateway)
        assert await gateway.disconnect(
            answer.pc_id,
            owner_left=True,
            pending_turn_ids=("accepted-turn", "rejected-turn"),
        )
        disconnecting = asyncio.create_task(gateway.disconnect(answer.pc_id))

        relay_type = vars(pipeline_module).get("_DurableAcceptanceRelay")
        assert isinstance(relay_type, type)
        relay = relay_type(note_terminal)

        async def discard_frame(
            frame: object, direction: FrameDirection = FrameDirection.DOWNSTREAM
        ) -> None:
            del frame, direction

        monkeypatch.setattr(relay, "push_frame", discard_frame)
        for turn_id, status in (
            ("accepted-turn", "accepted"),
            ("rejected-turn", "rejected"),
        ):
            await relay.process_frame(
                OutputTransportMessageUrgentFrame(
                    message={
                        "type": "audio_turn_ack",
                        "turn_id": turn_id,
                        "status": status,
                    }
                ),
                FrameDirection.DOWNSTREAM,
            )

        assert await asyncio.wait_for(disconnecting, timeout=1.0)
        assert deliveries == 1
        await gateway.close()

    asyncio.run(scenario())


def test_prestart_cancelled_departure_is_still_torn_down_on_shutdown() -> None:
    """Shutdown owns cleanup even when departure work never enters its body."""

    async def scenario() -> None:
        handler = FakeRequestHandler()
        pipeline_stopped = asyncio.Event()

        async def run_pipeline(connection: Connection, target: SessionTarget) -> None:
            del connection, target
            try:
                await asyncio.Event().wait()
            finally:
                pipeline_stopped.set()

        gateway = make_gateway(handler, run_pipeline)
        live = await gateway.negotiate(
            WebRTCOffer(sdp="prestart-cancel", type="offer"),
            SessionTarget(session_id="session-a", new_session=False),
        )
        await promoted(gateway)
        connection = handler.connections[live.pc_id]
        from therapy.integrations.pipecat.pipeline import register_owner_left_deliver

        async def deliver() -> None:
            return None

        register_owner_left_deliver(connection, deliver)

        assert await gateway.disconnect(
            live.pc_id,
            owner_left=True,
            wait_for_departure=False,
        )
        departure = gateway._departures[live.pc_id]  # pyright: ignore[reportPrivateUsage]
        assert departure.work is not None
        departure.work.cancel()

        await gateway.close()

        assert pipeline_stopped.is_set(), "pre-start cancellation orphaned the pipeline"
        assert departure.fence.active is False, "shutdown left the departure fence live"
        assert connection.disconnected is True
        assert live.pc_id not in gateway._departures  # pyright: ignore[reportPrivateUsage]

    asyncio.run(scenario())


def test_shutdown_waits_for_drain_registered_by_prestart_cleanup() -> None:
    """Shutdown owns the pipeline drain that departure cleanup registers."""

    async def scenario() -> None:
        handler = FakeRequestHandler()
        disconnect_started = asyncio.Event()
        release_disconnect = asyncio.Event()
        pipeline_unwinding = asyncio.Event()
        release_pipeline = asyncio.Event()
        pipeline_finished = asyncio.Event()

        async def run_pipeline(connection: Connection, target: SessionTarget) -> None:
            del connection, target
            try:
                await asyncio.Event().wait()
            finally:
                pipeline_unwinding.set()
                await release_pipeline.wait()
                pipeline_finished.set()

        gateway = make_gateway(handler, run_pipeline)
        live = await gateway.negotiate(
            WebRTCOffer(sdp="prestart-cleanup-drain", type="offer"),
            SessionTarget(session_id="session-a", new_session=False),
        )
        await promoted(gateway)
        connection = handler.connections[live.pc_id]

        async def block_disconnect() -> None:
            disconnect_started.set()
            await release_disconnect.wait()

        connection.disconnect_hook = block_disconnect
        from therapy.integrations.pipecat.pipeline import register_owner_left_deliver

        async def deliver() -> None:
            return None

        register_owner_left_deliver(connection, deliver)
        assert await gateway.disconnect(
            live.pc_id,
            owner_left=True,
            wait_for_departure=False,
        )
        departure = gateway._departures[live.pc_id]  # pyright: ignore[reportPrivateUsage]
        assert departure.work is not None
        departure.work.cancel()
        await asyncio.wait_for(disconnect_started.wait(), timeout=1.0)

        closing = asyncio.create_task(gateway.close())
        started, _ = await asyncio.wait({closing}, timeout=0)
        assert closing not in started
        release_disconnect.set()
        await asyncio.wait_for(pipeline_unwinding.wait(), timeout=1.0)
        done, _ = await asyncio.wait({closing}, timeout=0.05)
        assert closing not in done, "shutdown returned before the pipeline finished"

        release_pipeline.set()
        await asyncio.wait_for(closing, timeout=1.0)
        assert pipeline_finished.is_set()
        assert not gateway._draining  # pyright: ignore[reportPrivateUsage]
        assert not gateway._departures  # pyright: ignore[reportPrivateUsage]

    asyncio.run(scenario())


def test_a_failed_prestart_cleanup_does_not_abandon_the_rest_of_shutdown() -> None:
    """A departure cleanup that fails still leaves shutdown to finish its work.

    Raised straight through `close()`, the failure skipped the handler close and
    the remaining drains, and `close()` could not be retried because the gateway
    already counted itself closed.
    """

    async def scenario() -> None:
        handler = FakeRequestHandler()
        disconnect_started = asyncio.Event()
        release_disconnect = asyncio.Event()
        pipeline_finished = asyncio.Event()

        async def run_pipeline(connection: Connection, target: SessionTarget) -> None:
            del connection, target
            try:
                await asyncio.Event().wait()
            finally:
                pipeline_finished.set()

        gateway = make_gateway(handler, run_pipeline)
        live = await gateway.negotiate(
            WebRTCOffer(sdp="prestart-cleanup-failure", type="offer"),
            SessionTarget(session_id="session-a", new_session=False),
        )
        await promoted(gateway)
        connection = handler.connections[live.pc_id]

        async def fail_disconnect() -> None:
            disconnect_started.set()
            await release_disconnect.wait()
            raise VoiceUnavailable("peer disconnect failed")

        connection.disconnect_hook = fail_disconnect
        from therapy.integrations.pipecat.pipeline import register_owner_left_deliver

        async def deliver() -> None:
            return None

        register_owner_left_deliver(connection, deliver)
        assert await gateway.disconnect(
            live.pc_id,
            owner_left=True,
            wait_for_departure=False,
        )
        departure = gateway._departures[live.pc_id]  # pyright: ignore[reportPrivateUsage]
        assert departure.work is not None
        departure.work.cancel()
        await asyncio.wait_for(disconnect_started.wait(), timeout=1.0)

        closing = asyncio.create_task(gateway.close())
        started, _ = await asyncio.wait({closing}, timeout=0)
        assert closing not in started
        release_disconnect.set()
        with pytest.raises(VoiceUnavailable):
            await asyncio.wait_for(closing, timeout=1.0)
        assert handler.closed, "a failed departure cleanup skipped the handler close"
        assert pipeline_finished.is_set(), "shutdown abandoned the departing pipeline"
        assert not gateway._draining  # pyright: ignore[reportPrivateUsage]
        assert not gateway._departures  # pyright: ignore[reportPrivateUsage]

    asyncio.run(scenario())


def test_a_failed_prestart_cleanup_still_waits_for_the_pipeline_to_unwind() -> None:
    """A failed peer close must not cost shutdown its ownership of the unwind.

    Observation window: `close()` is checked for 0.5 s while the pipeline's unwind
    is held; without ownership it returns within milliseconds, with ownership it
    stays pending until the unwind is released (deadline 5 s).
    """

    async def scenario() -> None:
        loop_errors: list[str] = []
        asyncio.get_running_loop().set_exception_handler(
            lambda _loop, context: loop_errors.append(str(context.get("message")))
        )
        handler = FakeRequestHandler()
        disconnect_started = asyncio.Event()
        release_disconnect = asyncio.Event()
        release_unwind = asyncio.Event()
        pipeline_finished = asyncio.Event()
        disconnect_calls = 0

        async def run_pipeline(connection: Connection, target: SessionTarget) -> None:
            del connection, target
            try:
                await asyncio.Event().wait()
            finally:
                await release_unwind.wait()
                pipeline_finished.set()

        gateway = make_gateway(handler, run_pipeline, cancel_timeout=5.0)
        live = await gateway.negotiate(
            WebRTCOffer(sdp="prestart-cleanup-held-unwind", type="offer"),
            SessionTarget(session_id="session-a", new_session=False),
        )
        await promoted(gateway)
        connection = handler.connections[live.pc_id]

        async def fail_first_disconnect() -> None:
            nonlocal disconnect_calls
            disconnect_calls += 1
            if disconnect_calls == 1:
                disconnect_started.set()
                await release_disconnect.wait()
                raise VoiceUnavailable("peer disconnect failed")

        connection.disconnect_hook = fail_first_disconnect
        from therapy.integrations.pipecat.pipeline import register_owner_left_deliver

        async def deliver() -> None:
            return None

        register_owner_left_deliver(connection, deliver)
        assert await gateway.disconnect(
            live.pc_id,
            owner_left=True,
            wait_for_departure=False,
        )
        departure = gateway._departures[live.pc_id]  # pyright: ignore[reportPrivateUsage]
        assert departure.work is not None
        departure.work.cancel()
        await asyncio.wait_for(disconnect_started.wait(), timeout=1.0)

        closing = asyncio.create_task(gateway.close())
        release_disconnect.set()
        finished_early, _ = await asyncio.wait({closing}, timeout=0.5)
        assert closing not in finished_early, (
            "shutdown returned while the pipeline unwound"
        )
        release_unwind.set()
        with pytest.raises(VoiceUnavailable):
            await asyncio.wait_for(closing, timeout=5.0)
        assert pipeline_finished.is_set()
        assert handler.closed
        assert not gateway._draining  # pyright: ignore[reportPrivateUsage]
        assert not gateway._departures  # pyright: ignore[reportPrivateUsage]
        gc.collect()
        assert not [m for m in loop_errors if "never retrieved" in m], loop_errors

    asyncio.run(scenario())


def test_shutdown_reports_a_started_departure_whose_cleanup_failed() -> None:
    """A delivering departure cancelled by shutdown still surfaces its peer failure."""

    async def scenario() -> None:
        handler = FakeRequestHandler()
        deliver_started = asyncio.Event()
        disconnect_calls = 0

        async def run_pipeline(connection: Connection, target: SessionTarget) -> None:
            del connection, target
            await asyncio.Event().wait()

        gateway = make_gateway(handler, run_pipeline)
        live = await gateway.negotiate(
            WebRTCOffer(sdp="started-cleanup-failure", type="offer"),
            SessionTarget(session_id="session-a", new_session=False),
        )
        await promoted(gateway)
        connection = handler.connections[live.pc_id]

        async def fail_first_disconnect() -> None:
            nonlocal disconnect_calls
            disconnect_calls += 1
            if disconnect_calls == 1:
                raise VoiceUnavailable("peer disconnect failed")

        connection.disconnect_hook = fail_first_disconnect
        from therapy.integrations.pipecat.pipeline import register_owner_left_deliver

        async def deliver() -> None:
            deliver_started.set()
            await asyncio.Event().wait()

        register_owner_left_deliver(connection, deliver)
        assert await gateway.disconnect(
            live.pc_id,
            owner_left=True,
            wait_for_departure=False,
        )
        await asyncio.wait_for(deliver_started.wait(), timeout=1.0)

        with pytest.raises(VoiceUnavailable):
            await asyncio.wait_for(gateway.close(), timeout=2.0)
        assert disconnect_calls >= 1
        assert handler.closed
        assert not gateway._departures  # pyright: ignore[reportPrivateUsage]

    asyncio.run(scenario())


def test_shutdown_finishes_a_departure_cleanup_it_interrupts() -> None:
    """Cancelling a departure mid-cleanup must not abort shutdown with its cancel.

    Observation window: `close()` is checked for 0.5 s while the pipeline's unwind
    is held; it must stay pending, then succeed once the unwind is released.
    """

    async def scenario() -> None:
        handler = FakeRequestHandler()
        disconnect_started = asyncio.Event()
        release_disconnect = asyncio.Event()
        release_unwind = asyncio.Event()
        pipeline_finished = asyncio.Event()
        disconnect_calls = 0

        async def run_pipeline(connection: Connection, target: SessionTarget) -> None:
            del connection, target
            try:
                await asyncio.Event().wait()
            finally:
                await release_unwind.wait()
                pipeline_finished.set()

        gateway = make_gateway(handler, run_pipeline, cancel_timeout=5.0)
        live = await gateway.negotiate(
            WebRTCOffer(sdp="cleanup-interrupted-by-shutdown", type="offer"),
            SessionTarget(session_id="session-a", new_session=False),
        )
        await promoted(gateway)
        connection = handler.connections[live.pc_id]

        async def block_first_disconnect() -> None:
            nonlocal disconnect_calls
            disconnect_calls += 1
            if disconnect_calls == 1:
                disconnect_started.set()
                await release_disconnect.wait()

        connection.disconnect_hook = block_first_disconnect
        from therapy.integrations.pipecat.pipeline import register_owner_left_deliver

        async def deliver() -> None:
            return None

        register_owner_left_deliver(connection, deliver)
        assert await gateway.disconnect(
            live.pc_id,
            owner_left=True,
            wait_for_departure=False,
        )
        await asyncio.wait_for(disconnect_started.wait(), timeout=1.0)
        departure = gateway._departures[live.pc_id]  # pyright: ignore[reportPrivateUsage]
        assert departure.work is not None
        assert not departure.work.done()
        # Peer close resumes only once shutdown has cancelled the work mid-cleanup.
        departure.work.add_done_callback(lambda _work: release_disconnect.set())

        closing = asyncio.create_task(gateway.close())
        finished_early, _ = await asyncio.wait({closing}, timeout=0.5)
        assert closing not in finished_early, (
            "shutdown returned while the pipeline unwound"
        )
        release_unwind.set()
        await asyncio.wait_for(closing, timeout=5.0)
        assert pipeline_finished.is_set()
        assert handler.closed
        assert not gateway._draining  # pyright: ignore[reportPrivateUsage]
        assert not gateway._departures  # pyright: ignore[reportPrivateUsage]

    asyncio.run(scenario())


def test_shutdown_stops_a_departure_created_by_its_own_retirement() -> None:
    """A soft owner-left departure started by shutdown is cancelled and stopped."""

    async def scenario() -> None:
        from therapy.integrations.pipecat.pipeline import (
            register_owner_left_deliver,
            register_pending_turn_acceptance_waiter,
        )

        handler = FakeRequestHandler()
        pipeline_stopped = asyncio.Event()
        turn_id = "turn-pending-at-shutdown"

        async def run_pipeline(connection: Connection, target: SessionTarget) -> None:
            del target

            async def wait_for_terminal(turn_ids: frozenset[str]) -> None:
                del turn_ids
                await asyncio.Event().wait()

            async def deliver() -> None:
                return None

            register_pending_turn_acceptance_waiter(connection, wait_for_terminal)
            register_owner_left_deliver(connection, deliver)
            try:
                await asyncio.Event().wait()
            finally:
                pipeline_stopped.set()

        gateway = make_gateway(handler, run_pipeline)
        live = await gateway.negotiate(
            WebRTCOffer(sdp="soft-owner-left-at-shutdown", type="offer"),
            SessionTarget(session_id="session-a", new_session=False),
        )
        await promoted(gateway)
        assert await gateway.disconnect(
            live.pc_id,
            owner_left=True,
            pending_turn_ids=(turn_id,),
        )

        await asyncio.wait_for(gateway.close(), timeout=2.0)
        assert pipeline_stopped.is_set(), "shutdown left the departing pipeline running"
        assert not gateway._departures  # pyright: ignore[reportPrivateUsage]
        assert handler.closed

    asyncio.run(scenario())


def test_same_peer_return_is_refused_once_departure_cleanup_began() -> None:
    """A pipeline already being torn down cannot be adopted back as live."""

    async def scenario() -> None:
        from therapy.integrations.pipecat.pipeline import register_owner_left_deliver

        handler = FakeRequestHandler()
        disconnect_started = asyncio.Event()
        release_disconnect = asyncio.Event()
        release_unwind = asyncio.Event()
        disconnect_calls = 0

        async def run_pipeline(connection: Connection, target: SessionTarget) -> None:
            del connection, target
            try:
                await asyncio.Event().wait()
            finally:
                await release_unwind.wait()

        async def deliver() -> None:
            return None

        gateway = make_gateway(handler, run_pipeline, cancel_timeout=5.0)
        target = SessionTarget(session_id="session-a", new_session=False)
        live = await gateway.negotiate(
            WebRTCOffer(sdp="return-during-cleanup", type="offer"), target
        )
        await promoted(gateway)
        connection = handler.connections[live.pc_id]

        async def block_first_disconnect() -> None:
            nonlocal disconnect_calls
            disconnect_calls += 1
            if disconnect_calls == 1:
                disconnect_started.set()
                await release_disconnect.wait()

        connection.disconnect_hook = block_first_disconnect
        register_owner_left_deliver(connection, deliver)
        assert await gateway.disconnect(
            live.pc_id,
            owner_left=True,
            wait_for_departure=False,
        )
        await asyncio.wait_for(disconnect_started.wait(), timeout=1.0)
        departure = gateway._departures[live.pc_id]  # pyright: ignore[reportPrivateUsage]

        try:
            with pytest.raises(ConnectionConflict):
                await gateway.negotiate(
                    WebRTCOffer(
                        sdp="return-during-cleanup-again",
                        type="offer",
                        pc_id=live.pc_id,
                    ),
                    target,
                )
            assert not departure.adopted, "a pipeline under teardown was adopted"
            assert not departure.fence.active
        finally:
            release_disconnect.set()
            release_unwind.set()
            await gateway.close()

    asyncio.run(scenario())


def test_a_background_departure_failure_is_retrieved() -> None:
    """A failed unattended departure leaves no unretrieved task exception behind."""

    async def scenario() -> None:
        from therapy.integrations.pipecat.pipeline import register_owner_left_deliver

        loop_errors: list[str] = []
        asyncio.get_running_loop().set_exception_handler(
            lambda _loop, context: loop_errors.append(str(context.get("message")))
        )
        handler = FakeRequestHandler()
        disconnect_calls = 0

        async def run_pipeline(connection: Connection, target: SessionTarget) -> None:
            del connection, target
            await asyncio.Event().wait()

        async def deliver() -> None:
            return None

        gateway = make_gateway(handler, run_pipeline)
        live = await gateway.negotiate(
            WebRTCOffer(sdp="background-departure-failure", type="offer"),
            SessionTarget(session_id="session-a", new_session=False),
        )
        await promoted(gateway)
        connection = handler.connections[live.pc_id]

        async def fail_first_disconnect() -> None:
            nonlocal disconnect_calls
            disconnect_calls += 1
            if disconnect_calls == 1:
                raise VoiceUnavailable("peer disconnect failed")

        connection.disconnect_hook = fail_first_disconnect
        register_owner_left_deliver(connection, deliver)
        assert await gateway.disconnect(
            live.pc_id,
            owner_left=True,
            wait_for_departure=False,
        )
        departure = gateway._departures[live.pc_id]  # pyright: ignore[reportPrivateUsage]
        work = departure.work
        assert work is not None
        await asyncio.wait({work}, timeout=1.0)
        assert work.done()
        assert disconnect_calls == 1
        del departure, work
        gc.collect()
        assert not [m for m in loop_errors if "never retrieved" in m], loop_errors
        await gateway.close()

    asyncio.run(scenario())


def test_a_refused_same_peer_return_leaves_the_departing_answer_alone() -> None:
    """A return that cannot adopt (another peer is live) conflicts, and costs nothing."""

    async def scenario() -> None:
        from therapy.integrations.pipecat.pipeline import register_owner_left_deliver

        handler = FakeRequestHandler()
        delivery_started = asyncio.Event()
        delivery_cancelled = asyncio.Event()

        async def run_pipeline(connection: Connection, target: SessionTarget) -> None:
            del connection, target
            await asyncio.Event().wait()

        async def deliver() -> None:
            delivery_started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                delivery_cancelled.set()
                raise

        gateway = make_gateway(handler, run_pipeline)
        target_a = SessionTarget(session_id="session-a", new_session=False)
        live_a = await gateway.negotiate(
            WebRTCOffer(sdp="refused-return-a", type="offer"), target_a
        )
        await promoted(gateway)
        register_owner_left_deliver(handler.connections[live_a.pc_id], deliver)
        assert await gateway.disconnect(
            live_a.pc_id,
            owner_left=True,
            wait_for_departure=False,
        )
        await asyncio.wait_for(delivery_started.wait(), timeout=1.0)
        await gateway.negotiate(
            WebRTCOffer(sdp="refused-return-b", type="offer"),
            SessionTarget(session_id="session-b", new_session=False),
        )
        await promoted(gateway)

        try:
            with pytest.raises(ConnectionConflict):
                await gateway.negotiate(
                    WebRTCOffer(
                        sdp="refused-return-a2", type="offer", pc_id=live_a.pc_id
                    ),
                    target_a,
                )
            assert not delivery_cancelled.is_set(), (
                "a refused return cancelled A's answer"
            )
            assert live_a.pc_id in gateway._departures  # pyright: ignore[reportPrivateUsage]
        finally:
            await gateway.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("departs", [False, True], ids=["stopped", "departing"])
def test_a_same_peer_return_conflicts_if_retirement_lands_during_signaling(
    departs: bool,
) -> None:
    """The retirement fence is re-checked after signaling, not only before it.

    A departing peer is refused before signaling, so the race left is a retirement
    that lands while signaling runs. Promotion builds and aborted offers retire
    without the signaling lock; this drives that same internal from inside the
    signaling window.
    """

    async def scenario() -> None:
        from therapy.integrations.pipecat.pipeline import register_owner_left_deliver

        handler = FakeRequestHandler()
        release_delivery = asyncio.Event()

        async def run_pipeline(connection: Connection, target: SessionTarget) -> None:
            del connection, target
            await asyncio.Event().wait()

        async def deliver() -> None:
            await release_delivery.wait()

        gateway = make_gateway(handler, run_pipeline)
        target = SessionTarget(session_id="session-a", new_session=False)
        live = await gateway.negotiate(
            WebRTCOffer(sdp="return-across-retirement", type="offer"), target
        )
        await promoted(gateway)
        connection = handler.connections[live.pc_id]
        register_owner_left_deliver(connection, deliver)

        async def retire_during_signaling() -> None:
            handler.inside = None
            assert await gateway._retire_pipeline(  # pyright: ignore[reportPrivateUsage]
                cause="disconnect",
                expected_connection=cast(Connection, connection),
                before_stop=deliver if departs else None,
                wait_for_departure=False,
            )

        handler.inside = retire_during_signaling
        try:
            with pytest.raises(ConnectionConflict):
                await asyncio.wait_for(
                    gateway.negotiate(
                        WebRTCOffer(
                            sdp="return-across-retirement-2",
                            type="offer",
                            pc_id=live.pc_id,
                        ),
                        target,
                    ),
                    timeout=1.0,
                )
            assert gateway._pipeline_connection is None  # pyright: ignore[reportPrivateUsage]
        finally:
            release_delivery.set()
            handler.inside = None
            await gateway.close()

    asyncio.run(scenario())


def test_a_naturally_finished_pipeline_is_fenced_before_its_replacement() -> None:
    """Work outliving its pipeline loses the session once that pipeline ends."""

    async def scenario() -> None:
        from therapy.voice.fence import session_is_live

        handler = FakeRequestHandler()
        release_straggler = asyncio.Event()
        verdicts: list[bool] = []
        stragglers: list[asyncio.Task[None]] = []

        async def straggle() -> None:
            await release_straggler.wait()
            verdicts.append(session_is_live())

        finish_first = asyncio.Event()

        async def run_pipeline(connection: Connection, target: SessionTarget) -> None:
            del target
            if connection.pc_id == "peer-1":
                stragglers.append(asyncio.create_task(straggle()))
                # Ends on its own only after it was installed as the live pipeline.
                await finish_first.wait()
                return
            await asyncio.Event().wait()

        gateway = make_gateway(handler, run_pipeline)
        await gateway.negotiate(
            WebRTCOffer(sdp="finishes-alone", type="offer"),
            SessionTarget(session_id="session-a", new_session=False),
        )
        await promoted(gateway)
        first_task = gateway._pipeline_task  # pyright: ignore[reportPrivateUsage]
        assert first_task is not None
        finish_first.set()
        await asyncio.wait({first_task}, timeout=1.0)
        assert first_task.done()
        assert gateway._pipeline_task is None  # pyright: ignore[reportPrivateUsage]
        await gateway.negotiate(
            WebRTCOffer(sdp="replaces-finished", type="offer"),
            SessionTarget(session_id="session-b", new_session=False),
        )
        await promoted(gateway)
        release_straggler.set()
        await asyncio.wait_for(asyncio.gather(*stragglers), timeout=1.0)
        assert verdicts == [False], (
            "a finished pipeline's straggler still saw a live session"
        )
        await gateway.close()

    asyncio.run(scenario())


def test_a_failed_build_stop_does_not_abandon_the_rest_of_shutdown() -> None:
    """An uninstalled build whose peer fails to close is contained like a departure.

    Observation window: `close()` is checked for 0.5 s while the build's unwind
    is held; it must stay pending, then raise once the unwind is released.
    """

    async def scenario() -> None:
        handler = FakeRequestHandler()
        release_unwind = asyncio.Event()
        unwound = asyncio.Event()

        async def run_pipeline(connection: Connection, target: SessionTarget) -> None:
            del connection, target
            await asyncio.Event().wait()

        async def build_body() -> None:
            try:
                await asyncio.Event().wait()
            finally:
                await release_unwind.wait()
                unwound.set()

        async def fail_disconnect() -> None:
            raise VoiceUnavailable("build peer failed to close")

        gateway = make_gateway(handler, run_pipeline, cancel_timeout=5.0)
        build_task = asyncio.create_task(build_body())
        build_connection = FakeConnection(pc_id="peer-build")
        build_connection.disconnect_hook = fail_disconnect
        gateway._building[build_task] = runtime_module._BuiltPipeline(  # pyright: ignore[reportPrivateUsage]
            task=build_task,
            connection=cast(Connection, build_connection),
            target=SessionTarget(session_id="session-b", new_session=False),
            fence=runtime_module._PipelineFence(),  # pyright: ignore[reportPrivateUsage]
        )

        closing = asyncio.create_task(gateway.close())
        finished_early, _ = await asyncio.wait({closing}, timeout=0.5)
        assert closing not in finished_early, (
            "shutdown returned while the build unwound"
        )
        release_unwind.set()
        with pytest.raises(VoiceUnavailable):
            await asyncio.wait_for(closing, timeout=5.0)
        assert unwound.is_set()
        assert handler.closed
        assert not gateway._building  # pyright: ignore[reportPrivateUsage]

    asyncio.run(scenario())


def test_an_attended_departure_failure_is_reported_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A caller that waits for the departure receives the failure; no extra log."""

    async def scenario() -> None:
        from therapy.integrations.pipecat.pipeline import register_owner_left_deliver

        handler = FakeRequestHandler()
        disconnect_calls = 0

        async def run_pipeline(connection: Connection, target: SessionTarget) -> None:
            del connection, target
            await asyncio.Event().wait()

        async def deliver() -> None:
            return None

        gateway = make_gateway(handler, run_pipeline)
        live = await gateway.negotiate(
            WebRTCOffer(sdp="attended-departure-failure", type="offer"),
            SessionTarget(session_id="session-a", new_session=False),
        )
        await promoted(gateway)
        connection = handler.connections[live.pc_id]

        async def fail_first_disconnect() -> None:
            nonlocal disconnect_calls
            disconnect_calls += 1
            if disconnect_calls == 1:
                raise VoiceUnavailable("peer disconnect failed")

        connection.disconnect_hook = fail_first_disconnect
        register_owner_left_deliver(connection, deliver)
        with pytest.raises(VoiceUnavailable):
            await gateway.disconnect(live.pc_id, owner_left=True)
        await gateway.close()

    with caplog.at_level(logging.WARNING, logger=runtime_module.__name__):
        asyncio.run(scenario())
    assert not [r for r in caplog.records if "voice departure failed" in r.getMessage()]


def test_departure_complete_names_a_new_conversation_forgotten_during_stop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A new conversation's id lives only in the pipeline's registry, which the stop can clear."""
    from therapy.integrations.pipecat import pipeline
    from therapy.observability import logging as observability_logging

    completions: list[dict[str, object]] = []
    real_emit = observability_logging.emit_event

    def record(event_name: str, **fields: object) -> None:
        if event_name == "voice.departure" and fields.get("operation") == "complete":
            completions.append(fields)
        real_emit(event_name, **fields)  # pyright: ignore[reportArgumentType]

    monkeypatch.setattr(observability_logging, "emit_event", record)

    async def scenario() -> None:
        handler = FakeRequestHandler()

        async def run_pipeline(connection: Connection, target: SessionTarget) -> None:
            del target
            pipeline.register_pipeline_session(connection, "materialized-session")
            await asyncio.Event().wait()

        async def deliver() -> None:
            return None

        gateway = make_gateway(handler, run_pipeline)
        live = await gateway.negotiate(
            WebRTCOffer(sdp="departure-new-conversation", type="offer"),
            SessionTarget(session_id=None, new_session=True),
        )
        await promoted(gateway)
        connection = handler.connections[live.pc_id]
        assert pipeline.pipeline_session_id(connection) == "materialized-session"

        async def unwind_on_peer_close() -> None:
            pipeline._forget_pipeline(connection)  # pyright: ignore[reportPrivateUsage]

        connection.disconnect_hook = unwind_on_peer_close
        pipeline.register_owner_left_deliver(connection, deliver)
        await gateway.disconnect(live.pc_id, owner_left=True)
        await gateway.close()

    asyncio.run(scenario())
    assert [c.get("session_id") for c in completions] == ["materialized-session"]


def test_renegotiating_a_pending_peer_leaves_another_peers_soft_departure() -> None:
    """Only the live peer's own renegotiation counts as its owner returning."""

    async def scenario() -> None:
        handler = FakeRequestHandler()

        async def run_pipeline(connection: Connection, target: SessionTarget) -> None:
            del connection, target
            await asyncio.Event().wait()

        gateway = make_gateway(handler, run_pipeline)
        target = SessionTarget(session_id="session-a", new_session=False)
        live_a = await gateway.negotiate(
            WebRTCOffer(sdp="soft-departing-a", type="offer"), target
        )
        await promoted(gateway)
        connection_a = handler.connections[live_a.pc_id]
        assert await gateway.disconnect(
            live_a.pc_id, owner_left=True, pending_turn_ids=("turn-a",)
        )
        handler.peer_cls = FakePeerEmits
        pending_b = await gateway.negotiate(
            WebRTCOffer(sdp="pending-b", type="offer"), target
        )
        try:
            await gateway.negotiate(
                WebRTCOffer(sdp="pending-b-again", type="offer", pc_id=pending_b.pc_id),
                target,
            )
            assert gateway._soft_owner_left_connection is connection_a, (  # pyright: ignore[reportPrivateUsage]
                "a pending peer's renegotiation cleared A's soft departure"
            )
        finally:
            await gateway.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("restart_pc", [False, True], ids=["renegotiate", "restart"])
def test_a_departing_peer_cannot_be_renegotiated_back(restart_pc: bool) -> None:
    """A departing peer's return conflicts before signaling and keeps its answer."""

    async def scenario() -> None:
        from therapy.integrations.pipecat.pipeline import register_owner_left_deliver

        handler = FakeRequestHandler()
        delivery_started = asyncio.Event()
        delivery_cancelled = asyncio.Event()

        async def run_pipeline(connection: Connection, target: SessionTarget) -> None:
            del connection, target
            await asyncio.Event().wait()

        async def deliver() -> None:
            delivery_started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                delivery_cancelled.set()
                raise

        gateway = make_gateway(handler, run_pipeline)
        target = SessionTarget(session_id="session-a", new_session=False)
        live = await gateway.negotiate(
            WebRTCOffer(sdp="departing-return", type="offer"), target
        )
        await promoted(gateway)
        register_owner_left_deliver(handler.connections[live.pc_id], deliver)
        assert await gateway.disconnect(
            live.pc_id, owner_left=True, wait_for_departure=False
        )
        await asyncio.wait_for(delivery_started.wait(), timeout=1.0)
        requests_before = len(handler.requests)
        try:
            with pytest.raises(ConnectionConflict):
                await gateway.negotiate(
                    WebRTCOffer(
                        sdp="departing-return-2",
                        type="offer",
                        pc_id=live.pc_id,
                        restart_pc=restart_pc,
                    ),
                    target,
                )
            assert len(handler.requests) == requests_before, "signaling still ran"
            assert not delivery_cancelled.is_set(), (
                "a refused return cancelled the answer"
            )
        finally:
            await gateway.close()
        assert not gateway._departures  # pyright: ignore[reportPrivateUsage]

    asyncio.run(scenario())


def test_same_peer_return_never_reuses_its_cancelled_departure() -> None:
    """An immediate second departure gets fresh ownership after same-peer return."""

    async def scenario() -> None:
        from therapy.integrations.pipecat.pipeline import register_owner_left_deliver

        handler = FakeRequestHandler()

        async def run_pipeline(connection: Connection, target: SessionTarget) -> None:
            del connection, target
            await asyncio.Event().wait()

        async def deliver() -> None:
            return None

        gateway = make_gateway(handler, run_pipeline)
        target = SessionTarget(session_id="session-a", new_session=False)
        live = await gateway.negotiate(
            WebRTCOffer(sdp="same-peer-prestart-return", type="offer"), target
        )
        await promoted(gateway)
        connection = handler.connections[live.pc_id]
        register_owner_left_deliver(connection, deliver)

        assert await gateway.disconnect(
            live.pc_id,
            owner_left=True,
            wait_for_departure=False,
        )
        first_departure = gateway._departures[live.pc_id]  # pyright: ignore[reportPrivateUsage]
        first_work = first_departure.work
        assert first_work is not None
        assert gateway._adopt_departure(first_departure)  # pyright: ignore[reportPrivateUsage]
        assert first_work.cancelling() == 1

        second_work = gateway._start_departure(  # pyright: ignore[reportPrivateUsage]
            task=first_departure.pipeline_task,
            connection=cast(Connection, connection),
            target=target,
            fence=first_departure.fence,
            pending_turn_ids=frozenset(),
            deliver=deliver,
        )

        assert second_work is not first_work, "the cancelled departure was reused"
        second_work.cancel()
        await gateway.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("headless", [False, True], ids=["owner-left", "headless"])
def test_gateway_leaves_progressing_departure_owned_past_the_old_answer_age(
    monkeypatch: pytest.MonkeyPatch, headless: bool
) -> None:
    """One loop tick past 240 s cannot steal a deliverer's still-bounded work."""

    async def scenario() -> None:
        from therapy.integrations.pipecat.pipeline import register_owner_left_deliver
        from therapy.write_fence import writes_permitted

        loop = asyncio.get_running_loop()
        real_time = loop.time
        offset = 0.0

        def virtual_time() -> float:
            return real_time() + offset

        monkeypatch.setattr(loop, "time", virtual_time)
        handler = FakeRequestHandler()
        entered, advance, completed = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def deliver() -> None:
            nonlocal offset
            entered.set()
            await advance.wait()
            offset = 241.0
            crossed = asyncio.Event()
            loop.call_at(loop.time(), crossed.set)
            await crossed.wait()
            if writes_permitted():
                completed.set()

        async def run_pipeline(connection: Connection, target: SessionTarget) -> None:
            del target

            register_owner_left_deliver(connection, deliver)
            await asyncio.Event().wait()

        async def recovery(connection: Connection, target: SessionTarget) -> None:
            del connection, target
            await deliver()

        gateway = PipecatVoiceGateway(
            handler=handler,
            request_factory=lambda offer: offer,
            pipeline_runner=run_pipeline,
            recovery_runner=recovery,
        )
        try:
            if headless:
                pc_id = "recovery-work"
                await gateway.recover(pc_id, "session-a")
            else:
                live = await gateway.negotiate(
                    WebRTCOffer(sdp="departing", type="offer"),
                    SessionTarget(session_id="session-a", new_session=False),
                )
                await promoted(gateway)
                pc_id = live.pc_id
                assert await gateway.disconnect(pc_id, owner_left=True, wait_for_departure=False)
            # Window: the deliverer entering to its first completed tick past old H.
            # RED: the runtime cancels it at H and it never records completion.
            async with asyncio.timeout(5.0):
                await entered.wait()
            work = gateway._departures[pc_id].work  # pyright: ignore[reportPrivateUsage]
            assert work is not None
            advance.set()
            await asyncio.wait_for(work, timeout=250.0)
            assert completed.is_set(), "answer-age timer cancelled the deliverer"
        finally:
            await gateway.close()

    asyncio.run(scenario())


def test_recovery_releases_its_slot_while_the_store_build_is_still_parked(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path,
) -> None:
    """The real headless setup can stop before its intake scheduler exists."""
    from therapy.integrations.pipecat import pipeline
    from therapy.memory.store import VOICE_INTAKE_CLAIM_LEASE_S
    from therapy.voice.fence import session_is_live
    from therapy.voice.promotion import PromotesAtOnce
    from therapy.voice.recovery_policy import recovery_placement_budget_s
    from therapy.voice.workers.recovery import SWEEP_EVERY_S

    del data_dir
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")

    async def exercise() -> None:
        loop = asyncio.get_running_loop()
        real_time = loop.time
        offset = 0.0
        monkeypatch.setattr(loop, "time", lambda: real_time() + offset)
        building, release, over = asyncio.Event(), asyncio.Event(), asyncio.Event()
        fenced: list[bool] = []
        build = pipeline.load_off_the_event_loop

        async def parked[T](work: Callable[[], T]) -> T:
            if not building.is_set():
                building.set()
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    fenced.append(not session_is_live())
                    await release.wait()
                    raise
            return await build(work)

        class Authority(PromotesAtOnce):
            def peer_over(self, pc_id: str) -> None:
                assert pc_id == "recovery-store-build"
                over.set()

        monkeypatch.setattr(pipeline, "load_off_the_event_loop", parked)
        gateway = PipecatVoiceGateway(
            handler=FakeRequestHandler(), request_factory=lambda offer: offer,
            authority=Authority(),
        )
        admission = pipeline.pending_turn_admission_budget_s()
        try:
            await gateway.recover("recovery-store-build", "session")
            async with asyncio.timeout(admission):
                await building.wait()
            offset = recovery_placement_budget_s(VOICE_INTAKE_CLAIM_LEASE_S) + admission + SWEEP_EVERY_S
            async with asyncio.timeout(2 * SWEEP_EVERY_S):
                await over.wait()
            assert fenced == [True]
            assert not gateway.holds_departure("recovery-store-build")
            assert not release.is_set()
        finally:
            release.set()
            await gateway.close()

    asyncio.run(exercise())


def test_recovery_releases_its_slot_when_the_store_fences_its_claim(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    """A durable loss must retire the runner, not send it to claim new work."""
    from therapy.integrations.pipecat.pipeline import pending_turn_admission_budget_s
    from therapy.memory.store import VoiceIntakeRecord
    from therapy.voice.promotion import PromotesAtOnce

    del data_dir
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    session, job, turn = uuid4().hex, "headless-with-fenced-claim", "first-accepted"
    pcm = b"\x10\x27\xf0\xd8" * 800
    store = MemoryStore()
    store.accept_voice_intake(session, turn, pcm, 16_000)
    claim = MemoryStore.claim_pending_voice_intakes
    fenced: list[str] = []

    def claim_then_fence(
        db: MemoryStore, session_id: str, *, claimant: str, max_bytes: int,
        excluding: frozenset[str],
    ) -> list[VoiceIntakeRecord]:
        if fenced:
            return []  # Work remains owed, but only a successor may touch it.
        rows = claim(db, session_id, claimant=claimant, max_bytes=max_bytes, excluding=excluding)
        if rows:
            assert [row.client_turn_id for row in rows] == [turn]
            assert db.release_voice_intake_claims(claimant) == 1
            fenced.append(claimant)
        return rows

    monkeypatch.setattr(MemoryStore, "claim_pending_voice_intakes", claim_then_fence)

    async def exercise() -> None:
        over = asyncio.Event()

        class Authority(PromotesAtOnce):
            def peer_over(self, pc_id: str) -> None:
                assert pc_id == job
                over.set()

        gateway = PipecatVoiceGateway(
            handler=FakeRequestHandler(), request_factory=lambda offer: offer,
            authority=Authority(),
        )
        try:
            await gateway.recover(job, session)
            async with asyncio.timeout(pending_turn_admission_budget_s()):
                await over.wait()
            assert not gateway.holds_departure(job)
        finally:
            await gateway.close()

    asyncio.run(exercise())
    [claimant] = fenced
    assert claimant.startswith(f"{job}:")
    remaining = store.voice_intake(turn)
    assert remaining is not None
    assert (remaining.state, remaining.claim_token, remaining.pcm) == ("pending_transcription", None, pcm)
    reasons = [
        getattr(record, "reason", None) for record in caplog.records
        if getattr(record, "pc_id", None) == job and getattr(record, "outcome", None) == "retired"
    ]
    assert reasons == ["claim_fenced"]


def test_recovery_releases_its_slot_while_a_progress_write_is_parked(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path,
) -> None:
    """Retire the real runner before its parked reconciliation can observe the fence."""
    from tests.suites.unit.test_headless_recovery_retirement import (
        test_main_fence_releases_headless_slot_before_parked_progress_write_returns,
    )

    test_main_fence_releases_headless_slot_before_parked_progress_write_returns(monkeypatch, data_dir)


def test_peer_close_waits_for_pending_departure_admission() -> None:
    """A fast disconnect ACK cannot stop A before durable admission settles."""

    async def scenario() -> None:
        from therapy.integrations.pipecat.pipeline import (
            pipeline_departure_is_owned,
            register_owner_left_deliver,
            register_pending_turn_acceptance_waiter,
        )

        handler = FakeRequestHandler()
        admission_terminal = asyncio.Event()
        delivery_finished = asyncio.Event()
        pipeline_stopped = asyncio.Event()
        turn_id = "admission-pending-at-peer-close"

        async def run_pipeline(connection: Connection, target: SessionTarget) -> None:
            del target

            async def wait_for_terminal(turn_ids: frozenset[str]) -> None:
                assert turn_ids == frozenset({turn_id})
                await admission_terminal.wait()

            async def deliver() -> None:
                delivery_finished.set()

            register_pending_turn_acceptance_waiter(connection, wait_for_terminal)
            register_owner_left_deliver(connection, deliver)
            try:
                await asyncio.Event().wait()
            finally:
                pipeline_stopped.set()

        gateway = make_gateway(handler, run_pipeline)
        live = await gateway.negotiate(
            WebRTCOffer(sdp="pending-admission", type="offer"),
            SessionTarget(session_id="session-a", new_session=False),
        )
        await promoted(gateway)
        connection = handler.connections[live.pc_id]

        assert await gateway.disconnect(
            live.pc_id,
            owner_left=True,
            pending_turn_ids=(turn_id,),
        )
        assert await gateway.disconnect(
            live.pc_id,
            owner_left=True,
            wait_for_departure=False,
        )
        departure_work = gateway._departures[live.pc_id].work  # pyright: ignore[reportPrivateUsage]
        assert departure_work is not None

        assert pipeline_departure_is_owned(connection)
        assert not admission_terminal.is_set()
        assert not delivery_finished.is_set()
        assert not pipeline_stopped.is_set(), (
            "the acknowledged peer close stopped A before admission was terminal"
        )

        admission_terminal.set()
        await asyncio.wait_for(asyncio.shield(departure_work), timeout=1.0)

        assert delivery_finished.is_set()
        assert pipeline_stopped.is_set()
        assert not pipeline_departure_is_owned(connection)
        assert connection.disconnected is True
        await gateway.close()

    asyncio.run(scenario())


def test_departing_answer_does_not_block_replacement_pipeline_start(
    tmp_path: Path,
) -> None:
    """A replacement launches while the old answer remains owned and blocked."""

    async def scenario() -> None:
        handler = FakeRequestHandler()
        store = MemoryStore(tmp_path)
        session_a = store.create_session()
        session_b = store.create_session()
        delivery_started = asyncio.Event()
        release_answer = asyncio.Event()
        replacement_started = asyncio.Event()
        deliveries = 0

        async def run_pipeline(connection: Connection, target: SessionTarget) -> None:
            nonlocal deliveries
            if target.session_id == session_b:
                replacement_started.set()
                await asyncio.Event().wait()
                return

            from therapy.integrations.pipecat.pipeline import (
                register_owner_left_deliver,
            )

            async def finish_and_deliver() -> None:
                nonlocal deliveries
                delivery_started.set()
                await release_answer.wait()
                store.add_turn(session_a, "assistant", "text", "en", "finished")
                deliveries += 1

            register_owner_left_deliver(connection, finish_and_deliver)
            await asyncio.Event().wait()

        gateway = make_gateway(handler, run_pipeline)
        first = await gateway.negotiate(
            WebRTCOffer(sdp="conversation-a", type="offer"),
            SessionTarget(session_id=session_a, new_session=False),
        )
        await promoted(gateway)
        leaving = asyncio.create_task(gateway.disconnect(first.pc_id, owner_left=True))
        await asyncio.wait_for(delivery_started.wait(), timeout=1.0)
        try:
            second = await gateway.negotiate(
                WebRTCOffer(sdp="conversation-b", type="offer"),
                SessionTarget(session_id=session_b, new_session=False),
            )
            promoter = (
                gateway._pending_reaper  # pyright: ignore[reportPrivateUsage]
            )
            assert promoter is not None
            started, _ = await asyncio.wait({promoter}, timeout=0.2)
            assert promoter in started, (
                "the replacement pipeline waited for the departing answer"
            )
            assert replacement_started.is_set()
            assert handler.connections[first.pc_id].disconnected is False

            release_answer.set()
            assert await asyncio.wait_for(leaving, timeout=1.0) is True
            assert [turn["text"] for turn in store.session_turns(session_a)] == [
                "finished"
            ]
            assert deliveries == 1
            assert handler.connections[first.pc_id].disconnect_calls == 1
            assert handler.connections[second.pc_id].disconnected is False
        finally:
            release_answer.set()
            await asyncio.gather(leaving, return_exceptions=True)
            await gateway.close()

    asyncio.run(scenario())


def test_a_failed_return_cannot_cancel_the_departing_turn_it_would_replace(
    tmp_path: Path,
) -> None:
    """A real replacement build fails while A still owns and owes U."""

    async def scenario() -> None:
        from therapy.integrations.pipecat.pipeline import register_owner_left_deliver

        handler = FakeRequestHandler()
        store = MemoryStore(tmp_path)
        session = store.create_session()
        turn = str(uuid4())
        pcm = b"\x01\x00" * 16
        store.accept_voice_intake(session, turn, pcm, 16_000)
        release, started, cancelled = asyncio.Event(), asyncio.Event(), asyncio.Event()
        building_return = False
        failed = asyncio.Event()
        claims: list[str] = []

        async def build(connection: Connection, target: SessionTarget) -> None:
            assert target.session_id == session
            if building_return:
                failed.set()
                raise RuntimeError("controlled replacement build failure")
            [claim] = store.claim_pending_voice_intakes(session, claimant=f"{connection.pc_id}:held")
            assert claim.claim_token is not None
            token = claim.claim_token
            claims.append(token)

            async def deliver() -> None:
                started.set()
                try:
                    await release.wait()
                except asyncio.CancelledError:
                    cancelled.set()
                    raise
                store.add_turn_once(
                    session, "user", "voice", "en", "heard", client_turn_id=turn,
                    voice_intake_claim=token,
                )
                result = store.commit_voice_reply(session, [turn], {turn: token}, "voice", "en", "answered")
                assert result.verdict == "won"
                assert store.set_turn_audio(session, result.turn_id, pcm, voice_intake_claim=token)

            register_owner_left_deliver(connection, deliver)
            await asyncio.Event().wait()

        gateway = make_gateway(handler, build)
        target = SessionTarget(session_id=session, new_session=False)
        a = await gateway.negotiate(WebRTCOffer(sdp="a", type="offer"), target)
        await promoted(gateway)
        leaving = asyncio.create_task(gateway.disconnect(a.pc_id, owner_left=True))
        try:
            # The existing promotion bound is the safety guard; the Events drive the race.
            async with asyncio.timeout(PENDING_PEER_BUDGET_S):
                await started.wait()
                building_return = True
                await gateway.negotiate(WebRTCOffer(sdp="b fails", type="offer"), target)
                await failed.wait()
                promoter = gateway._pending_reaper  # pyright: ignore[reportPrivateUsage]
                if promoter is not None:
                    await asyncio.shield(promoter)
                assert not cancelled.is_set(), "B's grant cancelled A's detached answer"
                intake = store.voice_intake(turn)
                assert intake is not None
                assert intake.claim_token in claims, "B's failed build dropped A's claim"
                release.set()
                assert await leaving
            assert [row["text"] for row in store.session_turns(session)] == ["heard", "answered"]
            [publication] = store.voice_reply_publications(session)
            assert publication.client_turn_ids == (turn,)
            assert publication.published_by is not None
            assert publication.published_by.startswith(a.pc_id + ":")
        finally:
            release.set()
            await asyncio.gather(leaving, return_exceptions=True)
            await gateway.close()

    asyncio.run(scenario())


def test_replacement_preserves_pending_departure_work_and_delivery(
    tmp_path: Path,
) -> None:
    """A soft departure keeps accepted work alive after another session starts."""

    async def scenario() -> None:
        handler = FakeRequestHandler()
        store = MemoryStore(tmp_path)
        session_a = store.create_session()
        session_b = store.create_session()
        turn_id = "accepted-before-replacement"
        store.accept_voice_intake(session_a, turn_id, b"\x01\x00" * 16, 16_000)
        consume_intake = asyncio.Event()
        answer_finished = asyncio.Event()
        replacement_started = asyncio.Event()
        old_stopped = asyncio.Event()
        deliveries = 0

        async def run_pipeline(connection: Connection, target: SessionTarget) -> None:
            nonlocal deliveries
            if target.session_id == session_b:
                replacement_started.set()
                await asyncio.Event().wait()
                return

            from therapy.integrations.pipecat.pipeline import (
                register_owner_left_deliver,
                register_pending_turn_acceptance_waiter,
            )

            async def wait_for_acceptance(turn_ids: frozenset[str]) -> None:
                assert turn_ids == frozenset({turn_id})

            async def deliver() -> None:
                nonlocal deliveries
                await answer_finished.wait()
                deliveries += 1

            register_pending_turn_acceptance_waiter(connection, wait_for_acceptance)
            register_owner_left_deliver(connection, deliver)
            try:
                await consume_intake.wait()
                [claim] = store.claim_pending_voice_intakes(
                    session_a, claimant="departing-pipeline"
                )
                assert claim.claim_token is not None
                store.add_turn(session_a, "user", "voice", "en", "heard")
                assert store.finish_voice_intake(
                    turn_id, "completed", claim_token=claim.claim_token
                )
                store.add_turn(session_a, "assistant", "text", "en", "answered")
                answer_finished.set()
                await asyncio.Event().wait()
            finally:
                old_stopped.set()

        gateway = make_gateway(handler, run_pipeline)
        first = await gateway.negotiate(
            WebRTCOffer(sdp="conversation-a", type="offer"),
            SessionTarget(session_id=session_a, new_session=False),
        )
        await promoted(gateway)
        assert await gateway.disconnect(
            first.pc_id,
            owner_left=True,
            pending_turn_ids=(turn_id,),
        )

        try:
            second = await gateway.negotiate(
                WebRTCOffer(sdp="conversation-b", type="offer"),
                SessionTarget(session_id=session_b, new_session=False),
            )
            await asyncio.wait_for(promoted(gateway), timeout=0.2)
            assert replacement_started.is_set()
            assert not old_stopped.is_set()

            consume_intake.set()
            await asyncio.wait_for(old_stopped.wait(), timeout=1.0)
            assert [turn["role"] for turn in store.session_turns(session_a)] == [
                "user",
                "assistant",
            ]
            assert deliveries == 1
            assert handler.connections[first.pc_id].disconnect_calls == 1
            assert handler.connections[second.pc_id].disconnected is False
        finally:
            consume_intake.set()
            await gateway.close()

    asyncio.run(scenario())


def test_a_fresh_pipeline_return_retires_its_old_peer_as_that_materialized_session(
    broad_log: io.StringIO,
) -> None:
    """A fresh peer returning to materialized A replaces it as the same session.

    A was offered with no session id, so only the session it materialized says
    that B is its return. Nothing moves at connect (C2 R18): A retires at B's
    commit and its departure delivers. Mutation: read the offer's id alone -> the
    retirement reads `preempted`.
    """

    async def scenario() -> tuple[str, str]:
        from therapy.integrations.pipecat import pipeline as pipeline_module

        register_candidate = getattr(pipeline_module, "register_pipeline_session", None)
        assert callable(register_candidate), (
            "the runtime has no resolved-session registration boundary"
        )
        register_pipeline_session = cast(
            "Callable[[object, str], None]", register_candidate
        )
        handler = FakeRequestHandler()
        # 32 hex digits: the log keeps a session id only when it parses as a UUID.
        materialized_session = "0123456789abcdef0123456789abcdef"
        returned = asyncio.Event()
        delivered = asyncio.Event()
        starts = 0
        deliveries = 0

        async def run_pipeline(connection: Connection, target: SessionTarget) -> None:
            nonlocal starts
            starts += 1
            register_pipeline_session(connection, materialized_session)
            if starts == 1:
                from therapy.integrations.pipecat.pipeline import (
                    register_owner_left_deliver,
                    register_owner_returned,
                )

                async def deliver() -> None:
                    nonlocal deliveries
                    deliveries += 1
                    delivered.set()

                register_owner_left_deliver(connection, deliver)
                register_owner_returned(connection, returned.set)
            await asyncio.Event().wait()

        gateway = make_gateway(handler, run_pipeline)
        first = await gateway.negotiate(
            WebRTCOffer(sdp="fresh-a", type="offer"),
            SessionTarget(session_id=None, new_session=True),
        )
        await promoted(gateway)
        assert await gateway.disconnect(
            first.pc_id,
            owner_left=True,
            pending_turn_ids=("turn-a",),
        )

        resumed = await gateway.negotiate(
            WebRTCOffer(sdp="return-a", type="offer"),
            SessionTarget(session_id=materialized_session, new_session=False),
        )
        await promoted(gateway)
        await asyncio.wait_for(delivered.wait(), timeout=1.0)
        assert resumed.pc_id != first.pc_id
        assert not returned.is_set(), "connecting suppressed the old departure"
        assert starts == 2
        assert deliveries == 1
        await gateway.close()
        return first.pc_id, resumed.pc_id

    first, resumed = asyncio.run(scenario())

    records = [json.loads(line) for line in broad_log.getvalue().splitlines()]
    retirements = [
        record
        for record in records
        if record.get("event.name") == "voice.retirement"
        and record.get("pc_id") == first
    ]
    print(f"[return] {retirements}")
    (retirement,) = retirements
    assert retirement["cause"] == "same_session"
    assert retirement["replaced_by_pc_id"] == resumed
    assert retirement["session_id"] == "0123456789abcdef0123456789abcdef"


def _owner_left_events(stream: io.StringIO) -> list[dict[str, object]]:
    """Return structured owner-left events from the broad log."""
    events: list[dict[str, object]] = []
    for line in stream.getvalue().splitlines():
        event = json.loads(line)
        if not isinstance(event, dict):
            continue
        payload = cast("dict[str, object]", event)
        if payload.get("event.name") != "voice.owner_left":
            continue
        events.append(payload)
    return events


def test_soft_owner_left_keeps_pipeline_alive_until_durable_ack_then_disconnects(
    tmp_path: Path,
    broad_log: io.StringIO,
) -> None:
    """A late end reaches the durable store before the client's final close."""

    async def scenario() -> None:
        handler = FakeRequestHandler()
        store = MemoryStore(tmp_path)
        session_id = store.create_session()
        turn_id = "turn-after-owner-left"
        end_arrived = asyncio.Event()
        ack_sent = asyncio.Event()
        lifecycle: list[str] = []

        async def run_pipeline(connection: Connection, target: SessionTarget) -> None:
            del connection
            assert target.session_id == session_id
            await end_arrived.wait()
            store.accept_voice_intake(session_id, turn_id, b"\x01\x00" * 16, 16_000)
            lifecycle.append("durable-ack")
            ack_sent.set()
            await asyncio.Event().wait()

        gateway = make_gateway(handler, run_pipeline)
        target = SessionTarget(session_id=session_id, new_session=False)
        answer = await gateway.negotiate(
            WebRTCOffer(sdp="owner-left-pending", type="offer"), target
        )
        await promoted(gateway)
        connection = handler.connections[answer.pc_id]
        from therapy.integrations.pipecat.pipeline import register_owner_left_deliver

        async def deliver_owner_left() -> None:
            lifecycle.append("owner-left-delivered")

        async def record_peer_close() -> None:
            lifecycle.append("peer-closed")

        register_owner_left_deliver(connection, deliver_owner_left)
        connection.disconnect_hook = record_peer_close

        soft_request = asyncio.create_task(
            gateway.disconnect(
                answer.pc_id,
                owner_left=True,
                pending_turn_ids=(turn_id,),
            )
        )
        try:
            done, _ = await asyncio.wait({soft_request}, timeout=0.05)
            assert soft_request in done, (
                "soft owner-left waited instead of returning immediately"
            )
            assert soft_request.result() is True
            assert connection.disconnected is False
            assert store.voice_intake(turn_id) is None
            assert lifecycle == []

            end_arrived.set()
            await asyncio.wait_for(ack_sent.wait(), timeout=1.0)
            intake = store.voice_intake(turn_id)
            assert intake is not None
            assert intake.pcm == b"\x01\x00" * 16

            assert await gateway.disconnect(answer.pc_id) is True
            assert lifecycle == [
                "durable-ack",
                "owner-left-delivered",
                "peer-closed",
            ]
            soft_events = [
                event
                for event in _owner_left_events(broad_log)
                if event.get("outcome") == "soft_pending_turns"
            ]
            assert len(soft_events) == 1
            assert soft_events[0].get("count") == 1
        finally:
            if not soft_request.done():
                soft_request.cancel()
                await asyncio.gather(soft_request, return_exceptions=True)
            connection.disconnect_hook = None
            await gateway.close()

    asyncio.run(scenario())


def test_peer_close_starts_soft_owner_left_departure_once() -> None:
    """A peer close promotes soft owner-left into the owned departure path."""

    async def scenario() -> None:
        from therapy.integrations.pipecat import pipeline as pipeline_module
        from therapy.integrations.pipecat.pipeline import (
            pipeline_departure_is_owned,
            register_owner_left_deliver,
            register_pending_turn_acceptance_waiter,
        )

        handler = FakeRequestHandler()
        admission_terminal = asyncio.Event()
        pipeline_stopped = asyncio.Event()
        turn_id = "pending-at-soft-peer-close"
        deliveries = 0

        async def run_pipeline(connection: Connection, target: SessionTarget) -> None:
            del target

            async def wait_for_terminal(turn_ids: frozenset[str]) -> None:
                assert turn_ids == frozenset({turn_id})
                await admission_terminal.wait()

            async def deliver_owner_left() -> None:
                nonlocal deliveries
                deliveries += 1

            register_pending_turn_acceptance_waiter(connection, wait_for_terminal)
            register_owner_left_deliver(connection, deliver_owner_left)
            try:
                await asyncio.Event().wait()
            finally:
                pipeline_stopped.set()

        gateway = make_gateway(handler, run_pipeline)
        target = SessionTarget(session_id="session-a", new_session=False)
        live = await gateway.negotiate(
            WebRTCOffer(sdp="soft-peer-close", type="offer"), target
        )
        await promoted(gateway)
        connection = handler.connections[live.pc_id]
        pipeline_task = gateway._pipeline_task  # pyright: ignore[reportPrivateUsage]
        assert pipeline_task is not None

        assert await gateway.disconnect(
            live.pc_id,
            owner_left=True,
            pending_turn_ids=(turn_id,),
        )
        assert pipeline_departure_is_owned(connection)

        callback_candidate: object = getattr(
            pipeline_module, "soft_owner_left_peer_closed", None
        )
        assert callable(callback_candidate), (
            "the pipeline has no soft owner-left peer-close dispatcher"
        )
        peer_closed = cast("Callable[[object], Awaitable[bool]]", callback_candidate)
        assert await asyncio.wait_for(peer_closed(connection), timeout=0.05)

        departure = gateway._departures[live.pc_id]  # pyright: ignore[reportPrivateUsage]
        departure_work = departure.work
        assert departure_work is not None
        assert departure.pending_turn_ids == frozenset({turn_id})
        assert pipeline_departure_is_owned(connection)
        assert not pipeline_task.done(), "peer-close cancelled the pipeline directly"
        assert not pipeline_stopped.is_set()
        assert deliveries == 0

        assert await gateway.disconnect(live.pc_id) is False
        assert gateway._departures[live.pc_id] is departure  # pyright: ignore[reportPrivateUsage]
        assert departure.work is departure_work
        assert deliveries == 0

        admission_terminal.set()
        await asyncio.wait_for(asyncio.shield(departure_work), timeout=1.0)
        assert deliveries == 1
        assert pipeline_stopped.is_set()
        assert not pipeline_departure_is_owned(connection)
        assert connection.disconnect_calls == 1
        await gateway.close()

    asyncio.run(scenario())


def test_plain_disconnect_departs_only_when_pipeline_owes_turns(
    broad_log: io.StringIO,
) -> None:
    """A plain close preserves owed work without changing empty-pipeline stops."""

    def retirement_events() -> list[dict[str, object]]:
        events: list[dict[str, object]] = []
        for line in broad_log.getvalue().splitlines():
            event_value: object = json.loads(line)
            if not isinstance(event_value, dict):
                continue
            event = cast("dict[object, object]", event_value)
            if event.get("event.name") == "voice.retirement":
                events.append(cast("dict[str, object]", event))
        return events

    async def owed_scenario() -> None:
        from therapy.integrations.pipecat.pipeline import (
            OwedTurns,
            register_owed_turns_query,
            register_owner_left_deliver,
            register_pending_turn_acceptance_waiter,
        )

        handler = FakeRequestHandler()
        admission_terminal = asyncio.Event()
        pipeline_stopped = asyncio.Event()
        turn_id = "owed-before-owner-left"
        deliveries = 0

        async def run_pipeline(connection: Connection, target: SessionTarget) -> None:
            del target

            async def wait_for_terminal(turn_ids: frozenset[str]) -> None:
                assert turn_ids == frozenset({turn_id})
                await admission_terminal.wait()

            async def deliver_owner_left() -> None:
                nonlocal deliveries
                deliveries += 1

            register_owed_turns_query(
                connection,
                lambda: OwedTurns(
                    admitting=frozenset({turn_id}), answering=frozenset()
                ),
            )
            register_pending_turn_acceptance_waiter(connection, wait_for_terminal)
            register_owner_left_deliver(connection, deliver_owner_left)
            try:
                await asyncio.Event().wait()
            finally:
                pipeline_stopped.set()

        gateway = make_gateway(handler, run_pipeline)
        target = SessionTarget(session_id="session-a", new_session=False)
        live = await gateway.negotiate(
            WebRTCOffer(sdp="owed-plain-disconnect", type="offer"), target
        )
        await promoted(gateway)
        pipeline_task = gateway._pipeline_task  # pyright: ignore[reportPrivateUsage]
        assert pipeline_task is not None

        assert await gateway.disconnect(live.pc_id)
        departure = gateway._departures.get(  # pyright: ignore[reportPrivateUsage]
            live.pc_id
        )
        assert departure is not None, (
            "plain disconnect stopped a pipeline with owed work"
        )
        departure_work = departure.work
        assert departure_work is not None
        assert departure.pending_turn_ids == frozenset({turn_id})
        retirement = retirement_events()[-1]
        assert retirement["outcome"] == "departure_pending"
        assert retirement["count"] == 1
        assert not pipeline_task.done(), "plain disconnect cancelled the owed pipeline"
        assert not pipeline_stopped.is_set()
        assert deliveries == 0

        assert not await gateway.disconnect(
            live.pc_id,
            owner_left=True,
            pending_turn_ids=(turn_id,),
        )
        assert (
            gateway._departures[live.pc_id] is departure  # pyright: ignore[reportPrivateUsage]
        )
        assert departure.work is departure_work
        assert deliveries == 0

        admission_terminal.set()
        await asyncio.wait_for(asyncio.shield(departure_work), timeout=1.0)
        assert deliveries == 1
        assert pipeline_stopped.is_set()
        await gateway.close()

    async def answering_scenario() -> None:
        from therapy.integrations.pipecat.pipeline import (
            OwedTurns,
            register_owed_turns_query,
            register_owner_left_deliver,
            register_pending_turn_acceptance_waiter,
        )

        handler = FakeRequestHandler()
        pipeline_stopped = asyncio.Event()
        turn_id = "stored-awaiting-answer"
        deliveries = 0

        async def run_pipeline(connection: Connection, target: SessionTarget) -> None:
            del target

            async def wait_for_terminal(turn_ids: frozenset[str]) -> None:
                raise AssertionError(f"a stored turn waited for admission: {turn_ids}")

            async def deliver_owner_left() -> None:
                nonlocal deliveries
                deliveries += 1

            register_owed_turns_query(
                connection,
                lambda: OwedTurns(
                    admitting=frozenset(), answering=frozenset({turn_id})
                ),
            )
            register_pending_turn_acceptance_waiter(connection, wait_for_terminal)
            register_owner_left_deliver(connection, deliver_owner_left)
            try:
                await asyncio.Event().wait()
            finally:
                pipeline_stopped.set()

        gateway = make_gateway(handler, run_pipeline)
        target = SessionTarget(session_id="session-c", new_session=False)
        live = await gateway.negotiate(
            WebRTCOffer(sdp="answering-plain-disconnect", type="offer"), target
        )
        await promoted(gateway)

        assert await gateway.disconnect(live.pc_id)
        departure = gateway._departures.get(  # pyright: ignore[reportPrivateUsage]
            live.pc_id
        )
        assert departure is not None, (
            "plain disconnect stopped a pipeline still answering a stored turn"
        )
        assert departure.pending_turn_ids == frozenset()
        retirement = retirement_events()[-1]
        assert retirement["outcome"] == "departure_pending"
        assert retirement["count"] == 1
        departure_work = departure.work
        assert departure_work is not None
        await asyncio.wait_for(asyncio.shield(departure_work), timeout=1.0)
        assert deliveries == 1
        assert pipeline_stopped.is_set()
        await gateway.close()

    async def empty_scenario() -> None:
        from therapy.integrations.pipecat.pipeline import (
            OwedTurns,
            register_owed_turns_query,
        )

        handler = FakeRequestHandler()
        pipeline_stopped = asyncio.Event()

        async def run_pipeline(connection: Connection, target: SessionTarget) -> None:
            del target
            register_owed_turns_query(
                connection, lambda: OwedTurns(frozenset(), frozenset())
            )
            try:
                await asyncio.Event().wait()
            finally:
                pipeline_stopped.set()

        gateway = make_gateway(handler, run_pipeline)
        target = SessionTarget(session_id="session-b", new_session=False)
        live = await gateway.negotiate(
            WebRTCOffer(sdp="empty-plain-disconnect", type="offer"), target
        )
        await promoted(gateway)

        assert await gateway.disconnect(live.pc_id)
        await asyncio.wait_for(pipeline_stopped.wait(), timeout=1.0)
        assert live.pc_id not in gateway._departures  # pyright: ignore[reportPrivateUsage]
        assert handler.connections[live.pc_id].disconnect_calls == 1
        retirement = retirement_events()[-1]
        assert retirement["outcome"] == "stop"
        assert retirement["count"] == 0
        await gateway.close()

    asyncio.run(owed_scenario())
    asyncio.run(answering_scenario())
    asyncio.run(empty_scenario())


def test_a_plain_disconnect_naming_a_turn_departs_for_it() -> None:
    """A hang-up that names an unconfirmed turn waits for it, even if the turn's
    end has not reached the pipeline yet (data channel vs HTTP race)."""

    async def scenario() -> None:
        from therapy.integrations.pipecat.pipeline import (
            OwedTurns,
            register_owed_turns_query,
            register_owner_left_deliver,
            register_pending_turn_acceptance_waiter,
        )

        handler = FakeRequestHandler()
        admission_terminal = asyncio.Event()
        pipeline_stopped = asyncio.Event()
        turn_id = "named-by-the-hang-up"
        awaited: list[frozenset[str]] = []
        deliveries = 0

        async def run_pipeline(connection: Connection, target: SessionTarget) -> None:
            del target

            async def wait_for_terminal(turn_ids: frozenset[str]) -> None:
                awaited.append(turn_ids)
                await admission_terminal.wait()

            async def deliver_owner_left() -> None:
                nonlocal deliveries
                deliveries += 1

            register_owed_turns_query(
                connection, lambda: OwedTurns(frozenset(), frozenset())
            )
            register_pending_turn_acceptance_waiter(connection, wait_for_terminal)
            register_owner_left_deliver(connection, deliver_owner_left)
            try:
                await asyncio.Event().wait()
            finally:
                pipeline_stopped.set()

        gateway = make_gateway(handler, run_pipeline)
        target = SessionTarget(session_id="session-named", new_session=False)
        live = await gateway.negotiate(
            WebRTCOffer(sdp="named-plain-disconnect", type="offer"), target
        )
        await promoted(gateway)

        assert await gateway.disconnect(live.pc_id, pending_turn_ids=(turn_id,))
        departure = gateway._departures.get(  # pyright: ignore[reportPrivateUsage]
            live.pc_id
        )
        assert departure is not None, (
            "a hang-up naming an unconfirmed turn stopped its pipeline"
        )
        assert departure.pending_turn_ids == frozenset({turn_id})
        departure_work = departure.work
        assert departure_work is not None
        await asyncio.sleep(0)
        assert awaited == [frozenset({turn_id})]
        assert not pipeline_stopped.is_set()

        admission_terminal.set()
        await asyncio.wait_for(asyncio.shield(departure_work), timeout=1.0)
        assert deliveries == 1
        assert pipeline_stopped.is_set()
        await gateway.close()

    asyncio.run(scenario())


def test_soft_owner_left_fallback_retires_when_client_never_disconnects(
    monkeypatch: pytest.MonkeyPatch,
    broad_log: io.StringIO,
) -> None:
    """The frozen-page fallback performs owner-left delivery exactly once."""
    monkeypatch.setattr(
        runtime_module, "_SOFT_OWNER_LEFT_FALLBACK_S", 0.01, raising=False
    )

    async def scenario() -> None:
        handler = FakeRequestHandler()

        async def run_pipeline(connection: Connection, target: SessionTarget) -> None:
            del connection, target
            await asyncio.Event().wait()

        gateway = make_gateway(handler, run_pipeline)
        target = SessionTarget(session_id=None, new_session=True)
        answer = await gateway.negotiate(
            WebRTCOffer(sdp="owner-left-bound", type="offer"), target
        )
        await promoted(gateway)
        connection = handler.connections[answer.pc_id]
        lifecycle: list[str] = []
        peer_closed = asyncio.Event()

        from therapy.integrations.pipecat.pipeline import register_owner_left_deliver

        async def deliver_owner_left() -> None:
            lifecycle.append("owner-left-delivered")

        async def record_peer_close() -> None:
            lifecycle.append("peer-closed")
            peer_closed.set()

        register_owner_left_deliver(connection, deliver_owner_left)
        connection.disconnect_hook = record_peer_close

        soft_request = asyncio.create_task(
            gateway.disconnect(
                answer.pc_id,
                owner_left=True,
                pending_turn_ids=("turn-never-arrives",),
            )
        )
        try:
            done, _ = await asyncio.wait({soft_request}, timeout=0.05)
            assert soft_request in done, (
                "soft owner-left waited for the fallback instead of returning"
            )
            assert soft_request.result() is True
            await asyncio.wait_for(peer_closed.wait(), timeout=1.0)
            assert lifecycle == ["owner-left-delivered", "peer-closed"]
            assert connection.disconnect_calls == 1
        finally:
            if not soft_request.done():
                soft_request.cancel()
                await asyncio.gather(soft_request, return_exceptions=True)
            connection.disconnect_hook = None
            await gateway.close()

    asyncio.run(scenario())


def test_rejected_return_offer_keeps_soft_owner_left_fallback_armed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed return must leave the earlier departure in force."""
    monkeypatch.setattr(
        runtime_module, "_SOFT_OWNER_LEFT_FALLBACK_S", 0.01, raising=False
    )

    async def scenario() -> None:
        handler = FakeRequestHandler()

        async def run_pipeline(connection: Connection, target: SessionTarget) -> None:
            del connection, target
            await asyncio.Event().wait()

        gateway = make_gateway(handler, run_pipeline)
        target = SessionTarget(session_id="session-a", new_session=False)
        live = await gateway.negotiate(WebRTCOffer(sdp="live", type="offer"), target)
        await promoted(gateway)
        connection = handler.connections[live.pc_id]
        lifecycle: list[str] = []
        peer_closed = asyncio.Event()

        from therapy.integrations.pipecat.pipeline import register_owner_left_deliver

        async def deliver_owner_left() -> None:
            lifecycle.append("owner-left-delivered")

        async def record_peer_close() -> None:
            lifecycle.append("peer-closed")
            peer_closed.set()

        register_owner_left_deliver(connection, deliver_owner_left)
        connection.disconnect_hook = record_peer_close
        try:
            assert await gateway.disconnect(
                live.pc_id,
                owner_left=True,
                pending_turn_ids=("turn-before-failed-return",),
            )
            handler.failure = HTTPException(status_code=422)
            with pytest.raises(InvalidOffer):
                await gateway.negotiate(
                    WebRTCOffer(sdp="rejected-return", type="offer"), target
                )

            await asyncio.wait_for(peer_closed.wait(), timeout=1.0)
            assert lifecycle == ["owner-left-delivered", "peer-closed"]
        finally:
            connection.disconnect_hook = None
            await gateway.close()

    asyncio.run(scenario())


def test_owner_returning_to_same_conversation_finishes_soft_owner_left_at_the_commit() -> (
    None
):
    """A fresh peer's return cancels nothing: A's soft-left carries on (C2 R18).

    A retires at B's commit, as a departure, so its delivery runs and its peer
    closes once B has started. S11 restores the hand-off. Mutation: suppress A's
    delivery when B connects -> the answer's push is lost if B then fails.
    """

    async def scenario() -> None:
        handler = FakeRequestHandler()
        lifecycle: list[str] = []
        peer_closed = asyncio.Event()

        async def run_pipeline(connection: Connection, target: SessionTarget) -> None:
            lifecycle.append(f"started:{connection.pc_id}")
            assert target.session_id == "session-a"
            await asyncio.Event().wait()

        gateway = make_gateway(handler, run_pipeline)
        target = SessionTarget(session_id="session-a", new_session=False)
        live = await gateway.negotiate(WebRTCOffer(sdp="first", type="offer"), target)
        await promoted(gateway)
        live_connection = handler.connections[live.pc_id]

        from therapy.integrations.pipecat import pipeline as pipeline_module
        from therapy.integrations.pipecat.pipeline import register_owner_left_deliver

        async def deliver_owner_left() -> None:
            lifecycle.append(f"delivered:{live.pc_id}")

        def note_owner_returned() -> None:
            lifecycle.append("owner-returned")

        async def record_peer_close() -> None:
            lifecycle.append(f"closed:{live.pc_id}")
            peer_closed.set()

        register_owner_left_deliver(live_connection, deliver_owner_left)
        register_candidate: object = getattr(
            pipeline_module, "register_owner_returned", None
        )
        assert callable(register_candidate)
        register_owner_returned = cast(
            "Callable[[object, Callable[[], None]], None]", register_candidate
        )
        register_owner_returned(live_connection, note_owner_returned)
        live_connection.disconnect_hook = record_peer_close
        soft_request = asyncio.create_task(
            gateway.disconnect(
                live.pc_id,
                owner_left=True,
                pending_turn_ids=("turn-return",),
            )
        )
        try:
            done, _ = await asyncio.wait({soft_request}, timeout=0.05)
            assert soft_request in done, "soft owner-left did not return immediately"
            resumed = await gateway.negotiate(
                WebRTCOffer(sdp="resume", type="offer"), target
            )
            await promoted(gateway)
            await asyncio.wait_for(peer_closed.wait(), timeout=1.0)
            assert resumed.pc_id != live.pc_id
            assert lifecycle == [
                f"started:{live.pc_id}",
                f"started:{resumed.pc_id}",
                f"delivered:{live.pc_id}",
                f"closed:{live.pc_id}",
            ]
            assert live_connection.disconnect_calls == 1
            assert handler.connections[resumed.pc_id].disconnected is False
        finally:
            if not soft_request.done():
                soft_request.cancel()
                await asyncio.gather(soft_request, return_exceptions=True)
            live_connection.disconnect_hook = None
            await gateway.close()

    asyncio.run(scenario())


def test_owner_can_leave_again_after_same_peer_return() -> None:
    """A return supersedes one departure, not every later departure."""

    async def scenario() -> None:
        handler = FakeRequestHandler()

        async def run_pipeline(connection: Connection, target: SessionTarget) -> None:
            del connection, target
            await asyncio.Event().wait()

        gateway = make_gateway(handler, run_pipeline)
        target = SessionTarget(session_id="session-a", new_session=False)
        live = await gateway.negotiate(WebRTCOffer(sdp="live", type="offer"), target)
        await promoted(gateway)
        connection = handler.connections[live.pc_id]

        from therapy.integrations.pipecat.pipeline import (
            register_owner_left_deliver,
            register_owner_returned,
        )

        owner_returned = False
        deliveries = 0

        async def deliver_owner_left() -> None:
            nonlocal deliveries
            if not owner_returned:
                deliveries += 1

        def note_owner_returned() -> None:
            nonlocal owner_returned
            owner_returned = True

        register_owner_left_deliver(connection, deliver_owner_left)
        register_owner_returned(connection, note_owner_returned)
        try:
            assert await gateway.disconnect(
                live.pc_id,
                owner_left=True,
                pending_turn_ids=("turn-before-return",),
            )
            returned = await gateway.negotiate(
                WebRTCOffer(sdp="same-peer-return", type="offer", pc_id=live.pc_id),
                target,
            )
            assert returned.pc_id == live.pc_id

            assert await gateway.disconnect(live.pc_id, owner_left=True)
            assert deliveries == 1
        finally:
            await gateway.close()

    asyncio.run(scenario())


def test_soft_owner_left_on_old_conversation_never_retires_replacement() -> None:
    async def scenario() -> None:
        handler = FakeRequestHandler()
        lifecycle: list[str] = []
        old_peer_closed = asyncio.Event()

        async def run_pipeline(connection: Connection, target: SessionTarget) -> None:
            lifecycle.append(f"started:{target.session_id}")
            await asyncio.Event().wait()

        gateway = make_gateway(handler, run_pipeline)
        target_a = SessionTarget(session_id="session-a", new_session=False)
        target_b = SessionTarget(session_id="session-b", new_session=False)
        first = await gateway.negotiate(WebRTCOffer(sdp="a", type="offer"), target_a)
        await promoted(gateway)
        first_connection = handler.connections[first.pc_id]

        from therapy.integrations.pipecat.pipeline import register_owner_left_deliver

        delivered = False

        async def deliver_owner_left() -> None:
            nonlocal delivered
            if delivered:
                return
            delivered = True
            lifecycle.append("delivered:a")

        async def peer_closed() -> None:
            await deliver_owner_left()
            lifecycle.append("closed:a")
            old_peer_closed.set()

        register_owner_left_deliver(first_connection, deliver_owner_left)
        first_connection.disconnect_hook = peer_closed
        soft_request = asyncio.create_task(
            gateway.disconnect(
                first.pc_id,
                owner_left=True,
                pending_turn_ids=("turn-a",),
            )
        )
        try:
            done, _ = await asyncio.wait({soft_request}, timeout=0.05)
            assert soft_request in done, "soft owner-left did not return immediately"
            second = await asyncio.wait_for(
                gateway.negotiate(WebRTCOffer(sdp="b", type="offer"), target_b),
                timeout=0.2,
            )
            await asyncio.wait_for(promoted(gateway), timeout=0.2)
            await asyncio.wait_for(old_peer_closed.wait(), timeout=0.2)
            second_connection = handler.connections[second.pc_id]
            # A goes at B's commit, so B has started by then (C2 R18).
            assert lifecycle == [
                "started:session-a",
                "started:session-b",
                "delivered:a",
                "closed:a",
            ]

            assert await gateway.disconnect(first.pc_id) is False
            assert second_connection.disconnected is False
        finally:
            if not soft_request.done():
                soft_request.cancel()
                await asyncio.gather(soft_request, return_exceptions=True)
            first_connection.disconnect_hook = None
            await gateway.close()

    asyncio.run(scenario())


def test_owner_left_delivery_survives_promotion_winning_retirement() -> None:
    async def scenario() -> None:
        handler = FakeRequestHandler(peer_cls=FakePeerEmits)

        async def run_pipeline(connection: Connection, target: SessionTarget) -> None:
            del connection, target
            await asyncio.Event().wait()

        gateway = make_gateway(handler, run_pipeline, cancel_timeout=1.0)
        target = SessionTarget(session_id=None, new_session=True)
        live = await gateway.negotiate(WebRTCOffer(sdp="live", type="offer"), target)
        live_connection = handler.connections[live.pc_id]
        cast(FakePeerEmits, live_connection.pc).connect()
        await promoted(gateway)

        from therapy.integrations.pipecat.pipeline import register_owner_left_deliver

        delivery_started = asyncio.Event()
        close_started = asyncio.Event()
        release_close = asyncio.Event()

        async def deliver_owner_left() -> None:
            delivery_started.set()

        async def block_live_close() -> None:
            close_started.set()
            await release_close.wait()

        register_owner_left_deliver(live_connection, deliver_owner_left)
        live_connection.disconnect_hook = block_live_close
        pending = await gateway.negotiate(
            WebRTCOffer(sdp="pending", type="offer"), target
        )
        pending_connection = handler.connections[pending.pc_id]
        promoter = gateway._pending_reaper  # pyright: ignore[reportPrivateUsage]
        assert promoter is not None
        cast(FakePeerEmits, pending_connection.pc).connect()
        await asyncio.wait_for(close_started.wait(), timeout=1.0)

        owner_leaving = asyncio.create_task(gateway.disconnect(None, owner_left=True))
        try:
            await asyncio.wait_for(delivery_started.wait(), timeout=0.2)
        finally:
            release_close.set()
            await asyncio.gather(promoter, owner_leaving, return_exceptions=True)
            live_connection.disconnect_hook = None
            await gateway.close()

        assert owner_leaving.result() is True

    asyncio.run(scenario())


def test_owner_left_without_pending_turns_still_retires_immediately() -> None:
    async def scenario() -> None:
        handler = FakeRequestHandler()
        lifecycle: list[str] = []

        async def run_pipeline(connection: Connection, target: SessionTarget) -> None:
            del connection, target
            await asyncio.Event().wait()

        gateway = make_gateway(handler, run_pipeline)
        target = SessionTarget(session_id=None, new_session=True)
        answer = await gateway.negotiate(
            WebRTCOffer(sdp="owner-left-immediate", type="offer"), target
        )
        await promoted(gateway)
        connection = handler.connections[answer.pc_id]

        from therapy.integrations.pipecat.pipeline import register_owner_left_deliver

        async def deliver_owner_left() -> None:
            lifecycle.append("owner-left-delivered")

        async def peer_closed() -> None:
            lifecycle.append("peer-closed")

        register_owner_left_deliver(connection, deliver_owner_left)
        connection.disconnect_hook = peer_closed
        try:
            assert await gateway.disconnect(answer.pc_id, owner_left=True) is True
            assert lifecycle == ["owner-left-delivered", "peer-closed"]
        finally:
            connection.disconnect_hook = None
            await gateway.close()

    asyncio.run(scenario())


def test_a_disconnect_does_not_hold_the_lock_while_the_old_pipeline_unwinds() -> None:
    """Stopping one conversation must not wait for its old pipeline to unwind.

    The unwind after a real turn costs hundreds of milliseconds to seconds —
    cancellation cannot reach work parked on a worker thread. Held inside the
    gateway lock, that cost lands on the next offer's answer leg, which is how
    the 500ms HARD budget was breached under load (gate 2026-08-23i run1:
    `voice.negotiate_queued` 701.904ms, negotiate itself ~53ms).
    """

    async def scenario() -> None:
        handler = FakeRequestHandler()
        release_unwind = asyncio.Event()
        unwind_started = asyncio.Event()

        async def slow_to_stop(connection: Connection, target: SessionTarget) -> None:
            del connection, target
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                unwind_started.set()
                await release_unwind.wait()

        gateway = make_gateway(handler, slow_to_stop, cancel_timeout=5.0)
        target = SessionTarget(session_id=None, new_session=True)
        first = await gateway.negotiate(WebRTCOffer(sdp="first", type="offer"), target)
        await promoted(gateway)

        disconnecting = asyncio.create_task(gateway.disconnect(first.pc_id))
        await asyncio.wait_for(unwind_started.wait(), timeout=1.0)
        assert handler.connections[first.pc_id].disconnected is True

        assert await asyncio.wait_for(asyncio.shield(disconnecting), timeout=0.2)

        second = await asyncio.wait_for(
            gateway.negotiate(WebRTCOffer(sdp="second", type="offer"), target),
            timeout=1.0,
        )
        assert second.pc_id != first.pc_id

        release_unwind.set()
        await gateway.close()

    asyncio.run(scenario())


def test_a_live_peer_id_is_fenced_while_retirement_is_in_flight() -> None:
    async def scenario() -> None:
        handler = FakeRequestHandler(peer_cls=FakePeerEmits)

        async def run_pipeline(connection: Connection, target: SessionTarget) -> None:
            del connection, target
            await asyncio.Event().wait()

        gateway = make_gateway(handler, run_pipeline, cancel_timeout=1.0)
        target = SessionTarget(session_id=None, new_session=True)
        live = await gateway.negotiate(WebRTCOffer(sdp="live", type="offer"), target)
        live_connection = handler.connections[live.pc_id]
        cast(FakePeerEmits, live_connection.pc).connect()
        await promoted(gateway)
        close_started = asyncio.Event()
        release_close = asyncio.Event()

        async def block_close() -> None:
            close_started.set()
            await release_close.wait()

        live_connection.disconnect_hook = block_close
        disconnecting = asyncio.create_task(gateway.disconnect(live.pc_id))
        await asyncio.wait_for(close_started.wait(), timeout=1.0)
        try:
            with pytest.raises(ConnectionConflict):
                await gateway.negotiate(
                    WebRTCOffer(
                        sdp="stale-renegotiation",
                        type="offer",
                        pc_id=live.pc_id,
                    ),
                    target,
                )
            assert [offer.sdp for offer in handler.requests] == ["live"]
        finally:
            release_close.set()
            await asyncio.gather(disconnecting, return_exceptions=True)
            live_connection.disconnect_hook = None
            await gateway.close()

    asyncio.run(scenario())


def test_a_retired_live_peer_id_cannot_be_renegotiated() -> None:
    async def scenario() -> None:
        handler = FakeRequestHandler()

        async def run_pipeline(connection: Connection, target: SessionTarget) -> None:
            del connection, target
            await asyncio.Event().wait()

        gateway = make_gateway(handler, run_pipeline)
        target = SessionTarget(session_id=None, new_session=True)
        live = await gateway.negotiate(WebRTCOffer(sdp="live", type="offer"), target)
        await promoted(gateway)
        assert await gateway.disconnect(live.pc_id) is True

        with pytest.raises(ConnectionConflict):
            await gateway.negotiate(
                WebRTCOffer(
                    sdp="stale-renegotiation",
                    type="offer",
                    pc_id=live.pc_id,
                ),
                target,
            )

        assert [offer.sdp for offer in handler.requests] == ["live"]
        await gateway.close()

    asyncio.run(scenario())


def test_live_retirement_serializes_pending_promotion() -> None:
    async def scenario() -> None:
        handler = FakeRequestHandler(peer_cls=FakePeerEmits)

        async def run_pipeline(connection: Connection, target: SessionTarget) -> None:
            del connection, target
            await asyncio.Event().wait()

        gateway = make_gateway(handler, run_pipeline, cancel_timeout=1.0)
        target = SessionTarget(session_id=None, new_session=True)
        live = await gateway.negotiate(WebRTCOffer(sdp="live", type="offer"), target)
        live_connection = handler.connections[live.pc_id]
        cast(FakePeerEmits, live_connection.pc).connect()
        await promoted(gateway)
        live_task = _active_pipeline_task(gateway)
        assert live_task is not None

        close_started = asyncio.Event()
        release_close = asyncio.Event()

        async def block_first_close() -> None:
            if live_connection.disconnect_calls > 1:
                raise RuntimeError("duplicate close")
            close_started.set()
            await release_close.wait()

        live_connection.disconnect_hook = block_first_close
        pending = await gateway.negotiate(
            WebRTCOffer(sdp="pending", type="offer"), target
        )
        pending_connection = handler.connections[pending.pc_id]
        promoter = gateway._pending_reaper  # pyright: ignore[reportPrivateUsage]
        assert promoter is not None

        disconnecting = asyncio.create_task(gateway.disconnect(live.pc_id))
        await asyncio.wait_for(close_started.wait(), timeout=1.0)
        cast(FakePeerEmits, pending_connection.pc).connect()
        completed, _ = await asyncio.wait({promoter}, timeout=0.2)
        release_close.set()
        assert await asyncio.wait_for(disconnecting, timeout=1.0) is True
        await asyncio.wait_for(promoter, timeout=1.0)

        assert promoter not in completed, "promotion bypassed the in-flight peer close"
        assert live_connection.disconnect_calls == 1
        replacement_task = _active_pipeline_task(gateway)
        assert replacement_task is not None
        assert replacement_task is not live_task
        assert pending_connection.disconnected is False

        live_connection.disconnect_hook = None
        await gateway.close()

    asyncio.run(scenario())


def test_renegotiation_does_not_launch_duplicate_pipeline() -> None:
    async def scenario() -> None:
        handler = FakeRequestHandler()
        stop = asyncio.Event()
        starts = 0

        async def run_pipeline(connection: Connection, target: SessionTarget) -> None:
            nonlocal starts
            starts += 1
            await stop.wait()

        gateway = make_gateway(handler, run_pipeline)
        target = SessionTarget(session_id=None, new_session=True)
        first = await gateway.negotiate(WebRTCOffer("one", "offer"), target)
        second = await gateway.negotiate(
            WebRTCOffer("two", "offer", pc_id=first.pc_id), target
        )
        await promoted(gateway)

        assert second.pc_id == first.pc_id
        assert handler.callback_count == 1
        assert starts == 1
        stop.set()
        await gateway.close()

    asyncio.run(scenario())


def test_a_superseded_pipeline_can_no_longer_write_into_the_live_session() -> None:
    """Overlap is allowed, so the straggler has to be fenced instead of refused.

    A decode parked on a worker thread finishes after its connection is gone,
    and until the pipeline notices it is perfectly capable of persisting a turn
    or stamping a landmark — into whichever session replaced it. The fence is
    what makes "the old one may still be running" safe rather than merely true.
    """

    async def scenario() -> None:
        from therapy.voice.fence import session_is_live

        handler = FakeRequestHandler()
        verdicts: dict[str, bool] = {}
        running = asyncio.Event()

        async def run_pipeline(connection: Connection, target: SessionTarget) -> None:
            # Read through the same helper production code uses, so this asserts
            # the wiring and not a reimplementation of it.
            verdicts[f"{connection.pc_id}:start"] = session_is_live()
            running.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                verdicts[f"{connection.pc_id}:after"] = session_is_live()
                raise

        gateway = make_gateway(handler, run_pipeline)
        target = SessionTarget(session_id=None, new_session=True)
        await gateway.negotiate(WebRTCOffer("one", "offer"), target)
        await asyncio.wait_for(running.wait(), timeout=5.0)
        await gateway.negotiate(WebRTCOffer("two", "offer"), target)
        await asyncio.sleep(0.05)

        # Each pipeline is live while it is the current one...
        assert verdicts["peer-1:start"] is True
        assert verdicts["peer-2:start"] is True
        # ...and the superseded one is fenced out from the moment it is replaced,
        # even though it is still executing.
        assert verdicts["peer-1:after"] is False

        # Nothing outside a session is fenced: the gateway's own callers, the
        # HTTP layer and every test that never starts a pipeline must not be
        # silently disabled by a fence nobody set for them.
        assert session_is_live() is True

        await gateway.close()

    asyncio.run(scenario())


def test_preemption_starts_the_replacement_without_waiting_for_the_old_drain() -> None:
    """The new caller is not charged for the previous conversation's teardown.

    The spec's required fix #4 says the drain must not block `negotiate` for the
    residual decode. So the ordering asserted here is deliberately the opposite
    of the one this test used to assert: the replacement starts *while* the old
    pipeline is still unwinding, not after it.
    """

    async def scenario() -> None:
        handler = FakeRequestHandler()
        order: list[str] = []
        hold = asyncio.Event()
        unwound = asyncio.Event()

        async def run_pipeline(connection: Connection, target: SessionTarget) -> None:
            order.append(f"start:{connection.pc_id}")
            try:
                await hold.wait()
            except asyncio.CancelledError:
                # A real pipeline's unwind is not instant — it is the residual
                # decode. Take long enough that awaiting it would be visible in
                # the order below.
                try:
                    await asyncio.sleep(0.05)
                finally:
                    order.append(f"stop:{connection.pc_id}")
                    unwound.set()
                raise

        gateway = make_gateway(handler, run_pipeline)
        target = SessionTarget(session_id=None, new_session=True)
        # Promoted one at a time on purpose: preemption is a live pipeline being
        # replaced, so the first peer has to actually reach the live slot before
        # the second offer arrives. Both parked at once is a different scenario.
        await gateway.negotiate(WebRTCOffer("one", "offer"), target)
        await promoted(gateway)
        await gateway.negotiate(WebRTCOffer("two", "offer"), target)
        await promoted(gateway)

        # The replacement is running before the superseded pipeline has finished
        # unwinding: that is the whole point of detaching the drain.
        assert order == ["start:peer-1", "start:peer-2"]
        # The departing peer is still closed on the caller's clock — moving the
        # unwind off the request path must not leave the old conversation
        # reachable.
        assert handler.connections["peer-1"].disconnected is True
        assert handler.connections["peer-2"].disconnected is False

        # And the drain is genuinely owned, not dropped on the floor: it does
        # complete, just not on the new caller's clock.
        await asyncio.wait_for(unwound.wait(), timeout=5.0)
        assert order == ["start:peer-1", "start:peer-2", "stop:peer-1"]

        hold.set()
        await gateway.close()

    asyncio.run(scenario())


def test_a_pipeline_that_ignores_cancellation_is_reaped_without_blocking_the_new_peer() -> (
    None
):
    """A pipeline that swallows cancellation must not take the gateway with it.

    Cancellation cannot be forced on work parked in a worker thread, so a
    pipeline that never honours it is a real possibility rather than a
    contrived one. The guarantee is therefore not "this can never happen" but
    "when it happens, it is bounded": the new caller still gets a working
    session, and the unreaped drain is given up on instead of being waited for.
    """

    async def scenario() -> None:
        handler = FakeRequestHandler()
        release = asyncio.Event()
        starts = 0

        async def stubborn_pipeline(
            connection: Connection, target: SessionTarget
        ) -> None:
            nonlocal starts
            starts += 1
            # Only the first pipeline refuses to unwind. The replacement behaves,
            # so anything that blocks at the end is the abandoned drain and not
            # the live session.
            stubborn = connection.pc_id == "peer-1"
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                if not stubborn:
                    raise
                # Deliberately ignores the cancellation, the way a decode parked
                # on a worker thread effectively does.
                await release.wait()

        gateway = make_gateway(handler, stubborn_pipeline, cancel_timeout=0.05)
        target = SessionTarget(session_id=None, new_session=True)
        try:
            await gateway.negotiate(WebRTCOffer("one", "offer"), target)
            await promoted(gateway)

            # The second caller is served rather than refused. Under the old
            # contract this raised VoiceUnavailable("failed to start").
            await gateway.negotiate(WebRTCOffer("two", "offer"), target)
            await promoted(gateway)

            assert starts == 2
            assert handler.connections["peer-1"].disconnected is True
            assert handler.connections["peer-2"].disconnected is False

            # Closing does not wait on the pipeline that refuses to unwind: the
            # drain is bounded by `cancel_timeout` and then given up on, so this
            # returns rather than hanging.
            await asyncio.wait_for(gateway.close(), timeout=5.0)
        finally:
            # Let the stubborn pipeline go, or it would outlive the loop and
            # `asyncio.run` would wait on it forever during shutdown.
            release.set()
            await asyncio.sleep(0)

    asyncio.run(scenario())


def test_startup_failure_is_detected_despite_handler_swallowing_callback() -> None:
    async def scenario() -> None:
        handler = FakeRequestHandler()

        async def broken_pipeline(
            connection: Connection, target: SessionTarget
        ) -> None:
            raise RuntimeError("sensitive provider detail")

        gateway = make_gateway(handler, broken_pipeline)

        # The offer succeeds and the failure lands later. It asserted
        # `pytest.raises(VoiceUnavailable)` here while the offer was what started
        # the pipeline; under trickle ICE the answer has to be returned before a
        # pipeline exists, so there is no request left to fail. What this test is
        # named for — the failure being DETECTED rather than swallowed — is
        # unchanged and asserted below, at the point it is now observable.
        await gateway.negotiate(
            WebRTCOffer("private-offer", "offer"),
            SessionTarget(session_id=None, new_session=True),
        )
        await promoted(gateway)

        assert handler.connections["peer-1"].disconnected is True
        assert handler.closed is True
        await gateway.close()

    asyncio.run(scenario())


def test_background_failure_is_observed_without_logging_failure_content(
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def scenario() -> None:
        handler = FakeRequestHandler()
        fail = asyncio.Event()

        async def broken_later(connection: Connection, target: SessionTarget) -> None:
            await fail.wait()
            raise RuntimeError("private transcript text")

        gateway = make_gateway(handler, broken_later)
        await gateway.negotiate(
            WebRTCOffer("private-sdp", "offer"),
            SessionTarget(session_id=None, new_session=True),
        )
        await promoted(gateway)
        fail.set()
        await asyncio.sleep(0)
        await asyncio.sleep(0)

        assert _active_pipeline_task(gateway) is None
        await gateway.close()

    with caplog.at_level(logging.ERROR):
        asyncio.run(scenario())

    assert "failure_type=RuntimeError" in caplog.text
    assert "private transcript text" not in caplog.text
    assert "private-sdp" not in caplog.text


def test_handler_conflict_and_invalid_answer_are_translated() -> None:
    async def idle_pipeline(connection: Connection, target: SessionTarget) -> None:
        await asyncio.Event().wait()

    async def scenario() -> None:
        conflict_handler = FakeRequestHandler(failure=HTTPException(status_code=400))
        conflict_gateway = make_gateway(conflict_handler, idle_pipeline)
        with pytest.raises(ConnectionConflict):
            await conflict_gateway.negotiate(
                WebRTCOffer("offer", "offer"),
                SessionTarget(session_id=None, new_session=True),
            )
        await conflict_gateway.close()

        invalid_handler = FakeRequestHandler(
            answer={"sdp": "answer", "type": "wrong", "pc_id": "peer-1"}
        )
        invalid_gateway = make_gateway(invalid_handler, idle_pipeline)
        with pytest.raises(VoiceUnavailable, match="invalid WebRTC answer"):
            await invalid_gateway.negotiate(
                WebRTCOffer("offer", "offer"),
                SessionTarget(session_id=None, new_session=True),
            )
        await invalid_gateway.close()

    asyncio.run(scenario())


def test_close_is_idempotent_drains_pipeline_and_rejects_new_offers() -> None:
    async def scenario() -> None:
        handler = FakeRequestHandler()
        cancelled = asyncio.Event()

        async def run_pipeline(connection: Connection, target: SessionTarget) -> None:
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.set()
                raise

        gateway = make_gateway(handler, run_pipeline)
        await gateway.negotiate(
            WebRTCOffer("offer", "offer"),
            SessionTarget(session_id=None, new_session=True),
        )
        await promoted(gateway)

        await gateway.close()
        await gateway.close()

        assert cancelled.is_set()
        assert handler.closed is True
        assert _active_pipeline_task(gateway) is None
        assert all(
            connection.disconnected for connection in handler.connections.values()
        )
        with pytest.raises(VoiceUnavailable, match="shutting down"):
            await gateway.negotiate(
                WebRTCOffer("later", "offer"),
                SessionTarget(session_id=None, new_session=True),
            )

    asyncio.run(scenario())


def test_a_conversation_coming_up_holds_the_housekeeping_back() -> None:
    """Negotiating marks the owner as waiting, because they are.

    Answering the offer is not the end of connecting — ICE and DTLS still have
    to complete, and that is the part of the app least able to survive the
    machine being busy. Until this was wired, the housekeeping gate saw an empty
    set of owed turns during exactly that window (nothing has been said yet, so
    nothing is owed) and let four generations start against the one model server
    here, which is how a conversation that negotiated successfully still came up
    as "Connection failed. Check your network and try again."
    """

    async def scenario() -> None:
        handler = FakeRequestHandler()
        stop = asyncio.Event()

        async def run_pipeline(connection: Connection, target: SessionTarget) -> None:
            await stop.wait()

        gateway = make_gateway(handler, run_pipeline)
        await gateway.negotiate(
            WebRTCOffer("one", "offer"),
            SessionTarget(session_id=None, new_session=True),
        )

        assert attention.the_owner_is_waiting(), (
            "my conversation was still coming up and the app counted the "
            "moment as idle, so it started writing up the last conversation "
            "and left me looking at a network error it caused itself"
        )
        stop.set()
        await gateway.close()

    asyncio.run(scenario())


def test_a_conversation_that_never_negotiated_holds_nothing_back() -> None:
    """A refused offer is not a conversation coming up.

    The note has to come off on the way out of a failure as well as on the way
    through a success, or one rejected offer stops the app tidying up for as
    long as the bound allows — and the offers most likely to be refused are the
    ones arriving while the app is already struggling.
    """

    async def scenario() -> None:
        handler = FakeRequestHandler()
        handler.failure = HTTPException(status_code=409, detail="already connected")

        async def run_pipeline(connection: Connection, target: SessionTarget) -> None:
            return None

        gateway = make_gateway(handler, run_pipeline)
        with pytest.raises(ConnectionConflict):
            await gateway.negotiate(
                WebRTCOffer("one", "offer"),
                SessionTarget(session_id=None, new_session=True),
            )

        assert not attention.the_owner_is_waiting(), (
            "an offer the app turned away is still counted as a conversation "
            "coming up, so nothing about my last conversation gets written "
            "down while the app waits for a peer that was never accepted"
        )
        await gateway.close()

    asyncio.run(scenario())


def _broad_events(
    caplog: pytest.LogCaptureFixture, name: str
) -> list[logging.LogRecord]:
    """The owned broad-log records for one event name, in the order emitted."""
    return [
        record
        for record in caplog.records
        if getattr(record, "event_name", None) == name
    ]


def test_control_plane_observer_records_the_first_actual_server_send_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The server announces readiness on the first actual control-channel send."""
    peer = FakeObservedPeer()
    channel = FakeDataChannel()
    secondary_channel = FakeDataChannel()
    diagnostic_channel = FakeDataChannel(label="diagnostic")
    unlabelled_channel = FakeDataChannel(label="")
    clock_value = 10.0
    observer = runtime_module._arm_control_plane  # pyright: ignore[reportPrivateUsage]

    with caplog.at_level(logging.INFO, logger="therapy.broad"):
        observer(peer, pc_id="peer-1", new_session=True, clock=lambda: clock_value)
        peer.connectionState = "connected"
        peer.emit("connectionstatechange")
        peer.iceConnectionState = "connected"
        peer.emit("iceconnectionstatechange")
        peer.emit("datachannel", diagnostic_channel)
        clock_value = 10.050
        diagnostic_channel.send("diagnostic")
        peer.emit("datachannel", unlabelled_channel)
        unlabelled_channel.send("unlabelled")

        diagnostic_operations = {
            getattr(record, "operation", None)
            for record in _broad_events(caplog, "voice.control_plane")
        }
        assert "connection_connected" in diagnostic_operations, (
            "the diagnostic exclusion window had no positive peer witness"
        )
        assert diagnostic_operations.isdisjoint(
            {"data_channel_open", "first_data_channel_send"}
        ), f"the observer attributed an unrelated channel: {diagnostic_operations!r}"

        peer.emit("datachannel", channel)
        attachment_operations = [
            getattr(record, "operation", None)
            for record in _broad_events(caplog, "voice.control_plane")
        ]
        assert attachment_operations.count("data_channel_open") == 1, (
            "the already-open chat channel was not observed exactly once at attachment: "
            f"{attachment_operations!r}"
        )
        assert attachment_operations.count("first_data_channel_send") == 1, (
            "the accepted control channel did not announce server readiness: "
            f"{attachment_operations!r}"
        )

        peer.emit("datachannel", secondary_channel)
        clock_value = 10.075
        secondary_channel.send("secondary")
        clock_value = 10.125
        channel.send("session")
        channel.send("later")

    events = _broad_events(caplog, "voice.control_plane")
    operations = [getattr(record, "operation", None) for record in events]
    required_operations = {
        "conversation_create",
        "connection_connected",
        "ice_connected",
        "data_channel_open",
        "first_data_channel_send",
    }
    assert set(operations) == required_operations, (
        f"control-plane observer missed/emitted an operation: {operations!r}"
    )
    assert len(operations) == len(required_operations), (
        f"control-plane observer emitted duplicate operations: {operations!r}"
    )
    assert operations.index("data_channel_open") < operations.index(
        "first_data_channel_send"
    ), f"the first-send witness preceded channel open: {operations!r}"
    first_send = next(
        record
        for record in events
        if getattr(record, "operation", None) == "first_data_channel_send"
    )
    assert getattr(first_send, "outcome", None) == "written", (
        f"the first-send witness was not an actual write: {first_send.__dict__!r}"
    )
    assert getattr(first_send, "pc_id", None) == "peer-1", (
        f"the first-send witness lost peer identity: {first_send.__dict__!r}"
    )
    assert getattr(first_send, "duration_ms", None) == 50.0, (
        "the server did not announce readiness as soon as its control channel opened: "
        f"{first_send.__dict__!r}"
    )
    assert channel.sent == ['{"type":"control_ready"}', "session", "later"], (
        f"the accepted channel did not receive exactly one readiness frame: {channel.sent!r}"
    )
    assert diagnostic_channel.sent == ["diagnostic"], (
        f"filtering the diagnostic channel changed delivery: {diagnostic_channel.sent!r}"
    )
    assert unlabelled_channel.sent == ["unlabelled"], (
        f"filtering the unlabelled channel changed delivery: {unlabelled_channel.sent!r}"
    )
    assert secondary_channel.sent == ["secondary"], (
        f"filtering the secondary chat channel changed delivery: {secondary_channel.sent!r}"
    )


def test_control_plane_readiness_send_failures_are_not_silenced() -> None:
    """A functional readiness write must not degrade into observer unavailability."""

    class BrokenDataChannel(FakeDataChannel):
        def send(self, data: str) -> None:
            del data
            raise TypeError("readiness send failed")

    peer = FakeObservedPeer()
    runtime_module._arm_control_plane(  # pyright: ignore[reportPrivateUsage]
        peer,
        pc_id="peer-1",
        new_session=True,
        clock=lambda: 10.0,
    )

    with pytest.raises(TypeError, match="readiness send failed"):
        peer.emit("datachannel", BrokenDataChannel())


def test_a_negotiate_records_how_long_the_server_took(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The server's half of negotiating is measured by the thing that does it.

    AC-1 puts a hard 500ms budget on this leg and the browser measures it from
    the outside, so when the budget is blown the only number anyone has is the
    browser's — which says a slow answer happened and nothing about where the
    time went. That is not hypothetical: a suite red at 1218ms had to be placed
    by reading neighbouring events, because ``voice.negotiate`` carried an
    outcome and no duration. The two phase spans inside the gateway are broad
    spans and the isolated e2e servers write ``emit_event`` output only, so this
    is the record that has to carry it.
    """

    async def scenario() -> None:
        handler = FakeRequestHandler()
        handler.delay = 0.05

        stop = asyncio.Event()

        async def run_pipeline(connection: Connection, target: SessionTarget) -> None:
            await stop.wait()

        gateway = make_gateway(handler, run_pipeline)
        with caplog.at_level(logging.INFO, logger="therapy.broad"):
            await gateway.negotiate(
                WebRTCOffer("one", "offer"),
                SessionTarget(session_id=None, new_session=True),
            )
        stop.set()
        await gateway.close()

    asyncio.run(scenario())

    negotiated = _broad_events(caplog, "voice.negotiate")
    assert len(negotiated) == 1, "the boundary event is not emitted once per offer"
    measured = getattr(negotiated[0], "duration_ms", None)
    assert measured is not None, (
        "voice.negotiate says whether it succeeded but not how long it took, so "
        "a blown AC-1 budget cannot be read back from the server's own log"
    )
    # 50ms of signaling has to be inside it. Asserted as a lower bound rather
    # than a window: an upper bound here would be a timing gate on a machine
    # that has no budget to meet, and would fail for reasons this test is not
    # about.
    assert measured >= 50.0, (
        f"the recorded duration ({measured}ms) is below the signaling delay it "
        "contains, so it is not measuring the work"
    )


def test_a_negotiate_says_which_of_its_phases_took_the_time(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The breakdown charges a slow phase to that phase and not to another one.

    The total above says an answer was slow. Which phase held it is the next
    question and the one the total cannot answer: four hypotheses about the
    500-1000ms answer-leg residual were refuted against 1851 recorded negotiates
    without ever getting under it. A breakdown that mislabelled its phases would
    not fail any assertion above and would send that investigation at the wrong
    code, so the attribution is what is pinned here rather than the presence of
    the field.
    """

    async def scenario() -> None:
        handler = FakeRequestHandler()
        # All of the delay is inside the vendor's signaling call, so a correct
        # breakdown puts it in `signaling` and leaves the other two near zero.
        handler.delay = 0.2

        stop = asyncio.Event()

        async def run_pipeline(connection: Connection, target: SessionTarget) -> None:
            await stop.wait()

        gateway = make_gateway(handler, run_pipeline)
        with caplog.at_level(logging.INFO, logger="therapy.broad"):
            await gateway.negotiate(
                WebRTCOffer("one", "offer"),
                SessionTarget(session_id=None, new_session=True),
            )
        stop.set()
        await gateway.close()

    asyncio.run(scenario())

    negotiated = _broad_events(caplog, "voice.negotiate")
    assert len(negotiated) == 1, "the boundary event is not emitted once per offer"
    raw = getattr(negotiated[0], "phase_ms", None)
    assert raw is not None, (
        "voice.negotiate carries a total with no breakdown, so a blown budget "
        "still cannot be placed inside the negotiate that blew it"
    )
    phases = dict(
        (part.split("=", 1)[0], float(part.split("=", 1)[1]))
        for part in str(raw).split(",")
        if "=" in part
    )
    # Every phase every time, zeros included: a phase absent because it was fast
    # and a phase absent because the call never reached it are different
    # findings, and a breakdown that omits both cannot tell them apart.
    # The two CPU readings joined later: process CPU over the signaling window
    # (`b664422`) and the loop thread's own CPU beside it, which is what tells
    # on-loop compute apart from the loop being starved by a worker thread.
    # Their discrimination is pinned by
    # `test_a_negotiate_says_whether_the_loop_or_a_worker_burnt_its_signaling_window`;
    # what is pinned here is that the breakdown names every one of them.
    assert set(phases) == {
        "queued",
        "signaling",
        "map",
        "signaling_proc_cpu",
        "signaling_loop_cpu",
        "signaling_foreign_loop_cpu",
        "signaling_resumes",
    }, f"the breakdown does not name every phase: {raw!r}"
    # Stated before running (G-8): what reds this is the 200ms landing anywhere
    # other than `signaling`. A lower bound, not a window — an upper bound here
    # would be a timing gate on a machine that owes no budget.
    assert phases["signaling"] >= 200.0, (
        f"the 200ms spent inside the vendor's signaling call was not charged to "
        f"signaling: {raw!r}"
    )
    # Separately, so the failing conjunct is identifiable from the output alone
    # (G-14 as amended): "somewhere else got the time" and "which somewhere"
    # are the same finding only until one of them fires.
    assert phases["queued"] < 200.0, (
        f"an uncontended negotiate charged the signaling delay to the queue "
        f"wait, so the breakdown names the wrong code: {raw!r}"
    )
    assert phases["map"] < 200.0, (
        f"an uncontended negotiate charged the signaling delay to answer "
        f"mapping, so the breakdown names the wrong code: {raw!r}"
    )
    measured = getattr(negotiated[0], "duration_ms", None)
    assert isinstance(measured, float), "the total is missing beside the breakdown"
    # Wall-clock phases (time.monotonic): queued, signaling, map. These are
    # disjoint spans of one call, so their sum is the accounted part of the
    # total and can never exceed it. An unaccounted remainder is a real reading
    # — time between the phases — but a negative one would mean the phases
    # overlap and the breakdown cannot be summed at all.
    # The two `_cpu` phases are CPU-time clocks, NOT wall clocks, so they are
    # not members of this partition: process CPU can legitimately exceed the
    # window's wall time on a multi-core box, and both are meaningful only in
    # ratio to `signaling`. Excluding them narrows what this assertion covers;
    # it does not weaken it — the wall phases are still bounded by the total.
    # `signaling_resumes` is likewise excluded: it is a resume *count*, not a
    # phase duration, and summing it as time is meaningless.
    wall_phases = sum(
        v
        for k, v in phases.items()
        if not k.endswith("_cpu") and k != "signaling_resumes"
    )
    assert wall_phases <= measured + 1.0, (
        f"the wall phases sum to more than the total they decompose ({raw!r} vs "
        f"{measured}ms), so they overlap and cannot be read as a waterfall"
    )


def test_signaling_foreign_loop_cpu_and_resumes_discriminate_the_loop_window(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """`signaling_loop_cpu` minus the self baseline names foreign on-loop work.

    The unseparated `signaling_loop_cpu` field is what produced the RCA this
    proposal replaces: a healthy negotiate is ~12ms of on-loop CPU, and the
    metric charges the window for OTHER coroutines the loop ran while this one
    awaited — so a loop-busy-by-others negotiate looks identical to one that did
    its own work. `signaling_foreign_loop_cpu` (the raw value minus
    `_SELF_BASELINE_MS`, floored at zero) and `signaling_resumes` (how many times
    this coroutine was resumed inside the phase) are the two readings that tell
    those apart. This pins both directions with controlled vendor doubles.
    """

    def run(
        inside: Callable[[], Awaitable[None]] | None, delay: float
    ) -> dict[str, float]:
        caplog.clear()

        async def scenario() -> None:
            handler = FakeRequestHandler()
            handler.inside = inside
            handler.delay = delay

            stop = asyncio.Event()

            async def run_pipeline(
                connection: Connection, target: SessionTarget
            ) -> None:
                await stop.wait()

            gateway = make_gateway(handler, run_pipeline)
            with caplog.at_level(logging.INFO, logger="therapy.broad"):
                await gateway.negotiate(
                    WebRTCOffer("one", "offer"),
                    SessionTarget(session_id=None, new_session=True),
                )
            stop.set()
            await gateway.close()

        asyncio.run(scenario())
        raw = getattr(_broad_events(caplog, "voice.negotiate")[0], "phase_ms", "")
        return dict(
            (part.split("=", 1)[0], float(part.split("=", 1)[1]))
            for part in str(raw).split(",")
            if "=" in part
        )

    # A quiet window: the only on-loop CPU is the negotiate's own ~12ms self cost.
    # No foreign work, so `signaling_foreign_loop_cpu` floors to zero.
    quiet = run(None, 0.05)
    assert quiet["signaling_foreign_loop_cpu"] == 0.0, (
        f"a quiet negotiate reported foreign on-loop CPU: {quiet!r}"
    )
    assert quiet["signaling_resumes"] >= 1.0, (
        f"a negotiate reported zero resumes, so the counter is not firing: {quiet!r}"
    )

    # Foreign on-loop work inside the window (a CPU burn on the loop thread).
    # That burn is NOT this negotiate's own compute, so `signaling_loop_cpu`
    # rises while `signaling_foreign_loop_cpu` tracks the excess above baseline.
    burn = 0.15

    async def burn_loop() -> None:
        _burn_cpu(burn * 1000.0)

    busy = run(burn_loop, 0.05)
    assert busy["signaling_loop_cpu"] >= 100.0, (
        f"the on-loop CPU burn was not charged to the signaling window: {busy!r}"
    )
    assert (
        busy["signaling_foreign_loop_cpu"]
        >= 100.0 - runtime_module.FOREIGN_LOOP_CPU_BASELINE_MS
    ), f"foreign on-loop CPU did not track the burn above the self baseline: {busy!r}"


#: CPU each burning arm below consumes inside the signaling window, in ms.
#:
#: Spent as CPU rather than as wall time on purpose. The burner runs until its
#: OWN CPU clock says it has consumed this much, so a starved host and a quiet
#: one deliver the same amount and no assertion here ever has to be relaxed for
#: load. What load changes is the wall time it costs, and no assertion reads that.
_SIGNALING_BURN_MS = 200.0

#: How long the non-burning arm holds the window open without spending any CPU.
_SIGNALING_IDLE_S = 0.2


def _burn_cpu(target_ms: float) -> None:
    """Consume `target_ms` of THIS thread's CPU, then return.

    `time.thread_time()` is per-thread (`CLOCK_THREAD_CPUTIME_ID`), so the same
    call consumes the same CPU whether it runs on the event loop or on a worker
    — which is what lets two arms differ only in WHERE the CPU went.

    The wall-clock guard is not a timeout on the measurement. It stops a host
    starved past all recognition from hanging the suite instead of failing it,
    and it raises rather than returning early so a short burn can never be read
    as a real one.
    """
    started = time.thread_time()
    give_up_at = time.monotonic() + 30.0
    spun = 0
    while (time.thread_time() - started) * 1000 < target_ms:
        spun += 1
        if spun % 8192 == 0 and time.monotonic() > give_up_at:
            burnt = (time.thread_time() - started) * 1000
            raise AssertionError(
                f"burning {target_ms}ms of CPU took over 30s of wall clock and "
                f"reached only {burnt:.1f}ms: this host is too starved to "
                f"measure on, and a partial burn would read as a real one"
            )


def _one_negotiate(
    caplog: pytest.LogCaptureFixture,
    inside: Callable[[], Awaitable[None]],
) -> tuple[dict[str, float], float]:
    """Run one negotiate whose signaling window does `inside`, return its phases.

    Returns the parsed `phase_ms` breakdown and the event's own `duration_ms`,
    so an arm can be read as a whole rather than one field at a time.
    """
    caplog.clear()

    async def scenario() -> None:
        handler = FakeRequestHandler()
        handler.inside = inside
        stop = asyncio.Event()

        async def run_pipeline(connection: Connection, target: SessionTarget) -> None:
            await stop.wait()

        gateway = make_gateway(handler, run_pipeline)
        with caplog.at_level(logging.INFO, logger="therapy.broad"):
            await gateway.negotiate(
                WebRTCOffer("one", "offer"),
                SessionTarget(session_id=None, new_session=True),
            )
        stop.set()
        await gateway.close()

    asyncio.run(scenario())

    negotiated = _broad_events(caplog, "voice.negotiate")
    assert len(negotiated) == 1, "the boundary event is not emitted once per offer"
    raw = getattr(negotiated[0], "phase_ms", None)
    assert raw is not None, "voice.negotiate carries no breakdown to read"
    phases = dict(
        (part.split("=", 1)[0], float(part.split("=", 1)[1]))
        for part in str(raw).split(",")
        if "=" in part
    )
    total = getattr(negotiated[0], "duration_ms", None)
    assert isinstance(total, float), "the total is missing beside the breakdown"
    return phases, total


def test_a_negotiate_says_whether_the_loop_or_a_worker_burnt_its_signaling_window(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A slow signaling phase has three mechanisms; the breakdown must name which.

    An answer leg over its budget is one of: the loop thread computing inside
    the phase, the loop thread starved by another thread of THIS process holding
    the GIL — decode workers, in this app — or the whole process descheduled by
    the host. The three are fixed in three different places (move the work off
    the loop / cap the workers / it is the host), so a breakdown that cannot
    tell them apart sends the next fix at the wrong subsystem.

    `signaling_proc_cpu` alone cannot: `time.process_time()` sums every thread,
    so on-loop compute and worker-thread starvation both read as `cpu ~ wall`.
    `signaling_loop_cpu` (`time.thread_time()`, the event-loop thread's own CPU)
    is what separates them, and this pins that separation rather than the
    presence of the fields — a pair of numbers that moved together would satisfy
    a presence check and still answer nothing.

    Observation window (G-17): each arm's window is exactly one negotiate's
    signaling bracket, which by construction ENCLOSES the whole of that arm's
    work — the burn runs inside the vendor call, so the CPU it consumes cannot
    land outside the phase being read.
    """

    async def burn_on_the_loop() -> None:
        # No await: the burn runs on the loop thread itself.
        _burn_cpu(_SIGNALING_BURN_MS)

    async def burn_on_a_worker() -> None:
        # The loop thread does nothing but await while the worker burns.
        await asyncio.to_thread(_burn_cpu, _SIGNALING_BURN_MS)

    async def burn_nothing() -> None:
        await asyncio.sleep(_SIGNALING_IDLE_S)

    # Idle first, on-loop last, deliberately: the FIRST negotiate in a process
    # pays one-time work on background threads (telemetry set-up behind the
    # first `broad_span`), which shows up as process CPU nobody in the arm
    # spent. Ordering it into the arm that spends none keeps that cost where it
    # is harmless — the idle arm's own bound is wall time, not CPU.
    idle, idle_total = _one_negotiate(caplog, burn_nothing)
    on_worker, on_worker_total = _one_negotiate(caplog, burn_on_a_worker)
    on_loop, on_loop_total = _one_negotiate(caplog, burn_on_the_loop)

    # Every assertion below carries all three arms, so the failing conjunct is
    # identifiable from the recorded output alone (G-14 as amended r11).
    seen = (
        f"on-loop={on_loop!r} total={on_loop_total:.1f}ms | "
        f"on-worker={on_worker!r} total={on_worker_total:.1f}ms | "
        f"idle={idle!r} total={idle_total:.1f}ms | "
        f"burn target={_SIGNALING_BURN_MS}ms"
    )
    floor = _SIGNALING_BURN_MS * 0.9
    ceiling = _SIGNALING_BURN_MS / 4

    for arm, name in ((on_loop, "on-loop"), (on_worker, "on-worker"), (idle, "idle")):
        assert "signaling_loop_cpu" in arm, (
            f"the {name} arm's breakdown carries no loop-thread CPU, so on-loop "
            f"compute and a starved loop cannot be told apart: {seen}"
        )
        assert "signaling_proc_cpu" in arm, (
            f"the {name} arm's breakdown carries no process CPU, so a starved "
            f"loop and a descheduled host cannot be told apart: {seen}"
        )

    # Reds below 180.0ms. The burn consumed 200ms of the loop thread's CPU
    # inside the window, so less means the field is not measuring that thread.
    assert on_loop["signaling_loop_cpu"] >= floor, (
        f"a signaling window that burnt {_SIGNALING_BURN_MS}ms of CPU ON the "
        f"loop thread did not report it as loop CPU: {seen}"
    )
    # Reds at or above 50.0ms. The loop thread only awaited here; CPU it did not
    # spend must not be charged to it, or the starvation case reads as on-loop
    # compute and the fix goes to the wrong subsystem.
    assert on_worker["signaling_loop_cpu"] < ceiling, (
        f"a signaling window whose CPU was burnt by a WORKER thread charged it "
        f"to the loop thread, so starvation is indistinguishable from on-loop "
        f"compute: {seen}"
    )
    # Positive witness for the absence just asserted (G-8 as amended r13): the
    # worker's CPU is not missing from the record, it is in the process reading.
    # Reds below 180.0ms.
    assert on_worker["signaling_proc_cpu"] - on_worker["signaling_loop_cpu"] >= floor, (
        f"the worker's CPU is absent from the process reading too, so this arm "
        f"witnesses nothing and its loop-CPU zero may just be a dead field: "
        f"{seen}"
    )
    # The reason the second field had to exist: the process reading alone is
    # ABOVE the burn floor in both burning arms, so it cannot separate them.
    # Reds if either arm's process CPU drops below 180.0ms.
    assert on_loop["signaling_proc_cpu"] >= floor, (
        f"the on-loop arm's process CPU is below the burn it performed, so this "
        f"test is not proving the discrimination it claims to prove: {seen}"
    )
    assert on_worker["signaling_proc_cpu"] >= floor, (
        f"the on-worker arm's process CPU is below the burn it performed, so "
        f"process CPU is not in fact blind here and this test is not proving "
        f"the discrimination it claims to prove: {seen}"
    )
    # Third mechanism: wall time passes, nothing burns anywhere. Reds at or above
    # 50.0ms on either clock.
    assert idle["signaling_loop_cpu"] < ceiling, (
        f"an idle wait charged the loop thread CPU it never spent, so host "
        f"descheduling is indistinguishable from on-loop work: {seen}"
    )
    assert idle["signaling_proc_cpu"] < ceiling, (
        f"an idle wait charged the process CPU it never spent, so host "
        f"descheduling is indistinguishable from a starved loop: {seen}"
    )
    # Positive witness for that pair of absences: the idle window was really open
    # for the wait, so the zeros are a measurement and not a window that closed
    # before the mechanism could fire. Reds below 180.0ms.
    assert idle["signaling"] >= _SIGNALING_IDLE_S * 1000 * 0.9, (
        f"the idle arm's window never stayed open, so its CPU zeros measure "
        f"nothing: {seen}"
    )


def test_a_negotiate_that_queues_behind_the_last_one_says_so(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A queued negotiate and a slow one are different defects; tell them apart.

    Both cost the browser the same wall time and are fixed in completely
    different places, so the total alone cannot be acted on. The lock is held
    across the whole of the replacement, which includes the outgoing pipeline
    letting go, so a second offer arriving mid-replacement really does wait.
    """

    async def scenario() -> tuple[list[logging.LogRecord], list[logging.LogRecord]]:
        handler = FakeRequestHandler()
        handler.delay = 0.2

        stop = asyncio.Event()

        async def run_pipeline(connection: Connection, target: SessionTarget) -> None:
            await stop.wait()

        gateway = make_gateway(handler, run_pipeline)
        target = SessionTarget(session_id=None, new_session=True)
        with caplog.at_level(logging.INFO, logger="therapy.broad"):
            first = asyncio.create_task(
                gateway.negotiate(WebRTCOffer("one", "offer"), target)
            )
            # Let the first offer take the lock before the second asks for it.
            # Without this the two race and the queue is not the one under test.
            while not handler.requests:
                await asyncio.sleep(0)
            second = asyncio.create_task(
                gateway.negotiate(WebRTCOffer("two", "offer"), target)
            )
            await asyncio.gather(first, second)
        queued = _broad_events(caplog, "voice.negotiate_queued")
        negotiated = _broad_events(caplog, "voice.negotiate")
        stop.set()
        await gateway.close()
        return queued, negotiated

    queued, negotiated = asyncio.run(scenario())

    assert len(negotiated) == 2, "both offers should have reached the boundary event"
    assert len(queued) == 1, (
        "exactly one of the two offers waited, so exactly one queue report is "
        f"owed; got {len(queued)}"
    )
    waited = getattr(queued[0], "duration_ms", None)
    assert waited is not None, "the queue report does not carry the wait it reports"
    assert waited >= 50.0, (
        f"the reported wait ({waited}ms) is below the report threshold that "
        "produced it, so it is not measuring the queue"
    )
    assert queued[0].levelno == logging.WARNING, (
        "a connection queued behind another is a degraded condition, and an "
        "INFO record does not survive the filters that a warning does"
    )


def test_an_uncontended_negotiate_reports_no_queue(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The queue report means something, so it must not be emitted every time.

    Paired with the test above on purpose: that one proves the report fires,
    this one proves its absence is information rather than a broken emitter.
    """

    async def scenario() -> None:
        handler = FakeRequestHandler()

        stop = asyncio.Event()

        async def run_pipeline(connection: Connection, target: SessionTarget) -> None:
            await stop.wait()

        gateway = make_gateway(handler, run_pipeline)
        target = SessionTarget(session_id=None, new_session=True)
        with caplog.at_level(logging.INFO, logger="therapy.broad"):
            await gateway.negotiate(WebRTCOffer("one", "offer"), target)
            await gateway.negotiate(WebRTCOffer("two", "offer"), target)
        stop.set()
        await gateway.close()

    asyncio.run(scenario())

    assert _broad_events(caplog, "voice.negotiate_queued") == [], (
        "an uncontended negotiate reported a queue wait, so the report cannot "
        "be read as evidence that anything was contended"
    )
    assert len(_broad_events(caplog, "voice.negotiate")) == 2


def test_the_hot_module_list_named_modules_still_import() -> None:
    """The P2-a warm set must not rot silently: every listed module exists.

    The list is best-effort by construction; a typo or a renamed module would
    otherwise silently stop being warmed and reappear as a first-offer stall.
    """
    import importlib

    for name in runtime_module.HOT_MODULES:
        imported = importlib.import_module(name)
        assert imported is not None, (
            f"{name!r} in _HOT_MODULES did not import; the warm set has rotted"
        )


def test_promotion_waits_on_the_connectionstatechange_event_not_a_poll() -> None:
    """P0-b: promotion completes via the aiortc `connected` event with no poll.

    The promoter must wait on the Event the `connectionstatechange` handler sets,
    not on a 200ms poll loop. A peer that emits the event after a short delay
    promotes well before the 1s fallback-poll arm point — proving the event path
    carries promotion and the loop did not wake to poll.
    """

    async def scenario() -> None:
        handler = FakeRequestHandler(peer_cls=FakePeerEmits)
        started = asyncio.Event()

        async def run_pipeline(connection: Connection, target: SessionTarget) -> None:
            started.set()
            await asyncio.Event().wait()

        gateway = make_gateway(handler, run_pipeline)

        # Drive the transport to `connected` shortly after the offer answers.
        async def connect_after_bit() -> None:
            await asyncio.sleep(0.1)
            peer = cast("FakePeerEmits", handler.connections["peer-1"].pc)
            peer.connect()

        asyncio.create_task(connect_after_bit())
        answer = await gateway.negotiate(
            WebRTCOffer(sdp="offer", type="offer"),
            SessionTarget(session_id=None, new_session=True),
        )
        # Promotion must complete without waiting for the fallback poll to arm.
        await promoted(gateway)
        assert answer.as_payload()["pc_id"] == "peer-1"
        assert started.is_set()
        await gateway.close()

    asyncio.run(scenario())


def test_fallback_poll_promotes_when_the_event_never_fires() -> None:
    """P0-b: a peer whose transport never emits the event still promotes.

    Some aiortc builds do not fire `connectionstatechange`; the 1s-armed
    fallback poll must then detect `connected` and complete promotion within the
    budget. A `FakePeer` (no `on` method) has no emitter, so registration is a
    no-op and the poll owns the wait.
    """

    async def scenario() -> None:
        # `FakePeerNoEmit` has no event emitter and starts at `new`, so handler
        # registration is a no-op and the 1s-armed fallback poll must promote.
        class FakePeerNoEmit(FakePeer):
            connectionState: str = "new"

        handler = FakeRequestHandler(peer_cls=FakePeerNoEmit)

        async def run_pipeline(connection: Connection, target: SessionTarget) -> None:
            await asyncio.Event().wait()

        gateway = make_gateway(handler, run_pipeline)

        async def connect_after_bit() -> None:
            await asyncio.sleep(1.2)
            handler.connections["peer-1"].pc.connectionState = "connected"

        asyncio.create_task(connect_after_bit())
        answer = await gateway.negotiate(
            WebRTCOffer(sdp="offer", type="offer"),
            SessionTarget(session_id=None, new_session=True),
        )
        await promoted(gateway)
        assert answer.as_payload()["pc_id"] == "peer-1"
        await gateway.close()

    asyncio.run(scenario())


def test_a_slow_signaling_await_names_what_it_waited_for(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A negotiate whose signaling sat in one await says which await it was.

    `signaling_resumes` with a low loop CPU says a negotiate waited, not on what:
    the AC-12 loaded red at `.e2e-tmp/prof-stall-2.log` spent 636ms in signaling
    with 53ms of loop CPU and three resumes, and nothing recorded the awaited
    code. Observation window: one negotiate; reddens if the slow await emits no
    `voice.signaling_wait` naming the vendor coroutine, or a fast one emits any.
    """

    def run(delay: float) -> list[logging.LogRecord]:
        caplog.clear()

        async def scenario() -> None:
            handler = FakeRequestHandler()
            handler.delay = delay
            stop = asyncio.Event()

            async def run_pipeline(
                connection: Connection, target: SessionTarget
            ) -> None:
                await stop.wait()

            gateway = make_gateway(handler, run_pipeline)
            with caplog.at_level(logging.INFO, logger="therapy.broad"):
                await gateway.negotiate(
                    WebRTCOffer("one", "offer"),
                    SessionTarget(session_id=None, new_session=True),
                )
            stop.set()
            await gateway.close()

        asyncio.run(scenario())
        return _broad_events(caplog, "voice.signaling_wait")

    slow = run(0.2)
    assert len(slow) == 1, f"a 200ms signaling await was not reported once: {slow!r}"
    where = str(getattr(slow[0], "stalled_in", ""))
    assert "FakeRequestHandler.handle_web_request" in where, (
        f"the slow await did not name the vendor coroutine it sat in: {where!r}"
    )
    waited = getattr(slow[0], "duration_ms", None)
    assert isinstance(waited, float), f"the slow await carried no duration: {waited!r}"
    assert waited >= 200.0, (
        f"the reported wait does not cover the 200ms await: {waited!r}"
    )
    assert run(0.0) == [], "a fast negotiate reported a slow signaling await"


def test_a_slow_negotiate_names_the_threads_that_spent_cpu_meanwhile(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A slow signaling phase with an idle loop was being crowded by a thread.

    AC-14 red under profiling (`.e2e-tmp/prof-warm-4.log`, server
    `.e2e-tmp/real-voice-pjbquems`): signaling 465 ms with 50 ms of loop CPU and
    1 084 ms of process CPU; the sampler fell behind and could not say whose.
    Observation window: one negotiate; reddens if a slow one omits the thread
    that burned CPU during it, or a fast one carries the field at all.
    """
    import threading

    def run(delay: float, burn: bool) -> logging.LogRecord:
        caplog.clear()
        stop_burning = threading.Event()

        def competitor() -> None:
            while not stop_burning.is_set():
                sum(range(10_000))

        async def scenario() -> None:
            handler = FakeRequestHandler()
            handler.delay = delay
            stop = asyncio.Event()

            async def run_pipeline(
                connection: Connection, target: SessionTarget
            ) -> None:
                await stop.wait()

            gateway = make_gateway(handler, run_pipeline)
            burner = threading.Thread(target=competitor, name="competitor")
            if burn:
                burner.start()
            try:
                with caplog.at_level(logging.INFO, logger="therapy.broad"):
                    await gateway.negotiate(
                        WebRTCOffer("one", "offer"),
                        SessionTarget(session_id=None, new_session=True),
                    )
            finally:
                stop_burning.set()
                if burn:
                    burner.join()
            stop.set()
            await gateway.close()

        asyncio.run(scenario())
        return _broad_events(caplog, "voice.negotiate")[0]

    slow = run(0.3, burn=True)
    assert "competitor" in str(getattr(slow, "cpu_by_thread", "")), (
        f"a slow negotiate did not name the thread that burned CPU during it: "
        f"{getattr(slow, 'cpu_by_thread', None)!r}"
    )
    fast = run(0.0, burn=False)
    assert getattr(fast, "cpu_by_thread", None) is None, (
        "a fast negotiate paid for and reported a thread breakdown"
    )
