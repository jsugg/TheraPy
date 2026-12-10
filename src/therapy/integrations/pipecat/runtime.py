"""Pipecat WebRTC signaling and single-user pipeline lifecycle adapter."""

import asyncio
import logging
from asyncio import InvalidStateError
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Coroutine, Mapping
from collections.abc import Set as AbstractSet
from contextlib import suppress
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, NoReturn, Protocol, cast
from uuid import uuid4
from weakref import WeakKeyDictionary

from fastapi import HTTPException

from therapy.observability import thread_cpu
from therapy.voice import attention, lifecycle_seams
from therapy.voice.contracts import (
    ConnectionConflict,
    InvalidCandidate,
    InvalidOffer,
    LaneCounts,
    OfferOrderingToken,
    PageRef,
    SessionTarget,
    VoiceUnavailable,
    WebRTCAnswer,
    WebRTCIceCandidate,
    WebRTCOffer,
)
from therapy.voice.fence import DEFAULT_ACCOUNT_ID, fenced_session
from therapy.voice.offer_timing import offer_trace, stamp_offer
from therapy.voice.promotion import (
    PENDING_PEER_BUDGET_S,
    SOFT_OWNER_LEFT_S,
    PromotesAtOnce,
    Promotion,
    PromotionAuthority,
    promoting,
)

if TYPE_CHECKING:
    from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection

    from therapy.integrations.pipecat.headless import HeadlessEndpoint
    from therapy.integrations.pipecat.pipeline import OwedTurns

logger = logging.getLogger(__name__)


# A single signaling await at least this long is reported with the code it sat
# in: resumes and loop CPU say a negotiate waited, never on what.
_SIGNALING_WAIT_REPORT_MS = 100.0


def _suspended_at(awaitable: object) -> str:
    """The innermost frames a suspended coroutine chain is parked in."""
    frames: list[str] = []
    node: object | None = awaitable
    while node is not None and len(frames) < 64:
        code = getattr(node, "cr_code", None) or getattr(node, "gi_code", None)
        frame = getattr(node, "cr_frame", None) or getattr(node, "gi_frame", None)
        if code is not None and frame is not None:
            frames.append(f"{code.co_qualname}:{frame.f_lineno}")
        node = getattr(node, "cr_await", None) or getattr(node, "gi_yieldfrom", None)
    return "<".join(reversed(frames[-4:]))


def _report_slow_signaling_wait(awaitable: object, waited_ms: float) -> None:
    from therapy.observability.logging import emit_event

    emit_event(
        "voice.signaling_wait",
        component="voice",
        operation="negotiate",
        outcome="slow",
        duration_ms=round(waited_ms, 1),
        stalled_in=_suspended_at(awaitable),
    )


async def _await_counting_resumes(
    awaitable: Awaitable[object], counter: list[int]
) -> object:
    """Drive `awaitable` to completion, counting each coroutine resume.

    The only await we own in the signaling phase is the handler call, but that
    call internally awaits many times (vendor transport I/O, broad_span
    entry/exit, the SDP exchange). Stepping it manually and counting every
    resume yields the resume count that disambiguates the phase's loop-CPU
    attribution: one resume + high loop CPU is foreign on-loop work; many
    resumes + low loop CPU is host descheduling.

    Manually stepping a coroutine is subtler than awaiting it: `coro.send`
    yields either `None` (a bare `yield`, e.g. `asyncio.sleep(0)`), a `Future`
    that the event loop owns, or another awaitable. The loop-owned future must
    NOT be awaited directly — doing so re-enters its `__await__` and raises
    "await wasn't used with future". Instead we register a done-callback on it
    and await our own proxy future, exactly as `Task.__step` defers to the loop,
    then feed back the future's result. Any non-Future awaitable is wrapped so
    it too runs on the loop. Plain non-awaitable yields (incl. `None`) are
    resumed-with results and pass straight back.

    A cancellation lands on the proxy, so it is thrown into `awaitable`, as
    `Task.__step` would: a deadline in there can only become a `TimeoutError`
    where it was set, and the vendor's teardown has to run.
    """
    import inspect

    def _wake_proxy(
        pending: asyncio.Future[None], _done: asyncio.Future[object]
    ) -> None:
        if not pending.done():
            pending.set_result(None)

    import time as time_module

    loop = asyncio.get_event_loop()
    coro = awaitable.__await__()
    sent: object | None = None
    cancelled: asyncio.CancelledError | None = None
    while True:
        try:
            yielded = coro.send(sent) if cancelled is None else coro.throw(cancelled)
        except StopIteration as exc:
            counter[0] += 1
            return exc.value
        counter[0] += 1
        cancelled = None
        if yielded is None:
            sent = None
        elif isinstance(yielded, asyncio.Future):
            future = cast("asyncio.Future[object]", yielded)
            proxy: asyncio.Future[None] = loop.create_future()
            future.add_done_callback(lambda f, p=proxy: _wake_proxy(p, f))
            parked_at = time_module.monotonic()
            try:
                await proxy
            except asyncio.CancelledError as exc:
                future.cancel()
                cancelled = exc
                continue
            waited_ms = (time_module.monotonic() - parked_at) * 1000
            if waited_ms >= _SIGNALING_WAIT_REPORT_MS:
                _report_slow_signaling_wait(awaitable, waited_ms)
            sent = future.result()
        elif inspect.isawaitable(yielded):
            sub = asyncio.ensure_future(cast("Awaitable[object]", yielded), loop=loop)
            future = cast("asyncio.Future[object]", sub)
            proxy = loop.create_future()
            future.add_done_callback(lambda f, p=proxy: _wake_proxy(p, f))
            parked_at = time_module.monotonic()
            try:
                await proxy
            except asyncio.CancelledError as exc:
                future.cancel()
                cancelled = exc
                continue
            waited_ms = (time_module.monotonic() - parked_at) * 1000
            if waited_ms >= _SIGNALING_WAIT_REPORT_MS:
                _report_slow_signaling_wait(awaitable, waited_ms)
            sent = future.result()
        else:
            sent = yielded


# Below this, queueing is not the story. AC-1 gives the server's half of
# negotiating 500ms; a tenth of that cannot explain a blown budget, and reporting
# every uncontended acquisition would bury the ones that can. Kept as a report
# threshold rather than a budget on purpose: nothing fails because of this
# number, so it can be lowered to look at something without changing behaviour.
_NEGOTIATE_QUEUE_REPORT_MS = 50.0

# Self CPU of a *healthy* `voice.signaling` phase, in ms, derived from the banked
# negotiate corpus (5040+ records): p50 self cost is stable at ~9-12ms (e.g.
# `signaling=12,proc=9,loop=9`; `signaling=11/9/9`). The loop CPU measured over
# the phase charges *other* coroutines the loop ran while this one awaited, so
# `signaling_loop_cpu - FOREIGN_LOOP_CPU_BASELINE_MS` isolates foreign on-loop work
# from this negotiate's own compute. Re-derive via a quantile over `voice.negotiate`
# `signaling`/`signaling_loop_cpu` pairs if the vendor changes its signaling cost.
FOREIGN_LOOP_CPU_BASELINE_MS = 12.0

_PENDING_PEER_BUDGET_S = PENDING_PEER_BUDGET_S
# One peer's disposal: how many closes it tries, and how far apart. Past them the
# peer waits for shutdown's handler close, the one thing that can reach it then.
_PEER_DISPOSAL_ATTEMPTS = 5
_PEER_DISPOSAL_RETRY_S = 2.0
# How often the 1s-armed fallback promoter inspects a pending peer's transport
# state, when aiortc never emits `connectionstatechange`. The event-driven path
# is the default; this poll is a safety net only.
_PENDING_PEER_POLL_S = 0.2
_OFFER_CLIENT_ORDER_CAPACITY = 64
# The event-driven promoter waits for aiortc to set `pc.connectionState` to
# "connected". Some aiortc builds/session shapes never emit that event, so the
# poll fallback arms only after this delay — promotion still completes, and the
# `voice.peer_promotion state=` evidence stream is preserved.
_PENDING_PEER_FALLBACK_POLL_DELAY_S = 1.0
_SOFT_OWNER_LEFT_FALLBACK_S = SOFT_OWNER_LEFT_S

#: What an owner-left did to one peer here (C2 §3 `owner_left_applied`).
type OwnerLeftOutcome = Literal["soft", "departing", "merged", "stopped"]

#: Why the live conversation is being retired; the broad log admits exactly
#: these (`RETIREMENT_CAUSES`, observability/logging.py).
type RetirementCause = Literal[
    "preempted",
    "same_session",
    "disconnect",
    "owner_left",
    "soft_timeout",
    "peer_closed",
    "aborted",
    "shutdown",
]


@dataclass(slots=True, eq=False)
class _PipelineFence:
    """Mutable lifetime inherited by one pipeline and all tasks it creates."""

    active: bool = True


@dataclass
class _BuiltPipeline:
    """A pipeline built unlocked by `_build_pipeline_unlocked`, awaiting install."""

    task: asyncio.Task[None]
    connection: "Connection"
    target: SessionTarget
    fence: _PipelineFence
    # Set the moment it commits: from then on nothing but shutdown stops this.
    takeover: "asyncio.Task[None] | None" = None


@dataclass(slots=True)
class _DepartingPipeline:
    """Exact old pipeline retained until its conversation work is finished."""

    pipeline_task: asyncio.Task[None]
    connection: "Connection"
    target: SessionTarget
    fence: _PipelineFence
    #: Mutable: an owner-left meeting the departure adds to it (C2 §5.3).
    pending_turn_ids: set[str]
    #: Read at creation: a new conversation's id is gone once its pipeline unwinds.
    session_id: str | None
    work: asyncio.Task[None] | None = None
    adopted: bool = False
    started: bool = False
    cleanup: asyncio.Task[None] | None = None
    release_ownership: Callable[[], None] | None = None


type _DeliveryTask = asyncio.Task[None]


class _NoAnswer(Exception):
    """Signaling completed without an SDP answer (finite negotiate outcome)."""


class _NegotiatePhases:
    """Where the server's half of the answer went, phase by phase.

    `voice.negotiate` carries the total, and a total is where an investigation
    of a blown 500ms budget starts rather than ends. Four hypotheses about the
    500-1000ms residual were refuted against 1851 recorded negotiates without
    ever getting below that total: not the lock (reported separately, and never
    seen under 2.9s), not the loop being blocked (the stall watcher runs at a
    100ms threshold on these servers and reported nothing beside any of them),
    not inference in flight, not accumulation across connections. What is left
    is inside here, and nothing recorded which part.

    The phases are already measured — `voice.signaling` and `voice.map_answer`
    are spans around exactly these calls. Spans are not an answer for this
    question: the isolated e2e servers export owned events only, so the runs
    that breach are precisely the runs whose spans go nowhere.

    Mutable and passed down rather than returned, because the phases have to
    survive the exception paths: an answer that failed slowly is the case most
    worth reading, and a return value is not delivered on those.
    """

    __slots__ = (
        "cpu_at_signaling",
        "map_ms",
        "queued_ms",
        "signaling_foreign_loop_cpu_ms",
        "signaling_loop_cpu_ms",
        "signaling_ms",
        "signaling_proc_cpu_ms",
        "signaling_resumes",
    )

    def __init__(self) -> None:
        self.queued_ms = 0.0
        self.signaling_ms = 0.0
        #: Loop CPU during the phase that is NOT this negotiate's own compute.
        #: `signaling_loop_cpu_ms - _SELF_BASELINE_MS`, floored at zero. Positive
        #: means another coroutine ran on the loop while this one awaited.
        self.signaling_foreign_loop_cpu_ms = 0.0
        #: How many times this coroutine was resumed inside the signaling phase.
        #: One resume + high foreign loop CPU = foreign on-loop work; many resumes
        #: + low loop CPU = descheduled by the host; one resume + low both = a
        #: blocking await or host that never ran us.
        self.signaling_resumes = 0
        #: CPU the whole PROCESS consumed during the signaling window
        #: (`CLOCK_PROCESS_CPUTIME_ID`), every thread summed.
        self.signaling_proc_cpu_ms = 0.0
        #: CPU the EVENT-LOOP THREAD consumed over the identical window
        #: (`CLOCK_THREAD_CPUTIME_ID`).
        #:
        #: The pair is the discriminator, and neither half is one alone. A
        #: signaling phase over its budget is the loop computing inside the
        #: phase, the loop starved by another thread of this process holding the
        #: GIL (decode workers, here), or the whole process descheduled by the
        #: host — three mechanisms with three different fixes:
        #:
        #:   loop ≈ wall                  -> on-loop compute; move it off the path
        #:   loop << wall, proc >> loop   -> our own workers starved the loop
        #:   loop << wall, proc << wall   -> host/VM, or a genuinely blocking await
        #:
        #: Process CPU alone cannot separate the first two — it counts the
        #: worker's burn and the loop's alike — which is what this second
        #: reading is for. Read as ratios, never equalities: on a many-core box
        #: process CPU may legitimately exceed the window's wall time.
        self.signaling_loop_cpu_ms = 0.0
        self.map_ms = 0.0
        #: Per-thread CPU clocks at the start of signaling, for naming who ran
        #: while a slow phase waited. Not a phase: never rendered in `as_field`.
        self.cpu_at_signaling: thread_cpu.PythonThreadCpu | None = None

    def busy_threads(self) -> str | None:
        """Who spent CPU during a slow signaling phase; None for a fast one."""
        if (
            self.signaling_ms < _SIGNALING_WAIT_REPORT_MS
            or self.cpu_at_signaling is None
        ):
            return None
        after = thread_cpu.python_threads()
        if after is None:
            return None
        return thread_cpu.python_consumers(self.cpu_at_signaling, after)

    def as_field(self) -> str:
        """Render as `name=ms` pairs — the bounded shape `held_ms` established.

        Every phase is reported every time, including the zeros: a phase missing
        because it was fast and a phase missing because the call never reached it
        are different findings, and a breakdown that omits both cannot tell them
        apart. Their sum against `duration_ms` is the other reading this affords
        — an unaccounted remainder is time spent between the phases, which is a
        different defect from any phase being slow.
        """
        return ",".join(
            f"{name}={value:.0f}"
            for name, value in (
                ("queued", self.queued_ms),
                ("signaling", self.signaling_ms),
                ("map", self.map_ms),
                ("signaling_proc_cpu", self.signaling_proc_cpu_ms),
                ("signaling_loop_cpu", self.signaling_loop_cpu_ms),
                ("signaling_foreign_loop_cpu", self.signaling_foreign_loop_cpu_ms),
                ("signaling_resumes", float(self.signaling_resumes)),
            )
        )


def _parsed_candidate(candidate: WebRTCIceCandidate) -> object:
    """Turn the browser's candidate line into the vendor's candidate object."""
    from aiortc.sdp import candidate_from_sdp

    line = candidate.candidate.strip()
    # `RTCIceCandidate.toJSON()` hands over the whole SDP attribute value, and
    # the vendor parser wants it without the attribute name. Stripping it here
    # rather than in the browser keeps the request body exactly what the
    # platform produced, so there is nothing on the wire for us to get wrong.
    if line.startswith("candidate:"):
        line = line[len("candidate:") :]
    try:
        parsed = candidate_from_sdp(line)
    except (AssertionError, IndexError, ValueError) as exc:
        # That parser is positional and unguarded: a short line trips a bare
        # assert (an IndexError once assertions are stripped), a non-numeric
        # port a ValueError. None of that is the server failing, so none of it
        # may be reported as the server failing.
        raise InvalidCandidate("candidate is not a valid ICE candidate line") from exc
    parsed.sdpMid = candidate.sdp_mid
    parsed.sdpMLineIndex = candidate.sdp_mline_index
    return parsed


# aiortc connection states from which no further state-mutating WebRTC call is
# meaningful: the peer is already torn down (or irrecoverably failed), so posting
# a candidate or calling `close()` again only races aiortc's state-machine future
# and raises `InvalidStateError` (emitted as `third_party.asyncio`). A peer in any
# of these is already gone; teardown/candidate routing must treat it as absent.
_PEER_TERMINAL_STATES = frozenset({"closed", "failed", "disconnected"})


def _peer_connection_state(pc: object) -> str:
    """Read aiortc's ``connectionState`` without widening the vendor-untyped ``pc``.

    `Connection.pc` is declared `object` because the vendor type is unavailable
    at the boundary. aiortc's `RTCPeerConnection` exposes the transport state as
    the **camelCase** property `connectionState` ("new"/"connecting"/"connected"/…)
    — not `connection_state`. Reading the wrong name makes `getattr` fall back to
    the default `"new"` forever, so the promoter's `== "connected"` gate can never
    fire (the data channel opens, but the peer is reported as perpetually "new").
    The property is untyped in aiortc's stubs, so the cast to `str` satisfies the
    checker and documents the runtime type.
    """
    from typing import cast as _cast

    state = getattr(pc, "connectionState", None)
    if state is None:
        # Defensive: tolerate an aiortc build that surfaces the snake_case name.
        state = getattr(pc, "connection_state", "new")
    return _cast("str", state)


def _arm_connect_event(
    pc: object, connected: asyncio.Event, loop: asyncio.AbstractEventLoop
) -> None:
    """Register a `connectionstatechange` handler that sets `connected` on `connected`.

    aiortc emits the event from its own loop coroutine (the same loop this
    gateway runs on), but routing through `call_soon_threadsafe` keeps the
    handler thread-safe if a vendor ever dispatches it from another thread and
    confines the handler's on-loop cost to a single `Event.set()`.
    """

    def _on_state() -> None:
        if _peer_connection_state(pc) == "connected":
            loop.call_soon_threadsafe(connected.set)

    emitter = cast("Any", pc)
    try:
        emitter.on("connectionstatechange", _on_state)
    except (AttributeError, TypeError):
        # Vendor/peer with no event emitter: the 1s-armed fallback poll owns
        # detecting `connected`. Registration failing must not break the hold.
        pass


def _arm_control_plane(
    pc: object,
    *,
    pc_id: str,
    new_session: bool,
    clock: Callable[[], float] | None = None,
) -> None:
    """Announce and observe one server-side control connection.

    The control-plane event measures from peer connection. The SCTP event
    measures the same successful write from association establishment.

    Args:
        pc: The underlying aiortc peer connection.
        pc_id: Server-minted peer identifier used to correlate the lifecycle.
        new_session: Whether this offer targets a fresh conversation.
        clock: Project clock; injectable for the contract test.
    """
    import json

    from therapy.observability import clock as app_clock
    from therapy.observability.logging import emit_event
    from therapy.voice.protocol import control_ready_message

    now = clock or app_clock.now
    control_ready_payload = json.dumps(control_ready_message(), separators=(",", ":"))
    connected_at: float | None = None
    sctp_established_at: float | None = None
    ice_observed = False
    chat_channel_accepted = False
    channel_open_observed = False
    first_send_emitted = False

    def _emit(
        operation: str, outcome: str, *, duration_ms: float | None = None
    ) -> None:
        emit_event(
            "voice.control_plane",
            component="voice",
            operation=operation,
            outcome=outcome,
            duration_ms=duration_ms,
            pc_id=pc_id,
        )

    def _emit_first_send(first_send_at: float) -> None:
        nonlocal first_send_emitted
        if first_send_emitted:
            return
        first_send_emitted = True
        if connected_at is None or first_send_at < connected_at:
            _emit("first_data_channel_send", "clock_refused")
        else:
            _emit(
                "first_data_channel_send",
                "written",
                duration_ms=(first_send_at - connected_at) * 1000,
            )
        if sctp_established_at is not None and first_send_at >= sctp_established_at:
            emit_event(
                "voice.sctp_first_send",
                component="voice",
                operation="first_data_channel_send",
                outcome="written",
                duration_ms=(first_send_at - sctp_established_at) * 1000,
                pc_id=pc_id,
            )

    sctp = getattr(pc, "sctp", None)
    set_sctp_state = getattr(sctp, "_set_state", None)
    established = getattr(getattr(sctp, "State", None), "ESTABLISHED", None)
    if sctp is not None and callable(set_sctp_state) and established is not None:
        # aiortc publishes the SCTP state but has no state-change event. Stamp
        # before the transition, which can synchronously open a channel.
        def observe_sctp_state(state: object) -> None:
            nonlocal sctp_established_at
            if state == established and sctp_established_at is None:
                sctp_established_at = now()
            set_sctp_state(state)

        sctp._set_state = observe_sctp_state  # noqa: SLF001 - aiortc has no SCTP state event

    def _on_connection_state() -> None:
        nonlocal connected_at
        if connected_at is None and _peer_connection_state(pc) == "connected":
            connected_at = now()
            _emit("connection_connected", "connected")

    def _on_ice_state() -> None:
        nonlocal ice_observed
        state = getattr(pc, "iceConnectionState", None)
        if not ice_observed and state in {"connected", "completed"}:
            ice_observed = True
            _emit("ice_connected", str(state))

    def _on_data_channel(channel: object) -> None:
        nonlocal chat_channel_accepted, channel_open_observed
        if getattr(channel, "label", None) != "chat" or chat_channel_accepted:
            return
        chat_channel_accepted = True
        native_send = getattr(channel, "send", None)
        channel_on = getattr(channel, "on", None)
        if not callable(native_send) or not callable(channel_on):
            _emit("data_channel_observer", "unavailable")
            return

        def _on_open() -> None:
            nonlocal channel_open_observed
            if channel_open_observed:
                return
            channel_open_observed = True
            _emit("data_channel_open", "open")
            native_send(control_ready_payload)
            _emit_first_send(now())

        try:
            channel_on("open", _on_open)
        except (AttributeError, TypeError):
            _emit("data_channel_observer", "unavailable")
            return
        if getattr(channel, "readyState", None) == "open":
            _on_open()

    if new_session:
        _emit("conversation_create", "targeted")
    emitter = cast("Any", pc)
    try:
        emitter.on("connectionstatechange", _on_connection_state)
        emitter.on("iceconnectionstatechange", _on_ice_state)
        emitter.on("datachannel", _on_data_channel)
    except (AttributeError, TypeError):
        _emit("peer_observer", "unavailable")
        return
    _on_connection_state()
    _on_ice_state()


def _peer_is_terminated(connection: object) -> bool:
    """True when an aiortc peer can no longer be acted on.

    A terminal peer (closed/failed/disconnected) must be skipped by both teardown
    and candidate routing: calling into aiortc on it re-enters the state machine
    and raises `InvalidStateError`, which under the deferred-preemption model
    (a pending peer that is reaped, or a live peer superseded mid-connect) is the
    cause of the `transport failed] connection lost` drop seen mid-utterance.
    The vendor `Connection` does not surface `pc` on its protocol, so read it
    defensively; a peer with no `pc` is treated as live (caller's own check wins).
    """
    pc = getattr(connection, "pc", None)
    if pc is None:
        return False
    return _peer_connection_state(pc) in _PEER_TERMINAL_STATES


class Connection(Protocol):
    @property
    def pc_id(self) -> str: ...

    # The underlying aiortc peer. Promotion is driven from its `connection_state`
    # — the transport fact — not from Pipecat's own `connected` event, which only
    # fires once the pipeline is ready and is therefore too late to gate
    # preemption on. `SmallWebRTCConnection` does not surface `connection_state`
    # directly, so the promoter reads it off `pc`.
    @property
    def pc(self) -> object: ...

    async def disconnect(self) -> None: ...

    # Untyped in the vendor signature, and it is a vendor value either way: what
    # goes in is whatever `aiortc.sdp.candidate_from_sdp` returns.
    async def add_ice_candidate(self, candidate: object) -> None: ...


class VendorRequest(Protocol):
    @property
    def sdp(self) -> str: ...

    @property
    def type(self) -> str: ...

    @property
    def pc_id(self) -> str | None: ...

    @property
    def restart_pc(self) -> bool | None: ...

    @property
    def request_data(self) -> object | None: ...


class _RequestHandler(Protocol):
    async def handle_web_request(
        self,
        request: VendorRequest,
        webrtc_connection_callback: Callable[[object], Awaitable[None]],
    ) -> dict[str, object] | None: ...

    async def close(self) -> None: ...


type RequestFactory = Callable[[WebRTCOffer], VendorRequest]
type PipelineRunner = Callable[
    [Connection, SessionTarget], Coroutine[object, object, None]
]
type FinalizerDrainer = Callable[[float], Awaitable[None]]


class _RunBot(Protocol):
    """`pipeline.run_bot`, named so it can be handed back out of a thread."""

    async def __call__(
        self,
        webrtc_connection: "SmallWebRTCConnection",
        *,
        new_session: bool = ...,
        resume_session_id: str | None = ...,
        resume_session_resolved: bool = ...,
        resume_session_materialization: object | None = ...,
        persona: str | None = ...,
        session_personas: Mapping[str, str | None] | None = ...,
        recovering: bool = ...,
        crisis_country: str | None = ...,
        account_id: str = ...,
        data_dir: Path | None = ...,
    ) -> None: ...


def load_pipecat() -> tuple[_RequestHandler, RequestFactory]:
    """Load the optional realtime stack only when the first offer needs it."""
    from loguru import logger as vendor_logger

    # Pipecat logs full LLM contexts at DEBUG and rejected app messages (which
    # include typed turns) at WARNING. Namespace suppression is the only robust
    # guarantee that conversation content never reaches logs; TheraPy's adapter
    # emits its own content-free lifecycle diagnostics instead.
    vendor_logger.disable("pipecat")
    from pipecat.transports.smallwebrtc.request_handler import (
        SmallWebRTCRequest,
        SmallWebRTCRequestHandler,
    )

    class RedactedSmallWebRTCRequest(SmallWebRTCRequest):
        """Prevent Pipecat failure logs from rendering SDP or request data."""

        def __repr__(self) -> str:
            return (
                "SmallWebRTCRequest(sdp=<redacted>, "
                f"type={self.type!r}, pc_id={self.pc_id!r}, "
                f"restart_pc={self.restart_pc!r}, request_data=<redacted>)"
            )

        __str__ = __repr__

    def request_factory(offer: WebRTCOffer) -> VendorRequest:
        return RedactedSmallWebRTCRequest(
            sdp=offer.sdp,
            type=offer.type,
            pc_id=offer.pc_id,
            restart_pc=offer.restart_pc,
            request_data=offer.request_data,
        )

    use_webrtc_sctp_retransmission_timers()
    return cast(_RequestHandler, SmallWebRTCRequestHandler()), request_factory


# libwebrtc dcsctp's defaults, in seconds: the browser end of every data channel.
_SCTP_RTO_INITIAL_S = 0.5
_SCTP_RTO_MIN_S = 0.4


def use_webrtc_sctp_retransmission_timers() -> None:
    """Retransmit a lost data-channel chunk on the browser's clock, not RFC 4960's.

    aiortc keeps RFC 4960's 3 s initial RTO and 1 s floor, so on a few-ms path one
    lost control message waits a full second (AC-12: a lost `control_ready` held
    `dc_open -> listening` at 1009 ms). The floor stays above the browser's 200 ms
    delayed-ACK timeout, which is why libwebrtc chose it. aiortc reads both as
    module globals on every update, so setting them reaches every association.
    """
    import aiortc.rtcsctptransport as sctp

    sctp.SCTP_RTO_INITIAL = _SCTP_RTO_INITIAL_S
    sctp.SCTP_RTO_MIN = _SCTP_RTO_MIN_S


def _load_run_bot() -> _RunBot:
    """Import the pipeline module and hand back its entry point.

    Split out so the import has a thread to happen on. Nothing else here.
    """
    from therapy.integrations.pipecat.pipeline import run_bot

    return run_bot


#: Modules whose *first* import lands on the event loop (the codebase imports
#: them pervasively inside functions) and pays a `/proc`-stat + virtiofs source
#: read — 27.6% of the ≥500ms stalls in the AC-1 `voice.negotiate` corpus. Warming
#: them during prewarm on a worker thread means the first offer only ever sees a
#: `sys.modules` dict lookup. The list is best-effort by construction (an unusual
#: import path is not covered); it must be kept honest by a test that imports
#: each name and fails if any disappears, since a stale entry rots silently.
HOT_MODULES: tuple[str, ...] = (
    "aiortc.sdp",
    "pipecat.transports.smallwebrtc.request_handler",
    "lingua",
    "therapy.observability.telemetry",
    "therapy.observability.logging",
    "therapy.integrations.pipecat.pipeline",
    "therapy.data",
)


def warm_the_hot_modules() -> None:
    """Prime `sys.modules` for the connect/answer critical path off the loop.

    The lazy `import` statements the codebase uses stay exactly where they are;
    this only pre-populates the cache so an offer's first-turn import is a
    dict lookup, not a blocking `stat` + read paid on the loop. Runs inside a
    worker thread during prewarm, never on the loop.
    """
    import importlib

    for name in HOT_MODULES:
        importlib.import_module(name)


async def _default_pipeline_runner(
    connection: Connection, target: SessionTarget
) -> None:
    """Load and run the Pipecat pipeline only when a voice offer arrives.

    The import goes to a thread. It reads like a formality — the module is
    usually already in `sys.modules` — and it is not: startup warms this same
    module in its own worker thread, so the first offer routinely asks for a
    module whose import is still running, and a second importer does not skip
    the work. It blocks on the interpreter's per-module lock until the first
    one finishes.

    Doing that inline blocked the loop this very connection is being negotiated
    on. aiortc drives ICE there, so the peer heard nothing for as long as the
    lock was held — `event_loop.stalled` read 250 ms idle and 1 250-3 750 ms
    under load, on every cold connection observed, against the browser's
    ten-second offer budget. Those are the instrument's numbers and the
    instrument runs about a second low: it counts only samples taken once the
    stall is already past its one-second threshold, so read them as roughly
    1 250 ms idle and 2 250-4 750 ms loaded, and read a missing record as
    "shorter than a second", never as "the loop was fine".
    The result was `Connection failed. Check your network and try
    again.` for the first person to arrive after a restart, which is a
    transport diagnosis for something that was never about the network.

    The wait itself is not removed and is not meant to be: the pipeline cannot
    run before its module is imported. What changes is that it happens
    somewhere the connection can be negotiated while it does.

    `_default_finalizer_drainer` below imports the same module inline and is
    deliberately left as it is — it can only be reached after a pipeline has
    run, so by then the import it asks for has already happened here.
    """
    # Pre-import seam marker: the watcher below must be armed BEFORE the load so
    # a loop held on the launch path is caught. The existing `voice.pipeline_launched`
    # emit after the `async with` block is the disarm/close witness.
    from therapy.observability.logging import emit_event
    from therapy.observability.stalls import watch_loop_around_seam

    emit_event(
        "voice.pipeline_launch_started",
        component="voice",
        operation="launch",
        outcome="started",
    )

    async with watch_loop_around_seam(blame="runtime._default_pipeline_runner"):
        run_bot = await asyncio.to_thread(_load_run_bot)

    # Launch witness for the loop-stall gate. It is only reached once the
    # negotiated peer has been promoted (ICE-connected), so it is how a reader
    # of the connection window knows the pipeline actually ran there instead of
    # inferring it from a quiet loop — the exact ambiguity the gate used to be
    # judged by, where "no stall" and "runner never ran" were the same line.
    emit_event(
        "voice.pipeline_launched",
        component="voice",
        operation="launch",
        outcome="started",
    )

    runner = (
        partial(run_bot, crisis_country=target.crisis_country)
        if target.crisis_country is not None
        else run_bot
    )
    if target.account_id != DEFAULT_ACCOUNT_ID:
        runner = partial(runner, account_id=target.account_id, data_dir=target.data_dir)
    await runner(
        cast("SmallWebRTCConnection", connection),
        new_session=target.new_session,
        resume_session_id=target.session_id,
        resume_session_resolved=target.session_id is not None,
        resume_session_materialization=target.materialization_capability,
        persona=target.persona,
        session_personas=target.session_personas,
    )


async def _default_recovery_runner(
    connection: Connection, target: SessionTarget
) -> None:
    """C3 Part 5: the session's own pipeline, with no peer, for its accepted work."""
    run_bot = await asyncio.to_thread(_load_run_bot)
    runner = (
        run_bot
        if target.account_id == DEFAULT_ACCOUNT_ID
        else partial(run_bot, account_id=target.account_id, data_dir=target.data_dir)
    )
    await runner(
        cast("SmallWebRTCConnection", connection),
        resume_session_id=target.session_id,
        resume_session_resolved=True,
        recovering=True,
    )


async def _default_finalizer_drainer(timeout: float) -> None:
    """Load the Pipecat finalizer registry only for the production runner."""
    from therapy.integrations.pipecat.pipeline import drain_session_finalizers

    await drain_session_finalizers(timeout)


async def _noop_finalizer_drainer(timeout: float) -> None:
    del timeout


class _ObservedLock:
    """The gateway's control-plane lock, naming whoever held it long enough to stall.

    Promotion, candidates and hang-ups all queue on it, so a long hold reads as a
    slow connect with nothing in the logs to say why.
    """

    def __init__(self) -> None:
        self._lock = asyncio.Lock()

    def locked(self) -> bool:
        return self._lock.locked()

    def held(self, holder: str) -> "_ObservedHold":
        return _ObservedHold(self._lock, holder)


class _ObservedHold:
    """One acquisition of `_ObservedLock`, reported when waited for or held ≥100 ms."""

    _REPORT_MS = 100.0

    def __init__(self, lock: asyncio.Lock, holder: str) -> None:
        self._lock = lock
        self._holder = holder
        self._requested = 0.0
        self._acquired = 0.0

    async def __aenter__(self) -> None:
        import time as time_module

        self._requested = time_module.monotonic()
        await self._lock.acquire()
        self._acquired = time_module.monotonic()

    async def __aexit__(self, *_exc: object) -> None:
        import time as time_module

        released = time_module.monotonic()
        self._lock.release()
        wait_ms = (self._acquired - self._requested) * 1000
        hold_ms = (released - self._acquired) * 1000
        if wait_ms >= self._REPORT_MS or hold_ms >= self._REPORT_MS:
            from therapy.observability.logging import emit_event

            emit_event(
                "voice.gateway_lock",
                component="voice",
                operation=self._holder,
                outcome="held",
                duration_ms=round(hold_ms, 1),
                phase_ms=f"wait={wait_ms:.0f},hold={hold_ms:.0f}",
            )


class PipecatVoiceGateway:
    """Own Pipecat signaling, peer connections, and pipeline task lifecycle."""

    def __init__(
        self,
        *,
        handler: _RequestHandler | None = None,
        request_factory: RequestFactory | None = None,
        pipeline_runner: PipelineRunner | None = None,
        recovery_runner: PipelineRunner | None = None,
        finalizer_drainer: FinalizerDrainer | None = None,
        cancel_timeout: float = 10.0,
        runner_reports_its_build: bool = False,
        authority: PromotionAuthority | None = None,
    ) -> None:
        if cancel_timeout <= 0:
            raise ValueError("cancel_timeout must be positive")
        if (handler is None) != (request_factory is None):
            raise ValueError("handler and request_factory must be provided together")
        if handler is None or request_factory is None:
            handler, request_factory = load_pipecat()
        self._handler = handler
        self._request_factory = request_factory
        using_default_pipeline = pipeline_runner is None
        self._pipeline_runner = pipeline_runner or _default_pipeline_runner
        # A stand-in pipeline has no recovery of its own unless it brings one.
        self._recovery_runner = recovery_runner or (
            _default_recovery_runner if using_default_pipeline else None
        )
        # One that reports nothing counts as built at its first turn, and commits.
        self._runner_reports_its_build = (
            using_default_pipeline or runner_reports_its_build
        )
        self._authority = authority or PromotesAtOnce()
        self._finalizer_drainer = finalizer_drainer or (
            _default_finalizer_drainer
            if using_default_pipeline
            else _noop_finalizer_drainer
        )
        self._cancel_timeout = cancel_timeout
        self._lock = _ObservedLock()
        # Peer retirement serializes ownership without blocking offer handling.
        self._pipeline_retirement_lock = asyncio.Lock()
        self._pipeline_task: asyncio.Task[None] | None = None
        self._pipeline_connection: Connection | None = None
        self._pipeline_target: SessionTarget | None = None
        self._pipeline_fence: _PipelineFence | None = None
        self._retiring_pipeline_connection: Connection | None = None
        self._soft_owner_left_connection: Connection | None = None
        self._soft_owner_left_timer: asyncio.Task[None] | None = None
        self._soft_owner_left_turn_ids: set[str] = set()
        self._soft_owner_left_releases: (
            tuple[Callable[[], None], Callable[[], None]] | None
        ) = None
        self._departures: dict[str, _DepartingPipeline] = {}
        #: Builds whose owner left while they were promoted: each departs at its
        #: commit, owing these turns, and never goes live (C2 T5d).
        self._departs_at_commit: dict[str, frozenset[str]] = {}
        self._building: dict[asyncio.Task[None], _BuiltPipeline] = {}
        # Committed, each waiting its turn to retire the live one and be installed.
        self._taking_over: dict[str, _BuiltPipeline] = {}
        # Peers nothing else will close, each with a job of its own (`_dispose_peer`).
        self._disposals: dict[str, asyncio.Task[None]] = {}
        self._delivery_tasks: set[_DeliveryTask] = set()
        # A peer whose offer has been answered but whose transport has not yet
        # connected. It is held here, not in `_pipeline_connection`, so a trickle
        # peer — which posts its offer immediately and gathers candidates
        # afterwards — is not mistaken for the live conversation until its
        # `pc.connection_state` says "connected". Preemption is therefore
        # deferred to ICE-connected by construction: an offer arriving does not
        # tear down the peer it would replace.
        self._pending: Connection | None = None
        self._pending_reaper: asyncio.Task[None] | None = None
        self._pending_retirements: dict[str, asyncio.Task[None]] = {}
        # Pipecat evicts a closed peer asynchronously; never revive its stale ID.
        self._retired_peer_ids: set[str] = set()
        # Set by the `connectionstatechange` handler when a pending peer's
        # transport reaches `connected`. `None` until a peer is held pending, so
        # a reaper that never registered the handler (or a peer gated on the
        # fallback poll) falls straight through to its wait-for-None branch.
        self._pending_connected: asyncio.Event | None = None
        # LRU bounds abandoned page identities while active tabs retain ordering.
        self._offer_sequences: OrderedDict[str, int] = OrderedDict()
        # The page that offered each peer, for the lifecycle seams keyed by page.
        self._offering_pages: WeakKeyDictionary[Connection, str] = WeakKeyDictionary()
        self._promotions: WeakKeyDictionary[Connection, Promotion] = WeakKeyDictionary()
        # The session target carried by the most recently registered pending
        # peer, so `_promote_pending` can install its pipeline without the
        # negotiate call still on the stack.
        self._last_target: SessionTarget | None = None
        # Pipelines that have been cancelled and are still unwinding. They are no
        # longer reachable — their peer is already closed — but they are owned
        # until they finish, so `close()` can still drain them and nothing is
        # left running after shutdown.
        self._draining: set[asyncio.Task[None]] = set()
        # Departure work a caller is awaiting; its failure reaches that caller.
        self._attended_departures: set[asyncio.Task[None]] = set()
        # Promotion generation. Per-pipeline fences decide whether side effects
        # may land; this counter only rejects a build superseded before install.
        self._epoch = 0
        self._closed = False
        # Set once whoever decides for this gateway is gone: no fence opens again.
        self._fenced_off = False

    async def negotiate(
        self,
        offer: WebRTCOffer,
        target: SessionTarget,
        ordering: OfferOrderingToken | None = None,
    ) -> WebRTCAnswer:
        """Negotiate an offer and atomically replace the current pipeline.

        Page ordering rejects a stale attempt before signaling can create or
        supersede a peer. Callers without a token retain arrival-order behavior.

        Records the finite outcome set success|conflict|invalid|unavailable
        — one owned boundary event, no SDP, no peer IDs.
        """
        import time as time_module

        from therapy.observability.logging import emit_event
        from therapy.observability.telemetry import record_metric

        # How long the server's half of negotiating took. AC-1 gives this leg a
        # hard 500ms budget and the browser measures it from outside, so when it
        # is blown the only number anyone has is the one the browser saw — which
        # says a slow answer happened and nothing about where the time went. A
        # boundary event that gates a latency budget and does not carry that
        # latency cannot be read back later, and this one had to be reconstructed
        # from neighbouring events once already. The two phase spans inside
        # `_negotiate_inner` are broad spans, and the isolated e2e servers write
        # `emit_event` output only, so they are not an answer here.
        started = time_module.monotonic()
        phases = _NegotiatePhases()

        # Somebody is sitting in front of a screen that says "connecting", and
        # answering the offer is not the end of it — ICE and DTLS still have to
        # complete, which is the part of this app least able to survive the
        # machine being busy. Nothing has been said into the conversation yet, so
        # no turn is owed an answer, so without this the housekeeping gate reads
        # the busiest moment in the app as its quietest and lets four
        # generations onto the one model server here. That is not a theory: it
        # is two conversations in one browser lane run that negotiated
        # successfully and still came up as "check your network".
        connecting_id = offer.pc_id or uuid4().hex
        attention.the_owner_is_connecting(connecting_id)
        outcome = "unavailable"
        try:
            answer = await self._negotiate_inner(offer, target, phases, ordering)
        except ConnectionConflict:
            outcome = "conflict"
            raise
        except InvalidOffer:
            outcome = "invalid"
            raise
        except _NoAnswer:
            outcome = "no_answer"
            raise VoiceUnavailable("Voice signaling produced no answer") from None
        except Exception:
            outcome = "unavailable"
            raise
        else:
            outcome = "success"
            return answer
        finally:
            if outcome != "success":
                # No conversation is coming up any more, so nothing should be
                # held back waiting for one. A refused offer that kept the note
                # would stop the app tidying up for the whole allowance, and the
                # offers most likely to be refused arrive when it is already
                # struggling. The successful case is left to be cleared by the
                # owner speaking, which is the proof the peer really came up.
                attention.the_owner_is_connected(connecting_id)
            record_metric(
                "therapy_voice_connections_total",
                1,
                {"outcome": outcome, "reason": "negotiate"},
            )
            emit_event(
                "voice.negotiate",
                component="voice",
                operation="negotiate",
                outcome="success" if outcome == "success" else "error",
                duration_ms=(time_module.monotonic() - started) * 1000,
                phase_ms=phases.as_field(),
                cpu_by_thread=phases.busy_threads(),
            )

    async def _negotiate_inner(
        self,
        offer: WebRTCOffer,
        target: SessionTarget,
        phases: _NegotiatePhases,
        ordering: OfferOrderingToken | None,
    ) -> WebRTCAnswer:
        import time as time_module

        from therapy.observability.logging import emit_event

        # A negotiate that queues behind the previous connection and one that
        # builds a pipeline slowly cost the browser the same thing and are fixed
        # in completely different places, so the total on `voice.negotiate` above
        # cannot be acted on without this split. The lock is held across the whole
        # of the replacement, which includes the outgoing pipeline letting go, so
        # the wait is real and belongs to the connection that pays it rather than
        # to the one that caused it.
        queued_at = time_module.monotonic()
        async with self._lock.held("negotiate_inner"):
            queued_ms = (time_module.monotonic() - queued_at) * 1000
            phases.queued_ms = queued_ms
            if queued_ms >= _NEGOTIATE_QUEUE_REPORT_MS:
                emit_event(
                    "voice.negotiate_queued",
                    severity=logging.WARNING,
                    component="voice",
                    operation="negotiate",
                    outcome="degraded",
                    duration_ms=queued_ms,
                )
            if self._closed:
                raise VoiceUnavailable("Voice runtime is shutting down")
            if offer.pc_id and (
                offer.pc_id in self._pending_retirements
                or offer.pc_id in self._retired_peer_ids
                or offer.pc_id in self._departures
                or (
                    self._retiring_pipeline_connection is not None
                    and offer.pc_id == self._retiring_pipeline_connection.pc_id
                )
            ):
                raise ConnectionConflict("WebRTC connection is closing or closed")
            if ordering is not None:
                highest = self._offer_sequences.get(ordering.client_id)
                if highest is not None and ordering.sequence < highest:
                    emit_event(
                        "voice.offer",
                        component="voice",
                        operation="offer",
                        outcome="stale_attempt",
                    )
                    raise ConnectionConflict(
                        "Offer belongs to an older connection attempt"
                    )
                self._offer_sequences[ordering.client_id] = ordering.sequence
                self._offer_sequences.move_to_end(ordering.client_id)
                if len(self._offer_sequences) > _OFFER_CLIENT_ORDER_CAPACITY:
                    self._offer_sequences.popitem(last=False)

            callback_failure: BaseException | None = None
            callback_connection: Connection | None = None

            async def start_pipeline(connection: object) -> None:
                nonlocal callback_failure, callback_connection
                callback_connection = cast(Connection, connection)
                # Trickle + deferred preemption: an answered offer is held PENDING
                # until its transport connects, rather than promoted at once.
                # Under non-trickle an offer only arrived after a relay had been
                # gathered, so preempting on arrival was safe by accident; a
                # trickle offer arrives immediately and says nothing about
                # reachability, so an offer may no longer displace a working
                # conversation. The callback returns and the offer is answered
                # promptly; promotion is driven from `_pending`'s transport state
                # in `_promote_pending`, armed below once the lock is released.
                # NOTE: this callback runs inline in the *same* task that already
                # holds `self._lock` (the vendor awaits it inside `_negotiate_inner`'s
                # guarded block). A nested `async with self._lock` here would
                # deadlock on asyncio's non-reentrant lock and negotiation would
                # never return, so the body runs under that outer lock directly —
                # which already serialises every `_pending` mutation below.
                if self._closed:
                    await self._disconnect_safely(callback_connection)
                    raise VoiceUnavailable("Voice runtime is shutting down")
                # A new offer supersedes a still-pending peer that never
                # connected: drop the orphan rather than leak its transport.
                if (
                    self._pending is not None
                    and self._pending is not callback_connection
                ):
                    await self._disconnect_safely(self._pending)
                    self._cancel_pending_reaper()
                    self._transition("supersede", "success")
                    # Its promoter goes with the reaper, and would have said so.
                    self._authority.peer_over(self._pending.pc_id)
                self._pending = callback_connection
                self._last_target = target
                if ordering is not None:
                    self._offering_pages[callback_connection] = ordering.client_id
                trace_id = offer_trace.get()
                if trace_id is not None:
                    from therapy.observability import dtls_events

                    dtls_events.observe_dtls_transports(
                        callback_connection.pc,
                        pc_id=callback_connection.pc_id,
                        trace_id=trace_id,
                    )
                _arm_control_plane(
                    callback_connection.pc,
                    pc_id=callback_connection.pc_id,
                    new_session=target.new_session,
                )
                # Drive promotion off aiortc's transport `connected` event instead
                # of a 200ms poll: the handler sets this event the moment the peer
                # connects, so `_promote_pending` waits on it with no loop wakeups.
                # The fallback poll (armed at t=1s) covers aiortc builds that do
                # not emit the event; the poll reads the same state.
                self._pending_connected = asyncio.Event()
                _arm_connect_event(
                    callback_connection.pc,
                    self._pending_connected,
                    asyncio.get_running_loop(),
                )
                self._transition("hold", "success")

            from therapy.observability.telemetry import broad_span

            request = self._request_factory(offer)
            signaling_at = time_module.monotonic()
            signaling_proc_cpu_at = time_module.process_time()
            # Clock reads only (~1 us per thread), so a slow phase can say whose
            # CPU it waited behind; the closing read is paid only when it is slow.
            phases.cpu_at_signaling = thread_cpu.python_threads()
            # Read on the loop thread, which is where this coroutine runs and
            # resumes: asyncio does not migrate a task between threads, so both
            # ends of this bracket are the same thread's clock. It deliberately
            # charges this window for OTHER tasks the loop ran while this one
            # awaited — that is still on-loop work stretching this negotiate,
            # which is exactly the mechanism the reading has to name.
            signaling_loop_cpu_at = time_module.thread_time()
            try:
                # The inner `finally` closes the phase before any handler below
                # runs. Those handlers await a teardown, and a teardown charged
                # to signaling would make the failure paths — the slow ones worth
                # reading — report a phase that is partly the cleanup after it.
                resume_counter: list[int] = [0]
                try:
                    # Stage children: signaling / start / map / abort.
                    with broad_span(
                        "voice.signaling", component="voice", operation="negotiate"
                    ):
                        raw_answer = cast(
                            "dict[str, object] | None",
                            await _await_counting_resumes(
                                self._handler.handle_web_request(
                                    request=request,
                                    webrtc_connection_callback=start_pipeline,
                                ),
                                resume_counter,
                            ),
                        )
                finally:
                    phases.signaling_ms = (
                        time_module.monotonic() - signaling_at
                    ) * 1000
                    phases.signaling_proc_cpu_ms = (
                        time_module.process_time() - signaling_proc_cpu_at
                    ) * 1000
                    phases.signaling_loop_cpu_ms = (
                        time_module.thread_time() - signaling_loop_cpu_at
                    ) * 1000
                    phases.signaling_foreign_loop_cpu_ms = max(
                        0.0,
                        phases.signaling_loop_cpu_ms - FOREIGN_LOOP_CPU_BASELINE_MS,
                    )
                    phases.signaling_resumes = resume_counter[0]
                    stamp_offer("signaling_complete")
            except HTTPException as exc:
                await self._abort_started_connection(callback_connection)
                if exc.status_code in {400, 409}:
                    raise ConnectionConflict(
                        "WebRTC offer conflicts with the active connection"
                    ) from exc
                if exc.status_code == 422:
                    raise InvalidOffer("Pipecat rejected the WebRTC offer") from exc
                raise VoiceUnavailable("Voice signaling request failed") from exc
            except Exception as exc:
                await self._abort_started_connection(callback_connection)
                logger.error(
                    "Pipecat signaling failed failure_type=%s", type(exc).__name__
                )
                raise VoiceUnavailable("Voice signaling request failed") from exc
            except asyncio.CancelledError:
                # A worker's deadline on this offer (R21): nothing else has this peer.
                await self._abort_started_connection(callback_connection)
                raise

            if callback_failure is not None:
                # Pipecat stores the connection in its map *after* the callback
                # returns. A callback-time disconnect therefore fires too early
                # to remove it; close the handler after it returns to clear the
                # unusable peer deterministically. The handler remains reusable.
                await self._clear_handler_connections_safely()
                logger.error(
                    "Pipecat pipeline startup failed failure_type=%s",
                    type(callback_failure).__name__,
                )
                raise VoiceUnavailable(
                    "Voice pipeline failed to start"
                ) from callback_failure
            if raw_answer is None:
                await self._abort_started_connection(callback_connection)
                raise _NoAnswer
            # The offer answered promptly and a peer is held pending. Promote it
            # from its own transport state — not from here, which still holds
            # the lock and answers the offer — so preemption stays deferred to
            # ICE-connected and the connect path never blocks on the pipeline.
            self._arm_pending_promoter()
            map_at = time_module.monotonic()
            try:
                try:
                    with broad_span(
                        "voice.map_answer", component="voice", operation="negotiate"
                    ):
                        answer = self._map_answer(raw_answer)
                    if offer.pc_id is not None and callback_connection is None:
                        if (
                            offer.pc_id in self._retired_peer_ids
                            or offer.pc_id in self._departures
                        ):
                            # Departure began while signaling was in flight.
                            raise ConnectionConflict(
                                "WebRTC connection is closing or closed"
                            )
                        current = self._pipeline_connection
                        if current is not None and offer.pc_id == current.pc_id:
                            self._establish_owner_return(target)
                    return answer
                finally:
                    phases.map_ms = (time_module.monotonic() - map_at) * 1000
            except VoiceUnavailable:
                await self._abort_started_connection(callback_connection)
                raise

    def fence_off(self) -> None:
        """From now on nothing any pipeline here does lands anywhere (C2 §3, Restart).

        At once, ahead of the close that ends them: whoever decided for these
        conversations is gone, so the live one, every build, takeover and departure,
        and any started or adopted later, may finish but not write, push or depart.
        """
        self._fenced_off = True
        fences = [
            self._pipeline_fence,
            *(built.fence for built in self._building.values()),
            *(built.fence for built in self._taking_over.values()),
            *(departure.fence for departure in self._departures.values()),
        ]
        for fence in fences:
            if fence is not None:
                fence.active = False

    async def close(self) -> None:
        """Idempotently reject new work and drain pipelines and peer connections."""
        async with self._lock.held("close"):
            if self._closed:
                return
            self._closed = True
            stop_failure: VoiceUnavailable | None = None
            # Snapshot by identity: cleanup unregisters a departure before shutdown
            # can join it, and its shared outcome must still reach `stop_failure`.
            departures = {id(d): d for d in self._departures.values()}
            for retirement in tuple(self._pending_retirements.values()):
                try:
                    await asyncio.shield(retirement)
                except VoiceUnavailable:
                    # The handler still owns failed peers and retries them below.
                    pass
            try:
                await self._retire_pipeline(cause="shutdown")
            except VoiceUnavailable as exc:
                stop_failure = exc
            departures.update({id(d): d for d in self._departures.values()})
            departure_tasks = [
                departure.work
                for departure in departures.values()
                if departure.work is not None
            ]
            for departure_task in departure_tasks:
                if not departure_task.done():
                    departure_task.cancel()
            if departure_tasks:
                done, pending_departures = await asyncio.wait(
                    departure_tasks, timeout=self._cancel_timeout
                )
                for completed in done:
                    self._consume_task(completed)
                if pending_departures:
                    stop_failure = VoiceUnavailable(
                        "Voice departure shutdown timed out"
                    )
            departures.update({id(d): d for d in self._departures.values()})
            for departure in departures.values():
                if departure.work is None or departure.work.done():
                    try:
                        await self._finish_departure(departure)
                    except VoiceUnavailable as exc:
                        stop_failure = stop_failure or exc
                    except Exception:
                        logger.exception("Voice departure cleanup failed")
                        stop_failure = stop_failure or VoiceUnavailable(
                            "Voice departure cleanup failed"
                        )
            starting_failure = await self._stop_all_that_is_still_starting()
            stop_failure = stop_failure or starting_failure
            delivery_tasks = set(self._delivery_tasks)
            for delivery_task in delivery_tasks:
                if not delivery_task.done():
                    delivery_task.cancel()
            if delivery_tasks:
                done, pending_deliveries = await asyncio.wait(
                    delivery_tasks, timeout=self._cancel_timeout
                )
                for completed in done:
                    self._consume_task(completed)
                if pending_deliveries:
                    stop_failure = VoiceUnavailable("Voice delivery shutdown timed out")
            # Pipelines detached by an earlier replacement are still ours. Shutdown
            # is not finished while one of them is still unwinding.
            drain_deadline = asyncio.get_running_loop().time() + self._cancel_timeout
            while self._draining:
                remaining = drain_deadline - asyncio.get_running_loop().time()
                if remaining <= 0:
                    stop_failure = VoiceUnavailable("Voice pipeline shutdown timed out")
                    break
                done, pending = await asyncio.wait(
                    set(self._draining), timeout=remaining
                )
                self._draining.difference_update(done)
                for completed in done:
                    self._consume_task(completed)
                if pending:
                    stop_failure = VoiceUnavailable("Voice pipeline shutdown timed out")
                    break
            try:
                await asyncio.wait_for(
                    self._handler.close(), timeout=self._cancel_timeout
                )
            except TimeoutError:
                logger.error("Pipecat request handler close timed out")
                stop_failure = VoiceUnavailable("Voice peer shutdown timed out")
            except Exception as exc:
                logger.error(
                    "Pipecat request handler close failed failure_type=%s",
                    type(exc).__name__,
                )
                stop_failure = VoiceUnavailable("Voice peer shutdown failed")

            task = self._pipeline_task
            if task is not None and not task.done():
                done, _ = await asyncio.wait({task}, timeout=self._cancel_timeout)
                if not done:
                    stop_failure = VoiceUnavailable("Voice pipeline shutdown timed out")
            if task is not None and task.done():
                self._consume_task(task)
            self._pipeline_task = None
            self._pipeline_connection = None
            self._pipeline_target = None
            self._pipeline_fence = None
            self._retiring_pipeline_connection = None
            self._clear_soft_owner_left()
            self._pending = None
            self._pending_connected = None
            self._pending_retirements.clear()
            self._retired_peer_ids.clear()
            self._cancel_pending_reaper()
            self._record_pipeline_active()
            self._transition("close", "success" if stop_failure is None else "error")
            if stop_failure is not None:
                raise stop_failure

    async def _stop_all_that_is_still_starting(self) -> VoiceUnavailable | None:
        """Shutdown's pass over builds, takeovers and disposals, until none is left.

        A loop because each await here gives a commit its chance to land, which
        turns a build into a takeover nobody has seen yet.
        """
        stop_failure: VoiceUnavailable | None = None
        while self._disposals or self._taking_over or self._building:
            # Done callbacks clear these; gather of done tasks never yields (3.12).
            await asyncio.sleep(0)
            takeovers = [
                built.takeover
                for built in self._taking_over.values()
                if built.takeover is not None
            ]
            for takeover in takeovers:
                takeover.cancel()
            await asyncio.gather(*takeovers, return_exceptions=True)
            disposals = tuple(self._disposals.values())
            if disposals:
                _, stuck = await asyncio.wait(disposals, timeout=self._cancel_timeout)
                for disposal in stuck:
                    disposal.cancel()
                if stuck:
                    await asyncio.wait(stuck, timeout=self._cancel_timeout)
                # The handler's close, later, reaches whatever these left open.
                self._disposals.clear()
            for built in tuple(self._building.values()):
                built.fence.active = False
                try:
                    await self._stop_pipeline(
                        await_unwind=False,
                        pipeline_task=built.task,
                        pipeline_connection=built.connection,
                    )
                except VoiceUnavailable as exc:
                    stop_failure = stop_failure or exc
                    # The failed peer close skipped the detached unwind; keep it.
                    if not built.task.done():
                        self._drain_in_background(built.task)
                finally:
                    self._building.pop(built.task, None)
        return stop_failure

    def lane_counts(self) -> LaneCounts:
        """What this gateway hosts now, for readiness (C2 H7).

        Read from the readiness thread without the lock: three single reads
        of loop-owned state, so a count may trail the loop by one step.
        """
        return LaneCounts(
            held=self._pipeline_connection is not None,
            attempts=(0 if self._pending is None else 1) + len(self._taking_over),
            departures=len(self._departures),
        )

    async def disconnect(
        self,
        peer_id: str | None,
        *,
        owner_left: bool = False,
        pending_turn_ids: tuple[str, ...] = (),
        wait_for_departure: bool = True,
        page: PageRef | None = None,
        account_id: str = DEFAULT_ACCOUNT_ID,
    ) -> bool:
        """Stop the matching peer; session finalization remains asynchronous.

        `owner_left` carries the hidden-page signal: deliver any answer that was
        in flight (or just finished) to the owner by background push BEFORE the
        peer is torn down, instead of silently cancelling it. Under owner_left
        the CURRENT LIVE pipeline is resolved (the client's local peer id can be
        null across a reconnect — VERIFICATION AC-8c run10), so the detached-
        answer check runs on the live pipeline even when the peer that closed is
        a superseded one (whose `answers_finished` would never bump). The detach
        runs via the hook the live pipeline registers on its connection — the
        exact same logic the real client peer-close path uses.

        In one process there is one page's conversation to resolve, so an owner-left
        ignores `page` (C2 LD2); a plain hang-up from another page than the peer's
        own ends nothing (C2 §7 item 2).
        """
        del account_id  # main resolved the peer under the caller's account
        from therapy.observability.logging import emit_event

        pending_retirement: asyncio.Task[None] | None = None
        unique_pending_turn_ids = frozenset(pending_turn_ids)
        async with self._lock.held("disconnect"):
            if not owner_left and peer_id:
                pending_retirement = self._pending_retirements.get(peer_id)
            if pending_retirement is not None:
                connection = None
            elif owner_left:
                # Owner-left is scoped to the live conversation; ignore a stale
                # pc_id and operate on the current pipeline unconditionally.
                connection = (
                    self._pipeline_connection or self._retiring_pipeline_connection
                )
            elif peer_id:
                connection = self._resolve_peer(peer_id)
                offered_by = (
                    None if connection is None else self._offering_pages.get(connection)
                )
                if page is not None and offered_by not in (None, page.client_id):
                    connection = None
            else:
                connection = None
            if self._closed or (connection is None and pending_retirement is None):
                self._transition("disconnect", "stale")
                if owner_left:
                    emit_event(
                        "voice.owner_left",
                        component="voice",
                        operation="disconnect",
                        outcome="explicit_signal_no_peer",
                    )
                return False
            if pending_retirement is not None:
                pass
            elif not owner_left and connection is self._pending:
                assert connection is not None
                self._cancel_pending_reaper()
                self._pending = None
                self._pending_connected = None
                pending_retirement = self._start_pending_retirement(connection)
            deliver_owner_left: Callable[[], Awaitable[None]] | None = None
            if pending_retirement is None and owner_left and unique_pending_turn_ids:
                assert connection is not None
                self._soften(connection, unique_pending_turn_ids)
                return True
            if pending_retirement is None and connection is not None:
                soft_owner_left = self._soft_owner_left_connection is connection
                if owner_left or soft_owner_left:
                    from therapy.integrations.pipecat.pipeline import owner_left_deliver

                    deliver_owner_left = owner_left_deliver(connection)
                if owner_left:
                    emit_event(
                        "voice.owner_left",
                        component="voice",
                        operation="disconnect",
                        outcome="explicit_signal_detach_start"
                        if deliver_owner_left is not None
                        else "explicit_signal_no_deliver_hook",
                    )
        if pending_retirement is not None:
            await asyncio.shield(pending_retirement)
            self._transition("disconnect", "success")
            return True
        assert connection is not None
        # A committed peer is live, or about to be: it goes the ordinary way (T5b).
        taking_over = self._taking_over.get(connection.pc_id)
        if taking_over is not None and taking_over.takeover is not None:
            await asyncio.shield(taking_over.takeover)
        retired = await self._retire_pipeline(
            cause="owner_left" if owner_left else "disconnect",
            expected_connection=connection,
            before_stop=deliver_owner_left,
            wait_for_departure=wait_for_departure,
            named_turn_ids=unique_pending_turn_ids,
        )
        if not retired:
            self._transition("disconnect", "stale")
            return True
        self._transition("disconnect", "success")
        return True

    async def recover(
        self,
        job_id: str,
        session_id: str,
        account_id: str = DEFAULT_ACCOUNT_ID,
        *,
        data_dir: Path | None = None,
    ) -> None:
        """C3 Part 5: finish one session's accepted work with nobody attending it.

        Its own pipeline, over no peer (`HeadlessEndpoint`), run as a departure from
        its first moment: fenced like every pipeline here, drained at shutdown, and
        over once it has taken up and landed what it could claim of the session's
        work or let go of work whose phase expired. Reports `peer_over` at its end;
        returns once it has started.
        """
        from therapy.integrations.pipecat.headless import HeadlessEndpoint
        from therapy.integrations.pipecat.pipeline import (
            claim_pipeline_departure,
            pending_turn_admission_budget_s,
        )
        from therapy.memory.store import VOICE_INTAKE_CLAIM_LEASE_S
        from therapy.voice.recovery_policy import recovery_placement_budget_s

        runner = self._recovery_runner
        if self._closed or runner is None or job_id in self._departures:
            raise VoiceUnavailable("This gateway cannot take a recovery job")
        connection = HeadlessEndpoint(job_id)
        target = SessionTarget(
            session_id=session_id,
            new_session=False,
            account_id=account_id,
            data_dir=data_dir,
        )
        promotion = self._authority.promotion_for(job_id)
        fence = _PipelineFence(active=not self._fenced_off)
        with fenced_session(lambda: fence.active), promoting(promotion):
            task = asyncio.create_task(
                runner(connection, target), name=f"therapy-pipecat-recovery-{job_id}"
            )
        departure = _DepartingPipeline(
            pipeline_task=task,
            connection=connection,
            target=target,
            fence=fence,
            pending_turn_ids=set(),
            session_id=target.session_id,
            release_ownership=claim_pipeline_departure(connection),
        )
        self._departures[job_id] = departure
        handoff_s = pending_turn_admission_budget_s()
        # Placement and the initial bounded store operation precede live phase evidence.
        startup_by = (asyncio.get_running_loop().time()
                      + recovery_placement_budget_s(VOICE_INTAKE_CLAIM_LEASE_S) + handoff_s)

        async def until_it_ends() -> None:
            reason = await self._watch_headless_recovery(
                task, connection, startup_by=startup_by, handoff_s=handoff_s,
            )
            if reason is not None:
                from therapy.observability.logging import emit_event

                emit_event(
                    "voice.recovery", severity=logging.WARNING, component="voice",
                    operation="end", outcome="retired", reason=reason,
                    pc_id=job_id, session_id=session_id, owned_failure=True,
                )
                # Release the slot before runner unwind, even if unwind will never return.
                await self._finish_departure(departure)

        work = asyncio.create_task(
            self._run_departure(departure, until_it_ends),
            name=f"therapy-pipecat-recovery-work-{job_id}",
        )
        departure.work = work
        work.add_done_callback(
            lambda finished, owned=departure: self._departure_work_finished(
                owned, finished
            )
        )
        self._record_pipeline_active()

    @staticmethod
    async def _watch_headless_recovery(
        runner: asyncio.Task[None], endpoint: "HeadlessEndpoint", *,
        startup_by: float, handoff_s: float,
    ) -> Literal["startup_deadline", "phase_deadline", "claim_fenced"] | None:
        """Watch startup, owned work and handoffs independently of the runner."""
        from therapy.voice.workers.recovery import SWEEP_EVERY_S

        loop = asyncio.get_running_loop()
        signal = asyncio.create_task(endpoint.wait_for_retirement())
        durable_fences = asyncio.create_task(endpoint.monitor_claim_fences(SWEEP_EVERY_S))
        idle_until: float | None = None
        try:
            while not runner.done():
                if endpoint.retirement_reason is not None:
                    return endpoint.retirement_reason
                ready_at = endpoint.recovery_started_at
                if ready_at is not None and ready_at >= startup_by:
                    return "startup_deadline"
                phase = endpoint.recovery_phase()
                now = loop.time()
                if phase == "phase_expired":
                    return "phase_deadline"
                if phase == "working":
                    idle_until = None
                    wait_s = SWEEP_EVERY_S
                elif phase is None:
                    if now >= startup_by:
                        return "startup_deadline"
                    wait_s = min(SWEEP_EVERY_S, startup_by - now)
                else:
                    if idle_until is None:
                        idle_until = now + handoff_s
                    if now >= idle_until:
                        return "phase_deadline"
                    wait_s = min(SWEEP_EVERY_S, idle_until - now)
                await asyncio.wait((runner, signal), timeout=wait_s, return_when=asyncio.FIRST_COMPLETED)
            await runner
            return None
        finally:
            signal.cancel()
            durable_fences.cancel()
            await asyncio.gather(signal, durable_fences, return_exceptions=True)

    def holds_departure(self, peer_id: str) -> bool:
        """Whether this peer is finishing accepted work (T8), its end still to come."""
        return peer_id in self._departures

    def owed_turns(self, peer_id: str) -> "OwedTurns":
        """What this peer's pipeline still owes, whatever it has reached here."""
        from therapy.integrations.pipecat.pipeline import OwedTurns, owed_turns

        connection = self._held_connection(peer_id)
        if connection is None:
            return OwedTurns(frozenset(), frozenset())
        return owed_turns(connection)

    def seen_turns(self, peer_id: str | None = None) -> frozenset[str]:
        """Turns whose end reached this peer's pipeline; with no peer, any pipeline's."""
        from therapy.integrations.pipecat.pipeline import seen_turns

        if peer_id is not None:
            connection = self._held_connection(peer_id)
            return frozenset() if connection is None else seen_turns(connection)
        seen: frozenset[str] = frozenset()
        for connection in self._held_connections():
            seen |= seen_turns(connection)
        return seen

    def took_session(self, peer_id: str) -> bool:
        """Whether this peer committed: live, or waiting for the live slot (T5b)."""
        live = self._pipeline_connection
        return (live is not None and live.pc_id == peer_id) or (
            peer_id in self._taking_over
        )

    def depart_at_commit(self, peer_id: str, turn_ids: AbstractSet[str]) -> None:
        """T5d, decided before the commit: at it, this build departs owing `turn_ids`."""
        self._departs_at_commit[peer_id] = frozenset(turn_ids)

    async def owner_left(
        self, peer_id: str, turn_ids: AbstractSet[str]
    ) -> OwnerLeftOutcome:
        """T8, T9 and C2 §5.3's merge, for this peer whatever it has reached here.

        `turn_ids` are the named turns that are this peer's to await (`routed`). A
        live peer told of some goes soft (T9), and of none departs (T8); a soft one
        told of none departs; a departing one awaits them too. A peer that committed
        and still waits to take the live slot is the live one once it does, so its
        takeover is awaited before anything is decided.
        """
        from therapy.integrations.pipecat.pipeline import (
            freeze_departure_work,
            owner_left_deliver,
        )
        from therapy.observability.logging import emit_event

        taking_over = self._taking_over.get(peer_id)
        if taking_over is not None and taking_over.takeover is not None:
            # Not shielded: a withdrawn takeover ends this wait, it is not raised.
            await asyncio.wait({taking_over.takeover})
        async with self._lock.held("owner_left"):
            departure = self._departures.get(peer_id)
            if departure is not None and not self._closed:
                departure.pending_turn_ids |= turn_ids
                freeze_departure_work(departure.connection, turn_ids)
                emit_event(
                    "voice.owner_left",
                    component="voice",
                    operation="disconnect",
                    outcome="merged",
                    count=len(turn_ids),
                    pc_id=peer_id,
                )
                return "merged"
            live = self._pipeline_connection
            if self._closed or live is None or live.pc_id != peer_id:
                self._transition("disconnect", "stale")
                emit_event(
                    "voice.owner_left",
                    component="voice",
                    operation="disconnect",
                    outcome="explicit_signal_no_peer",
                    pc_id=peer_id,
                )
                return "stopped"
            if turn_ids:
                self._soften(live, frozenset(turn_ids))
                return "soft"
            deliver = owner_left_deliver(live)
            emit_event(
                "voice.owner_left",
                component="voice",
                operation="disconnect",
                outcome="explicit_signal_detach_start"
                if deliver is not None
                else "explicit_signal_no_deliver_hook",
                pc_id=peer_id,
            )
        retired = await self._retire_pipeline(
            cause="owner_left",
            expected_connection=live,
            before_stop=deliver,
            wait_for_departure=False,
        )
        self._transition("disconnect", "success" if retired else "stale")
        return "departing" if peer_id in self._departures else "stopped"

    async def depart_committed(
        self, peer_id: str, turn_ids: AbstractSet[str]
    ) -> OwnerLeftOutcome:
        """T5d, told after the commit: its owner left while it was promoted.

        So it never serves them: owing `turn_ids` it departs awaiting them, and
        owing none it stops. A takeover still waiting for the live slot is withdrawn
        first: main retires nobody for this peer, so that wait may never end.
        """
        async with self._lock.held("depart_committed"):
            taking_over = self._taking_over.get(peer_id)
            takeover = None if taking_over is None else taking_over.takeover
        if takeover is not None and not takeover.done():
            takeover.cancel()
            await asyncio.wait({takeover})
        async with self._lock.held("depart_committed_2"):
            built = next(
                (b for b in self._building.values() if b.connection.pc_id == peer_id),
                None,
            )
            if built is not None and self._pipeline_connection is not built.connection:
                del self._building[built.task]
                if turn_ids:
                    self._start_departure(
                        task=built.task,
                        connection=built.connection,
                        target=built.target,
                        fence=built.fence,
                        pending_turn_ids=turn_ids,
                        deliver=None,
                    )
                    return "departing"
                built.fence.active = False
                self._retired_peer_ids.add(peer_id)
            live = self._pipeline_connection
        if built is not None and live is not built.connection:
            await self._stop_pipeline(
                await_unwind=False,
                pipeline_task=built.task,
                pipeline_connection=built.connection,
            )
            return "stopped"
        if live is None or live.pc_id != peer_id:
            return "departing" if peer_id in self._departures else "stopped"
        await self._retire_pipeline(
            cause="owner_left",
            expected_connection=live,
            wait_for_departure=False,
            decided_owed=frozenset(turn_ids),
        )
        return "departing" if peer_id in self._departures else "stopped"

    def reset_delivery(self, peer_id: str) -> None:
        """T11: this peer's owner stayed, on main's word (`_establish_owner_return`)."""
        from therapy.integrations.pipecat.pipeline import reset_owner_left_delivery

        connection = self._resolve_peer(peer_id)
        if connection is not None:
            self._retain_delivery_task(reset_owner_left_delivery(connection))
            self._clear_soft_owner_left(connection)

    def is_soft_left(self, peer_id: str) -> bool:
        """Whether this peer's owner left with turns still to arrive (T9)."""
        soft = self._soft_owner_left_connection
        return soft is not None and soft.pc_id == peer_id

    async def retire_peer(
        self,
        peer_id: str,
        *,
        cause: RetirementCause,
        named_turn_ids: frozenset[str] = frozenset(),
        replaced_by_pc_id: str | None = None,
    ) -> None:
        """Retire this committed peer on someone else's word (T7, T8, T10).

        What `disconnect` does for a peer it resolves, for whichever peer main
        names and with main's cause. `holds_departure` says how it ended.
        """
        async with self._lock.held("retire_peer"):
            connection = self._resolve_peer(peer_id)
            if connection is None or self._closed:
                return
            deliver: Callable[[], Awaitable[None]] | None = None
            if self._soft_owner_left_connection is connection:
                from therapy.integrations.pipecat.pipeline import owner_left_deliver

                deliver = owner_left_deliver(connection)
        taking_over = self._taking_over.get(peer_id)
        if taking_over is not None and taking_over.takeover is not None:
            await asyncio.shield(taking_over.takeover)
        retired = await self._retire_pipeline(
            cause=cause,
            replaced_by_pc_id=replaced_by_pc_id,
            expected_connection=connection,
            before_stop=deliver,
            wait_for_departure=False,
            named_turn_ids=named_turn_ids,
        )
        self._transition("retire", "success" if retired else "stale")

    async def stop_peer(self, peer_id: str) -> None:
        """End this peer, whatever it has reached: T3, T6, or R2's crossed commit.

        An attempt's pipeline has started nothing, so it owes nothing. One that
        took the session and has not been installed may be waiting for a slot that
        is staying (R2), so it is stopped where it stands, and not waited for.
        A peer that will not close is the disposal job's: this attempt is over
        regardless, and main is waiting to hear it (R21).
        """
        connection = self._resolve_peer(peer_id)
        try:
            await self._stop_peer(peer_id)
        except VoiceUnavailable:
            if connection is not None:
                self._dispose_peer(connection)

    async def _stop_peer(self, peer_id: str) -> None:
        self._departs_at_commit.pop(peer_id, None)
        taking_over = self._taking_over.get(peer_id)
        if taking_over is None:
            await self.disconnect(peer_id, wait_for_departure=False)
            return
        takeover = taking_over.takeover
        if takeover is not None:
            takeover.cancel()
            await asyncio.wait({takeover})
        built = self._building.pop(taking_over.task, None)
        if built is not None:
            built.fence.active = False
            await self._stop_pipeline(
                await_unwind=False,
                pipeline_task=built.task,
                pipeline_connection=built.connection,
            )
        self._retired_peer_ids.add(peer_id)

    def cancel_build(self, peer_id: str) -> None:
        """End this peer's build, whatever it is waiting on (T6, R21).

        `Promotion.cancel` reaches only a start that has built. No await: the build
        reports its own end, once its teardown has run.
        """
        for built in self._building.values():
            if built.connection.pc_id == peer_id:
                built.fence.active = False
                built.task.cancel()

    def show_landing(self, peer_id: str, message: Mapping[str, object]) -> bool:
        """Tell this peer's page an answer landed, for it to show and ack (C2 §5.4)."""
        from therapy.integrations.pipecat.pipeline import show_landing

        connection = self._resolve_peer(peer_id)
        return connection is not None and show_landing(connection, message)

    def wake_intake(self, peer_id: str) -> bool:
        """Wake the scheduler of this peer's session, for a turn admitted elsewhere."""
        from therapy.integrations.pipecat.pipeline import (
            pipeline_session_id,
            wake_voice_intake_owner,
        )

        departing = self._departures.get(peer_id)
        connection = (
            self._resolve_peer(peer_id) if departing is None else departing.connection
        )
        session_id = None if connection is None else pipeline_session_id(connection)
        return session_id is not None and wake_voice_intake_owner(session_id)

    async def drain_finalizers(self, timeout: float) -> None:
        """Wait, bounded, for the finalizers this process's conversations started."""
        await self._finalizer_drainer(timeout)

    def _soften(self, connection: Connection, turn_ids: AbstractSet[str]) -> None:
        """T9: the owner left with turns still to arrive; one already soft takes these too.

        Under the lock.
        """
        from therapy.observability.logging import emit_event

        if self._soft_owner_left_connection is not connection:
            self._clear_soft_owner_left()
            from therapy.integrations.pipecat.pipeline import (
                claim_pipeline_departure,
                register_soft_owner_left_peer_close,
            )

            self._soft_owner_left_connection = connection
            release_peer_close = register_soft_owner_left_peer_close(
                connection,
                partial(self._soft_owner_left_peer_closed, connection),
            )
            release_ownership = claim_pipeline_departure(connection)
            self._soft_owner_left_releases = (release_peer_close, release_ownership)
            if not self._authority.times_soft_left:
                self._soft_owner_left_timer = asyncio.create_task(
                    self._soft_owner_left_fallback(connection),
                    name="therapy-soft-owner-left-fallback",
                )
        self._soft_owner_left_turn_ids |= turn_ids
        emit_event(
            "voice.owner_left",
            component="voice",
            operation="disconnect",
            outcome="soft_pending_turns",
            count=len(turn_ids),
        )
        self._transition("disconnect", "success")

    def _held_connection(self, peer_id: str) -> Connection | None:
        """This peer's connection, whatever it has reached here, building to departing."""
        resolved = self._resolve_peer(peer_id)
        if resolved is not None:
            return resolved
        departure = self._departures.get(peer_id)
        if departure is not None:
            return departure.connection
        return next(
            (
                b.connection
                for b in self._building.values()
                if b.connection.pc_id == peer_id
            ),
            None,
        )

    def _held_connections(self) -> list[Connection]:
        """Every connection this gateway holds, whatever each has reached."""
        held: dict[str, Connection] = {}
        for connection in (self._pipeline_connection, self._pending):
            if connection is not None:
                held[connection.pc_id] = connection
        for built in (*self._building.values(), *self._taking_over.values()):
            held[built.connection.pc_id] = built.connection
        for departure in self._departures.values():
            held[departure.connection.pc_id] = departure.connection
        return list(held.values())

    async def _soft_owner_left_fallback(self, connection: Connection) -> None:
        """Retire the same departed pipeline if a frozen client never follows up."""
        try:
            await asyncio.sleep(_SOFT_OWNER_LEFT_FALLBACK_S)
        except asyncio.CancelledError:
            return
        async with self._lock.held("soft_owner_left_fallback"):
            if (
                self._closed
                or self._soft_owner_left_connection is not connection
                or self._pipeline_connection is not connection
            ):
                self._clear_soft_owner_left(connection)
                return
            from therapy.integrations.pipecat.pipeline import owner_left_deliver
            from therapy.observability.logging import emit_event

            deliver_owner_left = owner_left_deliver(connection)
            emit_event(
                "voice.owner_left",
                component="voice",
                operation="disconnect",
                outcome="explicit_signal_detach_start"
                if deliver_owner_left is not None
                else "explicit_signal_no_deliver_hook",
            )
        retired = await self._retire_pipeline(
            cause="soft_timeout",
            expected_connection=connection,
            before_stop=deliver_owner_left,
        )
        self._transition("disconnect", "success" if retired else "stale")

    async def _soft_owner_left_peer_closed(self, connection: Connection) -> bool:
        """Immediately promote a current soft state into its owned departure."""
        async with self._lock.held("soft_owner_left_peer_closed"):
            if (
                self._closed
                or self._soft_owner_left_connection is not connection
                or self._pipeline_connection is not connection
            ):
                return False
            retired = await self._retire_pipeline(
                cause="peer_closed",
                expected_connection=connection,
                wait_for_departure=False,
            )
            self._transition("disconnect", "success" if retired else "stale")
            return retired

    def _clear_soft_owner_left(self, connection: Connection | None = None) -> bool:
        """Cancel and forget a soft owner-left state, optionally identity-fenced."""
        current = self._soft_owner_left_connection
        if current is None or (connection is not None and current is not connection):
            return False
        timer = self._soft_owner_left_timer
        self._soft_owner_left_connection = None
        self._soft_owner_left_timer = None
        self._soft_owner_left_turn_ids = set()
        releases = self._soft_owner_left_releases
        self._soft_owner_left_releases = None
        if releases is not None:
            for release in releases:
                release()
        if (
            timer is not None
            and timer is not asyncio.current_task()
            and not timer.done()
        ):
            timer.cancel()
        return True

    def _establish_owner_return(self, target: SessionTarget) -> bool:
        """Clear a departure the same peer has come back to (T11).

        A fresh peer's return moves no work: the old conversation finishes and
        lands its answer, which main shows the return (C2 §5.4, R34).
        """
        connection = self._pipeline_connection
        current_target = self._pipeline_target
        if target.session_id is None or connection is None or current_target is None:
            return False
        from therapy.integrations.pipecat.pipeline import (
            pipeline_session_id,
            reset_owner_left_delivery,
        )

        resolved = pipeline_session_id(connection) or current_target.session_id
        if (
            resolved != target.session_id
            or _peer_connection_state(connection.pc) != "connected"
        ):
            return False
        self._retain_delivery_task(reset_owner_left_delivery(connection))
        self._clear_soft_owner_left(connection)
        return True

    def _retain_delivery_task(self, task: _DeliveryTask | None) -> None:
        """Keep a cancelled delivery owned until its coroutine has unwound."""
        if task is None or task.done():
            return
        self._delivery_tasks.add(task)
        task.add_done_callback(self._delivery_tasks.discard)

    def _start_pending_retirement(self, connection: Connection) -> asyncio.Task[None]:
        """Close one pending peer without holding the signaling lock."""
        existing = self._pending_retirements.get(connection.pc_id)
        if existing is not None:
            return existing
        task = asyncio.create_task(
            self._disconnect_explicit_peer(connection),
            name="therapy-pipecat-pending-retirement",
        )
        self._pending_retirements[connection.pc_id] = task
        task.add_done_callback(
            partial(self._finish_pending_retirement, connection.pc_id)
        )
        return task

    def _finish_pending_retirement(
        self, peer_id: str, task: asyncio.Task[None]
    ) -> None:
        """Fence a retired ID or retain a failed cleanup for shutdown retry."""
        if task.cancelled():
            return
        failure = task.exception()
        if failure is not None:
            logger.error(
                "Pending voice peer retirement failed failure_type=%s",
                type(failure).__name__,
            )
            return
        if self._pending_retirements.get(peer_id) is task:
            self._retired_peer_ids.add(peer_id)
            del self._pending_retirements[peer_id]

    async def add_ice_candidate(
        self,
        peer_id: str,
        candidate: WebRTCIceCandidate,
        *,
        account_id: str = DEFAULT_ACCOUNT_ID,
    ) -> bool:
        """Attach one trickled candidate to the matching peer.

        Resolved against both the live pipeline and the pending peer, because
        under trickle a candidate for a fresh offer can arrive before promotion.
        A candidate that names a peer we have replaced belongs to a connection
        nobody is using; reporting `False` (rather than an error) is what lets
        the client keep posting candidates through a supersession without either
        end treating the race as a fault. A peer whose aiortc transport has
        already reached a terminal state (closed/failed/disconnected) cannot
        accept a candidate: posting one re-enters aiortc's state machine and
        raises `InvalidStateError`, which is what dropped working connections
        mid-utterance under deferred preemption. Such a candidate is stale and
        is reported as not-applied rather than faulting.
        """
        del account_id  # main resolved the peer under the caller's account
        if not peer_id:
            raise ValueError("peer_id must not be empty")
        parsed = _parsed_candidate(candidate)
        async with self._lock.held("add_ice_candidate"):
            connection = self._resolve_peer(peer_id)
            if self._closed or connection is None:
                return False
            if _peer_is_terminated(connection):
                return False
        try:
            await connection.add_ice_candidate(parsed)
        except InvalidStateError:
            # Peer transitioned to a terminal state in the window since
            # resolution. The candidate cannot be applied; the client will
            # reconnect rather than treat this as a server fault.
            logger.debug(
                "Skipped ICE candidate for terminal peer pc_id=%s", peer_id
            )
            return False
        return not _peer_is_terminated(connection)

    def _resolve_peer(self, peer_id: str) -> Connection | None:
        """Find the live or pending peer carrying `peer_id`, if still current.

        Candidate/post races are expected: a candidate for a superseded offer
        must resolve to nothing rather than to the conversation that replaced it.
        """
        live = self._pipeline_connection
        if live is not None and live.pc_id == peer_id:
            return live
        pending = self._pending
        if pending is not None and pending.pc_id == peer_id:
            return pending
        taking_over = self._taking_over.get(peer_id)
        return None if taking_over is None else taking_over.connection

    @staticmethod
    def _transition(transition: str, outcome: str) -> None:
        """Bounded pipeline-lifecycle evidence: finite transition
        and outcome enums only, plus the active-pipeline count.

        The metric is invisible in any e2e run (`server.log` carries
        `emit_event` only), so the same bounded enum is emitted as an owned
        event — this is the log that answers "was the peer promoted, reaped,
        or superseded?" without which a connect race cannot be attributed.
        """
        from therapy.observability.logging import emit_event
        from therapy.observability.telemetry import record_metric

        record_metric(
            "therapy_voice_pipeline_transitions_total",
            1,
            {"transition": transition, "outcome": outcome},
        )
        emit_event(
            "voice.peer_transition",
            component="voice",
            operation=transition,
            outcome=outcome,
        )

    def _record_pipeline_active(self) -> None:
        from therapy.observability.telemetry import record_metric

        record_metric(
            "therapy_voice_pipeline_active",
            (1 if self._pipeline_task is not None else 0) + len(self._departures),
        )

    async def _build_pipeline_unlocked(
        self, connection: Connection, target: SessionTarget, epoch: int
    ) -> "_BuiltPipeline":
        """Build a replacement pipeline WITHOUT holding `self._lock`.

        Unlocked because the synchronous setup and first await happen on this
        loop, and a concurrent offer would otherwise block in `_negotiate_inner`
        for the whole build
        (the 2792ms in-loop serialization P0-a removes). The pipeline receives
        its own lifetime fence from its first line; `epoch` only protects install.

        Nothing here touches the live pipeline: this one starts beside it, and
        that one goes only once this one has committed (C2 I7). Returns built,
        as the runner reports it, or raises `VoiceUnavailable`.
        """
        from therapy.observability.telemetry import broad_span

        promotion = self._promotions[connection]
        with broad_span("voice.start", component="voice", operation="start"):
            if self._seam_fails_promotion(connection, target):
                self._transition("replace", "startup_failed")
                raise VoiceUnavailable("Voice pipeline failed during startup")
            self._epoch = epoch
            fence = _PipelineFence(active=not self._fenced_off)
            with fenced_session(lambda fence=fence: fence.active), promoting(promotion):
                task = asyncio.create_task(
                    self._pipeline_runner(connection, target),
                    name="therapy-pipecat-pipeline",
                )
            task.add_done_callback(promotion.pipeline_ended)
            task.add_done_callback(partial(self._pipeline_over, connection))
            built = _BuiltPipeline(
                task=task,
                connection=connection,
                target=target,
                fence=fence,
            )
            self._building[task] = built
            promotion.watch(
                partial(_peer_is_terminated, connection),
                partial(self._begin_takeover, built),
            )

        # Give synchronous setup and its first await one loop turn. This catches
        # missing provider configuration and model initialization failures before
        # the caller installs a live pipeline.
        await asyncio.sleep(0)
        if self._runner_reports_its_build and not task.done():
            await self._until_built(built, promotion)
        if task.done():
            self._raise_startup_failure(built)
        return built

    async def _until_built(self, built: "_BuiltPipeline", promotion: Promotion) -> None:
        """Wait out the build, for as long as the PROMOTING budget (C2 §3, T6)."""
        budget = None if self._authority.times_promotions else _PENDING_PEER_BUDGET_S
        try:
            async with asyncio.timeout(budget):
                await promotion.until_built()
        except TimeoutError:
            self._building.pop(built.task, None)
            built.fence.active = False
            built.task.cancel()
            self._drain_in_background(built.task)
            self._transition("replace", "startup_failed")
            raise VoiceUnavailable("Voice pipeline did not build in time") from None

    def _pipeline_over(self, connection: Connection, _task: asyncio.Task[None]) -> None:
        """A pipeline ended; a departure or a takeover still ends the peer's own way."""
        peer_id = connection.pc_id
        self._departs_at_commit.pop(peer_id, None)
        if peer_id not in self._departures and peer_id not in self._taking_over:
            self._authority.peer_over(peer_id)

    def _raise_startup_failure(self, built: "_BuiltPipeline") -> NoReturn:
        """Forget a pipeline that ended before it was installed, and say so."""
        self._building.pop(built.task, None)
        built.fence.active = False
        failure = self._consume_task(built.task)
        self._transition("replace", "startup_failed")
        if failure is None:
            raise VoiceUnavailable("Voice pipeline stopped during startup")
        raise VoiceUnavailable("Voice pipeline failed during startup") from failure

    async def _commit_built_pipeline(self, built: "_BuiltPipeline", epoch: int) -> None:
        """T5a-T5b up to the outcome, with the live pipeline still untouched (R1).

        A start that cannot commit ends, which is how this learns of it, and only
        once its teardown has waited out the transaction (`commit_landed`). One
        whose peer has gone is not committed at all: it would replace A with nobody.
        """
        promotion = self._promotions[built.connection]
        async with self._lock.held("promote_pending_commit"):
            current = self._pending is built.connection and epoch == self._epoch
            if not current or promotion.given_up:
                promotion.cancel()
                if not self._runner_reports_its_build:
                    built.task.cancel()
            elif self._runner_reports_its_build:
                self._authority.decide(promotion)
            else:
                # Only a test's fake with no `run_bot` gets here: the default runner
                # reports its build, and anything wrapping `run_bot` must say it does.
                promotion.committed()
        await promotion.until_settled()
        if promotion.failure is not None:
            self._raise_startup_failure(built)

    def _begin_takeover(self, built: "_BuiltPipeline") -> None:
        """B has the session: T5b's one transition starts here, with no await.

        Out of `_pending` and `_building`, so nothing that ends an attempt reaches
        it, and on a task of its own, so cancelling the promoter does not either.
        A committed before it goes first: they retire one another in commit order.
        """
        previous = next(reversed(self._taking_over.values()), None)
        if self._pending is built.connection:
            self._pending = None
            self._pending_connected = None
        self._building.pop(built.task, None)
        owed = self._departs_at_commit.pop(built.connection.pc_id, None)
        if owed is not None:
            # T5d: its owner left while it was promoted, so it departs from here,
            # beside whoever is live, and never takes the live slot.
            self._start_departure(
                task=built.task,
                connection=built.connection,
                target=built.target,
                fence=built.fence,
                pending_turn_ids=owed,
                deliver=None,
            )
            return
        self._taking_over[built.connection.pc_id] = built
        built.takeover = asyncio.create_task(
            self._take_over(built, previous),
            name=f"therapy-pipecat-takeover-{built.connection.pc_id}",
        )
        built.takeover.add_done_callback(partial(self._takeover_ended, built))

    def _takeover_ended(
        self, built: "_BuiltPipeline", takeover: asyncio.Task[None]
    ) -> None:
        """A callback, since a takeover cancelled before its first step runs nothing."""
        self._taking_over.pop(built.connection.pc_id, None)
        if takeover.cancelled():
            # Whoever cancels one stops what is in `_building`.
            self._building[built.task] = built
        else:
            self._consume_task(takeover)
            if built.task.done():
                self._authority.peer_over(built.connection.pc_id)

    async def _take_over(
        self, built: "_BuiltPipeline", previous: "_BuiltPipeline | None"
    ) -> None:
        """Retire whoever is live, as the authority has it, and install `built`."""
        connection = built.connection
        if previous is not None and previous.takeover is not None:
            await asyncio.wait({previous.takeover})
        await self._authority.vacate(
            connection.pc_id,
            partial(self._retire_replaced_pipeline, connection, built.target),
        )
        async with self._lock.held("promote_pending_3"):
            closed = self._closed
            if not closed:
                self._install_built_pipeline(built, connection)
        if closed:
            built.fence.active = False
            built.task.cancel()
            self._drain_in_background(built.task)
            self._dispose_peer(connection)

    def _install_built_pipeline(
        self, built: "_BuiltPipeline", connection: "Connection"
    ) -> None:
        """Install a committed pipeline under the lock (`_take_over`).

        Whoever was live has gone, so this only assigns the tracked references and
        wires completion observation.
        """
        self._pipeline_task = built.task
        self._pipeline_connection = built.connection
        self._pipeline_target = built.target
        self._pipeline_fence = built.fence
        self._building.pop(built.task, None)
        built.task.add_done_callback(self._observe_pipeline_completion)
        self._record_pipeline_active()

    async def _retire_replaced_pipeline(
        self, replacement: Connection, target: SessionTarget
    ) -> bool:
        """T5b's retire, in this process: the replacement has already committed.

        So nothing here may stop it being installed. The pair is held from here
        on, for the gateway's fields can be emptied under a slow close: the peer
        goes to its disposal, and an unwind `_stop_pipeline` never took stays owned.
        """
        task, connection = self._pipeline_task, self._pipeline_connection
        try:
            return await self._retire_pipeline(
                cause=self._replacement_cause(target),
                replaced_by_pc_id=replacement.pc_id,
            )
        except Exception as failure:
            logger.error(
                "Replaced voice pipeline failed to stop failure_type=%s",
                type(failure).__name__,
            )
            if task is not None and not task.done():
                self._drain_in_background(task)
            if connection is not None:
                self._dispose_peer(connection)
            return False

    def _dispose_peer(self, connection: Connection) -> asyncio.Task[None]:
        """Close this one peer, however long that takes and whoever is cancelled.

        A job of the gateway's own, registered before anything awaits, so the
        promoter that asked for it can be cancelled without taking it along. It
        holds the peer it was given: the gateway's fields may have moved on, and
        nothing here can reach another peer. It takes no slot and no session, and
        `close()` waits for it. The id is never revived in the meantime.
        """
        existing = self._disposals.get(connection.pc_id)
        if existing is not None:
            return existing
        self._retired_peer_ids.add(connection.pc_id)
        disposal = asyncio.create_task(
            self._close_peer_within_its_bound(connection),
            name=f"therapy-pipecat-peer-disposal-{connection.pc_id}",
        )
        self._disposals[connection.pc_id] = disposal
        disposal.add_done_callback(partial(self._disposal_ended, connection.pc_id))
        return disposal

    def _disposal_ended(self, pc_id: str, disposal: asyncio.Task[None]) -> None:
        if self._disposals.get(pc_id) is disposal:
            del self._disposals[pc_id]
        self._consume_task(disposal)

    async def _close_peer_within_its_bound(self, connection: Connection) -> None:
        for attempt in range(_PEER_DISPOSAL_ATTEMPTS):
            if attempt > 0:
                await asyncio.sleep(_PEER_DISPOSAL_RETRY_S)
            try:
                await self._disconnect_explicit_peer(connection)
            except VoiceUnavailable:
                logger.warning("Voice peer did not close; trying again")
                continue
            await self._clear_a_handler_with_nobody_in_it(connection)
            return
        logger.error("Voice peer never closed; shutdown will try it again")

    async def _clear_a_handler_with_nobody_in_it(self, closed: Connection) -> None:
        """Drop what Pipecat kept of `closed`, if that can touch no other peer.

        Its `close` disconnects its whole map, and evicting a closed peer is only
        tidying, so this skips any moment something else could be in that map: a
        signaling negotiate holds the lock.
        """
        if (
            self._closed
            or self._lock.locked()
            or self._pipeline_connection is not None
            or self._pending not in (None, closed)
            or self._departures
            or self._taking_over
            or self._disposals.keys() - {closed.pc_id}
        ):
            return
        await self._clear_handler_connections_safely()

    def _arm_pending_promoter(self) -> None:
        """Start the background watcher that promotes the held peer on connect.

        Runs once the negotiate lock is released, so promotion is driven off the
        connect path. A fresh offer always re-points `_pending` at a new peer, so
        the watcher must track the newest one: cancel any in-flight watcher and
        start a fresh task. The cancelled watcher captured the *previous*
        `_pending` locally and would bail out the moment that slot was replaced
        (see `_promote_pending`'s early return), leaving the connection that
        actually connects — almost always a later offer under trickle — never
        promoted, so its pipeline and `on_app_message` handler never start and
        every `audio_turn` it carries is silently dropped.
        """
        self._cancel_pending_reaper()
        self._pending_reaper = asyncio.create_task(
            self._promote_pending(), name="therapy-pipecat-pending-promoter"
        )
        # The gate-f run2 red turned on a 22s hold->promote gap that the
        # metric-only instrument could not answer (`server.log` carries
        # emit_event output only). From here on every promoter lifecycle step
        # is an owned event, so the next occurrence decides the RCA instead of
        # opening it.
        from therapy.observability.logging import emit_event

        watched = self._pending
        emit_event(
            "voice.peer_promotion",
            component="voice",
            operation="armed",
            outcome="success",
            pc_id=None if watched is None else watched.pc_id,
        )

    def _cancel_pending_reaper(self) -> None:
        """Stop the promoter task without awaiting it (shutdown/clear path)."""
        reaper = self._pending_reaper
        if reaper is not None and not reaper.done():
            reaper.cancel()
        for built in tuple(self._building.values()):
            built.fence.active = False
            self._building.pop(built.task, None)
            if not built.task.done():
                built.task.cancel()
                self._drain_in_background(built.task)
        self._pending_reaper = None

    async def _promote_pending(self) -> None:
        """Promote `_pending` to the live pipeline once its transport connects.

        Waits on the `connectionstatechange` event aiortc fires when the peer's
        transport reaches `connected` — no loop wakeups, no 200ms quantisation.
        A 1s-armed fallback poll covers aiortc builds that do not emit that
        event; it reads the same state and sets the same gate, so promotion
        still completes and the `voice.peer_promotion state=` evidence stream is
        preserved. A peer that never connects within `_PENDING_PEER_BUDGET_S` is
        reaped, and so, at once, is one that connected and went terminal before
        this could promote it. Promotion swaps the current slot under the lock. A
        pipeline whose owner left may coexist until its separately owned departure
        task finishes.
        """
        import time as time_module

        from therapy.observability.logging import emit_event
        from therapy.observability.telemetry import record_metric

        started = time_module.monotonic()
        started_loop = asyncio.get_running_loop().time()
        polls = 0
        seen_state: str | None = None

        def _elapsed_ms() -> float:
            return (time_module.monotonic() - started) * 1000

        connection = self._pending
        if connection is None:
            return
        # The event the `connectionstatechange` handler sets when the peer
        # connects; the fallback poll sets the same object when aiortc never
        # emits the event. The `hold` path arms it before arming the reaper, so
        # a missing Event means a peer that is not promotable.
        connected = self._pending_connected
        if connected is None:
            # Defensive: the `hold` path always arms this Event before arming the
            # reaper. Without it the wait below cannot complete, so reap nothing
            # and exit — a peer held without a connect gate is not promotable.
            return
        try:
            fallback_armed = False
            reaped_as = ("timed_out", "timeout")
            while True:
                # Ownership + transport-state witness under the lock, then RELEASE
                # before any await. Holding `self._lock` across the promotion wait
                # or the pipeline build would (a) block every concurrent offer for
                # the whole connect watch and (b) deadlock: `asyncio.Lock` is not
                # reentrant and `_build_pipeline_unlocked` itself re-acquires it
                # for the install re-check. The slot is re-validated at the top of
                # every iteration, so releasing between iterations loses nothing.
                async with self._lock.held("promote_pending"):
                    # Re-read: a concurrent offer/disconnect may have cleared or
                    # replaced this slot since the last witness. If it is no
                    # longer ours, there is nothing to promote.
                    if self._pending is not connection or self._closed:
                        return
                    polls += 1
                    _state = _peer_connection_state(connection.pc)
                    target = self._last_target if _state == "connected" else None
                    if _state != seen_state:
                        # First witness of each transport state, with the wait
                        # so far — this is the line that decides whether a slow
                        # promotion waited on the peer or on this loop.
                        seen_state = _state
                        emit_event(
                            "voice.peer_promotion",
                            component="voice",
                            operation="state",
                            outcome=_state,
                            duration_ms=round(_elapsed_ms(), 1),
                            count=polls,
                            pc_id=connection.pc_id,
                        )
                if _state == "connected":
                    # First connection (no live pipeline): retiring is a no-op and
                    # this simply installs the new peer. A superseding offer
                    # replaces the live pipeline here, once it has committed, so
                    # preemption is never reached before ICE connects.
                    if target is None:
                        # `_last_target` is set atomically with `_pending`
                        # under this lock; reaching here without it means a
                        # concurrent teardown cleared the slot first.
                        return
                    promotion = self._authority.promotion_for(connection.pc_id)
                    self._promotions[connection] = promotion
                    try:
                        async with asyncio.timeout(
                            _PENDING_PEER_BUDGET_S - (time_module.monotonic() - started)
                        ):
                            await self._authority.granted(connection.pc_id)
                    except TimeoutError:
                        promotion.fail(TimeoutError.__name__)
                        break
                    except asyncio.CancelledError:
                        promotion.fail(asyncio.CancelledError.__name__)
                        raise
                    # Capture the identity fence under the lock we just released,
                    # build the pipeline WITHOUT holding `self._lock`, then
                    # re-acquire and install only if this pending peer still owns
                    # the slot at the same epoch — otherwise the freshly built
                    # pipeline is torn down (it was superseded mid-build). A
                    # concurrent offer would otherwise block in `_negotiate_inner`'s
                    # guarded block for the whole build (2792ms observed).
                    epoch = self._epoch + 1
                    try:
                        built = await self._build_pipeline_unlocked(
                            connection, target, epoch
                        )
                        # Test-only: a lifecycle carrier may park the built peer
                        # here. With main deciding, it parks main's word instead.
                        if not self._authority.times_promotions:
                            await self._seam_hold("barrier", connection, target)
                        await self._commit_built_pipeline(built, epoch)
                        # None when it departed at its commit (T5d) instead. Waited
                        # on, not shielded: one withdrawn so it can depart (T5d, T6)
                        # is not this promoter's cancel, and cancelling this leaves
                        # it running all the same.
                        if built.takeover is not None:
                            await asyncio.wait({built.takeover})
                            if not built.takeover.cancelled():
                                built.takeover.result()
                    except asyncio.CancelledError:
                        # Once closed, every build is `close`'s, which owns its unwind.
                        if not self._closed:
                            await self._discard_builds_for(connection)
                        raise
                    except VoiceUnavailable as startup_failure:
                        # Build failed before install; clear the slot and
                        # drop the unusable peer so it cannot collide with a
                        # renegotiation on the same `pc_id`. Whatever else is
                        # live keeps its peer, and has not noticed any of this.
                        promotion.fail(type(startup_failure).__name__)
                        disposal = self._dispose_peer(connection)
                        async with self._lock.held("promote_pending_2"):
                            if self._pending is connection:
                                self._pending = None
                        await asyncio.shield(disposal)
                        self._transition("promote", "startup_failed")
                        logger.error(
                            "Pipecat pipeline startup failed failure_type=%s",
                            type(startup_failure).__name__,
                        )
                        return
                    self._transition("promote", "success")
                    emit_event(
                        "voice.peer_promotion",
                        component="voice",
                        operation="promoted",
                        outcome="success",
                        duration_ms=round(_elapsed_ms(), 1),
                        count=polls,
                        pc_id=connection.pc_id,
                    )
                    return
                if connected.is_set():
                    # Spent: it connected and left that state. Waiting on a set
                    # event never yields, so a retry would hold the whole loop.
                    if _state in _PEER_TERMINAL_STATES:
                        reaped_as = ("peer_gone", "peer_error")
                        break
                    connected.clear()
                # Not connected yet. Wait on the event, but hold off arming the
                # fallback poll until t=1s so the common (event-emitting) path
                # pays zero poll wakeups. Cap the wait at the budget that remains.
                budget_left = _PENDING_PEER_BUDGET_S - (
                    time_module.monotonic() - started
                )
                if budget_left <= 0:
                    break
                if not fallback_armed:
                    wait_s = min(budget_left, _PENDING_PEER_FALLBACK_POLL_DELAY_S)
                    try:
                        await asyncio.wait_for(connected.wait(), timeout=wait_s)
                        continue
                    except TimeoutError:
                        # Reached the arm point (or the budget) without connect.
                        if budget_left > _PENDING_PEER_FALLBACK_POLL_DELAY_S:
                            fallback_armed = True
                            asyncio.create_task(
                                self._poll_pending_connected(connection, connected)
                            )
                        continue
                # Fallback poll armed: it owns setting `connected` for the rare
                # no-event aiortc build. Wait out the remaining budget on it.
                try:
                    await asyncio.wait_for(connected.wait(), timeout=budget_left)
                except TimeoutError:
                    break
            # Budget exhausted, or the peer is gone: reap the orphan peer.
            operation, outcome = reaped_as
            async with self._lock.held("promote_pending_4"):
                if self._pending is connection:
                    self._pending = None
                    await self._disconnect_safely(connection)
                    self._transition("promote", outcome)
            emit_event(
                "voice.peer_promotion",
                component="voice",
                operation=operation,
                outcome=outcome,
                duration_ms=round(_elapsed_ms(), 1),
                count=polls,
                pc_id=connection.pc_id,
            )
            self._authority.peer_over(connection.pc_id)
        finally:
            # Wall-clock vs loop-clock drift over the watch: a drift far beyond
            # the poll interval means THIS loop was starved while the wall clock
            # ran, which is the gate-f run2 question the state events above
            # cannot answer alone.
            drift_s = (time_module.monotonic() - started) - (
                asyncio.get_running_loop().time() - started_loop
            )
            if drift_s > 1.0 or polls == 0:
                emit_event(
                    "voice.peer_promotion",
                    component="voice",
                    operation="loop_drift",
                    outcome="degraded" if drift_s > 1.0 else "watched",
                    duration_ms=round(drift_s * 1000, 1),
                    count=polls,
                    pc_id=connection.pc_id,
                )
            record_metric(
                "therapy_voice_pending_promote_seconds",
                time_module.monotonic() - started,
                {"outcome": "watched"},
            )

    async def _poll_pending_connected(
        self, connection: Connection, connected: asyncio.Event
    ) -> None:
        """Fallback promoter: poll the peer's transport state after the event
        path failed to fire.

        Some aiortc builds never emit `connectionstatechange`; this re-checks
        the same `connectionState` the handler reads and sets the same `connected`
        gate so the main wait completes. It stops the moment the slot is replaced
        (the newer peer owns its own promoter) or the peer connects.
        """
        while True:
            await asyncio.sleep(_PENDING_PEER_POLL_S)
            if self._pending is not connection or self._closed:
                return
            if _peer_connection_state(connection.pc) == "connected":
                connected.set()
                return

    async def _stop_pipeline(
        self,
        *,
        await_unwind: bool = True,
        pipeline_task: asyncio.Task[None] | None = None,
        pipeline_connection: Connection | None = None,
    ) -> None:
        """Cancel, await, and disconnect the currently tracked pipeline.

        `pipeline_task`/`pipeline_connection` let a caller stop an exact
        (task, connection) pair it captured while holding the lock, so the stop
        can run unlocked without racing a replacement into stopping the WRONG
        pipeline; by default the currently tracked pair is used, unchanged.

        The two halves cost wildly different amounts, and they were measured
        before this was written: closing the peer is ~0ms, while waiting for a
        cancelled pipeline to unwind is ~0ms if it only ever warmed and 4-7s if
        it carried a real turn — because `asyncio` cannot deliver the
        cancellation until the work parked on a worker thread hands control back.

        So the peer close always happens on the caller's clock. It is free, it is
        what actually stops the departing conversation from reaching anyone, and
        doing it first releases Pipecat's connection slot before a replacement
        offer could want it. Only the unwind is optional: `await_unwind=False`
        hands it to a tracked background drain instead, for callers who must not
        be charged for the previous conversation's teardown.
        """
        import time as time_module

        from therapy.observability.telemetry import broad_span, record_metric

        task = self._pipeline_task if pipeline_task is None else pipeline_task
        connection = (
            self._pipeline_connection
            if pipeline_connection is None
            else pipeline_connection
        )
        if task is None and connection is None:
            return
        stop_started = time_module.monotonic()
        outcome = "success"
        try:
            if task is not None and not task.done():
                task.cancel()
            if connection is not None:
                try:
                    with broad_span(
                        "voice.stop.peer_close", component="voice", operation="stop"
                    ):
                        await asyncio.wait_for(
                            connection.disconnect(), timeout=self._cancel_timeout
                        )
                except TimeoutError as exc:
                    outcome = "peer_timeout"
                    raise VoiceUnavailable(
                        "Previous voice peer did not close in time"
                    ) from exc
                except Exception as exc:
                    outcome = "peer_error"
                    raise VoiceUnavailable(
                        "Previous voice peer failed to close"
                    ) from exc
            if task is not None:
                if await_unwind:
                    with broad_span(
                        "voice.stop.unwind", component="voice", operation="stop"
                    ):
                        done, _ = await asyncio.wait(
                            {task}, timeout=self._cancel_timeout
                        )
                    if not done:
                        outcome = "cancel_timeout"
                        raise VoiceUnavailable(
                            "Previous voice pipeline did not stop in time"
                        )
                    self._consume_task(task)
                else:
                    outcome = "detached"
                    self._drain_in_background(task)
            if self._pipeline_task is task:
                self._pipeline_task = None
                self._pipeline_connection = None
                self._pipeline_target = None
                self._pipeline_fence = None
        finally:
            self._transition("stop", outcome)
            record_metric(
                "therapy_voice_pipeline_shutdown_seconds",
                time_module.monotonic() - stop_started,
                {"outcome": outcome},
            )
            self._record_pipeline_active()

    async def _discard_builds_for(self, connection: Connection) -> None:
        """Fence and stop every uninstalled build owned by one promoter."""
        builds = [
            built for built in self._building.values() if built.connection is connection
        ]
        for built in builds:
            built.fence.active = False
            self._building.pop(built.task, None)
            await self._stop_pipeline(
                await_unwind=True,
                pipeline_task=built.task,
                pipeline_connection=built.connection,
            )

    def _replacement_cause(self, target: SessionTarget) -> RetirementCause:
        """`same_session` when `target` resumes the live conversation's session."""
        live = self._pipeline_connection
        live_target = self._pipeline_target
        if live is None or live_target is None or target.session_id is None:
            return "preempted"
        from therapy.integrations.pipecat.pipeline import pipeline_session_id

        resolved = pipeline_session_id(live) or live_target.session_id
        return "same_session" if resolved == target.session_id else "preempted"

    async def _retire_pipeline(
        self,
        *,
        cause: RetirementCause,
        replaced_by_pc_id: str | None = None,
        expected_connection: Connection | None = None,
        before_stop: Callable[[], Awaitable[None]] | None = None,
        wait_for_departure: bool = True,
        named_turn_ids: frozenset[str] = frozenset(),
        decided_owed: frozenset[str] | None = None,
    ) -> bool:
        """Detach one live pipeline, never serializing departure work globally.

        `named_turn_ids` are turns the client says it sent and has not had
        confirmed; their ends may still be on the data channel, so they are
        awaited like owner-left pending turns. `cause` and `replaced_by_pc_id` only
        label the `voice.retirement` event; neither changes the branch taken.
        `decided_owed` is a caller's own reckoning of what is owed (C2 §5.3
        `owes()`), taken as all of it: departing for it, or stopping for none.
        A departure already under way takes the named turns too.
        """
        from therapy.integrations.pipecat.pipeline import freeze_departure_work

        if before_stop is not None and self._pipeline_retirement_lock.locked():
            if expected_connection is not None:
                freeze_departure_work(expected_connection, named_turn_ids)
            try:
                await before_stop()
            except Exception:
                logger.exception("voice.owner_left delivery failed before disconnect")
            before_stop = None
        departure_work: asyncio.Task[None] | None = None
        async with self._pipeline_retirement_lock:
            connection = self._pipeline_connection
            if connection is None or (
                expected_connection is not None
                and connection is not expected_connection
            ):
                if expected_connection is not None:
                    departure = self._departures.get(expected_connection.pc_id)
                    if departure is not None:
                        departure.pending_turn_ids |= named_turn_ids
                        freeze_departure_work(departure.connection, named_turn_ids)
                        departure_work = departure.work
                        if before_stop is None:
                            return True
                if departure_work is None:
                    return False
            else:
                task = self._pipeline_task
                fence = self._pipeline_fence
                target = self._pipeline_target
                if task is None or fence is None or target is None:
                    return False
                soft_pending_turn_ids = (
                    self._soft_owner_left_turn_ids
                    if self._soft_owner_left_connection is connection
                    else frozenset[str]()
                )
                from therapy.integrations.pipecat.pipeline import (
                    owed_turns,
                    pipeline_session_id,
                )

                owed = owed_turns(connection)
                # Only turns still being admitted are awaited; stored ones are
                # answered by the delivery, but still forbid a plain stop.
                if decided_owed is None:
                    pending_turn_ids = frozenset(
                        soft_pending_turn_ids | named_turn_ids | owed.admitting
                    )
                    answering = owed.answering
                else:
                    pending_turn_ids = decided_owed | soft_pending_turn_ids
                    answering = frozenset[str]()
                owes_answers = bool(answering)
                from therapy.observability.logging import emit_event

                # Which branch a retirement took, decided here and nowhere else:
                # a plain stop of a pipeline that still held a turn loses it.
                emit_event(
                    "voice.retirement",
                    component="voice",
                    operation="retire",
                    outcome="departure_deliver"
                    if before_stop is not None
                    else "departure_pending"
                    if pending_turn_ids or owes_answers
                    else "stop",
                    count=len(pending_turn_ids | answering),
                    pc_id=connection.pc_id,
                    session_id=pipeline_session_id(connection) or target.session_id,
                    cause=cause,
                    replaced_by_pc_id=replaced_by_pc_id,
                )
                if before_stop is not None or pending_turn_ids or owes_answers:
                    departure_work = self._start_departure(
                        task=task,
                        connection=connection,
                        target=target,
                        fence=fence,
                        pending_turn_ids=pending_turn_ids,
                        deliver=before_stop,
                    )
                else:
                    fence.active = False
                    self._clear_soft_owner_left(connection)
                    self._retiring_pipeline_connection = connection
                    try:
                        await self._stop_pipeline(
                            await_unwind=False,
                            pipeline_task=task,
                            pipeline_connection=connection,
                        )
                        self._retired_peer_ids.add(connection.pc_id)
                        return True
                    finally:
                        if self._retiring_pipeline_connection is connection:
                            self._retiring_pipeline_connection = None

        if before_stop is not None and wait_for_departure:
            # The waiter receives the outcome itself, so it is not logged again.
            self._attended_departures.add(departure_work)
            try:
                await asyncio.shield(departure_work)
            except asyncio.CancelledError:
                departure = (
                    self._departures.get(expected_connection.pc_id)
                    if expected_connection is not None
                    else None
                )
                if departure is not None:
                    self._adopt_departure(departure)
                raise
            finally:
                self._attended_departures.discard(departure_work)
        return True

    def _start_departure(
        self,
        *,
        task: asyncio.Task[None],
        connection: Connection,
        target: SessionTarget,
        fence: _PipelineFence,
        pending_turn_ids: AbstractSet[str],
        deliver: Callable[[], Awaitable[None]] | None,
    ) -> asyncio.Task[None]:
        """Own one pipeline until its accepted conversation work settles.

        One already departing takes these turns too (C2 §5.3). It may be a build
        that never went live (T5d), so the live slot is emptied only if it is this.
        """
        from therapy.integrations.pipecat.pipeline import (
            claim_pipeline_departure,
            freeze_departure_work,
            owner_left_deliver,
            pipeline_session_id,
        )

        freeze_departure_work(connection, pending_turn_ids)
        existing = self._departures.get(connection.pc_id)
        if (
            existing is not None
            and existing.work is not None
            and not existing.work.done()
            and existing.work.cancelling() == 0
        ):
            existing.pending_turn_ids |= pending_turn_ids
            return existing.work

        if deliver is None:
            deliver = owner_left_deliver(connection)
        departure = _DepartingPipeline(
            pipeline_task=task,
            connection=connection,
            target=target,
            fence=fence,
            pending_turn_ids=set(pending_turn_ids),
            session_id=pipeline_session_id(connection) or target.session_id,
            release_ownership=claim_pipeline_departure(connection),
        )
        self._departures[connection.pc_id] = departure
        self._clear_soft_owner_left(connection)
        if self._pipeline_connection is connection:
            self._pipeline_task = None
            self._pipeline_connection = None
            self._pipeline_target = None
            self._pipeline_fence = None
        work = asyncio.create_task(
            self._run_departure(departure, deliver),
            name=f"therapy-pipecat-departure-{connection.pc_id}",
        )
        departure.work = work
        work.add_done_callback(
            lambda finished, owned=departure: self._departure_work_finished(
                owned, finished
            )
        )
        self._record_pipeline_active()
        return work

    def _can_adopt_departure(self, departure: _DepartingPipeline) -> bool:
        """Whether the live slot is free and the departure is not being torn down."""
        return (
            self._pipeline_connection is None
            and departure.cleanup is None
            and not departure.pipeline_task.done()
        )

    def _adopt_departure(self, departure: _DepartingPipeline) -> bool:
        """Restore a still-connected departure as the live pipeline."""
        if not self._can_adopt_departure(departure):
            return False
        from therapy.integrations.pipecat.pipeline import departure_work

        departure.adopted = True
        self._release_departure_ownership(departure)
        departure_work(departure.connection).resume()
        departure.fence.active = not self._fenced_off
        self._pipeline_task = departure.pipeline_task
        self._pipeline_connection = departure.connection
        self._pipeline_target = departure.target
        self._pipeline_fence = departure.fence
        self._retired_peer_ids.discard(departure.connection.pc_id)
        if departure.work is not None and not departure.work.done():
            departure.work.cancel()
        self._record_pipeline_active()
        return True

    async def _run_departure(
        self,
        departure: _DepartingPipeline,
        deliver: Callable[[], Awaitable[None]] | None,
    ) -> None:
        """Finish accepted work and owner-left delivery, then stop the old peer."""
        from therapy.integrations.pipecat.pipeline import (
            pending_turn_acceptance_waiter,
            pending_turn_admission_budget_s,
        )

        departure.started = True
        waiter = pending_turn_acceptance_waiter(departure.connection)
        try:
            observed: frozenset[str] = frozenset()
            # Again for any turn an owner-left added meanwhile (C2 §5.3).
            while True:
                awaited = frozenset(departure.pending_turn_ids)
                if waiter is not None and (new := awaited - observed):
                    try:
                        async with asyncio.timeout(pending_turn_admission_budget_s()):
                            await waiter(new)
                    except TimeoutError:
                        logger.warning("voice departure admission wait exhausted")
                observed |= awaited
                if deliver is not None:
                    await deliver()
                if departure.pending_turn_ids <= observed:
                    break
            # Test-only; inside the `try`, so a shutdown or a return cancels it.
            await self._seam_hold(
                "hold_departure_completion", departure.connection, departure.target
            )
        except asyncio.CancelledError:
            if not departure.adopted:
                from therapy.integrations.pipecat.pipeline import mark_owner_returned

                self._retain_delivery_task(mark_owner_returned(departure.connection))
            raise
        except Exception:
            logger.exception("voice.owner_left delivery failed before disconnect")
        finally:
            await self._finish_departure(departure)

    def _seam_attempt(
        self, connection: Connection, target: SessionTarget
    ) -> lifecycle_seams.Attempt:
        """Who a lifecycle seam is asked about: the peer, its page, its session."""
        from therapy.integrations.pipecat.pipeline import pipeline_session_id

        return lifecycle_seams.Attempt(
            pc_id=connection.pc_id,
            client_id=self._offering_pages.get(connection),
            session_id=pipeline_session_id(connection) or target.session_id,
        )

    def _seam_fails_promotion(
        self, connection: Connection, target: SessionTarget
    ) -> bool:
        """Test-only (spec C2 §8 H6): whether this replacement must fail to start."""
        seams = lifecycle_seams.SEAMS
        return not seams.idle() and seams.fails_promotion(
            self._seam_attempt(connection, target)
        )

    async def _seam_hold(
        self,
        name: lifecycle_seams.HoldName,
        connection: Connection,
        target: SessionTarget,
    ) -> None:
        """Test-only (spec C2 §8 H6): park here while a seam holds this attempt."""
        seams = lifecycle_seams.SEAMS
        if not seams.idle():
            await seams.hold(name, self._seam_attempt(connection, target))

    def _departure_work_finished(
        self,
        departure: _DepartingPipeline,
        finished: asyncio.Task[None],
    ) -> None:
        """Report unattended failures; start cleanup if the coroutine never entered."""
        failure = self._consume_task(finished)
        if failure is not None and finished not in self._attended_departures:
            logger.warning(
                "voice departure failed failure_type=%s", type(failure).__name__
            )
        if departure.started:
            return
        self._start_departure_cleanup(departure)

    @staticmethod
    def _release_departure_ownership(departure: _DepartingPipeline) -> None:
        """Release peer-close ownership once for this exact departure."""
        release = departure.release_ownership
        departure.release_ownership = None
        if release is not None:
            release()

    def _start_departure_cleanup(
        self, departure: _DepartingPipeline
    ) -> asyncio.Task[None]:
        """Start the departure's one cleanup as an owned task, idempotently."""
        cleanup = departure.cleanup
        if cleanup is None:
            # Eager: cleanup's first steps run in the caller's turn, as they did
            # inline, while later joiners' cancellation can no longer abort it.
            cleanup = asyncio.Task(
                self._cleanup_departure(departure),
                name=f"therapy-pipecat-departure-cleanup-{departure.connection.pc_id}",
                loop=asyncio.get_running_loop(),
                eager_start=True,
            )
            departure.cleanup = cleanup
            self._draining.add(cleanup)
            cleanup.add_done_callback(self._draining.discard)
            # Joiners see the outcome through `shield`; this only marks it retrieved.
            cleanup.add_done_callback(self._consume_task)
        return cleanup

    async def _finish_departure(self, departure: _DepartingPipeline) -> None:
        """Join the departure's shared cleanup; a joiner's cancel never aborts it."""
        await asyncio.shield(self._start_departure_cleanup(departure))

    async def _cleanup_departure(self, departure: _DepartingPipeline) -> None:
        """Fence, stop, and unregister one departure."""
        try:
            if not departure.adopted:
                departure.fence.active = False
                # Teardown is one-way from here: a returning same-peer offer conflicts.
                self._retired_peer_ids.add(departure.connection.pc_id)
                try:
                    await self._stop_pipeline(
                        await_unwind=False,
                        pipeline_task=departure.pipeline_task,
                        pipeline_connection=departure.connection,
                    )
                except Exception:
                    # A failed peer close skips the detached unwind; keep owning it.
                    if not departure.pipeline_task.done():
                        self._drain_in_background(departure.pipeline_task)
                    raise
        finally:
            self._release_departure_ownership(departure)
            if self._departures.get(departure.connection.pc_id) is departure:
                self._departures.pop(departure.connection.pc_id, None)
            self._record_pipeline_active()
            from therapy.integrations.pipecat.pipeline import pipeline_session_id
            from therapy.observability.logging import emit_event

            emit_event(
                "voice.departure",
                component="voice",
                operation="complete",
                outcome="adopted" if departure.adopted else "completed",
                pc_id=departure.connection.pc_id,
                session_id=(
                    pipeline_session_id(departure.connection) or departure.session_id
                ),
            )
            self._authority.peer_over(departure.connection.pc_id)

    def _drain_in_background(self, task: asyncio.Task[None]) -> None:
        """Own a cancelled pipeline's unwind without making a caller wait for it."""
        drain = asyncio.create_task(
            self._await_unwound(task), name="therapy-pipecat-drain"
        )
        self._draining.add(drain)
        drain.add_done_callback(self._draining.discard)

    async def _await_unwound(self, task: asyncio.Task[None]) -> None:
        """Wait out a detached pipeline's teardown and record what it really cost."""
        import time as time_module

        from therapy.observability.telemetry import broad_span, record_metric

        started = time_module.monotonic()
        with broad_span("voice.stop.unwind", component="voice", operation="stop"):
            done, _ = await asyncio.wait({task}, timeout=self._cancel_timeout)
        if done:
            self._consume_task(task)
        else:
            logger.error("Detached voice pipeline did not unwind within the timeout")
        # Recorded separately from the caller-visible shutdown cost. That one now
        # measures only what the next connection waits for; this one keeps the
        # real teardown time visible, so moving it off the request path cannot
        # quietly turn a regression here into an unmeasured one.
        record_metric(
            "therapy_voice_pipeline_drain_seconds",
            time_module.monotonic() - started,
            {"outcome": "success" if done else "cancel_timeout"},
        )

    async def _disconnect_safely(self, connection: Connection) -> None:
        """Best-effort cleanup for a connection whose pipeline could not start.

        Idempotent on a peer already in a terminal state: disconnecting one whose
        aiortc transport has closed/failed/disconnected only re-enters the state
        machine and raises ``InvalidStateError``. Under deferred preemption a
        discarded ``_pending`` peer is exactly that case, so swallowing it keeps
        teardown from aborting the promotion/close of the *working* peer.
        """
        if getattr(connection, "pc", None) is not None and _peer_is_terminated(
            connection
        ):
            return
        try:
            await asyncio.wait_for(
                connection.disconnect(), timeout=self._cancel_timeout
            )
        except InvalidStateError:
            # Peer reached a terminal state between resolution and here; nothing
            # to clean up. A discarded pending peer landing here is expected.
            pass
        except Exception as exc:
            logger.error(
                "Failed to disconnect unusable Pipecat peer failure_type=%s",
                type(exc).__name__,
            )

    async def _disconnect_explicit_peer(self, connection: Connection) -> None:
        """Close an explicitly selected peer, surfacing unexpected failure."""
        if getattr(connection, "pc", None) is not None and _peer_is_terminated(
            connection
        ):
            return
        try:
            await asyncio.wait_for(
                connection.disconnect(), timeout=self._cancel_timeout
            )
        except InvalidStateError:
            return
        except TimeoutError as exc:
            raise VoiceUnavailable("Voice peer did not close in time") from exc
        except Exception as exc:
            raise VoiceUnavailable("Voice peer failed to close") from exc

    async def _clear_handler_connections_safely(self) -> None:
        """Best-effort clear of Pipecat's connection map after callback failure."""
        try:
            await asyncio.wait_for(self._handler.close(), timeout=self._cancel_timeout)
        except Exception as exc:
            logger.error(
                "Failed to clear rejected Pipecat peers failure_type=%s",
                type(exc).__name__,
            )

    async def _abort_started_connection(self, connection: Connection | None) -> None:
        """Drain any pipeline started before signaling ultimately failed."""
        if connection is None:
            return
        from therapy.observability.telemetry import broad_span

        with broad_span("voice.abort", component="voice", operation="abort"):
            try:
                retired = await self._retire_pipeline(
                    cause="aborted", expected_connection=connection
                )
                if not retired:
                    await self._disconnect_explicit_peer(connection)
                return
            except VoiceUnavailable as exc:
                logger.error(
                    "Failed to drain rejected Pipecat pipeline failure_type=%s",
                    type(exc).__name__,
                )
            await self._disconnect_safely(connection)

    def _observe_pipeline_completion(self, task: asyncio.Task[None]) -> None:
        """Consume every background result and surface unexpected failures."""
        failure = self._consume_task(task)
        if failure is not None:
            logger.error(
                "Pipecat pipeline stopped unexpectedly failure_type=%s",
                type(failure).__name__,
            )
        if self._pipeline_task is task:
            if self._pipeline_fence is not None:
                self._pipeline_fence.active = False
            self._pipeline_fence = None
            self._clear_soft_owner_left(self._pipeline_connection)
            self._pipeline_task = None
            self._pipeline_connection = None
            self._pipeline_target = None

    @staticmethod
    def _consume_task(task: asyncio.Task[None]) -> BaseException | None:
        """Retrieve a completed task's exception without leaking cancellation."""
        if not task.done() or task.cancelled():
            return None
        with suppress(asyncio.CancelledError):
            return task.exception()
        return None

    @staticmethod
    def _map_answer(raw_answer: dict[str, object]) -> WebRTCAnswer:
        """Validate Pipecat's untrusted response before crossing the owned port."""
        sdp = raw_answer.get("sdp")
        answer_type = raw_answer.get("type")
        pc_id = raw_answer.get("pc_id")
        if (
            not isinstance(sdp, str)
            or answer_type != "answer"
            or not isinstance(pc_id, str)
        ):
            raise VoiceUnavailable("Voice runtime returned an invalid WebRTC answer")
        return WebRTCAnswer(sdp=sdp, type="answer", pc_id=pc_id)
