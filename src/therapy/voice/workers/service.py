"""One conversation worker: warm the process, answer `hello`, take control commands.

A worker is a fresh interpreter (spawned, never forked: the DTLS certificate
pool is bound to the pid that made it, and the SCTP timers are this process's
own module globals), so everything a conversation would otherwise pay on its
first connection is paid here, once, before the worker says it is warm:

* model-load, GC, DTLS and SCTP observers, so nothing below goes unannounced;
* the pipeline import and the hot connect/answer modules;
* this pid's DTLS certificate pool, and the browser's SCTP retransmission timers;
* the speech detectors' sessions (Silero, smart-turn);
* the language detector, the sentence splitter, the outbound TLS context
  every LLM call reads, and the reply client;
* a warm `hello` from the shared inference service. Speech recognition and
  synthesis are that service's; a worker never builds either model itself.

Only then is serving declared and recorded once (`announce_serving`), so a
model built after that is reported as one a caller waited through, and
`worker.warm` logged, with each item's duration and the process's resident
memory. Recall is the inference service's too: a worker never loads its weights
(LD9).

In test mode (`THERAPY_TEST_MODE=1`, C2 §6.4) the same steps run, but for two
things a test-mode connection never uses: Silero (it hears through a stand-in;
smart-turn is still built, for every connection's turn analyzer), and the
inference service, which test mode never starts. Its check reads
`not_applicable` rather than waiting on a socket nobody configured.

Control commands (C2 §3) arrive beside `hello`, on a connection of their own, and
go through one `CommandExecutor`. A command with no prefix is refused as
`unavailable`; `WorkerHost` installs the prefixes conversations need.

This process's loop is watched like the server's, under its own index, incarnation
and pid. Its journal writer opens without recovering anything: that is main's.

Main's control stream is this worker's only line to whoever decides for it. When it
ends, main is gone (C2 §3, Restart): every fence goes off at once, the peers close,
and `run` returns, so the process exits. A change of parent says the same, and is
the only sign a worker still warming gets, since main opens no stream to it before
it is warm and only Linux has a parent-death signal (`supervision.die_with_parent`).
"""

from __future__ import annotations

import asyncio
import importlib
import logging
import os
import resource
import sys
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable, Coroutine, Mapping
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal, Protocol, cast

from therapy import write_fence
from therapy.inference.client import (
    InferenceClient,
    InferenceUnavailable,
    warm_timeout_s,
)
from therapy.inference.protocol import Frame, ProtocolError
from therapy.observability import stalls
from therapy.observability.capture import CaptureRuntime, start_capture
from therapy.observability.logging import emit_event
from therapy.voice import lifecycle_seams
from therapy.voice.offer_timing import control_offer_trace, offer_trace, stamp_offer
from therapy.voice.workers.protocol import (
    CATALOGUE,
    PROTOCOL_VERSION,
    ControlEnvelope,
    encode_frame,
    read_frame,
    write_frame,
)

if TYPE_CHECKING:
    from therapy.observability.config import ObservabilityConfig

WARMUP_FACTORY_ENV: Final = "THERAPY_WORKER_WARMUP_FACTORY"
WARM_EVENT: Final = "worker.warm"
#: A command's prefix or body failed; it was answered `unavailable`.
COMMAND_EVENT: Final = "worker.command"
#: A snapshot sent, and every obligation main had not acked replayed behind it; or
#: obligations left unacked too long, sent again (`resend`).
RESYNC_EVENT: Final = "worker.resync"
#: The outbox reached its bound: main has stopped acking, and this stream ends.
OUTBOX_EVENT: Final = "worker.outbox"
#: How often a worker says something on a stream with nothing else to say, so a frame
#: lost last shows main its gap by the next pulse at the latest (C2 §3).
PULSE_S: Final = 1.0
#: How long an obligation waits for its ack before it is sent again (LD21). Far past
#: main's 50 ms ack window and a loaded loop's stalls (U7: 6-10 s seen), so a second
#: copy is rare, and main applies it once by its `event_id` whatever the timing.
RESEND_AFTER_S: Final = 5.0
#: Unacked obligations a worker keeps. Main acks each within its ack window and every
#: copy sent again, so this many unacked means main is not reading the stream.
_OUTBOX_CAP: Final = 1024
#: Main's control stream ended, or this process's parent changed: this worker
#: fences everything off and exits.
MAIN_LOST_EVENT: Final = "worker.main_lost"
#: How often a worker asks whether its parent is still the one that spawned it:
#: one syscall, and well inside C2 §3's 2 s alongside the exit's own bound.
_PARENT_POLL_S: Final = 0.05
#: How main came to be lost: unasked, after its own `shutdown` finished, while that
#: `shutdown` was still running, or by a new parent. Only the second is ordered.
type _MainLost = Literal["lost", "after_shutdown", "during_shutdown", "parent_changed"]
#: How often an expiring certificate pool is topped up, well inside its age limit.
_CERTIFICATE_REFILL_S: Final = 300.0


class Warmup(Protocol):
    """A stand-in for the process-local warm-up: `{check name: duration_ms}`."""

    def __call__(self, index: int) -> Mapping[str, float]: ...


def _in_test_mode() -> bool:
    """Stand-ins for hearing, thinking and speaking, and no inference service."""
    return os.environ.get("THERAPY_TEST_MODE") == "1"


def _stand_in_warmup() -> Warmup | None:
    """The configured stand-in warm-up, honoured only in a test environment."""
    path = os.environ.get(WARMUP_FACTORY_ENV)
    if not path or os.environ.get("THERAPY_ENVIRONMENT") != "test":
        return None
    module_name, separator, attribute = path.partition(":")
    if not separator or not module_name or not attribute:
        raise ValueError("worker warm-up factory must use module:attribute")
    factory = getattr(importlib.import_module(module_name), attribute)
    if not callable(factory):
        raise TypeError("worker warm-up factory is not callable")
    warmup = cast(Callable[[], object], factory)()
    if not callable(warmup):
        raise TypeError("worker warm-up is not callable")
    return cast(Warmup, warmup)


def _observe_process_work() -> None:
    from therapy.observability.dtls_events import install_dtls_handshake_events
    from therapy.observability.gc_pauses import install_gc_pause_observer
    from therapy.observability.inference_loads import (
        install_inference_session_observer,
        install_sentence_model_observer,
    )
    from therapy.observability.sctp_events import install_sctp_retransmission_events

    install_inference_session_observer()
    install_sentence_model_observer()
    install_gc_pause_observer()
    install_dtls_handshake_events()
    install_sctp_retransmission_events()


def _import_pipeline() -> None:
    from therapy.integrations.pipecat import pipeline

    del pipeline


def _warm_hot_modules() -> None:
    from therapy.integrations.pipecat.runtime import warm_the_hot_modules

    warm_the_hot_modules()


def _fill_certificates() -> None:
    from therapy.integrations.pipecat import dtls_certificates

    dtls_certificates.prewarm()


def _install_sctp_timers() -> None:
    from therapy.integrations.pipecat.runtime import (
        use_webrtc_sctp_retransmission_timers,
    )

    use_webrtc_sctp_retransmission_timers()


def _warm_turn_detection() -> None:
    from therapy.integrations.pipecat import pipeline

    pipeline.prewarm_turn_detection(silero=not _in_test_mode())


def _warm_language_detector() -> None:
    from therapy.dialogue.language_choice import preload_language_models

    preload_language_models()


def _warm_sentence_splitter() -> None:
    from nltk import sent_tokenize

    sent_tokenize("Warm the splitter. Before anyone speaks.")


def _warm_outbound_tls() -> None:
    from therapy.observability.telemetry import outbound_tls_context

    # Every LLM call of this process reads it: a conversation's closing
    # summarizes on this loop (C2 R27a).
    outbound_tls_context()


def _warm_reply_client() -> None:
    from therapy.integrations.pipecat import pipeline

    # Process-local only. The reply model's own warmth lives in its server,
    # which the main process has already woken.
    pipeline.prewarm_reply_client()


def _refill_certificate_pool() -> None:
    from therapy.integrations.pipecat import dtls_certificates

    dtls_certificates.fill()


def _prepare_emotion_client() -> None:
    from therapy.integrations.pipecat.pipeline import start_emotion_readings

    start_emotion_readings()


def _close_emotion_readings() -> None:
    from therapy.integrations.pipecat.pipeline import close_emotion_readings

    close_emotion_readings()


async def _finish_emotion_readings() -> None:
    loop = asyncio.get_running_loop()
    finished = asyncio.Event()

    def close() -> None:
        try:
            _close_emotion_readings()
        finally:
            with suppress(RuntimeError):
                loop.call_soon_threadsafe(finished.set)

    threading.Thread(target=close, name="emotion-close", daemon=True).start()
    with suppress(asyncio.TimeoutError):
        await asyncio.wait_for(finished.wait(), 2.0)


def _declare_serving(index: int, incarnation: str) -> None:
    from therapy.observability.inference_loads import announce_serving

    announce_serving(component="worker", index=index, incarnation=incarnation)


#: In order: the observers first, so every build after them is announced.
_WARMUP: Final[tuple[tuple[str, Callable[[], None]], ...]] = (
    ("observers", _observe_process_work),
    ("pipeline", _import_pipeline),
    ("hot_modules", _warm_hot_modules),
    ("certificates", _fill_certificates),
    ("sctp_timers", _install_sctp_timers),
    ("turn_detection", _warm_turn_detection),
    ("language", _warm_language_detector),
    ("sentences", _warm_sentence_splitter),
    ("outbound_tls", _warm_outbound_tls),
    ("reply_client", _warm_reply_client),
)


def _warmup_steps() -> tuple[tuple[str, Callable[[], None]], ...]:
    from therapy.perception.ser_switch import emotion_enabled

    return (*_WARMUP, ("emotion", _prepare_emotion_client)) if emotion_enabled(os.environ) else _WARMUP


def _rss_mb() -> float:
    """Resident memory now, from `/proc`; peak resident memory elsewhere."""
    try:
        fields = Path("/proc/self/statm").read_text(encoding="ascii").split()
        return int(fields[1]) * os.sysconf("SC_PAGE_SIZE") / (1024 * 1024)
    except (OSError, ValueError, IndexError):
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # Linux reports KiB; macOS reports bytes.
        return peak / (1024 * 1024) if sys.platform == "darwin" else peak / 1024


def _inference_warm_timeout_s() -> float:
    return warm_timeout_s()


@dataclass(frozen=True, slots=True)
class Reply:
    """What a command is answered with: a control message's type and body."""

    type: str
    body: Mapping[str, object] = field(default_factory=dict[str, object])


#: A command's async part; what it returns answers the command, if anything does.
type CommandBody = Callable[[], Coroutine[object, object, Reply | None]]


@dataclass(frozen=True, slots=True)
class Admission:
    """What a prefix decided: an answer now, a body for the slot's queue, or both."""

    reply: Reply | None = None
    body: CommandBody | None = None


#: A command's synchronous prefix: its guard, version bump and fence flips. It
#: never awaits, because the next command's prefix has to run straight after it.
type CommandPrefix = Callable[[Mapping[str, object]], Admission]
#: What takes a notice, in arrival order with the commands; it never awaits either.
type NoticeHandler = Callable[[Mapping[str, object]], None]

_UNAVAILABLE: Final = Reply("error", {"kind": "unavailable"})
_FOREIGN_BOOT: Final = Reply("error", {"kind": "foreign_boot"})


class CommandExecutor:
    """Run each command's prefix in arrival order, and its body on its slot's queue.

    `admit` is synchronous and its caller reads the next frame without yielding,
    so every prefix that has arrived runs before any body does (C2 §3). Bodies
    of one slot run one at a time, in arrival order; slots never wait on each
    other. Events take the next `seq` as they are written, so the stream is
    gap-free in the order it is sent. An obligation also stays in its slot's
    outbox until main acks it, whatever became of the slot since, and every one
    still there is sent again behind each `snapshot` this answers (LD21), and on its
    own once it has waited `RESEND_AFTER_S` (`pulse`). The outbox is bounded: past
    `_OUTBOX_CAP` main is not reading, and the stream ends, which is main lost (§3).
    """

    def __init__(self, envelope: ControlEnvelope, *, worker_count: int) -> None:
        self._envelope = envelope
        self._worker_count = worker_count
        self._prefixes: dict[str, CommandPrefix] = {}
        self._notices: dict[str, NoticeHandler] = {}
        self._queues: dict[object, deque[tuple[CommandBody, Frame]]] = {}
        self._runners: dict[object, asyncio.Task[None]] = {}
        self._writer: asyncio.StreamWriter | None = None
        self._seq = 0
        self._obligations = 0
        self._outboxes: dict[str, dict[int, dict[str, object]]] = {}
        self._outbox_of: dict[int, str] = {}
        #: When each unacked obligation was last put on the stream.
        self._sent_at: dict[int, float] = {}
        #: Local presentation clocks, never sent across processes, until acked.
        self._presented_at: dict[int, float] = {}

    @property
    def envelope(self) -> ControlEnvelope:
        """Who this worker is, as every message it sends says."""
        return self._envelope

    @property
    def seq(self) -> int:
        """The `seq` of the last event sent: a snapshot taken now is as of it."""
        return self._seq

    def register(self, message_type: str, prefix: CommandPrefix) -> None:
        """Make `prefix` the one that takes this command from now on."""
        if CATALOGUE[message_type].kind != "command":
            raise ValueError(f"{message_type} is not a command")
        self._prefixes[message_type] = prefix

    def register_notice(self, message_type: str, handler: NoticeHandler) -> None:
        """Make `handler` the one that takes this notice from now on."""
        if CATALOGUE[message_type].kind != "notice":
            raise ValueError(f"{message_type} is not a notice")
        self._notices[message_type] = handler

    def admit(self, frame: Frame, writer: asyncio.StreamWriter) -> None:
        """Run one frame's prefix now, and queue its body.

        A reply or an event raises `ProtocolError`: a peer sending one is on
        another contract, and its connection ends like any other invalid frame's.
        """
        header = frame.header
        message_type = cast(str, header["type"])
        kind = CATALOGUE[message_type].kind
        if kind not in ("command", "notice"):
            raise ProtocolError("invalid_message", "a worker takes commands only")
        if header["boot_id"] != self._envelope.boot_id:
            if kind == "command":
                self._refuse_foreign(frame, writer)
            return
        self._writer = writer
        if message_type == "ack":
            if not _dropped("ack"):
                self._clear_acked(frame)
            return
        if kind == "notice":
            self._notice(message_type, header)
            return
        prefix = self._prefixes.get(message_type)
        if prefix is None:
            self._answer(_UNAVAILABLE, frame)
            return
        try:
            admission = prefix(header)
            if admission.reply is not None:
                self._answer(admission.reply, frame)
        except Exception as exc:
            self._report_failure(message_type, exc)
            self._answer(_UNAVAILABLE, frame)
            return
        if admission.reply is not None and admission.reply.type == "snapshot":
            # Behind the snapshot, which main applies first (C2 §3, Resync).
            self._replay()
        if admission.body is not None:
            self._enqueue(admission.body, frame)

    def _notice(self, message_type: str, header: Mapping[str, object]) -> None:
        handler = self._notices.get(message_type)
        if handler is None:
            return
        try:
            handler(header)
        except Exception as exc:
            self._report_failure(message_type, exc)

    def _refuse_foreign(self, frame: Frame, writer: asyncio.StreamWriter) -> None:
        writer.write(self._encoded_reply(_FOREIGN_BOOT, frame))

    def _encoded_reply(self, reply: Reply, frame: Frame) -> bytes:
        return encode_frame(
            self._envelope.stamped(
                reply.type,
                account_id=cast("str | None", frame.header["account_id"]),
                body=reply.body,
                request_id=frame.header["request_id"],
            ),
            worker_count=self._worker_count,
        )

    def _answer(self, reply: Reply, frame: Frame) -> None:
        if CATALOGUE[reply.type].kind == "reply":
            self._write(reply.type, self._encoded_reply(reply, frame))
            return
        self.emit(
            reply.type,
            account_id=cast("str | None", frame.header["account_id"]),
            body=reply.body,
            request_id=cast(str, frame.header["request_id"]),
        )

    def answer_later(
        self, reply: Reply, *, request_id: str, account_id: str | None
    ) -> None:
        """Answer a command whose prefix and body have already returned."""
        self._write(
            reply.type,
            encode_frame(
                self._envelope.stamped(
                    reply.type,
                    account_id=account_id,
                    body=reply.body,
                    request_id=request_id,
                ),
                worker_count=self._worker_count,
            ),
        )

    def _enqueue(self, body: CommandBody, frame: Frame) -> None:
        # Commands without a slot share the `None` queue.
        slot = cast(Mapping[str, object], frame.header["body"]).get("slot")
        self._queues.setdefault(slot, deque()).append((body, frame))
        if slot not in self._runners:
            self._runners[slot] = asyncio.get_running_loop().create_task(
                self._run_queue(slot), name=f"worker-slot-queue-{slot}"
            )

    async def _run_queue(self, slot: object) -> None:
        queue = self._queues[slot]
        try:
            while queue:
                body, frame = queue.popleft()
                await self._run_body(body, frame)
        finally:
            del self._queues[slot]
            del self._runners[slot]

    async def _run_body(self, body: CommandBody, frame: Frame) -> None:
        token = (
            offer_trace.set(control_offer_trace(frame.header["trace"]))
            if frame.header["type"] == "negotiate"
            else None
        )
        try:
            reply = await body()
            if reply is not None:
                self._answer(reply, frame)
        except Exception as exc:
            self._report_failure(cast(str, frame.header["type"]), exc)
            self._answer(_UNAVAILABLE, frame)
        finally:
            if token is not None:
                offer_trace.reset(token)

    def _report_failure(self, message_type: str, exc: Exception) -> None:
        emit_event(
            COMMAND_EVENT,
            severity=logging.ERROR,
            component="worker",
            operation=message_type,
            outcome="error",
            error_type=type(exc).__name__,
            exc=exc,
            index=self._envelope.worker_index,
            incarnation=self._envelope.incarnation,
        )

    def _write(self, message_type: str, encoded: bytes) -> None:
        writer = self._writer
        if (
            writer is not None
            and not writer.is_closing()
            and not _dropped(message_type)
        ):
            writer.write(encoded)

    def emit(
        self,
        message_type: str,
        *,
        account_id: str | None,
        body: Mapping[str, object],
        request_id: str | None = None,
    ) -> None:
        """Send one event; raises `ProtocolError`, having changed nothing, if invalid."""
        provisional = message_type == "answer_landed" and body.get("provisional") is True
        if provisional:
            body = {**body, "presentation_age_ms": body.get("presentation_age_ms", 0)}
        additions: dict[str, object] = {"seq": self._seq + 1}
        if request_id is not None:
            additions["request_id"] = request_id
        obligated = CATALOGUE[message_type].kind == "obligation"
        n = self._obligations + 1
        if obligated:
            additions["event_id"] = [self._envelope.incarnation, n]
        header = self._envelope.stamped(
            message_type, account_id=account_id, body=body, **additions
        )
        encoded = encode_frame(header, worker_count=self._worker_count)
        if obligated and len(self._outbox_of) >= _OUTBOX_CAP:
            self._over_bound(message_type)
            return
        self._seq += 1
        if obligated:
            slot = cast(str, body["slot"])
            self._obligations = n
            self._outboxes.setdefault(slot, {})[n] = header
            self._outbox_of[n] = slot
            self._sent_at[n] = time.monotonic()
            if provisional:
                self._presented_at[n] = (
                    self._sent_at[n] - cast(int, body["presentation_age_ms"]) / 1000
                )
        self._write(message_type, encoded)

    def _over_bound(self, message_type: str) -> None:
        """Main has stopped acking: end its stream rather than grow without bound.

        Nothing is dropped silently: the stream's end is main lost (§3), so this
        process fences off and exits, and main's T14 takes what it held.
        """
        writer = self._writer
        if writer is None or writer.is_closing():
            return
        emit_event(
            OUTBOX_EVENT,
            severity=logging.ERROR,
            component="worker",
            operation=message_type,
            outcome="over_bound",
            count=len(self._outbox_of),
            index=self._envelope.worker_index,
            incarnation=self._envelope.incarnation,
        )
        writer.close()

    def _send_again(self, n: int) -> None:
        """One unacked obligation, under the next `seq` and its own `event_id`."""
        header = self._outboxes[self._outbox_of[n]][n]
        replay = {**header, "seq": self._seq + 1}
        if n in self._presented_at:
            replay["body"] = {
                **cast(Mapping[str, object], header["body"]),
                "presentation_age_ms": max(
                    0, int((time.monotonic() - self._presented_at[n]) * 1000)
                ),
            }
        encoded = encode_frame(
            replay, worker_count=self._worker_count
        )
        self._seq += 1
        self._sent_at[n] = time.monotonic()
        self._write(cast(str, header["type"]), encoded)

    async def pulse(
        self, *, every_s: float = PULSE_S, resend_after_s: float = RESEND_AFTER_S
    ) -> None:
        """While main's stream is open, every `every_s`: each obligation unacked for
        `resend_after_s` again, then a sequenced `pulse`. A lost ack, or a frame lost
        last, then never waits on traffic that may not come (C2 §3, LD21)."""
        while True:
            await asyncio.sleep(every_s)
            writer = self._writer
            if writer is None or writer.is_closing():
                continue
            self._resend_unacked(resend_after_s)
            self.emit("pulse", account_id=None, body={})

    def _resend_unacked(self, after_s: float) -> None:
        now = time.monotonic()
        due = [n for n in sorted(self._outbox_of) if now - self._sent_at[n] >= after_s]
        for n in due:
            self._send_again(n)
        if due:
            emit_event(
                RESYNC_EVENT,
                component="worker",
                operation="resend",
                outcome="resent",
                count=len(due),
                index=self._envelope.worker_index,
                incarnation=self._envelope.incarnation,
            )

    def _replay(self) -> None:
        """Every obligation main has not acked, oldest first, under a new `seq`.

        Retired slots' too, since an outbox outlives its slot. Each keeps its
        `event_id`, by which main applies it once however often it comes (LD21).
        """
        replayed = 0
        for n in sorted(self._outbox_of):
            self._send_again(n)
            replayed += 1
        emit_event(
            RESYNC_EVENT,
            component="worker",
            operation="resync",
            outcome="replayed",
            count=replayed,
            index=self._envelope.worker_index,
            incarnation=self._envelope.incarnation,
        )

    def _clear_acked(self, frame: Frame) -> None:
        event_ids = cast(Mapping[str, object], frame.header["body"])["event_ids"]
        for incarnation, n in cast(list[tuple[str, int]], event_ids):
            slot = self._outbox_of.get(n)
            if incarnation != self._envelope.incarnation or slot is None:
                continue
            del self._outbox_of[n]
            del self._sent_at[n]
            self._presented_at.pop(n, None)
            outbox = self._outboxes[slot]
            del outbox[n]
            if not outbox:
                del self._outboxes[slot]

    def unacked(self, slot: str) -> tuple[Mapping[str, object], ...]:
        """The slot's obligations main has not acked, oldest first."""
        return tuple(self._outboxes.get(slot, {}).values())

    async def close(self) -> None:
        """Stop every body still running; their commands go unanswered."""
        runners = tuple(self._runners.values())
        for runner in runners:
            runner.cancel()
        await asyncio.gather(*runners, return_exceptions=True)


def _dropped(message_type: str) -> bool:
    """Test-only (C2 §8 H6, S8): `drop_frame` loses this frame at the stream's end."""
    seams = lifecycle_seams.SEAMS
    return not seams.idle() and seams.drops(message_type)


class ConversationHost(Protocol):
    """What this process hosts over its executor (`WorkerHost`)."""

    @property
    def stopped(self) -> bool:
        """Main's `shutdown` ran to its end here: what the process hosted is closed."""
        ...

    def install(self) -> None: ...

    def fence_off(self) -> None: ...

    async def abandon(self) -> None: ...

    async def close(self) -> None: ...


class WorkerService:
    """Warm this process once, and answer `hello` from the moment it starts.

    `hello` is answered throughout the warm-up, with `warm: false` and each
    check's state, so the server can tell a worker still warming from one that
    failed. A check that failed stays failed: the server replaces the process.
    """

    def __init__(
        self,
        socket_path: Path,
        *,
        index: int,
        worker_count: int,
        boot_id: str | None = None,
        beacon: stalls.LoopBeacon | None = None,
        heartbeat_interval_s: float = 0.125,
        stall_threshold_s: float = 1.0,
        capture: ObservabilityConfig | None = None,
        build_version: str = "0.1.0",
        host: Callable[[CommandExecutor], ConversationHost] | None = None,
        main_lost: Callable[[], None] | None = None,
        parent_pid: int | None = None,
    ) -> None:
        """`main_lost` hears at once, before any await, that main is gone: its stream
        ended unasked, or the parent this process started under (`parent_pid`, watched
        from `run` on) is not its parent any more. Never after a `shutdown` that ran to
        its end: that end is expected, and the process ends its own way. A `shutdown`
        received and still running is no such end, and a parent lost after one is heard.
        """
        if not 1 <= index <= worker_count:
            raise ValueError(f"worker index must be between 1 and {worker_count}")
        self._socket_path = socket_path
        self._index = index
        self._worker_count = worker_count
        self._incarnation = uuid.uuid4().hex
        # A worker nobody spawned has a boot of its own: every command is foreign.
        self._executor = CommandExecutor(
            ControlEnvelope(
                boot_id=boot_id or uuid.uuid4().hex,
                worker_index=index,
                incarnation=self._incarnation,
            ),
            worker_count=worker_count,
        )
        self._beacon = beacon
        self._heartbeat_interval_s = heartbeat_interval_s
        self._stall_threshold_s = stall_threshold_s
        self._capture_config = capture
        self._build_version = build_version
        self._capture: CaptureRuntime | None = None
        self._host = None if host is None else host(self._executor)
        self._warm = False
        self._checks: dict[str, str] = {"warmup": "starting", "inference": "starting"}
        self._certificates_ready = asyncio.Event()
        self._connections: set[asyncio.StreamWriter] = set()
        self._main_lost = asyncio.Event()
        self._on_main_lost = main_lost
        self._parent_pid = parent_pid
        self._stopping = False
        #: Main said `shutdown`; whether it finished is the host's to say (`stopped`).
        self._told_to_stop = False
        self._exit_armed = False

    @property
    def executor(self) -> CommandExecutor:
        """Where this worker's control commands run."""
        return self._executor

    async def _warm_locally(self, durations_ms: dict[str, float]) -> None:
        stand_in = _stand_in_warmup()
        if stand_in is not None:
            reported = await asyncio.to_thread(stand_in, self._index)
            for name, duration in reported.items():
                if not 0 < len(name) <= 64:
                    raise ValueError("worker warm-up check name is invalid")
                durations_ms[name] = max(0.0, float(duration))
                self._checks[name] = "ready"
            del self._checks["warmup"]
            return
        for name, action in _warmup_steps():
            self._checks[name] = "starting"
            started = time.monotonic()
            try:
                await asyncio.to_thread(action)
            except Exception:
                self._checks[name] = "failed"
                raise
            durations_ms[name] = (time.monotonic() - started) * 1000
            self._checks[name] = "ready"
            if name == "certificates":
                self._certificates_ready.set()
        del self._checks["warmup"]

    async def _hear_from_inference(self, durations_ms: dict[str, float]) -> None:
        """Wait, bounded, for the shared inference service to answer warm."""
        socket_path = os.environ.get("THERAPY_INFERENCE_SOCKET")
        if not socket_path:
            raise InferenceUnavailable("not_configured")
        started = time.monotonic()
        deadline = started + _inference_warm_timeout_s()
        client = InferenceClient(socket_path, deadline_s=5.0)
        try:
            if not await client.wait_warm(within_s=max(0.0, deadline - time.monotonic())):
                raise InferenceUnavailable("not_warm")
        finally:
            await client.close()
        durations_ms["inference"] = (time.monotonic() - started) * 1000
        self._checks["inference"] = "ready"
        try:
            from therapy.knowledge.context import warm_semantic_anchors

            await asyncio.to_thread(warm_semantic_anchors)
        except Exception:
            pass

    async def _warm_process(self) -> None:
        durations_ms: dict[str, float] = {}
        started = time.monotonic()
        error: Exception | None = None
        active = "warmup"
        try:
            if self._capture_config is not None:
                self._capture = await start_capture(
                    self._capture_config,
                    build_version=self._build_version,
                    recover=False,
                    incarnation=self._incarnation,
                )
            await self._warm_locally(durations_ms)
            if _in_test_mode():
                # Nothing here ever asks it: speech is the pipeline's stand-ins'.
                self._checks["inference"] = "not_applicable"
            else:
                active = "inference"
                await self._hear_from_inference(durations_ms)
            await asyncio.to_thread(_declare_serving, self._index, self._incarnation)
        except Exception as exc:
            error = exc
            if "failed" not in self._checks.values():
                self._checks[active] = "failed"
        emit_event(
            WARM_EVENT,
            severity=logging.INFO if error is None else logging.ERROR,
            component="worker",
            operation="startup",
            outcome="success" if error is None else "error",
            duration_ms=round((time.monotonic() - started) * 1000, 3),
            error_type=None if error is None else type(error).__name__,
            index=self._index,
            incarnation=self._incarnation,
            pid=os.getpid(),
            phase_ms=",".join(
                f"{name}={duration:.1f}" for name, duration in durations_ms.items()
            ),
            rss_mb=_rss_mb(),
        )
        # Last: the server reads `warm` and must find the record already written.
        self._warm = error is None

    async def _answer(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        self._connections.add(writer)
        controls = False
        try:
            while True:
                frame = await read_frame(reader, worker_count=self._worker_count)
                if frame.header["type"] != "hello":
                    # Main's stream is the one carrying this boot's word, never
                    # another boot's, which is refused and ends nothing here.
                    if frame.header["boot_id"] == self._executor.envelope.boot_id:
                        controls = True
                        self._told_to_stop |= frame.header["type"] == "shutdown"
                        if frame.header["type"] == "negotiate":
                            trace = control_offer_trace(frame.header["trace"])
                            if trace is not None:
                                stamp_offer("worker_received", trace=trace)
                    # Nothing yields here: a body never overtakes a prefix that came.
                    self._executor.admit(frame, writer)
                    continue
                await write_frame(
                    writer,
                    {
                        "type": "hello",
                        # Echoed, so the asker can tell this answer from an earlier one's.
                        **({"id": frame.header["id"]} if "id" in frame.header else {}),
                        "v": PROTOCOL_VERSION,
                        "warm": self._warm,
                        "pid": os.getpid(),
                        "index": self._index,
                        "incarnation": self._incarnation,
                        # Main refuses a worker of another boot by this (C2 §3).
                        "boot_id": self._executor.envelope.boot_id,
                        "checks": dict(self._checks),
                    },
                    worker_count=self._worker_count,
                )
        except (OSError, ProtocolError):
            pass
        finally:
            self._connections.discard(writer)
            if controls and not self._stopping:
                self._lose_main(self._how_main_ended())
            writer.close()
            with suppress(OSError):
                await writer.wait_closed()

    def _how_main_ended(self) -> _MainLost:
        """Only a `shutdown` whose body finished makes main's end an ordered one."""
        if self._host is not None and self._host.stopped:
            return "after_shutdown"
        return "during_shutdown" if self._told_to_stop else "lost"

    def _lose_main(self, outcome: _MainLost) -> None:
        """Main is gone, or said stop and closed its stream: fence first, then end (§3).

        The bound is armed before anything that can block, a log line to a stdout
        nobody reads included; then every fence; then the report. After an ordered
        end, a later loss (a new parent) still arms the bound for what is left.
        """
        ordered = outcome == "after_shutdown"
        if self._main_lost.is_set():
            if not ordered and not self._exit_armed:
                self._arm_exit()
                self._report_main_lost(outcome)
            return
        if not ordered:
            self._arm_exit()
        # This process's, whether or not it hosts anything: nothing durable from now.
        write_fence.WRITES.revoke()
        if self._host is not None:
            self._host.fence_off()
        self._main_lost.set()
        self._report_main_lost(outcome)

    def _arm_exit(self) -> None:
        self._exit_armed = True
        if self._on_main_lost is not None:
            self._on_main_lost()

    def _report_main_lost(self, outcome: _MainLost) -> None:
        emit_event(
            MAIN_LOST_EVENT,
            severity=logging.INFO if outcome == "after_shutdown" else logging.WARNING,
            component="worker",
            operation="control",
            outcome=outcome,
            index=self._index,
            incarnation=self._incarnation,
        )

    async def _watch_the_parent(self, parent_pid: int) -> None:
        """C2 §3: reparented, this process has lost whoever started it, stream or not."""
        while os.getppid() == parent_pid:
            await asyncio.sleep(_PARENT_POLL_S)
        self._lose_main("parent_changed")

    async def _refill_certificates(self) -> None:
        """Keep this pid's certificate pool inside its age limit while idle."""
        await self._certificates_ready.wait()
        while True:
            await asyncio.sleep(_CERTIFICATE_REFILL_S)
            await asyncio.to_thread(_refill_certificate_pool)

    async def _watch_this_loop(self) -> None:
        """Hold the stall watch open; its heartbeat is also the supervisor's beat."""
        async with stalls.watch_event_loop_stalls(
            threshold_s=self._stall_threshold_s,
            poll_s=self._heartbeat_interval_s * 2,
            beacon=self._beacon,
            watched=stalls.WatchedLoop(self._index, self._incarnation, os.getpid()),
        ):
            await asyncio.Event().wait()

    async def run(self) -> None:
        """Beat, bind the control socket, warm, and serve until cancelled."""
        background = [
            asyncio.create_task(self._watch_this_loop(), name="worker-loop-watch")
        ]
        # Watched to the very end: a parent lost while the rest unwinds still counts.
        parent_watch = (
            None
            if self._parent_pid is None
            else asyncio.create_task(
                self._watch_the_parent(self._parent_pid), name="worker-parent-watch"
            )
        )
        if self._host is not None:
            self._host.install()
        self._socket_path.unlink(missing_ok=True)
        server = await asyncio.start_unix_server(
            self._answer, path=str(self._socket_path)
        )
        background += [
            asyncio.create_task(self._warm_process(), name="worker-warmup"),
            asyncio.create_task(
                self._refill_certificates(), name="worker-certificate-refill"
            ),
            asyncio.create_task(self._executor.pulse(), name="worker-control-pulse"),
        ]
        try:
            # Not `serve_forever`: cancelled, it waits for connections only main can
            # close, and nothing below would run until SIGKILL (R22). Main's stream
            # ending is the other way out.
            await self._main_lost.wait()
        finally:
            self._stopping = True
            server.close()
            for task in background:
                task.cancel()
            await asyncio.gather(*background, return_exceptions=True)
            if self._host is not None:
                if self._main_lost.is_set():
                    await self._host.abandon()
                else:
                    await self._host.close()
            from therapy.perception.ser_switch import emotion_enabled

            if emotion_enabled(os.environ):
                await _finish_emotion_readings()
            await self._executor.close()
            if self._capture is not None:
                await self._capture.close()
            # Last, so main hears how the conversations above ended.
            for writer in tuple(self._connections):
                writer.close()
            await server.wait_closed()
            self._socket_path.unlink(missing_ok=True)
            if parent_watch is not None:
                parent_watch.cancel()
                with suppress(asyncio.CancelledError):
                    await parent_watch
