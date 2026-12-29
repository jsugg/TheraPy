"""Broad-plane JSON logging and the third-party logger policy.

Every broad log line is one newline of JSON carrying ONLY the fixed
fields. Free-form interpolated messages are not part of this surface: owned
code emits fixed events through `emit_event()`; third-party loggers are
constrained by `THIRD_PARTY_LOGGER_POLICY`, and a global DEBUG setting can
never re-enable them (each policy logger gets an explicit level plus a
policy filter that ignores the root level).

Stack traces appear only for unexpected owned-code failures, with paths
normalized to package-relative form and exception messages/arguments
filtered out — only the exception class name survives (`error.type`).
"""

from __future__ import annotations

import json
import logging
import platform
import sys
import time
import traceback
import uuid
from collections.abc import Sequence
from typing import Final, Literal

from therapy.observability import clock
from therapy.observability.capture_policy import METADATA_LOGGER_NAME
from therapy.observability.context import TraceContext
from therapy.observability.loop_heartbeat import MAX_WORKER_LOOPS

BROAD_LOGGER_NAME: Final = "therapy.broad"

#: Random per process.
SERVICE_INSTANCE_ID: Final = uuid.uuid4().hex

#: Why a live conversation was retired: the `retire{cause}` vocabulary of the
#: C2 lifecycle plus this process's own teardown reasons. `cause` is admitted
#: only from this set, the way `priority` is.
RETIREMENT_CAUSES: Final = frozenset(
    {
        "preempted",
        "same_session",
        "disconnect",
        "owner_left",
        "soft_timeout",
        "peer_closed",
        "aborted",
        "shutdown",
    }
)

#: Why the inference service was replaced, beyond an unanswered `hello`: its
#: own verdict that a native call hung. `reason` is admitted only from this set.
INFERENCE_REPLACEMENT_REASONS: Final = frozenset({"wedged"})

#: Why a pipeline retired itself (`voice.pipeline_retired`): it dispatched a
#: reply's voice that never started. `reason` is admitted from this set too.
PIPELINE_RETIREMENT_REASONS: Final = frozenset({"voice_never_started"})

#: A headless job can lose startup, its owned phase, or a durable claim.
RECOVERY_RETIREMENT_REASONS: Final = frozenset(
    {"startup_deadline", "phase_deadline", "claim_fenced"}
)

#: Why a pipeline's cancel was ended without its `CancelFrame` at the sink
#: (`voice.pipeline_cancel_forced`). `reason` is admitted from this set too.
PIPELINE_FORCED_END_REASONS: Final = frozenset({"cancel_never_reached_the_sink"})

#: A streamed reply's milestones (`voice.reply_timing`); `stage` is admitted only from
#: this set, and `capture_mode` and `streaming_mode` only from theirs.
REPLY_TIMING_STAGES: Final = frozenset(
    {
        "stt_done",
        "llm_request_sent",
        "llm_headers",
        "llm_message_start",
        "llm_first_thinking",
        "llm_first_text",
        "s1_grouping",
        "hold_whole_eof",
        "s1_boundary_cut",
        "prefix_qual_done",
        "spec_tts_first_chunk",
        "spec_tts_done",
        "confirm_release_done",
        "llm_ttft",
        "s1_ready",
        "llm_eof",
        "qualifier_done",
        "tts_headers",
        "first_pcm_sent",
        "floor_hold_parked",
        "barge_in",
    }
)
REPLY_CAPTURE_MODES: Final = frozenset({"manual", "hands_free", "text"})
REPLY_PATHS: Final = frozenset({"gated", "native", "whole"})
REPLY_STREAMING_MODES: Final = frozenset({"off", "ptt", "on"})

#: Why a held turn was refused or left to retry (`voice.turn_admission_sent`).
AUDIO_TURN_ADMISSION_REASONS: Final = frozenset(
    {
        "empty",
        "unheard",
        "too_long",
        "unsupported_rate",
        "incomplete",
        "invalid_session",
        "locked",
        "conversation_deleted",
        "storage_full",
        "storage_unavailable",
    }
)

#: Every value `reason` is admitted with.
_ADMITTED_REASONS: Final = (
    INFERENCE_REPLACEMENT_REASONS
    | PIPELINE_RETIREMENT_REASONS
    | PIPELINE_FORCED_END_REASONS
    | RECOVERY_RETIREMENT_REASONS
    | AUDIO_TURN_ADMISSION_REASONS
)

#: Which due-time rule picked a unit for the inference service's speech slot
#: (D2): words on screen, a live or departing wait past its cap, live work by due
#: time, then departing, then background. `rule` is admitted only from this set.
INFERENCE_DISPATCH_RULES: Final = frozenset(
    {"shown", "waited_w", "waited_w_dep", "due_time", "departing", "background"}
)

#: The inference service's native calls, as `inference.request` names them;
#: `suspect_operation` is admitted only from this set.
INFERENCE_NATIVE_OPERATIONS: Final = frozenset(
    {"transcribe", "prepare", "synthesize", "embed"}
)

#: Explicit policy per third-party logger: `disabled` drops all
#: records; an int is a fixed minimum level that DEBUG cannot lower.
#: Pipecat's Loguru output is disabled separately at `load_pipecat()`.
THIRD_PARTY_LOGGER_POLICY: Final[dict[str, str | int]] = {
    "uvicorn.access": "disabled",  # concrete paths/queries; replaced in O2
    "uvicorn": logging.WARNING,
    "uvicorn.error": logging.WARNING,
    "fastapi": logging.WARNING,
    "starlette": logging.WARNING,
    "httpx": logging.WARNING,
    "httpcore": logging.WARNING,
    "websockets": logging.WARNING,
    "websockets.client": logging.WARNING,
    "websockets.protocol": logging.WARNING,
    "anthropic": logging.WARNING,
    "openai": logging.WARNING,
    "multipart": logging.WARNING,
    "PIL": logging.WARNING,
    "pymupdf": logging.WARNING,
    "fitz": logging.WARNING,
    "pytesseract": logging.WARNING,
    "cryptography": logging.WARNING,
    "opentelemetry": logging.WARNING,
    "opentelemetry.sdk": logging.WARNING,
    "opentelemetry.exporter": logging.WARNING,
    "aiortc": logging.WARNING,
    "aioice": "disabled",  # logs ICE candidates/addresses
}

#: What `logging` itself puts on every record. Asked of the logging module
#: rather than hardcoded, so a new stdlib field (`taskName` arrived in 3.12)
#: is never mistaken for caller-supplied data. `message`/`asctime` are added
#: by formatters, not the constructor, so they are named explicitly.
_RESERVED_RECORD_ATTRS: Final = frozenset(
    logging.LogRecord("", 0, "", 0, "", None, None).__dict__
) | {"message", "asctime"}

#: Booleans and names this module sets on the record for its own downstream
#: filters and formatter to read — never caller data. `BroadJsonFormatter`
#: consumes them and emits none of them, so these are exactly the keys on which
#: the two sinks legitimately disagree: harmless over OTLP, absent from the
#: fixed stdout schema. Named once so the allowlist and the test that
#: compares the sinks cannot drift apart.
INTERNAL_RECORD_FIELDS: Final = frozenset(
    {"event_name", "rate_limited", "rate_limit_escalation", "owned_failure"}
)

_ALLOWED_EVENT_FIELDS: Final = frozenset(
    {
        "component",
        "operation",
        "outcome",
        "priority",
        "duration_ms",
        "queue_ms",
        # The part of an inference request's `queue_ms` a scheduling rule held
        # it at the head of its lane (a live decode or a live recall going
        # first), apart from waiting behind other work. A duration, no content;
        # not `held_ms`, which names signals with a duration each.
        "policy_hold_ms",
        # The in-worker execution time of a sync endpoint wrapped in
        # `_stamps_thread_phase` (`src/therapy/server/app.py`). Read against
        # `duration_ms` on the same line it splits a slow request into worker
        # work versus wait-to-reach-the-worker; absent when the endpoint is not
        # wrapped or the clock refused the interval.
        "handler_exec_ms",
        # The other half of the same split: arrival to worker-thread entry. A
        # sync endpoint that reports a large `duration_ms` against a tiny
        # `handler_exec_ms` has spent the difference somewhere, and until this
        # existed nothing said whether that somewhere was the wait for a thread.
        # Present on the same lines as `handler_exec_ms` and absent for the same
        # reasons (unwrapped endpoint, or the clock refusing the interval).
        "handler_wait_ms",
        "error.type",
        "retry_count",
        "count",
        "suppressed_count",
        "trace_id",
        "span_id",
        # Where the loop was when it stopped. The whole point of sampling a
        # stalled thread is to answer that, and without this the answer was
        # worked out and then thrown away.
        "stalled_in",
        # What the app believed was still happening when it gave up on a turn.
        # Same reasoning as `stalled_in`: refusing a turn is the app saying
        # nobody was working on it, and the one question worth asking then is
        # which of the things it watches had gone quiet. Without this the
        # answer is computed on the way to the decision and thrown away.
        "held_by",
        # How long the app really waited, and which of the things it watches
        # spent that time holding the wait open. `held_by` above turned out to
        # answer neither: it is sampled at the instant the wait ends, and a wait
        # that ends on quiet is quiet at that instant by construction, so it
        # reported an empty set every time no matter what had held it. These two
        # are accumulated across the whole wait instead. Both are bounded the
        # same way `held_by` is — a duration, and a fixed set of signal names
        # from this repository with a duration each.
        "waited_total_ms",
        "held_ms",
        # Where a duration that breached a budget was spent. `duration_ms` says
        # a leg was slow and nothing about which part of it was; the phases are
        # measured on the way to that total and were being thrown away, which is
        # the same loss `held_ms` above was added to stop. Bounded identically —
        # a fixed set of phase names from this repository with a duration each,
        # written by the code that owns the phases and never by a caller. The
        # spans that already time these phases are not an answer: the isolated
        # test servers export owned events only, so a span-only breakdown is
        # absent from exactly the runs whose breaches need reading.
        "phase_ms",
        # A replayed held turn, measured: payload size, its duration versus how
        # long the chunks took to arrive, whether warm-up silence led, and the
        # loudest sample. All of it computed by the server from its own buffers
        # — no content — so a refusal can say whether the recording carried any
        # speech at all, instead of asserting a loss nobody measured.
        "held_bytes",
        "audio_seconds",
        "capture_producer",
        "capture_reason",
        "capture_ua_ch",
        "track_rate_hz",
        "context_rate_hz",
        "stored_turn_id",
        "silence_count",
        "splice_count",
        "grid_step_count",
        "flat_pause_count",
        "capture_kind",
        "browser_family",
        "span_seconds",
        "warmed_up",
        "peak_abs",
        # The replay's energy shape across 40 buckets, one number each, comma-
        # joined like `phase_ms` and bounded the same way: a fixed number of
        # measurements, computed here, no content.
        "rms_profile",
        # The file name of a model artifact this process just read: a constant
        # of the deployment (`silero_vad.onnx`), never a path or user content.
        # Without it a request-path load says something was built but not what.
        "artifact",
        # CPU the reporting thread itself spent on a build, beside its wall
        # `duration_ms`: a build that waited on others reads long on the wall
        # and short here, one that held the CPU (or the GIL) reads long on both.
        "cpu_ms",
        # GC pause the reporting thread paid during the same build.
        "gc_ms",
        # Which threads of this process spent CPU across the same window, as
        # `thread-name:ms` pairs; names are deployment constants, never content.
        "cpu_by_thread",
        # The instant an event is about, on `CLOCK_MONOTONIC` in nanoseconds --
        # for `event_loop.stalled`, the last heartbeat before the stall. That
        # clock is one clock for every process in the container, so this is
        # what joins a server event to the supervisor's out-of-process
        # `event_loop.stall_dump` of the same stall. A clock reading, no content.
        "monotonic_ns",
        # Codec revisions only; malformed peer values are fixed labels, not text.
        "expected_version",
        "received_version",
        # Which endpoint was being served when a request failed. The ROUTE
        # TEMPLATE — `/api/sessions/{session_id}` — never the concrete target:
        # `uvicorn.access` is disabled a few lines above precisely because a
        # real path and its query carry the user's content, and a template
        # carries none of it. It is a constant of this repository, so the
        # `stalled_in` reasoning holds unchanged. Without it a 500 is a class
        # name with nothing attached, and every endpoint's failure reads the
        # same.
        "http.route",
        # Where this process was listening. Chosen by whoever started the
        # server, never by anyone talking to it, so it is in the same class as
        # `http.route` — a constant of the deployment, carrying nothing a user
        # owns. It is here because several servers of this repository run at
        # once: the container's, and one per test that wants its own. A failure
        # names a port; without this the logs name nothing, and matching them by
        # anything else has already produced one confident diagnosis of the
        # wrong server.
        "listening_on",
        # Which turn an event is about. Unlike everything above it, the value
        # arrives from the client, so it is admitted on shape alone: a
        # canonical UUID or nothing (`emit_event` drops anything else). That
        # keeps it in the same class as `trace_id` — an opaque correlator with
        # no room for content — rather than trusting a peer to send one. Two
        # utterances in flight is the ordinary case, and without this a refusal
        # cannot be matched to the recording it refused.
        # The status code the server's own handler produced. Chosen by this
        # process, never by the client, so it carries nothing user-owned; it
        # exists because "the client saw the connection die" and "the handler
        # answered with a failure" are different defects that today read
        # identically once the request never completes cleanly.
        "http.status",
        # Which protocol message a data-channel event is about. A `type` this
        # server itself composed, from a fixed set in `pipeline.py`, so it sits
        # with `http.route` rather than with anything a peer sends. Without it
        # the event can say a message reached the wire and not which, and the
        # one question it exists to answer is about a particular message.
        "message_class",
        # Which peer connection a data-channel event happened on. Minted by
        # this process (`connection.py`, `f"{name}-{uuid4().hex}"`), never by
        # the client, so it sits with `http.route`. An epoch can launch three
        # pipelines in six seconds; without this a send event cannot say which
        # of them it belonged to, which is the first question asked of a reply
        # that was written and never arrived.
        "pc_id",
        "transport_id",
        # Why a conversation was retired, from `RETIREMENT_CAUSES` only, and
        # the peer that replaced it, minted here like `pc_id`. A retirement
        # that names neither cannot be told apart from a preemption, which is
        # the one question asked when a live conversation stops.
        "cause",
        "replaced_by_pc_id",
        "turn_id",
        "execution_id",
        "session_id",
        # Which answer a push announced. The landing id is minted here like
        # `pc_id`; the stored turn ids are this store's integers; the client
        # turn ids are admitted on shape alone, each like `turn_id`. All three
        # are comma-joined, so one push covering several turns says which.
        "landing_id",
        "assistant_turn_ids",
        "turn_ids",
        # Which conversation worker an event is about: its configured slot,
        # 1..`THERAPY_VOICE_WORKERS`, and the random hex id its process made
        # for itself at start. Both are minted here, never by a user; a worker
        # is never identified by whom it serves.
        "index",
        "incarnation",
        # Which conversation slot main reserved an attempt as: a counter main
        # mints, never reused within its process, so it names no user either.
        "slot",
        # The reporting process's own pid, which the supervisor's stall dump
        # records name too: what joins a worker's warm-up to its dumps.
        "pid",
        # The reporting process's resident memory, in MiB; a measurement.
        "rss_mb",
        # How much input one unit of native inference work was given, in its
        # operation's own unit: samples to decode, characters to prepare or to
        # synthesize in one batch, texts in one recall chunk. A count, never the
        # input; it says whether a hang was the input's size or the model's.
        "input_size",
        # Why inference or a pipeline was stopped, from the fixed reason sets.
        "reason",
        # How the inference service's one speech slot served a unit of work
        # (D7): the rule that picked it, from `INFERENCE_DISPATCH_RULES` only;
        # which unit of its request it was; how long it waited for the slot and
        # how late past its due time it started. On `inference.request`, the
        # worst of each over the request's units, the time its native calls ran
        # beside another call, and (`count`) how many units it took. Durations
        # and counts the service measured, no content.
        "rule",
        "unit",
        "slot_wait_ms",
        "due_miss_ms",
        "overlap_ms",
        # A liveness report's own question: how long it took to be answered or
        # given up on. A duration the supervisor measured, no content.
        "probe_ms",
        "probe_end_ns",
        # The native call a lent slot runs beside, past its suspect time, from
        # `INFERENCE_NATIVE_OPERATIONS` only.
        "suspect_operation",
        # A streamed reply's milestone and the capture and flag it ran under, each
        # from a fixed set: timing for the hands-free quiet window, never content.
        "stage",
        "path",
        "llm_connection_reused",
        "ws_connect_ms",
        "auth_checks_ms",
        "auth_checks_count",
        "commit_wait_ms",
        "ws_close_ms",
        "piece_count",
        "pcm_bytes",
        "attempt_id",
        "body_read_ms",
        "queue_wait_ms",
        "infer_ms",
        "voice_timing_read_ms",
        "body_bytes",
        "decision",
        "status",
        "provenance",
        "capture_mode",
        "streaming_mode",
    }
)


class _PolicyFilter(logging.Filter):
    """Pins a third-party logger to its policy regardless of global level."""

    def __init__(self, minimum: int | None) -> None:
        super().__init__()
        self._minimum = minimum  # None = disabled

    def filter(self, record: logging.LogRecord) -> bool:
        if self._minimum is None:
            return False
        return record.levelno >= self._minimum


def apply_third_party_policy() -> None:
    """Idempotent; called by the bootstrap before the app imports."""
    for name, policy in THIRD_PARTY_LOGGER_POLICY.items():
        logger = logging.getLogger(name)
        for existing in list(logger.filters):
            if isinstance(existing, _PolicyFilter):
                logger.removeFilter(existing)
        if policy == "disabled":
            logger.addFilter(_PolicyFilter(None))
            logger.setLevel(logging.CRITICAL)
            logger.propagate = False
        else:
            level = int(policy)
            logger.addFilter(_PolicyFilter(level))
            logger.setLevel(level)


def _relative_path(path: str) -> str:
    """Normalize traceback paths to package-relative form."""
    for marker in ("/site-packages/", "/src/", "/lib/python"):
        index = path.rfind(marker)
        if index != -1:
            return path[index + len(marker) :].lstrip("/")
    return path.rsplit("/", 1)[-1]


def _filtered_stack(exc: BaseException) -> list[str]:
    """Frames only — no exception message, no locals, no arguments."""
    frames: list[str] = []
    for frame in traceback.extract_tb(exc.__traceback__):
        frames.append(f"{_relative_path(frame.filename)}:{frame.lineno}:{frame.name}")
    return frames


class BroadJsonFormatter(logging.Formatter):
    """One fixed-schema JSON object per line."""

    def __init__(
        self,
        *,
        service_name: str = "therapy",
        service_version: str = "0.0.0",
        environment: str = "development",
        resource: dict[str, str] | None = None,
    ) -> None:
        super().__init__()
        self._static = {
            "service.name": service_name,
            "service.version": service_version,
            "service.instance.id": SERVICE_INSTANCE_ID,
            "deployment.environment": environment,
            "runtime.python": platform.python_version(),
            # extra safe process-constant resource fields:
            # build revision, pipecat/vendor version, capture mode/backend,
            # pinned schema version, secret-free config fingerprint.
            **(resource or {}),
        }

    def format(self, record: logging.LogRecord) -> str:
        if record.name == METADATA_LOGGER_NAME:
            return record.getMessage()
        payload: dict[str, object] = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created))
            + f".{int(record.msecs):03d}Z",
            "severity": record.levelname,
            "event.name": getattr(record, "event_name", record.getMessage()),
            **self._static,
        }
        for field in _ALLOWED_EVENT_FIELDS:
            value = getattr(record, field.replace(".", "_"), None)
            if field == "path" and not _reply_path(value):
                continue
            if value is not None:
                payload[field] = value
        if record.exc_info and record.exc_info[1] is not None:
            exc = record.exc_info[1]
            payload["error.type"] = type(exc).__name__
            if getattr(record, "owned_failure", False):
                payload["stack"] = _filtered_stack(exc)
        return json.dumps(payload, sort_keys=True, ensure_ascii=False)


class RateLimitFilter(logging.Filter):
    """Bound repeated events while preserving material duration escalations.

    Opt-in, per record: owned code passes `rate_limited=True` to `emit_event()`
    for events it expects to repeat, and `RootPolicyFilter` sets it on every
    third-party passthrough. Ordinarily at most one record per event name passes
    each interval. A record that also opts into escalation passes inside the
    window when its numeric `duration_ms` is at least twice the largest duration
    previously passed in that window, then starts a new window at that duration.
    The doubling rule bounds escalation passes to logarithmically many in the
    maximum-to-initial duration ratio.

    Suppressed repeats are not lost. When the next record passes, it carries
    the total as `count = suppressed + 1` — except a record that opts into
    escalation, whose `count` describes that one instance (a stall's stack
    samples) and is kept; its suppressed tally goes to `suppressed_count`,
    present only when positive.

    Must therefore run **after** `RootPolicyFilter`, which is what assigns the
    `event_name` this keys on; both handlers add them in that order.
    """

    def __init__(self, interval_seconds: float = 30.0) -> None:
        super().__init__()
        self._interval = interval_seconds
        self._last: dict[str, float] = {}
        self._max_duration: dict[str, float] = {}
        self._suppressed: dict[str, int] = {}

    def filter(self, record: logging.LogRecord) -> bool:
        if not getattr(record, "rate_limited", False):
            return True
        name = getattr(record, "event_name", record.getMessage())
        if name == "ser.sidecar_state":
            # Loss and recovery can both happen inside one rate-limit window.
            state = getattr(record, "outcome", None)
            if state in ("starting", "ready", "degraded", "stopped"):
                name = f"{name}.{state}"
        now = clock.now()
        last = self._last.get(name)
        duration = self._duration(record)
        inside_window = last is not None and now - last < self._interval
        previous_max = self._max_duration.get(name)
        escalating = bool(getattr(record, "rate_limit_escalation", False))
        escalates = (
            inside_window
            and escalating
            and duration is not None
            and previous_max is not None
            and duration >= previous_max * 2
        )
        if inside_window and not escalates:
            self._suppressed[name] = self._suppressed.get(name, 0) + 1
            return False
        suppressed = self._suppressed.pop(name, 0)
        if suppressed:
            # Decided from the record's own flag, never from its fields: each
            # handler runs its own filter on the same record, after another may
            # have rewritten `count`.
            if escalating:
                record.suppressed_count = suppressed
            else:
                record.count = suppressed + 1
        self._last[name] = now
        if duration is None:
            self._max_duration.pop(name, None)
        else:
            self._max_duration[name] = duration
        return True

    @staticmethod
    def _duration(record: logging.LogRecord) -> float | None:
        value = getattr(record, "duration_ms", None)
        if isinstance(value, bool) or not isinstance(value, int | float):
            return None
        return float(value)


def _reply_path(value: object) -> bool:
    # Third-party records can also carry a "path" (e.g. a request URL).
    return isinstance(value, str) and value in REPLY_PATHS


def broad_logger() -> logging.Logger:
    return logging.getLogger(BROAD_LOGGER_NAME)


def emit_event(
    event_name: str,
    *,
    severity: int = logging.INFO,
    component: str,
    operation: str,
    outcome: str,
    priority: str | None = None,
    duration_ms: float | None = None,
    queue_ms: float | None = None,
    policy_hold_ms: float | None = None,
    handler_exec_ms: float | None = None,
    handler_wait_ms: float | None = None,
    error_type: str | None = None,
    retry_count: int | None = None,
    count: int | None = None,
    rate_limited: bool = False,
    rate_limit_escalation: bool = False,
    exc: BaseException | None = None,
    owned_failure: bool = False,
    stalled_in: str | None = None,
    held_by: str | None = None,
    waited_total_ms: float | None = None,
    held_ms: str | None = None,
    phase_ms: str | None = None,
    http_route: str | None = None,
    http_status: int | None = None,
    turn_id: str | None = None,
    execution_id: str | None = None,
    session_id: str | None = None,
    landing_id: str | None = None,
    assistant_turn_ids: Sequence[int] | None = None,
    turn_ids: Sequence[str] | None = None,
    trace_context: TraceContext | None = None,
    listening_on: str | None = None,
    message_class: str | None = None,
    pc_id: str | None = None,
    transport_id: int | None = None,
    cause: str | None = None,
    replaced_by_pc_id: str | None = None,
    held_bytes: int | None = None,
    audio_seconds: float | None = None,
    capture_producer: str | None = None,
    capture_reason: str | None = None,
    capture_ua_ch: str | None = None,
    track_rate_hz: int | None = None,
    context_rate_hz: int | None = None,
    stored_turn_id: int | None = None,
    silence_count: int | None = None,
    splice_count: int | None = None,
    grid_step_count: int | None = None,
    flat_pause_count: int | None = None,
    capture_kind: Literal["unknown"] | None = None,
    browser_family: Literal["unknown"] | None = None,
    span_seconds: float | None = None,
    warmed_up: bool | None = None,
    peak_abs: int | None = None,
    rms_profile: str | None = None,
    artifact: str | None = None,
    cpu_ms: float | None = None,
    gc_ms: float | None = None,
    cpu_by_thread: str | None = None,
    monotonic_ns: int | None = None,
    expected_version: int | None = None,
    received_version: int | Literal["missing", "invalid"] | None = None,
    index: int | None = None,
    incarnation: str | None = None,
    slot: int | None = None,
    pid: int | None = None,
    rss_mb: float | None = None,
    input_size: int | None = None,
    reason: str | None = None,
    rule: str | None = None,
    unit: int | None = None,
    slot_wait_ms: float | None = None,
    due_miss_ms: float | None = None,
    overlap_ms: float | None = None,
    probe_ms: float | None = None,
    probe_end_ns: int | None = None,
    suspect_operation: str | None = None,
    stage: str | None = None,
    path: str | None = None,
    llm_connection_reused: bool | None = None,
    ws_connect_ms: float | None = None,
    auth_checks_ms: float | None = None,
    auth_checks_count: int | None = None,
    commit_wait_ms: float | None = None,
    ws_close_ms: float | None = None,
    piece_count: int | None = None,
    pcm_bytes: int | None = None,
    attempt_id: str | None = None,
    body_read_ms: float | None = None,
    queue_wait_ms: float | None = None,
    infer_ms: float | None = None,
    voice_timing_read_ms: float | None = None,
    body_bytes: int | None = None,
    decision: str | None = None,
    status: int | None = None,
    provenance: str | None = None,
    capture_mode: str | None = None,
    streaming_mode: str | None = None,
) -> None:
    """The only owned broad-log entry point: fixed name, bounded fields.

    `stalled_in` is a code location — `module.function:lineno`, from the
    stack sampling. It is bounded in shape rather than in value, which is a
    deliberate exception: naming a line of this repository discloses nothing a
    reader of the repository cannot already see, and a stall report that cannot
    say where is the finding we already had.

    `handler_exec_ms` is the time a `_stamps_thread_phase`-wrapped sync endpoint
    spent executing inside its worker thread; it appears only when that endpoint
    stamped both bounds and the clock accepted the interval. Against
    `duration_ms` on the same line it splits a slow request into worker work
    versus wait-to-reach-the-worker, and `handler_wait_ms` measures that wait
    directly rather than leaving it to be inferred from the other two -- the
    subtraction silently folds response-send time into the wait.

    `http_route` is bounded the same way and for the same reason — a route
    TEMPLATE is a constant of this repository; the concrete target it matched
    is the user's and never appears here.

    `turn_id` and `session_id` are the fields whose values come from outside, so they are bounded
    by parsing rather than by provenance: a canonical UUID survives, anything

    else is dropped without comment. A caller that hands over whatever the
    client sent therefore cannot widen this surface by accident, which is the
    only way a correlator like this stays as content-free as `trace_id`.

    `trace_context` pins an attempt's recorded IDs across asynchronous lifecycle
    notifications; when absent, the ambient trace context is used.

    `http_status` is the response code the server itself chose, admitted for
    the same reason as `http_route`: it separates "the handler answered 500"
    from "the client saw the socket die first", which is exactly the fork an
    unreachable-request report has to resolve and nothing else in the fixed
    field set can say.

    `message_class` is the `type` of a protocol message this server itself
    composed — one of a fixed set of constants in this repository, on the same
    footing as `http_route`. Without it a data-channel event can say a message
    reached the wire but not which, which is the whole of what it is for.

    `pc_id` is the peer connection a data-channel event happened on, minted
    by this process and admitted on the same footing as `message_class`. A
    single epoch can carry several connections; without it a send event names
    the message but not the conversation it belonged to.

    `cause` is admitted only from `RETIREMENT_CAUSES`, and `replaced_by_pc_id`
    on the same footing as `pc_id`: together they say why a conversation was
    retired and which connection took its place.

    `landing_id` is minted here, on the same footing as `pc_id`;
    `assistant_turn_ids` are this store's non-negative integers; `turn_ids` are
    bounded like `turn_id`, one canonical UUID at a time. The two id lists are
    written comma-joined.

    `listening_on` is the address this process bound, and it is admitted on the
    same footing as `http_route`: it is chosen by whoever started the server, not
    by anyone talking to it, so it carries nothing a user owns. It earns its place
    because a log that never says where its writer was listening cannot be matched
    to a failure that names only a port — which is not hypothetical here. Several
    servers of this repository run at once during a test lane, and a run was once
    diagnosed against the wrong one of them because directory timestamps were the
    `listening_on` is the address this process bound, and it is admitted on the
    same footing as `http_route`: it is chosen by whoever started the server, not
    by anyone talking to it, so it carries nothing a user owns. It earns its place
    because a log that never says where its writer was listening cannot be matched
    to a failure that names only a port — which is not hypothetical here. Several
    servers of this repository run at once during a test lane, and a run was once
    diagnosed against the wrong one of them because directory timestamps were the
    only thing left to match on.

    `held_bytes` / `audio_seconds` / `span_seconds` / `warmed_up` / `peak_abs`
    describe the replay of a held voice turn in measurements only — counts,
    durations and a signal peak the server computed from its own buffers,
    never content. They exist so an unread held turn says whether its payload
    carried speech at all, instead of first surfacing as a bare refusal.

    `slot` is a conversation slot id main minted, a positive counter like
    `index`, never reused within main's process.

    `input_size` counts what one native inference call was given, never what it
    was; `reason` and `cause` are admitted only from fixed reason sets.

    `rule` and `suspect_operation` are admitted only from
    `INFERENCE_DISPATCH_RULES` and `INFERENCE_NATIVE_OPERATIONS`; `unit` is a
    non-negative unit index; `slot_wait_ms`, `due_miss_ms` and `overlap_ms` are
    durations the inference service measured for its own scheduling; `probe_ms`
    is how long the liveness question behind an unresponsive report took.
    `probe_end_ns` is its monotonic endpoint before any connection-exit grace,
    unlike the report's `monotonic_ns`.
    """
    from therapy.observability.context import active_trace_context

    extra: dict[str, object] = {
        "event_name": event_name,
        "component": component,
        "operation": operation,
        "outcome": outcome,
        "rate_limited": rate_limited,
        "rate_limit_escalation": rate_limit_escalation,
        "owned_failure": owned_failure,
    }
    if priority in ("live_stt", "live_tts", "live_recall", "departing", "background"):
        extra["priority"] = priority
    if duration_ms is not None:
        extra["duration_ms"] = round(duration_ms, 3)
    if queue_ms is not None:
        extra["queue_ms"] = round(queue_ms, 3)
    if policy_hold_ms is not None:
        extra["policy_hold_ms"] = round(policy_hold_ms, 3)
    if handler_exec_ms is not None:
        extra["handler_exec_ms"] = round(handler_exec_ms, 3)
    if handler_wait_ms is not None:
        extra["handler_wait_ms"] = round(handler_wait_ms, 3)
    if error_type is not None:
        extra["error_type"] = error_type
    if retry_count is not None:
        extra["retry_count"] = retry_count
    if count is not None:
        extra["count"] = count
    if stalled_in is not None:
        extra["stalled_in"] = stalled_in
    if held_by is not None:
        extra["held_by"] = held_by
    if waited_total_ms is not None:
        extra["waited_total_ms"] = round(waited_total_ms, 3)
    if held_ms is not None:
        extra["held_ms"] = held_ms
    if phase_ms is not None:
        extra["phase_ms"] = phase_ms
    if http_route is not None:
        extra["http_route"] = http_route
    if http_status is not None:
        extra["http_status"] = http_status
    if listening_on is not None:
        extra["listening_on"] = listening_on
    if message_class is not None:
        extra["message_class"] = message_class
    if pc_id is not None:
        extra["pc_id"] = pc_id
    if transport_id is not None:
        extra["transport_id"] = transport_id
    if cause in RETIREMENT_CAUSES:
        extra["cause"] = cause
    if replaced_by_pc_id is not None:
        extra["replaced_by_pc_id"] = replaced_by_pc_id
    if held_bytes is not None:
        extra["held_bytes"] = held_bytes
    if audio_seconds is not None:
        extra["audio_seconds"] = audio_seconds
    if capture_producer is not None:
        extra["capture_producer"] = capture_producer
    if capture_reason is not None:
        extra["capture_reason"] = capture_reason
    if capture_ua_ch is not None:
        extra["capture_ua_ch"] = capture_ua_ch
    if track_rate_hz is not None:
        extra["track_rate_hz"] = track_rate_hz
    if context_rate_hz is not None:
        extra["context_rate_hz"] = context_rate_hz
    if stored_turn_id is not None and stored_turn_id >= 0:
        extra["stored_turn_id"] = stored_turn_id
    if silence_count is not None:
        extra["silence_count"] = silence_count
    if splice_count is not None:
        extra["splice_count"] = splice_count
    if grid_step_count is not None:
        extra["grid_step_count"] = grid_step_count
    if flat_pause_count is not None:
        extra["flat_pause_count"] = flat_pause_count
    if capture_kind == "unknown":
        extra["capture_kind"] = capture_kind
    if browser_family == "unknown":
        extra["browser_family"] = browser_family
    if span_seconds is not None:
        extra["span_seconds"] = span_seconds
    if warmed_up is not None:
        extra["warmed_up"] = warmed_up
    if peak_abs is not None:
        extra["peak_abs"] = peak_abs
    if rms_profile is not None:
        extra["rms_profile"] = rms_profile
    if artifact is not None:
        extra["artifact"] = artifact
    if cpu_ms is not None:
        extra["cpu_ms"] = round(cpu_ms, 3)
    if gc_ms is not None:
        extra["gc_ms"] = round(gc_ms, 3)
    if cpu_by_thread is not None:
        extra["cpu_by_thread"] = cpu_by_thread
    if monotonic_ns is not None:
        extra["monotonic_ns"] = monotonic_ns
    if expected_version is not None and not isinstance(expected_version, bool):
        if 0 <= expected_version <= 2**31 - 1:
            extra["expected_version"] = expected_version
    if isinstance(received_version, int) and not isinstance(received_version, bool):
        if 0 <= received_version <= 2**31 - 1:
            extra["received_version"] = received_version
    elif received_version in ("missing", "invalid"):
        extra["received_version"] = received_version
    if index is not None and not isinstance(index, bool):
        if 1 <= index <= MAX_WORKER_LOOPS:
            extra["index"] = index
    if incarnation is not None:
        try:
            parsed_incarnation = uuid.UUID(hex=incarnation)
        except ValueError:
            pass
        else:
            if parsed_incarnation.hex == incarnation:
                extra["incarnation"] = incarnation
    if slot is not None and not isinstance(slot, bool) and slot >= 1:
        extra["slot"] = slot
    if pid is not None and not isinstance(pid, bool) and pid > 0:
        extra["pid"] = pid
    if rss_mb is not None and rss_mb >= 0.0:
        extra["rss_mb"] = round(rss_mb, 3)
    if input_size is not None and not isinstance(input_size, bool) and input_size >= 0:
        extra["input_size"] = input_size
    if reason in _ADMITTED_REASONS:
        extra["reason"] = reason
    if rule in INFERENCE_DISPATCH_RULES:
        extra["rule"] = rule
    if unit is not None and not isinstance(unit, bool) and unit >= 0:
        extra["unit"] = unit
    if slot_wait_ms is not None:
        extra["slot_wait_ms"] = round(slot_wait_ms, 3)
    if due_miss_ms is not None:
        extra["due_miss_ms"] = round(due_miss_ms, 3)
    if overlap_ms is not None:
        extra["overlap_ms"] = round(overlap_ms, 3)
    if probe_ms is not None:
        extra["probe_ms"] = round(probe_ms, 3)
    if probe_end_ns is not None:
        extra["probe_end_ns"] = probe_end_ns
    if suspect_operation in INFERENCE_NATIVE_OPERATIONS:
        extra["suspect_operation"] = suspect_operation
    if stage in REPLY_TIMING_STAGES:
        extra["stage"] = stage
    if _reply_path(path):
        extra["path"] = path
    if isinstance(llm_connection_reused, bool):
        extra["llm_connection_reused"] = llm_connection_reused
    if ws_connect_ms is not None:
        extra["ws_connect_ms"] = round(ws_connect_ms, 3)
    if auth_checks_ms is not None:
        extra["auth_checks_ms"] = round(auth_checks_ms, 3)
    if auth_checks_count is not None:
        extra["auth_checks_count"] = auth_checks_count
    if commit_wait_ms is not None:
        extra["commit_wait_ms"] = round(commit_wait_ms, 3)
    if ws_close_ms is not None:
        extra["ws_close_ms"] = round(ws_close_ms, 3)
    if piece_count is not None:
        extra["piece_count"] = piece_count
    if pcm_bytes is not None:
        extra["pcm_bytes"] = pcm_bytes
    if attempt_id:
        try:
            uuid.UUID(attempt_id)
        except ValueError:
            pass
        else:
            extra["attempt_id"] = attempt_id
    if body_read_ms is not None:
        extra["body_read_ms"] = round(body_read_ms, 3)
    if queue_wait_ms is not None:
        extra["queue_wait_ms"] = round(queue_wait_ms, 3)
    if infer_ms is not None:
        extra["infer_ms"] = round(infer_ms, 3)
    if voice_timing_read_ms is not None:
        extra["voice_timing_read_ms"] = round(voice_timing_read_ms, 3)
    if body_bytes is not None:
        extra["body_bytes"] = body_bytes
    if decision in ("commit", "extend", "unavailable"):
        extra["decision"] = decision
    if status is not None:
        extra["status"] = status
    if provenance in ("model", "legacy", "timeout", "offline", "abort", "unavailable", "error", "circuit_open"):
        extra["provenance"] = provenance
    if capture_mode in REPLY_CAPTURE_MODES:
        extra["capture_mode"] = capture_mode
    if streaming_mode in REPLY_STREAMING_MODES:
        extra["streaming_mode"] = streaming_mode
    if execution_id:
        extra["execution_id"] = execution_id
    if turn_id:
        try:
            extra["turn_id"] = str(uuid.UUID(turn_id))
        except ValueError:
            # Not a correlator, so it is not logged. Nothing is said about it
            # either: an event that reported "the id was malformed" would be
            # reporting on the value, which is the thing being kept out.
            pass
    if session_id:
        try:
            uuid.UUID(session_id)
        except ValueError:
            pass
        else:
            extra["session_id"] = session_id
    if landing_id:
        extra["landing_id"] = landing_id
    if assistant_turn_ids:
        stored = [
            str(value)
            for value in assistant_turn_ids
            if not isinstance(value, bool) and value >= 0
        ]
        if stored:
            extra["assistant_turn_ids"] = ",".join(stored)
    if turn_ids:
        canonical: list[str] = []
        for value in turn_ids:
            try:
                canonical.append(str(uuid.UUID(value)))
            except ValueError:
                pass
        if canonical:
            extra["turn_ids"] = ",".join(canonical)
    context = trace_context if trace_context is not None else active_trace_context()
    if context is not None:
        extra["trace_id"] = context.trace_id
        extra["span_id"] = context.span_id
    broad_logger().log(
        severity,
        event_name,
        extra=extra,
        exc_info=(type(exc), exc, exc.__traceback__) if exc is not None else None,
    )


def flush_logs() -> None:
    """Hand every record already logged to its sink, for a process about to end.

    For an exit that skips interpreter shutdown (`os._exit`), which would
    otherwise drop whatever the handlers still buffer.
    """
    for logger in (logging.getLogger(), broad_logger()):
        for handler in logger.handlers:
            handler.flush()
    for stream in (sys.stdout, sys.stderr):
        stream.flush()


class RootPolicyFilter(logging.Filter):
    """Root-handler enforcement (audit C-03).

    Python does not run ancestor-logger filters for records emitted by
    descendants (`httpx._client`, `opentelemetry.exporter.*`, …), so the
    named-logger policy alone cannot stop a child logger's free-form message
    from becoming a broad `event.name`. This filter runs on the ROOT handler:

    - owned `therapy.*`/`scripts` records pass (their messages are fixed,
      audited event names);
    - third-party records are matched by longest logger-name prefix against
      the policy: disabled prefixes drop entirely; others pass only at or
      above their fixed level AND with the message REPLACED by a bounded
      classified name — the original text/args are discarded;
    - unknown third-party loggers get the same sanitization at WARNING+.

    The classified name is the **matched policy key**, not the top-level
    package. Those keys are constants in this file, so naming one
    discloses nothing a reader of `THIRD_PARTY_LOGGER_POLICY` cannot already
    see, and it makes that table the knob that decides how precisely the logs
    can be read: `opentelemetry.exporter` is separable from `opentelemetry`
    only because the table separates them. Add a key to distinguish a noisy
    submodule; that is the whole procedure. An **unvetted** logger still stops
    at its top-level distribution name, because the rest of it is the
    library's to choose and may carry an id, a tenant or a path.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        name = record.name
        if name == "root" or name.startswith(("therapy", "scripts", "__main__")):
            return True
        matched_prefix: str | None = None
        matched: str | int | None = None
        for prefix, policy in THIRD_PARTY_LOGGER_POLICY.items():
            if (name == prefix or name.startswith(prefix + ".")) and (
                matched_prefix is None or len(prefix) > len(matched_prefix)
            ):
                matched_prefix, matched = prefix, policy
        if matched == "disabled":
            return False
        minimum = int(matched) if matched is not None else logging.WARNING
        if record.levelno < minimum:
            return False
        # classified, content-free replacement: source + exception class only
        source = matched_prefix or name.split(".", 1)[0]
        event_name = f"third_party.{source}"
        record.__dict__["event_name"] = event_name
        record.msg = event_name
        record.args = ()
        # Passthrough records are what actually floods (5 937 of
        # 7 829, all one name), and unlike owned events they cannot opt in at
        # a call site we control — so the opt-in happens here. `RateLimitFilter`
        # runs after this one on both handlers and turns the repeats into a
        # `count`, which keeps the volume readable without discarding it.
        record.rate_limited = True
        if record.exc_info and record.exc_info[1] is not None:
            record.error_type = type(record.exc_info[1]).__name__
            record.exc_info = None
        return True


class BroadAttributeAllowlist(logging.Filter):
    """Allowlist caller-supplied record fields.

    `BroadJsonFormatter` builds its payload key by key, so anything a library
    passes in `extra=` simply never appears on stdout. An OTLP handler has no
    such formatter — it translates the whole record — so the same third-party
    warning that stdout reduces to eight fixed keys arrives at the broad plane
    carrying `url` and `client_addr` verbatim. The collector denylist does not
    save us: it names `url.full` and `client.address`, not whatever key a
    library happened to choose.

    So the two sinks share one allowlist and it lives here. `emit_event()`
    only ever sets allowlisted fields, so owned records pass untouched; this
    bites third-party records exclusively, which is the point.

    Mutating the shared record is safe in either handler order, because the
    stdout formatter reads named fields and ignores the rest. `rate_limited`,
    `rate_limit_escalation`, and `owned_failure` are kept for that reason —
    `RateLimitFilter` and the formatter read them downstream. They are
    app-internal booleans.

    Standard `code.*` translation is left alone: those come from the record's
    own `pathname`/`lineno`, which are always a source location in this repo
    or an installed package, never caller data.
    """

    _KEEP: Final = (
        INTERNAL_RECORD_FIELDS
        | {field.replace(".", "_") for field in _ALLOWED_EVENT_FIELDS}
        | _RESERVED_RECORD_ATTRS
    )

    def filter(self, record: logging.LogRecord) -> bool:
        if record.name == METADATA_LOGGER_NAME:
            return False
        if not _reply_path(record.__dict__.get("path")):
            record.__dict__.pop("path", None)
        for key in set(record.__dict__) - self._KEEP:
            del record.__dict__[key]
        return True


def configure_stdout_json_logging(
    *,
    level: str = "INFO",
    service_name: Literal["therapy", "therapy-ser"] = "therapy",
    service_version: str = "0.0.0",
    environment: str = "development",
    resource: dict[str, str] | None = None,
) -> None:
    """Root JSON handler on stdout + third-party policy (bootstrap only)."""
    if service_name not in ("therapy", "therapy-ser"):
        raise ValueError("unknown telemetry service")
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        BroadJsonFormatter(
            service_name=service_name,
            service_version=service_version,
            environment=environment,
            resource=resource,
        )
    )
    handler.addFilter(RootPolicyFilter())
    handler.addFilter(RateLimitFilter())
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(level)
    apply_third_party_policy()
