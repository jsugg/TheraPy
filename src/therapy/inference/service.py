"""Priority-scheduled speech and recall inference over a Unix-domain socket."""

from __future__ import annotations

import asyncio
import importlib
import logging
import math
import os
import time
from collections import OrderedDict, deque
from collections.abc import Callable, Generator, Mapping, Sized
from contextlib import contextmanager, suppress
from dataclasses import asdict, dataclass, field, is_dataclass
from pathlib import Path
from typing import Final, Literal, Protocol, cast

import numpy as np
from numpy.typing import NDArray

from therapy.inference.decode_progress import (
    WEDGED_NOTICE_S,
    DecodeMonitor,
)
from therapy.inference.protocol import (
    DECODE_ADMISSION_EXPIRED,
    PROTOCOL_VERSION,
    WEDGED_EXIT_STATUS,
    Frame,
    HoldReason,
    JobState,
    Priority,
    ProtocolError,
    RecallKind,
    StallFaultKind,
    read_frame,
    recall_texts,
    validate_message,
    write_frame,
)
from therapy.inference.stall_fault import (
    SynthesisStall,
    hold_the_loop,
    stall_faults_enabled,
)
from therapy.inference.streamed_turns import MatchedTranscript, StreamedTurns, TurnKey
from therapy.observability.gc_pauses import (
    install_gc_pause_observer,
    thread_gc_ms,
)
from therapy.observability.inference_loads import (
    announce_serving,
    build_operation,
    install_inference_session_observer,
    install_sentence_model_observer,
)
from therapy.observability.logging import emit_event, flush_logs
from therapy.observability.stalls import LoopBeacon, publish_loop_heartbeat
from therapy.perception.stt import TranscriptQuality

logger = logging.getLogger(__name__)

type DecodeResult = object
type Operation = Literal["transcribe", "synthesize", "embed"]
type _SttPriority = Literal["live_stt", "departing", "background"]
type _TtsPriority = Literal["live_tts", "departing", "background"]
type _RecallPriority = Literal["live_recall", "departing", "background"]
#: The native call a hang bound watches, named as `inference.request` names its
#: operation; `prepare` is a reply's voice binding and phonemization.
type NativeOperation = Literal["transcribe", "prepare", "synthesize", "embed"]
#: The model a native call runs on: never two calls on one at once (D1).
type _Model = Literal["stt", "tts", "recall"]
#: The due-time rule that picked a unit for the slot (D2), in tier order.
type DispatchRule = Literal[
    "shown", "waited_w", "waited_w_dep", "due_time", "departing", "background"
]
#: One conversation's voice: (account, session, voice name).
type _VoiceKey = tuple[str, str | None, str]

#: Conversations whose bound voice is kept; the least recently used beyond this
#: binds again, and reports it, on its next reply.
_MAX_VOICE_BINDINGS: Final = 32
_MAX_PENDING_TRANSCRIPTS: Final = 64
_MAX_FENCED_TURNS: Final = 256
_PENDING_TTL_S: Final = 60.0
_FENCE_TTL_S: Final = 60.0
_MAX_TRANSCRIPT_WAIT_S: Final = 2.5
#: Texts per native recall call. The lane looks at live speech between chunks,
#: so a large documents batch never holds the cores for long.
_RECALL_CHUNK: Final = 8
#: Samples per second of the audio a decode is given (`transcribe` contract).
_DECODE_SAMPLE_RATE: Final = 16_000
_HANG_ENV_PREFIX: Final = "THERAPY_INFERENCE_HANG_"
_SCHEDULE_ENV_PREFIX: Final = "THERAPY_INFERENCE_"
#: D4's suspect time as a fraction of its hang bound: a reply batch is suspect at
#: 20 s of its 45 s; prepare and recall take the same fraction of theirs.
_SUSPECT_FRACTION: Final = 20.0 / 45.0
#: The next reply batch's run time (ĉ_tts) before any batch has been measured:
#: the ~2.5 s batch D2's W is derived from.
_TTS_BATCH_ESTIMATE_SEED_S: Final = 2.5
#: Weight of the latest measured batch in that estimate's moving average.
_TTS_BATCH_ESTIMATE_WEIGHT: Final = 0.25
_MODEL_OF: Final[dict[NativeOperation, _Model]] = {
    "transcribe": "stt",
    "prepare": "tts",
    "synthesize": "tts",
    "embed": "recall",
}


@dataclass(frozen=True, slots=True)
class HangSettings:
    """Native operation limits; for a decode, the interval without progress."""

    synthesis_s: float = 45.0
    prepare_s: float = 15.0
    recall_s: float = 30.0
    decode_s: float = 45.0
    decode_per_audio_s: float = 4.0

    def __post_init__(self) -> None:
        bounds = (self.synthesis_s, self.prepare_s, self.recall_s, self.decode_s)
        if not all(math.isfinite(bound) and bound > 0.0 for bound in bounds):
            raise ValueError("inference hang bounds must be positive seconds")
        if not math.isfinite(self.decode_per_audio_s) or self.decode_per_audio_s < 0:
            raise ValueError("a decode's bound per audio second must not be negative")

    def decode_bound_s(self, audio_s: float) -> float:
        """The checkpoint silence allowance for `audio_s` seconds of input."""
        return self.decode_s + self.decode_per_audio_s * audio_s

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> HangSettings:
        """Settings from `THERAPY_INFERENCE_HANG_*`, defaulted where unset."""
        source = os.environ if environ is None else environ
        defaults = cls()

        def seconds(suffix: str, default: float) -> float:
            name = f"{_HANG_ENV_PREFIX}{suffix}"
            raw = source.get(name)
            if raw is None:
                return default
            try:
                return float(raw)
            except ValueError as exc:
                raise ValueError(f"{name} must be a number of seconds") from exc

        return cls(
            synthesis_s=seconds("SYNTHESIS_S", defaults.synthesis_s),
            prepare_s=seconds("PREPARE_S", defaults.prepare_s),
            recall_s=seconds("RECALL_S", defaults.recall_s),
            decode_s=seconds("DECODE_S", defaults.decode_s),
            decode_per_audio_s=seconds(
                "DECODE_PER_AUDIO_S", defaults.decode_per_audio_s
            ),
        )


_DEFAULT_HANG: Final = HangSettings()


def _positive_seconds(name: str, value: float) -> None:
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be a positive number of seconds")


@dataclass(frozen=True, slots=True)
class ScheduleSettings:
    """How the one speech slot is shared (D1, D2, D8).

    `slots` units may run at once; one more is lent beside each running unit past
    its suspect time S, never to a second call on the same model. A live unit
    that has waited `live_wait_s` (W), or departing work `departing_wait_s`
    (W_dep), goes ahead of work due earlier. Each S stays under its hang bound H:
    by default the design's (a reply batch 20 s, a decode 20 s + 2 s per audio
    second) or, for prepare and recall, the same fraction of their H; a lowered H
    lowers S with it, a raised one leaves S at the design's.
    """

    slots: int = 1
    live_wait_s: float = 6.0
    departing_wait_s: float = 20.0
    suspect_synthesis_s: float = 20.0
    suspect_prepare_s: float = _DEFAULT_HANG.prepare_s * _SUSPECT_FRACTION
    suspect_recall_s: float = _DEFAULT_HANG.recall_s * _SUSPECT_FRACTION
    suspect_decode_s: float = 20.0
    suspect_decode_per_audio_s: float = 2.0

    def __post_init__(self) -> None:
        if isinstance(self.slots, bool) or self.slots < 1:
            raise ValueError("inference slots must be a whole number of at least one")
        for name, value in (
            ("inference live wait", self.live_wait_s),
            ("inference departing wait", self.departing_wait_s),
            ("inference synthesis suspect time", self.suspect_synthesis_s),
            ("inference prepare suspect time", self.suspect_prepare_s),
            ("inference recall suspect time", self.suspect_recall_s),
            ("inference decode suspect time", self.suspect_decode_s),
        ):
            _positive_seconds(name, value)
        per_audio = self.suspect_decode_per_audio_s
        if not math.isfinite(per_audio) or per_audio < 0.0:
            raise ValueError(
                "an inference decode's suspect time per audio second must not be negative"
            )

    def decode_suspect_s(self, audio_s: float) -> float:
        """The suspect time of a decode given `audio_s` seconds of audio."""
        return self.suspect_decode_s + self.suspect_decode_per_audio_s * audio_s

    def suspect_s(self, operation: NativeOperation, audio_s: float) -> float:
        """How long a unit of `operation` runs before it is suspect (S)."""
        if operation == "transcribe":
            return self.decode_suspect_s(audio_s)
        if operation == "prepare":
            return self.suspect_prepare_s
        if operation == "embed":
            return self.suspect_recall_s
        return self.suspect_synthesis_s

    def check_within(self, hang: HangSettings) -> None:
        """Every suspect time falls short of its hang bound, or nothing is lent."""
        for name, suspect, bound in (
            ("SUSPECT_SYNTHESIS_S", self.suspect_synthesis_s, hang.synthesis_s),
            ("SUSPECT_PREPARE_S", self.suspect_prepare_s, hang.prepare_s),
            ("SUSPECT_RECALL_S", self.suspect_recall_s, hang.recall_s),
            ("SUSPECT_DECODE_S", self.suspect_decode_s, hang.decode_s),
        ):
            if suspect >= bound:
                raise ValueError(
                    f"{_SCHEDULE_ENV_PREFIX}{name} must be under its hang bound"
                )
        if self.suspect_decode_per_audio_s > hang.decode_per_audio_s:
            raise ValueError(
                f"{_SCHEDULE_ENV_PREFIX}SUSPECT_DECODE_PER_AUDIO_S must not exceed "
                "its hang bound per audio second"
            )

    @classmethod
    def for_hang(cls, hang: HangSettings) -> ScheduleSettings:
        """The defaults, each suspect time under the hang bound it serves."""
        design = cls()

        def scaled(suspect: float, bound: float, default_bound: float) -> float:
            return suspect * min(1.0, bound / default_bound)

        return cls(
            suspect_synthesis_s=scaled(
                design.suspect_synthesis_s, hang.synthesis_s, _DEFAULT_HANG.synthesis_s
            ),
            suspect_prepare_s=scaled(
                design.suspect_prepare_s, hang.prepare_s, _DEFAULT_HANG.prepare_s
            ),
            suspect_recall_s=scaled(
                design.suspect_recall_s, hang.recall_s, _DEFAULT_HANG.recall_s
            ),
            suspect_decode_s=scaled(
                design.suspect_decode_s, hang.decode_s, _DEFAULT_HANG.decode_s
            ),
            suspect_decode_per_audio_s=scaled(
                design.suspect_decode_per_audio_s,
                hang.decode_per_audio_s,
                _DEFAULT_HANG.decode_per_audio_s,
            ),
        )

    @classmethod
    def from_env(
        cls, hang: HangSettings, environ: Mapping[str, str] | None = None
    ) -> ScheduleSettings:
        """Settings from `THERAPY_INFERENCE_*`, defaulted where unset (`for_hang`)."""
        source = os.environ if environ is None else environ
        defaults = cls.for_hang(hang)

        def seconds(suffix: str, default: float) -> float:
            name = f"{_SCHEDULE_ENV_PREFIX}{suffix}"
            raw = source.get(name)
            if raw is None:
                return default
            try:
                value = float(raw)
            except ValueError as exc:
                raise ValueError(f"{name} must be a number of seconds") from exc
            if not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number of seconds")
            return value

        slots_name = f"{_SCHEDULE_ENV_PREFIX}SLOTS"
        raw_slots = source.get(slots_name)
        try:
            slots = defaults.slots if raw_slots is None else int(raw_slots)
        except ValueError as exc:
            raise ValueError(f"{slots_name} must be a whole number") from exc
        settings = cls(
            slots=slots,
            live_wait_s=seconds("WAIT_LIVE_S", defaults.live_wait_s),
            departing_wait_s=seconds("WAIT_DEPARTING_S", defaults.departing_wait_s),
            suspect_synthesis_s=seconds(
                "SUSPECT_SYNTHESIS_S", defaults.suspect_synthesis_s
            ),
            suspect_prepare_s=seconds("SUSPECT_PREPARE_S", defaults.suspect_prepare_s),
            suspect_recall_s=seconds("SUSPECT_RECALL_S", defaults.suspect_recall_s),
            suspect_decode_s=seconds("SUSPECT_DECODE_S", defaults.suspect_decode_s),
            suspect_decode_per_audio_s=seconds(
                "SUSPECT_DECODE_PER_AUDIO_S", defaults.suspect_decode_per_audio_s
            ),
        )
        settings.check_within(hang)
        return settings


class Decoder(Protocol):
    """Synchronous decoder run in the service's recognition thread."""

    def __call__(
        self, audio: bytes, no_speech: float, language: str | None, /
    ) -> DecodeResult: ...


class Synthesizer(Protocol):
    """Synchronous synthesizer run in the service's synthesis thread.

    A conversation's voice is bound once (`bind`); each reply's text is batched
    once (`prepare`), then synthesized one batch per call.
    """

    #: The file a voice binding reads, named on its `tts.voice.load` report.
    voices_artifact: str

    def bind(self, voice: str, /) -> object: ...

    def prepare(
        self, voice: object, text: str, language: str, /, *, speed: float = 1.0,
    ) -> list[object]: ...

    def synthesize(self, batch: object, /) -> tuple[NDArray[np.float32], int]: ...


class Embedder(Protocol):
    """Synchronous recall model run in the service's recall thread.

    Returns one vector per text, with the model's task prefixes applied.
    """

    def embed_documents(self, texts: list[str], /) -> list[np.ndarray]: ...

    def embed_query(self, text: str, /) -> np.ndarray: ...


@dataclass(slots=True)
class _Connection:
    writer: asyncio.StreamWriter
    write_lock: asyncio.Lock
    request_ids: set[str]
    #: Job states posted for this connection's writer, the latest per request.
    states: dict[str, dict[str, object]] = field(
        default_factory=dict[str, dict[str, object]]
    )
    states_posted: asyncio.Event = field(default_factory=asyncio.Event)
    recall_tasks: dict[str, asyncio.Task[None]] = field(default_factory=dict[str, asyncio.Task[None]])
    closed: bool = False

    async def send(self, header: dict[str, object], payload: bytes = b"") -> None:
        async with self.write_lock:
            await write_frame(self.writer, header, payload)

    def post_state(self, header: dict[str, object]) -> None:
        """Queue a job's state for this connection; never waits on its peer."""
        self.states[cast(str, header["id"])] = header
        self.states_posted.set()

    async def write_states(self) -> None:
        """Send posted states in order, until the connection fails.

        A peer that stops reading stalls only this writer: posting never waits,
        and a later state for the same request replaces one not yet sent.
        """
        with suppress(OSError, ProtocolError):
            while True:
                await self.states_posted.wait()
                self.states_posted.clear()
                while self.states:
                    request_id = next(iter(self.states))
                    await self.send(self.states.pop(request_id))


@dataclass(slots=True)
class _PendingTranscript:
    attempt_id: str
    route_stamp: str | None
    owner: _Connection
    event: asyncio.Event = field(default_factory=asyncio.Event)
    expiry: asyncio.TimerHandle | None = None


def _transcript_turn(header: dict[str, object]) -> TurnKey:
    return cast(str, header["account_id"]), cast(str | None, header.get("session_id")), cast(str, header["turn_id"])


def _transcript_route_current(account_id: str, stamp: str | None) -> bool:
    from therapy.inference_routing import stt_route_is_current, voice_account_id

    return stt_route_is_current(voice_account_id(account_id), stamp)


@dataclass(slots=True, kw_only=True)
class _Job:
    request_id: str
    #: Whose conversation this serves; the session is None until it is known.
    account_id: str
    session_id: str | None
    priority: Priority
    enqueued_at: float
    deadline_at: float
    connection: _Connection
    #: Arrival order; a multi-batch synthesis keeps it across its re-queues.
    order: int
    #: When its first unit is due (D2): a decode when its speaker stopped, a
    #: reply at arrival plus its runway; at arrival when the request says nothing.
    due_at: float
    #: Since when its next unit has waited for the slot. A unit that gives the
    #: person nothing (a prepare, a recall chunk) carries the wait on to the next;
    #: delivered audio starts it again.
    waiting_since: float
    cancelled: bool = False
    running: bool = False
    service_s: float = 0.0
    #: Time the same-session rule held this job out of its turn, and since when
    #: it is held now (`policy_hold_ms`), apart from waiting its turn.
    held_s: float = 0.0
    held_since: float | None = None
    #: The wait its running unit had when it took the slot, carried on (above).
    carried_s: float = 0.0
    #: Per request (D7): the worst unit wait and due miss, the native time it ran
    #: beside another call, and how many units it took.
    slot_wait_s: float = 0.0
    due_miss_s: float = 0.0
    overlap_s: float = 0.0
    units: int = 0

    def waited_s(self, now: float) -> float:
        """How long its next unit has waited for the slot."""
        return now - self.waiting_since

    def hold(self, now: float) -> None:
        if self.held_since is None:
            self.held_since = now

    def unhold(self, now: float) -> None:
        if self.held_since is not None:
            self.held_s += now - self.held_since
            self.held_since = None

    def policy_hold_s(self, now: float) -> float:
        """Seconds a rule has held this job, a hold still under way included."""
        holding = 0.0 if self.held_since is None else now - self.held_since
        return self.held_s + holding


@dataclass(slots=True, kw_only=True)
class _DecodeJob(_Job):
    no_speech: float
    language: str | None
    payload: bytes
    #: The live turn this decode is of, and its span when it is one of its pieces.
    turn_id: str | None = None
    turn_piece: tuple[int, int] | None = None
    route_stamp: str | None = None
    attempt_s: float | None = None
    # A committed terminal result retains the request ID, but never its model slot.
    delivery: asyncio.Task[None] | None = None

    @property
    def admission_deadline_at(self) -> float:
        return self.deadline_at - (self.attempt_s or 0.0)


@dataclass(slots=True, kw_only=True)
class _SynthesisJob(_Job):
    text: str
    language: str
    voice: str
    speed: float = 1.0
    batches: deque[object] | None = None
    sequence: int = 0
    #: Whether the caller asked to hear this job's state (`report_state`).
    report_state: bool = False
    #: The unit it is at: prepare and the first batch are unit 0, each later
    #: batch one more.
    unit: int = 0
    #: The state last reported, so each change is sent once.
    reported: tuple[JobState, int, HoldReason | None] | None = None
    #: When its first audio is due after arrival, as the request said (D2).
    due_in_s: float | None = None
    #: Since when its words show on screen (D2 tier 0), the earliest said.
    shown_at: float | None = None
    #: When the audio delivered so far will have played, at the earliest.
    played_until: float | None = None

    def delivered(self, seconds: float, now: float) -> None:
        """Audio that reached the caller plays after what came before, from now at the
        earliest: a gap in delivery is silence, never audio played. The first starts
        no earlier than its stated due time (D2)."""
        if self.played_until is None:
            starts = max(self.enqueued_at + (self.due_in_s or 0.0), now)
        else:
            starts = max(self.played_until, now)
        self.played_until = starts + seconds


@dataclass(slots=True, kw_only=True)
class _RecallJob(_Job):
    kind: RecallKind
    texts: list[str]
    #: Filled chunk by chunk; the answer is sent once it holds every text's.
    vectors: list[NDArray[np.float32]] = field(
        default_factory=list[NDArray[np.float32]]
    )


@dataclass(slots=True, kw_only=True)
class _RunningUnit:
    """One unit of native work holding the slot, from dispatch to its return."""

    job: _Job
    operation: NativeOperation
    started: float
    #: When it becomes suspect (S): from then on a slot may be lent beside it.
    suspect_at: float
    #: Time it ran beside another unit, and since when it does now.
    overlap_s: float = 0.0
    overlap_since: float | None = None


def _is_live_priority(priority: Priority) -> bool:
    return priority in ("live_stt", "live_tts", "live_recall")


def _load_factory(path: str) -> object:
    module_name, separator, attribute = path.partition(":")
    if not separator or not module_name or not attribute:
        raise ValueError("inference factory must use module:attribute")
    factory = getattr(importlib.import_module(module_name), attribute)
    if not callable(factory):
        raise TypeError("inference factory is not callable")
    return cast(Callable[[], object], factory)()


def _turn_piece(value: object) -> tuple[int, int] | None:
    if not isinstance(value, list):
        return None
    first, end = cast(list[int], value)
    return first, end


def _stand_in_factory(variable: str) -> str | None:
    """Return a configured stand-in model factory, honoured only under test."""
    factory = os.environ.get(variable)
    # A stand-in model is a test seam: never honoured outside a test environment.
    if factory and os.environ.get("THERAPY_ENVIRONMENT") == "test":
        return factory
    return None


def _load_decoder() -> Decoder:
    factory = _stand_in_factory("THERAPY_INFERENCE_DECODER_FACTORY")
    if factory is not None:
        decoder = _load_factory(factory)
        if not callable(decoder):
            raise TypeError("decoder is not callable")
        return cast(Decoder, decoder)
    from therapy.integrations.pipecat.pipeline import load_stt_decoder

    return load_stt_decoder()


def _load_synthesizer() -> Synthesizer:
    factory = _stand_in_factory("THERAPY_INFERENCE_SYNTHESIZER_FACTORY")
    if factory is not None:
        synthesizer = _load_factory(factory)
        if not all(
            callable(getattr(synthesizer, operation, None))
            for operation in ("bind", "prepare", "synthesize")
        ) or not isinstance(getattr(synthesizer, "voices_artifact", None), str):
            raise TypeError("synthesizer does not implement the synthesis contract")
        return cast(Synthesizer, synthesizer)
    from therapy.integrations.pipecat.pipeline import load_tts_synthesizer

    return load_tts_synthesizer()


def _load_embedder() -> Embedder:
    factory = _stand_in_factory("THERAPY_INFERENCE_EMBEDDER_FACTORY")
    if factory is not None:
        embedder = _load_factory(factory)
        if not all(
            callable(getattr(embedder, operation, None))
            for operation in ("embed_documents", "embed_query")
        ):
            raise TypeError("embedder does not implement the recall contract")
        return cast(Embedder, embedder)
    from therapy.knowledge.embeddings import FastEmbedBackend

    backend = FastEmbedBackend()
    backend.warm()
    return backend


def _build_embedder() -> Embedder:
    """Build the stack's one recall model (LD9) and report it as ``embeddings.load``.

    Only the loader calls this, before the service is warm, so the record reads
    ``startup``; a build after serving would read ``connection``, which is what
    AC-14 counts.
    """
    operation = build_operation()
    started = time.perf_counter()
    cpu_started = time.thread_time()
    outcome = "error"
    try:
        embedder = _load_embedder()
        outcome = "success"
        return embedder
    finally:
        emit_event(
            "embeddings.load",
            component="inference",
            operation=operation,
            outcome=outcome,
            duration_ms=(time.perf_counter() - started) * 1000,
            cpu_ms=(time.thread_time() - cpu_started) * 1000,
            artifact="recall",
        )


def _embed(
    embedder: Embedder, kind: RecallKind, texts: list[str]
) -> list[NDArray[np.float32]]:
    """One native recall call, its vectors checked before anything is sent."""
    raw = (
        [embedder.embed_query(texts[0])]
        if kind == "query"
        else embedder.embed_documents(texts)
    )
    vectors = [np.asarray(vector, dtype=np.float32) for vector in raw]
    if len(vectors) != len(texts):
        raise ValueError("embedder returned the wrong number of vectors")
    shape = vectors[0].shape
    if len(shape) != 1 or not shape[0]:
        raise ValueError("embedder vectors must be one-dimensional")
    if any(
        vector.shape != shape or not np.isfinite(vector).all() for vector in vectors
    ):
        raise ValueError("embedder vectors must share one finite shape")
    return vectors


def _is_warm(states: Mapping[str, str]) -> bool:
    """Speech ready and recall settled, its load succeeded or failed.

    A failed recall model degrades what is remembered, never whether anyone is
    heard or answered; the server reports it (`memory.prewarm` error).
    """
    return (
        states["stt"] == "ready"
        and states["tts"] == "ready"
        and states["recall"] != "loading"
    )


def _observe_model_builds() -> None:
    """Have every model this process builds announce itself, as the server's do.

    Installed before the first load, so start-up builds read ``startup`` and any
    build after the service is warm reads ``connection``: the label AC-14's
    request-path matcher counts in the server log this process writes to.
    """
    install_gc_pause_observer()
    install_inference_session_observer()
    install_sentence_model_observer()


def _batch_size(batch: object) -> int | None:
    """A synthesis batch's size, for a hang report: its length when it has one."""
    return len(batch) if isinstance(batch, Sized) else None


def _bind_voice(synthesizer: Synthesizer, voice: str, session_id: str | None) -> object:
    """Bind one conversation's voice: AC-14's one allowlisted request-path build.

    Always reported as ``tts.voice.load``, with its own measurement, so the
    request-path matcher judges it rather than passing over it (owner rulings
    2026-10-09 and 2026-11-04 "AC-14 witness"). Timed and reported in the thread
    doing the work: an awaiter cancelled mid-bind would report nothing.

    The GC snapshots are adjacent and inside the wall/CPU timer reads, with
    their end before the emitter so logging/collector GC is outside the window.
    Registration and snapshots can perturb the heap; GC is reported, not
    subtracted from the duration. Direct callers also need the observer installed
    before measurement. A registration failure propagates rather than reporting
    an unobserved zero.
    """
    install_gc_pause_observer()
    started = time.perf_counter()
    cpu_started = time.thread_time()
    gc_started = thread_gc_ms()
    outcome = "error"
    try:
        bound = synthesizer.bind(voice)
        outcome = "success"
        return bound
    finally:
        gc_ms = thread_gc_ms() - gc_started
        duration_ms = (time.perf_counter() - started) * 1000
        cpu_ms = (time.thread_time() - cpu_started) * 1000
        emit_event(
            "tts.voice.load",
            component="inference",
            operation="connection",
            outcome=outcome,
            duration_ms=duration_ms,
            cpu_ms=cpu_ms,
            gc_ms=gc_ms,
            artifact=synthesizer.voices_artifact,
            session_id=session_id,
        )


def _result_fields(result: DecodeResult) -> dict[str, object]:
    if isinstance(result, Mapping):
        raw_fields = cast(Mapping[object, object], result)
        if not all(isinstance(key, str) for key in raw_fields):
            raise TypeError("decoder result keys must be strings")
        fields = cast(dict[str, object], dict(raw_fields))
    elif is_dataclass(result) and not isinstance(result, type):
        fields = cast(dict[str, object], asdict(result))
    else:
        raise TypeError("decoder returned an unsupported result")
    rejected_by = fields.get("rejected_by")
    if isinstance(rejected_by, tuple):
        fields["rejected_by"] = list(cast(tuple[object, ...], rejected_by))
    return fields


class InferenceService:
    """Own the speech and recall models, one speech slot, and the connections.

    Decodes, reply prepares and batches, and recall chunks share one slot (D1):
    on this host concurrent native work costs the sum, so one unit runs at a
    time, chosen only at a unit's boundary and never preempted. A unit that has
    run past its suspect time S has another, on a different model, lent a slot
    beside it (`inference.slot_lent`); two calls never share a model.

    At each boundary the slot goes by due time (D2): a reply whose words are on
    screen first, by when they showed; then any live unit that has waited W,
    then departing work that has waited W_dep (each oldest wait first); then
    live work by when it is due, departing, and background, each in arrival
    order on a tie. A live reply is held out of its turn while a newer live
    decode of its own conversation is pending, until it has waited W.

    Each conversation's voice is bound on its first reply and kept for the
    next ones (`_voice_for`), per account, session and voice.

    With a `beacon`, the loop beats into the supervisor's channel every
    `heartbeat_interval_s`, so a stall of this loop is dumped from outside the
    process like the server's own. Every `state_heartbeat_s` each queued or held
    synthesis that asked is told its state again, changed or not.

    A native operation that exhausts its budget takes this service out of use.
    Requests fail `wedged` and the supervisor replaces the service. An opaque
    native call may never return to let an orderly exit join its thread.
    """

    def __init__(
        self,
        socket_path: Path,
        *,
        beacon: LoopBeacon | None = None,
        heartbeat_interval_s: float = 0.125,
        state_heartbeat_s: float = 5.0,
        hang: HangSettings | None = None,
        schedule: ScheduleSettings | None = None,
    ) -> None:
        self._socket_path = socket_path
        self._owned_socket = getattr(socket_path, "owned_binding", None)
        self._beacon = beacon
        self._heartbeat_interval_s = heartbeat_interval_s
        self._state_heartbeat_s = state_heartbeat_s
        self._hang = hang or HangSettings()
        self._schedule = schedule or ScheduleSettings.for_hang(self._hang)
        self._schedule.check_within(self._hang)
        #: Set once a native call has outlived its bound; never cleared.
        self._wedged = False
        self._verdict: asyncio.Task[None] | None = None
        self._decoder: Decoder | None = None
        self._synthesizer: Synthesizer | None = None
        self._embedder: Embedder | None = None
        self._model_states: dict[str, str] = {
            "stt": "loading",
            "tts": "loading",
            "recall": "loading",
        }
        self._jobs: dict[str, _Job] = {}
        #: Jobs whose next unit waits for the slot, by request.
        self._waiting: dict[str, _Job] = {}
        #: The unit holding each busy model.
        self._running: dict[_Model, _RunningUnit] = {}
        self._unit_tasks: set[asyncio.Task[None]] = set()
        #: Set whenever the waiting work, the running work or a job changed.
        self._slot_changed = asyncio.Event()
        #: ĉ_tts: how long the next reply batch is expected to run (D2 runway).
        self._tts_batch_estimate_s = _TTS_BATCH_ESTIMATE_SEED_S
        self._voices: OrderedDict[_VoiceKey, object] = OrderedDict()
        #: The e2e lane's one-shot slow batches: session -> seconds after the cancel.
        self._synthesis_stalls: dict[str, tuple[float, float | None]] = {}
        #: Slow batches executing now, by request, until their cancel reaches them.
        self._held_batches: dict[str, SynthesisStall] = {}
        self._sequence = 0
        self._streamed_turns = StreamedTurns()
        self._pending_transcripts: OrderedDict[TurnKey, _PendingTranscript] = OrderedDict()
        self._fenced_turns: OrderedDict[TurnKey, float] = OrderedDict()
        self._dispatcher: asyncio.Task[None] | None = None
        self._loader_task: asyncio.Task[None] | None = None

    async def _load(self) -> None:
        """Build every model, one at a time: concurrent loads cost the sum.

        Every ONNX session first: one built after CTranslate2 has loaded Whisper
        runs its intra-op threads on one core (≈4× slower synthesis, AC-4 RCA).
        """
        await asyncio.to_thread(_observe_model_builds)
        try:
            self._synthesizer = await asyncio.to_thread(_load_synthesizer)
        except Exception:
            self._settle("tts", "failed")
        else:
            self._settle("tts", "ready")
        try:
            self._embedder = await asyncio.to_thread(_build_embedder)
        except Exception:
            self._settle("recall", "failed")
        else:
            self._settle("recall", "ready")
        try:
            self._decoder = await asyncio.to_thread(_load_decoder)
        except Exception:
            self._settle("stt", "failed")
        else:
            self._settle("stt", "ready")

    def _settle(self, model: str, state: Literal["ready", "failed"]) -> None:
        """Record one model's load; the one that makes the service warm declares.

        Serving is declared before the state that says so, so no build after a
        warm `hello` can be labelled ``startup``.
        """
        if _is_warm({**self._model_states, model: state}):
            announce_serving(component="inference")
        self._model_states[model] = state

    async def _hello(self, connection: _Connection, asked: str | None = None) -> None:
        await connection.send(
            {
                "type": "hello",
                # Echoed, so the asker can tell this answer from an earlier one's.
                **({} if asked is None else {"id": asked}),
                "protocol_version": PROTOCOL_VERSION,
                # A wedged service is on its way out: nothing should wait on it.
                "warm": _is_warm(self._model_states) and not self._wedged,
                "pid": os.getpid(),
                "models": dict(self._model_states),
            }
        )

    async def _stall_fault(self, frame: Frame, connection: _Connection) -> None:
        """The e2e lane's synthetic GIL hold, run on this loop's own thread.

        Refused unless `THERAPY_E2E_STALL_FAULT=1`: no shipped service holds its
        loop on request.
        """
        request_id = cast(str, frame.header["id"])
        held = hold_the_loop(
            cast(StallFaultKind, frame.header["kind"]),
            float(cast(int | float, frame.header["seconds"])),
        )
        if held is None:
            await connection.send(
                {"type": "error", "id": request_id, "kind": "unsupported"}
            )
            return
        await connection.send({"type": "stall_fault_held", "id": request_id, **held})

    async def _arm_synthesis_stall(self, frame: Frame, connection: _Connection) -> None:
        """The e2e lane's slow reply: one conversation's next live batch is held.

        Refused unless `THERAPY_E2E_STALL_FAULT=1`: no shipped service slows a
        reply on request.
        """
        request_id = cast(str, frame.header["id"])
        if not stall_faults_enabled():
            await connection.send(
                {"type": "error", "id": request_id, "kind": "unsupported"}
            )
            return
        session_id = cast(str, frame.header["session_id"])
        queued_behind_s = cast(int | float | None, frame.header.get("queued_behind_s"))
        self._synthesis_stalls[session_id] = (
            float(cast(int | float, frame.header["seconds"])),
            None if queued_behind_s is None else float(queued_behind_s),
        )
        await connection.send({"type": "synthesis_stall_armed", "id": request_id})

    def _take_synthesis_stall(self, job: _SynthesisJob) -> SynthesisStall | None:
        """The hold armed for this live batch's conversation, used once."""
        if job.priority != "live_tts" or job.session_id is None:
            return None
        armed = self._synthesis_stalls.pop(job.session_id, None)
        if armed is None:
            return None
        return SynthesisStall(job.session_id, *armed)

    def _cancel_held_batch(self, request_id: str) -> None:
        held = self._held_batches.get(request_id)
        if held is not None:
            held.cancel()

    def _next_sequence(self) -> int:
        self._sequence += 1
        return self._sequence

    async def _refuse(
        self, request_id: str, model: str, connection: _Connection
    ) -> bool:
        """Answer a request the service cannot accept; True when refused."""
        if self._wedged:
            kind = "wedged"
        elif self._model_states[model] != "ready":
            kind = "unavailable"
        elif request_id in self._jobs:
            kind = "duplicate"
        else:
            return False
        await connection.send({"type": "error", "id": request_id, "kind": kind})
        return True

    async def _enqueue_transcription(
        self, frame: Frame, connection: _Connection
    ) -> None:
        request_id = cast(str, frame.header["id"])
        if await self._refuse(request_id, "stt", connection):
            return
        now = time.monotonic()
        ended_s = float(cast(int | float, frame.header.get("ended_ms_ago", 0))) / 1000
        admission_s = float(cast(int | float, frame.header["deadline_s"]))
        attempt_s = admission_s if frame.header.get("report_decode_progress") else None
        job = _DecodeJob(
            request_id=request_id,
            account_id=cast(str, frame.header["account_id"]),
            session_id=cast(str | None, frame.header.get("session_id")),
            priority=cast(_SttPriority, frame.header["priority"]),
            no_speech=float(cast(int | float, frame.header["no_speech"])),
            language=cast(str | None, frame.header.get("language")),
            payload=frame.payload,
            turn_id=cast(str | None, frame.header.get("turn_id")),
            turn_piece=_turn_piece(frame.header.get("turn_piece")),
            route_stamp=cast(str | None, frame.header.get("route_stamp")),
            enqueued_at=now,
            deadline_at=now + admission_s + (attempt_s or 0.0),
            attempt_s=attempt_s,
            connection=connection,
            order=self._next_sequence(),
            due_at=now - ended_s,
            waiting_since=now,
        )
        self._jobs[request_id] = job
        connection.request_ids.add(request_id)
        self._queue(job)

    async def _enqueue_synthesis(self, frame: Frame, connection: _Connection) -> None:
        request_id = cast(str, frame.header["id"])
        if await self._refuse(request_id, "tts", connection):
            return
        now = time.monotonic()
        due_in_ms = frame.header.get("due_in_ms")
        shown_ms_ago = frame.header.get("shown_ms_ago")
        due_in_s = (
            None if due_in_ms is None else float(cast(int | float, due_in_ms)) / 1000
        )
        job = _SynthesisJob(
            request_id=request_id,
            account_id=cast(str, frame.header["account_id"]),
            session_id=cast(str | None, frame.header.get("session_id")),
            priority=cast(_TtsPriority, frame.header["priority"]),
            text=cast(str, frame.header["text"]),
            language=cast(str, frame.header["language"]),
            voice=cast(str, frame.header["voice"]),
            speed=float(cast(int | float, frame.header.get("speed", 1.0))),
            enqueued_at=now,
            deadline_at=now + float(cast(int | float, frame.header["deadline_s"])),
            connection=connection,
            order=self._next_sequence(),
            due_at=now + (due_in_s or 0.0),
            waiting_since=now,
            report_state=frame.header.get("report_state") is True,
            due_in_s=due_in_s,
            shown_at=(
                None
                if shown_ms_ago is None
                else now - float(cast(int | float, shown_ms_ago)) / 1000
            ),
        )
        self._jobs[request_id] = job
        connection.request_ids.add(request_id)
        self._queue(job)
        # The e2e lane's held batch, if any, hears of a reply queued behind it.
        for held in self._held_batches.values():
            if held.session_id != job.session_id:
                held.queued_behind()

    async def _enqueue_recall(self, frame: Frame, connection: _Connection) -> None:
        request_id = cast(str, frame.header["id"])
        if await self._refuse(request_id, "recall", connection):
            return
        now = time.monotonic()
        job = _RecallJob(
            request_id=request_id,
            account_id=cast(str, frame.header["account_id"]),
            session_id=cast(str | None, frame.header.get("session_id")),
            priority=cast(_RecallPriority, frame.header["priority"]),
            kind=cast(RecallKind, frame.header["kind"]),
            texts=recall_texts(frame.payload),
            enqueued_at=now,
            deadline_at=now + float(cast(int | float, frame.header["deadline_s"])),
            connection=connection,
            order=self._next_sequence(),
            due_at=now,
            waiting_since=now,
        )
        self._jobs[request_id] = job
        connection.request_ids.add(request_id)
        self._queue(job)

    def _expedite(self, frame: Frame, connection: _Connection) -> None:
        """A reply's words went on screen: its synthesis goes first (D2 tier 0)."""
        job = self._jobs.get(cast(str, frame.header["id"]))
        if (
            not isinstance(job, _SynthesisJob)
            or job.connection is not connection
            or job.cancelled
        ):
            return
        shown_ms_ago = float(cast(int | float, frame.header["shown_ms_ago"]))
        shown_at = time.monotonic() - shown_ms_ago / 1000
        if job.shown_at is None or shown_at < job.shown_at:
            job.shown_at = shown_at
        self._slot_changed.set()

    def _queue(self, job: _Job) -> None:
        """Have the job's next unit wait for the slot."""
        if not self._is_live(job):
            return
        self._waiting[job.request_id] = job
        self._refresh_holds(time.monotonic())
        self._slot_changed.set()

    def _requeue(self, job: _Job, *, progressed: bool) -> None:
        """Queue the next unit: its wait starts again only once the person got audio."""
        now = time.monotonic()
        job.waiting_since = now if progressed else now - job.carried_s
        self._queue(job)

    def _is_live(self, job: _Job) -> bool:
        """Whether a job is still its request's, not cancelled or left behind."""
        return not job.cancelled and self._jobs.get(job.request_id) is job

    @staticmethod
    def _report(
        job: _SynthesisJob,
        state: JobState,
        reason: HoldReason | None = None,
        *,
        again: bool = False,
    ) -> None:
        """Tell a caller that asked its job's state: once per change, or `again`.

        Posted to the job's connection, never awaited: no reader or scheduler
        waits on another connection's peer.
        """
        report = (state, job.unit, reason)
        if not job.report_state or (job.reported == report and not again):
            return
        job.reported = report
        job.connection.post_state(
            {
                "type": "state",
                "id": job.request_id,
                "state": state,
                "unit": job.unit,
                "reason": reason,
            }
        )

    def _newest_live_decodes(self) -> dict[tuple[str, str], int]:
        """The arrival order of each named conversation's newest pending live decode."""
        newest: dict[tuple[str, str], int] = {}
        for job in self._jobs.values():
            if (
                isinstance(job, _DecodeJob)
                and job.priority == "live_stt"
                and job.session_id is not None
                and not job.cancelled
                and job.delivery is None
            ):
                key = (job.account_id, job.session_id)
                newest[key] = max(newest.get(key, 0), job.order)
        return newest

    def _held(
        self, job: _Job, now: float, newest: Mapping[tuple[str, str], int]
    ) -> bool:
        """The same-session rule: a live reply waits for its conversation's newer
        utterance, until it has waited W; a reply of no named conversation never."""
        return (
            isinstance(job, _SynthesisJob)
            and job.priority == "live_tts"
            and job.session_id is not None
            and job.shown_at is None
            and job.waited_s(now) < self._schedule.live_wait_s
            and newest.get((job.account_id, job.session_id), 0) > job.order
        )

    def _refresh_holds(self, now: float) -> None:
        """Hold or release each waiting reply by the same-session rule, and tell it."""
        newest = self._newest_live_decodes()
        for job in self._waiting.values():
            if not isinstance(job, _SynthesisJob) or not self._is_live(job):
                continue
            if self._held(job, now, newest):
                job.hold(now)
                self._report(job, "held", "live_speech")
            else:
                job.unhold(now)
                self._report(job, "queued")

    async def _heartbeat_states(self) -> None:
        """Tell every waiting synthesis its state again, each heartbeat.

        It keeps a waiting reply's worker context open however long it waits,
        and says the service is alive for it.
        """
        while True:
            await asyncio.sleep(self._state_heartbeat_s)
            for job in tuple(self._waiting.values()):
                if (
                    isinstance(job, _SynthesisJob)
                    and self._is_live(job)
                    and job.reported is not None
                ):
                    state, _, reason = job.reported
                    if state != "running":
                        self._report(job, state, reason, again=True)

    @staticmethod
    def _operation_of(job: _Job) -> NativeOperation:
        if isinstance(job, _DecodeJob):
            return "transcribe"
        if isinstance(job, _RecallJob):
            return "embed"
        if isinstance(job, _SynthesisJob) and job.batches is None:
            return "prepare"
        return "synthesize"

    @staticmethod
    def _audio_s(job: _Job) -> float:
        """Seconds of audio a decode is given; nothing else has any."""
        if isinstance(job, _DecodeJob):
            return len(job.payload) // 2 / _DECODE_SAMPLE_RATE
        return 0.0

    def _due_at(self, job: _Job) -> float:
        """When the job's next unit is due (D2).

        A reply's second batch on is due at its runway: when the audio already
        delivered will have played (`_SynthesisJob.delivered`), less the time the
        next batch is expected to run.
        """
        if (
            isinstance(job, _SynthesisJob)
            and job.due_in_s is not None
            and job.played_until is not None
        ):
            return job.played_until - self._tts_batch_estimate_s
        return job.due_at

    def _rank(
        self, job: _Job, now: float
    ) -> tuple[tuple[int, float, int], DispatchRule]:
        """The job's place in D2's order (lowest first) and the rule giving it."""
        live = _is_live_priority(job.priority)
        waited = job.waited_s(now)
        if isinstance(job, _SynthesisJob) and live and job.shown_at is not None:
            return (0, job.shown_at, job.order), "shown"
        if live and waited >= self._schedule.live_wait_s:
            return (1, job.waiting_since, job.order), "waited_w"
        if job.priority == "departing" and waited >= self._schedule.departing_wait_s:
            return (2, job.waiting_since, job.order), "waited_w_dep"
        if live:
            return (3, self._due_at(job), job.order), "due_time"
        if job.priority == "departing":
            return (4, 0.0, job.order), "departing"
        return (5, 0.0, job.order), "background"

    def _next_unit(
        self, now: float
    ) -> tuple[_Job, NativeOperation, DispatchRule, bool] | None:
        """The unit to start now, the rule picking it, and whether it is lent a slot.

        One more slot is lent while any running unit is past its suspect time, and
        no more however many are (D1's second slot), never to a call on a busy model.
        """
        if self._wedged:
            return None
        lent = any(now >= unit.suspect_at for unit in self._running.values())
        if len(self._running) >= self._schedule.slots + (1 if lent else 0):
            return None
        newest = self._newest_live_decodes()
        best: tuple[tuple[int, float, int], _Job, NativeOperation, DispatchRule] | None
        best = None
        for job in tuple(self._waiting.values()):
            if not self._is_live(job):
                self._waiting.pop(job.request_id, None)
                continue
            operation = self._operation_of(job)
            if _MODEL_OF[operation] in self._running or self._held(job, now, newest):
                continue
            key, rule = self._rank(job, now)
            if best is None or key < best[0]:
                best = (key, job, operation, rule)
        if best is None:
            return None
        _, job, operation, rule = best
        return job, operation, rule, len(self._running) >= self._schedule.slots

    def _next_wake(self, now: float) -> float | None:
        """Seconds until suspicion, scheduling priority or queued decode admission changes."""
        moments = [
            unit.suspect_at for unit in self._running.values() if unit.suspect_at > now
        ]
        for job in self._waiting.values():
            if isinstance(job, _DecodeJob):
                moments.append(job.admission_deadline_at)
            if _is_live_priority(job.priority):
                moments.append(job.waiting_since + self._schedule.live_wait_s)
            elif job.priority == "departing":
                moments.append(job.waiting_since + self._schedule.departing_wait_s)
        upcoming = [moment for moment in moments if moment > now]
        return min(upcoming) - now if upcoming else None

    def _note_overlaps(self, now: float) -> None:
        """Start or stop each running unit's time beside another."""
        together = len(self._running) >= 2
        for unit in self._running.values():
            if together and unit.overlap_since is None:
                unit.overlap_since = now
            elif not together and unit.overlap_since is not None:
                unit.overlap_s += now - unit.overlap_since
                unit.overlap_since = None

    def _start_unit(
        self,
        job: _Job,
        operation: NativeOperation,
        rule: DispatchRule,
        lent: bool,
        now: float,
    ) -> None:
        """Give the job's next unit the slot and say why (`inference.dispatch`)."""
        self._waiting.pop(job.request_id, None)
        job.unhold(now)
        wait_s = job.waited_s(now)
        due_miss_s = max(0.0, now - self._due_at(job))
        job.carried_s = wait_s
        job.slot_wait_s = max(job.slot_wait_s, wait_s)
        job.due_miss_s = max(job.due_miss_s, due_miss_s)
        job.units += 1
        if lent:
            suspect = max(
                (unit for unit in self._running.values() if now >= unit.suspect_at),
                key=lambda unit: now - unit.started,
            )
            emit_event(
                "inference.slot_lent",
                component="inference",
                operation=operation,
                outcome="lent",
                priority=job.priority,
                session_id=job.session_id,
                rule=rule,
                suspect_operation=suspect.operation,
                duration_ms=(now - suspect.started) * 1000.0,
            )
        self._running[_MODEL_OF[operation]] = _RunningUnit(
            job=job,
            operation=operation,
            started=now,
            suspect_at=now + self._schedule.suspect_s(operation, self._audio_s(job)),
        )
        self._note_overlaps(now)
        emit_event(
            "inference.dispatch",
            component="inference",
            operation=operation,
            outcome="dispatched",
            priority=job.priority,
            session_id=job.session_id,
            rule=rule,
            unit=self._unit_index(job),
            slot_wait_ms=wait_s * 1000.0,
            due_miss_ms=due_miss_s * 1000.0,
        )
        task = asyncio.get_running_loop().create_task(
            self._run_unit(job), name=f"inference-{operation}"
        )
        self._unit_tasks.add(task)
        task.add_done_callback(self._unit_ended)

    @staticmethod
    def _unit_index(job: _Job) -> int:
        """Which unit of its request this is: a batch's, or a recall chunk's."""
        if isinstance(job, _SynthesisJob):
            return job.unit
        if isinstance(job, _RecallJob):
            return len(job.vectors) // _RECALL_CHUNK
        return 0

    def _release_slot(self, job: _Job) -> _RunningUnit | None:
        """Free the model and slot the job's unit holds, if it holds them.

        Returns that unit, or None when the job held nothing (already freed).
        """
        for model, unit in tuple(self._running.items()):
            if unit.job is not job:
                continue
            now = time.monotonic()
            del self._running[model]
            if unit.overlap_since is not None:
                unit.overlap_s += now - unit.overlap_since
            job.overlap_s += unit.overlap_s
            self._note_overlaps(now)
            self._slot_changed.set()
            return unit
        return None

    def _learn_batch_time(self, unit: _RunningUnit) -> None:
        """ĉ_tts learns how long a reply batch that ran took.

        Only a batch whose native call returned teaches it: a unit given the slot
        and ended before its call, or a suspect batch, says nothing of the next.
        """
        now = time.monotonic()
        if unit.operation != "synthesize" or now >= unit.suspect_at:
            return
        self._tts_batch_estimate_s += _TTS_BATCH_ESTIMATE_WEIGHT * (
            now - unit.started - self._tts_batch_estimate_s
        )

    def _unit_ended(self, task: asyncio.Task[None]) -> None:
        self._unit_tasks.discard(task)
        if task.cancelled():
            return
        failure = task.exception()
        if failure is not None:
            emit_event(
                "inference.unit_failed",
                severity=logging.ERROR,
                component="inference",
                operation="dispatch",
                outcome="error",
                exc=failure,
                owned_failure=True,
            )

    async def _run_unit(self, job: _Job) -> None:
        try:
            if not self._is_live(job):
                # Cancelled, or its connection closed, between being handed the
                # slot and this first step: answered released, so it runs nothing.
                return
            if isinstance(job, _DecodeJob):
                await self._serve_decode(job)
            elif isinstance(job, _RecallJob):
                await self._serve_recall(job)
            elif isinstance(job, _SynthesisJob):
                await self._serve_synthesis(job)
        finally:
            self._release_slot(job)

    async def _dispatch(self) -> None:
        """Hand the slot on at every unit boundary, in D2's order.

        What waits is told its state only once nothing more can start: a reply
        a hold has just let go starts at once and says `running` itself.
        """
        while True:
            self._slot_changed.clear()
            now = time.monotonic()
            if not self._wedged:
                self._expire_waiting_decodes(now)
            picked = self._next_unit(now)
            if picked is not None:
                self._start_unit(*picked, now)
                continue
            self._refresh_holds(now)
            with suppress(TimeoutError):
                await asyncio.wait_for(self._slot_changed.wait(), self._next_wake(now))

    def _expire_waiting_decodes(self, now: float) -> None:
        """Refuse never-selected work even if no model can take another unit."""
        for job in tuple(self._waiting.values()):
            if isinstance(job, _DecodeJob) and now >= job.admission_deadline_at:
                self._reply_to_decode(job, kind=DECODE_ADMISSION_EXPIRED)

    async def _cancel(self, request_id: str, connection: _Connection) -> None:
        if (recall := connection.recall_tasks.pop(request_id, None)) is not None:
            recall.cancel()
        job = self._jobs.get(request_id)
        if job is not None and job.connection is not connection:
            # Another connection's request: unknown to this one, never its to drop.
            job = None
        if isinstance(job, _DecodeJob) and job.delivery is not None:
            # One terminal result is already committed to this request, possibly on the wire.
            return
        # Released unless native work for it is executing right now: queued,
        # between synthesis batches or handed the slot but not yet started, it
        # simply leaves, and an unknown id holds nothing at all.
        released = job is None or self._withdraw(job)
        await connection.send(
            {"type": "cancelled", "id": request_id, "released": released}
        )

    def _withdraw(self, job: _Job) -> bool:
        """End a request on a cancel or its connection's close; whether it let go.

        One whose native call is executing keeps that call's slot until it returns,
        but no longer counts for D2: a reply its decode held may go at once, in the
        lent slot. So the dispatcher looks again whichever way it ends.
        """
        released = not job.running
        job.cancelled = True
        self._cancel_held_batch(job.request_id)
        if released:
            self._finish(job)
            self._emit(job, "cancelled")
        self._slot_changed.set()
        return released

    def _finish(self, job: _Job) -> None:
        """Retire the job's request.

        A unit of it that is not executing a native call gives the slot back
        here, before anything is written to its peer: a terminal answer to a
        peer that stopped reading holds no other conversation's work.
        """
        self._jobs.pop(job.request_id, None)
        self._waiting.pop(job.request_id, None)
        job.connection.request_ids.discard(job.request_id)
        if not job.running:
            self._release_slot(job)
        self._slot_changed.set()

    @contextmanager
    def _native(
        self,
        operation: NativeOperation,
        job: _Job,
        bound_s: float,
        input_size: int | None,
    ) -> Generator[None]:
        """One native call: bounded (`_watched`), and holding the slot until it
        returns; what the unit does after (sending its result) holds nothing. A
        reply batch that returned teaches ĉ_tts (`_learn_batch_time`)."""
        try:
            with self._watched(operation, job, bound_s, input_size):
                yield
        finally:
            unit = self._release_slot(job)
            if unit is not None:
                self._learn_batch_time(unit)

    @contextmanager
    def _watched(
        self,
        operation: NativeOperation,
        job: _Job,
        bound_s: float,
        input_size: int | None,
    ) -> Generator[None]:
        """Bound one native call: still running `bound_s` on, the service is wedged.

        A timer on the loop, cancelled when the call returns, so it costs the
        call nothing; it fires only while the loop runs, which a native call
        that releases the GIL leaves it free to.
        """
        started = time.monotonic()
        timer = asyncio.get_running_loop().call_later(
            bound_s, self._declare_wedged, operation, job, started, input_size
        )
        try:
            yield
        finally:
            timer.cancel()

    def _declare_wedged(
        self,
        operation: NativeOperation,
        job: _Job,
        started: float,
        input_size: int | None,
        *,
        reason: str | None = None,
    ) -> None:
        """Report the exhausted native operation, then retire the service."""
        if self._wedged:
            return
        self._wedged = True
        # The end is scheduled first: a failing report must not leave a service
        # that refuses everything and is never replaced.
        self._verdict = asyncio.get_running_loop().create_task(
            self._end_wedged(), name="inference-wedged"
        )
        emit_event(
            "inference.wedged",
            severity=logging.ERROR,
            component="inference",
            operation=operation,
            outcome="budget_exhausted" if reason is not None else "wedged",
            reason=reason,
            session_id=job.session_id,
            duration_ms=(time.monotonic() - started) * 1000.0,
            input_size=input_size,
            pid=os.getpid(),
        )

    async def _end_wedged(self) -> None:
        """Fail every job on every connection `wedged`, flush the log, and exit.

        `os._exit`, because an orderly exit joins the executor's threads, and one
        of them may never return. Peers are told within `WEDGED_NOTICE_S`; one
        that stopped reading is left to learn it from the closed socket.
        """
        jobs = tuple(
            job for job in self._jobs.values()
            if not isinstance(job, _DecodeJob) or job.delivery is None
        )
        for job in jobs:
            job.cancelled = True
            self._finish(job)
            self._emit(job, "wedged")
        notices = [
            asyncio.ensure_future(
                job.connection.send(
                    {"type": "error", "id": job.request_id, "kind": "wedged"}
                )
            )
            for job in jobs
        ]
        if notices:
            _sent, unsent = await asyncio.wait(notices, timeout=WEDGED_NOTICE_S)
            for notice in unsent:
                notice.cancel()
            await asyncio.gather(*notices, return_exceptions=True)
        flush_logs()
        os._exit(WEDGED_EXIT_STATUS)

    @staticmethod
    def _emit(
        job: _Job, outcome: str, *, reason: str | None = None, error_type: str | None = None,
    ) -> None:
        now = time.monotonic()
        operation: Operation = (
            "transcribe"
            if isinstance(job, _DecodeJob)
            else "embed"
            if isinstance(job, _RecallJob)
            else "synthesize"
        )
        emit_event(
            "inference.request",
            component="inference",
            operation=operation,
            outcome=outcome,
            priority=job.priority,
            session_id=job.session_id,
            duration_ms=job.service_s * 1000.0,
            queue_ms=max(0.0, (now - job.enqueued_at - job.service_s) * 1000.0),
            policy_hold_ms=job.policy_hold_s(now) * 1000.0,
            slot_wait_ms=job.slot_wait_s * 1000.0,
            due_miss_ms=job.due_miss_s * 1000.0,
            overlap_ms=job.overlap_s * 1000.0,
            count=job.units,
            reason=reason,
            error_type=error_type,
        )

    async def _send_decode_reply(self, job: _DecodeJob, header: dict[str, object]) -> bool:
        """Bound delivery without using the service's wake-up time as a verdict."""
        # The caller already allows the same notice margin after admission and execution.
        remaining = job.deadline_at + WEDGED_NOTICE_S - time.monotonic()
        if remaining <= 0.0:
            return False
        try:
            async with asyncio.timeout(remaining):
                await job.connection.send(header)
        except TimeoutError:
            return False
        return True

    def _reply_to_decode(
        self, job: _DecodeJob, *, kind: str | None = None, transcript: dict[str, object] | None = None,
        native_error: str | None = None,
    ) -> asyncio.Task[None]:
        """Commit one terminal verdict and hand only delivery to an owned task."""
        assert job.delivery is None
        header: dict[str, object]
        if kind is None:
            assert transcript is not None
            header = transcript
        else:
            header = {"type": "error", "id": job.request_id, "kind": kind}
        self._waiting.pop(job.request_id, None)
        self._release_slot(job)
        task = asyncio.create_task(
            self._deliver_decode(job, header, kind, native_error), name="inference-decode-delivery",
        )
        job.delivery = task
        self._unit_tasks.add(task)
        task.add_done_callback(lambda done: self._decode_delivery_ended(job, done))
        self._slot_changed.set()
        return task

    def _decode_delivery_ended(self, job: _DecodeJob, task: asyncio.Task[None]) -> None:
        # Also runs if the owner closed before the delivery coroutine first ran.
        self._finish(job)
        self._unit_ended(task)

    async def _deliver_decode(
        self, job: _DecodeJob, header: dict[str, object], kind: str | None, native_error: str | None,
    ) -> None:
        outcome = "success" if kind is None else "error"
        try:
            if not await self._send_decode_reply(job, header):
                outcome = "delivery_expired"
        except (OSError, ProtocolError):
            outcome = "delivery_failed"
        except asyncio.CancelledError:
            outcome = "delivery_cancelled"
            raise
        finally:
            self._emit(job, outcome, reason=kind, error_type=native_error)

    async def _serve_decode(self, job: _DecodeJob) -> None:
        if time.monotonic() >= job.admission_deadline_at:
            await asyncio.shield(self._reply_to_decode(job, kind=DECODE_ADMISSION_EXPIRED))
            return
        decoder = self._decoder
        if decoder is None:
            await asyncio.shield(self._reply_to_decode(job, kind="unavailable"))
            return
        from therapy.extensions import InferenceRouteUnavailable

        job.running = True
        started = time.monotonic()
        native_error: str | None = None
        not_admitted = False
        transcript: dict[str, object] | None = None
        try:
            result, entered = await self._run_decode(job, decoder)
            if result is not None:
                candidate = {**_result_fields(result), "type": "transcript", "id": job.request_id}
                validate_message(candidate, b"")
                transcript = candidate
        except asyncio.CancelledError:
            self._finish(job)
            raise
        except InferenceRouteUnavailable:
            entered = True
            not_admitted = True
        except Exception as exc:
            entered = True
            native_error = type(exc).__name__
        finally:
            job.service_s += time.monotonic() - started
            job.running = False
        if self._wedged and self._verdict is not None:
            await asyncio.shield(self._verdict)
            return
        if job.cancelled:
            self._finish(job)
            self._emit(job, "cancelled")
            return
        kind = None
        if transcript is None:
            kind = "not_admitted" if not_admitted else (
                "decode" if native_error is not None else (
                    "deadline" if entered else DECODE_ADMISSION_EXPIRED
                )
            )
        await asyncio.shield(
            self._reply_to_decode(job, kind=kind, transcript=transcript, native_error=native_error),
        )

    async def _run_decode(self, job: _DecodeJob, decoder: Decoder) -> tuple[DecodeResult | None, bool]:
        """Bound executor admission separately; hold the slot during native work."""
        loop = asyncio.get_running_loop()
        entered: asyncio.Future[None] = loop.create_future()
        samples = len(job.payload) // 2
        quiet_s = self._hang.decode_bound_s(samples / _DECODE_SAMPLE_RATE)
        monitor = DecodeMonitor(
            now=time.monotonic,
            admission_deadline=job.admission_deadline_at,
            quiet_s=quiet_s,
            attempt_s=job.attempt_s or max(quiet_s, job.deadline_at - job.enqueued_at),
        )
        timer: asyncio.TimerHandle | None = None

        def poll() -> None:
            nonlocal timer
            if timer is not None:
                timer.cancel()
                timer = None
            budget = monitor.budget()
            if budget is None:
                return
            started, remaining, reason = budget
            if remaining > 0.0:
                timer = loop.call_later(remaining, poll)
            else:
                self._declare_wedged("transcribe", job, started, samples, reason=reason)

        def acknowledge_entry() -> None:
            if not entered.done():
                entered.set_result(None)
                poll()

        def post_entry() -> None:
            loop.call_soon_threadsafe(acknowledge_entry)

        def call_decoder() -> DecodeResult | None:
            if job.cancelled:
                return None
            from therapy.extensions import InferenceRouteUnavailable, SpeechSlot
            from therapy.inference_routing import (
                local_speech_permitted,
                voice_account_id,
            )

            slot: SpeechSlot = "live_stt" if job.turn_piece is not None else "batch_stt"

            def route_current(stamp: str | None) -> bool:
                return local_speech_permitted(voice_account_id(job.account_id), slot, route_stamp=stamp)

            if not route_current(job.route_stamp):
                raise InferenceRouteUnavailable("not_admitted")
            return monitor.run(
                lambda: self._streamed_turns.decode(
                    decoder, job.payload, job.no_speech, job.language,
                    turn_id=None if job.turn_id is None else (job.account_id, job.session_id, job.turn_id),
                    turn_piece=job.turn_piece,
                    route_stamp=job.route_stamp,
                    route_current=route_current,
                ),
                post_entry,
            )

        native = asyncio.create_task(asyncio.to_thread(call_decoder))
        try:
            done, _ = await asyncio.wait(
                (native, entered),
                timeout=max(0.0, job.admission_deadline_at - time.monotonic()),
                return_when=asyncio.FIRST_COMPLETED,
            )
            if not done and monitor.close_admission():
                return None, False
            try:
                result = await native
                return result, not monitor.close_admission()
            finally:
                # Even if the loop saw completion before the timer, judge its recorded time.
                poll()
        finally:
            entered.cancel()
            if timer is not None:
                timer.cancel()
            if not native.done():
                monitor.close_admission()
                native.cancel()
            self._release_slot(job)

    async def _end_synthesis(self, job: _SynthesisJob, kind: str | None) -> None:
        """Retire a synthesis and send its one terminal frame.

        A cancelled request still gets ``done``: it is how the caller learns
        the batch that was executing when it cancelled has returned.
        """
        job.running = False
        self._finish(job)
        if job.cancelled:
            terminal: dict[str, object] = {"type": "done", "id": job.request_id}
            outcome = "cancelled"
        elif kind is None:
            terminal = {"type": "done", "id": job.request_id}
            outcome = "success"
        else:
            terminal = {"type": "error", "id": job.request_id, "kind": kind}
            outcome = "error"
        try:
            await job.connection.send(terminal)
        except (OSError, ProtocolError):
            outcome = "cancelled" if job.cancelled else "error"
        self._emit(job, outcome)

    async def _voice_for(self, job: _SynthesisJob, synthesizer: Synthesizer) -> object:
        """The job's conversation voice, bound on its first reply and kept.

        Only one prepare runs at a time (one call per model), so a key is never
        bound twice at once.
        """
        key: _VoiceKey = (job.account_id, job.session_id, job.voice)
        if key in self._voices:
            self._voices.move_to_end(key)
            return self._voices[key]
        voice = await asyncio.to_thread(
            _bind_voice, synthesizer, job.voice, job.session_id
        )
        self._voices[key] = voice
        if len(self._voices) > _MAX_VOICE_BINDINGS:
            self._voices.popitem(last=False)
        return voice

    async def _serve_synthesis(self, job: _SynthesisJob) -> None:
        """Run the reply's next unit: its prepare, or its next batch."""
        synthesizer = self._synthesizer
        if synthesizer is None:
            await self._end_synthesis(job, "unavailable")
        elif time.monotonic() >= job.deadline_at:
            await self._end_synthesis(job, "deadline")
        elif job.batches is None:
            await self._prepare_synthesis(job, synthesizer)
        else:
            await self._serve_synthesis_batch(job, synthesizer, job.batches)

    async def _prepare_synthesis(
        self, job: _SynthesisJob, synthesizer: Synthesizer
    ) -> None:
        """Phonemize and batch the text, then queue the first batch."""
        self._report(job, "running")
        job.running = True
        started = time.monotonic()
        try:
            with self._native("prepare", job, self._hang.prepare_s, len(job.text)):
                voice = await self._voice_for(job, synthesizer)
                batches = await asyncio.to_thread(
                    synthesizer.prepare, voice, job.text, job.language,
                    **({"speed": job.speed} if job.speed != 1.0 else {}),
                )
        except Exception:
            job.service_s += time.monotonic() - started
            await self._end_synthesis(job, "synthesize")
            return
        job.service_s += time.monotonic() - started
        job.running = False
        job.batches = deque(batches)
        if job.cancelled or not job.batches:
            await self._end_synthesis(job, None)
            return
        self._requeue(job, progressed=False)

    async def _serve_synthesis_batch(
        self, job: _SynthesisJob, synthesizer: Synthesizer, batches: deque[object]
    ) -> None:
        """Run one batch, stream it, and queue the next one for its turn."""
        batch = batches.popleft()
        stall = self._take_synthesis_stall(job)
        self._report(job, "running")
        job.running = True
        started = time.monotonic()
        try:
            with self._native(
                "synthesize", job, self._hang.synthesis_s, _batch_size(batch)
            ):
                if stall is None:
                    samples, sample_rate = await asyncio.to_thread(
                        synthesizer.synthesize, batch
                    )
                else:
                    self._held_batches[job.request_id] = stall
                    try:
                        samples, sample_rate = await asyncio.to_thread(
                            stall.synthesize_then_hold, synthesizer.synthesize, batch
                        )
                    finally:
                        self._held_batches.pop(job.request_id, None)
            audio = np.asarray(samples, dtype="<f4")
            if audio.ndim != 1:
                raise ValueError("synthesizer audio must be one-dimensional")
        except Exception:
            job.service_s += time.monotonic() - started
            await self._end_synthesis(job, "synthesize")
            return
        job.service_s += time.monotonic() - started
        job.running = False
        job.unit += 1
        if job.cancelled:
            await self._end_synthesis(job, None)
            return
        if time.monotonic() >= job.deadline_at:
            await self._end_synthesis(job, "deadline")
            return
        if audio.size:
            try:
                await job.connection.send(
                    {
                        "type": "audio",
                        "id": job.request_id,
                        "seq": job.sequence,
                        "sample_rate": sample_rate,
                    },
                    audio.tobytes(order="C"),
                )
            except (OSError, ProtocolError):
                self._finish(job)
                self._emit(job, "error")
                return
            job.sequence += 1
            job.delivered(audio.size / sample_rate, time.monotonic())
        if batches:
            self._requeue(job, progressed=bool(audio.size))
        else:
            await self._end_synthesis(job, None)

    async def _end_recall(self, job: _RecallJob, kind: str | None) -> None:
        """Retire a recall and send its one answer; a cancelled one gets none."""
        job.running = False
        self._finish(job)
        if job.cancelled:
            self._emit(job, "cancelled")
            return
        payload = b""
        if kind is None:
            matrix = np.stack(job.vectors).astype("<f4", copy=False)
            header: dict[str, object] = {
                "type": "embedding",
                "id": job.request_id,
                "count": int(matrix.shape[0]),
                "dimension": int(matrix.shape[1]),
            }
            payload = matrix.tobytes(order="C")
            outcome = "success"
        else:
            header = {"type": "error", "id": job.request_id, "kind": kind}
            outcome = "error"
        try:
            await job.connection.send(header, payload)
        except (OSError, ProtocolError):
            outcome = "error"
        self._emit(job, outcome)

    async def _serve_recall(self, job: _RecallJob) -> None:
        """Embed the job's next chunk; answer once the last chunk is done."""
        if time.monotonic() >= job.deadline_at:
            await self._end_recall(job, "deadline")
            return
        embedder = self._embedder
        if embedder is None:
            await self._end_recall(job, "unavailable")
            return
        done = len(job.vectors)
        chunk = job.texts[done : done + _RECALL_CHUNK]
        job.running = True
        started = time.monotonic()
        try:
            with self._native("embed", job, self._hang.recall_s, len(chunk)):
                vectors = await asyncio.to_thread(_embed, embedder, job.kind, chunk)
        except Exception:
            job.service_s += time.monotonic() - started
            await self._end_recall(job, "embed")
            return
        job.service_s += time.monotonic() - started
        job.running = False
        if job.cancelled:
            await self._end_recall(job, None)
            return
        if job.vectors and vectors[0].shape != job.vectors[0].shape:
            await self._end_recall(job, "embed")
            return
        job.vectors.extend(vectors)
        if len(job.vectors) < len(job.texts):
            self._requeue(job, progressed=False)
            return
        await self._end_recall(job, None)

    def _resolve_pending(self, key: TurnKey, pending: _PendingTranscript) -> None:
        if self._pending_transcripts.get(key) is pending:
            del self._pending_transcripts[key]
            if pending.expiry is not None:
                pending.expiry.cancel()
            pending.event.set()

    def _transcript_fenced(self, key: TurnKey) -> bool:
        cutoff = asyncio.get_running_loop().time() - _FENCE_TTL_S
        while self._fenced_turns and next(iter(self._fenced_turns.values())) <= cutoff:
            self._fenced_turns.popitem(last=False)
        return key in self._fenced_turns

    async def _transcript_control(self, header: dict[str, object], connection: _Connection) -> None:
        key = _transcript_turn(header)
        pending = self._pending_transcripts.get(key)
        request_id = header.get("id")
        match header["type"]:
            case "expect_transcript":
                accepted = not self._transcript_fenced(key)
                if accepted:
                    attempt_id = cast(str, header["attempt_id"])
                    stamp = cast(str | None, header.get("route_stamp"))
                    if pending is None or pending.owner is not connection or (
                        pending.attempt_id, pending.route_stamp
                    ) != (attempt_id, stamp):
                        previous = pending
                        pending = self._pending_transcripts[key] = _PendingTranscript(attempt_id, stamp, connection)
                        if previous is not None:
                            if previous.expiry is not None:
                                previous.expiry.cancel()
                            previous.event.set()
                    elif pending.expiry is not None:
                        pending.expiry.cancel()
                    self._pending_transcripts.move_to_end(key)
                    pending.expiry = asyncio.get_running_loop().call_later(
                        _PENDING_TTL_S, self._resolve_pending, key, pending,
                    )
                    if len(self._pending_transcripts) > _MAX_PENDING_TRANSCRIPTS:
                        oldest = next(iter(self._pending_transcripts))
                        self._resolve_pending(oldest, self._pending_transcripts[oldest])
                await connection.send({"type": "expect_transcript_ack", "id": request_id, "accepted": accepted})
                return
            case "abandon_transcript":
                if pending is not None and pending.owner is connection and pending.attempt_id == header["attempt_id"]:
                    self._resolve_pending(key, pending)
            case "clear_pending_transcript":
                self._transcript_fenced(key)
                self._fenced_turns[key] = asyncio.get_running_loop().time()
                self._fenced_turns.move_to_end(key)
                if len(self._fenced_turns) > _MAX_FENCED_TURNS:
                    self._fenced_turns.popitem(last=False)
                self._streamed_turns.clear_transcript(key, cast(str | None, header.get("sha256")))
                if pending is not None:
                    self._resolve_pending(key, pending)
            case _:
                raise ProtocolError("invalid_message", "unknown transcript control")
        if request_id is not None:
            await connection.send({"type": "done", "id": request_id})

    async def _remember_transcript(self, header: dict[str, object], connection: _Connection) -> None:
        key = _transcript_turn(header)
        stamp = cast(str | None, header.get("route_stamp"))
        attempt = header.get("attempt_id")
        pending = self._pending_transcripts.get(key)
        if attempt is None:
            if pending is not None or self._transcript_fenced(key):
                return
        elif pending is None or pending.owner is not connection or (
            pending.attempt_id, pending.route_stamp
        ) != (attempt, stamp):
            return
        current = await asyncio.to_thread(_transcript_route_current, key[0], stamp)
        if self._pending_transcripts.get(key) is not pending or self._transcript_fenced(key):
            return
        if current:
            raw_prob = header.get("language_probability")
            self._streamed_turns.remember_transcript(
                key, sha256=cast(str, header["sha256"]), samples=cast(int, header["samples"]),
                first_loud=cast(int, header["first_loud"]), text=cast(str, header["text"]),
                language=cast(str | None, header["language"]),
                quality=cast(TranscriptQuality, header.get("quality", "unknown")),
                language_probability=None if raw_prob is None else float(cast(int | float, raw_prob)),
                route_stamp=stamp,
            )
        if pending is not None:
            self._resolve_pending(key, pending)

    def _start_transcript_recall(self, frame: Frame, connection: _Connection) -> None:
        request_id = cast(str, frame.header["id"])
        if request_id in connection.recall_tasks:
            raise ProtocolError("invalid_message", "duplicate transcript recall id")
        key = _transcript_turn(frame.header)
        # Snapshot before yielding. A remember either precedes this lookup or
        # publishes the transcript before it sets the pending attempt's event.
        kept = self._streamed_turns.has_transcript(key)
        pending = self._pending_transcripts.get(key)
        task = asyncio.create_task(self._recall_transcript(frame, connection, key, kept, pending))
        connection.recall_tasks[request_id] = task

        def _clear_recall(_done: asyncio.Task[None]) -> None:
            if connection.recall_tasks.get(request_id) is task:
                connection.recall_tasks.pop(request_id, None)

        task.add_done_callback(_clear_recall)

    async def _recall_transcript(
        self, frame: Frame, connection: _Connection, key: TurnKey, kept: bool, pending: _PendingTranscript | None,
    ) -> None:
        request_id = cast(str, frame.header["id"])
        stamp = cast(str | None, frame.header.get("route_stamp"))

        def is_live() -> bool:
            return (
                not connection.closed
                and not connection.writer.is_closing()
                and connection.recall_tasks.get(request_id) is asyncio.current_task()
            )

        def match() -> MatchedTranscript | None:
            return self._streamed_turns.match_transcript(
                key, frame.payload, route_stamp=stamp,
                route_current=lambda candidate: _transcript_route_current(key[0], candidate),
            )

        wait_s = float(min(cast(int | float, frame.header.get("wait_s", 0.0)), _MAX_TRANSCRIPT_WAIT_S))
        matched: MatchedTranscript | None = None
        try:
            if kept:
                matched = await asyncio.to_thread(match)
                if matched is not None and not matched.current:
                    if is_live():
                        self._streamed_turns.consume_transcript(key, matched)
                    matched = None
            if matched is None and pending is not None and wait_s > 0:
                with suppress(TimeoutError):
                    async with asyncio.timeout(wait_s):
                        while True:
                            await pending.event.wait()
                            next_pending = self._pending_transcripts.get(key)
                            if next_pending is None or next_pending is pending:
                                break
                            pending = next_pending
                if self._streamed_turns.has_transcript(key):
                    matched = await asyncio.to_thread(match)
                    if matched is not None and not matched.current:
                        if is_live():
                            self._streamed_turns.consume_transcript(key, matched)
                        matched = None
        except Exception:
            logger.exception("Live transcript recall failed")
            matched = None

        async with connection.write_lock:
            if not is_live():
                return
            recalled = None if matched is None else self._streamed_turns.consume_transcript(key, matched)
            with suppress(OSError, ProtocolError):
                await write_frame(connection.writer, {
                    "type": "recalled_transcript", "id": request_id,
                    "text": None if recalled is None else recalled[0],
                    "language": None if recalled is None else recalled[1],
                    "quality": "unknown" if recalled is None else recalled[2],
                    **({"language_probability": recalled[3]} if recalled is not None and recalled[3] is not None else {}),
                })

    async def _connection(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        connection = _Connection(writer, asyncio.Lock(), set())
        state_writer = asyncio.create_task(
            connection.write_states(), name="inference-state-writer"
        )
        try:
            while True:
                frame = await read_frame(reader)
                message_type = frame.header["type"]
                if message_type == "hello":
                    await self._hello(
                        connection, cast(str | None, frame.header.get("id"))
                    )
                elif message_type == "transcribe":
                    await self._enqueue_transcription(frame, connection)
                elif message_type == "synthesize":
                    await self._enqueue_synthesis(frame, connection)
                elif message_type == "embed":
                    await self._enqueue_recall(frame, connection)
                elif message_type == "expedite":
                    self._expedite(frame, connection)
                elif message_type == "cancel":
                    await self._cancel(cast(str, frame.header["id"]), connection)
                elif message_type == "remember_transcript":
                    await self._remember_transcript(frame.header, connection)
                elif message_type == "recall_transcript":
                    self._start_transcript_recall(frame, connection)
                elif message_type in {"expect_transcript", "abandon_transcript", "clear_pending_transcript"}:
                    await self._transcript_control(frame.header, connection)
                elif message_type == "forget_turn":
                    self._streamed_turns.forget(_transcript_turn(frame.header))
                elif message_type == "stall_fault":
                    await self._stall_fault(frame, connection)
                elif message_type == "synthesis_stall":
                    await self._arm_synthesis_stall(frame, connection)
        except (OSError, ProtocolError):
            pass
        finally:
            connection.closed = True
            for key, pending in tuple(self._pending_transcripts.items()):
                if pending.owner is connection:
                    self._resolve_pending(key, pending)
            deliveries = list(connection.recall_tasks.values())
            connection.recall_tasks.clear()
            for recall in deliveries:
                recall.cancel()
            for request_id in tuple(connection.request_ids):
                job = self._jobs.get(request_id)
                if job is not None:
                    if isinstance(job, _DecodeJob) and job.delivery is not None:
                        job.delivery.cancel()
                        deliveries.append(job.delivery)
                    else:
                        self._withdraw(job)
            state_writer.cancel()
            await asyncio.gather(*deliveries, return_exceptions=True)
            with suppress(asyncio.CancelledError):
                await state_writer
            writer.close()
            with suppress(OSError):
                await writer.wait_closed()

    async def run(self) -> None:
        """Load every model and serve until cancelled."""
        if self._owned_socket is None:
            self._socket_path.parent.mkdir(parents=True, exist_ok=True)
            self._socket_path.unlink(missing_ok=True)
        else:
            self._owned_socket.require_absent()
        server = await asyncio.start_unix_server(
            self._connection, path=str(self._socket_path if self._owned_socket is None else self._owned_socket.bind_path)
        )
        if self._owned_socket is not None:
            self._owned_socket.capture()
        dispatcher = self._dispatcher = asyncio.create_task(
            self._dispatch(), name="inference-dispatcher"
        )
        loader_task = self._loader_task = asyncio.create_task(
            self._load(), name="inference-loader"
        )
        background = [
            loader_task,
            dispatcher,
            asyncio.create_task(
                self._heartbeat_states(), name="inference-state-heartbeat"
            ),
        ]
        if self._beacon is not None:
            background.append(
                asyncio.create_task(
                    publish_loop_heartbeat(self._beacon, self._heartbeat_interval_s),
                    name="inference-loop-heartbeat",
                )
            )
        try:
            async with server:
                await server.serve_forever()
        finally:
            for task in (*background, *self._unit_tasks):
                task.cancel()
            await asyncio.gather(*background, *self._unit_tasks, return_exceptions=True)
            if self._owned_socket is None:
                self._socket_path.unlink(missing_ok=True)
            else:
                self._owned_socket.cleanup()
