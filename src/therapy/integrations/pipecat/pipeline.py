"""Pipecat pipeline assembly inside the framework integration boundary.

Framework: Pipecat with SmallWebRTCTransport (docs/framework-spike.md).
Everything domain-shaped (prompts, language tables, voice maps) lives in
framework-free modules; a framework swap is contained within
`therapy.integrations.pipecat` and the client transport layer.

Pipeline per connection:

    transport.input (WebRTC)
      → VADProcessor (Silero)
      → MultilingualWhisperSTT (per-utterance language detection)
      → TurnRelay (voice-switch TTS to the turn's language; transcript → client)
      → context.user aggregator
      → LLM (provider-agnostic factory: anthropic | openrouter | ollama)
      → BotTextRelay (full reply text → client data channel)
      → Kokoro TTS
      → TTFAMonitor (time-to-first-audio)
      → transport.output
      → context.assistant aggregator

Typed turns arrive on the data channel (`on_app_message`) and are appended
to the same context — voice and text are one conversation.

Replies are voice-first for both typed and spoken turns. Each user turn pushes
`LLMConfigureOutputFrame(skip_tts=…)`; only the client's explicit
`voice_replies=false` override suppresses synthesis.

Reply language: per turn, `ReplyLanguage` picks the reply
language — word-level dominant language of the phrase in auto mode, or the
user's pin sent as a `reply_language` data-channel override (`null` = auto).
The pin constrains replies and TTS voice only; STT stays auto.

Memory: each connection is one session in the local store — every
turn is recorded (language, modality, timestamps), raw utterance audio is
archived on the host, and new sessions open with prior summaries plus the
user model in context (older history never verbatim). On disconnect the
session is summarized and distilled in the background.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import hashlib
import inspect
import itertools
import logging
import math
import os
import re
import sqlite3
import tempfile
import threading
import time
import unicodedata
import uuid
import wave as _wave
from collections import Counter, OrderedDict, deque
from collections.abc import (
    AsyncGenerator,
    AsyncIterator,
    Awaitable,
    Callable,
    Collection,
    Container,
    Coroutine,
    Generator,
    Iterable,
    Mapping,
    MutableSet,
    Sequence,
)
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import AsyncExitStack, aclosing, contextmanager, suppress
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass, field, replace
from difflib import SequenceMatcher
from enum import Enum
from functools import partial, wraps
from pathlib import Path
from time import time as _recovery_wall_time
from types import CoroutineType, TracebackType
from typing import (
    TYPE_CHECKING,
    Final,
    Literal,
    NamedTuple,
    Protocol,
    TypedDict,
    cast,
    get_args,
    runtime_checkable,
)
from weakref import WeakKeyDictionary, ref

import numpy as np
from kokoro_onnx.trim import (
    trim as _trim_kokoro_audio,  # pyright: ignore[reportUnknownVariableType]
)
from numpy.typing import NDArray
from pipecat.audio.turn.base_turn_analyzer import BaseTurnAnalyzer
from pipecat.audio.turn.smart_turn._whisper_features import (
    compute_whisper_log_mel_features,
)
from pipecat.audio.turn.smart_turn.base_smart_turn import BaseSmartTurn
from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzerV3
from pipecat.audio.utils import (
    create_stream_resampler,  # pyright: ignore[reportUnknownVariableType]
)
from pipecat.audio.vad.silero import SileroOnnxModel, SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADAnalyzer, VADParams, VADState
from pipecat.frames.frames import (
    AggregatedTextFrame,
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    CancelFrame,
    ControlFrame,
    EndFrame,
    ErrorFrame,
    Frame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    InterruptionFrame,
    LLMConfigureOutputFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMMessagesAppendFrame,
    LLMMessagesTransformFrame,
    LLMTextFrame,
    OutputTransportMessageFrame,
    OutputTransportMessageUrgentFrame,
    StartFrame,
    StopFrame,
    SystemFrame,
    TextFrame,
    TranscriptionFrame,
    TranslationFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    TTSUpdateSettingsFrame,
    UninterruptibleFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
    VADParamsUpdateFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.metrics.metrics import MetricsData
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import WorkerRunner
from pipecat.pipeline.worker import (
    CANCEL_TIMEOUT_SECS,
    PipelineParams,
    PipelineWorker,
)
from pipecat.processors.aggregators.llm_context import LLMContext, LLMContextMessage
from pipecat.processors.aggregators.llm_response_universal import (
    LLMAssistantAggregator,
    LLMUserAggregator,
    LLMUserAggregatorParams,
)
from pipecat.processors.audio.vad_processor import VADProcessor
from pipecat.processors.frame_processor import (
    FrameCallback,
    FrameDirection,
    FrameProcessor,
)
from pipecat.processors.frameworks.rtvi import RTVIObserverParams
from pipecat.processors.metrics.frame_processor_metrics import FrameProcessorMetrics
from pipecat.services.kokoro.tts import KokoroTTSService, KokoroTTSSettings
from pipecat.services.tts_service import TTSService
from pipecat.services.whisper.stt import WhisperSTTService, WhisperSTTSettings
from pipecat.transcriptions.language import Language
from pipecat.transports.base_transport import TransportParams
from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection
from pipecat.transports.smallwebrtc.transport import (
    SmallWebRTCClient,
    SmallWebRTCTransport,
)
from pipecat.turns.types import ProcessFrameResult
from pipecat.turns.user_start import BaseUserTurnStartStrategy
from pipecat.turns.user_stop.base_user_turn_stop_strategy import (
    BaseUserTurnStopStrategy,
)
from pipecat.utils.env import env_truthy
from pipecat.utils.time import time_now_iso8601
from pipecat.utils.tracing.service_decorators import (
    traced_tts as _pipecat_traced_tts,  # pyright: ignore[reportUnknownVariableType]
)

from therapy import extensions, llm_defaults
from therapy.dialogue.dispatch import (
    QualifiedReply,
    ReplyDispatch,
    qualified_reply_outcome,
    reply_fallback,
    resolve_reply_dispatch,
    unavailable_reply,
)
from therapy.dialogue.language_choice import (
    ReplyLanguage,
    ReplyLanguageBaseline,
    dominant_language,
    label_language,
    reply_language_override_effect,
)
from therapy.dialogue.llm_transport import llm_request_scope
from therapy.dialogue.modality import TEXT, VOICE, ReplyModality
from therapy.dialogue.policy import (
    build_system_prompt,
    crisis_location_code,
    language_pin_note,
    language_switch_note,
    plain_text_reply_note,
    rehydrate_messages,
    rehydrated_turns,
    reply_language_reminder,
    resume_note,
)
from therapy.dialogue.publication import reserve_display
from therapy.dialogue.reply_warmth import ollama_endpoint
from therapy.dialogue.responder import Message, complete_policy_reply
from therapy.dialogue.styles import ConversationStyle, style_switch_note
from therapy.extensions import (
    AssistantTurnCommit,
    InferenceRouteUnavailable,
    LLMRoute,
    ProviderQuotaOrAuthError,
    ReplyPolicyContext,
    TTSRoute,
    UnheardCapture,
    VoiceTiming,
)
from therapy.inference.decode_progress import (
    ObservedWhisperBackend,
    decode_checkpoint,
    decode_request_budget_s,
)
from therapy.inference.protocol import JobState
from therapy.inference.types import DecodedUtterance
from therapy.inference_routing import (
    canonical_account_id,
    default_credential_ref,
    llm_key,
    report_provider_status,
    require_credential,
    require_route_current,
    resolve_chat_route,
)
from therapy.integrations.pipecat.dialogue_context import DialogueContext, DialogueRow
from therapy.integrations.pipecat.headless import (
    HeadlessEndpoint,
    HeadlessTransport,
)
from therapy.integrations.pipecat.headless import (
    RecoveryPhase as HeadlessRecoveryPhase,
)
from therapy.knowledge.context import (
    MEMORY_MARKER,
    ContextAssembler,
    TurnContext,
    replace_longitudinal_context,
)
from therapy.knowledge.embeddings import (
    RecallPriority,
    recall_deadline,
    recall_priority,
)
from therapy.knowledge.user_model import UserModel
from therapy.lifecycle import user_turn_quality, wake_assistant_commit
from therapy.memory import MemoryStore
from therapy.memory.finalizer import (
    cancel_session_finalizer,
    finalize_owned_session,
    reconnect_grace_secs,
    register_session_finalizer,
)
from therapy.memory.finalizer import (
    drain_session_finalizers as drain_registered_session_finalizers,
)
from therapy.memory.finalizer import (
    generate_session_artifacts as generate_session_artifacts,
)
from therapy.memory.lease import LeaseClock, LeaseSource
from therapy.memory.store import (
    CONNECT_TIMEOUT_S,
    AnswerMemberWriteError,
    EmotionAnchor,
    EmotionRecording,
    RowDict,
    SessionDeletedError,
    StaleVoiceIntakeClaimError,
    VoiceIntakeCapacityError,
    VoiceIntakeRecord,
    VoiceReplyRecovery,
    VoiceReplyWriteResult,
    resume_window_secs,
    track_display_delivery,
)
from therapy.observability import clock, thread_cpu
from therapy.observability.context import TraceContext, current_trace_context
from therapy.observability.gc_pauses import thread_gc_ms
from therapy.observability.interactions import JsonValue, require_json_object
from therapy.observability.logging import emit_event
from therapy.observability.model import WorkloadClass
from therapy.observability.telemetry import (
    CompletedSpan,
    SpanLike,
    broad_span,
    outbound_tls_context,
    run_in_thread,
    run_model_load_in_thread,
)
from therapy.perception.ser_switch import emotion_enabled
from therapy.perception.stt import (
    DEFAULT_LANGUAGE,
    TranscriptQuality,
    clamp_language,
    classify_whisper_quality,
    failed_thresholds,
    genuine_foreign_speech,
    is_supported,
    joined_transcript_quality,
    keep_whole_decode,
    kokoro_cpu_threads,
    latin_speech,
    local_stt_backend,
    whisper_cpu_threads,
    whisper_model,
)
from therapy.speech import espeak_copies
from therapy.speech.providers import (
    ElevenLabsProvider,
    KokoroProvider,
    SpeechProvider,
    SpeechProviderError,
    provider_for_route,
)
from therapy.speech.spoken_text import has_spoken_words, spoken_text
from therapy.speech.tts import voice_for
from therapy.voice import (
    attention,
    floor,
    lifecycle_seams,
    live,
    peer_admission,
    push,
)
from therapy.voice.departure import DepartureWork
from therapy.voice.departure import voice_execution_id as _synthesis_id
from therapy.voice.fence import DEFAULT_ACCOUNT_ID, own_session, session_is_live
from therapy.voice.promotion import (
    Promotion,
    PromotionCancelled,
    PromotionControl,
    SessionCommitLost,
    current_promotion,
)
from therapy.voice.protocol import (
    presence_message,
    session_state_message,
    turn_message,
)
from therapy.voice.recovery_policy import (
    DECODE_PASSES_IN_STT,
    DECODE_PASSES_PER_RECORDING,
    FOREGROUND_REPLY_DEADLINE_S,
    FOREGROUND_REPLY_FIRST_WORD_S,
    FOREGROUND_REPLY_NO_PROGRESS_S,
    VOICE_RECOVERY_ATTEMPTS,
    VOICE_REPLY_OUTER_BOUND_S,
    VOICE_SYNTHESIS_ATTEMPTS,
    RecoveryPhase,
    RecoveryProgress,
    ReplyAudioProgress,
    voice_commit_wait_s,
)
from therapy.write_fence import writes_permitted

if TYPE_CHECKING:
    from faster_whisper import Segment, WhisperModel
    from onnxruntime import InferenceSession
    from openai import AsyncOpenAI, AsyncStream
    from openai.types.chat import ChatCompletionChunk, ChatCompletionMessageParam
    from pipecat.adapters.services.open_ai_adapter import OpenAILLMInvocationParams
    from pipecat.services.ollama.llm import OLLamaLLMService
    from pipecat.services.openai.base_llm import BaseOpenAILLMService
    from pipecat.services.openrouter.llm import OpenRouterLLMService

    from therapy.inference.client import InferenceUnavailable, SynthesisStream
    from therapy.perception.ser_adapter import Analyser, EmotionReadings

logger = logging.getLogger(__name__)

LANGUAGE_ENUM = {"en": Language.EN, "es": Language.ES, "pt": Language.PT}
_REPLY_OBLIGATION_GRACE_S = 1.5
#: Request and response frame metadata: the generation number of the requested reply
#: they belong to, all a frame carries of it; what it owes is the ledger's
#: (`_ReplyLedger`).
_REPLY_GENERATION: Final = "therapy.reply_generation"
_GUARDED_REPLY_KEY: Final = "therapy.guarded_reply_key"
_SAFETY_ACTION: Final = "therapy.safety_action"
_REPLY_CAPTURE_MODE: Final = "therapy.reply_capture_mode"
_POLICY_USER_TURN: Final = "therapy.policy_user_turn_id"
type _VoiceCaptureMode = Literal["manual", "hands_free"]
_PARTIAL_DEADLINE: Final = "therapy.partial_deadline"
#: Request metadata of a request sent unregistered (a typed turn's): the stored user
#: turn it answers, registered as its obligation where it reaches the assembler.
_ANSWERED_TURN: Final = "therapy.answers_turn_id"
#: Response frame metadata: the stored reply (by turn id) whose words they carry, for
#: the context's record of what it holds (`_RepliesInContext`).
_STORED_REPLY: Final = "therapy.stored_reply_id"
#: A reply's context is reconciled from one read of the session's stored turns; a
#: recoverable store error is read again, at most this many times in all, backing off
#: from the base and capped, and past that the reply goes ahead with what it has.
_CONTEXT_RECONCILE_ATTEMPTS = 3
_CONTEXT_RECONCILE_RETRY_BASE_S = 0.05
_CONTEXT_RECONCILE_RETRY_MAX_S = 0.2
#: How long a resumed conversation's opening memory note may take, from the
#: build, before the reply it is for goes ahead without it.
_OPENING_RECALL_DEADLINE_S = 2.0
#: How long a turn's own memory refresh may delay its reply; past it the reply
#: goes ahead with the note the conversation already had. It sits in front of
#: the model, so it adds to the silence before the answer: measured at 84 ms
#: p50 and 382 ms max in real-voice e2e runs, it only bites when the inference
#: service is behind, and it is a sliver of the 30 s the client's 120 s ceiling
#: leaves past the 90 s reply deadline (`_FOREGROUND_REPLY_DEADLINE_S`).
_TURN_RECALL_DEADLINE_S = 1.5
#: How long a transient aiortc "disconnected" gets to resolve before the
#: owner-left machinery treats it as a real departure (gate m41, instance B).
_TRANSIENT_OWNER_LEFT_GRACE_S = 1.0


async def load_off_the_event_loop[T](build: Callable[[], T]) -> T:
    """Build something slow somewhere other than the loop everyone shares.

    Voice and storage constructors can take seconds. Those seconds spent on the
    event loop are seconds the server answers nobody, including the WebRTC
    timers of the connection being set up.

    Runs as BACKGROUND rather than REALTIME deliberately. This is a connection
    coming up, and it must not wait behind the speech recognition of the
    conversation already in progress — that ordering is precisely how somebody
    ends up watching "connecting…" while the machine is busy answering someone
    else. Going through `run_in_thread` rather than `asyncio.to_thread` is also
    what puts this path on the executor metrics at all: it used to be the one
    offload the queue-wait number could not see, which made it invisible in
    exactly the incident it was most likely to explain.
    """
    from therapy.observability.model import WorkloadClass
    from therapy.observability.telemetry import run_in_thread

    return await run_in_thread(WorkloadClass.BACKGROUND, build)


# How long nothing may be happening about a turn I have taken in before I
# answer it myself.
#
# This is a backstop and nothing else. The honest answers — the words, or the
# refusal when there were none — both come from the end of the turn itself, and
# both are as quick as the machine is; this only speaks for the turn that
# reached neither because it was lost somewhere inside the pipeline, so that the
# owner is not left holding a recording behind a bubble that never settles.
#
# It used to be a fixed wall clock, and every value was wrong. Eight seconds
# fired while a reply was still being written on a machine that was warming the
# recall model, and the owner read "I could not make out any words" above the
# very sentence they had spoken. Sixty seconds never fired early, and left them
# staring at an unresolved bubble for a minute, which from where they sit is an
# app that does not work.
#
# The mistake was the clock, not the number: from out here a starved machine and
# a lost turn look identical *if all you look at is elapsed time*. They are not
# identical at all — one of them is visibly working. So this measures quiet
# rather than age, and any sign of work resets it. A reply that takes two
# minutes is never interrupted, and a turn nobody is working on is spoken for
# while the owner still remembers saying it.
_TURN_NO_PROGRESS_S = 8.0
_VOICE_INTAKE_MAX_ATTEMPTS = VOICE_RECOVERY_ATTEMPTS
#: A committed reply cannot retain the session-order fence indefinitely while
#: its derived voice artifact is stalled. Like `_TURN_NO_PROGRESS_S` it measures
#: quiet, not age: each delivered audio frame restarts it, so a long reply on a
#: slow CPU finishes, and only a synthesis that has gone silent is cancelled.
#: Delegated, it runs only while the inference service runs the reply's batch:
#: queued or held there, the reply is waiting, not failing (`_ReplyClock`).
_VOICE_REPLY_ARTIFACT_DEADLINE_S: Final = 20.0
#: How long a reply's voice may be on its way to its start with nothing ahead of
#: it at work in its pipeline (no synthesis progressing, no reply being written or
#: handed on) before that attempt is spent and the pipeline retires (B1, B4). As
#: long as the artifact deadline, and named apart from it: that one bounds a
#: synthesis under way, and narrowing either never narrows the other.
_VOICE_REPLY_PRESTART_DEADLINE_S: Final = 20.0
#: Whatever the service says of it, a delegated reply attempt is retried after
#: this long without delivering audio; a reply that keeps speaking is never cut.
_VOICE_REPLY_OUTER_BOUND_S: Final = VOICE_REPLY_OUTER_BOUND_S
_VOICE_REPLY_MAX_ATTEMPTS = VOICE_SYNTHESIS_ATTEMPTS
_VOICE_REPLY_RETRY_BASE_S = 0.5
_VOICE_REPLY_RETRY_MAX_S = 5.0
# How often that is looked at. Fine enough that the answer is not noticeably
# later than the silence it is reporting, coarse enough to be free.
_TURN_PROGRESS_POLL_S = 0.25
#: The five signals the no-progress wait consults, named once so the wait and
#: the event that reports it cannot drift apart. Order is the order they are
#: read in, so a refusal reads in the same order it was decided.
_TURN_PROGRESS_SIGNALS = (
    "taken_in",
    "understood",
    "on_its_way",
    "reply_in_flight",
    "bot_speaking",
    "held_for_floor",
)

# Shared across connections — see MultilingualWhisperSTTService._load.
_whisper_model: WhisperModel | None = None

# One store / user model / lease clock per data directory — see `_memory_store_for`.
_memory_stores: dict[str, MemoryStore] = {}
_user_models: dict[str, UserModel] = {}
_emotion_readings: dict[str, EmotionReadings] = {}
_lease_clocks: dict[str, LeaseClock] = {}


def _memory_store_for(data_dir: Path | None) -> MemoryStore:
    """The MemoryStore for a data directory, built once per process.

    The constructor migrates `therapy.db` on every call — schema migration, a
    schema backup, and the v1-fact migration — and every connection used to
    pay that again. The schema is the same for every caller of one process, so
    build once and share; every method opens and closes its own connection, so
    sharing holds no connection across callers.

    Keyed by directory because tests isolate on `THERAPY_DATA_DIR` — two
    different directories must never receive one another's store.

    Opens without intake recovery, which would reset what another process has
    in flight: main recovers, once, as it starts (C2 §6.1, G13).
    """
    key = str(data_dir or os.environ.get("THERAPY_DATA_DIR", "./data"))
    store = _memory_stores.get(key)
    if store is None:
        store = MemoryStore(Path(key))
        _memory_stores[key] = store
    return store


def analyser_from_environment(env: Mapping[str, str]) -> Analyser:
    from therapy.perception import ser_adapter

    return ser_adapter.analyser_from_environment(env)


def _emotion_readings_for(data_dir: Path | None) -> EmotionReadings | None:
    """This process's voice-tone readings for a data directory; None while switched off.

    Same key as `_memory_store_for`, so a late reading lands in the store its
    message is in.
    """
    global _owners_analyser
    if not emotion_enabled(os.environ):
        return None
    key = str(data_dir or os.environ.get("THERAPY_DATA_DIR", "./data"))
    readings = _emotion_readings.get(key)
    if readings is None:
        from therapy.perception.ser_adapter import EmotionReadings

        directory = Path(key)
        analyser: Analyser
        if data_dir is None:
            analyser = _owners_analyser = analyser_from_environment(os.environ)
        else:
            # One SER process for every account: an invited account's readings
            # borrow the owner's analyser and write to their own store.
            _emotion_readings_for(None)
            assert _owners_analyser is not None
            analyser = _BorrowedAnalyser(_owners_analyser)
        readings = EmotionReadings(
            analyser,
            lambda anchor, record: _memory_store_for(directory).add_emotion_reading(
                anchor, record, max_threads=analyser.max_threads
            ),
        )
        _emotion_readings[key] = readings
    return readings


_owners_analyser: Analyser | None = None


class _BorrowedAnalyser:
    """The owner's analyser, read for another account's readings; only his closes it."""

    def __init__(self, analyser: Analyser) -> None:
        self._analyser = analyser
        self.max_threads = analyser.max_threads

    def analyze(
        self, pcm16: bytes, sample_rate_hz: int, *, language: str | None = None
    ) -> dict[str, object]:
        if language is None:
            return self._analyser.analyze(pcm16, sample_rate_hz)
        return self._analyser.analyze(pcm16, sample_rate_hz, language=language)

    def close(self) -> None:
        return None


def close_emotion_readings() -> None:
    global _owners_analyser
    held = list(_emotion_readings.values())
    _emotion_readings.clear()
    _owners_analyser = None
    for readings in held:
        readings.close()


def start_emotion_readings() -> None:
    """Start SER with the voice worker, in the background; never fails or waits.

    The worker is ready without it: a voice message that comes before SER has
    loaded gets the "starting" no-reading.
    """
    try:
        _emotion_readings_for(None)
    except Exception:
        logger.exception("voice-tone readings could not start")


def _user_model_for(data_dir: Path | None) -> UserModel:
    """The UserModel for a data directory, built once per process.

    Same reason and same key as `_memory_store_for`; the user model shares the
    store's database.
    """
    key = str(data_dir or os.environ.get("THERAPY_DATA_DIR", "./data"))
    model = _user_models.get(key)
    if model is None:
        model = UserModel(Path(key))
        _user_models[key] = model
    return model


def finalizer_stores(data_dir: Path | None = None) -> tuple[MemoryStore, UserModel]:
    """What this process's conversations write through, for its finalizers too."""
    return _memory_store_for(data_dir), _user_model_for(data_dir)


def _lease_clock_for(data_dir: Path | None) -> LeaseClock:
    """The lease clock for a data directory, its epoch taken once per process.

    Same key as `_memory_store_for`. The epoch is a durable write, so it is
    taken where the store is built, off the event loop (C2 G6).
    """
    key = str(data_dir or os.environ.get("THERAPY_DATA_DIR", "./data"))
    leases = _lease_clocks.get(key)
    if leases is None:
        # Concurrent first starts must share a clock; the loser's epoch just burns.
        leases = _lease_clocks.setdefault(
            key, LeaseClock(_memory_store_for(data_dir).next_boot_epoch())
        )
    return leases


# Shared across connections — see prewarm_tts and _SharedVoiceKokoroTTSService.
_kokoro_session: InferenceSession | None = None
_kokoro_session_lock = threading.Lock()
_remote_tts_warm = False

type PendingTurnAcceptanceWaiter = Callable[
    [frozenset[str]], Coroutine[object, object, None]
]


class OwedTurns(NamedTuple):
    """Client turns a pipeline still owes, split by what a departure must wait on.

    `admitting` turns are still being stored; a departure waits for their
    admission outcome. `answering` turns are stored and owned by this pipeline
    until an answer, refusal or failure; they only decide that retirement must
    depart rather than stop, since the owner-left delivery waits for the answer.
    """

    admitting: frozenset[str]
    answering: frozenset[str]


type OwedTurnsQuery = Callable[[], OwedTurns]
type SeenTurnsQuery = Callable[[], frozenset[str]]

#: The explicit hidden-page owner-left deliver hook, keyed by connection identity
#: rather than attached to the connection object. `SmallWebRTCConnection` cannot
#: carry extra attributes in every environment (the frozen test double raises
#: `FrozenInstanceError` on assignment), so the hook lives here and both the
#: writer (`run_bot`) and the reader (`runtime`, the real disconnect path) reach
#: it through the accessors below. `WeakKeyDictionary` drops the entry once the
#: connection is collected, so nothing outlives the connection it serves.
_owner_left_deliverers: WeakKeyDictionary[object, Callable[[], Awaitable[None]]] = (
    WeakKeyDictionary()
)
_pending_turn_acceptance_waiters: WeakKeyDictionary[
    object, PendingTurnAcceptanceWaiter
] = WeakKeyDictionary()
_owed_turns_queries: WeakKeyDictionary[object, OwedTurnsQuery] = WeakKeyDictionary()
_seen_turns_queries: WeakKeyDictionary[object, SeenTurnsQuery] = WeakKeyDictionary()
_pipeline_departure_owners: WeakKeyDictionary[object, set[object]] = WeakKeyDictionary()
_departure_work: WeakKeyDictionary[object, DepartureWork] = WeakKeyDictionary()
type SoftOwnerLeftPeerCloseCallback = Callable[[], Awaitable[bool]]
_soft_owner_left_peer_close_callbacks: WeakKeyDictionary[
    object, SoftOwnerLeftPeerCloseCallback
] = WeakKeyDictionary()
type OwnerReturnCallback = Callable[[], asyncio.Task[None] | None]
_owner_returned_callbacks: WeakKeyDictionary[
    object, tuple[OwnerReturnCallback, OwnerReturnCallback | None]
] = WeakKeyDictionary()
_pipeline_sessions: WeakKeyDictionary[object, str] = WeakKeyDictionary()
type LandingShower = Callable[[Mapping[str, object]], bool]
_landing_showers: WeakKeyDictionary[object, LandingShower] = WeakKeyDictionary()


@dataclass(slots=True)
class _IntakeWakeups:
    """Every running scheduler of one conversation, by slot, and the owner's slot.

    C2 §6.2: a pipeline start adds only its own entry, and the owner moves only
    when a start commits, so a start that fails takes nobody's wakeup with it.
    """

    by_slot: dict[object, asyncio.Event] = field(
        default_factory=dict[object, asyncio.Event]
    )
    owner: object | None = None


_voice_intake_scheduler_wakeups: dict[str, _IntakeWakeups] = {}


def register_owner_left_deliver(
    connection: object, deliver: Callable[[], Awaitable[None]]
) -> None:
    """Remember the deliver hook for `connection`, replacing any prior one."""
    _owner_left_deliverers[connection] = deliver


def owner_left_deliver(connection: object) -> Callable[[], Awaitable[None]] | None:
    """The deliver hook registered for `connection`, or None if none was."""
    return _owner_left_deliverers.get(connection)


def register_pending_turn_acceptance_waiter(
    connection: object, waiter: PendingTurnAcceptanceWaiter
) -> None:
    """Remember how owner-left can await durable turns on `connection`."""
    _pending_turn_acceptance_waiters[connection] = waiter


def pending_turn_acceptance_waiter(
    connection: object,
) -> PendingTurnAcceptanceWaiter | None:
    """Return `connection`'s durable-turn waiter, if its pipeline registered one."""
    return _pending_turn_acceptance_waiters.get(connection)


def register_owed_turns_query(connection: object, query: OwedTurnsQuery) -> None:
    """Remember how runtime can inspect work still owed by `connection`."""
    _owed_turns_queries[connection] = query


def owed_turns(connection: object) -> OwedTurns:
    """Return client turns that `connection` still owes a terminal outcome."""
    query = _owed_turns_queries.get(connection)
    return query() if query is not None else OwedTurns(frozenset(), frozenset())


def register_seen_turns_query(connection: object, query: SeenTurnsQuery) -> None:
    """Remember how runtime can ask which turns reached `connection`'s pipeline."""
    _seen_turns_queries[connection] = query


def seen_turns(connection: object) -> frozenset[str]:
    """Every client turn whose end reached `connection`'s pipeline, however it ended.

    What an owner-left's named turns are matched against (C2 §5.3 `seen`, `routed`).
    """
    query = _seen_turns_queries.get(connection)
    return query() if query is not None else frozenset()


def claim_pipeline_departure(connection: object) -> Callable[[], None]:
    """Claim peer-close completion for one independently owned departure."""
    token = object()
    owners = _pipeline_departure_owners.setdefault(connection, set())
    owners.add(token)
    released = False

    def release() -> None:
        """Release this claim without disturbing a later departure's claim."""
        nonlocal released
        if released:
            return
        released = True
        current = _pipeline_departure_owners.get(connection)
        if current is None:
            return
        current.discard(token)
        if not current:
            _pipeline_departure_owners.pop(connection, None)

    return release


def pipeline_departure_is_owned(connection: object) -> bool:
    """Return whether departure owns this pipeline's terminal peer-close work."""
    return bool(_pipeline_departure_owners.get(connection))


def departure_work(connection: object) -> DepartureWork:
    """Return the live scheduler's claim scope for this peer."""
    work = _departure_work.get(connection)
    if work is None:
        work = DepartureWork()
        _departure_work[connection] = work
    return work


def freeze_departure_work(connection: object, named: Collection[str] = ()) -> None:
    """Freeze at the first owner-left; only explicit names extend that set."""
    owed = owed_turns(connection)
    departure_work(connection).freeze(owed.admitting | owed.answering, named)


def register_soft_owner_left_peer_close(
    connection: object, callback: SoftOwnerLeftPeerCloseCallback
) -> Callable[[], None]:
    """Register the runtime callback that promotes a soft departure on peer-close."""
    _soft_owner_left_peer_close_callbacks[connection] = callback
    released = False

    def release() -> None:
        """Remove this callback without disturbing a replacement registration."""
        nonlocal released
        if released:
            return
        released = True
        if _soft_owner_left_peer_close_callbacks.get(connection) is callback:
            _soft_owner_left_peer_close_callbacks.pop(connection, None)

    return release


async def soft_owner_left_peer_closed(connection: object) -> bool:
    """Promote this connection's soft owner-left state, if it is still current."""
    callback = _soft_owner_left_peer_close_callbacks.get(connection)
    return callback is not None and await callback()


def register_owner_returned(
    connection: object,
    callback: OwnerReturnCallback,
    *,
    resume: OwnerReturnCallback | None = None,
) -> None:
    """Remember departure suppression and an optional same-peer delivery reset."""
    _owner_returned_callbacks[connection] = (callback, resume)


def mark_owner_returned(connection: object) -> asyncio.Task[None] | None:
    """Suppress an old departure and return its cancelled delivery task."""
    callbacks = _owner_returned_callbacks.get(connection)
    if callbacks is not None:
        return callbacks[0]()
    return None


def reset_owner_left_delivery(connection: object) -> asyncio.Task[None] | None:
    """Start a new departure scope and return the prior cancelled delivery."""
    callbacks = _owner_returned_callbacks.get(connection)
    if callbacks is not None and callbacks[1] is not None:
        return callbacks[1]()
    return None


def register_landing_shower(connection: object, show: LandingShower) -> None:
    """Remember how main's `show` reaches `connection`'s page (C2 §5.4)."""
    _landing_showers[connection] = show


def show_landing(connection: object, message: Mapping[str, object]) -> bool:
    """Put an `answer_landed` on `connection`'s channel; False with nobody to tell."""
    show = _landing_showers.get(connection)
    return show is not None and show(message)


def _forget_pipeline(connection: object) -> None:
    """A pipeline's end: what `run_bot` registered for its connection goes with it.

    Each value is one of its closures, which reaches the connection through the
    pipeline, so a weak key left behind would never be collected: it would keep the
    whole pipeline alive, its store's connections too, for the life of the process.
    """
    for registry in (
        _owner_left_deliverers,
        _pending_turn_acceptance_waiters,
        _owed_turns_queries,
        _seen_turns_queries,
        _owner_returned_callbacks,
        _landing_showers,
        _pipeline_sessions,
        _departure_work,
    ):
        registry.pop(connection, None)


def register_pipeline_session(connection: object, session_id: str) -> None:
    """Record the session a running pipeline actually materialized or resumed."""
    _pipeline_sessions[connection] = session_id


def pipeline_session_id(connection: object) -> str | None:
    """Return the resolved session owned by ``connection``, if registered."""
    return _pipeline_sessions.get(connection)


def _register_voice_intake_scheduler(
    session_id: str, slot: object, wakeup: asyncio.Event
) -> None:
    """Add this pipeline's scheduler beside the conversation's others."""
    wakeups = _voice_intake_scheduler_wakeups.setdefault(session_id, _IntakeWakeups())
    wakeups.by_slot[slot] = wakeup


def _commit_voice_intake_scheduler(session_id: str, slot: object) -> None:
    """Make this pipeline's scheduler the one a foreign admission wakes."""
    wakeups = _voice_intake_scheduler_wakeups.get(session_id)
    if wakeups is not None and slot in wakeups.by_slot:
        wakeups.owner = slot


def _unregister_voice_intake_scheduler(session_id: str, slot: object) -> None:
    """Remove only this pipeline's scheduler; every other one stays registered."""
    wakeups = _voice_intake_scheduler_wakeups.get(session_id)
    if wakeups is None:
        return
    wakeups.by_slot.pop(slot, None)
    if wakeups.owner is slot:
        wakeups.owner = None
    if not wakeups.by_slot:
        del _voice_intake_scheduler_wakeups[session_id]


def _wake_voice_intake_owner(session_id: str) -> bool:
    """Wake the conversation's owning scheduler, else every one it has.

    Waking several is safe: each claims durable work under its own claim token,
    so one turn is still taken by one of them. False when none is running; the
    next start of the conversation scans for the work itself.
    """
    wakeups = _voice_intake_scheduler_wakeups.get(session_id)
    if wakeups is None:
        return False
    owner = None if wakeups.owner is None else wakeups.by_slot.get(wakeups.owner)
    for wakeup in (owner,) if owner is not None else wakeups.by_slot.values():
        wakeup.set()
    return True


def wake_voice_intake_owner(session_id: str) -> bool:
    """Wake this process's scheduler of a session, on main's `wake_intake`."""
    return _wake_voice_intake_owner(session_id)


#: How long a stopping pipeline waits to learn how its commit ended: the one
#: statement's wait on the write lock, and a margin for the executor queue.
_COMMIT_OUTCOME_WAIT_S = voice_commit_wait_s(CONNECT_TIMEOUT_S)


def pending_turn_admission_budget_s() -> float:
    """Allowance for the pending intake write and the acknowledgement of its outcome."""
    return _COMMIT_OUTCOME_WAIT_S


@dataclass(eq=False, slots=True)
class _DurableCommit:
    """One commit transaction, followed through its thread and not a task.

    Cancelling the task awaiting an executor thread does not stop a thread that
    has begun: the task reads as done with the transaction still to land. `ended`
    is set only once the transaction has run or never can: a commit cancelled
    before its thread began is claimed here, and a thread that turns up after
    that finds nothing to do.
    """

    store: MemoryStore
    session_id: str
    lease_g: int
    loop: asyncio.AbstractEventLoop
    ended: asyncio.Event = field(default_factory=asyncio.Event)
    #: Held because the loop keeps only a weak reference to it.
    task: asyncio.Task[bool] | None = None
    began: bool = False
    abandoned: bool = False
    #: A newer commit overtook this one (R1). Kept here and not in the result,
    #: which is lost to a task cancelled while the thread runs.
    lost: bool = False
    lock: threading.Lock = field(default_factory=threading.Lock)

    def run(self) -> bool:
        """The transaction, on its executor thread."""
        with self.lock:
            if self.abandoned:
                return False
            self.began = True
        try:
            took = self.store.commit_session_lease(self.session_id, self.lease_g)
            # False also means not stored yet, no loss: that row takes this lease.
            self.lost = (
                not took and self.store.session_lease(self.session_id) >= self.lease_g
            )
            return took
        finally:
            # A loop closed by now has nobody left waiting to be told.
            with suppress(RuntimeError):
                self.loop.call_soon_threadsafe(self.ended.set)

    def abandon_unless_begun(self, _task: asyncio.Task[bool]) -> None:
        """The awaiting task ended: a thread that has not begun never will."""
        with self.lock:
            if self.began:
                return
            self.abandoned = True
        self.ended.set()


#: How a start with nobody to ask closes its session itself.
class _ClosesAlone(Protocol):
    def __call__(
        self,
        session_id: str,
        owner: object,
        parent: TraceContext | None,
        /,
        *,
        data_dir: Path | None = None,
    ) -> None: ...


@dataclass(eq=False, slots=True)
class _PipelineStart:
    """One pipeline start's entry in its session's registries, until settled.

    Registered once the session is known, committed once the start has
    succeeded. Settled once nothing is owed: either it is not the one to close
    the session, or the finalization it owes is scheduled. The pipeline's own
    teardown settles it; `_settles_its_start` settles whatever that left owed.
    """

    session_id: str = ""
    token: object | None = None
    committed: bool = False
    #: The session's lease from this start's commit on; a row it creates later
    #: is created with it (C2 G6).
    lease_g: int = 0
    #: The store half of this start's commit, kept apart from the pipeline's own
    #: cancellation: once in its thread it lands whatever the pipeline does.
    durable_commit: _DurableCommit | None = None
    #: Whether this start is the one to finalize its session, once decided.
    finalizes: bool | None = None
    settled: bool = False
    #: Who hears of this conversation. Hosted, the closing is main's (C2 §6.3), and
    #: alone in a process, as a pipeline run directly is, this start is its own main.
    reports: push.ConversationReports | None = None
    #: The span a closing links back to: never a multi-hour parent of its own.
    trace_parent: TraceContext | None = None
    #: The account's own data root; None is the owner's.
    data_dir: Path | None = None
    resources: AsyncExitStack = field(default_factory=AsyncExitStack)

    def register(
        self,
        session_id: str,
        *,
        persona: str | None,
        allow_materialization: bool,
        materialization_parent: object | None,
    ) -> object:
        self.session_id = session_id
        self.token = live.register(
            session_id,
            persona=persona,
            allow_materialization=allow_materialization,
            materialization_parent=materialization_parent,
        )
        return self.token

    async def commit(
        self,
        store: MemoryStore,
        leases: LeaseSource,
        *,
        may_take_ownership: Callable[[], bool] = lambda: True,
    ) -> None:
        """Take the session from whichever pipeline held it (C2 §6.2, LD20, R1).

        The store transaction first: it reopens the session and bumps its lease,
        and a finalizer write still in flight under the previous lease lands
        nowhere. Shielded, since cancelling the await would not stop that
        transaction, only lose sight of it: nothing may close the session until
        it has landed (`commit_landed`). If it raises, or loses its
        compare-and-set, or this start is cut short or given up on meanwhile,
        nothing moved in memory.

        Then one step with no await in it takes the session, and this start is
        the one that closes it from now on. Main revokes any finalization of it,
        on hearing `committed` (R6), wherever that runs; alone in a process there
        is only this step to do so, and it does, not when this start began (G8).
        """
        durable = _DurableCommit(
            store, self.session_id, leases.mint(), asyncio.get_running_loop()
        )
        self.durable_commit = durable
        durable.task = asyncio.create_task(
            run_in_thread(WorkloadClass.REALTIME, durable.run),
            name=f"voice-session-commit-{self.session_id[:8]}",
        )
        durable.task.add_done_callback(durable.abandon_unless_begun)
        await asyncio.shield(durable.task)
        if durable.lost:
            raise SessionCommitLost(self.session_id)
        if not may_take_ownership():
            raise PromotionCancelled
        self.lease_g = durable.lease_g
        if self.reports is None:
            cancel_session_finalizer(self.session_id)
        live.commit(self.session_id, self.token)
        _commit_voice_intake_scheduler(self.session_id, self.token)
        self.committed = True

    @property
    def commit_in_flight(self) -> bool:
        """Whether the store half of this start's commit could still land."""
        durable = self.durable_commit
        return durable is not None and not durable.ended.is_set()

    @property
    def may_start_finalization(self) -> bool:
        """Whether this start may start its session's finalization now (LD20).

        Decided, it stands by that. Before that, an attempt may not: until its
        commit took the session it owns nothing, and its teardown always gets
        here through `decide`, which knows what it owes.
        """
        return self.committed if self.finalizes is None else self.finalizes

    async def commit_landed(self) -> None:
        """Wait for the commit's outcome, through any further cancellation.

        A commit landing after this start's finalization would reopen a closed
        session that nobody owns and nobody will close. Only an interrupted commit
        waits at all. Interrupted, it took nothing in memory however the store
        ended, so `decide` then treats this start as any other that never
        committed: a holder keeps the session, and with nobody holding it this
        start closes it, under whichever lease it finds. With the outcome still
        unknown at the bound it closes nothing instead.

        The transaction can signal before its executor task completes. Join both
        before releasing the task/context/start cycle.
        """
        durable = self.durable_commit
        if durable is None:
            return
        deadline = time.monotonic() + _COMMIT_OUTCOME_WAIT_S
        task = durable.task
        try:
            while not durable.ended.is_set() or (task is not None and not task.done()):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    if not durable.ended.is_set():
                        self._leave_the_session_to_startup()
                    break
                with suppress(asyncio.CancelledError, TimeoutError):
                    if not durable.ended.is_set():
                        await asyncio.wait_for(durable.ended.wait(), remaining)
                    elif task is not None:
                        await asyncio.wait({task}, timeout=remaining)
        finally:
            if task is not None:
                if not task.done():
                    task.cancel()
                while not task.done():
                    with suppress(asyncio.CancelledError):
                        await asyncio.wait({task})
                with suppress(asyncio.CancelledError, Exception):
                    task.result()
            durable.task = None
            self.durable_commit = None

    def _leave_the_session_to_startup(self) -> None:
        """Own up to not knowing: startup catch-up closes what this start cannot."""
        self.finalizes = False
        self.settled = True
        live.release(self.session_id, self.token)
        emit_event(
            "voice.session_commit_unknown",
            severity=logging.ERROR,
            component="voice",
            operation="commit",
            outcome="timeout",
            session_id=self.session_id,
        )

    def decide(self) -> bool:
        """Whether this pipeline is the one to finalize its session; decided once.

        A start that never committed is abandoned, and finalizes only when
        nobody else holds the session (C2 §6.3: re-armed by its last attempt).
        Until that finalization is scheduled (`secured`) it is still owed.
        """
        if self.finalizes is None:
            self.finalizes = self.committed or live.abandon(self.session_id, self.token)
            # Owing nothing settles it; owing a closing never unsettles one
            # already scheduled (a disconnect schedules it mid-run).
            if not self.finalizes:
                self.settled = True
        return self.finalizes

    def ask_for_closing(self, close_here: _ClosesAlone) -> None:
        """The closing this start owes goes to whoever times it, once (LD11).

        A hosted conversation asks; main's timer decides the rest, and `finalize_start`
        runs it, so nothing of it is scheduled here. Alone in a process, `close_here`.
        """
        if self.settled:
            return
        self.settled = True
        if self.reports is None and self.data_dir is None:
            close_here(self.session_id, self.token, self.trace_parent)
        elif self.reports is None:
            close_here(
                self.session_id, self.token, self.trace_parent, data_dir=self.data_dir
            )
        else:
            self.reports.finalize_request(self.session_id)

    def settle_if_unsettled(self) -> None:
        """Settle what the pipeline's teardown left owed, however it ended.

        Hosted, nothing here runs on behind the pipeline: a stale owner would have
        `abandon` tell a later failed start it owed nothing (preflight table 3, row 2).
        """
        if self.token is None:
            return
        if not self.settled and self.decide():
            self.ask_for_closing(_finalize_after_the_grace)
        self.settled = True
        if self.reports is not None and self.finalizes:
            live.release(self.session_id, self.token)


async def _take_the_session_when_told(
    start: _PipelineStart, store: MemoryStore, promotion: PromotionControl
) -> None:
    """R1's order, from `built` to ownership; `runner.run()` is the caller's next.

    Only an adapter with nobody to ask leaves the lease to this process, so a
    worker never takes a durable epoch of its own (C2 G6).
    """
    mains_lease = await promotion.built()
    leases = mains_lease or await load_off_the_event_loop(
        lambda: _lease_clock_for(start.data_dir)
    )
    await start.commit(store, leases, may_take_ownership=promotion.may_take_ownership)
    promotion.committed()


#: The start of the `run_bot` call running in this context (`_settles_its_start`).
_pipeline_start: ContextVar[_PipelineStart] = ContextVar("therapy_pipeline_start")


def _settles_its_start[**P](
    run: Callable[P, Awaitable[None]],
) -> Callable[P, CoroutineType[object, object, None]]:
    """Give each call of `run` a start of its own, settled however the call ends.

    `run` registers it once its session is known. A call that ends — raised, or
    was cancelled — before its pipeline's own teardown settled it would leave
    that registration standing for good, and every later owner's finalizer
    standing aside for it (C2 §6.2).
    """

    @wraps(run)
    async def settled(*args: P.args, **kwargs: P.kwargs) -> None:
        start = _PipelineStart()
        scope = _pipeline_start.set(start)
        try:
            async with start.resources:
                await run(*args, **kwargs)
        finally:
            _pipeline_start.reset(scope)
            start.settle_if_unsettled()

    return settled


def _finalize_after_the_grace(
    session_id: str,
    owner: object,
    parent: TraceContext | None,
    *,
    data_dir: Path | None = None,
) -> None:
    """A closing whose teardown never scheduled it: a start that failed or was
    cancelled before its pipeline ran, or whose teardown itself failed."""
    if data_dir is None:
        _close_after_the_grace(session_id, owner, parent)
    else:
        _close_after_the_grace(session_id, owner, parent, data_dir=data_dir)


def _close_after_the_grace(
    session_id: str,
    owner: object,
    parent: TraceContext | None,
    *,
    data_dir: Path | None = None,
) -> None:
    """Finalize, after the reconnect grace, a session its start owes a closing.

    One process's stand-in for main's timer, for a pipeline run with nobody to ask:
    nothing hosted comes here. Detached finalizers get a NEW linked trace root; the
    link joins it to the voice connection.
    """
    parent = parent or current_trace_context()
    test_mode = os.environ.get("THERAPY_TEST_MODE") == "1"

    async def after_the_grace() -> None:
        await asyncio.sleep(reconnect_grace_secs())
        store, user_model = await load_off_the_event_loop(
            lambda: (_memory_store_for(data_dir), _user_model_for(data_dir))
        )
        await finalize_owned_session(
            session_id,
            store=store,
            user_model=user_model,
            owner=owner,
            test_mode=test_mode,
            parent_trace_id=parent.trace_id,
            parent_span_id=parent.span_id,
        )

    register_session_finalizer(session_id, owner, after_the_grace())


def _canonical_session_id(value: object) -> str | None:
    """Return a canonical UUID hex session id, or None for invalid input."""
    if not isinstance(value, str):
        return None
    try:
        canonical = uuid.UUID(hex=value).hex
    except ValueError:
        return None
    return value if canonical == value else None


class _FrameProcessorInitializer(Protocol):
    """Typed constructor seam for Pipecat's partially annotated processor."""

    def __call__(self, processor: FrameProcessor) -> None: ...


class _WhisperInitializer(Protocol):
    """Typed constructor seam for the pinned Whisper service."""

    def __call__(
        self,
        service: WhisperSTTService,
        *,
        settings: WhisperSTTSettings,
        ttfs_p99_latency: float,
        compute_type: str,
    ) -> None: ...


def _runtime_value(value: object) -> object:
    """Erase incomplete third-party hints before runtime boundary checks."""
    return value


def _initialize_frame_processor(processor: FrameProcessor) -> None:
    """Invoke the validated no-argument FrameProcessor constructor."""
    initializer = vars(FrameProcessor).get("__init__")
    if not callable(initializer):
        raise TypeError("Pipecat FrameProcessor constructor is not callable")
    cast(_FrameProcessorInitializer, initializer)(processor)


def _unlink_finished_pipeline(pipeline: Pipeline) -> None:
    # Pipecat cleanup stops processors but leaves their bidirectional links.
    for processor in pipeline.processors:
        processor._prev = None  # pyright: ignore[reportPrivateUsage]
        processor._next = None  # pyright: ignore[reportPrivateUsage]
    pipeline.processors.clear()


def _initialize_whisper_service(service: WhisperSTTService) -> None:
    """Initialize the pinned Whisper service through a typed boundary."""
    initializer = vars(WhisperSTTService).get("__init__")
    if not callable(initializer):
        raise TypeError("Pipecat Whisper constructor is not callable")
    cast(_WhisperInitializer, initializer)(
        service,
        settings=WhisperSTTSettings(model=whisper_model(), language=Language.EN),
        ttfs_p99_latency=STT_TTFS_P99_SECONDS,
        # There is no GPU here and there never will be, so the weights were
        # being widened to float32 to be understood at all — paying full
        # precision for a decode that then starves the model trying to answer.
        # Quantized, the same sentence comes back the same words in a fraction
        # of the work. Measured on this recording: identical text, and the
        # difference between falling behind a speaker and staying ahead.
        compute_type=os.environ.get("THERAPY_WHISPER_COMPUTE", "int8"),
    )


def _object_mapping(value: object) -> dict[str, object] | None:
    """Narrow a third-party mapping after validating every key type."""
    if not isinstance(value, dict):
        return None
    raw = cast(dict[object, object], value)
    if not all(isinstance(key, str) for key in raw):
        return None
    return cast(dict[str, object], raw)


def _replace_pipecat_context(
    messages: list[LLMContextMessage], note: str | None
) -> list[LLMContextMessage]:
    """Adapt owned message dictionaries back to Pipecat's typed union."""
    for message in messages:
        require_json_object(message, "pipecat.context.message")
    owned_messages = cast(list[dict[str, JsonValue]], messages)
    replaced = replace_longitudinal_context(owned_messages, note)
    if not all(
        isinstance(message.get("role"), str) and "content" in message
        for message in replaced
    ):
        raise TypeError("longitudinal context produced an invalid message")
    return cast(list[LLMContextMessage], replaced)


def _with_opening_note(
    messages: list[LLMContextMessage], note: str
) -> list[LLMContextMessage]:
    """Put the opening note where the build used to: after the system prompt.

    Never over a note a turn has already refreshed.
    """
    for message in messages:
        if _is_memory_note(message):
            return messages
    return [*messages[:1], {"role": "system", "content": note}, *messages[1:]]


class _RepliesInContext:
    """Which stored replies a conversation's context holds, by turn id.

    Held: their words are in it, rehydrated, reconciled in, rebuilt from the store, or
    inserted by the assistant aggregator as they were spoken. Coming: stored by this
    pipeline, their words still on their way (pipecat's voice puts them in only as it
    speaks them). A reply whose words never arrive, cut off before any were spoken, is
    no longer coming, so the next reconciliation merges it from the store.
    Omitted: a muted deadline fragment deliberately left out for this connection.
    Reconciliation skips all three (`in`); the re-voice guard reads `holds` alone.
    """

    def __init__(self, held: Iterable[int] = ()) -> None:
        self._held = set(held)
        self._coming: set[int] = set()
        self._omitted: set[int] = set()

    def __contains__(self, turn_id: object) -> bool:
        return turn_id in self._held or turn_id in self._coming or turn_id in self._omitted

    def holds(self, turn_id: int) -> bool:
        """Whether its words are in the context."""
        return turn_id in self._held

    def entered(self, turn_id: int) -> None:
        self._held.add(turn_id)
        self._coming.discard(turn_id)

    def on_its_way(self, turn_id: int) -> None:
        if turn_id not in self._held:
            self._coming.add(turn_id)

    def never_entered(self, turn_id: int) -> None:
        self._coming.discard(turn_id)

    def omit(self, turn_id: int) -> None:
        self._omitted.add(turn_id)


def _is_memory_note(message: LLMContextMessage) -> bool:
    if not isinstance(message, dict) or message.get("role") != "system":
        return False
    content = message.get("content")
    return isinstance(content, str) and content.startswith(MEMORY_MARKER)


async def _recall_note_within(
    deadline_s: float,
    recall: Callable[[], Awaitable[str | None]],
    *,
    operation: str,
    priority: RecallPriority,
    session_id: str,
) -> tuple[bool, str | None]:
    """One bounded, fail-soft memory recall: whether it answered, and its note.

    Recall is a blocking request to the shared inference service, which serves
    it behind live speech; asked on the loop it once held the loop 120 s (e2e
    shard 16). The deadline bounds both this wait and every inference request
    the recall makes, so no thread outlives it. A recall that cannot answer in
    time, or at all, answers nothing and says why (`memory.recall`).
    """
    from therapy.inference.client import InferenceUnavailable

    started = time.monotonic()
    note: str | None = None
    outcome = "success"
    error_type: str | None = None
    try:
        with recall_priority(priority), recall_deadline(deadline_s):
            async with asyncio.timeout(deadline_s):
                note = await recall()
    except TimeoutError:
        outcome = "timeout"
    except InferenceUnavailable as exc:
        outcome = "timeout" if exc.kind == "deadline" else "unavailable"
        error_type = type(exc).__name__
    except Exception as exc:
        outcome = "error"
        error_type = type(exc).__name__
    emit_event(
        "memory.recall",
        severity=logging.INFO if outcome == "success" else logging.WARNING,
        component="knowledge",
        operation=operation,
        outcome=outcome,
        duration_ms=(time.monotonic() - started) * 1000,
        error_type=error_type,
        session_id=session_id,
    )
    return outcome == "success", note


def _inference_warm_horizon_s() -> float:
    """How long work the inference service failed as a whole (a reply's synthesis, a
    recording's decode) waits for a `hello` to answer warm (D6): the service's own
    warm-up horizon, the one a worker's start waits (`warm_timeout_s`). Its
    supervisor replaces it for ever and says of no replacement that it gave up, so
    this is the wait's one hang guard: past it the work fails, once."""
    from therapy.inference.client import warm_timeout_s

    return warm_timeout_s()


def _never_dispatched(kind: str) -> bool:
    """Whether a request that failed as `kind` never reached a model."""
    from therapy.inference.client import UNDISPATCHED_KINDS

    return kind in UNDISPATCHED_KINDS


async def _inference_answers_warm(within_s: float) -> bool:
    """Whether the inference service answers a `hello` warm within `within_s`.

    False at once when no service is configured: there is none to wait for.
    """
    from therapy.inference.client import InferenceUnavailable, inference_client

    try:
        client = inference_client()
    except InferenceUnavailable:
        return False
    return await client.wait_warm(within_s=within_s)


def _opening_note_of(
    assemble: Callable[[str, str], TurnContext], topic: str, session_id: str
) -> str | None:
    """The opening recall's own thread entry, apart from a turn's refresh."""
    return assemble(topic, session_id)["note"]


class _OpeningMemoryNote:
    """A resumed conversation's opening memory note, recalled off the connect path.

    Asked from the build in a thread, at live priority, bounded and fail-soft
    (`_recall_note_within`). The first reply no turn has refreshed memory for —
    the reconnect reply — waits for it, never past its deadline; a turn's own
    refresh supersedes it.
    """

    def __init__(
        self,
        assemble: Callable[[str, str], TurnContext],
        topic: str,
        session_id: str,
    ) -> None:
        self._superseded = False
        self._session_id = session_id
        self._task = asyncio.create_task(
            self._recall(assemble, topic), name="therapy-opening-memory"
        )

    async def _recall(
        self, assemble: Callable[[str, str], TurnContext], topic: str
    ) -> str | None:
        _, note = await _recall_note_within(
            _OPENING_RECALL_DEADLINE_S,
            lambda: run_in_thread(
                WorkloadClass.REALTIME,
                _opening_note_of,
                assemble,
                topic,
                self._session_id,
            ),
            operation="opening",
            priority="live_recall",
            session_id=self._session_id,
        )
        return note

    def recalled(self) -> str | None:
        """The note, if it has already been recalled; never waits for it."""
        task = self._task
        if task.done() and not task.cancelled() and task.exception() is None:
            return task.result()
        return None

    def supersede(self) -> None:
        """A turn refreshed memory itself: this note is no longer anyone's."""
        self._superseded = True

    async def settle(self) -> str | None:
        """The note, once, for the first reply no turn refreshed memory for."""
        if self._superseded:
            return None
        note = await asyncio.shield(self._task)
        if self._superseded:
            return None
        self._superseded = True
        return note

    async def close(self) -> None:
        """Stop waiting on a recall the closing pipeline will never use."""
        self._task.cancel()
        with suppress(asyncio.CancelledError):
            await self._task


def _count_data_channel(type_class: str, outcome: str) -> None:
    """Bounded data-channel send evidence: message class and
    outcome only — never the protocol payload."""
    from therapy.observability.telemetry import record_metric

    record_metric(
        "therapy_data_channel_messages_total",
        1,
        {"type_class": type_class, "outcome": outcome},
    )


def _record_reply_words_sent(text: str) -> None:
    """Say that a reply's words were handed to the transport, and how many.

    The counter above is a metric, and a metric is not in `server.log`. Reading a
    log that records a reply being *generated* but never records it being *sent*
    cannot tell "published late" from "never published" — and that is exactly the
    question a run turns on when the server answered and the browser showed
    nothing. It has already been asked once and could not be answered.

    Counted the same way the turn's own words are, so the caller's words and the
    reply's words can be compared without either of them being quoted: this says
    how many went out and nothing whatever about which.
    """
    emit_event(
        "voice.reply_words_sent",
        component="voice",
        operation="transcript",
        outcome="sent",
        count=len(text.split()),
    )


async def drain_session_finalizers(timeout: float) -> None:
    """Wait boundedly for all session-finalization writes to finish."""
    await drain_registered_session_finalizers(timeout)


#: How long this transcriber takes to hand back a finished utterance, p99.
#:
#: The turn strategy subtracts `stop_secs` from this to size the window in
#: which a late transcript may still join the turn in progress. Say nothing and
#: Pipecat substitutes 1.0 s — a *streaming cloud* figure, where text arrives
#: while the speaker is still talking. Ours is a local Whisper that starts
#: decoding only once the speech has stopped, so 1.0 s was not merely wrong, it
#: was smaller than our VAD tail: the window came out at exactly zero and the
#: first transcript to arrive ended the turn, splitting one sentence in two.
#:
#: Sized above a typical decode rather than at it. Too low reopens the split;
#: too high costs nothing on the common path, because a finalized transcript
#: cancels the wait rather than sitting it out.
STT_TTFS_P99_SECONDS = float(os.environ.get("THERAPY_STT_TTFS_P99_SECONDS", "2.5"))

#: The longest reply a local model may talk at the owner, in tokens.
#:
#: Roughly a thousand characters — three or four times the "few sentences, not
#: paragraphs" the persona asks for, so a reply written the way it was asked for
#: never meets this. It is here for the reply that was not: a small local model
#: that keeps going costs a token of generation and a slice of synthesis for
#: every word, all of it on the owner's own machine while they wait to be
#: answered. Measured here, one runaway reply spent forty-six seconds
#: generating — five sixths of the whole wait.
SPOKEN_REPLY_MAX_TOKENS = int(os.environ.get("THERAPY_REPLY_MAX_TOKENS", "256"))


def vad_params() -> VADParams:
    """Speech-detection thresholds, env-tunable without a rebuild.

    Pipecat's defaults (confidence .7, min_volume .6) were tuned for close,
    clean microphones; real phone speech over opus sits quieter, and the
    field test lost most of it. stop_secs=1.0 also keeps a phrase with a
    natural mid-sentence pause in one utterance instead of three.
    """
    return VADParams(
        confidence=float(os.environ.get("THERAPY_VAD_CONFIDENCE", "0.6")),
        start_secs=0.2,
        # 1.2 s: thinking pauses mid-sentence kept splitting real speech at
        # 1.0 s (field test); the cost is turn-end latency, tune per taste.
        stop_secs=float(os.environ.get("THERAPY_VAD_STOP_SECS", "1.2")),
        min_volume=float(os.environ.get("THERAPY_VAD_MIN_VOLUME", "0.3")),
    )


@dataclass
class _DecodeStartedFrame(SystemFrame):
    """A recording has started being made out, named by the recording itself.

    A held turn ends only once its words exist, so anything keyed to the end of
    the turn learns that transcription began after it was over. This is pushed
    by the recogniser as the decode begins, ahead of its result.
    """

    client_turn_id: str | None = None


type _RecordingIdentity = tuple[str, str | None]
type _RejectedRecording = _RecordingIdentity


@dataclass
class HeldTurnFinishedFrame(ControlFrame):
    """Says the owner let go of the button: the message is over, not guessed at.

    It follows the turn's transcript rather than its audio. Arriving first it
    would close a turn with no words in it yet, and the model would be asked
    about nothing.
    """

    recovery: _RejectedRecording | None = None


@dataclass(kw_only=True)
class _StoredTypedMessage(LLMMessagesAppendFrame):
    """The exact dialogue slot of a persisted typed turn."""

    row_id: int
    order_key: tuple[int, ...] | None = None


@dataclass
class _NamedVoiceContextFrame(LLMContextFrame):
    """The named recording work an aggregation opened a boundary for."""

    recordings: tuple[_RecordingIdentity, ...]


class _UnnamedVoiceContextFrame(LLMContextFrame):
    """An ordinary speech aggregation awaiting its committed dialogue row."""


@dataclass
class _RejectedTurnContextFrame(LLMContextFrame):
    """Give the assembler a boundary even if no fragment reached aggregation."""

    recording: _RejectedRecording


type _HeldTurnProvenance = Literal["live", "scheduler"]


class _UserTurnStartInitializer(Protocol):
    """Typed boundary for Pipecat's partially typed strategy constructor."""

    def __call__(
        self,
        strategy: BaseUserTurnStartStrategy,
        *,
        enable_interruptions: bool,
        enable_user_speaking_frames: bool,
    ) -> None: ...


class _LLMUserAggregatorInitializer(Protocol):
    """Typed boundary for Pipecat's partially typed aggregator constructor."""

    def __call__(
        self,
        aggregator: LLMUserAggregator,
        context: LLMContext,
        *,
        params: LLMUserAggregatorParams,
    ) -> None: ...


class _FrameBroadcaster(Protocol):
    """Typed boundary for Pipecat's untyped frame constructor arguments."""

    async def __call__(
        self,
        processor: FrameProcessor,
        frame_cls: type[Frame],
        **kwargs: object,
    ) -> None: ...


class _SchedulerReplayTurnStartStrategy(BaseUserTurnStartStrategy):
    """Start stored turns without treating scheduler replay as live barge-in."""

    def __init__(self) -> None:
        initializer: object = vars(BaseUserTurnStartStrategy).get("__init__")
        if not callable(initializer):
            raise TypeError("Pipecat turn-start strategy constructor is not callable")
        cast(_UserTurnStartInitializer, initializer)(
            self,
            enable_interruptions=False,
            enable_user_speaking_frames=True,
        )

    async def process_frame(self, frame: Frame) -> ProcessFrameResult:
        """Own scheduler starts, including their named-transcript fallback."""
        if isinstance(frame, _SchedulerReplayUserStartedSpeakingFrame) or (
            isinstance(frame, _DecodedTurnTranscriptionFrame)
            and frame.provenance == "scheduler"
        ):
            await self.trigger_user_turn_started()
            return ProcessFrameResult.STOP
        return ProcessFrameResult.CONTINUE


class _ReplayAwareLLMUserAggregator(LLMUserAggregator):
    """Stamp generated turn boundaries with the input turn's provenance.

    Named fragments open a boundary but do not enter conversation history until
    the assembler has finalized their words and the recording writer accepts them.
    """

    def __init__(self, context: LLMContext, *, params: LLMUserAggregatorParams) -> None:
        initializer: object = vars(LLMUserAggregator).get("__init__")
        if not callable(initializer):
            raise TypeError("Pipecat user aggregator constructor is not callable")
        cast(_LLMUserAggregatorInitializer, initializer)(self, context, params=params)
        self._input_provenance: _HeldTurnProvenance = "live"
        self._named_fragments: dict[_RecordingIdentity, None] = {}
        self._aggregation_draft: ContextVar[tuple[_RecordingIdentity, ...] | None] = (
            ContextVar("voice_aggregation_draft", default=None)
        )

    async def _handle_transcription(self, frame: TranscriptionFrame) -> None:
        await super()._handle_transcription(frame)
        if isinstance(frame, _DecodedTurnTranscriptionFrame) and frame.client_turn_id is not None and frame.text.strip():
            self._named_fragments[(frame.client_turn_id, frame.claim_token)] = None

    async def _handle_llm_messages_append(self, frame: LLMMessagesAppendFrame) -> None:
        if isinstance(frame, _StoredTypedMessage) and isinstance(self._context, DialogueContext):
            [message] = frame.messages
            self._context.install(frame.row_id, message, order_key=frame.order_key)
            return
        await super()._handle_llm_messages_append(frame)

    async def reset(self) -> None:
        self._named_fragments.clear()
        await super().reset()

    async def push_aggregation(self) -> str:
        draft = self._aggregation_draft.set(tuple(self._named_fragments))
        try:
            return await super().push_aggregation()
        finally:
            self._aggregation_draft.reset(draft)

    def _get_context_frame(self) -> LLMContextFrame:
        recordings = self._aggregation_draft.get()
        if recordings is None:
            return super()._get_context_frame()
        # Pipecat just appended the aggregate, synchronously before calling
        # push_context_frame. Consume that exact slot before any downstream await.
        self._aggregation_draft.set(None)
        self._context.get_messages().pop()
        if recordings:
            return _NamedVoiceContextFrame(self._context, recordings)
        return _UnnamedVoiceContextFrame(self._context)

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        if isinstance(frame, _SchedulerReplayUserStartedSpeakingFrame) or (
            isinstance(frame, _DecodedTurnTranscriptionFrame)
            and frame.provenance == "scheduler"
        ):
            self._input_provenance = "scheduler"
        elif isinstance(
            frame,
            (
                UserStartedSpeakingFrame,
                UserStoppedSpeakingFrame,
                VADUserStartedSpeakingFrame,
                TranscriptionFrame,
            ),
        ):
            self._input_provenance = "live"
        await super().process_frame(frame, direction)
        if (
            direction == FrameDirection.DOWNSTREAM
            and isinstance(frame, HeldTurnFinishedFrame)
            and frame.recovery is not None
        ):
            await self.push_frame(_RejectedTurnContextFrame(self._context, frame.recovery), direction)

    async def broadcast_frame(self, frame_cls: type[Frame], **kwargs: object) -> None:
        boundary_cls = frame_cls
        if self._input_provenance == "scheduler":
            if frame_cls is UserStartedSpeakingFrame:
                boundary_cls = _SchedulerReplayTurnStartedFrame
            elif frame_cls is UserStoppedSpeakingFrame:
                boundary_cls = _SchedulerReplayTurnStoppedFrame
        broadcaster: object = vars(FrameProcessor).get("broadcast_frame")
        if not callable(broadcaster):
            raise TypeError("Pipecat frame broadcaster is not callable")
        await cast(_FrameBroadcaster, broadcaster)(self, boundary_cls, **kwargs)


class HeldTurnStopStrategy(BaseUserTurnStopStrategy):
    """Ends the turn the owner already ended, instead of re-deciding it.

    A held turn is replayed into the pipeline as one burst that stops at the
    last spoken sample — no trailing breath, nothing tailing off. The
    endpointing model reads that the way it reads anyone cut off mid-thought
    and says the turn is incomplete. It is not wrong about the audio; it is
    answering a question nobody needed to ask. Left to it, the only thing that
    closes a held turn is the aggregator's five-second watchdog, and the owner
    sits through those five seconds after every message they send.

    Both events fire, not just the finalization: the model is asked something
    by `on_user_turn_inference_triggered`, and a turn closed without it is a
    turn whose words go nowhere.
    """

    async def process_frame(self, frame: Frame) -> ProcessFrameResult:
        """End the turn on the owner's own word, and stay out of the way otherwise."""
        if isinstance(frame, HeldTurnFinishedFrame):
            await self.trigger_user_turn_stopped()
        return ProcessFrameResult.CONTINUE


_silero_session: InferenceSession | None = None
_silero_session_lock = threading.Lock()
_smart_turn_session: InferenceSession | None = None
_smart_turn_session_lock = threading.Lock()


def _silero_model_path() -> str:
    """Where pipecat keeps the Silero model, found the way its analyzer finds it."""
    from importlib import resources

    return str(resources.files("pipecat.audio.vad.data").joinpath("silero_vad.onnx"))


def _silero_model_over(session: InferenceSession) -> SileroOnnxModel:
    """A fresh Silero stream over a session built once for the process."""
    model = SileroOnnxModel.__new__(SileroOnnxModel)
    model.session = session
    model.reset_states()
    model.sample_rates = [8000, 16000]
    return model


def prewarm_turn_detection(*, silero: bool = True) -> None:
    """Build the two speech detectors' sessions before anyone connects.

    Both constructors are ONNX session builds that hold the GIL. Measured on the
    request path before this existed (AC-14 red, 2026-10-09): Silero 522 ms on
    every connection, smart-turn 276 ms on the first one, on the event loop.

    `silero=False` builds smart-turn's alone, for a test-mode process: its
    connections hear through a stand-in and never build Silero (`run_bot`), but
    each one still asks for a smart-turn analyzer (`user_aggregator_params`).
    """
    global _silero_session
    _warm_smart_turn_session()
    if not silero:
        return
    with _silero_session_lock:
        if _silero_session is None:
            _silero_session = SileroOnnxModel(
                _silero_model_path(), force_onnx_cpu=True
            ).session


def turn_detection_is_warm() -> bool:
    """Whether a connection can detect speech without building a session."""
    return _silero_session is not None and _smart_turn_session is not None


class _SmartTurnOverSharedSession(LocalSmartTurnAnalyzerV3):
    """One pipeline's smart-turn analyzer, over the process's one ONNX session.

    The utterance state is the analyzer's own: audio buffer, speech flags,
    silence count, sample rate and the executor that runs the model all come
    from ``BaseSmartTurn.__init__``, which says one analyzer handles one audio
    stream. Only the session is shared, and that is safe: ONNX Runtime's
    ``Run`` is thread-safe and the binding releases the GIL around it, so two
    pipelines' executor threads may score at the same time.

    ``cleanup`` stays the vendor's no-op rather than shutting the executor
    down: pipecat may re-apply the same strategy instances after cleaning them
    up (``UserTurnController.update_strategies``), and an idle executor thread
    exits on its own once the analyzer is collected.
    """

    def __init__(self, session: InferenceSession) -> None:
        # `LocalSmartTurnAnalyzerV3.__init__` minus its session build.
        BaseSmartTurn.__init__(self)
        self._log_data = env_truthy("PIPECAT_SMART_TURN_LOG_DATA", default=False)
        self._session = session
        self._voice_timing: VoiceTiming = "normal"

    def set_voice_timing(self, timing: VoiceTiming) -> None:
        self._voice_timing = timing
        self._stop_ms = 4000.0 if timing == "extra_patient" else self.params.stop_secs * 1000

    def _predict_endpoint(self, audio_array: NDArray[np.float32]) -> dict[str, float]:
        result = cast(dict[str, float], super()._predict_endpoint(audio_array))
        if self._voice_timing == "extra_patient":
            result["prediction"] = int(float(result["probability"]) >= _EXTRA_PATIENT_THRESHOLD)
        return result

    @staticmethod
    def build_session() -> InferenceSession:
        """The vendor's own build: the bundled model, the vendor's options, two threads."""
        return LocalSmartTurnAnalyzerV3(cpu_count=2)._session


def _warm_smart_turn_session() -> InferenceSession:
    """The one smart-turn session, built at startup by `prewarm_turn_detection`.

    ``LocalSmartTurnAnalyzerV3()`` builds an ONNX session in its constructor,
    and ``onnxruntime.InferenceSession.__init__`` does not release the GIL —
    the same defect class as the per-connection Kokoro build that
    ``prewarm_tts`` fixed. Every reconnect ran it on the event loop while the
    browser's SCTP handshake was in flight, which the stall watcher caught as
    ``pipeline.user_aggregator_params`` stalls immediately after
    ``voice.negotiate``. A process that was never warmed builds it here, once,
    and the session observer reports that build as a request-path load.
    """
    global _smart_turn_session
    with _smart_turn_session_lock:
        if _smart_turn_session is None:
            _smart_turn_session = _SmartTurnOverSharedSession.build_session()
        return _smart_turn_session


#: A pause scored at or above this ends the hands-free turn; below it, the page waits on.
SMART_TURN_COMMIT_THRESHOLD = 0.50
_EXTRA_PATIENT_THRESHOLD = 0.72
#: The model's whole window: 8 s of 16 kHz mono PCM16.
SMART_TURN_MAX_BYTES = 8 * 16_000 * 2


def _mulaw_sample(code: int) -> int:
    code ^= 0xFF
    magnitude = ((132 + ((code & 0x0F) << 3)) << ((code >> 4) & 0x07)) - 132
    return -magnitude if code & 0x80 else magnitude


_MULAW_PCM16 = np.array([_mulaw_sample(code) for code in range(256)], dtype="<i2")


def decode_mulaw_pcm16(audio: bytes) -> bytes:
    return _MULAW_PCM16[np.frombuffer(audio, dtype=np.uint8)].tobytes()


def predict_turn_completion(
    pcm_int16_16khz: bytes, *, timing: VoiceTiming = "normal",
) -> tuple[bool, float]:
    """Whether a hands-free pause ends the thought, and Smart Turn's probability that it does.

    The audio is scored as the server's own analyzer scores an utterance
    (``LocalSmartTurnAnalyzerV3._predict_endpoint``): the last 8 s, zero-padded
    in front, on the process's one session.
    """
    if not pcm_int16_16khz or len(pcm_int16_16khz) % 2:
        raise ValueError("expected 16-bit PCM")
    if len(pcm_int16_16khz) > SMART_TURN_MAX_BYTES:
        raise ValueError("more than 8 s of audio")
    audio = np.frombuffer(pcm_int16_16khz, dtype="<i2").astype(np.float32) / 32768.0
    window = SMART_TURN_MAX_BYTES // 2
    audio = np.pad(audio, (window - len(audio), 0))
    features = compute_whisper_log_mel_features(audio, do_normalize=True)
    outputs = _warm_smart_turn_session().run(
        None, {"input_features": np.expand_dims(features, axis=0)}
    )
    probability = float(np.asarray(outputs[0]).reshape(-1)[0])
    threshold = _EXTRA_PATIENT_THRESHOLD if timing == "extra_patient" else SMART_TURN_COMMIT_THRESHOLD
    return probability >= threshold, probability


def _smart_turn_analyzer() -> BaseTurnAnalyzer:
    """A smart-turn analyzer for one pipeline alone.

    It used to be one per process, ``clear()``ed on every build, on the claim
    that one pipeline runs at a time. A departing pipeline can run beside the next one, so both
    streams' audio landed in one buffer and one conversation's end-of-turn
    verdict cleared the other's utterance mid-sentence.
    """
    return _SmartTurnOverSharedSession(_warm_smart_turn_session())


def user_aggregator_params() -> LLMUserAggregatorParams:
    """Who decides a turn is over, said out loud.

    Left unset, Pipecat supplies a turn-end policy of its own: a local
    smart-turn ONNX model that predicts, from the audio, whether a pause is the
    end of a thought or the middle of one. That is the policy we want — but it
    had been running unnamed, which meant a 5 MB model dependency and every
    decision about when the companion is allowed to answer lived in a default
    nobody had read.

    Naming it changes no behaviour on its own. It makes the behaviour arguable:
    the analyzer is now a value that can be swapped, stubbed in a test, or
    versioned deliberately rather than by upgrading a library.

    VAD is not the endpointer here and never was. It reports silence; the
    analyzer decides what the silence meant. `vad_params().stop_secs` therefore
    tunes how long we wait before *asking*, not how long before answering.

    Beside it sits the case where there is nothing to decide. A held turn was
    ended by the owner letting go, and `HeldTurnStopStrategy` says so. The
    analyzer keeps the last word on an open-mic turn, which is the only kind
    where the end really is a guess.

    Each pipeline gets an analyzer of its own over one ONNX session built at
    startup (see ``_smart_turn_analyzer``): the vendor constructor loads the
    model, and doing that per connection put a GIL-holding session build on the
    event loop during reconnect.
    """
    from pipecat.turns.user_stop import TurnAnalyzerUserTurnStopStrategy
    from pipecat.turns.user_turn_strategies import (
        UserTurnStrategies,
        default_user_turn_start_strategies,
    )

    return LLMUserAggregatorParams(
        user_turn_strategies=UserTurnStrategies(
            start=[
                _SchedulerReplayTurnStartStrategy(),
                *default_user_turn_start_strategies(),
            ],
            stop=[
                HeldTurnStopStrategy(),
                TurnAnalyzerUserTurnStopStrategy(turn_analyzer=_smart_turn_analyzer()),
            ],
        )
    )


class _SupportsVADParams(Protocol):
    """The only thing the hold lease needs from a VAD analyzer."""

    def set_params(self, params: VADParams) -> None: ...


#: Which lease transition swapped the VAD params, and therefore reset the
#: analyzer. A closed set owned by this module.
_VADParamsCause = Literal[
    "acquire", "acquire_for_replay", "release", "release_after_replay", "expire"
]


@runtime_checkable
class _ReportsItsVerdict(Protocol):
    """A VAD analyzer that can say what state it was in.

    Structural rather than a concrete class so the lease reads a verdict from
    whatever the pipeline built — and so a test can supply one without an ONNX
    model. `_VerdictVADAnalyzer` satisfies it; the deterministic test input and
    a bare `SileroVADAnalyzer` do not, and the lease still reports the swap.
    """

    def snapshot(self) -> tuple[str, int, float]: ...


class _VADProcessorInitializer(Protocol):
    """Typed boundary for Pipecat's partially typed VAD constructor."""

    def __call__(
        self,
        processor: VADProcessor,
        *,
        vad_analyzer: SileroVADAnalyzer,
    ) -> None: ...


class TurnHoldLease:
    """Stop VAD endpointing while the user holds the talk button.

    A held press is one whole message. Thinking pauses mid-sentence are the
    norm in this app, and at ``stop_secs`` they read as end-of-turn: the
    companion answers halfway through and talks over the rest.

    Suppression is a **lease, not a latch**. The release message can be lost —
    pointercancel, backgrounded tab, dropped socket — and a latch would leave
    endpointing off for the rest of the connection, so the user talks and is
    never answered. The lease expires on its own instead.
    """

    #: Long enough that no held turn reaches it; short enough that a lost
    #: release costs one pause, not the whole conversation.
    CEILING_SECS = 120.0
    #: Effectively "never endpoint" while held.
    HELD_STOP_SECS = 86_400.0

    def __init__(
        self,
        analyzer: _SupportsVADParams | None,
        base: VADParams,
        *,
        ceiling_secs: float = CEILING_SECS,
    ) -> None:
        self._analyzer = analyzer
        self._base = base
        self._ceiling_secs = ceiling_secs
        self._expiry: asyncio.Task[None] | None = None
        self._held = False

    @property
    def held(self) -> bool:
        return self._held

    def acquire(self) -> VADParamsUpdateFrame | None:
        """Take a live hold immediately and return its pipeline update."""
        self._apply(self.HELD_STOP_SECS, "acquire")
        self._held = True
        self._cancel_expiry()
        self._expiry = asyncio.create_task(self._expire())
        if self._analyzer is None:
            return None
        return VADParamsUpdateFrame(params=self._held_params(self.HELD_STOP_SECS))

    def acquire_for_replay(
        self, *, provenance: _HeldTurnProvenance = "live"
    ) -> VADParamsUpdateFrame:
        """Return the hold update for a buffered turn without changing live VAD."""
        return _ReplayVADParamsUpdateFrame(
            params=self._held_params(self.HELD_STOP_SECS), provenance=provenance
        )

    def release(self) -> None:
        self._cancel_expiry()
        if not self._held:
            return
        self._held = False
        self._apply(self._base.stop_secs, "release")

    def release_after_replay(self) -> None:
        """Restore base VAD after a replay unless a live hold remains active."""
        if self._held:
            return
        self._apply(self._base.stop_secs, "release_after_replay")

    def close(self) -> None:
        self._cancel_expiry()
        self._held = False

    def _held_params(self, stop_secs: float) -> VADParams:
        return self._base.model_copy(update={"stop_secs": stop_secs})

    def _apply(self, stop_secs: float, cause: _VADParamsCause) -> None:
        if self._analyzer is None:  # deterministic test input has no analyzer
            return
        # A real analyzer learns its sample rate from the start frame and
        # divides by it here, so before that frame arrives this throws. The
        # caller is usually holding a whole spoken message it is about to hand
        # over on the very next line, and losing that message is a far worse
        # outcome than a hold that lands a moment late — which is all this is,
        # because acquire() also says it as a frame that reaches the analyzer
        # after it has started. A stand-in analyzer that has no rate to speak
        # of is not in this predicament and is left alone.
        rate = getattr(self._analyzer, "sample_rate", None)
        if rate is not None and not rate:
            return
        # Read BEFORE the swap: `VADAnalyzer.set_params` resets the state
        # machine to QUIET and zeroes both of its counts, so afterwards every
        # swap looks identical and says nothing about what it discarded. A
        # reset landing mid-utterance is the difference between a turn that is
        # heard and one refused for having no words, and the vendor's own
        # record of it is a DEBUG line this deployment does not keep.
        verdict, windows, seconds = (
            self._analyzer.snapshot()
            if isinstance(self._analyzer, _ReportsItsVerdict)
            else ("unknown", 0, 0.0)
        )
        self._analyzer.set_params(self._held_params(stop_secs))
        # `set_params` resets QUIET + counts but leaves ONNX LSTM state
        # (`SileroOnnxModel._state/_context`), `_vad_buffer` and
        # `_prev_volume` dirty — adversarial review ac2e83af. Clear them
        # so the burst starts from silence, not carried-over smoothing.
        try:
            model = getattr(self._analyzer, "_model", None)
            if model is not None and hasattr(model, "reset_states"):
                model.reset_states()
        except Exception:
            pass
        for attr in ("_vad_buffer", "_prev_volume"):
            try:
                if attr == "_vad_buffer":
                    setattr(self._analyzer, attr, b"")
                else:
                    setattr(self._analyzer, attr, 0.0)
            except Exception:
                pass
        emit_event(
            "voice.vad_params_applied",
            component="voice",
            operation=cause,
            outcome=verdict,
            count=windows,
            audio_seconds=round(seconds, 3),
        )

    def _cancel_expiry(self) -> None:
        if self._expiry is not None:
            self._expiry.cancel()
            self._expiry = None

    async def _expire(self) -> None:
        try:
            await asyncio.sleep(self._ceiling_secs)
        except asyncio.CancelledError:
            return
        with broad_span(
            "voice.turn_boundary", component="voice", operation="turn_hold"
        ):
            self._held = False
            self._apply(self._base.stop_secs, "expire")
            emit_event(
                "voice.turn_hold_expired",
                severity=logging.WARNING,
                component="voice",
                operation="turn_hold",
                outcome="recovered",
            )


#: The owner's hold on the floor lapses this long after the page last said they speak.
USER_FLOOR_TTL_S: Final = 5.0
#: Once they finish, how long their recording has to reach the store before a reply
#: held for it goes ahead alone.
USER_FLOOR_HANDOFF_S: Final = 2.5
#: Held this long, the owner is going on: a held reply's finished words are withdrawn.
USER_FLOOR_CONFIRMED_S: Final = 1.2
#: The longest one chain of held replies waits, from its first hold, and how many it
#: chains; then the reply goes ahead whatever the owner does.
FLOOR_HOLD_CHAIN_CAP_S: Final = 45.0
FLOOR_HOLD_CHAIN_CAP_PIECES: Final = 5

type UserFloorRelease = Literal["endpoint", "cancelled", "lifecycle"]


class UserFloorLease:
    """The owner holding the floor in hands-free: a reply not yet recorded waits while
    they speak, so that one reply answers all they said.

    A lease, never a latch (as `TurnHoldLease`): it lapses `ttl_s` after the page last
    renewed it. It is keyed by turn and message order, so a late release of one turn,
    or a stale renewal, never moves the floor another message holds. Released at the
    end of speech, it waits `handoff_s` for that recording to reach the store."""

    def __init__(
        self,
        *,
        ttl_s: float = USER_FLOOR_TTL_S,
        handoff_s: float = USER_FLOOR_HANDOFF_S,
        now: Callable[[], float] = time.monotonic,
    ) -> None:
        self._ttl_s = ttl_s
        self._handoff_s = handoff_s
        self._now = now
        self._key: tuple[str, int] | None = None
        self._until = 0.0
        self._since = 0.0
        self._handoff: tuple[str, float] | None = None

    @property
    def turn_id(self) -> str | None:
        """The turn holding the floor now, if any."""
        return self._key[0] if self.active and self._key is not None else None

    @property
    def active(self) -> bool:
        return self._key is not None and self._now() < self._until

    @property
    def awaiting_handoff(self) -> str | None:
        """The finished turn whose recording the floor still waits for."""
        if self._handoff is None or self._now() >= self._handoff[1]:
            return None
        return self._handoff[0]

    @property
    def holds(self) -> bool:
        return self.active or self.awaiting_handoff is not None

    def held_for(self) -> float:
        """How long the floor has been held without a break."""
        return self._now() - self._since if self.active else 0.0

    def acquire(self, turn_id: str, seq: int) -> bool:
        """Taken, or renewed, for this message of `turn_id`; False for one older than
        the message that holds it."""
        now = self._now()
        if self._key is not None and self._key[0] == turn_id and seq < self._key[1]:
            return False
        if not self.active:
            self._since = now
        self._key = (turn_id, seq)
        self._until = now + self._ttl_s
        self._handoff = None
        return True

    def refresh(self, turn_id: str) -> None:
        """Its recording still arriving: renewed for the turn that holds the floor."""
        if self.active and self._key is not None and self._key[0] == turn_id:
            self._until = self._now() + self._ttl_s

    def release(
        self, turn_id: str, seq: int | None, reason: UserFloorRelease
    ) -> bool:
        """`turn_id` gave the floor up; False when it does not hold it."""
        if self._key is None or self._key[0] != turn_id:
            return False
        if seq is not None and seq < self._key[1]:
            return False
        self._key = None
        self._handoff = (
            (turn_id, self._now() + self._handoff_s) if reason == "endpoint" else None
        )
        return True

    def handoff_seen(self, turn_id: str) -> None:
        """The finished turn's recording is in: nothing more to wait for."""
        if self._handoff is not None and self._handoff[0] == turn_id:
            self._handoff = None

    def lapsed(self) -> bool:
        """Whether the floor ran out unreleased since last asked: forgotten if so."""
        if self._key is not None and not self.active:
            self._key = None
            return True
        return False

    def let_go(self) -> None:
        """Nobody holds the floor any more (typed words, the owner gone, teardown)."""
        self._key = None
        self._handoff = None


def tts_settings_for(
    language: str, persona: str | None = None
) -> TTSUpdateSettingsFrame:
    """TTS voice+language switch frame, in the persona's voice, for a language."""
    from therapy.observability.telemetry import record_metric

    try:
        frame = TTSUpdateSettingsFrame(
            delta=KokoroTTSSettings(
                voice=voice_for(language, persona),
                language=LANGUAGE_ENUM[language],
            )
        )
    except (KeyError, ValueError):
        # Output-config failure is a finite transition — the
        # offending code never becomes a label.
        record_metric(
            "therapy_language_transitions_total",
            1,
            {"kind": "tts_config", "outcome": "invalid"},
        )
        raise
    record_metric(
        "therapy_language_transitions_total",
        1,
        {"kind": "tts_config", "outcome": "changed"},
    )
    return frame


#: A recording whose loudest sample is below this (int16 counts, about -47 dBFS)
#: carries no speech: a muted or dead microphone delivers exact zeros, an empty
#: tap hum, and even a whisper peaks higher. Whisper can still invent words
#: from it, or spend 30 s finding none (field 2026-12-09: peak 26, 29.9 s).
#: Distinct from `_QUIET_PEAK_ABS`, which only words the unheard notice.
_SILENT_CLIP_PEAK_ABS = 150


#: How many recordings are being turned into words right now, counted across
#: every worker thread that might be doing it. Only the ones nothing has named
#: a turn for: a decode the app can attribute is counted against that turn
#: below instead, and this number is what "somebody is working, I cannot say on
#: whose behalf" looks like.
_decodes_in_flight = 0
#: How many recordings are being understood for each turn that has one. Counted
#: rather than flagged because a turn can have an utterance and a whole-turn
#: re-decode running at once, and the first to finish must not clear the other.
_decodes_by_turn: dict[str, int] = {}
_decodes_lock = threading.Lock()
#: Recordings, by turn and claim, whose decode came back with no words and was
#: filed with none running after it: nothing is in transit for them, so their
#: silence watch need not wait. Guarded by `_decodes_lock`.
_turns_heard_out_empty: dict[tuple[str, str | None], None] = {}
_TURNS_HEARD_OUT_EMPTY_CAP = 512


def _mark_turn_heard_out_empty(client_turn_id: str, claim_token: str | None) -> None:
    """Called once the empty decode's audio and any rejection are filed, never before:
    a watch that ends the turn earlier drains it without them."""
    with _decodes_lock:
        if _decodes_by_turn.get(client_turn_id, 0) > 0:
            return
        _turns_heard_out_empty[(client_turn_id, claim_token)] = None
        if len(_turns_heard_out_empty) > _TURNS_HEARD_OUT_EMPTY_CAP:
            del _turns_heard_out_empty[next(iter(_turns_heard_out_empty))]


def _is_turn_heard_out_empty(client_turn_id: str, claim_token: str | None) -> bool:
    with _decodes_lock:
        return (client_turn_id, claim_token) in _turns_heard_out_empty


def _pop_turn_heard_out_empty(client_turn_id: str, claim_token: str | None) -> bool:
    with _decodes_lock:
        if (client_turn_id, claim_token) not in _turns_heard_out_empty:
            return False
        del _turns_heard_out_empty[(client_turn_id, claim_token)]
        return True


@dataclass
class _WhatCameBack:
    """Whether the decode being heard out came back with any words.

    Set by the caller inside the block, because only it can see the result.
    Defaults to none: a caller that forgets makes its decode read as empty
    beside a turn that was answered anyway, which is loud and corrects itself.
    The opposite default is the blindness this exists to end — an event that
    says a recording was heard out when nothing came of it reads exactly like
    one that produced the owner's sentence.

    `deferred` is a decode the inference service failed as a whole: nothing was
    heard either way, and the recording is decoded again once it is back.
    """

    words: bool = False
    deferred: bool = False
    missing: Literal["not_dispatched", "result_unknown", "cancelled"] | None = None


@contextmanager
def _hearing_someone_out(
    client_turn_id: str | None = None,
    listening_pass: str = "recogniser",
    samples: int = 0,
) -> Generator[_WhatCameBack]:
    """Mark a decode as under way for as long as one is, and say whose.

    Named, because the backstop asks whether work is happening *on one turn*
    and this used to answer whether work was happening at all. While any
    recording anywhere was being understood, every waiting turn was told it was
    making progress — so a turn nothing would ever answer was held open by
    traffic with no relationship to it, and the promise that every turn gets
    something back stopped being one. It takes no unusual load to arrange: an
    owner who speaks again while waiting supplies the other recording, and the
    turn the app has silently given up on is the likeliest to have one behind
    it.

    Understanding a recording is the slowest thing that happens to a turn and
    the only part of it invisible from the pipeline: no frame moves while a
    decode runs, so from outside it looks exactly like nothing happening. A
    backstop that only watched for frames answered "I could not make out any
    words" about the sentence it was in the middle of making out, and then the
    words arrived anyway and the owner was shown their message twice, once as a
    failure. This is how the wait knows the difference.

    `listening_pass` names which of the three decodes this is, because a turn
    can legitimately produce more than one and the turn id alone cannot tell
    them apart: two of these bearing the same turn id read as an attribution
    bug when they may be a re-decode doing exactly its job. The values are
    constants of this module, so they carry nothing of the recording.
    """
    global _decodes_in_flight
    with _decodes_lock:
        if client_turn_id is None:
            # Nothing has said whose this is. Guessing "not yours" would refuse
            # a turn that is being understood right now — the original bug,
            # reached from the other side — so an unnamed recording keeps the
            # old meaning and holds every waiting turn open.
            _decodes_in_flight += 1
        else:
            _decodes_by_turn[client_turn_id] = (
                _decodes_by_turn.get(client_turn_id, 0) + 1
            )
            for heard_out in [key for key in _turns_heard_out_empty if key[0] == client_turn_id]:
                del _turns_heard_out_empty[heard_out]
    started = clock.now()
    # The opening half of the pair `voice.recording_heard_out` closes, and it
    # exists because that one is emitted in a `finally`: a turn with neither
    # event reads identically whether no audio ever arrived or audio arrived
    # and nothing was ever asked to listen to it. Those are different defects
    # in different components, and one line per decode is one line per turn.
    emit_event(
        "voice.decode_started",
        component="voice",
        operation=listening_pass,
        outcome="started",
        count=samples,
        turn_id=client_turn_id,
    )
    came_back = _WhatCameBack()
    try:
        yield came_back
    except asyncio.CancelledError:
        came_back.missing = "cancelled"
        raise
    except Exception:
        came_back.missing = came_back.missing or "result_unknown"
        raise
    finally:
        with _decodes_lock:
            if client_turn_id is None:
                _decodes_in_flight -= 1
            else:
                # Removed at zero rather than left sitting: a turn that stayed
                # in this map would be told for the rest of the process's life
                # that it was still being understood, which is this same outage
                # arriving hours later and much harder to see.
                remaining = _decodes_by_turn.get(client_turn_id, 1) - 1
                if remaining > 0:
                    _decodes_by_turn[client_turn_id] = remaining
                else:
                    _decodes_by_turn.pop(client_turn_id, None)
        heard_out_in = clock.measure(started)
        if heard_out_in is None:
            clock.record_clock_refusal()
        # Said out loud because its absence is the finding. A turn refused for
        # want of progress with no decode recorded anywhere near it was never
        # listened to at all, and no amount of staring at the refusal says so.
        emit_event(
            "voice.recording_heard_out",
            component="voice",
            operation=listening_pass,
            # Whether anything came of it, not merely that it ran. Hearing a
            # recording out and coming back with nothing is the ordinary way a
            # turn ends up refused, and it is indistinguishable from the decode
            # that produced the owner's sentence unless this says so. Reading
            # two of these beside a refusal and being unable to tell which
            # recording had words in it is what stalled this investigation.
            outcome=(
                came_back.missing
                if came_back.missing is not None
                else "deferred"
                if came_back.deferred
                else "success"
                if came_back.words
                else "empty"
            ),
            # Absent rather than zero when the clock went backwards across the
            # decode: everything else this line says is still true, and a zero
            # here would read as a recording heard out instantly.
            duration_ms=None if heard_out_in is None else heard_out_in * 1000,
            # How much audio was handed over, in samples. `outcome` says whether
            # words came back and cannot say why not: a decode of silence and a
            # decode of a spoken sentence the recogniser made nothing of are the
            # same `empty` from here, and they are different bugs -- one is the
            # track, the other is the model. The recording itself never appears,
            # only how much of it there was.
            count=samples or None,
            # Which turn was heard out, because the question this event answers
            # is always asked about a particular one. Two utterances spoken a
            # third of a second apart produce two of these, and a refusal
            # standing beside them says nothing at all unless both can be named.
            # Empty means a decode that belonged to no client turn.
            turn_id=client_turn_id or None,
        )


#: Held turns whose audio is still on its way to the recogniser, by client turn
#: id, remembered from the moment they are taken in. A recording is replayed
#: into the pipeline rather than handed over, and between the last sample going
#: in and the first word coming out there is real work — endpointing, turn
#: analysis, the recogniser being reached at all — none of which announces
#: itself. From outside that stretch is indistinguishable from a turn nobody is
#: doing anything about, and the browser lane caught the consequence: perfectly
#: good recordings refused as unheard after exactly eight seconds of it, with
#: no decode ever having run.
_turns_being_taken_in: dict[str, float] = {}
#: How long that stretch may last before a turn stuck in it is treated as lost.
#: Long enough to cover a machine that is also generating a reply and speaking
#: one; short enough that a turn which really did vanish is still answered while
#: the owner is holding the phone. It can exceed the client's resend budget
#: because the client has already been told the recording arrived, and a receipt
#: is what stops it asking again.
_TURN_INTAKE_GRACE_S = 12.0

#: How long after the last sign of work on a turn its words may still be in
#: transit. Covers both ends of the wait: the release marker rides ahead of the
#: decode it belongs to, so at the start there is often nothing in flight to
#: see; and the decode's own bookkeeping clears in the `finally` that ends it,
#: while the words it found still have a push out of the recogniser and a frame
#: hop to make. Both read as "nothing is happening" to anyone sampling, which is
#: true at the end of every piece of work ever done. Measured on the four held
#: turns of one loaded run, decode end to words arriving: 0.187, 0.208, 0.800
#: and 2.578 s — every one of those turns was given up on mid-flight. This is
#: the worst of them with half again on top. It costs a recording that really
#: did contain nothing a few extra seconds before it is refused, which still
#: answers the owner well inside the no-progress backstop.
_A_DECODE_S_WORDS_MAY_STILL_BE_COMING_S = 4.0

#: The outermost bound on holding a turn open here, in wall-clock seconds.
#: Sized against the promise the client makes its owner rather than against
#: anything in this process: `AUDIO_TURN_PENDING_RESOLUTION_BUDGET_MS` (25 s, in
#: `server/static/app.js`) settles the waiting bubble as undelivered and queues
#: the recording to be sent again, so a refusal arriving after that lands on a
#: turn the phone has already given up on and duplicated. This has to leave the
#: drain, the persist and the acknowledgement room inside those 25 s. Across 536
#: decodes on this host 2.05% ran longer than this, and 0.75% longer than the
#: client's budget — past which no answer of ours can be the one the owner sees.
_A_TURN_MAY_BE_HELD_OPEN_FOR_S = 20.0


def _still_being_taken_in(client_turn_id: str) -> bool:
    """Whether this turn's own audio is still making its way to the recogniser."""
    started = _turns_being_taken_in.get(client_turn_id)
    if started is None:
        return False
    if clock.now() - started < _TURN_INTAKE_GRACE_S:
        return True
    # Past this it is not intake any more, it is a turn that went in and never
    # came out — which is precisely what the backstop exists to speak for.
    _turns_being_taken_in.pop(client_turn_id, None)
    return False


def _still_being_understood(client_turn_id: str | None = None) -> bool:
    """Whether a recording of *this* turn is being turned into words right now.

    Asked by the backstop before it decides nobody is working on a turn, so the
    question has to be about that turn. Recordings nothing has named a turn for
    still count for everybody, because the alternative is answering "no" about
    a decode that may well be theirs.
    """
    with _decodes_lock:
        if _decodes_in_flight > 0:
            return True
        if client_turn_id is None:
            return bool(_decodes_by_turn)
        return _decodes_by_turn.get(client_turn_id, 0) > 0


#: How long the handoff to the model counts as work on a turn.
#:
#: Bounded, alone among the backstop's signals, and deliberately. The other two
#: in-progress signals here have each been the reason a turn was held open for
#: ever — one because it answered about the process instead of the turn, one
#: because no path cleared it. A model that never picks the turn up at all must
#: not cost the owner the one promise this app makes them, so the claim expires
#: and the backstop goes back to counting quiet. Sized well above a slow start
#: on a loaded machine, because being late is survivable and being wrong is not.
_MODEL_MAY_TAKE_THE_TURN_S = 60.0

#: Poll interval while waiting for that answer. The pipeline is doing the work;
#: this only watches, so it is cheap and does not need to be tight.
_ABANDONED_ANSWER_POLL_S = 0.05

#: When each turn's words were handed on, for the turns waiting to be picked up.
_turns_with_the_model: dict[str, float] = {}
_handoff_lock = threading.Lock()


def _handed_to_the_model(client_turn_id: str) -> None:
    """Note that this turn's words are written and on their way to be answered."""
    with _handoff_lock:
        _turns_with_the_model[client_turn_id] = clock.now()


def _no_longer_with_the_model(client_turn_id: str) -> None:
    """Note that the handoff is over — the reply began, or the turn was settled.

    Removed rather than left to expire so the register cannot grow for the life
    of the process, and so the reply's own signal is the only one speaking for
    the turn once there is one.
    """
    with _handoff_lock:
        _turns_with_the_model.pop(client_turn_id, None)


def _still_on_its_way_to_the_model(client_turn_id: str | None = None) -> bool:
    """Whether *this* turn is between being understood and being answered.

    The stretch the backstop could not see: the transcript is written and
    stored, memory is refreshed, the context is assembled and the request goes
    out, and none of that moves a frame. Asked about one turn, like everything
    else here, because "the app is busy" was never the question.
    """
    if client_turn_id is None:
        return False
    with _handoff_lock:
        handed_at = _turns_with_the_model.get(client_turn_id)
    if handed_at is None:
        return False
    return clock.now() - handed_at < _MODEL_MAY_TAKE_THE_TURN_S


def _decoded_segments(segments: Iterable[Segment]) -> Generator[Segment]:
    for segment in segments:
        decode_checkpoint("segment")()
        yield segment


def _transcribe_utterance(
    model: WhisperModel,
    audio_float: NDArray[np.float32],
    language: str | None,
    no_speech_threshold: float,
) -> DecodedUtterance:
    """Decode one utterance fully inside the calling (worker) thread.

    faster-whisper's transcribe() is lazy — the heavy decode runs where the
    segments generator is consumed. Consuming it on the event loop blocked
    the loop for the length of the decode; on a long utterance that starved
    WebRTC keepalives and dropped the connection mid-turn (field test
    2026-07-10, confirmed by a watchdog health-probe failure at that
    moment). Everything whisper-bound stays in this function.

    The generator is consumed into a list first because the policy is about the
    utterance, not the segment: the decision to keep or reject needs
    every verdict before it can make either.
    """
    segments, info = model.transcribe(
        audio_float,
        language=language,
        # Carrying decoder context across utterances compounds
        # hallucinations on degraded audio.
        condition_on_previous_text=False,
        # Keep greedy and sampled fallback searches to one wording. Beam size
        # alone leaves temperature fallback at faster-whisper's best_of=5.
        beam_size=1,
        best_of=1,
    )
    decoded_segments = list(_decoded_segments(segments))
    scored = [
        (
            segment.text.strip(),
            failed_thresholds(
                segment.no_speech_prob,
                segment.avg_logprob,
                no_speech_threshold,
            ),
            (
                segment.no_speech_prob,
                segment.avg_logprob,
                segment.compression_ratio,
            ),
        )
        for segment in decoded_segments
    ]
    decoded = [(text, not failed) for text, failed, _ in scored]
    keep = keep_whole_decode([plausible for _, plausible in decoded])
    rejected = bool(decoded) and not keep
    # Only for a rejected decode. On the kept path these numbers describe
    # speech nobody is looking for, and the span already says it was kept.
    culprits = sorted({name for _, failed, _ in scored for name in failed})
    return DecodedUtterance(
        text=" ".join(text for text, _ in decoded if text).strip() if keep else "",
        language=info.language,
        language_probability=info.language_probability,
        segments=len(decoded),
        implausible=sum(1 for _, plausible in decoded if not plausible),
        rejected=rejected,
        rejected_by=tuple(culprits) if rejected else (),
        peak_no_speech_prob=(
            max(scores[0] for _, _, scores in scored) if rejected else 0.0
        ),
        lowest_avg_logprob=(
            min(scores[1] for _, _, scores in scored) if rejected else 0.0
        ),
        peak_compression_ratio=(
            max(scores[2] for _, _, scores in scored) if rejected else 0.0
        ),
        no_speech_threshold=no_speech_threshold,
        quality=classify_whisper_quality(decoded_segments, no_speech_threshold=no_speech_threshold),
        recognizer="faster-whisper",
    )


def _record_segment_policy(decode: DecodedUtterance, span: SpanLike | None) -> None:
    """Say what the segment policy did, on both planes.

    The truncation reached a field report rather than a dashboard because a partial
    deletion emitted nothing at all: the metrics it left behind were the ones
    an ordinary turn leaves behind. So the counts are unconditional. A decode
    that keeps implausible segments is the interesting case now — it is the
    speech the old filter would have deleted — and a rejected decode is the one
    place words are still discarded, which cannot be silent again.

    Called from the event loop, deliberately: keeping `record_metric` out of
    `_transcribe_utterance` is what keeps that function purely whisper-bound.

    Attributes, not span events. This is the trace half of the same story and it
    was invisible: the broad plane's envelope presents `events == ()` without
    exception, because FastAPI records exception messages and stacktraces as
    events and none of that may leave this process. So both of these were
    recorded, scrubbed off, and never reached a trace backend at all — the one
    place the truncation could have been seen per-turn. Attributes survive the
    scrub (it is a denylist, and none of these keys are on it), and being on the
    span rather than inside it also makes them filterable, which an event never
    was. Set on every decode that produced segments, including the uninteresting
    ones, so the interesting ones are a *ratio* of decodes rather than a bare
    count with no denominator to read it against.
    """
    from therapy.observability.telemetry import record_metric

    if not decode.segments:
        return
    if span is not None:
        span.set_attribute("stt.segments", decode.segments)
        span.set_attribute("stt.decode_rejected", decode.rejected)
        # Unconditional for the same reason `stt.decode_rejected` is: on this
        # plane an absent attribute and one the scrub removed look identical, so
        # a reader cannot tell "no implausible segments" from "this field is
        # gone". Writing it on the rejected branch too costs nothing and keeps
        # the four attributes a fixed set on every decode that had segments.
        span.set_attribute("stt.implausible_segments", decode.implausible)
        # The line every segment here was judged against, on kept decodes too.
        # A verdict is only readable next to the threshold that produced it,
        # and putting it on the rejected branch alone means the common case --
        # "what is this filter normally doing?" -- cannot be asked at all.
        span.set_attribute("stt.no_speech_threshold", decode.no_speech_threshold)
    if decode.rejected:
        record_metric(
            "therapy_stt_segments_dropped_total",
            decode.segments,
            {"reason": "hallucinated_decode"},
        )
        if span is not None:
            span.set_attribute("stt.decode_rejected_reason", "hallucinated_decode")
            # The verdict without its evidence cannot be acted on. A rejected
            # decode is either a real hallucination or this filter deleting
            # real speech, and those want opposite fixes -- but they reach here
            # as the same boolean, which is exactly why turn
            # `a305778e-1830-428a-a56d-6ceb202d8fe0` could be traced to this
            # branch and no further. Names say which line was crossed; the
            # scores say by how much, which is what decides whether the line is
            # in the wrong place. Decoder confidence scores only: no transcript
            # text crosses onto the broad plane.
            span.set_attribute("stt.rejected_by", ",".join(decode.rejected_by))
            span.set_attribute("stt.peak_no_speech_prob", decode.peak_no_speech_prob)
            span.set_attribute("stt.lowest_avg_logprob", decode.lowest_avg_logprob)
            span.set_attribute(
                "stt.peak_compression_ratio", decode.peak_compression_ratio
            )
        return
    record_metric(
        "therapy_stt_segments_kept_total",
        decode.segments,
        {"confidence": "mixed" if decode.implausible else "plausible"},
    )
    if span is not None:
        # The truncation in one line: this many segments would have been deleted
        # from the owner's transcript, and are not. Already set above; repeated
        # here only so the kept branch reads as a complete account of itself.
        span.set_attribute("stt.implausible_segments", decode.implausible)


class _HeardRecording(NamedTuple):
    """Whose recording a segment is, read off its own audio: its client turn (None for
    the live microphone), how it was replayed, and the claim it was released under."""

    client_turn_id: str | None
    provenance: _HeldTurnProvenance
    claim_token: str | None


_LIVE_RECORDING: Final = _HeardRecording(None, "live", None)


@dataclass(slots=True)
class _DecodeDependency:
    """One VAD stop that can hold up later frames at ingress."""

    deadline_at: float
    turn_id: str | None
    claim: str | None
    finished_at: float | None = None
    admitted_at: float | None = None

    def finish(self, now: float) -> None:
        """Discharge this dependency once at completion, cancellation or claim loss."""
        if self.finished_at is None:
            self.finished_at = now

    def ready_at(self, now: float) -> float | None:
        """Give the original release time without rewarding a late scheduler pass."""
        if self.finished_at is not None:
            return min(self.finished_at, self.deadline_at)
        return self.deadline_at if now >= self.deadline_at else None


@dataclass(frozen=True, slots=True)
class _DecodeBlockers:
    """An ordered ingress snapshot; later speech cannot change its members."""

    stops: tuple[_DecodeDependency, ...]

    @property
    def deadline_at(self) -> float:
        return max(stop.deadline_at for stop in self.stops)

    @property
    def admitted_at(self) -> float | None:
        return min((at for stop in self.stops if (at := stop.admitted_at) is not None), default=None)

    def ready_at(self, now: float) -> float | None:
        latest = -math.inf
        for stop in self.stops:
            ready = stop.ready_at(now)
            if ready is None:
                return None
            latest = max(latest, ready)
        return latest

    def including(self, earlier: _DecodeBlockers | _DecodeDependency) -> _DecodeBlockers:
        stops = earlier.stops if isinstance(earlier, _DecodeBlockers) else (earlier,)
        return _DecodeBlockers(tuple({id(stop): stop for stop in (*stops, *self.stops)}.values()))


def _queued_decode(now: float, turn_id: str | None, claim: str | None) -> _DecodeDependency:
    """Time a stop from ingress, not from its later native entry."""
    return _DecodeDependency(
        now + _decode_deadline_s() * _DECODES_IN_STT, turn_id, claim, admitted_at=now,
    )


async def _within_the_decode_deadline[T](decoding: Awaitable[T]) -> T:
    """Give up a local decode at its configured deadline, discarding any late result."""
    from therapy.inference.client import configured_deadline_s

    return await asyncio.wait_for(decoding, configured_deadline_s())


class _TranscriptionUnavailable(RuntimeError):
    pass


async def _heard_by_scribe(
    pcm_int16: bytes, language: str | None, no_speech: float, *, turn_id: str | None,
) -> DecodedUtterance | None:
    """Scribe's reading of a recording when `THERAPY_STT=elevenlabs`; None to decode locally.

    With `turn_id`, the transcript Scribe made while the turn was spoken is used
    if the inference service kept one for exactly this audio (`live_scribe`).
    A Scribe failure is reported and the local recogniser decodes instead.
    """
    from therapy.extensions import InferenceRouteUnavailable
    from therapy.inference_routing import (
        local_speech_permitted,
        resolve_stt,
        voice_account_id,
    )
    from therapy.speech import scribe
    from therapy.voice.fence import session_owner

    route = None
    owner = session_owner().account_id
    has_speech_policy = any(
        policy.resolve_stt is not None or policy.admit_speech_provider is not None
        for policy in extensions.worker_policies()
    )

    async def _local_stt_permitted() -> bool:
        if not has_speech_policy:
            return True
        return await asyncio.to_thread(local_speech_permitted, owner, "batch_stt")

    if has_speech_policy:
        owner = await asyncio.to_thread(voice_account_id, owner)
        try:
            route = await asyncio.to_thread(resolve_stt, owner)
        except InferenceRouteUnavailable as error:
            if not error.allow_local_fallback or not await _local_stt_permitted():
                raise _TranscriptionUnavailable from None
            return None
    fallback = route is None or route.allow_local_fallback
    try:
        stt = scribe.for_route(route)
        if stt is None:
            if not await _local_stt_permitted():
                raise _TranscriptionUnavailable
            return None
        heard: scribe.ScribeTranscript | None = None
        await asyncio.to_thread(scribe.admit_route, owner, "batch_stt", route, stt)
        if turn_id is not None and language is None:
            from therapy.inference.client import InferenceUnavailable, inference_client

            with suppress(InferenceUnavailable):
                recalled = await inference_client().recall_transcript(
                    pcm_int16, turn_id=turn_id, **({"route_stamp": route.route_stamp} if route else {}),
                )
                if recalled is not None:
                    heard = scribe.ScribeTranscript(*recalled)
        if heard is None:
            if not stt.available:
                raise InferenceRouteUnavailable("credential_unavailable")
            await asyncio.to_thread(scribe.admit_route, owner, "batch_stt", route, stt)

            async def _authorize_batch_send(_commit: bool) -> None:
                await asyncio.to_thread(scribe.check_route_current, owner, "batch_stt", route, stt)

            heard = await stt.transcribe(pcm_int16, language, authorize_send=_authorize_batch_send)
            await asyncio.to_thread(scribe.check_route_current, owner, "batch_stt", route, stt)
    except scribe.ScribeError as failure:
        await asyncio.to_thread(scribe.report_route_failure, route, failure)
        allow_local = fallback and await _local_stt_permitted()
        emit_event(
            "stt.provider_fallback",
            severity=logging.WARNING,
            component="voice",
            operation="elevenlabs",
            outcome="fallback" if allow_local else "unavailable",
            error_type=failure.reason,
            http_status=failure.status,
            turn_id=turn_id,
        )
        if allow_local:
            return None
        raise _TranscriptionUnavailable from None
    except InferenceRouteUnavailable:
        if fallback and await _local_stt_permitted():
            return None
        raise _TranscriptionUnavailable from None
    detected = heard.language or language
    return DecodedUtterance(
        text=heard.text,
        language=detected,
        language_probability=1.0 if detected else 0.0,
        segments=1 if heard.text else 0,
        implausible=0,
        rejected=False,
        no_speech_threshold=no_speech,
        quality=heard.quality,
        recognizer="elevenlabs-scribe",
    )


class MultilingualWhisperSTTService(WhisperSTTService):
    """faster-whisper with per-utterance language auto-detection.

    The stock service transcribes with a fixed language; here each utterance
    is transcribed with `language=None` so Whisper detects it, clamped to
    TheraPy's supported set. The detected language rides on the
    TranscriptionFrame for downstream voice switching.
    """

    def __init__(
        self,
        turn_buffer: UserTurnBuffer | None = None,
        clock: TurnClock | None = None,
        on_outage: Callable[[str, str | None, str, bool], bool] | None = None,
        *,
        claim_is_current: Callable[[str, str], bool] | None = None,
        on_decode_started: Callable[[str | None, str | None], None] | None = None,
        on_transcription_unavailable: Callable[[str | None, str | None], Awaitable[Frame | None]] | None = None,
        on_reply_ingress: Callable[[VoiceReplyRecovery, _DecodeBlockers], None] | None = None,
    ) -> None:
        _initialize_whisper_service(self)
        self.current_language: str = DEFAULT_LANGUAGE
        #: Takes a recording whose delegated decode the inference service failed
        #: as a whole (D6), to be decoded again from its durable intake once the
        #: service is back; False when it cannot, and the failure stands.
        self._on_outage = on_outage
        self._on_transcription_unavailable = on_transcription_unavailable
        #: The claims under which a decode was handed to the service (answered,
        #: or lost on its way): the latest few, which is every one still decoding.
        self._claims_handed_over: deque[str] = deque(maxlen=32)
        #: Whether the claim a recording was released under is still its turn's: a
        #: decode under one that is not says nothing (C3 R3 follow-through 5 §1).
        self._claim_is_current = claim_is_current
        self._decode_dependencies: dict[int, _DecodeDependency] = {}
        self._on_reply_ingress = on_reply_ingress
        #: Told as each decode starts, with the recording that made that progress.
        self._on_decode_started = on_decode_started
        # The raw utterance exists only here; its audio joins the turn buffer so
        # UserTurnAssembler can store the whole turn's voice as one clip. The
        # matching text is added by TurnRelay from the TranscriptionFrame below.
        self._turn_buffer = turn_buffer
        # The pipeline's own clock, handed in per connection the same way the
        # turn buffer is. This is where a turn's wait starts being counted: the
        # detector's verdict that the speech is over reaches here before it
        # reaches anything else, and the decode it triggers is the first work
        # anyone waits through.
        self._turn_clock = clock or TurnClock()
        #: Whose recording the segment now being collected is, taken from the
        #: audio itself. `None` is the live microphone, where there is no
        #: client turn to name.
        self._recording_being_heard: _HeardRecording | None = None
        #: One entry per closed segment, oldest first: the recording each
        #: pending decode came out of. A queue rather than a single value
        #: because a decode can still be running when the next segment starts,
        #: which is the ordinary case for two utterances spoken close together.
        self._recordings_awaiting_a_decode: deque[_HeardRecording] = deque()

    def _load(self) -> None:
        if _uses_inference_service():
            return
        # One faster-whisper instance per process, not per connection: loading
        # takes tens of seconds on CPU (it blocked handshakes of connections
        # racing the load) and each copy costs ~1 GB. Only one pipeline is
        # live at a time (connection preemption), so sharing is safe.
        global _whisper_model
        if _whisper_model is None:
            import functools
            import time as time_module

            import pipecat.services.whisper.stt as _whisper_stt

            from therapy.integrations.pipecat.whisper_model import (
                SingleEncodeWhisperModel,
            )
            from therapy.observability.telemetry import record_metric

            load_started = time_module.monotonic()
            try:
                # Pipecat's loader hardcodes the constructor with no
                # `cpu_threads`, and the CTranslate2 default is every core,
                # which under load starves the event loop and everything
                # waiting on it. Bound the constructor for the duration of
                # the call; the loader itself stays theirs. See
                # `whisper_cpu_threads` for why the cap helps even idle. The
                # class is ours too: it encodes each utterance once, not twice
                # (see `whisper_model`).
                build_whisper = _whisper_stt.WhisperModel  # pyright: ignore[reportPrivateImportUsage]
                _whisper_stt.WhisperModel = functools.partial(  # pyright: ignore[reportPrivateImportUsage]
                    SingleEncodeWhisperModel, cpu_threads=whisper_cpu_threads()
                )
                try:
                    super()._load()
                finally:
                    _whisper_stt.WhisperModel = build_whisper  # pyright: ignore[reportPrivateImportUsage]
            except Exception:
                record_metric(
                    "therapy_stt_model_load_seconds",
                    time_module.monotonic() - load_started,
                    {"outcome": "error"},
                )
                raise
            record_metric(
                "therapy_stt_model_load_seconds",
                time_module.monotonic() - load_started,
                {"outcome": "success"},
            )
            _whisper_model = self._model
        else:
            self._model = _whisper_model

    def loaded_model(self) -> WhisperModel:
        """Return the model loaded through the service's configured loader."""
        if self._model is None:
            raise RuntimeError("speech model did not load")
        return self._model

    async def queue_frame(
        self,
        frame: Frame,
        direction: FrameDirection = FrameDirection.DOWNSTREAM,
        callback: FrameCallback | None = None,
    ) -> None:
        """Record queue order before Pipecat's system-frame task enters the handler."""
        stop: _DecodeDependency | None = None
        if direction == FrameDirection.DOWNSTREAM and not self._cancelling:
            if isinstance(frame, VADUserStoppedSpeakingFrame):
                turn_id, claim = (
                    (frame.client_turn_id, frame.claim_token)
                    if isinstance(frame, _SchedulerReplayVADUserStoppedSpeakingFrame)
                    else (None, None)
                )
                stop = _queued_decode(time.monotonic(), turn_id, claim)
                self._decode_dependencies[frame.id] = stop
            elif isinstance(frame, _CanonicalReplyEndFrame) and self._on_reply_ingress is not None:
                # The last frame needed for this response has reached its STT queue.
                ahead = self.decode_blocking_ingress(time.monotonic())
                if ahead is not None:
                    self._on_reply_ingress(frame.recovery, ahead)
        try:
            await super().queue_frame(frame, direction, callback)
        except BaseException:
            if stop is not None:
                stop.finish(time.monotonic())
                self._decode_dependencies.pop(frame.id, None)
            raise

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        """Let the ordered client-id marker pass without treating it as speech."""
        if isinstance(frame, _ReleaseAudioFrame):
            await FrameProcessor.process_frame(self, frame, direction)
            await self.push_frame(frame, direction)
            return
        if (
            isinstance(frame, _HeldTurnAudioFrame)
            and self._recording_being_heard is None
        ):
            # The first stamped sample settles whose recording this segment is,
            # and nothing later in the segment can change the answer: the next
            # recording's audio only ever arrives after this one has ended.
            self._recording_being_heard = _HeardRecording(
                frame.client_turn_id, frame.provenance, frame.claim_token
            )
        if direction == FrameDirection.DOWNSTREAM and isinstance(
            frame, (UserStartedSpeakingFrame, VADUserStoppedSpeakingFrame)
        ):
            # The VAD's own verdict boundary. Between "audio reached the
            # pipeline" and "the recogniser ran" this is the only signpost:
            # a turn whose audio flowed without either event was never seen
            # as speech, which is a different loss than a decode that ran.
            emit_event(
                "voice.vad_speech_boundary",
                component="voice",
                operation="vad",
                outcome=(
                    "stopped"
                    if isinstance(frame, VADUserStoppedSpeakingFrame)
                    else "started"
                ),
            )
        if isinstance(frame, CancelFrame):
            for dependency in self._decode_dependencies.values():
                dependency.finish(time.monotonic())
            self._decode_dependencies.clear()
        if direction == FrameDirection.DOWNSTREAM and isinstance(frame, VADUserStoppedSpeakingFrame):
            # The segment is closed, so hand its owner to the decode about to
            # run. Recorded here rather than read at the decode, because the
            # decode of one recording can outlast the arrival of the next.
            recording = self._recording_being_heard or _LIVE_RECORDING
            self._recordings_awaiting_a_decode.append(recording)
            self._recording_being_heard = None
            # Ahead of the base class on purpose. This same call runs the
            # decode before it returns, so a clock started after it would open
            # the turn in the middle of the first thing the turn waits for.
            self._turn_clock.start()
            # VAD owns ingress before even the first decode-start frame is delivered.
            dependency = self._decode_dependencies.get(frame.id)
            if dependency is None:
                dependency = _queued_decode(time.monotonic(), recording.client_turn_id, recording.claim_token)
                self._decode_dependencies[frame.id] = dependency
            elif recording.claim_token is not None:
                dependency.turn_id, dependency.claim = recording.client_turn_id, recording.claim_token
            try:
                await super().process_frame(frame, direction)
            finally:
                dependency.finish(time.monotonic())
                self._decode_dependencies.pop(frame.id, None)
            return
        await super().process_frame(frame, direction)

    def _speech_ended_ms_ago(self) -> float | None:
        """When the speech being decoded ended, as the turn clock opened on it.

        A delegated decode is due then (D2): the person has been waiting since.
        """
        ended_s = self._turn_clock.since_opened_s()
        return None if ended_s is None else ended_s * 1000.0

    def expire_fenced_decodes(self, now: float) -> None:
        """Discharge lost owners without attaching any new dependency to a retry."""
        if self._claim_is_current is not None:
            for stop in self._decode_dependencies.values():
                if (
                    stop.turn_id is not None and stop.claim is not None
                    and not self._claim_is_current(stop.turn_id, stop.claim)
                ):
                    stop.finish(now)

    def decode_blocking_ingress(self, now: float) -> _DecodeBlockers | None:
        """Snapshot the queued or executing VAD stops ahead at this boundary."""
        self.expire_fenced_decodes(now)
        stops = tuple(stop for stop in self._decode_dependencies.values() if stop.ready_at(now) is None)
        return _DecodeBlockers(stops) if stops else None

    async def run_stt(self, audio: bytes) -> AsyncGenerator[_DecodedTurnTranscriptionFrame, None]:
        """Decode one segment, tracking it when the VAD handler blocks ingress."""
        remote = _uses_inference_service()
        if not self._model and not remote:
            return
        import time as time_module

        from therapy.observability.telemetry import record_metric

        await self.start_processing_metrics()
        pcm_int16 = audio
        audio_float = np.frombuffer(audio, dtype=np.int16).astype(np.float32) / 32768.0
        # 16 kHz mono int16 — duration from sample count, never the audio.
        audio_seconds = len(audio_float) / 16_000.0
        record_metric("therapy_utterance_audio_seconds", audio_seconds)
        threshold = self._settings.no_speech_prob
        no_speech = threshold if isinstance(threshold, float) else 0.6

        decode_started = time_module.monotonic()
        # Everything from the detector calling the end of the speech to here —
        # the buffer copy, the conversion, the queue — is what endpointing cost
        # the turn, and it is the first thing the owner waits through.
        self._turn_clock.mark("endpoint")
        # Scoped to the decode, not to the whole method: `run_stt` is an async
        # generator, and a span held open across a `yield` ends whenever the
        # consumer happens to close the generator — or at GC if it never does.
        # The decode is also the part that can be slow or wrong, which is what
        # a reader opens this span to see.
        # Whose recording this is, answered by the recording rather than by
        # anyone's idea of the current turn, and carried through the rest of
        # this decode. Both moving parts point the wrong way here: the end
        # marker for the NEXT turn overtakes the words of this one, and this
        # decode can begin before its own marker has arrived at all. Either way
        # a pointer read now names the wrong recording, and everything this
        # decode produces is filed under it. The audio is the one thing that
        # cannot be wrong about which recording it is.
        #
        # The buffer still answers for the live microphone, where the audio
        # carries no id because there is no held recording to name.
        heard_turn, provenance, decoding_claim = (
            self._recordings_awaiting_a_decode.popleft()
            if self._recordings_awaiting_a_decode
            else _LIVE_RECORDING
        )
        decoding_for_turn = heard_turn or (
            self._turn_buffer.client_turn_id if self._turn_buffer else None
        )
        # Ahead of the decode and outside its span: the owner learns the words
        # are being made out while that is happening, not once it is over.
        # Pushed, not yielded: what this generator yields is the decode's result.
        await self.push_frame(_DecodeStartedFrame(client_turn_id=decoding_for_turn))
        if self._on_decode_started is not None:
            self._on_decode_started(decoding_for_turn, decoding_claim)
        with broad_span("voice.stt_decode", component="voice", operation="stt") as span:
            # Named, so the backstop for this turn is the only one this
            # decode holds open.
            # Read out here rather than in the call: the architecture guard
            # rejects any call whose arguments so much as mention the audio, and
            # it is right to -- a count is welcome to leave, the samples are not.
            sample_count = audio_float.size
            with _hearing_someone_out(
                decoding_for_turn, "recogniser", samples=sample_count
            ) as heard:
                with self._turn_clock.stage("stt"):
                    # Read off the samples, never passed with them: the guard on
                    # where audio may go treats any call carrying it as a leak.
                    loudest = audio_float.max() if sample_count else 0.0
                    quietest = audio_float.min() if sample_count else 0.0
                    peak = round(max(float(loudest), -float(quietest)) * 32768)
                    if peak < _SILENT_CLIP_PEAK_ABS:
                        # Nothing to hear, so nothing is asked to listen: the
                        # recogniser has made words out of exact silence, and
                        # spent most of a minute doing it.
                        decode = DecodedUtterance(
                            text="",
                            language=None,
                            language_probability=0.0,
                            segments=0,
                            implausible=0,
                            rejected=False,
                            quality="empty",
                        )
                        emit_event(
                            "voice.decode_skipped",
                            component="voice",
                            operation="recogniser",
                            outcome="silent_clip",
                            count=sample_count,
                            peak_abs=peak,
                            turn_id=decoding_for_turn,
                        )
                    else:
                        from therapy.inference.client import InferenceUnavailable

                        try:
                            decode = await self._decode_audio(
                                pcm_int16, audio_float, no_speech, remote=remote,
                                claim=decoding_claim, turn_id=decoding_for_turn,
                            )
                        except _TranscriptionUnavailable:
                            await self._transcription_unavailable(decoding_for_turn, decoding_claim)
                            await self.stop_processing_metrics()
                            return
                        except InferenceUnavailable as failure:
                            heard.missing = failure.decode_failure_evidence
                            if not self._deferred_for_outage(failure, decoding_for_turn, decoding_claim):
                                raise
                            decode = None
                if decode is None:
                    heard.deferred = True
                else:
                    heard.words = bool(decode.text.strip())
            if decode is not None:
                _record_segment_policy(decode, span)
        if decode is None:
            # Nothing was heard, and nothing is refused: the recording is decoded
            # again from its durable intake once the service is back.
            await self.stop_processing_metrics()
            return
        text, detected, probability = (
            decode.text,
            decode.language,
            decode.language_probability,
        )
        quality = decode.quality
        recognizer = decode.recognizer
        if audio_seconds > 0:
            record_metric(
                "therapy_stt_realtime_factor",
                (time_module.monotonic() - decode_started) / audio_seconds,
                {"outcome": "success"},
            )
        record_metric(
            "therapy_stt_language_probability",
            probability,
            {"language_group": detected if detected in ("es", "en", "pt") else "other"},
        )
        if probability <= 0.5:
            detected = None
        # Whisper's coarse language ID hears out-of-scope speech (e.g. German)
        # as es/en/pt inconsistently. A text detector names it correctly for
        # the tag; supported detections are left to Whisper. An out-of-scope
        # tag then keeps the reply in the conversation's language (below).
        label = label_language(text, fallback="")
        if label and not is_supported(label):
            detected = label
        if genuine_foreign_speech(detected, text):
            # The user really is speaking a language TheraPy doesn't (the
            # decode survived the plausibility filter) — transcribe it
            # honestly under its own tag. The conversation language and
            # reply choice stay put (TurnRelay skips unsupported turns).
            language = str(detected).lower().split("-")[0]
        else:
            if detected and not is_supported(detected):
                # Unsupported detection whose decode died in the filter —
                # a hallucination signature (repeated Korean stock phrases
                # in field testing), not a user switching languages.
                # Re-decode anchored to the conversation to recover it.
                logger.debug("stt_unsupported_detection_redecode")
                record_metric(
                    "therapy_stt_redecode_total",
                    1,
                    {"reason": "unsupported_detection"},
                )
                # Its own span: this is a second decode of the same audio, and
                # folding it into the first one's would hide both the cost of
                # the retry and what its segment policy decided.
                with broad_span(
                    "voice.stt_decode", component="voice", operation="stt"
                ) as retry_span:
                    # Named, so the backstop for this turn is the only one this
                    # decode holds open.
                    retry_sample_count = audio_float.size
                    with _hearing_someone_out(
                        decoding_for_turn,
                        "recogniser:unsupported_redecode",
                        samples=retry_sample_count,
                    ) as heard_again:
                        # The same stage again, not a new one: the retry and the
                        # language reading that decided on it are all the turn
                        # waiting on the recogniser.
                        with self._turn_clock.stage("stt"):
                            from therapy.inference.client import InferenceUnavailable

                            try:
                                redecode = await self._decode_audio(
                                    pcm_int16, audio_float, no_speech, remote=remote,
                                    claim=decoding_claim, language=self.current_language,
                                )
                            except _TranscriptionUnavailable:
                                await self._transcription_unavailable(decoding_for_turn, decoding_claim)
                                await self.stop_processing_metrics()
                                return
                            except InferenceUnavailable as failure:
                                heard_again.missing = failure.decode_failure_evidence
                                if not self._deferred_for_outage(failure, decoding_for_turn, decoding_claim):
                                    raise
                                redecode = None
                        if redecode is None:
                            heard_again.deferred = True
                        else:
                            heard_again.words = bool(redecode.text.strip())
                    if redecode is not None:
                        _record_segment_policy(redecode, retry_span)
                if redecode is None:
                    # As for the first decode: decoded again once the service is back.
                    await self.stop_processing_metrics()
                    return
                text = redecode.text
                quality = redecode.quality
                recognizer = redecode.recognizer
                detected = self.current_language
            language = clamp_language(detected, self.current_language)
            self.current_language = language
        await self.stop_processing_metrics()
        if not self._owns_decode(heard_turn, decoding_claim):
            # Its claim ended here while it decoded: what it heard is not its turn's to
            # say now, and whoever holds the turn decodes it again (C3 R3
            # follow-through 5 §3).
            emit_event(
                "voice.decode_discarded",
                component="voice",
                operation="recogniser",
                outcome="claim_ended",
                turn_id=heard_turn,
            )
            return

        record_metric(
            "therapy_vad_utterances_total",
            1,
            {"outcome": "speech" if text else "silence"},
        )
        if not text:
            record_metric("therapy_stt_empty_total", 1, {"reason": "no_speech"})
        if self._turn_buffer is not None:
            # Buffer every segment's audio, kept or not, so the stored turn is the
            # whole recording and a rejected-but-quiet opening can still be
            # recovered by a whole-turn re-decode at the turn boundary.
            self._turn_buffer.add_audio(audio, decoding_for_turn)
            if decode.rejected and not text:
                self._turn_buffer.note_rejection(decoding_for_turn)
                # A rejected fragment is not an empty turn: its audio is held for
                # the whole-turn redecode the assembler runs at the boundary, and
                # noting the rejection is what promises that redecode. Between here
                # and its return no frame moves and no decode runs, so without this
                # the turn reads as quiet and the backstop refuses one it is about
                # to recover and answer. Mark it on its way now — the same handoff
                # the transcript below carries, owed just as much to the words the
                # redecode will bring back as to the ones this pass already has.
                if decoding_for_turn is not None:
                    _handed_to_the_model(decoding_for_turn)
        if decoding_for_turn is not None and not text.strip():
            _mark_turn_heard_out_empty(decoding_for_turn, decoding_claim)
        if (
            self._turn_buffer is not None
            and self._turn_buffer.on_english_recording is not None
            and heard_turn is not None and decoding_claim is not None
            and text.strip() and not decode.rejected
            and decode.language == detected == language == "en"
            and 0.5 < probability <= 1.0
            and label in ("", "en")
        ):
            self._turn_buffer.on_english_recording(heard_turn, decoding_claim, pcm_int16, self.sample_rate)
        if text:
            # The words exist now. From here the turn is between being understood
            # and being answered — the transcript stored, memory refreshed, the
            # context assembled — and none of that moves a frame. `TurnRelay`
            # marks the same handoff, but it is a processor downstream of a queue
            # that a loaded loop may not drain for seconds, and the frame below
            # rides that queue. Marking it here, in the recogniser that produced
            # the words, closes that gap: the turn reads as on its way the instant
            # its words are out, not once a starved processor is scheduled to see
            # them and refuse it in the meantime.
            if decoding_for_turn is not None:
                _handed_to_the_model(decoding_for_turn)
            try:
                frame_language = Language(language)
            except ValueError:
                frame_language = None
            yield _DecodedTurnTranscriptionFrame(
                text=text,
                user_id=self._user_id,
                timestamp=time_now_iso8601(),
                language=frame_language,
                client_turn_id=decoding_for_turn,
                provenance=provenance,
                claim_token=decoding_claim,
                quality=quality,
                recognizer=recognizer,
            )

    async def _transcription_unavailable(self, turn_id: str | None, claim: str | None) -> None:
        if self._turn_buffer is not None and turn_id is not None:
            self._turn_buffer.forget_turn(turn_id)
        if self._on_transcription_unavailable is not None:
            frame = await self._on_transcription_unavailable(turn_id, claim)
            if frame is not None:
                await self.push_frame(frame)

    def _deferred_for_outage(
        self,
        failure: InferenceUnavailable,
        client_turn_id: str | None,
        claim_token: str | None,
    ) -> bool:
        """Whether a failed delegated decode waits for the service instead (D6).

        Only a recoverable service or decoder failure, for a recording with a
        durable intake to be decoded again from. The claim
        tried nothing only if no decode under it reached a model: not this one
        (`_never_dispatched`), and none before it, as a redecode's first decode did.
        """
        if not failure.recoverable_decode or client_turn_id is None or self._on_outage is None:
            return False
        if not _never_dispatched(failure.kind):
            self._handed_over(claim_token)
        tried_nothing = claim_token not in self._claims_handed_over
        return self._on_outage(client_turn_id, claim_token, failure.kind, tried_nothing)

    def _handed_over(self, claim_token: str | None) -> None:
        """A decode under `claim_token` reached the service: its claim is an attempt."""
        if claim_token is not None and claim_token not in self._claims_handed_over:
            self._claims_handed_over.append(claim_token)

    def _owns_decode(self, turn: str | None, claim: str | None) -> bool:
        return (
            turn is None or claim is None or self._claim_is_current is None
            or self._claim_is_current(turn, claim)
        )

    async def _decode_audio(
        self,
        pcm_int16: bytes,
        samples: NDArray[np.float32] | None,
        no_speech: float,
        *,
        remote: bool,
        claim: str | None,
        language: str | None = None,
        turn_id: str | None = None,
    ) -> DecodedUtterance:
        """One pass on the active backend, with its ordinary execution budget.

        `turn_id` lets the inference service reuse what it decoded of the turn
        while it was spoken (`therapy.voice.streaming_stt`).
        """
        scribed = await _heard_by_scribe(
            pcm_int16, language, no_speech, turn_id=turn_id if remote else None,
        )
        if scribed is not None:
            decoded = scribed
        elif remote:
            from therapy.extensions import InferenceRouteUnavailable
            from therapy.inference.client import InferenceUnavailable, inference_client
            from therapy.inference_routing import (
                local_stt_route_stamp,
                voice_account_id,
            )
            from therapy.voice.fence import session_owner

            local_stamp: str | None = None
            if any(
                policy.resolve_stt is not None
                or policy.admit_speech_provider is not None
                or policy.is_route_current is not None
                for policy in extensions.worker_policies()
            ):
                owner = await asyncio.to_thread(voice_account_id, session_owner().account_id)
                try:
                    local_stamp = await asyncio.to_thread(local_stt_route_stamp, owner, "batch_stt")
                except InferenceRouteUnavailable:
                    raise _TranscriptionUnavailable from None
            try:
                client = inference_client()
                priority = "live_stt" if session_is_live() else "departing"
                ended_ms_ago = self._speech_ended_ms_ago()
                if local_stamp is not None:
                    decoded = await client.transcribe(
                        pcm_int16,
                        no_speech=no_speech,
                        priority=priority,
                        language=language,
                        ended_ms_ago=ended_ms_ago,
                        turn_id=turn_id,
                        route_stamp=local_stamp,
                    )
                else:
                    decoded = await client.transcribe(
                        pcm_int16,
                        no_speech=no_speech,
                        priority=priority,
                        language=language,
                        ended_ms_ago=ended_ms_ago,
                        turn_id=turn_id,
                    )
            except InferenceUnavailable as failure:
                if failure.kind == "not_admitted":
                    raise _TranscriptionUnavailable from None
                raise
        else:
            model = self._model
            if model is None:
                raise RuntimeError("speech model did not load")
            if samples is None:
                samples = np.frombuffer(pcm_int16, dtype=np.int16).astype(np.float32) / 32768.0
            decoded = await _within_the_decode_deadline(run_in_thread(
                WorkloadClass.REALTIME, _transcribe_utterance, model, samples, language, no_speech,
            ))
        self._handed_over(claim)
        if decoded.text and not latin_speech(decoded.text):
            from therapy.observability.telemetry import record_metric

            record_metric(
                "therapy_stt_segments_dropped_total",
                decoded.segments,
                {"reason": "foreign_script"},
            )
            return replace(decoded, text="")
        return decoded

    async def redecode_whole_turn(self, turn: DrainedTurn) -> DecodedUtterance | _WholeTurnRecovery:
        """Try the concatenated recording before declaring its words final."""
        from therapy.inference.client import InferenceUnavailable

        turn_id, claim = turn.client_turn_id, turn.claim_token
        if not self._owns_decode(turn_id, claim):
            return _WholeTurnRecovery.WITHDRAWN
        threshold = self._settings.no_speech_prob
        no_speech = threshold if isinstance(threshold, float) else 0.6
        sample_count = len(turn.audio) // 2
        with _hearing_someone_out(
            turn_id, "recogniser:whole_turn_redecode", samples=sample_count,
        ) as heard:
            try:
                recovered = await self._decode_audio(
                    turn.audio, None, no_speech, remote=_uses_inference_service(),
                    claim=claim, language=self.current_language,
                )
            except _TranscriptionUnavailable:
                await self._transcription_unavailable(turn_id, claim)
                return _WholeTurnRecovery.WITHDRAWN
            except Exception as failure:
                heard.missing = "result_unknown"
                if not self._owns_decode(turn_id, claim):
                    return _WholeTurnRecovery.WITHDRAWN
                if isinstance(failure, InferenceUnavailable):
                    heard.missing = failure.decode_failure_evidence or "result_unknown"
                    if not turn.text and self._deferred_for_outage(failure, turn_id, claim):
                        heard.deferred = True
                        return _WholeTurnRecovery.WITHDRAWN
                emit_event(
                    "voice.stt_redecode",
                    severity=logging.WARNING,
                    component="voice",
                    operation="whole_turn",
                    outcome="timeout" if isinstance(failure, TimeoutError) else "error",
                    error_type=type(failure).__name__,
                    turn_id=turn_id,
                )
                return _WholeTurnRecovery.FAILED
            if not self._owns_decode(turn_id, claim):
                return _WholeTurnRecovery.WITHDRAWN
            heard.words = bool(recovered.text.strip())
            return recovered


def prewarm_stt() -> None:
    """Load the shared Whisper model before any connection needs it.

    Pipecat's Whisper constructor loads the model synchronously, so the first
    pipeline build after a restart pays seconds of load on the event loop —
    long enough for that connection's ICE handshakes to go unanswered. Called
    from app startup in a worker thread, this takes the exact path the build
    takes (constructor → ``_load`` → shared ``_whisper_model``), so the build
    finds the model already cached.
    """
    if not _uses_inference_service():
        MultilingualWhisperSTTService()


def _uses_inference_service() -> bool:
    """Whether this process delegates speech decoding to the child service."""
    return (
        os.environ.get("THERAPY_TEST_MODE") != "1"
        and os.environ.get("THERAPY_INFERENCE_PROCESS") != "1"
        and bool(os.environ.get("THERAPY_INFERENCE_SOCKET"))
    )


def load_stt_decoder() -> Callable[[bytes, float, str | None], DecodedUtterance]:
    """Load the configured speech model and return its synchronous decoder."""
    if local_stt_backend() == "parakeet":
        from therapy.integrations import parakeet_stt

        return parakeet_stt.load_parakeet_decoder()
    service = MultilingualWhisperSTTService()
    model = service.loaded_model()
    if not isinstance(model.model, ObservedWhisperBackend):
        model.model = ObservedWhisperBackend(model.model)

    def decode(
        audio: bytes, no_speech: float, language: str | None
    ) -> DecodedUtterance:
        audio_float = np.frombuffer(audio, dtype=np.int16).astype(np.float32) / 32768.0
        return _transcribe_utterance(model, audio_float, language, no_speech)

    return decode


@contextmanager
def _kokoro_built_from_the_shared_session() -> Generator[None]:
    """Make ``Kokoro(...)`` reuse the one session, for the duration of a build.

    ``KokoroTTSService.__init__`` ends with an unconditional
    ``self._kokoro = Kokoro(model_file, voices)`` and takes no engine argument,
    so there is no seam in the service. There is one in the engine:
    ``Kokoro.from_session`` builds an instance around a session that already
    exists. This binds the two together by rebinding the name the service
    resolves, for exactly as long as the service's constructor runs.

    Only the ONNX session is shared. The other two artifacts Kokoro loads are
    rebuilt per instance deliberately: ``voices`` is a lazy ``NpzFile`` holding
    one file handle and one file position, which several connections reading
    voice styles at once would corrupt, and it costs 0-5 ms to build; the
    tokenizer's own state is a read-only vocabulary over process-global espeak
    settings, and costs 0 ms. Measured 2026-07-29, the session is the whole
    expense — 787-4315 ms against ≤9 ms for the pair.
    """
    from kokoro_onnx import Kokoro
    from pipecat.services.kokoro import tts as kokoro_tts_module

    session = _kokoro_session
    if session is None:
        yield
        return

    def from_the_shared_session(model_path: str, voices_path: str) -> Kokoro:
        return Kokoro.from_session(session, voices_path)

    # Read and written by name rather than as attributes: pipecat imports
    # `Kokoro` for its own use and does not re-export it, so naming it directly
    # is reaching into another module's privates. Swapping what the module
    # resolves is the point, but it should look like what it is.
    original = getattr(kokoro_tts_module, "Kokoro")  # noqa: B009
    setattr(kokoro_tts_module, "Kokoro", from_the_shared_session)  # noqa: B010
    try:
        yield
    finally:
        setattr(kokoro_tts_module, "Kokoro", original)  # noqa: B010


#: How long a reply's synthesis may go without producing audio before pipecat
#: calls the reply finished. Its 3 s default fired inside a single slow sentence
#: on a loaded host (first audio 9.2 s after the text, 2026-10-10): the archiver
#: then published the reply without its audio and the late audio was never
#: stored. Replies still end on Kokoro's explicit completion stop; this bounds
#: only a synthesis that produces nothing.
_SYNTHESIS_GAP_S = 30.0

#: How long a recovery job's End, queued once it drained, may take to end its
#: pipeline before it is cancelled instead (A4): a drained job's End carries no
#: work, so nothing legitimately holds it longer than the voice's own gap.
_RECOVERY_END_DRAIN_S: Final = _SYNTHESIS_GAP_S

#: How long a cancelled delegated synthesis may take to say whether a batch of
#: it is still executing. One local round trip; unanswered counts as running.
_REMOTE_CANCEL_SETTLE_S = 2.0

#: How long a delegated batch still executing at its cancel may take to return
#: before it is a wedge: a whole quiet budget for one batch is a hang by the
#: artifact deadline's own measure (the slowest legitimate batch seen: 10.77 s).
_REMOTE_WEDGE_GRACE_S: Final = _VOICE_REPLY_ARTIFACT_DEADLINE_S


type _TTSPathBoundary = Literal["abort", "response_end"]


class _OwnsTTSPathState(Protocol):
    """A processor whose execution state must not cross response boundaries."""

    async def reset_tts_path_state(
        self,
        boundary: _TTSPathBoundary,
        frame: Frame,
        direction: FrameDirection,
    ) -> None: ...


async def _reset_tts_path_state_at_boundary(
    owner: _OwnsTTSPathState,
    frame: Frame,
    direction: FrameDirection,
) -> None:
    """Apply the shared abort and completed-response reset contract."""
    if direction != FrameDirection.DOWNSTREAM:
        return
    if isinstance(frame, (InterruptionFrame, CancelFrame, EndFrame)):
        await owner.reset_tts_path_state("abort", frame, direction)
    elif isinstance(frame, LLMFullResponseEndFrame):
        await owner.reset_tts_path_state("response_end", frame, direction)


#: Cancelled executions one TTS-path owner remembers until its next abort.
_MAX_CANCELLED_EXECUTIONS: Final = 32


class _CancelledExecutions:
    """The executions a TTS-path owner was told to cancel, most recent kept.

    A cancel is a system frame and an execution a control frame, so a cancel can
    reach an owner before the execution it names (F5): that execution, arriving
    after, is skipped. Bounded, and forgotten where the pipeline ends.
    """

    def __init__(self) -> None:
        self._ids: OrderedDict[str, None] = OrderedDict()

    def add(self, execution_id: str) -> None:
        self._ids[execution_id] = None
        self._ids.move_to_end(execution_id)
        while len(self._ids) > _MAX_CANCELLED_EXECUTIONS:
            self._ids.popitem(last=False)

    def __contains__(self, execution_id: object) -> bool:
        return execution_id in self._ids

    def forget_at(self, abort: Frame) -> None:
        """Forget them at the abort that ends the pipeline (a Cancel, an End). An
        interruption aborts what was being said, not what was told to cancel: an
        execution it does not drop can still arrive after it."""
        if isinstance(abort, (CancelFrame, EndFrame)):
            self._ids.clear()


type _NativeAudioResult = tuple[NDArray[np.float32], int]
type _NativeStreamItem = _NativeAudioResult | Exception | None


class _TracedTTSDecorator(Protocol):
    """Typed boundary for Pipecat's unannotated signature-preserving decorator."""

    def __call__[**P, R](self, function: Callable[P, R], /) -> Callable[P, R]: ...


_traced_tts = cast(_TracedTTSDecorator, _pipecat_traced_tts)


class _KokoroTokenizer(Protocol):
    """The tokenizer operation used by Kokoro's streaming path."""

    def phonemize(self, text: str, language: str) -> str: ...


class _KokoroNativeEngine(Protocol):
    """The stable Kokoro operations needed to own stream production."""

    tokenizer: _KokoroTokenizer

    def get_voice_style(self, name: str) -> NDArray[np.float32]: ...


@dataclass(frozen=True, slots=True)
class _KokoroVoice:
    """One conversation's voice: its own engine wrapper and its loaded style."""

    engine: _KokoroNativeEngine
    style: NDArray[np.float32]


@dataclass(frozen=True, slots=True)
class _KokoroBatch:
    """One phoneme batch bound to its conversation's voice."""

    phonemes: str
    voice: _KokoroVoice
    speed: float


class _KokoroBatchSynthesizer:
    """Adapt the native engine to the inference service's batch boundary.

    `bind` is the per-conversation build AC-14 allowlists as `tts.voice.load`
    (2026-10-09): a Kokoro wrapper over the process-wide ONNX session — voices
    archive, tokenizer, espeak bind — plus the conversation's voice style. It
    builds no inference session; every batch then runs on that binding.
    """

    def __init__(self, session: InferenceSession, voices: Path) -> None:
        self._session = session
        self._voices = str(voices)
        self.voices_artifact = voices.name

    def bind(self, voice: str) -> _KokoroVoice:
        """Build one conversation's voice over the shared session."""
        from kokoro_onnx import Kokoro

        engine = cast(
            _KokoroNativeEngine, Kokoro.from_session(self._session, self._voices)
        )
        return _KokoroVoice(engine, engine.get_voice_style(voice))

    def prepare(
        self, voice: object, text: str, language: str, /, *, speed: float = 1.0,
    ) -> list[object]:
        """Phonemize text and bind every batch to the conversation's voice."""
        if not isinstance(voice, _KokoroVoice):
            raise TypeError("Kokoro voice binding has an invalid type")
        phonemes = espeak_copies.phonemize(voice.engine.tokenizer, text, language)
        return [
            _KokoroBatch(batch, voice, speed)
            for batch in _kokoro_phoneme_batches(voice.engine, phonemes)
        ]

    def synthesize(self, batch: object) -> _NativeAudioResult:
        """Run and trim one validated native synthesis batch."""
        if not isinstance(batch, _KokoroBatch):
            raise TypeError("Kokoro synthesis batch has an invalid type")
        samples, sample_rate = _kokoro_create_audio(
            batch.voice.engine, batch.phonemes, batch.voice.style, batch.speed,
        )
        return _trim_native_audio(samples), sample_rate


@dataclass
class _ContextNativeWork:
    """Producer tasks and executor calls owned by one synthesis context."""

    producers: set[asyncio.Task[None]]
    calls: set[asyncio.Future[_NativeAudioResult]]


#: Replies whose words-on-screen time a voice keeps, the most recent first.
_MAX_SHOWN_REPLIES: Final = 32


@dataclass(slots=True)
class _ContextRunway:
    """The audio one synthesis context has delivered, to say when more is due.

    Each delivery plays after what came before it, and from its arrival at the
    earliest: a gap in delivery is silence, not audio played. What is left is how
    long a later request of the context may take before the person hears a gap.
    """

    #: When everything delivered so far will have played.
    played_until: float | None = None

    def delivered(self, now: float, seconds: float) -> None:
        starts = now if self.played_until is None else max(self.played_until, now)
        self.played_until = starts + seconds

    def remaining_ms(self, now: float) -> float:
        """Delivered audio not yet played, in milliseconds."""
        if self.played_until is None:
            return 0.0
        return max(0.0, (self.played_until - now) * 1000.0)


def _kokoro_phoneme_batches(native: _KokoroNativeEngine, phonemes: str) -> list[str]:
    """Call Kokoro's private batch splitter at the integration boundary."""
    split = cast(
        Callable[[str], list[str]],
        getattr(native, "_split_phonemes"),  # noqa: B009
    )
    return split(phonemes)


def _kokoro_create_audio(
    native: _KokoroNativeEngine,
    phonemes: str,
    voice: NDArray[np.float32],
    speed: float = 1.0,
) -> _NativeAudioResult:
    """Call Kokoro's private native inference operation at the boundary."""
    create = cast(
        Callable[[str, NDArray[np.float32], float], _NativeAudioResult],
        getattr(native, "_create_audio"),  # noqa: B009
    )
    return create(phonemes, voice, speed)


def _trim_native_audio(samples: NDArray[np.float32]) -> NDArray[np.float32]:
    """Narrow Kokoro's untyped trim result to its float32 audio contract."""
    trimmed, _ = _trim_kokoro_audio(samples)
    return cast(NDArray[np.float32], trimmed)


_STANDALONE_TTS_PREFIX = "standalone-tts:"
_standalone_tts = ContextVar("standalone_tts", default=False)


def _is_standalone_tts(context_id: str | None) -> bool:
    return context_id is not None and context_id.startswith(_STANDALONE_TTS_PREFIX)


class _SharedVoiceKokoroTTSService(KokoroTTSService):
    """A Kokoro voice that borrows the process-wide ONNX session."""

    def __init__(
        self, *, settings: KokoroTTSSettings, persona: str | None = None,
        account_id: str | None = None, route: TTSRoute | None = None,
        route_unavailable: bool = False, allow_local_fallback: bool | None = None,
    ) -> None:
        self._speech_route = route
        self._speech_account = account_id
        self._allow_local_fallback = (
            (not route_unavailable) if allow_local_fallback is None else allow_local_fallback
        )
        try:
            speech = KokoroProvider() if route_unavailable else provider_for_route(route)
        except InferenceRouteUnavailable:
            speech = KokoroProvider()
        #: An external provider speaks first; Kokoro answers whenever it fails.
        self._speech: SpeechProvider | None = (
            None if isinstance(speech, KokoroProvider) else speech
        )
        self._persona = persona
        self.get_synthesis_speed: Callable[[], float] | None = None
        self._context_speeds: dict[str, float] = {}
        self._speech_cutoffs: set[str] = set()
        if _uses_inference_service():
            self._initialize_delegated_voice(settings)
        else:
            with _kokoro_built_from_the_shared_session():
                super().__init__(  # pyright: ignore[reportUnknownMemberType]
                    settings=settings, stop_frame_timeout_s=_SYNTHESIS_GAP_S
                )
        self._first_audio_metrics: dict[str, FrameProcessorMetrics] = {}
        self._first_audio_context: str | None = None
        self._first_audio_reported = False
        self._execution_queue: deque[_SynthesisExecutionFrame] = deque()
        self._execution_contexts: dict[str, str] = {}
        self._context_executions: dict[str, str] = {}
        self._context_consumers: dict[str, asyncio.Task[bool]] = {}
        self._context_native_work: dict[str, _ContextNativeWork] = {}
        #: Synthesis requests delegated to the inference service, per context,
        #: until each one stops holding a batch there.
        self._context_remote_work: dict[str, set[SynthesisStream]] = {}
        #: Contexts holding a delegated request this client gave up on unanswered:
        #: its batch may still run there, and nothing will ever say it stopped.
        self._abandoned_contexts: set[str] = set()
        self._cancelled_contexts: set[str] = set()
        self._cancelled_executions = _CancelledExecutions()
        self._response_cancelled = False
        #: Numbers each phase reported, across contexts, so its order survives.
        self._phase_sequence = 0
        self._phase_pushes: set[asyncio.Task[None]] = set()
        #: Per context, the audio its delegated requests delivered (D2 runway).
        self._context_runways: dict[str, _ContextRunway] = {}
        #: The reply turn each execution speaks, and since when each reply's
        #: words show on screen (D2 tier 0).
        self._execution_turns: dict[str, int] = {}
        self._words_shown_at: OrderedDict[int, float] = OrderedDict()

    @property
    def reports_synthesis_phases(self) -> bool:
        """Whether its replies report their service state: delegated ones do."""
        return _uses_inference_service()

    def _initialize_delegated_voice(self, settings: KokoroTTSSettings) -> None:
        """Do what pipecat's Kokoro constructor does, minus the engine.

        Synthesis runs in the inference service, so this process reads no model
        file and builds no session; the settings defaults and the resampler are
        the constructor's own.
        """
        voice_settings = KokoroTTSSettings(model=None, voice=None, language=Language.EN)
        voice_settings.apply_update(settings)
        TTSService.__init__(  # pyright: ignore[reportUnknownMemberType]
            self,
            push_start_frame=True,
            push_stop_frames=True,
            settings=voice_settings,
            stop_frame_timeout_s=_SYNTHESIS_GAP_S,
        )
        self._resampler = create_stream_resampler()

    async def create_audio_context(self, context_id: str) -> None:
        await super().create_audio_context(context_id)
        self._first_audio_context = context_id

    async def start_ttfb_metrics(self, *, start_time: float | None = None) -> None:
        context_id = self._first_audio_context
        if not self.metrics_enabled or context_id is None:
            return
        if self.report_only_initial_ttfb and self._first_audio_reported:
            return
        metrics = FrameProcessorMetrics()
        model = self._settings.model
        metrics.set_core_metrics_data(
            MetricsData(processor=self.name, model=model if isinstance(model, str) else "")
        )
        await metrics.start_ttfb_metrics(
            start_time=start_time, report_only_initial_ttfb=False
        )
        self._first_audio_metrics[context_id] = metrics

    async def _stop_context_ttfb_metrics(self, context_id: str) -> None:
        metrics = self._first_audio_metrics.pop(context_id, None)
        if metrics is None:
            return
        if self.report_only_initial_ttfb and self._first_audio_reported:
            return
        frame = await metrics.stop_ttfb_metrics()
        if frame is not None:
            self._first_audio_reported = True
            await self.push_frame(frame)

    def _discard_context_ttfb_metrics(self, context_id: str) -> None:
        self._first_audio_metrics.pop(context_id, None)
        if self._first_audio_context == context_id:
            self._first_audio_context = None

    async def remove_audio_context(self, context_id: str | None) -> None:
        if context_id is not None:
            self._discard_context_ttfb_metrics(context_id)
        await super().remove_audio_context(context_id)

    async def on_audio_context_interrupted(self, context_id: str) -> None:
        self._discard_context_ttfb_metrics(context_id)
        await super().on_audio_context_interrupted(context_id)

    async def cancel(self, frame: CancelFrame) -> None:
        self._first_audio_metrics.clear()
        self._first_audio_context = None
        await super().cancel(frame)

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        """Bind durable executions and release only their cancelled context."""
        if direction == FrameDirection.DOWNSTREAM:
            if isinstance(frame, TTSSpeakFrame):
                standalone = _standalone_tts.set(True)
                try:
                    await super().process_frame(frame, direction)
                finally:
                    _standalone_tts.reset(standalone)
                return
            if isinstance(frame, _SynthesisExecutionFrame):
                if frame.execution_id in self._cancelled_executions:
                    # Cancelled on its way here: its response is not spoken.
                    self._response_cancelled = True
                    return
                self._execution_queue.append(frame)
            elif isinstance(frame, _CancelSynthesisFrame):
                self._cancelled_executions.add(frame.execution_id)
                context_id = self._execution_contexts.get(frame.execution_id)
                if context_id is not None:
                    self._discard_context_ttfb_metrics(context_id)
                if context_id is None and self._drop_queued(frame.execution_id):
                    # Bound to no context yet: its response is not spoken.
                    self._response_cancelled = True
                consumer = (
                    self._context_consumers.get(context_id)
                    if context_id is not None
                    else None
                )
                work = (
                    self._context_native_work.get(context_id)
                    if context_id is not None
                    else None
                )
                remove_context = False
                if (
                    context_id is not None
                    and consumer is not None
                    and not consumer.done()
                ):
                    self._response_cancelled = True
                    self._cancelled_contexts.add(context_id)
                    if self._turn_context_id == context_id:
                        self._turn_context_id = None
                    remove_context = True
                    consumer.cancel()
                    with suppress(asyncio.CancelledError):
                        await consumer
                elif context_id is not None and work is not None:
                    self._response_cancelled = True
                if context_id is not None:
                    self._cancel_native_producers(context_id)
                    await self._settle_remote_synthesis(context_id)
                frame.synthesis_released = self._native_synthesis_released(context_id)
                frame.synthesis_delegated = _uses_inference_service()
                if not frame.synthesis_released:
                    frame.synthesis_let_go = self._remote_synthesis_let_go(context_id)
                if context_id is not None and _uses_inference_service():
                    self._abandoned_contexts.discard(context_id)
                await self.push_frame(frame, direction)
                if remove_context:
                    await self.remove_audio_context(context_id)
                return
        try:
            await super().process_frame(frame, direction)
        finally:
            if direction == FrameDirection.DOWNSTREAM and isinstance(
                frame, LLMFullResponseEndFrame
            ):
                self._metrics._start_ttfb_time = 0  # pyright: ignore[reportPrivateUsage]
            await _reset_tts_path_state_at_boundary(self, frame, direction)

    def create_context_id(self) -> str:
        context_id = super().create_context_id()
        if _standalone_tts.get() and not _is_standalone_tts(context_id):
            return _STANDALONE_TTS_PREFIX + context_id
        return context_id

    async def reset_tts_path_state(
        self,
        boundary: _TTSPathBoundary,
        frame: Frame,
        direction: FrameDirection,
    ) -> None:
        """Drop execution ownership invalidated by a response boundary."""
        del direction
        self._execution_queue.clear()
        self._response_cancelled = False
        if boundary == "abort":
            self._cancelled_executions.forget_at(frame)
            producers = [
                producer
                for work in self._context_native_work.values()
                for producer in work.producers
                if not producer.done()
            ]
            for producer in producers:
                producer.cancel()
            if producers:
                await asyncio.gather(*producers, return_exceptions=True)
            self._execution_contexts.clear()
            self._context_executions.clear()
            self._context_consumers.clear()
            self._cancelled_contexts.clear()
            self._abandoned_contexts.clear()
            self._context_runways.clear()
            self._execution_turns.clear()

    def _drop_queued(self, execution_id: str) -> bool:
        """Forget a queued execution not yet bound to a context; whether it was."""
        kept = deque(
            execution
            for execution in self._execution_queue
            if execution.execution_id != execution_id
        )
        dropped = len(kept) != len(self._execution_queue)
        self._execution_queue = kept
        return dropped

    def _native_work(self, context_id: str) -> _ContextNativeWork:
        """Return the native-work record owned by one synthesis context."""
        return self._context_native_work.setdefault(
            context_id, _ContextNativeWork(producers=set(), calls=set())
        )

    def _forget_native_work_if_finished(
        self, context_id: str, work: _ContextNativeWork
    ) -> None:
        """Forget a context only after every producer and executor call stopped."""
        if work.producers or work.calls:
            return
        if self._context_native_work.get(context_id) is work:
            self._context_native_work.pop(context_id, None)

    def _native_call_finished(
        self,
        context_id: str,
        work: _ContextNativeWork,
        call: asyncio.Future[_NativeAudioResult],
    ) -> None:
        """Release one completed executor call from its context record."""
        if not call.cancelled():
            with suppress(Exception):
                call.exception()
        work.calls.discard(call)
        self._forget_native_work_if_finished(context_id, work)

    def _native_producer_finished(
        self,
        context_id: str,
        work: _ContextNativeWork,
        producer: asyncio.Task[None],
        queue: asyncio.Queue[_NativeStreamItem],
    ) -> None:
        """Terminate and release one completed producer from its context record."""
        if not producer.cancelled():
            with suppress(Exception):
                producer.exception()
        queue.put_nowait(None)
        work.producers.discard(producer)
        self._forget_native_work_if_finished(context_id, work)

    def _cancel_native_producers(self, context_id: str) -> None:
        """Stop queue production without cancelling its running executor calls."""
        work = self._context_native_work.get(context_id)
        if work is None:
            return
        for producer in tuple(work.producers):
            if not producer.done():
                producer.cancel()

    def _native_synthesis_released(self, context_id: str | None) -> bool:
        """Return whether a context owns no running native computation."""
        if context_id is None:
            return True
        work = self._context_native_work.get(context_id)
        if work is not None and any(not call.done() for call in work.calls):
            return False
        if not _uses_inference_service():
            return True
        # A delegated batch the service is still executing is the same native
        # computation, one process away: cancellation cannot stop it either.
        if context_id in self._abandoned_contexts:
            return False
        return all(
            stream.released for stream in self._context_remote_work.get(context_id, ())
        )

    def _remote_synthesis_let_go(
        self, context_id: str | None
    ) -> asyncio.Future[None] | None:
        """A future done once the service lets go of every batch the context holds.

        None when no delegated batch is held, or when an in-process executor
        call or an abandoned request is: nothing will ever say that one let go.
        """
        if context_id is None or not _uses_inference_service():
            return None
        if context_id in self._abandoned_contexts:
            return None
        work = self._context_native_work.get(context_id)
        if work is not None and any(not call.done() for call in work.calls):
            return None
        held = [
            stream.let_go()
            for stream in self._context_remote_work.get(context_id, ())
            if not stream.released
        ]
        if not held:
            return None
        let_go: asyncio.Future[None] = asyncio.get_running_loop().create_future()

        def all_let_go(gathered: asyncio.Future[list[None]]) -> None:
            if (
                not gathered.cancelled()
                and gathered.exception() is None
                and not let_go.done()
            ):
                let_go.set_result(None)

        asyncio.gather(*held).add_done_callback(all_let_go)
        return let_go

    def _track_remote_synthesis(self, context_id: str, stream: SynthesisStream) -> None:
        """Own one delegated request for its context until the service lets it go."""
        streams = self._context_remote_work.setdefault(context_id, set())
        streams.add(stream)

        def forget() -> None:
            if stream.abandoned:
                self._abandoned_contexts.add(context_id)
            streams.discard(stream)
            if not streams and self._context_remote_work.get(context_id) is streams:
                self._context_remote_work.pop(context_id, None)

        stream.add_release_callback(forget)

    def _report_phase(self, context_id: str, phase: _SynthesisPhase) -> None:
        """Pass what the service says of a context's request to its supervisor.

        Called by the client's reader, outside the frame path, so the push is a
        task of its own; numbered, so the supervisor keeps their order.
        """
        self._phase_sequence += 1
        reporting = asyncio.get_running_loop().create_task(
            self.push_frame(
                _SynthesisPhaseFrame(
                    context_id=context_id,
                    phase=phase,
                    sequence=self._phase_sequence,
                ),
                FrameDirection.DOWNSTREAM,
            ),
            name=f"therapy-tts-phase-{context_id}",
        )
        self._phase_pushes.add(reporting)
        reporting.add_done_callback(self._forget_phase_push)

    def _forget_phase_push(self, reporting: asyncio.Task[None]) -> None:
        self._phase_pushes.discard(reporting)
        if reporting.cancelled():
            return
        failure = reporting.exception()
        if failure is not None:
            logger.error("synthesis phase report failed", exc_info=failure)

    async def cleanup(self) -> None:
        """End any phase report still being pushed with the voice."""
        await super().cleanup()
        if self._speech is not None:
            await self._speech.aclose()
        self._first_audio_metrics.clear()
        self._first_audio_context = None
        reports = tuple(self._phase_pushes)
        for reporting in reports:
            reporting.cancel()
        await asyncio.gather(*reports, return_exceptions=True)

    def note_words_shown(self, turn_id: int | None, execution_id: str) -> None:
        """A reply's words went on screen without its voice (the text hold ran out).

        Its requests in the inference service are expedited whatever their phase
        (a hold running out mid-batch expedites the later batches), and any asked
        for it later (another attempt) say how long its words have shown: either
        way the service serves that voice first (D2 tier 0).
        """
        now = time.monotonic()
        if turn_id is not None:
            self._words_shown_at.setdefault(turn_id, now)
            self._words_shown_at.move_to_end(turn_id)
            while len(self._words_shown_at) > _MAX_SHOWN_REPLIES:
                self._words_shown_at.popitem(last=False)
        context_id = self._execution_contexts.get(execution_id)
        if context_id is None:
            return
        for stream in tuple(self._context_remote_work.get(context_id, ())):
            stream.expedite(shown_at=now)

    def _shown_at(self, context_id: str) -> float | None:
        """Since when the words of the reply this context speaks show, if they do."""
        execution_id = self._context_executions.get(context_id)
        turn_id = (
            None if execution_id is None else self._execution_turns.get(execution_id)
        )
        return None if turn_id is None else self._words_shown_at.get(turn_id)

    def _due_in_ms(self, context_id: str) -> float:
        """When a context's next request is due: now for its first, and after the
        audio it already delivered has played for a later one (D2)."""
        runway = self._context_runways.get(context_id)
        if runway is None:
            self._context_runways[context_id] = _ContextRunway()
            return 0.0
        return runway.remaining_ms(time.monotonic())

    async def _settle_remote_synthesis(self, context_id: str) -> None:
        """Cancel a context's delegated requests and learn whether any still runs."""
        if not _uses_inference_service():
            return
        streams = tuple(self._context_remote_work.get(context_id, ()))
        for stream in streams:
            await stream.aclose()
        await asyncio.gather(
            *(stream.settle(_REMOTE_CANCEL_SETTLE_S) for stream in streams)
        )

    async def _produce_native_stream(
        self,
        context_id: str,
        batches: Sequence[str],
        voice: NDArray[np.float32],
        queue: asyncio.Queue[_NativeStreamItem],
        speed: float,
    ) -> None:
        """Run Kokoro batches off-loop while retaining every executor future."""
        native = cast(_KokoroNativeEngine, self._kokoro)
        work = self._native_work(context_id)
        try:
            for phonemes in batches:
                call = asyncio.get_running_loop().run_in_executor(
                    None, _kokoro_create_audio, native, phonemes, voice, speed,
                )
                work.calls.add(call)
                call.add_done_callback(
                    lambda finished, *, owned=work: self._native_call_finished(
                        context_id, owned, finished
                    )
                )
                samples, sample_rate = await asyncio.shield(call)
                samples = _trim_native_audio(samples)
                await queue.put((samples, sample_rate))
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await queue.put(exc)

    async def _audio_frame(
        self, samples: NDArray[np.float32], sample_rate: int, context_id: str
    ) -> TTSAudioRawFrame:
        """Convert one synthesized batch into the frame this voice emits."""
        audio_int16 = (samples * 32767).astype(np.int16).tobytes()
        return await self._pcm_frame(audio_int16, sample_rate, context_id)

    async def _pcm_frame(
        self, pcm: bytes, sample_rate: int, context_id: str
    ) -> TTSAudioRawFrame:
        """Convert 16-bit mono PCM into the frame this voice emits."""
        audio_data = await self._resampler.resample(pcm, sample_rate, self.sample_rate)
        if any(audio_data):
            await self._stop_context_ttfb_metrics(context_id)
        return TTSAudioRawFrame(
            audio=audio_data,
            sample_rate=self.sample_rate,
            num_channels=1,
            context_id=context_id,
        )

    @_traced_tts
    async def run_tts(
        self, text: str, context_id: str
    ) -> AsyncGenerator[Frame | None, None]:
        """Synthesize with a service-owned producer for this context."""
        text = spoken_text(text)
        if context_id in self._speech_cutoffs or not has_spoken_words(text):
            return
        try:
            await self.start_tts_usage_metrics(text)
            voice_name = self._settings.voice
            if not isinstance(voice_name, str):
                raise ValueError("Kokoro TTS voice must be specified")
            language = self._settings.language
            if not isinstance(language, str):
                raise ValueError("Kokoro TTS language must be specified")

            speed = self._context_speeds.get(context_id)
            if speed is None:
                speed = (
                    await run_in_thread(WorkloadClass.REALTIME, self.get_synthesis_speed)
                    if self.get_synthesis_speed is not None else 1.0
                )
                self._context_speeds[context_id] = speed
            speech = self._speech
            route = self._speech_route
            permit_local = (
                self._allow_local_fallback if route is None
                else (route.provider == "kokoro" or route.allow_local_fallback)
            )
            has_speech_admission = self._speech_account is not None and any(
                policy.resolve_tts is not None or policy.admit_speech_provider is not None
                for policy in extensions.worker_policies()
            )

            async def _recheck_local_tts(current: bool) -> bool:
                if not has_speech_admission or self._speech_account is None:
                    return current
                from therapy.inference_routing import local_speech_permitted

                return await asyncio.to_thread(local_speech_permitted, self._speech_account, "tts")

            if speech is not None and speech.available:
                spoke = False
                try:
                    voice = speech.voice_for(language, self._persona)
                    _authorize_tts: Callable[[], Awaitable[None]] | None = None
                    if self._speech_account is not None and isinstance(speech, ElevenLabsProvider):
                        from therapy.inference_routing import (
                            require_credential,
                            require_route_current,
                            require_speech_admission,
                        )

                        tts_account = self._speech_account
                        tts_identity = speech.identity(route, voice)
                        tts_stamp = route.route_stamp if route is not None else ""

                        def _check_tts() -> None:
                            require_credential("tts", tts_identity.credential_ref, tts_identity.credential_generation)
                            require_speech_admission(tts_account, tts_identity)
                            require_route_current(tts_account, "tts", tts_stamp)

                        async def _authorize_tts_async() -> None:
                            await asyncio.to_thread(_check_tts)

                        _authorize_tts = _authorize_tts_async
                    from therapy.speech.providers import elevenlabs_before_request

                    with elevenlabs_before_request(_authorize_tts):
                        async with aclosing(
                            speech.synthesize_stream(
                                text, voice=voice, language=language,
                                **({"speed": speed} if speed != 1.0 else {}),
                            )
                        ) as chunks:
                            async for pcm in chunks:
                                if _authorize_tts is not None:
                                    await _authorize_tts()
                                spoke = True
                                yield await self._pcm_frame(pcm, speech.sample_rate, context_id)
                    if spoke:
                        return
                except (SpeechProviderError, InferenceRouteUnavailable) as failure:
                    if not spoke:
                        permit_local = await _recheck_local_tts(permit_local)
                    emit_event(
                        "tts.provider_fallback",
                        severity=logging.WARNING,
                        component="voice",
                        operation=speech.name,
                        outcome="truncated" if spoke else "fallback" if permit_local else "text_only",
                        error_type=failure.reason,
                        http_status=failure.status if isinstance(failure, SpeechProviderError) else None,
                    )
                    if spoke:
                        self._speech_cutoffs.add(context_id)
                        yield _SynthesisTruncatedFrame(context_id=context_id)
                        return
            permit_local = await _recheck_local_tts(permit_local)
            if not permit_local:
                self._speech_cutoffs.add(context_id)
                yield _SynthesisTruncatedFrame(context_id=context_id, text_only=True)
                return

            if _uses_inference_service():
                from therapy.inference.client import (
                    InferenceUnavailable,
                    inference_client,
                )

                # Phonemized, batched and synthesized in the inference service;
                # closing the stream early is what cancels it there.
                stream = inference_client().synthesize(
                    text,
                    language=language,
                    voice=voice_name,
                    priority="live_tts" if session_is_live() else "departing",
                    **({"speed": speed} if speed != 1.0 else {}),
                )
                stream.due_in(self._due_in_ms(context_id))
                shown_at = self._shown_at(context_id)
                if shown_at is not None:
                    stream.expedite(shown_at=shown_at)
                runway = self._context_runways[context_id]
                self._track_remote_synthesis(context_id, stream)
                last_phase: list[JobState] = []

                def on_report(phase: JobState) -> None:
                    # Any word from the service keeps the context open past
                    # pipecat's gap while the request waits there (D3a).
                    self._refresh_audio_context(context_id)
                    if last_phase != [phase]:
                        last_phase[:] = [phase]
                        self._report_phase(context_id, phase)

                stream.add_phase_callback(on_report)
                try:
                    async with aclosing(stream):
                        async for samples, sample_rate in stream:
                            runway.delivered(
                                time.monotonic(), samples.size / sample_rate
                            )
                            yield await self._audio_frame(
                                samples, sample_rate, context_id
                            )
                except InferenceUnavailable as failure:
                    if failure.outage:
                        # The service failed, not this reply: its owner tries it
                        # again once the service answers warm (D6).
                        self._report_phase(context_id, "failed")
                        yield _SynthesisOutageFrame(context_id=context_id)
                    raise
                return

            native = cast(_KokoroNativeEngine, self._kokoro)
            phonemes = espeak_copies.phonemize(native.tokenizer, text, language)
            batches = _kokoro_phoneme_batches(native, phonemes)
            voice = native.get_voice_style(voice_name)
            queue: asyncio.Queue[_NativeStreamItem] = asyncio.Queue()
            work = self._native_work(context_id)
            producer = asyncio.create_task(
                self._produce_native_stream(context_id, batches, voice, queue, speed),
                name=f"therapy-tts-native-{context_id}",
            )
            work.producers.add(producer)
            producer.add_done_callback(
                lambda finished, *, owned=work: self._native_producer_finished(
                    context_id, owned, finished, queue
                )
            )
            try:
                while True:
                    item = await queue.get()
                    if item is None:
                        break
                    if isinstance(item, Exception):
                        raise item
                    samples, sample_rate = item
                    yield await self._audio_frame(samples, sample_rate, context_id)
            finally:
                if not producer.done():
                    producer.cancel()
                with suppress(asyncio.CancelledError):
                    await producer
                self._forget_native_work_if_finished(context_id, work)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            yield _SynthesisTruncatedFrame(context_id=context_id)
            yield ErrorFrame(error=f"Synthesis failed ({type(exc).__name__})")

    async def _push_tts_frames(
        self,
        src_frame: AggregatedTextFrame,
        includes_inter_frame_spaces: bool | None = False,
        append_tts_text_to_context: bool = True,
        push_assistant_aggregation: bool | None = False,
    ) -> None:
        """Discard remaining aggregates after their response is cancelled."""
        if self._response_cancelled and not _standalone_tts.get():
            return
        await super()._push_tts_frames(
            src_frame,
            includes_inter_frame_spaces,
            append_tts_text_to_context,
            push_assistant_aggregation,
        )

    async def tts_process_generator(
        self,
        context_id: str,
        generator: AsyncGenerator[Frame | None, None],
    ) -> bool:
        """Consume stock Kokoro output in one cancellable context task."""
        if (not _is_standalone_tts(context_id)
                and context_id not in self._context_executions and self._execution_queue):
            execution = self._execution_queue.popleft()
            self._context_executions[context_id] = execution.execution_id
            self._execution_contexts[execution.execution_id] = context_id
            if execution.turn_id is not None:
                self._execution_turns[execution.execution_id] = execution.turn_id
        consumer = asyncio.create_task(
            super().tts_process_generator(context_id, generator),
            name=f"therapy-tts-context-{context_id}",
        )
        self._context_consumers[context_id] = consumer
        try:
            consumed = await consumer
            # Each `run_tts` here has appended all its frames by the time it ends,
            # audio or none, so the turn's end may close its context at once. Pipecat
            # closes it only after audio; a reply ending on a fragment with no audio,
            # or on an error, was left open to the idle timeout, the next reply's
            # voice queued behind it.
            self._is_yielding_frames_synchronously = True
            return consumed
        except asyncio.CancelledError:
            if context_id in self._cancelled_contexts:
                self._cancelled_contexts.discard(context_id)
                return False
            raise
        finally:
            if self._context_consumers.get(context_id) is consumer:
                self._context_consumers.pop(context_id, None)

    async def on_audio_context_completed(self, context_id: str) -> None:
        """Forget execution ownership after Pipecat removes its audio context."""
        self._discard_context_ttfb_metrics(context_id)
        execution_id = self._context_executions.pop(context_id, None)
        if execution_id is not None:
            self._execution_contexts.pop(execution_id, None)
            self._execution_turns.pop(execution_id, None)
        self._context_runways.pop(context_id, None)
        self._context_speeds.pop(context_id, None)
        self._speech_cutoffs.discard(context_id)
        await super().on_audio_context_completed(context_id)

    async def process_ttfa_metrics(self, frame: TTSAudioRawFrame) -> None:
        """Skip Pipecat's redundant synchronous growing-buffer TTFA scan."""
        del frame


def _bind_connection_voice(
    settings: KokoroTTSSettings, *, persona: str | None = None,
    account_id: str | None = None, route: TTSRoute | None = None,
    route_unavailable: bool = False, allow_local_fallback: bool | None = None,
) -> _SharedVoiceKokoroTTSService:
    """Bind one connection's voice: the one per-connection voice build (AC-14).

    Over the process-wide session this builds the connection's Kokoro wrapper
    (voices archive, tokenizer, espeak) and always reports it as
    ``tts.voice.load``, with its in-server duration: the request-path matcher has
    to see it to judge it, not pass because it is invisible. Timed and reported
    in the calling worker thread: a clock read across the thread hop can refuse,
    and an awaiter cancelled mid-build would report nothing.

    Delegated to the inference service, nothing is built here, so nothing is
    reported here either: the service binds each conversation's voice on its
    first reply and reports that binding as ``tts.voice.load`` itself
    (``therapy.inference.service._bind_voice``, owner ruling 2026-11-04).
    """
    if _uses_inference_service():
        return _SharedVoiceKokoroTTSService(
            settings=settings, persona=persona, account_id=account_id, route=route,
            route_unavailable=route_unavailable, allow_local_fallback=allow_local_fallback,
        )
    started = time.perf_counter()
    cpu_started = time.thread_time()
    gc_started = thread_gc_ms()
    threads_before = thread_cpu.snapshot()
    outcome = "error"
    try:
        service = _SharedVoiceKokoroTTSService(
            settings=settings, persona=persona, account_id=account_id, route=route,
            route_unavailable=route_unavailable, allow_local_fallback=allow_local_fallback,
        )
        outcome = "success"
        return service
    finally:
        emit_event(
            "tts.voice.load",
            component="voice",
            operation="connection",
            outcome=outcome,
            duration_ms=(time.perf_counter() - started) * 1000,
            cpu_ms=(time.thread_time() - cpu_started) * 1000,
            gc_ms=thread_gc_ms() - gc_started,
            cpu_by_thread=thread_cpu.top_consumers(
                threads_before, thread_cpu.snapshot()
            ),
            artifact="voices-v1.0.bin",
        )


def _kokoro_model_paths() -> tuple[Path, Path]:
    """Return the single configured model and voice artifact paths."""
    from pipecat.services.kokoro.tts import KOKORO_CACHE_DIR

    return (
        KOKORO_CACHE_DIR / "kokoro-v1.0.onnx",
        KOKORO_CACHE_DIR / "voices-v1.0.bin",
    )


def load_tts_synthesizer() -> _KokoroBatchSynthesizer:
    """Load the shared session and return its service-process batch adapter.

    The warm-up's throwaway wrapper (`prewarm_tts`) has already paid the
    per-process costs, so a conversation's first `bind` pays only its own.
    """
    prewarm_tts()
    session = _kokoro_session
    if session is None:
        raise RuntimeError("Kokoro session did not become ready")
    _, voices = _kokoro_model_paths()
    return _KokoroBatchSynthesizer(session, voices)


def set_remote_tts_warm(warm: bool) -> None:
    """Cache the TTS state learned from the inference service's hello frame."""
    global _remote_tts_warm
    _remote_tts_warm = warm


def prewarm_tts() -> None:
    """Build the voice's ONNX session once, before any connection needs it.

    Kokoro was the one model startup never warmed, and the only one built anew
    for every connection. ``onnxruntime.InferenceSession.__init__`` is a C++
    call that does not release the GIL, so for as long as it ran the event loop
    could not service an ICE, DTLS or SCTP callback and the connection being
    established at that moment stalled — measured 4274 ms between
    ``voice.negotiate`` and ``tts.load`` on an idle server, against 787 ms for
    the same construction in a process with nothing else to do.

    Warming alone would not have been enough, and warming is not what this does:
    the session built here is the session every later connection uses. A warmup
    that left the per-connection construction in place would have made
    ``/ready`` honest and changed nothing the caller waits through.
    """
    global _kokoro_session

    if _uses_inference_service():
        return

    import onnxruntime as rt
    from pipecat.services.kokoro import tts as kokoro_tts_module

    # Downloads the two files on a cold machine. Private to pipecat, and asked
    # for by name so that is visible: the alternative is letting the first
    # connection discover they are missing, which is exactly the wait this
    # function exists to remove.
    ensure_model_files = cast(
        "Callable[[Path, Path], None]",
        getattr(kokoro_tts_module, "_ensure_model_files"),  # noqa: B009
    )

    with _kokoro_session_lock:
        if _kokoro_session is not None:
            return
        model_file, voices = _kokoro_model_paths()
        ensure_model_files(model_file, voices)
        # ONNXRuntime has no process-wide thread cap: `InferenceSession` with
        # no `SessionOptions` spawns `cpu_count` intra-op threads. This session
        # is shared, but under N concurrent conversations the per-conversation
        # whisper + silero pools already fill the cores, and an uncapped Kokoro
        # adds 16 more — the event loop and ICE/SCTP callbacks lose their
        # timeslice, which is the connect-segment latency multiplier (AC-12 fix
        # 5). Silero (1) and whisper (THERAPY_WHISPER_CPU_THREADS) are already
        # bounded; bound Kokoro the same way.
        opts = rt.SessionOptions()
        opts.intra_op_num_threads = kokoro_cpu_threads()
        opts.inter_op_num_threads = 1
        _kokoro_session = rt.InferenceSession(
            str(model_file),
            providers=["CPUExecutionProvider"],
            sess_options=opts,
        )
        # One throwaway wrapper pays what each process pays only once — the
        # espeak library load, the zip filename codec import, the voices file in
        # the page cache — instead of the first caller's connect (20-150 ms
        # in-server, AC-14 2026-10-09). Connections still build their own.
        from kokoro_onnx import Kokoro

        Kokoro.from_session(_kokoro_session, str(voices))


def tts_is_warm() -> bool:
    """Whether the voice a first turn needs has been read off disk yet."""
    if _uses_inference_service():
        return _remote_tts_warm
    return _kokoro_session is not None


class _OptionalEmotionWrite(TypedDict, total=False):
    emotion_recording: EmotionRecording


@dataclass(frozen=True, slots=True)
class PersistedVoiceTurn:
    """Public identity of one voice turn after its audio is durable."""

    id: int
    session_id: str
    expects_audio: bool = True
    text: str | None = None
    language: str | None = None
    audio_claim: str | None = None
    synthesis_id: str | None = None
    client_turn_id: str | None = None
    retry_user_turn_id: int | None = None
    reply_to_voice_turn_ids: tuple[str, ...] = ()
    emotion_recording: EmotionRecording | None = None
    emotion_anchor: EmotionAnchor | None = None
    presentation_seq: int | None = None


@dataclass(frozen=True, slots=True)
class _ParkedReply:
    """A completed reply awaiting its first durable user turn."""

    expects_audio: bool


@dataclass(frozen=True, slots=True)
class SupersededReply:
    """A written reply the store found `lost`: another answer to the turn it answers is
    the stored one. Its words are dropped, never shown, spoken or put in the context,
    and its page is given the stored answer, described here, in their place."""

    turn_id: int
    session_id: str
    text: str
    language: str
    has_audio: bool
    reply_to_voice_turn_ids: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class WithdrawnReply:
    """A requested reply let go of before its record: its claim ended here, or it was
    cut off, replaced or aborted first. Its turns are owed again or answered elsewhere,
    and nothing of it is said, shown or stored (C3 R3 follow-through 5 §3)."""

    generation: int


@dataclass(frozen=True, slots=True)
class ReplyTarget:
    """What one requested reply answers: a stored user turn (`answers_turn_id`: a typed
    turn, a return's courtesy) and the claimed intakes of a voice boundary (`claims`, in
    boundary order, each with its claim token), whose newest is the turn answered when
    none is named. Registered by its request in the ledger (`_ReplyLedger`), never
    carried by a frame.
    """

    answers_turn_id: int | None = None
    claims: tuple[tuple[str, str], ...] = ()
    reconnect_token: str | None = field(default=None, compare=False, repr=False)
    reconnect_continuation: bool = field(default=False, compare=False, repr=False)

    @property
    def client_turn_ids(self) -> tuple[str, ...]:
        """The claimed intakes, in boundary order."""
        return tuple(turn for turn, _claim in self.claims)


def _holds_one_claim(claims: Sequence[tuple[str, str]]) -> bool:
    """Whether a reply's claimed intakes are all under one claim: the one its voice is
    published under, which completes them all (`MemoryStore.set_turn_audio`)."""
    return len({claim for _turn, claim in claims}) <= 1


#: The phases work in flight holds a claim through, each to its own bound: a claimed
#: recording on its way to its reply's request, a claimed recognition read for its
#: request, a request to its record, a given deadline note to its binding, a reply's
#: voice to its publication, and work its inference service failed waiting for it.
type _ClaimPhase = RecoveryPhase

#: What holds a claim, one phase at a time: a turn (its recording, recognition or
#: deferred decode), a requested reply by its generation, or a reply's voice by the
#: stored reply it speaks.
type _HoldSubject = (
    tuple[Literal["turn"], str]
    | tuple[Literal["reply"], int]
    | tuple[Literal["voice"], int]
)


@dataclass(frozen=True, slots=True)
class _ClaimHold:
    """One piece of work's hold on one claim, in one phase, until that phase's
    deadline (`renew_until`, monotonic)."""

    subject: _HoldSubject
    claim: str
    phase: _ClaimPhase
    turn_ids: tuple[str, ...]
    taken_at: float
    renew_until: float
    has_words: bool


class _ClaimHolds:
    """Every hold work in flight has on a claim, `(claim, phase, renew_until)`: the one
    input to the scheduler's renewal (C3 R3 follow-through 4 §1).

    A phase takes its hold where it starts, for its own bound (`_decode_hold_s` and
    the rest), lets go of it where it ends, and takes it again with a new deadline only
    on observed progress: its own, or that of the work it waits behind (`hold_again`).
    Each piece of work is in one phase at a time, over every claim it holds. Nothing
    renews a claim past its hold's deadline: a hold that reaches it is given back once
    (`due`), for its caller to say and end its claim if nothing else holds it. A claim
    ended here (`end`) is held no more, and never taken again. A recording out of
    STT can still hold its claim through the boundary, but cannot borrow STT time.

    Read and written from the loop and the store's threads alike, under its own lock.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._holds: dict[_HoldSubject, tuple[_ClaimHold, ...]] = {}
        #: Claims ended here: work still under one changes nothing, a hold included.
        self._ended: set[str] = set()
        self._observations: dict[tuple[str, str], RecoveryProgress] = {}
        self._reported: dict[tuple[str, str], int] = {}
        self._sequence = 0

    def _observe_progress(
        self, hold: _ClaimHold, wall_at: float, *, reply_audio: ReplyAudioProgress | None = None,
    ) -> None:
        """Keep one continuous proof per turn and claim, under the holds lock."""
        self._sequence += 1
        deadline = wall_at + (hold.renew_until - hold.taken_at)
        for turn_id in hold.turn_ids:
            key = (turn_id, hold.claim)
            prior = self._observations.get(key)
            if prior is not None and not prior.observed_at <= wall_at < prior.deadline:
                # A later observation cannot bridge time the previous phase did not cover.
                continue
            bridge = (
                None if prior is None else
                prior.observed_at if prior.bridged_since is None else prior.bridged_since
            )
            self._observations[key] = RecoveryProgress(
                turn_id, hold.claim, hold.phase, self._sequence, wall_at, deadline, bridge, reply_audio,
            )

    def hold(
        self,
        subject: _HoldSubject,
        claims: Iterable[tuple[str, str]],
        phase: _ClaimPhase,
        *,
        for_s: float,
        reply_audio: ReplyAudioProgress | None = None,
        has_words: bool = False,
    ) -> None:
        """`subject` is in `phase` from now, over these claimed turns, for `for_s`: any
        hold it had before is replaced. A claim ended here is not held again."""
        turns_by_claim: dict[str, list[str]] = {}
        for turn_id, claim in claims:
            turns_by_claim.setdefault(claim, []).append(turn_id)
        with self._lock:
            now, wall_at = time.monotonic(), _recovery_wall_time()
            current = self._holds.get(subject, ())
            expired = {
                hold.claim: hold
                for hold in current
                if hold.renew_until <= now
            }
            recorded = {hold.claim for hold in current if hold.has_words}
            holds = tuple(
                expired[claim]
                if claim in expired
                else _ClaimHold(subject, claim, phase, tuple(turn_ids), now, now + for_s,
                                has_words or claim in recorded)
                for claim, turn_ids in turns_by_claim.items()
                if claim not in self._ended
            )
            if holds:
                self._holds[subject] = holds
                for hold in holds:
                    if hold.claim not in expired:
                        self._observe_progress(hold, wall_at, reply_audio=reply_audio)
            else:
                self._holds.pop(subject, None)

    def let_go(self, subject: _HoldSubject, *, claim: str | None = None) -> None:
        """`subject`'s phase ended: it holds nothing more (under `claim` only, if named)."""
        with self._lock:
            holds = self._holds.pop(subject, ())
            kept = () if claim is None else tuple(h for h in holds if h.claim != claim)
            if kept:
                self._holds[subject] = kept

    def recording_has_words(self, client_turn_id: str, claim: str) -> None:
        """End decode-wait eligibility for this work before filing its words."""
        subject = ("turn", client_turn_id)
        with self._lock:
            if subject in self._holds:
                self._holds[subject] = tuple(
                    replace(hold, has_words=True)
                    if hold.claim == claim and hold.phase == "recording" else hold
                    for hold in self._holds[subject]
                )

    def hold_again(
        self,
        phase: _ClaimPhase,
        *,
        subjects: Collection[_HoldSubject],
        for_s: float,
        semantic_subjects: Collection[_HoldSubject] = (),
        claim: str | None = None,
        origin: tuple[_HoldSubject, str] | None = None,
        waiters: Collection[tuple[_HoldSubject, str]] = (),
    ) -> None:
        """Renew owned work and give exact, still-waiting recordings local queue time."""
        own = frozenset(subjects)
        selected = frozenset(waiters)
        progressing = own | {subject for subject, _claim in selected}
        with self._lock:
            now = time.monotonic()
            if origin is not None and not any(
                hold.claim == origin[1] and hold.phase == phase and not hold.has_words and now < hold.renew_until
                for hold in self._holds.get(origin[0], ())
            ):
                return
            wall_at = _recovery_wall_time() if semantic_subjects or own else 0.0
            for subject in progressing:
                holds = self._holds.get(subject)
                if holds is None:
                    continue
                renewed: list[_ClaimHold] = []
                semantic = subject in semantic_subjects
                for hold in holds:
                    if (
                        hold.phase == phase
                        and (claim is None or hold.claim == claim)
                        and (origin is None or subject != origin[0] or hold.claim == origin[1])
                        and (subject in own or ((subject, hold.claim) in selected and not hold.has_words))
                        and now < hold.renew_until
                    ):
                        renew_until = now + for_s
                        # Another turn's progress cannot shorten this turn's own fence.
                        if semantic or renew_until > hold.renew_until:
                            hold = replace(hold, taken_at=now, renew_until=renew_until)
                            if semantic or subject in own:
                                self._observe_progress(hold, wall_at)
                    renewed.append(hold)
                self._holds[subject] = tuple(renewed)

    def end(self, claims: Collection[str]) -> None:
        """These claims ended here: nothing holds them now, nor takes them again."""
        with self._lock:
            self._ended.update(claims)
            for key in tuple(self._observations):
                if key[1] in self._ended:
                    self._observations.pop(key)
                    self._reported.pop(key, None)
            for subject, holds in tuple(self._holds.items()):
                kept = tuple(hold for hold in holds if hold.claim not in self._ended)
                if kept:
                    self._holds[subject] = kept
                else:
                    del self._holds[subject]

    def due(self, now: float) -> tuple[tuple[str, ...], tuple[_ClaimHold, ...]]:
        """The claims to renew at `now`, and the holds that reached their deadline,
        given back once and held no more."""
        with self._lock:
            lapsed = tuple(
                hold
                for holds in self._holds.values()
                for hold in holds
                if hold.renew_until <= now
            )
            for subject, holds in tuple(self._holds.items()):
                kept = tuple(hold for hold in holds if hold.renew_until > now)
                if kept:
                    self._holds[subject] = kept
                else:
                    del self._holds[subject]
            claims = sorted(
                {hold.claim for holds in self._holds.values() for hold in holds}
            )
        return tuple(claims), lapsed

    def claims(self) -> frozenset[str]:
        """Every claim held now, deadlines unread."""
        with self._lock:
            return frozenset(
                hold.claim for holds in self._holds.values() for hold in holds
            )

    def owns_departing_work(self, now: float, *, settle_s: float) -> bool:
        """Include time to fence an expired hold, never an unbounded scheduler wait."""
        with self._lock:
            return any(
                hold.renew_until + settle_s > now
                for holds in self._holds.values()
                for hold in holds
            )

    def lost_departing_claim(self, now: float, *, settle_s: float) -> bool:
        """Detect an outstanding claim with no bounded phase left on it."""
        with self._lock:
            deadlines: dict[str, float] = {}
            for holds in self._holds.values():
                for hold in holds:
                    deadlines[hold.claim] = max(deadlines.get(hold.claim, hold.renew_until),
                                                hold.renew_until)
            return any(until + settle_s <= now for until in deadlines.values())

    def recovery_progress(self) -> tuple[RecoveryProgress, ...]:
        """Snapshot unacknowledged semantic progress, preserving the first bridge."""
        with self._lock:
            wall_at = _recovery_wall_time()
            held = {(turn_id, hold.claim) for holds in self._holds.values()
                    for hold in holds for turn_id in hold.turn_ids}
            pending: list[RecoveryProgress] = []
            for key, item in tuple(self._observations.items()):
                if key not in held:
                    if item.deadline <= wall_at:
                        del self._observations[key]
                        self._reported.pop(key, None)
                elif item.sequence > self._reported.get(key, 0):
                    pending.append(item)
            return tuple(pending)

    def acknowledge_recovery_progress(self, accepted: Collection[RecoveryProgress]) -> None:
        """Advance only for observations the store committed under the claim."""
        with self._lock:
            for item in accepted:
                key = (item.turn_id, item.claim)
                if key in self._observations and item.sequence > self._reported.get(key, 0):
                    self._reported[key] = item.sequence

    async def flush_recovery_progress(
        self,
        record: Callable[[Sequence[RecoveryProgress]], tuple[RecoveryProgress, ...]],
    ) -> None:
        """Submit a snapshot and acknowledge only its accepted receipts."""
        progress = self.recovery_progress()
        if progress:
            written = await run_in_thread(WorkloadClass.REALTIME, record, progress)
            self.acknowledge_recovery_progress(written)

    def let_go_of_all(self) -> None:
        """The pipeline is ending: its claims are released as a whole."""
        with self._lock:
            self._holds.clear()
            self._observations.clear()
            self._reported.clear()


type _DepartureSubject = tuple[str, int | str | None]
type _DepartureObservation = tuple[float, float | None]


class _DeparturePhases:
    """Bound work without a durable claim, keyed by its phase and execution."""

    def __init__(self) -> None:
        self._deadlines: dict[_DepartureSubject, float] = {}

    def waiting(
        self, now: float, phases: Mapping[_DepartureSubject, _DepartureObservation]
    ) -> bool:
        """Renew a still-live phase only from that phase's observed progress."""
        previous = self._deadlines
        self._deadlines = {}
        for subject, (allowance, progressed_at) in phases.items():
            deadline = previous.get(subject)
            if deadline is None:
                deadline = (now if progressed_at is None else progressed_at) + allowance
            elif progressed_at is not None:
                deadline = max(deadline, progressed_at + allowance)
            self._deadlines[subject] = deadline
        return any(now < deadline for deadline in self._deadlines.values())

    def expired(self, now: float) -> bool:
        """Whether a still-pending, unclaimed phase has used its allowance."""
        return any(deadline <= now for deadline in self._deadlines.values())


def _recordings_waiting_for_a_decode(
    decoding: str | None, claimed: Iterable[str], stored: Container[str]
) -> tuple[tuple[Literal["turn"], str], ...]:
    """The claimed recordings a decode's start is progress for (C3 R4 §0a): its own,
    and each still waiting for the recogniser, its words not yet stored. A recording
    whose words are stored is past every decode, on its way to its boundary, and waits
    on none of them."""
    waiting = dict.fromkeys(
        (
            *(() if decoding is None else (decoding,)),
            *(turn for turn in claimed if turn not in stored),
        )
    )
    return tuple(("turn", turn) for turn in waiting)


def _voices_waiting_behind(
    recoveries: Mapping[int, tuple[VoiceReplyRecovery, _ReplyClock]],
    stalled: Container[tuple[int, str]],
) -> tuple[_HoldSubject, ...]:
    """The reply voices a synthesis delivering audio is progress for (C3 R4 §0a):
    each still on its way to its own attempt, claimed or recorded and not started.
    One whose canonical record failed (`stalled`) is on its way nowhere: its hold
    runs to its own bound."""
    return tuple(
        ("voice", turn_id)
        for turn_id, (recovery, reply_clock) in recoveries.items()
        if reply_clock.on_its_way and (turn_id, recovery.claim_token) not in stalled
    )


@dataclass(frozen=True, slots=True)
class _EndedWork:
    """What ending claims here let go of (`_end_claims`): the claims, the turns whose
    work they ended, and the syntheses of their voices, to be cancelled on the loop."""

    claims: frozenset[str] = frozenset()
    turns: tuple[str, ...] = ()
    syntheses: tuple[str, ...] = ()


@dataclass(slots=True)
class _ReplyObligation:
    """What one requested reply owes until the store says it is settled."""

    target: ReplyTarget
    replaced_user_rows: tuple[int, ...] = ()
    admitted_overlap: tuple[int, ...] = ()
    #: Claims of a request this one replaced unfinished, to be handed over to its own
    #: claim in the store before its answer is written (one reply, one claim).
    taken_over: tuple[tuple[str, str], ...] = ()
    #: The turn this reply is the intake deadline's note to, given while the turn was
    #: still being recognized, before its own request.
    note_for: str | None = None
    #: That note was recorded, so the owner was given it: the turn's answer, which
    #: nothing that cuts its handoff off takes back.
    given: bool = False
    #: That note, once stored (with the turn's first words, in a new conversation):
    #: the answer its turn is bound to at its boundary.
    note_turn_id: int | None = None
    reconnect_dispatched: bool = False


class _ReplyLedger:
    """The one owner of every requested reply's obligations, by generation.

    A request registers what it answers and is given a generation number, all its
    frames carry of it. An obligation ends only by the store's word on it (`settle`:
    its answer committed and bound), or by being let go of (`let_go`: cut off,
    replaced, aborted, dropped or torn down), whose caller releases what it held.
    A turn's claim belongs to one obligation at a time, and each answers under at most
    one claim, checked before anything is written. A request that replaces an
    unfinished one takes its obligation over (`take_over`): one reply answers both
    (spec AC-7 ruling 2026-10-11), the replaced claims handed over to its own in the
    store. A stored reply is kept until its words reach the context: while its relay
    hands it on, then downstream of the relay, where an interruption that reached the
    relay ahead of it is the one that can cut it off (`interrupted_at_the_relay`,
    `cut_off_by`). Each obligation holds its claims in `claim_holds` for its phase: a
    request until its record, a given note until its binding, never past its deadline.
    Ownership is by claim, never by turn alone: a turn claimed again under a new token
    is no older obligation's (Fable P3-2).

    Read and written from the loop and the store's threads alike.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._generations = itertools.count(1)
        self._open: dict[int, _ReplyObligation] = {}
        #: Every hold this pipeline's work in flight has on a claim, its obligations'
        #: among them: the one input to the claims' renewal (C3 R3 follow-through 4).
        self.claim_holds = _ClaimHolds()
        #: Stored replies not yet handed on by their relay, by generation.
        self._handing_on: dict[int, int] = {}
        #: Stored replies handed on, their words not yet in the context.
        self._downstream: set[int] = set()
        #: Stored reply turn ID associated with a generation until context delivery completes.
        self._delivery_turn_by_gen: dict[int, int] = {}
        #: For each interruption past the relay, the replies on their way ahead of it.
        self._ahead_of: dict[int, frozenset[int]] = {}

    def register(self, target: ReplyTarget, *, note_for: str | None = None) -> int:
        """Register a request's obligation; its generation number."""
        if not _holds_one_claim(target.claims):
            raise ValueError("a reply holds at most one claim")
        with self._lock:
            generation = next(self._generations)
            obligation = _ReplyObligation(target, note_for=note_for)
            self._open[generation] = obligation
            self._hold(generation, obligation)
        return generation

    def extend(self, generation: int, claims: Sequence[tuple[str, str]]) -> bool:
        """The request also answers these claimed boundary intakes (one reply per
        boundary, AC-7 ruling 2026-10-11). False, nothing changed, when it is no longer
        owed or would then hold a second claim."""
        with self._lock:
            obligation = self._open.get(generation)
            if obligation is None:
                return False
            merged = (*obligation.target.claims, *claims)
            if not _holds_one_claim(merged):
                return False
            obligation.target = replace(obligation.target, claims=merged)
            # The boundary drained claimed turns into it: observed progress.
            self._hold(generation, obligation)
            return True

    def take_over(self, generation: int, replaced: int) -> _ReplyObligation | None:
        """`generation`'s request replaced `replaced`'s unfinished: its one reply answers
        what that one held as well. Claims are carried as they are when it holds none of
        its own, else handed over to its own claim before its answer is written. With
        `generation` owed nothing any more, what `replaced` held is given back, for the
        caller to release."""
        with self._lock:
            old = self._open.pop(replaced, None)
            if old is not None:
                self.claim_holds.let_go(("reply", replaced))
            new = self._open.get(generation)
            if old is None or new is None or old.target.reconnect_token is not None:
                return old
            primary = () if old.target.answers_turn_id is None else (old.target.answers_turn_id,)
            new.replaced_user_rows = tuple(dict.fromkeys((
                *new.replaced_user_rows, *old.replaced_user_rows, *old.admitted_overlap, *primary,
            )))
            if not new.target.claims and not new.taken_over:
                new.target = replace(new.target, claims=old.target.claims)
                new.taken_over = old.taken_over
            else:
                new.taken_over = (*new.taken_over, *old.target.claims, *old.taken_over)
            self._hold(generation, new)
            return None

    def retain_admitted_overlap(self, generation: int, rows: tuple[int, ...]) -> None:
        with self._lock:
            obligation = self._open.get(generation)
            if obligation is not None:
                obligation.admitted_overlap = rows

    def bind_answers_turn(self, generation: int, answers_turn_id: int) -> bool:
        """Attach a primary typed `answers_turn_id` to an existing voice obligation."""
        with self._lock:
            obligation = self._open.get(generation)
            if obligation is None:
                return False
            obligation.target = replace(
                obligation.target, answers_turn_id=answers_turn_id
            )
            self._hold(generation, obligation)
            return True

    def clear_answers_turn(self, generation: int) -> bool:
        """Remove a primary `answers_turn_id` excluded from the final provider request."""
        with self._lock:
            obligation = self._open.get(generation)
            if obligation is None:
                return False
            obligation.target = replace(obligation.target, answers_turn_id=None)
            self._hold(generation, obligation)
            return True

    def owned_user_rows(self) -> frozenset[int]:
        """User turn row IDs currently owned by any open reply generation."""
        with self._lock:
            rows: set[int] = set()
            for obligation in self._open.values():
                if obligation.target.answers_turn_id is not None:
                    rows.add(obligation.target.answers_turn_id)
                rows.update(obligation.replaced_user_rows)
                rows.update(obligation.admitted_overlap)
            return frozenset(rows)

    def prune_unseen_claims(
        self, generation: int, seen_client_ids: Container[str]
    ) -> tuple[tuple[str, str], ...]:
        """Release any primary or taken-over voice claim absent from the request context."""
        with self._lock:
            obligation = self._open.get(generation)
            if obligation is None:
                return ()
            kept_taken: list[tuple[str, str]] = []
            dropped: list[tuple[str, str]] = []
            for item in obligation.taken_over:
                if item[0] in seen_client_ids:
                    kept_taken.append(item)
                else:
                    dropped.append(item)
            if obligation.target.claims:
                kept_target: list[tuple[str, str]] = []
                for item in obligation.target.claims:
                    if item[0] in seen_client_ids:
                        kept_target.append(item)
                    else:
                        dropped.append(item)
                if len(kept_target) != len(obligation.target.claims):
                    obligation.target = replace(
                        obligation.target, claims=tuple(kept_target)
                    )
            if dropped:
                obligation.taken_over = tuple(kept_taken)
                self._hold(generation, obligation)
            return tuple(dropped)

    def dispatch_reconnect(self, generation: int) -> bool:
        """Mark the final provider handoff while this generation is still owned."""
        with self._lock:
            obligation = self._open.get(generation)
            if obligation is None:
                return False
            obligation.reconnect_dispatched = True
            return True

    def handed_over(self, generation: int, target: ReplyTarget) -> None:
        """The replaced claims taken under `generation`'s own: what it now answers."""
        with self._lock:
            obligation = self._open.get(generation)
            if obligation is not None:
                obligation.target, obligation.taken_over = target, ()
                self._hold(generation, obligation)

    def obligation(self, generation: int) -> _ReplyObligation | None:
        """What `generation` still owes, read once under the ledger's lock: a snapshot
        nothing the ledger does later changes (C3 R3 follow-through 5 §4); None once
        settled or let go of."""
        with self._lock:
            obligation = self._open.get(generation)
            return None if obligation is None else replace(obligation)

    def owner(self, client_turn_id: str, claim: str) -> int | None:
        """The open obligation that holds this turn under this claim."""
        held = (client_turn_id, claim)
        with self._lock:
            return next(
                (
                    generation
                    for generation, obligation in self._open.items()
                    if held in (*obligation.target.claims, *obligation.taken_over)
                ),
                None,
            )

    def note_for(
        self, client_turn_id: str, claim: str
    ) -> tuple[int, _ReplyObligation] | None:
        """The open intake-deadline note to this turn, under this claim: a snapshot."""
        with self._lock:
            return next(
                (
                    (generation, replace(obligation))
                    for generation, obligation in self._open.items()
                    if obligation.note_for == client_turn_id
                    and (client_turn_id, claim) in obligation.target.claims
                ),
                None,
            )

    def held_claims(self) -> tuple[tuple[str, str], ...]:
        """Every claim an open obligation holds: a request's own and those it took
        over, and a deadline note's."""
        with self._lock:
            return tuple(
                claim
                for obligation in self._open.values()
                for claim in (*obligation.target.claims, *obligation.taken_over)
            )

    def held_by_requests(self) -> tuple[tuple[str, str], ...]:
        """The claims held by open requests (deadline notes apart)."""
        with self._lock:
            return tuple(
                claim
                for obligation in self._open.values()
                if obligation.note_for is None
                for claim in (*obligation.target.claims, *obligation.taken_over)
            )

    def noted(self, generation: int, turn_id: int | None) -> None:
        """The deadline note `generation` is recorded: stored as `turn_id`, or to be
        stored with its turn's first words (None)."""
        with self._lock:
            obligation = self._open.get(generation)
            if obligation is not None:
                obligation.given = True
                if turn_id is not None:
                    obligation.note_turn_id = turn_id
                self._hold(generation, obligation)

    def settle(self, generation: int) -> _ReplyObligation | None:
        """The store settled what `generation` owed: it is owed nothing more."""
        with self._lock:
            self.claim_holds.let_go(("reply", generation))
            return self._open.pop(generation, None)

    def handing_on(self, generation: int, turn_id: int) -> None:
        """`generation`'s reply is stored, as `turn_id`, and not yet handed on."""
        with self._lock:
            self._handing_on[generation] = turn_id
            self._delivery_turn_by_gen[generation] = turn_id

    def handed_on(self, generation: int) -> None:
        """Its relay handed `generation`'s stored reply on, towards the context."""
        with self._lock:
            turn_id = self._handing_on.pop(generation, None)
            if turn_id is not None:
                self._downstream.add(turn_id)

    def reached_the_context(self, turn_id: int) -> None:
        """The stored reply's words are in the context now, or never will be."""
        with self._lock:
            self._downstream.discard(turn_id)
            for generation in [g for g, t in self._handing_on.items() if t == turn_id]:
                del self._handing_on[generation]
            for generation in [g for g, t in self._delivery_turn_by_gen.items() if t == turn_id]:
                del self._delivery_turn_by_gen[generation]

    def is_settling_or_delivering(self, generation: int) -> bool:
        """True while `generation` is unsettled in SQLite or still pending delivery to context."""
        with self._lock:
            if generation in self._open or generation in self._handing_on:
                return True
            turn_id = self._delivery_turn_by_gen.get(generation)
            return turn_id is not None and turn_id in self._downstream

    def has_pending_context_delivery(self) -> bool:
        """True while any committed reply is still handing on or travelling downstream to context."""
        with self._lock:
            return bool(self._handing_on or self._downstream)

    def interrupted_at_the_relay(self, interruption: int) -> None:
        """An interruption is past the relay: what it handed on ahead of it, or is
        handing on, can be cut off on its way."""
        with self._lock:
            self._ahead_of[interruption] = frozenset(
                {*self._downstream, *self._handing_on.values()}
            )

    def cut_off_by(
        self, interruption: int, wordless: int | None = None
    ) -> tuple[int, ...]:
        """That interruption reached the context: the replies ahead of it whose words
        never did were cut off on their way, and are let go of; so is `wordless`, a
        reply it cut off at the context before any of its words got there."""
        with self._lock:
            ahead = self._ahead_of.pop(interruption, frozenset())
            if wordless is not None:
                ahead |= {wordless}
            handing_on = set(self._handing_on.values())
            lost = tuple(
                sorted(
                    turn_id
                    for turn_id in ahead
                    if turn_id in self._downstream or turn_id in handing_on
                )
            )
            self._downstream.difference_update(lost)
            lost_set = set(lost)
            for generation in [
                g for g, t in self._delivery_turn_by_gen.items() if t in lost_set
            ]:
                del self._delivery_turn_by_gen[generation]
            return lost

    def let_go(self, generation: int) -> tuple[_ReplyObligation | None, int | None]:
        """`generation` ended short of its handoff: what it still owed, and the stored
        reply it was handing on, for its caller to release. A deadline note once given
        stays its turn's answer."""
        with self._lock:
            obligation = self._open.get(generation)
            if obligation is not None and not obligation.given:
                del self._open[generation]
                self.claim_holds.let_go(("reply", generation))
            else:
                obligation = None
            self._delivery_turn_by_gen.pop(generation, None)
            return obligation, self._handing_on.pop(generation, None)

    def forget(self, lost: Container[str]) -> None:
        """These claims ended here (`_end_claims`): an obligation held under one is owed
        nothing more here, a given note included, so its record says nothing
        (`WithdrawnReply`); one that took one over no longer answers its turns (C3 R3
        follow-through 4 §2, follow-through 5 §3). A request that answers a stored turn
        by name (a typed one) still owes that answer, the claims it inherited gone (C3
        R4 §0c). Their holds go with them; no hold left is taken again."""
        with self._lock:
            for generation, obligation in tuple(self._open.items()):
                held = (*obligation.target.claims, *obligation.taken_over)
                ended = {claim for _turn, claim in held if claim in lost}
                if not ended:
                    continue
                kept_claims = tuple(
                    item for item in obligation.target.claims if item[1] not in lost
                )
                if (
                    kept_claims != obligation.target.claims
                    and not kept_claims
                    and obligation.target.answers_turn_id is None
                ):
                    del self._open[generation]
                    self.claim_holds.let_go(("reply", generation))
                    continue
                obligation.target = replace(obligation.target, claims=kept_claims)
                obligation.taken_over = tuple(
                    item for item in obligation.taken_over if item[1] not in lost
                )
                for claim in ended:
                    self.claim_holds.let_go(("reply", generation), claim=claim)

    def let_go_of_all(self) -> None:
        """The pipeline is ending: its claims are released as a whole."""
        with self._lock:
            self._open.clear()
            self._handing_on.clear()
            self._downstream.clear()
            self._ahead_of.clear()
            self.claim_holds.let_go_of_all()

    def _hold(self, generation: int, obligation: _ReplyObligation) -> None:
        """Hold what `generation` owes for its phase, from now: its request until its
        record (`_REQUEST_HOLD_S`), a given note until its binding, which its turn's
        decode reaches (`_decode_hold_s`). Under the ledger's lock."""
        given = obligation.given
        self.claim_holds.hold(
            ("reply", generation),
            (*obligation.target.claims, *obligation.taken_over),
            "note" if given else "request",
            for_s=_decode_hold_s() if given else _REQUEST_HOLD_S,
        )


class _DecisionLock(Protocol):
    """The context-manager surface of the session reconciliation lock."""

    def __enter__(self) -> object: ...

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
        /,
    ) -> object: ...


def _current_claims(
    ledger: _ReplyLedger,
    claims: Iterable[tuple[str, str]],
    claim_is_current: Callable[[str, str], bool],
) -> tuple[tuple[str, str], ...]:
    """The claimed turns still this pipeline's and no other obligation's."""
    return tuple(
        held
        for held in claims
        if claim_is_current(*held) and ledger.owner(*held) is None
    )


def _register_current_reply(
    ledger: _ReplyLedger,
    decision_lock: _DecisionLock,
    target: ReplyTarget,
    claim_is_current: Callable[[str, str], bool],
    has_unclaimed_turns: bool = False,
) -> int | None:
    """A boundary's request, registered for what it still holds (C3 R4 §0b): its last
    current-claim check and its registration are one step under the lock that ending a
    claim takes (`_let_go_under_the_lock`), so no claim ends between them. None, nothing
    registered, when every claim it was drained under has ended, it answers no stored
    turn by name, and it drained no current unclaimed turn: its boundary is withdrawn.
    Blocking."""
    with decision_lock:
        current = _current_claims(ledger, target.claims, claim_is_current)
        if (
            target.claims
            and not current
            and target.answers_turn_id is None
            and not has_unclaimed_turns
        ):
            return None
        return ledger.register(replace(target, claims=current))


def _extend_current_reply(
    ledger: _ReplyLedger,
    decision_lock: _DecisionLock,
    generation: int,
    claims: Sequence[tuple[str, str]],
    claim_is_current: Callable[[str, str], bool],
) -> tuple[tuple[str, str], ...]:
    """The carried request also answers what of `claims` is still held, decided as
    `_register_current_reply` decides; the current claims it cannot take (a second
    claim, or the request no longer owed), to be owed again. Blocking."""
    with decision_lock:
        current = _current_claims(ledger, claims, claim_is_current)
        if not current or ledger.extend(generation, current):
            return ()
        return current


def _reply_generation(frame: Frame) -> int | None:
    """The generation a request, or a response frame of the reply it asked for, is of."""
    return _metadata_int(frame, _REPLY_GENERATION)


def _answered_turn(frame: Frame) -> int | None:
    """The stored user turn an unregistered request answers (`_ANSWERED_TURN`)."""
    return _metadata_int(frame, _ANSWERED_TURN)


def _metadata_int(frame: Frame, key: str) -> int | None:
    value = frame.metadata.get(key)
    return value if isinstance(value, int) and not isinstance(value, bool) else None


@dataclass(frozen=True, slots=True)
class _RecognizedRecoveryInput:
    target: DialogueRow
    rebuilt_from: frozenset[int]
    shared_history: tuple[DialogueRow, ...]
    memory_note: LLMContextMessage | None


#: Heard less than this, a reply the owner talked over was not heard at all; less than
#: the next, it had barely begun.
_BARGE_IN_UNHEARD_MS: Final = 500
_BARGE_IN_BARELY_HEARD_MS: Final = 2000
#: The most of one reply the page's count of it is believed for.
_BARGE_IN_HEARD_MAX_MS: Final = 600_000
#: Taken off the bot's own time speaking, for the playout behind it, when the page
#: gave no count.
_BARGE_IN_PLAYOUT_LAG_MS: Final = 300
#: About two and a half words a second.
_BARGE_IN_MS_PER_WORD: Final = 400
#: How many barge-ins wait, at most, for the request that answers them.
_BARGE_INS_KEPT: Final = 16
_UNHEARD_CUT_OFF_NOTE: Final = (
    "[Your previous reply was cut off before the user heard it because they kept "
    "talking. Answer both their previous message and this one together as one "
    "cohesive reply.]"
)
_BARELY_HEARD_CUT_OFF_NOTE: Final = (
    "[Your reply above was cut off right as it started because the user kept "
    "talking. Answer both their previous message and this one together without "
    "repeating what they already heard.]"
)


@dataclass(frozen=True, slots=True)
class _BargedInReply:
    """A stored reply the owner talked over, and how much of it they heard."""

    assistant_turn_id: int
    words: str
    heard_ms: int


@dataclass
class _BargeInInterruptionFrame(InterruptionFrame):
    """The owner went on speaking over these stored replies being voiced: their voice
    stops at once, and they are settled as words, never voiced again."""

    replies: frozenset[int] = frozenset()


def _wire_heard_ms(value: object) -> int | None:
    """How long the page says the reply played before the owner spoke, if it said."""
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        return None
    heard = min(int(value), _BARGE_IN_HEARD_MAX_MS)
    return heard if heard > 0 else None


def _barge_in_heard_ms(wire: object, *, speaking_since: float | None, now: float) -> int:
    """How long the owner heard the reply: the page's count, else the bot's own time
    speaking less the playout behind it, else none."""
    heard = _wire_heard_ms(wire)
    if heard is not None:
        return heard
    if speaking_since is None:
        return 0
    spoken_ms = int((now - speaking_since) * 1000) - _BARGE_IN_PLAYOUT_LAG_MS
    return min(max(0, spoken_ms), _BARGE_IN_HEARD_MAX_MS)


def _spoken_prefix(words: str, heard_ms: int) -> str:
    """The whole words of `words` spoken in `heard_ms`, at least the first."""
    said = words.split()
    return " ".join(said[: min(max(1, heard_ms // _BARGE_IN_MS_PER_WORD), len(said))])


def _project_barge_in(
    context: DialogueContext, reply: _BargedInReply, *, include_note: bool = True
) -> None:
    """Tell this request how much it heard of a reply the owner talked over: unheard,
    it is left out; barely begun or heard in part, only what was heard stays. The
    stored reply and the shared context keep it whole."""
    row = reply.assistant_turn_id
    if not context.holds(row):
        return
    anchor = context.next_row(row, "user")
    if reply.heard_ms < _BARGE_IN_UNHEARD_MS:
        context.omit_rows(frozenset({row}))
        note = _UNHEARD_CUT_OFF_NOTE
    elif reply.heard_ms < _BARGE_IN_BARELY_HEARD_MS:
        prefix = _spoken_prefix(reply.words, reply.heard_ms)
        context.replace_words(row, f"{prefix} [cut off as user kept talking]")
        note = _BARELY_HEARD_CUT_OFF_NOTE
    else:
        prefix = _spoken_prefix(reply.words, reply.heard_ms)
        context.replace_words(row, f"{prefix} [interrupted by user]")
        return
    if include_note and anchor is not None:
        context.note_before(anchor, {"role": "system", "content": note})


class _BargeIns:
    """Replies the owner talked over, each waiting for the request that answers the
    turn they talked over it with; forgotten if that turn comes to nothing.

    Once projected onto a request, the cut-off/unheard state is also retained for
    later requests in the same connection so an unheard reply never resurrects
    verbatim on the next turn.
    """

    def __init__(self) -> None:
        self._waiting: dict[str, tuple[_BargedInReply, ...]] = {}
        self._projected: dict[int, _BargedInReply] = {}

    def note(self, turn_id: str, replies: tuple[_BargedInReply, ...]) -> None:
        self._waiting[turn_id] = (*self._waiting.pop(turn_id, ()), *replies)
        while len(self._waiting) > _BARGE_INS_KEPT:
            del self._waiting[next(iter(self._waiting))]

    def take(self, turn_ids: Iterable[object]) -> tuple[_BargedInReply, ...]:
        taken = tuple(
            reply
            for turn_id in turn_ids
            if isinstance(turn_id, str)
            for reply in self._waiting.pop(turn_id, ())
        )
        for reply in taken:
            self._projected[reply.assistant_turn_id] = reply
            while len(self._projected) > _BARGE_INS_KEPT:
                del self._projected[next(iter(self._projected))]
        return taken

    def remembered(self) -> tuple[_BargedInReply, ...]:
        return tuple(self._projected.values())

    def forget(self, turn_id: str) -> None:
        self._waiting.pop(turn_id, None)

    def clear(self) -> None:
        self._waiting.clear()
        self._projected.clear()


@dataclass(frozen=True, slots=True)
class _VoiceReplyTurn:
    row: int
    client_turn_id: str | None
    text: str
    language: str | None
    presentation_seq: int | None = None


@dataclass
class _HeldTypedEntry:
    """One persisted typed turn waiting in the shared voice-transcription hold batch."""

    turn_id: int
    text: str
    label: str
    reply_lang: str
    pseq: int
    accepted_at: float
    dispatch_done: threading.Event
    row_stored: threading.Event
    queued: bool = False
    waiting_sent: bool = False
    waiting_cleared: bool = False


#: Bounded server-side hold for typed Q2 waiting on an earlier pending/transcribing V1.
_TYPED_VOICE_HOLD_DEADLINE_S: float = 8.0
_UNANSWERED_EPOCH: Final = 10**18
_ANSWERED_TURN_ORDER: Final = "therapy.answered_turn_order"
_TYPED_COVERED_TURNS: Final = "therapy.typed_covered_turns"
_VOICE_STILL_TRANSCRIBING: Final = "therapy.voice_still_transcribing"
_LATE_VOICE_TURN: Final = "therapy.late_voice_turn"
_VOICE_STILL_TRANSCRIBING_NOTE: Final = (
    "[An earlier voice message from the user is still being transcribed and is not yet "
    "available. Answer what they just typed without guessing what the voice message says "
    "or claiming they did not send one.]"
)
_LATE_VOICE_TRANSCRIBED_NOTE: Final = (
    "[This voice message was sent earlier and just finished transcribing. Answer it "
    "naturally in context of the conversation above.]"
)


def _causal_turn_orders(turns: Sequence[RowDict]) -> dict[int, tuple[int, int, int, int]]:
    """Order turns in O(N log N) preserving causal reply order, co-covered groups, and late-voice separation."""
    from bisect import bisect_right

    reply_for_user: dict[int, int] = {}
    min_user_by_reply: dict[int, int] = {}
    user_pseq: dict[int, int] = {}
    user_ids: list[int] = []
    legacy_assistants: list[int] = []
    max_asst_id = 0
    for turn in turns:
        tid = turn.get("id")
        if not isinstance(tid, int):
            continue
        raw_pseq = turn.get("presentation_seq")
        pseq = raw_pseq if isinstance(raw_pseq, int) else tid
        if turn.get("role") == "assistant":
            if tid > max_asst_id:
                max_asst_id = tid
            answered = turn.get("answers_turn_id")
            if isinstance(answered, int):
                reply_for_user[answered] = tid
            else:
                legacy_assistants.append(tid)
        elif turn.get("role") == "user":
            user_ids.append(tid)
            user_pseq[tid] = pseq
            covered = turn.get("covered_by_reply")
            if isinstance(covered, int):
                reply_for_user[tid] = covered
    legacy_assistants.sort()
    user_ids.sort()
    for user_id, reply_id in reply_for_user.items():
        if user_id < reply_id:
            prev_min = min_user_by_reply.get(reply_id)
            if prev_min is None or user_id < prev_min:
                min_user_by_reply[reply_id] = user_id
    # O(N) inversion detection: track the two highest presentation_seq values
    # seen so far from distinct reply groups. Any reply group containing a late
    # member shares its reply_id anchor so its members sort together by pseq.
    late_replies: set[int] = set()
    max1_pseq, max1_reply = -1, None
    max2_pseq, max2_reply = -1, None
    for uid in user_ids:
        my_pseq = user_pseq[uid]
        my_reply = reply_for_user.get(uid)
        if my_reply is not None and uid < my_reply:
            earlier_max = (
                max1_pseq
                if max1_reply is not None and max1_reply != my_reply
                else (
                    max2_pseq
                    if max2_reply is not None and max2_reply != my_reply
                    else -1
                )
            )
            if earlier_max > my_pseq:
                late_replies.add(my_reply)
            if my_pseq > max1_pseq:
                if my_reply != max1_reply:
                    max2_pseq, max2_reply = max1_pseq, max1_reply
                max1_pseq, max1_reply = my_pseq, my_reply
            elif my_reply != max1_reply and my_pseq > max2_pseq:
                max2_pseq, max2_reply = my_pseq, my_reply
    unanswered_ids = [
        uid
        for uid in user_ids
        if uid not in reply_for_user
        and bisect_right(legacy_assistants, uid) == len(legacy_assistants)
    ]
    unanswered_anchor = (
        max(max_asst_id + 1, min(unanswered_ids))
        if unanswered_ids
        else max_asst_id + 1
    )
    orders: dict[int, tuple[int, int, int, int]] = {}
    for turn in turns:
        tid = turn.get("id")
        if not isinstance(tid, int):
            continue
        raw_pseq = turn.get("presentation_seq")
        pseq = raw_pseq if isinstance(raw_pseq, int) else tid
        if turn.get("role") == "assistant":
            orders[tid] = (tid, 1, pseq, tid)
        else:
            reply_id = reply_for_user.get(tid)
            if reply_id is not None:
                if tid > reply_id:
                    # Recognized after its deadline note: keep right after the note, before newer turns.
                    orders[tid] = (reply_id, 2, pseq, tid)
                elif reply_id in late_replies:
                    # Reply group with a late voice member shares the reply's anchor and orders by pseq.
                    orders[tid] = (reply_id, 0, pseq, tid)
                else:
                    anchor = min_user_by_reply.get(reply_id, tid)
                    orders[tid] = (anchor, 0, pseq, tid)
            else:
                leg_idx = bisect_right(legacy_assistants, tid)
                if leg_idx < len(legacy_assistants):
                    orders[tid] = (legacy_assistants[leg_idx], 0, pseq, tid)
                else:
                    orders[tid] = (unanswered_anchor, 0, pseq, tid)
    return orders


@dataclass
class _ReplyRequestFrame(LLMContextFrame, UninterruptibleFrame):
    """A reply's request on its way to the dispatch barrier, which an interruption
    must not drop: once registered, its obligation is the barrier's to begin or let go
    of. The barrier hands the provider an ordinary request (`_provider_request`), which
    an interruption cuts as it cuts any generation."""

    history_through_row: int | None = None
    history_through_order: tuple[int, ...] | None = None
    covered_turn_ids: tuple[int, ...] = ()
    recognized_input: _RecognizedRecoveryInput | None = None
    history_excluding_rows: frozenset[int] = frozenset()
    emotion_anchors: tuple[EmotionAnchor, ...] = ()
    #: Replies the owner talked over with the turns this request answers.
    barged_in: tuple[_BargedInReply, ...] = ()
    voice_turns: tuple[_VoiceReplyTurn, ...] = ()
    voice_language_base: ReplyLanguageBaseline | None = None
    voice_reply_language: str | None = None


class _ReconnectCourtesyRequestFrame(_ReplyRequestFrame):
    """An old stored question may yield to work admitted since grace fired."""


def _reply_request(frame: LLMContextFrame, generation: int | None) -> LLMContextFrame:
    """`frame` as a request that reaches the barrier whatever cuts in, of `generation`."""
    request = (
        frame
        if isinstance(frame, _ReplyRequestFrame)
        else _ReplyRequestFrame(context=frame.context)
    )
    if request is not frame:
        request.metadata.update(frame.metadata)
    if generation is not None:
        request.metadata[_REPLY_GENERATION] = generation
    return request


def _provider_request(
    frame: LLMContextFrame,
    *,
    prior_barged_in: tuple[_BargedInReply, ...] = (),
) -> LLMContextFrame:
    """The provider's own copy of a request: ordinary, so an interruption cuts it."""
    if not isinstance(frame, _ReplyRequestFrame):
        return frame
    if (recovery := frame.recognized_input) is not None:
        # Reconciliation has finished. Keep the note and selected words together,
        # after any eligible history that landed while the request was queued.
        if recovery.memory_note is not None:
            frame.context.add_message(recovery.memory_note)
        frame.context.add_message(
            {"role": "user", "content": recovery.target.words}
        )
    if frame.history_excluding_rows and isinstance(frame.context, DialogueContext):
        frame.context.omit_rows(frame.history_excluding_rows)
    if isinstance(frame.context, DialogueContext):
        current_barge_ids = {reply.assistant_turn_id for reply in frame.barged_in}
        for reply in frame.barged_in:
            _project_barge_in(frame.context, reply, include_note=True)
        for prior in prior_barged_in:
            if prior.assistant_turn_id not in current_barge_ids:
                _project_barge_in(frame.context, prior, include_note=False)
        if recovery is None:
            if frame.metadata.get(_VOICE_STILL_TRANSCRIBING):
                answered_row = _answered_turn(frame)
                if answered_row is not None and frame.context.holds(answered_row):
                    frame.context.note_before(
                        answered_row,
                        {"role": "system", "content": _VOICE_STILL_TRANSCRIBING_NOTE},
                    )
            if frame.metadata.get(_LATE_VOICE_TURN) and frame.voice_turns:
                earliest_voice = min(turn.row for turn in frame.voice_turns)
                if frame.context.holds(earliest_voice):
                    frame.context.note_before(
                        earliest_voice,
                        {"role": "system", "content": _LATE_VOICE_TRANSCRIBED_NOTE},
                    )
            if frame.voice_turns:
                first_row: int | None = min(turn.row for turn in frame.voice_turns)
            else:
                candidates = [
                    r
                    for r in (
                        *frame.covered_turn_ids,
                        _answered_turn(frame),
                        frame.history_through_row,
                    )
                    if r is not None
                ]
                first_row = min(candidates) if candidates else None
            if first_row is not None and frame.context.holds(first_row):
                frame.context.reposition_before(first_row, _is_memory_note)
    request = LLMContextFrame(context=frame.context)
    request.metadata.update(frame.metadata)
    user_turn = recovery.target.id if recovery is not None else _answered_turn(frame) or frame.history_through_row
    if user_turn is not None:
        request.metadata.setdefault(_POLICY_USER_TURN, user_turn)
    return request


class _PendingClaimOptions(TypedDict, total=False):
    """What the scheduler asks of a pending-recording claim beyond its session."""

    capture_generation: bool
    allow_behind_claims: Mapping[str, str]


#: A finished reply let go of by the floor's hold: recorded as it is, never held again.
_FLOOR_LET_GO: Final = "therapy.floor_let_go"
#: A typed message's request, which takes a held reply over once it reaches the barrier.
_TYPED_REQUEST: Final = "therapy.typed_request"
#: How many requests' snapshots are kept for a reply that may be held.
_FLOOR_SNAPSHOTS: Final = 8


def _snapshot_request(frame: _ReplyRequestFrame) -> _ReplyRequestFrame:
    """A request as it reached the dispatch barrier, its own context copied: what it
    takes to ask for the same reply again, notes included, untouched by its dispatch."""
    context = (
        DialogueContext(frame.context)
        if isinstance(frame.context, DialogueContext)
        else LLMContext(messages=deepcopy(frame.context.get_messages()))
    )
    snapshot = replace(frame, context=context)
    snapshot.metadata.update(frame.metadata)
    return snapshot


@dataclass(frozen=True, slots=True)
class _StagedReply:
    """A reply's finished words, held short of their record."""

    start: LLMFullResponseStartFrame | None
    text: str
    end: LLMFullResponseEndFrame


@dataclass(slots=True)
class _HeldReply:
    generation: int
    request: _ReplyRequestFrame | None
    staged: _StagedReply | None = None


class FloorHoldPark:
    """A reply not yet recorded, held while the owner holds the floor: at most one,
    its generation still owed and its claims held, with what answers it alone if
    nothing comes of what they go on to say. A request after it takes it over, and
    one reply answers both."""

    def __init__(self, *, now: Callable[[], float] = time.monotonic) -> None:
        self._now = now
        self._snapshots: dict[int, _ReplyRequestFrame] = {}
        self._held: _HeldReply | None = None
        #: The owner went on speaking: a held reply's words are withdrawn.
        self.continuing = False
        self._chain_started: float | None = None
        self._pieces = 0

    @property
    def held(self) -> _HeldReply | None:
        return self._held

    def remember(self, generation: int, frame: _ReplyRequestFrame) -> None:
        self._snapshots[generation] = _snapshot_request(frame)
        for old in sorted(self._snapshots)[:-_FLOOR_SNAPSHOTS]:
            del self._snapshots[old]

    def snapshot(self, generation: int) -> _ReplyRequestFrame | None:
        return self._snapshots.get(generation)

    def amend(self, generation: int, frame: _ReplyRequestFrame) -> None:
        """`generation`'s request changed before it was asked (`_carry_the_held_notes`)."""
        self.remember(generation, frame)
        if self._held is not None and self._held.generation == generation:
            self._held.request = self._snapshots[generation]

    def chain_expired(self) -> bool:
        """The chain has waited as long as one may: its reply goes ahead."""
        return (
            self._chain_started is not None
            and self._now() - self._chain_started >= FLOOR_HOLD_CHAIN_CAP_S
        )

    def may_hold(self, generation: int) -> bool:
        """Whether `generation` may be held: the one held, or one more in the chain."""
        if self._held is not None and self._held.generation == generation:
            return True
        return not self.chain_expired() and self._pieces < FLOOR_HOLD_CHAIN_CAP_PIECES

    def hold(self, generation: int, staged: _StagedReply | None = None) -> _HeldReply:
        """Hold `generation`, its finished words too if `staged`."""
        if self._held is None or self._held.generation != generation:
            self._pieces += 1
            self._held = _HeldReply(generation, self._snapshots.get(generation))
        if self._chain_started is None:
            self._chain_started = self._now()
        if staged is not None and not self.continuing:
            self._held.staged = staged
        return self._held

    def go_on(self) -> None:
        """The owner is going on: the held reply keeps its place, not its words."""
        if self._held is not None:
            self.continuing = True
            self._held.staged = None

    def take(self) -> _HeldReply | None:
        """The held reply, held no more: taken over, or let go to answer alone."""
        held, self._held = self._held, None
        self.continuing = False
        return held

    def chain_ended(self) -> None:
        """A reply was recorded, or nothing waits: the next hold starts a new chain."""
        if self._held is None:
            self._chain_started = None
            self._pieces = 0

    def clear(self) -> None:
        self._held = None
        self._snapshots.clear()
        self.continuing = False
        self._chain_started = None
        self._pieces = 0


@dataclass
class _WithdrawnFloorReplyFrame(ControlFrame):
    """A held reply's words, not yet finished, are no longer the relay's to keep."""


type RecordedReply = (
    PersistedVoiceTurn | _ParkedReply | SupersededReply | WithdrawnReply | None
)


@dataclass
class _SynthesisExecutionFrame(ControlFrame):
    """Bind one canonical reply to the TTS execution that speaks it."""

    turn_id: int | None
    claim_token: str | None
    execution_id: str
    live_owner_id: str | None = None
    client_turn_id: str | None = None


def _report_assistant_turn_ids(
    execution: _SynthesisExecutionFrame | None,
    fallback: Collection[int],
) -> tuple[int, ...]:
    """Name the canonical reply carried by a finished synthesis execution."""
    if execution is not None and execution.turn_id is not None:
        return (execution.turn_id,)
    return tuple(sorted(fallback))


@dataclass
class _CancelSynthesisFrame(SystemFrame):
    """Cancel one wedged TTS execution without interrupting the upstream LLM.

    The voice answers on the frame: ``synthesis_released`` as of the cancel's
    acknowledgement, ``synthesis_delegated`` when its synthesis runs in the
    inference service, and, for delegated batches still executing then,
    ``synthesis_let_go``, done once the inference service lets them all go.
    """

    execution_id: str
    synthesis_released: bool = False
    synthesis_delegated: bool = False
    synthesis_let_go: asyncio.Future[None] | None = None


#: What a TTS context's request is, as its supervisor hears it: the service's
#: own job state, or `failed` when the service failed it as a whole (D6).
type _SynthesisPhase = JobState | Literal["failed"]


@dataclass
class _SynthesisOutageFrame(ControlFrame):
    """A context's request ended because the inference service failed (D6).

    Queued through the context, so it reaches the archiver ahead of the context's
    stop: for a claimed reply the audio the context buffered is not the reply, its
    retry is.
    """

    context_id: str


@dataclass
class _SynthesisTruncatedFrame(ControlFrame):
    """The provider cut off this context before all the words were voiced."""

    context_id: str
    text_only: bool = False


@dataclass
class _SynthesisPhaseFrame(SystemFrame):
    """What the inference service says of the request a TTS context waits on.

    A system frame, pushed beside the context's audio rather than through it,
    so it can overtake its context's `TTSStartedFrame` and audio: the
    supervisor holds it until the context starts and applies phases in the
    order the voice numbered them (``sequence``).
    """

    context_id: str
    phase: _SynthesisPhase
    sequence: int


@runtime_checkable
class _ExpeditesShownReplies(Protocol):
    """A voice told when a reply's words go on screen without it (D2 tier 0)."""

    def note_words_shown(self, turn_id: int | None, execution_id: str) -> None: ...


def _words_shown_by(
    voice: FrameProcessor,
) -> Callable[[int | None, str], None] | None:
    """What the archiver tells when a reply's words show without its voice.

    The voice itself, when it is one that can have that reply's waiting
    synthesis expedited (D2 tier 0); nothing otherwise.
    """
    return voice.note_words_shown if isinstance(voice, _ExpeditesShownReplies) else None


@runtime_checkable
class _ReportsSynthesisPhases(Protocol):
    """A voice whose replies report their requests' service state."""

    @property
    def reports_synthesis_phases(self) -> bool: ...


@dataclass(slots=True)
class _ReplyClock:
    """One reply attempt's quiet budget, spent only while its synthesis runs.

    Started at the attempt's `TTSStartedFrame`. Queued or held in the inference
    service it pauses; running resumes it, crediting the pause; delivered audio
    renews it. Order-independent: audio arriving during a pause renews it from
    then, so neither a phase overtaking audio nor audio overtaking a phase
    spends a pause or invents budget. ``outer_bound_s`` limits the time since
    the attempt last made progress (its start or its latest audio) whatever its
    state, so a hold cannot last for ever and a long reply is never cut; None
    keeps the quiet-only clock.

    An attempt the inference service failed as a whole (``fail``) spends
    nothing more and expires only once ``retry_now`` says the service is back,
    or, with ``service_stayed_down``, that it was not by its warm-up horizon: the
    reply's voice then fails for good (D6). One whose reply's handoff was cut off before
    its synthesis could start (``lost``) is expired already.

    One dispatched and not started yet (``pending``) has no start to run from:
    its quiet is the time since work ahead of it in its pipeline was last seen
    (``renew``: synthesis progressing, a reply being written or handed on), so
    one queued behind a speaking reply waits rather than fails; its
    `TTSStartedFrame` replaces it with a started clock.
    """

    progressed_at: float
    quiet_since: float
    outer_bound_s: float | None
    paused_at: float | None = None
    waited_s: float = 0.0
    failed_at: float | None = None
    retry_due: bool = False
    service_stayed_down: bool = False
    lost: bool = False
    unstarted: bool = False
    behind_decode: _DecodeBlockers | _DecodeDependency | None = None

    @classmethod
    def started(cls, now: float, *, outer_bound_s: float | None) -> _ReplyClock:
        return cls(progressed_at=now, quiet_since=now, outer_bound_s=outer_bound_s)

    @classmethod
    def pending(
        cls, now: float, *, behind_decode: _DecodeBlockers | _DecodeDependency | None = None
    ) -> _ReplyClock:
        """An attempt dispatched whose synthesis has not started (B1)."""
        return cls(
            progressed_at=now,
            quiet_since=now,
            outer_bound_s=None,
            unstarted=True,
            behind_decode=behind_decode,
        )

    @property
    def on_its_way(self) -> bool:
        """Dispatched, not started, and not cut off on its way."""
        return self.unstarted and not self.lost

    @classmethod
    def cut_off(cls, now: float) -> _ReplyClock:
        """An attempt whose voice never started: its reply was never handed on."""
        return cls(
            progressed_at=now,
            quiet_since=now,
            outer_bound_s=None,
            lost=True,
            unstarted=True,
        )

    def pause(self, now: float) -> None:
        if self.paused_at is None:
            self.paused_at = now

    def resume(self, now: float) -> None:
        """Run again, crediting the pause."""
        if self.paused_at is not None:
            paused_for = now - self.paused_at
            self.quiet_since += paused_for
            self.waited_s += paused_for
            self.paused_at = None

    def renew(self, now: float) -> None:
        """Delivered audio: the quiet budget and the outer bound start again."""
        if self.paused_at is not None:
            self.waited_s += now - self.paused_at
            self.paused_at = now
        self.quiet_since = now
        self.progressed_at = now

    def quiet_s(self, now: float) -> float:
        """The budget spent: time running without delivering audio."""
        return (now if self.paused_at is None else self.paused_at) - self.quiet_since

    def waited_total_s(self, now: float) -> float:
        """Time queued or held in the service, a pause under way included."""
        pausing = 0.0 if self.paused_at is None else now - self.paused_at
        return self.waited_s + pausing

    def fail(self, now: float) -> None:
        """Its service failed it: stand still until `retry_now`."""
        if self.failed_at is None:
            self.pause(now)
            self.failed_at = now

    def retry_now(self) -> None:
        """The wait for the service is over: expire, to be tried again."""
        self.retry_due = True

    def bind_decode(self, blockers: _DecodeBlockers, now: float, *, quiet_limit_s: float) -> bool:
        """Bind the retry's final STT ingress snapshot; return whether its hold grows."""
        if not self.on_its_way:
            return False
        pending = self._waiting_for_decode(now)
        previous = self.behind_decode
        if pending and previous is not None:
            blockers = blockers.including(previous)
        else:
            admitted_at = blockers.admitted_at
            if admitted_at is not None and admitted_at - self.quiet_since >= quiet_limit_s:
                return False
        self.behind_decode = blockers
        return previous is None or blockers.deadline_at > previous.deadline_at

    def crossed_stt(self, now: float) -> None:
        """End ordered decode credit at the latest proven crossing."""
        self._waiting_for_decode(now, crossed_stt=True)

    def _waiting_for_decode(self, now: float, *, crossed_stt: bool = False) -> bool:
        dependency = self.behind_decode
        if dependency is None:
            return False
        ready_at = dependency.ready_at(now)
        if ready_at is None and not crossed_stt:
            return True
        if ready_at is None:
            ready_at = now
        admitted_at = dependency.admitted_at
        started = self.quiet_since if admitted_at is None else max(self.quiet_since, admitted_at)
        self.quiet_since += max(0.0, ready_at - started)
        self.behind_decode = None
        return False

    def expired(self, now: float, *, quiet_limit_s: float) -> bool:
        if self.lost:
            return True
        if self.failed_at is not None:
            return self.retry_due
        if self._waiting_for_decode(now):
            return False
        if (
            self.outer_bound_s is not None
            and now - self.progressed_at >= self.outer_bound_s
        ):
            return True
        return self.paused_at is None and now - self.quiet_since >= quiet_limit_s


@dataclass
class _CanonicalReplyStartFrame(
    LLMFullResponseStartFrame,
    UninterruptibleFrame,
):
    """Start a recovery response that interruptions must not split."""

    recovery: VoiceReplyRecovery


@dataclass
class _CanonicalReplyTextFrame(LLMTextFrame, UninterruptibleFrame):
    """Carry canonical reply text with its immutable persistence identity."""

    recovery: VoiceReplyRecovery


@dataclass
class _CanonicalReplyEndFrame(
    LLMFullResponseEndFrame,
    UninterruptibleFrame,
):
    """Close the same canonical recovery response that was started."""

    recovery: VoiceReplyRecovery


def _canonical_reply_response_frames(
    recovery: VoiceReplyRecovery,
) -> tuple[
    LLMFullResponseStartFrame,
    LLMTextFrame,
    LLMFullResponseEndFrame,
]:
    """Build one response whose frames carry its canonical recovery identity."""
    return (
        _CanonicalReplyStartFrame(recovery=recovery),
        _CanonicalReplyTextFrame(text=recovery.text, recovery=recovery),
        _CanonicalReplyEndFrame(recovery=recovery),
    )


def _canonical_reply_recovery(frame: Frame) -> VoiceReplyRecovery | None:
    """Read a validated canonical recovery identity from a response frame."""
    if isinstance(
        frame,
        (_CanonicalReplyStartFrame, _CanonicalReplyTextFrame, _CanonicalReplyEndFrame),
    ):
        return frame.recovery
    return None


def _stored_reply_id(frame: Frame) -> int | None:
    """The stored reply a response frame carries the words of: a re-voice's, or the
    one the relay named on it once it was stored."""
    recovery = _canonical_reply_recovery(frame)
    if recovery is not None:
        return recovery.assistant_turn_id
    turn_id = frame.metadata.get(_STORED_REPLY)
    return (
        turn_id if isinstance(turn_id, int) and not isinstance(turn_id, bool) else None
    )


def _joins_the_context(frame: TextFrame) -> bool:
    """Whether the assistant aggregator takes these words into the context."""
    return (
        not isinstance(
            frame, (TranscriptionFrame, InterimTranscriptionFrame, TranslationFrame)
        )
        and frame.append_to_context
        and bool(frame.text)
    )


class _LLMAssistantAggregatorInitializer(Protocol):
    """Typed boundary for Pipecat's partially typed assistant aggregator constructor."""

    def __call__(
        self,
        aggregator: LLMAssistantAggregator,
        context: LLMContext,
        *,
        _paired_user_aggregator: LLMUserAggregator,
    ) -> None: ...


class _CanonicalReplyAwareAssistantAggregator(LLMAssistantAggregator):
    """The context's assistant half, which takes in no reply it already holds, and
    records which stored replies' words it took in (`replies`).

    A stored reply voiced again from the store (`_canonical_reply_response_frames`)
    flows down as any reply does, and its words would be appended a second time to a
    context that already held them, rehydrated, reconciled or read as a claimed input
    (Sol fe26980 #3). TTS carries the response's own start and end frames around its
    words, so between them nothing joins the context for a reply in
    `holds_canonical_reply`, which `record_assistant` fills and this empties.

    Precondition, enforced here: its replies come from a relay that holds each reply
    whole until it is stored (`BotTextRelay.holds_whole_replies`). Only then is the set
    filled before a re-voice's start frame arrives; a streamed opening passes ahead of
    its record, and its words would join the context a second time.

    Each stored reply's words, named by its response frames (`_stored_reply_id`), are
    settled here when that response ends, is interrupted or cut: taken in, the reply is
    held; none taken in, it is no longer coming. A reply muted as already held stays so.
    Each settled reply is told (`reached`), and each interruption that got here, last in
    the pipeline, by its identity (`interruption_passed`): what was on its way ahead of
    it and never got here was cut off, and so was a reply it settled here before any of
    its words did, which is told with it rather than as reached.
    """

    def __init__(
        self,
        context: LLMContext,
        paired: LLMUserAggregator,
        *,
        holds_canonical_reply: MutableSet[int],
        replies_from: BotTextRelay,
        replies: _RepliesInContext,
        reached: Callable[[int], None] | None = None,
        interruption_passed: Callable[[int, int | None], None] | None = None,
    ) -> None:
        if not replies_from.holds_whole_replies:
            raise ValueError(
                "the canonical reply guard needs whole, unstreamed replies"
            )
        initializer: object = vars(LLMAssistantAggregator).get("__init__")
        if not callable(initializer):
            raise TypeError("Pipecat assistant aggregator constructor is not callable")
        cast(_LLMAssistantAggregatorInitializer, initializer)(
            self, context, _paired_user_aggregator=paired
        )
        self._holds_canonical_reply = holds_canonical_reply
        self._muted = False
        self._replies = replies
        self._reached = reached
        self._interruption_passed = interruption_passed
        #: The stored reply whose words are being taken in, and whether any were.
        self._reply: int | None = None
        self._reply_words = False
        self._ending_reply: ContextVar[int | None] = ContextVar("stored_assistant_ending", default=None)

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        if isinstance(frame, LLMFullResponseStartFrame):
            self._settle(None)
            self._reply = _stored_reply_id(frame)
            if isinstance(frame, _CanonicalReplyStartFrame):
                turn_id = frame.recovery.assistant_turn_id
                self._muted = turn_id in self._holds_canonical_reply
                self._holds_canonical_reply.discard(turn_id)
        elif isinstance(frame, TextFrame):
            if self._muted:
                return
            self._reply_words = self._reply_words or _joins_the_context(frame)
        ending = self._ending_reply.set(_stored_reply_id(frame))
        try:
            await super().process_frame(frame, direction)
        finally:
            self._ending_reply.reset(ending)
        if isinstance(frame, LLMFullResponseEndFrame):
            turn_id = _stored_reply_id(frame)
            if turn_id is not None and frame.metadata.get(_PARTIAL_DEADLINE) is True:
                self._replies.omit(turn_id)
            self._settle(turn_id)
        elif isinstance(frame, InterruptionFrame):
            cut_off = self._settle(None, interrupted=True)
            if self._interruption_passed is not None:
                self._interruption_passed(id(frame), cut_off)
        elif isinstance(frame, (CancelFrame, EndFrame)):
            self._settle(None)

    async def push_aggregation(self) -> str:
        if isinstance(self._context, DialogueContext):
            with self._context.identify_next_addition(self._ending_reply.get() or self._reply):
                return await super().push_aggregation()
        return await super().push_aggregation()

    def _settle(self, ended: int | None, *, interrupted: bool = False) -> int | None:
        """The reply being taken in is over here: its words are in the context now,
        or never will be. One an interruption settles before any of its words got
        here was cut off on its way, not reached: it is returned, to be told so."""
        turn_id = self._reply if ended is None else ended
        cut_off = interrupted and not self._muted and not self._reply_words
        if turn_id is not None and not self._muted:
            if self._reply_words:
                self._replies.entered(turn_id)
            else:
                self._replies.never_entered(turn_id)
        if turn_id is not None and self._reached is not None and not cut_off:
            self._reached(turn_id)
        self._reply, self._reply_words, self._muted = None, False, False
        return turn_id if cut_off else None


def _note_archive_fallback(client_turn_id: str, cause: str) -> None:
    """A claimed recording is archived from what STT was fed, not as captured."""
    emit_event(
        "voice.archive_fallback",
        severity=logging.WARNING,
        component="voice",
        operation="archive",
        outcome="stt_audio",
        cause=cause,
        turn_id=client_turn_id,
    )


def _captured_recording(store: MemoryStore, client_turn_id: str, claim: str) -> bytes | None:
    """The claimed intake's PCM as captured, or None to archive what STT was fed."""
    intake = store.voice_intake(client_turn_id)
    if intake is None or intake.claim_token != claim:
        _note_archive_fallback(client_turn_id, "claim_mismatch")
        return None
    if not intake.pcm:
        _note_archive_fallback(client_turn_id, "no_pcm")
        return None
    return intake.pcm


@dataclass(frozen=True, slots=True)
class DrainedTurn:
    """One finished user turn drained from the buffer.

    ``had_rejection`` is set when some VAD segment's decode was dropped whole by
    the plausibility filter (a quiet opening Whisper judged all-implausible), so
    the assembler knows to re-decode the concatenated audio and recover the words
    the per-segment pass lost — the owner's "last few words".
    """

    text: str
    language: str
    audio: bytes
    had_rejection: bool
    client_turn_id: str | None
    #: The claim its fragments were filed under: the work they came of (C3 R3
    #: follow-through 5 §1). None for a turn nothing claimed.
    claim_token: str | None = None
    #: Whether a named turn took unnamed (live-microphone) fragments with it.
    unnamed_audio: bool = False
    stt_quality: TranscriptQuality = "unknown"
    recognizer: str | None = None


class UserTurnBuffer:
    """The fragments of one spoken message, held until the turn ends.

    VAD splits a paused utterance into segments; STT decodes each into its own
    ``TranscriptionFrame`` and the user aggregator rejoins them for the LLM only.
    This holds the same fragments — text and language from ``TurnRelay`` (which
    sees every transcript, in test mode too), audio from ``run_stt`` (only the
    real STT has the raw bytes) — so ``UserTurnAssembler`` can show and store the
    whole message as one turn instead of one per fragment, which is why the owner
    saw a single message arrive as several pieces.

    Both fills and the drain run on the pipeline's event loop, so no lock is
    needed. The two accumulators are independent: the assembler joins all the
    text and concatenates all the audio of the turn, so a fragment's text and
    audio need not be paired.
    """

    def __init__(
        self, *, on_english_recording: Callable[[str, str, bytes, int], None] | None = None,
    ) -> None:
        self.on_english_recording = on_english_recording
        self._texts: list[tuple[str, str, str | None, TranscriptQuality, str | None]] = []
        self._audio: list[tuple[bytes, str | None]] = []
        self._rejected: list[str | None] = []
        self._client_turn_id: str | None = None
        #: The claim each named turn's fragments are filed under, where it has one.
        self._claims: dict[str, str] = {}

    def file_under(self, client_turn_id: str | None, claim_token: str | None) -> None:
        """This turn's fragments are of the work under `claim_token`, from now: any an
        older claim of it left are dropped, never joined to the newer's (C3 R3
        follow-through 5 §1). Nothing changes for an unnamed or unclaimed one."""
        if client_turn_id is None or claim_token is None:
            return
        filed = self._claims.get(client_turn_id)
        if filed is not None and filed != claim_token:
            self._forget(lambda turn_id: turn_id == client_turn_id)
        self._claims[client_turn_id] = claim_token

    def align_client_turn(self, client_turn_id: str | None) -> None:
        """Name the turn whose ordered boundary just arrived.

        This is the id a fragment gets when nothing named one for it — the live
        microphone path, where there is no client turn — and it is how a turn
        that produced no words at all still has something to be refused by name.
        A fragment that carries its own id keeps it: the boundary marker
        overtakes the words it ends, so by the time one turn's transcript
        arrives this may already name the next one.
        """
        self._client_turn_id = client_turn_id

    def abandon_client_turn(self) -> None:
        """Drop a stranded replay id when a fresh spoken turn begins."""
        self._client_turn_id = None

    def forget_turn(self, client_turn_id: str) -> None:
        """Drop everything held for one recording, to be heard again whole (D6).

        Its fragments, rejections and bare name alike: no boundary may store or
        refuse a recording whose decode is to run again from its intake.
        """
        self._forget(lambda turn_id: turn_id == client_turn_id)
        self._claims.pop(client_turn_id, None)
        if self._client_turn_id == client_turn_id:
            self._client_turn_id = None

    @property
    def client_turn_id(self) -> str | None:
        """Which client turn the fragments being collected belong to, if known.

        Read by the recogniser so a decode can say whose recording it is
        working on. `None` where nothing has bound one yet, which is honest
        rather than absent: an utterance really can reach the recogniser before
        anything has said which message it belongs to.
        """
        return self._client_turn_id

    def add_text(
        self, text: str, language: str, client_turn_id: str | None = None, *,
        quality: TranscriptQuality = "unknown",
        recognizer: str | None = None,
    ) -> None:
        """Hold one fragment's words, for the turn the recogniser decoded them for.

        `None` is the live microphone, where there is no client turn — the same
        meaning it has everywhere else here, and the reason it is the default
        rather than a required argument.
        """
        if text:
            self._texts.append((text, language, client_turn_id, quality, recognizer))

    def has_named_turn_words(self) -> bool:
        """Whether a released turn's words are already in hand.

        A fragment's words are filed under the turn the recogniser decoded them
        for. Live-microphone speech carries no client turn (``None`` on both the
        frame and the call here); only a held, release-replayed turn names its
        fragments, because the recogniser reads the recording's own id out of
        this buffer. So words held under a name are the trace of a turn that is
        complete input — the owner let go, and the decode came back — even when
        the boundary that would have drained it was preempted. The assembler
        consults this on teardown: a turn that complete is owed its durable
        write, while a turn still only half-collected is dropped as partial.
        """
        return any(turn_id is not None for _, _, turn_id, _, _ in self._texts)

    def add_audio(self, audio: bytes, client_turn_id: str | None = None) -> None:
        if audio:
            self._audio.append((audio, client_turn_id))

    def note_rejection(self, client_turn_id: str | None = None) -> None:
        """A VAD segment decoded all-implausible and was dropped whole.

        Its words are missing from the per-segment text; the whole-turn audio is
        still buffered, so the assembler re-decodes the turn to recover them.
        """
        if client_turn_id not in self._rejected:
            self._rejected.append(client_turn_id)

    def rejected_recording(self, client_turn_id: str | None) -> _RejectedRecording | None:
        if client_turn_id is not None and client_turn_id in self._rejected:
            return client_turn_id, self._claims.get(client_turn_id)
        return None

    def recording_of(self, client_turn_id: str | None) -> _RecordingIdentity | None:
        """A held turn to drain by name, words or none: the aggregator opens no
        boundary for a turn whose decode came back with nothing."""
        if client_turn_id is None:
            return None
        return client_turn_id, self._claims.get(client_turn_id)

    def _pending_turns(self, *, bare_name: bool = True) -> list[str | None]:
        """Every turn with something held for it, oldest first.

        Order is first appearance, which is the order the recordings arrived in
        and therefore the order they are owed answers in.

        Unnamed fragments do not get a turn of their own while a named one is
        waiting. A held turn's opening fragments really can be decoded before
        anything has said which message they belong to — VAD splits a long
        message and the boundary marker only arrives behind the last of it — and
        giving those their own turn would break one message into two, which is
        the defect this buffer exists to prevent. They belong to the oldest turn
        pending, because they were decoded before it was named.

        `bare_name` decides whether a turn that is only a name — held for by
        nothing at all — counts as pending. It always sorts last, behind every
        turn that has something in it.
        """
        named: list[str | None] = []
        for _, _, turn_id, _, _ in self._texts:
            if turn_id is not None and turn_id not in named:
                named.append(turn_id)
        for _, turn_id in self._audio:
            if turn_id is not None and turn_id not in named:
                named.append(turn_id)
        for turn_id in self._rejected:
            if turn_id is not None and turn_id not in named:
                named.append(turn_id)
        if (
            bare_name
            and self._client_turn_id is not None
            and self._client_turn_id not in named
        ):
            # Held for nothing at all: a recording the recogniser made no
            # fragment of. It still has an owner waiting to hear that it landed,
            # so it drains as an empty turn rather than not at all.
            named.append(self._client_turn_id)
        if named:
            return named
        if self._texts or self._audio or self._rejected:
            return [None]
        return []

    def drain(
        self, *, bare_name: bool = True, recovery: _RejectedRecording | None = None,
        recordings: Container[_RecordingIdentity] | None = None,
    ) -> DrainedTurn | None:
        """The oldest finished turn, or None when nothing is left to keep.

        One buffer holds whatever is in flight, and more than one turn can be —
        two utterances a third of a second apart are ordinary, and the recogniser
        finishes the first of them after the second has already begun. So this
        drains **one** turn per call, oldest first, and the assembler calls it
        until it is empty. Draining everything at once was the defect: the
        fragments of two recordings became one turn under one of the two ids,
        and the other recording was never answered at all.

        The language is the last fragment's (a mid-turn switch lands the tag where
        the user ended up), or the default when no fragment carried text. Returns
        None only when the turn is empty AND nothing was dropped AND nobody is
        holding it — a turn of pure silence from an open microphone persists and
        shows nothing. A turn whose content was dropped by the plausibility filter
        still drains, so the assembler can recover it from the buffered audio.

        A turn somebody let go of a button for is never nothing, however, even
        when the recogniser made nothing of it. Their client is still holding a
        copy of the recording and waiting to be told it landed, and dropping the
        turn here skipped the one path that tells them — so the owner got eight
        seconds of silence and a backstop instead of "I could not make that out".

        `bare_name=False` withholds exactly that empty turn, for a caller that
        has already answered one and would otherwise refuse the name of a
        recording still being decoded. Nothing is discarded when it is withheld:
        the buffer keeps the name for the boundary it belongs to.
        """
        pending = self._pending_turns(bare_name=bare_name)
        for position, client_turn_id in enumerate(pending):
            if recordings is not None and (
                client_turn_id is None or (client_turn_id, self._claims.get(client_turn_id)) not in recordings
            ):
                continue
            if recovery is not None and self.recording_of(client_turn_id) != recovery:
                continue
            owns = self._owner_test(client_turn_id, oldest=position == 0)
            texts: list[tuple[str, str, TranscriptQuality, str | None]] = [
                (text, language, quality, recognizer)
                for text, language, turn_id, quality, recognizer in self._texts
                if owns(turn_id)
            ]
            joined = " ".join(text for text, _, _, _ in texts).strip()
            had_rejection = any(owns(turn_id) for turn_id in self._rejected)
            if not joined and not had_rejection and client_turn_id is None:
                # Pure silence from an open microphone, belonging to no message.
                # Dropped and stepped past rather than returned as the end of the
                # drain, because a real turn may be queued behind it.
                self._forget(owns)
                continue
            language = texts[-1][1] if texts else DEFAULT_LANGUAGE
            audio = b"".join(chunk for chunk, turn_id in self._audio if owns(turn_id))
            unnamed_audio = client_turn_id is not None and any(
                turn_id is None and owns(turn_id) for _, turn_id in self._audio
            )
            self._forget(owns)
            if self._client_turn_id == client_turn_id:
                self._client_turn_id = None
            return DrainedTurn(
                text=joined,
                language=language,
                audio=audio,
                had_rejection=had_rejection,
                client_turn_id=client_turn_id,
                claim_token=(
                    None
                    if client_turn_id is None
                    else self._claims.pop(client_turn_id, None)
                ),
                unnamed_audio=unnamed_audio,
                stt_quality=joined_transcript_quality([quality for _, _, quality, _ in texts]),
                recognizer=texts[-1][3] if texts else None,
            )
        if bare_name and recovery is None and recordings is None:
            # Everything pending was read, so whatever is left is residue. With a
            # name withheld there is no such conclusion to draw: the buffer is
            # not empty, it is holding that name for its own boundary.
            self.clear()
        return None

    @staticmethod
    def _owner_test(
        client_turn_id: str | None, *, oldest: bool
    ) -> Callable[[str | None], bool]:
        """Which fragments this turn takes with it when it drains."""

        def owns(turn_id: str | None) -> bool:
            return turn_id == client_turn_id or (oldest and turn_id is None)

        return owns

    def _forget(self, owns: Callable[[str | None], bool]) -> None:
        """Drop one turn's fragments, leaving anything held for the others."""
        self._texts = [item for item in self._texts if not owns(item[2])]
        self._audio = [item for item in self._audio if not owns(item[1])]
        self._rejected = [item for item in self._rejected if not owns(item)]

    def clear(self) -> None:
        self._texts = []
        self._audio = []
        self._rejected = []
        self._client_turn_id = None
        self._claims = {}


class _NoRequest(Enum):
    """A reply boundary that asks the model nothing: every turn it drained was work
    under a claim that ended here, owed again or answered elsewhere (C3 R3
    follow-through 5 §3)."""

    WITHDRAWN = "withdrawn"


def _withdraw_all_stale_claims(
    *,
    had_claims: bool,
    kept: Collection[tuple[str, str]],
    carried: int | None,
    answers_turn_id: int | None = None,
    has_unclaimed_turns: bool = False,
) -> Literal[_NoRequest.WITHDRAWN] | None:
    """Withdraw a new boundary after every claim it began with stopped being current."""
    if (
        carried is None
        and answers_turn_id is None
        and not has_unclaimed_turns
        and had_claims
        and not kept
    ):
        return _NoRequest.WITHDRAWN
    return None


#: What a reply boundary's request is: of a generation, of none, or withdrawn.
type _BoundaryRequest = int | Literal[_NoRequest.WITHDRAWN] | None


class _WholeTurnRecovery(Enum):
    FAILED = "failed"
    WITHDRAWN = "withdrawn"


class UserTurnAssembler(FrameProcessor):
    """One spoken message → one shown transcript and one stored turn.

    Sits just after the user aggregator, so the ``LLMContextFrame`` that marks
    the turn finalized (every fragment aggregated, the safety-net window closed)
    reaches it only after ``TurnRelay`` and ``run_stt`` have filled the buffer.
    On that frame it drains the buffer, sends the client a single user
    transcript, and persists a single voice turn — replacing the per-fragment
    transcript ``TurnRelay`` used to send and the per-segment turn ``run_stt``
    used to record.

    A teardown mid-turn (Cancel/End) drops the partial buffer rather than
    persisting or showing half a message.
    """

    def __init__(
        self,
        buffer: UserTurnBuffer,
        persist: Callable[[bytes, str, str], PersistedVoiceTurn | None] | None = None,
        redecode: Callable[[DrainedTurn], Awaitable[DecodedUtterance | _WholeTurnRecovery]] | None = None,
        on_persisted: Callable[[str | None, str | None], Frame | None] | None = None,
        persist_client_turn: (
            Callable[
                [bytes, str, str, str | None, str | None], PersistedVoiceTurn | None
            ]
            | None
        ) = None,
        *,
        on_recognized: Callable[[str | None, str | None], None] | None = None,
        on_low_confidence: Callable[[str, str | None, str], Awaitable[None]] | None = None,
        on_unheard: (
            Callable[[str | None, str | None], Frame | None | Awaitable[Frame | None]]
            | None
        ) = None,
        on_failed: (
            Callable[[str | None, str | None], Frame | None | Awaitable[Frame | None]]
            | None
        ) = None,
        on_reply_boundary: (
            Callable[
                [Sequence[str], int | None, int | None, Mapping[str, str | None]],
                Awaitable[_BoundaryRequest],
            ]
            | None
        ) = None,
        pc_id: str = "",
        clock: TurnClock | None = None,
        emotion: EmotionReadings | None = None,
        emotion_notes: Callable[[], bool] | None = None,
        captured_audio: Callable[[str, str], bytes | None] | None = None,
        absorb_held_typed: Callable[[int, int], Awaitable[list[_HeldTypedEntry]]] | None = None,
        on_covered_turns: Callable[[int, tuple[int, ...]], None] | None = None,
    ) -> None:
        _initialize_frame_processor(self)
        self._turn_clock = clock or TurnClock()
        #: The claimed recording as captured, which is what is archived; None keeps
        #: the audio STT was fed (warm-up silence and pre-roll included).
        self._captured_audio = captured_audio
        self._absorb_held_typed = absorb_held_typed
        self._on_covered_turns = on_covered_turns
        #: Voice-tone readings, one context line per message; None while switched off.
        self._emotion = emotion
        #: Whether a reading may reach the reply as a note; it is claimed and
        #: stored either way. Asked per reply, since the style can change mid-call.
        self._emotion_notes = emotion_notes or (lambda: True)
        #: The conversation these words were spoken in, carried out with them.
        #: A decode can finish after the owner has given up and started again,
        #: and what they said back there must not open the conversation they
        #: are looking at now.
        self._pc_id = pc_id
        if persist is None and persist_client_turn is None:
            raise ValueError("a turn persistence callback is required")
        self._buffer = buffer
        self._persist = persist
        self._persist_client_turn = persist_client_turn
        self._on_recognized = on_recognized
        self._on_low_confidence = on_low_confidence
        # Whole-turn re-decode, used only to recover a dropped quiet fragment;
        # None in test mode (the passthrough STT has no model). See `_flush`.
        self._redecode = redecode
        # Called once the turn is durably stored, to confirm it to the client:
        # the ack is emitted here, at the durable boundary, not when the turn's
        # frames were merely queued — a queued turn a disconnect discards before
        # it is stored must not have told the client it was safe to let go.
        self._on_persisted = on_persisted
        # Called when the whole turn arrived but STT found no words: I am still
        # holding its copy until I hear it landed, and silence is an answer I am
        # owed rather than a reason to keep holding raw audio.
        self._on_unheard = on_unheard
        self._on_failed = on_failed
        # Groups every named turn drained by one context boundary, so deadline
        # ownership is transferred without leaking a timestamp to another request,
        # and registers what the request at that boundary answers: its generation.
        self._on_reply_boundary = on_reply_boundary
        #: One boundary at a time: an interruption cuts a boundary's frame off while
        #: its shielded work runs on, and the next boundary waits for it.
        self._boundaries = asyncio.Lock()
        #: This boundary's drained turns already answered by their deadline note.
        self._answered_by_their_notes: set[str] = set()

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if (
            isinstance(frame, LLMContextFrame)
            and direction == FrameDirection.DOWNSTREAM
        ):
            # Whole or not at all: turns drained at a boundary are owed its request,
            # so an interruption meeting the boundary half way cuts it off nowhere.
            await asyncio.shield(self._request_at_the_boundary(frame, direction))
            return
        elif isinstance(frame, (CancelFrame, EndFrame)):
            if self._buffer.has_named_turn_words():
                await self._flush([], None)
            self._buffer.clear()
        await self.push_frame(frame, direction)

    def answered_by_their_notes(self, turn_ids: Iterable[str]) -> None:
        """Record drained turns of the current boundary that their deadline note answered."""
        self._answered_by_their_notes.update(turn_ids)

    async def _request_at_the_boundary(
        self, frame: LLMContextFrame, direction: FrameDirection
    ) -> None:
        """Drain the boundary and send on its request, of the generation that answers
        what it drained as well as anything the request names itself: registered here,
        where nothing can flush it any more, when it was sent naming its turn only. A
        boundary whose turns were all work under claims that ended here asks nothing."""
        if isinstance(frame, _ReplyRequestFrame):
            # A request prepared before the assembler already owns its input.
            # Pending recordings still belong to their own assembler boundaries.
            await self.push_frame(frame, direction)
            return
        async with self._boundaries:
            drained: list[str] = []
            typed_row = _answered_turn(frame)
            speech = isinstance(
                frame, (_NamedVoiceContextFrame, _UnnamedVoiceContextFrame, _RejectedTurnContextFrame)
            )
            shared = frame.context
            projected = DialogueContext(shared)
            committed: list[tuple[str | None, str | None, PersistedVoiceTurn]] = []
            self._answered_by_their_notes.clear()
            generation = await self._flush(
                drained, _reply_generation(frame), typed_row,
                recovery=frame.recording if isinstance(frame, _RejectedTurnContextFrame) else None,
                recordings=frame.recordings if isinstance(frame, _NamedVoiceContextFrame) else None,
                committed=committed,
            )
            through = typed_row
            boundary_orders: list[tuple[int, ...]] = []
            raw_initial_typed_order = frame.metadata.get(_ANSWERED_TURN_ORDER)
            if typed_row is not None and isinstance(raw_initial_typed_order, tuple):
                boundary_orders.append(cast(tuple[int, ...], raw_initial_typed_order))
            shared_max_asst = (
                shared.max_assistant_row() if isinstance(shared, DialogueContext) else 0
            )
            committed_min_id = min(
                (t.id for _, _, t in committed),
                default=typed_row if typed_row is not None else shared_max_asst + 1,
            )
            boundary_epoch = max(
                shared_max_asst + 1,
                min(committed_min_id, typed_row) if typed_row is not None else committed_min_id,
            )
            for client_turn_id, _, turn in committed:
                assert turn.text is not None
                turn_pseq = (
                    turn.presentation_seq
                    if turn.presentation_seq is not None
                    else turn.id
                )
                turn_order = (boundary_epoch, 0, turn_pseq, turn.id)
                if isinstance(shared, DialogueContext):
                    shared.install_words(turn.id, "user", turn.text, order_key=turn_order)
                else:
                    shared.add_message({"role": "user", "content": turn.text})
                if (
                    typed_row is not None
                    and turn.id > typed_row
                    and client_turn_id in self._answered_by_their_notes
                ):
                    # Recognized after the typed turn was stored but already answered
                    # by its note: the typed turn stays the one this request answers.
                    projected.install_words_before(
                        typed_row, turn.id, "user", turn.text
                    )
                else:
                    projected.install_words(
                        turn.id, "user", turn.text, order_key=turn_order
                    )
                boundary_orders.append(turn_order)
                through = turn.id if through is None else max(through, turn.id)
            if generation is _NoRequest.WITHDRAWN or (speech and through is None):
                return
            absorbed_typed: list[_HeldTypedEntry] = []
            if (
                typed_row is None
                and committed
                and isinstance(generation, int)
                and self._absorb_held_typed is not None
            ):
                min_voice_pseq = min(
                    (
                        turn.presentation_seq
                        if turn.presentation_seq is not None
                        else turn.id
                    )
                    for _, _, turn in committed
                )
                absorbed_typed = await self._absorb_held_typed(
                    generation, min_voice_pseq
                )
                if absorbed_typed:
                    abs_epoch = max(
                        shared_max_asst + 1,
                        min(boundary_epoch, *(item.turn_id for item in absorbed_typed)),
                    )
                    if abs_epoch != boundary_epoch:
                        rekeyed = {
                            t.id: (
                                abs_epoch,
                                0,
                                t.presentation_seq if t.presentation_seq is not None else t.id,
                                t.id,
                            )
                            for _, _, t in committed
                        }
                        if isinstance(shared, DialogueContext):
                            shared.refresh_orders(rekeyed)
                        projected.refresh_orders(rekeyed)
                        boundary_orders = list(rekeyed.values())
                    for item in absorbed_typed:
                        item_order = (abs_epoch, 0, item.pseq, item.turn_id)
                        if isinstance(shared, DialogueContext):
                            shared.install_words(
                                item.turn_id, "user", item.text, order_key=item_order
                            )
                        else:
                            shared.add_message({"role": "user", "content": item.text})
                        projected.install_words(
                            item.turn_id, "user", item.text, order_key=item_order
                        )
                        boundary_orders.append(item_order)
                        through = (
                            item.turn_id
                            if through is None
                            else max(through, item.turn_id)
                        )
                    primary_typed = absorbed_typed[-1]
                    typed_row = primary_typed.turn_id
                    frame.metadata[_ANSWERED_TURN] = primary_typed.turn_id
                    frame.metadata[_ANSWERED_TURN_ORDER] = (
                        abs_epoch,
                        0,
                        primary_typed.pseq,
                        primary_typed.turn_id,
                    )
            emotion_anchors: list[EmotionAnchor] = []
            through_order = max(boundary_orders) if boundary_orders else None
            if through is not None:
                projected.restrict(through, through_order=through_order)
                frame.context = projected
                if self._emotion is not None:
                    from therapy.perception.ser_adapter import context_line

                    for _, _, turn in committed:
                        recording, anchor = turn.emotion_recording, turn.emotion_anchor
                        if recording is None:
                            continue
                        if anchor is not None and (
                            anchor.recording != recording or anchor.turn_id != turn.id
                            or anchor.session_id != turn.session_id
                            or not projected.matches_words(turn.id, "user", anchor.words)
                        ):
                            anchor = None
                        reading = self._emotion.at_boundary(recording, anchor)
                        if (
                            anchor is not None and reading.status == "ok"
                            and self._emotion_notes()
                            and projected.note_before(
                                turn.id, {"role": "system", "content": context_line(reading)},
                            )
                        ):
                            emotion_anchors.append(anchor)
            frame.metadata.setdefault("therapy.client_turn_ids", tuple(drained))
            if speech and not drained:
                frame.metadata[_REPLY_CAPTURE_MODE] = "hands_free"
            request = _reply_request(frame, generation)
            if isinstance(request, _ReplyRequestFrame):
                request.history_through_row = through
                request.history_through_order = through_order
                request.emotion_anchors = tuple(emotion_anchors)
                raw_typed_covered = frame.metadata.pop(_TYPED_COVERED_TURNS, ())
                extra_typed_covered = tuple(
                    r for r in cast(tuple[object, ...], raw_typed_covered) if isinstance(r, int)
                )
                absorbed_covered = tuple(item.turn_id for item in absorbed_typed[:-1])
                request.covered_turn_ids = tuple(
                    dict.fromkeys(
                        (
                            *(turn.id for _, claim, turn in committed if claim is None),
                            *extra_typed_covered,
                            *absorbed_covered,
                        )
                    )
                )
                if (
                    isinstance(generation, int)
                    and request.covered_turn_ids
                    and self._on_covered_turns is not None
                ):
                    self._on_covered_turns(generation, request.covered_turn_ids)
                if typed_row is None or absorbed_typed:
                    request.voice_turns = tuple(
                        _VoiceReplyTurn(
                            turn.id,
                            client_turn_id,
                            turn.text,
                            turn.language,
                            turn.presentation_seq,
                        )
                        for client_turn_id, _, turn in committed
                        if turn.text is not None and client_turn_id not in self._answered_by_their_notes
                    )
            await self.push_frame(request, direction)

    async def _flush(
        self,
        drained: list[str],
        carried: int | None,
        answers_turn_id: int | None = None,
        *,
        recovery: _RejectedRecording | None = None,
        recordings: Container[_RecordingIdentity] | None = None,
        committed: list[tuple[str | None, str | None, PersistedVoiceTurn]] | None = None,
    ) -> _BoundaryRequest:
        """Drain the turn at its boundary into `drained`, say what the drain cost, and
        return the generation of the request at this boundary: `carried`, the one it
        was sent as, else one registered for what it drained and the turn it names;
        withdrawn when all it drained was work under claims that ended here.

        This whole method sits between the turn boundary and the request the
        model is finally asked, so every path out of it is time the owner spent
        waiting — including the two that do nothing. A stage reported only when
        there was work to do would leave the cheap paths looking, on a
        dashboard, exactly like a stage that never fired.
        """
        outcome: StageOutcome = "success"
        #: The claim each drained turn's words were filed under (C3 R3 follow-through
        #: 5 §1): what the request at this boundary may answer it under.
        claims: dict[str, str | None] = {}
        try:
            # Until the buffer is empty, not once: the aggregator finalises
            # whatever it has collected, and when two recordings arrive close
            # together that is both of them. One drain per boundary answered one
            # of the two and silently ate the other.
            outcome = "incomplete"
            answered = False
            # A boundary answers the turns that have something in them. If it
            # answered none, then it is the boundary of a turn that produced
            # nothing, and that turn is refused by name rather than left in
            # silence. A bare name still standing after a turn was answered is
            # the next recording, whose words are still being decoded — this
            # boundary is not the one it is owed, and refusing it here told an
            # owner their message was unheard while it was being transcribed.
            if recovery is not None:
                outcome = await self._drain_the_turn(drained, claims, recovery=recovery, committed=committed)
                if outcome != "success":
                    return _NoRequest.WITHDRAWN
            else:
                while (
                    ended := await self._drain_the_turn(
                        drained, claims, bare_name=not answered and recordings is None,
                        recordings=recordings, committed=committed,
                    )
                ) != "incomplete":
                    # Report the last turn, not the empty read that ended the loop.
                    outcome = ended
                    answered = True
        except BaseException:
            outcome = "error"
            raise
        finally:
            self._turn_clock.mark("persist_user", outcome)
        if committed is not None:
            accepted = {name for name, _, _ in committed}
            if (recordings is not None or drained) and not accepted and answers_turn_id is None and carried is None:
                return _NoRequest.WITHDRAWN
            drained[:] = [name for name in drained if name in accepted]
        if self._on_reply_boundary is not None and (
            drained or (carried is None and answers_turn_id is not None)
        ):
            return await self._on_reply_boundary(
                tuple(drained), carried, answers_turn_id, claims
            )
        return carried

    async def _drain_the_turn(
        self,
        boundary: list[str],
        claims: dict[str, str | None],
        *,
        bare_name: bool = True,
        recovery: _RejectedRecording | None = None,
        recordings: Container[_RecordingIdentity] | None = None,
        committed: list[tuple[str | None, str | None, PersistedVoiceTurn]] | None = None,
    ) -> StageOutcome:
        """Show, store and confirm the assembled turn, named in its `boundary`'s list
        of the turns it drained, with the claim its words were filed under (`claims`);
        say how it ended. Its outcome is its claim's work: each callback is told it."""
        drained = self._buffer.drain(bare_name=bare_name, recovery=recovery, recordings=recordings)
        if drained is None:
            return "incomplete"
        text, language, audio = drained.text, drained.language, drained.audio
        quality = drained.stt_quality
        recognizer = drained.recognizer
        if drained.had_rejection and self._redecode is not None and audio:
            # A quiet fragment was dropped whole. Decode the turn's audio together
            # so `keep_whole_decode` sees the plausible remainder and keeps the
            # quiet opening with it — the owner's "last few words".
            recovered = await self._redecode(drained)
            if recovered is _WholeTurnRecovery.WITHDRAWN or (
                recovered is _WholeTurnRecovery.FAILED and not text
            ):
                if drained.client_turn_id is not None:
                    boundary.append(drained.client_turn_id)
                    claims[drained.client_turn_id] = drained.claim_token
                if recovered is _WholeTurnRecovery.FAILED:
                    await self._report_failure(drained)
                return "rejected"
            if isinstance(recovered, DecodedUtterance) and recovered.text:
                from therapy.observability.telemetry import record_metric

                text = recovered.text
                language = clamp_language(recovered.language, language)
                quality = recovered.quality
                recognizer = recovered.recognizer
                record_metric(
                    "therapy_stt_redecode_total", 1, {"reason": "quiet_recovery"}
                )
        # What the boundary found, said before it is acted on. A turn is refused
        # here for holding no words, and until now the only trace of that was the
        # refusal itself — which cannot distinguish a turn whose recogniser found
        # nothing from a turn drained before its words had been filed. `count` is
        # how many fragments the buffer held for it, so an empty drain that
        # happened too early reads as zero rather than as silence.
        emit_event(
            "voice.turn_drained",
            component="voice",
            operation="words" if text else "empty",
            outcome="drained",
            count=len(text.split()) if text else 0,
            turn_id=drained.client_turn_id,
        )
        if not text:
            if self._on_unheard is not None:
                confirmation = self._on_unheard(
                    drained.client_turn_id, drained.claim_token
                )
                if inspect.isawaitable(confirmation):
                    confirmation = await confirmation
                if confirmation is not None:
                    await self.push_frame(confirmation)
            return "rejected"
        message: dict[str, object] = {
            "type": "transcript",
            "role": "user",
            "modality": "voice",
            "language": language,
            "text": text,
            "pc_id": self._pc_id,
        }
        if drained.client_turn_id is not None:
            # Whose turn these words belong to. The client holds its sent
            # turn's copy until an acknowledgement says the words are durable;
            # when the acknowledgement itself is lost in transit under load, the
            # words arriving is proof the turn made it — carrying the id lets
            # the client settle its placeholder from the evidence it can see,
            # not only from the message it lost. A turn without an id has no
            # held copy to settle, so the key stays off the wire until it means
            # something.
            message["turn_id"] = drained.client_turn_id
        if drained.client_turn_id is not None:
            # From here the turn is worked on without moving a frame — stored,
            # its context assembled, the request made — and the backstop read
            # all of that as nothing happening and gave up mid-way.
            _handed_to_the_model(drained.client_turn_id)
            boundary.append(drained.client_turn_id)
            claims[drained.client_turn_id] = drained.claim_token
        try:
            if self._on_recognized is not None:
                self._on_recognized(drained.client_turn_id, drained.claim_token)
            if quality == "low" and self._on_low_confidence is not None and drained.client_turn_id is not None:
                await self._on_low_confidence(drained.client_turn_id, drained.claim_token, text)
            if (
                self._captured_audio is not None
                and drained.client_turn_id is not None
                and drained.claim_token is not None
            ):
                if drained.unnamed_audio:
                    # Live-microphone words were drained with it; their audio is
                    # only in what STT was fed.
                    _note_archive_fallback(drained.client_turn_id, "unnamed_audio")
                else:
                    captured = await run_in_thread(
                        WorkloadClass.REALTIME,
                        self._captured_audio,
                        drained.client_turn_id,
                        drained.claim_token,
                    )
                    if captured is not None:
                        audio = captured
            with user_turn_quality(quality, recognizer):
                persisted = await self._persist_and_confirm(
                    audio,
                    text,
                    language,
                    drained.client_turn_id,
                    drained.claim_token,
                    message,
                )
        except Exception:
            await self._report_failure(drained)
            raise
        if persisted is not None:
            peer_admission.note_use(self._pc_id)
        if persisted is not None and committed is not None:
            committed.append((drained.client_turn_id, drained.claim_token, persisted))
        return "rejected" if recovery is not None and persisted is None else "success"

    async def _report_failure(self, drained: DrainedTurn) -> None:
        if self._on_failed is not None:
            outcome = self._on_failed(drained.client_turn_id, drained.claim_token)
            if inspect.isawaitable(outcome):
                outcome = await outcome
            if outcome is not None:
                await self.push_frame(outcome)

    async def _persist_and_confirm(
        self,
        audio: bytes,
        text: str,
        language: str,
        client_turn_id: str | None,
        claim_token: str | None,
        message: dict[str, object],
    ) -> PersistedVoiceTurn | None:
        """Persist, publish, and ACK atomically with respect to cancellation, under the
        claim the turn's words were filed under."""

        async def critical_section() -> PersistedVoiceTurn | None:
            persisted: PersistedVoiceTurn | None = None
            if self._persist_client_turn is not None:
                persisted = await run_in_thread(
                    WorkloadClass.REALTIME,
                    self._persist_client_turn,
                    audio,
                    text,
                    language,
                    client_turn_id,
                    claim_token,
                )
            else:
                assert self._persist is not None
                persisted = await run_in_thread(
                    WorkloadClass.REALTIME, self._persist, audio, text, language
                )
            if persisted is None:
                # The fence declined the write, so the frame would carry no
                # id/session/has_audio and a client that rendered it shows the
                # voice turn as settled plain text with no player forever. Keep
                # the owner's pending state honest instead: their delivery
                # machinery keeps the turn retryable.
                emit_event(
                    "voice.transcript_suppressed",
                    severity=logging.INFO,
                    component="voice",
                    operation="persist_and_confirm",
                    outcome="not_persisted",
                    turn_id=client_turn_id,
                )
                return None
            if persisted.text is None:
                persisted = replace(persisted, text=text)
            message.update(
                {
                    "id": persisted.id,
                    "session_id": persisted.session_id,
                    "has_audio": True,
                    "text": persisted.text,
                    "language": persisted.language if persisted.language is not None else language,
                }
            )
            await self.push_frame(OutputTransportMessageUrgentFrame(message=message))
            _count_data_channel("transcript", "sent")
            if self._on_persisted is not None:
                confirmation = self._on_persisted(client_turn_id, claim_token)
                if confirmation is not None:
                    await self.push_frame(confirmation)
            return persisted

        task = asyncio.create_task(
            critical_section(), name="voice-turn-persist-and-confirm"
        )
        cancellation: asyncio.CancelledError | None = None
        while True:
            try:
                persisted = await asyncio.shield(task)
                break
            except asyncio.CancelledError as exc:
                if task.cancelled():
                    raise
                if cancellation is None:
                    cancellation = exc
        if cancellation is not None:
            raise cancellation
        return persisted


class TurnRelay(FrameProcessor):
    """Per-turn language + modality handling; user transcript relay.

    On each voice turn: choose the reply language (word-level dominant
    language of the phrase, or the user's pin) and, if it changed,
    re-voice the TTS (voice + language) before the reply is synthesized;
    tell the LLM whether the reply should be spoken (modality mirroring,
    always forward the transcript over the data channel so the
    client can render it. The transcript keeps Whisper's detected language —
    a pin constrains replies only, STT stays auto.
    """

    def __init__(
        self,
        modality: ReplyModality,
        reply_language: ReplyLanguage,
        memory_refresher: Callable[[str], Awaitable[str | None]] | None = None,
        *,
        persona: str | None = None,
        turn_buffer: UserTurnBuffer | None = None,
        clock: TurnClock | None = None,
        claim_is_current: Callable[[str, str], bool] | None = None,
        defer_voice_reply: bool = False,
    ) -> None:
        _initialize_frame_processor(self)
        self._language: str | None = None
        self._announced_language: str | None = None
        #: Whether the claim a recording was released under is still its turn's: what
        #: came of one that is not goes no further (C3 R3 follow-through 5 §1).
        self._claim_is_current = claim_is_current
        self._modality = modality
        self._reply_language = reply_language
        self._defer_voice_reply = defer_voice_reply
        self._memory_refresher = memory_refresher
        self._turn_clock = clock or TurnClock()
        self._persona = persona
        self._turn_buffer = turn_buffer
        self._last_note_at: float = 0.0
        # The held turns whose owner has let go but whose words have not come
        # back yet, oldest first. One per turn rather than one flag for the
        # connection: two recordings are ordinarily in flight at once, and a
        # single flag let the first one's transcript answer for both — the
        # second turn then had nothing left to end it.
        self._turns_awaiting_their_words: list[str | None] = []
        # A named turn whose words were filed when an interruption cut its
        # journey short, keyed by the transcript frame: the reply language and
        # transcript tag it was read with, so the resumed journey does not read
        # the phrase twice. The frame itself waits in `_interrupted_mid_turn`.
        self._resuming_words: dict[int, tuple[str, str]] = {}
        self._interrupted_mid_turn: list[tuple[Frame, FrameDirection]] = []
        self._interrupting = False
        # The held turn whose audio is past the release marker but not yet
        # closed by endpointing, if any: nobody may call that one unheard.
        self._turn_being_taken_in: str | None = None
        # Watching each held turn whose recogniser may come back with nothing.
        # Keyed by turn, so arming the watch for one recording cannot call off
        # the watch on another. Held so the tasks are not collected mid-wait,
        # and so words arriving can call their own turn's watch off.
        self._watching_for_silence: dict[str | None, asyncio.Task[None]] = {}

    def _of_an_ended_claim(self, frame: Frame) -> bool:
        """Whether `frame` is of a recording released under a claim no longer its
        turn's: work that says nothing now."""
        turn_id = getattr(frame, "client_turn_id", None)
        claim = getattr(frame, "claim_token", None)
        return (
            isinstance(turn_id, str)
            and isinstance(claim, str)
            and self._claim_is_current is not None
            and not self._claim_is_current(turn_id, claim)
        )

    async def _note(self, content: str) -> None:
        self._last_note_at = clock.now()
        await self.push_frame(
            LLMMessagesAppendFrame(messages=[{"role": "system", "content": content}])
        )

    def _stop_watching_for_a_turn_with_no_words(
        self, client_turn_id: str | None
    ) -> None:
        """Call off one turn's silent watch — something else has ended it."""
        watch = self._watching_for_silence.pop(client_turn_id, None)
        if watch is not None:
            watch.cancel()

    def _whose_words_these_are(self, client_turn_id: str | None) -> str | None:
        """The turn a transcript ends, when the transcript names one or does not.

        Words that name their turn end that one. Words that name none end the
        oldest turn still waiting for any, which is the same rule the turn
        buffer files unnamed fragments under, and for the same reason: nothing
        else has arrived that could have produced them.
        """
        if client_turn_id in self._turns_awaiting_their_words:
            return client_turn_id
        return self._turns_awaiting_their_words[0]

    def _watch_for_a_turn_with_no_words(
        self, client_turn_id: str | None, claim_token: str | None = None
    ) -> None:
        """End a held turn the recogniser comes back empty-handed from.

        The recogniser only speaks when it has words: a decode that finds none
        yields nothing at all, and this relay's only way of ending a held turn
        is the branch that handles a transcript. So a recording with nothing in
        it stopped here — no turn boundary, so no drain, so never the "I could
        not make that out" the assembler was holding ready — and the owner sat
        in silence until the eight-second backstop apologised for the app.

        Waiting rather than deciding at once, because "no words yet" and "no
        words at all" look identical from here until the recogniser is done.
        """
        self._stop_watching_for_a_turn_with_no_words(client_turn_id)
        if client_turn_id not in self._turns_awaiting_their_words:
            self._turns_awaiting_their_words.append(client_turn_id)
        self._watching_for_silence[client_turn_id] = asyncio.create_task(
            self._end_a_turn_with_no_words_in_it(client_turn_id, claim_token)
        )

    async def _end_a_turn_with_no_words_in_it(
        self, client_turn_id: str | None, claim_token: str | None = None
    ) -> None:
        # Quiet is counted, not sampled, for the reason the no-progress backstop
        # counts it: an instantaneous "nothing is happening" is true at the end
        # of every piece of work, including the decode that just produced the
        # words now on their way here. Sampling it refused four turns out of
        # four on a loaded host, each one a breath before its own transcript.
        #
        # Wall clock, not a count of polls. Adding the poll interval up measures
        # how many times this loop went round, which is the same thing only
        # while the loop gets the CPU it asks for — and a starved host is the
        # whole reason this wait exists. Measured on that run: a wait this
        # reported as 10.25 s had really taken 16.59 s, so every bound here was
        # 60% longer than it read and the duration it published was not one.
        started = clock.now()
        waited = 0.0
        quiet_for = 0.0
        gave_up_on_a_decode = False
        while True:
            await asyncio.sleep(_TURN_PROGRESS_POLL_S)
            measured = clock.measure(started)
            # A clock that disagreed with itself leaves the interval unknown.
            # Falling back to the poll count keeps the bound moving — it is a
            # bound, not a published measurement, and stalling here would hold
            # the turn open for ever on a reading nobody can use.
            waited = (
                measured if measured is not None else waited + _TURN_PROGRESS_POLL_S
            )
            if client_turn_id not in self._turns_awaiting_their_words:
                # Words arrived while I waited and ended this turn themselves.
                return
            if _still_being_understood(client_turn_id):
                quiet_for = 0.0
            elif client_turn_id is not None and _is_turn_heard_out_empty(
                client_turn_id, claim_token
            ):
                break
            else:
                quiet_for += _TURN_PROGRESS_POLL_S
                if quiet_for >= _A_DECODE_S_WORDS_MAY_STILL_BE_COMING_S:
                    break
            if waited >= _A_TURN_MAY_BE_HELD_OPEN_FOR_S:
                # Something claimed to be working on this turn right up to the
                # bound. Refusing it is the lesser wrong: a turn held open for
                # ever is one the owner is never told anything about at all.
                gave_up_on_a_decode = True
                break
        self._turns_awaiting_their_words.remove(client_turn_id)
        self._watching_for_silence.pop(client_turn_id, None)
        heard_nothing = client_turn_id is not None and _pop_turn_heard_out_empty(
            client_turn_id, claim_token
        )
        # Said out loud because this is the app giving up on a turn, and until
        # now it did so without a trace. A turn ends here or it ends on its own
        # words, and the two are indistinguishable downstream: both close the
        # boundary and both let the assembler drain. When a turn whose decode
        # came back with words is then refused for having none, which of the two
        # ended it is the whole question, and nothing on disk could answer it.
        emit_event(
            "voice.turn_ended",
            component="voice",
            operation="silence_watch",
            # Which of the two ends this was. "Nothing came back and I waited
            # out the words that might still have been coming" and "something
            # claimed to be working right up to the bound" are different
            # findings about different components, and one `outcome` covering
            # both hid the second one entirely.
            outcome="gave_up" if gave_up_on_a_decode else "ended",
            duration_ms=waited * 1000,
            turn_id=client_turn_id,
        )
        recovery = None
        if self._turn_buffer is not None:
            recovery = self._turn_buffer.rejected_recording(client_turn_id) or (
                self._turn_buffer.recording_of(client_turn_id)
                if heard_nothing
                else None
            )
        await self.push_frame(HeldTurnFinishedFrame(recovery=recovery), FrameDirection.DOWNSTREAM)

    @property
    def language(self) -> str | None:
        return self._language

    def note_language(self, language: str) -> None:
        """Record a language change applied elsewhere (e.g. a typed turn)."""
        self._language = language
        self._announced_language = language

    def _voice_settings(self, language: str) -> TTSUpdateSettingsFrame | None:
        if language == self._language:
            return None
        self._language = language
        return tts_settings_for(language, self._persona)

    def announce_voice_language(self, language: str) -> None:
        if language == self._announced_language:
            return
        self._announced_language = language
        emit_event(
            "voice.reply_voice_switched",
            component="voice",
            operation=f"language:{language}",
            outcome="changed",
        )

    async def _maybe_switch(self, language: str) -> bool:
        settings = self._voice_settings(language)
        if settings is None:
            return False
        await self.push_frame(settings)
        await self._note(language_switch_note(language))
        self.announce_voice_language(language)
        return True

    def prepare_voice_reply(self, request: _ReplyRequestFrame) -> tuple[Frame, ...]:
        context = request.context
        if not isinstance(context, DialogueContext) or not any(
            turn.client_turn_id is not None for turn in request.voice_turns
        ):
            return ()
        base = request.voice_language_base or self._reply_language.baseline
        request.voice_language_base = base
        text = " ".join(
            turn.text for turn in request.voice_turns
            if not turn.language or is_supported(turn.language)
        )
        reply = self._reply_language.recompute_coalesced_turn(base, text)
        request.voice_reply_language = reply
        settings = self._voice_settings(reply)
        if settings is not None or self._reply_language.drifted(reply):
            note = language_switch_note(reply)
        elif self._reply_language.pinned and request.voice_turns[-1].language != reply:
            note = language_pin_note(reply)
        else:
            note = reply_language_reminder(reply)
        row = request.voice_turns[0].row
        if len(request.voice_turns) > 1:
            later_rows = frozenset(turn.row for turn in request.voice_turns[1:])
            context.relocate_notes(later_rows, row)
        language_note: LLMContextMessage = {"role": "system", "content": note}
        if note != language_pin_note(reply) or language_note not in context.get_messages():
            context.note_before(row, language_note)
        speak = self._modality.note_turn(VOICE)
        if speak:
            context.note_before(row, {"role": "system", "content": plain_text_reply_note(reply)})
        output = LLMConfigureOutputFrame(skip_tts=not speak)
        return (output,) if settings is None else (settings, output)

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        if isinstance(frame, InterruptionFrame):
            # An interruption empties this processor's queue, and a decoded turn
            # still waiting in it is discarded with everything else — silently,
            # because the words never reach the buffer that would have spoken
            # for them. The turn then arrives at its boundary holding nothing
            # and is refused as unheard, which is the one story its owner is
            # certain is wrong: they were heard, and the transcript existed.
            # Asked before the base class runs, on purpose — it resets the
            # queue, so a reading taken afterwards always reports it empty.
            emit_event(
                "voice.turn_interrupted",
                component="voice",
                operation="queue",
                outcome=(
                    "words_dropped"
                    if self.has_queued_frame(TranscriptionFrame)
                    else "nothing_queued"
                ),
                count=len(self._turns_awaiting_their_words),
            )
            self._interrupting = True
            try:
                await super().process_frame(frame, direction)
            finally:
                self._interrupting = False
            await self.push_frame(frame, direction)
            # Behind the interruption, so nothing downstream resets them away: a
            # turn whose words were in finishes the journey the interruption cut.
            interrupted, self._interrupted_mid_turn = self._interrupted_mid_turn, []
            for words, words_direction in interrupted:
                emit_event(
                    "voice.turn_resumed",
                    component="voice",
                    operation="interruption",
                    outcome="resumed",
                    turn_id=getattr(words, "client_turn_id", None),
                )
                await self.queue_frame(words, words_direction)
            return
        await super().process_frame(frame, direction)
        if (
            isinstance(frame, (_ReleaseAudioFrame, TranscriptionFrame))
            and direction == FrameDirection.DOWNSTREAM
            and self._of_an_ended_claim(frame)
        ):
            # Released under a claim that ended here: its turn is owed again or
            # answered, and whoever holds it now says what it said.
            self._resuming_words.pop(id(frame), None)
            emit_event(
                "voice.turn_words_dropped",
                component="voice",
                operation="claim_ended",
                outcome="dropped",
                turn_id=getattr(frame, "client_turn_id", None),
            )
            return
        if (
            isinstance(frame, _ReleaseAudioFrame)
            and direction == FrameDirection.DOWNSTREAM
        ):
            # The marker overtakes the words: the recogniser forwards it the
            # moment it arrives and is still decoding what came before it. So
            # it is remembered here and spoken for after the transcript, which
            # is the only order in which ending the turn means anything.
            # Every sample is past this point, which is not the same as the
            # recogniser having been reached: endpointing has still to close
            # the turn on the trailing silence behind this marker. The turn
            # stays counted as being taken in until it does, because a turn
            # refused during that stretch is a good recording thrown away.
            if isinstance(frame.client_turn_id, str):
                self._turn_being_taken_in = frame.client_turn_id
            if self._turn_buffer is not None:
                self._turn_buffer.file_under(frame.client_turn_id, frame.claim_token)
                self._turn_buffer.align_client_turn(frame.client_turn_id)
            # And from here somebody has to end this turn. The transcript below
            # does it when there is one; this is the case where there is not.
            self._watch_for_a_turn_with_no_words(frame.client_turn_id, frame.claim_token)
            return
        if (
            isinstance(frame, UserStoppedSpeakingFrame)
            and direction == FrameDirection.DOWNSTREAM
            and self._turn_being_taken_in is not None
        ):
            # Endpointing has closed the turn, so the recogniser has been
            # reached and whatever happens from here is either a decode — which
            # says so for itself — or nothing at all, which is the backstop's
            # business. Intake is over.
            _turns_being_taken_in.pop(self._turn_being_taken_in, None)
            self._turn_being_taken_in = None
            # The other half of the same finding: whether the turn was ever
            # closed at all. A refusal with neither this nor a decode behind it
            # is a recording that went in and was never even ended.
            emit_event(
                "voice.recording_taken_in",
                component="voice",
                operation="endpointing",
                outcome="success",
            )
        if (
            isinstance(frame, UserStartedSpeakingFrame)
            and direction == FrameDirection.DOWNSTREAM
            and self._turn_buffer is not None
            # Unless the speech being announced is the replay itself. The
            # detector forwards audio before it analyses it, so its verdict on
            # a held turn can arrive behind the marker that closed that turn —
            # and abandoning the id there disowns the very recording still
            # being taken in. Nothing then ties the words back to the message,
            # and a sentence heard perfectly is refused as unheard.
            and self._turn_being_taken_in is None
        ):
            # A replay that stayed silent never reaches a drain. Fresh speech
            # abandons its id here so a live turn cannot confirm the silent one.
            self._turn_buffer.abandon_client_turn()
        if (
            isinstance(frame, TranscriptionFrame)
            and direction == FrameDirection.DOWNSTREAM
        ):
            # The words are made out; the frameless part of the turn begins here,
            # not at the assembler that drains the context frame downstream. The
            # memory lookup just below is the slow one and the very work the
            # handoff signal names as its reason to exist — mark the turn on its
            # way to the model now, before it runs, or the backstop counts this
            # window as silence and refuses the turn a breath before it answers.
            resumed = self._resuming_words.pop(id(frame), None)
            held_turn = (
                self._turn_buffer.client_turn_id
                if self._turn_buffer is not None
                else None
            )
            if held_turn is not None:
                _handed_to_the_model(held_turn)
            # The far side of the recogniser's push, and the near side of the
            # filing below. Between the two sits the memory lookup, the only
            # long wait on this path, and a turn that never arrives here at all
            # is a different failure from one that arrives and does not finish.
            if resumed is None:
                emit_event(
                    "voice.turn_words_arrived",
                    component="voice",
                    operation="transcript",
                    outcome="arrived",
                    count=len(frame.text.split()),
                    turn_id=getattr(frame, "client_turn_id", None),
                )
            # Called off here rather than at the turn boundary below, which is
            # a memory lookup and four pushes further on — measured at 1.6 to
            # 4.2 s on a loaded host. The watch only ever needed to know the
            # words exist, and leaving it armed across that stretch is what let
            # it refuse turns whose transcript was already in the building.
            # Only the watch is called off. The turn stays in
            # `_turns_awaiting_their_words` until the boundary removes it, so
            # the "behind the words, never in front of them" rule there is
            # untouched: nothing here ends a turn.
            if self._turns_awaiting_their_words:
                self._stop_watching_for_a_turn_with_no_words(
                    self._whose_words_these_are(getattr(frame, "client_turn_id", None))
                )
            # Read and filed before anything slow is done with them. Everything
            # below can be cancelled — an interruption ends whatever this
            # processor is in the middle of — and the memory lookup is where a
            # turn sits longest, so a turn interrupted during it reached its
            # boundary holding nothing and was refused as unheard: words that
            # existed and were understood, thrown away in between. Filing is
            # local bookkeeping about speech already made out. It owes the
            # lookup nothing, and ahead of it the words outlive the
            # interruption that ends the rest of this turn's journey.
            named = getattr(frame, "client_turn_id", None)
            defer_voice_reply = self._defer_voice_reply and named is not None
            raw = frame.language.value if frame.language else None
            base = raw.lower().split("-")[0] if raw else None
            if resumed is not None:
                # Read once, before the interruption; reading it again would
                # count the same phrase twice toward the reply language.
                language, reply = resumed
            elif base and not is_supported(base):
                # Genuine speech in a language TheraPy doesn't speak: the
                # transcript keeps its honest tag, but it must not steer
                # the reply language — lingua only knows es/en/pt and
                # would misread German words as one of them.
                language = base
                reply = self._reply_language.language
            else:
                language = clamp_language(base, self._language or DEFAULT_LANGUAGE)
                reply = (
                    self._reply_language.language if defer_voice_reply
                    else self._reply_language.note_phrase(frame.text)
                )
            # Held for UserTurnAssembler to send once, whole, at the turn
            # boundary — not one client transcript per VAD-split fragment.
            # Filed under the turn the recogniser decoded it for, which the
            # frame carries: asking the buffer whose turn this is would name
            # the next one, because its boundary marker got here first.
            # A resumed journey's words were filed before the interruption.
            words_filed = resumed is not None

            def file_the_words() -> None:
                nonlocal words_filed
                if self._turn_buffer is None or words_filed:
                    return
                self._turn_buffer.file_under(named, getattr(frame, "claim_token", None))
                quality = frame.quality if isinstance(frame, _DecodedTurnTranscriptionFrame) else "unknown"
                if isinstance(frame, _DecodedTurnTranscriptionFrame) and frame.recognizer is not None:
                    self._turn_buffer.add_text(frame.text, language, named, quality=quality, recognizer=frame.recognizer)
                else:
                    self._turn_buffer.add_text(frame.text, language, named, quality=quality)
                words_filed = True
                # Filing the words is what makes a decoded turn answerable, and
                # it was the one step in that journey with no trace. The
                # recogniser says words came back and the boundary says what it
                # found, but everything in between was dark, so a turn whose
                # words were lost on the way looked exactly like a turn whose
                # words never existed.
                emit_event(
                    "voice.turn_words_filed",
                    component="voice",
                    operation="transcript" if named else "unnamed",
                    outcome="filed",
                    count=len(frame.text.split()),
                    turn_id=named,
                )

            try:
                if named is not None:
                    # Early, ahead of everything slow and cancellable below. A
                    # fragment that names its turn belongs to that turn whenever it
                    # is filed, so moving it earlier cannot change whose words these
                    # are — it only decides whether they are still here to be
                    # counted when the turn is answered.
                    file_the_words()
                if self._memory_refresher is not None:
                    with self._turn_clock.stage("context"):
                        try:
                            memory_note = await self._memory_refresher(frame.text)
                        except asyncio.CancelledError:
                            # The words are filed by now, so the turn is still
                            # answerable and its owner still gets an answer. What
                            # this records is what the turn lost when it was cut
                            # short: the memory the reply would have been given.
                            emit_event(
                                "voice.turn_words_lost",
                                component="voice",
                                operation="cancelled",
                                outcome="lost",
                                count=len(frame.text.split()),
                                turn_id=getattr(frame, "client_turn_id", None),
                            )
                            raise
                    await self.push_frame(
                        LLMMessagesTransformFrame(
                            transform=lambda messages: _replace_pipecat_context(
                                messages, memory_note
                            ),
                            run_llm=False,
                        )
                    )
                else:
                    # No lookup to do, but the stage still reports: a stage that is
                    # silent when it has no work is indistinguishable, on the
                    # dashboard, from one that was never wired up at all.
                    self._turn_clock.mark("context", "incomplete")
                if not defer_voice_reply:
                    switched = await self._maybe_switch(reply)
                    if not switched and clock.now() - self._last_note_at > 4.0:
                        if self._reply_language.pinned and language != reply:
                            await self._note(language_pin_note(reply))
                        elif self._reply_language.drifted(reply):
                            await self._note(language_switch_note(reply))
                        else:
                            await self._note(reply_language_reminder(reply))
                    speak = self._modality.note_turn(VOICE)
                    if speak:
                        await self._note(plain_text_reply_note(reply))
                    await self.push_frame(LLMConfigureOutputFrame(skip_tts=not speak))
                # An unnamed fragment files here, where it always has. Its owner is
                # not carried on the frame — it is decided by what the buffer is
                # holding when it drains — so filing it earlier does not preserve
                # it, it re-assigns it: the boundary of the recording BEFORE this
                # one sweeps whatever is unnamed, and two spoken messages are stored
                # as one. Only a fragment that names its own turn can be moved.
                file_the_words()
                await self.push_frame(frame, direction)
                if self._turns_awaiting_their_words:
                    # Words came back, so a turn ends here rather than for want of
                    # any — and it is this transcript's own turn that ends, not
                    # whichever one happens to be in flight. One flag for the
                    # connection let the first recording's words end the second
                    # recording's turn as well, and the second then had nothing
                    # left to end it at all.
                    ended = self._whose_words_these_are(
                        getattr(frame, "client_turn_id", None)
                    )
                    # Called off first: two endings for one message would ask the
                    # model about it twice and talk over its own reply.
                    self._stop_watching_for_a_turn_with_no_words(ended)
                    # Behind the words, never in front of them. Ahead, it would end
                    # a turn with nothing in it and the model would be asked about
                    # silence.
                    self._turns_awaiting_their_words.remove(ended)
                    # The other way a turn can end, under the same name so the two
                    # can be counted against each other and so the absence of one
                    # means the other really did happen. `turn_id` is the turn that
                    # ended, which is not always the turn these words were decoded
                    # for — words that name no turn end the oldest one still waiting.
                    emit_event(
                        "voice.turn_ended",
                        component="voice",
                        operation="words",
                        outcome="ended",
                        turn_id=ended,
                    )
                    await self.push_frame(HeldTurnFinishedFrame(), direction)
            except asyncio.CancelledError:
                # An interruption ends what this processor is doing, not the
                # owner's message: words already filed must still reach their
                # turn's end, so the journey resumes behind the interruption.
                if self._interrupting and words_filed and named is not None:
                    self._resuming_words[id(frame)] = (language, reply)
                    self._interrupted_mid_turn.append((frame, direction))
                raise
            return
        await self.push_frame(frame, direction)


# What I say when the model gave me no words at all. Deliberately short, and it
# hands the turn straight back: an apology for an empty response is still not an
# answer, and asking again is the only thing here that moves the conversation.
_EMPTY_REPLY_NOTES = {
    "en": "I'm still here. I lost my words for a moment. Could you say that again?",
    "es": "Sigo aquí. Me quedé sin palabras un momento. ¿Me lo dices otra vez?",
    "pt": "Ainda estou aqui. Fiquei sem palavras por um momento. Pode dizer de novo?",
}

# Bounds provider generation and reply finalization at 90 s, leaving 30 s of
# the client's 120 s E2E ceiling for downstream work. It is not a total TTS or
# archive guarantee; those stages consume that remaining headroom.
_FOREGROUND_REPLY_DEADLINE_S = FOREGROUND_REPLY_DEADLINE_S
_PROVIDER_REQUEST_TOKEN: Final = "therapy.provider_request_token"
_VOICE_REPLY_LANGUAGE: Final = "therapy.voice_reply_language"
_REPLY_DEADLINE_NOTES = {
    "en": "I'm sorry, I couldn't finish that reply. Please try again.",
    "es": "Lo siento, no pude terminar esa respuesta. Inténtalo de nuevo.",
    "pt": "Desculpe, não consegui terminar essa resposta. Tente novamente.",
}


def reply_deadline_note(language: str = "en") -> str:
    """Return the localized safe reply used when generation exceeds its deadline."""
    return _REPLY_DEADLINE_NOTES.get(language, _REPLY_DEADLINE_NOTES["en"])


# Each phase's bound on holding its claim (`_ClaimHolds`): the bound that ends that
# phase's own work, plus a write's wait on the lock (`_COMMIT_OUTCOME_WAIT_S`), never
# another phase's timer (C3 R3 follow-through 5 §2). A hold renews its claim until its
# phase's start, or its latest observed progress, plus this, and never after: a claim no
# hold holds any more is ended here (`_end_claims`) and lapses within one lease.
# STT runs one decode and, for an unsupported language, one decode with a language hint.
_DECODES_IN_STT: Final = DECODE_PASSES_IN_STT
# The assembler can separately re-decode a rejected quiet opening once.
_DECODES_PER_RECORDING: Final = DECODE_PASSES_PER_RECORDING
#: A claimed recognition, from its claim to its request: its words are read beside this
#: pipeline's writes, each waiting out the lock at most (`_COMMIT_OUTCOME_WAIT_S`), and
#: its opening note settled (`_OPENING_RECALL_DEADLINE_S`).
_RECOGNITION_HOLD_S: Final = _COMMIT_OUTCOME_WAIT_S + _OPENING_RECALL_DEADLINE_S
#: A request, from its registration (or the boundary that drains turns into it, or the
#: request it replaced) to its record: its reply deadline ends its generation by then
#: (`_FOREGROUND_REPLY_DEADLINE_S`) and its record's write waits out the lock at most.
_REQUEST_HOLD_S: Final = _FOREGROUND_REPLY_DEADLINE_S + _COMMIT_OUTCOME_WAIT_S
#: A reply's voice, from its record (or its claim to be voiced again) through each
#: attempt's start and each delivery of audio, its own or a voice's it waits behind, to
#: its publication: an attempt is expired after `_VOICE_REPLY_OUTER_BOUND_S` without
#: progress, whatever its service says of it, and the expiry written then.
_VOICE_HOLD_S: Final = _VOICE_REPLY_OUTER_BOUND_S + _COMMIT_OUTCOME_WAIT_S


def _service_wait_hold_s() -> float:
    """Work its inference service failed (a recording's decode, a reply's voice)
    waiting for it to answer warm: tried again once it does, failed at the warm-up
    horizon if it does not, and given back or ended with one write."""
    return _inference_warm_horizon_s() + _COMMIT_OUTCOME_WAIT_S


def _decode_deadline_s() -> float:
    """One decode's admission, execution and verdict allowance on this path."""
    from therapy.inference.client import configured_deadline_s

    configured_s = configured_deadline_s()
    return decode_request_budget_s(configured_s) if _uses_inference_service() else configured_s


def _decode_hold_s() -> float:
    """The hold of a claimed recording, from its claim, its release, each decode's start
    or its words stored, to its reply's request; and of a given deadline note, from its
    record to its binding at the boundary its turn's decode reaches: every decode the
    recording can take (`_DECODES_PER_RECORDING`), each within its deadline, and the
    write's wait. Read at each hold, as the deadline is configured."""
    return _decode_deadline_s() * _DECODES_PER_RECORDING + _COMMIT_OUTCOME_WAIT_S


#: What ends a sentence, and so what is safe to start speaking.
_SENTENCE_ENDINGS = (".", "!", "?", "…", "\n")
#: Below this, a "sentence" is a fragment — "Yes." says almost nothing about
#: which language it is in, and the voice is chosen from that reading. Waiting
#: for a little more is cheap; being sent out in the wrong accent is not.
_ENOUGH_TO_JUDGE_CHARS = 24


@dataclass
class _ForegroundReplyProviderSettledFrame(ControlFrame):
    """Order provider cancellation behind every frame it produced."""

    generation: int
    settled: asyncio.Event
    interruption_id: int


@dataclass(frozen=True, slots=True)
class _ReplyReplacement:
    request: int | None
    withdrawn_row: int | None = None


class _ForegroundReplyFinalizer(FrameProcessor):
    """Bound one provider reply and make its first terminal outcome authoritative.

    It owns the life of the generation it runs, by its request's generation number:
    the number goes with the generation's end. A request that replaces an unfinished
    generation takes it over (`on_replaced`, which names the generation the new one
    runs as); one that ends otherwise (aborted, closed) is let go of (`on_let_go`). A
    turn that reaches no request by its deadline is given a note of a generation of its
    own (`on_intake_deadline`).
    """

    def __init__(
        self,
        provider: FrameProcessor,
        get_language: Callable[[], str],
        *,
        on_let_go: Callable[[int], None] | None = None,
        on_replaced: Callable[[int, int | None], _ReplyReplacement] | None = None,
        on_intake_deadline: Callable[[str], int | None] | None = None,
        waiting_replacement_members: Callable[[int], tuple[int, ...]] | None = None,
        validate_before_fallback: Callable[[int, _ReplyRequestFrame], Awaitable[bool]] | None = None,
        floor: FloorHoldPark | None = None,
        may_hold: Callable[[int], bool] = lambda _generation: False,
    ) -> None:
        _initialize_frame_processor(self)
        #: Where a reply not yet recorded waits while the owner holds the floor.
        self._floor = floor
        self._may_hold = may_hold
        self._validate_before_fallback = validate_before_fallback
        self._pending_request_frame: _ReplyRequestFrame | None = None
        self._staged_request_frame: tuple[int | None, _ReplyRequestFrame] | None = None
        #: The held reply the last request to begin took over.
        self._taken_from_the_floor: _HeldReply | None = None
        self._provider = provider
        self._provider_token: str | None = None
        self._provider_dispatched = False
        self._guarded_task: asyncio.Task[None] | None = None
        self._guarded_fallback: Callable[[], tuple[QualifiedReply, str | None]] | None = None
        self._first_word_started_at = 0.0
        self._last_provider_text_at: float | None = None
        origin: ContextVar[str | None] = ContextVar("foreground_provider_origin", default=None)

        async def receive_request(_provider: FrameProcessor, frame: Frame) -> None:
            if isinstance(frame, LLMContextFrame):
                token = frame.metadata.get(_PROVIDER_REQUEST_TOKEN)
                origin.set(token if isinstance(token, str) else None)

        async def send_output(_provider: FrameProcessor, frame: Frame) -> None:
            if not isinstance(frame, (LLMFullResponseStartFrame, LLMTextFrame, LLMFullResponseEndFrame)):
                return
            token = origin.get()
            if token is not None:
                frame.metadata.setdefault(_PROVIDER_REQUEST_TOKEN, token)
            if not self._active or frame.metadata.get(_PROVIDER_REQUEST_TOKEN) != self._provider_token:
                return
            if isinstance(frame, (LLMTextFrame, LLMFullResponseEndFrame)) and self._expire_if_due():
                return
            if isinstance(frame, LLMTextFrame) and frame.text.strip():
                self._last_provider_text_at = time.monotonic()
                self._arm_deadline()
            elif isinstance(frame, LLMFullResponseEndFrame):
                self._cancel_deadline()

        provider.add_event_handler("on_before_process_frame", receive_request)  # pyright: ignore[reportUnknownMemberType]
        provider.add_event_handler("on_before_push_frame", send_output)  # pyright: ignore[reportUnknownMemberType]
        self._get_language = get_language
        self._on_let_go = on_let_go
        self._on_replaced = on_replaced
        self._on_intake_deadline = on_intake_deadline
        self._waiting_replacement_members = waiting_replacement_members
        self._turn_lock = asyncio.Lock()
        self._deadline_task: asyncio.Task[None] | None = None
        self._provider_settled: asyncio.Event | None = None
        self._owned_interruption_ids: set[int] = set()
        self._generation = 0
        self._active = False
        self._idle_event = asyncio.Event()
        self._idle_event.set()
        self._active_user_pseq: int | None = None
        self._response_started = False
        self._has_text = False
        self._suppress_provider_frames = False
        self._started_at = 0.0
        self._turn_started_at: dict[str, float] = {}
        self._intake_deadlines: dict[str, asyncio.Task[None]] = {}
        self._timed_out_turn_ids: set[str] = set()
        self._prepared_boundary_started_at: float | None = None
        self._suppress_next_context = False
        self._deadline_emit_lock = asyncio.Lock()
        #: The generation number of the current generation's request, kept until that
        #: generation retires (its end, from the provider or its deadline), not until
        #: an interruption; a request that replaces an unretired one takes it over.
        self._request: int | None = None
        self._covered_turn_ids: tuple[int, ...] = ()
        self.voice_reply_language: str | None = None
        self.replaced_generation: int | None = None
        self._replacement_withdrawn_row: int | None = None

    def stage_pending_request_frame(
        self, generation: int | None, frame: _ReplyRequestFrame | None
    ) -> None:
        """Stage a request frame before `begin()` so it binds atomically under `_turn_lock` before arming the deadline."""
        self._staged_request_frame = (
            None if frame is None else (generation, frame)
        )

    def set_pending_request_frame(
        self, epoch: int, frame: _ReplyRequestFrame | None
    ) -> None:
        """Bind or clear the unvalidated request frame for pre-fallback membership validation."""
        if self._active and self._generation == epoch:
            self._pending_request_frame = frame

    @property
    def dispatch_epoch(self) -> int | None:
        """The admitted provider run, including an unkeyed request."""
        return self._generation if self._active else None

    @property
    def replacement_withdrawn_row(self) -> int | None:
        """The courtesy question released by the admitted replacement."""
        return self._replacement_withdrawn_row

    @property
    def taken_from_the_floor(self) -> _HeldReply | None:
        """The held reply the request admitted last took over, if it took one."""
        return self._taken_from_the_floor

    async def park_for_floor_hold(self) -> int | None:
        """The owner goes on speaking before this reply is recorded: stop it short of
        its record and hold what it owes, its claims kept, for the request that answers
        all they said. Its generation, or None when no reply here may be held."""
        floor = self._floor
        if floor is None:
            return None
        stop: tuple[int, asyncio.Event] | None = None
        async with self._turn_lock:
            generation = self._request
            if (
                not self._active
                or generation is None
                or not self._may_hold(generation)
                or not floor.may_hold(generation)
            ):
                return None
            self._request = None
            self._active = False
            self._active_user_pseq = None
            self._idle_event.set()
            self._cancel_deadline()
            self._cancel_guarded_provider()
            self._covered_turn_ids = ()
            if self._provider_dispatched and self._provider_settled is None:
                settled = asyncio.Event()
                self._provider_settled = settled
                self._suppress_provider_frames = True
                stop = (self._generation, settled)
            floor.hold(generation)
            floor.go_on()
        if stop is not None:
            await self._stop_provider(*stop)
        await self.push_frame(_WithdrawnFloorReplyFrame())
        return generation

    async def yield_to_a_newer_request(self, generation: int) -> bool:
        """A held reply let go to answer alone meets a newer request in flight: that one
        takes it over and answers it too; it asks the model nothing of its own."""
        async with self._turn_lock:
            newer = self._request
            if not self._active or newer is None or newer == generation:
                return False
            if self._on_replaced is not None:
                self._on_replaced(generation, newer)
            return True

    async def hold_unbegun(self, generation: int, floor_holds: Callable[[], bool]) -> bool:
        """A request reaching the barrier while the owner holds the floor is held before
        it begins, no model asked; one held before it is taken over. False when it may
        not be held, or the floor lapsed while it waited for its turn: it begins as any
        other."""
        floor = self._floor
        if floor is None:
            return False
        async with self._turn_lock:
            if (
                not floor_holds()
                or self._active
                or self._suppress_next_context
                or not self._may_hold(generation)
                or not floor.may_hold(generation)
            ):
                return False
            held = floor.held
            self._taken_from_the_floor = None
            if held is not None and held.generation != generation:
                self._taken_from_the_floor = floor.take()
                if self._on_replaced is not None:
                    self._on_replaced(held.generation, generation)
            self._prepared_boundary_started_at = None
            floor.hold(generation)
        return True

    @property
    def reply_in_flight(self) -> bool:
        """Return whether the provider owns an unfinished foreground reply."""
        return self._active

    @property
    def reply_has_words(self) -> bool:
        """Return whether the unfinished foreground reply has written a word."""
        return self._active and self._has_text

    def departure_phase(self) -> tuple[int, float] | None:
        """Identify this generation and when its provider budget started."""
        return (self._generation, self._started_at) if self._active else None

    def note_turn_started(self, turn_id: str, started_at: float) -> None:
        """Arm a keyed absolute deadline as soon as a complete turn is accepted."""
        if started_at <= 0:
            raise ValueError("turn start must be a positive monotonic timestamp")
        if turn_id in self._turn_started_at or turn_id in self._timed_out_turn_ids:
            return
        self._turn_started_at[turn_id] = started_at
        self._intake_deadlines[turn_id] = asyncio.create_task(
            self._finish_intake_at_deadline(turn_id, started_at),
            name=f"therapy-voice-turn-deadline-{turn_id}",
        )

    def forget_turn(self, turn_id: str) -> None:
        """Disarm a turn that was refused before reaching a model boundary."""
        self._turn_started_at.pop(turn_id, None)
        self._timed_out_turn_ids.discard(turn_id)
        task = self._intake_deadlines.pop(turn_id, None)
        if task is not None and not task.done():
            task.cancel()

    async def prepare_boundary(
        self, turn_ids: Sequence[str], *, answers_turn_id: int | None = None
    ) -> frozenset[str]:
        """Transfer one context boundary's live turn deadlines to the provider; the turns
        already given the intake deadline's note. Suppress only when no typed or
        other current turn still needs the request."""
        started_at: list[float] = []
        timed_out: set[str] = set()
        async with self._turn_lock:
            for turn_id in turn_ids:
                task = self._intake_deadlines.pop(turn_id, None)
                if task is not None and task is not asyncio.current_task():
                    task.cancel()
                started = self._turn_started_at.pop(turn_id, None)
                if started is not None:
                    started_at.append(started)
                if turn_id in self._timed_out_turn_ids:
                    self._timed_out_turn_ids.discard(turn_id)
                    timed_out.add(turn_id)
            self._prepared_boundary_started_at = min(started_at) if started_at else None
            self._suppress_next_context = (
                bool(timed_out)
                and not started_at
                and answers_turn_id is None
                and all(turn_id in timed_out for turn_id in turn_ids)
            )
        return frozenset(timed_out)

    async def discard_boundary(self) -> None:
        """Discard deadline state prepared for a request that was withdrawn."""
        async with self._turn_lock:
            self._prepared_boundary_started_at = None
            self._suppress_next_context = False

    async def begin(
        self, generation: int | None = None, *, may_replace: bool = True,
        covered_turn_ids: tuple[int, ...] = (),
        boundary_entered_at: float | None = None, provider_token: str | None = None,
    ) -> bool:
        """Admit the request before waiting for any previous provider to settle."""
        entered_at = time.monotonic() if boundary_entered_at is None else boundary_entered_at
        async with self._turn_lock:
            if not may_replace and self._active:
                return False
            if self._suppress_next_context:
                self._suppress_next_context = False
                self._prepared_boundary_started_at = None
                return False
            boundary_started_at = self._prepared_boundary_started_at
            self._prepared_boundary_started_at = None
        while True:
            stop_provider: tuple[int, asyncio.Event] | None = None
            async with self._turn_lock:
                # Let an earlier terminal task queue its answer before the next reply.
                deadline_to_join = self._deadline_task if not self._active else None
                if deadline_to_join is None or deadline_to_join.done():
                    settled = self._provider_settled
                    if settled is None and self._active and self._provider_dispatched:
                        settled = asyncio.Event()
                        self._provider_settled = settled
                        self._suppress_provider_frames = True
                        stop_provider = (self._generation, settled)
                    self._cancel_guarded_provider()
                    self._generation += 1
                    # The successor takes over what the unfinished reply owed.
                    replaced, self._request = self._request, generation
                    self._taken_from_the_floor = None
                    held = None if self._floor is None else self._floor.held
                    if may_replace and held is not None and held.generation != generation:
                        # A reply held for the floor is taken over as an unfinished
                        # one is: the one reply answers both.
                        assert self._floor is not None
                        self._taken_from_the_floor = self._floor.take()
                        if replaced is None:
                            replaced = held.generation
                        elif self._on_replaced is not None:
                            self._on_replaced(held.generation, generation)
                    self._replacement_withdrawn_row = None
                    self.replaced_generation = replaced
                    if replaced is not None:
                        if self._on_replaced is not None:
                            replacement = self._on_replaced(replaced, generation)
                            self._request = replacement.request
                            self._replacement_withdrawn_row = replacement.withdrawn_row
                        elif self._on_let_go is not None:
                            self._on_let_go(replaced)
                    self._covered_turn_ids = covered_turn_ids
                    self.voice_reply_language = None
                    self._active = True
                    self._idle_event.clear()
                    self._active_user_pseq = None
                    staged = self._staged_request_frame
                    self._staged_request_frame = None
                    self._pending_request_frame = (
                        staged[1]
                        if staged is not None and staged[0] == generation
                        else None
                    )
                    self._response_started = False
                    self._has_text = False
                    self._started_at = boundary_started_at or time.monotonic()
                    self._first_word_started_at = entered_at
                    self._last_provider_text_at = None
                    self._provider_token = provider_token or uuid.uuid4().hex
                    self._provider_dispatched = False
                    self._arm_deadline()
                    break
            try:
                await deadline_to_join
            except asyncio.CancelledError:
                if not deadline_to_join.cancelled():
                    raise
        if stop_provider is not None:
            await self._stop_provider(*stop_provider)
        if settled is not None:
            await settled.wait()
        return True

    def dispatch_provider(self, epoch: int) -> bool:
        if self.dispatch_epoch != epoch or self._expire_if_due():
            return False
        self._provider_dispatched = True
        return True

    def _cancel_guarded_provider(self) -> asyncio.Task[None] | None:
        task, self._guarded_task = self._guarded_task, None
        self._guarded_fallback = None
        if task is not None and not task.done():
            task.cancel()
        return task

    def dispatch_guarded(
        self, epoch: int, generate: Callable[[float], Awaitable[tuple[QualifiedReply, str | None]]],
        *, fallback_reply: Callable[[], tuple[QualifiedReply, str | None]],
    ) -> None:
        if self.dispatch_epoch != epoch or self._expire_if_due():
            return
        # The approved request uses a bounded whole-response adapter and sends
        # nothing through the Pipecat provider processor or its observers.
        self._guarded_fallback = fallback_reply
        self._guarded_task = asyncio.create_task(
            self._finish_guarded_reply(epoch, generate, fallback_reply),
            name=f"therapy-qualified-reply-{epoch}",
        )

    async def _finish_guarded_reply(
        self, epoch: int, generate: Callable[[float], Awaitable[tuple[QualifiedReply, str | None]]],
        fallback_reply: Callable[[], tuple[QualifiedReply, str | None]],
    ) -> None:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + max(0.0, self._deadline_due_at() - time.monotonic())
        # The same generation guard also fences a non-cooperative cancelled call.
        try:
            reply, key = await generate(deadline)
        except Exception:
            reply, key = fallback_reply()
        async with self._turn_lock:
            if self.dispatch_epoch != epoch or self._guarded_task is not asyncio.current_task():
                return
            self._guarded_task = None
            self._guarded_fallback = None
            self._active = False
            self._active_user_pseq = None
            self._idle_event.set()
            self._cancel_deadline()
            end = self._retired(LLMFullResponseEndFrame())
            end.metadata[_GUARDED_REPLY_KEY] = key
            end.metadata[_SAFETY_ACTION] = reply.safety_action
            await self.push_frame(LLMFullResponseStartFrame())
            await self.push_frame(LLMTextFrame(text=reply.text))
            await self.push_frame(end)

    async def _finish_intake_at_deadline(self, turn_id: str, started_at: float) -> None:
        """Finish a turn whose intake never reached the provider boundary."""
        try:
            await asyncio.sleep(
                max(
                    0.0,
                    started_at + _FOREGROUND_REPLY_DEADLINE_S - time.monotonic(),
                )
            )
        except asyncio.CancelledError:
            return

        async with self._turn_lock:
            if self._intake_deadlines.get(turn_id) is not asyncio.current_task():
                return
            self._intake_deadlines.pop(turn_id, None)
            if self._turn_started_at.pop(turn_id, None) is None:
                return
            self._timed_out_turn_ids.add(turn_id)
            # Registered with the timeout, so the turn's boundary meets it either way.
            note = (
                None
                if self._on_intake_deadline is None
                else self._on_intake_deadline(turn_id)
            )

        end = LLMFullResponseEndFrame()
        end.metadata["therapy.intake_deadline_turn_id"] = turn_id
        if note is not None:
            end.metadata[_REPLY_GENERATION] = note
        async with self._deadline_emit_lock:
            emit_event(
                "voice.reply_deadline",
                severity=logging.WARNING,
                component="voice",
                operation="reply",
                outcome="intake",
                duration_ms=(time.monotonic() - started_at) * 1000,
                owned_failure=True,
            )
            await self.push_frame(LLMFullResponseStartFrame())
            await self.push_frame(
                LLMTextFrame(text=reply_deadline_note(self._get_language()))
            )
            await self.push_frame(end)

    async def _stop_provider(self, generation: int, settled: asyncio.Event) -> None:
        """Cancel one provider call and enqueue a FIFO ownership barrier."""

        async def provider_stopped(
            processor: FrameProcessor,
            frame: Frame,
            direction: FrameDirection,
        ) -> None:
            del processor, frame, direction
            await self.queue_frame(
                _ForegroundReplyProviderSettledFrame(
                    generation, settled, interruption_id
                )
            )

        interruption = InterruptionFrame()
        interruption_id = id(interruption)
        self._owned_interruption_ids.add(interruption_id)
        await self._provider.queue_frame(
            interruption,
            FrameDirection.DOWNSTREAM,
            callback=provider_stopped,
        )

    def _deadline_due_at(self) -> float:
        return min(
            self._started_at + _FOREGROUND_REPLY_DEADLINE_S,
            self._first_word_started_at + FOREGROUND_REPLY_FIRST_WORD_S
            if self._last_provider_text_at is None
            else self._last_provider_text_at + FOREGROUND_REPLY_NO_PROGRESS_S,
        )

    def _expire_if_due(self) -> bool:
        if time.monotonic() < self._deadline_due_at():
            return False
        # Close admission before yielding; cancellation must not cancel the apology.
        self._active = False
        self._cancel_deadline()
        self._deadline_task = asyncio.create_task(
            self._finish_at_deadline(self._generation, 0.0),
            name=f"therapy-foreground-reply-{self._generation}",
        )
        return True

    def _arm_deadline(self) -> None:
        self._cancel_deadline()
        self._deadline_task = asyncio.create_task(
            self._finish_at_deadline(self._generation, max(0.0, self._deadline_due_at() - time.monotonic())),
            name=f"therapy-foreground-reply-{self._generation}",
        )

    def _cancel_deadline(self) -> None:
        task = self._deadline_task
        if task is not None and task is not asyncio.current_task() and not task.done():
            task.cancel()

    def _let_go_of_the_request(self) -> None:
        """The current generation ends without retiring: what it owed is let go of."""
        request, self._request = self._request, None
        if request is not None and self._on_let_go is not None:
            self._on_let_go(request)

    async def withdraw_dispatch(self, epoch: int) -> None:
        """Release a request declined by durable admission if it is still current."""
        async with self._turn_lock:
            if self.dispatch_epoch == epoch:
                self._active = False
                self._active_user_pseq = None
                self._idle_event.set()
                self._let_go_of_the_request()
                self._cancel_deadline()

    def set_covered_turn_ids(self, epoch: int, covered_turn_ids: tuple[int, ...]) -> None:
        """Store validated covered turn IDs after shared-reply membership filtering."""
        if self._generation == epoch and self._active:
            self._covered_turn_ids = covered_turn_ids

    def set_active_user_pseq(self, epoch: int, user_pseq: int | None) -> None:
        """Record the active reply's earliest user presentation_seq for late-voice ordering."""
        if self._generation == epoch and self._active:
            self._active_user_pseq = user_pseq

    def streaming_state(self) -> tuple[bool, int | None, int | None]:
        """Return `(is_streaming, active_user_pseq, active_request_generation)`."""
        return (
            self._active and self._response_started and self._has_text,
            self._active_user_pseq,
            self._request,
        )

    async def wait_until_idle(self) -> None:
        """Wait until the current foreground reply has finished streaming."""
        await self._idle_event.wait()

    async def close(self) -> None:
        """Cancel and join the standalone deadline task during teardown."""
        async with self._turn_lock:
            self._active = False
            self._active_user_pseq = None
            self._idle_event.set()
            self._let_go_of_the_request()
            task = self._deadline_task
            self._cancel_deadline()
            guarded = self._cancel_guarded_provider()
            intake_tasks = tuple(self._intake_deadlines.values())
            self._intake_deadlines.clear()
            self._turn_started_at.clear()
            self._timed_out_turn_ids.clear()
            for intake_task in intake_tasks:
                intake_task.cancel()
        if task is not None and task is not asyncio.current_task():
            try:
                await task
            except asyncio.CancelledError:
                pass
        if guarded is not None:
            await asyncio.gather(guarded, return_exceptions=True)
        if intake_tasks:
            await asyncio.gather(*intake_tasks, return_exceptions=True)

    def _retired[EndT: Frame](self, end: EndT) -> EndT:
        """The generation is over: its end goes to its record with its number."""
        request, self._request = self._request, None
        self._pending_request_frame = None
        if request is not None:
            end.metadata[_REPLY_GENERATION] = request
        if self._covered_turn_ids:
            end.metadata["therapy.covered_turn_ids"] = self._covered_turn_ids
        self._covered_turn_ids = ()
        if self.voice_reply_language is not None:
            end.metadata[_VOICE_REPLY_LANGUAGE] = self.voice_reply_language
            self.voice_reply_language = None
        return end

    async def _abort(self) -> None:
        async with self._turn_lock:
            self._active = False
            self._active_user_pseq = None
            self._pending_request_frame = None
            self._idle_event.set()
            self._let_go_of_the_request()
            self._cancel_deadline()
            self._cancel_guarded_provider()
            for task in self._intake_deadlines.values():
                task.cancel()
            self._intake_deadlines.clear()
            self._turn_started_at.clear()
            self._timed_out_turn_ids.clear()

    async def _finish_at_deadline(self, generation: int, delay_s: float) -> None:
        try:
            try:
                if delay_s > 0:
                    await asyncio.sleep(delay_s)
            except asyncio.CancelledError:
                return

            async with self._turn_lock:
                if generation != self._generation or self._deadline_task is not asyncio.current_task():
                    return
                pending_frame = self._pending_request_frame
                request_gen = self._request
                need_validation = (
                    not self._provider_dispatched
                    and pending_frame is not None
                    and request_gen is not None
                    and self._validate_before_fallback is not None
                )
            if need_validation:
                assert pending_frame is not None
                assert request_gen is not None
                assert self._validate_before_fallback is not None
                if pending_frame.recognized_input is not None:
                    # A recovery request that expired during reconciliation never built
                    # its provider prompt; let it go for retry instead of permanently
                    # completing the voice intake with a fallback apology.
                    valid_fallback = False
                else:
                    valid_fallback = await self._validate_before_fallback(
                        request_gen, pending_frame
                    )
            else:
                valid_fallback = True
            async with self._turn_lock:
                if generation != self._generation or self._deadline_task is not asyncio.current_task():
                    return
                self._active = False
                self._active_user_pseq = None
                self._pending_request_frame = None
                self._idle_event.set()
                fallback_reply = self._guarded_fallback
                self._cancel_guarded_provider()
                if not valid_fallback:
                    self._let_go_of_the_request()
                    self._covered_turn_ids = ()
                    return
                if need_validation and pending_frame is not None:
                    self._covered_turn_ids = pending_frame.covered_turn_ids
                elif (
                    not self._provider_dispatched
                    and self._request is not None
                    and self._waiting_replacement_members is not None
                ):
                    excluded: frozenset[int] = (
                        pending_frame.history_excluding_rows
                        if pending_frame is not None
                        else frozenset()
                    )
                    # Settlement can finish while reconciliation still holds the
                    # request before shared membership preparation.
                    self._covered_turn_ids += tuple(
                        r
                        for r in self._waiting_replacement_members(self._request)
                        if r not in excluded
                    )
                end = self._retired(LLMFullResponseEndFrame())
                provider_settled = None
                if self._provider_dispatched and self._provider_settled is None:
                    self._suppress_provider_frames = True
                    provider_settled = asyncio.Event()
                    self._provider_settled = provider_settled
                outcome = "partial" if self._has_text else "no_first_token"
                duration_ms = (time.monotonic() - self._started_at) * 1000

            emit_event(
                "voice.reply_deadline",
                severity=logging.WARNING,
                component="voice",
                operation="reply",
                outcome=outcome,
                duration_ms=duration_ms,
                owned_failure=True,
            )

            # The callback's control frame is queued after every frame emitted while
            # cancellation unwinds, so a newer request cannot inherit stale output.
            if provider_settled is not None:
                await self._stop_provider(generation, provider_settled)
            # A new start clears the relay's private buffer before the canonical write.
            await self.push_frame(LLMFullResponseStartFrame())
            if fallback_reply is None:
                note = reply_deadline_note(self._get_language())
            else:
                fallback, end.metadata[_GUARDED_REPLY_KEY] = fallback_reply()
                note = fallback.text
                end.metadata[_SAFETY_ACTION] = fallback.safety_action
            await self.push_frame(LLMTextFrame(text=note))
            await self.push_frame(end)
        finally:
            async with self._turn_lock:
                if self._deadline_task is asyncio.current_task():
                    self._deadline_task = None

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if direction != FrameDirection.DOWNSTREAM:
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, _ForegroundReplyProviderSettledFrame):
            async with self._turn_lock:
                if self._provider_settled is frame.settled:
                    self._provider_settled = None
                    self._suppress_provider_frames = False
                self._owned_interruption_ids.discard(frame.interruption_id)
                frame.settled.set()
            return

        if (
            isinstance(frame, InterruptionFrame)
            and id(frame) in self._owned_interruption_ids
        ):
            return

        if _canonical_reply_recovery(frame) is not None:
            # A stored reply voiced again from the store: no provider generation.
            await self.push_frame(frame, direction)
            return

        response_frame = isinstance(
            frame,
            (LLMFullResponseStartFrame, LLMTextFrame, LLMFullResponseEndFrame),
        )
        # Deadline cancellation can make a non-cooperative provider emit while
        # `_finish_at_deadline` holds the turn lock. This fast path both rejects
        # those frames and lets the provider's cancellation unwind without a lock cycle.
        if response_frame and (
            self._suppress_provider_frames or not self._active
            or self._provider_token is None
            or frame.metadata.get(_PROVIDER_REQUEST_TOKEN) != self._provider_token
        ):
            return

        if isinstance(frame, InterruptionFrame):
            # Stop audible output immediately, but keep owning the provider
            # until a successor request exists. VAD can emit an interruption
            # for the very turn whose reply has just started; disowning it here
            # leaves that caller with neither the reply nor the deadline.
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, (CancelFrame, EndFrame, ErrorFrame)):
            await self._abort()
            await self.push_frame(frame, direction)
            return

        if not response_frame:
            await self.push_frame(frame, direction)
            return

        async with self._turn_lock:
            if self._suppress_provider_frames:
                return
            if self._active:
                if isinstance(frame, LLMFullResponseStartFrame):
                    self._response_started = True
                elif isinstance(frame, LLMTextFrame):
                    self._has_text = self._has_text or bool(frame.text.strip())
                else:
                    self._active = False
                    self._active_user_pseq = None
                    self._cancel_deadline()
                    self._retired(frame)
                    # Retired, it is the relay's to record or report lost: past here an
                    # interruption cancelling this task must not keep it from the relay.
                    await asyncio.shield(self.push_frame(frame, direction))
                    self._idle_event.set()
                    return
            await self.push_frame(frame, direction)


_CONTINUATION_NOTE: Final = (
    "[The user sent multiple consecutive voice messages as one continuous thought. "
    "Answer all of them together in one cohesive reply.]"
)


def _is_continuation_note(message: LLMContextMessage) -> bool:
    return (
        isinstance(message, dict)
        and message.get("role") == "system"
        and message.get("content") == _CONTINUATION_NOTE
    )


def _carry_the_held_notes(
    frame: _ReplyRequestFrame, held: _ReplyRequestFrame | None, *, notes_allowed: bool
) -> None:
    """A request that took a held reply over asks what that one asked too: the tone
    notes it carried, each before its own message, and, after voice, one single
    continuation note ahead of the first piece of the coalesced thought."""
    if held is None or not isinstance(frame.context, DialogueContext):
        return
    context = frame.context
    if notes_allowed and isinstance(held.context, DialogueContext):
        noted = {row for row, _note in context.notes()}
        for row, note in held.context.notes():
            if _is_continuation_note(note):
                continue
            if row not in noted and context.note_before(row, deepcopy(note)):
                noted.add(row)
        anchored = {anchor.turn_id for anchor in frame.emotion_anchors}
        frame.emotion_anchors = (
            *frame.emotion_anchors,
            *(anchor for anchor in held.emotion_anchors if anchor.turn_id not in anchored),
        )
    earliest_candidates = [
        r
        for r in (
            *(t.row for t in held.voice_turns),
            *(t.row for t in frame.voice_turns),
            held.history_through_row,
        )
        if r is not None
    ]
    first = min(earliest_candidates) if earliest_candidates else None
    if (
        held.metadata.get("therapy.client_turn_ids")
        and first is not None
        and held.history_through_row != frame.history_through_row
        and context.holds(first)
    ):
        context.discard_matching_notes(_is_continuation_note)
        context.note_before(first, {"role": "system", "content": _CONTINUATION_NOTE})


@dataclass(frozen=True, slots=True)
class _GuardedVoiceReply:
    generate: Callable[[float], Awaitable[tuple[QualifiedReply, str | None]]]
    fallback_reply: Callable[[], tuple[QualifiedReply, str | None]]


class _ForegroundReplyDeadline(FrameProcessor):
    """The dispatch barrier, immediately before each canonical LLM request: arm reply
    finalization for the request's generation, then bring the context up to date with
    the store (R34), whichever path the reply came by, and hand the provider its own
    ordinary copy of the request. A request the finalizer drops is handed to
    `on_dropped` by its generation."""

    def __init__(
        self,
        finalizer: _ForegroundReplyFinalizer,
        *,
        reconcile: Callable[[LLMContextFrame], Awaitable[None]],
        guarded_provider: Callable[[LLMContextFrame], Awaitable[_GuardedVoiceReply | None]] | None = None,
        admit: Callable[[int], Awaitable[bool]] | None = None,
        prepare_shared: Callable[[int, _ReplyRequestFrame], Awaitable[bool]] | None = None,
        dispatch_reconnect: Callable[[int], bool] | None = None,
        on_dropped: Callable[[int, int | None], Awaitable[None]] | None = None,
        floor: FloorHoldPark | None = None,
        floor_holds: Callable[[int], bool] = lambda _generation: False,
        floor_held: Callable[[int], None] = lambda _generation: None,
        notes_allowed: Callable[[], bool] = lambda: True,
        typed_request_arrived: Callable[[], None] = lambda: None,
        barged_in: Callable[[Iterable[object]], tuple[_BargedInReply, ...]] = lambda _turns: (),
        prior_barged_in: Callable[[], tuple[_BargedInReply, ...]] = lambda: (),
        prepare_voice_reply: Callable[[_ReplyRequestFrame], tuple[Frame, ...]] | None = None,
        is_generation_open: Callable[[int], bool] = lambda _generation: False,
        has_pending_delivery: Callable[[], bool] = lambda: False,
        active_later_http_turns: Callable[[int], Awaitable[tuple[int, ...]]] | None = None,
    ) -> None:
        _initialize_frame_processor(self)
        self._typed_request_arrived = typed_request_arrived
        #: The replies the owner talked over with these turns, taken for their request.
        self._barged_in = barged_in
        self._prior_barged_in = prior_barged_in
        self._is_generation_open = is_generation_open
        self._has_pending_delivery = has_pending_delivery
        self._active_later_http_turns = active_later_http_turns
        self._floor = floor
        self._floor_holds = floor_holds
        self._floor_held = floor_held
        self._notes_allowed = notes_allowed
        self._finalizer = finalizer
        self._reconcile = reconcile
        self._guarded_provider = guarded_provider
        self._admit = admit
        self._prepare_shared = prepare_shared
        self._prepare_voice_reply = prepare_voice_reply
        self._dispatch_reconnect = dispatch_reconnect
        self._on_dropped = on_dropped

    def _carry_what_it_took_over(
        self, generation: int, frame: _ReplyRequestFrame, replaced: int | None = None,
    ) -> None:
        taken = self._finalizer.taken_from_the_floor
        held = None if taken is None else taken.request
        previous = None if self._floor is None or replaced is None else self._floor.snapshot(replaced)
        if held is None and previous is None:
            return
        if held is not None:
            _carry_the_held_notes(frame, held, notes_allowed=self._notes_allowed())
            carried = {reply.assistant_turn_id for reply in frame.barged_in}
            frame.barged_in = (
                *frame.barged_in,
                *(r for r in held.barged_in if r.assistant_turn_id not in carried),
            )
        if frame.voice_turns:
            parents = [request for request in (held, previous) if request and request.voice_turns]
            parents.sort(key=lambda request: request.voice_turns[0].row)
            if parents:
                turns = {turn.row: turn for request in (*parents, frame) for turn in request.voice_turns}
                frame.voice_turns = tuple(turns[row] for row in sorted(turns))
                frame.voice_language_base = parents[0].voice_language_base
        if self._floor is not None:
            self._floor.amend(generation, frame)

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        entered_at = time.monotonic()
        token = uuid.uuid4().hex
        await super().process_frame(frame, direction)
        if direction == FrameDirection.DOWNSTREAM and isinstance(
            frame, LLMContextFrame
        ):
            generation = _reply_generation(frame)
            if frame.metadata.pop(_TYPED_REQUEST, False):
                self._typed_request_arrived()
            if isinstance(frame, _ReplyRequestFrame):
                frame.barged_in = (
                    *frame.barged_in,
                    *self._barged_in(frame.metadata.get("therapy.client_turn_ids") or ()),
                )
            if (
                self._floor is not None
                and generation is not None
                and isinstance(frame, _ReplyRequestFrame)
                and not isinstance(frame, _ReconnectCourtesyRequestFrame)
            ):
                self._floor.remember(generation, frame)
                if (
                    frame.metadata.get(_FLOOR_LET_GO) is not True
                    and self._floor_holds(generation)
                    and await self._finalizer.hold_unbegun(
                        generation, lambda: self._floor_holds(generation)
                    )
                ):
                    self._floor_held(generation)
                    self._carry_what_it_took_over(generation, frame)
                    return
            if (
                generation is not None
                and frame.metadata.get(_FLOOR_LET_GO) is True
                and await self._finalizer.yield_to_a_newer_request(generation)
            ):
                return
            incoming_pseq: int | None = None
            if isinstance(frame, _ReplyRequestFrame):
                voice_pseqs = [
                    vt.presentation_seq
                    for vt in frame.voice_turns
                    if vt.presentation_seq is not None
                ]
                if voice_pseqs:
                    incoming_pseq = min(voice_pseqs)
                else:
                    raw_order = frame.metadata.get(_ANSWERED_TURN_ORDER)
                    if isinstance(raw_order, tuple):
                        order_items = cast(tuple[object, ...], raw_order)
                        if len(order_items) >= 3 and isinstance(order_items[2], int):
                            incoming_pseq = order_items[2]
                if frame.voice_turns and incoming_pseq is not None:
                    delivery_wait_deadline = time.monotonic() + FOREGROUND_REPLY_DEADLINE_S
                    while True:
                        streaming, active_pseq, active_gen = (
                            self._finalizer.streaming_state()
                        )
                        if not (
                            streaming
                            and active_pseq is not None
                            and incoming_pseq < active_pseq
                        ):
                            break
                        await self._finalizer.wait_until_idle()
                        if active_gen is not None:
                            while (
                                self._is_generation_open(active_gen)
                                and time.monotonic() < delivery_wait_deadline
                            ):
                                await asyncio.sleep(0.01)
                    # Also wait for any already-committed earlier reply whose frames
                    # are still travelling downstream to the shared assistant context.
                    while (
                        self._has_pending_delivery()
                        and time.monotonic() < delivery_wait_deadline
                    ):
                        await asyncio.sleep(0.01)
                    if self._active_later_http_turns is not None:
                        http_wait_deadline = time.monotonic() + FOREGROUND_REPLY_DEADLINE_S
                        reserved_later: tuple[int, ...] = ()
                        while True:
                            read_delay = _CONTEXT_RECONCILE_RETRY_BASE_S
                            read_ok = False
                            for attempt in range(1, _CONTEXT_RECONCILE_ATTEMPTS + 1):
                                try:
                                    reserved_later = await self._active_later_http_turns(
                                        incoming_pseq
                                    )
                                    read_ok = True
                                    break
                                except (OSError, sqlite3.Error) as read_error:
                                    emit_event(
                                        "voice.reservation_check_failed",
                                        severity=logging.WARNING,
                                        component="voice",
                                        operation="reservation_check",
                                        outcome="retry"
                                        if attempt < _CONTEXT_RECONCILE_ATTEMPTS
                                        else "degraded",
                                        error_type=type(read_error).__name__,
                                        retry_count=attempt,
                                    )
                                    if attempt < _CONTEXT_RECONCILE_ATTEMPTS:
                                        await asyncio.sleep(read_delay)
                                        read_delay = min(
                                            read_delay * 2,
                                            _CONTEXT_RECONCILE_RETRY_MAX_S,
                                        )
                            if not read_ok:
                                reserved_later = ()
                                break
                            if not reserved_later or time.monotonic() >= http_wait_deadline:
                                break
                            await asyncio.sleep(0.02)
                        if reserved_later:
                            frame.history_excluding_rows = (
                                frame.history_excluding_rows | frozenset(reserved_later)
                            )
            initial_covered = (
                tuple(
                    r
                    for r in frame.covered_turn_ids
                    if r not in frame.history_excluding_rows
                )
                if isinstance(frame, _ReplyRequestFrame)
                else ()
            )
            stage_pending = getattr(self._finalizer, "stage_pending_request_frame", None)
            if callable(stage_pending) and isinstance(frame, _ReplyRequestFrame):
                stage_pending(generation, frame)
            try:
                admitted = await self._finalizer.begin(
                    generation, may_replace=not isinstance(frame, _ReconnectCourtesyRequestFrame),
                    covered_turn_ids=initial_covered,
                    boundary_entered_at=entered_at, provider_token=token,
                )
            finally:
                if callable(stage_pending):
                    stage_pending(None, None)
            if not admitted:
                if generation is not None and self._on_dropped is not None:
                    deferred = (
                        frame.history_through_row if isinstance(frame, _ReconnectCourtesyRequestFrame) else None
                    )
                    await self._on_dropped(generation, deferred)
                return
            epoch = self._finalizer.dispatch_epoch
            if epoch is None:
                return
            set_pseq = getattr(self._finalizer, "set_active_user_pseq", None)
            if callable(set_pseq):
                set_pseq(epoch, incoming_pseq)
            set_pending_frame = getattr(self._finalizer, "set_pending_request_frame", None)
            if callable(set_pending_frame) and isinstance(frame, _ReplyRequestFrame):
                set_pending_frame(epoch, frame)
            if generation is not None and isinstance(frame, _ReplyRequestFrame):
                self._carry_what_it_took_over(generation, frame, self._finalizer.replaced_generation)
            await self._reconcile(frame)
            if epoch != self._finalizer.dispatch_epoch:
                return
            if (
                isinstance(frame, _ReconnectCourtesyRequestFrame)
                and generation is not None and self._admit is not None
            ):
                if not await self._admit(generation):
                    await self._finalizer.withdraw_dispatch(epoch)
                    return
                if epoch != self._finalizer.dispatch_epoch:
                    return
                if self._dispatch_reconnect is not None and not self._dispatch_reconnect(generation):
                    await self._finalizer.withdraw_dispatch(epoch)
                    return
            if (
                generation is not None and self._prepare_shared is not None
                and isinstance(frame, _ReplyRequestFrame)
            ):
                if not await self._prepare_shared(generation, frame):
                    await self._finalizer.withdraw_dispatch(epoch)
                    return
                if epoch != self._finalizer.dispatch_epoch:
                    return
                if callable(set_pending_frame):
                    set_pending_frame(epoch, None)
                set_covered = getattr(self._finalizer, "set_covered_turn_ids", None)
                if callable(set_covered):
                    set_covered(epoch, frame.covered_turn_ids)
            # W0-3: replacing a reconnect courtesy releases U1's courtesy claim without
            # deleting U1 from V2's LLM conversation history (the user sees U1 above V2).
            if isinstance(frame, _ReplyRequestFrame) and self._prepare_voice_reply is not None:
                output = self._prepare_voice_reply(frame)
                self._finalizer.voice_reply_language = frame.voice_reply_language
                if generation is not None and self._floor is not None:
                    snapshot = self._floor.snapshot(generation)
                    if snapshot is not None:
                        snapshot.voice_language_base = frame.voice_language_base
                        if _POLICY_USER_TURN in frame.metadata:
                            snapshot.metadata[_POLICY_USER_TURN] = frame.metadata[_POLICY_USER_TURN]
                for settings in output:
                    await self.push_frame(settings, direction)
            frame = _provider_request(frame, prior_barged_in=self._prior_barged_in())
            if self._guarded_provider is not None:
                guarded = await self._guarded_provider(frame)
                if guarded is not None:
                    self._finalizer.dispatch_guarded(
                        epoch, guarded.generate, fallback_reply=guarded.fallback_reply,
                    )
                    return
            if not self._finalizer.dispatch_provider(epoch):
                return
            frame.metadata[_PROVIDER_REQUEST_TOKEN] = token
        await self.push_frame(frame, direction)


class BotTextRelay(FrameProcessor):
    """Relay only replies in TheraPy's supported output languages.

    The relay reads the language off the reply itself, which means holding
    words back until there are enough of them to read. Holding the *whole*
    reply is the tempting way to do that and it costs the owner every second
    the model spends on the sentences after the first — measured at six, sat
    through in silence, on top of the twenty the model already took to start.

    So it holds only as far as the first finished sentence. That is enough to
    judge the language by, and from there the words go out as they arrive.
    """

    def __init__(
        self,
        get_language: Callable[[], str],
        get_modality: Callable[[], str] = lambda: "unknown",
        recorder: Callable[[str, VoiceReplyRecovery | None, int | None, tuple[int, ...], bool], RecordedReply]
        | None = None,
        get_pinned: Callable[[], str | None] = lambda: None,
        persona: str | None = None,
        pc_id: str = "",
        clock: TurnClock | None = None,
        answer_handed_on: Callable[[], None] = lambda: None,
        may_stream: Callable[[], bool] = lambda: True,
        before_record: Callable[
            [VoiceReplyRecovery | None, int | None], Awaitable[None]
        ]
        | None = None,
        after_record: Callable[[PersistedVoiceTurn | None, str | None], Awaitable[None]]
        | None = None,
        reply_ended: Callable[[int, bool], None] | None = None,
        interrupted: Callable[[int], None] | None = None,
        parked_answer_handed_on: Callable[[int], None] | None = None,
        synthesis_handed_on: Callable[[_SynthesisExecutionFrame], None] | None = None,
        *,
        initial_tts_language: str = DEFAULT_LANGUAGE,
        on_reply_language: Callable[[str], None] = lambda _language: None,
        hold_for_the_floor: Callable[[int, _StagedReply], bool] | None = None,
    ) -> None:
        _initialize_frame_processor(self)
        #: Asked, on the loop and without waiting, whether a finished reply waits for
        #: the owner, who holds the floor: taken there whole, it is not recorded here.
        self._hold_for_the_floor = hold_for_the_floor
        self._held_for_the_floor: int | None = None
        self._turn_clock = clock or TurnClock()
        #: Told the language each finished reply actually came back in.
        self._on_reply_language = on_reply_language
        #: Told of each interruption past here, by its identity, once it has cut off
        #: what it cut off here: what this relay handed on before it is ahead of it.
        self._interrupted = interrupted
        #: Told of each requested reply's end once this relay is done with it, by its
        #: generation: handed on (True), or cut off short of that, whether still
        #: queued, being recorded or being handed on (False).
        self._reply_ended = reply_ended
        #: Ends of requested replies queued here, by generation, in arrival order.
        self._ends_queued: list[int] = []
        #: For each interruption queued here, the ends queued ahead of it.
        self._ends_ahead_of: dict[int, tuple[int, ...]] = {}
        #: Awaited on this loop just before a reply is stored, under that reply's
        #: boundary: where a test seam can hold a written, uncommitted reply.
        self._before_record = before_record
        #: Awaited on this loop once it is stored, before it is voiced: where a test
        #: seam can hold a stored reply short of its landing.
        self._after_record = after_record
        #: Tells whoever finishes the reply downstream that one is on its way,
        #: before it is queued, so it is never nobody's between here and there.
        self._answer_handed_on = answer_handed_on
        self._parked_answer_handed_on = parked_answer_handed_on
        self._synthesis_handed_on = synthesis_handed_on
        self._may_stream = may_stream
        #: The conversation these words belong to, carried on every one of them.
        #: A reply can be decided long after the owner has given up and opened a
        #: new conversation — most of all the refusal of a turn nothing came of,
        #: which waits for the server to genuinely stop working before it speaks.
        #: Landing that in the conversation they are looking at now would have
        #: the companion apologising for something never said in it.
        self._pc_id = pc_id
        self._parts: list[str] = []
        self._persona = persona
        self._get_language = get_language
        self._tts_language: str | None = initial_tts_language
        self._get_modality = get_modality
        self._get_pinned = get_pinned
        self._recorder = recorder
        self._buffering = False
        self._buffered_start: LLMFullResponseStartFrame | None = None
        self._reply_in_flight = False
        #: The model has finished but its reply is still being stored and handed
        #: downstream; an owner leaving now still has an answer coming.
        self._handing_on = False
        self._reply_sequence = 0
        #: Set once the opening sentence has been judged and let through; from
        #: then on the rest of the reply follows it straight out.
        self._speaking = False
        #: Monotonic reading taken when this reply's TTS audio began, so the
        #: tail's duration can be reported server-side. Cleared with the rest of
        #: the reply in `_begin_reply`.
        self._tts_started_at: float | None = None
        #: Set when that opening sentence was in a language I cannot speak.
        #: Nothing more goes out; the end of the reply says so instead.
        self._withheld = False
        #: How much of the reply has already gone downstream, so the end knows
        #: what is left rather than saying any of it twice.
        self._spoken_chars = 0
        self._reply_language: str | None = None
        #: See `_begin_reply`, which is the only other place this is set.
        self._timed_first_word = False

    @property
    def reply_in_flight(self) -> bool:
        """Return whether a reply is being written or not yet handed downstream."""
        return self._reply_in_flight or self._handing_on

    @property
    def reply_has_words(self) -> bool:
        """Return whether the reply in flight has a word written or handed on."""
        return self._handing_on or (
            self._reply_in_flight and any(part.strip() for part in self._parts)
        )

    def departure_phase(self) -> tuple[str, int] | None:
        """Separate writing from the bounded handoff of the same response."""
        if self._handing_on:
            return "commit", self._reply_sequence
        return ("relay", self._reply_sequence) if self._reply_in_flight else None

    @property
    def holds_whole_replies(self) -> bool:
        """Whether every reply is held whole until it is stored, none of it streamed
        ahead of its record (`may_stream` false)."""
        return not self._may_stream()

    async def queue_frame(
        self,
        frame: Frame,
        direction: FrameDirection = FrameDirection.DOWNSTREAM,
        callback: FrameCallback | None = None,
    ) -> None:
        # Queue order is processing order: an interruption flushes exactly the ends
        # queued ahead of it that have not started (`_report_flushed_ends`).
        if direction == FrameDirection.DOWNSTREAM:
            if isinstance(frame, InterruptionFrame):
                self._ends_ahead_of[id(frame)] = tuple(self._ends_queued)
            elif (
                isinstance(frame, LLMFullResponseEndFrame)
                and (generation := _reply_generation(frame)) is not None
            ):
                self._ends_queued.append(generation)
        await super().queue_frame(frame, direction, callback)

    def _report_flushed_ends(self, interruption: InterruptionFrame) -> None:
        """The ends this interruption flushed, never started, are cut off."""
        for generation in self._ends_ahead_of.pop(id(interruption), ()):
            if generation in self._ends_queued:
                self._ends_queued.remove(generation)
                if self._reply_ended is not None:
                    self._reply_ended(generation, False)

    async def _record(self, text: str, end: LLMFullResponseEndFrame) -> RecordedReply:
        """Store the finished reply on a worker thread, both paths alike: a recovery's
        canonical words, or the reply of its own request's generation, which its end
        carries.

        `before_record` runs first, here on the loop: once the recorder's thread
        has the reply, cancelling its waiter would no longer stop the commit.
        """
        recorder = self._recorder
        if recorder is None:
            return _ParkedReply(expects_audio=end.skip_tts is not True)
        recovery, generation = _canonical_reply_recovery(end), _reply_generation(end)
        if self._before_record is not None:
            await self._before_record(recovery, generation)
        persisted = await run_in_thread(
            WorkloadClass.REALTIME, recorder, text, recovery, generation,
            cast(tuple[int, ...], end.metadata.get("therapy.covered_turn_ids", ())),
            end.metadata.get(_SAFETY_ACTION) is True,
        )
        if self._after_record is not None:
            requested_voice = end.metadata.get(_VOICE_REPLY_LANGUAGE)
            await self._after_record(
                persisted if isinstance(persisted, PersistedVoiceTurn) else None,
                requested_voice if isinstance(requested_voice, str) else None,
            )
        return persisted

    async def give_the_stored_answer(self, stored: SupersededReply) -> None:
        """Show the page the answer the store holds for the turn this reply lost, on
        the transcript path every reply takes, with its voice once that is published."""
        message: dict[str, object] = {
            "type": "transcript",
            "role": "assistant",
            "language": stored.language,
            "text": stored.text,
            "pc_id": self._pc_id,
            "id": stored.turn_id,
            "session_id": stored.session_id,
        }
        if stored.has_audio:
            message["has_audio"] = True
        if stored.reply_to_voice_turn_ids:
            message["reply_to_voice_turn_ids"] = list(stored.reply_to_voice_turn_ids)
        replay = OutputTransportMessageUrgentFrame(message=message)
        replay.metadata["therapy.display_replay"] = True
        await self.push_frame(replay)
        _count_data_channel("transcript", "sent")

    def _begin_reply(self) -> None:
        """Forget the last reply completely before taking in the next one."""
        self._parts = []
        self._buffering = True
        self._speaking = False
        self._withheld = False
        self._spoken_chars = 0
        self._reply_language = None
        #: Whether the clock has been told the model started writing. The `llm`
        #: stage is that first word arriving, and only the first one is it.
        self._timed_first_word = False

    def _finished_sentence(self, pending: str) -> str | None:
        """The part of what has arrived that is safe to start saying, if any."""
        if len(pending.strip()) < _ENOUGH_TO_JUDGE_CHARS:
            return None
        cut = max(pending.rfind(ending) for ending in _SENTENCE_ENDINGS)
        if cut < 0:
            return None
        return pending[: cut + 1]

    async def _set_tts_language(self, language: str, direction: FrameDirection) -> None:
        if language != self._tts_language:
            await self.push_frame(tts_settings_for(language, self._persona), direction)
            self._tts_language = language

    def _language_of(self, text: str) -> tuple[str, bool]:
        """Read a reply's language, and say whether I can speak it as asked."""
        expected = self._get_language()
        if expected not in LANGUAGE_ENUM:
            expected = "en"
        actual = label_language(text, fallback=expected)
        pinned = self._get_pinned()
        mismatch = actual not in LANGUAGE_ENUM or (
            pinned is not None and actual != pinned
        )
        return actual, mismatch

    async def _start_speaking_if_ready(self, direction: FrameDirection) -> None:
        """Let the opening sentence out, once there is one worth judging."""
        opening = self._finished_sentence("".join(self._parts))
        if opening is None:
            return
        actual, mismatch = self._language_of(opening)
        if mismatch:
            # Say none of it. What is wrong with the reply is a property of the
            # whole reply, and the end of it is where I answer for that.
            self._withheld = True
            return
        self._reply_language = actual
        await self._set_tts_language(actual, direction)
        if self._buffered_start is not None:
            await self.push_frame(self._buffered_start, direction)
            self._buffered_start = None
        await self.push_frame(LLMTextFrame(text=opening), direction)
        # The hold is over: everything since the model's first word was this
        # relay waiting for a sentence long enough to read the language off.
        self._turn_clock.mark("reply_gate")
        self._spoken_chars = len(opening)
        self._speaking = True
        # The opening sentence is out and Kokoro is synthesizing the rest: this
        # is the moment the reply's audio began, observed server-side. Only
        # emitted when this is genuinely a new speak episode (a reply that had
        # nothing audible to say, or a reply the language check withheld, never
        # reached here).
        emit_event(
            "voice.tts_started",
            component="voice",
            operation="tts",
            outcome="started",
        )
        self._tts_started_at = clock.now()

    async def _say_what_is_left(self, direction: FrameDirection) -> bool:
        """Send on the part of the reply that has arrived but not gone out."""
        pending = "".join(self._parts)
        unsaid = pending[self._spoken_chars :]
        self._spoken_chars = len(pending)
        if not unsaid:
            return False
        await self.push_frame(LLMTextFrame(text=unsaid), direction)
        return True

    async def _finish_spoken_reply(
        self, text: str, frame: LLMFullResponseEndFrame, direction: FrameDirection
    ) -> None:
        """Close off a reply whose opening was already spoken.

        What is left is the tail nobody has heard yet, the whole of it for the
        screen and the history, and the frame that says the reply is over —
        plus one thing the opening could not settle: what the finished reply
        actually is.
        """
        from therapy.observability.model import LanguageGroup, Modality, normalize_enum
        from therapy.observability.telemetry import record_metric

        # The opening settled which voice speaks, and that is committed — audio
        # has to start before the reply is finished. It does not settle what the
        # reply IS. A model that opens with a stage direction hands that
        # decision one English word: "Listening... (pauses for 30 seconds)"
        # ahead of a wholly Spanish answer put the opening at "Listening.", and
        # the whole Spanish reply went to the client tagged en while the text
        # itself reads as Spanish at confidence 1.000 (2026-07-29). This frame
        # carries the entire reply, so the entire reply is what names it; the
        # spoken verdict stands only where the finished text says nothing.
        spoken_language = self._reply_language or "en"
        reply_language = label_language(text, fallback=spoken_language)
        if reply_language not in LANGUAGE_ENUM:
            reply_language = spoken_language
        self._on_reply_language(reply_language)
        record_metric(
            "therapy_conversation_turns_total",
            1,
            {
                "modality": normalize_enum(
                    self._get_modality(), Modality, Modality.UNKNOWN
                ).value,
                "language_group": normalize_enum(
                    reply_language, LanguageGroup, LanguageGroup.UNKNOWN
                ).value,
                "outcome": "success" if text else "incomplete",
            },
        )
        persisted = await self._record(text, frame)
        # TTS may still have text to synthesize when the end frame flushes it.
        await self._set_tts_language(spoken_language, direction)
        if isinstance(persisted, SupersededReply):
            # Another answer to the turn is the one stored: say no more of this one,
            # and give the page that answer in its place.
            await self.give_the_stored_answer(persisted)
            await self.push_frame(frame, direction)
            self._tts_started_at = None
            self._begin_reply()
            return
        if isinstance(persisted, WithdrawnReply):
            # Let go of before its record: what was said stands, nothing more is.
            await self.push_frame(frame, direction)
            self._tts_started_at = None
            self._begin_reply()
            return
        if isinstance(persisted, _ParkedReply):
            persisted = None
        if persisted is not None:
            frame.metadata[_STORED_REPLY] = persisted.id
        message: dict[str, object] = {
            "type": "transcript",
            "role": "assistant",
            "language": reply_language,
            "text": text,
            "pc_id": self._pc_id,
        }
        if frame.metadata.get(_SAFETY_ACTION) is True:
            message["safety_action"] = True
        if persisted is not None:
            message.update(
                {
                    "id": persisted.id,
                    "session_id": persisted.session_id,
                    "audio_pending": persisted.expects_audio,
                    "_audio_claim": persisted.audio_claim,
                    "_synthesis_id": persisted.synthesis_id,
                }
            )
            if persisted.reply_to_voice_turn_ids:
                message["reply_to_voice_turn_ids"] = list(persisted.reply_to_voice_turn_ids)
            self._answer_handed_on()
        await self.push_frame(OutputTransportMessageUrgentFrame(message=message))
        if persisted is None and self._parked_answer_handed_on is not None:
            generation = _reply_generation(frame)
            if generation is not None:
                self._parked_answer_handed_on(generation)
        _count_data_channel("transcript", "sent")
        _record_reply_words_sent(text)
        await self._say_what_is_left(direction)
        await self.push_frame(frame, direction)
        # The tail has reached the peer: this reply's audio episode is done.
        # Its duration is the whole speak turn, from the opening sentence out to
        # the last sample — exactly the window a stalled TTS tail would widen.
        if self._tts_started_at is not None:
            duration_s = clock.measure(self._tts_started_at)
            if duration_s is None:
                # The interval is UNKNOWN, not zero — count it and stay silent
                # rather than publishing a false "instant" tail.
                clock.record_clock_refusal()
            else:
                emit_event(
                    "voice.tts_completed",
                    component="voice",
                    operation="tts",
                    outcome="completed",
                    duration_ms=duration_s * 1000,
                )
            self._tts_started_at = None
        self._begin_reply()

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        if (
            isinstance(frame, LLMFullResponseEndFrame)
            and direction == FrameDirection.DOWNSTREAM
        ):
            generation = _reply_generation(frame)
            if generation in self._ends_queued:
                self._ends_queued.remove(generation)
            self._handing_on = True
            handed_on = False
            try:
                await self._relay_frame(frame, direction)
                handed_on = True
            finally:
                self._handing_on = False
                held = generation is not None and self._held_for_the_floor == generation
                self._held_for_the_floor = None
                # Held for the floor, it is neither handed on nor cut off: still owed.
                if generation is not None and self._reply_ended is not None and not held:
                    self._reply_ended(generation, handed_on)
            return
        await self._relay_frame(frame, direction)

    async def _relay_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if (
            isinstance(frame, InterruptionFrame)
            and direction == FrameDirection.DOWNSTREAM
        ):
            self._report_flushed_ends(frame)
            if self._interrupted is not None:
                self._interrupted(id(frame))
        # An error belongs here with the three that stop a reply, because it
        # stops one too: the model's connection drops, this frame comes down the
        # pipeline, and without it the reply is in flight for the rest of the
        # session. Nothing else clears the flag — so the backstop that exists to
        # always tell the owner something is told, every quarter second forever,
        # that their answer is still being written, and so is every turn they
        # take afterwards, because the flag is the conversation's and not the
        # turn's. One dropped connection, and the app has stopped answering.
        #
        # Cleared whether or not the error was fatal. A reply that really is
        # still coming re-arms this on its next word, which costs it one poll of
        # patience; a reply that is not coming is otherwise waited on forever.
        if isinstance(frame, (InterruptionFrame, CancelFrame, EndFrame, ErrorFrame)):
            # Named question: when a reply dies partway through, which of these
            # four killed it? All four converge here and the difference matters
            # -- an interruption is the owner's doing, a cancel is ours, an end
            # is an orderly close, an error is the provider's. Reported only
            # when there was a reply to stop, so an ordinary hang-up with
            # nothing in flight stays silent.
            if self._reply_in_flight:
                emit_event(
                    "voice.reply_stopped",
                    component="voice",
                    operation="reply",
                    outcome=type(frame).__name__,
                )
                # Only a genuine provider error is a TTS failure. An
                # interruption, cancel and end are the owner's doing, ours, or
                # an orderly close — none of them belongs in `voice.tts_failed`,
                # which exists to count audio tails that died mid-synthesis
                # rather than replies the app decided not to finish. Matches the
                # `voice.reply_stopped` outcome convention: the frame's own type
                # names the killing cause, and only ErrorFrame is the provider's.
                if isinstance(frame, ErrorFrame) and self._tts_started_at is not None:
                    duration_s = clock.measure(self._tts_started_at)
                    self._tts_started_at = None
                    emit_event(
                        "voice.tts_failed",
                        severity=logging.ERROR,
                        component="voice",
                        operation="tts",
                        outcome="failed",
                        duration_ms=duration_s * 1000
                        if duration_s is not None
                        else None,
                        error_type=getattr(frame, "error", None),
                        owned_failure=True,
                    )
            self._reply_in_flight = False
            # Cut off or not, nobody is left waiting on an answer I am no
            # longer writing, so the work deferred for their sake is released.
            attention.the_owner_was_answered()
            # A reply cut off partway through is not a reply to go on adding
            # to: whatever comes next belongs to the next one.
            self._begin_reply()
        if direction != FrameDirection.DOWNSTREAM:
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, _WithdrawnFloorReplyFrame):
            # Held for the floor before it finished: nothing of it is kept here.
            self._reply_in_flight = False
            self._buffering = False
            self._buffered_start = None
            self._begin_reply()
            return

        if isinstance(frame, TTSUpdateSettingsFrame):
            # Pipecat converts the language to its Kokoro code in place.
            delta = frame.delta
            language = delta.language if isinstance(delta, KokoroTTSSettings) else None
            await self.push_frame(frame, direction)
            self._tts_language = (
                language if frame.service is None and isinstance(language, str) else None
            )
            return

        if isinstance(frame, LLMFullResponseStartFrame):
            self._reply_sequence += 1
            self._reply_in_flight = True
            self._begin_reply()
            self._buffered_start = frame
            return
        elif isinstance(frame, LLMTextFrame):
            if not self._reply_in_flight:
                self._reply_sequence += 1
            if not self._timed_first_word:
                # Our own time to first token: measured from the request this
                # pipeline made, not from whenever the provider's client
                # happened to open its stream.
                self._timed_first_word = True
                self._turn_clock.mark("llm")
            self._reply_in_flight = True
            self._parts.append(frame.text)
            # Some Pipecat providers omit FullResponseStart; never let an
            # unvalidated chunk reach TTS in that framing variant.
            self._buffering = True
            if self._speaking:
                # The opening sentence has been judged and this reply is one I
                # can say, so there is nothing left to wait for. Sent as
                # everything not yet said rather than as this piece alone,
                # because the cut after that opening sentence usually lands
                # mid-whitespace and the words either side of it have to stay
                # apart — "necessary.How did" is not what anyone wrote.
                await self._set_tts_language(
                    self._reply_language or DEFAULT_LANGUAGE, direction
                )
                await self._say_what_is_left(direction)
                return
            if not self._withheld and self._may_stream():
                await self._start_speaking_if_ready(direction)
            return
        elif isinstance(frame, LLMFullResponseEndFrame):
            self._reply_in_flight = False
            # The answer is written. Speaking it is the voice's work and not
            # the model's, so anything held back for the owner's sake has the
            # machine again from here.
            attention.the_owner_was_answered()
            text = "".join(self._parts).strip()
            if self._speaking:
                await self._finish_spoken_reply(text, frame, direction)
                return
            self._parts = []
            expected_language = self._get_language()
            if expected_language not in LANGUAGE_ENUM:
                expected_language = "en"
            actual_language = label_language(text, fallback=expected_language)
            # Two very different things used to be one comparison. A reply I
            # cannot speak has to go, and so does one that ignores the language
            # they asked me for outright. But with nothing pinned, the language
            # I expected is only my guess at what they were speaking — and that
            # guess is the half that gets Spanish wrong, hearing it as
            # Portuguese. Their companion's real words outrank my guess: I say
            # them, tagged honestly, rather than replacing them with a refusal
            # that is both a lie and written in the language I got wrong.
            pinned_language = self._get_pinned()
            output_mismatch = actual_language not in LANGUAGE_ENUM or (
                pinned_language is not None and actual_language != pinned_language
            )
            reply_language = expected_language if output_mismatch else actual_language
            self._on_reply_language(reply_language)
            output_text = text
            if not output_text:
                # The model returned nothing. That is my failure, not theirs,
                # but from where they sit an empty answer and being ignored are
                # the same thing — and they may have just said something hard
                # out loud. So I say I am still here and ask again. The turn is
                # still counted incomplete below, because it was: this keeps the
                # owner company without telling the dashboards a story.
                output_text = _EMPTY_REPLY_NOTES.get(
                    reply_language, _EMPTY_REPLY_NOTES["en"]
                )
            if output_mismatch:
                output_text = {
                    "en": "I can reply only in English, Spanish, or Portuguese.",
                    "es": "Solo puedo responder en inglés, español o portugués.",
                    "pt": "Só posso responder em inglês, espanhol ou português.",
                }.get(
                    expected_language,
                    "I can reply only in English, Spanish, or Portuguese.",
                )
            generation = _reply_generation(frame)
            if (
                output_text
                and generation is not None
                and self._hold_for_the_floor is not None
                and self._hold_for_the_floor(
                    generation, _StagedReply(self._buffered_start, output_text, frame)
                )
            ):
                # The owner holds the floor: the finished words wait, unrecorded, never
                # awaited here, where an interruption would cut their claim loose.
                self._held_for_the_floor = generation
                self._buffering = False
                self._buffered_start = None
                return
            from therapy.observability.model import (
                LanguageGroup,
                Modality,
                normalize_enum,
            )
            from therapy.observability.telemetry import record_metric

            record_metric(
                "therapy_conversation_turns_total",
                1,
                {
                    "modality": normalize_enum(
                        self._get_modality(), Modality, Modality.UNKNOWN
                    ).value,
                    "language_group": normalize_enum(
                        actual_language,
                        LanguageGroup,
                        LanguageGroup.UNKNOWN,
                    ).value,
                    "outcome": "success" if text else "incomplete",
                },
            )
            if output_mismatch:
                record_metric(
                    "therapy_language_transitions_total",
                    1,
                    {"kind": "reply_output", "outcome": "mismatch"},
                )
            persisted = await self._record(output_text, frame) if output_text else None
            if isinstance(persisted, SupersededReply):
                # Another answer to the turn is the one stored: this one is dropped
                # whole, its words never shown, never spoken, never in the context,
                # and the page is given the stored answer in its place.
                await self.give_the_stored_answer(persisted)
                self._buffering = False
                self._buffered_start = None
                return
            if isinstance(persisted, WithdrawnReply):
                # Let go of before its record: its turns are owed again or answered
                # elsewhere, and none of its words is said, shown or stored.
                self._buffering = False
                self._buffered_start = None
                return
            parked: _ParkedReply | None = None
            if isinstance(persisted, _ParkedReply):
                parked, persisted = persisted, None
            # The recording decision governs every completed reply.
            expects_audio = (
                persisted.expects_audio
                if persisted is not None
                else parked is not None and parked.expects_audio
            )
            if persisted is not None:
                output_text = persisted.text or output_text
                reply_language = persisted.language or reply_language
                # Which stored reply these words are, for the context's record of them.
                frame.metadata[_STORED_REPLY] = persisted.id
                if self._buffered_start is not None:
                    self._buffered_start.metadata[_STORED_REPLY] = persisted.id
            # The original start flag determined whether TTS handed an
            # unfinished fragment into the context before the recorder set mute.
            if (
                expects_audio
                or output_text != text
                or (
                    self._buffered_start is not None
                    and self._buffered_start.skip_tts is not True
                )
            ):
                frame.metadata.pop(_PARTIAL_DEADLINE, None)
            frame.skip_tts = not expects_audio
            if self._buffered_start is not None:
                self._buffered_start.skip_tts = frame.skip_tts
            await self._set_tts_language(reply_language, direction)
            if output_text:
                message: dict[str, object] = {
                    "type": "transcript",
                    "role": "assistant",
                    "language": reply_language,
                    "text": output_text,
                    "pc_id": self._pc_id,
                }
                if frame.metadata.get(_SAFETY_ACTION) is True:
                    message["safety_action"] = True
                if persisted is not None:
                    message.update(
                        {
                            "id": persisted.id,
                            "session_id": persisted.session_id,
                            "audio_pending": persisted.expects_audio,
                            "_audio_claim": persisted.audio_claim,
                            "_synthesis_id": persisted.synthesis_id,
                        }
                    )
                    if persisted.retry_user_turn_id is not None:
                        message["retry_user_turn_id"] = persisted.retry_user_turn_id
                    if persisted.reply_to_voice_turn_ids:
                        message["reply_to_voice_turn_ids"] = list(persisted.reply_to_voice_turn_ids)
                    self._answer_handed_on()
                intake_deadline_turn = frame.metadata.get("therapy.intake_deadline_turn_id")
                if isinstance(intake_deadline_turn, str):
                    message["reply_to_voice_turn_ids"] = [intake_deadline_turn]
                await self.push_frame(
                    OutputTransportMessageUrgentFrame(message=message)
                )
                if persisted is None and self._parked_answer_handed_on is not None:
                    generation = _reply_generation(frame)
                    if generation is not None:
                        self._parked_answer_handed_on(generation)
                _count_data_channel("transcript", "sent")
                _record_reply_words_sent(output_text)
            if self._buffering:
                execution: _SynthesisExecutionFrame | None = None
                if (
                    persisted is not None
                    and persisted.expects_audio
                    and persisted.synthesis_id is not None
                ):
                    execution = _SynthesisExecutionFrame(
                        turn_id=persisted.id,
                        claim_token=persisted.audio_claim,
                        execution_id=persisted.synthesis_id,
                        client_turn_id=persisted.client_turn_id,
                    )
                elif parked is not None and parked.expects_audio and output_text:
                    execution = _SynthesisExecutionFrame(
                        turn_id=None,
                        claim_token=None,
                        execution_id=f"live:{self._pc_id}:{uuid.uuid4().hex}",
                        live_owner_id=self._pc_id,
                    )
                if execution is not None:
                    await self.push_frame(
                        execution,
                        direction,
                    )
                    if self._synthesis_handed_on is not None:
                        self._synthesis_handed_on(execution)
                if self._buffered_start is not None:
                    await self.push_frame(self._buffered_start, direction)
                if output_text:
                    text_frame = LLMTextFrame(text=output_text)
                    text_frame.skip_tts = frame.skip_tts
                    if frame.metadata.get(_PARTIAL_DEADLINE) is True:
                        text_frame.append_to_context = False
                    await self.push_frame(text_frame, direction)
                await self.push_frame(frame, direction)
                self._buffering = False
                self._buffered_start = None
                return
        await self.push_frame(frame, direction)


class DeterministicTestLLM(FrameProcessor):
    """Test-only Pipecat LLM boundary; exercises framing without a provider."""

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, LLMContextFrame):
            await self.push_frame(LLMFullResponseStartFrame())
            await self.push_frame(
                LLMTextFrame(text="I’m with you. What feels most useful right now?")
            )
            await self.push_frame(LLMFullResponseEndFrame())
            return
        await self.push_frame(frame, direction)


class _DeterministicTestAudioInput(FrameProcessor):
    """Test-only VAD boundary that releases replay holds in stream order."""

    def __init__(self, on_release: Callable[[], None]) -> None:
        _initialize_frame_processor(self)
        self._on_release = on_release

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, _ReleaseAudioFrame):
            await self.push_frame(frame, direction)
            self._on_release()
            _report_held_turn_released(frame)
            return
        if not isinstance(frame, InputAudioRawFrame):
            await self.push_frame(frame, direction)


class _VerdictVADAnalyzer(SileroVADAnalyzer):
    """Silero that reports its own verdict.

    The VAD controller only surfaces a QUIET-to-SPEAKING-and-back crossing, so a
    turn with no decode cannot otherwise distinguish "never scored speaking" from
    "scored speaking and nothing listened". Those need different fixes.
    """

    def __init__(self, *, params: VADParams) -> None:
        session = _silero_session
        if session is None:
            # Startup never built the shared session: build one here, the slow
            # way, and let the session observer report it as a request-path load.
            super().__init__(params=params)
        else:
            # `SileroVADAnalyzer.__init__` minus its session build. The stream
            # state lives on `SileroOnnxModel`, so each connection gets its own
            # over the one session; ONNX Runtime's `run` is thread-safe.
            VADAnalyzer.__init__(self, sample_rate=None, params=params)
            self._model = _silero_model_over(session)
            self._last_reset_time = 0
        self._verdict = VADState.QUIET
        self._windows = 0
        self._bytes_seen = 0

    async def analyze_audio(self, buffer: bytes) -> VADState:
        from therapy.observability.telemetry import record_metric

        state = await super().analyze_audio(buffer)
        # One counter per 20 ms window; keeps "did Silero ever score speaking?"
        # answerable from a red without replaying the burst.
        record_metric("therapy_vad_window_total", 1, {"verdict": state.name.lower()})
        self._windows += 1
        self._bytes_seen += len(buffer)
        previous, self._verdict = self._verdict, state
        if state == VADState.SPEAKING and previous in (
            VADState.QUIET,
            VADState.STARTING,
        ):
            emit_event(
                "voice.vad_verdict",
                component="voice",
                operation="vad",
                outcome="speaking",
                count=self._windows,
            )
        elif state == VADState.QUIET and previous == VADState.STOPPING:
            emit_event(
                "voice.vad_verdict",
                component="voice",
                operation="vad",
                outcome="quiet",
                count=self._windows,
            )
        return state

    def snapshot(self) -> tuple[str, int, float]:
        """Verdict, calls, and audio seconds it actually received."""
        return (
            self._verdict.name.lower(),
            self._windows,
            self._bytes_seen / (2 * _HELD_TURN_RATE),
        )


class _LockedSpeechGate(FrameProcessor):
    """A spoken turn starts only while the call's sign-in is unlocked.

    Asked once per VAD start, so a turn under way when the lock arrives
    finishes; a refused turn's audio and words never reach recognition.
    Held-turn audio is the data channel's to refuse at its begin.
    """

    def __init__(self, pc_id: str) -> None:
        _initialize_frame_processor(self)
        self._pc_id = pc_id
        self._refused = False

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, VADUserStartedSpeakingFrame):
            admission = peer_admission.current()
            self._refused = admission is not None and not await run_in_thread(
                WorkloadClass.REALTIME, admission, self._pc_id
            )
            if self._refused:
                from therapy.observability.telemetry import record_metric

                record_metric("therapy_turn_unanswered_total", 1, {"reason": "locked"})
                return
        elif self._refused:
            if isinstance(frame, VADUserStoppedSpeakingFrame):
                self._refused = False
                return
            if type(frame) is InputAudioRawFrame or isinstance(
                frame, (TranscriptionFrame, InterimTranscriptionFrame)
            ):
                return
        await self.push_frame(frame, direction)


class _HeldTurnVADGate(FrameProcessor):
    """Bracket a held-turn replay itself instead of letting VAD decide.

    The owner's finger delimits a held turn, so no pause inside the burst is
    end-of-turn and Silero's speech verdict is not needed. Sits after the VAD
    processor, so audio still reaches VAD and its probes stay honest; only the
    `VADUser*SpeakingFrame` decision is taken over.

    Release book-keeping stays upstream with the VAD-boundary stage, which
    differs between live and test_mode.
    """

    def __init__(self) -> None:
        _initialize_frame_processor(self)
        self._held_active = False
        self._released = False
        self._started = False
        self._vad_start_forwarded = False
        self._provenance: _HeldTurnProvenance = "live"

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, _ReplayVADParamsUpdateFrame):
            self._held_active = True
            self._released = False
            self._started = False
            self._provenance = frame.provenance
            await self.push_frame(frame, direction)
            return
        if (
            isinstance(frame, _HeldTurnAudioFrame)
            and self._held_active
            and not self._released
        ):
            if not self._started:
                self._started = True
                started: VADUserStartedSpeakingFrame = (
                    _SchedulerReplayUserStartedSpeakingFrame(start_secs=0.0)
                    if self._provenance == "scheduler"
                    else VADUserStartedSpeakingFrame(start_secs=0.0)
                )
                await self.push_frame(
                    started,
                    direction,
                )
            # Forward the frame itself: the recogniser attributes the recording
            # from this subclass's `client_turn_id`.
            await self.push_frame(frame, direction)
            return
        if isinstance(frame, _ReleaseAudioFrame):
            if self._started:
                # Nonzero stop_secs so STT's TTFB timer starts.
                await self.push_frame(
                    (
                        _SchedulerReplayVADUserStoppedSpeakingFrame(
                            stop_secs=0.2, client_turn_id=frame.client_turn_id,
                            claim_token=frame.claim_token,
                        )
                        if self._provenance == "scheduler"
                        else VADUserStoppedSpeakingFrame(stop_secs=0.2)
                    ),
                    direction,
                )
            self._started = False
            self._held_active = False
            self._released = True
            await self.push_frame(frame, direction)
            return
        if isinstance(frame, VADUserStartedSpeakingFrame):
            if self._held_active and not self._released:
                return
            self._vad_start_forwarded = True
        elif isinstance(frame, VADUserStoppedSpeakingFrame):
            if self._held_active and not self._released:
                return
            # Silero lags the release, so its stop for a suppressed start arrives
            # after the burst and would decode a ~20 ms empty segment.
            if not self._vad_start_forwarded:
                return
            self._vad_start_forwarded = False
        await self.push_frame(frame, direction)


class _ReplayReleasingVADProcessor(VADProcessor):
    """Release replay VAD holds after each marker has passed VAD serially.

    Also owns the VAD param swap and the `voice.vad_at_release` probe. Its speech
    verdict no longer gates intake; `_HeldTurnVADGate` brackets held turns.
    """

    def __init__(
        self,
        vad_analyzer: SileroVADAnalyzer,
        on_release: Callable[[], None],
    ) -> None:
        initializer: object = vars(VADProcessor).get("__init__")
        if not callable(initializer):
            raise TypeError("Pipecat VADProcessor constructor is not callable")
        cast(_VADProcessorInitializer, initializer)(
            self,
            vad_analyzer=vad_analyzer,
        )
        self._on_release = on_release
        self._verdict_witness = (
            vad_analyzer if isinstance(vad_analyzer, _VerdictVADAnalyzer) else None
        )

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        pending_verdict: tuple[str, int, float] | None = None
        # Held replay no longer needs VAD to bracket the segment, but keep the
        # swap/forensics: it proves the old "did Silero fire?" question is now
        # irrelevant because intake brackets synthetically.
        if isinstance(frame, _ReplayVADParamsUpdateFrame):
            pending_verdict = (
                self._verdict_witness.snapshot()
                if self._verdict_witness is not None
                else ("unknown", 0, 0.0)
            )
            await super().process_frame(frame, direction)
            assert pending_verdict is not None
            verdict, windows, seconds = pending_verdict
            emit_event(
                "voice.vad_params_applied",
                component="voice",
                operation="acquire_for_replay",
                outcome=verdict,
                count=windows,
                audio_seconds=round(seconds, 3),
            )
            return
        await super().process_frame(frame, direction)
        if isinstance(frame, _ReleaseAudioFrame):
            if self._verdict_witness is not None:
                verdict, windows, seconds = self._verdict_witness.snapshot()
                emit_event(
                    "voice.vad_at_release",
                    component="voice",
                    operation="vad",
                    outcome=verdict,
                    turn_id=frame.client_turn_id,
                    count=windows,
                    audio_seconds=round(seconds, 3),
                )
            self._on_release()
            _report_held_turn_released(frame)
            return


class _DeterministicTestPassthrough(FrameProcessor):
    """Test-only lightweight processor preserving real Pipecat frame flow."""

    def __init__(self, language: str = DEFAULT_LANGUAGE) -> None:
        _initialize_frame_processor(self)
        self.current_language = language

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)


class _DeterministicTestTTS(FrameProcessor):
    """Test-mode TTS stand-in that still speaks every speakable reply.

    Replies are voice-first for typed and spoken turns; only the client's
    explicit ``voice_replies=false`` (``skip_tts``) suppresses synthesis. A
    plain passthrough testified to nothing: with no ``TTSStarted``/audio/
    ``TTSStopped`` lifecycle ever arriving, the archiver downstream could only
    finish a reply by completing it at the end of the LLM stream — before the
    audio it expects — which is the premature-completion defect this double
    removes the need for. Frames a real Kokoro emits are synthesized here: the
    lifecycle, immediately, in place of the synthesis itself.
    """

    def __init__(self) -> None:
        _initialize_frame_processor(self)
        self._skip_tts = False
        self._text_streamed = False
        self._utterance = 0
        self._execution_queue: deque[_SynthesisExecutionFrame] = deque()
        self._active_execution_id: str | None = None
        self._active_synthesis: asyncio.Task[None] | None = None
        self._cancelled_executions = _CancelledExecutions()
        #: The response under way was cancelled before its synthesis began.
        self._response_cancelled = False

    async def _synthesize(self, context_id: str, direction: FrameDirection) -> None:
        """Emit one deterministic addressed utterance."""
        await self.push_frame(TTSStartedFrame(context_id=context_id), direction)
        await self.push_frame(
            TTSAudioRawFrame(
                audio=b"\x00\x00" * 2400,
                sample_rate=24_000,
                num_channels=1,
                context_id=context_id,
            ),
            direction,
        )
        await self.push_frame(TTSStoppedFrame(context_id=context_id), direction)

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if direction == FrameDirection.DOWNSTREAM:
            if isinstance(frame, _SynthesisExecutionFrame):
                if frame.execution_id in self._cancelled_executions:
                    # Cancelled on its way here: its response is not spoken.
                    self._response_cancelled = True
                    return
                self._execution_queue.append(frame)
            elif isinstance(frame, _CancelSynthesisFrame):
                self._cancelled_executions.add(frame.execution_id)
                queued = len(self._execution_queue)
                self._execution_queue = deque(
                    execution
                    for execution in self._execution_queue
                    if execution.execution_id != frame.execution_id
                )
                if len(self._execution_queue) != queued:
                    self._response_cancelled = True
                if (
                    frame.execution_id == self._active_execution_id
                    and self._active_synthesis is not None
                ):
                    task = self._active_synthesis
                    task.cancel()
                    with suppress(asyncio.CancelledError):
                        await task
                    self._active_synthesis = None
                    self._active_execution_id = None
                # As the real voice answers: a cancelled coroutine holds nothing,
                # and its supervisor and archiver are told after it, in order.
                frame.synthesis_released = True
                await self.push_frame(frame, direction)
                return
            elif isinstance(frame, LLMConfigureOutputFrame):
                self._skip_tts = frame.skip_tts
            elif isinstance(frame, TTSSpeakFrame):
                await self._synthesize(_STANDALONE_TTS_PREFIX + uuid.uuid4().hex, direction)
                return
            elif isinstance(frame, LLMTextFrame) and not self._skip_tts:
                self._text_streamed = True
            elif isinstance(frame, LLMFullResponseEndFrame):
                if self._text_streamed and not self._response_cancelled:
                    self._utterance += 1
                    context_id = f"test-tts-{self._utterance}"
                    execution = (
                        self._execution_queue.popleft()
                        if self._execution_queue
                        else None
                    )
                    self._active_execution_id = (
                        execution.execution_id if execution is not None else None
                    )
                    task = asyncio.create_task(self._synthesize(context_id, direction))
                    self._active_synthesis = task
                    try:
                        await asyncio.shield(task)
                    except asyncio.CancelledError:
                        if not task.cancelled():
                            raise
                    finally:
                        if task.done() and self._active_synthesis is task:
                            self._active_synthesis = None
                            self._active_execution_id = None
                self._text_streamed = False
                self._skip_tts = False
        await _reset_tts_path_state_at_boundary(self, frame, direction)
        await self.push_frame(frame, direction)

    async def reset_tts_path_state(
        self,
        boundary: _TTSPathBoundary,
        frame: Frame,
        direction: FrameDirection,
    ) -> None:
        """Forget queued work, and cancel active work only on abort."""
        del direction
        self._execution_queue.clear()
        self._response_cancelled = False
        if boundary == "response_end":
            return
        self._cancelled_executions.forget_at(frame)
        task = self._active_synthesis
        if task is not None and not task.done():
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
        self._active_synthesis = None
        self._active_execution_id = None
        self._text_streamed = False
        self._skip_tts = False


#: Contexts whose phases may wait for their `TTSStartedFrame` at once: pipecat
#: starts contexts one at a time, so a few are only ever behind it; this bounds
#: what one that never starts can leave behind.
_MAX_PENDING_PHASE_CONTEXTS: Final = 8


@dataclass(frozen=True, slots=True)
class _PendingWedgeDecision:
    """One wedge decision waiting out its grace."""

    task: asyncio.Task[None]
    execution: _SynthesisExecutionFrame
    started_at: float


class _SynthesisExecutionSupervisor(FrameProcessor):
    """Observe one durable execution for each TTS response context.

    A cancel that leaves in-process native synthesis running is a wedge
    (``on_wedged``) at once: nothing can report its end. A batch delegated to
    the inference service is never one here (D5): the service bounds its own
    native calls and is replaced when one hangs. A delegated batch the service
    has not let go within ``wedge_grace_s`` (or that nothing will ever say it let
    go) is only reported, ``voice.inference_hang_suspected``. That decision runs
    beside the frame path, once per execution, and ends with this processor,
    which reports any it leaves undecided.

    What the inference service says of a context's request (``on_phase``)
    reaches the execution that owns the context: a phase that overtakes its
    `TTSStartedFrame` waits for it, and phases apply in the order reported.
    """

    def __init__(
        self,
        on_started: Callable[[_SynthesisExecutionFrame], Awaitable[bool]],
        on_wedged: Callable[[_SynthesisExecutionFrame], None] | None = None,
        on_progress: Callable[[_SynthesisExecutionFrame], None] | None = None,
        *,
        on_phase: (
            Callable[[_SynthesisExecutionFrame, _SynthesisPhase], None] | None
        ) = None,
        on_ended: Callable[[str], None] | None = None,
        wedge_grace_s: float = _REMOTE_WEDGE_GRACE_S,
    ) -> None:
        _initialize_frame_processor(self)
        self._on_started = on_started
        self._on_wedged = on_wedged
        self._on_progress = on_progress
        self._on_phase = on_phase
        self._on_ended = on_ended
        self._wedge_grace_s = wedge_grace_s
        self._execution_queue: deque[_SynthesisExecutionFrame] = deque()
        self._cancelled_executions = _CancelledExecutions()
        self._contexts: dict[str, _SynthesisExecutionFrame] = {}
        self._execution_contexts: dict[str, str] = {}
        self._wedge_decisions: dict[str, _PendingWedgeDecision] = {}
        #: The last phase applied to each started context, by its sequence.
        self._phase_sequences: dict[str, int] = {}
        #: Phases reported before their context started, oldest context first.
        self._pending_phases: OrderedDict[str, list[tuple[int, _SynthesisPhase]]] = (
            OrderedDict()
        )

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if direction == FrameDirection.DOWNSTREAM:
            if isinstance(frame, (TTSStartedFrame, TTSAudioRawFrame, TTSStoppedFrame)) and _is_standalone_tts(frame.context_id):
                await self.push_frame(frame, direction)
                return
            if isinstance(frame, _SynthesisExecutionFrame):
                if frame.execution_id in self._cancelled_executions:
                    return  # cancelled on its way here: nothing will start it
                self._execution_queue.append(frame)
            elif isinstance(frame, _SynthesisPhaseFrame):
                self._note_phase(frame)
                return
            elif isinstance(frame, TTSStartedFrame):
                context_id = frame.context_id
                if context_id is None:
                    if self._context_key(None) is None:
                        return
                    await self.push_frame(frame, direction)
                    return
                if context_id in self._contexts:
                    await self.push_frame(frame, direction)
                    return
                if not self._execution_queue:
                    return
                execution = self._execution_queue.popleft()
                if not await self._on_started(execution):
                    self._pending_phases.pop(context_id, None)
                    return
                context_key = context_id or execution.execution_id
                self._contexts[context_key] = execution
                self._execution_contexts[execution.execution_id] = context_key
                for sequence, phase in sorted(
                    self._pending_phases.pop(context_key, ())
                ):
                    self._apply_phase(context_key, sequence, phase)
            elif isinstance(frame, _CancelSynthesisFrame):
                if self._on_ended is not None:
                    self._on_ended(frame.execution_id)
                self._cancelled_executions.add(frame.execution_id)
                context_key = self._execution_contexts.pop(frame.execution_id, None)
                if context_key is None:
                    self._execution_queue = deque(
                        execution
                        for execution in self._execution_queue
                        if execution.execution_id != frame.execution_id
                    )
                else:
                    execution = self._contexts.pop(context_key)
                    self._phase_sequences.pop(context_key, None)
                    if self._on_wedged is not None and not frame.synthesis_released:
                        self._decide_wedge(
                            self._on_wedged,
                            execution,
                            frame.synthesis_let_go,
                            delegated=frame.synthesis_delegated,
                        )
                # On to the archiver, which lets go of the cancelled voice's entry.
                await self.push_frame(frame, direction)
                return
            elif isinstance(frame, TTSAudioRawFrame) and self._on_progress is not None:
                context_key = self._context_key(frame.context_id)
                if context_key is not None and frame.audio:
                    self._on_progress(self._contexts[context_key])
            elif isinstance(frame, TTSStoppedFrame):
                context_key = self._context_key(frame.context_id)
                if context_key is not None:
                    execution = self._contexts.pop(context_key)
                    if self._on_ended is not None:
                        self._on_ended(execution.execution_id)
                    self._execution_contexts.pop(execution.execution_id, None)
                    self._phase_sequences.pop(context_key, None)
        await _reset_tts_path_state_at_boundary(self, frame, direction)
        await self.push_frame(frame, direction)

    async def reset_tts_path_state(
        self,
        boundary: _TTSPathBoundary,
        frame: Frame,
        direction: FrameDirection,
    ) -> None:
        """Remove queued ownership, plus active ownership on abort."""
        del direction
        if boundary == "abort":
            self._cancelled_executions.forget_at(frame)
            if self._on_ended is not None:
                for execution in self._execution_queue:
                    self._on_ended(execution.execution_id)
                for execution_id in self._execution_contexts:
                    self._on_ended(execution_id)
            self._contexts.clear()
            self._execution_contexts.clear()
            self._phase_sequences.clear()
            self._pending_phases.clear()
        self._execution_queue.clear()

    def _note_phase(self, frame: _SynthesisPhaseFrame) -> None:
        """Apply a phase to its started context, or hold it until it starts."""
        if self._on_phase is None:
            return
        if frame.context_id in self._contexts:
            self._apply_phase(frame.context_id, frame.sequence, frame.phase)
            return
        self._pending_phases.setdefault(frame.context_id, []).append(
            (frame.sequence, frame.phase)
        )
        self._pending_phases.move_to_end(frame.context_id)
        while len(self._pending_phases) > _MAX_PENDING_PHASE_CONTEXTS:
            self._pending_phases.popitem(last=False)

    def _apply_phase(
        self, context_key: str, sequence: int, phase: _SynthesisPhase
    ) -> None:
        """Hand one phase to the owning execution, never one older than applied."""
        if self._on_phase is None:
            return
        if sequence <= self._phase_sequences.get(context_key, 0):
            return
        self._phase_sequences[context_key] = sequence
        self._on_phase(self._contexts[context_key], phase)

    async def cleanup(self) -> None:
        """End every wedge decision still waiting out its grace, and report it.

        A wedge whose conversation ends inside the grace is never declared here;
        the trace keeps it visible until the service detects hangs itself.
        """
        await super().cleanup()
        decisions = tuple(self._wedge_decisions.values())
        self._wedge_decisions.clear()
        now = time.monotonic()
        for decision in decisions:
            if decision.task.done():
                continue
            decision.task.cancel()
            emit_event(
                "voice.synthesis_wedge_undecided",
                severity=logging.WARNING,
                component="tts",
                operation="synthesis",
                outcome="undecided",
                duration_ms=(now - decision.started_at) * 1000,
                turn_id=decision.execution.client_turn_id,
            )
        if decisions:
            await asyncio.gather(
                *(decision.task for decision in decisions), return_exceptions=True
            )

    def _decide_wedge(
        self,
        on_wedged: Callable[[_SynthesisExecutionFrame], None],
        execution: _SynthesisExecutionFrame,
        let_go: asyncio.Future[None] | None,
        *,
        delegated: bool,
    ) -> None:
        """Declare an in-process wedge now; suspect a delegated hang, now or at
        the grace's end without a release."""
        if not delegated:
            on_wedged(execution)
            return
        if let_go is None:
            self._suspect_a_hang(execution, waited_s=0.0)
            return
        execution_id = execution.execution_id
        if execution_id in self._wedge_decisions:
            return
        decision = asyncio.create_task(
            self._suspected_unless_let_go(execution, let_go),
            name=f"therapy-tts-wedge-{execution_id}",
        )
        self._wedge_decisions[execution_id] = _PendingWedgeDecision(
            decision, execution, time.monotonic()
        )
        decision.add_done_callback(
            lambda finished: self._forget_wedge_decision(execution_id, finished)
        )

    async def _suspected_unless_let_go(
        self, execution: _SynthesisExecutionFrame, let_go: asyncio.Future[None]
    ) -> None:
        released, _held = await asyncio.wait((let_go,), timeout=self._wedge_grace_s)
        if not released:
            self._suspect_a_hang(execution, waited_s=self._wedge_grace_s)

    @staticmethod
    def _suspect_a_hang(
        execution: _SynthesisExecutionFrame, *, waited_s: float
    ) -> None:
        """Say a delegated batch may be hung; the service, not this, decides (D5)."""
        emit_event(
            "voice.inference_hang_suspected",
            severity=logging.WARNING,
            component="tts",
            operation="synthesis",
            outcome="suspected",
            duration_ms=waited_s * 1000.0,
            turn_id=execution.client_turn_id,
        )

    def _forget_wedge_decision(
        self, execution_id: str, decision: asyncio.Task[None]
    ) -> None:
        pending = self._wedge_decisions.get(execution_id)
        if pending is not None and pending.task is decision:
            self._wedge_decisions.pop(execution_id, None)
        if decision.cancelled():
            return
        failure = decision.exception()
        if failure is not None:
            logger.error("synthesis wedge decision failed", exc_info=failure)

    def _context_key(self, context_id: str | None) -> str | None:
        """Resolve one addressed or unambiguously owner-bound context."""
        if context_id is not None:
            return context_id if context_id in self._contexts else None
        if len(self._contexts) != 1:
            return None
        return next(iter(self._contexts))


class InputAudioProbe(FrameProcessor):
    """Measures the audio the pipeline is actually handed by the transport.

    Always on. Once per received second it records ``therapy_input_audio_seconds_total``
    (every input-audio second, silence included — is audio arriving at all?) and the
    per-second RMS on ``therapy_input_audio_rms`` (its level). Comparing received
    seconds and their RMS against ``therapy_utterance_audio_seconds`` (what VAD/STT
    actually decoded) separates a transport/client loss (little audio, or near-silent)
    from a VAD/STT loss (speech-level audio arrives but is never decoded) — the split
    behind the owner's long message arriving as a single ~4 s utterance.
    ``THERAPY_DEBUG_AUDIO=1`` additionally logs the level for live tailing.
    """

    def __init__(self) -> None:
        _initialize_frame_processor(self)
        self._samples = 0
        self._sumsq = 0.0
        self._rate = 16_000
        self._debug = bool(os.environ.get("THERAPY_DEBUG_AUDIO"))
        self._replay_samples = 0
        self._replay_peak = 0
        self._replay_turn_id: str | None = None

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, _HeldTurnAudioFrame):
            samples = np.frombuffer(frame.audio, dtype=np.int16)
            if samples.size:
                self._replay_samples += samples.size
                self._replay_peak = max(self._replay_peak, int(np.abs(samples).max()))
                self._replay_turn_id = frame.client_turn_id
        elif isinstance(frame, _ReleaseAudioFrame):
            # Frames ordered through this stage are handed to VAD next, so a
            # replay that never decodes either arrived here or it never reached
            # the pipeline at all -- this count names which.
            emit_event(
                "voice.replay_at_vad_threshold",
                component="voice",
                operation="turn_hold",
                outcome="forwarded",
                turn_id=frame.client_turn_id,
                audio_seconds=round(self._replay_samples / _HELD_TURN_RATE, 3),
                peak_abs=self._replay_peak,
            )
            self._replay_samples = 0
            self._replay_peak = 0
            self._replay_turn_id = None
        if isinstance(frame, InputAudioRawFrame):
            samples = np.frombuffer(frame.audio, dtype=np.int16)
            self._rate = frame.sample_rate
            self._samples += samples.size
            self._sumsq += float(np.sum(samples.astype(np.float64) ** 2))
            if self._samples >= self._rate:
                from therapy.observability.telemetry import record_metric

                rms = (self._sumsq / self._samples) ** 0.5
                record_metric(
                    "therapy_input_audio_seconds_total", self._samples / self._rate
                )
                record_metric("therapy_input_audio_rms", rms)
                if self._debug:
                    logger.debug(
                        "input_audio_rms",
                        extra={"rms": round(rms), "samples": self._samples},
                    )
                self._samples = 0
                self._sumsq = 0.0
        await self.push_frame(frame, direction)


_HELD_TURN_RATE = 16_000
_HELD_TURN_WARM_UP_SAMPLES = 400 * _HELD_TURN_RATE // 1_000
_HELD_TURN_RELEASE_SAMPLES = 20 * _HELD_TURN_RATE // 1_000
_HELD_TURN_TRAILING_SAMPLES = 1_500 * _HELD_TURN_RATE // 1_000
# Keep the first 20 ms separate: real Silero reports its post-reset stop at this
# boundary; the remaining 1.48 s can be coalesced without moving that verdict.
_HELD_TURN_TRAILING_GUARD_SAMPLES = _HELD_TURN_RELEASE_SAMPLES
_HELD_TURN_WARM_UP_SILENCE = b"\x00" * (2 * _HELD_TURN_WARM_UP_SAMPLES)
_HELD_TURN_RELEASE_SILENCE = b"\x00" * (2 * _HELD_TURN_RELEASE_SAMPLES)
_HELD_TURN_TRAILING_GUARD_SILENCE = b"\x00" * (2 * _HELD_TURN_TRAILING_GUARD_SAMPLES)
_HELD_TURN_TRAILING_REMAINDER_SILENCE = b"\x00" * (
    2 * (_HELD_TURN_TRAILING_SAMPLES - _HELD_TURN_TRAILING_GUARD_SAMPLES)
)
# Ten minutes of speech. Long enough that no message anyone actually means to
# leave runs into it, short enough that one connection cannot grow the process
# without limit. A turn that reaches it is refused outright rather than
# truncated: half a message answered as if it were whole is worse than none.
_HELD_TURN_MAX_BYTES = _HELD_TURN_RATE * 2 * 600
# The client sends ~0.375 s an message; this leaves generous room above that
# while keeping any single message far from a size worth worrying about.
_HELD_TURN_MAX_CHUNK_BYTES = 64 * 1024
_HELD_TURN_DUMP_COLLISION_LIMIT = 100
_HELD_TURN_DUMP_PENDING_LIMIT = 8
_HELD_TURN_DUMP_EXECUTOR = ThreadPoolExecutor(
    max_workers=1,
    thread_name_prefix="held-turn-dump",
)
_HELD_TURN_DUMP_SLOTS = threading.BoundedSemaphore(_HELD_TURN_DUMP_PENDING_LIMIT)


def _write_held_turn_dump(
    dump_dir: str,
    turn_token: str,
    timestamp_ns: int,
    payload: bytes,
) -> None:
    """Atomically publish one held-turn diagnostic WAV."""
    path = Path(dump_dir)
    path.mkdir(parents=True, exist_ok=True)
    stem = f"held-{turn_token}-{timestamp_ns}"
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path,
        prefix=f".{stem}-",
        suffix=".part",
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        with temporary.open("wb") as raw, _wave.open(raw, "wb") as out:
            out.setnchannels(1)
            out.setsampwidth(2)
            out.setframerate(_HELD_TURN_RATE)
            out.writeframes(payload)
        for collision in range(_HELD_TURN_DUMP_COLLISION_LIMIT):
            suffix = "" if collision == 0 else f"-{collision}"
            target = path / f"{stem}{suffix}.wav"
            try:
                os.link(temporary, target)
            except FileExistsError:
                continue
            break
        else:
            raise FileExistsError("held-turn dump collision limit exhausted")
    finally:
        temporary.unlink(missing_ok=True)


def _held_turn_dump_finished(future: Future[None]) -> None:
    """Surface background dump failures and release one bounded queue slot."""
    try:
        future.result()
    except Exception:
        logger.warning("held-turn diagnostic dump failed", exc_info=True)
    finally:
        _HELD_TURN_DUMP_SLOTS.release()


def _decode_pcm_chunk(value: object) -> bytes | None:
    """Decode one base64 PCM16 chunk from the wire, or None if it is not one.

    Held-turn audio rides the JSON data channel as base64; anything that is not
    valid base64, or decodes to a truncated (odd-length) or empty PCM16 buffer,
    is rejected rather than replayed as noise. So is anything far larger than a
    message this protocol sends, which nothing speaking it would ever produce.
    """
    if not isinstance(value, str):
        return None
    try:
        pcm = base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError):
        return None
    if not pcm or len(pcm) % 2 or len(pcm) > _HELD_TURN_MAX_CHUNK_BYTES:
        return None
    return pcm


@dataclass
class _DecodedTurnTranscriptionFrame(TranscriptionFrame):
    """A transcript that still knows which recording it came out of.

    The recogniser is the last place that can answer that: the boundary marker
    for the next held turn overtakes these words, so by the time they arrive
    anywhere downstream the buffer's idea of "the current turn" has moved on.
    Carrying the answer on the frame is what keeps two utterances spoken a third
    of a second apart from becoming one turn under one of their two ids.

    A subclass rather than a separate frame, so every processor that already
    handles `TranscriptionFrame` — pipecat's aggregators included — goes on
    handling it unchanged and only the code that cares reads the extra field.
    `claim_token` is the claim the recording was decoded under, if any (C3 R3
    follow-through 5 §1).
    """

    client_turn_id: str | None = None
    provenance: _HeldTurnProvenance = "live"
    claim_token: str | None = None
    quality: TranscriptQuality = "unknown"
    recognizer: str | None = None


@dataclass
class _HeldTurnAudioFrame(InputAudioRawFrame):
    """A held turn's own audio, carrying which recording it is.

    The id is known here earlier than anywhere else: the server is replaying a
    recording it was handed whole, so it knows whose it is before the first
    sample enters the pipeline — earlier than the end marker behind the audio,
    and earlier still than the decode that eventually reads it. Whose recording
    a decode belongs to is a property of these bytes, and this is what lets the
    recogniser answer it from the bytes rather than from a pointer that has
    moved on by then. So is the claim it was released under, if any: the work its
    decode runs under (C3 R3 follow-through 5 §1).
    """

    client_turn_id: str | None = None
    provenance: _HeldTurnProvenance = "live"
    claim_token: str | None = None


@dataclass
class _SchedulerReplayUserStartedSpeakingFrame(VADUserStartedSpeakingFrame):
    """Stored speech starts a turn, but is not the owner speaking now."""

    provenance: Literal["scheduler"] = "scheduler"


@dataclass
class _SchedulerReplayVADUserStoppedSpeakingFrame(VADUserStoppedSpeakingFrame):
    """Stored speech ended at its recorded boundary."""

    provenance: Literal["scheduler"] = "scheduler"
    client_turn_id: str | None = None
    claim_token: str | None = None


@dataclass
class _SchedulerReplayTurnStartedFrame(UserStartedSpeakingFrame):
    """A generated turn start caused by scheduler replay."""

    provenance: Literal["scheduler"] = "scheduler"


@dataclass
class _SchedulerReplayTurnStoppedFrame(UserStoppedSpeakingFrame):
    """A generated turn stop caused by scheduler replay."""

    provenance: Literal["scheduler"] = "scheduler"


@dataclass
class _ReplayVADParamsUpdateFrame(VADParamsUpdateFrame, SystemFrame):
    """A replay VAD update ordered with replay audio at every pipeline stage."""

    provenance: _HeldTurnProvenance = "live"


@dataclass
class _ReleaseAudioFrame(InputAudioRawFrame):
    """Marks, in the audio stream itself, that a held turn's speech is all through.

    A held turn is replayed with endpointing suppressed, so no pause within it —
    however long — reads as the end of the message. This frame is appended right
    after the last spoken sample to say the message is complete. It subclasses
    ``InputAudioRawFrame`` on purpose: the transport routes audio through an
    ordered queue, and a plain control frame pushed after it would jump ahead of
    audio still waiting there. Riding the same queue it arrives in order, and it
    carries a sliver of real silence because empty audio frames are dropped
    before anything downstream sees them. It names the claim the turn was released
    under, as its audio does.
    """

    client_turn_id: str | None = None
    provenance: _HeldTurnProvenance = "live"
    claim_token: str | None = None


class HeldTurnBuffer:
    """Reassembles a held voice turn delivered whole over the data channel.

    The live media path drops whatever is spoken before the peer connects — the
    opening seconds of a held turn, exactly — so a held press is captured in full
    on the client and sent as ordered ``audio_turn`` chunks instead. This buffers
    them and, on end, yields the frames that replay the turn into the pipeline as
    one message: every chunk as audio, a release marker, then trailing silence to
    close it. One buffer per connection; a fresh ``begin`` abandons any half-sent
    turn rather than splicing it onto the next.
    """

    def __init__(self) -> None:
        self._chunks: list[bytes] = []
        self._held_bytes = 0
        self._refused: str | None = None
        self._next_seq: int | None = None
        self._begin_ts: float | None = None
        self._first_chunk_ts: float | None = None
        self._last_chunk_ts: float | None = None
        self._session_id: str | None = None

    @property
    def refused(self) -> str | None:
        """Why this turn cannot be replayed, or None while it still can be."""
        return self._refused

    @property
    def pcm(self) -> bytes:
        """Exact validated PCM accumulated for the current turn."""
        return b"".join(self._chunks)

    @property
    def session_id(self) -> str | None:
        """Conversation ownership declared by this turn's begin frame."""
        return self._session_id

    def refuse(self, reason: str) -> None:
        """Refuse this buffered turn before any of its audio is accepted."""
        self._refused = reason
        self._chunks = []
        self._held_bytes = 0

    def _note_seq(self, seq: object) -> None:
        """Hold the sender to the order it numbered its own pieces in.

        The channel is ordered and reliable, so a gap should be impossible. But
        this is where someone else's bytes become our conversation, and the
        failure a missing piece produces is the quiet one: the audio either side
        of the hole still sounds like a sentence, so a mutilated message would be
        answered as though the owner had meant every word of it. A sender that
        does not number its pieces is taken at its word; one that does is held
        to it.
        """
        if not isinstance(seq, int) or isinstance(seq, bool):
            return
        if self._next_seq is not None and seq != self._next_seq:
            self._refused = "incomplete"
            self._chunks = []
            self._held_bytes = 0
            return
        self._next_seq = seq + 1

    def begin(
        self,
        rate: object = None,
        seq: object = None,
        *,
        session_id: str | None = None,
    ) -> None:
        self._chunks = []
        self._held_bytes = 0
        self._next_seq = None
        self._begin_ts = time.monotonic()
        self._first_chunk_ts = None
        self._last_chunk_ts = None
        self._session_id = session_id
        # We replay every held turn at our own rate, so audio recorded at
        # another one would come back sped up or slowed down. Saying so is
        # kinder than answering a chipmunk.
        self._refused = (
            "unsupported_rate" if rate is not None and rate != _HELD_TURN_RATE else None
        )
        self._note_seq(seq)

    def add_chunk(self, pcm: bytes, seq: object = None) -> None:
        if self._refused is not None:
            return
        self._note_seq(seq)
        if self._refused is not None:
            return
        if self._held_bytes + len(pcm) > _HELD_TURN_MAX_BYTES:
            self._refused = "too_long"
            self._chunks = []
            self._held_bytes = 0
            return
        self._chunks.append(pcm)
        self._held_bytes += len(pcm)
        now = time.monotonic()
        if self._first_chunk_ts is None:
            self._first_chunk_ts = now
        self._last_chunk_ts = now

    def note_end_seq(self, seq: object) -> None:
        """Check the closing piece's number without disturbing a refusal."""
        if self._refused is not None:
            return
        self._note_seq(seq)

    def detach(self) -> HeldTurnBuffer:
        """Move the current turn into an independent buffer and accept a new one."""
        completed = HeldTurnBuffer()
        completed._chunks, self._chunks = self._chunks, []
        completed._held_bytes, self._held_bytes = self._held_bytes, 0
        completed._refused, self._refused = self._refused, None
        completed._next_seq, self._next_seq = self._next_seq, None
        completed._begin_ts, self._begin_ts = self._begin_ts, None
        completed._first_chunk_ts, self._first_chunk_ts = (
            self._first_chunk_ts,
            None,
        )
        completed._last_chunk_ts, self._last_chunk_ts = self._last_chunk_ts, None
        completed._session_id, self._session_id = self._session_id, None
        return completed

    def end(
        self,
        client_turn_id: str | None = None,
        *,
        provenance: _HeldTurnProvenance = "live",
        claim_token: str | None = None,
    ) -> list[Frame]:
        """The frames replaying the buffered turn, or empty if nothing arrived; its
        audio and release marker name the claim it is replayed under, if any."""
        if not self._chunks:
            return []
        payload = b"".join(self._chunks)
        self._maybe_dump(client_turn_id, payload)
        # A burst (whole-turn replay after peer replacement) delivers all chunks
        # far faster than their audio duration — impossible for live capture.
        # A brand-new pipeline's Silero VAD is cold and burns the speech head
        # warming up, so STT keeps only the tail. Prepend silence so VAD warms on
        # quiet instead of eating the opening of the message.
        audio_seconds = self._held_bytes / (2 * _HELD_TURN_RATE)
        span = (
            (self._last_chunk_ts or self._begin_ts or time.monotonic())
            - (self._begin_ts or 0.0)
        ) or 0.0
        warm_up = span < audio_seconds * 1.1
        frames: list[Frame] = []
        if warm_up:
            frames.append(
                InputAudioRawFrame(
                    audio=_HELD_TURN_WARM_UP_SILENCE,
                    sample_rate=_HELD_TURN_RATE,
                    num_channels=1,
                )
            )
        frames.extend(
            _HeldTurnAudioFrame(
                audio=chunk,
                sample_rate=_HELD_TURN_RATE,
                num_channels=1,
                client_turn_id=client_turn_id,
                provenance=provenance,
                claim_token=claim_token,
            )
            for chunk in self._chunks
        )
        frames.append(
            _ReleaseAudioFrame(
                audio=_HELD_TURN_RELEASE_SILENCE,
                sample_rate=_HELD_TURN_RATE,
                num_channels=1,
                client_turn_id=client_turn_id,
                provenance=provenance,
                claim_token=claim_token,
            )
        )
        frames.extend(
            [
                InputAudioRawFrame(
                    audio=_HELD_TURN_TRAILING_GUARD_SILENCE,
                    sample_rate=_HELD_TURN_RATE,
                    num_channels=1,
                ),
                InputAudioRawFrame(
                    audio=_HELD_TURN_TRAILING_REMAINDER_SILENCE,
                    sample_rate=_HELD_TURN_RATE,
                    num_channels=1,
                ),
            ]
        )
        # When a held turn comes back unread, the first question is whether the
        # payload carried speech at all (capture/reassembly loss) or VAD looked
        # at speech and saw none (classification). Name what exactly replayed.
        peak_abs = (
            int(np.abs(np.frombuffer(payload, dtype=np.int16)).max()) if payload else 0
        )
        # Peak is scalar; whether speech came at all versus WHEN within the
        # replay it came is what separates a truncated capture (sentence
        # present, silence tail missing) from a silent payload. 40 equal
        # buckets of peak level answer that without storing the recording.
        sample_levels = np.abs(np.frombuffer(payload, dtype=np.int16))
        buckets = np.array_split(sample_levels, 40) if sample_levels.size else []
        rms_profile = ",".join(
            str(int(bucket.max())) for bucket in buckets if bucket.size
        )
        if client_turn_id is not None:
            _note_how_loud(client_turn_id, peak_abs)
        emit_event(
            "voice.held_turn_replayed",
            component="voice",
            operation="turn_hold",
            outcome="replayed",
            turn_id=client_turn_id,
            held_bytes=self._held_bytes,
            audio_seconds=round(audio_seconds, 3),
            span_seconds=round(span, 3),
            warmed_up=warm_up,
            peak_abs=peak_abs,
            rms_profile=rms_profile,
        )
        self.discard()
        return frames

    def discard(self) -> None:
        """Release a completed or deduplicated turn without building replay frames."""
        self._chunks = []
        self._held_bytes = 0

    def _maybe_dump(self, client_turn_id: str | None, payload: bytes) -> None:
        """When THERAPY_DUMP_HELD_TURNS=<dir>, schedule an exact WAV dump.

        RCA seam: the only way to answer 'what exactly did this red replay'
        without rereading the pipeline's arithmetic is the bytes themselves.
        Opt-in, off by default; tooling that sets it owns the dir it names.
        Never writes content elsewhere, never defaults to a shared dump area.
        Diagnostic I/O is bounded and stays off the replay-critical path.
        """
        dump_dir = os.environ.get("THERAPY_DUMP_HELD_TURNS")
        if not dump_dir:
            return
        if not _HELD_TURN_DUMP_SLOTS.acquire(blocking=False):
            logger.warning("held-turn diagnostic dump queue is full")
            return
        turn_token = (
            hashlib.sha256(client_turn_id.encode("utf-8")).hexdigest()
            if client_turn_id is not None
            else "anonymous"
        )
        try:
            future = _HELD_TURN_DUMP_EXECUTOR.submit(
                _write_held_turn_dump,
                dump_dir,
                turn_token,
                time.monotonic_ns(),
                payload,
            )
        except Exception:
            _HELD_TURN_DUMP_SLOTS.release()
            logger.warning("held-turn diagnostic dump failed", exc_info=True)
            return
        future.add_done_callback(_held_turn_dump_finished)


def _report_held_turn_released(frame: _ReleaseAudioFrame) -> None:
    """Report a replay release after the VAD-stage transition has completed."""
    emit_event(
        "voice.held_turn_released",
        component="voice",
        operation="turn_hold",
        outcome="released",
        turn_id=frame.client_turn_id,
    )


def _report_reply_turnover(
    outcome: str,
    buffered_bytes: int = 0,
    *,
    turn_id: str | None = None,
) -> None:
    """Say what became of an answer at the archiver seam: archived with its
    audio, released as text alone, discarded by a genuine interruption, or
    nothing held at all. Without this, 'the answer completed' and 'the answer
    was ever heard' are indistinguishable in the log.
    """
    if buffered_bytes:
        emit_event(
            "voice.reply_archived",
            component="voice",
            operation="archive",
            outcome=outcome,
            count=buffered_bytes,
            turn_id=turn_id,
        )
    else:
        emit_event(
            "voice.reply_archived",
            component="voice",
            operation="archive",
            outcome=outcome,
            turn_id=turn_id,
        )


#: The stages a turn's wait is handed to, in the order it passes through them.
#: Spelled the same as `metrics.py::_STAGES`, which is the closed set the
#: histogram accepts: a stage this file invents and the manifest has not heard
#: of is clamped to "unknown" and the observation is lost, silently.
TurnStage = Literal[
    "endpoint",
    "stt",
    "context",
    "persist_user",
    "llm",
    "reply_gate",
    "tts",
    "output",
]

#: What a stage has to say about itself when it ends. "incomplete" is a stage
#: the turn walked through with nothing for it to do; "rejected" is one that
#: finished by refusing the turn. Both are recorded rather than skipped — a
#: stage that sometimes reports nothing reads on a dashboard exactly like a
#: stage that was never wired up.
StageOutcome = Literal["success", "error", "incomplete", "rejected"]

#: Stages a message passes through once per VAD-split fragment rather than once
#: per message: a long turn is decoded in pieces, and each piece is endpointed,
#: decoded and looked up on its own. Arriving at one of them again is the next
#: fragment of the message being assembled, not the next message.
_STAGES_BEFORE_THE_MODEL: frozenset[str] = frozenset({"endpoint", "stt", "context"})

#: The same stages in the order a turn passes through them, for the breakdown
#: written beside the trace. Read off `TurnStage` rather than repeated, so a
#: stage added there cannot go missing from the log without anyone noticing.
_TURN_STAGES: tuple[str, ...] = get_args(TurnStage)

#: Past this, whatever the clock is still holding is not a wait anyone is
#: sitting through. Anything measured against it would be an interval made
#: mostly of a quiet room, so it is dropped and the clock let go instead.
_A_TURN_CANNOT_TAKE_THIS_LONG_S = 120.0

#: A turn passes through eight stages, a few of them more than once when the
#: detector splits the message. A turn that keeps arriving at landmarks past
#: this is a bug somewhere upstream, and the accumulated shape of it stops
#: growing rather than becoming a leak — the histogram still records every one.
_A_TURN_CANNOT_HAVE_THIS_MANY_STAGES = 32


def _placed_on_the_wall(opened_at: float, opened_wall_ns: int, reading: float) -> int:
    """A monotonic reading, as the wall-clock nanosecond of the same instant.

    Durations stay the monotonic clock's to state; the wall clock only says
    where on a timeline a trace backend understands the turn began, so that an
    interval measured monotonically can be drawn there. Reading the wall clock
    afresh at each landmark instead would let a step of it fall between two of
    them, and the published spans would then disagree with the histogram they
    were derived from.
    """
    return opened_wall_ns + int((reading - opened_at) * 1e9)


class TurnClock:
    """Where one turn's wait goes, in landmarks this app stamps itself.

    The wait between someone finishing a sentence and hearing an answer was
    attributed from Pipecat's per-processor timings, which know nothing about
    turns: they name a stage by matching a third-party class name, cover only
    the processors that happen to be timed, and cannot be added up. Most of the
    wait was therefore attributed to nothing at all.

    Here the intervals are a partition by construction. One cursor moves
    forward through the turn and every landmark reports the whole distance from
    the last one, so the recorded stages sum to the turn's wait with no gap
    between them and no double count — whatever ran in a gap is named by the
    stage that ends it, which is the honest answer to "where did the time go".

    Three properties are worth stating because the failures they prevent are
    all silent:

    * A duration can never be negative, and this is enforced rather than
      argued. The cursor only ever moves to a reading already taken, so a
      landmark arriving out of order — the pipeline's processors each run their
      own task — still measures a real, forward interval. What that argument
      leaves out is the clock: `time.monotonic` is monotonic per the standard
      and is not on this platform (see `mark`), so a landmark whose reading came
      out behind the cursor is refused and counted instead of published.
    * A duration can never be absurd. A turn older than
      ``_A_TURN_CANNOT_TAKE_THIS_LONG_S`` is nobody's wait any more; marking
      against it is dropped and the clock let go.
    * A turn that never finishes cannot bleed into the next one. The clock is
      let go when the audio reaches the peer, when a turn is abandoned, and
      whenever the next end of speech arrives with the previous turn already
      past the point where the model had it.

    One turn is in flight at a time per pipeline, which is why an instance is
    built per pipeline and handed to each processor that marks a landmark. A
    module-level one would have concurrent sessions stamping each other's
    turns.

    The same landmarks are also kept as intervals and published, once the turn
    ends with an answer, as a single trace: a `voice.turn` root with one child
    per stage. A histogram answers "how long is a stage, usually"; the question
    asked of a bad turn is "this one took forty seconds — which part", and only
    a trace of that turn answers it. Nothing is held open to build it, for the
    reason spelled out on `_emit_turn_trace`.
    """

    def __init__(self) -> None:
        #: When the turn in flight began, or None when none is.
        self._opened_at: float | None = None
        #: The same instant on the wall clock, which is the only anchor a
        #: monotonic interval can be drawn against on a trace timeline.
        self._opened_wall_ns: int | None = None
        #: The last landmark's reading — the point every next one measures from.
        self._cursor: float | None = None
        #: The stage that reading belongs to, which is how a fresh end of
        #: speech tells a continued message from a new one.
        self._last_stage: TurnStage | None = None
        #: The stages passed so far, as already-ended intervals waiting for the
        #: turn to finish so they can be published together.
        self._stages: list[CompletedSpan] = []

    def start(self) -> None:
        """Open a turn at the end of the speech that is going to be answered.

        A message the detector split into fragments reaches here once per
        fragment. Only the first opens a turn: re-opening on a later fragment
        would rebase the cursor mid-message and cut the partition in half.
        """
        now = time.monotonic()
        if (
            self._opened_at is not None
            and self._last_stage in _STAGES_BEFORE_THE_MODEL
            and now - self._opened_at <= _A_TURN_CANNOT_TAKE_THIS_LONG_S
        ):
            return
        self._opened_at = now
        self._opened_wall_ns = time.time_ns()
        self._cursor = now
        self._last_stage = None
        # A turn opened over one that never reached its answer inherits none of
        # its stages: they were measured against the anchor being replaced here,
        # and drawn against the new one they would fall outside their own root.
        self._stages = []

    def since_opened_s(self) -> float | None:
        """How long ago the speech the turn in flight answers ended; None when none."""
        if self._opened_at is None:
            return None
        return max(0.0, time.monotonic() - self._opened_at)

    def abandon(self) -> None:
        """Let go of a turn nobody is waiting on, so the next one starts clean."""
        self._opened_at = None
        self._opened_wall_ns = None
        self._cursor = None
        self._last_stage = None
        self._stages = []

    def mark(self, stage: TurnStage, outcome: StageOutcome = "success") -> None:
        """Hand everything since the last landmark to `stage`."""
        from therapy.voice.fence import session_is_live

        if not session_is_live():
            # A superseded pipeline's remaining stages are nobody's wait. Letting
            # them through would mix a dead conversation's timings into the live
            # one's histogram, where they are indistinguishable from it.
            return
        now = time.monotonic()
        if self._opened_at is None or self._cursor is None:
            return
        if now - self._opened_at > _A_TURN_CANNOT_TAKE_THIS_LONG_S:
            self.abandon()
            return
        cursor = self._cursor
        elapsed = now - cursor
        # A later reading smaller than an earlier one is supposed to be
        # impossible, and on the virtualised host this runs on it is not: the
        # only clocksource offered is `tsc`, read per-vCPU straight through the
        # vDSO, and the guest is given neither `tsc_reliable` nor `tsc_adjust`.
        # Measured in this container at 13 backward steps in 177M reads free
        # running against 0 in 177M pinned to one vCPU, worst step -1.6 ms --
        # larger than most of the stages timed here. Every clock with better
        # than millisecond resolution is affected (`MONOTONIC`, `MONOTONIC_RAW`,
        # `BOOTTIME` all measured); the one coherent clock, `MONOTONIC_COARSE`,
        # ticks at 1 ms and would report a 0.3 ms stage as zero.
        #
        # So the reading is refused rather than repaired. Clamping to zero would
        # publish "this stage took no time", which is a wrong number wearing a
        # plausible face -- indistinguishable on a dashboard from work that
        # really was instant. Dropping it and saying so leaves the histogram
        # honest and the loss countable. The cursor stays on the last reading
        # that was trustworthy, so the damage stops at this stage instead of
        # inflating the next one by the same amount.
        measurable = elapsed >= 0.0
        if measurable:
            self._note_stage(stage, outcome, since=cursor, until=now)
            self._cursor = now
        self._last_stage = stage
        if stage == "output":
            # The audio is with the peer: this turn's wait is over, and the
            # rest of the reply's audio is not eight more turns. The trace goes
            # out first, because letting the turn go is what clears it.
            # A refused reading does not hold the turn open -- it ended, only
            # its last interval is unknown -- so the trace closes on the cursor.
            self._emit_turn_trace(now if measurable else cursor)
            self.abandon()
        from therapy.observability.telemetry import record_metric

        if not measurable:
            record_metric(
                "therapy_turn_stage_clock_incoherent_total",
                1,
                {"stage": stage, "outcome": outcome},
            )
            return
        record_metric(
            "therapy_turn_stage_duration_seconds",
            elapsed,
            {"stage": stage, "outcome": outcome},
        )

    def _note_stage(
        self, stage: TurnStage, outcome: StageOutcome, *, since: float, until: float
    ) -> None:
        """Keep this stage as an interval on the wall clock the turn opened on."""
        opened_at = self._opened_at
        opened_wall_ns = self._opened_wall_ns
        if opened_at is None or opened_wall_ns is None:
            return
        if len(self._stages) >= _A_TURN_CANNOT_HAVE_THIS_MANY_STAGES:
            return
        self._stages.append(
            CompletedSpan(
                name=f"voice.turn.{stage}",
                start_time_ns=_placed_on_the_wall(opened_at, opened_wall_ns, since),
                end_time_ns=_placed_on_the_wall(opened_at, opened_wall_ns, until),
                attributes={"stage": stage, "outcome": outcome},
            )
        )

    def _emit_turn_trace(self, until: float) -> None:
        """Publish the finished turn as one trace: a root over its stages.

        Built retroactively rather than held open, and that is the whole shape
        of the design. Each processor runs its own task and returns as soon as
        it has passed the frame on, so a span opened at one landmark and closed
        at another would have to survive between `process_frame` calls — and
        would then leak on exactly the turn that never reaches its answer,
        which is the turn anyone goes looking for. Every span here is created
        and ended inside this call, from readings taken while the turn ran.

        Only a turn that ended with audio at the peer arrives here. The
        abandoned ones — a superseded session, a turn older than anybody's
        patience, a barge-in — are somebody's cut-off attempt rather than a
        wait that was sat through, and a root for one would put a two-minute
        span in the trace store for a turn that never happened.
        """
        opened_at = self._opened_at
        opened_wall_ns = self._opened_wall_ns
        if opened_at is None or opened_wall_ns is None or not self._stages:
            return
        from therapy.observability.telemetry import emit_completed_trace

        emit_completed_trace(
            "voice.turn",
            component="voice",
            operation="turn",
            start_time_ns=opened_wall_ns,
            end_time_ns=_placed_on_the_wall(opened_at, opened_wall_ns, until),
            children=tuple(self._stages),
        )
        # The same partition, written where it can be read without a trace
        # store. The trace is the better tool and stays the primary one, but it
        # only answers to somebody who can reach the collector — and the
        # collector's OTLP ports are not published, so on this host the
        # breakdown of the wait an owner actually sat through was unreadable
        # while every other phase of a turn had a line in the log. Sized against
        # `voice.negotiate`, which established this field: every stage every
        # time, zeros included, so a stage that was fast and a stage the turn
        # never reached are told apart, and their sum against `duration_ms`
        # names whatever was spent between them rather than in any of them.
        emit_event(
            "voice.turn",
            component="voice",
            operation="turn",
            outcome="success",
            duration_ms=(until - opened_at) * 1000,
            phase_ms=self._partition_field(),
        )

    def _partition_field(self) -> str:
        """The turn's stages as `name=ms` pairs, in the order they are passed.

        A stage reached more than once is one message split into fragments —
        each endpointed, decoded and looked up on its own — so the readings are
        added up rather than overwritten: what the stage cost this turn is all
        the time the turn spent in it.
        """
        spent = dict.fromkeys(_TURN_STAGES, 0.0)
        for span in self._stages:
            stage = str(span.attributes.get("stage", ""))
            if stage in spent:
                spent[stage] += (span.end_time_ns - span.start_time_ns) / 1e6
        return ",".join(f"{name}={value:.0f}" for name, value in spent.items())

    @contextmanager
    def stage(self, stage: TurnStage) -> Generator[None, None, None]:
        """Hand the block's work to `stage`, saying so if it ended badly."""
        try:
            yield
        except BaseException:
            self.mark(stage, "error")
            raise
        self.mark(stage)


class TTFAMonitor(FrameProcessor):
    """Logs time from end-of-user-speech to first synthesized audio."""

    def __init__(self, clock: TurnClock | None = None, *, provider: str | None = None) -> None:
        _initialize_frame_processor(self)
        self._provider = _env_provider_label(provider)
        self._turn_clock = clock or TurnClock()
        self._turn_started_at: float | None = None
        # First reply of a pipeline pays model warm-up; label it honestly
        # (an audit found the mode hard-coded to "warm").
        self._cold = True

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, UserStoppedSpeakingFrame):
            self._turn_started_at = clock.now()
        elif isinstance(frame, (CancelFrame, EndFrame)):
            # The pipeline itself is going away, so nobody is waiting on the
            # turn it was carrying and its clock stops here rather than running
            # on into the next one.
            #
            # `InterruptionFrame` deliberately does NOT belong in this list.
            # Pipecat raises one around an ordinary turn, not only on a
            # barge-in, and letting it abandon the clock mid-turn made every
            # later landmark return without recording — silently. Measured
            # against the real pipeline, that dropped `persist_user`, `llm`,
            # `reply_gate`, `tts` and `output` from turns that completed
            # normally, and which stages survived varied from run to run, so
            # the stages no longer partitioned the wait they are supposed to
            # account for. A stage that vanishes reads, on a dashboard,
            # exactly like one that was never wired up. The turn's own
            # landmarks already bound its life: `start()` refuses to rebase
            # mid-message and reopens on a genuinely new one, `mark("output")`
            # lets go when the audio reaches the peer, and a turn older than
            # `_A_TURN_CANNOT_TAKE_THIS_LONG_S` is dropped on the next mark.
            self._turn_clock.abandon()
        elif isinstance(frame, TTSAudioRawFrame) and self._turn_started_at is not None:
            ttfa = clock.measure(self._turn_started_at)
            self._turn_started_at = None
            # The reply is audible: everything since the opening sentence went
            # out was synthesis, and this is the first sample of it.
            self._turn_clock.mark("tts")
            from therapy.observability.telemetry import record_metric

            # The span marks the boundary and gives the event a trace to sit
            # in; its own duration is not the TTFA and must not be read as it.
            # The latency spans two `process_frame` calls, and a span held open
            # between them would leak on exactly the failure being chased — a
            # user who stops speaking and never gets a reply.
            # `duration_ms` on the event below is the measurement.
            with broad_span("voice.turn_boundary", component="voice", operation="turn"):
                # Both of these are the latency and nothing else, so a turn the
                # clock cannot measure is counted and left unpublished rather
                # than reported as a reply that arrived instantly. The span
                # still marks the boundary, which happened either way.
                if ttfa is None:
                    clock.record_clock_refusal()
                else:
                    record_metric(
                        "therapy_turn_ttfa_seconds",
                        ttfa,
                        {
                            "provider": self._provider,
                            "mode": "cold" if self._cold else "warm",
                        },
                    )
                    emit_event(
                        "turn.ttfa",
                        component="voice",
                        operation="turn",
                        outcome="success",
                        duration_ms=ttfa * 1000,
                    )
                self._cold = False
        await self.push_frame(frame, direction)


#: How long a spoken reply's text waits for its archived audio before a visible
#: preview is sent. The durable voice obligation remains pending after preview;
#: only archived audio or an honest permanent audio failure terminates it.
_REPLY_TEXT_HOLD_S: Final = 20.0

#: Teardown waits no longer for assistant archive work to drain.
_ASSISTANT_ARCHIVE_DRAIN_TIMEOUT_S: Final = 1.0

#: How long a cancelled pipeline's pending End may still drain before the cancel
#: goes past it (A3): an End not stuck reaches the sink within the archive's own
#: drain bound, the one bounded wait it has.
#: Twice that bound: the wait itself whole, and as long again for its other hops.
_STUCK_END_GRACE_S: Final = 2 * _ASSISTANT_ARCHIVE_DRAIN_TIMEOUT_S

#: How long a `CancelFrame` may take to reach the sink before its pipeline is
#: ended without it: pipecat's own bound, given to the worker as its cancel
#: timeout, and kept for a cancel sent past a pending End, which pipecat's push
#: task would otherwise wait for without one.
_PIPELINE_CANCEL_TIMEOUT_S: Final = CANCEL_TIMEOUT_SECS


def _end_the_push_tasks_wait(worker: PipelineWorker) -> None:
    """End a pipecat worker's wait for an End, a Stop or a Cancel to reach its sink.

    The one place that reaches into pipecat's worker (read against 1.5.0): its push
    task waits on `_pipeline_end_event`, which only its sink sets, and for an End or
    a Stop without any bound. Setting it is what the sink does at a `CancelFrame`:
    the push task then finishes the worker and cleans its pipeline up. Pinned by
    `test_the_worker_adapter_touches_the_pipecat_it_was_read_against`.
    """
    worker._pipeline_end_event.set()  # pyright: ignore[reportPrivateUsage]


@dataclass(slots=True)
class _SynthesisBuffer:
    execution: _SynthesisExecutionFrame
    chunks: list[bytes]
    start_frame_id: int
    sample_rate: int = 24_000
    progressed_at: float = field(default_factory=lambda: time.monotonic())
    playout_truncated: bool = False
    text_only: bool = False


@dataclass(slots=True)
class _LiveAnswerPlayout:
    context: _SynthesisBuffer
    session_id: str
    turn_id: int
    generation: str
    sample_rate: int
    source_samples: int = 0
    output_samples: int = 0
    output_rate: int = 0
    stop_frame_id: int | None = None
    output_stopped: bool = False

    def message(self, phase: Literal["start", "end"]) -> dict[str, object]:
        return {
            "type": "answer_playout",
            "phase": phase,
            "session_id": self.session_id,
            "answer_turn_id": self.turn_id,
            "owner_generation": self.generation,
        }


@dataclass(frozen=True, slots=True)
class _PendingAssistantPublication:
    transcript: OutputTransportMessageUrgentFrame
    direction: FrameDirection
    execution_id: str | None


def _synthesis_generation_is_always_current(
    execution: _SynthesisExecutionFrame,
) -> bool:
    """Default generation predicate for isolated archiver use."""
    del execution
    return True


class AssistantVoiceArchiver(FrameProcessor):
    """Publish a spoken reply together with its durable audio.

    The text is held briefly for the common case where audio lands with it. If
    synthesis runs longer, a text preview is sent while the durable generation
    keeps retrying. A preview never completes or downgrades the voice reply.
    """

    def __init__(
        self,
        persist: Callable[[int, str | None, bytes, int], bool],
        settle_text: Callable[[_SynthesisExecutionFrame], bool] | None = None,
        answer_completed: Callable[[_SynthesisExecutionFrame | None], None]
        | None = None,
        preserve_on_supersede: Callable[[], bool] | None = None,
        generation_is_current: Callable[[_SynthesisExecutionFrame], bool] | None = None,
        text_hold_s: float = _REPLY_TEXT_HOLD_S,
        words_shown: Callable[[int | None, str], None] | None = None,
        before_answer_reported: Callable[[_SynthesisExecutionFrame], Awaitable[None]]
        | None = None,
        text_answer_completed: Callable[[int | None], None] | None = None,
        barged_in: Callable[[tuple[tuple[int, str], ...]], None] | None = None,
    ) -> None:
        _initialize_frame_processor(self)
        self._settle_text = settle_text
        self._persist = persist
        #: Told, as their voice stops, the stored replies (turn, claim) a barge-in
        #: settles as words.
        self._barged_in = barged_in
        #: The stored reply whose voice was last handed to the output, and its words.
        self._on_air: tuple[int, str] | None = None
        #: Awaited once a spoken answer is archived, before it is shown and reported
        #: finished: where a test seam can hold an answer complete in the store.
        self._before_answer_reported = before_answer_reported
        self._text_hold_s = text_hold_s
        #: Told (turn, execution) when a reply's words go on screen without its
        #: voice, so the voice still waiting is served first (D2 tier 0).
        self._words_shown = words_shown
        self._preview_tasks: dict[str, asyncio.Task[None]] = {}
        self._preview_sent: set[str] = set()
        #: Called once an answer is finished and durable with archived audio.
        #: Cancellation signals completion only for persistence already known to
        #: have succeeded; unknown writes are fenced and released as text only.
        self._answer_completed = answer_completed
        self._text_answer_completed = text_answer_completed
        #: When this returns true the archiver must not give the answer up on
        #: supersede: it flushes whatever audio it has buffered instead. This is
        #: the owner-left detach case (AC-8) — the owner backgrounded the app and
        #: the buffered audio IS the answer that has to survive. A predicate
        #: rather than a flag because the archiver is constructed once per
        #: pipeline while the detach wait arms and disarms around it.
        self._preserve_on_supersede = preserve_on_supersede
        self._generation_is_current: Callable[[_SynthesisExecutionFrame], bool] = (
            generation_is_current or _synthesis_generation_is_always_current
        )
        self._execution_queue: deque[_SynthesisExecutionFrame] = deque()
        self._cancelled_executions = _CancelledExecutions()
        self._contexts: dict[str, _SynthesisBuffer] = {}
        self._pending_transcripts: dict[str, OutputTransportMessageUrgentFrame] = {}
        self._flush_tasks: dict[str, asyncio.Task[None]] = {}
        self._flush_metadata: dict[
            str, tuple[FrameDirection, int, str | None, _SynthesisExecutionFrame]
        ] = {}
        self._flush_disposed: set[str] = set()
        self._flush_timeouts: set[str] = set()
        self._ordered_release_tasks: dict[str, asyncio.Task[None]] = {}
        self._direct_release_tasks: set[asyncio.Task[None]] = set()
        self._cancel_drain_task: asyncio.Task[None] | None = None
        self._pending_publications: dict[int, _PendingAssistantPublication] = {}
        self._publication_sequences: dict[str, int] = {}
        self._archive_outcomes: dict[str, str] = {}
        self._cancel_disposed = False
        self._release_tail: asyncio.Task[None] | None = None
        self._direct_release_sequence = 0
        self._publication_sequence = 0
        #: A reply handed on upstream whose transcript has not reached me yet.
        self._expected = False
        self._playout_generation: Callable[[], str] | None = None
        self._playout: _LiveAnswerPlayout | None = None
        self._transport_tts_start: TTSStartedFrame | None = None
        self._transport_tts_overlap = False

    def bind_live_playout(
        self, output: FrameProcessor, generation: Callable[[], str],
    ) -> Callable[[], None]:
        self._playout_generation = generation
        output.add_event_handler(  # pyright: ignore[reportUnknownMemberType]
            "on_after_push_frame", self._observe_transport_playout,
        )
        return partial(
            output.remove_event_handler,  # pyright: ignore[reportUnknownMemberType]
            "on_after_push_frame",
            self._observe_transport_playout,
        )

    async def _note_playout_samples(
        self, context: _SynthesisBuffer, frame: TTSAudioRawFrame,
    ) -> None:
        generation = self._playout_generation
        if generation is None or not frame.audio or context.playout_truncated:
            return
        live = self._playout
        if live is not None and live.context is not context:
            await self._finish_playout(completed=False)
        if frame.sample_rate <= 0 or frame.num_channels != 1 or len(frame.audio) % 2:
            await self._finish_playout(completed=False)
            return
        if not context.chunks:
            execution = context.execution
            transcript = self._pending_transcripts.get(execution.execution_id)
            session = None if transcript is None else transcript.message.get("session_id")
            if isinstance(session, str) and execution.turn_id is not None:
                live = _LiveAnswerPlayout(
                    context, session, execution.turn_id, generation(), frame.sample_rate,
                )
                self._playout = live
                await self.push_frame(OutputTransportMessageUrgentFrame(message=live.message("start")))
        live = self._playout
        if live is None or live.context is not context:
            return
        if frame.sample_rate != live.sample_rate:
            await self._finish_playout(completed=False)
        else:
            live.source_samples += len(frame.audio) // 2

    async def _observe_transport_playout(self, _output: FrameProcessor, frame: Frame) -> None:
        """The output pushes its rechunked PCM onward only after a successful write."""
        live = self._playout
        start = self._transport_tts_start
        owns_output = (
            live is not None and start is not None
            and start.id == live.context.start_frame_id and not self._transport_tts_overlap
        )
        if isinstance(frame, TTSStartedFrame):
            if start is None:
                self._transport_tts_start = frame
            elif start.context_id != frame.context_id:
                self._transport_tts_overlap = True
        elif isinstance(frame, TTSAudioRawFrame) and live is not None and owns_output:
            if (
                frame.sample_rate <= 0 or frame.num_channels != 1 or len(frame.audio) % 2
                or live.output_rate not in (0, frame.sample_rate)
            ):
                await self._finish_playout(completed=False)
            else:
                live.output_rate = frame.sample_rate
                live.output_samples += len(frame.audio) // 2
        elif isinstance(frame, BotStoppedSpeakingFrame) and frame.broadcast_sibling_id is not None:
            if owns_output and live is not None:
                live.output_stopped = True
            self._transport_tts_start = None
            self._transport_tts_overlap = False
            if owns_output and live is not None and live.stop_frame_id is None:
                await self._finish_playout(completed=False)
        elif isinstance(frame, TTSStoppedFrame):
            if start is not None and start.context_id == frame.context_id:
                self._transport_tts_start = None
                self._transport_tts_overlap = False
            if live is not None and live.stop_frame_id == frame.id:
                all_samples = (
                    live.output_samples > 0
                    and live.output_samples * live.sample_rate == live.source_samples * live.output_rate
                )
                await self._finish_playout(completed=live.output_stopped and all_samples)
        elif isinstance(frame, (InterruptionFrame, CancelFrame, EndFrame)):
            self._transport_tts_start = None
            self._transport_tts_overlap = False

    async def _finish_playout(self, *, completed: bool) -> None:
        live = self._playout
        if live is None:
            return
        self._playout = None
        await self.push_frame(OutputTransportMessageUrgentFrame(message={
            **live.message("end"),
            "completed": completed,
            "audio_ms": round(live.source_samples * 1_000 / live.sample_rate),
        }))

    def _stored_words(self, execution_id: str) -> tuple[int, str] | None:
        transcript = self._pending_transcripts.get(execution_id)
        if transcript is None:
            return None
        turn_id, words = transcript.message.get("id"), transcript.message.get("text")
        if type(turn_id) is not int or not isinstance(words, str):
            return None
        return turn_id, words

    def barge_in_subjects(self, *, on_air: bool) -> tuple[tuple[int, str], ...]:
        """The stored replies (turn, words) the owner would talk over now: each I am
        voicing, and, while the bot is `on_air`, the one last handed to the output (a
        voice synthesized whole is talked over only while it plays)."""
        voicing = {
            *(execution.execution_id for execution in self._execution_queue),
            *(context.execution.execution_id for context in self._contexts.values()),
            *self._pending_transcripts,
        } - self._flush_tasks.keys()
        subjects = dict(filter(None, map(self._stored_words, voicing)))
        if on_air and self._on_air is not None:
            subjects.setdefault(*self._on_air)
        return tuple(sorted(subjects.items()))

    def _barged_in_voices(self, frame: Frame) -> tuple[tuple[int, str], ...]:
        """The claimed voices a barge-in stops before they are whole: not one already
        being archived."""
        if not isinstance(frame, _BargeInInterruptionFrame):
            return ()
        voices: dict[str, tuple[int, str]] = {}
        for execution in (
            *self._execution_queue,
            *(context.execution for context in self._contexts.values()),
        ):
            if execution.turn_id in frame.replies and execution.claim_token is not None:
                voices[execution.execution_id] = (execution.turn_id, execution.claim_token)
        for execution_id, transcript in self._pending_transcripts.items():
            turn_id, claim = transcript.message.get("id"), transcript.message.get("_audio_claim")
            if type(turn_id) is int and turn_id in frame.replies and isinstance(claim, str):
                voices.setdefault(execution_id, (turn_id, claim))
        return tuple(
            dict.fromkeys(
                voice for execution_id, voice in voices.items()
                if execution_id not in self._flush_tasks
            )
        )

    @property
    def answer_pending(self) -> bool:
        """Whether a reply has reached me and is not yet stored or given up.

        True from its transcript or first synthesis until audio is archived,
        including while the text preview is already visible.
        """
        return (
            self._expected
            or bool(self._pending_transcripts)
            or bool(self._contexts)
            or bool(self._execution_queue)
            or bool(self._direct_release_tasks)
            or bool(self._pending_publications)
        )

    def expect_answer(self) -> None:
        """Own a reply from the moment it is handed on, ahead of its transcript."""
        self._expected = True

    def departure_phases(self) -> dict[_DepartureSubject, _DepartureObservation]:
        """Snapshot pending archive phases with progress belonging to each voice."""
        phases: dict[_DepartureSubject, _DepartureObservation] = {
            ("voice", context.execution.execution_id): (_VOICE_HOLD_S, context.progressed_at)
            for context in self._contexts.values()
        }
        for execution_id in self._flush_tasks:
            phases[("archive", execution_id)] = (_COMMIT_OUTCOME_WAIT_S, None)
        queued = set(self._pending_transcripts)
        queued.update(item.execution_id for item in self._execution_queue)
        for execution_id in queued:
            if ("voice", execution_id) not in phases and ("archive", execution_id) not in phases:
                phases[("prestart", execution_id)] = (_VOICE_REPLY_PRESTART_DEADLINE_S, None)
        if not phases and self.answer_pending:
            phases[("publication", None)] = (_COMMIT_OUTCOME_WAIT_S, None)
        return phases

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        forward = True
        if direction == FrameDirection.DOWNSTREAM:
            if (
                isinstance(frame, (TTSStartedFrame, TTSAudioRawFrame, TTSStoppedFrame))
                and _is_standalone_tts(frame.context_id)
            ):
                await self._finish_playout(completed=False)
                await self.push_frame(frame, direction)
                return
            if isinstance(frame, _SynthesisExecutionFrame):
                if frame.execution_id not in self._cancelled_executions:
                    self._execution_queue.append(frame)
                return
            if isinstance(frame, _SynthesisTruncatedFrame):
                context = self._contexts.get(frame.context_id)
                if context is not None:
                    context.playout_truncated = True
                    context.text_only = frame.text_only
                    if self._playout is not None and self._playout.context is context:
                        await self._finish_playout(completed=False)
                return
            if isinstance(frame, _SynthesisOutageFrame):
                # Only a claimed reply is tried again; an unclaimed one keeps what
                # it voiced, stored at its stop.
                context = self._contexts.get(frame.context_id)
                if self._playout is not None and self._playout.context is context:
                    await self._finish_playout(completed=False)
                if context is not None and context.execution.claim_token is not None:
                    del self._contexts[frame.context_id]
                return
            if isinstance(frame, _CancelSynthesisFrame):
                if (
                    self._playout is not None
                    and self._playout.context.execution.execution_id == frame.execution_id
                ):
                    await self._finish_playout(completed=False)
                self._cancelled_executions.add(frame.execution_id)
                await self._cancel_execution(frame.execution_id, direction)
                await self.push_frame(frame, direction)
                return
            if isinstance(frame, TTSStartedFrame):
                if frame.context_id is None:
                    if self._context_for(None) is None:
                        return
                    await self.push_frame(frame, direction)
                    return
                if frame.context_id in self._contexts:
                    await self.push_frame(frame, direction)
                    return
                if (
                    self._contexts
                    and self._preserve_on_supersede is not None
                    and self._preserve_on_supersede()
                ):
                    contexts = list(self._contexts.values())
                    self._contexts.clear()
                    for context in contexts:
                        await self._flush(context, direction)
                execution = (
                    self._execution_queue.popleft() if self._execution_queue else None
                )
                if execution is None or not self._generation_is_current(execution):
                    return
                context_id = frame.context_id or execution.execution_id
                self._contexts[context_id] = _SynthesisBuffer(execution, [], frame.id)
                self._on_air = self._stored_words(execution.execution_id)
            elif isinstance(frame, TTSAudioRawFrame):
                context = self._context_for(frame.context_id)
                if context is None or not self._generation_is_current(
                    context.execution
                ):
                    return
                await self._note_playout_samples(context, frame)
                context.chunks.append(frame.audio)
                context.sample_rate = frame.sample_rate
                now = time.monotonic()
                if frame.audio and now < context.progressed_at + _VOICE_HOLD_S:
                    context.progressed_at = now
            elif (
                isinstance(frame, OutputTransportMessageUrgentFrame)
                and frame.message.get("type") == "transcript"
                and frame.message.get("role") == "assistant"
                and frame.message.get("audio_pending") is not True
            ):
                # A reply with no voice to wait for is finished by its words.
                answer_complete = self._expected
                self._expected = False
                await self._release_direct_transcript(
                    frame,
                    direction,
                    answer_complete=answer_complete,
                )
                return
            elif (
                isinstance(frame, OutputTransportMessageUrgentFrame)
                and frame.message.get("type") == "transcript"
                and frame.message.get("role") == "assistant"
                and frame.message.get("audio_pending") is True
            ):
                self._expected = False
                execution_id = frame.message.get("_synthesis_id")
                if not isinstance(execution_id, str):
                    return
                self._pending_transcripts[execution_id] = frame
                self._track_publication(frame, direction, execution_id)
                if execution_id in self._cancelled_executions:
                    # Its cancel came first, so its execution is dropped upstream:
                    # no voice follows and nothing else would let these words go.
                    await self._release_transcript_ordered(
                        execution_id, direction, has_audio=False
                    )
                    self._note_answer_complete(None)
                    return
                self._hold_text_for_audio(execution_id, frame, direction)
                return
            elif isinstance(frame, TTSStoppedFrame):
                context = self._pop_context(frame.context_id)
                if context is None or not self._generation_is_current(
                    context.execution
                ):
                    return
                if self._playout is not None and self._playout.context is context:
                    self._playout.stop_frame_id = frame.id
                await self._flush(context, direction)
            await _reset_tts_path_state_at_boundary(self, frame, direction)
        if forward:
            await self.push_frame(frame, direction)

    async def _cancel_execution(
        self, execution_id: str, direction: FrameDirection
    ) -> None:
        """Settle one cancelled synthesis: its words stand, its partial voice does not.

        A cancelled execution never reaches `TTSStoppedFrame`, so without this its
        buffer and held transcript would keep `answer_pending` true for good.
        """
        cancelled = next(
            (
                execution
                for execution in self._execution_queue
                if execution.execution_id == execution_id
            ),
            None,
        )
        self._execution_queue = deque(
            execution
            for execution in self._execution_queue
            if execution.execution_id != execution_id
        )
        for context_id, context in list(self._contexts.items()):
            if context.execution.execution_id == execution_id:
                cancelled = context.execution
                del self._contexts[context_id]
        if (
            execution_id in self._pending_transcripts
            and execution_id not in self._flush_tasks
        ):
            await self._release_transcript_ordered(
                execution_id, direction, has_audio=False
            )
            # No voice is coming, so the stored words are the finished answer,
            # as for a reply that never had a voice to wait for.
            self._note_answer_complete(cancelled)

    async def reset_tts_path_state(
        self,
        boundary: _TTSPathBoundary,
        frame: Frame,
        direction: FrameDirection,
    ) -> None:
        """Release or discard archived-reply state at its owning boundary."""
        discarded_turn_id = self._active_client_turn_id()
        barged_in = self._barged_in_voices(frame)
        self._execution_queue.clear()
        if boundary == "response_end":
            return
        await self._finish_playout(completed=False)
        self._on_air = None
        self._cancelled_executions.forget_at(frame)
        owned_flush_timed_out = bool(self._flush_timeouts)
        if not isinstance(frame, InterruptionFrame):
            self._expected = False
        preserve = (
            self._preserve_on_supersede is not None and self._preserve_on_supersede()
        )
        if isinstance(frame, CancelFrame):
            if preserve:
                contexts = list(self._contexts.values())
                self._contexts.clear()
                for context in contexts:
                    await self._flush(context, direction)
            await self._dispose_before_cancel()
            return
        # An owner-left interruption preserves buffered audio; an in-call abort
        # releases the transcript without attaching partial audio.
        if preserve:
            contexts = list(self._contexts.values())
            self._contexts.clear()
            for context in contexts:
                await self._flush(context, direction)
        else:
            for execution_id in list(self._pending_transcripts):
                if execution_id in self._flush_tasks:
                    continue
                await self._release_transcript_ordered(
                    execution_id, direction, has_audio=False
                )
            self._contexts.clear()
            if barged_in and self._barged_in is not None:
                self._barged_in(barged_in)
        # Include boundary-created releases and archives in the same teardown budget.
        if isinstance(frame, EndFrame):
            await self._finish_terminal_boundary(
                preserve, owned_flush_timed_out, discarded_turn_id
            )
            return
        self._flush_timeouts.clear()
        if not preserve and not owned_flush_timed_out:
            _report_reply_turnover("discarded", turn_id=discarded_turn_id)

    async def _finish_terminal_boundary(
        self,
        preserve: bool,
        owned_flush_timed_out: bool,
        discarded_turn_id: str | None,
    ) -> None:
        """Drain terminal work before reporting its final turnover outcome."""
        owned_flush_timed_out = (
            await self._finish_owned_flushes() or owned_flush_timed_out
        )
        self._flush_timeouts.clear()
        if not preserve and not owned_flush_timed_out:
            _report_reply_turnover("discarded", turn_id=discarded_turn_id)

    def _active_client_turn_id(self) -> str | None:
        """Return the sole reply identity owned by active synthesis state."""
        turn_ids = {
            execution.client_turn_id
            for execution in self._execution_queue
            if execution.client_turn_id is not None
        }
        turn_ids.update(
            context.execution.client_turn_id
            for context in self._contexts.values()
            if context.execution.client_turn_id is not None
        )
        return next(iter(turn_ids)) if len(turn_ids) == 1 else None

    def _track_publication(
        self,
        transcript: OutputTransportMessageUrgentFrame,
        direction: FrameDirection,
        execution_id: str | None,
    ) -> int:
        """Remember one transcript until it reaches the downstream processor."""
        self._publication_sequence += 1
        sequence = self._publication_sequence
        if execution_id is not None:
            previous = self._publication_sequences.get(execution_id)
            if previous is not None:
                self._retire_publication(previous)
        self._pending_publications[sequence] = _PendingAssistantPublication(
            transcript=transcript,
            direction=direction,
            execution_id=execution_id,
        )
        if execution_id is not None:
            self._publication_sequences[execution_id] = sequence
        return sequence

    def _retire_publication(self, sequence: int) -> None:
        """Forget one transcript after its downstream publication completes."""
        publication = self._pending_publications.pop(sequence, None)
        if publication is not None and publication.execution_id is not None:
            execution_id = publication.execution_id
            if self._publication_sequences.get(execution_id) == sequence:
                self._publication_sequences.pop(execution_id)
            self._preview_sent.discard(execution_id)
            self._archive_outcomes.pop(execution_id, None)

    async def _dispose_before_cancel(self) -> None:
        """Publish every terminal transcript before cancellation closes output."""
        self._cancel_disposed = True
        flush_metadata = dict(self._flush_metadata)

        releases = self._direct_release_tasks | set(
            self._ordered_release_tasks.values()
        )
        owned = set(self._flush_tasks.values())
        previews = set(self._preview_tasks.values())
        tasks = releases | previews
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        if owned:
            await asyncio.wait(owned, timeout=0)

        # Fenced, not cancelled: a flush cancelled before its first step never
        # starts its write, so whether preserved audio was archived depended on
        # scheduling. The bounded cleanup drain finishes the writes.
        for execution_id in self._pending_transcripts:
            self._flush_disposed.add(execution_id)

        self._release_tail = None
        known_outcomes: set[str] = set()
        for sequence, publication in list(self._pending_publications.items()):
            execution_id = publication.execution_id
            outcome = (
                self._archive_outcomes.get(execution_id)
                if execution_id is not None
                else None
            )
            has_audio = outcome == "archived"
            text_already_out = (
                execution_id is not None and execution_id in self._preview_sent
            )
            if not text_already_out:
                message = _text_only(publication.transcript.message)
                if has_audio:
                    message["has_audio"] = True
                await self.push_frame(
                    OutputTransportMessageUrgentFrame(message=message),
                    publication.direction,
                )
            elif has_audio:
                await self.push_frame(
                    OutputTransportMessageUrgentFrame(
                        message=_audio_attachment(publication.transcript.message)
                    ),
                    publication.direction,
                )
            self._retire_publication(sequence)
            if execution_id is not None and outcome is not None:
                known_outcomes.add(execution_id)
                metadata = flush_metadata.get(execution_id)
                buffered_bytes = metadata[1] if metadata is not None else 0
                client_turn_id = metadata[2] if metadata is not None else None
                _report_reply_turnover(outcome, buffered_bytes, turn_id=client_turn_id)
                if has_audio:
                    self._note_answer_complete(
                        metadata[3] if metadata is not None else None
                    )

        for execution_id, (
            _direction,
            buffered_bytes,
            client_turn_id,
            _execution,
        ) in flush_metadata.items():
            if (
                execution_id in self._pending_transcripts
                and execution_id not in known_outcomes
            ):
                _report_reply_turnover(
                    "archive_timeout",
                    buffered_bytes,
                    turn_id=client_turn_id,
                )
        self._pending_transcripts.clear()
        self._preview_tasks.clear()
        self._preview_sent.clear()
        self._archive_outcomes.clear()
        self._contexts.clear()
        self._flush_timeouts.clear()

    def _context_for(self, context_id: str | None) -> _SynthesisBuffer | None:
        """Resolve an unaddressed helper frame only when ownership is unambiguous."""
        if context_id is not None:
            return self._contexts.get(context_id)
        if len(self._contexts) != 1:
            return None
        return next(iter(self._contexts.values()))

    def _pop_context(self, context_id: str | None) -> _SynthesisBuffer | None:
        """Remove the addressed, or sole unambiguously owned, synthesis context."""
        if context_id is not None:
            return self._contexts.pop(context_id, None)
        if len(self._contexts) != 1:
            return None
        sole_context_id = next(iter(self._contexts))
        return self._contexts.pop(sole_context_id)

    async def _flush(
        self, context: _SynthesisBuffer, direction: FrameDirection
    ) -> None:
        """Start or join the archiver-owned flush for one synthesis execution."""
        execution = context.execution
        execution_id = execution.execution_id
        task = self._flush_tasks.get(execution_id)
        if task is None:
            buffered_bytes = sum(len(chunk) for chunk in context.chunks)
            predecessor = self._release_tail
            task = asyncio.create_task(
                self._flush_owned(context, direction, predecessor),
                name=f"therapy-assistant-archive-{execution_id}",
            )
            self._flush_tasks[execution_id] = task
            self._flush_metadata[execution_id] = (
                direction,
                buffered_bytes,
                execution.client_turn_id,
                execution,
            )
            self._release_tail = task
            task.add_done_callback(
                lambda finished, owned_id=execution_id: self._flush_finished(
                    owned_id, finished
                )
            )
        if self._pipeline_worker is None:
            # Direct callers have no worker teardown drain to own this task.
            await asyncio.shield(task)

    async def _flush_owned(
        self,
        context: _SynthesisBuffer,
        direction: FrameDirection,
        predecessor: asyncio.Task[None] | None,
    ) -> None:
        """Persist and release one transcript independently of frame cancellation."""
        execution = context.execution
        execution_id = execution.execution_id
        has_candidate_audio = bool(context.chunks)
        archived = False
        archive_failed = False
        buffered_bytes = sum(len(chunk) for chunk in context.chunks)
        if has_candidate_audio and execution.turn_id is not None:
            try:
                archived = await run_in_thread(
                    WorkloadClass.REALTIME,
                    self._persist,
                    execution.turn_id,
                    execution.claim_token,
                    b"".join(context.chunks),
                    context.sample_rate,
                )
            except Exception:
                archive_failed = True
                logger.exception(
                    "assistant voice archive persistence failed",
                    extra={"execution_id": execution_id},
                )
            else:
                archive_failed = not archived
        text_settled = (
            context.text_only and not has_candidate_audio and self._settle_text is not None
            and await run_in_thread(WorkloadClass.REALTIME, self._settle_text, execution)
        )
        outcome = (
            "archived" if archived else
            "archive_failed" if archive_failed else
            "text_only" if text_settled else "released_no_audio"
        )
        self._archive_outcomes[execution_id] = outcome
        await self._wait_for_predecessor(predecessor)
        await self._dispose_owned_flush(
            execution_id,
            direction,
            has_audio=archived,
            outcome=outcome,
            buffered_bytes=buffered_bytes,
            client_turn_id=execution.client_turn_id,
            execution=execution,
        )

    @staticmethod
    async def _wait_for_predecessor(
        predecessor: asyncio.Task[None] | None,
    ) -> None:
        """Keep transcript release ordered after the preceding response."""
        if predecessor is None:
            return
        if not predecessor.done():
            done, _pending = await asyncio.wait(
                {predecessor}, timeout=_ASSISTANT_ARCHIVE_DRAIN_TIMEOUT_S
            )
            if predecessor not in done:
                # A hung in-call write may attach audio later; only then can order invert.
                return
        try:
            predecessor.result()
        except asyncio.CancelledError:
            current = asyncio.current_task()
            if current is not None and current.cancelling():
                raise
        except Exception:
            logger.error(
                "preceding assistant archive flush failed before ordered release",
                exc_info=True,
            )

    async def _release_direct_transcript(
        self,
        transcript: OutputTransportMessageUrgentFrame,
        direction: FrameDirection,
        *,
        answer_complete: bool,
    ) -> None:
        """Release a final text-only transcript through the response order gate."""
        predecessor = self._release_tail
        self._direct_release_sequence += 1
        publication_sequence = self._track_publication(transcript, direction, None)
        task = asyncio.create_task(
            self._release_direct_transcript_after(
                transcript,
                direction,
                predecessor,
                publication_sequence=publication_sequence,
                answer_complete=answer_complete,
            ),
            name=f"therapy-assistant-release-{self._direct_release_sequence}",
        )
        self._direct_release_tasks.add(task)
        self._release_tail = task
        task.add_done_callback(
            lambda finished, sequence=publication_sequence: (
                self._direct_release_finished(sequence, finished)
            )
        )
        if self._pipeline_worker is None:
            # A worker owns teardown; its serial urgent-frame handler must not wait.
            await asyncio.shield(task)

    async def _release_direct_transcript_after(
        self,
        transcript: OutputTransportMessageUrgentFrame,
        direction: FrameDirection,
        predecessor: asyncio.Task[None] | None,
        *,
        publication_sequence: int,
        answer_complete: bool,
    ) -> None:
        """Wait for prior disposition, then publish one final text reply."""
        await self._wait_for_predecessor(predecessor)
        await self.push_frame(transcript, direction)
        self._retire_publication(publication_sequence)
        if answer_complete:
            turn_id = transcript.message.get("id")
            canonical_turn_id = (
                turn_id
                if isinstance(turn_id, int) and not isinstance(turn_id, bool)
                else None
            )
            if self._text_answer_completed is None:
                self._note_answer_complete(None)
            else:
                self._text_answer_completed(canonical_turn_id)

    def _direct_release_finished(
        self, publication_sequence: int, finished: asyncio.Task[None]
    ) -> None:
        """Retire a direct transcript release and report unexpected failure."""
        self._direct_release_tasks.discard(finished)
        if finished.cancelled():
            if not self._cancel_disposed:
                self._retire_publication(publication_sequence)
                logger.error("assistant transcript release was cancelled")
            return
        failure = finished.exception()
        if failure is not None:
            logger.error(
                "assistant transcript release failed",
                exc_info=(type(failure), failure, failure.__traceback__),
            )

    async def _release_transcript_ordered(
        self,
        execution_id: str,
        direction: FrameDirection,
        *,
        has_audio: bool,
    ) -> None:
        """Release one held transcript through the response order gate."""
        task = self._ordered_release_tasks.get(execution_id)
        if task is None:
            predecessor = self._release_tail
            task = asyncio.create_task(
                self._release_transcript_after(
                    execution_id,
                    direction,
                    predecessor,
                    has_audio=has_audio,
                ),
                name=f"therapy-assistant-release-{execution_id}",
            )
            self._ordered_release_tasks[execution_id] = task
            self._release_tail = task
            task.add_done_callback(
                lambda finished, owned_id=execution_id: self._ordered_release_finished(
                    owned_id, finished
                )
            )
        if self._pipeline_worker is None:
            # Ordering delays publication, never worker boundary processing.
            await asyncio.shield(task)

    async def _release_transcript_after(
        self,
        execution_id: str,
        direction: FrameDirection,
        predecessor: asyncio.Task[None] | None,
        *,
        has_audio: bool,
    ) -> None:
        """Wait for prior disposition, then publish one held transcript."""
        await self._wait_for_predecessor(predecessor)
        await self._release_transcript(execution_id, direction, has_audio=has_audio)

    def _ordered_release_finished(
        self, execution_id: str, finished: asyncio.Task[None]
    ) -> None:
        """Retire one ordered held-transcript release."""
        if self._ordered_release_tasks.get(execution_id) is finished:
            self._ordered_release_tasks.pop(execution_id)
        if finished.cancelled():
            if not self._cancel_disposed:
                logger.error(
                    "assistant transcript release was cancelled",
                    extra={"execution_id": execution_id},
                )
            return
        failure = finished.exception()
        if failure is not None:
            logger.error(
                "assistant transcript release failed",
                exc_info=(type(failure), failure, failure.__traceback__),
                extra={"execution_id": execution_id},
            )

    async def _dispose_owned_flush(
        self,
        execution_id: str,
        direction: FrameDirection,
        *,
        has_audio: bool,
        outcome: str,
        buffered_bytes: int,
        client_turn_id: str | None,
        execution: _SynthesisExecutionFrame,
    ) -> None:
        """Publish and report one terminal disposition for an owned flush."""
        if execution_id in self._flush_disposed:
            return
        self._flush_disposed.add(execution_id)
        if outcome == "archive_timeout":
            self._flush_timeouts.add(execution_id)
        if has_audio and self._before_answer_reported is not None:
            # Still pending to whoever waits on this answer: it is not yet shown.
            await self._before_answer_reported(execution)
        released = await self._release_transcript(
            execution_id, direction, has_audio=has_audio
        )
        if outcome == "released_no_audio" and not released:
            outcome = "nothing"
        _report_reply_turnover(outcome, buffered_bytes, turn_id=client_turn_id)
        # Only when something was actually finished. A `TTSStoppedFrame` can
        # arrive with nothing pending and nothing buffered -- and an unconditional
        # signal here told a waiter its answer was safe when no answer existed,
        # which ended the wait early and let the cancel kill a reply that was
        # still streaming.
        if has_audio or outcome == "text_only":
            self._note_answer_complete(execution)

    def _flush_finished(self, execution_id: str, finished: asyncio.Task[None]) -> None:
        """Retire one owned flush and surface any unexpected task failure."""
        if self._flush_tasks.get(execution_id) is finished:
            self._flush_tasks.pop(execution_id)
        self._flush_metadata.pop(execution_id, None)
        if finished.cancelled():
            if not self._cancel_disposed:
                logger.error(
                    "assistant voice archive flush was cancelled",
                    extra={"execution_id": execution_id},
                )
            return
        failure = finished.exception()
        if failure is not None:
            logger.error(
                "assistant voice archive flush failed",
                exc_info=(type(failure), failure, failure.__traceback__),
                extra={"execution_id": execution_id},
            )

    def _note_answer_complete(self, execution: _SynthesisExecutionFrame | None) -> None:
        """Say that an answer is finished and durable, if anyone is listening."""
        if self._answer_completed is not None:
            self._answer_completed(execution)

    async def _finish_owned_flushes(self) -> bool:
        """Drain archives then releases within one bound, fencing unfinished work."""
        deadline = (
            asyncio.get_running_loop().time() + _ASSISTANT_ARCHIVE_DRAIN_TIMEOUT_S
        )
        owned = list(self._flush_tasks.items())
        tasks = {task for _execution_id, task in owned}
        pending: set[asyncio.Task[None]] = set()
        if tasks:
            _done, pending = await asyncio.wait(
                tasks, timeout=_ASSISTANT_ARCHIVE_DRAIN_TIMEOUT_S
            )
        for execution_id, task in owned:
            if task not in pending:
                continue
            metadata = self._flush_metadata.get(execution_id)
            if metadata is None:
                continue
            direction, buffered_bytes, client_turn_id, execution = metadata
            await self._dispose_owned_flush(
                execution_id,
                direction,
                has_audio=False,
                outcome="archive_timeout",
                buffered_bytes=buffered_bytes,
                client_turn_id=client_turn_id,
                execution=execution,
            )
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        releases = self._direct_release_tasks | set(
            self._ordered_release_tasks.values()
        )
        if releases:
            _done, unfinished = await asyncio.wait(
                releases,
                timeout=max(0.0, deadline - asyncio.get_running_loop().time()),
            )
            for task in unfinished:
                task.cancel()
            if unfinished:
                await asyncio.gather(*unfinished, return_exceptions=True)
        return bool(pending) or any(
            execution_id in self._flush_timeouts for execution_id, _task in owned
        )

    async def cleanup(self) -> None:
        """Finish owned archives, then stop transcript hold timers."""
        if self._cancel_disposed:
            self._cancel_disposed = False
            # Writes left running by the cancel are fenced; finish them here.
            await self._finish_owned_flushes()
        elif self._cancel_drain_task is None:
            await self._finish_owned_flushes()
        else:
            # Join the already-running drain without restarting its teardown budget.
            await asyncio.shield(self._cancel_drain_task)
            self._cancel_drain_task = None
        await super().cleanup()
        tasks = list(self._preview_tasks.values())
        self._preview_tasks.clear()
        for task in tasks:
            task.cancel()
        for task in tasks:
            with suppress(asyncio.CancelledError):
                await task

    def _hold_text_for_audio(
        self,
        execution_id: str,
        transcript: OutputTransportMessageUrgentFrame,
        direction: FrameDirection,
    ) -> None:
        old_task = self._preview_tasks.pop(execution_id, None)
        if old_task is not None:
            old_task.cancel()
        self._preview_sent.discard(execution_id)
        self._preview_tasks[execution_id] = asyncio.get_running_loop().create_task(
            self._publish_text_after_hold(execution_id, transcript, direction)
        )

    async def _publish_text_after_hold(
        self,
        execution_id: str,
        transcript: OutputTransportMessageUrgentFrame,
        direction: FrameDirection,
    ) -> None:
        await asyncio.sleep(self._text_hold_s)
        if (
            self._pending_transcripts.get(execution_id) is not transcript
            or execution_id in self._preview_sent
        ):
            return
        self._preview_sent.add(execution_id)
        message = _text_only(transcript.message)
        # Words ahead of a voice still being made: the page awaits that voice by name.
        if any(
            context.execution.execution_id == execution_id
            for context in self._contexts.values()
        ):
            message["audio_pending"] = True
        await self.push_frame(
            OutputTransportMessageUrgentFrame(message=message),
            direction,
        )
        if self._words_shown is not None:
            turn_id = transcript.message.get("id")
            self._words_shown(
                turn_id
                if isinstance(turn_id, int) and not isinstance(turn_id, bool)
                else None,
                execution_id,
            )

    async def _release_transcript(
        self, execution_id: str, direction: FrameDirection, *, has_audio: bool
    ) -> bool:
        """Publish the held transcript, and say whether there was one to publish."""
        transcript = self._pending_transcripts.pop(execution_id, None)
        if transcript is None:
            return False
        task = self._preview_tasks.pop(execution_id, None)
        if task is not None:
            task.cancel()
        text_already_out = execution_id in self._preview_sent
        if not text_already_out:
            # One reply, one `transcript`: with its audio when there is any.
            message = _text_only(transcript.message)
            if has_audio:
                message["has_audio"] = True
            await self.push_frame(
                OutputTransportMessageUrgentFrame(message=message), direction
            )
            sequence = self._publication_sequences.get(execution_id)
            if sequence is not None:
                self._retire_publication(sequence)
            return True
        if has_audio:
            # Its own type, not a second `transcript`: the two halves carry the
            # same turn id, so re-sending `transcript` would be indistinguishable
            # from a second reply to anything that counts replies off the wire.
            await self.push_frame(
                OutputTransportMessageUrgentFrame(
                    message=_audio_attachment(transcript.message)
                ),
                direction,
            )
        sequence = self._publication_sequences.get(execution_id)
        if sequence is not None:
            self._retire_publication(sequence)
        return True


def _audio_attachment(message: Mapping[str, object]) -> dict[str, object]:
    """Build the audio half of a transcript whose text is already delivered."""
    attachment = dict(message)
    attachment.pop("audio_pending", None)
    attachment.pop("_audio_claim", None)
    attachment.pop("_synthesis_id", None)
    attachment["type"] = "transcript_audio"
    attachment["has_audio"] = True
    return attachment


def _text_only(message: Mapping[str, object]) -> dict[str, object]:
    """A transcript message without its audio bookkeeping."""
    text = dict(message)
    text.pop("audio_pending", None)
    text.pop("has_audio", None)
    text.pop("_audio_claim", None)
    text.pop("_synthesis_id", None)
    return text


def _env_provider_label(provider: str | None = None) -> str:
    from therapy.observability.model import Provider, normalize_enum

    return normalize_enum(
        provider or os.environ.get("THERAPY_LLM", "anthropic"), Provider, Provider.UNKNOWN
    ).value


class _OrderedAnswerDisplay(FrameProcessor):
    """Arbitrate committed text just before the transport, after any audio hold."""

    def __init__(
        self, store: MemoryStore, requires_receipt: Callable[[], bool], pc_id: str,
    ) -> None:
        _initialize_frame_processor(self)
        self._store = store
        self._requires_receipt = requires_receipt
        self._pc_id = pc_id
        self.generation = store.transcript_generation()
        self._displayed: set[tuple[str, int]] = set()
        self._audio_forwarded: set[tuple[str, int]] = set()

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if direction == FrameDirection.DOWNSTREAM and isinstance(frame, OutputTransportMessageUrgentFrame):
            message = _object_mapping(_runtime_value(frame.message))
            if message is not None and message.get("type") in ("transcript", "transcript_audio", "session"):
                message = {**message, "owner_generation": self.generation}
                frame.message = message
                if message.get("type") == "session":
                    self._remember_snapshot_answers(message)
            if (
                message is not None
                and message.get("type") in ("transcript", "transcript_audio")
                and message.get("role") == "assistant"
            ):
                session_id, answer_id = message.get("session_id"), message.get("id")
                if isinstance(session_id, str) and type(answer_id) is int:
                    identity = (session_id, answer_id)
                    has_audio = message.get("has_audio") is True
                    if message.get("type") == "transcript":
                        state, token = await reserve_display(
                            self._store, session_id, answer_id, self.generation,
                            recover_head=partial(self._relay_interrupted_head, session_id, answer_id),
                        )
                        if state == "deferred":
                            return
                        if state == "delivered" and (
                            not frame.metadata.get("therapy.display_replay") or identity in self._displayed
                        ):
                            if (
                                not has_audio
                                or identity not in self._displayed
                                or identity in self._audio_forwarded
                            ):
                                return
                            frame.message = _audio_attachment(message)
                        self._displayed.add(identity)
                        if state == "reserved":
                            self._attach_receipt(frame, message, session_id, answer_id, token)
                    elif has_audio and identity in self._audio_forwarded:
                        return
                    if has_audio:
                        self._audio_forwarded.add(identity)
            if message is not None and message.get("type") in ("transcript", "transcript_audio"):
                outgoing = cast("dict[str, object]", frame.message)
                if outgoing.get("type") == "transcript":
                    await self._add_presentation_seq(outgoing)
                await self._add_audio_duration(outgoing)
        await self.push_frame(frame, direction)

    async def _add_presentation_seq(self, message: dict[str, object]) -> None:
        session_id, turn_id = message.get("session_id"), message.get("id")
        if not isinstance(session_id, str) or type(turn_id) is not int:
            return
        try:
            position = await run_in_thread(
                WorkloadClass.REALTIME, self._store.turn_presentation_seq, session_id, turn_id,
            )
        except sqlite3.Error:
            logger.warning("Unable to read transcript position", exc_info=True)
            return
        if position is not None:
            message["presentation_seq"] = position

    async def _add_audio_duration(self, message: dict[str, object]) -> None:
        if message.get("has_audio") is not True:
            return
        session_id, turn_id = message.get("session_id"), message.get("id")
        if not isinstance(session_id, str) or type(turn_id) is not int:
            return
        try:
            duration = await run_in_thread(
                WorkloadClass.REALTIME, self._store.turn_audio_duration_ms, session_id, turn_id,
            )
        except sqlite3.Error:
            logger.warning("Unable to read archived voice duration", exc_info=True)
            return
        if duration is not None:
            message["audio_duration_ms"] = duration

    def _remember_snapshot_answers(self, message: Mapping[str, object]) -> None:
        session_id, turns = message.get("session_id"), message.get("turns")
        if not isinstance(session_id, str) or not isinstance(turns, list):
            return
        for turn in cast(list[object], turns):
            row = _object_mapping(turn)
            if row is None or row.get("role") != "assistant" or row.get("session_id") != session_id:
                continue
            answer_id = row.get("id")
            if type(answer_id) is int:
                identity = (session_id, answer_id)
                self._displayed.add(identity)
                if row.get("has_audio") is True:
                    self._audio_forwarded.add(identity)

    def _attach_receipt(
        self, frame: OutputTransportMessageUrgentFrame, message: dict[str, object],
        session_id: str, answer_id: int, token: str,
    ) -> None:
        if self._requires_receipt():
            frame.message = {**message, "display_token": token}
        else:
            frame.metadata["therapy.display_handoff"] = (session_id, answer_id, token)

    def interrupted_frame(self, session_id: str, answer: VoiceReplyWriteResult) -> OutputTransportMessageUrgentFrame:
        return OutputTransportMessageUrgentFrame(message={
            "type": "transcript",
            "role": "assistant",
            "session_id": session_id,
            "pc_id": self._pc_id,
            "id": answer.turn_id,
            "text": answer.text,
            "language": answer.language,
            "has_audio": answer.has_audio,
            "owner_generation": self.generation,
        })

    async def _relay_interrupted_head(self, session_id: str, before: int) -> None:
        answer = await run_in_thread(
            WorkloadClass.REALTIME, self._store.recoverable_answer_display,
            session_id, self.generation, before=before,
        )
        if answer is None:
            return
        token = uuid.uuid4().hex
        state = await run_in_thread(
            WorkloadClass.REALTIME, self._store.reserve_answer_display,
            session_id, answer.turn_id, token, self.generation,
        )
        if state != "reserved":
            return
        frame = self.interrupted_frame(session_id, answer)
        message = cast("dict[str, object]", frame.message)
        await self._add_presentation_seq(message)
        await self._add_audio_duration(message)
        self._attach_receipt(frame, message, session_id, answer.turn_id, token)
        identity = (session_id, answer.turn_id)
        self._displayed.add(identity)
        if answer.has_audio:
            self._audio_forwarded.add(identity)
        await self.push_frame(frame, FrameDirection.DOWNSTREAM)

    async def handed_to_transport(self, _transport: FrameProcessor, frame: Frame) -> None:
        """Legacy peers can confirm transport handoff. New peers send a display receipt."""
        receipt = frame.metadata.pop("therapy.display_handoff", None)
        if receipt is not None:
            session_id, answer_id, token = cast(tuple[str, int, str], receipt)
            await run_in_thread(
                WorkloadClass.REALTIME, self._store.acknowledge_answer_display,
                session_id, answer_id, token, self.generation,
            )


class _DurableAcceptanceRelay(FrameProcessor):
    """Release lifecycle waiters after any terminal ACK reaches transport.

    Also the entry point for admission answers: the recogniser decodes inline
    on its system-frame task, so an urgent frame entering at the pipeline source
    waits out any in-flight decode before it can reach the client (spec decision
    2026-10-11: acceptance must not depend on Whisper speed).
    """

    def __init__(
        self,
        accepted: Callable[[str], None],
        *,
        end_received_at: dict[str, float] | None = None,
    ) -> None:
        _initialize_frame_processor(self)
        self._accepted = accepted
        self._end_received_at = end_received_at if end_received_at is not None else {}
        self._started = False

    @property
    def started(self) -> bool:
        """Whether a frame queued here now would be pushed rather than dropped."""
        return self._started

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, StartFrame):
            self._started = True
        await self.push_frame(frame, direction)
        if direction != FrameDirection.DOWNSTREAM or not isinstance(
            frame, OutputTransportMessageUrgentFrame
        ):
            return
        message = frame.message
        if not isinstance(message, dict):
            return
        payload = cast("dict[object, object]", message)
        turn_id = payload.get("turn_id")
        status = payload.get("status")
        if payload.get("type") != "audio_turn_ack" or not isinstance(status, str):
            return
        if not isinstance(turn_id, str):
            return
        self._accepted(turn_id)
        received_at = self._end_received_at.get(turn_id)
        duration_ms = (
            round((time.monotonic() - received_at) * 1_000, 1)
            if received_at is not None
            else None
        )
        reason = payload.get("reason")
        emit_event(
            "voice.turn_admission_sent",
            component="voice",
            operation="admission",
            outcome=status,
            turn_id=turn_id,
            duration_ms=duration_ms,
            reason=reason if isinstance(reason, str) else None,
        )
        if status in {"accepted", "rejected"}:
            self._end_received_at.pop(turn_id, None)


class PresenceRelay(FrameProcessor):
    """Pushes authoritative companion presence to the client.

    companion.js can *infer* presence, but the pipeline witnesses it exactly:
    the VAD opens and closes each user turn, and the output transport reports
    when the bot's audio starts and stops. Emitting it here makes the avatar
    track the real machine — above all 'thinking', the user-stopped→reply gap
    the client could only guess at.

    Placed just above ``transport.output()``: user speaking frames pass through
    on their way down, and the bot speaking frames the output emits travel back
    up through here. Emissions are deduped, and a dropped message self-heals on
    the next transition (the client falls back to inference if none arrive).
    """

    def __init__(
        self,
        modality: ReplyModality,
        a_held_turn_is_in_flight: Callable[[], bool] = lambda: False,
    ) -> None:
        _initialize_frame_processor(self)
        self._modality = modality
        self._a_held_turn_is_in_flight = a_held_turn_is_in_flight
        self._state: str | None = None
        self._barge_started_at: float | None = None
        #: Watchdog state: when 'speaking' began, and whether the stall event
        #: has fired for this episode. See the stall check in process_frame.
        self._speaking_since: float | None = None
        self._speaking_stall_reported = False
        #: Held from the moment I stop speaking until the answer is out, so the
        #: background housekeeping keeps off the model while I wait. See
        #: `therapy.voice.floor`.
        self._floor: object | None = None

    @property
    def bot_speaking(self) -> bool:
        """Return whether bot audio is currently in flight."""
        return self._state == "speaking"

    @property
    def speaking_since(self) -> float | None:
        """When the bot audio now in flight started (`clock.now`)."""
        return self._speaking_since

    def _hold_the_floor(self, holding: bool) -> None:
        """Say, once per turn, whether somebody is waiting on this machine.

        This relay is already the only thing that watches a whole turn from
        the owner's last word to the last word back. Anything else would be a
        worse copy of the same reading, so the fact is published from here.
        """
        if holding and self._floor is None:
            self._floor = floor.take()
        elif not holding and self._floor is not None:
            floor.give_back(self._floor)
            self._floor = None

    def release_floor(self) -> None:
        """Stop claiming anybody is waiting — for a pipeline being torn down."""
        self._hold_the_floor(False)

    async def _emit(self, state: str) -> None:
        if state == self._state:
            return
        self._state = state
        if state == "speaking":
            self._speaking_since = clock.now()
            self._speaking_stall_reported = False
        else:
            self._speaking_since = None
        # 'thinking' and 'speaking' are the two halves of the owner waiting;
        # 'listening' is the app with nothing owed to anybody.
        self._hold_the_floor(state != "listening")
        await self.push_frame(
            OutputTransportMessageUrgentFrame(message=presence_message(state))
        )
        _count_data_channel("presence", "sent")

    def _finish_barge_in(self, outcome: str) -> None:
        """Record a detected interruption once its audio-stop outcome is known."""
        if self._barge_started_at is None:
            return
        from therapy.observability.telemetry import record_metric

        record_metric("therapy_barge_ins_total", 1, {"outcome": outcome})
        stopped_in = clock.measure(self._barge_started_at)
        if stopped_in is None:
            # The interruption happened and is counted above; only how long the
            # audio took to stop is unknown.
            clock.record_clock_refusal()
        else:
            record_metric(
                "therapy_barge_in_stop_seconds",
                stopped_in,
                {"outcome": outcome},
            )
        self._barge_started_at = None

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        # A reply whose text is already on the wire but whose TTS tail never
        # completes leaves us in 'speaking' forever — every settled-state
        # consumer starves. Say so, once per episode.
        if (
            self._speaking_since is not None
            and not self._speaking_stall_reported
            and clock.now() - self._speaking_since > 120.0
        ):
            self._speaking_stall_reported = True
            emit_event(
                "voice.presence_stuck_speaking",
                severity=logging.WARNING,
                component="voice",
                operation="presence",
                outcome="stalled",
            )
        provenance = getattr(frame, "provenance", "live")
        if (
            isinstance(frame, (UserStartedSpeakingFrame, UserStoppedSpeakingFrame))
            and provenance == "scheduler"
        ):
            # A stored recording is not the owner taking the floor: playback keeps
            # `speaking`, and an idle replay holds the floor from its start, since
            # decoding is part of the owner's wait.
            if not self.bot_speaking:
                await self._emit("thinking")
        elif isinstance(frame, UserStartedSpeakingFrame):
            # The user (re)took the floor — barge-in included: back to listening.
            if self._state == "speaking":
                self._barge_started_at = clock.now()
                await self._emit("listening")
            elif self._a_held_turn_is_in_flight():
                # A held recording is already inside the machine and already
                # being worked on, so an endpointer that reopens it mid-flight
                # is not the owner taking the floor back. Saying 'listening'
                # there tells the avatar the app is idle while its owner waits,
                # and — because this relay publishes the floor as it goes — it
                # also lets the background housekeeping onto the model in the
                # middle of the turn. The same fact is what `TurnRelay` consults
                # before it refuses to believe this frame.
                await self._emit("thinking")
            else:
                await self._emit("listening")
        elif isinstance(frame, UserStoppedSpeakingFrame):
            await self._emit("thinking")
        elif isinstance(frame, BotStartedSpeakingFrame):
            self._finish_barge_in("timeout")
            await self._emit("speaking")
        elif isinstance(frame, BotStoppedSpeakingFrame):
            self._finish_barge_in("success")
            await self._emit("listening")
        elif isinstance(frame, (CancelFrame, EndFrame)):
            self._finish_barge_in("error")
            # A pipeline being torn down mid-answer never reaches 'listening'.
            # Nobody is waiting on a connection that has gone, and the tidying
            # should not be stood down for two minutes each time the owner puts
            # the phone in their pocket half way through a sentence.
            self.release_floor()
        elif isinstance(frame, LLMFullResponseEndFrame) and (
            frame.skip_tts if frame.skip_tts is not None else not self._modality.speak
        ):
            # A silent (typed→text) reply produces no bot audio, so no
            # BotStopped will bring us back — return to listening here.
            await self._emit("listening")
        elif isinstance(frame, OutputTransportMessageUrgentFrame):
            message = _object_mapping(_runtime_value(frame.message))
            if (
                message is not None
                and message.get("type") == "transcript"
                and message.get("role") == "user"
                and message.get("modality") == "text"
            ):
                # A typed turn has no VAD frames; its echoed transcript marks thinking.
                await self._emit("thinking")
        await self.push_frame(frame, direction)


class TurnStateRelay(FrameProcessor):
    """Reports where the turn in flight has got to, for the states only we see.

    The client knows what it captured and what it put on the wire; from there
    until a reply it is blind, and silence there is indistinguishable from a
    dropped turn. These are the frames that fill that gap.

    Every message is addressed to this peer, so a state still in flight when a
    connection is replaced cannot be applied to the new conversation's turn.
    """

    def __init__(self, pc_id: str, clock: TurnClock | None = None) -> None:
        _initialize_frame_processor(self)
        self._pc_id = pc_id
        self._state: str | None = None
        # Set once a decode has reported this turn as being transcribed, so the
        # turn's own end — which for a held recording arrives after its words —
        # does not step the state back from answering.
        self._decode_reported = False
        # The last processor a turn's audio passes on its way to the peer, so
        # the last landmark of the turn's clock is stamped here.
        self._turn_clock = clock or TurnClock()

    async def _emit(self, state: str, reason: str | None = None) -> None:
        if state == self._state:
            return
        self._state = state
        await self.push_frame(
            OutputTransportMessageUrgentFrame(
                message=turn_message(self._pc_id, state, reason)
            )
        )
        _count_data_channel("turn", "sent")

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, UserStartedSpeakingFrame):
            # A recogniser that splits one held recording into two segments
            # reaches here twice, and this turn's states are then reported
            # twice — the progress bar stepping backwards mid-reply. Cosmetic,
            # and left alone on purpose: suppressing it needs to know that the
            # second segment belongs to *this* turn, and the only fact
            # available here is that *some* turn is in flight. Two utterances
            # under two seconds apart (AC-3) put a genuinely new turn in that
            # same position, and silencing its states would read as the dropped
            # turn this relay exists to rule out. See `PresenceRelay`, which can
            # be fixed on the coarse fact because idleness is not per-turn.
            self._state = None  # a new turn, and none of the last one's states
            self._decode_reported = False
        elif isinstance(frame, _DecodeStartedFrame):
            # The recording is in and being made out now: the moment the owner's
            # wait for the words begins, not the moment it ends.
            await self._emit("received")
            await self._emit("transcribing")
            self._decode_reported = True
        elif isinstance(frame, UserStoppedSpeakingFrame) and self._decode_reported:
            pass
        elif isinstance(frame, UserStoppedSpeakingFrame):
            # The audio is complete and ours; transcription is what happens to
            # it next, with no frame in between to mark the handover.
            await self._emit("received")
            await self._emit("transcribing")
        elif isinstance(frame, TranscriptionFrame):
            await self._emit("answering")
        elif isinstance(frame, ErrorFrame):
            await self._emit("failed", _turn_failure_reason(self._state))
        elif isinstance(frame, TTSAudioRawFrame):
            # The turn's last landmark: from the TTFA monitor just upstream to
            # here is the audio's own last hop before the transport hands it to
            # the peer. Marking `output` closes the turn, so the rest of the
            # reply's samples are not eight more turns' worth of stages.
            self._turn_clock.mark("output")
        await self.push_frame(frame, direction)


# What the owner can do about it differs by where the turn died, so the reason
# follows the state it died in rather than the exception that ended it.
_TURN_FAILURE_REASONS = {
    "received": "audio_lost",
    "transcribing": "transcription_unavailable",
    "answering": "reply_unavailable",
}


def _turn_failure_reason(state: str | None) -> str:
    return _TURN_FAILURE_REASONS.get(state or "", "reply_unavailable")


_reply_services: dict[str, type[BaseOpenAILLMService]] = {}


def _openai_compatible_client(
    *,
    api_key: str | None,
    base_url: str | None,
    organization: str | None,
    project: str | None,
    default_headers: Mapping[str, str] | None,
    remote_ollama_url: str | None = None,
    before_request: Callable[[], Awaitable[None]] | None = None,
) -> AsyncOpenAI:
    """The client `BaseOpenAILLMService.create_client` builds, over the shared TLS.

    Same connection limits and headers as pipecat 1.5's; the only difference
    is that it reads the process TLS context (`outbound_tls_context`) instead
    of parsing its own: pipecat builds a client for every conversation, on the
    loop, while its handshake is still in flight (31-209 ms of loop CPU inside
    the reconnect, AC-12 hold census, 17 of 90 runs).
    """
    import httpx
    from openai import AsyncOpenAI, DefaultAsyncHttpxClient

    limits = httpx.Limits(
        max_keepalive_connections=100,
        max_connections=1000,
        keepalive_expiry=None,
    )
    tls = outbound_tls_context()
    transport: httpx.AsyncBaseTransport | None = None
    if remote_ollama_url:
        from therapy.dialogue.remote_ollama import (
            CIRCUIT_FILE_ENV,
            RemoteOllamaTransport,
        )

        circuit_file = os.environ.get(CIRCUIT_FILE_ENV)
        transport = RemoteOllamaTransport(
            remote_url=remote_ollama_url,
            circuit_file=Path(circuit_file) if circuit_file else None,
            local_transport=httpx.AsyncHTTPTransport(limits=limits, verify=tls),
            remote_transport=httpx.AsyncHTTPTransport(verify=tls, retries=0),
            health_transport=httpx.AsyncHTTPTransport(verify=tls, retries=0),
            before_request=before_request,
        )
    async def authorize(_request: httpx.Request) -> None:
        if before_request is not None:
            await before_request()

    return AsyncOpenAI(
        api_key=api_key,
        base_url=base_url,
        organization=organization,
        project=project,
        http_client=DefaultAsyncHttpxClient(
            limits=limits,
            verify=tls,
            transport=transport,
            trust_env=False,
            follow_redirects=False,
            event_hooks={"request": [authorize]} if before_request is not None else None,
        ),
        default_headers=default_headers,
        max_retries=0,
    )


class _ClientOptions(TypedDict):
    api_key: str | None
    organization: str | None
    project: str | None


def _client_options(options: Mapping[str, object]) -> _ClientOptions:
    return {
        "api_key": cast(str | None, options.get("api_key")),
        "organization": cast(str | None, options.get("organization")),
        "project": cast(str | None, options.get("project")),
    }


def _reply_words(text: str) -> str:
    """The words of a reply, without case, accents or punctuation."""
    folded = unicodedata.normalize("NFKD", text.casefold())
    bare = "".join(c for c in folded if not unicodedata.combining(c))
    return " ".join(re.findall(r"[^\W_]+", bare))


def _assistant_text(message: object) -> str | None:
    """A spoken reply's text; None for anything else, a tool-call turn included."""
    if not isinstance(message, dict):
        return None
    message = cast("dict[str, object]", message)
    content = message.get("content")
    if (
        message.get("role") != "assistant"
        or message.get("tool_calls")
        or not isinstance(content, str)
        or not _reply_words(content)
    ):
        return None
    return content


def _without_repeated_replies(
    messages: list[ChatCompletionMessageParam],
) -> list[ChatCompletionMessageParam]:
    """The conversation without the replies that were said more than once.

    A small model copies its own words: five "Entendo. Estou aqui para ajudar.
    Como posso apoiar você hoje?" in a row and the next Spanish turn got the
    same sentence in Spanish, 7 of 10 times (session 578ebf33, 2026-12-07).
    A reply said twice tells the model nothing but to say it again.
    """
    said = Counter(
        _reply_words(text)
        for text in map(_assistant_text, messages)
        if text is not None
    )
    return [
        m
        for m in messages
        if (text := _assistant_text(m)) is None or said[_reply_words(text)] < 2
    ]


#: How alike two replies' words are (difflib ratio) before one is the other said again.
_REPEAT_LIKENESS: Final = 0.8
#: New words a reply may open with and still be held as a possible repeat. A
#: repeat that only shares the rest goes out; a reply after a long one does not
#: wait for its whole first sentence to be cleared.
_REPEAT_OPENING_WORDS: Final = 3
#: How many times a reply is asked for before a repeat is let through.
_REPEAT_ASKS: Final = 3


def _shared_words(words: list[str], previous: list[str]) -> int:
    blocks = SequenceMatcher(None, words, previous, autojunk=False).get_matching_blocks()
    return sum(block.size for block in blocks)


def _repeats(words: list[str], previous: list[str]) -> bool:
    shared = _shared_words(words, previous)
    return 2 * shared >= _REPEAT_LIKENESS * (len(words) + len(previous))


def _could_still_repeat(words: list[str], previous: list[str]) -> bool:
    """Whether the rest of a reply could still make it the previous one again.

    At best every word still to come is one of the previous reply's, so a reply
    stops being able to repeat it once its own new words are too many.
    """
    new = len(words) - _shared_words(words, previous)
    return new <= _REPEAT_OPENING_WORDS and 2 * len(previous) >= _REPEAT_LIKENESS * (
        2 * len(previous) + new
    )


class _RepeatGuardedReply:
    """A reply stream that is never the previous reply said again.

    It holds the reply back only while it could still turn out to be the
    previous reply, which a different reply stops being within a few words. If
    it ends as the previous reply, it is dropped unheard and asked for again.
    """

    def __init__(
        self,
        stream: AsyncStream[ChatCompletionChunk],
        previous: str,
        again: Callable[[], Awaitable[AsyncStream[ChatCompletionChunk]]],
    ) -> None:
        self._stream = stream
        self._previous = _reply_words(previous).split()
        self._again = again
        self._closed = False

    def __aiter__(self) -> AsyncIterator[ChatCompletionChunk]:
        return self._guard()

    async def __aenter__(self) -> _RepeatGuardedReply:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()

    async def close(self) -> None:
        self._closed = True
        await self._stream.close()

    async def _guard(self) -> AsyncIterator[ChatCompletionChunk]:
        try:
            for asked in range(_REPEAT_ASKS):
                held: list[ChatCompletionChunk] | None = []
                text = ""
                async for chunk in self._stream:
                    if held is None:
                        yield chunk
                        continue
                    held.append(chunk)
                    delta = chunk.choices[0].delta if chunk.choices else None
                    if delta is not None and delta.tool_calls:
                        for kept in held:
                            yield kept
                        held = None
                    elif delta is not None and delta.content:
                        text += delta.content
                        if not _could_still_repeat(
                            _reply_words(text).split(), self._previous
                        ):
                            for kept in held:
                                yield kept
                            held = None
                if held is None:
                    return
                if asked + 1 == _REPEAT_ASKS or not _repeats(
                    _reply_words(text).split(), self._previous
                ):
                    for kept in held:
                        yield kept
                    return
                await self._stream.close()
                logger.info("local reply repeated the previous reply; asking again")
                self._stream = await self._again()
                if self._closed:
                    return
        finally:
            await self.close()


#: The reply a retry is asked not to repeat, for the request being built in this task.
_repeated_reply: ContextVar[str | None] = ContextVar("repeated_reply", default=None)


def _local_reply_service() -> type[OLLamaLLMService]:
    """pipecat's Ollama service, building its client over the shared TLS."""
    found = _reply_services.get("ollama")
    if found is None:
        from pipecat.services.ollama.llm import OLLamaLLMService as Pipecat

        # pipecat's own name: its processors, traces and metrics are named after it.
        class OLLamaLLMService(Pipecat):
            async def get_chat_completions(
                self, context: LLMContext
            ) -> AsyncStream[ChatCompletionChunk]:
                ask = super().get_chat_completions
                stream = await ask(context)
                previous = next(
                    (
                        text
                        for text in map(_assistant_text, reversed(context.get_messages()))
                        if text is not None
                    ),
                    None,
                )
                if not previous or not _reply_words(previous):
                    return stream

                async def again() -> AsyncStream[ChatCompletionChunk]:
                    token = _repeated_reply.set(previous)
                    try:
                        return await ask(context)
                    finally:
                        _repeated_reply.reset(token)

                return cast(
                    "AsyncStream[ChatCompletionChunk]",
                    _RepeatGuardedReply(stream, previous, again),
                )

            def build_chat_completion_params(
                self, params_from_context: OpenAILLMInvocationParams
            ) -> dict[str, object]:
                # Ollama's chat template hoists every system message to the top
                # of the prompt, so a language note added after the conversation
                # began never reaches the turn it is for: after 12 Spanish turns
                # the English switch note left 2 of 5 replies in English, the
                # same as no note, and the same words in the user turn gave 5
                # of 5. Notes since the last reply travel as user turns, which
                # Ollama joins into the one the owner is answered for.
                messages = list(params_from_context["messages"])
                began = next(
                    (i for i, m in enumerate(messages) if m["role"] != "system"),
                    len(messages),
                )
                answered = max(
                    (i for i, m in enumerate(messages) if m["role"] == "assistant"),
                    default=-1,
                )
                for i in range(max(began, answered) + 1, len(messages)):
                    content = messages[i].get("content")
                    if (
                        messages[i]["role"] == "system"
                        and not _is_memory_note(messages[i])
                        and not (
                            isinstance(content, str)
                            and "voice-tone estimate" in content.lower()
                        )
                    ):
                        messages[i] = cast(
                            "ChatCompletionMessageParam",
                            {**messages[i], "role": "user"},
                        )
                messages = _without_repeated_replies(messages)
                if (repeated_reply := _repeated_reply.get()) is not None:
                    # Asked not to say it again with the reply still in view, the
                    # model said it again on 2 of 5 retries.
                    repeated = _reply_words(repeated_reply)
                    messages = [
                        m
                        for m in messages
                        if (text := _assistant_text(m)) is None
                        or _reply_words(text) != repeated
                    ]
                    owner = next(
                        (
                            i
                            for i in range(len(messages) - 1, -1, -1)
                            if messages[i]["role"] == "user"
                        ),
                        len(messages),
                    )
                    messages.insert(
                        owner,
                        {
                            "role": "user",
                            "content": (
                                "Answer what I say next directly, in new words, "
                                "without reusing your earlier replies."
                            ),
                        },
                    )
                return cast(
                    "dict[str, object]",
                    super().build_chat_completion_params(  # pyright: ignore[reportUnknownMemberType]
                        {**params_from_context, "messages": messages}
                    ),
                )

            def create_client(
                self, base_url: str | None = None, **kwargs: object
            ) -> AsyncOpenAI:
                override_remote = _streaming_remote_ollama_url.get()
                remote_url = (
                    override_remote
                    if override_remote is not None
                    else os.environ.get("THERAPY_OLLAMA_REMOTE_BASE_URL", "").strip()
                )
                return _openai_compatible_client(
                    base_url=base_url,
                    remote_ollama_url=remote_url,
                    default_headers=cast(
                        "Mapping[str, str] | None", kwargs.get("default_headers")
                    ),
                    before_request=_streaming_before_request.get(),
                    **_client_options(kwargs),
                )

        found = _reply_services.setdefault("ollama", OLLamaLLMService)
    return cast("type[OLLamaLLMService]", found)


_streaming_before_request: ContextVar[Callable[[], Awaitable[None]] | None] = ContextVar(
    "streaming_before_request", default=None,
)
_streaming_remote_ollama_url: ContextVar[str | None] = ContextVar(
    "streaming_remote_ollama_url", default=None,
)


def _hosted_free_reply_service() -> type[OpenRouterLLMService]:
    """pipecat's OpenRouter service, building its client over the shared TLS."""
    found = _reply_services.get("openrouter")
    if found is None:
        from pipecat.services.openrouter.llm import OpenRouterLLMService as Pipecat

        class OpenRouterLLMService(Pipecat):
            def create_client(
                self,
                api_key: str | None = None,
                base_url: str | None = None,
                **kwargs: object,
            ) -> AsyncOpenAI:
                options = _client_options(kwargs)
                options["api_key"] = api_key
                return _openai_compatible_client(
                    base_url=base_url,
                    default_headers=cast("Mapping[str, str] | None", kwargs.get("default_headers")),
                    before_request=_streaming_before_request.get(),
                    **options,
                )

        found = _reply_services.setdefault("openrouter", OpenRouterLLMService)
    return cast("type[OpenRouterLLMService]", found)


def prewarm_reply_client() -> None:
    """Pay the reply client's once-per-process costs before anyone is waiting.

    Two of them used to land on the loop in the middle of a conversation: the
    TLS context (`outbound_tls_context`) on every conversation, and on the first
    reply the SDK's resource packages — the client resolves ``chat`` lazily, so
    the first request imported every resource module on the loop, ~350 ms
    (AC-12 hold census). Runs from the startup reply warm, in its worker thread.
    """
    if os.environ.get("THERAPY_TEST_MODE") == "1":
        return
    if os.environ.get("THERAPY_LLM", "anthropic") not in {"ollama", "openrouter", "openai_compatible"} and not any(
        policy.resolve_llm is not None for policy in extensions.worker_policies()
    ):
        return
    # For its cost, not a name: the import statement is what the first reply paid.
    __import__("openai.resources.chat")
    outbound_tls_context()


class _UnavailableVoiceLLM(FrameProcessor):
    def __init__(self) -> None:
        _initialize_frame_processor(self)

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if not isinstance(frame, LLMContextFrame):
            await self.push_frame(frame, direction)


def _uses_server_ollama_streaming(route: LLMRoute | None) -> bool:
    return (
        route is not None
        and route.provider == "ollama"
        and route.credential_ref is None
        and route.api_key is None
        and route.allow_opaque_failover
        and route.route_id.startswith("server-")
    )


def _route_for_provider(
    route: LLMRoute | None,
    account_id: str | None,
    *,
    use_credential: bool = True,
) -> Callable[[], Awaitable[None]]:
    ref = (route.credential_ref if route else default_credential_ref("llm")) if use_credential else None
    generation = route.credential_generation if route else ""

    async def authorize() -> None:
        await asyncio.to_thread(require_credential, "llm", ref, generation)
        if account_id is not None:
            await asyncio.to_thread(
                require_route_current,
                account_id,
                "chat",
                route.route_stamp if route is not None else "",
            )

    return authorize


def _streaming_route_service(route: LLMRoute, account_id: str | None) -> FrameProcessor:
    from pipecat.services.openai.llm import OpenAILLMService

    authorize = _route_for_provider(route, account_id)

    class RoutedOpenAILLMService(OpenAILLMService):
        def create_client(
            self, api_key: str | None = None, base_url: str | None = None,
            organization: str | None = None, project: str | None = None,
            default_headers: Mapping[str, str] | None = None, **kwargs: object,
        ) -> AsyncOpenAI:
            return _openai_compatible_client(
                api_key=api_key, base_url=base_url, organization=organization, project=project,
                default_headers=default_headers, before_request=authorize,
            )

        async def cleanup(self) -> None:
            try:
                await super().cleanup()
            finally:
                await self._client.close()

    extra: dict[str, object]
    if route.provider == "ollama":
        base = route.base_url or llm_defaults.ollama_direct_base_url()
        extra = {"reasoning_effort": "none"} if route.thinking_mode != "adaptive" else {}
    elif route.provider == "openrouter":
        base = route.base_url or "https://openrouter.ai/api/v1"
        extra = {}
        if not route.allow_opaque_failover:
            extra["extra_body"] = {"provider": {"allow_fallbacks": False}}
    else:
        base = route.base_url or "https://api.openai.com/v1"
        extra = {"reasoning_effort": "none"} if route.thinking_mode == "off" else {}
    return RoutedOpenAILLMService(
        api_key=route.api_key or "local", base_url=base,
        settings=OpenAILLMService.Settings(
            model=route.model_revision or route.model, max_tokens=route.max_tokens or SPOKEN_REPLY_MAX_TOKENS,
            extra=extra,
        ),
    )


def make_llm_service(route: LLMRoute | None = None, *, account_id: str | None = None) -> FrameProcessor:
    """Provider-agnostic LLM factory: claude first, swappable.

    THERAPY_LLM selects the provider; THERAPY_LLM_MODEL overrides the model.
    `openrouter` and `ollama` share an OpenAI-compatible surface — the
    former gives hosted free models for dev, the latter fully-local models.

    The two local-model providers get a ceiling on the reply. The persona asks
    for a few sentences and a small model answers in paragraphs anyway, and
    every one of those words is generated a token at a time on the owner's own
    CPU while they sit there waiting to be answered. The ceiling is far above
    anything the persona would actually write, so a good reply never meets it.
    """
    if os.environ.get("THERAPY_TEST_MODE") == "1":
        if route is not None:
            raise InferenceRouteUnavailable("not_admitted")
        return DeterministicTestLLM()
    provider = route.provider if route else os.environ.get("THERAPY_LLM", "anthropic")
    model = (route.model_revision or route.model) if route else os.environ.get("THERAPY_LLM_MODEL")
    if provider in {"anthropic", "openrouter"}:
        key = route.api_key if route else llm_key(provider)
        if not key:
            raise InferenceRouteUnavailable("credential_unavailable")
    else:
        key = None
    if provider == "anthropic":
        assert key is not None
        import httpx
        from anthropic import AsyncAnthropic
        from pipecat.services.anthropic.llm import AnthropicLLMService

        from therapy.dialogue.policy_completion import anthropic_messages_endpoint

        authorize = _route_for_provider(route, account_id)

        async def check(_request: httpx.Request) -> None:
            await authorize()

        client = AsyncAnthropic(
            api_key=key,
            base_url=anthropic_messages_endpoint(route.base_url if route else None).removesuffix("/v1/messages"),
            max_retries=0,
            http_client=httpx.AsyncClient(
                verify=outbound_tls_context(), trust_env=False, follow_redirects=False,
                event_hooks={"request": [check]},
            ),
        )

        class RoutedAnthropicLLMService(AnthropicLLMService):
            async def cleanup(self) -> None:
                try:
                    await super().cleanup()
                finally:
                    await client.close()

        thinking = route.thinking_mode if route else os.getenv("THERAPY_LLM_THINKING_MODE", "off")
        anthropic_extra: dict[str, object] = {
            "thinking": {"type": "adaptive" if thinking == "adaptive" else "disabled"},
        }
        settings = AnthropicLLMService.Settings(
            model=model or llm_defaults.ANTHROPIC_MODEL, extra=anthropic_extra,
        )
        if route is not None and route.max_tokens is not None:
            settings.max_tokens = route.max_tokens
        return RoutedAnthropicLLMService(api_key=key, client=client, settings=settings)
    if route is not None and not _uses_server_ollama_streaming(route):
        return _streaming_route_service(route, account_id)
    if provider == "openrouter":
        from pipecat.services.openrouter.llm import OpenRouterLLMService

        token = _streaming_before_request.set(_route_for_provider(None, account_id))
        try:
            return _hosted_free_reply_service()(
                api_key=key,
                settings=OpenRouterLLMService.Settings(
                    model=model or llm_defaults.OPENROUTER_MODEL,
                    max_tokens=SPOKEN_REPLY_MAX_TOKENS,
                ),
            )
        finally:
            _streaming_before_request.reset(token)
    if provider == "openai_compatible":
        return _streaming_route_service(LLMRoute(
            "openai_compatible", model or "gpt-4o-mini", api_key=llm_key(provider),
            base_url=os.getenv("OPENAI_BASE_URL"), credential_ref=default_credential_ref("llm"),
        ), account_id)
    if provider == "ollama":
        from pipecat.services.ollama.llm import OLLamaLLMService

        # The same endpoint the startup warm-up reads the persona through, so
        # what it warmed is what answers.
        remote_override: str | None = None
        if route is not None:
            published = (route.base_url or "").strip()
            fallback = (route.fallback_base_url or "").strip()
            base_url = fallback or published or llm_defaults.OLLAMA_BASE_URL
            local_model = route.model_revision or route.model
            remote_override = (
                published
                if fallback and published and published.rstrip("/") != fallback.rstrip("/")
                else ""
            )
        else:
            base_url, local_model = ollama_endpoint()
        token = _streaming_before_request.set(
            _route_for_provider(route, account_id, use_credential=False)
            if account_id is not None else None
        )
        remote_token = _streaming_remote_ollama_url.set(remote_override)
        try:
            return _local_reply_service()(
                settings=OLLamaLLMService.Settings(
                    model=(route.model_revision or route.model) if route is not None else local_model,
                    max_tokens=(
                        route.max_tokens
                        if route is not None and route.max_tokens is not None
                        else SPOKEN_REPLY_MAX_TOKENS
                    ),
                    # Greedy decoding answered three different Portuguese turns with
                    # the same sentence (phone test, 2026-12-07). Replayed against
                    # therapy-smollm3-capped, 0.7 kept 173 of 175 language switches
                    # with the note in the user turn, and a missed switch is
                    # re-anchored on the next turn. Penalties cost switches and did
                    # not stop repeats.
                    temperature=0.7,
                    # A thinking model reasons before it speaks, and every reasoning
                    # token counts against the ceiling above while none is spoken:
                    # the default local model spent all 256 on reasoning and the
                    # owner got the empty-reply fallback (2026-10-10).
                    extra={"reasoning_effort": "none"},
                ),
                base_url=base_url,
            )
        finally:
            _streaming_remote_ollama_url.reset(remote_token)
            _streaming_before_request.reset(token)
    raise ValueError(f"Unknown THERAPY_LLM provider: {provider!r}")


#: Below this peak a recording holds no speech worth telling the owner was
#: unheard. Field 2026-12-08: spoken turns peaked at 16,844-32,641, empty taps
#: at 50-2,428.
_QUIET_PEAK_ABS = 4000
_quiet_turns: OrderedDict[str, None] = OrderedDict()


def _note_how_loud(turn_id: str, peak_abs: int) -> None:
    _quiet_turns.pop(turn_id, None)
    if peak_abs < _QUIET_PEAK_ABS:
        _quiet_turns[turn_id] = None
        while len(_quiet_turns) > _DELIVERED_TURNS_CAP:
            _quiet_turns.popitem(last=False)


def _audio_turn_ack(
    turn_id: str | None,
    *,
    status: str = "accepted",
    reason: str | None = None,
    session_id: str | None = None,
    acceptance: str | None = None,
) -> OutputTransportMessageUrgentFrame:
    """The terminal disposition of a held turn, by client turn id.

    The client holds a sent turn until this arrives, so it can match the
    acknowledgement to the copy it is holding and let that copy go. Acceptance
    confirms durable storage; rejection confirms there were no words to store.
    """
    message: dict[str, object] = {
        "type": "audio_turn_ack",
        "turn_id": turn_id,
        "status": status,
    }
    if reason is not None:
        message["reason"] = reason
    if reason == "unheard" and turn_id in _quiet_turns:
        message["quiet"] = True
    if session_id is not None:
        message["session_id"] = session_id
    if acceptance is not None:
        message["acceptance"] = acceptance
    return OutputTransportMessageUrgentFrame(message=message)


def _durable_audio_ack(
    turn_id: str,
    session_id: str,
) -> OutputTransportMessageUrgentFrame:
    """Confirm that raw audio ownership survived its intake transaction."""
    return _audio_turn_ack(
        turn_id,
        session_id=session_id,
        acceptance="durable_audio",
    )


def _audio_turn_outcome(
    turn_id: str,
    session_id: str,
    status: Literal["unheard", "failed", "audio_failed"],
    *,
    revision: int = 2,
    retryable: bool = False,
    reason: str | None = None,
) -> OutputTransportMessageUrgentFrame:
    """Report one terminal processing result after durable acceptance."""
    return OutputTransportMessageUrgentFrame(
        message={
            "type": "audio_turn_outcome",
            "turn_id": turn_id,
            "session_id": session_id,
            "status": status,
            "revision": revision,
            **({"retryable": True} if retryable else {}),
            **({"reason": reason} if reason is not None else {}),
            **(
                {"quiet": True}
                if status == "unheard" and turn_id in _quiet_turns
                else {}
            ),
        }
    )


# Client turn ids the server has already received and stored, so a turn the
# client re-sends — a copy it held past an acknowledgement it never saw, or
# across a reconnect — is confirmed again without being processed and stored a
# second time. Process-global on purpose: a reconnect builds a fresh ``run_bot``
# and the held copy is re-sent into it, so the record of what was already
# received must outlive any single connection. Bounded, oldest evicted first.
_DELIVERED_TURNS_CAP = 512
_delivered_turns: OrderedDict[str, None] = OrderedDict()


def _remember_delivered_turn(turn_id: str) -> None:
    """Record a turn as durably received, evicting the oldest past the cap."""
    if turn_id in _delivered_turns:
        _delivered_turns.move_to_end(turn_id)
        return
    _delivered_turns[turn_id] = None
    while len(_delivered_turns) > _DELIVERED_TURNS_CAP:
        _delivered_turns.popitem(last=False)


# Client turn ids the server has already **settled** as refused — listened to all
# the way through (no_words) or given up on after a quiet stretch (no_progress).
# A refusal ends the turn's life in `dispatching_turns`, but the client holds its
# recording until an acknowledgement reaches it, and on a loaded machine the
# acknowledgement can lag the client's own resend budget (app.js arms a resend
# ~15s after it sent the turn, and the rejection ack rides the same backed-up
# outbound queue that is delaying the words). When that resend arrives it is no
# longer in `dispatching_turns` and was never stored, so the end handler would
# treat it as a brand-new turn, replay it a second time, and file the same words
# twice. Remembering the refusal keeps the resend's dedupe complete: stored,
# still-dispatching, or refused — every settled state answers a resend without
# re-injecting. Process-global on purpose, like `_delivered_turns`, so a resend
# into a reconnect-built pipeline still sees the memo. Bounded, oldest evicted.
_REFUSED_TURNS_CAP = 512
_refused_turns: OrderedDict[str, None] = OrderedDict()


def _remember_refused_turn(turn_id: str) -> None:
    """Record a turn as already refused, so a resend confirms rather than replays."""
    if turn_id in _refused_turns:
        _refused_turns.move_to_end(turn_id)
        return
    _refused_turns[turn_id] = None
    while len(_refused_turns) > _REFUSED_TURNS_CAP:
        _refused_turns.popitem(last=False)


def _turn_was_already_refused(turn_id: str) -> bool:
    """Whether this client turn id was previously refused by this server."""
    return turn_id in _refused_turns


def _forget_delivered_turn(turn_id: str) -> None:
    """Drop a memo whose durable row is gone, so the turn can be stored again."""
    _delivered_turns.pop(turn_id, None)


def _turn_already_delivered(turn_id: str, *, store: MemoryStore | None = None) -> bool:
    """Whether this client turn id was already received and stored."""
    if turn_id in _delivered_turns:
        return True
    durable_store = store or _memory_store_for(None)
    if not durable_store.client_turn_delivered(turn_id):
        return False
    _remember_delivered_turn(turn_id)
    return True


#: The manifest's `type_class` domain for `therapy_data_channel_messages_total`.
#: An undeclared value drops the whole observation, so an unknown message is
#: counted as `other` rather than counted nowhere.
_DATA_CHANNEL_TYPE_CLASSES = frozenset({"presence", "session", "transcript", "turn"})


def _data_channel_type_class(message: object) -> str:
    """Classify a protocol message for bounded data-channel evidence."""
    if not isinstance(message, dict):
        return "other"
    declared = str(cast("dict[str, object]", message).get("type", ""))
    return declared if declared in _DATA_CHANNEL_TYPE_CLASSES else "other"


def _live_pc_id(client: object) -> str | None:
    """The peer connection a send is happening on, or None if unknowable.

    Read off the CLIENT, which is where pipecat keeps the connection
    (`SmallWebRTCClient.__init__`); the transport only holds the client. Read
    per send rather than captured at wrap time: renegotiation replaces the
    connection under a transport that is instrumented once.
    """
    connection = getattr(client, "_webrtc_connection", None)
    value = getattr(connection, "pc_id", None)
    return value if isinstance(value, str) else None


def _wrap_data_channel_send(transport: SmallWebRTCTransport) -> None:
    """Instrument the vendored `SmallWebRTCClient.send_message` gate.

    The vendor (`pipecat/transports/smallwebrtc/transport.py:491`) silently
    skips a send when its `_can_send()` gate is false. We replace the client's
    `send_message` with a wrapper that emits ONE owned `voice.dc_send` event per
    call naming the message class and which of the two things happened:
    `written` when the frame went to the channel, `gate_closed` when the gate
    refused it and the frame was dropped — matching the vendor's skip exactly.
    Delivery is otherwise unchanged.

    BOTH branches report because only their pair answers the question. Every
    other `sent` in this module is claimed where a message is handed to the
    pipeline, five processors upstream of the channel, so a log showing a reply
    composed and "sent" while the browser rendered nothing cannot separate "lost
    on the way down" from "written and not received". Recording only the refusal
    left the open gate — the branch that fork turns on — as the silent one.

    The COUNTER carries every message; the LOG carries every refusal but only
    the replies among the successes. One line per delivered message made 45% of
    a real epoch's log a transport trace (982 of 2188, measured 2026-08-29), and
    the reply is the message somebody is actually waiting on. A success lost
    past an open gate is therefore visible as a counter divergence rather than
    as a line, for every class except the one that has needed a line.

    Args:
        transport: The freshly constructed `SmallWebRTCTransport`; its internal
            `SmallWebRTCClient` is wrapped in place.
    """
    # Test fakes stand in for the transport without a real client; there is
    # nothing to instrument there.
    client: SmallWebRTCClient | None = getattr(transport, "_client", None)
    if client is None:
        return
    vendor_send = client.send_message

    async def _observable_send(
        frame: OutputTransportMessageFrame | OutputTransportMessageUrgentFrame,
    ) -> None:
        type_class = _data_channel_type_class(frame.message)
        if client._can_send():  # pyright: ignore[reportPrivateUsage]
            await vendor_send(frame)
            outcome = "written"
        else:
            outcome = "gate_closed"
        _count_data_channel(type_class, outcome)
        if outcome == "gate_closed" or type_class == "transcript":
            emit_event(
                "voice.dc_send",
                component="voice",
                operation="dc_send",
                outcome=outcome,
                message_class=type_class,
                pc_id=_live_pc_id(client),
            )

    client.send_message = _observable_send


@_settles_its_start
async def run_bot(
    webrtc_connection: SmallWebRTCConnection,
    *,
    new_session: bool = False,
    resume_session_id: str | None = None,
    resume_session_resolved: bool = False,
    resume_session_materialization: object | None = None,
    persona: str | None = None,
    landings: push.LandingSink | None = None,
    session_personas: Mapping[str, str | None] | None = None,
    recovering: bool = False,
    crisis_country: str | None = None,
    account_id: str = DEFAULT_ACCOUNT_ID,
    data_dir: Path | None = None,
) -> None:
    """Build and run one conversation pipeline for a WebRTC connection.

    The start holds an entry in its session's registries from the moment the
    session is known. However it ends before its pipeline runs — an exception
    or a cancellation anywhere in the build — that entry is still settled
    (`_settles_its_start`). Once built it takes the session, and runs, only as
    its promotion says (`current_promotion`); called directly, it commits at once.

    Args:
        webrtc_connection: The signaling-complete SmallWebRTC connection.
        new_session: Skip reconnect-resume and always open a fresh session
            (test scripts need isolated sessions; real clients resume).
        resume_session_id: Continue this specific session (history browser's
            explicit choice — no freshness window applies). Unknown ids fall
            back to the default behavior. Wins over new_session.
        resume_session_resolved: Trust `resume_session_id` as the authoritative
            target already validated by the owned offer boundary. Direct callers
            leave this false so unknown ids retain their guarded fallback.
        resume_session_materialization: Opaque single-use authority from a live
            ephemeral lease. A formerly durable target carries none and cannot
            be resurrected if its row disappears.
        persona: The character this conversation is answered as, already
            resolved by the caller — the stored persona on resume, the client's
            pick on a fresh session. None falls back to the default persona.
            Shapes the system prompt and, on a fresh session, is persisted.
        landings: Where this conversation's landings and departures are
            reported for main's push decisions. None is whoever hosts it, as its
            promotion says, else this process's ledger.
        session_personas: The persona each of the account's other unstored
            sessions was opened with, for a resent turn that stores one of them.
            `live` answers for this process's alone (R19).
        recovering: C3 Part 5: a recovery job's pipeline, for `resume_session_id`'s
            accepted work, with no peer (`webrtc_connection` is the job's
            `HeadlessEndpoint`). It never takes the session and owes no reconnect
            courtesy: its intake scheduler claims what the store holds, and once
            nothing it can claim is left and nothing is in flight, it ends itself.
        account_id: Whose conversation this is; the inference service keys what it
            holds for it by this account.
        data_dir: That account's data root, which every store, memory recall and
            voice-tone reading of this conversation reads and writes. None is the
            owner's.
    """
    if account_id != DEFAULT_ACCOUNT_ID and data_dir is None:
        raise ValueError("an invited account's conversation needs its own data root")
    _pipeline_start.get().data_dir = data_dir
    promotion_control = current_promotion()
    reports = None if promotion_control is None else promotion_control.reports
    endpoint = cast(object, webrtc_connection)
    headless_recovery = (
        endpoint if recovering and isinstance(endpoint, HeadlessEndpoint)
        and pipeline_departure_is_owned(endpoint) else None
    )
    claim_scope = departure_work(webrtc_connection)
    transport: SmallWebRTCTransport | HeadlessTransport
    if recovering:
        transport = HeadlessTransport()
    else:
        webrtc_transport = SmallWebRTCTransport(
            webrtc_connection=webrtc_connection,
            params=TransportParams(
                audio_in_enabled=True,
                audio_out_enabled=True,
            ),
        )
        # Make the vendor's SILENT data-channel gate observable. `SmallWebRTCClient
        # .send_message` (pipecat vendored, transport.py:491) silently drops the
        # frame when its `_can_send()` gate is closed — a "client deaf" state with
        # zero server-side signal. We wrap the already-constructed client instance
        # (the transport builds it internally; we do not re-register any vendor
        # event handler) so every gated send raises ONE owned event. Vendor
        # semantics are preserved exactly: when the gate is closed the frame is
        # NOT sent (we replicate the `_can_send()` short-circuit, not delegate to
        # super()). The `sent` outcome is already tapped by `_count_data_channel`
        # at each push site, so we only add evidence for the `gate_closed` branch
        # here to avoid double-counting.
        _wrap_data_channel_send(webrtc_transport)
        transport = webrtc_transport
    test_mode = os.environ.get("THERAPY_TEST_MODE") == "1"
    # Pipecat ≥1.x: VAD is an explicit pipeline stage. `TransportParams`
    # still accepts a `vad_analyzer` but non-Daily transports ignore it —
    # without this processor no speech is ever detected.
    base_vad_params = vad_params()
    vad_analyzer: SileroVADAnalyzer | None = None
    if not test_mode:
        vad_analyzer = await load_off_the_event_loop(
            lambda: _VerdictVADAnalyzer(params=base_vad_params)
        )
    turn_hold = TurnHoldLease(vad_analyzer, base_vad_params)
    vad: FrameProcessor
    if test_mode:
        vad = _DeterministicTestAudioInput(turn_hold.release_after_replay)
    else:
        assert vad_analyzer is not None
        vad = _ReplayReleasingVADProcessor(
            vad_analyzer,
            turn_hold.release_after_replay,
        )  # Both of these open `therapy.db` and migrate it as they are constructed —
    # schema migration, a schema backup, and the v1-fact migration, all
    # synchronous SQLite. The property-graph user model shares the store's data
    # dir (see A); v1 facts are migrated to observation nodes on init.
    #
    # Cached per data dir because every connection used to pay that migration
    # again (measured: a warm construct is ~10ms, a cold one ~160ms, and under
    # load that inflated the server's half of negotiating past its budget);
    # the database schema is the same for every caller of one process. Neither
    # object holds a connection open — every call opens and closes its own —
    # so sharing instances across connections is safe.
    #
    # Built off the loop because this is a connection coming up. The pipeline
    # task is handed the loop one turn after `/api/offer` starts it, so this
    # work ran inside the answer the caller is still waiting for: measured, it
    # put a 142ms `schema.migrate` on the loop answering the offer and pushed
    # the server's half of negotiating from ~20ms to 300-500ms, past its budget.
    store, user_model = await load_off_the_event_loop(
        lambda: (_memory_store_for(data_dir), _user_model_for(data_dir))
    )
    policy_account_id = account_id
    if extensions.worker_policies():
        policy_account_id = await run_in_thread(
            WorkloadClass.REALTIME, canonical_account_id, account_id, store.data_dir,
        )


    # A dropped connection is not a session boundary: reconnecting within
    # the resume window reopens the interrupted session instead of starting
    # an amnesiac new one (field test: a 4-minute WebRTC drop made the bot
    # deny the whole prior conversation).
    resumed_turns: list[RowDict] = []
    # AC-3: the client is shown send order; the model rebuilds causal order.
    resumed_transcript: list[RowDict] = []
    session_id = None
    # One span over the whole decision, including the branch that starts fresh:
    # what a reader needs from a reconnect complaint is which way it went and
    # why, and "no session was resumed" is an answer to that, not a
    # non-event.
    with broad_span("voice.connection", component="voice", operation="resume"):
        session_persisted = False
        materialization_parent: object | None = None
        if resume_session_id:
            if resume_session_resolved:
                session_id = resume_session_id
                session_persisted = store.has_session(resume_session_id)
                if not session_persisted and not live.consume_materialization(
                    resume_session_id, resume_session_materialization
                ):
                    emit_event(
                        "voice.resume_unknown",
                        severity=logging.WARNING,
                        component="voice",
                        operation="resume",
                        outcome="disappeared",
                    )
                    raise RuntimeError(
                        "resolved session disappeared before pipeline startup"
                    )
                if not session_persisted:
                    materialization_parent = resume_session_materialization
            else:
                if store.has_session(resume_session_id):
                    session_id = resume_session_id
                    session_persisted = True
                else:
                    lease = live.snapshot(resume_session_id)
                    if store.has_session(resume_session_id):
                        session_id = resume_session_id
                        session_persisted = True
                    elif lease is not None and live.consume_materialization(
                        resume_session_id, lease.materialization_capability
                    ):
                        session_id = resume_session_id
                        persona = lease.persona
                        materialization_parent = lease.materialization_capability
                    else:
                        emit_event(
                            "voice.resume_unknown",
                            severity=logging.WARNING,
                            component="voice",
                            operation="resume",
                            outcome="rejected",
                        )
        if session_id is None and not new_session:
            session_id = store.resume_candidate(resume_window_secs())
            session_persisted = session_id is not None
        if session_id:
            # The owner's finalization is left alone until this start commits
            # (`_PipelineStart.commit`): a start that fails first takes nothing.
            if session_persisted:
                store.reopen_session(session_id)
                store.retire_exhausted_reconnect_answer(session_id)
                resumed_turns = store.session_turns_with_causal_fields(session_id)
                resumed_orders = _causal_turn_orders(resumed_turns)
                resumed_turns.sort(
                    key=lambda item: resumed_orders.get(
                        cast(int, item["id"]),
                        (_UNANSWERED_EPOCH, 0, cast(int, item["id"]), cast(int, item["id"])),
                    )
                    if isinstance(item.get("id"), int)
                    else (_UNANSWERED_EPOCH, 0, 0, 0)
                )
                resumed_transcript = store.session_transcript(session_id)
            emit_event(
                "voice.session_resumed",
                component="voice",
                operation="resume",
                outcome="success",
                count=len(resumed_turns),
            )
        else:
            # A successful connection is not yet a conversation. Keep the id
            # ephemeral until the first user turn so probes and abandoned
            # connects never appear in session history.
            session_id = uuid.uuid4().hex
    if recovering and persona is None and session_persisted:
        # Answered as the character it was opened as, as a resume of it is.
        persona = store.session_persona(session_id)
    register_pipeline_session(webrtc_connection, session_id)
    # Every request this conversation's tasks send the inference service now
    # names it; a fresh conversation has no id before this line.
    own_session(session_id, account_id=account_id)
    # This start's slot in the session's registries: an entry beside whichever
    # pipeline holds the session now, owning nothing until the start commits.
    start = _pipeline_start.get()
    start.resources.callback(_forget_pipeline, webrtc_connection)
    start.reports = reports
    start.trace_parent = current_trace_context()
    owner = start.register(
        session_id,
        persona=persona,
        allow_materialization=not session_persisted,
        materialization_parent=materialization_parent,
    )
    if reports is not None:
        reports.session_bound(session_id, persisted=session_persisted, persona=persona)

    # Language state survives the reconnect too — pick up where the user
    # left off instead of snapping back to English.
    initial_language = DEFAULT_LANGUAGE
    for turn in reversed(resumed_turns):
        # Skip out-of-scope turns (e.g. a German aside tagged "de"): the reply
        # language resumes from the last turn actually in a supported language.
        if turn["role"] == "user" and is_supported(str(turn["language"])):
            initial_language = clamp_language(str(turn["language"]), DEFAULT_LANGUAGE)
            break

    modality = ReplyModality()
    # established: only a resumed session has real history behind `initial`
    # — a fresh one must adopt the user's first phrase (greeting) outright.
    reply_language = ReplyLanguage(
        initial=initial_language, established=bool(resumed_turns)
    )
    # The replies the model will read are in this language: a pin replayed on
    # connect sets the relay's language before the first turn, so only this
    # marks that turn as a switch away from them.
    for turn in reversed(resumed_turns):
        if turn["role"] == "assistant" and is_supported(str(turn["language"])):
            reply_language.note_reply(str(turn["language"]))
            break
    if test_mode:
        from therapy.acceptance import AcceptanceEmbedding

        context_assembler = ContextAssembler(
            user_model, store, embedder=AcceptanceEmbedding()
        )
    else:
        context_assembler = ContextAssembler(user_model, store)
    assembler_ref = ref(context_assembler)

    latest_memory_note: str | None = None
    memory_refreshed = False

    async def refresh_memory(
        text: str, *, require_stored_session: bool = False
    ) -> str | None:
        nonlocal latest_memory_note, memory_refreshed
        assembler = assembler_ref()
        if assembler is None:
            return latest_memory_note
        opening_memory.supersede()

        async def recall() -> str | None:
            if require_stored_session:
                turn_context = await run_in_thread(
                    WorkloadClass.REALTIME,
                    assembler.assemble,
                    text,
                    session_id,
                    require_stored_session=True,
                )
            else:
                turn_context = await run_in_thread(
                    WorkloadClass.REALTIME, assembler.assemble, text, session_id
                )
            return turn_context["note"]

        answered, note = await _recall_note_within(
            _TURN_RECALL_DEADLINE_S,
            recall,
            operation="turn",
            # Live while someone listens; a departing conversation's yields to them.
            priority="live_recall" if session_is_live() else "departing",
            session_id=session_id,
        )
        if answered:
            latest_memory_note, memory_refreshed = note, True
            return note
        # Late or unavailable: the reply goes ahead with the note it already had.
        return latest_memory_note if memory_refreshed else opening_memory.recalled()

    def _persisted(artifact: str, outcome: str, size: int | None = None) -> None:
        """Bounded persistence-boundary evidence: artifact class,
        outcome, and byte size only — never text, audio, or IDs."""
        from therapy.observability.telemetry import record_metric

        record_metric(
            "therapy_persist_total", 1, {"artifact": artifact, "outcome": outcome}
        )
        if size is not None:
            record_metric("therapy_persist_bytes", size, {"artifact": artifact})

    session_write_lock = threading.RLock()
    intake_acceptance_lock = threading.Lock()
    intake_claimant = f"{webrtc_connection.pc_id}:{uuid.uuid4().hex}"
    pipeline_loop = asyncio.get_running_loop()
    intake_claims: dict[str, str] = {}
    emotion_readings = _emotion_readings_for(data_dir)
    emotion_recordings: dict[str, EmotionRecording] = {}
    receiving_turns: set[str] = set()
    intake_acceptance_tasks: dict[str, asyncio.Task[VoiceIntakeRecord | None]] = {}
    intake_acceptance_audio: dict[str, tuple[int, str]] = {}
    terminal_pending_turns: set[str] = set()
    turn_end_received_at: dict[str, float] = {}
    pending_turn_terminal = asyncio.Event()

    def _note_pending_turn_accepted(client_turn_id: str) -> None:
        """Release owner-left once the turn's admission result reaches transport."""
        terminal_pending_turns.add(client_turn_id)
        pending_turn_terminal.set()

    async def _wait_for_pending_turn_acceptance(turn_ids: frozenset[str]) -> None:
        """Wait until every named turn reaches a terminal admission result."""
        while not turn_ids.issubset(terminal_pending_turns):
            pending_turn_terminal.clear()
            if turn_ids.issubset(terminal_pending_turns):
                return
            await pending_turn_terminal.wait()

    register_pending_turn_acceptance_waiter(
        webrtc_connection, _wait_for_pending_turn_acceptance
    )

    def _forget_intake_acceptance(
        client_turn_id: str, task: asyncio.Task[VoiceIntakeRecord | None]
    ) -> None:
        """Retain admission tasks only while their transaction is in flight."""
        if intake_acceptance_tasks.get(client_turn_id) is task:
            intake_acceptance_tasks.pop(client_turn_id, None)
            intake_acceptance_audio.pop(client_turn_id, None)

    #: Every requested reply's obligations, by generation: what it answers, until the
    #: store settles it or it is let go of (`_let_go_of_reply`).
    reply_ledger = _ReplyLedger()
    #: Every hold work in flight has on a claim: the one input to their renewal.
    claim_holds = reply_ledger.claim_holds
    #: Releases of replies let go of where nothing could wait for them.
    reply_releases: set[asyncio.Task[None]] = set()
    #: The intakes of the stored reply being voiced again from the store, until its
    #: canonical words are recorded: the scheduler takes up nothing else meanwhile.
    revoicing_intake_ids: tuple[str, ...] = ()
    #: Each reply in flight, with its attempt's clock: pending until it starts.
    active_reply_recoveries: dict[int, tuple[VoiceReplyRecovery, _ReplyClock]] = {}
    #: Stored replies the owner talked over, by turn: settled as words, never cut off
    #: on their way nor talked over again.
    barged_in_replies: set[int] = set()
    #: The owner's turns that talked over a reply: their own opening interrupts no more.
    barging_turns: set[str] = set()
    barge_ins = _BargeIns()
    expired_reply_generations: set[tuple[int, str]] = set()
    #: Reply voices whose canonical record failed, by turn and claim: on their way
    #: nowhere, so no other voice's progress takes their hold again (C3 R4 §0a).
    stalled_voices: set[tuple[int, str]] = set()
    accepted_assistant_turn_ids: set[int] = set()
    assistant_reply_generations: dict[int, tuple[tuple[str, ...], str]] = {}
    assistant_synthesis_ids: dict[int, str] = {}
    synthesizer_degraded = False
    #: Replies written before the session held a user turn, each with the generation
    #: of the intake deadline's note it is, if it is one.
    pending_assistant_turns: deque[tuple[str, str, str, int | None, bool]] = deque()
    #: A parked note's presentation and later canonical report share one landing.
    parked_note_sequences: dict[int, int | None] = {}

    def _voicing(recovery: VoiceReplyRecovery, reply_clock: _ReplyClock) -> None:
        """A reply's voice is in flight: recorded, claimed to be voiced again, or its
        attempt started; its claim held from now (§1). Any thread."""
        stalled_voices.discard((recovery.assistant_turn_id, recovery.claim_token))
        active_reply_recoveries[recovery.assistant_turn_id] = (recovery, reply_clock)
        if reply_clock.on_its_way:
            claim_scope.voice_owned(
                _synthesis_id(recovery.assistant_turn_id, recovery.claim_token), recovery.client_turn_ids,
            )
        dependency = reply_clock.behind_decode
        wait_s = (
            0.0 if dependency is None else max(0.0, dependency.deadline_at - time.monotonic())
        )
        _hold_its_voice(recovery, for_s=wait_s + _VOICE_HOLD_S)

    def _hold_its_voice(
        recovery: VoiceReplyRecovery,
        phase: _ClaimPhase = "voice",
        for_s: float | None = None,
        *,
        delivered_audio: bool = False,
    ) -> None:
        """Hold a reply's voice's claim from now, for its attempt (`_VOICE_HOLD_S`) or
        its wait for a failed service. Any thread."""
        claim_holds.hold(
            ("voice", recovery.assistant_turn_id),
            ((turn_id, recovery.claim_token) for turn_id in recovery.client_turn_ids),
            phase,
            for_s=_VOICE_HOLD_S if for_s is None else for_s,
            reply_audio=(
                ReplyAudioProgress(recovery.assistant_turn_id, recovery.client_turn_ids)
                if delivered_audio else None
            ),
        )

    def _bind_retry_to_stt(recovery: VoiceReplyRecovery, ahead: _DecodeBlockers) -> None:
        """Extend the exact pending claim when its end actually reaches STT ingress."""
        active = active_reply_recoveries.get(recovery.assistant_turn_id)
        if active is None or active[0].claim_token != recovery.claim_token:
            return
        now = time.monotonic()
        if active[1].bind_decode(ahead, now, quiet_limit_s=_VOICE_REPLY_PRESTART_DEADLINE_S):
            subject = ("voice", recovery.assistant_turn_id)
            claim_holds.hold_again(
                "voice", subjects=(subject,), semantic_subjects=(subject,),
                for_s=max(0.0, ahead.deadline_at - now) + _VOICE_HOLD_S,
            )

    def _voiced(assistant_turn_id: int, claim: str) -> None:
        """The reply's voice under `claim` is done: published, expired, superseded or
        lost to the store. Any thread."""
        stalled_voices.discard((assistant_turn_id, claim))
        claim_scope.voice_ended(_synthesis_id(assistant_turn_id, claim))
        active = active_reply_recoveries.get(assistant_turn_id)
        if active is not None and active[0].claim_token == claim:
            active_reply_recoveries.pop(assistant_turn_id, None)
            claim_holds.let_go(("voice", assistant_turn_id))

    def note_native_synthesizer_wedge(execution: _SynthesisExecutionFrame) -> None:
        """Expose the native computation that coroutine cancellation cannot stop."""
        nonlocal synthesizer_degraded
        if synthesizer_degraded:
            return
        synthesizer_degraded = True
        from therapy.integrations.pipecat.observability import mark_tts_degraded

        mark_tts_degraded("native_timeout")
        emit_event(
            "voice.synthesizer_degraded",
            severity=logging.ERROR,
            component="tts",
            operation="synthesis",
            outcome="degraded",
            owned_failure=True,
            turn_id=execution.client_turn_id,
        )
        intake_scheduler_wakeup.set()

    # Client turn ids THIS pipeline has watched reach durable storage. The
    # acknowledgement and the process-global delivered-turn memo are both driven
    # from here rather than from `record_user_voice` returning, because that
    # function returns the same `None` whether it stored the turn or declined to:
    # a superseded pipeline finishing a decode after its connection is gone
    # writes nothing, and acknowledging that as stored told the client to let go
    # of the only remaining copy. Written on a worker thread, read on the loop --
    # a set add is atomic, and the ordering is one-way (never removed here).
    durably_stored_turns: set[str] = set()
    # Whether a user turn is durably in this session. Distinct from
    # `session_persisted` since the session row is now created at the END OF THE
    # RECORDING, before STT has any words -- so `session_persisted` no longer
    # means "the owner has said something into this conversation", and gating the
    # assistant's replies on it would file an app notice into a conversation
    # that has no user turn to answer.
    session_has_user_turn = session_persisted

    def _answered(modality_name: str) -> None:
        """Count a turn that reached a durably persisted assistant reply.

        The other half of `therapy_turn_unanswered_total`. That one names every
        way a recording ends without an answer; this one is the answer, and the
        turn-completion SLI divides the two of them by the user turns that were
        persisted in the first place. A turn that increments neither is one the
        app lost silently, which is the whole thing the SLI exists to find --
        so this has to be emitted where the reply is *stored*, beside the
        `_persisted("turn", "success")` that proves it, and nowhere earlier.
        """
        from therapy.observability.telemetry import record_metric

        record_metric("therapy_turn_answered_total", 1, {"modality": modality_name})

    def _persist_pending_assistant_turns() -> None:
        """Flush pre-user assistant output after the session becomes real."""
        while pending_assistant_turns:
            modality_name, language, text, note, safety_action = pending_assistant_turns[0]
            try:
                stored_turn_id = store.add_turn(
                    session_id,
                    "assistant",
                    modality_name,
                    language,
                    text,
                )
            except Exception:
                _persisted("turn", "error")
                raise
            # Spoken here already, so in this context: never reconciled in again.
            replies_in_context.entered(stored_turn_id)
            pending_assistant_turns.popleft()
            _notify_assistant_commit(stored_turn_id, safety_action)
            if note is not None:
                reply_ledger.noted(note, stored_turn_id)
                pipeline_loop.call_soon_threadsafe(
                    partial(note_parked_answer, note, stored_turn_id)
                )
            _persisted("turn", "success", len(text.encode("utf-8")))
            _answered(modality_name)

    def _note_session_stored() -> None:
        """The durable transition and the record of it; any thread."""
        live.mark_persisted(session_id, owner)
        if reports is not None:
            reports.session_persisted()

    def _materialize_session_row() -> None:
        """Create the durable session row without flushing pre-user replies.

        Split from `_ensure_session_for_user_turn` because the two callers want
        different things. A user turn about to be written wants the pre-session
        greeting flushed ahead of it, so the transcript reads in order. The
        end-of-recording materialization wants only the id to become real, so a
        reconnect during the decode can name this session -- there are no words
        yet, and there may never be any.
        """
        nonlocal session_persisted
        if session_persisted:
            return
        try:
            store.ensure_session(session_id, persona=persona, lease_g=start.lease_g)
        except Exception:
            _persisted("session", "error")
            raise
        session_persisted = True
        _note_session_stored()
        _persisted("session", "success")

    def _ensure_session_for_user_turn() -> None:
        """Atomically materialize a fresh session at its first user turn."""
        _materialize_session_row()
        _persist_pending_assistant_turns()

    def _accept_complete_audio_turn(
        client_turn_id: str,
        pcm: bytes,
        intake_session_id: str,
    ) -> VoiceIntakeRecord | None:
        """Commit session materialization and raw PCM as one transaction."""
        nonlocal session_persisted
        with intake_acceptance_lock:
            if not session_is_live() or not writes_permitted():
                return None
            intake_persona = (
                persona
                if intake_session_id == session_id
                else live.session_persona(intake_session_id)
                or (session_personas or {}).get(intake_session_id)
            )
            intake = store.accept_voice_intake(
                intake_session_id,
                client_turn_id,
                pcm,
                _HELD_TURN_RATE,
                persona=intake_persona,
                lease_g=start.lease_g if intake_session_id == session_id else 0,
                **({"capture_generation": True} if emotion_readings is not None else {}),
            )
            if intake.session_id == session_id and not session_persisted:
                session_persisted = True
                _note_session_stored()
                _persisted("session", "success")
            _persisted("audio", "success", len(pcm))
            return intake

    def _claim_is_current(client_turn_id: str, claim: str) -> bool:
        """Whether this claim still permits normal pipeline work. Any thread."""
        return intake_claims.get(client_turn_id) == claim

    def _analyse_english_recording(
        client_turn_id: str, claim: str, decoded_pcm: bytes, sample_rate: int,
    ) -> None:
        recording = emotion_recordings.get(claim)
        if (
            emotion_readings is None or recording is None
            or recording.client_turn_id != client_turn_id
            or not _claim_is_current(client_turn_id, claim)
        ):
            return
        pcm = recording.audio_from(decoded_pcm, sample_rate)
        if pcm is not None:
            emotion_readings.start(recording, pcm, sample_rate_hz=sample_rate, language="en")

    capture_modes: OrderedDict[str, _VoiceCaptureMode] = OrderedDict()

    def _remember_capture_mode(turn_id: str, mode: _VoiceCaptureMode) -> None:
        capture_modes[turn_id] = mode
        capture_modes.move_to_end(turn_id)
        if len(capture_modes) > 4096:
            capture_modes.popitem(last=False)

    delivered_unheard_claims: set[tuple[str, str | None]] = set()
    unheard_admissions: set[tuple[str, str | None]] = set()

    def _recording_recognized(client_turn_id: str | None, claim: str | None) -> None:
        """Final words no longer wait for STT, even before a persistence worker starts."""
        if client_turn_id is not None and claim is not None:
            claim_holds.recording_has_words(client_turn_id, claim)

    def _of_an_ended_claim(client_turn_id: str | None, claim: str | None) -> bool:
        """Whether work on `client_turn_id`, released under `claim`, is no longer this
        pipeline's: its claim ended here, or the turn is claimed while the work names
        none. Work on a turn nothing claims (a legacy page's, the live microphone's)
        never is. Any thread."""
        if client_turn_id is None:
            return False
        held = intake_claims.get(client_turn_id)
        return held != claim if claim is not None else held is not None

    def record_user_voice(
        audio: bytes,
        text: str,
        language: str,
        client_turn_id: str | None,
        claim_token: str | None = None,
    ) -> PersistedVoiceTurn | None:
        """Store a turn's words under the claim its decode ran under (`claim_token`),
        while that is still the turn's: work under a claim that ended here writes
        nothing (C3 R3 follow-through 5 §1)."""
        if not writes_permitted():
            # Main is gone (C2 §3): accepted or not, the turn stays owed in its
            # intake, which main's next boot recovers. Nothing is written here.
            return None
        voice_claim = claim_token
        accepted_intake = voice_claim is not None
        if not session_is_live() and not accepted_intake:
            # A superseded pipeline can still be holding a decode that finishes
            # after its connection is gone. Whatever it heard belongs to a
            # conversation nobody is in any more, and writing it here would file
            # it under the session that replaced this one.
            return None
        recording = None
        anchor = None
        with session_write_lock:
            if _of_an_ended_claim(client_turn_id, voice_claim):
                return None
            if client_turn_id is not None and voice_claim is not None:
                claim_holds.recording_has_words(client_turn_id, voice_claim)
            _ensure_session_for_user_turn()
            inserted = True
            try:
                if client_turn_id is None:
                    stored_turn_id = store.add_turn(
                        session_id,
                        "user",
                        VOICE,
                        language,
                        text,
                        audio=audio,
                        sample_rate=16_000,
                    )
                else:
                    if voice_claim is not None:
                        recording = emotion_recordings.pop(voice_claim, None)
                    emotion_write: _OptionalEmotionWrite = (
                        {"emotion_recording": recording} if recording is not None else {}
                    )
                    write = store.add_turn_once(
                        session_id,
                        "user",
                        VOICE,
                        language,
                        text,
                        audio=audio,
                        sample_rate=16_000,
                        client_turn_id=client_turn_id,
                        voice_intake_claim=voice_claim,
                        **emotion_write,
                    )
                    if recording is not None:
                        anchor = write.emotion_anchor
                    inserted = write.inserted
                    stored_turn_id = write.turn_id
            except Exception:
                _persisted("audio", "error")
                raise
            if client_turn_id is not None and voice_claim is not None:
                # Its words are stored: held again, beside the claim's own end (§3).
                _hold_the_recording(client_turn_id, voice_claim, has_words=True)
        if not inserted and client_turn_id is not None:
            canonical = store.stored_client_turn(client_turn_id)
            if canonical is None or canonical.session_id != session_id:
                return None
            text, language = canonical.text, canonical.language
        nonlocal session_has_user_turn
        session_has_user_turn = True
        if client_turn_id is not None:
            pipeline_loop.call_soon_threadsafe(voice_intake_settled_wakeup.set)
            # The row is durable from here, so this turn may now be
            # acknowledged and remembered as delivered. Recorded before the
            # observation, which is a derived side effect of an already-durable
            # turn and must never be what decides whether it was stored.
            durably_stored_turns.add(client_turn_id)
        if inserted:
            _persisted("audio", "success", len(audio))
            _persisted("turn", "success", len(text.encode("utf-8")))
        # Freeform observation inbox: distillation promotes it between
        # sessions. never_store is enforced inside add_observation.
        try:
            user_model.add_observation(
                text,
                session_id=session_id,
                language=language,
                client_turn_id=client_turn_id,
            )
        except Exception:
            _persisted("observation", "error")
            if not accepted_intake:
                raise
        else:
            _persisted("observation", "success")
        stored_pseq = store.turn_presentation_seq(session_id, stored_turn_id)
        return PersistedVoiceTurn(
            id=stored_turn_id, session_id=session_id, text=text, language=language,
            emotion_recording=recording, emotion_anchor=anchor,
            presentation_seq=stored_pseq,
        )

    def _repair_delivered_turn_observation(client_turn_id: str) -> bool:
        """Idempotently finish a delivered turn's derived observation.

        Returns whether a durable row was found to repair from. A caller that
        believed the turn was delivered and gets False back has been told its
        belief is stale -- the row it was memoized against is gone, deleted with
        its conversation while the client still held its copy. That is a cache
        miss, not an error: raising here escaped into pipecat's event handler,
        whose logging is off, and the client was left resending a turn nothing
        would ever answer.
        """
        turn = store.stored_client_turn(client_turn_id)
        if turn is None:
            return False
        user_model.add_observation(
            turn.text,
            session_id=turn.session_id,
            language=turn.language,
            client_turn_id=client_turn_id,
        )
        durably_stored_turns.add(client_turn_id)
        return True

    async def _replay_of_a_stored_turn(client_turn_id: str) -> bool:
        """Whether this resend is of a turn that is really still stored.

        The delivered-turn memo answers "have I seen this id", which is not the
        same question: the conversation it was stored in can have been deleted
        from the history browser while the client still held its copy. So the
        memo is confirmed against the row before it is acted on, and a memo that
        no longer has a row behind it is evicted -- the caller then treats the
        resend as what it now is, a turn this server does not have.
        """
        if not _turn_already_delivered(client_turn_id, store=store):
            return False
        repaired = await run_in_thread(
            WorkloadClass.REALTIME,
            _repair_delivered_turn_observation,
            client_turn_id,
        )
        if not repaired:
            _forget_delivered_turn(client_turn_id)
        return repaired

    def _note_reply_committed(boundary_ids: tuple[str, ...], turn_id: int) -> None:
        """This pipeline stored the one answer to these turns (R30 G): its own `pc_id`,
        never the session's owner now. A replay that found it stored says nothing."""
        emit_event(
            "voice.reply_committed",
            component="voice",
            operation="reply",
            outcome="inserted",
            pc_id=webrtc_connection.pc_id,
            session_id=session_id,
            turn_id=boundary_ids[0] if len(boundary_ids) == 1 else None,
            turn_ids=boundary_ids,
            assistant_turn_ids=(turn_id,),
        )

    async def _hold_before_canonical_commit(
        recovery: VoiceReplyRecovery | None, generation: int | None
    ) -> None:
        """Test-only (C2 §8 H6, R30 G): a written reply is held before it is stored.

        On this loop, ahead of the recorder's thread, and named by the boundary
        `record_assistant` will commit: a recovery's, else its own request's.
        """
        seams = lifecycle_seams.SEAMS
        if seams.idle():
            return
        obligation = None if generation is None else reply_ledger.obligation(generation)
        if recovery is not None:
            boundary = recovery.client_turn_ids
        elif obligation is not None:
            boundary = obligation.target.client_turn_ids
        else:
            boundary = ()
        await seams.hold(
            "hold_before_canonical_commit",
            lifecycle_seams.Attempt(
                pc_id=webrtc_connection.pc_id,
                client_id=None,
                session_id=session_id,
                turn_ids=boundary,
            ),
        )

    async def _hold_after_canonical_commit(
        persisted: PersistedVoiceTurn | None,
    ) -> None:
        """Test-only (AC-7 carrier): a stored reply is held before it is voiced and
        lands, on this loop, named by the turn it answers."""
        seams = lifecycle_seams.SEAMS
        if seams.idle() or persisted is None:
            return
        await seams.hold(
            "hold_after_canonical_commit",
            lifecycle_seams.Attempt(
                pc_id=webrtc_connection.pc_id,
                client_id=None,
                session_id=session_id,
                turn_ids=()
                if persisted.client_turn_id is None
                else (persisted.client_turn_id,),
            ),
        )

    async def _hold_before_reply_obligation(turn_id: str | None) -> None:
        """Test-only (AC-7 carrier): a return's build, its history read, parks before it
        decides whether it owes the resumed turn a reply, named by that turn."""
        seams = lifecycle_seams.SEAMS
        if seams.idle():
            return
        await seams.hold(
            "hold_before_reply_obligation",
            lifecycle_seams.Attempt(
                pc_id=webrtc_connection.pc_id,
                client_id=None,
                session_id=session_id,
                turn_ids=() if turn_id is None else (turn_id,),
            ),
        )

    async def _hold_on_the_way(
        name: lifecycle_seams.HoldName, turn_ids: Sequence[str]
    ) -> None:
        """Test-only (C3 Part 5): a claimed recording parks here on its way to an
        answer, on this loop and outside any store transaction, named by its turns."""
        seams = lifecycle_seams.SEAMS
        if seams.idle() or not turn_ids:
            return
        await seams.hold(
            name,
            lifecycle_seams.Attempt(
                pc_id=webrtc_connection.pc_id,
                client_id=None,
                session_id=session_id,
                turn_ids=tuple(turn_ids),
            ),
        )

    def _hold_this_thread_on_the_way(
        name: lifecycle_seams.HoldName, turn_ids: Sequence[str]
    ) -> None:
        """Test-only (C3 Part 7): park a store-writing thread at a publication boundary,
        outside any store transaction, until this pipeline's loop lets the hold go."""
        if lifecycle_seams.SEAMS.idle() or not turn_ids:
            return
        asyncio.run_coroutine_threadsafe(
            _hold_on_the_way(name, turn_ids), pipeline_loop
        ).result()

    async def _hold_before_landing_report(execution: _SynthesisExecutionFrame) -> None:
        """Test-only (C3 Part 7): a spoken reply, complete in the store, parks before its
        landing is reported, named by the turn it answers."""
        if execution.client_turn_id is not None:
            await _hold_on_the_way(
                "hold_before_landing_report", (execution.client_turn_id,)
            )

    async def _hold_at_intake(
        name: lifecycle_seams.HoldName, turn_id: str, intake_session_id: str
    ) -> None:
        """Test-only (C3 Part 2): a completed recording parks here, on this loop, on one
        side of its durable acceptance and never inside its transaction, named by its
        own turn and the conversation it was recorded in."""
        seams = lifecycle_seams.SEAMS
        if seams.idle():
            return
        await seams.hold(
            name,
            lifecycle_seams.Attempt(
                pc_id=webrtc_connection.pc_id,
                client_id=None,
                session_id=intake_session_id,
                turn_ids=(turn_id,),
            ),
        )

    def _let_go_of_answered(client_turn_ids: Sequence[str]) -> None:
        """These turns are answered, by this pipeline's words or another's: it holds and
        owes them nothing more, and the scheduler may take up what is next. Any thread."""
        nonlocal revoicing_intake_ids
        for client_turn_id in client_turn_ids:
            intake_claims.pop(client_turn_id, None)
            dispatching_turns.discard(client_turn_id)
            claim_holds.let_go(("turn", client_turn_id))
            _remember_delivered_turn(client_turn_id)
        if set(revoicing_intake_ids) <= set(client_turn_ids):
            revoicing_intake_ids = ()
        pipeline_loop.call_soon_threadsafe(intake_scheduler_wakeup.set)

    def _hold_the_recording(client_turn_id: str, claim: str, *, has_words: bool = False) -> None:
        """A claimed recording on its way to its reply's request, held again from now:
        claimed, released into the pipeline, or its words stored, for its decode's own
        bound (`_decode_hold_s`). Any thread."""
        claim_holds.hold(
            ("turn", client_turn_id),
            ((client_turn_id, claim),),
            "recording",
            for_s=_decode_hold_s(),
            has_words=has_words,
        )

    def _a_decode_started(client_turn_id: str | None, captured_claim: str | None) -> None:
        """Advance the captured recording; locally protect only the work waiting behind it."""
        origin: tuple[_HoldSubject, str] | None = (
            (("turn", client_turn_id), captured_claim)
            if client_turn_id is not None and captured_claim is not None else None
        )
        own = () if origin is None else (origin[0],)
        waiters: tuple[tuple[_HoldSubject, str], ...] = ()
        if not _is_departing():
            claimed = intake_claims.copy()
            waiters = tuple(
                (subject, claimed[subject[1]])
                for subject in _recordings_waiting_for_a_decode(
                    None, (turn for turn in claimed if turn != client_turn_id), durably_stored_turns.copy(),
                )
            )
        claim_holds.hold_again(
            "recording", subjects=own, for_s=_decode_hold_s(), semantic_subjects=own,
            origin=origin, waiters=waiters,
        )

    def _owe_again(claims: Sequence[tuple[str, str]]) -> tuple[str, ...]:
        """Release these claims through the existing release, each turn owed again for
        the scheduler (or main's recovery and sweep) to take up; the turns released. A
        turn still being recognized keeps its claim: its own request answers it. One
        the store will not release (answered, or its claim taken) is no longer this
        pipeline's to owe. Under `session_write_lock`, on a store thread."""
        released: list[str] = []
        for client_turn_id, claim in claims:
            if intake_claims.get(client_turn_id) != claim:
                continue
            if store.retry_voice_intake(client_turn_id, claim_token=claim):
                intake_claims.pop(client_turn_id, None)
                dispatching_turns.discard(client_turn_id)
                claim_holds.let_go(("turn", client_turn_id))
                released.append(client_turn_id)
            elif not _still_recognizing(client_turn_id):
                intake_claims.pop(client_turn_id, None)
                claim_holds.let_go(("turn", client_turn_id))
        return tuple(released)

    def _still_recognizing(client_turn_id: str) -> bool:
        intake = store.voice_intake(client_turn_id, include_pcm=False)
        return intake is not None and intake.state == "transcribing"

    def _let_go_of_reply(generation: int) -> None:
        """A reply ended short of the store's word on it, or of its handoff (cut off,
        replaced, aborted, dropped): what it held is released. Its turns are owed
        again; a stored reply its relay never handed on is no longer on its way into
        the context, and its voice, never started, is the store's to voice again.
        Nothing is completed without a bound answer. On a store thread."""
        if not writes_permitted():
            return  # main is gone: what it held stays as it is for main's boot
        with session_write_lock:
            obligation, handing_on = reply_ledger.let_go(generation)
            _release_what_it_held(obligation, handing_on)

    def _let_go_of_what_was_replaced(obligation: _ReplyObligation) -> None:
        """A request replaced with no successor left to take it over: what it held is
        released, as any reply's let go of. On a store thread."""
        if not writes_permitted():
            return
        with session_write_lock:
            _release_what_it_held(obligation, None)

    reconnect_continuation_owed = False
    reconnect_continuation_epoch = 0
    reconnect_split_members: frozenset[int] = frozenset()
    reconnect_waiting_on: int | None = None

    def _wake_reconnect_continuation(split_members: tuple[int, ...] = ()) -> None:
        nonlocal reconnect_continuation_owed, reconnect_continuation_epoch, reconnect_split_members
        reconnect_continuation_epoch += 1
        reconnect_split_members = reconnect_split_members.union(split_members)
        reconnect_continuation_owed = True
        intake_scheduler_wakeup.set()

    def _wait_for_reconnect_lease(turn_id: int) -> None:
        nonlocal reconnect_waiting_on
        reconnect_waiting_on = turn_id
        _wake_reconnect_continuation()

    def _release_reconnect_attempt(
        target: ReplyTarget, language: str, *, never_dispatched: bool = False,
    ) -> tuple[int, str] | None:
        if target.reconnect_token is None or target.answers_turn_id is None:
            return None
        return store.release_reconnect_answer(
            session_id, target.answers_turn_id, target.reconnect_token,
            language=language, never_dispatched=never_dispatched,
        )

    def _admit_reply(generation: int) -> bool | SupersededReply:
        with session_write_lock:
            obligation = reply_ledger.obligation(generation)
            if obligation is None:
                return False
            target = obligation.target
            if target.reconnect_token is None:
                return True
            if target.answers_turn_id is None:
                return False
            if store.admit_reconnect_answer(
                session_id, target.answers_turn_id, target.reconnect_token,
                hold_seconds=_REQUEST_HOLD_S, refund_window_seconds=_inference_warm_horizon_s(),
            ):
                return True
            answer = store.reconnect_answer(session_id, target.answers_turn_id)
            if answer is None:
                if target.reconnect_continuation and store.reconnect_lease_expiry(
                    session_id, target.answers_turn_id,
                ) is not None:
                    pipeline_loop.call_soon_threadsafe(_wait_for_reconnect_lease, target.answers_turn_id)
                return False
            return SupersededReply(
                answer.turn_id, session_id, answer.text, answer.language, answer.has_audio,
            )

    async def _admit_reply_off_loop(generation: int) -> bool:
        decision = await run_in_thread(WorkloadClass.REALTIME, _admit_reply, generation)
        if isinstance(decision, bool):
            return decision
        await bot_text_relay.give_the_stored_answer(decision)
        emit_event(
            "voice.reply_superseded",
            component="voice", operation="reply", outcome="superseded",
            pc_id=webrtc_connection.pc_id, session_id=session_id,
            assistant_turn_ids=(decision.turn_id,),
        )
        return False

    async def _prepare_shared_reply(generation: int, frame: _ReplyRequestFrame) -> bool:
        obligation = reply_ledger.obligation(generation)
        if obligation is None:
            return False
        target = obligation.target
        # Hard settlement invariant (W0-4): a reply may ONLY cover or settle user
        # turns that are actually present in its winning request context.
        if isinstance(frame.context, DialogueContext):
            if target.answers_turn_id is not None:
                primary_row = target.answers_turn_id
                primary_visible = primary_row not in frame.history_excluding_rows and (
                    frame.context.holds(primary_row)
                    or (
                        frame.recognized_input is not None
                        and frame.recognized_input.target.id == primary_row
                    )
                )
                if not primary_visible:
                    reply_ledger.clear_answers_turn(generation)
                    refreshed = reply_ledger.obligation(generation)
                    if refreshed is None:
                        return False
                    obligation = refreshed
                    target = obligation.target
            frame.covered_turn_ids = tuple(
                row
                for row in frame.covered_turn_ids
                if frame.context.holds(row) and row not in frame.history_excluding_rows
            )
            all_claims = (*target.claims, *obligation.taken_over)
            if frame.recognized_input is None and all_claims:
                voice_row_by_cid = {
                    t.client_turn_id: t.row
                    for t in frame.voice_turns
                    if t.client_turn_id is not None
                }
                seen_cids: set[str] = set()
                for cid, _claim in all_claims:
                    row_id = voice_row_by_cid.get(cid)
                    if row_id is None:
                        row_id = await run_in_thread(
                            WorkloadClass.REALTIME,
                            store.turn_id_for_client_turn,
                            session_id,
                            cid,
                        )
                    if (
                        row_id is not None
                        and frame.context.holds(row_id)
                        and row_id not in frame.history_excluding_rows
                    ):
                        seen_cids.add(cid)
                dropped_claims = reply_ledger.prune_unseen_claims(generation, seen_cids)
                if dropped_claims:
                    await run_in_thread(
                        WorkloadClass.REALTIME, _owe_again, dropped_claims
                    )
                    refreshed = reply_ledger.obligation(generation)
                    if refreshed is None:
                        return False
                    obligation = refreshed
                    target = obligation.target
        overlap = tuple(
            row for row in obligation.replaced_user_rows
            if isinstance(frame.context, DialogueContext) and frame.context.holds(row)
            and row not in frame.history_excluding_rows and row != target.answers_turn_id
        )
        if target.answers_turn_id is None and not target.claims:
            surviving_rows = tuple(dict.fromkeys((*frame.covered_turn_ids, *overlap)))
            if not surviving_rows:
                return False
            promoted = surviving_rows[-1]
            reply_ledger.bind_answers_turn(generation, promoted)
            frame.covered_turn_ids = tuple(
                row for row in frame.covered_turn_ids if row != promoted
            )
            overlap = tuple(row for row in overlap if row != promoted)
            refreshed = reply_ledger.obligation(generation)
            if refreshed is None:
                return False
            obligation = refreshed
            target = obligation.target
        all_covered = tuple(
            dict.fromkeys(
                row
                for row in (*frame.covered_turn_ids, *overlap)
                if row != target.answers_turn_id
            )
        )
        reply_ledger.retain_admitted_overlap(generation, all_covered)
        voice_clients = {turn_id for turn_id, _ in (*target.claims, *obligation.taken_over)}
        voice_rows = {target.answers_turn_id, *all_covered}
        frame.voice_turns = tuple(
            turn for turn in frame.voice_turns
            if turn.row in voice_rows or turn.client_turn_id in voice_clients
        )
        if target.answers_turn_id is None:
            if target.claims:
                newest = target.claims[-1][0]
                for turn in frame.voice_turns:
                    if turn.client_turn_id == newest:
                        frame.metadata[_POLICY_USER_TURN] = turn.row
                        break
            elif all_covered:
                frame.metadata[_POLICY_USER_TURN] = all_covered[-1]
            return True
        frame.metadata[_POLICY_USER_TURN] = target.answers_turn_id
        members = tuple(dict.fromkeys((target.answers_turn_id, *all_covered)))
        if len(members) + len(target.claims) < 2 or await run_in_thread(
            WorkloadClass.REALTIME, store.shared_reply_has_retry_capacity,
            session_id, members, claims=dict(target.claims),
        ):
            return True
        _wake_reconnect_continuation(members)
        return False

    def _release_what_it_held(
        obligation: _ReplyObligation | None, handing_on: int | None
    ) -> None:
        """Owe again what a reply let go of held, and cut its stored reply off its way.
        Under `session_write_lock`, on a store thread."""
        released = (
            ()
            if obligation is None
            else _owe_again((*obligation.target.claims, *obligation.taken_over))
        )
        if obligation is not None:
            _release_reconnect_attempt(
                obligation.target, reply_language.language,
                never_dispatched=not obligation.reconnect_dispatched,
            )
        if handing_on is not None:
            _cut_off_on_its_way(handing_on)
        if released or handing_on is not None:
            emit_event(
                "voice.reply_released",
                component="voice",
                operation="reply",
                outcome="owed_again" if released else "cut_off",
                pc_id=webrtc_connection.pc_id,
                session_id=session_id,
                turn_ids=released,
                assistant_turn_ids=() if handing_on is None else (handing_on,),
            )
            pipeline_loop.call_soon_threadsafe(intake_scheduler_wakeup.set)

    def _cut_off_on_its_way(turn_id: int) -> None:
        """A stored reply cut off before its words reached the context: it is no longer
        on its way there (the next reconciliation merges it), and if its voice never
        started, the store voices it again through the existing expiry (C3 Part 6). A
        voice under way stays its artifact clock's. Under `session_write_lock`."""
        replies_in_context.never_entered(turn_id)
        attempt = active_reply_recoveries.get(turn_id)
        if attempt is not None and attempt[1].on_its_way and turn_id not in barged_in_replies:
            active_reply_recoveries[turn_id] = (
                attempt[0],
                _ReplyClock.cut_off(time.monotonic()),
            )
            # Never to start: its next pass expires it, its claim held no more.
            claim_holds.let_go(("voice", turn_id))

    def _let_go_on_their_way(turn_ids: Sequence[int]) -> None:
        """Stored replies an interruption cut off past their relay. On a store thread."""
        with session_write_lock:
            for turn_id in turn_ids:
                _cut_off_on_its_way(turn_id)
        emit_event(
            "voice.reply_released",
            component="voice",
            operation="reply",
            outcome="cut_off",
            pc_id=webrtc_connection.pc_id,
            session_id=session_id,
            assistant_turn_ids=tuple(turn_ids),
        )
        pipeline_loop.call_soon_threadsafe(intake_scheduler_wakeup.set)

    def _interruption_reached_the_context(
        interruption: int, wordless: int | None
    ) -> None:
        """An interruption got to the end of the pipeline: the replies its relay had
        handed on ahead of it whose words never got here are let go of, and so is
        `wordless`, one it cut off there before any of its words did."""
        lost = reply_ledger.cut_off_by(interruption, wordless)
        if lost:
            for turn_id in lost:
                replies_in_context.never_entered(turn_id)
            _release_off_the_loop(
                "therapy-reply-release-downstream", _let_go_on_their_way, lost
            )

    def _take_over(replaced: int, generation: int | None) -> _ReplyReplacement:
        """Release a replaced courtesy and preserve ordinary shared-claim handoff."""
        if generation is None:
            old = reply_ledger.obligation(replaced)
            if old is not None and old.target.reconnect_token is not None:
                _release_soon(replaced)
                return _ReplyReplacement(None, old.target.answers_turn_id)
            return _ReplyReplacement(replaced)
        given_back = reply_ledger.take_over(generation, replaced)
        withdrawn_row = None
        if given_back is not None:
            if given_back.target.reconnect_token is not None:
                withdrawn_row = given_back.target.answers_turn_id
            _release_off_the_loop(
                f"therapy-reply-release-{replaced}",
                _let_go_of_what_was_replaced,
                given_back,
            )
        return _ReplyReplacement(generation, withdrawn_row)

    def _hand_over_what_it_took_over(
        generation: int, obligation: _ReplyObligation
    ) -> ReplyTarget:
        """Put the claims a reply took over under its own, in the store, before its
        answer is written; a claim the store would not hand over (expired, or taken) is
        owed again. What the reply answers. Under `session_write_lock`."""
        target = obligation.target
        if not obligation.taken_over:
            return target
        own = target.claims[0][1]
        taken: set[str]
        try:
            taken = set(
                store.hand_over_voice_intake_claims(
                    dict(obligation.taken_over), to_claim=own
                )
            )
        except ValueError:
            taken = set()  # its own claim holds nothing now: all of it is owed again
        for client_turn_id in taken:
            intake_claims[client_turn_id] = own
        _owe_again([claim for claim in obligation.taken_over if claim[0] not in taken])
        target = replace(
            target,
            claims=(
                *(
                    (client_turn_id, own)
                    for client_turn_id, _claim in obligation.taken_over
                    if client_turn_id in taken
                ),
                *target.claims,
            ),
        )
        reply_ledger.handed_over(generation, target)
        return target

    def _release_soon(generation: int) -> None:
        """Let go of `generation` off the loop, for a caller that cannot wait."""
        _release_off_the_loop(
            f"therapy-reply-release-{generation}", _let_go_of_reply, generation
        )

    def _release_off_the_loop[**P](
        name: str, release: Callable[P, None], /, *args: P.args, **kwargs: P.kwargs
    ) -> None:
        """Run a release on a store thread, for a caller on the loop that cannot wait."""
        task = asyncio.create_task(
            run_in_thread(WorkloadClass.REALTIME, release, *args, **kwargs), name=name
        )
        reply_releases.add(task)
        task.add_done_callback(_released)

    def _released(task: asyncio.Task[None]) -> None:
        reply_releases.discard(task)
        if task.cancelled() or (error := task.exception()) is None:
            return
        # What it held stays claimed and unrenewed: it lapses at the claim lease, and
        # is taken up again then.
        emit_event(
            "voice.reply_released",
            severity=logging.WARNING,
            component="voice",
            operation="reply",
            outcome="error",
            error_type=type(error).__name__,
            owned_failure=True,
            pc_id=webrtc_connection.pc_id,
            session_id=session_id,
        )

    def _reply_ended(generation: int, handed_on: bool) -> None:
        """The relay is done with `generation`'s reply: handed on, or cut off."""
        if handed_on:
            reply_ledger.handed_on(generation)
        else:
            _release_soon(generation)

    def _a_reply_holds_claims() -> bool:
        """Whether a requested reply holds a claim of this pipeline's, the store's word
        on it still to come: the scheduler takes up nothing it would answer meanwhile."""
        return any(
            intake_claims.get(client_turn_id) == claim
            for client_turn_id, claim in reply_ledger.held_by_requests()
        )

    def _note_for_a_late_turn(client_turn_id: str) -> int | None:
        """The intake deadline's note to a turn whose claim this pipeline holds: an
        obligation of its own, which holds the claim until the turn is answered."""
        claim = intake_claims.get(client_turn_id)
        if claim is None or reply_ledger.owner(client_turn_id, claim) is not None:
            return None
        return reply_ledger.register(
            ReplyTarget(claims=((client_turn_id, claim),)), note_for=client_turn_id
        )

    def _answer_at_their_deadlines(
        timed_out: Sequence[tuple[str, str | None]],
    ) -> frozenset[str]:
        """Of a boundary's turns given the intake deadline's note, in boundary order,
        each with the claim its words were filed under, those answered now: by their
        stored note, bound to them here (`_answer_with_its_note`); by an answer already
        bound; or by their note still on its way, whose record answers them. A turn
        whose note was let go of is owed its own request, and so is one whose answer
        cannot be read now: answered elsewhere, that request's commit loses to the
        stored answer. Each turn is answered on its own, so no other's binding waits on
        it (Sol P1-3). On a store thread."""
        answered: set[str] = set()
        with session_write_lock:
            for client_turn_id, claim in timed_out:
                found = (
                    None
                    if claim is None
                    else reply_ledger.note_for(client_turn_id, claim)
                )
                if found is None:
                    if _answered_in_the_store(client_turn_id):
                        answered.add(client_turn_id)
                    continue
                answered.add(client_turn_id)
                generation, obligation = found
                if obligation.note_turn_id is not None:
                    _answer_with_its_note(
                        generation, obligation, obligation.note_turn_id
                    )
        return frozenset(answered)

    def _answered_in_the_store(client_turn_id: str) -> bool:
        """Whether the store holds an answer bound to this turn; unread, it is not, as
        far as a boundary can tell. On a store thread."""
        try:
            intake = store.voice_intake(client_turn_id, include_pcm=False)
        except (OSError, sqlite3.Error) as error:
            emit_event(
                "voice.noted_turn_read",
                severity=logging.WARNING,
                component="voice",
                operation="answered",
                outcome="error",
                error_type=type(error).__name__,
                owned_failure=True,
                pc_id=webrtc_connection.pc_id,
                session_id=session_id,
                turn_id=client_turn_id,
            )
            return False
        return intake is not None and intake.assistant_turn_id is not None

    def _answer_with_its_note(
        generation: int, obligation: _ReplyObligation, note_turn_id: int
    ) -> None:
        """Bind a stored deadline note's turn to it, through the store's one operation
        that answers a user turn; the note's obligation is settled by that write alone.
        A claim no longer this pipeline's leaves the turn to its holder. A failed write
        settles nothing: the claim is released, the turn owed again (Sol #1). Under
        `session_write_lock`, on a store thread."""
        claims = {
            turn: claim
            for turn, claim in obligation.target.claims
            if intake_claims.get(turn) == claim
        }
        try:
            if claims:
                store.answer_with_stored_reply(session_id, note_turn_id, claims)
        except StaleVoiceIntakeClaimError:
            reply_ledger.settle(generation)
        except Exception as error:
            reply_ledger.settle(generation)
            _persisted("turn", "error")
            emit_event(
                "voice.reply_released",
                severity=logging.WARNING,
                component="voice",
                operation="reply",
                outcome="owed_again",
                error_type=type(error).__name__,
                owned_failure=True,
                pc_id=webrtc_connection.pc_id,
                session_id=session_id,
                turn_ids=_owe_again(tuple(claims.items())),
            )
            pipeline_loop.call_soon_threadsafe(intake_scheduler_wakeup.set)
        else:
            reply_ledger.settle(generation)
            _let_go_of_answered(tuple(claims))

    def _notify_assistant_commit(turn_id: int, safety_action: bool) -> None:
        wake_assistant_commit(AssistantTurnCommit(
            policy_account_id, transcript_generation, session_id, turn_id, safety_action,
        ))

    def record_assistant(
        text: str,
        recovery: VoiceReplyRecovery | None,
        generation: int | None = None,
        covered_turn_ids: tuple[int, ...] = (),
        safety_action: bool = False,
    ) -> RecordedReply:
        """Store a written reply: a recovery's canonical words, or the reply of a
        requested generation to what the ledger says its request answers, through the
        store's one operation that answers a user turn, whose loss to an answer stored
        first is `SupersededReply`. A reply that answers nothing by name is stored as it
        is, and so is the intake deadline's note to a turn still being recognized, bound
        to that turn at its boundary (`_answer_at_their_deadlines`). Nothing is stored
        or said for a generation let go of before its record (`WithdrawnReply`): its
        turns are owed again, or answered elsewhere."""
        nonlocal revoicing_intake_ids
        if not writes_permitted():
            return None
        revoicing = recovery is not None
        language = label_language(text, fallback=reply_language.language)
        canonical_text = text
        canonical_language = language
        synthesis_id: str | None = None
        with session_write_lock, track_display_delivery():
            modality_name = (
                VOICE
                if (recovery is not None or modality.speak)
                and has_spoken_words(spoken_text(text))
                else TEXT
            )
            resolved_modality = modality_name
            obligation = (
                None if generation is None else reply_ledger.obligation(generation)
            )
            if generation is not None and obligation is None:
                emit_event(
                    "voice.reply_withdrawn",
                    component="voice",
                    operation="reply",
                    outcome="withdrawn",
                    pc_id=webrtc_connection.pc_id,
                    session_id=session_id,
                )
                return WithdrawnReply(generation)
            target = (
                None
                if obligation is None or generation is None
                else _hand_over_what_it_took_over(generation, obligation)
            )
            # The intake deadline's note is its turn's answer whether or not the turn's
            # recognition finished first: stored as a note, and bound to the turn at
            # its boundary, or here once the turn is stored (Sol #4).
            noted = obligation is not None and obligation.note_for is not None
            if (
                recovery is None
                and not session_is_live()
                and not (target and target.claims)
            ):
                # Same reasoning as `record_user_voice`: a reply nobody can hear any
                # more must not be written into the conversation that took over, unless
                # it answers durably accepted turns this pipeline holds.
                if generation is not None:
                    reply_ledger.settle(generation)
                return None
            if noted:
                target = None
            boundary_ids: tuple[str, ...] = ()
            boundary_claims: dict[str, str] = {}
            if recovery is not None:
                if recovery.session_id != session_id:
                    raise RuntimeError("canonical recovery crossed conversations")
                boundary_ids = recovery.client_turn_ids
                boundary_claims = dict.fromkeys(
                    recovery.client_turn_ids, recovery.claim_token
                )
                canonical_text = recovery.text
                canonical_language = recovery.language
                text = recovery.text
                language = recovery.language
            elif target is not None:
                boundary_ids = target.client_turn_ids
                boundary_claims = dict(target.claims)
            # Before anything is written: one claim publishes the reply's voice.
            if not _holds_one_claim(tuple(boundary_claims.items())):
                raise RuntimeError("voice reply boundary has mixed ownership")
            if not session_has_user_turn:
                # No id to hand the archiver yet; keep its speech decision parked.
                # Gated on a durable USER turn rather than on the session row,
                # which is now created at the end of the recording, before STT
                # has said whether there were any words in it. A recording the
                # recogniser makes nothing of would otherwise leave a resumable,
                # titleless conversation whose only turn is that notice.
                if generation is not None and noted:
                    parked_note_sequences[generation] = None
                pending_assistant_turns.append(
                    (modality_name, language, text, generation if noted else None, safety_action)
                )
                if generation is not None:
                    if noted:
                        reply_ledger.noted(generation, None)
                    else:
                        reply_ledger.settle(generation)
                return _ParkedReply(expects_audio=modality_name == VOICE)
            if obligation is not None and obligation.admitted_overlap:
                covered_turn_ids = tuple(dict.fromkeys((*covered_turn_ids, *obligation.admitted_overlap)))
            # These earlier notes were already emitted while their IDs were unavailable.
            with track_display_delivery(False):
                _persist_pending_assistant_turns()
            try:
                write: VoiceReplyWriteResult | None = None
                explicit = target.answers_turn_id if target is not None else None
                if explicit is None and not boundary_ids and covered_turn_ids:
                    explicit = covered_turn_ids[-1]
                if explicit is not None:
                    write = store.commit_answer(
                        session_id,
                        explicit,
                        modality_name,
                        language,
                        text,
                        claims=boundary_claims,
                        reconnect_token=target.reconnect_token if target is not None else None,
                        covered_turn_ids=covered_turn_ids,
                    )
                elif boundary_ids:
                    write = store.commit_voice_reply(
                        session_id,
                        list(boundary_ids),
                        boundary_claims,
                        modality_name,
                        language,
                        text,
                        covered_turn_ids=covered_turn_ids,
                    )
                turn_id = (
                    store.add_turn(
                        session_id, "assistant", modality_name, language, text
                    )
                    if write is None
                    else write.turn_id
                )
            except Exception as failure_error:
                # A failed write settles nothing: its relay reports the reply cut off,
                # which releases what it held, owed again (Sol #1). A re-voice's hold
                # is left to its own bound (§0a).
                if recovery is not None:
                    stalled_voices.add(
                        (recovery.assistant_turn_id, recovery.claim_token)
                    )
                _persisted("turn", "error")
                if generation is None or target is None:
                    raise
                split_members: tuple[int, ...] = ()
                if target.reconnect_token is not None and isinstance(failure_error, (OSError, sqlite3.Error)):
                    failed_user = target.answers_turn_id
                    failure = _release_reconnect_attempt(target, language)
                elif (
                    isinstance(failure_error, AnswerMemberWriteError)
                    and target.answers_turn_id is not None
                    and not boundary_ids and failure_error.member in covered_turn_ids
                ):
                    failed_user = failure_error.member
                    failure = store.charge_failed_shared_member(
                        session_id, failure_error.member, language=language,
                    )
                    split_members = (target.answers_turn_id, *covered_turn_ids)
                elif (
                    isinstance(failure_error, (OSError, sqlite3.Error))
                    and target.answers_turn_id is not None
                    and (boundary_ids or any(member != target.answers_turn_id for member in covered_turn_ids))
                ):
                    members = (target.answers_turn_id, *covered_turn_ids)
                    charged = store.charge_unattributed_shared_failure(
                        session_id, members, claims=boundary_claims,
                    )
                    if charged is None and boundary_ids:
                        raise
                    for client, claim in boundary_claims.items():
                        if intake_claims.get(client) == claim:
                            intake_claims.pop(client)
                            dispatching_turns.discard(client)
                            claim_holds.let_go(("turn", client), claim=claim)
                    split_members = members if charged is None else charged
                    failure = None
                    failed_user = None
                else:
                    raise
                pipeline_loop.call_soon_threadsafe(_wake_reconnect_continuation, split_members)
                if failure is None:
                    reply_ledger.settle(generation)
                    return WithdrawnReply(generation)
                failure_id, failure_text = failure
                _notify_assistant_commit(failure_id, False)
                reply_ledger.settle(generation)
                reply_ledger.handing_on(generation, failure_id)
                replies_in_context.on_its_way(failure_id)
                return PersistedVoiceTurn(
                    id=failure_id, session_id=session_id, expects_audio=False,
                    text=failure_text, language=language, retry_user_turn_id=failed_user,
                )
            if write is not None and write.verdict == "lost":
                # Another answer to the turn is the stored one: the store bound what
                # this reply held to it, so it is let go of here, its words unsaid.
                if generation is not None:
                    reply_ledger.settle(generation)
                _let_go_of_answered(boundary_ids)
                if recovery is not None:
                    _voiced(recovery.assistant_turn_id, recovery.claim_token)
                emit_event(
                    "voice.reply_superseded",
                    component="voice",
                    operation="reply",
                    outcome="superseded",
                    pc_id=webrtc_connection.pc_id,
                    session_id=session_id,
                    turn_ids=boundary_ids,
                    assistant_turn_ids=(write.turn_id,),
                )
                return SupersededReply(
                    turn_id=write.turn_id,
                    session_id=session_id,
                    text=write.text,
                    language=write.language,
                    has_audio=write.has_audio,
                    reply_to_voice_turn_ids=boundary_ids,
                )
            if write is None or write.inserted:
                _notify_assistant_commit(turn_id, safety_action)
            if write is not None and target is not None and target.reconnect_continuation:
                pipeline_loop.call_soon_threadsafe(_wake_reconnect_continuation)
            if write is not None:
                if write.inserted and boundary_ids:
                    _note_reply_committed(boundary_ids, write.turn_id)
                canonical_text = write.text
                canonical_language = write.language
                resolved_modality = write.modality
            if revoicing and replies_in_context.holds(turn_id):
                # Its words are already in the context: voiced again, they add none.
                canonical_replies_in_context.add(turn_id)
            # Its words reach the context as they are spoken: until then it is on its
            # way, never reconciled in; cut off before any are, it is.
            replies_in_context.on_its_way(turn_id)
            if generation is not None:
                # The store's word: answered and bound, or a note its turn's boundary
                # binds. Until its relay hands it on, it is that relay's to lose.
                if noted:
                    reply_ledger.noted(generation, turn_id)
                else:
                    reply_ledger.settle(generation)
                reply_ledger.handing_on(generation, turn_id)
                if (
                    obligation is not None
                    and obligation.note_for in durably_stored_turns
                ):
                    # Its turn is stored, its boundary perhaps past: bound to it now.
                    _answer_with_its_note(generation, obligation, turn_id)
            if boundary_ids:
                accepted_assistant_turn_ids.add(turn_id)
                generation_claim = boundary_claims[boundary_ids[0]]
                assistant_reply_generations[turn_id] = (
                    boundary_ids,
                    generation_claim,
                )
                if resolved_modality == VOICE:
                    attempts = 0
                    active = active_reply_recoveries.get(turn_id)
                    if active is not None and active[0].claim_token == generation_claim:
                        attempts = active[0].synthesis_attempts
                    recovery = VoiceReplyRecovery(
                        assistant_turn_id=turn_id,
                        session_id=session_id,
                        client_turn_ids=boundary_ids,
                        claim_token=generation_claim,
                        synthesis_attempts=attempts,
                        language=canonical_language,
                        text=canonical_text,
                    )
                    _voicing(recovery, _ReplyClock.pending(time.monotonic()))
                if resolved_modality != VOICE:
                    _let_go_of_answered(boundary_ids)
                elif set(revoicing_intake_ids) <= set(boundary_ids):
                    revoicing_intake_ids = ()
            if resolved_modality == VOICE:
                publication = assistant_reply_generations.get(turn_id)
                claim = publication[1] if publication is not None else None
                synthesis_id = _synthesis_id(turn_id, claim or uuid.uuid4().hex)
                assistant_synthesis_ids[turn_id] = synthesis_id
        _persisted("turn", "success", len(text.encode("utf-8")))
        _answered(resolved_modality)
        return PersistedVoiceTurn(
            id=turn_id,
            session_id=session_id,
            expects_audio=resolved_modality == VOICE,
            text=canonical_text,
            language=canonical_language,
            client_turn_id=boundary_ids[0] if len(boundary_ids) == 1 else None,
            reply_to_voice_turn_ids=boundary_ids,
            audio_claim=(
                assistant_reply_generations.get(turn_id, ((), ""))[1]
                if resolved_modality == VOICE and turn_id in assistant_reply_generations
                else None
            ),
            synthesis_id=synthesis_id,
        )

    def record_assistant_audio(
        turn_id: int,
        generation_claim: str | None,
        audio: bytes,
        sample_rate: int,
    ) -> bool:
        """Attach the bot's synthesized speech to the reply turn it belongs to."""
        if not writes_permitted():
            return False
        if (
            generation_claim is not None
            and (
                turn_id,
                generation_claim,
            )
            in expired_reply_generations
        ):
            return False
        if not session_is_live() and turn_id not in accepted_assistant_turn_ids:
            # The turn id this audio was addressed to belongs to a pipeline that
            # has been replaced; attaching it now would overwrite whatever the
            # live session has since stored under that id.
            return False
        _hold_this_thread_on_the_way(
            "hold_before_audio_publication",
            assistant_reply_generations.get(turn_id, ((), ""))[0],
        )
        with session_write_lock:
            try:
                generation = assistant_reply_generations.get(turn_id)
                intake_ids = generation[0] if generation is not None else ()
                claim = generation[1] if generation is not None else generation_claim
                if generation_claim != claim:
                    return False
                archived = store.set_turn_audio(
                    session_id,
                    turn_id,
                    audio,
                    sample_rate,
                    voice_intake_claim=claim,
                )
                if not archived:
                    return False
                # Under its claim the publication completed the intakes it answers
                # and recorded the reply published, in its own transaction (Part 7).
                _hold_this_thread_on_the_way("hold_after_audio_publication", intake_ids)
                completed = True
            except StaleVoiceIntakeClaimError:
                return False
            except Exception:
                _persisted("audio", "error")
                raise
            if completed:
                _reply_whole(turn_id, claim, intake_ids)
        _persisted("audio", "success", len(audio))
        return completed

    def _reply_whole(turn_id: int, claim: str | None, intake_ids: Sequence[str]) -> None:
        """The reply is whole in the store, its intakes completed: published with its
        voice, or settled as words. Under `session_write_lock`, on a store thread."""
        assistant_reply_generations.pop(turn_id, None)
        assistant_synthesis_ids.pop(turn_id, None)
        for client_turn_id in intake_ids:
            intake_claims.pop(client_turn_id, None)
            dispatching_turns.discard(client_turn_id)
            _remember_delivered_turn(client_turn_id)
        accepted_assistant_turn_ids.discard(turn_id)
        if claim is not None:
            _voiced(turn_id, claim)
        pipeline_loop.call_soon_threadsafe(intake_scheduler_wakeup.set)

    def _settle_text_synthesis(execution: _SynthesisExecutionFrame) -> bool:
        turn_id, token = execution.turn_id, execution.claim_token
        if turn_id is None or token is None:
            return True
        if not writes_permitted():
            return False
        with session_write_lock:
            generation = assistant_reply_generations.get(turn_id)
            if generation is None or generation[1] != token:
                return False
            if not store.settle_barge_in_voice_reply(session_id, turn_id, claim_token=token):
                return False
            _reply_whole(turn_id, token, generation[0])
            return True

    def _settle_barged_in(voices: tuple[tuple[int, str], ...]) -> None:
        """Settle as words the replies whose voice a barge-in stopped, each under its
        own claim, never to be voiced again. On a store thread."""
        if not writes_permitted():
            return
        with session_write_lock:
            for turn_id, claim in voices:
                generation = assistant_reply_generations.get(turn_id)
                active = active_reply_recoveries.get(turn_id)
                intake_ids: Sequence[str] = (
                    generation[0] if generation is not None and generation[1] == claim
                    else active[0].client_turn_ids
                    if active is not None and active[0].claim_token == claim
                    else ()
                )
                if not store.settle_barge_in_voice_reply(session_id, turn_id, claim_token=claim):
                    continue
                _reply_whole(turn_id, claim, intake_ids)
                emit_event(
                    "voice.reply_settled",
                    component="voice",
                    operation="barge_in",
                    outcome="settled",
                    pc_id=webrtc_connection.pc_id,
                    session_id=session_id,
                    assistant_turn_ids=(turn_id,),
                )

    def _a_barge_in(turn_id: str, wire_heard_ms: object) -> _BargeInInterruptionFrame | None:
        """The owner, speaking `turn_id`, talks over the stored replies being voiced:
        the interruption that stops them, and how much of each they heard, kept for
        the request that answers `turn_id`. None when there is nothing to talk over."""
        subjects = [
            (reply, words)
            for reply, words in assistant_voice_archiver.barge_in_subjects(
                on_air=presence_relay.bot_speaking
            )
            if reply not in barged_in_replies
        ]
        if not subjects:
            return None
        heard_ms = _barge_in_heard_ms(
            wire_heard_ms, speaking_since=presence_relay.speaking_since, now=clock.now()
        )
        barged_in_replies.update(reply for reply, _words in subjects)
        barging_turns.add(turn_id)
        # Only the first was playing; those queued behind it were never heard.
        barge_ins.note(
            turn_id,
            tuple(
                _BargedInReply(reply, words, heard_ms if index == 0 else 0)
                for index, (reply, words) in enumerate(subjects)
            ),
        )
        return _BargeInInterruptionFrame(
            replies=frozenset(reply for reply, _words in subjects)
        )

    pending_typed_dispatches: dict[int, threading.Event] = {}

    def record_user_text(
        text: str, language: str, dispatch_done: threading.Event, stored: threading.Event,
    ) -> int:
        """Persist one typed turn, materializing a fresh session if needed; its id."""
        nonlocal session_has_user_turn, pending_typed_dispatches
        with session_write_lock:
            _ensure_session_for_user_turn()
            session_has_user_turn = True
            try:
                stored_turn_id = store.add_turn(
                    session_id,
                    "user",
                    TEXT,
                    language,
                    text,
                    client_turn_id=f"webrtc-text:{uuid.uuid4().hex}",
                )
            except Exception:
                _persisted("turn", "error")
                raise
            pending_typed_dispatches = {
                row_id: done for row_id, done in pending_typed_dispatches.items() if not done.is_set()
            }
            pending_typed_dispatches[stored_turn_id] = dispatch_done
            stored.set()
            # Cancelling the waiter does not stop an SQLite write already running.
            if dispatch_done.is_set():
                pipeline_loop.call_soon_threadsafe(_wake_reconnect_continuation)
        _persisted("turn", "success", len(text.encode("utf-8")))
        return stored_turn_id

    def _confirm_persisted_turn(
        client_turn_id: str | None, claim_token: str | None = None
    ) -> Frame | None:
        """Confirm the just-stored turn to the client, and remember it stored.

        Returns the acknowledgement frame for the assembler to push, or None
        when no client-sent turn is in flight (a turn that arrived without an
        id, or a reply's own persistence), or when nothing was actually stored.

        That last case is the one that cost a message. The persist callback
        returns None whether it stored the turn or declined to, and a pipeline
        this session has already replaced declines: whatever it heard belongs to
        a conversation nobody is in any more. Confirming that as durable both
        told the client to drop its only copy AND wrote the id into the
        process-global delivered-turn memo, so the resend into the replacement
        pipeline was recognised as already-received and skipped. The turn is
        left in `dispatching_turns` here so the backstop still settles it. A turn
        stored under a claim (`claim_token`, the claim its words were written under)
        is an accepted intake's.
        """
        if client_turn_id is None or client_turn_id not in durably_stored_turns:
            return None
        if claim_token is not None:
            _remember_delivered_turn(client_turn_id)
            if durable_acceptance_negotiated:
                return None
            return _audio_turn_ack(client_turn_id)
        dispatching_turns.discard(client_turn_id)
        _remember_delivered_turn(client_turn_id)
        return _audio_turn_ack(client_turn_id)

    @contextmanager
    def _settling_its_claim(claim: str) -> Generator[None]:
        """Keep a deliberate handoff distinct from a lost headless claim."""
        if headless_recovery is None:
            yield
            return
        settling_headless_claims.add(claim)
        try:
            yield
        finally:
            settling_headless_claims.discard(claim)

    async def _before_unheard(
        client_turn_id: str, claim: str | None, *,
        quality: Literal["low", "empty", "unknown"], transcript_text: str | None = None,
    ) -> str | None:
        hooks = tuple(
            hook.before_unheard for hook in extensions.worker_policies()
            if hook.before_unheard is not None
        )
        if not hooks:
            return None
        generation = await run_in_thread(WorkloadClass.REALTIME, store.transcript_generation)
        if generation != transcript_generation or _of_an_ended_claim(client_turn_id, claim):
            return None
        capture = UnheardCapture(
            policy_account_id, session_id, client_turn_id, generation, quality,
            claim_token=claim, locale=reply_language.language,
            capture_mode=capture_modes.get(client_turn_id, "manual"),
            transcript_text=transcript_text,
        )
        try:
            async with asyncio.timeout(0.25):
                for hook in hooks:
                    guidance = await hook(capture)
                    if guidance:
                        current = await run_in_thread(WorkloadClass.REALTIME, store.transcript_generation)
                        if current == generation and not _of_an_ended_claim(client_turn_id, claim):
                            return guidance
                        return None
        except Exception as exc:
            emit_event(
                "voice.before_unheard_failed", component="voice", operation="capture",
                outcome="error", error_type=type(exc).__name__,
            )
        return None

    async def _notify_low_confidence(client_turn_id: str, claim: str | None, text: str) -> None:
        guidance = await _before_unheard(client_turn_id, claim, quality="low", transcript_text=text)
        if not _of_an_ended_claim(client_turn_id, claim):
            await _deliver_unheard_guidance(client_turn_id, claim, guidance)

    async def _deliver_unheard_guidance(client_turn_id: str, claim: str | None, guidance: str | None) -> None:
        identity = (client_turn_id, claim)
        if not guidance or identity in delivered_unheard_claims or pipeline_tearing_down or not session_is_live():
            return
        display = unheard_display()
        if display is None:
            return
        delivered_unheard_claims.add(identity)
        await display.queue_frame(OutputTransportMessageUrgentFrame(message={
            "type": "transcript",
            "role": "assistant",
            "text": guidance,
            "safety_action": True,
            "session_id": session_id,
            "pc_id": webrtc_connection.pc_id,
            "language": reply_language.language,
        }))
        if modality.speak and (voice := unheard_voice()) is not None:
            await voice.queue_frame(TTSSpeakFrame(guidance, append_to_context=False))

    async def _settle_accepted_intake(
        client_turn_id: str | None,
        status: Literal["unheard", "failed"],
        intake_claim: str | None,
        *,
        quality: Literal["empty", "unknown"] = "unknown",
        reason: str | None = None,
    ) -> Frame | None:
        """Persist a terminal outcome under its claim; deferral gives up silence rights."""
        if client_turn_id is None or intake_claim is None or not writes_permitted():
            return None
        if not _claim_is_current(client_turn_id, intake_claim) and not (
            status == "failed" and deferred_decodes.get(client_turn_id) == intake_claim
        ):
            return None
        guidance = None
        if status == "unheard":
            identity = (client_turn_id, intake_claim)
            if identity in unheard_admissions:
                return None
            unheard_admissions.add(identity)
            try:
                guidance = await _before_unheard(client_turn_id, intake_claim, quality=quality)
            finally:
                unheard_admissions.discard(identity)
            if not _claim_is_current(client_turn_id, intake_claim) or not writes_permitted():
                return None
        with _settling_its_claim(intake_claim):
            settled = await run_in_thread(
                WorkloadClass.REALTIME,
                store.finish_voice_intake,
                client_turn_id,
                status,
                claim_token=intake_claim,
            )
            if not settled:
                return None
            if _claim_is_current(client_turn_id, intake_claim):
                intake_claims.pop(client_turn_id, None)
            if deferred_decodes.get(client_turn_id) == intake_claim:
                deferred_decodes.pop(client_turn_id, None)
            dispatching_turns.discard(client_turn_id)
            claim_holds.let_go(("turn", client_turn_id), claim=intake_claim)
        foreground_reply_finalizer.forget_turn(client_turn_id)
        intake = await run_in_thread(
            WorkloadClass.REALTIME,
            store.voice_intake,
            client_turn_id,
            include_pcm=False,
        )
        if intake is None:
            raise RuntimeError("terminal voice intake disappeared")
        intake_scheduler_wakeup.set()
        voice_intake_settled_wakeup.set()
        await _deliver_unheard_guidance(client_turn_id, intake_claim, guidance)
        if not durable_acceptance_negotiated:
            if reason is not None:
                return _audio_turn_ack(client_turn_id, status="rejected", reason=reason)
            if status == "failed":
                return _audio_turn_ack(client_turn_id)
            return _audio_turn_ack(
                client_turn_id,
                status="rejected",
                reason="unheard",
            )
        return _audio_turn_outcome(
            client_turn_id, intake.session_id, status, revision=intake.revision,
            retryable=status == "failed", reason=reason,
        )

    async def _reject_unheard_turn(
        client_turn_id: str | None, claim_token: str | None
    ) -> Frame | None:
        """Reject a whole turn whose speech produced no words, under the claim its
        decode ran under; one under a claim that ended here says nothing."""
        if client_turn_id is None or _of_an_ended_claim(client_turn_id, claim_token):
            return None
        outcome = await _settle_accepted_intake(
            client_turn_id, "unheard", claim_token, quality="empty",
        )
        if (
            pipeline_tearing_down
            or not session_is_live()
            or (outcome is None and client_turn_id not in dispatching_turns)
        ):
            return None
        if outcome is not None:
            attention.the_owner_was_answered(client_turn_id)
            emit_event(
                "voice.turn_refused",
                severity=logging.INFO,
                component="voice",
                operation="no_words",
                outcome="unheard",
                turn_id=client_turn_id,
            )
            barge_ins.forget(client_turn_id)
            _count_unanswered_turn("no_words")
            return outcome
        existing_intake = await run_in_thread(
            WorkloadClass.REALTIME,
            store.voice_intake,
            client_turn_id,
            include_pcm=False,
        )
        if (
            pipeline_tearing_down
            or not session_is_live()
            or client_turn_id not in dispatching_turns
        ):
            return None
        if existing_intake is not None:
            # Accepted ownership exists, but this caller did not win its durable
            # transition. It is stale, already terminal, or recognition won.
            return None
        guidance = await _before_unheard(client_turn_id, claim_token, quality="empty")
        if pipeline_tearing_down or not session_is_live() or client_turn_id not in dispatching_turns:
            return None
        await _deliver_unheard_guidance(client_turn_id, claim_token, guidance)
        dispatching_turns.discard(client_turn_id)
        _remember_refused_turn(client_turn_id)
        if pipeline_tearing_down or not session_is_live():
            return None
        # The client is told "unheard" here and by the backstop both, which is
        # right — from where the owner sits the two are the same disappointment.
        # From here they are not remotely the same: this one is a recording
        # that was listened to all the way through and had nothing in it, and
        # the other is this app losing a turn. Only the log can tell them apart.
        attention.the_owner_was_answered(client_turn_id)
        emit_event(
            "voice.turn_refused",
            severity=logging.INFO,
            component="voice",
            operation="no_words",
            outcome="rejected",
            # Which recording was refused. Without it this event says only that
            # some turn had nothing in it, and a reader with two recordings in
            # flight cannot tell which one — nor that it was one of them at all,
            # since the id is discarded here rather than absent. That reading
            # cost this investigation three wrong hypotheses.
            turn_id=client_turn_id,
        )
        # Named apart from the backstop's refusal on purpose: this recording
        # was listened to all the way through and had nothing in it, which is
        # the machine working, not failing.
        barge_ins.forget(client_turn_id)
        _count_unanswered_turn("no_words")
        return _audio_turn_ack(
            client_turn_id,
            status="rejected",
            reason="unheard",
        )

    async def _fail_accepted_turn(
        client_turn_id: str | None, claim_token: str | None
    ) -> Frame | None:
        """Persist and report a post-acceptance processing failure once, under the
        claim of the work that failed; work under a claim that ended here says
        nothing (C3 R3 follow-through 5 §1)."""
        if _of_an_ended_claim(client_turn_id, claim_token) and not (
            client_turn_id is not None and claim_token is not None
            and deferred_decodes.get(client_turn_id) == claim_token
        ):
            return None
        if client_turn_id is not None:
            intake = await run_in_thread(
                WorkloadClass.REALTIME,
                store.voice_intake,
                client_turn_id,
                include_pcm=False,
            )
            if intake is not None and intake.state == "transcribed":
                # Recognized text already committed. Keep this recoverable so a
                # transport or derived-observation failure cannot overwrite it
                # with a contradictory terminal recognition failure.
                if (
                    claim_token is not None
                    and intake.attempts < _VOICE_INTAKE_MAX_ATTEMPTS
                ):
                    with _settling_its_claim(claim_token):
                        retried = await run_in_thread(
                            WorkloadClass.REALTIME,
                            store.retry_voice_intake,
                            client_turn_id,
                            claim_token=claim_token,
                        )
                        if retried:
                            if _claim_is_current(client_turn_id, claim_token):
                                intake_claims.pop(client_turn_id, None)
                            dispatching_turns.discard(client_turn_id)
                            claim_holds.let_go(("turn", client_turn_id), claim=claim_token)
                            foreground_reply_finalizer.forget_turn(client_turn_id)
                            intake_scheduler_wakeup.set()
                    return None
        outcome = await _settle_accepted_intake(client_turn_id, "failed", claim_token)
        if outcome is not None:
            assert client_turn_id is not None
            attention.the_owner_was_answered(client_turn_id)
            _count_unanswered_turn("processing_failed")
        return outcome

    async def _settle_transcription_unavailable(turn_id: str | None, claim: str | None) -> Frame | None:
        frame = await _settle_accepted_intake(turn_id, "failed", claim, reason="transcription_unavailable")
        if frame is not None and turn_id is not None:
            attention.the_owner_was_answered(turn_id)
        return frame

    def _defer_decode_for_outage(
        client_turn_id: str, claim: str | None, kind: str, tried_nothing: bool
    ) -> bool:
        """Take a recording whose decode the inference service failed (D6).

        Not refused and not lost: its claim is held, out of every refusal's
        reach, until the service answers warm, then given back so the intake
        scheduler decodes it again from its durable PCM. False for a recording
        whose decode ran under no claim this pipeline still holds: its failure
        stands, said by nothing (C3 R3 follow-through 5 §1).
        """
        if claim is None or not _claim_is_current(client_turn_id, claim):
            return False
        started = time.monotonic()
        warm_until = started + _inference_warm_horizon_s()
        intake_claims.pop(client_turn_id, None)
        deferred_decodes[client_turn_id] = claim
        claim_holds.hold(
            ("turn", client_turn_id),
            ((client_turn_id, claim),),
            "deferred",
            for_s=max(0.0, warm_until + _COMMIT_OUTCOME_WAIT_S - time.monotonic()),
        )
        dispatching_turns.discard(client_turn_id)
        foreground_reply_finalizer.forget_turn(client_turn_id)
        _turns_being_taken_in.pop(client_turn_id, None)
        # Nothing of it may drain at a boundary meanwhile: not even its bare name.
        user_turn_buffer.forget_turn(client_turn_id)
        emit_event(
            "voice.decode_deferred",
            severity=logging.WARNING,
            component="voice",
            operation="recogniser",
            outcome="waiting",
            error_type=kind,
            turn_id=client_turn_id,
        )
        _while_the_service_recovers(
            _decode_once_the_service_is_back(client_turn_id, claim, tried_nothing, started, warm_until)
        )
        return True

    async def _decode_once_the_service_is_back(
        client_turn_id: str, claim: str, uncounted: bool, started: float, warm_until: float
    ) -> None:
        """Wait out the original outage, then shield the claim handoff from teardown."""
        wall_offset = time.time() - time.monotonic()
        original = await run_in_thread(
            WorkloadClass.REALTIME, store.begin_voice_recovery_outage, client_turn_id,
            claim_token=claim, deadline=warm_until + wall_offset,
        )
        if original is None:
            return
        warm_until = min(warm_until, original - wall_offset)
        remaining = warm_until - time.monotonic()
        warm = (
            remaining > 0.0
            and await _inference_answers_warm(remaining)
            and time.monotonic() < warm_until
        )
        if deferred_decodes.get(client_turn_id) != claim:
            return
        release = asyncio.create_task(
            _settle_deferred_decode(client_turn_id, claim, uncounted, started, warm_until, warm),
            name=f"voice-decode-release-{client_turn_id}",
        )
        active_decode_releases[release] = warm_until + _COMMIT_OUTCOME_WAIT_S

        def finished(task: asyncio.Task[None]) -> None:
            active_decode_releases.pop(task, None)
            if not task.cancelled() and (error := task.exception()) is not None:
                emit_event(
                    "voice.decode_deferred", severity=logging.ERROR, component="voice",
                    operation="recogniser", outcome="error", exc=error, owned_failure=True,
                    turn_id=client_turn_id,
                )

        release.add_done_callback(finished)
        await asyncio.shield(release)

    async def _settle_deferred_decode(
        client_turn_id: str, claim: str, uncounted: bool, started: float,
        warm_until: float, warm: bool,
    ) -> None:
        """Settle a deferred claim without a gap in departure ownership."""
        remaining = max(0.0, warm_until + _COMMIT_OUTCOME_WAIT_S - time.monotonic())
        try:
            async with asyncio.timeout(remaining):
                intake = await run_in_thread(
                    WorkloadClass.REALTIME,
                    store.voice_intake,
                    client_turn_id,
                    include_pcm=False,
                )
                if (intake is None or intake.claim_token != claim
                        or deferred_decodes.get(client_turn_id) != claim
                        or not writes_permitted()):
                    return
                attempts = intake.attempts - int(uncounted)
                if not warm or attempts >= _VOICE_INTAKE_MAX_ATTEMPTS:
                    # The deferred token may fail or release, never speak for silence again.
                    outcome = await _fail_accepted_turn(client_turn_id, claim)
                    if outcome is not None:
                        await worker.queue_frames([outcome])
                    settled = "failed"
                else:
                    with _settling_its_claim(claim):
                        released = await run_in_thread(
                            WorkloadClass.REALTIME, store.release_voice_intake, client_turn_id,
                            claim_token=claim, uncounted=uncounted,
                        )
                        if released:
                            # The next local claim needs one commit allowance, not another warm wait.
                            decode_redispatch_until[client_turn_id] = time.monotonic() + _COMMIT_OUTCOME_WAIT_S
                            if deferred_decodes.get(client_turn_id) == claim:
                                deferred_decodes.pop(client_turn_id, None)
                            claim_holds.let_go(("turn", client_turn_id), claim=claim)
                    settled = "released" if released else "stale"
            emit_event(
                "voice.decode_deferred",
                severity=logging.INFO if settled == "released" else logging.WARNING,
                component="voice",
                operation="recogniser",
                outcome=settled,
                # Why it failed here, when its service never answered warm.
                error_type=None if warm else "not_warm",
                duration_ms=(time.monotonic() - started) * 1000,
                count=attempts,
                turn_id=client_turn_id,
            )
        finally:
            if deferred_decodes.get(client_turn_id) == claim:
                deferred_decodes.pop(client_turn_id, None)
            claim_holds.let_go(("turn", client_turn_id), claim=claim)
            intake_scheduler_wakeup.set()

    user_turn_buffer = UserTurnBuffer(
        on_english_recording=_analyse_english_recording if emotion_readings is not None else None,
    )
    # One clock per pipeline, handed to every processor that stamps a landmark,
    # so the stages it records are this connection's turn and nobody else's.
    # Sessions overlap across a reconnect — the old pipeline drains while the
    # new one is built — and a shared module-level clock would have them
    # stamping each other's turns into one indistinguishable histogram.
    turn_clock = TurnClock()
    # Usually the startup prewarm has already read the recogniser off disk and
    # this costs nothing. Usually is not always: a connection arriving during a
    # restart — or right after the watchdog killed the child, which is exactly
    # when someone is reconnecting — races the prewarm and pays the load itself.
    # CTranslate2's persistent native workers inherit their creator's priority,
    # so STT construction has a dedicated low-priority BACKGROUND boundary.
    stt = (
        _DeterministicTestPassthrough(initial_language)
        if test_mode
        else await run_model_load_in_thread(
            lambda: MultilingualWhisperSTTService(
                turn_buffer=user_turn_buffer,
                clock=turn_clock,
                on_outage=_defer_decode_for_outage,
                on_transcription_unavailable=_settle_transcription_unavailable,
                claim_is_current=_claim_is_current,
                on_decode_started=_a_decode_started,
                on_reply_ingress=_bind_retry_to_stt,
            )
        )
    )
    stt.current_language = initial_language
    assembler_redecode = (
        stt.redecode_whole_turn
        if isinstance(stt, MultilingualWhisperSTTService)
        else None
    )
    turn_relay = TurnRelay(
        modality,
        reply_language,
        refresh_memory,
        persona=persona,
        turn_buffer=user_turn_buffer,
        clock=turn_clock,
        claim_is_current=_claim_is_current,
        defer_voice_reply=True,
    )
    if test_mode:
        tts: FrameProcessor = _DeterministicTestTTS()
    else:
        tts_load_started = clock.now()
        from therapy.observability.telemetry import record_metric

        # Connection-path Kokoro holds the GIL for seconds; unlike startup
        # prewarms, it left no log trace. Reported only when a session is really
        # built here — borrowing the one startup made is not a model load, and
        # recording it as one would leave the instrument saying "a model loaded
        # while a caller waited" forever, long after none does. A voice delegated
        # to the inference service never builds one here.
        builds_its_own_session = not _uses_inference_service() and not tts_is_warm()

        def build_the_voice() -> _SharedVoiceKokoroTTSService:
            from therapy.inference_routing import resolve_tts

            settings = KokoroTTSSettings(
                voice=voice_for(initial_language, persona), language=LANGUAGE_ENUM[initial_language],
            )
            if not any(
                policy.resolve_tts is not None or policy.admit_speech_provider is not None
                for policy in extensions.worker_policies()
            ):
                return _bind_connection_voice(settings, persona=persona)
            try:
                route = resolve_tts(policy_account_id)
            except InferenceRouteUnavailable as error:
                return _bind_connection_voice(
                    settings, persona=persona, account_id=policy_account_id,
                    route_unavailable=True, allow_local_fallback=error.allow_local_fallback,
                )
            return _bind_connection_voice(settings, persona=persona, account_id=policy_account_id, route=route)

        try:
            tts = await load_off_the_event_loop(build_the_voice)
        except Exception:
            if builds_its_own_session:
                # The load failed either way and `tts.load` below still says
                # so; without a trustworthy interval only its duration goes.
                failed_in = clock.measure(tts_load_started)
                if failed_in is None:
                    clock.record_clock_refusal()
                else:
                    record_metric(
                        "therapy_tts_model_load_seconds",
                        failed_in,
                        {"outcome": "error"},
                    )
                emit_event(
                    "tts.load",
                    component="voice",
                    operation="connection",
                    outcome="error",
                )
            raise
        if builds_its_own_session:
            loaded_in = clock.measure(tts_load_started)
            if loaded_in is None:
                clock.record_clock_refusal()
            else:
                record_metric(
                    "therapy_tts_model_load_seconds",
                    loaded_in,
                    {"outcome": "success"},
                )
            emit_event(
                "tts.load",
                component="voice",
                operation="connection",
                outcome="success",
            )
    # Delegated replies report what the service says of them: their attempt is
    # counted, and their clock runs, only once the service runs them.
    synthesis_reports_phases = (
        isinstance(tts, _ReportsSynthesisPhases) and tts.reports_synthesis_phases
    )
    if isinstance(tts, _SharedVoiceKokoroTTSService):
        tts.get_synthesis_speed = store.get_voice_speed
    chat_route: LLMRoute | None = None
    route_unavailable = False
    try:
        chat_route = await resolve_chat_route(policy_account_id)
        await asyncio.to_thread(
            require_credential, "llm", chat_route.credential_ref if chat_route else default_credential_ref("llm"),
            chat_route.credential_generation if chat_route else "",
        )
        if chat_route is not None and (
            chat_route.provider_tag
            or (chat_route.provider == "ollama" and not _uses_server_ollama_streaming(chat_route))
        ):
            llm = _UnavailableVoiceLLM()
        else:
            llm_args = () if chat_route is None else (chat_route,)
            llm_kwargs = (
                {"account_id": policy_account_id}
                if chat_route is not None or any(
                    policy.resolve_llm is not None
                    or policy.is_route_current is not None
                    or policy.is_credential_available is not None
                    for policy in extensions.worker_policies()
                )
                else {}
            )
            llm = make_llm_service(*llm_args, **llm_kwargs)
    except InferenceRouteUnavailable:
        route_unavailable = True
        llm = _UnavailableVoiceLLM()

    async def _voice_provider_denied(error: InferenceRouteUnavailable | ProviderQuotaOrAuthError) -> str:
        if isinstance(error, ProviderQuotaOrAuthError):
            await asyncio.to_thread(
                report_provider_status, "llm",
                chat_route.credential_ref if chat_route else default_credential_ref("llm"),
                chat_route.credential_generation if chat_route else "", error,
            )
        return unavailable_reply(reply_language.language)

    # Continuity: current conversation stays verbatim; past context
    # is bounded, semantic, role-separated, and refreshed on every turn. A resumed
    # session IS the current conversation — its turns are rehydrated
    # verbatim after the reconnect marker. (recent_summaries already
    # excludes it: reopen_session cleared its ended_at.)
    # Read on every start, recovery jobs included: the style is the account's,
    # not the session's, and a reconnect must not need the page to resend it.
    active_style: ConversationStyle
    active_style, active_style_user_set = await run_in_thread(
        WorkloadClass.REALTIME, store.get_conversation_style_state
    )
    messages: list[LLMContextMessage] = [
        {
            "role": "system",
            "content": build_system_prompt(
                persona, style=active_style, crisis_country=crisis_country
            ),
        }
    ]
    # Graph-walk context assembly: identity + preferences + the
    # never_initiate list, plus relevant confirmed/pattern claims. The opening
    # topic is the resumed conversation's last user turn, if any.
    opening_topic = next(
        (
            str(turn["text"])
            for turn in reversed(resumed_turns)
            if turn["role"] == "user" and turn.get("text")
        ),
        "",
    )
    # Recalled in the background: the connect path never waits on memory, and
    # the reply that needs this note waits for it at most its deadline.
    opening_memory = _OpeningMemoryNote(
        context_assembler.assemble, opening_topic, session_id
    )
    start.resources.push_async_callback(opening_memory.close)
    if resumed_turns:
        messages.append({"role": "system", "content": resume_note()})
        messages.extend(
            cast(list[LLMContextMessage], rehydrate_messages(resumed_turns))
        )
    #: The stored replies this context holds, by turn id: rehydrated, reconciled in
    #: from the store (R34), or its own as their words are spoken (Sol #3).
    replies_in_context = _RepliesInContext(
        turn_id
        for turn in rehydrated_turns(resumed_turns)
        if turn["role"] == "assistant" and isinstance(turn_id := turn.get("id"), int)
    )
    #: The stored turns this context was built from, by turn id: rehydrated, or left
    #: out by the rehydration cap. Only the store's later turns are reconciled in.
    turns_built_from = frozenset(
        turn_id for turn in resumed_turns if isinstance(turn_id := turn.get("id"), int)
    )
    #: Stored replies voiced again from the store (a canonical recovery) while this
    #: context already held them: their words join it no second time (Sol fe26980 #3).
    canonical_replies_in_context: set[int] = set()
    context = DialogueContext(LLMContext(messages=messages))
    context.identify_tail(
        [
            row_id if isinstance(row_id := turn.get("id"), int) else None
            for turn in rehydrated_turns(resumed_turns)
        ],
        orders=_causal_turn_orders(resumed_turns),
    )
    turn_params = user_aggregator_params()

    async def _sync_voice_timing() -> None:
        timing = await run_in_thread(WorkloadClass.REALTIME, store.get_voice_timing)
        strategies = turn_params.user_turn_strategies
        for strategy in strategies.stop or () if strategies else ():
            analyzer = getattr(strategy, "_turn_analyzer", None)
            if isinstance(analyzer, _SmartTurnOverSharedSession):
                analyzer.set_voice_timing(timing)

    await _sync_voice_timing()
    user_aggregator = _ReplayAwareLLMUserAggregator(context, params=turn_params)

    def _stored_turns_beside_own_writes() -> list[RowDict]:
        """The session's stored turns, read between this pipeline's own writes: a reply
        it stored is held by then (`record_assistant`)."""
        with session_write_lock:
            return store.session_turns_with_causal_fields(session_id)

    async def _read_stored_turns(operation: str) -> list[RowDict] | None:
        """The session's stored turns; None once a recoverable store error outlasted
        its bounded, capped retries. Nothing is marked, so the next read tries again."""
        delay_s = _CONTEXT_RECONCILE_RETRY_BASE_S
        for attempt in range(1, _CONTEXT_RECONCILE_ATTEMPTS + 1):
            try:
                return await run_in_thread(
                    WorkloadClass.REALTIME, _stored_turns_beside_own_writes
                )
            except (OSError, sqlite3.Error) as error:
                emit_event(
                    "voice.context_reconcile",
                    severity=logging.WARNING,
                    component="voice",
                    operation=operation,
                    outcome="error",
                    error_type=type(error).__name__,
                    retry_count=attempt,
                    pc_id=webrtc_connection.pc_id,
                    session_id=session_id,
                )
            if attempt < _CONTEXT_RECONCILE_ATTEMPTS:
                await asyncio.sleep(delay_s)
                delay_s = min(delay_s * 2, _CONTEXT_RECONCILE_RETRY_MAX_S)
        return None

    def _eligible_shared_history(
        turns: Sequence[RowDict], *, known_unnamed: Container[int] = (),
    ) -> tuple[DialogueRow, ...]:
        orders = _causal_turn_orders(turns)
        eligible: list[DialogueRow] = []
        for turn in turns:
            row, role, words = turn.get("id"), turn.get("role"), turn.get("text")
            if not isinstance(row, int) or row in turns_built_from or not isinstance(words, str) or not words:
                continue
            if role == "user":
                if row not in known_unnamed and not isinstance(turn.get("client_turn_id"), str):
                    continue
            elif role == "assistant":
                # Respect pending delivery and pre-session words whose slot
                # predates the stored reply's identity.
                if row in replies_in_context and not context.holds(row):
                    continue
            else:
                continue
            assert isinstance(role, str)
            eligible.append(DialogueRow(row, role, words, order_key=orders.get(row)))
        eligible.sort(key=lambda item: item.order_key or (_UNANSWERED_EPOCH, 0, item.id, item.id))
        return tuple(eligible)

    def _merge_shared_history(rows: Sequence[DialogueRow]) -> tuple[DialogueRow, ...]:
        merged = context.merge(rows)
        for item in merged:
            if item.role == "assistant":
                replies_in_context.entered(item.id)
        return merged

    def _stored_turns_with_emotion_anchors(
        anchors: tuple[EmotionAnchor, ...],
    ) -> tuple[list[RowDict], frozenset[int]]:
        with session_write_lock:
            return store.session_turns_with_emotion_anchors(session_id, anchors)

    async def _read_reply_history(request: LLMContextFrame) -> list[RowDict] | None:
        if isinstance(request, _ReplyRequestFrame) and isinstance(request.context, DialogueContext):
            anchors = request.emotion_anchors
            if anchors:
                turns: list[RowDict] | None = None
                confirmed: frozenset[int] = frozenset()
                try:
                    turns, confirmed = await run_in_thread(
                        WorkloadClass.REALTIME, _stored_turns_with_emotion_anchors, anchors,
                    )
                except (OSError, sqlite3.Error):
                    pass
                request.context.discard_notes(frozenset(anchor.turn_id for anchor in anchors) - confirmed)
                if turns is not None:
                    return turns
        return await _read_stored_turns("reconcile")

    async def _reconcile_context(request: LLMContextFrame) -> None:
        """R34: every stored user turn and reply this context lacks, whichever
        conversation of the session stored it, joins it once, in store order, ahead of
        the reply about to be generated. Unread, the reply goes ahead with what it has
        (an answer beats a complete context), and the next one reads again."""
        started = time.monotonic()
        recovery = request.recognized_input if isinstance(request, _ReplyRequestFrame) else None
        if recovery is not None:
            context.install_words(recovery.target.id, recovery.target.role, recovery.target.words)
            _merge_shared_history(recovery.shared_history)
        turns = await _read_reply_history(request)
        if turns is None:
            emit_event(
                "voice.context_reconcile",
                severity=logging.WARNING,
                component="voice",
                operation="reconcile",
                outcome="deferred",
                duration_ms=(time.monotonic() - started) * 1000,
                pc_id=webrtc_connection.pc_id,
                session_id=session_id,
            )
            return
        through = request.history_through_row if isinstance(request, _ReplyRequestFrame) else None
        through_order = (
            request.history_through_order
            if isinstance(request, _ReplyRequestFrame)
            else None
        )
        orders = _causal_turn_orders(turns)
        context.refresh_orders(orders)
        eligible = _eligible_shared_history(turns)
        merged = _merge_shared_history(eligible)
        is_late_voice = False
        if isinstance(request, _ReplyRequestFrame) and request.voice_turns:
            pseq_by_id: dict[int, int] = {}
            answered_user_pseqs: list[int] = []
            for turn_row in turns:
                raw_tid = turn_row.get("id")
                raw_pseq = turn_row.get("presentation_seq")
                if isinstance(raw_tid, int):
                    pseq_by_id[raw_tid] = (
                        raw_pseq if isinstance(raw_pseq, int) else raw_tid
                    )
            for turn_row in turns:
                if turn_row.get("role") == "assistant":
                    ans_tid = turn_row.get("answers_turn_id")
                    if isinstance(ans_tid, int) and ans_tid in pseq_by_id:
                        answered_user_pseqs.append(pseq_by_id[ans_tid])
            max_answered_pseq = max(answered_user_pseqs, default=-1)
            if any(
                pseq_by_id.get(vt.row, max_answered_pseq + 1) < max_answered_pseq
                for vt in request.voice_turns
            ):
                is_late_voice = True
                request.metadata[_LATE_VOICE_TURN] = True
                voice_orders = [
                    orders[vt.row] for vt in request.voice_turns if vt.row in orders
                ]
                if through is not None and through in orders:
                    voice_orders.append(orders[through])
                if voice_orders:
                    through_order = max(voice_orders)
        if isinstance(request.context, DialogueContext):
            request.context.refresh_orders(orders)
            if recovery is not None:
                request.context.merge(
                    [row for row in eligible if row.id not in recovery.rebuilt_from]
                )
            elif is_late_voice and through_order is not None:
                request.context.merge(eligible, through_order=through_order)
            elif through is not None:
                request.context.merge(eligible, through=through)
        emit_event(
            "voice.context_reconcile",
            component="voice",
            operation="reconcile",
            outcome="merged" if merged else "current",
            count=len(merged),
            duration_ms=(time.monotonic() - started) * 1000,
            pc_id=webrtc_connection.pc_id,
            session_id=session_id,
        )

    # Always measure received audio — received-vs-decoded is the transport-vs-VAD triage.
    stages: list[FrameProcessor] = [transport.input(), InputAudioProbe()]
    def _note_voice_handed_on(execution: _SynthesisExecutionFrame) -> None:
        if execution.turn_id is None or execution.claim_token is None:
            return
        active = active_reply_recoveries.get(execution.turn_id)
        if (
            active is not None and active[0].claim_token == execution.claim_token
            and synthesis_generation_is_current(execution)
        ):
            now = time.monotonic()
            active[1].crossed_stt(now)
            predecessors = (
                {
                    execution_id
                    for execution_id, (_, clock) in _current_departure_voices().items()
                    if _healthy_departing_predecessor(clock, now)
                }
                if claim_scope.allowed() is not None and active[1].on_its_way
                and not active[1].expired(now, quiet_limit_s=_VOICE_REPLY_PRESTART_DEADLINE_S)
                else ()
            )
            claim_scope.voice_handed_on(execution.execution_id, healthy_predecessors=predecessors)

    #: The owner holding the floor in hands-free, and the reply not yet recorded that
    #: waits for them (owner decision 2026-12-10: what they say in pieces is answered
    #: once, as one).
    user_floor = UserFloorLease()
    floor_hold = FloorHoldPark()
    floor_watch: asyncio.Task[None] | None = None
    floor_wakeup = asyncio.Event()
    #: Typed messages on their way to their request, which takes a held reply over:
    #: each until it reaches the barrier, or for as long as a request takes to.
    typed_turns_coming: deque[float] = deque()
    #: Recordings a reply recorded here answers: none of them is still coming.
    answered_here: set[str] = set()
    #: The order this pipeline first heard of each recording in.
    turn_order: dict[str, int] = {}
    turn_orders = itertools.count(1)

    def _heard_of(turn_id: str) -> None:
        turn_order.setdefault(turn_id, next(turn_orders))

    async def _after_the_record(persisted: PersistedVoiceTurn | None, requested_voice: str | None) -> None:
        if persisted is not None:
            answered_here.update(persisted.reply_to_voice_turn_ids)
            floor_hold.chain_ended()
            if requested_voice is not None:
                turn_relay.announce_voice_language(requested_voice)
        await _hold_after_canonical_commit(persisted)

    def _may_hold(generation: int) -> bool:
        """Whether a reply may wait for the floor: an ordinary request, not a return's
        courtesy, a deadline's note, or a recovered turn's, whose words reach the shared
        context only with its own request."""
        obligation = reply_ledger.obligation(generation)
        snapshot = floor_hold.snapshot(generation)
        return (
            obligation is not None
            and obligation.note_for is None
            and obligation.target.reconnect_token is None
            and (
                snapshot is None
                or (
                    snapshot.recognized_input is None
                    and snapshot.metadata.get(_FLOOR_LET_GO) is not True
                )
            )
        )

    def _turns_of(generation: int | None) -> frozenset[str]:
        """The recordings `generation` answers: its claims and what its boundary drained."""
        if generation is None:
            return frozenset()
        obligation = reply_ledger.obligation(generation)
        snapshot = floor_hold.snapshot(generation)
        drained = () if snapshot is None else snapshot.metadata.get("therapy.client_turn_ids", ())
        return frozenset(
            (
                *(() if obligation is None else (
                    turn_id
                    for turn_id, _claim in (*obligation.target.claims, *obligation.taken_over)
                )),
                *(turn_id for turn_id in drained if isinstance(turn_id, str)),
            )
        )

    def _a_later_turn_is_coming(generation: int | None, *, typed: bool = False) -> bool:
        """Whether a recording the owner sent after the one `generation` answers, or with
        `typed` a typed message, is still on its way to its own request, which will take
        that reply over. Typed words only keep a reply already held; they hold none."""
        own = _turns_of(generation)
        newest = max((turn_order.get(turn_id, 0) for turn_id in own), default=0)
        coming = {
            turn_id for turn_id in (
            set(receiving_turns)
            | set(intake_acceptance_tasks)
            | {intake.client_turn_id for intake in claimed_recordings}
            | {
                turn_id
                for turn_id in set(dispatching_turns) - set(revoicing_intake_ids)
                if turn_id not in answered_here
                and (
                    _still_being_taken_in(turn_id)
                    or _still_being_understood(turn_id)
                    or _still_on_its_way_to_the_model(turn_id)
                )
            }
            ) - own
            if turn_order.get(turn_id, 0) > newest
        }
        now = time.monotonic()
        while typed_turns_coming and typed_turns_coming[0] <= now:
            typed_turns_coming.popleft()
        return bool(coming) or (typed and bool(typed_turns_coming))

    def _held_for_the_floor_now(client_turn_id: str) -> bool:
        held = floor_hold.held
        return (
            held is not None
            and not floor_hold.chain_expired()
            and client_turn_id in _turns_of(held.generation)
        )

    def _a_typed_request_arrived() -> None:
        if typed_turns_coming:
            typed_turns_coming.popleft()
        _watch_the_floor()

    def _hold_a_request_for_the_floor(_generation: int) -> bool:
        return user_floor.holds

    def _held_for_the_floor(generation: int) -> None:
        """`generation` waits for the floor: its request's hold counts from now, and the
        floor is watched for it."""
        claim_holds.hold_again(
            "request", subjects=(("reply", generation),), for_s=_REQUEST_HOLD_S
        )
        _watch_the_floor()

    def _hold_for_the_floor(generation: int, staged: _StagedReply) -> bool:
        """A finished reply waits, unrecorded, while the owner holds the floor: its words
        kept for it alone, unless they go on (`FloorHoldPark.go_on`)."""
        held = floor_hold.held
        if (
            staged.end.metadata.get(_FLOOR_LET_GO) is True
            or (held is not None and held.generation != generation)
            or not _may_hold(generation)
            or not floor_hold.may_hold(generation)
            or not (user_floor.holds or floor_hold.continuing)
        ):
            return False
        floor_hold.hold(generation, staged)
        _held_for_the_floor(generation)
        return True

    def _watch_the_floor() -> None:
        nonlocal floor_watch
        floor_wakeup.set()
        if pipeline_tearing_down or (floor_watch is not None and not floor_watch.done()):
            return
        floor_watch = asyncio.create_task(_keep_the_floor(), name="therapy-floor-hold")

    async def _keep_the_floor() -> None:
        """While the owner holds the floor or a reply waits for them: stop a reply in
        flight once they are going on, and let a held reply answer alone once nothing
        more of theirs is coming, or its chain has waited as long as one may."""
        while not pipeline_tearing_down:
            if user_floor.lapsed():
                _count_app_message("user_speaking", "expired")
            if user_floor.active and user_floor.held_for() >= USER_FLOOR_CONFIRMED_S:
                if foreground_reply_finalizer.reply_in_flight:
                    parked = await foreground_reply_finalizer.park_for_floor_hold()
                    if parked is not None:
                        _held_for_the_floor(parked)
                elif floor_hold.held is not None and not floor_hold.continuing:
                    floor_hold.go_on()
            held = floor_hold.held
            if (
                held is not None
                and not foreground_reply_finalizer.reply_in_flight
                and not bot_text_relay.reply_in_flight
                and (
                    floor_hold.chain_expired()
                    or not (
                        user_floor.holds
                        or _a_later_turn_is_coming(held.generation, typed=True)
                    )
                )
            ):
                await _let_the_held_reply_go()
            if floor_hold.held is None and not user_floor.holds:
                if not (
                    foreground_reply_finalizer.reply_in_flight
                    or bot_text_relay.reply_in_flight
                ):
                    floor_hold.chain_ended()
                return
            floor_wakeup.clear()
            with suppress(TimeoutError):
                await asyncio.wait_for(floor_wakeup.wait(), _TURN_PROGRESS_POLL_S / 2)

    async def _let_the_held_reply_go() -> None:
        """Nothing more of the owner's is coming: the held reply answers what it holds,
        alone, with its finished words if it kept them, else asked again as it was."""
        held = floor_hold.take()
        if held is None or reply_ledger.obligation(held.generation) is None:
            return
        emit_event(
            "voice.floor_hold",
            component="voice",
            operation="release",
            outcome="staged" if held.staged is not None else "asked_again",
            pc_id=webrtc_connection.pc_id,
            session_id=session_id,
        )
        if held.staged is not None:
            staged = held.staged
            text = staged.text
            if extensions.worker_policies():
                try:
                    effective = await _resolve_voice_reply_dispatch(held.request)
                    if _voice_dispatch_key(effective) != staged.end.metadata.get(_GUARDED_REPLY_KEY):
                        text = reply_fallback(reply_language.language, effective)
                        staged.end.metadata[_SAFETY_ACTION] = bool(effective and effective.override.safety_action)
                except Exception:
                    text = reply_fallback(reply_language.language)
                    staged.end.metadata.pop(_SAFETY_ACTION, None)
            staged.end.metadata[_FLOOR_LET_GO] = True
            for frame in (
                *(() if staged.start is None else (staged.start,)),
                LLMTextFrame(text=text),
                staged.end,
            ):
                await bot_text_relay.queue_frame(frame)
            return
        if held.request is None:
            _release_soon(held.generation)
            return
        claim_holds.hold_again(
            "request", subjects=(("reply", held.generation),), for_s=_REQUEST_HOLD_S
        )
        request = _snapshot_request(held.request)
        request.metadata[_FLOOR_LET_GO] = True
        await worker.queue_frames([request])

    bot_text_relay = BotTextRelay(
        get_language=lambda: reply_language.language,
        initial_tts_language=initial_language,
        on_reply_language=reply_language.note_reply,
        get_pinned=lambda: reply_language.pinned,
        get_modality=lambda: modality.last_input,
        recorder=record_assistant,
        persona=persona,
        pc_id=webrtc_connection.pc_id,
        clock=turn_clock,
        answer_handed_on=lambda: assistant_voice_archiver.expect_answer(),
        parked_answer_handed_on=lambda generation: note_parked_answer(generation),
        # Durable identity is assigned after canonical text commits. Holding the
        # voice until then keeps transcript, TTS context, samples, and stop in
        # one immutable execution instead of guessing across a FIFO boundary.
        may_stream=lambda: False,
        before_record=_hold_before_canonical_commit,
        after_record=_after_the_record,
        reply_ended=_reply_ended,
        interrupted=reply_ledger.interrupted_at_the_relay,
        synthesis_handed_on=_note_voice_handed_on,
        hold_for_the_floor=_hold_for_the_floor,
    )
    assistant_aggregator = _CanonicalReplyAwareAssistantAggregator(
        context,
        user_aggregator,
        holds_canonical_reply=canonical_replies_in_context,
        replies_from=bot_text_relay,
        replies=replies_in_context,
        reached=reply_ledger.reached_the_context,
        interruption_passed=_interruption_reached_the_context,
    )
    def _waiting_replacement_members(generation: int) -> tuple[int, ...]:
        obligation = reply_ledger.obligation(generation)
        return () if obligation is None else obligation.replaced_user_rows

    foreground_reply_finalizer = _ForegroundReplyFinalizer(
        provider=llm,
        get_language=lambda: reply_language.language,
        on_let_go=_release_soon,
        on_replaced=_take_over,
        on_intake_deadline=_note_for_a_late_turn,
        waiting_replacement_members=_waiting_replacement_members,
        validate_before_fallback=_prepare_shared_reply,
        floor=floor_hold,
        may_hold=_may_hold,
    )
    # I suppress an in-flight copy only on this connection; after reconnect its
    # old pipeline is gone, so the new connection must inject the copy again.
    #
    # Declared up here because the two client-facing relays below read it. A
    # held recording is in this set from before its replay is queued until it is
    # stored or refused, with `_answer_turn_by_deadline` guaranteeing it drains,
    # which makes it the one authoritative answer to "is a turn already inside
    # the machine" — an expiring lease rather than a flag that can be left set.
    dispatching_turns: set[str] = set()
    #: Held recordings whose decode the inference service failed, waiting for it
    #: to answer warm before they are decoded again (D6), each with the claim it is
    #: held under. Still in the machine: every "is a turn in flight" reader counts
    #: them, and their claims are renewed while they wait.
    deferred_decodes: dict[str, str] = {}
    decode_redispatch_until: dict[str, float] = {}
    active_decode_releases: dict[asyncio.Task[None], float] = {}
    settling_headless_claims: set[str] = set()

    def _owed_turns() -> OwedTurns:
        """Return ended turns whose admission or terminal outcome is pending.

        Receipt of `end` through durable admission is `admitting`; recovered
        claims and legacy dispatches are already past admission. A still-open
        `held_turn` is not owed.
        """
        admitting = frozenset(receiving_turns) | frozenset(intake_acceptance_tasks)
        return OwedTurns(
            admitting=admitting,
            answering=(
                frozenset(dispatching_turns)
                | frozenset(intake_claims)
                | frozenset(deferred_decodes)
                | frozenset(decode_redispatch_until)
            )
            - admitting,
        )

    register_owed_turns_query(webrtc_connection, _owed_turns)

    def _claimed(claims: Mapping[str, str]) -> None:
        """This pipeline holds these turns' store claims: they are its to answer, and
        main hears so (C2 §5.5, I3 OWNED). Recorded as they are taken, before anything
        that can fail, so they are renewed and released like any other."""
        intake_claims.update(claims)
        for turn_id in claims:
            decode_redispatch_until.pop(turn_id, None)
        if claims and reports is not None:
            reports.intake_dispatched(session_id, tuple(claims))

    register_seen_turns_query(
        webrtc_connection, lambda: frozenset(turn_end_received_at)
    )

    def _owe_spare_claims_again(claims: Sequence[tuple[str, str]]) -> None:
        with session_write_lock:
            _owe_again(claims)
        pipeline_loop.call_soon_threadsafe(intake_scheduler_wakeup.set)

    async def _prepare_reply_boundary(
        drained: Sequence[str],
        carried: int | None,
        answers_turn_id: int | None,
        drained_claims: Mapping[str, str | None],
    ) -> _BoundaryRequest:
        """A drained boundary's request, by its generation: `carried`, the request it
        was sent as, answering the boundary's claimed turns too, else one registered for
        them and the stored turn the request names (`answers_turn_id`). Turns already
        given the intake deadline's note are its to answer; a claim that would put a
        second one in a reply is owed again, never merged. Its turns' recordings are
        held until here, where they become its request's, owed again or answered. A
        turn drained under a claim that ended here (`drained_claims`, the claim its
        words were filed under) is no longer this boundary's (C3 R3 follow-through 5
        §1); a boundary left with nothing to ask is withdrawn."""
        client_turn_ids = [
            turn_id
            for turn_id in drained
            if not _of_an_ended_claim(turn_id, drained_claims.get(turn_id))
        ]
        if drained and not client_turn_ids and carried is None:
            if answers_turn_id is None:
                emit_event(
                    "voice.reply_withdrawn",
                    component="voice",
                    operation="boundary",
                    outcome="withdrawn",
                    pc_id=webrtc_connection.pc_id,
                    session_id=session_id,
                    turn_ids=tuple(drained),
                )
                return _NoRequest.WITHDRAWN
        if not client_turn_ids:
            # A named request that drained nothing (a typed turn's): only registered.
            if carried is not None or answers_turn_id is None:
                return carried
            return reply_ledger.register(ReplyTarget(answers_turn_id=answers_turn_id))
        await _hold_on_the_way(
            "hold_after_recognition",
            [turn_id for turn_id in client_turn_ids if turn_id in intake_claims],
        )
        request_ready = False
        try:
            timed_out = await foreground_reply_finalizer.prepare_boundary(
                client_turn_ids, answers_turn_id=answers_turn_id
            )
            noted = tuple(
                (turn_id, drained_claims.get(turn_id))
                for turn_id in client_turn_ids
                if turn_id in timed_out
            )
            answered = (
                await run_in_thread(
                    WorkloadClass.REALTIME,
                    _answer_at_their_deadlines,
                    noted,
                )
                if noted
                else frozenset[str]()
            )
            user_turn_assembler.answered_by_their_notes(answered)
            claims = [
                (turn_id, claim)
                for turn_id in client_turn_ids
                if (claim := drained_claims.get(turn_id)) is not None
                and turn_id not in answered
                and _claim_is_current(turn_id, claim)
                and reply_ledger.owner(turn_id, claim) is None
            ]
            had_claims = any(
                drained_claims.get(turn_id) is not None for turn_id in client_turn_ids
            )
            # Its newest turn's claim is the reply's one: any other is owed again.
            kept = (
                [claim for claim in claims if claim[1] == claims[-1][1]]
                if claims
                else []
            )
            spare = [claim for claim in claims if claim not in kept]
            if carried is not None and kept:
                # Decided beside reconciliation, on a store thread (§0b): taking the
                # lock it holds across a store read would stall the loop.
                spare.extend(
                    await run_in_thread(
                        WorkloadClass.REALTIME,
                        _extend_current_reply,
                        reply_ledger,
                        session_write_lock,
                        carried,
                        tuple(kept),
                        _claim_is_current,
                    )
                )
                kept = []
            if spare:
                await run_in_thread(
                    WorkloadClass.REALTIME, _owe_spare_claims_again, tuple(spare)
                )
            has_unclaimed_turns = any(
                drained_claims.get(turn_id) is None for turn_id in client_turn_ids
            )
            withdrawn = _withdraw_all_stale_claims(
                had_claims=had_claims,
                kept=kept,
                carried=carried,
                answers_turn_id=answers_turn_id,
                has_unclaimed_turns=has_unclaimed_turns,
            )
            if withdrawn is not None:
                emit_event(
                    "voice.reply_withdrawn",
                    component="voice",
                    operation="boundary",
                    outcome="withdrawn",
                    pc_id=webrtc_connection.pc_id,
                    session_id=session_id,
                    turn_ids=tuple(client_turn_ids),
                )
                return withdrawn
            generation = carried
            if carried is None and (kept or answers_turn_id is not None):
                generation = await run_in_thread(
                    WorkloadClass.REALTIME,
                    _register_current_reply,
                    reply_ledger,
                    session_write_lock,
                    ReplyTarget(answers_turn_id=answers_turn_id, claims=tuple(kept)),
                    _claim_is_current,
                    has_unclaimed_turns,
                )
                if generation is None:
                    emit_event(
                        "voice.reply_withdrawn",
                        component="voice",
                        operation="boundary",
                        outcome="withdrawn",
                        pc_id=webrtc_connection.pc_id,
                        session_id=session_id,
                        turn_ids=tuple(client_turn_ids),
                    )
                    return _NoRequest.WITHDRAWN
            request_ready = True
            return generation
        finally:
            for turn_id in client_turn_ids:
                claim = drained_claims.get(turn_id)
                if claim is not None:
                    claim_holds.let_go(("turn", turn_id), claim=claim)
            if not request_ready:
                await foreground_reply_finalizer.discard_boundary()

    async def _let_go_of_a_dropped_request(generation: int, deferred: int | None) -> None:
        """Release a declined request and remember a courtesy for a later reconnect."""
        try:
            if deferred is not None:
                await run_in_thread(WorkloadClass.REALTIME, store.defer_reconnect_reply, session_id, deferred)
        finally:
            await run_in_thread(WorkloadClass.REALTIME, _let_go_of_reply, generation)

    async def _reject_unheard_and_forget(
        client_turn_id: str | None, claim_token: str | None
    ) -> Frame | None:
        if client_turn_id is None or _of_an_ended_claim(client_turn_id, claim_token):
            return None  # its turn's deadline is whoever holds it now's
        foreground_reply_finalizer.forget_turn(client_turn_id)
        return await _reject_unheard_turn(client_turn_id, claim_token)

    def a_held_turn_is_in_flight() -> bool:
        """Whether a recording is already inside the machine, being worked on."""
        return bool(dispatching_turns or deferred_decodes or decode_redispatch_until)

    #: Owner-left detach waits currently in progress on this connection. The
    #: peer-close handler must not cancel the worker while the shared delivery
    #: hook is letting the answer finish.
    owner_left_waits_active = 0
    owner_left_delivery_suppressed = False
    #: Concurrent departure callers await this task, not a connection-wide claim.
    owner_left_delivery_task: asyncio.Task[None] | None = None

    def _is_departing() -> bool:
        return recovering or owner_left_waits_active > 0 or pipeline_departure_is_owned(webrtc_connection)

    #: Main decides every answer push from what this conversation reports here:
    #: its landings and its departures (C2 §5.4). The slot names this pipeline
    #: alone, so a reused peer id never inherits another pipeline's landings.
    landing_sink = landings if landings is not None else reports or push.answer_ledger()
    landing_slot = f"{webrtc_connection.pc_id}:{uuid.uuid4().hex}"
    #: Each answer reserves one landing sequence, including a note still parked.
    answers_finished = 0

    def note_parked_answer(
        generation: int, assistant_turn_id: int | None = None
    ) -> None:
        """Report a parked note's presentation, then bind its id without relanding."""
        nonlocal answers_finished
        if generation not in parked_note_sequences:
            return
        sequence = parked_note_sequences[generation]
        if sequence is None:
            answers_finished += 1
            sequence = parked_note_sequences[generation] = answers_finished
        landing = push.Landing(
            slot=landing_slot,
            sequence=sequence,
            session_id=session_id,
            assistant_turn_ids=(
                () if assistant_turn_id is None else (assistant_turn_id,)
            ),
            provisional=assistant_turn_id is None,
        )
        assert landing.provisional or len(landing.assistant_turn_ids) == 1, (
            "one parked note binds exactly one stored assistant turn"
        )
        landing_sink.landed(landing)
        if assistant_turn_id is not None:
            del parked_note_sequences[generation]

    def note_answer_finished(
        execution: _SynthesisExecutionFrame | None,
        *,
        assistant_turn_id: int | None = None,
    ) -> None:
        """Record that an answer is written, spoken and stored, and report it."""
        nonlocal answers_finished
        answers_finished += 1
        if execution is not None and execution.client_turn_id is not None:
            turn_ids: tuple[str, ...] = (execution.client_turn_id,)
        else:
            turn_ids = tuple(
                sorted(
                    {
                        client_turn_id
                        for assistant_turn_id in accepted_assistant_turn_ids
                        for client_turn_id in assistant_reply_generations.get(
                            assistant_turn_id, ((), "")
                        )[0]
                    }
                )
            )
        assistant_turn_ids = (
            (assistant_turn_id,)
            if assistant_turn_id is not None
            else _report_assistant_turn_ids(execution, accepted_assistant_turn_ids)
        )
        accepted_assistant_turn_ids.clear()
        landing_sink.landed(
            push.Landing(
                slot=landing_slot,
                sequence=answers_finished,
                session_id=session_id,
                assistant_turn_ids=assistant_turn_ids,
                turn_ids=turn_ids,
            )
        )

    def synthesis_generation_is_current(
        execution: _SynthesisExecutionFrame,
    ) -> bool:
        if execution.turn_id is None:
            return (
                execution.live_owner_id == webrtc_connection.pc_id and session_is_live()
            )
        if assistant_synthesis_ids.get(execution.turn_id) != execution.execution_id:
            return False
        if execution.claim_token is None:
            return session_is_live() or execution.turn_id in accepted_assistant_turn_ids
        return (
            execution.turn_id,
            execution.claim_token,
        ) not in expired_reply_generations

    def _renew_voices_on_their_way() -> None:
        """Synthesis progressed in this pipeline: each voice still on its way to
        its own start waits behind it, not failing, so its pending clock starts
        again (never one whose record failed: its hold bounds it, §0a)."""
        if _is_departing():
            return
        now = time.monotonic()
        stalled = stalled_voices.copy()
        for recovery, reply_clock in active_reply_recoveries.copy().values():
            key = (recovery.assistant_turn_id, recovery.claim_token)
            if reply_clock.on_its_way and key not in stalled:
                reply_clock.renew(now)

    def _current_departure_voices() -> dict[str, tuple[VoiceReplyRecovery, _ReplyClock]]:
        current: dict[str, tuple[VoiceReplyRecovery, _ReplyClock]] = {}
        for recovery, reply_clock in active_reply_recoveries.copy().values():
            key = (recovery.assistant_turn_id, recovery.claim_token)
            execution_id = _synthesis_id(*key)
            if (
                key not in expired_reply_generations and key not in stalled_voices
                and assistant_synthesis_ids.get(recovery.assistant_turn_id) == execution_id
            ):
                current[execution_id] = (recovery, reply_clock)
        return current

    def _healthy_departing_predecessor(clock: _ReplyClock, now: float) -> bool:
        return not clock.unstarted and clock.failed_at is None and not clock.expired(
            now, quiet_limit_s=_VOICE_REPLY_ARTIFACT_DEADLINE_S,
        )

    def _renew_frozen_voices(
        now: float, *, audio_from: str | None = None,
    ) -> None:
        """Credit only a healthy synthesis ahead in the original departing queue."""
        order = claim_scope.frozen_voice_order()
        if not order:
            return
        current = _current_departure_voices()
        predecessor = False
        for execution_id in order:
            active = current.get(execution_id)
            if active is None:
                continue
            recovery, clock = active
            if clock.on_its_way and predecessor:
                clock.renew(now)
                if audio_from is not None:
                    # A poll preserves the local wait; only actual audio extends the claim.
                    subject = ("voice", recovery.assistant_turn_id)
                    claim_holds.hold_again(
                        "voice", subjects=(subject,), semantic_subjects=(subject,),
                        for_s=_VOICE_HOLD_S, claim=recovery.claim_token,
                    )
            elif audio_from is None or audio_from == execution_id:
                predecessor |= _healthy_departing_predecessor(clock, now)

    async def note_synthesis_started(
        execution: _SynthesisExecutionFrame,
    ) -> bool:
        _renew_voices_on_their_way()
        if not synthesis_generation_is_current(execution):
            return False
        turn_id = execution.turn_id
        if turn_id is None:
            return True
        if execution.claim_token is None:
            return True
        # Counted at its start, whatever the service then does with it: the
        # attempt cap bounds a reply the service never runs as well.
        attempts = await run_in_thread(
            WorkloadClass.REALTIME,
            store.begin_voice_reply_synthesis,
            turn_id,
            claim_token=execution.claim_token,
        )
        if attempts is None:
            return False
        active = active_reply_recoveries.get(turn_id)
        if active is None or active[0].claim_token != execution.claim_token:
            return False
        _voicing(
            replace(active[0], synthesis_attempts=attempts),
            _ReplyClock.started(
                time.monotonic(),
                outer_bound_s=(
                    _VOICE_REPLY_OUTER_BOUND_S if synthesis_reports_phases else None
                ),
            ),
        )
        return True

    def _current_attempt(
        execution: _SynthesisExecutionFrame,
    ) -> tuple[VoiceReplyRecovery, _ReplyClock] | None:
        """The reply attempt this execution speaks, with its clock, if it is current."""
        if not synthesis_generation_is_current(execution):
            return None
        turn_id = execution.turn_id
        if turn_id is None or execution.claim_token is None:
            return None
        active = active_reply_recoveries.get(turn_id)
        if active is None or active[0].claim_token != execution.claim_token:
            return None
        recovery, reply_clock = active
        return None if reply_clock.unstarted else (recovery, reply_clock)

    def note_synthesis_progress(execution: _SynthesisExecutionFrame) -> None:
        """Restart the artifact deadline: this reply's synthesis is delivering, which is
        progress its claim's hold is taken again on, and so is each reply's voice still
        on its way behind it (C3 R3 follow-through 5 §2), never one whose record failed
        (C3 R4 §0a)."""
        _renew_voices_on_their_way()
        if not synthesis_generation_is_current(execution):
            return
        attempt = _current_attempt(execution)
        departing = _is_departing()
        if attempt is not None:
            recovery, reply_clock = attempt
            now = time.monotonic()
            if departing:
                if reply_clock.expired(now, quiet_limit_s=_VOICE_REPLY_ARTIFACT_DEADLINE_S):
                    return
                _renew_frozen_voices(now, audio_from=execution.execution_id)
            reply_clock.renew(now)
            _hold_its_voice(recovery, delivered_audio=True)
        if not departing:
            claim_holds.hold_again(
                "voice",
                subjects=_voices_waiting_behind(
                    active_reply_recoveries.copy(), stalled_voices.copy()
                ),
                for_s=_VOICE_HOLD_S,
            )

    def note_synthesis_phase(
        execution: _SynthesisExecutionFrame, phase: _SynthesisPhase
    ) -> None:
        """Stand the reply's clock still while the service queues or holds it,
        and, once the service failed it, until the service is back (D6)."""
        attempt = _current_attempt(execution)
        if attempt is None:
            return
        recovery, reply_clock = attempt
        if phase == "failed":
            if reply_clock.failed_at is None:
                reply_clock.fail(time.monotonic())
                _hold_its_voice(recovery, "deferred", _service_wait_hold_s())
                _while_the_service_recovers(
                    _retry_once_the_service_is_back(reply_clock)
                )
        elif phase == "running":
            reply_clock.resume(time.monotonic())
        else:
            reply_clock.pause(time.monotonic())

    async def _retry_once_the_service_is_back(reply_clock: _ReplyClock) -> None:
        """End a voice's wait for its service: to be tried again once it answers
        warm, never into a replacement still starting, and failed for good when it
        is not warm by its warm-up horizon."""
        if not await _inference_answers_warm(_inference_warm_horizon_s()):
            reply_clock.service_stayed_down = True
        reply_clock.retry_now()
        intake_scheduler_wakeup.set()

    presence_relay = PresenceRelay(modality, a_held_turn_is_in_flight)
    held_vad_gate = _HeldTurnVADGate()
    assistant_voice_archiver = AssistantVoiceArchiver(
        persist=record_assistant_audio,
        settle_text=_settle_text_synthesis,
        answer_completed=note_answer_finished,
        # During an owner-left detach wait (AC-8) the buffered answer must
        # survive a resend/replay superseding it — flush it rather than
        # give it up. When no owner-left wait is active this is false and
        # genuine in-call interruptions keep their discard semantics.
        preserve_on_supersede=lambda: owner_left_waits_active > 0,
        generation_is_current=synthesis_generation_is_current,
        words_shown=_words_shown_by(tts),
        before_answer_reported=_hold_before_landing_report,
        text_answer_completed=lambda turn_id: note_answer_finished(
            None, assistant_turn_id=turn_id
        ),
        barged_in=lambda voices: _release_off_the_loop(
            "therapy-barge-in-settlement", _settle_barged_in, voices
        ),
    )
    synthesis_supervisor = _SynthesisExecutionSupervisor(
        note_synthesis_started,
        None if test_mode else note_native_synthesizer_wedge,
        note_synthesis_progress,
        on_phase=note_synthesis_phase,
        on_ended=claim_scope.voice_ended,
    )
    acceptance_relay = _DurableAcceptanceRelay(
        _note_pending_turn_accepted,
        end_received_at=turn_end_received_at,
    )

    async def _answer_turn_admission(frames: list[Frame]) -> None:
        """Answer a turn's admission without queuing behind an in-flight decode."""
        if not acceptance_relay.started:
            # Nothing can be decoding yet, and the source orders these behind
            # the StartFrame the relay would otherwise drop them ahead of.
            await worker.queue_frames(frames)
            return
        for frame in frames:
            await acceptance_relay.queue_frame(frame)

    #: Main's `show`s on their way to the page, kept until each is handed on.
    landing_shows: set[asyncio.Task[None]] = set()

    def _show_landing(message: Mapping[str, object]) -> bool:
        """Main's `show` (C2 §5.4): past any decode, as an admission answer is, since
        the page has T_show to ack it. What it answered reaches this pipeline's context
        from the store, at its next reply (R34)."""
        if pipeline_tearing_down:
            return False
        task = asyncio.create_task(
            _answer_turn_admission(
                [OutputTransportMessageUrgentFrame(message=dict(message))]
            ),
            name=f"voice-show-landing-{session_id[:8]}",
        )
        landing_shows.add(task)
        task.add_done_callback(_handed_on)
        _count_data_channel("other", "sent")
        return True

    def _handed_on(task: asyncio.Task[None]) -> None:
        landing_shows.discard(task)
        if task.cancelled() or task.exception() is None:
            return
        # Never a lost answer: unacked, main pushes it at T_show. Said, all the same.
        emit_event(
            "voice.show_landing",
            severity=logging.WARNING,
            component="voice",
            operation="show",
            outcome="error",
            error_type=type(task.exception()).__name__,
        )

    register_landing_shower(webrtc_connection, _show_landing)

    user_turn_assembler = UserTurnAssembler(
        user_turn_buffer,
        persist_client_turn=record_user_voice,
        captured_audio=partial(_captured_recording, store),
        redecode=assembler_redecode,
        on_persisted=_confirm_persisted_turn,
        on_recognized=_recording_recognized,
        on_low_confidence=_notify_low_confidence,
        on_unheard=_reject_unheard_and_forget,
        on_failed=_fail_accepted_turn,
        on_reply_boundary=_prepare_reply_boundary,
        pc_id=webrtc_connection.pc_id,
        clock=turn_clock,
        emotion=emotion_readings,
        # A tone estimate is an inference about hidden feelings, which
        # short_clear promises not to make.
        emotion_notes=lambda: active_style != "short_clear",
        absorb_held_typed=lambda generation, min_pseq: _absorb_held_typed_for_voice(
            generation, min_pseq
        ),
        on_covered_turns=reply_ledger.retain_admitted_overlap,
    )
    display_receipts_negotiated = False
    answer_display = _OrderedAnswerDisplay(store, lambda: display_receipts_negotiated, webrtc_connection.pc_id)
    transcript_generation = answer_display.generation
    unheard_display = ref(answer_display)
    unheard_voice = ref(tts)
    transport_output = transport.output()
    if not recovering:
        start.resources.callback(
            assistant_voice_archiver.bind_live_playout(transport_output, lambda: transcript_generation)
        )
    transport_output.add_event_handler("on_after_process_frame", answer_display.handed_to_transport)  # pyright: ignore[reportUnknownMemberType]
    start.resources.callback(transport_output.remove_event_handler, "on_after_process_frame", answer_display.handed_to_transport)  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]

    async def _resolve_voice_reply_dispatch(frame: LLMContextFrame | None) -> ReplyDispatch | None:
        style, user_set = await run_in_thread(WorkloadClass.REALTIME, store.get_conversation_style_state)
        words = None
        user_turn_id = None
        mode: Literal["manual", "hands_free", "text"] = "text"
        if frame is not None:
            user_turn_id = _metadata_int(frame, _POLICY_USER_TURN)
            if isinstance(frame, _ReplyRequestFrame):
                if frame.recognized_input is not None:
                    user_turn_id = frame.recognized_input.target.id
                    words = frame.recognized_input.target.words
                elif user_turn_id is None:
                    user_turn_id = _answered_turn(frame) or frame.history_through_row
            if words is None and user_turn_id is not None and isinstance(frame.context, DialogueContext):
                words = frame.context.words_for(user_turn_id, "user")
            if words is None:
                words = next((
                    content
                    for message in reversed(frame.context.get_messages())
                    if isinstance(message, dict) and message.get("role") == "user"
                    and isinstance(content := message.get("content"), str)
                ), None)
            ids = frame.metadata.get("therapy.client_turn_ids")
            if frame.metadata.get(_REPLY_CAPTURE_MODE) == "hands_free":
                mode = "hands_free"
            elif frame.metadata.get(_REPLY_CAPTURE_MODE) != "text" and ids:
                mode = capture_modes.get(ids[-1], "manual")
        return resolve_reply_dispatch(ReplyPolicyContext(
            account_id=policy_account_id, session_id=session_id, locale=reply_language.language,
            country=crisis_country, style=style, style_user_set=user_set, user_text=words, capture_mode=mode,
            user_turn_id=user_turn_id, generation=transcript_generation,
        ))

    def _voice_dispatch_key(dispatch: ReplyDispatch | None) -> str | None:
        if dispatch is None:
            return None
        key = (dispatch.context, dispatch.override.policy_revision, dispatch.override.capture_policy)
        return hashlib.blake2s(repr(key).encode(), digest_size=16).hexdigest()

    async def _guarded_provider(frame: LLMContextFrame) -> _GuardedVoiceReply | None:
        if not extensions.worker_policies() and not route_unavailable:
            return None
        try:
            dispatch = await _resolve_voice_reply_dispatch(frame)
        except Exception:
            async def denied(_deadline: float) -> tuple[QualifiedReply, str | None]:
                return fallback()

            def fallback() -> tuple[QualifiedReply, str | None]:
                return QualifiedReply(reply_fallback(reply_language.language)), None

            return _GuardedVoiceReply(denied, fallback)

        def messages(effective: ReplyDispatch | None) -> list[Message]:
            prompt = (
                build_system_prompt(
                    persona, style=effective.context.style, style_user_set=effective.context.style_user_set,
                    crisis_country=effective.context.country, override=effective.override,
                ) if effective else None
            )
            history = [
                {"role": message["role"], "content": content}
                for message in frame.context.get_messages()
                if isinstance(message, dict) and isinstance(content := message.get("content"), str)
            ]
            return [{"role": "system", "content": prompt}, *history[1:]] if prompt is not None else history

        if dispatch is None:
            try:
                resolved = await resolve_chat_route(policy_account_id)
                streaming = (
                    not route_unavailable and resolved == chat_route
                    and (
                        resolved is None
                        or (
                            not resolved.provider_tag
                            and (resolved.provider != "ollama" or _uses_server_ollama_streaming(resolved))
                        )
                    )
                )
            except InferenceRouteUnavailable:
                streaming = False
            if streaming:
                return None

            def unavailable() -> tuple[QualifiedReply, None]:
                return QualifiedReply(unavailable_reply(reply_language.language)), None

            async def request(deadline: float) -> tuple[QualifiedReply, None]:
                try:
                    route = await resolve_chat_route(policy_account_id)
                    with llm_request_scope(policy_account_id, "chat", deadline):
                        reply = await complete_policy_reply(lambda: messages(None), route)
                    return QualifiedReply(reply), None
                except (InferenceRouteUnavailable, ProviderQuotaOrAuthError):
                    return unavailable()

            return _GuardedVoiceReply(request, unavailable)

        current = dispatch

        def policy_fallback() -> tuple[QualifiedReply, str | None]:
            return (
                QualifiedReply(reply_fallback(reply_language.language, current), current.override.safety_action),
                _voice_dispatch_key(current),
            )

        async def refresh() -> ReplyDispatch | None:
            return await _resolve_voice_reply_dispatch(frame)

        async def guarded(deadline: float) -> tuple[QualifiedReply, str | None]:
            async def generate(effective: ReplyDispatch) -> str:
                nonlocal current
                current = effective
                route = await resolve_chat_route(policy_account_id)
                with llm_request_scope(policy_account_id, "chat", deadline):
                    return await complete_policy_reply(lambda: messages(effective), route)

            reply = await qualified_reply_outcome(dispatch, generate, refresh, deadline=deadline)
            return reply, _voice_dispatch_key(current)

        return _GuardedVoiceReply(guarded, policy_fallback)

    pipeline = Pipeline(
        stages
        + [
            vad,
            *(
                ()
                if peer_admission.current() is None
                else (_LockedSpeechGate(webrtc_connection.pc_id),)
            ),
            held_vad_gate,
            stt,
            turn_relay,
            user_aggregator,
            # One shown transcript + one stored turn per spoken message, drained
            # at the aggregated turn boundary (the LLMContextFrame below).
            user_turn_assembler,
            _ForegroundReplyDeadline(
                foreground_reply_finalizer,
                reconcile=_reconcile_context,
                guarded_provider=_guarded_provider,
                admit=_admit_reply_off_loop,
                prepare_shared=_prepare_shared_reply,
                prepare_voice_reply=turn_relay.prepare_voice_reply,
                dispatch_reconnect=reply_ledger.dispatch_reconnect,
                on_dropped=_let_go_of_a_dropped_request,
                floor=floor_hold,
                floor_holds=_hold_a_request_for_the_floor,
                floor_held=_held_for_the_floor,
                notes_allowed=lambda: active_style != "short_clear",
                typed_request_arrived=_a_typed_request_arrived,
                barged_in=barge_ins.take,
                is_generation_open=reply_ledger.is_settling_or_delivering,
                has_pending_delivery=reply_ledger.has_pending_context_delivery,
                active_later_http_turns=lambda after_pseq: run_in_thread(
                    WorkloadClass.REALTIME,
                    store.active_later_reconnect_turn_ids,
                    session_id,
                    after_pseq,
                ),
            ),
            llm,
            foreground_reply_finalizer,
            bot_text_relay,
            tts,
            synthesis_supervisor,
            # Sits right after TTS so it sees the synthesized `TTSAudioRawFrame`s
            # on their way down, and before the transport so the upstream
            # `BotStoppedSpeakingFrame` (which the output emits) reaches it to
            # flush — attaching the reply's audio to the turn text recorded above.
            assistant_voice_archiver,
            TTFAMonitor(clock=turn_clock, provider=chat_route.provider if chat_route else None),
            presence_relay,
            TurnStateRelay(webrtc_connection.pc_id, clock=turn_clock),
            acceptance_relay,
            answer_display,
            transport_output,
            assistant_aggregator,
        ]
    )
    start.resources.callback(_unlink_finished_pipeline, pipeline)

    from therapy.integrations.pipecat.observability import build_task_telemetry

    # Cancellation is a state transition, not the instant the runner happens to
    # finish draining. Fence standalone refusal work at the beginning of it.
    turn_answer_deadlines: set[asyncio.Task[None]] = set()
    #: Work the inference service failed, each waiting for it to answer warm.
    service_recovery_waits: set[asyncio.Task[None]] = set()
    pipeline_tearing_down = False

    def _while_the_service_recovers(waiting: Coroutine[object, object, None]) -> None:
        task = asyncio.create_task(waiting, name="therapy-inference-recovery-wait")
        service_recovery_waits.add(task)
        task.add_done_callback(service_recovery_waits.discard)

    def begin_pipeline_teardown() -> None:
        nonlocal pipeline_tearing_down
        if pipeline_tearing_down:
            return
        pipeline_tearing_down = True
        user_floor.let_go()
        floor_hold.clear()
        barge_ins.clear()
        if floor_watch is not None:
            floor_watch.cancel()
        for deadline in (
            *turn_answer_deadlines,
            *service_recovery_waits,
            *landing_shows,
        ):
            if not deadline.done():
                deadline.cancel()

    class _FencedPipelineWorker(PipelineWorker):
        """The pipeline's worker: fenced at its cancel, and ended by one (A3).

        Pipecat 1.5's push task stops reading its queue at an End or Stop until
        that frame reaches the sink, so a `CancelFrame` queued behind one is never
        sent, and a pipeline whose End is stuck could not be stopped. A cancel
        past a pending End that is still pending `_STUCK_END_GRACE_S` later also
        goes straight into the pipeline, whose sink ends that wait on it; an End
        draining as it should is left to end the pipeline itself. That cancel is
        bounded as any other is (`_PIPELINE_CANCEL_TIMEOUT_S`): one that never
        reaches the sink either ends the wait through `_end_the_push_tasks_wait`,
        said as it does. A Stop that a cancel went past is cleaned up as a cancelled
        pipeline is (`_cleanup`). Public API otherwise; the push task's behaviour is
        pinned by the R4ft6 RED 2 regression and the adapter's contract test.
        """

        _end_queued = False
        #: The terminal frame the push task waits on, the first queued, is a Stop.
        _stop_pending = False
        _cancelled_past_a_stop = False
        _past_the_end: asyncio.Task[None] | None = None

        @property
        def end_pending(self) -> bool:
            """An End or Stop is queued and the pipeline is not finished: what is
            queued here after it will not be sent."""
            return self._end_queued and not self.has_finished()

        async def queue_frame(
            self,
            frame: Frame,
            direction: FrameDirection = FrameDirection.DOWNSTREAM,
        ) -> None:
            downstream = direction == FrameDirection.DOWNSTREAM
            if downstream and isinstance(frame, (EndFrame, StopFrame)):
                if not self._end_queued:
                    self._stop_pending = isinstance(frame, StopFrame)
                self._end_queued = True
            await super().queue_frame(frame, direction)
            if downstream and isinstance(frame, CancelFrame):
                # A fatal error's or an upstream cancel's, as much as `cancel`'s.
                await self._cancel_past_the_end(frame.reason)

        async def cancel(self, *, reason: str | None = None) -> None:
            begin_pipeline_teardown()
            await super().cancel(reason=reason)
            await self._cancel_past_the_end(reason)

        async def _cancel_past_the_end(self, reason: str | None) -> None:
            # A pipeline with no End pending is sent its one queued cancel only.
            if not self.end_pending or self._past_the_end is not None:
                return
            self._past_the_end = asyncio.create_task(
                self._cancel_if_the_end_is_stuck(reason),
                name="therapy-pipeline-cancel-past-the-end",
            )
            self._past_the_end.add_done_callback(self._past_the_end_done)

        @staticmethod
        def _past_the_end_done(task: asyncio.Task[None]) -> None:
            """Say a failure of the cancel past the End: nothing awaits its task."""
            if task.cancelled():
                return
            failure = task.exception()
            if failure is not None:
                logger.error(
                    "the cancel past a pending End failed",
                    exc_info=(type(failure), failure, failure.__traceback__),
                )

        async def _finished_within(self, seconds: float) -> bool:
            try:
                async with asyncio.timeout(seconds):
                    await self.wait()
            except TimeoutError:
                return self.has_finished()
            return True

        async def _cancel_if_the_end_is_stuck(self, reason: str | None) -> None:
            if await self._finished_within(_STUCK_END_GRACE_S):
                return
            self._cancelled_past_a_stop = self._stop_pending
            await self.pipeline.queue_frame(CancelFrame(reason=reason))
            if await self._finished_within(_PIPELINE_CANCEL_TIMEOUT_S):
                return
            # A cancel queued the usual way ends at this bound whether or not it got
            # to the sink; one sent past an End has only the End's unbounded wait.
            emit_event(
                "voice.pipeline_cancel_forced",
                severity=logging.WARNING,
                component="voice",
                operation="cancel",
                outcome="forced",
                duration_ms=_PIPELINE_CANCEL_TIMEOUT_S * 1000,
                owned_failure=True,
                pc_id=webrtc_connection.pc_id,
                session_id=session_id,
                reason="cancel_never_reached_the_sink",
            )
            _end_the_push_tasks_wait(self)

        async def _cleanup(self, cleanup_pipeline: bool) -> None:
            """Clean a stopped pipeline's processors up too, once a cancel went past
            its Stop.

            Pipecat keeps a stopped pipeline's processors for whoever stopped it:
            its push task decides `cleanup_pipeline` from the frame it waits on, and
            still holds the Stop when a cancel, or the forced end, ends that wait
            (read against 1.5.0, pinned by the adapter's contract test). A cancelled
            pipeline has nobody to keep them for, and their tasks would outlive it.
            The push task calls this once, so they are cleaned up once.
            """
            await super()._cleanup(cleanup_pipeline or self._cancelled_past_a_stop)

    worker = _FencedPipelineWorker(
        pipeline,
        rtvi_observer_params=RTVIObserverParams(bot_llm_enabled=False),
        params=PipelineParams(
            enable_metrics=True,
        ),
        cancel_timeout_secs=_PIPELINE_CANCEL_TIMEOUT_S,
        **build_task_telemetry(
            llm, session_id=session_id, pc_id=webrtc_connection.pc_id,
            provider=chat_route.provider if chat_route else None,
            model=(chat_route.model_revision or chat_route.model) if chat_route else None,
            route_id=chat_route.route_id if chat_route else "",
            on_provider_denied=_voice_provider_denied,
        ),
    )

    # One held-turn buffer per connection: audio_turn chunks accumulate here and
    # replay into the pipeline whole when the turn ends.
    held_turn = HeldTurnBuffer()
    durable_acceptance_negotiated = False
    if resumed_turns and not recovering and resumed_turns[-1]["role"] == "user":
        last_turn = resumed_turns[-1].get("client_turn_id")
        await _hold_before_reply_obligation(last_turn if isinstance(last_turn, str) else None)
    # Nobody returned to a recovery job: what it owes is the store's to say.
    owed_turn_id = (
        await run_in_thread(WorkloadClass.REALTIME, store.owed_reconnect_reply, session_id)
        if resumed_turns and not recovering else None
    )
    owed_turn = next((turn for turn in resumed_turns if turn.get("id") == owed_turn_id), None)
    reply_obligation_owed = owed_turn is not None
    resumed_client_turn_id = owed_turn.get("client_turn_id") if owed_turn is not None else None
    owed_client_turn_id = resumed_client_turn_id if isinstance(resumed_client_turn_id, str) else None
    if reply_obligation_owed:
        emit_event(
            "voice.reply_obligation",
            component="voice",
            operation="decide",
            outcome="owed",
            pc_id=webrtc_connection.pc_id,
            session_id=session_id,
            turn_id=owed_client_turn_id,
        )
    reply_obligation_armed = False
    reply_obligation_task: asyncio.Task[None] | None = None

    async def _settle_opening_memory() -> None:
        """Before a reply no turn refreshed memory for: the opening note, if any."""
        note = await opening_memory.settle()
        if note:
            context.set_messages(_with_opening_note(context.get_messages(), note))

    async def _recognized_recovery_request(intake: VoiceIntakeRecord) -> _ReplyRequestFrame | None:
        """Build a private recovery history from one coherent, session-scoped read."""
        turns = await _read_stored_turns("claimed_input")
        if turns is None:
            return None
        selected = [turn for turn in turns if turn.get("client_turn_id") == intake.client_turn_id]
        if len(selected) != 1:
            return None
        turn = selected[0]
        row, words = turn.get("id"), turn.get("text")
        if (
            turn.get("session_id") != intake.session_id
            or intake.session_id != session_id
            or turn.get("role") != "user"
            or not isinstance(row, int)
            or not isinstance(words, str)
            or not words
        ):
            return None

        await _settle_opening_memory()
        messages = context.get_messages()
        first_dialogue = next(
            (index for index, message in enumerate(messages)
             if isinstance(message, dict) and message.get("role") in ("user", "assistant")),
            len(messages),
        )
        note = next((message for message in reversed(messages) if _is_memory_note(message)), None)
        previous = [item for item in turns if item is not turn]
        tail = rehydrated_turns(previous)
        private = DialogueContext(LLMContext(
            messages=[
                *(message for message in messages[:first_dialogue] if not _is_memory_note(message)),
                *cast(list[LLMContextMessage], rehydrate_messages(previous)),
            ],
        ))
        private.identify_tail(
            [
                row_id if isinstance(row_id := item.get("id"), int) else None
                for item in tail
            ],
            orders=_causal_turn_orders(previous),
        )
        return _ReplyRequestFrame(
            context=private,
            history_excluding_rows=reconnect_split_members - {row},
            recognized_input=_RecognizedRecoveryInput(
                DialogueRow(row, "user", words),
                frozenset(row_id for item in turns if isinstance(row_id := item.get("id"), int)),
                _eligible_shared_history(
                    previous,
                    known_unnamed={row_id for item in tail if isinstance(row_id := item.get("id"), int)},
                ),
                note,
            ),
        )

    async def _answer_owed_turn() -> None:
        nonlocal reply_obligation_owed
        await asyncio.sleep(_REPLY_OBLIGATION_GRACE_S)
        reply_obligation_owed = False
        # The obligation is cancelled lazily by the fresh-turn `end` handler, so
        # under load that cancel can land here a grace late. Do NOT let a
        # superseded obligation fire anyway beside the real turn: the reconnect
        # reply is a courtesy for a turn nobody else worked on, and once a live
        # turn is in the machine the courtesy would double the answer. Re-check
        # the obligation is still owed AND nothing real turned up first.
        await _settle_opening_memory()
        # Re-decided from the store: answered, or gone, since this pipeline read its
        # history, the turn is owed nothing here. Unread, the build's word stands.
        turns = await _read_stored_turns("reply_obligation")
        still_owed = turns is None or (
            owed_turn_id is not None and await run_in_thread(
                WorkloadClass.REALTIME, store.owed_reconnect_reply, session_id, turn_id=owed_turn_id
            ) is not None
        )
        if not still_owed:
            outcome = "answered"
        elif (
            dispatching_turns or deferred_decodes
            or foreground_reply_finalizer.reply_in_flight
            or bot_text_relay.reply_in_flight
        ):
            outcome = "superseded"
        else:
            outcome = "sent"
        emit_event(
            "voice.reply_obligation",
            component="voice",
            operation="fire",
            outcome=outcome,
            pc_id=webrtc_connection.pc_id,
            session_id=session_id,
            turn_id=owed_client_turn_id,
        )
        if outcome == "sent" and owed_turn_id is not None:
            words = owed_turn.get("text") if owed_turn is not None else None
            await _queue_reconnect_courtesy(owed_turn_id, words, continuation=True)

    async def _queue_reconnect_courtesy(
        turn_id: int, words: object, *, continuation: bool = False,
    ) -> None:
        projected = DialogueContext(context)
        projected.restrict(turn_id)
        if isinstance(words, str):
            projected.install_words(turn_id, "user", words)
        courtesy = _ReconnectCourtesyRequestFrame(
            context=projected, history_through_row=turn_id,
            history_excluding_rows=reconnect_split_members - {turn_id} if continuation else frozenset(),
        )
        courtesy.metadata["therapy.client_turn_ids"] = ()
        courtesy.metadata[_REPLY_GENERATION] = reply_ledger.register(
            ReplyTarget(
                answers_turn_id=turn_id, reconnect_token=uuid.uuid4().hex,
                reconnect_continuation=continuation,
            )
        )
        await worker.queue_frames([courtesy])

    def _busy_before_a_continuation() -> bool:
        return bool(
            _claims_nothing_more() or _is_departing() or dispatching_turns or deferred_decodes
            or _a_reply_holds_claims() or foreground_reply_finalizer.reply_in_flight
            or bot_text_relay.reply_in_flight
        )

    def owed_reconnect_reply() -> int | None:
        with session_write_lock:
            return store.owed_reconnect_reply(
                session_id,
                excluding_turn_ids=tuple(
                    row_id for row_id, done in pending_typed_dispatches.items() if not done.is_set()
                ),
            )

    async def _queue_reconnect_continuation() -> None:
        nonlocal reconnect_continuation_owed, reconnect_split_members, reconnect_waiting_on
        if not reconnect_continuation_owed or _busy_before_a_continuation():
            return
        scan_epoch = reconnect_continuation_epoch
        question = await run_in_thread(WorkloadClass.REALTIME, owed_reconnect_reply)
        # A handler may have released its row while this lookup was in flight.
        if scan_epoch != reconnect_continuation_epoch:
            return
        if question is None:
            reconnect_continuation_owed = False
            reconnect_split_members = frozenset()
            return
        waiting_for_lease = question == reconnect_waiting_on
        if waiting_for_lease:
            expires = await run_in_thread(WorkloadClass.REALTIME, store.reconnect_lease_expiry, session_id, question)
            if expires is not None and expires > time.time():
                return
        turns = await _read_stored_turns("reply_obligation_continuation")
        if turns is None or _busy_before_a_continuation():
            return
        owed = next((row for row in turns if row["id"] == question), None)
        if owed is None:
            return
        if waiting_for_lease:
            with track_display_delivery():
                failure = await run_in_thread(
                    WorkloadClass.REALTIME, store.retire_exhausted_reconnect_answer, session_id, turn_id=question,
                )
            reconnect_waiting_on = None
            if failure is not None:
                note_id, text = failure
                await worker.queue_frames([OutputTransportMessageUrgentFrame(message={
                    "type": "transcript", "role": "assistant", "id": note_id,
                    "session_id": session_id, "pc_id": webrtc_connection.pc_id,
                    "text": text, "language": owed["language"], "retry_user_turn_id": question,
                })])
                intake_scheduler_wakeup.set()
                return
        if scan_epoch != reconnect_continuation_epoch:
            return
        reconnect_continuation_owed = False
        await _queue_reconnect_courtesy(question, owed["text"], continuation=True)

    def _arm_reply_obligation() -> None:
        nonlocal reply_obligation_armed, reply_obligation_task
        if not reply_obligation_owed or reply_obligation_armed:
            return
        reply_obligation_armed = True
        reply_obligation_task = asyncio.create_task(
            _answer_owed_turn(), name="therapy-reply-obligation"
        )

    def _cancel_reply_obligation() -> None:
        nonlocal reply_obligation_owed
        if not reply_obligation_owed:
            return
        reply_obligation_owed = False
        if reply_obligation_task is not None and not reply_obligation_task.done():
            reply_obligation_task.cancel()

    def _count_app_message(type_class: str, outcome: str) -> None:
        """Finite delivery evidence per message class."""
        from therapy.observability.telemetry import record_metric

        record_metric(
            "therapy_app_messages_total",
            1,
            {"type_class": type_class, "outcome": outcome},
        )

    def _count_unanswered_turn(reason: str) -> None:
        """Count a recording that reached the app and never got an answer.

        Counted beside `_count_app_message`, not instead of it: that one is
        about messages on the wire and lumps every refusal under one outcome,
        which cannot separate a turn this app lost from audio it could not
        replay. This one is about recordings, and the reason is the whole
        point of it — without the cause the number says only that something
        went wrong somewhere, which is where the last three of these hid.
        """
        from therapy.observability.telemetry import record_metric

        record_metric("therapy_turn_unanswered_total", 1, {"reason": reason})

    async def _answer_turn_by_deadline(
        client_turn_id: str, claim_token: str | None
    ) -> None:
        """Say what became of a turn I took in, once nobody is working on it: under the
        claim it was taken in under (`claim_token`), if any.

        Every other answer here is triggered by something arriving: words to
        store, or a rejection to report. A turn the decoder yields nothing at
        all for triggers neither, and the client is left holding its recording
        behind a bubble that never stops saying it is waiting. Membership in
        `dispatching_turns` is already the exact record of "taken in, not yet
        answered" — both answer paths discard from it — so still being listed is
        precisely the case nobody spoke for.

        What ends the wait is quiet, not age. Writing a reply and speaking one
        are both visible from here, and either resets the count, so a reply that
        takes as long as it takes is never given up on and never interrupted to
        be told it was unheard. There is deliberately no ceiling over that: if
        the machine says it is still working, the honest thing is to believe it
        and let the turn stay unsettled — the client is holding its copy and has
        been told the recording arrived, which is more than a wrong verdict
        would give it.

        Every one of those signals is asked about *this* turn. "The machine is
        busy" is not the same claim as "this turn is being worked on", and the
        difference is not academic: an owner who speaks again while waiting
        supplies the unrelated work themselves, and so does a reconnect that
        leaves the previous pipeline decoding. Answer the wrong question here
        and the turn most likely to have traffic behind it is exactly the one
        that never gets its answer.
        """
        quiet_for = 0.0
        held_by: dict[str, bool] = {}
        # `held_by` alone cannot answer the question it was added for. The loop
        # leaves only by reaching _TURN_NO_PROGRESS_S of *continuous* quiet, so
        # the final snapshot it emits is empty on every ordinary exit, whatever
        # actually held the turn open -- the field names its own exit condition
        # back to itself. Counted across the whole wait instead: how long each
        # signal kept the count down, and how long the turn really sat here.
        # Measured because the gap between the two is the whole finding: a turn
        # refused after 8 s of quiet may have waited far longer than 8 s, and
        # nothing on disk said so.
        waited_total = 0.0
        held_totals: dict[str, float] = dict.fromkeys(_TURN_PROGRESS_SIGNALS, 0.0)
        while True:
            await asyncio.sleep(_TURN_PROGRESS_POLL_S)
            waited_total += _TURN_PROGRESS_POLL_S
            if client_turn_id not in dispatching_turns:
                return
            # The pipeline is going away (peers closed). This turn can no longer
            # be answered here, and nothing speaking for it now could ever be
            # heard — refuse silence, not a refusal. This is the one path where
            # giving up quietly is the honest end rather than an apology.
            if pipeline_tearing_down:
                return
            # Read one at a time rather than short-circuited, so that giving up
            # on a turn can say which of these had gone quiet. Refusing a turn
            # is the app claiming nobody was working on it, and three times now
            # that claim has been wrong in a different one of these five; the
            # cost of knowing which is five boolean reads per quarter second.
            held_by = {
                "taken_in": _still_being_taken_in(client_turn_id),
                "understood": _still_being_understood(client_turn_id),
                "on_its_way": _still_on_its_way_to_the_model(client_turn_id),
                "reply_in_flight": bot_text_relay.reply_in_flight,
                "bot_speaking": presence_relay.bot_speaking,
                "held_for_floor": _held_for_the_floor_now(client_turn_id),
            }
            for name, still in held_by.items():
                if still:
                    held_totals[name] += _TURN_PROGRESS_POLL_S
            # Intake is the one of the five that is a clock rather than a
            # report. `_still_being_taken_in` says "twelve seconds have not
            # passed yet", not "something is happening" -- it is true for the
            # whole grace whether or not a single sample moved. Counting it as
            # work ran the two windows one after the other: 11.75 s of grace
            # while the count was pinned at zero, then 8 s of quiet started
            # from scratch, so the earliest the owner could be told anything
            # was 19.75 s against a client that gives up at 20. Measured, both
            # turns, to the millisecond.
            #
            # So the grace is a floor on the wait, not an input to it. Quiet
            # accrues *during* it and the wait ends at whichever of the two is
            # longer, which is what the comment at `_still_being_taken_in`
            # already describes: past the grace it is no longer intake, it is a
            # turn that went in and never came out, and that is precisely what
            # this backstop exists to speak for. The other four still reset the
            # count, so a reply that takes as long as it takes is still never
            # interrupted to be told it was unheard.
            working = any(
                still for name, still in held_by.items() if name != "taken_in"
            )
            quiet_for = 0.0 if working else quiet_for + _TURN_PROGRESS_POLL_S
            if quiet_for >= _TURN_NO_PROGRESS_S and not held_by["taken_in"]:
                break
        terminal_outcome = await _settle_accepted_intake(
            client_turn_id, "unheard", claim_token
        )
        if (
            pipeline_tearing_down
            or not session_is_live()
            or (terminal_outcome is None and client_turn_id not in dispatching_turns)
        ):
            return
        if terminal_outcome is None:
            existing_intake = await run_in_thread(
                WorkloadClass.REALTIME,
                store.voice_intake,
                client_turn_id,
                include_pcm=False,
            )
            if (
                pipeline_tearing_down
                or not session_is_live()
                or client_turn_id not in dispatching_turns
            ):
                return
            if existing_intake is not None:
                return
            dispatching_turns.discard(client_turn_id)
            foreground_reply_finalizer.forget_turn(client_turn_id)
            _remember_refused_turn(client_turn_id)
        if pipeline_tearing_down or not session_is_live():
            return
        _no_longer_with_the_model(client_turn_id)
        # Nothing more is coming for this one, so nobody is sitting waiting on
        # it either, and the work I put off on its behalf can go ahead.
        attention.the_owner_was_answered(client_turn_id)
        # A warning, unlike the recogniser's own refusal: nothing here listened
        # to that recording and decided anything about it. The turn went into
        # this app and stopped, and how long it sat quiet before I gave up is
        # the one number that says where to look.
        emit_event(
            "voice.turn_refused",
            severity=logging.WARNING,
            component="voice",
            operation="no_progress",
            outcome="rejected",
            duration_ms=quiet_for * 1000,
            # Empty means every one of them was quiet, which is the honest
            # refusal. Anything named here was still true when I gave up, and
            # is therefore the bug rather than the evidence.
            held_by=",".join(name for name, still in held_by.items() if still),
            # What the wait actually cost, beside what it was allowed to cost.
            # `duration_ms` is the quiet run that ended it and is therefore
            # _TURN_NO_PROGRESS_S every time; this is the number that varies,
            # and the difference between them is time some signal was holding
            # the count down.
            waited_total_ms=waited_total * 1000,
            # Which signal did the holding, summed over the whole wait rather
            # than sampled at its last instant. A signal scoped to the
            # conversation instead of the turn shows up here as a large total
            # against a turn that was never the thing being worked on.
            held_ms=",".join(
                f"{name}={held_totals[name] * 1000:.0f}"
                for name in _TURN_PROGRESS_SIGNALS
                if held_totals[name]
            ),
            # Which turn was given up on. `held_by` was added so this event could
            # name its own cause, and without the turn beside it that naming
            # stops one step short: with two utterances in flight, the refusal
            # cannot be matched to the recording it refused.
            turn_id=client_turn_id,
            owned_failure=True,
        )
        await worker.queue_frames(
            [
                terminal_outcome
                or _audio_turn_ack(
                    client_turn_id,
                    status="rejected",
                    reason="unheard",
                )
            ]
        )
        _count_app_message("audio_turn", "rejected")
        # The client is told "unheard" because that is what the owner
        # experienced, but here the cause is known and different: nothing in
        # this app ever decided anything about that recording.
        _count_unanswered_turn("no_progress")

    def _owe_an_answer_for(client_turn_id: str, claim_token: str | None = None) -> None:
        task = asyncio.create_task(
            _answer_turn_by_deadline(client_turn_id, claim_token),
            name=f"therapy-turn-answer-{client_turn_id}",
        )
        turn_answer_deadlines.add(task)
        # A turn answered the ordinary way leaves its deadline to expire
        # harmlessly; this only keeps the task from being collected mid-wait.
        task.add_done_callback(turn_answer_deadlines.discard)

    #: A recognition claimed whose context is not dispatched yet, and recordings
    #: claimed not yet replayed: what a pass that failed part way left to take up.
    claimed_recognition: VoiceIntakeRecord | None = None
    claimed_recordings: deque[VoiceIntakeRecord] = deque()

    def _still_claimed(intake: VoiceIntakeRecord | None) -> bool:
        """This pipeline still holds the claim it took on `intake` (not let go since)."""
        return (
            intake is not None
            and intake_claims.get(intake.client_turn_id) == intake.claim_token
        )

    departure_phases = _DeparturePhases()
    settling_claims_until: dict[str, float] = {}

    def answer_work_in_flight() -> bool:
        """Wait on claim settlement and the live phases of replies without a claim."""
        now = time.monotonic()
        phases = assistant_voice_archiver.departure_phases()
        if (provider := foreground_reply_finalizer.departure_phase()) is not None:
            generation, started_at = provider
            phases[("provider", generation)] = (_REQUEST_HOLD_S, started_at)
        if (relay := bot_text_relay.departure_phase()) is not None:
            phases[relay] = (
                _COMMIT_OUTCOME_WAIT_S if relay[0] == "commit" else _REQUEST_HOLD_S,
                None,
            )
        for turn_id in dispatching_turns.difference(intake_claims.copy()):
            phases[("recording", turn_id)] = (_decode_hold_s(), _turns_being_taken_in.get(turn_id))
        locally_pending = departure_phases.waiting(now, phases)
        return (
            claim_holds.owns_departing_work(now, settle_s=_COMMIT_OUTCOME_WAIT_S)
            or claim_scope.holds_reservation(now, settle_s=_COMMIT_OUTCOME_WAIT_S)
            or any(until > now for until in settling_claims_until.values())
            or any(until > now for until in active_decode_releases.values())
            or any(until > now for until in decode_redispatch_until.values())
            or locally_pending
        )

    def _headless_recovery_phase() -> HeadlessRecoveryPhase:
        """Observe local phase expiry even while the scheduler is blocked on storage."""
        now = time.monotonic()
        held = claim_holds.claims()
        if (
            claim_holds.lost_departing_claim(now, settle_s=_COMMIT_OUTCOME_WAIT_S)
            or any(until <= now and claim not in held
                   for claim, until in settling_claims_until.items())
        ):
            return "phase_expired"
        return "working" if answer_work_in_flight() else "idle"

    async def _durable_headless_fence() -> str | None:
        """Read the exact slot's durable fence on a separate lane from progress writes."""
        return await run_in_thread(
            WorkloadClass.MAINTENANCE, store.fenced_headless_work, webrtc_connection.pc_id,
        )

    def _claims_held_now() -> tuple[tuple[str, ...], dict[str, float]]:
        """The claims work in flight holds now, the only ones this pipeline renews, each
        until its phase's deadline (`_ClaimHolds`); and the claims of the holds that
        reached theirs. A hold that reached its deadline is a strand the bookkeeping
        missed: said here, once; its claim, if nothing else holds it, ends here
        (`_end_claims`) and lapses at the lease, to be taken up again (C3 R3
        follow-through 4 §1, follow-through 5 §3)."""
        now = time.monotonic()
        claims, lapsed = claim_holds.due(now)
        settling_until: dict[str, float] = {}
        for hold in lapsed:
            until = hold.renew_until + _COMMIT_OUTCOME_WAIT_S
            settling_until[hold.claim] = max(settling_until.get(hold.claim, until), until)
            subject_kind, subject_id = hold.subject
            emit_event(
                "voice.claim_hold_lapsed",
                severity=logging.WARNING,
                component="voice",
                operation=hold.phase,
                outcome="lapsed",
                duration_ms=(now - hold.taken_at) * 1000,
                owned_failure=True,
                pc_id=webrtc_connection.pc_id,
                session_id=session_id,
                turn_ids=hold.turn_ids,
                assistant_turn_ids=(
                    (subject_id,)
                    if subject_kind == "voice" and isinstance(subject_id, int)
                    else None
                ),
            )
        return claims, settling_until

    def _claims_known_here() -> frozenset[str]:
        """Every claim this pipeline's bookkeeping names, read as snapshots (never a
        live dict the store's threads write, Fable P3-1)."""
        recognition = claimed_recognition
        return frozenset(
            {
                *intake_claims.copy().values(),
                *deferred_decodes.copy().values(),
                *(
                    intake.claim_token
                    for intake in tuple(claimed_recordings)
                    if intake.claim_token is not None
                ),
                *(
                    ()
                    if recognition is None or recognition.claim_token is None
                    else (recognition.claim_token,)
                ),
                *(
                    recovery.claim_token
                    for recovery, _clock in active_reply_recoveries.copy().values()
                ),
                *(claim for _turn, claim in reply_ledger.held_claims()),
                *claim_holds.claims(),
            }
        )

    def _lost_here() -> frozenset[str]:
        """The claims this pipeline's bookkeeping names that the store no longer holds
        for it (lapsed, released, taken, or finished). Read under `session_write_lock`
        (`_end_claims`), so never across this pipeline's own hand-over, commit or
        publication (C3 R3 follow-through 5 §4). On a store thread."""
        known = _claims_known_here()
        lost = known - store.live_voice_intake_claims(sorted(known))
        if headless_recovery is not None and lost:
            # A successful local write can finish while this store read is pending.
            lost = (lost & _claims_known_here()) - settling_headless_claims.copy()
        return lost

    def _let_go_under_the_lock(ending: Callable[[], frozenset[str]]) -> _EndedWork:
        """`_end_claims`' store-thread half: the claims `ending` names, read and let go
        of under `session_write_lock`, beside this pipeline's own claim transitions
        (§4). Every obligation under one is forgotten (its record says nothing), every
        voice under one fenced as the expiry fences it, and nothing holds one again;
        what only the loop may stop is handed back."""
        nonlocal revoicing_intake_ids
        with session_write_lock:
            claims = ending()
            if not claims:
                return _EndedWork()
            claim_holds.end(claims)
            reply_ledger.forget(claims)
            turns: list[str] = []
            for turn_id, claim in intake_claims.copy().items():
                if claim in claims and intake_claims.get(turn_id) == claim:
                    intake_claims.pop(turn_id, None)
                    dispatching_turns.discard(turn_id)
                    turns.append(turn_id)
            for turn_id, claim in deferred_decodes.copy().items():
                if claim in claims:
                    deferred_decodes.pop(turn_id, None)
                    turns.append(turn_id)
            syntheses: list[str] = []
            for turn_id, (recovery, _clock) in active_reply_recoveries.copy().items():
                claim = recovery.claim_token
                if claim not in claims:
                    continue
                # Fenced, its synthesis cancelled and its state cleared, as the voice
                # expiry does (Fable P3-1): its late audio is never forwarded.
                expired_reply_generations.add((turn_id, claim))
                synthesis_id = _synthesis_id(turn_id, claim)
                if assistant_synthesis_ids.get(turn_id) == synthesis_id:
                    assistant_synthesis_ids.pop(turn_id, None)
                    syntheses.append(synthesis_id)
                generation = assistant_reply_generations.get(turn_id)
                if generation is not None and generation[1] == claim:
                    assistant_reply_generations.pop(turn_id, None)
                accepted_assistant_turn_ids.discard(turn_id)
                for client_turn_id in recovery.client_turn_ids:
                    dispatching_turns.discard(client_turn_id)
                    _remember_delivered_turn(client_turn_id)
                    turns.append(client_turn_id)
                if revoicing_intake_ids == recovery.client_turn_ids:
                    revoicing_intake_ids = ()
                _voiced(turn_id, claim)
            return _EndedWork(claims, tuple(dict.fromkeys(turns)), tuple(syntheses))

    async def _end_claims(
        ending: Callable[[], frozenset[str]],
        operation: Literal["hold", "reconcile", "expired"],
    ) -> frozenset[str]:
        """The one way a claim ends here, and the work under it with it (C3 R3
        follow-through 5 §3): a hold's deadline reached with nothing else holding the
        claim (`hold`), a claim the store no longer holds for this pipeline
        (`reconcile`), and the voice expiry (`expired`) all end it here. A request's
        generation ends (its record says nothing, `WithdrawnReply`); a voice is fenced
        and its synthesis cancelled; a decode's late result is discarded (its claim no
        longer current) and its turn's intake deadline disarmed; the bookkeeping is
        forgotten. `ending` names the claims, read under `session_write_lock` (§4). On
        the loop; the claims ended."""
        nonlocal claimed_recognition
        ended = await run_in_thread(
            WorkloadClass.REALTIME, _let_go_under_the_lock, ending
        )
        if not ended.claims:
            return ended.claims
        if headless_recovery is not None and operation != "expired":
            headless_recovery.retire_recovery(
                "claim_fenced" if operation == "reconcile" else "phase_deadline",
            )
        turns = list(ended.turns)
        recognition = claimed_recognition
        if recognition is not None and recognition.claim_token in ended.claims:
            claimed_recognition = None
            turns.append(recognition.client_turn_id)
        stale = [i for i in claimed_recordings if i.claim_token in ended.claims]
        if stale:
            kept = [i for i in claimed_recordings if i.claim_token not in ended.claims]
            claimed_recordings.clear()
            claimed_recordings.extend(kept)
            turns.extend(intake.client_turn_id for intake in stale)
        for turn_id in dict.fromkeys(turns):
            # Its deadline's note is no longer this pipeline's to say.
            foreground_reply_finalizer.forget_turn(turn_id)
        # Straight at the voice (A1): each of its handlers is at or after it, and
        # the worker's queue is read no more while an End waits behind a wedge.
        for execution_id in ended.syntheses:
            await tts.queue_frame(_CancelSynthesisFrame(execution_id=execution_id))
        if operation != "expired":
            emit_event(
                "voice.claim_lost" if operation == "reconcile" else "voice.claim_ended",
                component="voice",
                operation=operation,
                outcome="let_go",
                count=len(ended.claims),
                pc_id=webrtc_connection.pc_id,
                session_id=session_id,
                turn_ids=tuple(dict.fromkeys(turns)),
            )
        intake_scheduler_wakeup.set()
        return ended.claims

    def _turns_held_here() -> frozenset[str]:
        """The turns this pipeline still holds work under a claim of, which it is not
        granted again until it has ended that claim here (C3 R3 follow-through 5 §3):
        a turn the store gave away is claimed anew only after a pass let go of it."""
        return frozenset(intake_claims.copy()) | frozenset(deferred_decodes.copy())

    #: Set once this pipeline let go of a voice it never started: it claims no more.
    pipeline_retired = False

    def _claims_nothing_more() -> bool:
        """Whether the scheduler claims nothing more: an End is pending, which nothing
        queued after it would follow (A4), or the pipeline retired (B4)."""
        return (
            pipeline_retired or worker.end_pending
            or (headless_recovery is not None and headless_recovery.retirement_reason is not None)
        )

    async def _retire_the_pipeline() -> None:
        """This pipeline dispatched a voice that never started: it claims no more replies
        and ends, its claims released as any end releases them, for a reconnect or a
        recovery job to take up afresh (B4). The cap is the reply's: a pipeline that
        cannot voice would spend it for a healthy successor. Not `synthesizer_degraded`,
        which is the process's, and for good."""
        nonlocal pipeline_retired
        if pipeline_retired:
            return
        pipeline_retired = True
        emit_event(
            "voice.pipeline_retired",
            severity=logging.WARNING,
            component="voice",
            operation="retire",
            outcome="cancelled",
            owned_failure=True,
            pc_id=webrtc_connection.pc_id,
            session_id=session_id,
            reason="voice_never_started",
        )
        await worker.cancel(reason="voice_never_started")

    async def _expire_the_voice(
        recovery: VoiceReplyRecovery,
        reply_clock: _ReplyClock,
        now: float,
        *,
        lapsed: bool = False,
    ) -> None:
        """End one reply voice's attempt here and in the store: its clock expired, or its
        hold lapsed (`lapsed`, B3). One that never started is counted as it ends, in the
        store's claim-fenced update (B2), and its pipeline retires (B4), unless its
        record is what failed: that attempt is spent all the same (the cap is the
        reply's), but its voice was never asked, so its pipeline stays. One that fails
        for good is told to the page past the worker's queue (A5), before its work is
        let go."""
        never_started = reply_clock.on_its_way and not synthesizer_degraded
        retires = (
            never_started
            and (recovery.assistant_turn_id, recovery.claim_token) not in stalled_voices
        )
        spent = recovery.synthesis_attempts + (1 if never_started else 0)
        permanent = (
            synthesizer_degraded
            or reply_clock.service_stayed_down
            or spent >= _VOICE_REPLY_MAX_ATTEMPTS
        )
        # Failed by its service, the attempt has already waited for it.
        failed_at = reply_clock.failed_at
        retry_delay = (
            0.0
            if failed_at is not None
            else min(
                _VOICE_REPLY_RETRY_BASE_S * (2 ** max(spent - 1, 0)),
                _VOICE_REPLY_RETRY_MAX_S,
            )
        )
        expired = await run_in_thread(
            WorkloadClass.REALTIME,
            store.expire_voice_reply_recovery,
            recovery.assistant_turn_id,
            claim_token=recovery.claim_token,
            permanent=permanent,
            retry_delay=retry_delay,
            count_unstarted=recovery.synthesis_attempts if never_started else None,
        )
        if expired:
            if permanent and durable_acceptance_negotiated:
                outcomes: list[Frame] = []
                for turn_id in recovery.client_turn_ids:
                    intake = await run_in_thread(
                        WorkloadClass.REALTIME,
                        store.voice_intake,
                        turn_id,
                        include_pcm=False,
                    )
                    if intake is not None and intake.status == "audio_failed":
                        outcomes.append(
                            _audio_turn_outcome(
                                turn_id,
                                recovery.session_id,
                                intake.status,
                                revision=intake.revision,
                                retryable=True,
                            )
                        )
                if outcomes:
                    await _answer_turn_admission(outcomes)
            expired_claim = frozenset({recovery.claim_token})
            await _end_claims(lambda claim=expired_claim: claim, "expired")
            if reply_clock.lost:
                pass  # its handoff cut off, said as it was let go of
            elif failed_at is not None:
                emit_event(
                    "voice.reply_inference_outage",
                    severity=logging.WARNING,
                    component="voice",
                    operation="synthesis",
                    outcome="failed" if permanent else "retrying",
                    count=len(recovery.client_turn_ids),
                    # How long it waited for the service to answer warm.
                    duration_ms=(now - failed_at) * 1000,
                    owned_failure=True,
                    session_id=recovery.session_id,
                )
            elif lapsed:
                # No deadline of the attempt's was reached: its claim's hold was,
                # with nothing taking it again (`voice.claim_hold_lapsed` says when).
                emit_event(
                    "voice.reply_hold_lapsed",
                    severity=logging.WARNING,
                    component="voice",
                    operation="synthesis",
                    outcome="failed" if permanent else "retrying",
                    count=len(recovery.client_turn_ids),
                    # How long since the attempt last made, or waited on, progress.
                    duration_ms=reply_clock.quiet_s(now) * 1000,
                    owned_failure=True,
                    session_id=recovery.session_id,
                    assistant_turn_ids=(recovery.assistant_turn_id,),
                )
            else:
                emit_event(
                    "voice.reply_artifact_deadline",
                    severity=logging.WARNING,
                    component="voice",
                    operation="synthesis",
                    outcome="failed" if permanent else "retrying",
                    count=len(recovery.client_turn_ids),
                    # How long synthesis ran without delivering audio: a slow batch
                    # reads just past the deadline, a hang reads far past. The wait
                    # it spent queued or held is apart.
                    duration_ms=reply_clock.quiet_s(now) * 1000,
                    waited_total_ms=reply_clock.waited_total_s(now) * 1000,
                    owned_failure=True,
                    session_id=recovery.session_id,
                )
        _voiced(recovery.assistant_turn_id, recovery.claim_token)
        if expired and retires:
            await _retire_the_pipeline()

    async def _claim_on_scheduler[**P, T](
        operation: Callable[P, T], /, *args: P.args, **kwargs: P.kwargs,
    ) -> T:
        """Carry the current departure scope into the claim transaction."""
        with claim_scope.claiming():
            return await run_in_thread(WorkloadClass.REALTIME, operation, *args, **kwargs)

    async def _claim_voice_on_scheduler() -> VoiceReplyRecovery | None:
        """Carry the exact reservation until its committed generation is registered."""
        with claim_scope.claiming() as attempt:
            replies = await run_in_thread(
                WorkloadClass.REALTIME, store.claim_pending_voice_replies,
                session_id, claimant=intake_claimant, excluding=_turns_held_here(),
            )
            if not replies:
                return None
            (recovery,) = replies
            if not await run_in_thread(WorkloadClass.REALTIME, store.voice_reply_claim_is_current, recovery):
                return None
            if not claim_scope.register_voice(
                attempt, recovery.generation, now=time.monotonic(), wall_now=_recovery_wall_time(),
                settle_s=_COMMIT_OUTCOME_WAIT_S,
            ):
                return None
            return recovery

    async def _queue_pending_voice_intakes() -> None:
        """Claim one byte-bounded durable intake batch in session order.

        What can fail (a store read, the opening note) runs after a claim is recorded
        and before any dispatch state moves: a pass that fails part way leaves its
        claims where the next pass starts, so the retry takes them up again.
        """
        nonlocal revoicing_intake_ids, claimed_recognition, reconnect_continuation_owed
        await claim_holds.flush_recovery_progress(store.record_voice_recovery_progress)
        now = time.monotonic()
        for turn_id, until in tuple(decode_redispatch_until.items()):
            if now >= until:
                del decode_redispatch_until[turn_id]
        held, lapsed = _claims_held_now()
        if lapsed:
            # A voice whose hold lapsed ends in the store as at its expiry, counted
            # if it never started: a lapse never recycles it silently (B3).
            settling_claims_until.update(lapsed)
            try:
                for recovery, reply_clock in active_reply_recoveries.copy().values():
                    if (
                        recovery.claim_token in lapsed
                        and recovery.claim_token not in claim_holds.claims()
                    ):
                        await _expire_the_voice(
                            recovery, reply_clock, time.monotonic(), lapsed=True
                        )
                # Read under the lock, so a hold taken again meanwhile keeps its claim.
                await _end_claims(lambda: frozenset(lapsed) - claim_holds.claims(), "hold")
            finally:
                for claim in lapsed:
                    settling_claims_until.pop(claim, None)
        await run_in_thread(
            WorkloadClass.REALTIME, store.renew_voice_intake_claims, held
        )
        # In the same pass, what the store still holds for this pipeline (§2).
        await _end_claims(_lost_here, "reconcile")
        await run_in_thread(
            WorkloadClass.REALTIME,
            store.release_expired_voice_intake_claims,
        )
        repaired = await run_in_thread(
            WorkloadClass.REALTIME,
            store.complete_published_voice_replies,
            session_id,
        )
        if repaired:
            # A legacy split, completed from the store with nothing synthesized.
            emit_event(
                "voice.reply_completed",
                component="voice",
                operation="repair",
                outcome="completed",
                count=len(repaired),
                pc_id=webrtc_connection.pc_id,
                session_id=session_id,
                assistant_turn_ids=repaired,
            )
        now = time.monotonic()
        if isinstance(stt, MultilingualWhisperSTTService):
            stt.expire_fenced_decodes(now)
        recoveries = active_reply_recoveries.copy()
        if _is_departing():
            _renew_frozen_voices(now)
        elif (
            any(not clock.unstarted for _recovery, clock in recoveries.values())
            or foreground_reply_finalizer.reply_in_flight
            or bot_text_relay.reply_in_flight
        ):
            # An attempt under way here, or a reply being written or handed on, is
            # ahead of each voice on its way: they wait for it, and their quiet runs
            # only once nothing is. Their holds are not taken again: one waiting on
            # work that never ends is ended at its hold's lapse (B3).
            _renew_voices_on_their_way()
        expired_recoveries = [
            (recovery, reply_clock)
            for recovery, reply_clock in recoveries.values()
            if (
                reply_clock.expired(
                    now,
                    quiet_limit_s=_VOICE_REPLY_PRESTART_DEADLINE_S
                    if reply_clock.unstarted
                    else _VOICE_REPLY_ARTIFACT_DEADLINE_S,
                )
                and not (
                    reply_clock.on_its_way
                    and (recovery.assistant_turn_id, recovery.claim_token)
                    in stalled_voices
                )
            )
            or (synthesizer_degraded and reply_clock.on_its_way)
        ]
        for recovery, reply_clock in expired_recoveries:
            await _expire_the_voice(recovery, reply_clock, now)
        if _claims_nothing_more():
            return
        if (
            not revoicing_intake_ids
            and not _a_reply_holds_claims()
            and not bot_text_relay.reply_in_flight
        ):
            recovery = await _claim_voice_on_scheduler()
            if recovery is not None:
                if synthesizer_degraded:
                    claim_scope.voice_ended(recovery.generation.execution_id)
                    expired = await run_in_thread(
                        WorkloadClass.REALTIME,
                        store.expire_voice_reply_recovery,
                        recovery.assistant_turn_id,
                        claim_token=recovery.claim_token,
                        permanent=True,
                        retry_delay=0,
                    )
                    if expired:
                        outcomes: list[Frame] = []
                        for turn_id in recovery.client_turn_ids:
                            dispatching_turns.discard(turn_id)
                            _remember_delivered_turn(turn_id)
                            intake = await run_in_thread(
                                WorkloadClass.REALTIME,
                                store.voice_intake,
                                turn_id,
                                include_pcm=False,
                            )
                            if (
                                durable_acceptance_negotiated
                                and intake is not None
                                and intake.status == "audio_failed"
                            ):
                                outcomes.append(
                                    _audio_turn_outcome(
                                        turn_id,
                                        recovery.session_id,
                                        "audio_failed",
                                        revision=intake.revision,
                                        retryable=True,
                                    )
                                )
                        if outcomes:
                            await _answer_turn_admission(outcomes)
                    return
                # Its attempt's clock runs from its start; until then a pending one,
                # renewed by synthesis progress here: queue latency is not failure.
                dispatch_at = time.monotonic()
                ahead = (
                    stt.decode_blocking_ingress(dispatch_at)
                    if isinstance(stt, MultilingualWhisperSTTService)
                    else None
                )
                _voicing(recovery, _ReplyClock.pending(dispatch_at, behind_decode=ahead))
                _claimed(dict.fromkeys(recovery.client_turn_ids, recovery.claim_token))
                for turn_id in recovery.client_turn_ids:
                    dispatching_turns.add(turn_id)
                    # Admitted long ago, wherever: a waiter here sees it terminal.
                    _note_pending_turn_accepted(turn_id)
                revoicing_intake_ids = recovery.client_turn_ids
                await worker.queue_frames(
                    list(_canonical_reply_response_frames(recovery))
                )
                return
        if (
            not revoicing_intake_ids
            and not _a_reply_holds_claims()
            and not bot_text_relay.reply_in_flight
        ):
            if not _still_claimed(claimed_recognition):
                claimed_recognition = None
                recognized = await _claim_on_scheduler(
                    store.claim_recognized_voice_intakes,
                    session_id,
                    claimant=intake_claimant,
                    excluding=_turns_held_here(),
                )
                if recognized:
                    intake = recognized[0]
                    if intake.claim_token is None:
                        raise RuntimeError("recognized voice intake lacks ownership")
                    claimed_recognition = intake
                    _claimed({intake.client_turn_id: intake.claim_token})
                    claim_holds.hold(
                        ("turn", intake.client_turn_id),
                        ((intake.client_turn_id, intake.claim_token),),
                        "recognition",
                        for_s=_RECOGNITION_HOLD_S,
                    )
            if claimed_recognition is not None:
                intake = claimed_recognition
                claim_token = cast(str, intake.claim_token)
                context_frame = await _recognized_recovery_request(intake)
                if context_frame is None:
                    return  # still claimed; the next pass reads again
                recognized_input = context_frame.recognized_input
                assert recognized_input is not None
                if not recovering and len(recognized_input.rebuilt_from) > 1:
                    older = await run_in_thread(
                        WorkloadClass.REALTIME, store.owed_reconnect_reply, session_id,
                        before_turn_id=recognized_input.target.id,
                    )
                    if older is not None:
                        if not reply_obligation_owed and (
                            reply_obligation_task is None or reply_obligation_task.done()
                        ):
                            reconnect_continuation_owed = True
                        return
                claimed_recognition = None
                if not _still_claimed(intake):
                    return  # let go of while its words were read: no longer ours
                dispatching_turns.add(intake.client_turn_id)
                # A recognized turn was admitted when it was stored (§5.3).
                _note_pending_turn_accepted(intake.client_turn_id)
                # The owner's work while its answer is written, as a replayed
                # recording's is: main's arbiter holds housekeeping back for it, a
                # headless job's included (review-613a662 #7).
                attention.the_owner_spoke(intake.client_turn_id)
                context_frame.metadata["therapy.client_turn_ids"] = (
                    intake.client_turn_id,
                )
                context_frame.metadata[_REPLY_GENERATION] = reply_ledger.register(
                    ReplyTarget(claims=((intake.client_turn_id, claim_token),))
                )
                # Its request holds it now.
                claim_holds.let_go(("turn", intake.client_turn_id), claim=claim_token)
                await worker.queue_frames([context_frame])
                _cancel_reply_obligation()
                return
        if not claimed_recordings:
            # A recording behind one this pipeline's open request still holds joins
            # that request's reply (owner decision 2026-12-10).
            behind = {
                turn_id: claim
                for turn_id, claim in reply_ledger.held_by_requests()
                if intake_claims.get(turn_id) == claim
            }
            options: _PendingClaimOptions = {}
            if emotion_readings is not None:
                options["capture_generation"] = True
            if behind:
                options["allow_behind_claims"] = behind
            pending = await _claim_on_scheduler(
                store.claim_pending_voice_intakes,
                session_id,
                claimant=intake_claimant,
                max_bytes=32 * 1024 * 1024,
                excluding=_turns_held_here(),
                **options,
            )
            if any(i.claim_token is None or i.pcm is None for i in pending):
                raise RuntimeError("claimed voice intake lacks work or ownership")
            _claimed({i.client_turn_id: cast(str, i.claim_token) for i in pending})
            for claimed in pending:
                _heard_of(claimed.client_turn_id)
                user_floor.handoff_seen(claimed.client_turn_id)
            for claimed in pending:
                _hold_the_recording(
                    claimed.client_turn_id, cast(str, claimed.claim_token)
                )
            claimed_recordings.extend(pending)
        taken_in = bool(claimed_recordings)
        while claimed_recordings:
            intake = claimed_recordings[0]
            if not _still_claimed(intake):
                # Let go of since it was claimed: no longer this pipeline's.
                claimed_recordings.popleft()
                continue
            assert intake.pcm is not None
            dispatching_turns.add(intake.client_turn_id)
            await _hold_on_the_way("hold_before_decode", (intake.client_turn_id,))
            recovered = HeldTurnBuffer()
            recovered.begin(intake.sample_rate, 0)
            recovered.add_chunk(intake.pcm, 1)
            recovered.note_end_seq(2)
            if (recording := intake.emotion_recording()) is not None:
                for claim, previous in emotion_recordings.copy().items():
                    if not _claim_is_current(previous.client_turn_id, claim):
                        emotion_recordings.pop(claim, None)
                emotion_recordings[recording.claim] = recording
            # Its decode runs under the claim it is released under (C3 R3 follow-through
            # 5 §1): its frames carry it, to every outcome the decode reaches.
            frames = recovered.end(
                intake.client_turn_id,
                provenance="scheduler",
                claim_token=intake.claim_token,
            )
            if not frames:
                outcome = await _fail_accepted_turn(
                    intake.client_turn_id, intake.claim_token
                )
                claimed_recordings.popleft()
                if outcome is not None:
                    await _answer_turn_admission([outcome])
                continue
            claimed_recordings.popleft()
            released_at = time.monotonic()
            # Released into the pipeline: its reply deadline starts, and its hold again.
            _hold_the_recording(intake.client_turn_id, cast(str, intake.claim_token))
            foreground_reply_finalizer.note_turn_started(
                intake.client_turn_id,
                released_at,
            )
            _turns_being_taken_in[intake.client_turn_id] = clock.now()
            attention.the_owner_spoke(intake.client_turn_id)
            _owe_an_answer_for(intake.client_turn_id, intake.claim_token)
            _note_pending_turn_accepted(intake.client_turn_id)
            held = turn_hold.acquire_for_replay(provenance="scheduler")
            await worker.queue_frames([held, *frames])
        if taken_in:
            _cancel_reply_obligation()

    intake_scheduler_wakeup = asyncio.Event()
    voice_intake_settled_wakeup = asyncio.Event()
    held_typed_entries: list[_HeldTypedEntry] = []
    held_typed_deadline: float | None = None
    held_typed_task: asyncio.Task[None] | None = None
    held_typed_dispatch_tasks: set[asyncio.Task[None]] = set()

    async def _clear_waiting_notice(entry: _HeldTypedEntry) -> None:
        if not entry.waiting_sent or entry.waiting_cleared:
            return
        entry.waiting_cleared = True
        with suppress(Exception):
            await answer_display.queue_frame(
                OutputTransportMessageUrgentFrame(
                    message={
                        "type": "turn_waiting",
                        "session_id": session_id,
                        "turn_id": entry.turn_id,
                        "reason": None,
                    }
                )
            )

    def _release_batch_entries(entries: Sequence[_HeldTypedEntry]) -> None:
        any_stored = False
        for entry in entries:
            if entry.queued:
                continue
            if entry.waiting_sent and not entry.waiting_cleared:
                entry.waiting_cleared = True
                with suppress(Exception):
                    pipeline_loop.create_task(
                        answer_display.queue_frame(
                            OutputTransportMessageUrgentFrame(
                                message={
                                    "type": "turn_waiting",
                                    "session_id": session_id,
                                    "turn_id": entry.turn_id,
                                    "reason": None,
                                }
                            )
                        )
                    )
            if typed_turns_coming:
                typed_turns_coming.pop()
                _watch_the_floor()
            entry.dispatch_done.set()
            if entry.row_stored.is_set():
                any_stored = True
        if any_stored:
            _wake_reconnect_continuation()

    def _release_unqueued_held_entries() -> None:
        nonlocal held_typed_deadline
        unqueued = [e for e in held_typed_entries if not e.queued]
        held_typed_entries.clear()
        held_typed_deadline = None
        _release_batch_entries(unqueued)

    async def _absorb_held_typed_for_voice(
        generation: int, min_voice_pseq: int
    ) -> list[_HeldTypedEntry]:
        nonlocal held_typed_deadline
        absorbed: list[_HeldTypedEntry] = []
        absorbed_ids: set[int] = set()
        if held_typed_entries:
            max_pseq = held_typed_entries[-1].pseq
            still_pending = await run_in_thread(
                WorkloadClass.REALTIME,
                store.has_earlier_pending_voice_intakes,
                session_id,
                max_pseq,
            )
            if not still_pending and held_typed_entries:
                batch = list(held_typed_entries)
                held_typed_entries.clear()
                held_typed_deadline = None
                for entry in batch:
                    entry.queued = True
                    await _clear_waiting_notice(entry)
                    if typed_turns_coming:
                        typed_turns_coming.pop()
                    entry.dispatch_done.set()
                    absorbed.append(entry)
                    absorbed_ids.add(entry.turn_id)
                voice_intake_settled_wakeup.set()
        # Also absorb unanswered, unreserved HTTP text turns that arrived while
        # this voice message was transcribing, so HTTP and WebRTC share one reply.
        later_rows = await run_in_thread(
            WorkloadClass.REALTIME,
            store.unanswered_later_text_turns,
            session_id,
            min_voice_pseq,
        )
        if later_rows:
            owned_rows = reply_ledger.owned_user_rows()
            for row in later_rows:
                raw_id = row.get("id")
                raw_text = row.get("text")
                raw_pseq = row.get("presentation_seq")
                if (
                    not isinstance(raw_id, int)
                    or not isinstance(raw_text, str)
                    or raw_id in absorbed_ids
                    or raw_id in owned_rows
                ):
                    continue
                row_pseq = raw_pseq if isinstance(raw_pseq, int) else raw_id
                row_still_pending = await run_in_thread(
                    WorkloadClass.REALTIME,
                    store.has_earlier_pending_voice_intakes,
                    session_id,
                    row_pseq,
                )
                if row_still_pending:
                    continue
                row_lang = str(row.get("language") or reply_language.language)
                absorbed.append(
                    _HeldTypedEntry(
                        turn_id=raw_id,
                        text=raw_text,
                        label=row_lang,
                        reply_lang=row_lang,
                        pseq=row_pseq,
                        accepted_at=time.monotonic(),
                        dispatch_done=threading.Event(),
                        row_stored=threading.Event(),
                        queued=True,
                    )
                )
                absorbed_ids.add(raw_id)
        if not absorbed:
            return []
        absorbed.sort(key=lambda item: (item.pseq, item.turn_id))
        reply_ledger.bind_answers_turn(generation, absorbed[-1].turn_id)
        return absorbed

    async def _cancel_held_typed_tasks() -> None:
        nonlocal held_typed_task
        tasks_to_cancel: list[asyncio.Task[None]] = []
        if held_typed_task is not None and not held_typed_task.done():
            tasks_to_cancel.append(held_typed_task)
        held_typed_task = None
        for task in list(held_typed_dispatch_tasks):
            if not task.done() and task not in tasks_to_cancel:
                tasks_to_cancel.append(task)
        held_typed_dispatch_tasks.clear()
        for task in tasks_to_cancel:
            task.cancel()
        for task in tasks_to_cancel:
            with suppress(asyncio.CancelledError, Exception):
                await task
        _release_unqueued_held_entries()

    start.resources.push_async_callback(_cancel_held_typed_tasks)

    def _wake_foreign_intake_owner(owner_session_id: str, turn_id: str) -> None:
        """Report foreign admission and notify its live owner pipeline.

        The owner may be in another process, which only main can reach.
        """
        if reports is not None:
            reports.intake_foreign(owner_session_id, turn_id)
        emit_event(
            "voice.intake",
            component="voice",
            operation="admit",
            outcome="foreign_owner",
            count=1,
        )
        woken = _wake_voice_intake_owner(owner_session_id)
        emit_event(
            "voice.intake_owner_wakeup",
            component="voice",
            operation="wake_owner",
            outcome="woken" if woken else "no_owner_pipeline",
            count=1,
        )

    async def _recovery_drained() -> bool:
        """A recovery job's end: nothing it claimed or holds is left, nothing is in
        flight, and the store holds nothing a claimer could take up now. The last is main's own question of the session
        (C3), so a job never ends on work main would start it again for."""
        if answer_work_in_flight():
            return False
        claimable = await run_in_thread(
            WorkloadClass.REALTIME, store.session_owes_voice_work, session_id
        )
        return not claimable

    async def _end_within_the_drain_bound() -> None:
        """A recovery job's End, queued once it drained, ends its pipeline within
        `_RECOVERY_END_DRAIN_S`; one a stop holds past that is cancelled instead, and
        said (A4)."""
        try:
            async with asyncio.timeout(_RECOVERY_END_DRAIN_S):
                await worker.wait()
        except TimeoutError:
            emit_event(
                "voice.recovery",
                severity=logging.WARNING,
                component="voice",
                operation="end",
                outcome="escalated",
                duration_ms=_RECOVERY_END_DRAIN_S * 1000,
                owned_failure=True,
                pc_id=webrtc_connection.pc_id,
                session_id=session_id,
            )
            await worker.cancel(reason="recovery_end_stuck")

    #: Whether the scheduler ended as a recovery job's does, drained: any other end of
    #: it is one nothing renews a claim after (Fable P3-1).
    intake_scheduler_drained = False

    async def _run_intake_scheduler() -> None:
        """Continuously recover and dispatch durable work while this worker lives.

        A recovery job's ends once a whole pass leaves it drained: its pipeline then
        ends, as a departure does once its work is done. Nothing else ends it but
        cancellation: a pass that fails is said and tried again (Fable P3-1)."""
        nonlocal intake_scheduler_drained
        retry_delay = 0.1
        while True:
            intake_scheduler_wakeup.clear()
            try:
                await _queue_pending_voice_intakes()
                await _queue_reconnect_continuation()
                if recovering and await _recovery_drained():
                    emit_event(
                        "voice.recovery",
                        component="voice",
                        operation="drained",
                        outcome="success",
                        pc_id=webrtc_connection.pc_id,
                        session_id=session_id,
                    )
                    intake_scheduler_drained = True
                    await worker.queue_frames([EndFrame()])
                    await _end_within_the_drain_bound()
                    return
            except asyncio.CancelledError:
                raise
            except Exception as error:
                # The store's errors are expected and retried; anything else is a
                # defect, said as one, and retried all the same.
                expected = isinstance(error, (OSError, sqlite3.Error))
                emit_event(
                    "voice.intake_scheduler_retry",
                    severity=logging.WARNING if expected else logging.ERROR,
                    component="voice",
                    operation="recover",
                    outcome="retrying",
                    error_type=type(error).__name__,
                    exc=None if expected else error,
                    owned_failure=not expected,
                )
                if recovering and not answer_work_in_flight():
                    await worker.cancel(reason="recovery_has_no_owned_phase")
                    return
                try:
                    await asyncio.wait_for(
                        intake_scheduler_wakeup.wait(), timeout=retry_delay
                    )
                except TimeoutError:
                    pass
                retry_delay = min(retry_delay * 2, 5.0)
                continue
            retry_delay = 0.1
            try:
                await asyncio.wait_for(
                    intake_scheduler_wakeup.wait(),
                    timeout=min(
                        1.0,
                        _VOICE_REPLY_ARTIFACT_DEADLINE_S,
                        _VOICE_REPLY_PRESTART_DEADLINE_S,
                    ),
                )
            except TimeoutError:
                pass

    def _intake_scheduler_ended(task: asyncio.Task[None]) -> None:
        """Say an end of the scheduler that is neither its cancellation nor a recovery
        job's drained end: past it nothing claims or renews here (Fable P3-1)."""
        if task.cancelled():
            return
        error = task.exception()
        if error is None and intake_scheduler_drained:
            return
        emit_event(
            "voice.intake_scheduler_stopped",
            severity=logging.ERROR,
            component="voice",
            operation="run",
            outcome="failed" if error is not None else "ended",
            error_type=None if error is None else type(error).__name__,
            exc=error,
            owned_failure=True,
            pc_id=webrtc_connection.pc_id,
            session_id=session_id,
        )

    @transport.event_handler("on_app_message")
    async def _on_app_message(
        transport_instance: SmallWebRTCTransport,
        message_value: object,
        sender: str,
    ) -> None:
        # The span wraps the dispatch instead of living inside it.
        # Every branch below returns early, so a span opened within one of them
        # would cover only the messages that matched — and the message a reader
        # is chasing, the setting that vanished, is the one that matched none.
        del transport_instance, sender
        with broad_span(
            "voice.data_channel", component="voice", operation="app_message"
        ):
            await _dispatch_app_message(message_value)

    start.resources.callback(transport.remove_event_handler, "on_app_message", _on_app_message)  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]

    def _log_audio_turn_arrival(
        message: Mapping[str, object], operation: str, pcm_bytes: int
    ) -> None:
        """When a turn's `begin`, first chunk and `end` reach the server, with their PCM bytes,
        so a field session shows how fast the client's channel carried it."""
        turn_ref, seq = message.get("turn_id"), message.get("seq")
        if operation == "end" and message.get("posted") is True:
            operation = "posted_end"
        emit_event(
            "voice.audio_turn_arrived",
            component="voice",
            operation=operation,
            outcome="received",
            turn_id=turn_ref if isinstance(turn_ref, str) else None,
            held_bytes=pcm_bytes,
            count=seq if type(seq) is int else None,
        )

    async def _dispatch_app_message(message_value: object) -> None:
        nonlocal crisis_country, durable_acceptance_negotiated, display_receipts_negotiated
        nonlocal active_style, active_style_user_set
        message = _object_mapping(_runtime_value(message_value))
        if message is None:
            _count_app_message("invalid", "rejected")
            return

        # A call whose sign-in is locked finishes what it was saying or
        # answering and takes nothing new: no turn, no replay, no typed text.
        kind = message.get("type")
        admission = peer_admission.current()
        if (
            admission is not None
            and (
                kind in {"client_ready", "user_text", "retry_reply"}
                or (kind == "audio_turn" and message.get("phase") in {"begin", "end"})
            )
            and not await run_in_thread(
                WorkloadClass.REALTIME, admission, webrtc_connection.pc_id
            )
        ):
            if kind == "audio_turn" and message.get("phase") == "end":
                # Begun before the lock: its end answers the refusal below.
                held_turn.refuse("locked")
            else:
                if kind == "audio_turn":
                    held_turn.begin(message.get("rate"), message.get("seq"))
                    held_turn.refuse("locked")
                    _count_app_message("audio_turn", "rejected")
                elif kind == "client_ready":
                    _count_app_message("client_ready", "rejected")
                elif kind == "user_text":
                    _count_app_message("text", "rejected")
                return

        # Client's channel just opened — send the server-truth chat state so
        # a reconnect or page reload renders the resumed transcript.
        if message.get("type") == "client_ready":
            capabilities = message.get("capabilities")
            durable_acceptance_negotiated = (
                isinstance(capabilities, list)
                and "durable_voice_acceptance_v1" in capabilities
            )
            display_receipts_negotiated = (
                isinstance(capabilities, list) and "ordered_reply_receipts_v1" in capabilities
            )
            voice_intakes = await run_in_thread(
                WorkloadClass.REALTIME,
                store.session_voice_intakes,
                session_id,
            )
            state = session_state_message(
                session_id,
                bool(resumed_turns),
                resumed_transcript,
                persona,
                voice_intakes=voice_intakes,
            )
            await worker.queue_frames(
                [OutputTransportMessageUrgentFrame(message=state)]
            )
            interrupted = await run_in_thread(
                WorkloadClass.REALTIME, store.recoverable_answer_display,
                session_id, answer_display.generation,
            )
            if interrupted is not None:
                await worker.queue_frames([answer_display.interrupted_frame(session_id, interrupted)])
            # I already trusted the accepted turn to survive the drop; wait only
            # long enough for a genuinely new turn to supersede its reply.
            _arm_reply_obligation()
            _count_data_channel("session", "replayed")
            _count_app_message("client_ready", "accepted")
            return

        if message.get("type") == "reply_displayed":
            answer_id, token = message.get("answer_id"), message.get("display_token")
            if (
                display_receipts_negotiated and message.get("session_id") == session_id
                and type(answer_id) is int and 0 < answer_id <= 2**63 - 1
                and isinstance(token, str) and len(token) == 32
                and message.get("owner_generation", answer_display.generation) == answer_display.generation
            ):
                await run_in_thread(
                    WorkloadClass.REALTIME, store.acknowledge_answer_display,
                    session_id, answer_id, token, answer_display.generation,
                )
            return

        if message.get("type") == "retry_reply":
            user_turn_id = message.get("user_turn_id")
            failed_turn_id = message.get("failed_turn_id")
            if type(user_turn_id) is not int or type(failed_turn_id) is not int or not (
                0 < user_turn_id <= 2**63 - 1 and 0 < failed_turn_id <= 2**63 - 1
            ):
                _count_app_message("invalid", "rejected")
                return
            opened = await run_in_thread(
                WorkloadClass.REALTIME, store.retry_reconnect_failure,
                session_id, user_turn_id, failed_turn_id,
            )
            if opened:
                _wake_reconnect_continuation()
            await worker.queue_frames([OutputTransportMessageUrgentFrame(message={
                "type": "retry_reply_status", "session_id": session_id,
                "failed_turn_id": failed_turn_id,
                "status": "accepted" if opened else "stale",
            })])
            return

        # The page proved it showed a landing main sent it (C2 §5.4, §7 item 4);
        # main's ledger decides what that spares.
        if message.get("type") == "answer_shown":
            landing_id = message.get("landing_id")
            if (
                isinstance(landing_id, str)
                and 0 < len(landing_id) <= push.MAX_LANDING_ID_CHARS
            ):
                landing_sink.shown(landing_id)
                _count_app_message("answer_shown", "accepted")
            else:
                _count_app_message("answer_shown", "rejected")
            return

        # Hands-free: the owner is speaking, sent beside the recording rather than
        # behind it, renewed while they go on. A reply not yet recorded waits for them.
        if message.get("type") == "user_speaking":
            speaking_turn, speaking_seq = message.get("turn_id"), message.get("seq")
            if (
                not isinstance(speaking_turn, str)
                or not 0 < len(speaking_turn) <= 128
                or not isinstance(speaking_seq, int)
                or isinstance(speaking_seq, bool)
            ):
                _count_app_message("user_speaking", "rejected")
                return
            if message.get("active") is True:
                taken = user_floor.acquire(speaking_turn, speaking_seq)
                if taken:
                    _remember_capture_mode(speaking_turn, "hands_free")
                _count_app_message("user_speaking", "accepted" if taken else "duplicate")
                # A reply still being written waits for them instead (`_keep_the_floor`).
                if (
                    taken
                    and floor_hold.held is None
                    and not foreground_reply_finalizer.reply_in_flight
                    and (barge_in := _a_barge_in(speaking_turn, message.get("client_heard_ms")))
                    is not None
                ):
                    await worker.queue_frames([barge_in])
            else:
                reason = message.get("reason")
                released = user_floor.release(
                    speaking_turn,
                    speaking_seq,
                    reason if reason in ("cancelled", "lifecycle") else "endpoint",
                )
                if reason in ("cancelled", "lifecycle"):
                    barge_ins.forget(speaking_turn)
                _count_app_message("user_speaking", "released" if released else "duplicate")
            _watch_the_floor()
            return

        # Press-and-hold boundary. While held the turn stays open no matter how
        # long the user pauses; release restores normal endpointing so the reply
        # follows as usual. Tap and hands-free never send this.
        if message.get("type") == "turn_hold":
            if message.get("active") is True:
                # Apply now for the open live microphone and queue a matching
                # update in case the press precedes the start frame.
                held = turn_hold.acquire()
                if held is not None:
                    await worker.queue_frames([held])
                _count_app_message("turn_hold", "accepted")
            else:
                turn_hold.release()
                _count_app_message("turn_hold", "released")
            return

        # A held voice turn, captured whole on the client and delivered over the
        # ordered data channel — the live media path drops whatever is spoken
        # before the peer connects, which is exactly when a held turn begins.
        # `begin` opens the buffer, `chunk` fills it, `end` replays it into the
        # pipeline as one turn: endpointing is suppressed before the first sample
        # (so no pause, however long, splits the message) and the release marker
        # in the replayed frames restores it right after the last. Every mode
        # that buffers locally sends these, and withholds its live copy for the
        # turn's duration, so the same words never arrive down both paths.
        if message.get("type") == "audio_turn":
            phase = message.get("phase")
            if phase == "begin":
                _log_audio_turn_arrival(message, "begin", 0)
                names_session = "session_id" in message
                named_session_id = (
                    _canonical_session_id(message.get("session_id"))
                    if names_session
                    else None
                )
                held_turn.begin(
                    message.get("rate"),
                    message.get("seq"),
                    session_id=named_session_id,
                )
                if names_session and named_session_id is None:
                    held_turn.refuse("invalid_session")
                turn_ref = message.get("turn_id")
                a_new_turn = (
                    isinstance(turn_ref, str)
                    and claim_scope.allows(turn_ref)
                    and (named_session_id is None or named_session_id == session_id)
                    and held_turn.refused != "invalid_session"
                    # Not a turn I am already carrying. The client re-sends a
                    # turn it has waited fifteen seconds to hear about, and on a
                    # loaded machine the answer to it is still being written
                    # then — so the copy arrives while its own reply is in
                    # flight and, read as somebody starting to speak, kills it.
                    # The store cannot see that: the turn is answered before it
                    # is stored, so mid-reply it is only in `dispatching_turns`.
                    and turn_ref not in dispatching_turns
                    and not _turn_already_delivered(turn_ref, store=store)
                )
                epoch, onset = message.get("client_session_epoch_id"), message.get("onset_mono_ms")
                if isinstance(turn_ref, str) and a_new_turn and (epoch is not None or onset is not None):
                    from therapy.presentation import record_capture_onset

                    try:
                        if not isinstance(epoch, str) or isinstance(onset, bool) or not isinstance(onset, int | float):
                            raise ValueError("Invalid capture onset")
                        generation = await run_in_thread(
                            WorkloadClass.REALTIME, record_capture_onset,
                            store, session_id, turn_ref, epoch, float(onset),
                        )
                        if generation is not None and generation != answer_display.generation:
                            raise ValueError("Capture belongs to a replaced transcript")
                    except Exception as exc:
                        held_turn.refuse("invalid_session")
                        a_new_turn = False
                        emit_event(
                            "voice.capture_onset_failed", component="voice", operation="capture",
                            outcome="error", error_type=type(exc).__name__,
                        )
                if isinstance(turn_ref, str):
                    _heard_of(turn_ref)
                    mode = message.get("capture_mode")
                    if a_new_turn and mode in ("manual", "hands_free"):
                        _remember_capture_mode(turn_ref, mode)
                if a_new_turn and message.get("live") is not False:
                    assert isinstance(turn_ref, str)
                    if user_floor.turn_id == turn_ref:
                        user_floor.refresh(turn_ref)
                    else:
                        user_floor.acquire(turn_ref, 0)
                    _watch_the_floor()
                # The owner went on before this reply was recorded: it waits, held,
                # its words withdrawn, for the request that answers both (cut off
                # instead, it waited for this very message, which waited for it:
                # both silent until its deadline, and the first answered with its
                # apology).
                held_for_the_floor = False
                if (
                    a_new_turn
                    and message.get("live") is not False
                    and foreground_reply_finalizer.reply_in_flight
                ):
                    parked = await foreground_reply_finalizer.park_for_floor_hold()
                    if parked is not None:
                        _held_for_the_floor(parked)
                        held_for_the_floor = True
                if (
                    a_new_turn
                    and not held_for_the_floor
                    and floor_hold.held is None
                    and (
                        foreground_reply_finalizer.reply_has_words
                        or bot_text_relay.reply_has_words
                        or presence_relay.bot_speaking
                    )
                ):
                    assert isinstance(turn_ref, str)
                    barge_in = (
                        _a_barge_in(turn_ref, None) if message.get("live") is not False else None
                    )
                    if barge_in is not None or turn_ref not in barging_turns:
                        await worker.queue_frames([barge_in or InterruptionFrame()])
                _count_app_message("audio_turn", "accepted")
            elif phase == "chunk":
                pcm = _decode_pcm_chunk(message.get("pcm"))
                if pcm is None:
                    _count_app_message("audio_turn", "rejected")
                else:
                    if message.get("seq") == 1:
                        _log_audio_turn_arrival(message, "first_chunk", len(pcm))
                    if isinstance(chunk_turn := message.get("turn_id"), str):
                        user_floor.refresh(chunk_turn)
                    held_turn.add_chunk(pcm, message.get("seq"))
                    _count_app_message("audio_turn", "queued")
            elif phase == "end":
                released_at = time.monotonic()
                turn_ref = message.get("turn_id")
                client_turn_id = turn_ref if isinstance(turn_ref, str) else None
                if client_turn_id is not None:
                    _heard_of(client_turn_id)
                    receiving_turns.add(client_turn_id)
                    turn_end_received_at.setdefault(client_turn_id, released_at)
                # The closing piece is numbered too, so a chunk lost right
                # before it is still a hole and still refuses the turn.
                held_turn.note_end_seq(message.get("seq"))
                completed_turn = held_turn.detach()
                refused = completed_turn.refused
                raw_pcm = completed_turn.pcm
                _log_audio_turn_arrival(message, "end", len(raw_pcm))
                if client_turn_id is not None:
                    # Its audio is in, or went by HTTP: the floor waits for it to be
                    # stored. A recording with nothing in it gives the floor back.
                    arrived = bool(raw_pcm) or (
                        message.get("posted") is True and refused is None
                    )
                    if user_floor.release(
                        client_turn_id, None, "endpoint" if arrived else "cancelled"
                    ) and raw_pcm:
                        floor_hold.go_on()
                    _watch_the_floor()
                if not raw_pcm:
                    completed_turn.discard()
                    if isinstance(turn_ref, str):
                        await _answer_turn_admission(
                            [
                                _audio_turn_ack(
                                    turn_ref,
                                    status="rejected",
                                    reason=refused or "empty",
                                )
                            ]
                        )
                        receiving_turns.discard(turn_ref)
                    _count_app_message("audio_turn", "rejected")
                    # The same word the client was given, so the counter and
                    # the owner's greyed-out bubble cannot disagree about why.
                    # A posted turn's close is empty because its audio went over HTTP.
                    if not (message.get("posted") is True and refused is None):
                        _count_unanswered_turn(refused or "empty")
                else:
                    if isinstance(turn_ref, str):
                        # The deletion verdict comes before any replay's ACK.
                        if await run_in_thread(
                            WorkloadClass.REALTIME,
                            store.session_deleted,
                            completed_turn.session_id or session_id,
                        ):
                            completed_turn.discard()
                            await _answer_turn_admission(
                                [
                                    _audio_turn_ack(
                                        turn_ref,
                                        status="retryable",
                                        reason="conversation_deleted",
                                    )
                                ]
                            )
                            receiving_turns.discard(turn_ref)
                            _count_app_message("audio_turn", "rejected")
                            return
                        existing_intake = await run_in_thread(
                            WorkloadClass.REALTIME,
                            store.voice_intake,
                            turn_ref,
                        )
                        if existing_intake is not None:
                            foreign_owner = existing_intake.session_id != session_id
                            if (
                                existing_intake.sample_rate != _HELD_TURN_RATE
                                or existing_intake.sha256
                                != hashlib.sha256(raw_pcm).hexdigest()
                            ):
                                receiving_turns.discard(turn_ref)
                                raise ValueError(
                                    "client_turn_id conflicts with accepted audio"
                                )
                            await run_in_thread(
                                WorkloadClass.REALTIME,
                                _repair_delivered_turn_observation,
                                turn_ref,
                            )
                            confirmations: list[Frame] = []
                            if not durable_acceptance_negotiated:
                                if existing_intake.state == "completed":
                                    confirmations.append(_audio_turn_ack(turn_ref))
                                elif existing_intake.status == "audio_failed":
                                    confirmations.append(_audio_turn_ack(turn_ref))
                                elif existing_intake.state == "unheard":
                                    confirmations.append(
                                        _audio_turn_ack(
                                            turn_ref,
                                            status="rejected",
                                            reason="unheard",
                                        )
                                    )
                                elif existing_intake.state == "failed":
                                    confirmations.append(_audio_turn_ack(turn_ref))
                            else:
                                confirmations.append(
                                    _durable_audio_ack(
                                        turn_ref,
                                        existing_intake.session_id,
                                    )
                                )
                                if existing_intake.status in {
                                    "unheard",
                                    "failed",
                                    "audio_failed",
                                }:
                                    confirmations.append(
                                        _audio_turn_outcome(
                                            turn_ref,
                                            existing_intake.session_id,
                                            cast(
                                                Literal[
                                                    "unheard", "failed", "audio_failed"
                                                ],
                                                existing_intake.status,
                                            ),
                                            revision=existing_intake.revision,
                                            retryable=bool(existing_intake.pcm)
                                            and existing_intake.status != "unheard",
                                        )
                                    )
                            if existing_intake.state not in {
                                "completed",
                                "unheard",
                                "failed",
                            }:
                                if foreign_owner:
                                    _wake_foreign_intake_owner(
                                        existing_intake.session_id, turn_ref
                                    )
                                elif claim_scope.allows(turn_ref):
                                    dispatching_turns.add(turn_ref)
                                    intake_scheduler_wakeup.set()
                            receiving_turns.discard(turn_ref)
                            completed_turn.discard()
                            if confirmations:
                                # A resend's ACK is U's ACK too: while it is held,
                                # no copy of U is acknowledged either (C3 Part 2).
                                resend_cancelled: asyncio.CancelledError | None = None
                                try:
                                    await _hold_at_intake(
                                        "hold_before_intake_ack",
                                        turn_ref,
                                        existing_intake.session_id,
                                    )
                                except asyncio.CancelledError as exc:
                                    # Stored is owed its ACK whatever ends this.
                                    resend_cancelled = exc
                                await _answer_turn_admission(confirmations)
                                if resend_cancelled is not None:
                                    raise resend_cancelled
                            _count_app_message("audio_turn", "duplicate")
                            return
                        if await _replay_of_a_stored_turn(turn_ref):
                            # Compatibility for turns stored before raw-audio
                            # intake existed. Their recognized row remains the
                            # durable dedupe authority and keeps the legacy ACK.
                            confirmation = _confirm_persisted_turn(turn_ref)
                            assert confirmation is not None
                            await _answer_turn_admission([confirmation])
                            receiving_turns.discard(turn_ref)
                            completed_turn.discard()
                            _count_app_message("audio_turn", "accepted")
                            return
                        if _turn_was_already_refused(turn_ref):
                            # The client is re-sending a turn this server already
                            # settled as refused — listened to all the way through
                            # (no_words) or given up on after a quiet stretch
                            # (no_progress). It is no longer in `dispatching_turns`
                            # (the refusal cleared that) and was never stored, so
                            # without this memo the resend would look like a fresh
                            # turn, replay it a second time, and file the same
                            # words twice. Reconfirm the refusal and let the client
                            # let go, exactly as the first refusal did.
                            await _answer_turn_admission(
                                [
                                    _audio_turn_ack(
                                        turn_ref,
                                        status="rejected",
                                        reason="unheard",
                                    )
                                ]
                            )
                            receiving_turns.discard(turn_ref)
                            completed_turn.discard()
                            _count_app_message("audio_turn", "rejected")
                            return
                        if (
                            not durable_acceptance_negotiated
                            and completed_turn.session_id in {None, session_id}
                        ):
                            if not claim_scope.allows(turn_ref):
                                receiving_turns.discard(turn_ref)
                                completed_turn.discard()
                                return  # The client still holds its unacknowledged audio.
                            # Old clients do not understand post-acceptance
                            # outcomes, so retain the pre-v1 contract: keep their
                            # PCM until recognized text or a terminal rejection.
                            if turn_ref in dispatching_turns:
                                receiving_turns.discard(turn_ref)
                                completed_turn.discard()
                                _count_app_message("audio_turn", "duplicate")
                                return
                            dispatching_turns.add(turn_ref)
                            receiving_turns.discard(turn_ref)
                            foreground_reply_finalizer.note_turn_started(
                                turn_ref, released_at
                            )
                            _turns_being_taken_in[turn_ref] = clock.now()
                            attention.the_owner_spoke(turn_ref)
                            _owe_an_answer_for(turn_ref)
                            _cancel_reply_obligation()
                            frames = completed_turn.end(client_turn_id)
                            held = turn_hold.acquire_for_replay()
                            await worker.queue_frames([held, *frames])
                            _count_app_message("audio_turn", "queued")
                            return
                        completed_turn.discard()
                        intake_session_id = completed_turn.session_id or session_id
                        await _hold_at_intake(
                            "hold_before_voice_intake", turn_ref, intake_session_id
                        )
                        accept_task = intake_acceptance_tasks.get(turn_ref)
                        owns_acceptance = accept_task is None
                        audio_identity = (
                            len(raw_pcm),
                            hashlib.sha256(raw_pcm).hexdigest(),
                        )
                        if accept_task is None:
                            accept_task = asyncio.create_task(
                                run_in_thread(
                                    WorkloadClass.REALTIME,
                                    _accept_complete_audio_turn,
                                    turn_ref,
                                    raw_pcm,
                                    intake_session_id,
                                ),
                                name="voice-turn-accept-intake",
                            )
                            # Register before the first await. A concurrent end
                            # joins this durable admission instead of entering
                            # the transaction a second time.
                            intake_acceptance_tasks[turn_ref] = accept_task
                            intake_acceptance_audio[turn_ref] = audio_identity
                            accept_task.add_done_callback(
                                lambda done, turn_id=turn_ref: (
                                    _forget_intake_acceptance(turn_id, done)
                                )
                            )
                        elif intake_acceptance_audio.get(turn_ref) != audio_identity:
                            receiving_turns.discard(turn_ref)
                            raise ValueError(
                                "client_turn_id conflicts with in-flight accepted audio"
                            )
                        cancellation: asyncio.CancelledError | None = None
                        try:
                            while True:
                                try:
                                    intake = await asyncio.shield(accept_task)
                                    break
                                except asyncio.CancelledError as exc:
                                    if accept_task.cancelled():
                                        raise
                                    if cancellation is None:
                                        cancellation = exc
                        except VoiceIntakeCapacityError:
                            await _answer_turn_admission(
                                [
                                    _audio_turn_ack(
                                        turn_ref,
                                        status="retryable",
                                        reason="storage_full",
                                    )
                                ]
                            )
                            receiving_turns.discard(turn_ref)
                            _count_app_message("audio_turn", "rejected")
                            return
                        except SessionDeletedError:
                            # Refused, not dropped: the page keeps the recording.
                            await _answer_turn_admission(
                                [
                                    _audio_turn_ack(
                                        turn_ref,
                                        status="retryable",
                                        reason="conversation_deleted",
                                    )
                                ]
                            )
                            receiving_turns.discard(turn_ref)
                            _count_app_message("audio_turn", "rejected")
                            return
                        except (OSError, sqlite3.Error):
                            await _answer_turn_admission(
                                [
                                    _audio_turn_ack(
                                        turn_ref,
                                        status="retryable",
                                        reason="storage_unavailable",
                                    )
                                ]
                            )
                            receiving_turns.discard(turn_ref)
                            _count_app_message("audio_turn", "rejected")
                            return
                        if intake is None:
                            receiving_turns.discard(turn_ref)
                            return
                        try:
                            await _hold_at_intake(
                                "hold_before_intake_ack", turn_ref, intake.session_id
                            )
                        except asyncio.CancelledError as exc:
                            # Stored is owed its ACK whatever ends this (as above).
                            if cancellation is None:
                                cancellation = exc
                        foreign_owner = intake.session_id != session_id
                        if foreign_owner:
                            _wake_foreign_intake_owner(intake.session_id, turn_ref)
                        elif claim_scope.allows(turn_ref):
                            # Responsibility is visible to detach before the ACK
                            # is exposed. The durable row is the scheduler source
                            # of truth; this membership protects this worker.
                            dispatching_turns.add(turn_ref)
                            intake_scheduler_wakeup.set()
                        receiving_turns.discard(turn_ref)
                        await _answer_turn_admission(
                            [_durable_audio_ack(turn_ref, intake.session_id)]
                        )
                        if cancellation is not None:
                            raise cancellation
                        if not owns_acceptance:
                            _count_app_message("audio_turn", "duplicate")
                            return
                        if foreign_owner:
                            _count_app_message("audio_turn", "queued")
                            return
                        _count_app_message("audio_turn", "queued")
                        return
                    if not claim_scope.allows(client_turn_id):
                        completed_turn.discard()
                        return
                    _cancel_reply_obligation()
                    # Legacy clients are still replayed directly. Durable
                    # clients are dispatched only by the scheduler above.
                    frames = completed_turn.end(client_turn_id)
                    held = turn_hold.acquire_for_replay()
                    await worker.queue_frames([held, *frames])
                    _count_app_message("audio_turn", "queued")
            else:
                _count_app_message("audio_turn", "rejected")
            return

        if kind == "crisis_country" and "country" in message:
            reported = message["country"]
            country = crisis_location_code(reported)
            if (reported is None or country is not None) and country != crisis_country:
                crisis_country = country
                context.set_messages([
                    {
                        "role": "system",
                        "content": build_system_prompt(
                            persona, style=active_style, crisis_country=country
                        ),
                    },
                    *context.get_messages()[1:],
                ])
            return

        # Sent after the page's PUT succeeded. The store is the truth; the
        # payload only says when to look, so a stale or repeated one is a no-op.
        if kind == "voice_timing":
            await _sync_voice_timing()
            return

        if kind == "conversation_style":
            stored_style, stored_user_set = await run_in_thread(
                WorkloadClass.REALTIME, store.get_conversation_style_state
            )
            if (stored_style, stored_user_set) != (active_style, active_style_user_set):
                active_style, active_style_user_set = stored_style, stored_user_set
                context.set_messages([
                    {
                        "role": "system",
                        "content": build_system_prompt(
                            persona, style=active_style, crisis_country=crisis_country
                        ),
                    },
                    *context.get_messages()[1:],
                ])
                await worker.queue_frames([
                    LLMMessagesAppendFrame(messages=[{
                        "role": "system",
                        "content": style_switch_note(active_style, turn_relay.language),
                    }])
                ])
            _count_app_message("conversation_style", "accepted")
            return

        # Speaker override from the client: true/false, or null for auto.
        if message.get("type") == "voice_replies":
            enabled = message.get("enabled")
            speak = modality.set_override(
                enabled if isinstance(enabled, bool) else None
            )
            await worker.queue_frames([LLMConfigureOutputFrame(skip_tts=not speak)])
            _count_app_message("voice_reply", "accepted")
            return

        # Reply-language pin from the client: es/en/pt, or null for auto.
        # Re-sent on every connect from persisted client state.
        if message.get("type") == "reply_language":
            code = message.get("language")
            try:
                reply = reply_language.set_pin(code if isinstance(code, str) else None)
            except ValueError:
                emit_event(
                    "voice.reply_language_unsupported",
                    severity=logging.WARNING,
                    component="voice",
                    operation="reply_language",
                    outcome="rejected",
                )
                _count_app_message("reply_language", "rejected")
                return
            # Auto asserts nothing on replay; only a pin anchors (the effect
            # helper carries the reasoning). Otherwise the fresh-connect auto
            # default (en) primes the model to English before the user speaks.
            voice_language, note = reply_language_override_effect(
                code if isinstance(code, str) else None, reply, turn_relay.language
            )
            frames: list[Frame] = []
            if voice_language:
                turn_relay.note_language(voice_language)
                frames.append(tts_settings_for(voice_language, persona))
            if note:
                frames.append(
                    LLMMessagesAppendFrame(
                        messages=[{"role": "system", "content": note}]
                    )
                )
            if frames:
                await worker.queue_frames(frames)
            _count_app_message("reply_language", "accepted")
            return

        # Typed turn from the data channel — same conversation, text modality.
        if message.get("type") != "user_text":
            _count_app_message("unknown", "rejected")
            return
        if not claim_scope.allows(None):
            return
        text = str(message.get("text", "")).strip()
        if not text:
            _count_app_message("text", "rejected")
            return
        # Typed words end any hold on the floor; their request takes a held reply over.
        user_floor.let_go()
        # No audio to detect from: lingua's word-level majority picks the reply
        # language (es/en/pt); label_language names the turn honestly for the
        # shown/stored tag (German stays "de", not forced onto Portuguese).
        language = dominant_language(text, current=stt.current_language)
        label = label_language(text, fallback=language)
        reply = reply_language.note_phrase(text)
        nonlocal held_typed_deadline, held_typed_task
        frames: list[Frame] = []
        if reply != turn_relay.language:
            frames.append(tts_settings_for(reply, persona))
            note = language_switch_note(reply)
        elif reply_language.pinned and language != reply:
            note = language_pin_note(reply)
        elif reply_language.drifted(reply):
            note = language_switch_note(reply)
        else:
            # Per-turn anchor, mirroring TurnRelay (small-model drift).
            note = reply_language_reminder(reply)
        frames.append(
            LLMMessagesAppendFrame(messages=[{"role": "system", "content": note}])
        )
        stt.current_language = language
        turn_relay.note_language(reply)
        typed_dispatch_done = threading.Event()
        typed_row_stored = threading.Event()
        typed_request_queued = False
        typed_hold_owned = False
        typed_turns_coming.append(time.monotonic() + _RECOGNITION_HOLD_S)

        async def _queue_typed_batch(
            batch: Sequence[_HeldTypedEntry],
            base_frames: list[Frame],
            *,
            voice_still_transcribing: bool,
        ) -> None:
            primary = batch[-1]
            turn_memory = await refresh_memory(primary.text, require_stored_session=True)
            # Re-verify after slow recall that a completing voice boundary did not
            # already absorb and answer/own these turns.
            async with user_turn_assembler._boundaries:  # pyright: ignore[reportPrivateUsage]
                owned_rows = reply_ledger.owned_user_rows()
                remaining_batch: list[_HeldTypedEntry] = []
                for item in batch:
                    if item.turn_id in owned_rows:
                        continue
                    owed = await run_in_thread(
                        WorkloadClass.REALTIME,
                        store.owed_reconnect_reply,
                        session_id,
                        turn_id=item.turn_id,
                    )
                    if owed is not None:
                        remaining_batch.append(item)
                if not remaining_batch:
                    return
                primary = remaining_batch[-1]
                batch_epoch = max(
                    context.max_assistant_row() + 1,
                    min(item.turn_id for item in remaining_batch),
                )
                batch_frames: list[Frame] = list(base_frames)
                batch_frames.append(
                    LLMMessagesTransformFrame(
                        transform=lambda messages: _replace_pipecat_context(
                            messages, turn_memory
                        ),
                        run_llm=False,
                    )
                )
                speak = modality.note_turn(TEXT)
                if speak:
                    batch_frames.append(
                        LLMMessagesAppendFrame(
                            messages=[
                                {
                                    "role": "system",
                                    "content": plain_text_reply_note(primary.reply_lang),
                                }
                            ]
                        )
                    )
                batch_frames.append(LLMConfigureOutputFrame(skip_tts=not speak))
                for item in remaining_batch:
                    item_order = (batch_epoch, 0, item.pseq, item.turn_id)
                    batch_frames.append(
                        _StoredTypedMessage(
                            messages=[{"role": "user", "content": item.text}],
                            run_llm=False,
                            row_id=item.turn_id,
                            order_key=item_order,
                        )
                    )
                primary_order = (batch_epoch, 0, primary.pseq, primary.turn_id)
                typed_request = LLMContextFrame(context=context)
                typed_request.metadata[_ANSWERED_TURN] = primary.turn_id
                typed_request.metadata[_ANSWERED_TURN_ORDER] = primary_order
                if len(remaining_batch) > 1:
                    typed_request.metadata[_TYPED_COVERED_TURNS] = tuple(
                        item.turn_id for item in remaining_batch[:-1]
                    )
                if voice_still_transcribing:
                    typed_request.metadata[_VOICE_STILL_TRANSCRIBING] = True
                typed_request.metadata[_TYPED_REQUEST] = True
                typed_request.metadata[_REPLY_CAPTURE_MODE] = "text"
                batch_frames.append(typed_request)
                if voice_still_transcribing:
                    for frame in batch_frames:
                        await turn_relay.queue_frame(frame)
                else:
                    await worker.queue_frames(batch_frames)

        async def _run_held_typed_batch() -> None:
            nonlocal held_typed_deadline, held_typed_task
            voice_still_transcribing = False
            owned_batch: list[_HeldTypedEntry] = []
            current = asyncio.current_task()
            try:
                while held_typed_entries:
                    voice_intake_settled_wakeup.clear()
                    max_pseq = held_typed_entries[-1].pseq
                    still_waiting = await run_in_thread(
                        WorkloadClass.REALTIME,
                        store.has_earlier_pending_voice_intakes,
                        session_id,
                        max_pseq,
                    )
                    if not held_typed_entries:
                        return
                    if not still_waiting:
                        # Serialize with any in-flight voice boundary in UserTurnAssembler
                        # so V1 absorbs the held batch cleanly into one combined reply.
                        async with user_turn_assembler._boundaries:  # pyright: ignore[reportPrivateUsage]
                            if not held_typed_entries:
                                return
                        voice_still_transcribing = False
                        break
                    deadline = held_typed_deadline
                    remaining = 0.0 if deadline is None else deadline - time.monotonic()
                    if remaining <= 0:
                        voice_still_transcribing = True
                        break
                    with suppress(TimeoutError):
                        await asyncio.wait_for(
                            voice_intake_settled_wakeup.wait(),
                            timeout=min(0.05, remaining),
                        )
                if not held_typed_entries:
                    return
                owned_batch = list(held_typed_entries)
                held_typed_entries.clear()
                held_typed_deadline = None
                # Release timer ownership BEFORE slow recall/dispatch so any newer
                # typed arrival starts its own independent hold/batch task.
                if held_typed_task is current:
                    held_typed_task = None
                primary = owned_batch[-1]
                lang_note = reply_language_reminder(primary.reply_lang)
                await _queue_typed_batch(
                    owned_batch,
                    [LLMMessagesAppendFrame(messages=[{"role": "system", "content": lang_note}])],
                    voice_still_transcribing=voice_still_transcribing,
                )
                for entry in owned_batch:
                    entry.queued = True
                    await _clear_waiting_notice(entry)
                    entry.dispatch_done.set()
            finally:
                if held_typed_task is current:
                    held_typed_task = None
                if current is not None:
                    held_typed_dispatch_tasks.discard(current)
                # Own ONLY entries popped into `owned_batch`; never discard newer
                # entries that arrived in `held_typed_entries` during dispatch.
                if owned_batch:
                    _release_batch_entries(owned_batch)

        try:
            typed_turn_id = await run_in_thread(
                WorkloadClass.REALTIME,
                record_user_text,
                text,
                label,
                typed_dispatch_done,
                typed_row_stored,
            )
            accepted_at = time.monotonic()
            # Echo through presence_relay so PresenceRelay witnesses the typed
            # turn ("thinking" -> "listening") without head-of-line blocking on STT.
            echo_frame = OutputTransportMessageUrgentFrame(
                message={
                    "type": "transcript",
                    "role": "user",
                    "modality": "text",
                    "row_id": typed_turn_id,
                    "language": label,
                    "text": text,
                }
            )
            await presence_relay.queue_frame(echo_frame)
            typed_pseq = await run_in_thread(
                WorkloadClass.REALTIME,
                store.turn_presentation_seq,
                session_id,
                typed_turn_id,
            )
            if typed_pseq is not None and (
                held_typed_entries
                or await run_in_thread(
                    WorkloadClass.REALTIME,
                    store.has_earlier_pending_voice_intakes,
                    session_id,
                    typed_pseq,
                )
            ):
                entry = _HeldTypedEntry(
                    turn_id=typed_turn_id,
                    text=text,
                    label=label,
                    reply_lang=reply,
                    pseq=typed_pseq,
                    accepted_at=accepted_at,
                    dispatch_done=typed_dispatch_done,
                    row_stored=typed_row_stored,
                )
                held_typed_entries.append(entry)
                if held_typed_deadline is None:
                    held_typed_deadline = accepted_at + _TYPED_VOICE_HOLD_DEADLINE_S
                typed_turns_coming[-1] = max(
                    typed_turns_coming[-1], held_typed_deadline + _RECOGNITION_HOLD_S
                )
                await answer_display.queue_frame(
                    OutputTransportMessageUrgentFrame(
                        message={
                            "type": "turn_waiting",
                            "session_id": session_id,
                            "turn_id": typed_turn_id,
                            "reason": "voice_transcribing",
                        }
                    )
                )
                entry.waiting_sent = True
                if held_typed_task is None or held_typed_task.done():
                    task = asyncio.create_task(
                        _run_held_typed_batch(),
                        name=f"therapy-typed-voice-hold-{typed_turn_id}",
                    )
                    held_typed_task = task
                    held_typed_dispatch_tasks.add(task)
                typed_hold_owned = True
                # Persist observation off the hold budget so slow inbox writes never stretch the 8s cap.
                await run_in_thread(
                    WorkloadClass.REALTIME,
                    user_model.add_observation,
                    text,
                    session_id=session_id,
                    language=label,
                )
            else:
                await run_in_thread(
                    WorkloadClass.REALTIME,
                    user_model.add_observation,
                    text,
                    session_id=session_id,
                    language=label,
                )
                single_entry = _HeldTypedEntry(
                    turn_id=typed_turn_id,
                    text=text,
                    label=label,
                    reply_lang=reply,
                    pseq=typed_pseq if typed_pseq is not None else typed_turn_id,
                    accepted_at=accepted_at,
                    dispatch_done=typed_dispatch_done,
                    row_stored=typed_row_stored,
                )
                await _queue_typed_batch(
                    [single_entry], frames, voice_still_transcribing=False
                )
                typed_request_queued = True
        finally:
            if not typed_hold_owned:
                if not typed_request_queued and typed_turns_coming:
                    typed_turns_coming.pop()
                    _watch_the_floor()
                typed_dispatch_done.set()
                if not typed_request_queued and typed_row_stored.is_set():
                    _wake_reconnect_continuation()
        _count_data_channel("transcript", "queued")
        _count_app_message("text", "queued")

    _ = _on_app_message

    def schedule_finalize() -> None:
        """Ask for this session's closing, at most once.

        A normal disconnect reaches both call sites (the event handler, then the
        runner's finally), and a second ask would be a second closing of one session.
        """
        if start.settled or not start.may_start_finalization:
            return
        # The machine is about to be asked for four generations, and the owner
        # opening another conversation is the likeliest next thing to happen.
        # Noted here rather than inside the work because the settling is counted
        # from the conversation ending, not from whenever the job gets its turn.
        attention.the_conversation_ended()
        start.ask_for_closing(_close_after_the_grace)

    async def finish_the_answer_the_owner_left_behind() -> None:
        nonlocal owner_left_waits_active
        """Let an answer already in flight finish, now that nobody is listening.

        The owner backgrounding the app closes the peer, and that used to close
        the pipeline with it: `on_client_disconnected` cancelled the worker, the
        cancel is pipecat's immediate abort rather than a drain, and the model
        call writing their answer died mid-sentence. Nothing was left to notify
        anyone about, which is why background push had nothing to carry.

        So the answer is allowed to finish first. The wait is bounded, it only
        happens when there is genuinely something in flight, and it ends on the
        archiver saying the answer is durable — text released and audio stored —
        rather than on a timer that hopes it is.

        The push is main's to decide (C2 §5.4): the departure is reported to the
        landing sink, which pushes an answer that lands while this waits, or,
        when nothing was in flight, one that landed just before.
        """
        # The model finishing is not the answer finishing: its voice is made and
        # stored after the words, so the archiver's pending reply counts too.
        # Checked before the recent-landing backstop, which would otherwise push
        # an earlier answer and let this one be torn down unfinished.
        if not answer_work_in_flight():
            # Nothing to wait for: a peer that closed while its answer landed
            # gets that landing pushed by the sink's recent-landing backstop.
            landing_sink.departing(landing_slot, quiet=True)
            landing_sink.departed(landing_slot)
            return
        landing_sink.departing(landing_slot, quiet=False)
        owner_left_waits_active += 1
        try:
            emit_event(
                "voice.answer_detached",
                component="voice",
                operation="disconnect",
                outcome="started",
                pc_id=webrtc_connection.pc_id,
                session_id=session_id,
            )
            waited_from = time.monotonic()
            try:
                while answer_work_in_flight():
                    await asyncio.sleep(_ABANDONED_ANSWER_POLL_S)
            except asyncio.CancelledError:
                # Named question: this wait ended once without reaching either of
                # its own two exits, which can only mean the task carrying it was
                # cancelled from outside. Whoever does that outranks this wait
                # entirely -- saving the answer is impossible while something above
                # is tearing the pipeline down -- so it has to be visible, and the
                # cancellation still propagates untouched.
                emit_event(
                    "voice.answer_detached",
                    component="voice",
                    operation="disconnect",
                    outcome="cancelled",
                    duration_ms=(time.monotonic() - waited_from) * 1000,
                    pc_id=webrtc_connection.pc_id,
                    session_id=session_id,
                )
                raise
            emit_event(
                "voice.answer_detached",
                component="voice",
                operation="disconnect",
                outcome="timeout" if departure_phases.expired(time.monotonic()) else "success",
                duration_ms=(time.monotonic() - waited_from) * 1000,
                pc_id=webrtc_connection.pc_id,
                session_id=session_id,
            )
        finally:
            owner_left_waits_active -= 1
            landing_sink.departed(landing_slot)

    # Shared detach-deliver hook for the explicit hidden-page owner-left signal
    # (runtime.disconnect calls it), so an answer that was in flight or just
    # finished reaches the owner by push even when the peer physically closes
    # far too late to be the trigger. It is the SAME departure the client
    # peer-close handler below reports. Both can be waiting on the same answer
    # when it lands, so the hook claims the departure before its first await.
    async def _complete_owner_left_delivery() -> None:
        await finish_the_answer_the_owner_left_behind()
        # Notification cleanup owns a separate commit allowance, never answer ownership.
        try:
            async with asyncio.timeout(_COMMIT_OUTCOME_WAIT_S):
                await landing_sink.settled(landing_slot)
        except TimeoutError:
            logger.warning("voice departure notification settlement exhausted")

    async def _deliver_owner_left() -> None:
        nonlocal owner_left_delivery_task
        # Nobody is speaking to it now: a reply held for the floor goes ahead.
        user_floor.let_go()
        _watch_the_floor()
        if not owner_left_delivery_suppressed and (
            owner_left_delivery_task is None or owner_left_delivery_task.done()
        ):
            freeze_departure_work(webrtc_connection)
            owner_left_delivery_task = asyncio.create_task(
                _complete_owner_left_delivery(),
                name=f"voice-owner-left-delivery-{session_id[:8]}",
            )
        if owner_left_delivery_task is None:
            return
        await asyncio.shield(owner_left_delivery_task)

    def _mark_owner_returned() -> asyncio.Task[None] | None:
        nonlocal owner_left_delivery_suppressed
        # A usable replacement suppresses only the old pipeline's departure.
        owner_left_delivery_suppressed = True
        if owner_left_delivery_task is not None and not owner_left_delivery_task.done():
            owner_left_delivery_task.cancel()
            return owner_left_delivery_task
        return None

    def _resume_owner() -> asyncio.Task[None] | None:
        nonlocal owner_left_delivery_suppressed, owner_left_delivery_task
        prior_delivery = owner_left_delivery_task
        if prior_delivery is not None and not prior_delivery.done():
            prior_delivery.cancel()
        owner_left_delivery_suppressed = False
        owner_left_delivery_task = None
        claim_scope.resume()
        return prior_delivery

    register_owner_left_deliver(webrtc_connection, _deliver_owner_left)
    register_owner_returned(
        webrtc_connection, _mark_owner_returned, resume=_resume_owner
    )

    @transport.event_handler("on_client_disconnected")
    async def _on_client_disconnected(
        transport_instance: SmallWebRTCTransport,
        connection: SmallWebRTCConnection,
    ) -> None:
        del transport_instance
        pc_id = connection.pc_id
        # pipecat forwards EVERY aiortc connectionState through this event, and a
        # transient "disconnected" (an ICE consent hiccup) used to run the whole
        # owner-left body — answer detach, finalize, worker cancel — which is the
        # churn that starves concurrent negotiates past the 500ms answer budget
        # (gate m41, instance B). Terminal states run unchanged; a transient gets
        # one bounded re-check before anything expensive happens.
        state = getattr(getattr(connection, "pc", None), "connectionState", None)
        if state == "disconnected":
            emit_event(
                "voice.owner_left",
                component="voice",
                operation="disconnect",
                outcome="deferred_disconnected",
                pc_id=pc_id,
            )
            await asyncio.sleep(_TRANSIENT_OWNER_LEFT_GRACE_S)
            state = getattr(getattr(connection, "pc", None), "connectionState", None)
            if state in ("failed", "closed"):
                # The terminal firing owns the work; running it here too would
                # double the guarded machinery below.
                return
            if state not in ("disconnected", None):
                emit_event(
                    "voice.owner_left",
                    component="voice",
                    operation="disconnect",
                    outcome="transient_recovered",
                    pc_id=pc_id,
                )
                return
        # Entry marker, independent of whether anything gets pushed: separates
        # "handler never ran (peer never closed)" from "ran but the in-flight
        # predicate found nothing to push", which `voice.answer_detached` cannot
        # (it is emitted only past the in-flight guard).
        emit_event(
            "voice.owner_left",
            component="voice",
            operation="disconnect",
            outcome="client_closed_peer",
            pc_id=pc_id,
        )
        if await soft_owner_left_peer_closed(connection):
            emit_event(
                "voice.owner_left",
                component="voice",
                operation="disconnect",
                outcome="deferred_to_departure",
                pc_id=pc_id,
            )
            return
        if pipeline_departure_is_owned(connection):
            emit_event(
                "voice.owner_left",
                component="voice",
                operation="disconnect",
                outcome="deferred_to_departure",
                pc_id=pc_id,
            )
            return
        # Before anything else, and before finalization in particular: finalizing
        # summarizes and closes the session, and doing that around a model still
        # writing into it would race the answer this exists to save.
        await _cancel_held_typed_tasks()
        await _deliver_owner_left()
        schedule_finalize()
        # Do not cancel the worker while an owner-left detach wait is still in
        # progress (a count is shared with `finish_the_answer_...`'s own body):
        # the hidden-page POST path is letting the in-flight answer finish and
        # will call `_stop_pipeline` after its wait. Cancelling here then would
        # abort that answer (the archiver takes the CancelFrame branch and never
        # bumps `answers_finished`), turning its wait into `timeout`. A plain
        # peer-close with no owner detach has the count back at 0 by this point
        # and is cancelled exactly as before.
        if owner_left_waits_active == 0:
            await worker.cancel()

    _ = _on_client_disconnected
    start.resources.callback(transport.remove_event_handler, "on_client_disconnected", _on_client_disconnected)  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]

    runner = WorkerRunner(handle_sigint=False)
    runner_task: asyncio.Task[None] | None = None
    intake_scheduler_task: asyncio.Task[None] | None = None
    try:
        _register_voice_intake_scheduler(session_id, owner, intake_scheduler_wakeup)
        await runner.add_workers(worker)
        # The build has succeeded: this pipeline takes the session from whichever
        # one held it when told to, and claims no turn before it has (C2 §6.2, R1).
        # A recovery job never takes it: it only finishes what the store holds.
        if not recovering:
            await _take_the_session_when_told(
                start, store, current_promotion() or Promotion.at_once()
            )
        if headless_recovery is not None:
            headless_recovery.watch_recovery(
                _headless_recovery_phase, fenced_claim=_durable_headless_fence,
            )
        intake_scheduler_task = asyncio.create_task(
            _run_intake_scheduler(), name=f"voice-intake-scheduler-{session_id}"
        )
        intake_scheduler_task.add_done_callback(_intake_scheduler_ended)
        intake_scheduler_wakeup.set()
        runner_task = asyncio.create_task(
            runner.run(), name=f"therapy-pipeline-runner-{session_id[:8]}"
        )
        await asyncio.shield(runner_task)
    finally:
        try:
            if runner_task is not None and not runner_task.done():
                # The runner's setup starts workers before it handles cancellation.
                await worker.cancel()
                while not runner_task.done():
                    with suppress(asyncio.CancelledError):
                        await asyncio.shield(runner_task)
        finally:
            runner_task = None
        await start.commit_landed()
        begin_pipeline_teardown()
        await opening_memory.close()
        _unregister_voice_intake_scheduler(session_id, owner)
        # A start that failed first leaves the session to whoever holds it, and
        # closes it only when nobody does (C2 §6.2, §6.3).
        finalizes = start.decide()
        if intake_scheduler_task is not None:
            intake_scheduler_task.cancel()
            # Its end, whatever it was, is said by `_intake_scheduler_ended`.
            with suppress(asyncio.CancelledError, Exception):
                await intake_scheduler_task
        await foreground_reply_finalizer.close()
        # Belt to the relay's own brace: a pipeline preempted by a new
        # connection is dropped without being told, and a hold left standing
        # would keep the tidying off the model until it timed itself out.
        presence_relay.release_floor()
        reply_obligation_owed = False
        if reply_obligation_task is not None and not reply_obligation_task.done():
            reply_obligation_task.cancel()
        if reply_obligation_task is not None:
            try:
                await reply_obligation_task
            except asyncio.CancelledError:
                pass
        # The same trap, one turn deeper: each held turn arms a standalone
        # backstop that counts quiet until it speaks for a turn nobody worked
        # on. It is per-connection but outlives the peer, and this pipeline's
        # audio is being discarded around us — so an orphan left running would,
        # seconds on, refuse a turn whose pipeline is gone, an apology nothing
        # can deliver. The client is holding its copy and resends on reconnect;
        # cancelling here is the only honest end for these.
        pending_answers = [*turn_answer_deadlines, *service_recovery_waits]
        for pending_answer in pending_answers:
            if not pending_answer.done():
                pending_answer.cancel()
        for pending_answer in pending_answers:
            try:
                await pending_answer
            except asyncio.CancelledError:
                pass
        if active_decode_releases:
            await asyncio.gather(*active_decode_releases, return_exceptions=True)
        # Every reply let go of is released before the claims are, as a whole.
        if reply_releases:
            await asyncio.gather(*reply_releases, return_exceptions=True)
        reply_ledger.let_go_of_all()
        if writes_permitted():
            # With main gone the claims stay as they are: its next boot recovers them.
            await run_in_thread(
                WorkloadClass.REALTIME,
                store.release_voice_intake_claims,
                intake_claimant,
            )
        # The lease is per-connection, but its expiry task outlives the peer
        # unless cancelled — a preempted pipeline would leave it pending.
        turn_hold.close()
        # A preempted pipeline (new connection cancelled this one) never sees
        # on_client_disconnected — its session must still close and summarize.
        if finalizes:
            schedule_finalize()
