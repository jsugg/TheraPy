"""FastAPI backend: WebRTC signaling + PWA static serving."""

import asyncio
import inspect
import json
import logging
import math
import os
import re
import secrets
import shutil
import signal
import sqlite3
import sys
import tempfile
import threading
import uuid
from collections.abc import (
    AsyncGenerator,
    Awaitable,
    Callable,
    Collection,
    Generator,
    Mapping,
    Sequence,
)
from concurrent.futures import ThreadPoolExecutor
from contextlib import (
    AbstractContextManager,
    asynccontextmanager,
    contextmanager,
    suppress,
)
from contextvars import ContextVar, copy_context
from dataclasses import dataclass
from datetime import UTC, date, datetime
from functools import lru_cache, partial, wraps
from hashlib import sha256
from pathlib import Path
from tempfile import SpooledTemporaryFile
from types import FrameType
from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    Final,
    Literal,
    Never,
    Protocol,
    cast,
    runtime_checkable,
)

from therapy.control_format import check_compatibility, supported_memory_version
from therapy.knowledge.schema import TombstoneKeyUnavailable

if TYPE_CHECKING:
    from starlette.types import ASGIApp, ExceptionHandler, Message, Receive, Scope, Send

    from therapy.acceptance import AcceptanceAgent
    from therapy.data import DataPartialRestore, DataSovereignty
    from therapy.dialogue.outreach import ProactivityScheduler, ProactivityService
    from therapy.dialogue.text_turn import TextTurnResult, TextTurnService
    from therapy.inference.supervisor import (
        ExternalInferenceObserver,
        InferenceSupervisor,
    )
    from therapy.knowledge.insight import InsightService
    from therapy.knowledge.research import ResearchKB
    from therapy.knowledge.user_model import UserModel
    from therapy.memory.store import RecoveryPlacement, VoiceIntakeRecord
    from therapy.observability.audio_quality import ArchiveQualityService
    from therapy.observability.capture import CaptureRuntime
    from therapy.observability.gc_pauses import HeapFreeze
    from therapy.perception.ser_supervisor import SerSupervisor
    from therapy.voice.live_scribe import WatcherHandle as LiveScribeWatcher
    from therapy.voice.protocol import SessionStateMessage
    from therapy.voice.push import Landing
    from therapy.voice.streaming_stt import WatcherHandle as StreamingSttWatcher
    from therapy.voice.workers.boot_record import DataDirOwnership
    from therapy.voice.workers.finalization import FinalizerHome
    from therapy.voice.workers.supervisor import WorkerPoolHealth, WorkerPoolSupervisor

import anyio.from_thread
from fastapi import (
    Body,
    Depends,
    FastAPI,
    File,
    Form,
    Header,
    HTTPException,
    Query,
    Request,
    UploadFile,
    WebSocket,
)
from fastapi.params import Depends as DependParam
from fastapi.responses import (
    FileResponse,
    JSONResponse,
    PlainTextResponse,
    Response,
)
from fastapi.routing import APIRoute
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, StrictFloat
from starlette import formparsers
from starlette.background import BackgroundTask
from starlette.datastructures import Headers, MutableHeaders
from starlette.datastructures import UploadFile as StarletteUploadFile
from starlette.formparsers import MultiPartException, MultiPartParser
from starlette.requests import ClientDisconnect
from starlette.routing import BaseRoute, Mount
from starlette.types import Scope

from therapy import __version__
from therapy.accounts.catalog import (
    Catalog,
    catalog_for,
    default_data_dir,
    member_accounts,
)
from therapy.accounts.middleware import SESSION_COOKIE, AccountMiddleware
from therapy.accounts.policy import extension_route_for, register_extension_route_policy
from therapy.accounts.routes import (
    accounts_on,
    on_disable,
    on_enable,
    sign_in_with_password,
)
from therapy.accounts.routes import router as accounts_router
from therapy.accounts.scope import (
    acting_for,
    auth_required,
    current_account,
    current_data_dir,
    forget_root,
    per_account,
    voice_data_dir,
)
from therapy.dialogue.policy import (
    CRISIS_COUNTRIES,
    NUNAVUT_CRISIS_LOCATION,
    CrisisConfigurationError,
    crisis_contacts,
    crisis_country_code,
    crisis_location_code,
    crisis_location_for_timezone,
    request_crisis_country,
    select_crisis_resources,
)
from therapy.dialogue.profile import birthday_week
from therapy.dialogue.styles import CONVERSATION_STYLES
from therapy.extensions import (
    ExtensionAsset,
    ExtensionPushType,
    ExtensionRouteDescriptor,
    MemorySearchSetting,
    ReadingComfort,
    VoiceTiming,
    get_extensions,
    install_extensions,
    load_extensions,
    run_extensions,
    safety_action_turns,
    tts_route_resolvers,
    worker_policies,
)
from therapy.inference_routing import canonical_account_id, chat_provider
from therapy.lifecycle import (
    account_erase_operation,
    begin_operation,
    complete_operation,
    lifecycle_enabled,
    pending_account_erases,
    suppress_lifecycle_notification,
)
from therapy.memory import MemoryStore
from therapy.memory.search import Snippet, normalize_query
from therapy.memory.store import (
    AnswerMembershipConflict,
    RowDict,
    StaleTranscriptGenerationError,
    resume_window_secs,
)
from therapy.observability.model import (
    HTTP_ROUTE_MANIFEST,
    RoutePolicy,
    register_route_manifest,
)
from therapy.presentation import (
    PresentationReceiptBody,
    record_capture_onset,
    submit_presentation_receipt,
)
from therapy.server import (
    E2E_WITNESS_HEADER,
    browser_headers,
    e2e_http_witness,
    lifecycle_fault,
    limits,
    report_e2e_warm_budgets,
    report_e2e_warm_phase,
    stall_fault,
)
from therapy.server.data_marker import (
    DataVolumeRefused,
    confined_data_path,
    confined_sqlite_path,
    require_data_marker,
)
from therapy.server.freeze import DestructiveFreeze, FreezeToken
from therapy.server.offer_snapshot import OfferSnapshotReader
from therapy.server.schemas import (
    PUSH_LIFECYCLE_OUTCOMES,
    AcceptanceAgentTurn,
    AcceptanceOutreachRun,
    BoundaryRequest,
    ClientTelemetryBatch,
    ClientTelemetryEvent,
    ConversationStylePut,
    CrisisCountryPatch,
    DeleteAccountRequest,
    DeleteAllRequest,
    GraphEdgePatch,
    GraphNodePatch,
    GraphVersion,
    InsightSnoozeRequest,
    MemoryTranslation,
    ObservationReview,
    ProactivityChannelPatch,
    ProfilePatch,
    PushSubscriptionRequest,
    PushTestRequest,
    RenameSessionRequest,
    ResearchBlockCorrection,
    SetPinRequest,
    TimezoneReport,
    TopicSuppressionRequest,
    TurnDisplayReceipt,
    TurnRequest,
    VoiceSegmentFinalizeRequest,
)
from therapy.server.shell_manifest import (
    MANIFEST_HEADER,
    ShellAsset,
    ShellManifest,
    ShellManifestArchive,
    build_shell_manifest,
    split_shell_alias,
)
from therapy.server.supervision import (
    SUPERVISION,
    QuiescenceSnapshot,
    ResidencySnapshot,
    env_external_inference,
    env_lock_fd,
    env_worker_budget,
)
from therapy.speech import scribe
from therapy.speech.providers import provider_from_environment, tts_speed_supported
from therapy.voice import live_scribe, peer_admission, stream_ingest, streaming_stt
from therapy.voice.contracts import (
    MAX_OFFER_CLIENT_ID_CHARS,
    OFFER_CLIENT_ID_PATTERN,
    ConnectionConflict,
    EphemeralSession,
    InvalidCandidate,
    InvalidOffer,
    OfferOrderingToken,
    PageRef,
    SessionTarget,
    VoiceFull,
    VoiceUnavailable,
    VoiceWarming,
    WebRTCIceCandidate,
    WebRTCOffer,
)
from therapy.voice.fence import DEFAULT_ACCOUNT_ID
from therapy.voice.offer_timing import OFFER_TRACE_HEADER, offer_trace, stamp_offer
from therapy.voice.ports import (
    EvictsAccounts,
    ForgetsSessions,
    NamesPeerSessions,
    ReenablesAccounts,
    ReportsHosts,
    ReportsLanes,
    ReportsReach,
    ReportsSessions,
    ReportsSlots,
    VoiceGateway,
)
from therapy.voice.protocol import SESSION_STATE_LIMIT, session_state_message

STATIC_DIR = Path(__file__).parent / "static"
MAX_OFFER_BODY_BYTES = 256 * 1024
#: One candidate line and two small identifiers. Generous by a wide margin, and
#: still nothing like the offer's — this endpoint takes one candidate at a time.
MAX_CANDIDATE_BODY_BYTES = 4 * 1024
MAX_CLIENT_TELEMETRY_BYTES = 16 * 1024
_TURN_CHECK_PATH = "/api/voice/turn-complete"
#: A hands-free pause's Smart Turn check: at most the model's 8 s of 16 kHz PCM16.
_TURN_CHECK_MAX_BYTES = 8 * 16_000 * 2
_TURN_CHECK_MULAW = "audio/pcmu"
#: Any other `/api` body. The widest schema-valid one (a research block
#: correction) is under a quarter of this.
MAX_API_BODY_BYTES = 1024 * 1024

_voice_gateway: VoiceGateway | None = None
#: Held while the gateway is built, so it is built once whoever asks.
_voice_gateway_built = threading.Lock()
#: Held only around publishing/clearing `_voice_gateway` and entering its hosting lock
#: (never around SQLite or gateway construction).
_voice_gateway_publish_lock = threading.RLock()
#: This main's hold on its data directory, from startup to the end (R31).
_data_dir_ownership: "DataDirOwnership | None" = None

#: Whether the models the voice path needs have been read into memory yet:
#: "warming" from startup until the warm-up finishes, then "ready" — or
#: "unavailable" when one of them could not be read at all.
#:
#: This is descriptive; a failed model does not turn readiness into a liveness failure.
_model_warmth = "warming"

#: Whether every prewarm has *finished* (succeeded or failed) rather than the
#: process still being mid-warm and wedging the event loop. Readiness here means
#: "the warm-up ran to completion", never "the warm-up succeeded": a failed
#: prewarm must still flip this True so the gate can never wedge the server.
_prewarm_done = False
#: Unexpected failure left the startup prerequisites unverified (possibly mid-gateway).
_prewarm_task_failed = False
_voice_recycle_failed = False
_voice_reload_reason: str | None = None
_WORKER_RELOAD_RETRY_S = 1.0
_WORKER_RELOAD_MAX_PAUSE_S = 30.0

_inference_supervisor: "InferenceSupervisor | ExternalInferenceObserver | None" = None
_ser_supervisor: "SerSupervisor | None" = None
_inference_warm = False
_inference_readiness_active = False
_local_models_warm = False
_smart_turn_warmed = False
_worker_pool: "WorkerPoolSupervisor | None" = None


@dataclass
class _ServingHandles:
    """Active per-serving handles controlled by lifespan and external supervision."""

    app: FastAPI | None = None
    drain: "_DeploymentDrain | None" = None
    capture_runtime: "CaptureRuntime | None" = None
    archive_quality: "ArchiveQualityService | None" = None
    retiring_archive: "ArchiveQualityService | None" = None
    scheduler: "ProactivityScheduler | None" = None
    scheduler_task: asyncio.Task[None] | None = None
    catch_up_task: asyncio.Task[list[str]] | None = None
    erase_recovery_task: asyncio.Task[None] | None = None
    detach_streaming_stt: "StreamingSttWatcher | None" = None
    detach_live_scribe: "LiveScribeWatcher | None" = None

    def archive_closing(self) -> bool:
        if self.retiring_archive is not None and self.retiring_archive.is_stopped:
            self.retiring_archive = None
        return self.retiring_archive is not None


_serving_handles: _ServingHandles | None = None
#: Every worker this boot spawned, by pid and start time, for the next boot (C2 §3).
_WORKER_RECORD: Final = "voice-workers.json"
#: The conversation workers as their pool last reported them, for readiness:
#: "starting" until the pool exists and says otherwise.
_worker_health: "WorkerPoolHealth" = "starting"
#: Set the moment shutdown begins, from a signal or from the lifespan: after
#: that no supervised child is started or replaced, whatever ends the current one.
_children_stopping = False
#: Held during restore apply or delete-all (C2 LD19).
_destructive_freeze = DestructiveFreeze()
_restore_upload_slot = DestructiveFreeze()
#: Offers let in past the freeze and not yet answered: each is a conversation
#: starting, which a destructive operation must see (C2 §6.1).
_offers_being_admitted = 0
#: Restores and delete-alls whose work is running, for shutdown to wait out.
_destructive_operations: set[asyncio.Future[object]] = set()
_member_erase_operations: dict[str, asyncio.Future[object]] = {}
_recovering_erase: str | None = None
#: How long shutdown waits for one: a full restore, with room to spare.
_DESTRUCTIVE_DRAIN_S = 120.0
#: An offer let in holds destructive operations off while its body arrives; the
#: browser gives up on the whole POST at ten seconds.
_OFFER_BODY_DEADLINE_S = 10.0
#: A restore upload that stops arriving this long is refused, freeing the freeze.
_RESTORE_IDLE_DEADLINE_S = 30.0
#: The largest snapshot a restore accepts.
_RESTORE_MAX_BYTES = 720 * 1024 * 1024
#: Room for the multipart framing around it, when counting the bytes arriving.
_MULTIPART_FRAMING_BYTES = 64 * 1024
#: Any other `/api` body that stops arriving this long is refused, freeing its
#: spool and its in-flight slot.
_BODY_IDLE_DEADLINE_S = 30.0
_MAX_RESEARCH_UPLOADS = 2
_RESEARCH_UPLOAD_PATH = "/api/research/ingest"
_RESTORE_UPLOAD_PATH = "/api/data/restore"
_OFFER_PATH = "/api/offer"
_CLIENT_TELEMETRY_PATH = "/api/telemetry/client"
_VOICE_TURN_ROUTE = "/api/sessions/{session_id}/voice-turns/{turn_id}"
_VOICE_TURN_PATH = re.compile(r"/api/sessions/[^/]+/voice-turns/[^/]+")
_VOICE_SEGMENT_UPLOAD_PATH = re.compile(r"/api/sessions/[^/]+/voice-segments/[^/]+/[0-9]+")
#: Ten minutes of audio over a slow phone uplink.
_VOICE_TURN_DEADLINE_S = 600.0
_UPLOAD_DEADLINE_SETTINGS = {
    _RESEARCH_UPLOAD_PATH: ("THERAPY_RESEARCH_UPLOAD_DEADLINE_S", 900.0),
    _RESTORE_UPLOAD_PATH: ("THERAPY_RESTORE_UPLOAD_DEADLINE_S", 24_000.0),
}
_expensive_limits: limits.Limits | None = None
_upload_deadlines = {
    path: default for path, (_, default) in _UPLOAD_DEADLINE_SETTINGS.items()
}


def _settled_model_warmth(*, supervised: bool = True) -> str:
    """The models line once the local warm-up has finished.

    Ready only while the local models, the inference service and every
    conversation worker are warm. Workers still coming up for the first time
    are still warming, not a failure; whatever has failed or gone cold since is
    unavailable. `supervised` is false only for a server that never started
    the inference service, which then has no workers either.
    """
    if not _local_models_warm:
        return "unavailable"
    if not supervised:
        return "ready"
    supervisor = _inference_supervisor
    if not _inference_warm or (supervisor is not None and not supervisor.models_ready):
        return "unavailable"
    if _worker_health == "ready":
        return "ready"
    return "warming" if _worker_health == "starting" else "unavailable"


def _inference_state_changed(warm: bool) -> None:
    """Reflect child health in readiness without blocking its supervisor."""
    global _inference_warm, _model_warmth
    _inference_warm = warm
    pipeline = sys.modules.get("therapy.integrations.pipecat.pipeline")
    set_tts_warm = (
        getattr(pipeline, "set_remote_tts_warm", None) if pipeline is not None else None
    )
    if set_tts_warm is not None:
        cast("Callable[[bool], None]", set_tts_warm)(warm)
    if _inference_readiness_active:
        _model_warmth = _settled_model_warmth()


def _workers_line() -> str:
    """The pool's word on its workers, unless main cannot reach one it calls warm.

    A warm worker nobody can reach must not pass for ready (C2 R24): it serves no one,
    as a pool that cannot serve does not.
    """
    gateway = _voice_gateway
    if isinstance(gateway, ReportsReach) and gateway.unreachable_workers():
        return "unavailable"
    return _worker_health


def _workers_state_changed(state: "WorkerPoolHealth") -> None:
    """Reflect the workers' current incarnations in readiness."""
    global _worker_health, _model_warmth
    _worker_health = state
    if _inference_readiness_active:
        _model_warmth = _settled_model_warmth()


def _begin_child_shutdown() -> None:
    """Let no supervised child be started again; safe from a signal handler.

    Shutdown signals reach the children too (a whole-tree TERM is how the test
    harness stops a server), and a supervisor that has not yet been told sees
    only a child that died, which it replaces within a tenth of a second.
    """
    global _children_stopping
    _children_stopping = True
    pool = _worker_pool
    if pool is not None:
        pool.begin_stopping()
    supervisor = _inference_supervisor
    if supervisor is not None:
        supervisor.begin_stopping()
    if _ser_supervisor is not None:
        _ser_supervisor.begin_stopping()


def _nothing_to_restore() -> None:
    return None


def _stop_children_on_exit_signals() -> Callable[[], None]:
    """Chain SIGTERM and SIGINT so shutdown is begun before anyone else hears of it.

    The handlers being chained are the server's (uvicorn's), installed before
    the lifespan starts; they still run, after `_begin_child_shutdown`. Returns
    the undo. Signals reach only the main thread, so elsewhere — an in-process
    test client — this does nothing and the lifespan's own shutdown begins it.
    """
    if threading.current_thread() is not threading.main_thread():
        return _nothing_to_restore
    exit_signals = (signal.SIGTERM, signal.SIGINT)
    chained = {signum: signal.getsignal(signum) for signum in exit_signals}

    def begin_then_chain(signum: int, frame: FrameType | None) -> None:
        _begin_child_shutdown()
        previous = chained.get(signal.Signals(signum))
        if callable(previous):
            previous(signum, frame)
        elif previous == signal.SIG_DFL:
            signal.signal(signum, signal.SIG_DFL)
            signal.raise_signal(signum)

    for signum in exit_signals:
        signal.signal(signum, begin_then_chain)

    def restore() -> None:
        for signum, previous in chained.items():
            if signal.getsignal(signum) is begin_then_chain and previous is not None:
                signal.signal(signum, previous)

    return restore


async def _run_the_worker_pool(
    pool_factory: Callable[[], "WorkerPoolSupervisor"],
) -> None:
    """Start the conversation workers once the inference service, if any, is warm.

    After it, because each worker's warm-up ends with a `hello` to it. Test
    mode starts no inference service and its workers ask none (C2 §6.4), so
    there they start at once. Never once shutdown has begun. A pool that cannot
    be built or dies is reported, and read as unavailable, but never ends
    anything else: this task's failure must not cut the lifespan's shutdown
    short.
    """
    global _worker_pool
    from therapy.observability.logging import emit_event

    supervisor = _inference_supervisor
    if supervisor is not None:
        await supervisor.wait_warm()
    if _children_stopping:
        return
    try:
        pool = _worker_pool = pool_factory()
        if os.getenv("THERAPY_E2E_WARM_PROGRESS") == "1":
            report_e2e_warm_phase(f"worker pool {pool.boot_id}")
        # Again, now that a shutdown signal would find the pool: one that came
        # while it was being built found nothing to tell.
        if _children_stopping:
            pool.begin_stopping()
        _attach_the_workers()
        await pool.run()
    except Exception as exc:
        emit_event(
            "worker.pool",
            severity=logging.ERROR,
            component="worker",
            operation="supervision",
            outcome="error",
            error_type=type(exc).__name__,
        )
        _workers_state_changed("unavailable")


def _attach_the_workers() -> None:
    """Whichever of the pool and the gateway comes second joins them (R19)."""
    from therapy.voice.workers.supervisor import IncarnationObserver

    gateway = _voice_gateway
    pool = _worker_pool
    if pool is not None and isinstance(gateway, IncarnationObserver):
        pool.observe(gateway)


def _start_the_worker_pool() -> "asyncio.Task[None] | None":
    """Start the worker pool's task; none, loudly, when its settings are invalid.

    An invalid setting degrades the readiness line rather than refusing to
    start: offers are told `warming` until the setting is fixed.
    """
    global _worker_health
    from therapy.observability.logging import emit_event
    from therapy.voice.workers.settings import WorkerPoolSettings
    from therapy.voice.workers.supervisor import WorkerPoolSupervisor

    try:
        settings = WorkerPoolSettings.from_env()
    except ValueError as exc:
        emit_event(
            "worker.configuration",
            severity=logging.ERROR,
            component="worker",
            operation="startup",
            outcome="error",
            error_type=type(exc).__name__,
        )
        _worker_health = "unavailable"
        return None
    # Beside the data it serves, so the next boot of this server finds it (C2 §3),
    # and only while this main owns that data: failing closed, it records nothing.
    ownership = _data_dir_ownership
    record_path = None if ownership is None else _worker_record_path()
    pool_type: type[WorkerPoolSupervisor] = WorkerPoolSupervisor
    if os.getenv("THERAPY_E2E_WARM_PROGRESS") == "1":

        class _ObservedPool(WorkerPoolSupervisor):
            """Stamp the slot's actual transition, not a later readiness poll."""

            _first_ready: set[int] | None = None

            def _slot_changed(self, warm: bool) -> None:
                super()._slot_changed(warm)
                if not warm:
                    return
                if self._first_ready is None:
                    self._first_ready = set()
                for worker in self.workers:
                    if (
                        worker.assignable
                        and worker.pid is not None
                        and worker.index not in self._first_ready
                    ):
                        self._first_ready.add(worker.index)
                        report_e2e_warm_phase(f"slot ready {worker.index} {worker.pid}")

        pool_type = _ObservedPool
    return asyncio.create_task(
        _run_the_worker_pool(
            lambda: pool_type(
                worker_count=settings.worker_count,
                state_changed=_workers_state_changed,
                liveness=settings.liveness,
                warm_timeout_s=settings.warm_timeout_s,
                record_path=record_path,
                ownership=ownership,
                boot_id=SUPERVISION.boot_id,
                skip_earlier_cleanup=SUPERVISION.boot_id is not None,
                active_slot_limit=env_worker_budget(),
                slot_released=SUPERVISION.on_slot_released,
            )
        ),
        name="therapy-worker-pool",
    )


def _worker_record_path() -> Path:
    return Path(os.environ.get("THERAPY_DATA_DIR", "data")) / _WORKER_RECORD


def _own_the_data_dir() -> None:
    """Take this main's data directory before anything else can touch it (R31).

    Raises `RecordHeldElsewhere` if another running main holds it: two mains on one
    data directory would recover, finalize and signal each other's work, so startup
    stops here. A lock that cannot be opened or taken leaves `_data_dir_ownership`
    None: this main runs on, but records and signals no worker.
    """
    global _data_dir_ownership
    from therapy.voice.workers.boot_record import DataDirOwnership, ownership_lock

    lock_path = ownership_lock(_worker_record_path())
    inherited = env_lock_fd()
    if inherited is not None:
        _data_dir_ownership = DataDirOwnership.adopt_inherited_fd(
            inherited,
            lock_path,
            on_adopted=SUPERVISION.on_lock_adopted,
        )
        return
    _data_dir_ownership = DataDirOwnership.take(lock_path)
    if _data_dir_ownership is not None and SUPERVISION.on_lock_adopted is not None:
        _data_dir_ownership.set_on_adopted(SUPERVISION.on_lock_adopted)


def _let_go_of_the_data_dir() -> None:
    global _data_dir_ownership
    ownership, _data_dir_ownership = _data_dir_ownership, None
    if ownership is not None:
        ownership.release()


def _build_the_outbound_tls_context() -> None:
    """Build the TLS context every LLM call of main reads, off the loop (R27a).

    Main summarizes on its loop: housekeeping catch-up and a T14 fallback both
    do; built here, no call of theirs parses the CA bundle there.
    """
    from therapy.observability.telemetry import outbound_tls_context

    outbound_tls_context()


def _warm_the_replies() -> None:
    """Wake the reply model, off the loop: only main does, for every worker."""
    from therapy.dialogue.reply_warmth import wake_the_reply_model

    wake_the_reply_model()


def _configured_workers() -> int:
    """The pool's size; an invalid setting starts no pool, so this reads one lane."""
    from therapy.voice.workers.settings import voice_worker_count

    try:
        return voice_worker_count()
    except ValueError:
        return 1


def _construct_the_voice_gateway() -> None:
    """Build the process-wide voice gateway, off the loop, exactly once.

    From the moment it exists the server can answer an offer, if only with
    `warming`: workers attach to it as they warm, so nothing here waits for them
    (C2 R19). It imports none of the voice stack, which no longer runs here. Timed,
    because it takes a durable lease epoch (G6), and a short duration here rules
    the offer path's oldest suspect out.

    Idempotent, so the two startup paths can both ask without coordinating, and
    once only even when two ask at once: a second caller waits for the first build.
    """
    with _voice_gateway_built:
        _build_the_voice_gateway()


def _build_the_voice_gateway() -> None:
    global _voice_gateway

    if _voice_gateway is not None:
        return

    from therapy.memory.finalizer import FinalizesHere, reconnect_grace_secs
    from therapy.memory.lease import LeaseClock
    from therapy.observability import clock
    from therapy.observability.logging import emit_event
    from therapy.voice.push import PushLedger, install_answer_ledger
    from therapy.voice.workers.dispatcher import WorkerDispatcher

    started = clock.now()
    # Main sends every answer push (C2 LD17); conversations only report landings.
    ledger = PushLedger(
        _notify_answer_ready,
        before_send=_hold_before_push_send,
        notify_member=_notify_member_answer_ready,
    )
    install_answer_ledger(ledger)
    store = _store()
    standby = SUPERVISION.standby
    leases = LeaseClock(1) if standby else LeaseClock(store.next_boot_epoch())
    gateway = WorkerDispatcher(
        worker_count=_configured_workers(),
        leases=leases,
        ledger=ledger,
        resume_grace_s=reconnect_grace_secs(),
        release_claims=store.release_voice_intake_claims_with_ids,
        owes_work=store.voice_recovery_placement,
        owing_sessions=store.sessions_owing_voice_work,
        observe_work=store.voice_recovery_placements,
        eligible_publications=store.push_eligible_replies,
        close_attempts=_close_a_dead_workers_attempts,
        finalizer=FinalizesHere(
            store,
            _owners_model,
            is_hosted=partial(_account_hosts, DEFAULT_ACCOUNT_ID),
            test_mode=os.environ.get("THERAPY_TEST_MODE") == "1",
        ),
        member_release_claims=_member_release_claims,
        member_owes_work=_member_owes_work,
        member_finalizer=_member_finalizer,
        standby=standby,
        on_foreground_change=SUPERVISION.on_foreground_change,
    )
    if SUPERVISION.on_residency_change is not None:
        gateway.set_on_residency_change(SUPERVISION.on_residency_change)
    with _voice_gateway_publish_lock:
        _voice_gateway = gateway
    built_in = clock.measure(started)
    if built_in is None:
        clock.record_clock_refusal()
    emit_event(
        "voice.gateway_built",
        component="voice",
        operation="startup",
        outcome="success",
        duration_ms=None if built_in is None else round(built_in * 1000, 1),
    )


def _owners_model() -> "UserModel":
    """The owner's user model, whichever account the caller's context holds."""
    with acting_for(DEFAULT_ACCOUNT_ID, None):
        return _model()


@contextmanager
def _acting_for_voice(account_id: str) -> Generator[None]:
    """An invited account's own services, as voice knows it; never the owner's."""
    with acting_for(account_id, voice_data_dir(account_id)):
        yield


def _member_release_claims(account_id: str, claimant: str) -> tuple[str, ...]:
    try:
        with _acting_for_voice(account_id):
            return _store().release_voice_intake_claims_with_ids(claimant)
    except KeyError:
        return ()


def _member_owes_work(
    account_id: str, session_id: str
) -> "Collection[str] | RecoveryPlacement":
    try:
        with _acting_for_voice(account_id):
            return _store().voice_recovery_placement(session_id)
    except KeyError:
        return ()


def _member_finalizer(account_id: str) -> "FinalizerHome":
    from therapy.memory.finalizer import FinalizesHere

    with _acting_for_voice(account_id):
        store, model = _store(), _model()
    return FinalizesHere(
        store,
        lambda: model,
        is_hosted=partial(_account_hosts, account_id),
        test_mode=os.environ.get("THERAPY_TEST_MODE") == "1",
    )


@runtime_checkable
class _GuardsHosting(Protocol):
    def hosting_lock(self) -> AbstractContextManager[object]: ...


@contextmanager
def _account_hosting_lock() -> Generator[None]:
    """Serialize off-loop deferral decisions with gateway slot registration."""
    with _voice_gateway_publish_lock:
        gateway = _voice_gateway
        if isinstance(gateway, _GuardsHosting):
            with gateway.hosting_lock():
                yield
            return
        yield


class _AccountHostsLookup:
    """Hosting predicate exposing the active voice gateway's serialization guard."""

    def __call__(self, account_id: str, session_id: str) -> bool:
        gateway = _voice_gateway
        return isinstance(gateway, ReportsSlots) and gateway.hosts_session(
            account_id, session_id
        )

    def hosting_lock(self) -> AbstractContextManager[None]:
        return _account_hosting_lock()


_account_hosts = _AccountHostsLookup()


def _notify_member_answer_ready(account_id: str, session_id: str) -> int:
    """An invited account's answer push, to that account's own devices."""
    try:
        with _acting_for_voice(account_id):
            return proactivity_service().notify_answer_ready(session_id)
    except KeyError:
        return 0


async def _hold_before_push_send(landing: "Landing") -> None:
    """Main's marked answer push, parked before its send by the test-only seam a
    worker-death carrier kills at (C3 R4 §2); nothing at all while none is armed."""
    from therapy.voice import lifecycle_seams

    seams = lifecycle_seams.SEAMS
    if seams.idle():
        return
    await seams.hold(
        "hold_before_push_send",
        lifecycle_seams.Attempt(
            pc_id=landing.landing_id,
            client_id=None,
            session_id=landing.session_id,
            turn_ids=landing.turn_ids,
        ),
    )


def _close_a_dead_workers_attempts(incarnation: str) -> int:
    """T14: its journal attempts end here; a journal that never opened has none (G2)."""
    from therapy.observability.capture import capture_store

    store = capture_store()
    return 0 if store is None else store.close_attempts_of(incarnation)


async def _bring_the_voice_gateway_up() -> None:
    """Build the voice gateway before any offer arrives, and join it to the pool.

    First in the warm-up, ahead of every model: it is the only thing a connection
    cannot come up without, and the models are what a *turn* needs, which is minutes
    of conversation away from the handshake that has to happen first.
    """
    await asyncio.to_thread(_construct_the_voice_gateway)
    _arbitrate_the_machine()
    _attach_the_workers()


def _arbitrate_the_machine() -> None:
    """Main's own housekeeping waits for an owner waiting in any worker (C2 LD22)."""
    from therapy.voice import foreground
    from therapy.voice.workers.dispatcher import WorkerDispatcher

    gateway = _voice_gateway
    if isinstance(gateway, WorkerDispatcher):
        foreground.install(gateway.arbiter)
        gateway.start_recovery_sweep()


def _the_voice_is_warm() -> bool:
    """Whether the voice has been read off disk, without importing to find out.

    Asked through ``sys.modules`` rather than by importing: readiness is polled,
    and importing the voice stack to answer costs seconds of CPU on the event
    loop — the very thing warming it at startup exists to avoid. Not imported
    yet means not warm, which is the honest answer anyway.

    "Not imported yet" includes *being imported right now*: the interpreter puts
    a module in ``sys.modules`` before running its body, so between those two
    moments this lookup returns a live module whose names are not bound. Asking
    for the function rather than assuming it says the same "not warm" the
    docstring above already promises, instead of raising an ``AttributeError``
    out of a readiness probe that startup polls several times a second.
    """
    if _inference_supervisor is not None:
        return _inference_warm
    module = sys.modules.get("therapy.integrations.pipecat.pipeline")
    if module is None:
        return False
    is_warm = getattr(module, "tts_is_warm", None)
    if is_warm is None:
        return False
    return bool(cast("Callable[[], bool]", is_warm)())


def _voice_readiness() -> str:
    """The voice's readiness line: unavailable while its process stops answering.

    A child that has stopped answering is neither warm nor warming: nothing it
    is asked will come back until it is replaced and its replacement is warm.
    """
    supervisor = _inference_supervisor
    if supervisor is not None and supervisor.unresponsive:
        return "unavailable"
    return "ready" if _the_voice_is_warm() else "warming"


async def _prewarm_stt() -> bool:
    """Wait for the recogniser, which is the inference service's; failure degrades."""
    from therapy.inference.client import warm_timeout_s
    from therapy.observability.logging import emit_event

    try:
        if _inference_supervisor is not None:
            await asyncio.wait_for(_inference_supervisor.wait_warm(), warm_timeout_s())
    except Exception as exc:
        emit_event(
            "stt.prewarm",
            component="voice",
            operation="startup",
            outcome="error",
            error_type=type(exc).__name__,
        )
        return False
    emit_event("stt.prewarm", component="voice", operation="startup", outcome="success")
    return True


async def _prewarm_memory() -> bool:
    """Warm the recall model off the loop; failure degrades, never blocks."""
    from therapy.observability.logging import emit_event

    try:
        from therapy.knowledge import embeddings

        await asyncio.to_thread(embeddings.prewarm_embeddings)
    except Exception as exc:
        emit_event(
            "memory.prewarm",
            component="memory",
            operation="startup",
            outcome="error",
            error_type=type(exc).__name__,
        )
        return False
    emit_event(
        "memory.prewarm", component="memory", operation="startup", outcome="success"
    )
    return True


async def _prewarm_llm() -> bool:
    """Warm the model that writes the replies; failure degrades, never blocks."""
    from therapy.observability.logging import emit_event

    try:
        await asyncio.to_thread(_warm_the_replies)
    except Exception as exc:
        emit_event(
            "llm.prewarm",
            component="llm",
            operation="startup",
            outcome="error",
            error_type=type(exc).__name__,
        )
        return False
    emit_event("llm.prewarm", component="llm", operation="startup", outcome="success")
    return True


async def _prewarm_phase(phase: str, warm: Awaitable[bool | None]) -> bool:
    """Observe a local warm-up failure without skipping subsequent warmers."""
    from therapy.observability.logging import emit_event

    try:
        return (await warm) is not False
    except Exception as exc:
        emit_event(
            "app.prewarm_failed",
            severity=logging.ERROR,
            component="server",
            operation=phase,
            outcome="error",
            error_type=type(exc).__name__,
        )
        return False


async def _prewarm_models() -> None:
    """Pay every first-turn model load while nobody is waiting on them.

    One at a time, longest first. The reply model is the longest of the three
    and the only one the owner sits and waits for, because the model server
    answers one request at a time: left until last on a cold start it was still
    warming when the first sentence was spoken, and that sentence queued behind
    it — spoken at forty seconds, answered at seventy-seven. Then speech, which
    the inference service reads and every worker waits for, then recall, which
    delays only what is remembered about the first turn.

    Taking turns is the point, not an accident of ordering. The reply model
    lives in a server of its own but that server is on this same machine, and
    warming all three at once starved the cores badly enough that the event
    loop stalled, the peer renegotiated mid-sentence, and the message spoken
    into it went unanswered entirely. Whichever runs last runs late; nothing
    finishes sooner for having been started together.

    Conversations run in the workers (C2 G12). Main warms Smart Turn for its
    hands-free HTTP probe and leaves connection-specific models to the workers.

    Readiness follows along, so that anyone who cares whether this server can
    actually hear yet — or speak yet — can ask instead of guessing.
    """
    global _inference_readiness_active, _local_models_warm, _model_warmth, _prewarm_done
    # Before anything can build a model, so no build goes unannounced; in a
    # thread because it imports onnxruntime.
    warmed = await _prewarm_phase(
        "model_observers", asyncio.to_thread(_observe_model_builds)
    )
    # Gateway first: later steps assume it is built; without it `tts_is_warm()`
    # stays false and voice never reaches "ready".
    await _bring_the_voice_gateway_up()
    # Imports must stay out of this coroutine (loop-hygiene rule); the helpers
    # are sync fns run via to_thread. A bare `await` on a sync fn would raise
    # TypeError and abort prewarm.
    warmed = (
        await _prewarm_phase(
            "language_detector", asyncio.to_thread(_preload_the_language_detector)
        )
        and warmed
    )
    warmed = (
        await _prewarm_phase(
            "sentence_splitter", asyncio.to_thread(_warm_the_sentence_splitter)
        )
        and warmed
    )
    await _prewarm_phase("smart_turn", asyncio.to_thread(_warm_http_smart_turn))
    report_e2e_warm_phase("reply setup")
    warmed = await _prewarm_phase("llm", _prewarm_llm()) and warmed
    report_e2e_warm_phase("STT prewarm")
    speech_warmed = await _prewarm_phase("stt", _prewarm_stt())
    report_e2e_warm_phase("memory prewarm")
    memory_warmed = await _prewarm_phase("memory", _prewarm_memory())
    report_e2e_warm_phase("heap freeze")
    await _prewarm_phase("heap_freeze", _freeze_the_startup_heap())
    # A replacement can restore delegated models; their startup verdict is not local.
    _local_models_warm = warmed and (
        _inference_supervisor is not None or speech_warmed and memory_warmed
    )
    _inference_readiness_active = True
    _model_warmth = _settled_model_warmth(supervised=_inference_supervisor is not None)
    # Offers are admitted from here: any model built after this is built while
    # someone waits (AC-14). Already imported by `_observe_model_builds`.
    from therapy.observability.inference_loads import declare_serving

    declare_serving()
    _prewarm_done = True
    report_e2e_warm_phase("local models settled")


async def _prewarm_test_voice() -> None:
    """Check startup prerequisites and warm the splitter used by the stand-ins."""
    global _prewarm_done
    await _bring_the_voice_gateway_up()
    await _prewarm_phase(
        "sentence_splitter", asyncio.to_thread(_warm_the_sentence_splitter)
    )
    await _prewarm_phase("heap_freeze", _freeze_the_startup_heap())
    _prewarm_done = True


def _suspend_startup_collection() -> bool:
    """Hold full collections off for the warm-up unless the freeze is opted out."""
    if os.getenv("THERAPY_GC_FREEZE", "1") == "0":
        return False
    from therapy.observability.gc_pauses import suspend_full_collections

    suspend_full_collections()
    return True


def _resume_startup_collection() -> None:
    """Let full collections run again however the warm-up ended; the freeze did."""
    from therapy.observability.gc_pauses import resume_full_collections

    resume_full_collections()


def _prewarm_finished(
    warm_up: asyncio.Task[None], *, collection_suspended: bool
) -> None:
    """Retrieve every prewarm outcome and publish unexpected startup failure."""
    from therapy.observability.logging import emit_event

    global _inference_readiness_active, _local_models_warm, _model_warmth
    global _prewarm_done, _prewarm_task_failed
    try:
        if not warm_up.cancelled() and (exc := warm_up.exception()) is not None:
            _inference_readiness_active = False
            _local_models_warm = False
            _model_warmth = "unavailable"
            _prewarm_task_failed = True
            _prewarm_done = True
            emit_event(
                "app.prewarm_task_failed",
                severity=logging.ERROR,
                component="server",
                operation="startup",
                outcome="error",
                error_type=type(exc).__name__,
                exc=exc,
                owned_failure=True,
            )
    finally:
        if collection_suspended:
            _resume_startup_collection()


def _freeze_heap_in_thread() -> "HeapFreeze":
    """Import the heap utility and freeze from the startup worker thread."""
    from therapy.observability.gc_pauses import freeze_startup_heap

    return freeze_startup_heap()


async def _freeze_the_startup_heap() -> None:
    """Freeze the warmed startup heap off the event loop unless opted out."""
    from therapy.observability.logging import emit_event

    if os.getenv("THERAPY_GC_FREEZE", "1") == "0":
        emit_event(
            "gc.heap_frozen",
            component="runtime",
            operation="startup",
            outcome="skipped",
        )
        return
    frozen = await asyncio.to_thread(_freeze_heap_in_thread)
    emit_event(
        "gc.heap_frozen",
        component="runtime",
        operation="startup",
        outcome="success",
        count=frozen.frozen,
        duration_ms=frozen.collect_ms,
    )


def _observe_model_builds() -> None:
    """Make model builds and DTLS handshakes announce themselves; runs in a thread."""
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


def _warm_the_sentence_splitter() -> None:
    """Read the Punkt sentence model in now, off the loop (AC-14).

    pipecat splits every reply into sentences with `nltk.sent_tokenize`, whose
    model is read from disk on its first use and cached per language. Left to
    the first reply, that read ran on the event loop mid-turn, after readiness.
    """
    from nltk import sent_tokenize

    sent_tokenize("Warm the splitter. Before anyone speaks.")


def _preload_the_language_detector() -> None:
    """Import the detector module and build its models, both off the loop.

    Same shape and same reason as `_warm_voice_imports`: `language_choice`
    pulls in lingua at module scope, so importing it from inside
    `_prewarm_models` put that import on the event loop — 47 ms of disk I/O in
    the coroutine whose own comment says imports must stay out of it. Only the
    model build was being threaded; the import that precedes it was not.
    """
    from therapy.dialogue.language_choice import preload_language_models

    preload_language_models()


def _warm_http_smart_turn() -> None:
    global _smart_turn_warmed
    if os.getenv("THERAPY_SMART_TURN_PREWARM", "1") == "0":
        _smart_turn_warmed = True
        return
    from therapy.integrations.pipecat.pipeline import predict_turn_completion

    predict_turn_completion(bytes(2))
    _smart_turn_warmed = True


def _positive_seconds(name: str, default: float) -> float:
    try:
        seconds = float(os.environ.get(name, default))
    except ValueError:
        seconds = math.nan
    if not 0 < seconds < math.inf:
        raise ValueError(f"{name} must be a positive, finite number of seconds")
    return seconds


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
    check_compatibility()
    from therapy.database import database_path

    volume = require_data_marker(Path(os.environ.get("THERAPY_DATA_DIR", "data")))
    if volume is not None:
        volume.sqlite_path(database_path(volume.root))
        volume.report_backing_device()
    from therapy.observability.logging import emit_event
    from therapy.server import report_e2e_boot_phase

    global _expensive_limits, _upload_deadlines
    report_e2e_boot_phase("lifespan")
    _upload_deadlines = {
        path: _positive_seconds(name, default)
        for path, (name, default) in _UPLOAD_DEADLINE_SETTINGS.items()
    }

    emit_event(
        "app.starting",
        component="server",
        operation="lifecycle",
        outcome="success",
    )
    # First of all: everything `_serving` does recovers, finalizes, signals or spawns
    # over this data, so a second main on it stops here, having done none of it. Given
    # back however the rest ends, a startup that fails before serving included (R31).
    _own_the_data_dir()
    reader = OfferSnapshotReader()
    try:
        _expensive_limits = limits.load(os.environ)
        if not SUPERVISION.standby:
            for extension in get_extensions():
                if extension.recover_lifecycle is not None:
                    await asyncio.to_thread(extension.recover_lifecycle)
            if auth_required() and get_extensions():
                await asyncio.to_thread(_mark_extension_erases)
        try:
            provider_from_environment()
        except ValueError:
            if not any(ext.resolve_tts is not None for ext in get_extensions()):
                raise
            emit_event(
                "speech.default_tts_unavailable",
                severity=logging.WARNING,
                component="server",
                operation="lifecycle",
                outcome="degraded",
            )
        try:
            scribe.configured()
        except ValueError:
            if not any(ext.resolve_stt is not None for ext in get_extensions()):
                raise
            emit_event(
                "speech.default_stt_unavailable",
                severity=logging.WARNING,
                component="server",
                operation="lifecycle",
                outcome="degraded",
            )
        await reader.start()
        app.state.offer_snapshot_reader = reader
        async with run_extensions(app), _serving(app):
            if not SUPERVISION.standby:
                await asyncio.to_thread(_shell_archive().persist, _shell_manifest())
            report_e2e_boot_phase("listener bind")
            yield
    finally:
        _expensive_limits = None
        app.state.offer_snapshot_reader = None
        try:
            from therapy.dialogue.llm_transport import close_llm_clients

            try:
                from therapy.speech.providers import close_elevenlabs_transports

                try:
                    await close_llm_clients()
                finally:
                    await close_elevenlabs_transports()
            finally:
                pipeline_mod = sys.modules.get("therapy.integrations.pipecat.pipeline")
                drain_tts = getattr(pipeline_mod, "drain_tts_usage_reports", None)
                if callable(drain_tts):
                    await cast(Callable[[], Awaitable[None]], drain_tts)()
                await reader.close()
                if _pause_lane.cache_info().currsize:
                    executor, _ = _pause_lane()
                    await asyncio.to_thread(executor.shutdown, cancel_futures=True)
                    _pause_lane.cache_clear()
        finally:
            _let_go_of_the_data_dir()


@asynccontextmanager
async def _serving(app: FastAPI) -> AsyncGenerator[None]:
    """Everything a main runs over the data directory it holds, start to shutdown."""
    global _inference_readiness_active, _inference_supervisor, _local_models_warm, _smart_turn_warmed
    global _children_stopping, _worker_health, _worker_pool, _serving_handles, _ser_supervisor
    global _voice_gateway, _model_warmth, _prewarm_task_failed, _voice_recycle_failed, _voice_reload_reason
    from therapy.dialogue.outreach import ProactivityScheduler
    from therapy.observability.audio_quality import ArchiveQualityService
    from therapy.observability.capture import start_capture
    from therapy.observability.config import ObservabilityConfig
    from therapy.observability.logging import emit_event
    from therapy.observability.profiling import start_profiling, stop_profiling

    # The e2e lanes' test-only routes: AC-15's synthetic GIL hold under
    # `THERAPY_E2E_STALL_FAULT=1`, the C2 lifecycle seams under
    # `THERAPY_E2E_LIFECYCLE_FAULT=1`. Here rather than at import, which
    # conversation workers also perform; every other server has none.
    check_compatibility()
    stall_fault.install(app)
    lifecycle_fault.install(app, _seam_carrier, _voice_publications)
    if os.getenv("THERAPY_TEST_MODE") == "1":
        # The default asyncio handler routes task/future deaths through the
        # `asyncio` logger, which the third-party policy reduces to the
        # exception class — a traceback this investigation needs to name a
        # cause cannot be recovered from that record. Test mode only: keep the
        # stack, through the owned `owned_failure` path the formatter already
        # admits (frames only, no messages, no locals).
        loop = asyncio.get_running_loop()

        def _loop_exception_with_stack(
            loop: asyncio.AbstractEventLoop, context: dict[str, object]
        ) -> None:
            exc = context.get("exception")
            emit_event(
                "loop.exception_unhandled",
                severity=logging.ERROR,
                component="runtime",
                operation="event_loop",
                outcome="error",
                error_type=type(exc).__name__ if exc is not None else None,
                exc=exc if isinstance(exc, BaseException) else None,
                owned_failure=True,
            )
            loop.default_exception_handler(context)

        loop.set_exception_handler(_loop_exception_with_stack)
    if os.getenv("THERAPY_TEST_MODE") == "1" and os.getenv(
        "THERAPY_ENVIRONMENT", ""
    ) not in ("test", "acceptance"):
        # Test-mode routes outside an explicit test deployment are a
        # misconfiguration alarm, never silent.
        import logging as logging_module

        emit_event(
            "test_mode_outside_test_deployment",
            severity=logging_module.ERROR,
            component="server",
            operation="lifecycle",
            outcome="error",
        )

    # From here on, whatever `_serving` starts is torn down however it ends, a
    # startup that fails included, before `lifespan` gives the data directory back
    # (R31): nothing of this main may run on over data the next one has taken.
    handles = _ServingHandles(app=app)
    _serving_handles = handles
    prewarm_task: asyncio.Task[None] | None = None
    ser_task: asyncio.Task[None] | None = None
    detach_live_ser: Callable[[], Awaitable[None]] | None = None
    previous_ser_socket = os.environ.pop("THERAPY_SER_SOCKET", None)
    inference_task: asyncio.Task[None] | None = None
    worker_task: asyncio.Task[None] | None = None
    collection_suspended = False
    restore_exit_signals: Callable[[], None] = _nothing_to_restore
    previous_inference_socket = os.environ.get("THERAPY_INFERENCE_SOCKET")
    try:
        if not SUPERVISION.standby:
            # Interaction capture: journal opens and recovers before
            # any LLM boundary can run; failure degrades visibly, never blocks start.
            config = ObservabilityConfig.from_env()
            confined_sqlite_path(config.journal_path)
            if SUPERVISION.boot_id is not None:
                handles.capture_runtime = await start_capture(
                    config,
                    build_version=__version__,
                    writer_boot_id=SUPERVISION.boot_id,
                )
            else:
                handles.capture_runtime = await start_capture(
                    config,
                    build_version=__version__,
                )

            # Before anything can claim a turn. Only main recovers, once: from a worker
            # this would reset what another process has in flight (C2 §6.1, G13).
            await asyncio.to_thread(_recover_voice_intakes)
            try:
                handles.archive_quality = await asyncio.to_thread(
                    ArchiveQualityService, Path(os.environ.get("THERAPY_DATA_DIR", "data"))
                )
            except (OSError, RuntimeError) as error:
                emit_event(
                    "voice.archive_audio_quality_worker",
                    severity=logging.WARNING,
                    component="voice",
                    operation="archive_audio_quality",
                    outcome="error",
                    error_type=type(error).__name__,
                )
        # Before the finalization catch-up below can make main's first LLM call.
        await asyncio.to_thread(_build_the_outbound_tls_context)

        # Continuous profiling, off unless THERAPY_PROFILING asks for it. Started
        # after capture so a profile can never be the reason the journal is late,
        # and it reports its own failure rather than raising -- an absent optional
        # wheel must not be a reason the server does not come up.
        if not SUPERVISION.standby:
            start_profiling(ObservabilityConfig.from_env(), build_version=__version__)

        _model_warmth = "warming"
        _prewarm_task_failed = False
        _voice_recycle_failed = False
        _voice_reload_reason = None
        _inference_readiness_active = False
        _local_models_warm = False
        _smart_turn_warmed = False
        _worker_pool = None
        _worker_health = "starting"
        _children_stopping = False
        # Both modes supervise children (C2 S6: test mode runs the workers too).
        restore_exit_signals = _stop_children_on_exit_signals()
        collection_suspended = _suspend_startup_collection()
        report_e2e_warm_budgets()
        from therapy.perception.ser_switch import emotion_enabled, external_ser_enabled

        if emotion_enabled(os.environ):
            from therapy.observability.health import ComponentState
            from therapy.perception.ser_supervisor import (
                SOCKET_ENV,
                SerSupervisor,
                report_state,
            )
            from therapy.voice import live_ser

            if external_ser_enabled(os.environ) and os.environ.get(SOCKET_ENV):
                detach_live_ser = live_ser.attach(voice_stream_hub, _ser_generation)
            else:
                try:
                    _ser_supervisor = SerSupervisor.from_environment(os.environ)
                except (OSError, ValueError):
                    report_state(ComponentState.DEGRADED)
                else:
                    os.environ[SOCKET_ENV] = str(_ser_supervisor.socket_path)
                    ser_task = asyncio.create_task(_ser_supervisor.run(), name="therapy-ser-supervisor")
                    detach_live_ser = live_ser.attach(voice_stream_hub, _ser_generation)
        if os.getenv("THERAPY_TEST_MODE") != "1":
            from therapy.inference.supervisor import (
                ExternalInferenceObserver,
                InferenceSupervisor,
                socket_path_for,
            )

            if env_external_inference() and os.environ.get("THERAPY_INFERENCE_SOCKET"):
                socket_path = Path(os.environ["THERAPY_INFERENCE_SOCKET"])
                _inference_supervisor = ExternalInferenceObserver(
                    socket_path, state_changed=_inference_state_changed
                )
            else:
                socket_path = socket_path_for(
                    Path(os.environ.get("THERAPY_DATA_DIR", "data"))
                )
                os.environ["THERAPY_INFERENCE_SOCKET"] = str(socket_path)
                supervisor_type: type[InferenceSupervisor] = InferenceSupervisor
                if os.getenv("THERAPY_E2E_WARM_PROGRESS") == "1":

                    class _ObservedInference(InferenceSupervisor):
                        """Record model transitions from hellos already sent by supervision."""

                        _first_pid: int | None = None

                        def _hello_is_warm(self, hello: dict[str, object]) -> bool:
                            pid, models = hello.get("pid"), hello.get("models")
                            if type(pid) is int and isinstance(models, dict):
                                if self._first_pid is None:
                                    self._first_pid = pid
                                    self._reported_models: set[str] = set()
                                if pid == self._first_pid:
                                    for model, state in cast(
                                        dict[object, object], models
                                    ).items():
                                        if (
                                            isinstance(model, str)
                                            and state == "ready"
                                            and model not in self._reported_models
                                        ):
                                            self._reported_models.add(model)
                                            report_e2e_warm_phase(
                                                f"inference model {pid} {model}"
                                            )
                            return super()._hello_is_warm(hello)

                    supervisor_type = _ObservedInference
                _inference_supervisor = supervisor_type(
                    socket_path, state_changed=_inference_state_changed
                )
            inference_task = asyncio.create_task(
                _inference_supervisor.run(), name="therapy-inference-supervisor"
            )
            worker_task = _start_the_worker_pool()
            prewarm_task = asyncio.create_task(
                _prewarm_models(), name="therapy-prewarm"
            )
        else:
            # Real processes with every warm step a test-mode conversation needs,
            # so each lane runs the pool it will be dispatched through (C2 §6.4).
            worker_task = _start_the_worker_pool()

            prewarm_task = asyncio.create_task(
                _prewarm_test_voice(), name="therapy-import"
            )
        prewarm_task.add_done_callback(
            lambda task: _prewarm_finished(
                task, collection_suspended=collection_suspended
            )
        )

        if not SUPERVISION.standby:
            proactivity_service()
            handles.scheduler = ProactivityScheduler(_EveryAccountsOutreach())
            handles.scheduler_task = asyncio.create_task(
                handles.scheduler.run(), name="therapy-proactivity"
            )

            handles.catch_up_task = asyncio.create_task(
                _catch_up_on_finalization(), name="therapy-finalizer-catch-up"
            )
            if auth_required():
                handles.erase_recovery_task = asyncio.create_task(
                    _finish_interrupted_erases(), name="therapy-erase-recovery"
                )

        # Live turns are decoded while spoken only with THERAPY_STREAMING_STT=1 and the
        # inference service, whose socket is named above.
        handles.detach_streaming_stt = streaming_stt.attach(voice_stream_hub)
        # Live turns go to Scribe while spoken only with THERAPY_STT=elevenlabs and the service,
        # and not with THERAPY_LIVE_SCRIBE_STREAM=0.
        handles.detach_live_scribe = live_scribe.attach(voice_stream_hub)
        emit_event(
            "app.ready", component="server", operation="lifecycle", outcome="success"
        )
        async with _deployment_control(handles):
            yield
    finally:
        # Shutdown order: scheduler -> finalizers/gateway ->
        # journal/exporter flush (bounded) -> OTel. Never waits indefinitely.
        emit_event(
            "app.stopping",
            component="server",
            operation="lifecycle",
            outcome="success",
        )
        # Before anything that can take time: a child that dies from here on,
        # by this shutdown or by a signal sent to the whole tree, stays dead.
        _begin_child_shutdown()
        if _ser_supervisor is not None:
            _ser_supervisor.draining()
        # Nothing a test seam holds may outlive this loop or delay the teardown.
        lifecycle_fault.uninstall(app)
        stall_fault.uninstall(app)
        if handles.erase_recovery_task is not None and not handles.erase_recovery_task.done():
            # Stop recovery before draining a manual erase that may need the journal.
            handles.erase_recovery_task.cancel()
            with suppress(asyncio.CancelledError):
                await handles.erase_recovery_task
        # A restore or delete-all still writing ends before what it writes
        # through, and the workers it recycles, are torn down.
        await _drain_destructive_operations(_DESTRUCTIVE_DRAIN_S)
        # First off, so the sampler stops competing with a shutdown that is
        # already bounded. A no-op when profiling was never started.
        stop_profiling()
        if handles.catch_up_task is not None and not handles.catch_up_task.done():
            # Unfinished paperwork stays unfinished, and stays owed: the next
            # run reads the same absent `ended_at` and picks it up again.
            handles.catch_up_task.cancel()
            with suppress(asyncio.CancelledError):
                await handles.catch_up_task
        if prewarm_task is None:
            if collection_suspended:
                # Startup failed before the warm-up whose end resumes them began.
                _resume_startup_collection()
        elif not prewarm_task.done():
            # A still-loading model must not stall shutdown; the worker thread
            # finishes on its own, only the await is abandoned.
            prewarm_task.cancel()
            try:
                await prewarm_task
            except asyncio.CancelledError:
                pass
        # Conversations first, while the workers they run in and the inference
        # service they speak through are still there.
        from therapy.voice import foreground

        with _voice_gateway_publish_lock:
            gateway, _voice_gateway = _voice_gateway, None
        try:
            if gateway is not None:
                from therapy.voice.workers.dispatcher import CLOSE_WITHIN_S

                try:
                    await asyncio.wait_for(gateway.close(), CLOSE_WITHIN_S)
                except Exception as exc:
                    # Swallowed for shutdown progress, but never silently: one
                    # bounded component event, class only.
                    emit_event(
                        "component.gateway",
                        component="voice",
                        operation="shutdown",
                        outcome="error",
                        error_type=type(exc).__name__,
                    )
        finally:
            # However the close ended, cancelled included: an arbiter left behind
            # would hold this process's housekeeping on a grant nobody can give.
            foreground.install(None)
        # Workers before the inference service their warm-up said hello to.
        pool = _worker_pool
        _worker_pool = None
        if pool is not None:
            try:
                await pool.stop()
            except Exception as exc:
                # Reported, and passed: the rest of shutdown still has to run.
                emit_event(
                    "worker.pool",
                    severity=logging.ERROR,
                    component="worker",
                    operation="shutdown",
                    outcome="error",
                    error_type=type(exc).__name__,
                )
        if worker_task is not None:
            worker_task.cancel()
            with suppress(asyncio.CancelledError):
                await worker_task
        if handles.detach_streaming_stt is not None:
            handles.detach_streaming_stt()
        if handles.detach_live_scribe is not None:
            await handles.detach_live_scribe.close(timeout=5.0)
        await scribe.drain_detached_closes()
        if detach_live_ser is not None:
            await detach_live_ser()
        if _ser_supervisor is not None:
            await _ser_supervisor.stop()
            _ser_supervisor = None
        if ser_task is not None:
            await ser_task
        if previous_ser_socket is None:
            os.environ.pop("THERAPY_SER_SOCKET", None)
        else:
            os.environ["THERAPY_SER_SOCKET"] = previous_ser_socket
        supervisor, _inference_supervisor = _inference_supervisor, None
        if supervisor is not None:
            await supervisor.stop()
        if inference_task is not None:
            inference_task.cancel()
            with suppress(asyncio.CancelledError):
                await inference_task
        restore_exit_signals()
        if previous_inference_socket is None:
            os.environ.pop("THERAPY_INFERENCE_SOCKET", None)
        else:
            os.environ["THERAPY_INFERENCE_SOCKET"] = previous_inference_socket
        if handles.scheduler is not None:
            handles.scheduler.stop()
        if handles.scheduler_task is not None:
            try:
                await asyncio.wait_for(handles.scheduler_task, 10.0)
            except TimeoutError:
                # A hung tick must not stall shutdown, but its cancellation is
                # awaited so the drain is bounded AND complete.
                handles.scheduler_task.cancel()
                try:
                    await asyncio.wait_for(handles.scheduler_task, 5.0)
                except (TimeoutError, asyncio.CancelledError):
                    emit_event(
                        "component.scheduler",
                        component="server",
                        operation="shutdown",
                        outcome="timeout",
                    )
            except asyncio.CancelledError:
                pass
        try:
            from therapy.memory.finalizer import drain_session_finalizers

            await drain_session_finalizers(15.0)
        except Exception as exc:
            emit_event(
                "component.finalizers",
                component="voice",
                operation="shutdown",
                outcome="error",
                error_type=type(exc).__name__,
            )
        if handles.archive_quality is not None:
            await asyncio.to_thread(handles.archive_quality.close)
        if handles.capture_runtime is not None:
            await handles.capture_runtime.close()
        _serving_handles = None
        # The workers, the closings and the journal over this data are done; the
        # data directory itself is given back by `lifespan`, last.
        emit_event(
            "app.stopped",
            component="server",
            operation="lifecycle",
            outcome="success",
        )


app = FastAPI(title="TheraPy", version=__version__, lifespan=lifespan)


async def _report_unhandled_request_failure(
    request: Request, exc: Exception
) -> PlainTextResponse:
    """Log where a request failed and what it was serving, then let it fail.

    Starlette re-raises after this returns, so the response and everything
    downstream of it are exactly what they were without this handler: a
    plain-text 500, and `uvicorn.error`'s own record behind it.

    That record is why this exists. It reaches the root handler as third-party
    output, so `RootPolicyFilter` classifies it — keeping the exception's class
    name and dropping `exc_info`, which is the traceback the formatter would
    have rendered frames from. Nothing in the fixed field set names the request
    either. What is left is one line saying that a `DatabaseError` happened,
    somewhere, on something; the two facts that would let anyone act on it are
    both computed on the way to the log and thrown away.

    Both are recoverable here, and safely: `_filtered_stack()` already reduces a
    traceback to `path:lineno:function` with no messages, locals or arguments,
    and the route is taken as its TEMPLATE, so a session id in the URL is not
    logged along with it. An unmatched request has no template and is recorded
    as such rather than falling back to the concrete target.
    """
    from therapy.observability.logging import emit_event

    route = request.scope.get("route")
    emit_event(
        "http.request.unhandled",
        severity=logging.ERROR,
        component="server",
        operation="request",
        outcome="failure",
        exc=exc,
        owned_failure=True,
        http_route=str(getattr(route, "path", None) or "unmatched"),
    )
    return PlainTextResponse(
        "Internal Server Error",
        status_code=500,
        headers=dict(browser_headers.SECURITY_HEADERS),
    )


async def _tombstone_key_unavailable(
    _request: Request, exc: TombstoneKeyUnavailable,
) -> JSONResponse:
    return JSONResponse(status_code=503, content={"detail": str(exc)})


app.add_exception_handler(TombstoneKeyUnavailable, cast("ExceptionHandler", _tombstone_key_unavailable))


app.add_exception_handler(
    Exception, cast("ExceptionHandler", _report_unhandled_request_failure)
)


_handler_phase: ContextVar[dict[str, float] | None] = ContextVar(
    "therapy_api_handler_phase", default=None
)


def _stamps_thread_phase[**P, R](fn: Callable[P, R]) -> Callable[P, R]:
    """Record a sync handler's in-worker execution bounds for `api.request`.

    The middleware publishes a mutable dict through `_handler_phase`; anyio
    copies that context into the threadpool worker, so stamps written here are
    read back on the loop after the handler returns. This is what splits a slow
    sync request into "the worker thread ran long" (`handler_exec_ms`) versus
    "the request waited to reach or leave the worker" — AC-12 fix 1's named
    discriminator between store serialization and pool/runqueue delay.
    """

    @wraps(fn)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        from therapy.observability import clock

        phases = _handler_phase.get()
        if phases is None:
            return fn(*args, **kwargs)
        started = clock.now()
        try:
            return fn(*args, **kwargs)
        finally:
            phases.setdefault("exec_start", started)
            phases["exec_end"] = clock.now()

    wrapper.__therapy_phase_stamped__ = True  # type: ignore[attr-defined]
    return wrapper


class _PhaseStampedRoute(APIRoute):
    """Stamp every sync endpoint on the way in, instead of route by route.

    The decorator below used to be applied by hand, which meant the split
    existed on whichever routes somebody remembered. It was not remembered for
    the archived-audio route -- so a 9608.086 ms fetch of a turn's WAV, against
    149.758 ms for the same route in the same process, could not be split into
    "waited for a worker" versus "ran long in one". Attaching it at route
    construction makes the instrument a property of the app rather than of the
    author's memory, and the next route added gets it for free.
    """

    def __init__(self, path: str, endpoint: Callable[..., object], **kwargs: object):
        if not inspect.iscoroutinefunction(endpoint):
            endpoint = _stamps_thread_phase(endpoint)
        super().__init__(path, endpoint, **kwargs)  # pyright: ignore[reportArgumentType]


# Must precede every route declaration in this module: FastAPI reads the class
# off the router when the decorator runs, not when the app is served.
app.router.route_class = _PhaseStampedRoute


def _emit_api_request(
    method: str,
    scope: "Scope",
    started: float,
    status: int | None,
    outcome: str,
    exc: BaseException | None,
    phases: dict[str, float],
) -> None:
    """Emit the one bounded `api.request` line for a finished request.

    `duration_ms` is omitted when the container clock refuses the reading
    (the refuse-and-count contract in `therapy.observability.clock`); the
    route is logged as its TEMPLATE or `unmatched`, never as the concrete
    target. `handler_exec_ms` appears only when the endpoint is wrapped in
    `_stamps_thread_phase` and its in-worker interval survives the same clock's
    refuse-and-count check.
    """
    from therapy.observability import clock
    from therapy.observability.logging import emit_event

    measured_s = clock.measure(started)
    # `clock.measure` returns seconds; this surface reports milliseconds.
    duration_ms = None if measured_s is None else measured_s * 1000
    if measured_s is None:
        clock.record_clock_refusal()
    exec_ms: float | None = None
    wait_ms: float | None = None
    if "exec_start" in phases and "exec_end" in phases:
        exec_s = clock.measure_between(phases["exec_start"], phases["exec_end"])
        exec_ms = None if exec_s is None else exec_s * 1000
        if exec_s is None:
            clock.record_clock_refusal()
        # Arrival to worker entry, from the same two clocks the pair above
        # already trusts. Emitted rather than recomputed by every reader:
        # `duration_ms - handler_exec_ms` conflates this wait with response
        # send time, which is what left a 280ms request unattributable.
        wait_s = clock.measure_between(started, phases["exec_start"])
        wait_ms = None if wait_s is None else wait_s * 1000
        if wait_s is None:
            clock.record_clock_refusal()
    route = scope.get("route")
    emit_event(
        "api.request",
        severity=logging.ERROR if exc is not None else logging.INFO,
        component="server",
        operation=method,
        outcome=outcome,
        duration_ms=duration_ms,
        handler_exec_ms=exec_ms,
        handler_wait_ms=wait_ms,
        error_type=type(exc).__name__ if exc is not None else None,
        http_route=str(getattr(route, "path", None) or "unmatched"),
        http_status=status,
    )


class _ApiRequestEventMiddleware:
    """One `api.request` event per `/api` request.

    Nothing else instruments the listeners this app is tested on (ports
    8100-8120 during e2e), so a request that never reached a handler and one
    whose handler hung read identically as an absence — which has already
    cost two wrong RCAs. The event carries the route template, the status the
    handler chose, and the time spent inside the server, letting a log corpus
    split "never reached" from "slow" from "failed". Uvicorn's access log
    stays off; this replaces it with a fixed-schema line. Non-`/api` scopes
    (static files, websockets, lifecycle) pass through untouched.
    """

    def __init__(self, app: "ASGIApp") -> None:
        self.app = app

    async def __call__(self, scope: "Scope", receive: "Receive", send: "Send") -> None:
        if scope["type"] != "http" or not str(scope.get("path", "")).startswith("/api"):
            await self.app(scope, receive, send)
            return

        from therapy.observability import clock
        from therapy.observability.context import new_trace_id

        started = clock.now()
        method = str(scope.get("method", ""))
        trace_id = (
            new_trace_id()
            if scope.get("path") == "/api/offer" and method == "POST"
            else None
        )
        offer_token = offer_trace.set(trace_id)
        status: int | None = None
        phases: dict[str, float] = {}
        phase_token = _handler_phase.set(phases)

        async def observe_send(message: "Message") -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = int(message["status"])
                if method in ("GET", "HEAD"):
                    headers = MutableHeaders(scope=message)
                    # A route that states its own rule serves something public on purpose.
                    if "cache-control" not in headers:
                        headers["cache-control"] = "private, no-store"
                if trace_id is not None:
                    stamp_offer("response_started", trace=trace_id)
                    message["headers"] = [
                        *message.get("headers", ()),
                        (OFFER_TRACE_HEADER.encode(), trace_id.encode()),
                    ]
            await send(message)
            if (
                trace_id is not None
                and message["type"] == "http.response.body"
                and not message.get("more_body")
            ):
                elapsed = clock.measure(started)
                if elapsed is None:
                    clock.record_clock_refusal()
                stamp_offer(
                    "response_complete",
                    trace=trace_id,
                    duration_ms=None if elapsed is None else elapsed * 1000,
                )

        try:
            await self.app(scope, receive, observe_send)
        except Exception as exc:
            # Recorded, then re-raised: ServerErrorMiddleware owns the response,
            # this middleware only owns the fact that the request died here.
            _emit_api_request(method, scope, started, status, "exception", exc, phases)
            raise
        finally:
            offer_trace.reset(offer_token)
            _handler_phase.reset(phase_token)
        _emit_api_request(
            method,
            scope,
            started,
            status,
            "error" if status is not None and status >= 400 else "success",
            None,
            phases,
        )


def _turn_check_media_type(value: str) -> str:
    return value.split(";", 1)[0].strip().lower()


def _turn_check_body_limit(media_type: str) -> int:
    return _TURN_CHECK_MAX_BYTES // 2 if media_type == _TURN_CHECK_MULAW else _TURN_CHECK_MAX_BYTES


def _api_body_limit(path: str, scope: Scope | None = None) -> int:
    if path == _OFFER_PATH:
        return MAX_OFFER_BODY_BYTES
    if path == _CLIENT_TELEMETRY_PATH:
        return MAX_CLIENT_TELEMETRY_BYTES
    if path == "/api/voice/candidate":
        return MAX_CANDIDATE_BODY_BYTES
    if path == _TURN_CHECK_PATH:
        content_type = Headers(scope=scope).get("content-type", "") if scope is not None else ""
        return _turn_check_body_limit(_turn_check_media_type(content_type))
    if _VOICE_TURN_PATH.fullmatch(path) or _VOICE_SEGMENT_UPLOAD_PATH.fullmatch(path):
        return _OUTBOX_MAX_BYTES
    if path == _RESTORE_UPLOAD_PATH:
        return _RESTORE_MAX_BYTES + _MULTIPART_FRAMING_BYTES
    if path == _RESEARCH_UPLOAD_PATH:
        from therapy.knowledge.research_ingest import MAX_SOURCE_BYTES

        return MAX_SOURCE_BYTES + _MULTIPART_FRAMING_BYTES
    return MAX_API_BODY_BYTES


_BODY_LIMIT_DETAILS = {
    "/api/voice/candidate": "Candidate body is too large",
    _TURN_CHECK_PATH: "More than 8 s of audio",
    _OFFER_PATH: "Offer body is too large",
    _CLIENT_TELEMETRY_PATH: "telemetry batch too large",
    _RESTORE_UPLOAD_PATH: "Restore snapshot is too large",
    _VOICE_TURN_ROUTE: "Voice message is too large",
}


_request_spools: ContextVar[list[SpooledTemporaryFile[bytes]] | None] = ContextVar(
    "_request_spools", default=None
)


def _spool(*args: Any, **kwargs: Any) -> SpooledTemporaryFile[bytes]:
    file: SpooledTemporaryFile[bytes] = tempfile.SpooledTemporaryFile(*args, **kwargs)
    spools = _request_spools.get()
    if spools is not None:
        spools.append(file)
    return file


# Starlette closes a form's spooled files only on its own parse errors, so a
# body refused, dropped or stalled part-way kept its spool until collected.
formparsers.SpooledTemporaryFile = _spool  # type: ignore[misc]


def _close_spools(spools: list[SpooledTemporaryFile[bytes]]) -> None:
    for file in spools:
        with suppress(OSError):
            file.close()


class _ApiBodyBoundMiddleware:
    """Bound every `/api` body the application consumes, and free its spools.

    A declared length past the limit is refused (413) before a byte is read. A
    body with no length, or a false one, is refused the moment the bytes read
    pass the limit, or once it stops arriving for `_BODY_IDLE_DEADLINE_S`
    (408), so at most the limit is ever buffered or spooled. Every multipart
    spool a request made is closed, and its disk freed, when its response
    starts or the request ends. Research and restore uploads also have a
    deadline for receiving the entire body.
    """

    def __init__(self, app: "ASGIApp") -> None:
        self.app = app
        self.research_uploads = 0

    async def __call__(self, scope: "Scope", receive: "Receive", send: "Send") -> None:
        path = str(scope.get("path", ""))
        if scope["type"] != "http" or not path.startswith("/api"):
            await self.app(scope, receive, send)
            return
        limit = _api_body_limit(path, scope)
        is_post = scope["method"] == "POST"
        is_restore = path == _RESTORE_UPLOAD_PATH
        is_voice_turn = (
            _VOICE_TURN_PATH.fullmatch(path) is not None
            or _VOICE_SEGMENT_UPLOAD_PATH.fullmatch(path) is not None
        )
        size_detail = _BODY_LIMIT_DETAILS.get(
            _VOICE_TURN_ROUTE if is_voice_turn else path, "Request body is too large"
        )
        for name, value in scope.get("headers", ()):
            if name == b"content-length" and value.isdigit() and int(value) > limit:
                await JSONResponse({"detail": size_detail}, status_code=413)(
                    scope, receive, send
                )
                return

        is_research_upload = is_post and path == _RESEARCH_UPLOAD_PATH
        if is_research_upload and self.research_uploads >= _MAX_RESEARCH_UPLOADS:
            await JSONResponse(
                {
                    "detail": {
                        "reason": "busy",
                        "message": "The server is at its limit of work in progress.",
                    }
                },
                status_code=503,
                headers={"Retry-After": "5"},
            )(scope, receive, send)
            return
        received = 0
        complete = False
        upload_deadline = (
            _VOICE_TURN_DEADLINE_S if is_voice_turn else _upload_deadlines.get(path)
        )
        deadline = asyncio.timeout(upload_deadline if is_post else None)
        deadline_detail = (
            "Restore upload deadline exceeded"
            if is_restore
            else "Voice message upload deadline exceeded"
            if is_voice_turn
            else "Research upload deadline exceeded"
        )

        def timeout_headers() -> dict[str, str] | None:
            if not complete and scope.get("http_version") in ("1.0", "1.1"):
                return {"Connection": "close", "X-Therapy-Upload-Cut": "1"}
            return None

        async def bounded_receive() -> "Message":
            nonlocal received, complete
            if complete:
                return await receive()
            idle_deadline = (
                _RESTORE_IDLE_DEADLINE_S if is_restore else _BODY_IDLE_DEADLINE_S
            )
            try:
                async with asyncio.timeout(idle_deadline):
                    message = await receive()
            except TimeoutError:
                raise HTTPException(
                    status_code=408,
                    detail="Request body stopped arriving",
                    headers=timeout_headers(),
                ) from None
            if message["type"] == "http.request":
                complete = not message.get("more_body", False)
            cutoff = deadline.when()
            if cutoff is not None and asyncio.get_running_loop().time() >= cutoff:
                raise HTTPException(
                    status_code=408, detail=deadline_detail, headers=timeout_headers()
                )
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > limit:
                    if is_post and path == "/api/voice/candidate":
                        from therapy.observability.telemetry import record_metric

                        record_metric(
                            "therapy_voice_signal_total",
                            1,
                            {"operation": "ice_candidate", "outcome": "rejected"},
                        )
                    elif is_post and path == _CLIENT_TELEMETRY_PATH:
                        _client_telemetry_rejected("too_large")
                    raise HTTPException(
                        status_code=413, detail=size_detail, headers=timeout_headers()
                    )
                if complete and cutoff is not None:
                    deadline.reschedule(None)
            return message

        spools: list[SpooledTemporaryFile[bytes]] = []

        async def freeing_send(message: "Message") -> None:
            if message["type"] == "http.response.start":
                if deadline.when() is not None:
                    deadline.reschedule(None)
                _close_spools(spools)
            await send(message)

        token = _request_spools.set(spools)
        if is_research_upload:
            self.research_uploads += 1
        try:
            async with deadline:
                await self.app(scope, bounded_receive, freeing_send)
        except TimeoutError:
            if not deadline.expired():
                raise
        else:
            return
        finally:
            _close_spools(spools)
            _request_spools.reset(token)
            if is_research_upload:
                self.research_uploads -= 1
        await JSONResponse(
            {"detail": deadline_detail}, status_code=408, headers=timeout_headers()
        )(scope, receive, send)


_DRAIN_TTL_S = 60.0
_DRAIN_JOIN_S = 5.0


class _DeploymentDrain:
    """Serialize local cutover requests and automatically undo an abandoned drain."""

    def __init__(self) -> None:
        self.token = secrets.token_urlsafe(32)
        self.lock = asyncio.Lock()
        self.expiry: asyncio.Task[None] | None = None

    def renew(self) -> None:
        if self.expiry is not None:
            self.expiry.cancel()
        self.expiry = asyncio.create_task(self.expire(), name="therapy-drain-expiry")

    async def expire(self) -> None:
        await asyncio.sleep(_DRAIN_TTL_S)
        async with self.lock:
            if self.expiry is asyncio.current_task():
                self.expiry = None
                await resume_active_boot()

    async def control(self, request: Request) -> JSONResponse:
        peer = request.client
        local = (peer is None and bool(os.environ.get("THERAPY_UDS", "").strip())) or (
            peer is not None and peer.host in {"127.0.0.1", "::1"}
        )
        if (
            not local or "forwarded" in request.headers or "x-forwarded-for" in request.headers
            or not secrets.compare_digest(
                request.headers.get("authorization", "").encode(), f"Bearer {self.token}".encode()
            )
        ):
            return JSONResponse({}, status_code=403)
        async with self.lock:
            if request.method == "POST":
                if SUPERVISION.draining or SUPERVISION.external_drain_active:
                    return _drain_conflict_response()
                prepared = False
                try:
                    async with asyncio.timeout(30):
                        await enter_drain_boot(SUPERVISION.route_epoch)
                        prepared = await prepare_drain_boot(join_timeout_s=_DRAIN_JOIN_S)
                finally:
                    if not prepared:
                        await resume_active_boot()
                if not prepared:
                    return _drain_conflict_response()
                self.renew()
            elif request.method == "PUT":
                if self.expiry is None:
                    return _drain_conflict_response()
                self.renew()
            elif request.method == "DELETE":
                if self.expiry is not None:
                    self.expiry.cancel()
                    self.expiry = None
                    await resume_active_boot()
            elif request.method != "GET":
                return JSONResponse({}, status_code=405)
            return JSONResponse(
                {"draining": SUPERVISION.draining, **quiescence_snapshot().to_dict()},
                headers={"Cache-Control": "no-store"},
            )


@asynccontextmanager
async def _deployment_control(handles: _ServingHandles) -> AsyncGenerator[None]:
    if SUPERVISION.boot_id is not None or SUPERVISION.standby:
        yield
        return
    drain = _DeploymentDrain()
    path = Path(f"/tmp/therapy-drain-{os.getpid()}.token")
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as token:
        token.write(drain.token.encode())
    os.replace(token.name, path)
    handles.drain = drain
    try:
        yield
    finally:
        handles.drain = None
        path.unlink(missing_ok=True)
        if drain.expiry is not None:
            drain.expiry.cancel()
            with suppress(asyncio.CancelledError):
                await drain.expiry
            SUPERVISION.draining = False
            voice_stream_hub.fence_new_turns(True)


class _InFlightHttpMiddleware:
    """Track active HTTP requests for external-supervision quiescence."""

    def __init__(self, app: "ASGIApp") -> None:
        self.app = app

    async def __call__(self, scope: "Scope", receive: "Receive", send: "Send") -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        path = scope["path"]
        drain = _serving_handles.drain if _serving_handles else None
        if path == "/_deploy/drain":
            response = await drain.control(Request(scope)) if drain else JSONResponse({}, status_code=403)
            await response(scope, receive, send)
            return
        SUPERVISION.enter_http()
        try:
            await self.app(scope, receive, send)
        finally:
            SUPERVISION.leave_http()


class _DrainAdmissionMiddleware:
    """Fence new work after account checks, keeping disconnect and destructive guards reachable."""

    def __init__(self, app: "ASGIApp") -> None:
        self.app = app

    async def __call__(self, scope: "Scope", receive: "Receive", send: "Send") -> None:
        if (
            scope["type"] == "http" and SUPERVISION.draining
            and _serving_handles is not None and _serving_handles.drain is not None
            and scope["method"] not in {"GET", "HEAD", "OPTIONS"}
        ):
            path = scope["path"]
            if (
                not path.startswith(("/api/auth/", "/_shell/"))
                and path not in {"/api/session/bootstrap", "/health", "/ready"}
                and (scope["method"], path) not in {
                    ("POST", "/api/voice/disconnect"),
                    ("POST", "/api/data/restore"),
                    ("DELETE", "/api/data"),
                }
            ):
                await JSONResponse(
                    {"detail": {"reason": "warming"}}, status_code=503, headers={"Retry-After": "5"}
                )(scope, receive, send)
                return
        await self.app(scope, receive, send)


app.add_middleware(_DrainAdmissionMiddleware)
app.add_middleware(AccountMiddleware)
app.add_middleware(limits.ExpensiveRouteGuard, limits=lambda: _expensive_limits)
app.add_middleware(_ApiBodyBoundMiddleware)
app.add_middleware(_ApiRequestEventMiddleware)
app.add_middleware(browser_headers.SecurityHeadersMiddleware)
app.add_middleware(_InFlightHttpMiddleware)


@per_account
def _store(data_dir: Path | None) -> MemoryStore:
    """Return the lazily initialized local memory store."""
    return MemoryStore(data_dir)


def _recover_voice_intakes(
    *,
    exclude_residency: ResidencySnapshot | None = None,
) -> None:
    """Recover voice work and finish writing durable observations across owner stores."""
    from therapy.database import LEGACY_DATABASE_NAME, database_path

    owner_excluded = (
        ()
        if exclude_residency is None
        else exclude_residency.sessions_for_account(DEFAULT_ACCOUNT_ID)
    )
    owner = _store()
    owner.recover_voice_intakes(exclude_sessions=owner_excluded)
    with suppress(OSError, RuntimeError, sqlite3.Error):
        _model().drain_pending_turn_observations(busy_timeout_ms=1500)
    try:
        members = member_accounts(owner.data_dir)
    except (OSError, RuntimeError, sqlite3.Error):
        return
    for account_id, _ in members:
        member_excluded = (
            ()
            if exclude_residency is None
            else exclude_residency.sessions_for_account(account_id)
        )
        try:
            root = catalog_for(owner.data_dir).active_account_root(account_id)
            if root is None or not (
                database_path(root).is_file() or (root / LEGACY_DATABASE_NAME).is_file()
            ):
                continue
            with acting_for(account_id, root):
                store = _store()
                with suppress(OSError, RuntimeError, sqlite3.Error):
                    store.recover_voice_intakes(exclude_sessions=member_excluded)
                _model().drain_pending_turn_observations(busy_timeout_ms=1500)
        except Exception:
            continue


@per_account
def _model(data_dir: Path | None) -> "UserModel":
    """Return the lazily initialized property-graph user model.

    Shares the store's data directory (both open `therapy.db`), so the review
    UI reads and edits the same graph the conversation writes.
    """
    from therapy.knowledge.user_model import UserModel

    return UserModel(data_dir)


@per_account
def _research(data_dir: Path | None) -> "ResearchKB":
    """Return the lazily initialized curated research knowledge base."""
    if os.getenv("THERAPY_TEST_MODE") == "1":
        return _acceptance_agent().research
    from therapy.knowledge.research import ResearchKB

    return ResearchKB(data_dir)


@per_account
def _insights(data_dir: Path | None) -> "InsightService":
    """Return the durable insight queue service."""
    from therapy.knowledge.insight import InsightService

    return InsightService(_model())


@per_account
def proactivity_service(data_dir: Path | None) -> "ProactivityService":
    """Return the persistent outreach service used by API and scheduler."""
    from therapy.dialogue.outreach import ProactivityService

    return ProactivityService(data_dir, model=_model())


class _EveryAccountsOutreach:
    """What the proactivity scheduler ticks: each invited account's, then the owner's.

    The owner's goes last so the queue gauges a tick leaves are his, as before.
    """

    def tick(self) -> int:
        processed = 0
        for account_id, root in member_accounts():
            try:
                with acting_for(account_id, root):
                    processed += proactivity_service().tick()
            except Exception as exc:
                from therapy.observability.logging import emit_event

                emit_event(
                    "scheduler.account_tick_failed",
                    severity=logging.ERROR,
                    component="scheduler",
                    operation="tick",
                    outcome="error",
                    error_type=type(exc).__name__,
                    exc=exc,
                )
        return processed + proactivity_service().tick()


def _notify_answer_ready(session_id: str) -> int:
    """Send the owner's answer push the voice push ledger decided on."""
    with acting_for(DEFAULT_ACCOUNT_ID, None):
        return proactivity_service().notify_answer_ready(session_id)


@per_account
def _data(data_dir: Path | None) -> "DataSovereignty":
    """Return this account's data coordinator over shared services."""
    from therapy.data import DataSovereignty

    return DataSovereignty(
        data_dir,
        store=_store(),
        model=_model(),
        research=_research(),
        proactivity=proactivity_service(),
    )


@per_account
def _acceptance_agent(data_dir: Path | None) -> "AcceptanceAgent":
    """Return the deterministic agent only when explicit test mode is active."""
    from therapy.acceptance import AcceptanceAgent

    return AcceptanceAgent(_model().data_dir)


@per_account
def _text_turn_service(data_dir: Path | None) -> "TextTurnService":
    """Return the shared production text-turn runner.

    In test mode it borrows the acceptance agent's store, model and assembled
    memory — the deterministic doubles — so a turn runs without loading a real
    embedder or reaching a provider, the same swap ``_research`` makes.
    """
    from therapy.dialogue.text_turn import TextTurnService

    if os.getenv("THERAPY_TEST_MODE") == "1":
        agent = _acceptance_agent()
        return TextTurnService(
            store=agent.store,
            model=agent.model,
            context=agent.context,
            responder=None,
            is_session_hosted=_account_hosts,
            hosting_guard=_account_hosting_lock,
        )
    return TextTurnService(
        store=_store(),
        model=_model(),
        is_session_hosted=_account_hosts,
        hosting_guard=_account_hosting_lock,
    )


def _voice_publications(session_id: str) -> list[dict[str, object]]:
    """One conversation's published answers, for the test-only lifecycle route."""
    return [
        {
            "assistant_turn_id": row.assistant_turn_id,
            "client_turn_ids": list(row.client_turn_ids),
            "published_at": row.published_at,
            "published_by": row.published_by,
        }
        for row in _store().voice_reply_publications(session_id)
    ]


def _seam_carrier() -> lifecycle_fault.WorkerSeams | None:
    """What takes a test seam to the workers, once there is one (R19)."""
    gateway = _voice_gateway
    return gateway if isinstance(gateway, lifecycle_fault.WorkerSeams) else None


def get_voice_gateway() -> VoiceGateway:
    """Hand back the voice runtime, or say the server is still starting.

    This used to build the runtime on demand, which meant the first offer after
    every restart paid for the voice stack's import — inside the request, in the
    threadpool a sync dependency resolves in, before the handler body and before
    any span the handler opens. Measured from the browser's own clock on the
    connect that pays it: 1293ms of answer, of which `voice.gateway_built`
    reported 1145ms. The budget for answering an offer is 500ms.

    Nobody was served by that wait. It bought the request nothing it could not
    have had at startup, and it charged the one person whose connection is least
    able to absorb it — whoever opens the app first after a restart, on a
    process that is busy warming models. Longer waits were recorded on busier
    machines (1573-3437ms), and the browser abandons the POST at ten seconds and
    tells the owner to check a network that is working.

    So the runtime is built at startup now, and a request that arrives before
    that finishes is told so rather than made to wait. `Retry-After` and a named
    reason, because "starting" and "broken" are different things and the client
    has to be able to tell them apart: the whole reason this refusal exists is
    that a silent wait cannot.
    """
    if _voice_recycle_failed:
        raise HTTPException(
            status_code=503,
            detail={"reason": "unavailable", "message": "Voice workers could not reload owner data."},
        )
    if _prewarm_task_failed:
        raise HTTPException(
            status_code=503,
            detail={"reason": "unavailable", "message": "Voice startup failed."},
        )
    gateway = _voice_gateway
    if gateway is None:
        raise HTTPException(
            status_code=503,
            detail={
                "reason": "warming",
                "message": "The voice stack is still starting.",
            },
            headers={"Retry-After": "1"},
        )
    return gateway


#: The offer handler's legs, in the order the handler runs them.
_OfferStage = Literal["validate", "snapshot", "negotiate"]


class _OfferLegs:
    """Per-request leg durations for one offer, rendered into `phase_ms`.

    Mutable and passed down rather than returned, for the reason
    `_NegotiatePhases` records: an offer that failed slowly is the case most
    worth reading, and a return value is not delivered on those paths.
    """

    STAGES: tuple[_OfferStage, ...] = (
        "validate",
        "snapshot",
        "negotiate",
    )

    __slots__ = ("_ms",)

    def __init__(self) -> None:
        self._ms = dict.fromkeys(self.STAGES, 0.0)

    def record(self, stage: _OfferStage, ms: float) -> None:
        self._ms[stage] = ms

    def as_field(self) -> str:
        """Render as `name=ms` pairs, zeros included.

        Every leg every time: one missing because it was fast and one missing
        because the handler never reached it are different findings. Their sum
        against `duration_ms` is the second reading — an unaccounted remainder
        is time spent between the legs, a different defect from a slow leg.
        """
        return ",".join(f"{stage}={self._ms[stage]:.0f}" for stage in self.STAGES)


@contextmanager
def _offer_leg(stage: _OfferStage, legs: _OfferLegs) -> Generator[None]:
    """Trace and time one leg of the offer handler.

    The browser measures `offer_post -> answer` and can only report that the
    total broke its budget; a breach then has to be argued about instead of
    read. These legs are what the total is made of, so the argument becomes a
    query. Span and metric are emitted together here rather than at each call
    site so the two cannot drift apart.

    `legs` carries the same durations into the handler's own `voice.offer`
    event. The metric below reaches OTLP only, and the isolated e2e servers
    export owned events only — so on precisely the runs that breach a budget,
    the metric goes nowhere and `server.log` is the only artifact kept.

    A refused clock reading records itself as such instead of becoming a
    fabricated duration -- same discipline as the turn stages.
    """
    from therapy.observability import clock
    from therapy.observability.telemetry import broad_span, record_metric

    started = clock.now()
    outcome = "success"
    try:
        with broad_span(f"offer.{stage}", component="voice", operation=stage):
            yield None
    except BaseException:
        outcome = "error"
        raise
    finally:
        elapsed = clock.measure(started)
        if elapsed is None:
            clock.record_clock_refusal()
            record_metric(
                "therapy_offer_stage_clock_incoherent_total",
                1,
                {"stage": stage, "outcome": outcome},
            )
        else:
            legs.record(stage, elapsed * 1000)
            record_metric(
                "therapy_offer_stage_duration_seconds",
                elapsed,
                {"stage": stage, "outcome": outcome},
            )


def _require_prewarm_done() -> None:
    """Refuse pre-connect fetches while the warm-up is still wedging the loop.

    Matches the JSON shape `get_voice_gateway` returns for a still-starting
    server: a named reason plus `Retry-After`, so the client treats it like the
    existing "warming" 503 it already retries through. The flag is flipped once
    the warm-up *finishes* (success or failure), so a failed prewarm can never
    wedge the gate — readiness means done, not healthy.
    """
    if not _prewarm_done:
        raise HTTPException(
            status_code=503,
            detail={
                "reason": "warming",
                "message": "The voice stack is still starting.",
            },
            headers={"Retry-After": "1"},
        )


def _add_startup_header(response: Response) -> None:
    if witness := e2e_http_witness():
        response.headers[E2E_WITNESS_HEADER] = witness


def health() -> dict[str, str]:
    return {"status": "ok", "version": __version__}


def _health_route(response: Response) -> dict[str, str]:
    _add_startup_header(response)
    return health()


def _ready_route(response: Response) -> dict[str, object]:
    report = ready()
    _add_startup_header(response)
    return report


app.add_api_route("/health", _health_route, methods=["GET"], name="health")
app.add_api_route("/ready", _ready_route, methods=["GET"], name="ready")


@app.get("/api/version")
def app_version(response: Response) -> dict[str, str]:
    response.headers["Cache-Control"] = "no-store"
    return {"shell": _shell_manifest().cache_name}


def ready() -> dict[str, object]:
    """Readiness model: bounded checks, enums only.

    External LLM/push state may degrade readiness detail but never fails
    liveness or restarts the process. No paths, errors, or IDs in the body.
    `hosts` adds counts per conversation worker: enums and integers only.
    """
    import shutil
    import socket
    import time

    checks: dict[str, str] = {}
    data_dir = Path(os.environ.get("THERAPY_DATA_DIR", "data"))
    from therapy.database import database_path

    db_path = database_path(data_dir)

    try:
        connection = sqlite3.connect(
            f"{confined_sqlite_path(db_path).resolve().as_uri()}?mode=ro",
            timeout=2.0,
            uri=True,
        )
        try:
            connection.execute("SELECT 1").fetchone()
            row = connection.execute("PRAGMA user_version").fetchone()
            checks["db"] = "ready"
            version = int(row[0]) if row else -1
            # Frozen enum: known versions only, never an arbitrary number.
            checks["schema"] = f"v{version}" if supported_memory_version(version) else "unknown"
        finally:
            connection.close()
    except sqlite3.Error:
        checks["db"] = "degraded"
        checks["schema"] = "unknown"

    try:
        db_bytes = db_path.stat().st_size if db_path.exists() else 0
        wal_path = Path(str(db_path) + "-wal")
        wal_bytes = wal_path.stat().st_size if wal_path.exists() else 0
        checks["db_size"] = "ok" if db_bytes < 1_073_741_824 else "large"
        checks["wal_size"] = "ok" if wal_bytes < 67_108_864 else "large"
    except OSError:
        checks["db_size"] = "unknown"
        checks["wal_size"] = "unknown"

    try:
        probe = data_dir / ".ready-probe"
        probe.write_text("ok")
        probe.unlink()
        free = shutil.disk_usage(data_dir).free
        checks["data_dir"] = "ready" if free > 512 * 1024 * 1024 else "degraded"
    except OSError:
        checks["data_dir"] = "degraded"

    from therapy.dialogue import outreach
    from therapy.observability.capture import capture_service
    from therapy.observability.health import registry
    from therapy.observability.telemetry import state as telemetry_state

    last_tick = outreach.last_scheduler_tick()
    if SUPERVISION.draining:
        checks["scheduler"] = "draining"
    elif last_tick is None:
        checks["scheduler"] = "starting"
    else:
        checks["scheduler"] = "ready" if time.time() - last_tick < 150 else "degraded"

    # TURN synthetic reachability: external relay state degrades detail
    # only (enum ready|unreachable), never overall readiness.
    try:
        with socket.create_connection(
            (
                os.environ.get("THERAPY_TURN_PROBE_HOST", "turn"),
                int(os.environ.get("THERAPY_TURN_PORT", "3478")),
            ),
            timeout=0.5,
        ):
            checks["turn"] = "ready"
    except OSError:
        checks["turn"] = "unreachable"

    capture = capture_service()
    checks["capture"] = (
        "ready" if capture is not None and capture.writer is not None else "degraded"
    )
    checks["telemetry"] = "ready" if telemetry_state().enabled else "disabled"
    # Whether this server can hear yet, as opposed to whether it is answering.
    # For the first half minute after a restart those are different things, and
    # a message spoken into the gap waits out the load it arrived in the middle
    # of. Test mode ships stand-ins, which are never cold.
    in_test_mode = os.getenv("THERAPY_TEST_MODE") == "1"
    checks["models"] = "disabled" if in_test_mode else _model_warmth
    # The conversation workers' current incarnations, all warm or not; test
    # mode runs them too (C2 S6).
    checks["workers"] = _workers_line()
    # Reported on its own line as well as inside "models", because the voice is
    # the one a caller waits through: it is built on the connection path, and
    # while it builds nothing else on this process runs. "models: ready" covered
    # the reply model, speech and recall and said nothing about the voice, so
    # the server announced it was ready and then stalled the next handshake for
    # four seconds loading one.
    checks["tts"] = "disabled" if in_test_mode else _voice_readiness()
    checks["voice"] = (
        "unavailable" if _prewarm_task_failed or _voice_recycle_failed
        else "ready" if _voice_gateway is not None
        else "starting"
    )
    if not in_test_mode:
        # The process the speech models run in, as its supervisor last saw it.
        supervisor = _inference_supervisor
        inference = "starting" if supervisor is None else supervisor.health
        if (
            inference == "ready"
            and supervisor is not None
            and not supervisor.models_ready
        ):
            inference = "degraded"  # Speech can serve while recall is missing.
        checks["inference"] = inference
    components = registry().snapshot()
    for name, snapshot in components.items():
        if name != "ser":
            checks[f"component.{name}"] = str(snapshot["state"])

    states = frozenset(checks.values())
    status = (
        "unavailable"
        if "unavailable" in states
        else "degraded"
        if "degraded" in states
        else "ready"
    )
    from therapy.perception.ser_switch import emotion_enabled

    if emotion_enabled(os.environ):
        checks["component.ser"] = str(components.get("ser", {}).get("state", "starting"))
    body: dict[str, object] = {
        "status": status,
        "checks": checks,
    }
    if _voice_reload_reason is not None:
        body["voice_reload_reason"] = _voice_reload_reason
    # What each worker holds now, beside `checks` so that stays enum only.
    gateway = _voice_gateway
    if isinstance(gateway, ReportsHosts):
        body["hosts"] = [host.as_readiness() for host in gateway.host_lanes()]
    return body


@contextmanager
def _audit(operation: str, component: str = "data") -> Generator[None, None, None]:
    """Minimal content-free audit event for destructive/research/data
    operations; never IDs, names, paths, or payloads.

    Exactly one terminal event fires AFTER the wrapped operation resolves,
    with a bounded outcome — a validation reject or crash must never be
    recorded as success."""
    from therapy.observability.logging import emit_event

    outcome = "success"
    try:
        yield
    except HTTPException as exc:
        outcome = "rejected" if exc.status_code < 500 else "error"
        raise
    except Exception:
        outcome = "error"
        raise
    finally:
        emit_event(
            "owner.audit",
            component=component,
            operation=operation,
            outcome=outcome,
        )


def _read_rows(route_class: str, count: int) -> None:
    """Bounded result-count evidence for read routes.

    Only the frozen route class and count bucket become labels — no
    filters, SQL, content, or IDs."""
    from therapy.observability.model import count_bucket
    from therapy.observability.telemetry import record_metric

    record_metric(
        "therapy_http_read_rows_total",
        1,
        {"route_class": route_class, "bucket": count_bucket(count)},
    )


@dataclass(frozen=True, slots=True)
class SessionResolution:
    """Offer-time session identity and whether its durable row may be absent."""

    session_id: str | None
    resumed: bool
    persona: str | None = None
    materialization_capability: object | None = None


def resolve_session(
    store: MemoryStore,
    *,
    new_session: bool,
    explicit: str | None,
    ephemeral: EphemeralSession | None = None,
    unused: EphemeralSession | None = None,
) -> SessionResolution:
    """Resolve which stored session a new connection will land in.

    Mirrors run_bot's resume logic so the offer response can tell the client
    up front which session it is joining. The client then loads that
    transcript over HTTP instead of waiting for the data-channel `session`
    replay — pipecat clears its outbound queue and disables it if the data
    channel is slow to open (10 s), which is exactly what happens on the
    phone over the TURN relay, so the replay was silently dropped and the
    resumed transcript never rendered (field test 2026-07-10).

    Returns the resolved session id (None for a fresh session) and whether
    connecting resumes it. `ephemeral` is what the gateway knows of `explicit`
    with no row yet, read first: a row that appears after that read wins here.
    `unused` opens a well-formed `explicit` no one holds as itself, empty, so
    work a page kept for it keeps its conversation. A deleted conversation's id
    is never opened again.
    """
    if explicit:
        if store.session_deleted(explicit):
            return SessionResolution(None, False)
        if store.has_session(explicit):
            return SessionResolution(
                explicit, True, persona=store.session_persona(explicit)
            )
        # Asked again: the durable read outranks a snapshot of the ephemeral one.
        if store.has_session(explicit):
            return SessionResolution(
                explicit, True, persona=store.session_persona(explicit)
            )
        if ephemeral is not None:
            return SessionResolution(
                explicit,
                True,
                persona=ephemeral.persona,
                materialization_capability=ephemeral,
            )
        if unused is not None and _is_conversation_id(explicit):
            return SessionResolution(
                explicit,
                False,
                persona=unused.persona,
                materialization_capability=unused,
            )
        return SessionResolution(None, False)
    if new_session:
        return SessionResolution(None, False)
    resumed = store.resume_candidate(resume_window_secs())
    return SessionResolution(
        resumed,
        resumed is not None,
        persona=store.session_persona(resumed) if resumed is not None else None,
    )


def _is_conversation_id(value: str) -> bool:
    try:
        return uuid.UUID(hex=value).hex == value
    except ValueError:
        return False


def _read_offer_snapshot(
    *,
    explicit: str | None,
    ephemeral: EphemeralSession | None,
    unused: EphemeralSession | None = None,
) -> tuple[SessionResolution, "SessionStateMessage"]:
    """Read target, persona, transcript and intake statuses in one WAL view."""
    store = _store()

    def read_view() -> tuple[SessionResolution, "SessionStateMessage"]:
        with store.read_snapshot():
            resolution = resolve_session(
                store,
                new_session=False,
                explicit=explicit,
                ephemeral=ephemeral,
                unused=unused,
            )
            session = resolution.session_id
            if session is not None and resolution.materialization_capability is None:
                turns = store.session_transcript(session, limit=SESSION_STATE_LIMIT)
                intakes = store.session_voice_intakes(
                    session, limit=SESSION_STATE_LIMIT
                )
            else:
                turns, intakes = [], []
            generation = store.transcript_generation()
            watermark = (
                store.publication_watermark(session) if session is not None else 0
            )
        return resolution, session_state_message(
            session or "",
            resolution.resumed,
            turns,
            voice_intakes=intakes,
            owner_generation=generation,
            publication_watermark=watermark,
        )

    try:
        snapshot = read_view()
        resolution = snapshot[0]
        if explicit and (
            resolution.session_id is None
            or resolution.materialization_capability is not None
        ):
            # Recheck a miss in a new view: a just-materialized row outranks the loop's capability.
            return read_view()
        return snapshot
    finally:
        # A restore can replace the database inode between offers.
        store.invalidate_connections()


@app.post(_OFFER_PATH)
async def offer(
    request: Request,
    gateway: Annotated[VoiceGateway, Depends(get_voice_gateway)],
    client_id: Annotated[
        str | None,
        Query(
            min_length=1,
            max_length=MAX_OFFER_CLIENT_ID_CHARS,
            pattern=OFFER_CLIENT_ID_PATTERN,
        ),
    ] = None,
    seq: Annotated[int | None, Query(ge=0)] = None,
    answer_shown: Annotated[Literal["1"] | None, Query()] = None,
) -> dict[str, object]:
    """SDP offer → answer; the new connection preempts the previous pipeline.

    `?new_session=1` skips reconnect-resume so the pipeline always opens a
    fresh session — test scripts need isolated sessions; real clients
    resume an interrupted one. `?session=<id>` continues that
    specific session (the history browser's explicit choice).
    `&left=<id>` names the conversation a new one was asked for from: that ends it,
    and coming back continues nothing the person said before asking.
    `?client_id=<page>&seq=<attempt>` lets the gateway reject an older request
    from the same page when network completion order differs from start order.
    `&answer_shown=1` says the page acks each answer it proves it showed, so main
    shows it a landing and pushes only if no ack comes (C2 §5.4); it rides the
    page's token, so it needs `client_id` and `seq`.

    The answer carries `session_id`/`resumed` so the client can load the
    transcript over HTTP; the resolved id is also what run_bot joins, so the
    two never disagree.
    """
    from therapy.observability import clock
    from therapy.observability.logging import emit_event
    from therapy.observability.telemetry import record_metric

    global _offers_being_admitted
    legs = _OfferLegs()
    started = clock.now()
    outcome = "success"
    admitted = False
    try:
        # Gated on the warm-up finishing so the first offer after a restart
        # never lands mid-freeze on a loop a model prewarm has wedged — it
        # retries the 503 through the client's existing offer retry rather than
        # aborting the connect.
        _require_prewarm_done()
        if SUPERVISION.draining:
            raw_epoch = request.headers.get("x-therapy-route-epoch", "").strip()
            pre_switch = raw_epoch.isdigit() and int(raw_epoch) < SUPERVISION.route_epoch
            if not pre_switch and _gateway_account() not in residency_snapshot().accounts:
                raise HTTPException(
                    status_code=503,
                    detail="warming",
                    headers={"Retry-After": "1"},
                )
        # Checked and counted with no await between, so a restore or delete-all
        # either froze first (this offer waits) or sees it (and is refused).
        _require_no_destructive_operation()
        _offers_being_admitted += 1
        admitted = True
        if (client_id is None) != (seq is None):
            raise HTTPException(
                status_code=422,
                detail="client_id and seq must be provided together",
            )
        if answer_shown is not None and client_id is None:
            raise HTTPException(
                status_code=422,
                detail="answer_shown needs the page's client_id and seq",
            )
        ordering = (
            OfferOrderingToken(
                client_id=client_id, sequence=seq, shows_ack=answer_shown is not None
            )
            if client_id is not None and seq is not None
            else None
        )

        # Stage children isolate validation, snapshot and negotiation.
        try:
            with _offer_leg("validate", legs):
                content_length = request.headers.get("content-length")
                if content_length is not None:
                    try:
                        if int(content_length) > MAX_OFFER_BODY_BYTES:
                            raise HTTPException(
                                status_code=413, detail="Offer body is too large"
                            )
                    except ValueError:
                        raise HTTPException(
                            status_code=400, detail="Invalid Content-Length"
                        ) from None
                try:
                    async with asyncio.timeout(_OFFER_BODY_DEADLINE_S):
                        body = await request.body()
                except TimeoutError:
                    raise HTTPException(
                        status_code=408, detail="Offer body did not arrive in time"
                    ) from None
                if len(body) > MAX_OFFER_BODY_BYTES:
                    raise HTTPException(
                        status_code=413, detail="Offer body is too large"
                    )
                try:
                    payload = json.loads(body)
                except (json.JSONDecodeError, RecursionError, UnicodeDecodeError):
                    raise HTTPException(
                        status_code=400, detail="Invalid JSON body"
                    ) from None
                try:
                    webrtc_offer = WebRTCOffer.from_payload(payload)
                except InvalidOffer as exc:
                    raise HTTPException(status_code=422, detail=str(exc)) from exc
        except HTTPException:
            record_metric("therapy_offers_total", 1, {"outcome": "rejected"})
            raise

        new_session = request.query_params.get("new_session") == "1"
        explicit = request.query_params.get("session")
        if new_session and not explicit:
            left = request.query_params.get("left")
            reader = getattr(request.app.state, "offer_snapshot_reader", None)

            def _record_fresh_new() -> None:
                store = _store()
                _record_ended_by_person(
                    left if left and store.has_session(left) else None,
                    for_new=True,
                    store=store,
                )

            if isinstance(reader, OfferSnapshotReader):
                await reader.read(_record_fresh_new)
            else:
                await asyncio.to_thread(_record_fresh_new)
            resolution = SessionResolution(None, False)
            state = session_state_message("", False, [])
        else:
            reader = getattr(request.app.state, "offer_snapshot_reader", None)
            if not isinstance(reader, OfferSnapshotReader):
                raise HTTPException(status_code=503, detail="Offer reader unavailable")
            # Capture the loop-owned capability before giving the reader its view.
            ephemeral = (
                gateway.ephemeral_session(explicit, account_id=_gateway_account())
                if explicit and isinstance(gateway, ReportsSessions)
                else None
            )
            unused = (
                EphemeralSession(request.query_params.get("persona") or None)
                if explicit and isinstance(gateway, ReportsSessions)
                else None
            )
            with _offer_leg("snapshot", legs):
                resolution, state = await reader.read(
                    partial(
                        _read_offer_snapshot,
                        explicit=explicit,
                        ephemeral=ephemeral,
                        unused=unused,
                    )
                )
        resolved, resumed = resolution.session_id, resolution.resumed
        # Persona rides the request additively, a query param like session
        # selection. A fresh conversation takes the client's pick; a resumed one
        # keeps the character it was opened as, whatever the picker now reads.
        from therapy.dialogue.persona import persona_for

        requested_persona = request.query_params.get("persona") or None
        if resolved is None:
            effective_persona = requested_persona
        else:
            effective_persona = resolution.persona
        # The resolved id the conversation is (and will keep) — so the client can
        # render its transcript under the persona that spoke it, whatever it last
        # picked. session_persona already resolves; persona_for defaults a fresh pick.
        answer_persona = persona_for(effective_persona).id
        _require_no_destructive_operation()
        signed_in = current_account.get()
        try:
            with _offer_leg("negotiate", legs):
                answer = await gateway.negotiate(
                    webrtc_offer,
                    SessionTarget(
                        session_id=resolved,
                        new_session=resolved is None,
                        persona=effective_persona,
                        materialization_capability=(
                            resolution.materialization_capability
                        ),
                        sign_in=None if signed_in is None else signed_in.session_id,
                        crisis_country=_request_crisis_country(request),
                        account_id=_gateway_account(),
                        data_dir=None if signed_in is None else signed_in.data_dir,
                    ),
                    ordering=ordering,
                )
        except ConnectionConflict as exc:
            record_metric("therapy_offers_total", 1, {"outcome": "conflict"})
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except InvalidOffer as exc:
            record_metric("therapy_offers_total", 1, {"outcome": "rejected"})
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except VoiceWarming as exc:
            record_metric("therapy_offers_total", 1, {"outcome": "unavailable"})
            raise HTTPException(
                status_code=503,
                detail={
                    "reason": "warming",
                    "message": str(exc),
                    **({"full": True} if isinstance(exc, VoiceFull) else {}),
                },
                headers={"Retry-After": "1"},
            ) from exc
        except VoiceUnavailable as exc:
            record_metric("therapy_offers_total", 1, {"outcome": "unavailable"})
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        if signed_in is not None:
            _bind_peer(answer.pc_id, signed_in.session_id, _gateway_account())
        record_metric(
            "therapy_offers_total", 1, {"outcome": "resumed" if resumed else "fresh"}
        )
        return {
            **answer.as_payload(),
            "session_id": resolved,
            "resumed": state["resumed"],
            "turns": state["turns"],
            "persona": answer_persona,
            "owner_generation": state.get("owner_generation"),
            "publication_watermark": state.get("publication_watermark"),
            **(
                {"voice_intakes": state["voice_intakes"]}
                if resolved is not None
                else {}
            ),
        }
    except HTTPException as exc:
        outcome = "rejected" if exc.status_code < 500 else "error"
        raise
    except BaseException:
        outcome = "error"
        raise
    finally:
        if admitted:
            # Answered or not, it is past the point a destructive operation must
            # wait for: an answered peer counts in the gateway's own lanes.
            _offers_being_admitted -= 1
        # Handler-only. The ASGI stamps separately bracket serialization and send.
        elapsed = clock.measure(started)
        if elapsed is None:
            clock.record_clock_refusal()
        duration_ms = None if elapsed is None else elapsed * 1000
        phase_ms = legs.as_field()
        stamp_offer("handler_complete", duration_ms=duration_ms, phase_ms=phase_ms)
        emit_event(
            "voice.offer",
            component="voice",
            operation="offer",
            outcome=outcome,
            duration_ms=duration_ms,
            phase_ms=phase_ms,
            http_route="/api/offer",
        )


_PEER_SIGN_INS_KEPT = 256
#: Each offered peer's sign-in and the account it was offered for.
_peer_sign_ins: dict[str, tuple[str, str]] = {}


def _peer_sign_in(pc_id: str) -> str | None:
    bound = _peer_sign_ins.get(pc_id)
    return None if bound is None else bound[0]


def _peer_admits(pc_id: str) -> bool:
    """Whether the sign-in that offered this call is still signed in and unlocked."""
    session_id = _peer_sign_in(pc_id)
    return session_id is not None and not catalog_for().session_locked(session_id)


def _peer_uses(pc_id: str) -> None:
    session_id = _peer_sign_in(pc_id)
    if session_id is not None:
        catalog_for().note_use(session_id)


def _bind_peer(pc_id: str, session_id: str, account_id: str) -> None:
    """Remember which sign-in offered a peer, so only it may end that peer locked,
    and for which account, so no other account reaches it."""
    _peer_sign_ins.pop(pc_id, None)
    _peer_sign_ins[pc_id] = (session_id, account_id)
    while len(_peer_sign_ins) > _PEER_SIGN_INS_KEPT:
        del _peer_sign_ins[next(iter(_peer_sign_ins))]


def _refuse_another_accounts_peer(pc_id: str | None) -> None:
    """Another account's call is no call of the caller's. Past the peers kept here,
    the gateway reads only the caller's account's routes."""
    if current_account.get() is None:
        return
    bound = None if pc_id is None else _peer_sign_ins.get(pc_id)
    if bound is not None and bound[1] != _gateway_account():
        raise HTTPException(status_code=404, detail="Peer not found")


def _refuse_unless_own_peer(pc_id: str | None, seq: int | None) -> None:
    signed_in = current_account.get()
    if signed_in is None or not signed_in.locked:
        return
    if pc_id is None or seq is not None or _peer_sign_in(pc_id) != signed_in.session_id:
        raise HTTPException(status_code=423, detail="locked")


@app.post("/api/voice/candidate")
async def add_voice_candidate(
    request: Request,
    pc_id: Annotated[str, Query(min_length=1, max_length=256)],
    gateway: Annotated[VoiceGateway, Depends(get_voice_gateway)],
) -> dict[str, bool]:
    """Attach one ICE candidate to a peer whose offer has already been answered.

    The client posts the offer as soon as it has a local description and sends
    its candidates here as they are gathered, so waiting for a TURN allocation
    no longer sits in front of everything the server does to answer.

    `{"attached": false}` is a normal outcome, not a failure: candidates for a
    peer that has since been replaced arrive here all the time, and a client
    that treated them as errors would tear down the connection that superseded
    them.
    """
    from therapy.observability.telemetry import record_metric

    def reject(status_code: int, detail: str, outcome: str) -> HTTPException:
        record_metric(
            "therapy_voice_signal_total",
            1,
            {"operation": "ice_candidate", "outcome": outcome},
        )
        return HTTPException(status_code=status_code, detail=detail)

    content_length = request.headers.get("content-length")
    if content_length is not None:
        try:
            if int(content_length) > MAX_CANDIDATE_BODY_BYTES:
                raise reject(413, "Candidate body is too large", "rejected")
        except ValueError:
            raise reject(400, "Invalid Content-Length", "rejected") from None
    body = await request.body()
    if len(body) > MAX_CANDIDATE_BODY_BYTES:
        raise reject(413, "Candidate body is too large", "rejected")
    try:
        payload = json.loads(body)
    except (json.JSONDecodeError, RecursionError, UnicodeDecodeError):
        raise reject(400, "Invalid JSON body", "rejected") from None
    try:
        candidate = WebRTCIceCandidate.from_payload(payload)
    except InvalidCandidate as exc:
        raise reject(422, str(exc), "rejected") from exc

    _refuse_another_accounts_peer(pc_id)
    try:
        attached = await gateway.add_ice_candidate(
            pc_id, candidate, account_id=_gateway_account()
        )
    except InvalidCandidate as exc:
        raise reject(422, str(exc), "rejected") from exc
    except VoiceUnavailable as exc:
        raise reject(503, str(exc), "unavailable") from exc
    record_metric(
        "therapy_voice_signal_total",
        1,
        {
            "operation": "ice_candidate",
            "outcome": "attached" if attached else "stale",
        },
    )
    return {"attached": attached}


@lru_cache(maxsize=1)
def _pause_lane() -> tuple[ThreadPoolExecutor, asyncio.BoundedSemaphore]:
    return ThreadPoolExecutor(max_workers=1, thread_name_prefix="smart-turn"), asyncio.BoundedSemaphore(1)


@dataclass
class _PauseTiming:
    queue_wait_ms: float | None = 0
    voice_timing_read_ms: float | None = 0
    infer_ms: float | None = 0


def _pause_ms(start: float) -> float | None:
    from therapy.observability import clock

    elapsed = clock.measure(start)
    if elapsed is None:
        clock.record_clock_refusal()
        return None
    return elapsed * 1000


async def _predict_voice_pause(
    pcm: bytes, *, mulaw: bool = False, compand: bool = False, stats: _PauseTiming | None = None,
) -> tuple[bool, float]:
    from therapy.integrations.pipecat import pipeline
    from therapy.observability import clock

    phases = stats or _PauseTiming()
    executor, slot = _pause_lane()
    queued = clock.now()

    def predict() -> tuple[bool, float]:
        phases.queue_wait_ms = _pause_ms(queued)
        audio = pipeline.encode_mulaw_pcm16(pcm) if compand else pcm
        if mulaw or compand:
            audio = pipeline.decode_mulaw_pcm16(audio)
        reading = clock.now()
        try:
            timing = _store().get_voice_timing()
        finally:
            phases.voice_timing_read_ms = _pause_ms(reading)
        inferring = clock.now()
        try:
            if timing == "normal":
                return pipeline.predict_turn_completion(audio)
            return pipeline.predict_turn_completion(audio, timing=timing)
        finally:
            phases.infer_ms = _pause_ms(inferring)

    try:
        async with asyncio.timeout(0.150):
            await slot.acquire()
    except TimeoutError:
        phases.queue_wait_ms = _pause_ms(queued)
        raise
    try:
        future = asyncio.get_running_loop().run_in_executor(executor, copy_context().run, predict)
    except BaseException:
        slot.release()
        raise
    # Disconnect cancels the waiter, not the native call that owns the slot.
    future.add_done_callback(lambda _: slot.release())
    return await asyncio.shield(future)


@app.post(_TURN_CHECK_PATH, response_model=dict[str, str | float])
async def voice_turn_complete(request: Request) -> dict[str, str | float] | Response:
    """Judge a hands-free pause from up to 8 s of 16 kHz mono PCM16 or G.711 µ-law."""
    from therapy.observability import clock
    from therapy.observability.logging import emit_event

    stats = _PauseTiming()
    body = bytearray()
    body_read_ms = 0.0
    status = 499
    decision = "unavailable"
    try:
        media_type = _turn_check_media_type(request.headers.get("content-type", ""))
        mulaw = media_type == _TURN_CHECK_MULAW
        if not mulaw and media_type != "application/octet-stream":
            raise HTTPException(status_code=415, detail="Expected application/octet-stream or audio/pcmu")
        reading = clock.now()
        try:
            async for chunk in request.stream():
                body.extend(chunk)
                if len(body) > _turn_check_body_limit(media_type):
                    raise HTTPException(status_code=413, detail="More than 8 s of audio")
        except ClientDisconnect:
            return Response(status_code=499)
        finally:
            body_read_ms = _pause_ms(reading)
        if not body or (not mulaw and len(body) % 2):
            raise HTTPException(status_code=400, detail="Expected audio" if mulaw else "Expected 16-bit PCM")
        try:
            complete, probability = await _predict_voice_pause(bytes(body), mulaw=mulaw, stats=stats)
        except Exception as exc:
            raise HTTPException(status_code=503, detail="Turn check unavailable") from exc
        status = 200
        decision = "commit" if complete else "extend"
        return {"decision": decision, "probability": probability}
    except HTTPException as exc:
        status = exc.status_code
        raise
    finally:
        emit_event(
            "voice.turn_check", component="voice", operation="voice_turn_complete",
            outcome="success" if status == 200 else "cancelled" if status == 499 else "failed",
            http_route=_TURN_CHECK_PATH, status=status, decision=decision, body_bytes=len(body),
            body_read_ms=body_read_ms, queue_wait_ms=stats.queue_wait_ms, infer_ms=stats.infer_ms,
            voice_timing_read_ms=stats.voice_timing_read_ms,
        )


@app.post("/api/voice/disconnect")
async def disconnect_voice(
    gateway: Annotated[VoiceGateway, Depends(get_voice_gateway)],
    pc_id: Annotated[str | None, Query(max_length=256)] = None,
    owner_left: bool = False,
    pending_turn: Annotated[list[str] | None, Query()] = None,
    client_id: Annotated[
        str | None,
        Query(
            min_length=1,
            max_length=MAX_OFFER_CLIENT_ID_CHARS,
            pattern=OFFER_CLIENT_ID_PATTERN,
        ),
    ] = None,
    seq: Annotated[int | None, Query(ge=0)] = None,
    ended: bool | None = None,
    session: Annotated[str | None, Query(max_length=64)] = None,
) -> dict[str, bool]:
    """End only the caller's current peer, leaving the voice runtime reusable.

    `owner_left=true` (the hidden-page/background path) signals that the owner
    stopped listening and any in-flight or freshly completed answer is to be
    delivered by background push before the peer is torn down — the AC-8
    detached-answer path. Under owner_left, `pc_id` is OPTIONAL: a reconnect can
    leave the client's local peer id null (VERIFICATION AC-8c run10), and the
    CURRENT live pipeline is the unambiguous "my current conversation" to detach
    from. Without owner_left, `pc_id` is required and the disconnect is a silent
    cancel, which is what a user deliberately pressing end-conversation expects.

    `client_id` names the page, as its offers do (C2 §5.1). An owner-left from a
    page carries `seq` too, how far its attempts had got, and ends that page's
    conversations only; a plain hang-up carries `client_id` alone, as a
    cross-check of the peer it names.

    `ended=true` is the person ending the conversation (`session`, where the peer
    has already gone), `ended=false` a hang-up for any other reason. A page from
    before `ended` never says which, and coming back continued neither.
    """
    from therapy.observability.telemetry import record_metric

    if not owner_left and not pc_id:
        raise HTTPException(status_code=422, detail="pc_id is required")
    if seq is not None and not owner_left:
        raise HTTPException(status_code=422, detail="seq names an owner-left only")
    if owner_left and (client_id is None) != (seq is None):
        raise HTTPException(
            status_code=422,
            detail="an owner-left names its page with client_id and seq together",
        )
    _refuse_another_accounts_peer(pc_id)
    _refuse_unless_own_peer(pc_id, seq)
    page = None if client_id is None else PageRef(client_id=client_id, sequence=seq)
    pending_turn_ids = tuple(pending_turn or ())
    if len(pending_turn_ids) > 64 or any(
        not turn_id or len(turn_id) > 256 for turn_id in pending_turn_ids
    ):
        raise HTTPException(status_code=422, detail="invalid pending_turn")
    if not owner_left and ended is not False:
        in_peer = (
            gateway.session_of_peer(_gateway_account(), pc_id)
            if pc_id and isinstance(gateway, NamesPeerSessions)
            else None
        )

        def _record_disconnect_end() -> None:
            store = _store()
            target = in_peer
            if target is None and session is not None and store.has_session(session):
                target = session
            _record_ended_by_person(target, store=store)

        await asyncio.to_thread(_record_disconnect_end)

    try:
        disconnected = await gateway.disconnect(
            pc_id,
            owner_left=owner_left,
            pending_turn_ids=pending_turn_ids,
            wait_for_departure=False,
            page=page,
            account_id=_gateway_account(),
        )
    except VoiceUnavailable as exc:
        record_metric(
            "therapy_voice_signal_total",
            1,
            {"operation": "disconnect", "outcome": "unavailable"},
        )
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    record_metric(
        "therapy_voice_signal_total",
        1,
        {
            "operation": "disconnect",
            "outcome": "disconnected" if disconnected else "stale",
        },
    )
    return {"disconnected": disconnected}


@app.get("/api/ice-config")
def ice_config() -> dict[str, object]:
    """TURN credentials for the compose relay.

    NOT gated on the warm-up. It was, to keep the client off a loop a model
    prewarm had frozen — but this handler reads environment variables, and the
    2026-08-30 gate measured what the gate costs when the loop is healthy:
    ten seconds of 503s served in under 45ms each, the voice stack finishing
    1.4s after the browser had spent its last connect attempt. The gate cannot
    help in the case it was written for either, because a frozen loop cannot
    run this handler to refuse. The client's own 5s fetch timeout covers that.

    The client builds the URL itself from the page's hostname —
    `turn:<host>:<port>` — so the same config works on localhost, LAN,
    and the tailnet. Credentials are static (tailnet-only exposure; the
    VPN identity is the auth boundary for the MVP).
    """
    from therapy.observability.telemetry import record_metric

    record_metric(
        "therapy_voice_signal_total",
        1,
        {"operation": "ice_config", "outcome": "success"},
    )
    turn_user = os.environ.get("THERAPY_TURN_USER", "therapy")
    turn_credential = os.environ.get("THERAPY_TURN_PASSWORD", "therapy-local")
    turn_host = os.environ.get("THERAPY_TURN_HOST", "")
    # Primary relay (compose `turn:`). A second instance (`turn2:`) carries the
    # same credentials on a different control port; ICE fans out across both so a
    # single relay's transient failure cannot force the attempt-1 teardown that
    # AC-17/AC-10 forbid. Both share one host (wherever this page came from, or
    # the override the deployment set), and differ only by port.
    turn_port = int(os.environ.get("THERAPY_TURN_PORT", "3478"))
    turn_port_2 = int(os.environ.get("THERAPY_TURN_PORT_2", "3479"))
    endpoints = [{"host": turn_host, "port": turn_port}]
    if turn_port_2 != turn_port:
        endpoints.append({"host": turn_host, "port": turn_port_2})
    return {
        "username": turn_user,
        "credential": turn_credential,
        "port": turn_port,
        # Normally the relay answers on the same host that served this page, and
        # the client is right to assume so. Where it does not — a deployment that
        # puts the relay somewhere else, or a browser running inside a container
        # whose loopback is not the host's — say the name outright, because a
        # relay dialled at the wrong host gathers no candidate and simply hangs.
        # Empty means "wherever this page came from" and changes nothing.
        "host": turn_host,
        # The redundancy set ICE actually dials. Older clients ignore this and use
        # `host`/`port` alone; it is additive, not a breaking change.
        "endpoints": endpoints,
    }


def _transcript_account(request: Request) -> None:
    expected = request.headers.get("X-Therapy-Account")
    account = current_account.get()
    if expected is not None and expected != (account.account_id if account else "local"):
        raise HTTPException(status_code=403, detail="Conversation belongs to a different account")


@app.get("/api/resumable", dependencies=[Depends(_transcript_account)])
def resumable(x_therapy_tail: Annotated[str | None, Header()] = None) -> dict[str, object]:
    """Whether connecting now would resume a session.

    The client labels its connect button accordingly — "Resume" must not
    look like "Start", or a user expecting a fresh conversation lands in
    an old one unawares.
    """
    from therapy.observability.telemetry import record_metric

    store = _store()
    with store.read_snapshot():
        candidate = store.resume_candidate(resume_window_secs())
        result: dict[str, object] = {"session_id": candidate}
        if x_therapy_tail is not None:
            active, previous = store.landing_sessions(candidate)
            result["previous"] = previous
            result["landing"] = (
                _session_read(store, active, tail=x_therapy_tail) if active is not None else None
            )
    record_metric(
        "therapy_voice_signal_total",
        1,
        {
            "operation": "resumable",
            "outcome": "resumable" if candidate else "none",
        },
    )
    return result


def _session_summary(
    session: RowDict,
    stats: tuple[int, str],
    voice_intake_count: int,
    snippet: Snippet | None,
) -> dict[str, object]:
    """One row of the review list: the session, its size, and its last line."""
    turn_count, last_text = stats
    summary: dict[str, object] = dict(session)
    summary["turn_count"] = turn_count
    summary["voice_intake_count"] = voice_intake_count
    summary["preview"] = str(last_text)[:240] if turn_count else ""
    # SQLite keeps the flag as 0/1; the client groups on a real boolean.
    summary["pinned"] = bool(session.get("pinned"))
    if snippet is not None:
        summary["snippet"] = snippet.as_dict()
    return summary


@app.get("/api/sessions")
def sessions(q: str | None = None) -> dict[str, list[dict[str, object]]]:
    """Return session summaries with turn counts for the review UI.

    `q` filters to conversations whose title or **message text** matches, case-
    and diacritic-insensitively, **best match first** — someone searching a word
    is looking for the conversation that was about it, not the most recent one
    to mention it. A match inside a conversation carries a `snippet`: the line
    it was found in, plus the ranges to emphasise. Searching a word you remember
    saying mid-conversation is the whole point, and a hit whose title looks
    unrelated is confusing without it.

    Without `q` the response is exactly what it has always been, newest first.
    """
    store = _store()
    query = normalize_query(q)
    by_id = {str(session["id"]): session for session in store.sessions()}
    if query:
        found = [
            (by_id[session_id], snippet)
            for session_id, snippet in store.search_sessions(query)
            if session_id in by_id
        ]
    else:
        found = [(session, None) for session in by_id.values()]
    # Two aggregate passes for the whole list, not one turns-table read per
    # session — that loop was an N+1 whose scans grew with the whole archive.
    stats = store.turn_summary_stats()
    voice_intake_counts = store.viable_voice_intake_counts()
    session_rows = [
        _session_summary(
            session,
            stats.get(str(session["id"]), (0, "")),
            voice_intake_counts.get(str(session["id"]), 0),
            snippet,
        )
        for session, snippet in found
    ]
    _read_rows("sessions", len(session_rows))
    return {"sessions": session_rows}


def _client_turns(turns: Sequence[RowDict]) -> list[dict[str, object]]:
    """Shape stored turns for the review UI.

    Exposes whether a turn has archived audio (so the client can offer a
    playback control) without leaking the host filesystem path the store
    keeps internally.
    """
    fields = ("id", "session_id", "ts", "role", "modality", "language", "text")
    shaped: list[dict[str, object]] = []
    for turn in turns:
        row: dict[str, object] = {key: turn[key] for key in fields}
        if turn.get("client_turn_id"):
            row["client_turn_id"] = turn["client_turn_id"]
        if turn.get("retry_user_turn_id"):
            row["retry_user_turn_id"] = turn["retry_user_turn_id"]
        if turn.get("covered_by_reply"):
            row["covered_by_reply"] = turn["covered_by_reply"]
        if turn.get("answers_turn_id"):
            row["answers_turn_id"] = turn["answers_turn_id"]
        if type(position := turn.get("presentation_seq")) is int:
            row["presentation_seq"] = position
        row["has_audio"] = bool(turn.get("audio_path"))
        row["peaks"] = turn.get("peaks") or None
        if row["has_audio"] and isinstance(duration := turn.get("audio_duration_ms"), int):
            row["audio_duration_ms"] = duration
        shaped.append(row)
    return shaped


_SQLITE_INTEGER_MAX: Final = 2**63 - 1
#: Rows a delta read may name; a page holding more unsettled than this reads it all.
_SESSION_DELTA_NAMED_MAX: Final = 64


def _session_cursor(cursor: str | None) -> tuple[str, int, int] | None:
    """`<generation>.<turn id>.<intake ordinal>`, as an earlier read returned it."""
    parts = (cursor or "").split(".")
    if len(parts) != 3 or not all(part.isascii() and part.isdecimal() for part in parts[1:]):
        return None
    turn, ordinal = int(parts[1]), int(parts[2])
    # Beyond SQLite's INTEGER no row can carry it.
    if turn > _SQLITE_INTEGER_MAX or ordinal > _SQLITE_INTEGER_MAX:
        return None
    return parts[0], turn, ordinal


@app.get("/api/sessions/{session_id}", dependencies=[Depends(_transcript_account)])
def session_detail(
    session_id: str,
    after: str | None = None,
    turn: Annotated[list[int] | None, Query()] = None,
    intake: Annotated[list[str] | None, Query()] = None,
    before: Annotated[int | None, Query(ge=1, le=_SQLITE_INTEGER_MAX)] = None,
    x_therapy_tail: Annotated[str | None, Header()] = None,
) -> dict[str, object]:
    """Return the session, ordered turns and durable intakes from one WAL view.

    Every read returns a `cursor`. A read naming it as `after` gets a delta: the
    turns and intakes stored since, the intakes still in progress or retryable, the turns and
    intakes it names, and the replies of the intakes returned. Turn ids and intake
    ordinals only grow and their rows go only with the session, so a cursor whose
    rows this session no longer holds, or from another generation, gets the full read.
    """
    store = _store()
    if after and (before is not None or x_therapy_tail is not None):
        raise HTTPException(status_code=422, detail="A delta cannot also request a history page")
    with store.read_snapshot():
        return _session_read(store, session_id, after, turn, intake, before, x_therapy_tail)


def _session_read(
    store: MemoryStore,
    session_id: str,
    after: str | None = None,
    turn: list[int] | None = None,
    intake: list[str] | None = None,
    before: int | None = None,
    tail: str | None = None,
) -> dict[str, object]:
    named_turns = turn or []
    named_intakes = intake or []
    since = _session_cursor(after)
    if len(named_turns) > _SESSION_DELTA_NAMED_MAX or len(named_intakes) > _SESSION_DELTA_NAMED_MAX:
        since = None
    # The fence wins over a row beside it (an archive an older build installed).
    if store.session_deleted(session_id):
        raise HTTPException(status_code=404, detail="Session deleted")
    session = store.session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")
    generation = store.transcript_generation()
    if since is not None and (
        since[0] != generation or not store.holds_conversation_marks(session_id, since[1], since[2])
    ):
        since = None
    last_turn, last_intake = store.conversation_marks(session_id)
    has_older = False
    paged = tail is not None or before is not None
    if paged:
        stored_turns = store.session_transcript(session_id, limit=SESSION_STATE_LIMIT + 1, before=before)
        has_older = len(stored_turns) > SESSION_STATE_LIMIT
        stored_turns = stored_turns[-SESSION_STATE_LIMIT:]
        # Keep unresolved recordings even when their words fall outside the page.
        intakes = [] if before is not None else store.session_voice_intakes(
            session_id, after=max(0, last_intake - SESSION_STATE_LIMIT),
        )
    elif since is None:
        stored_turns = store.session_transcript(session_id)
        intakes = store.session_voice_intakes(session_id)
    else:
        intakes = store.session_voice_intakes(session_id, after=since[2], naming=named_intakes)
        replies = [
            cast(int, item["assistant_turn_id"]) for item in intakes if "assistant_turn_id" in item
        ]
        stored_turns = store.session_transcript(
            session_id, after=since[1], naming=[*named_turns, *replies],
        )
    watermark = store.publication_watermark(session_id)
    turns = _client_turns(stored_turns)
    account = current_account.get()
    safety_turns = safety_action_turns(account.account_id if account else DEFAULT_ACCOUNT_ID, session_id)
    attached_reflections: Mapping[int, Mapping[str, object]] = {}
    if any(item["role"] == "assistant" and isinstance(item["id"], int) for item in turns):
        from therapy.control_format import ControlFormatError

        with suppress(ControlFormatError):
            attached_reflections = _insights().attached_for_session(session_id)
    for item in turns:
        if item["role"] == "assistant" and isinstance(turn_id := item["id"], int):
            if turn_id in safety_turns:
                item["safety_action"] = True
            if turn_id in attached_reflections:
                item["reflection"] = _client_reflection(attached_reflections[turn_id])
    _read_rows("session_detail", len(turns))
    detail: dict[str, object] = {
        "session": session,
        "turns": turns,
        "voice_intakes": intakes,
        "owner_generation": generation,
        "publication_watermark": watermark,
        "cursor": f"{generation}.{last_turn}.{last_intake}",
    }
    if paged:
        detail["older_before"] = turns[0]["presentation_seq"] if has_older else None
        if before is None and tail is not None:
            digest = sha256(json.dumps([generation, session_id, turns], separators=(",", ":")).encode()).hexdigest()
            detail["tail_digest"] = digest
            if digest in tail.split(",", 3)[:3]:
                del detail["turns"]
    if since is not None:
        detail["delta"] = True
    return detail


@app.post("/api/sessions/{session_id}/voice-retry", status_code=202)
def retry_voice_intake(
    session_id: str,
    turn_id: Annotated[str, Body(min_length=1, max_length=256)],
    revision: Annotated[int, Body(strict=True, ge=1, le=2**63 - 1)],
) -> dict[str, str]:
    """Requeue the exact terminal revision of the recording already on this server."""
    from therapy.voice.workers.dispatch_state import AccountId, SessionId
    from therapy.voice.workers.dispatcher import WorkerDispatcher

    _require_no_destructive_operation()
    result = _store().retry_failed_voice_intake(session_id, turn_id, revision=revision)
    if result == "missing":
        raise HTTPException(status_code=404, detail="Recording not found")
    if result == "conflict":
        raise HTTPException(status_code=409, detail="Recording is no longer retryable")
    # Only the owner's store is swept for owed work; an invited account's is told.
    gateway = _voice_gateway
    if isinstance(gateway, WorkerDispatcher):
        anyio.from_thread.run_sync(
            gateway.wake_intake_owner,
            SessionId(session_id),
            AccountId(_gateway_account()),
        )
    return {"status": "processing"}


_OUTBOX_RATE = 16_000
_OUTBOX_MAX_BYTES = _OUTBOX_RATE * 2 * 600


@app.post("/api/sessions/{session_id}/voice-turns/{turn_id}", status_code=202)
async def deliver_voice_turn(
    session_id: str, turn_id: str, request: Request, existing: bool = False,
    persona: str | None = None,
    client_session_epoch_id: str | None = None, onset_mono_ms: float | None = None,
    capture_mode: str | None = None,
) -> dict[str, str]:
    """Accept a released voice message the page could not hand over on its channel.

    The body is the recording as 16 kHz mono 16-bit PCM. It is accepted exactly as
    a channel's `audio_turn` is: one row per `turn_id`, the same audio again is a
    duplicate, and the conversation's owner, or a recovery job, answers it.

    An `existing` POST requires a stored conversation. The data channel and the
    negotiated first-turn stream can also supply a new conversation's persona.
    `capture_mode` (`hands_free` or `manual`) says whether it may be a part of a message.
    """
    from therapy.inference.client import fence_fallback_transcript
    from therapy.memory.store import SessionDeletedError, VoiceIntakeCapacityError
    from therapy.voice.workers.dispatch_state import AccountId, SessionId
    from therapy.voice.workers.dispatcher import WorkerDispatcher

    _require_no_destructive_operation()
    expected_account = request.headers.get("X-Therapy-Account")
    account = current_account.get()
    if expected_account is not None and expected_account != (
        account.account_id if account is not None else "local"
    ):
        raise HTTPException(status_code=403, detail="Recording belongs to a different account")
    if not 1 <= len(turn_id) <= 256:
        raise HTTPException(status_code=422, detail="Invalid turn id")
    try:
        if uuid.UUID(hex=session_id).hex != session_id:
            raise ValueError("noncanonical session id")
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="Invalid recording") from exc
    pcm = await request.body()
    if not pcm or len(pcm) % 2 or len(pcm) > _OUTBOX_MAX_BYTES:
        raise HTTPException(status_code=422, detail="Invalid recording")

    expected_generation = request.headers.get("X-Therapy-Owner-Generation")

    def checked_store() -> MemoryStore:
        store = _store()
        if expected_generation is not None and expected_generation != store.transcript_generation():
            raise HTTPException(status_code=412, detail="Recording belongs to an earlier archive")
        if existing and not store.has_session(session_id):
            raise HTTPException(status_code=404, detail="Conversation not stored yet")
        return store

    def accept() -> "VoiceIntakeRecord":
        with _destructive_freeze.writer() as admitted:
            if not admitted:
                _raise_destructive_operation()
            store = checked_store()
            record_capture_onset(store, session_id, turn_id, client_session_epoch_id, onset_mono_ms)
            return store.accept_voice_intake(
                session_id, turn_id, pcm, _OUTBOX_RATE, persona=persona, capture_mode=capture_mode,
            )

    account_id = _gateway_account()
    try:
        if expected_generation is not None or existing:
            await asyncio.to_thread(checked_store)
        if not await voice_stream_hub.wait_for_settlement(session_id, turn_id, account_id=account_id):
            voice_stream_hub.discard(session_id, turn_id, account_id=account_id)
            digest = await asyncio.to_thread(lambda: sha256(pcm).hexdigest())
            await fence_fallback_transcript(turn_id, account_id=account_id, session_id=session_id, sha256=digest)
        intake = await asyncio.to_thread(accept)
    except SessionDeletedError as exc:
        raise HTTPException(status_code=410, detail="Session deleted") from exc
    except VoiceIntakeCapacityError as exc:
        raise HTTPException(status_code=507, detail="Voice storage is full") from exc
    except ValueError as exc:
        conflict = "conflicts" in str(exc)
        raise HTTPException(
            status_code=409 if conflict else 422,
            detail="Recording conflicts with accepted audio" if conflict else "Invalid recording",
        ) from exc
    gateway = _voice_gateway
    if isinstance(gateway, WorkerDispatcher):
        gateway.wake_intake_owner(
            SessionId(intake.session_id), AccountId(account_id)
        )
    return {"status": "accepted", "session_id": intake.session_id}


def _check_voice_upload_headers(request: Request) -> str | None:
    expected_account = request.headers.get("X-Therapy-Account")
    account = current_account.get()
    if expected_account is not None and expected_account != (
        account.account_id if account is not None else "local"
    ):
        raise HTTPException(status_code=403, detail="Recording belongs to a different account")
    return request.headers.get("X-Therapy-Owner-Generation")


@app.post("/api/sessions/{session_id}/voice-segments/{group_id}/finalize", status_code=202)
async def finalize_voice_segments(
    session_id: str,
    group_id: str,
    body: VoiceSegmentFinalizeRequest,
    request: Request,
) -> JSONResponse:
    """Atomically stitch staged segments `0..total_segments-1` into one durable voice turn."""
    from therapy.memory.store import (
        SessionDeletedError,
        VoiceIntakeCapacityError,
        VoiceSegmentsMissingError,
    )
    from therapy.voice.workers.dispatch_state import AccountId, SessionId
    from therapy.voice.workers.dispatcher import WorkerDispatcher

    _require_no_destructive_operation()
    expected_generation = _check_voice_upload_headers(request)
    turn_id = body.turn_id or group_id

    def finalize() -> "VoiceIntakeRecord":
        with _destructive_freeze.writer() as admitted:
            if not admitted:
                _raise_destructive_operation()
            store = _store()
            if expected_generation is not None and expected_generation != store.transcript_generation():
                raise HTTPException(status_code=412, detail="Recording belongs to an earlier archive")
            if body.existing and not store.has_session(session_id):
                raise HTTPException(status_code=404, detail="Conversation not stored yet")
            record_capture_onset(
                store, session_id, turn_id, body.client_session_epoch_id, body.onset_mono_ms
            )
            return store.finalize_voice_segments(
                session_id,
                group_id,
                total_segments=body.total_segments,
                segment_sha256s=body.segment_sha256s,
                stitched_sha256=body.stitched_sha256,
                client_turn_id=turn_id,
                persona=body.persona,
                capture_mode=body.capture_mode,
                existing=body.existing,
            )

    account_id = _gateway_account()
    try:
        intake = await asyncio.to_thread(finalize)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Conversation not stored yet") from exc
    except SessionDeletedError as exc:
        raise HTTPException(status_code=410, detail="Session deleted") from exc
    except VoiceIntakeCapacityError as exc:
        raise HTTPException(status_code=507, detail="Voice storage is full") from exc
    except VoiceSegmentsMissingError as exc:
        return JSONResponse(
            status_code=409,
            content={
                "detail": "Missing voice segments",
                "missing_segments": list(exc.missing_segments),
            },
        )
    except ValueError as exc:
        conflict = "conflicts" in str(exc)
        raise HTTPException(
            status_code=409 if conflict else 422,
            detail="Recording conflicts with accepted audio" if conflict else "Invalid recording",
        ) from exc

    gateway = _voice_gateway
    if isinstance(gateway, WorkerDispatcher):
        gateway.wake_intake_owner(SessionId(intake.session_id), AccountId(account_id))
    return JSONResponse(
        status_code=202,
        content={
            "status": "accepted",
            "session_id": intake.session_id,
            "turn_id": intake.client_turn_id,
            "sample_count": intake.sample_count,
            "sha256": intake.sha256,
        },
    )


@app.post("/api/sessions/{session_id}/voice-segments/{group_id}/{segment_index}", status_code=202)
async def stage_voice_segment(
    session_id: str,
    group_id: str,
    segment_index: int,
    request: Request,
    existing: bool = False,
) -> dict[str, object]:
    """Stage one bounded PCM segment of an in-progress multi-segment recording."""
    from therapy.memory.store import SessionDeletedError, VoiceIntakeCapacityError

    _require_no_destructive_operation()
    expected_generation = _check_voice_upload_headers(request)
    pcm = await request.body()
    if not pcm or len(pcm) % 2 or len(pcm) > _OUTBOX_MAX_BYTES:
        raise HTTPException(status_code=422, detail="Invalid recording")

    def stage() -> dict[str, object]:
        with _destructive_freeze.writer() as admitted:
            if not admitted:
                _raise_destructive_operation()
            store = _store()
            if expected_generation is not None and expected_generation != store.transcript_generation():
                raise HTTPException(status_code=412, detail="Recording belongs to an earlier archive")
            return store.stage_voice_segment(
                session_id,
                group_id,
                segment_index,
                pcm,
                _OUTBOX_RATE,
                existing=existing,
            )

    try:
        return await asyncio.to_thread(stage)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Conversation not stored yet") from exc
    except SessionDeletedError as exc:
        raise HTTPException(status_code=410, detail="Session deleted") from exc
    except VoiceIntakeCapacityError as exc:
        raise HTTPException(status_code=507, detail="Voice storage is full") from exc
    except ValueError as exc:
        conflict = "conflicts" in str(exc)
        raise HTTPException(
            status_code=409 if conflict else 422,
            detail="Segment conflicts with staged audio" if conflict else "Invalid recording",
        ) from exc


@app.delete("/api/sessions/{session_id}/voice-segments/{group_id}")
async def discard_voice_segments(
    session_id: str,
    group_id: str,
    request: Request,
) -> dict[str, bool]:
    """Discard staged segments of a cancelled multi-segment recording."""
    _require_no_destructive_operation()
    _check_voice_upload_headers(request)

    def discard() -> bool:
        with _destructive_freeze.writer() as admitted:
            if not admitted:
                _raise_destructive_operation()
            return _store().discard_voice_segments(session_id, group_id)

    try:
        discarded = await asyncio.to_thread(discard)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="Invalid recording") from exc
    return {"discarded": discarded}


def _wake_stream_intake_owner(session_id: str) -> None:
    from therapy.voice.workers.dispatch_state import AccountId, SessionId
    from therapy.voice.workers.dispatcher import WorkerDispatcher

    gateway = _voice_gateway
    if isinstance(gateway, WorkerDispatcher):
        gateway.wake_intake_owner(SessionId(session_id), AccountId(_gateway_account()))


def _first_turn_binding(session_id: str) -> tuple[str | None, int] | None:
    from therapy.voice.workers.dispatcher import WorkerDispatcher

    gateway = _voice_gateway
    if isinstance(gateway, WorkerDispatcher):
        return gateway.first_turn_binding(session_id, account_id=_gateway_account())
    return None


_stream_acceptor = stream_ingest.StoreAcceptor(
    lambda: _store(), _wake_stream_intake_owner, lambda: _destructive_freeze.held,
    writer=_destructive_freeze.writer, first_turn=_first_turn_binding,
)
async def _check_stream_pause(pcm: bytes) -> tuple[bool, float]:
    return await _predict_voice_pause(pcm, compand=True)


voice_stream_hub = stream_ingest.IngestHub(
    _stream_acceptor, admit_onset=_stream_acceptor.admit_onset, check_pause=_check_stream_pause,
)


class _StarletteVoiceSocket:
    def __init__(self, websocket: WebSocket) -> None:
        self._websocket = websocket

    async def receive(self) -> str | bytes | None:
        message = await self._websocket.receive()
        if message["type"] == "websocket.disconnect":
            return None
        data = message.get("bytes")
        return data if isinstance(data, bytes) else cast(str, message.get("text") or "")

    async def send_text(self, text: str) -> None:
        await self._websocket.send_text(text)

    async def close(self, code: int) -> None:
        await self._websocket.close(code)


@app.websocket("/api/voice/stream")
async def voice_stream(websocket: WebSocket) -> None:
    """Upstream voice turns as PCM frames (docs/voice-stream-v2.md)."""
    from therapy.accounts.middleware import admit_websocket

    signed_in, refusal = await admit_websocket(websocket.scope)
    if refusal is not None or not stream_ingest.enabled():
        await websocket.close(code=1008)
        return
    sign_in = None if signed_in is None else signed_in.session_id
    hub = voice_stream_hub
    if not hub.hold_socket(sign_in):
        await websocket.close(code=1008)
        return

    def admits() -> bool:
        return signed_in is None or not catalog_for().session_locked(signed_in.session_id)

    # What `X-Therapy-Account` names on the POST route; `_gateway_account()` has the owner as "default".
    expected_caller_account = signed_in.account_id if signed_in is not None else "local"
    token = current_account.set(signed_in) if signed_in is not None else None
    try:
        await websocket.accept()
        await hub.serve(
            _StarletteVoiceSocket(websocket), admits=admits, account_id=_gateway_account(),
            caller_account=expected_caller_account,
        )
    finally:
        hub.release_socket(sign_in)
        if token is not None:
            current_account.reset(token)


@app.get("/api/sessions/{session_id}/turns/{turn_id}/audio")
def turn_audio(session_id: str, turn_id: int, request: Request) -> FileResponse:
    """Serve a turn's archived voice WAV for in-transcript playback.

    The client asks by session + turn id; the store resolves the path from
    its own record, so no client-supplied path reaches the filesystem. Raw
    utterance audio stays on the host, within the tailnet the whole app is
    already scoped to.
    """
    from therapy.observability.telemetry import record_metric

    path = _store().turn_audio_path(session_id, turn_id)
    if path is None:
        record_metric("therapy_audio_serve_total", 1, {"outcome": "missing"})
        raise HTTPException(status_code=404, detail="No audio for this turn")
    # range|full outcome + response bytes; never the archive path.
    outcome = "range" if request.headers.get("range") else "full"
    record_metric("therapy_audio_serve_total", 1, {"outcome": outcome})
    try:
        record_metric("therapy_audio_serve_bytes", Path(path).stat().st_size)
    except OSError:
        pass
    return FileResponse(confined_data_path(Path(path)), media_type="audio/wav")


#: Recordings one merged voice message may join; floor-hold coalescing caps a reply at five.
_MERGED_AUDIO_TURNS_MAX: Final = 10


@app.get("/api/sessions/{session_id}/turns/merged-audio")
def merged_turn_audio(session_id: str, ids: str, request: Request) -> Response:
    """Serve several user recordings of a session as one WAV, end to end.

    The transcript shows the voice messages one reply answered as one message, and
    this is its audio. `ids` names the user turns, comma-separated, in playing
    order. Byte ranges are answered as `turn_audio` answers them.
    """
    parts = ids.split(",")
    if not 1 <= len(parts) <= _MERGED_AUDIO_TURNS_MAX or not all(
        part.isascii() and part.isdecimal() for part in parts
    ):
        raise HTTPException(status_code=400, detail="ids must name 1 to 10 turns")
    turn_ids = [int(part) for part in parts]
    if len(set(turn_ids)) != len(turn_ids) or max(turn_ids) > _SQLITE_INTEGER_MAX:
        raise HTTPException(status_code=400, detail="ids must name distinct turns")
    try:
        body = _store().merged_user_turn_audio(session_id, turn_ids)
    except ValueError as failure:
        raise HTTPException(status_code=422, detail="Unsupported audio archive") from failure
    if body is None:
        raise HTTPException(status_code=404, detail="No audio for these turns")
    headers = {"Accept-Ranges": "bytes", "Cache-Control": "private, no-store"}
    size = len(body)
    requested = re.fullmatch(r"bytes=(\d*)-(\d*)", request.headers.get("range", "").strip())
    if requested is None or requested.groups() == ("", ""):
        return Response(body, media_type="audio/wav", headers=headers)
    first, last = requested.groups()
    if first:
        start, end = int(first), min(int(last), size - 1) if last else size - 1
    else:
        start, end = max(size - int(last), 0), size - 1
    if start >= size or start > end or not (first or int(last)):
        return Response(status_code=416, headers={**headers, "Content-Range": f"bytes */{size}"})
    return Response(
        body[start : end + 1],
        status_code=206,
        media_type="audio/wav",
        headers={**headers, "Content-Range": f"bytes {start}-{end}/{size}"},
    )


@app.patch("/api/sessions/{session_id}")
def rename_session(session_id: str, body: RenameSessionRequest) -> dict[str, str]:
    """Rename a session (user edit of the auto-generated title)."""
    if not _store().set_title(session_id, body.title):
        raise HTTPException(status_code=404, detail="Session not found")
    return {"id": session_id, "title": body.title}


@app.post("/api/sessions/{session_id}/pin")
def pin_session(session_id: str, body: SetPinRequest) -> dict[str, object]:
    """Pin or unpin a session so it floats to the top of the owner's list."""
    if not _store().set_pinned(session_id, body.pinned):
        raise HTTPException(status_code=404, detail="Session not found")
    return {"id": session_id, "pinned": body.pinned}


@app.post("/api/sessions/{session_id}/finalize", status_code=202)
async def finalize_session(session_id: str, response: Response) -> dict[str, str]:
    """Queue full finalization for an idle resumable session."""
    from therapy.memory.finalizer import schedule_idle_session_finalization

    try:
        status = schedule_idle_session_finalization(
            session_id,
            is_hosted=_session_is_hosted,
            is_scheduled=_session_is_closing,
            data_dir=current_data_dir(),
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Session not found") from exc
    except RuntimeError as exc:
        raise HTTPException(
            status_code=409,
            detail="Session is live — disconnect first",
        ) from exc
    await asyncio.to_thread(_record_ended_by_person, session_id)
    if status == "finalized":
        response.status_code = 200
    return {"session_id": session_id, "status": status}


def _record_ended_by_person(
    session_id: str | None, *, for_new: bool = False, store: MemoryStore | None = None
) -> None:
    """Never a success the store does not hold: coming back would undo it."""
    try:
        (store or _store()).record_ended_by_person(session_id, for_new=for_new)
    except sqlite3.Error as exc:
        raise HTTPException(status_code=500, detail="Conversation was not ended") from exc


def _ser_generation(account_id: str) -> str:
    with _acting_for_voice(account_id):
        return _store().transcript_generation()


def _gateway_account() -> str:
    """The account the voice gateway knows the caller's sessions under.

    The owner's as ``DEFAULT_ACCOUNT_ID``, an invited account's as its own id;
    workers open that account's data root alone (`voice_data_dir`).
    """
    account = current_account.get()
    if account is None or account.is_owner:
        return DEFAULT_ACCOUNT_ID
    return account.account_id


def _session_is_hosted(session_id: str) -> bool:
    """Whether a worker holds this session; on the loop, as its metadata is (R11)."""
    account = _gateway_account()
    if SUPERVISION.is_externally_resident_session(account, session_id):
        return True
    gateway = _voice_gateway
    return isinstance(gateway, ReportsSlots) and gateway.hosts_session(
        account, session_id
    )


def _session_is_closing(session_id: str) -> bool:
    """Whether main's schedule has this session: armed, or granted to a worker (§6.5)."""
    gateway = _voice_gateway
    return isinstance(gateway, ReportsSlots) and gateway.closes_session(
        _gateway_account(), session_id
    )


async def _session_is_in_use(session_id: str) -> bool:
    """§6.5 for one session. A dependency, so async: a threadpool route gets the
    answer read on the loop (R11), and `live` has none for a hosted conversation."""
    from therapy.memory.finalizer import (
        session_finalizing,
        settle_closed_session_finalizer,
    )

    if _session_is_hosted(session_id) or _session_is_closing(session_id):
        return True
    if not session_finalizing(session_id):
        return False
    # `store.end_session()` commits `ended_at` on a worker thread before the
    # finalizer task's event-loop done-callback removes it from `_finalizers`.
    # When the session is already closed in the store, wait briefly for that
    # finishing task to settle instead of rejecting DELETE with 409.
    store = _store()
    standing = await asyncio.to_thread(store.session_standing, session_id)
    if not standing.is_open:
        await settle_closed_session_finalizer(session_id)
        return (
            _session_is_hosted(session_id)
            or _session_is_closing(session_id)
            or session_finalizing(session_id)
        )
    return True


@app.delete("/api/sessions/{session_id}", response_model=dict[str, object])
def delete_session(
    session_id: str,
    in_use: Annotated[bool, Depends(_session_is_in_use)],
    mode: Literal["keep_knowledge", "remove_derived"] = "keep_knowledge",
    finish: str | None = None,
) -> dict[str, object] | Response:
    """Delete conversation artifacts under the owner's selected knowledge policy.

    `finish` names a partial delete; it only completes that delete's erase.
    """
    from anyio import from_thread

    from therapy.data import DataPartialErase
    from therapy.observability.telemetry import broad_span

    # Distinct staged children: guard / evidence-policy / delete
    # (the store adds db-delete and audio-delete children of its own).
    with _audit("delete_session", "memory"), _session_delete_guard():
        store = _store()
        if finish is not None:
            if store.session_delete_pending(session_id) != finish:
                raise HTTPException(
                    status_code=409,
                    detail="A later restore or delete replaced this delete; nothing was changed",
                )
        with broad_span("session_delete.guard", component="memory", operation="guard"):
            exists = finish is None and store.has_session(session_id)
            if not exists and store.session_delete_pending(session_id) is None:
                raise HTTPException(status_code=404, detail="Session not found")
            if in_use:
                raise HTTPException(
                    status_code=409, detail="Session is live — disconnect first"
                )
        provenance = None
        if exists:
            if lifecycle_enabled():
                begin_operation(store.session_delete_operation(session_id, mode))
            with broad_span(
                "session_delete.evidence_policy",
                component="knowledge",
                operation="delete",
            ):
                provenance = _model().delete_session_evidence(
                    session_id, remove_derived=mode == "remove_derived"
                )
            store.delete_session(
                session_id, track_physical_erase=True, mode=mode, notify_extension=False
            )
            gateway = _voice_gateway
            if isinstance(gateway, ForgetsSessions):
                from_thread.run_sync(partial(gateway.forget_sessions, (session_id,), account_id=_gateway_account()))
        reported: str | None = mode
        token = finish if finish is not None else store.session_delete_pending(session_id)
        if token is not None:
            try:
                finished = _data().finish_session_delete(session_id, token)
            except DataPartialErase:
                return JSONResponse(
                    status_code=503,
                    content={
                        "session_id": session_id,
                        **_PARTIAL_ERASE,
                        "retry": f"/api/sessions/{session_id}?finish={token}",
                    },
                    headers={"Retry-After": "1"},
                )
            consumed, recorded = finished
            if finish is not None and not consumed:
                raise HTTPException(
                    status_code=409,
                    detail="A later restore or delete replaced this delete; nothing was changed",
                )
            if consumed:
                reported = recorded
        if lifecycle_enabled():
            complete_operation(store.session_delete_operation(session_id, reported))
        return {
            "deleted": session_id,
            "mode": reported,
            "learned_knowledge_survives": None if reported is None else reported == "keep_knowledge",
            "provenance": provenance,
        }


# --------------------------------------------------------------------- #
# Review-UI sovereignty: the user's model of themselves, browsable,
# editable, deletable. "The assistant is its curator, not its owner."
# --------------------------------------------------------------------- #


def _memory_account(request: Request) -> None:
    expected = request.headers.get("X-Therapy-Account")
    account = current_account.get()
    if expected is not None and expected != (account.account_id if account else "local"):
        raise HTTPException(status_code=403, detail="Memory belongs to a different account")


@app.get("/api/graph", dependencies=[Depends(_memory_account)])
def graph(
    node_type: str | None = None,
    edge_type: str | None = None,
    status: str | None = None,
    source: str | None = None,
) -> dict[str, object]:
    """Return filterable graph data and the durable review queue."""
    from therapy.knowledge.translation import statement_language

    model = _model()
    try:
        nodes = model.nodes(type_=node_type, status=status)
        edges = model.edges(type_=edge_type, status=status)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if source is not None:
        if source not in {"conversation", "distilled", "user-stated", "inferred", "ser"}:
            raise HTTPException(status_code=422, detail="Unknown claim source")
        nodes = [node for node in nodes if node["source"] == source]
        edges = [edge for edge in edges if edge["source"] == source]
    insights = _insights()
    insights.sync_proposals()
    insights.ensure_reflection_payloads()
    _read_rows("graph", len(nodes) + len(edges))
    return {
        "nodes": [{**node, "statement_language": statement_language(node["statement"])} for node in nodes],
        "edges": [{**edge, "statement_language": statement_language(edge["statement"])} for edge in edges],
        "boundaries": model.boundaries(),
        "muted_themes": model.muted_themes(),
        "pending_insights": insights.list(),
    }


@app.post("/api/graph/translations", dependencies=[Depends(_memory_account)])
async def translate_memory(body: MemoryTranslation) -> JSONResponse:
    from therapy.knowledge.translation import StaleMemory, translate_statements

    try:
        revision, translated = await translate_statements(
            await asyncio.to_thread(_model), body.language,
            [(item.kind, item.id, item.statement) for item in body.items],
            expected_revision=body.revision,
        )
    except StaleMemory:
        raise HTTPException(status_code=409, detail="Memory changed or unavailable") from None
    except Exception:
        raise HTTPException(status_code=503, detail="Translation unavailable") from None
    return JSONResponse(
        {"revision": revision, "translations": [
            {"kind": item.kind, "id": item.id, "statement": text or item.statement,
             **({} if text else {"original": True})}
            for item, text in zip(body.items, translated, strict=True)
        ]},
        headers={"Cache-Control": "no-store"},
    )


def _client_reflection(
    record: Mapping[str, object],
    *,
    connection: sqlite3.Connection | None = None,
) -> dict[str, object]:
    delivery_session_id: str | None = None
    delivery_turn_id: int | None = None
    delivery_persona: str | None = None
    delivery_text: str | None = None
    raw_sid = record.get("delivery_session_id")
    raw_tid = record.get("delivery_turn_id")
    if connection is not None and isinstance(raw_sid, str) and raw_sid.strip():
        turn_id_int = raw_tid if isinstance(raw_tid, int) and not isinstance(raw_tid, bool) else None
        sess_row = connection.execute(
            "SELECT id, persona FROM sessions WHERE id = ?", (raw_sid,)
        ).fetchone()
        if sess_row is not None:
            delivery_session_id = str(sess_row["id"])
            persona_val = sess_row["persona"]
            delivery_persona = str(persona_val) if persona_val else None
            if turn_id_int is not None:
                turn_row = connection.execute(
                    "SELECT id, text FROM turns WHERE id = ? AND session_id = ?",
                    (turn_id_int, delivery_session_id),
                ).fetchone()
                if turn_row is not None:
                    delivery_turn_id = int(turn_row["id"])
                    text_val = turn_row["text"]
                    if isinstance(text_val, str) and text_val.strip():
                        delivery_text = text_val.strip()
    return {
        "id": record["id"],
        "claim_kind": record["claim_kind"],
        "claim_id": record["claim_id"],
        "state": record["state"],
        "statement_snapshot": record["statement_snapshot"],
        "rendered_text": record.get("rendered_text") or record["statement_snapshot"],
        "quotes": record.get("quotes") or [],
        "snoozed_until": record.get("snoozed_until"),
        "delivered_at": record.get("delivered_at"),
        "priority_kind": record.get("priority_kind", "struggle"),
        "delivery_session_id": delivery_session_id,
        "delivery_turn_id": delivery_turn_id,
        "delivery_persona": delivery_persona,
        "delivery_text": delivery_text,
    }


@app.get("/api/graph/pending", dependencies=[Depends(_memory_account)])
def pending_insights(
    state: Literal[
        "queued", "delivered", "shown", "snoozed", "confirmed", "rejected", "dismissed"
    ]
    | None = None,
    offered_only: bool = False,
) -> dict[str, object]:
    """Return durable pending insight queue records."""
    service = _insights()
    service.sync_proposals()
    service.ensure_reflection_payloads()
    pending = service.list(state=state, offered_only=offered_only)
    _read_rows("graph_pending", len(pending))
    return {"pending_insights": pending}


@app.get("/api/graph/nodes/{node_id}", dependencies=[Depends(_memory_account)])
def node_detail(node_id: int) -> dict[str, object]:
    """Return a node with normalized evidence and lifecycle audit."""
    model = _model()
    node = model.get_node(node_id)
    if node is None:
        raise HTTPException(status_code=404, detail="Node not found")
    return {
        "node": node,
        "evidence": model.evidence("node", node_id),
        "lifecycle": model.lifecycle_events("node", node_id),
    }


@app.get("/api/graph/edges/{edge_id}", dependencies=[Depends(_memory_account)])
def edge_detail(edge_id: int) -> dict[str, object]:
    """Return an edge with normalized evidence and lifecycle audit."""
    model = _model()
    edge = model.get_edge(edge_id)
    if edge is None:
        raise HTTPException(status_code=404, detail="Edge not found")
    return {
        "edge": edge,
        "evidence": model.evidence("edge", edge_id),
        "lifecycle": model.lifecycle_events("edge", edge_id),
    }


@app.patch("/api/graph/nodes/{node_id}", dependencies=[Depends(_memory_account)], response_model=None)
def edit_node(node_id: int, body: GraphNodePatch) -> dict[str, object] | JSONResponse:
    """Edit a node's statement or its `never_initiate` flag (user sovereignty)."""
    from therapy.knowledge.user_model import DuplicateClaimError

    try:
        ok = _model().edit_node(
            node_id,
            statement=body.statement,
            never_initiate=body.never_initiate,
            expected_last_seen=body.expected_last_seen,
            expected_statement=body.expected_statement, dismiss_proposals=True,
        )
    except DuplicateClaimError:
        return JSONResponse(status_code=409, content={"code": "duplicate_claim", "detail": "Claim already exists"})
    if not ok:
        if any(body.version):
            raise HTTPException(status_code=409, detail="Claim changed or unavailable")
        raise HTTPException(status_code=404, detail="Node not found")
    return {"node": _model().get_node(node_id)}


@app.post("/api/graph/{collection}/{claim_id}/review", dependencies=[Depends(_memory_account)], response_model=None)
def review_observation(
    collection: Literal["nodes", "edges"], claim_id: int, body: ObservationReview
) -> dict[str, bool] | JSONResponse:
    from therapy.knowledge.user_model import EndpointUnavailableError

    try:
        ok = _model().review_observation(
            "node" if collection == "nodes" else "edge",
            claim_id,
            "confirmed" if body.decision == "save" else "rejected",
            body.statement,
            expected_last_seen=body.expected_last_seen,
            raise_endpoint_error=True,
        )
    except EndpointUnavailableError as error:
        return JSONResponse(status_code=409, content={"code": "endpoint_unavailable", "detail": str(error)})
    if not ok:
        raise HTTPException(status_code=409, detail="Observation changed or unavailable")
    return {"ok": True}


@app.post("/api/graph/nodes/{node_id}/confirm", dependencies=[Depends(_memory_account)])
def confirm_node(node_id: int, body: GraphVersion | None = None) -> dict[str, object]:
    """Explicitly validate a proposed or revalidation-due node."""
    model = _model()
    node = model.get_node(node_id)
    if node is None:
        raise HTTPException(status_code=404, detail="Node not found")
    if node["status"] not in {"proposed", "needs_revalidation"}:
        raise HTTPException(
            status_code=409,
            detail="Only proposed or revalidation-due nodes can be confirmed",
        )
    if not _insights().resolve_claim(
        "node", node_id, "confirmed", expected=body.version if body else None,
    ):
        raise HTTPException(status_code=409, detail="Node state changed")
    return {"node": model.get_node(node_id)}


@app.post("/api/graph/nodes/{node_id}/reject", dependencies=[Depends(_memory_account)])
def reject_node(node_id: int, body: GraphVersion | None = None) -> dict[str, object]:
    """Durably reject one proposed or revalidation-due node at its evidence snapshot."""
    model = _model()
    node = model.get_node(node_id)
    if node is None:
        raise HTTPException(status_code=404, detail="Node not found")
    if node["status"] not in {"proposed", "needs_revalidation"}:
        raise HTTPException(
            status_code=409,
            detail="Only proposed or revalidation-due nodes can be rejected",
        )
    if not _insights().resolve_claim(
        "node", node_id, "rejected", expected=body.version if body else None,
    ):
        raise HTTPException(status_code=409, detail="Node state changed")
    return {"node": model.get_node(node_id)}


@app.delete("/api/graph/nodes/{node_id}", dependencies=[Depends(_memory_account)])
def delete_node(node_id: int, body: GraphVersion | None = None) -> dict[str, object]:
    """Delete a node (tombstoned so distillation cannot re-learn it)."""
    with _audit("delete_node", "knowledge"):
        if not _model().delete_node(node_id, expected=body.version if body else None):
            if body:
                raise HTTPException(status_code=409, detail="Claim changed or unavailable")
            raise HTTPException(status_code=404, detail="Node not found")
        return {"deleted": node_id}


@app.patch("/api/graph/edges/{edge_id}", dependencies=[Depends(_memory_account)], response_model=None)
def edit_edge(edge_id: int, body: GraphEdgePatch) -> dict[str, object] | JSONResponse:
    """Apply an authoritative owner edit to an edge statement."""
    from therapy.knowledge.user_model import DuplicateClaimError

    try:
        ok = _model().edit_edge(
            edge_id, statement=body.statement, expected_last_seen=body.expected_last_seen,
            expected_statement=body.expected_statement, dismiss_proposals=True,
        )
    except DuplicateClaimError:
        return JSONResponse(status_code=409, content={"code": "duplicate_claim", "detail": "Claim already exists"})
    if not ok:
        if any(body.version):
            raise HTTPException(status_code=409, detail="Claim changed or unavailable")
        raise HTTPException(status_code=404, detail="Edge not found")
    return {"edge": _model().get_edge(edge_id)}


@app.post("/api/graph/edges/{edge_id}/confirm", dependencies=[Depends(_memory_account)], response_model=None)
def confirm_edge(edge_id: int, body: GraphVersion | None = None) -> dict[str, object] | JSONResponse:
    """Explicitly validate one proposed or revalidation-due edge."""
    from therapy.knowledge.user_model import EndpointUnavailableError

    model = _model()
    edge = model.get_edge(edge_id)
    if edge is None:
        raise HTTPException(status_code=404, detail="Edge not found")
    if edge["status"] not in {"proposed", "needs_revalidation"}:
        raise HTTPException(
            status_code=409,
            detail="Only proposed or revalidation-due edges can be confirmed",
        )
    try:
        ok = _insights().resolve_claim(
            "edge", edge_id, "confirmed", expected=body.version if body else None,
            raise_endpoint_error=True,
        )
    except EndpointUnavailableError as error:
        return JSONResponse(status_code=409, content={"code": "endpoint_unavailable", "detail": str(error)})
    if not ok:
        raise HTTPException(status_code=409, detail="Edge state changed")
    return {"edge": model.get_edge(edge_id)}


@app.post("/api/graph/edges/{edge_id}/reject", dependencies=[Depends(_memory_account)])
def reject_edge(edge_id: int, body: GraphVersion | None = None) -> dict[str, object]:
    """Durably reject one proposed or revalidation-due edge at its evidence snapshot."""
    model = _model()
    edge = model.get_edge(edge_id)
    if edge is None:
        raise HTTPException(status_code=404, detail="Edge not found")
    if edge["status"] not in {"proposed", "needs_revalidation"}:
        raise HTTPException(
            status_code=409,
            detail="Only proposed or revalidation-due edges can be rejected",
        )
    if not _insights().resolve_claim(
        "edge", edge_id, "rejected", expected=body.version if body else None,
    ):
        raise HTTPException(status_code=409, detail="Edge state changed")
    return {"edge": model.get_edge(edge_id)}


@app.delete("/api/graph/edges/{edge_id}", dependencies=[Depends(_memory_account)])
def delete_edge(edge_id: int, body: GraphVersion | None = None) -> dict[str, object]:
    """Delete an edge (tombstoned against re-learning)."""
    with _audit("delete_edge", "knowledge"):
        if not _model().delete_edge(edge_id, expected=body.version if body else None) and body:
            raise HTTPException(status_code=409, detail="Claim changed or unavailable")
        return {"deleted": edge_id}


@app.get("/api/graph/boundaries", dependencies=[Depends(_memory_account)])
def boundaries() -> dict[str, object]:
    """Return the editable `never_store` / `never_initiate` boundaries."""
    return {"boundaries": _model().boundaries()}


@app.get("/api/graph/never-initiate", dependencies=[Depends(_memory_account)])
def muted_themes() -> dict[str, object]:
    """Return per-theme 'Never bring this up again' muted reflection topics."""
    return {"muted_themes": _model().muted_themes()}


@app.delete(
    "/api/graph/never-initiate/{claim_kind}/{claim_id}",
    dependencies=[Depends(_memory_account)],
)
def remove_never_initiate_theme(
    claim_kind: Literal["node", "edge"], claim_id: int
) -> dict[str, object]:
    """Remove a per-theme 'Never bring this up again' limit, restoring normal raising."""
    with _audit("remove_never_initiate_theme", "knowledge"):
        model = _model()
        if not model.set_claim_never_initiate(claim_kind, claim_id, False):
            raise HTTPException(status_code=404, detail="Theme not found")
        return {
            "boundaries": model.boundaries(),
            "muted_themes": model.muted_themes(),
        }


@app.post("/api/graph/boundaries/preview", dependencies=[Depends(_memory_account)])
def preview_boundary(body: BoundaryRequest) -> dict[str, object]:
    """Dry-run preview of derived memories matching a privacy boundary."""
    from therapy.knowledge.user_model import BoundaryEvaluationUnavailableError

    try:
        preview = _model().preview_boundary(body.kind, body.value)
    except BoundaryEvaluationUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"preview": preview}


@app.post("/api/graph/boundaries", dependencies=[Depends(_memory_account)])
def add_boundary(body: BoundaryRequest) -> dict[str, object]:
    """Add a `never_store` pattern or `never_initiate` topic."""
    from therapy.knowledge.user_model import (
        BoundaryEvaluationUnavailableError,
        BoundaryPreviewMismatch,
    )

    try:
        counts, created, unverified = _model().add_boundary_with_status(
            body.kind,
            body.value,
            expected_total=body.expected_total,
            expected_research_documents=body.expected_research_documents,
            expected_research_document_ids=body.expected_research_document_ids,
            expected_unverified_research_documents=body.expected_unverified_research_documents,
            expected_approval_token=body.expected_approval_token,
            expected_cleanup=body.expected_cleanup,
            require_original_approval=True,
        )
    except BoundaryEvaluationUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except BoundaryPreviewMismatch as exc:
        if body.expected_cleanup is None and any(exc.preview["cleanup"].values()):
            raise HTTPException(status_code=409, detail="Refresh this page to review the additional changes.") from exc
        legacy_no_preview_client = (
            body.expected_total is None
            and body.expected_research_documents is None
            and body.expected_research_document_ids is None
            and body.expected_unverified_research_documents is None
            and body.expected_approval_token is None
        )
        detail: str | dict[str, object] = (
            "Refresh this page and review matching items before erasing."
            if legacy_no_preview_client and not exc.preview["unverified_research_documents"]
            else {"message": str(exc), "preview": exc.preview}
        )
        raise HTTPException(status_code=409, detail=detail) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {
        "boundaries": _model().boundaries(),
        "removed": counts,
        "created": created,
        "unverified_research_documents": unverified,
    }


@app.delete("/api/graph/boundaries", dependencies=[Depends(_memory_account)])
def remove_boundary(body: BoundaryRequest) -> dict[str, object]:
    """Remove a boundary by kind + value."""
    with _audit("remove_boundary", "knowledge"):
        _model().remove_boundary(body.kind, body.value)
        return {"boundaries": _model().boundaries()}


@app.post("/api/insights/{insight_id}/confirm", dependencies=[Depends(_memory_account)])
def confirm_insight(insight_id: str, body: GraphVersion | None = None) -> dict[str, object]:
    """Confirm the exact durable queue record selected by the owner."""
    insight = _insights().resolve(
        insight_id, "confirmed", expected=body.version if body else None,
    )
    if insight is None:
        raise HTTPException(
            status_code=409, detail="Insight is missing or not resolvable"
        )
    return {"insight": insight}


@app.post("/api/insights/{insight_id}/reject", dependencies=[Depends(_memory_account)])
def reject_insight(insight_id: str, body: GraphVersion | None = None) -> dict[str, object]:
    """Reject the exact durable queue record selected by the owner."""
    insight = _insights().resolve(
        insight_id, "rejected", expected=body.version if body else None,
    )
    if insight is None:
        raise HTTPException(
            status_code=409, detail="Insight is missing or not resolvable"
        )
    return {"insight": insight}


@app.post("/api/insights/{insight_id}/snooze", dependencies=[Depends(_memory_account)])
def snooze_insight(insight_id: str, body: InsightSnoozeRequest) -> dict[str, object]:
    """Snooze an unresolved insight for an owner-selected duration."""
    service = _insights()
    if not service.snooze(insight_id, days=body.days):
        raise HTTPException(
            status_code=409, detail="Insight is missing or not snoozable"
        )
    updated = service.get(insight_id)
    return {
        "insight_id": insight_id,
        "state": "snoozed",
        "days": body.days,
        "snoozed_until": updated["snoozed_until"] if updated is not None else None,
        "insight": updated,
    }


_VOICE_OPENING_PROMPT = """You are {persona_name}, a warm, attentive voice companion starting a spoken check-in conversation in {lang_name}.
Speak directly to the user in 1 to 2 brief, natural sentences that sound great spoken aloud.
Rules:
- Be warm, grounded, and human — never stiff, clinical, or mechanical.
- NEVER paste or glue multiple verbatim quotes together, and NEVER use quotation marks around past transcripts.
- NEVER ask a canned template question like "When you look at those two together, what do you notice?".
- No markdown, no bullet points, no stage directions, no emoji. Plain spoken prose only."""


def _natural_fallback_opening(topic: str, language: str) -> str:
    clean = re.sub(r"^(?:the\s+user|user)\s+", "", topic.strip(), flags=re.IGNORECASE).rstrip(".?!")
    if language == "es":
        return f"Hola. Me acordé de lo que comentaste sobre {clean} — ¿cómo te sientes con eso hoy?"
    if language == "pt":
        return f"Oi. Lembrei do que você comentou sobre {clean} — como você está com isso hoje?"
    return f"Hey. I remembered what came up around {clean} — how has that been feeling lately?"


class _Discussion:
    """Pin a request across provider waits and validate it again inside each writer."""

    def __init__(self, *, job_id: str | None = None, insight_id: str | None = None) -> None:
        from therapy.database import owner_memory_revision
        from therapy.dialogue.dispatch import resolve_background_dispatch

        self.service = proactivity_service()
        self.store = _store()
        self.job_id = job_id
        self.insight_id = insight_id
        self.message: Mapping[str, object] | None = None
        self.job: Mapping[str, object] | None = None
        self.session_id: str | None = None
        self.opening = ""
        self.account = current_account.get()
        self.owner = self.account.account_id if self.account else DEFAULT_ACCOUNT_ID
        self.policy = resolve_background_dispatch(self.owner, None)
        with self.store._connect() as db:  # pyright: ignore[reportPrivateUsage]
            self.revision = owner_memory_revision(db)

    def allowed(self, db: sqlite3.Connection) -> bool:
        from therapy.database import owner_memory_revision
        from therapy.memory.store import matches_never_store

        if current_account.get() != self.account or owner_memory_revision(db) != self.revision:
            return False
        if self.session_id and not db.execute(
            "SELECT 1 FROM sessions WHERE id=? AND NOT EXISTS (SELECT 1 FROM session_deletions WHERE id=?)",
            (self.session_id, self.session_id),
        ).fetchone():
            return False
        if self.opening and matches_never_store(db, self.opening):
            return False
        if self.insight_id and not self.service.reflection_allowed(db, self.insight_id):
            return False
        if self.job_id and self.message:
            live = self.service.in_app_messages(job_id=self.job_id, transaction=db)
            return bool(live) and all(
                live[0].get(key) == self.message.get(key) for key in ("id", "about", "context", "message", "insight_id")
            )
        if self.job_id and self.job:
            job = self.service.job_in_transaction(db, self.job_id, datetime.now(UTC))
            return bool(job) and all(job.get(k) == self.job.get(k) for k in ("about", "message", "insight_id"))
        return bool(self.insight_id)

    def check(self) -> None:
        from therapy.dialogue.dispatch import resolve_background_dispatch

        with self.store._connect() as db, db:  # pyright: ignore[reportPrivateUsage]
            db.execute("BEGIN")
            if not self.allowed(db) or resolve_background_dispatch(self.owner, None) != self.policy:
                raise HTTPException(status_code=404, detail="Discussion unavailable")

    async def open(self, persona: str, language: str, text: str) -> tuple[str, dict[str, object]]:
        self.opening = text
        self.check()
        if self.job_id and self.message and not self.insight_id:
            claimed = self.store.open_check_in(self.job_id, persona, language, text, allowed=self.allowed)
        else:
            claimed = self.store.open_discussion(
                self.job_id, self.insight_id, persona, language, text, allowed=self.allowed,
            )
        if claimed is None:
            raise HTTPException(status_code=404, detail="Discussion unavailable")
        session_id, turn_id, previous = claimed
        self.session_id = session_id
        if previous:
            persona, language, self.opening = previous
        self.check()
        return await _voice_opening_result(
            self.store, session_id, turn_id, self.opening, persona, language, self.owner, self,
        )


async def _author_spoken_opening(
    theme: str,
    *,
    persona: str,
    language: str,
    account_id: str,
    before_dispatch: Callable[[], None],
    session_id: str | None = None,
) -> str:
    """Author a warm, spoken-ready companion opening via LLM, with a natural fallback."""
    from therapy.knowledge.reflection_writer import is_legacy_mechanical_opening

    fallback = _natural_fallback_opening(theme, language)
    if os.getenv("THERAPY_TEST_MODE") == "1":
        return fallback
    from therapy.dialogue.reply_framing import answer_body
    from therapy.memory.summarizer import complete
    from therapy.observability.model import InteractionOperation

    lang_name = {"es": "Spanish", "pt": "Brazilian Portuguese", "en": "English"}.get(
        language, "English"
    )
    persona_name = "Nico" if persona == "nico" else "Luna"
    system = _VOICE_OPENING_PROMPT.format(persona_name=persona_name, lang_name=lang_name)
    user = f"Topic or theme the user tapped to talk about: {theme}"
    try:
        raw = await asyncio.wait_for(
            complete(
                system,
                user,
                max_tokens=160,
                operation=InteractionOperation.SUMMARY,
                session_id=session_id,
                before_dispatch=before_dispatch,
                account_id=account_id,
            ),
            timeout=10.0,
        )
        cleaned = " ".join(answer_body(raw).split()).strip()
        if cleaned and len(cleaned) <= 400 and not is_legacy_mechanical_opening(cleaned):
            return cleaned
    except HTTPException:
        raise
    except Exception:
        pass
    return fallback


async def _synthesize_opening_pcm(
    text: str,
    *,
    persona: str,
    language: str,
    account_id: str,
    before_dispatch: Callable[[], None],
    data_dir: Path,
) -> tuple[bytes, int] | None:
    """Synthesize spoken opening PCM via the account's resolved TTS provider."""
    if os.getenv("THERAPY_TEST_MODE") == "1" or not text.strip():
        return None
    from therapy.extensions import TTSUsageReport, worker_policies
    from therapy.inference_routing import report_tts_usage, resolve_tts
    from therapy.speech.providers import elevenlabs_usage, provider_for_route

    owner = canonical_account_id(account_id, data_dir)
    try:
        route = resolve_tts(owner)
        provider = provider_for_route(route)
    except Exception:
        return None
    voice = provider.voice_for(language, persona)
    has_recorder = any(policy.record_tts_usage is not None for policy in worker_policies())
    attempt_id = uuid.uuid4().hex

    def _on_usage(characters: int, cost_units: float | None, request_id: str | None) -> None:
        if not has_recorder or route is None:
            return
        try:
            report_tts_usage(
                TTSUsageReport(
                    account_id=owner,
                    attempt_id=attempt_id,
                    provider=provider.name,
                    model=route.model or "",
                    credential_ref=route.credential_ref or "",
                    route_id=route.route_id,
                    route_stamp=route.route_stamp,
                    characters=characters,
                    provider_cost_units=cost_units,
                    provider_request_id=request_id,
                )
            )
        except Exception:
            pass

    def _run_sync() -> bytes:
        before_dispatch()
        if resolve_tts(owner) != route:
            raise HTTPException(status_code=404, detail="Voice route changed")
        with elevenlabs_usage(_on_usage if has_recorder else None):
            return provider.synthesize(text, voice=voice, language=language, speed=1.0)

    try:
        pcm = await asyncio.wait_for(asyncio.to_thread(_run_sync), timeout=15.0)
    except HTTPException:
        raise
    except Exception:
        return None
    finally:
        try:
            await provider.aclose()
        except Exception:
            pass
    if not pcm:
        return None
    return pcm, provider.sample_rate


async def _voice_opening_result(
    store: MemoryStore, session_id: str, turn_id: int, opening_text: str,
    persona: str, language: str, account_id: str, discussion: _Discussion,
) -> tuple[str, dict[str, object]]:
    if store.turn_audio_path(session_id, turn_id) is None:
        synthesized = await _synthesize_opening_pcm(
            opening_text, persona=persona, language=language,
            account_id=account_id, data_dir=store.data_dir, before_dispatch=discussion.check,
        )
        discussion.check()
        if synthesized is not None:
            pcm, sample_rate = synthesized
            store.set_turn_audio(session_id, turn_id, pcm, sample_rate=sample_rate, allowed=discussion.allowed)
    has_audio = store.turn_audio_path(session_id, turn_id) is not None
    audio_duration_ms, peaks = store.turn_audio_metadata(session_id, turn_id) if has_audio else (None, None)
    opening_turn: dict[str, object] = {
        "id": turn_id,
        "session_id": session_id,
        "role": "assistant",
        "modality": "voice",
        "language": language,
        "text": opening_text,
        "has_audio": has_audio,
    }
    if audio_duration_ms is not None:
        opening_turn["audio_duration_ms"] = audio_duration_ms
    if peaks is not None:
        opening_turn["peaks"] = peaks
    discussion.check()
    return session_id, opening_turn


class DiscussCheckInRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    persona: str | None = None
    language: str | None = None


@app.post("/api/insights/{insight_id}/discuss", dependencies=[Depends(_memory_account)])
async def discuss_insight(
    insight_id: str, body: DiscussCheckInRequest | None = None
) -> dict[str, object]:
    """'Not sure, let's talk about it': open a new voice conversation started by the companion."""
    from therapy.knowledge.reflection_writer import is_legacy_mechanical_opening

    service = _insights()
    service.ensure_reflection_payloads()
    discussion = _Discussion(insight_id=insight_id)
    discussion.check()
    rec = service.get(insight_id)
    if rec is None:
        raise HTTPException(status_code=404, detail="Insight not found")
    store = _store()
    account = current_account.get()
    account_id = account.account_id if account else DEFAULT_ACCOUNT_ID
    payload = rec.get("note_payload")
    payload_lang = str(payload.get("language", "")) if isinstance(payload, dict) else ""
    payload_persona = str(payload.get("persona", "")) if isinstance(payload, dict) else ""
    req_lang = body.language if body and body.language in {"en", "es", "pt"} else None
    language = req_lang or (payload_lang if payload_lang in {"en", "es", "pt"} else None) or store.usual_user_language() or "en"
    req_persona = body.persona if body and body.persona in {"luna", "nico"} else None
    persona = req_persona or (payload_persona if payload_persona in {"luna", "nico"} else None) or "luna"

    raw_opening = rec.get("opening_question")
    if isinstance(raw_opening, str) and raw_opening.strip() and not is_legacy_mechanical_opening(raw_opening):
        opening_text = raw_opening.strip()
    else:
        rationale = str(payload.get("rationale", "")).strip() if isinstance(payload, dict) else ""
        theme = rationale or str(rec["statement_snapshot"]).strip()
        opening_text = await _author_spoken_opening(
            theme, persona=persona, language=language, account_id=account_id, before_dispatch=discussion.check,
        )

    session_id, opening_turn = await discussion.open(persona, language, opening_text)
    updated = service.get(insight_id)
    discussion.check()
    return {
        "session_id": session_id,
        "opening_turn": opening_turn,
        "insight": updated,
    }


@app.post("/api/insights/{insight_id}/never-raise", dependencies=[Depends(_memory_account)])
def never_raise_insight(insight_id: str) -> dict[str, object]:
    """'Never bring this up again': add theme to Limits without marking it false."""
    with _audit("never_raise_insight", "knowledge"):
        updated = _insights().never_raise(insight_id)
        if updated is None:
            raise HTTPException(status_code=404, detail="Insight not found")
        model = _model()
        return {
            "insight": updated,
            "boundaries": model.boundaries(),
            "muted_themes": model.muted_themes(),
        }


@app.post("/api/insights/{insight_id}/dismiss", dependencies=[Depends(_memory_account)])
def dismiss_insight(insight_id: str) -> dict[str, object]:
    """Dismiss a delivery without mutating the graph claim."""
    if not _insights().dismiss(insight_id):
        raise HTTPException(status_code=409, detail="Insight is missing or resolved")
    return {"insight_id": insight_id, "state": "dismissed"}


@app.get("/api/insights/{insight_id}/history", dependencies=[Depends(_memory_account)])
def insight_history(insight_id: str) -> dict[str, object]:
    """Return delivery and owner-resolution audit events."""
    return {"history": _insights().history(insight_id)}


@app.get("/api/research")
def research_documents() -> dict[str, object]:
    """List the curated research documents the user has ingested."""
    documents = _research().documents()
    _read_rows("research_documents", len(documents))
    return {"documents": documents}


@app.post(_RESEARCH_UPLOAD_PATH)
async def research_ingest(
    file: Annotated[UploadFile, File(description="Owner-local research source")],
    source_title: Annotated[str | None, Form(max_length=300)] = None,
    source_ref: Annotated[str | None, Form(max_length=1_000)] = None,
    force: Annotated[bool, Form()] = False,
) -> dict[str, object]:
    """Validate, extract/OCR, preserve, and index one local source."""
    from therapy.knowledge.research_ingest import MAX_SOURCE_BYTES

    with _audit("research_ingest", "research"):
        filename = file.filename or ""
        payload = await file.read(MAX_SOURCE_BYTES + 1)
        await file.close()
        from therapy.observability.model import WorkloadClass
        from therapy.observability.telemetry import run_in_thread

        try:
            # Extraction, OCR and the index's recall all block; none of it on the loop.
            result = await run_in_thread(
                WorkloadClass.BATCH,
                _research().ingest_bytes,
                payload,
                filename,
                file.content_type,
                source_title=source_title,
                source_ref=source_ref,
                force=force,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except TombstoneKeyUnavailable:
            raise
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return {
            "ingest": result,
            "document": _research().document(result["document_id"]),
        }


@app.get("/api/research/query")
def research_query(
    q: Annotated[str, Query(min_length=1, max_length=2_000)],
    k: Annotated[int, Query(ge=1, le=20)] = 3,
    threshold: Annotated[float, Query(ge=0, le=1)] = 0.28,
) -> dict[str, object]:
    """Answer a psychoeducation query from the literature, with citations."""
    results = _research().query(q, k=k, threshold=threshold)
    _read_rows("research_query", len(results))
    return {
        "answer": "\n\n".join(
            f"{result['text']} {result['citation']}" for result in results
        ),
        "sources": [
            {
                "document_id": result["document_id"],
                "title": result["source_title"],
                "ref": result["source_ref"],
                "page": result["page"],
                "section": result["heading"],
                "anchor": result["anchor"],
                "citation": result["citation"],
            }
            for result in results
        ],
    }


@app.get("/api/research/{document_id}")
def research_document(document_id: int) -> dict[str, object]:
    """Return source metadata and OCR/digital block preview."""
    document = _research().document(document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Research document not found")
    return {"document": document}


@app.patch("/api/research/{document_id}/blocks/{anchor}")
def correct_research_block(
    document_id: int, anchor: str, body: ResearchBlockCorrection
) -> dict[str, object]:
    """Apply one owner OCR correction and rebuild the semantic index."""
    from therapy.knowledge.research import StaleBlockConflictError

    with _audit("correct_research_block", "research"):
        try:
            document = _research().correct_block(
                document_id,
                anchor,
                body.text,
                expected_text=body.expected_text,
                expected_document_token=body.expected_document_token,
            )
        except StaleBlockConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        if not document:
            raise HTTPException(status_code=404, detail="Research block not found")
        return {"document": document}


@app.post("/api/research/{document_id}/reindex")
def reindex_research(document_id: int) -> dict[str, int]:
    """Rebuild one document using the configured model/policy version."""
    with _audit("reindex_research", "research"):
        if _research().document(document_id) is None:
            raise HTTPException(status_code=404, detail="Research document not found")
        return {"chunks_indexed": _research().reindex(document_id)}


@app.delete("/api/research/{document_id}")
def delete_research(
    document_id: int,
    expected_document_token: Annotated[str | None, Query(max_length=128)] = None,
) -> dict[str, int]:
    """Delete one source artifact, extraction, and semantic index."""
    from therapy.knowledge.research import StaleBlockConflictError

    with _audit("delete_research", "research"):
        try:
            deleted = _research().delete_document(
                document_id,
                expected_document_token=expected_document_token,
                require_document_token=True,
            )
        except StaleBlockConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if not deleted:
            raise HTTPException(status_code=404, detail="Research document not found")
        return {"deleted": document_id}


@app.get("/api/proactivity")
def proactivity_settings() -> dict[str, object]:
    """Return all four opt-in channel settings."""
    channels = proactivity_service().settings()
    _read_rows("proactivity_settings", len(channels))
    return {"channels": channels}


_DETECTED_CRISIS_COUNTRY = "therapy_crisis_detected"
_CRISIS_COUNTRY_OVERRIDE = "therapy_crisis_override"
_CRISIS_COUNTRY_HEADER = "X-Therapy-Crisis-Country"
_CONFIRMED_CRISIS_COUNTRY_HEADER = "X-Therapy-Confirmed-Crisis-Country"


def _request_crisis_country(request: Request) -> str | None:
    confirmed = request.headers.get(_CONFIRMED_CRISIS_COUNTRY_HEADER)
    if confirmed is not None:
        return crisis_location_code(confirmed)
    return _select_crisis_location(
        crisis_country_code(request.cookies.get(_CRISIS_COUNTRY_OVERRIDE)),
        crisis_location_code(request.cookies.get(_DETECTED_CRISIS_COUNTRY)),
    )


def _select_crisis_location(override: str | None, detected: str | None) -> str | None:
    if override == "CA" and detected == NUNAVUT_CRISIS_LOCATION:
        return detected
    return override or detected


def _set_crisis_country_cookie(
    response: Response, request: Request, key: str, country: str | None,
    *, max_age: int | None = None,
) -> None:
    if country is None:
        response.delete_cookie(key, httponly=True, secure=request.url.scheme == "https")
    else:
        response.set_cookie(
            key, country, max_age=max_age, httponly=True,
            secure=request.url.scheme == "https",
        )


@app.post("/api/timezone", response_model=dict[str, object])
def report_timezone(
    body: TimezoneReport, request: Request, response: Response
) -> dict[str, object] | JSONResponse:
    """Reconcile the browser's IANA zone with the stored one.

    Deliberately **not** geolocation. `Intl.DateTimeFormat().resolvedOptions()`
    already knows the answer: no permission prompt, no coordinates, no network,
    IANA-correct, and it follows the OS when the owner travels. Asking for
    location to set a clock would be a real privacy ask from an app whose whole
    posture is data minimisation, for information we already have.

    Deliberately **not** folded into `/api/offer` either, though the spec says
    "on connect": opening a conversation is about to stop following from connecting
    at all, so a zone that only arrives with a WebRTC handshake would stop
    arriving for anyone who just reads. Launch is the honest trigger.
    """
    proactivity = proactivity_service()
    crisis_headers: dict[str, str] = {}
    detected = crisis_location_code(request.cookies.get(_DETECTED_CRISIS_COUNTRY))
    override = crisis_country_code(request.cookies.get(_CRISIS_COUNTRY_OVERRIDE))
    if body.action == "detect":
        detected = crisis_location_for_timezone(body.timezone)
        _set_crisis_country_cookie(response, request, _DETECTED_CRISIS_COUNTRY, detected)
        response.headers[_CRISIS_COUNTRY_HEADER] = _select_crisis_location(override, detected) or ""
        crisis_headers = {
            "Set-Cookie": response.headers["set-cookie"],
            _CRISIS_COUNTRY_HEADER: response.headers[_CRISIS_COUNTRY_HEADER],
        }
    crisis = _crisis_resources_payload(detected, override)
    try:
        if body.action == "accept":
            state = proactivity.accept_timezone(body.timezone)
        elif body.action == "decline":
            state = proactivity.decline_timezone(body.timezone)
        else:
            state = proactivity.detected_timezone(body.timezone)
    except ValueError as exc:
        return JSONResponse(
            {"detail": str(exc), "crisis": crisis}, status_code=422, headers=crisis_headers,
        )
    return {**state, "crisis": crisis}


@app.put("/api/proactivity/{channel}")
def update_proactivity(
    channel: Literal["push", "greeting", "check_in", "digest"],
    body: ProactivityChannelPatch,
) -> dict[str, object]:
    """Validate and persist one channel's owner controls."""
    try:
        settings = proactivity_service().update_settings(
            channel,
            enabled=body.enabled,
            timezone=body.timezone,
            quiet_start=body.quiet_start,
            quiet_end=body.quiet_end,
            schedule_time=body.schedule_time,
            schedule_day=body.schedule_day,
            frequency=body.frequency,
            topic=body.topic,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"channel": settings}


_REFLECTION_HISTORY_STATES: frozenset[str] = frozenset(
    {"delivered", "shown", "snoozed", "confirmed"}
)


@app.get("/api/proactivity/jobs")
def proactivity_jobs() -> dict[str, object]:
    """Return the observable persistent outreach ledger, offered reflections, and next window."""
    service = proactivity_service()
    store = _store()
    insights = _insights()
    insights.ensure_reflection_payloads()
    with store._connect() as db, db:  # pyright: ignore[reportPrivateUsage]
        db.execute("BEGIN")
        reflections: list[dict[str, object]] = []
        for record in insights.list(transaction=db):
            if record["state"] not in _REFLECTION_HISTORY_STATES or not record.get("delivered_at"):
                continue
            item = _client_reflection(record, connection=db)
            if service.reflection_allowed(db, record["id"], delivery_text=str(item.get("delivery_text") or "")):
                reflections.append(item)
    return {
        "jobs": service.jobs(),
        "reflections": reflections,
        "upcoming": service.next_scheduled(),
    }


@app.post("/api/proactivity/jobs/{job_id}/suppress")
def suppress_proactivity_job(job_id: str) -> dict[str, object]:
    """Skip one upcoming outreach job at the owner's request."""
    job = proactivity_service().suppress_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="No upcoming job to skip")
    return {"job": job}


@app.post("/api/proactivity/jobs/{job_id}/opened")
def mark_proactivity_job_opened(job_id: str) -> dict[str, object]:
    """Record that a delivered outreach contact was opened."""
    job = proactivity_service().mark_opened(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="No delivered contact to open")
    return {"job": job}


@app.get("/api/proactivity/jobs/{job_id}/message")
def check_in_message(job_id: str) -> dict[str, object]:
    messages = proactivity_service().in_app_messages(job_id=job_id)
    if not messages:
        raise HTTPException(status_code=404, detail="Check-in unavailable")
    return messages[0]


@app.post("/api/proactivity/jobs/{job_id}/discuss")
async def discuss_proactivity_job(
    job_id: str, body: DiscussCheckInRequest | None = None
) -> dict[str, object]:
    """Open a new voice conversation grounded in a delivered check-in's topic/phrase."""
    service = proactivity_service()
    discussion = _Discussion(job_id=job_id)
    job = service.get_job(job_id)
    if job is None or (job["channel"] != "check_in" and job["reach"] not in {"opened", "sent", "seen"}):
        raise HTTPException(status_code=404, detail="No sent check-in to discuss")
    message = check_in_message(job_id) if job["channel"] == "check_in" else None
    discussion.job = job
    discussion.message = message
    discussion.insight_id = str(message["insight_id"]) if message and message.get("insight_id") else job.get("insight_id")
    discussion.check()
    check_in = message is not None and not message.get("insight_id")
    if message is not None:
        from therapy.dialogue.outreach import clean_job_message

        about = str(message.get("about") or "")
        topic = clean_job_message(message["message"], about=about, grounding=message.get("context")) or about
    else:
        topic = (job["message"] or job["about"] or "").strip()
    if not check_in and not topic:
        raise HTTPException(status_code=400, detail="Check-in has no topic to discuss")
    store = _store()
    account = current_account.get()
    account_id = account.account_id if account else DEFAULT_ACCOUNT_ID
    req_persona = body.persona if body and body.persona in {"luna", "nico"} else None
    persona = req_persona or "luna"
    req_lang = body.language if body and body.language in {"en", "es", "pt"} else None
    language = req_lang or store.usual_user_language() or "en"
    opening_text = ""
    if not message or not message.get("discussed_session_id"):
        if topic:
            opening_text = await _author_spoken_opening(
                topic, persona=persona, language=language, account_id=account_id, before_dispatch=discussion.check,
            )
        else:
            opening_text = {
                "es": "Hola. ¿Cómo estás hoy?",
                "pt": "Oi. Como você está hoje?",
            }.get(language, "Hey. How are you doing today?")
    session_id, opening_turn = await discussion.open(persona, language, opening_text)
    service.mark_opened(job_id, allowed=discussion.allowed)
    discussion.check()
    return {
        "session_id": session_id,
        "opening_turn": opening_turn,
    }


@app.get("/api/proactivity/topics/suppressed")
def suppressed_proactivity_topics() -> dict[str, list[str]]:
    """Return topics the owner has muted from proactive outreach."""
    return {"topics": proactivity_service().suppressed_topics()}


@app.post("/api/proactivity/topics/suppress")
def suppress_proactivity_topic(body: TopicSuppressionRequest) -> dict[str, object]:
    """Mute a proactive topic and retire any upcoming jobs about it."""
    cancelled = proactivity_service().suppress_topic(body.topic)
    return {"topic": body.topic, "cancelled": cancelled}


@app.post("/api/proactivity/topics/unsuppress")
def unsuppress_proactivity_topic(body: TopicSuppressionRequest) -> dict[str, object]:
    """Allow proactive outreach about a previously muted topic again."""
    try:
        removed = proactivity_service().unsuppress_topic(body.topic)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"topic": body.topic, "removed": removed}


@app.get("/api/push/public-key")
def push_public_key() -> dict[str, str]:
    """Return the local VAPID application-server public key."""
    return {"public_key": proactivity_service().vapid.public_key()}


@app.post("/api/push/subscriptions")
def add_push_subscription(body: PushSubscriptionRequest) -> dict[str, str]:
    """Persist an encrypted Web Push subscription endpoint and keys."""
    subscription_id = proactivity_service().subscribe(
        body.endpoint, body.p256dh, body.auth
    )
    return {"subscription_id": subscription_id}


@app.delete("/api/push/subscriptions/{subscription_id}")
def remove_push_subscription(subscription_id: str) -> dict[str, str]:
    """Deactivate a browser subscription."""
    if not proactivity_service().unsubscribe(subscription_id):
        raise HTTPException(status_code=404, detail="Push subscription not found")
    return {"deleted": subscription_id}


@app.post("/api/push/test")
def send_push_test(body: PushTestRequest) -> dict[str, object]:
    """Send one content-free test push to confirm delivery on one browser."""
    try:
        status = proactivity_service().send_test_push(body.subscription_id)
    except Exception:
        raise HTTPException(
            status_code=502,
            detail="Push service refused the test notification",
        ) from None
    if status == "not_found":
        raise HTTPException(status_code=404, detail="Push subscription not found")
    if status == "expired":
        raise HTTPException(status_code=410, detail="Push subscription expired")
    return {"sent": True, "subscription_id": body.subscription_id}


@app.get("/api/proactivity/in-app")
def in_app_outreach(consume: bool = True) -> dict[str, object]:
    """Queue today's opted-in greeting and return local unseen outreach."""
    service = proactivity_service()
    job_id = service.queue_greeting()
    if job_id is not None:
        service.deliver(job_id)
    return {
        "messages": service.in_app_messages(consume=consume),
        "devices": service.device_count(),
    }


@app.post("/api/proactivity/in-app/{message_id}/snooze")
def snooze_check_in(message_id: str) -> dict[str, str]:
    if not proactivity_service().defer_check_in(message_id, dismiss=False):
        raise HTTPException(status_code=404, detail="Check-in unavailable")
    return {"snoozed": message_id}


@app.post("/api/proactivity/in-app/{message_id}/dismiss")
def dismiss_check_in(message_id: str) -> dict[str, str]:
    if not proactivity_service().defer_check_in(message_id, dismiss=True):
        raise HTTPException(status_code=404, detail="Check-in unavailable")
    return {"dismissed": message_id}


@app.post("/api/proactivity/in-app/{message_id}/seen")
def mark_in_app_outreach_seen(message_id: str) -> dict[str, str]:
    """Record that a waiting message was displayed to the person."""
    if not proactivity_service().mark_seen(message_id):
        raise HTTPException(status_code=404, detail="Message not found")
    return {"seen": message_id}


@app.get("/api/proactivity/digests")
def proactivity_digests() -> dict[str, object]:
    """Return owner-local written daily/weekly reflection digests."""
    digests = proactivity_service().digests()
    _read_rows("proactivity_digests", len(digests))
    return {"digests": digests}


async def _catch_up_on_finalization() -> list[str]:
    """Finalize what the last run left, past any session a worker holds again."""
    from therapy.memory.finalizer import finish_what_the_last_run_left

    finished = await finish_what_the_last_run_left(
        _store(),
        user_model=_model(),
        is_hosted=_session_is_hosted,
        is_scheduled=_session_is_closing,
    )
    for account_id, root in await asyncio.to_thread(member_accounts):
        try:
            with acting_for(account_id, root):
                finished += await finish_what_the_last_run_left(
                    _store(),
                    user_model=_model(),
                    is_hosted=_session_is_hosted,
                    is_scheduled=_session_is_closing,
                )
        except Exception as exc:
            from therapy.observability.logging import emit_event

            emit_event(
                "finalizer.account_catch_up_failed",
                severity=logging.ERROR,
                component="memory",
                operation="session",
                outcome="error",
                error_type=type(exc).__name__,
                exc=exc,
            )
    return finished


_ERASE_RECOVERY_DEADLINE_S: Final = 120.0
_ERASE_RECOVERY_RETRY_S: Final = 0.5


async def _erase_recovery_catalog_call[T](work: Callable[[], T]) -> T:
    """Finish a catalog call before shutdown gives up the data directory."""
    operation = asyncio.create_task(asyncio.to_thread(work))
    try:
        return await asyncio.shield(operation)
    except asyncio.CancelledError:
        await asyncio.gather(operation, return_exceptions=True)
        raise


def _erase_ownership_fds() -> tuple[int, ...]:
    from therapy.voice.workers.boot_record import RecordHeldElsewhere, ownership_lock

    if _data_dir_ownership is None:
        try:
            _own_the_data_dir()
        except RecordHeldElsewhere:
            return ()
    ownership = _data_dir_ownership
    return (
        ()
        if ownership is None
        else ownership.subprocess_fds(ownership_lock(_worker_record_path()))
    )


def _erase_recovery_status(status: str | None) -> None:
    from therapy.observability.logging import emit_event

    if status == getattr(app.state, "erase_recovery", None):
        return
    app.state.erase_recovery = status
    if status is not None:
        emit_event(
            "accounts.erase_recovery_deferred",
            severity=logging.ERROR,
            component="accounts",
            operation="erase",
            outcome=status,
        )


async def _run_bounded_member_erase(
    account_id: str, timeout: float, fds: tuple[int, ...]
) -> bool:
    from therapy.accounts.erase_recovery import recover_erase

    if timeout <= 0:
        return False
    try:
        return await recover_erase(account_id, timeout, fds)
    except (OSError, TimeoutError):
        return False


def _mark_extension_erases() -> None:
    pending = pending_account_erases()
    if not pending:
        return
    catalog = catalog_for()
    for account_id in pending:
        try:
            catalog.suspend_account(account_id)
        except KeyError:
            catalog.notify_account_removed(account_id)
            complete_operation(account_erase_operation(account_id))


async def _finish_interrupted_erases() -> None:
    """Retry marked erases without waiting on a busy member."""
    from therapy.observability.logging import emit_event

    global _recovering_erase
    catalog: Catalog | None = None
    candidates: list[str] | None = None
    while candidates is None or candidates:
        if not _erase_ownership_fds():
            _erase_recovery_status("waiting_for_ownership")
            await asyncio.sleep(_ERASE_RECOVERY_RETRY_S)
            continue
        _erase_recovery_status(None)
        if catalog is None or candidates is None:
            try:
                await _erase_recovery_catalog_call(_mark_extension_erases)
                catalog = await _erase_recovery_catalog_call(catalog_for)
                candidates = await _erase_recovery_catalog_call(catalog.interrupted_erases)
            except (OSError, sqlite3.Error):
                _erase_recovery_status("waiting_for_catalog")
                await asyncio.sleep(_ERASE_RECOVERY_RETRY_S)
                continue
        for account_id in candidates[:]:
            if account_id in _member_erase_operations:
                continue
            _recovering_erase = account_id
            try:
                if not await _erase_recovery_catalog_call(
                    partial(catalog.mark_erase_interrupted, account_id)
                ):
                    await _erase_recovery_catalog_call(_mark_extension_erases)
                    candidates.remove(account_id)
                    continue
                if not (fds := _erase_ownership_fds()):
                    _erase_recovery_status("waiting_for_ownership")
                    break
                finished = await _run_bounded_member_erase(
                    account_id, _ERASE_RECOVERY_DEADLINE_S, fds
                )
                if finished:
                    await _erase_recovery_catalog_call(partial(catalog.notify_account_removed, account_id))
                    await _erase_recovery_catalog_call(partial(complete_operation, account_erase_operation(account_id)))
                if finished or account_id not in await _erase_recovery_catalog_call(pending_account_erases):
                    candidates.remove(account_id)
                emit_event(
                    "accounts.erase_recovered",
                    severity=logging.INFO if finished else logging.ERROR,
                    component="accounts",
                    operation="erase",
                    outcome="success" if finished else "partial",
                )
            except Exception as exc:
                emit_event(
                    "accounts.erase_recovery_failed",
                    severity=logging.ERROR,
                    component="accounts",
                    operation="erase",
                    outcome="error",
                    error_type=type(exc).__name__,
                )
            finally:
                _recovering_erase = None
        if candidates:
            await asyncio.sleep(_ERASE_RECOVERY_RETRY_S)


def _voice_is_in_use() -> bool:
    """Report whether any conversation is live, finalizing or in its grace (LD13).

    "Live" as C2 §6.5 has it: any slot in main's metadata, stored yet or not, and
    any offer let in and not yet answered. "Finalizing" is main's own schedule, what
    a worker runs on its word included. Never `live`, which holds no conversation of
    a worker's (LD15).
    """
    from therapy.memory.finalizer import finalization_pending

    gateway = _voice_gateway
    hosting = isinstance(gateway, ReportsLanes) and not gateway.lane_counts().quiescent
    closing = isinstance(gateway, ReportsSlots) and gateway.closes_any_session()
    admitting = _offers_being_admitted > 0
    return finalization_pending() or hosting or closing or admitting


def _take_destructive_freeze() -> FreezeToken:
    token = _destructive_freeze.acquire()
    if token is None:
        raise HTTPException(
            status_code=409,
            detail="Another data restore or delete is still in progress",
        )
    return token


@contextmanager
def _session_delete_guard() -> Generator[None]:
    token = _take_destructive_freeze()
    try:
        yield
    finally:
        _destructive_freeze.release(token)


def _freeze_for_destructive_operation(account_id: str | None = None) -> FreezeToken:
    """Freeze voice and check existing calls without yielding the event loop."""
    if account_id is not None and account_id == _recovering_erase:
        raise HTTPException(
            status_code=409, detail="This account's erase is still in progress"
        )
    token = _take_destructive_freeze()
    try:
        if _voice_is_in_use():
            raise HTTPException(
                status_code=409,
                detail="Disconnect live conversations before data restore/delete",
            )
    except BaseException:
        _destructive_freeze.release(token)
        raise
    return token


async def _wait_for_restore_voice(request: Request) -> None:
    if not _voice_is_in_use():
        return
    wait_seconds = float(os.environ.get("THERAPY_RESTORE_VOICE_WAIT_S", "300"))
    if not 0 <= wait_seconds < math.inf:
        raise ValueError(
            "THERAPY_RESTORE_VOICE_WAIT_S must be a nonnegative finite number of seconds"
        )
    disconnect = asyncio.ensure_future(request.receive())
    try:
        async with asyncio.timeout(wait_seconds):
            while _voice_is_in_use():
                done, _ = await asyncio.wait({disconnect}, timeout=0.1)
                if done:
                    if disconnect.result()["type"] == "http.disconnect":
                        raise HTTPException(
                            status_code=499, detail="Restore client disconnected"
                        )
                    raise HTTPException(
                        status_code=400, detail="Unexpected data after restore upload"
                    )
    except TimeoutError:
        if _voice_is_in_use():
            raise HTTPException(
                status_code=409,
                detail="A voice call is in progress; try again when it has ended.",
            ) from None
    finally:
        disconnect.cancel()
        await asyncio.gather(disconnect, return_exceptions=True)


async def _run_destructive_operation[T](
    token: FreezeToken, work: Callable[[], T], *, restore: bool = False
) -> T:
    """Own freeze release inside the task, including a failed task registration."""

    async def apply_and_recycle() -> T:
        from therapy.data import RestoreCommittedError
        from therapy.observability.model import WorkloadClass
        from therapy.observability.telemetry import run_in_thread

        started = False

        @wraps(work)
        def apply_restore() -> T:
            nonlocal started
            started = True
            return work()

        try:
            try:
                result = await run_in_thread(WorkloadClass.BACKGROUND, apply_restore if restore else work)
            except RestoreCommittedError as exc:
                await _recycle_after_destructive_operation(restore=restore)
                raise HTTPException(
                    status_code=500,
                    detail="The archive committed and voice recovered after a key reload failure.",
                ) from exc
            except Exception:
                # Once apply starts, a lost acknowledgement can hide a committed archive.
                if started:
                    await _recycle_after_destructive_operation(restore=True)
                raise
            await _recycle_after_destructive_operation(restore=restore)
            return result
        finally:
            _destructive_freeze.release(token)
            task = asyncio.current_task()
            if task is not None:
                _destructive_operations.discard(task)

    execution = apply_and_recycle()
    try:
        operation = asyncio.create_task(execution)
    except BaseException:
        execution.close()
        _destructive_freeze.release(token)
        raise
    try:
        _destructive_operations.add(cast("asyncio.Future[object]", operation))
    except Exception:
        await asyncio.shield(operation)
        raise
    return await asyncio.shield(operation)


async def _hold_destructive_freeze[T](
    token: FreezeToken, work: Awaitable[T], *, erasing_account: str | None = None
) -> T:
    operation = asyncio.ensure_future(work)
    _destructive_operations.add(cast("asyncio.Future[object]", operation))
    if erasing_account is not None:
        _member_erase_operations[erasing_account] = cast(
            "asyncio.Future[object]", operation
        )

    def ended(done: asyncio.Future[T]) -> None:
        _destructive_operations.discard(cast("asyncio.Future[object]", done))
        if erasing_account is not None:
            _member_erase_operations.pop(erasing_account)
        if not done.cancelled() and done.exception() is None:
            _recycle_member_after_destructive_operation(token)
        else:
            _destructive_freeze.release(token)

    operation.add_done_callback(ended)
    return await asyncio.shield(operation)


def _recycle_member_after_destructive_operation(token: FreezeToken) -> None:
    pool = _worker_pool
    if pool is not None:
        pool.recycle()
    gateway = _voice_gateway
    if isinstance(gateway, ForgetsSessions):
        gateway.forget_sessions()
    _destructive_freeze.release(token)


async def _drain_destructive_operations(timeout: float) -> None:
    """Wait for any restore or delete-all still running to end, and recycle.

    Its thread goes on whatever the loop does; past `timeout` that is reported
    and the work left to the thread, its freeze still held.
    """
    from therapy.observability.logging import emit_event

    running = tuple(_destructive_operations)
    if not running:
        return
    _, unfinished = await asyncio.wait(running, timeout=timeout)
    if unfinished:
        emit_event(
            "data.destructive_drain",
            severity=logging.ERROR,
            component="data",
            operation="shutdown",
            outcome="timeout",
            count=len(unfinished),
        )


async def _recycle_after_destructive_operation(*, restore: bool) -> None:
    """Retry main-process refresh and worker replacement until recovery or shutdown."""
    from therapy.observability.logging import emit_event
    from therapy.observability.model import WorkloadClass
    from therapy.observability.telemetry import run_in_thread
    from therapy.voice.workers.supervisor import WorkerPoolSupervisor

    global _voice_recycle_failed, _voice_reload_reason
    _voice_recycle_failed = True
    _voice_reload_reason = (
        "Reloading owner data and voice workers after the data change."
    )
    pause = _WORKER_RELOAD_RETRY_S
    while True:
        try:
            if restore:
                await run_in_thread(WorkloadClass.BACKGROUND, _data()._refresh_keys)  # pyright: ignore[reportPrivateUsage]
            pool = _worker_pool
            if pool is not None:
                pool.recycle()
                if isinstance(cast("object", pool), WorkerPoolSupervisor):
                    while pool.health != "ready":
                        if pool.health == "unavailable":
                            raise RuntimeError(
                                "Replacement voice workers are unavailable"
                            )
                        if _children_stopping:
                            break
                        await asyncio.sleep(0.1)
            gateway = _voice_gateway
            if isinstance(gateway, ForgetsSessions):
                gateway.forget_sessions()
        except Exception as exc:
            _voice_reload_reason = (
                f"Owner data or voice worker reload failed ({type(exc).__name__}). "
                "Recovery will retry automatically."
            )
            emit_event(
                "data.worker_reload",
                severity=logging.ERROR,
                component="data",
                operation="worker_reload",
                outcome="error",
                error_type=type(exc).__name__,
            )
            if _children_stopping:
                raise HTTPException(
                    status_code=503,
                    detail="Voice reload stopped because the app is shutting down",
                ) from exc
            await asyncio.sleep(pause)
            pause = min(pause * 2, _WORKER_RELOAD_MAX_PAUSE_S)
        else:
            _voice_recycle_failed = False
            _voice_reload_reason = None
            return



def _require_no_destructive_operation() -> None:
    """Refuse new conversations while a restore or delete-all is frozen (§6.1).

    The 503 `warming` the client already retries through: in C2 terms, no
    worker is assignable while the freeze holds (assignment rule 5).
    """
    if _destructive_freeze.held:
        _raise_destructive_operation()


def _raise_destructive_operation() -> Never:
    raise HTTPException(
        status_code=503,
        detail={
            "reason": "warming",
            "message": "Your data is being restored or deleted.",
        },
        headers={"Retry-After": "1"},
    )


def _prepare_restore(
    payload: bytes, received_digest: bytes
) -> Callable[[], dict[str, int | str]]:
    """Bind the spool readback to the received bytes, then validate the archive."""
    from therapy.data import validate_snapshot_tombstone_key

    if sha256(payload).digest() != received_digest:
        raise HTTPException(
            status_code=422, detail="Restore archive changed while reading the upload"
        )
    try:
        decoded = json.loads(payload)
        if not isinstance(decoded, dict):
            raise ValueError("restore snapshot root must be an object")
        raw_snapshot = cast(dict[object, object], decoded)
        if not all(isinstance(key, str) for key in raw_snapshot):
            raise ValueError("restore snapshot field names must be strings")
        snapshot = cast(dict[str, object], raw_snapshot)
        validate_snapshot_tombstone_key(snapshot)
        apply = _data().prepare_restore(snapshot)
    except (DataVolumeRefused, ValueError, sqlite3.IntegrityError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    def restore() -> dict[str, int | str]:
        try:
            return apply()
        except (DataVolumeRefused, ValueError, sqlite3.IntegrityError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    return restore


_DRAIN_CONFLICT_DETAIL: Final = (
    "An update is finishing an active conversation. Try again in a moment."
)


def _drain_conflict_response() -> JSONResponse:
    return JSONResponse(
        status_code=409,
        content={"detail": _DRAIN_CONFLICT_DETAIL, "code": "drain_in_progress"},
    )


@app.get("/api/data/destructive-readiness", response_model=dict[str, bool])
def destructive_readiness() -> dict[str, bool] | JSONResponse:
    """Report whether destructive data actions can proceed before client teardown."""
    if SUPERVISION.external_drain_active or SUPERVISION.draining:
        return _drain_conflict_response()
    if _destructive_freeze.held or _restore_upload_slot.held:
        return JSONResponse(
            status_code=409,
            content={
                "detail": "Another data restore or delete is still in progress",
                "code": "operation_in_progress",
            },
        )
    return {"ready": True}


@app.get("/api/data/export")
def export_owner_data() -> Response:
    """Download one complete inspectable owner-data JSON snapshot."""
    from therapy.data import DataExportRetry, export_database_access

    with _audit("export_owner_data", "data"):
        try:
            with export_database_access():
                payload = _data().export_json()
        except DataExportRetry as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return Response(
            payload,
            media_type="application/json",
            headers={
                "Content-Disposition": 'attachment; filename="therapy-export.json"'
            },
        )


@app.post(
    _RESTORE_UPLOAD_PATH,
    response_model=dict[str, object],
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {
                "multipart/form-data": {
                    "schema": {
                        "type": "object",
                        "required": ["file"],
                        "properties": {
                            "file": {
                                "type": "string",
                                "format": "binary",
                                "description": "TheraPy owner-data JSON export",
                            }
                        },
                    }
                }
            },
        }
    },
)
async def restore_owner_data(
    request: Request, finish: str | None = None
) -> dict[str, object] | Response:
    """Receive and validate a snapshot before freezing conversations to apply it.

    `finish` names a partial restore; it only completes that restore's WAL checkpoint.
    """
    from therapy.data import DataOperationSuperseded, DataPartialRestore
    from therapy.observability.model import WorkloadClass
    from therapy.observability.telemetry import run_in_thread

    with _audit("restore_owner_data", "data"):
        if SUPERVISION.external_drain_active or SUPERVISION.draining:
            return _drain_conflict_response()
        if _destructive_freeze.held:
            raise HTTPException(
                status_code=409,
                detail="Another data restore or delete is still in progress",
            )
        if finish is not None:
            try:
                finished = await run_in_thread(
                    WorkloadClass.BACKGROUND, _data().finish_restore, finish
                )
            except DataOperationSuperseded as exc:
                raise HTTPException(
                    status_code=409,
                    detail="A later restore or erase replaced this restore; nothing was changed",
                ) from exc
            except DataPartialRestore as exc:
                return _partial_restore_response(exc)
            return {"restored": finished}
        slot = _restore_upload_slot.acquire()
        if slot is None:
            raise HTTPException(
                status_code=409,
                detail="Another data restore upload is still in progress",
            )

        preparation: asyncio.Task[Callable[[], dict[str, int | str]]] | None = None

        def release_upload(
            done: asyncio.Task[Callable[[], dict[str, int | str]]],
        ) -> None:
            _restore_upload_slot.release(slot)
            if not done.cancelled():
                done.exception()

        try:
            payload, received_digest = await _restore_upload(request)
            preparation = asyncio.create_task(
                run_in_thread(
                    WorkloadClass.BACKGROUND, _prepare_restore, payload, received_digest
                )
            )
            del payload
            apply = await asyncio.shield(preparation)
        finally:
            if preparation is not None and not preparation.done():
                preparation.add_done_callback(release_upload)
            else:
                _restore_upload_slot.release(slot)
        token = _take_destructive_freeze()
        try:
            await _wait_for_restore_voice(request)
        except BaseException:
            _destructive_freeze.release(token)
            raise
        partial: list[DataPartialRestore] = []

        def restore() -> dict[str, int | str]:
            try:
                return apply()
            except DataPartialRestore as exc:
                partial.append(exc)
                return exc.restored

        result = await _run_destructive_operation(token, restore, restore=True)
        if partial:
            return _partial_restore_response(partial[0])
        return {"restored": result}


def _partial_restore_response(partial: "DataPartialRestore") -> JSONResponse:
    return JSONResponse(
        status_code=503,
        content={
            "restored": partial.restored,
            "restore": "partial",
            "detail": "The archive is active. Previous data may still be on disk.",
            "retry": f"{_RESTORE_UPLOAD_PATH}?finish={partial.token}",
        },
        headers={"Retry-After": "1"},
    )


class _RestoreMultipartParser(MultiPartParser):
    """Hash the selected file part before the parser writes it to the spool."""

    file_digest: bytes | None = None
    _hash_part = False

    def on_headers_finished(self) -> None:
        super().on_headers_finished()
        part = self._current_part
        self._hash_part = part.field_name == "file" and part.file is not None
        if self._hash_part:
            self._part_hash = sha256()

    def on_part_data(self, data: bytes, start: int, end: int) -> None:
        super().on_part_data(data, start, end)
        if self._hash_part:
            self._part_hash.update(memoryview(data)[start:end])

    def on_part_end(self) -> None:
        super().on_part_end()
        if self._hash_part:
            self.file_digest = self._part_hash.digest()


async def _restore_upload(request: Request) -> tuple[bytes, bytes]:
    """Read and hash the snapshot from the middleware-bounded multipart request."""
    maximum = _RESTORE_MAX_BYTES
    if not request.headers.get("content-type", "").startswith("multipart/form-data"):
        raise HTTPException(status_code=422, detail="Restore snapshot is missing")
    parser = _RestoreMultipartParser(request.headers, request.stream())
    try:
        form = await parser.parse()
    except MultiPartException as exc:
        raise HTTPException(status_code=400, detail=exc.message) from exc
    try:
        upload = form.get("file")
        digest = parser.file_digest
        if not isinstance(upload, StarletteUploadFile) or digest is None:
            raise HTTPException(status_code=422, detail="Restore snapshot is missing")
        payload = await upload.read(maximum + 1)
    finally:
        await form.close()
    if len(payload) > maximum:
        raise HTTPException(status_code=413, detail="Restore snapshot is too large")
    return payload, digest


def erase_marked_member(account_id: str) -> bool:
    """In the bounded child, remove an already marked member."""
    from therapy.observability.logging import emit_event

    try:
        catalog = catalog_for()
        if account_id not in catalog.interrupted_erases():
            return True
        root = catalog.account_root(account_id)
        if root is None:
            raise ValueError("the owner's account cannot be removed")
        if root.exists():
            with acting_for(account_id, root), suppress_lifecycle_notification():
                _data().delete_all()
            forget_root(root)
            shutil.rmtree(root)
        catalog.forget_account(account_id)
    except Exception as exc:
        emit_event(
            "accounts.erase_partial",
            severity=logging.ERROR,
            component="accounts",
            operation="erase",
            outcome="partial",
            error_type=type(exc).__name__,
        )
        return False
    return True


async def _erase_member_in_foreground(account_id: str) -> bool:
    from therapy.observability.logging import emit_event

    loop = asyncio.get_running_loop()
    deadline = loop.time() + _ERASE_RECOVERY_DEADLINE_S
    if not (fds := _erase_ownership_fds()):
        raise HTTPException(
            status_code=503, detail="Cannot verify data-directory ownership. Try again."
        )
    try:
        catalog = await asyncio.to_thread(catalog_for)
        root = await asyncio.to_thread(catalog.account_root, account_id)
        if root is None:
            return False
        await asyncio.to_thread(begin_operation, account_erase_operation(account_id))
        await asyncio.to_thread(catalog.suspend_account, account_id)
        if not await asyncio.to_thread(catalog.mark_erase_interrupted, account_id):
            return False
        finished = await _run_bounded_member_erase(
            account_id, deadline - loop.time(), fds
        )
        forget_root(root)
        if finished:
            await asyncio.to_thread(catalog.notify_account_removed, account_id)
            await asyncio.to_thread(complete_operation, account_erase_operation(account_id))
        return finished
    except Exception as exc:
        emit_event(
            "accounts.erase_partial",
            severity=logging.ERROR,
            component="accounts",
            operation="erase",
            outcome="partial",
            error_type=type(exc).__name__,
        )
        return False


@app.delete("/api/data", response_model=dict[str, bool])
async def delete_owner_data(body: DeleteAllRequest) -> dict[str, bool] | JSONResponse:
    """Erase the caller's data while keeping the account and sign-in."""
    del body
    account = current_account.get()
    account_id = None if account is None or account.is_owner else account.account_id
    with _audit("delete_owner_data", "data"):
        if SUPERVISION.external_drain_active or SUPERVISION.draining:
            return _drain_conflict_response()
        if _restore_upload_slot.held:
            raise HTTPException(
                status_code=409, detail="A data restore upload is still in progress"
            )
        token = _freeze_for_destructive_operation(account_id)
        if not await _run_destructive_operation(token, _erase_account_data):
            return JSONResponse(status_code=503, content=_PARTIAL_ERASE)
        return {"deleted": True}


async def delete_account(
    body: DeleteAccountRequest, response: Response
) -> dict[str, bool] | JSONResponse:
    """Allow a guest to erase their own account and data."""
    del body
    with _audit("delete_account", "accounts"):
        account = current_account.get()
        if account is None:
            raise HTTPException(status_code=401, detail="signed_out")
        if account.is_owner:
            raise HTTPException(
                status_code=409, detail="The owner's account cannot be removed"
            )
        if _restore_upload_slot.held:
            raise HTTPException(
                status_code=409, detail="A data restore upload is still in progress"
            )
        account_id = account.account_id
        if SUPERVISION.draining or SUPERVISION.is_externally_resident_account(account_id):
            return _drain_conflict_response()
        token = _freeze_for_destructive_operation(account_id)
        if not await _hold_destructive_freeze(
            token, _erase_member_in_foreground(account_id), erasing_account=account_id
        ):
            return JSONResponse(status_code=503, content=_PARTIAL_ERASE)
        response.delete_cookie(SESSION_COOKIE, path="/", secure=True, httponly=True)
        return {"deleted": True}


async def remove_account(
    account_id: str, body: DeleteAllRequest
) -> dict[str, str] | JSONResponse:
    """The owner removes a guest completely: data, data root and account record."""
    del body
    with _audit("remove_account", "accounts"):
        await asyncio.to_thread(_check_removable, account_id)
        if SUPERVISION.draining or SUPERVISION.is_externally_resident_account(account_id):
            return _drain_conflict_response()
        token = _freeze_for_destructive_operation(account_id)
        if not await _hold_destructive_freeze(
            token, _erase_member_in_foreground(account_id), erasing_account=account_id
        ):
            return JSONResponse(status_code=503, content=_PARTIAL_ERASE)
        return {"removed": account_id}


def _check_removable(account_id: str) -> None:
    try:
        root = catalog_for().account_root(account_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Account not found") from None
    except Exception:
        raise HTTPException(
            status_code=503, detail="Could not look up the account. Try again."
        ) from None
    if root is None:
        raise HTTPException(
            status_code=409, detail="The owner's account cannot be removed"
        )


_PARTIAL_ERASE: Final = {
    "detail": "The erase is partial: some erased words may still be on disk. Try again.",
    "erase": "partial",
}


def _erase_account_data() -> bool:
    """Erase everything; False when the rows are gone but bytes may remain.

    A partial erase still ends the operation normally, so the workers are
    recycled: what they cached is gone from the database either way.
    """
    from therapy.data import DataPartialErase

    try:
        _data().delete_all()
    except DataPartialErase:
        return False
    return True


def _require_acceptance_capture() -> None:
    """Acceptance routes forbid disabled capture."""
    from therapy.observability.capture import capture_service
    from therapy.observability.model import CaptureMode

    service = capture_service()
    if service is not None and service.mode is CaptureMode.DISABLED:
        raise HTTPException(
            status_code=409,
            detail="acceptance routes require capture (mode is disabled)",
        )


OWNER_PRINCIPAL = "owner"


def _principal_tokens() -> dict[str, str]:
    """Parse ``THERAPY_PRINCIPAL_TOKENS`` into a bearer-token → principal mapping.

    Format: comma-separated ``token=principal`` pairs. Empty (the MVP) means one
    owner behind the tailnet, and no credential is required.
    """
    raw = os.getenv("THERAPY_PRINCIPAL_TOKENS", "")
    tokens: dict[str, str] = {}
    for pair in raw.split(","):
        token, sep, principal = pair.partition("=")
        if sep and token.strip() and principal.strip():
            tokens[token.strip()] = principal.strip()
    return tokens


def resolve_principal(request: Request) -> str:
    """Resolve the caller to a principal id — the seam voice turns will share.

    With no tokens configured the single owner is assumed. Once tokens exist a
    bearer credential is required and must resolve, so the endpoint is ready to
    tell one user's turns from another's the day the app becomes multi-user.
    """
    tokens = _principal_tokens()
    if not tokens:
        return OWNER_PRINCIPAL
    scheme, _, credential = request.headers.get("authorization", "").partition(" ")
    if scheme.lower() != "bearer" or not credential:
        raise HTTPException(status_code=401, detail="Authentication required")
    principal = tokens.get(credential)
    if principal is None:
        raise HTTPException(status_code=403, detail="Unknown credential")
    return principal


class _TextTurnResponse(JSONResponse):
    def __init__(
        self,
        body: dict[str, object],
        *,
        status_code: int,
        background: BackgroundTask | None,
        on_failed_handoff: Callable[[], None] | None,
    ) -> None:
        super().__init__(body, status_code=status_code, background=background)
        self._on_failed_handoff = on_failed_handoff

    async def __call__(self, scope: Scope, receive: "Receive", send: "Send") -> None:
        try:
            await super().__call__(scope, receive, send)
        except BaseException:
            if self._on_failed_handoff is not None:
                with suppress(sqlite3.Error):
                    self._on_failed_handoff()
            raise


def _text_turn_response(
    service: "TextTurnService",
    result: "TextTurnResult",
    *,
    display_receipts: bool,
) -> JSONResponse:
    """Publish the reserved HTTP answer, recording the receipt after body handoff."""
    if service.store.transcript_generation() != result.generation:
        raise HTTPException(
            status_code=409, detail="Transcript changed during text turn"
        )
    token = result.display_token
    background = None
    on_failed_handoff = None
    issued_token = None
    deferred = result.deferred
    if token is not None:
        state = service.store.reserve_answer_display(
            result.session_id, result.answer_id, token, result.generation
        )
        deferred = state in ("deferred", "wait", "legacy")
        if state == "reserved":
            if display_receipts:
                issued_token = token
            else:
                background = BackgroundTask(
                    service.store.acknowledge_answer_display,
                    result.session_id,
                    result.answer_id,
                    token,
                    result.generation,
                )
            on_failed_handoff = partial(
                service.store.release_answer_display,
                result.session_id,
                result.answer_id,
                token,
                result.generation,
            )
    body: dict[str, object] = {
        "session_id": result.session_id,
        "reply": "" if deferred else result.reply,
        "answer_id": result.answer_id,
    }
    if issued_token is not None or any(ext.on_presentation_receipt for ext in get_extensions()):
        body["owner_generation"] = result.generation
    if issued_token is not None:
        body["display_token"] = issued_token
    if deferred:
        body["deferred"] = True
    if result.safety_action and not deferred:
        body["safety_action"] = True
    if not deferred:
        attached = _insights().get_for_turn(result.session_id, result.answer_id)
        if attached is not None:
            body["reflection"] = _client_reflection(attached)
    if result.processing_failed:
        body["processing_failed"] = True
    return _TextTurnResponse(
        body,
        background=background,
        status_code=503 if result.processing_failed else 200,
        on_failed_handoff=on_failed_handoff,
    )


@app.post("/api/turn")
async def text_turn(
    body: TurnRequest,
    principal: Annotated[str, Depends(resolve_principal)],
    crisis_country: Annotated[str | None, Depends(_request_crisis_country)] = None,
) -> JSONResponse:
    """One production text turn: a message in, the whole assistant reply out.

    The typed counterpart to a spoken turn — same persona, same assembled memory,
    same persisted history — for clients that type instead of speak. Keyed to the
    resolved principal rather than a WebRTC ``pc_id`` and safe to call while a
    voice session is live. Idempotent per ``client_turn_id`` so a retried submit
    replays the first reply instead of answering twice.
    """
    _require_no_destructive_operation()
    service = _text_turn_service()
    submission_id = None
    if body.client_turn_id is not None:
        identity = json.dumps((principal, body.client_turn_id), separators=(",", ":"))
        submission_id = "http/" + sha256(identity.encode()).hexdigest()
    token = request_crisis_country.set(crisis_country)
    try:
        with _destructive_freeze.writer() as admitted:
            if not admitted:
                _raise_destructive_operation()
            result = await service.turn(
                body.text,
                body.language,
                session_id=body.session_id,
                receipt_after_response=True,
                submission_id=submission_id,
                http_receipts=body.display_receipts,
            )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Session not found") from exc
    except StaleTranscriptGenerationError as exc:
        raise HTTPException(
            status_code=409, detail="Transcript changed during text turn"
        ) from exc
    except AnswerMembershipConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    finally:
        request_crisis_country.reset(token)
    return _text_turn_response(service, result, display_receipts=body.display_receipts)


@app.post("/api/presentation-receipts", status_code=204)
def presentation_receipts(body: PresentationReceiptBody) -> Response:
    with _destructive_freeze.writer() as admitted:
        if not admitted:
            _raise_destructive_operation()
        return submit_presentation_receipt(_store(), body)


@app.post("/api/turn/displayed", status_code=204)
def text_turn_displayed(
    body: TurnDisplayReceipt,
    _principal: Annotated[str, Depends(resolve_principal)],
) -> Response:
    """Acknowledge a negotiated delivery after the HTTP client persists its display."""
    if not _text_turn_service().store.acknowledge_answer_display(
        body.session_id,
        body.answer_id,
        body.display_token,
        body.owner_generation,
        allow_repeat=True,
    ):
        raise HTTPException(status_code=409, detail="Display reservation is stale")
    return Response(status_code=204)


@app.post("/api/testing/agent/turn")
async def acceptance_agent_turn(body: AcceptanceAgentTurn) -> dict[str, object]:
    """Run a deterministic production-shaped agent turn in explicit test mode."""
    if os.getenv("THERAPY_TEST_MODE") != "1":
        raise HTTPException(status_code=404, detail="Not found")
    _require_acceptance_capture()
    try:
        with _destructive_freeze.writer() as admitted:
            if not admitted:
                _raise_destructive_operation()
            result = await _acceptance_agent().turn(
                body.text,
                body.language,
                session_id=body.session_id,
                finalize=body.finalize,
            )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Session not found") from exc
    return dict(result)


@app.post("/api/testing/proactivity/run")
def acceptance_proactivity_run(body: AcceptanceOutreachRun) -> dict[str, object]:
    """Exercise persistent enqueue/delivery with an explicit acceptance clock."""
    if os.getenv("THERAPY_TEST_MODE") != "1":
        raise HTTPException(status_code=404, detail="Not found")
    _require_acceptance_capture()
    service = proactivity_service()
    try:
        job_id = service.enqueue(
            body.channel,
            body.due_at,
            idempotency_key=body.idempotency_key,
            topic=body.topic,
        )
        job = service.deliver(job_id, now=body.now)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"job": job}


# Process-wide token bucket for the client telemetry endpoint:
# never keyed by client IP, refills 1 token/s up to 60.
_client_bucket = {"tokens": 60.0, "updated": 0.0}
_CLIENT_BUCKET_CAPACITY = 60.0


def _client_bucket_take() -> bool:
    from therapy.observability import clock

    now = clock.now()
    elapsed = now - _client_bucket["updated"]
    _client_bucket["updated"] = now
    _client_bucket["tokens"] = min(
        _CLIENT_BUCKET_CAPACITY, _client_bucket["tokens"] + elapsed
    )
    if _client_bucket["tokens"] < 1.0:
        return False
    _client_bucket["tokens"] -= 1.0
    return True


def _client_telemetry_rejected(reason: str) -> None:
    """Fixed-schema broad evidence for a rejected batch — a bounded
    reason only, never payload values, headers, or origins."""
    from therapy.observability.logging import emit_event

    emit_event(
        "client_telemetry_rejected",
        component="server",
        operation="client_telemetry",
        outcome=reason,
        rate_limited=True,
    )


def _client_origin_allowed(origin: str | None, request: Request) -> bool:
    """Same-origin only: an Origin header is required, opaque/malformed
    origins are rejected, and scheme + netloc must both match the request
    (the proxy scheme wins when forwarded)."""
    if not origin or origin == "null":
        return False
    from urllib.parse import urlsplit

    try:
        parsed = urlsplit(origin)
    except ValueError:
        return False
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return False
    if parsed.path or parsed.query or parsed.fragment:
        return False
    forwarded_proto = request.headers.get("x-forwarded-proto", "")
    scheme = (
        forwarded_proto.split(",")[0].strip().lower()
        if forwarded_proto
        else request.url.scheme
    )
    return parsed.netloc == request.headers.get("host", "") and parsed.scheme == scheme


@contextmanager
def _client_trace_parent(traceparent: str | None) -> Generator[None, None, None]:
    """Adopt only a valid remote W3C traceparent; ignore all other context."""
    if not traceparent:
        yield
        return

    from opentelemetry import context as otel_context
    from opentelemetry import trace
    from opentelemetry.trace.propagation.tracecontext import (
        TraceContextTextMapPropagator,
    )

    extracted = TraceContextTextMapPropagator().extract(
        carrier={"traceparent": traceparent},
        context=otel_context.Context(),
    )
    span_context = trace.get_current_span(extracted).get_span_context()
    if not span_context.is_valid or not span_context.is_remote:
        yield
        return

    token = otel_context.attach(extracted)
    try:
        yield
    finally:
        otel_context.detach(token)


_TRANSPORT_LAYERS_IN_ORDER: tuple[tuple[str, str, frozenset[str]], ...] = (
    # Bottom of the stack first: each layer is built on the one above it in
    # this tuple, so the first unhealthy one is the cause and everything after
    # it is only the consequence of that. Naming the consequence would send
    # every reader to the wrong place.
    ("ice", "ice_state", frozenset({"connected", "completed"})),
    ("dtls", "dtls_state", frozenset({"connected"})),
    ("sctp", "sctp_state", frozenset({"connected"})),
    ("data_channel", "data_channel_state", frozenset({"open"})),
)
#: The two values a layer's state carries when the browser could not report a
#: real one. `transportProbeLabel` in `app.js` substitutes `none` when the stat
#: was absent and `other` when it held something outside the allowlist, and
#: both are collapsed to those words before the payload is sent, so neither can
#: be told apart from a genuine state by shape alone.
_TRANSPORT_STATE_UNREPORTED = frozenset({"none", "other"})


def _failed_transport_layer(event: ClientTelemetryEvent) -> str:
    """Which layer of the connection stopped working, from the reported states.

    Derived here rather than taken from the client, because this is a metric
    label: a name the browser chose would be a series the browser can invent,
    and the whole point of the allowlist is that it cannot. The client sends
    only the four states, which the schema already holds to closed sets.

    Two of the values in those closed sets are not states at all. `none` means
    the browser had no stat for the layer and `other` means it had one this
    server does not recognise, and neither is evidence that the layer failed --
    a `dtls_state` of `none` is the usual reading a fraction of a second after
    the offer, on a connection that goes on to work. Treating them as failures
    is how a healthy handshake gets filed under `failed_layer="dtls"`.

    So a sentinel ends the walk at `unknown` instead of continuing. Continuing
    would be worse than stopping: with this layer's health unproven, an
    unhealthy layer above it cannot be called the cause either, since it is
    exactly what a failure here would look like from above. `unknown` is the
    only honest answer, and it is a label an operator can act on -- a rising
    share of it means the probe itself needs work, which is a real finding
    rather than the silence the old `None` check produced.

    That check is gone. `require_complete_transport_probe` rejects a probe
    missing any of the four states before it reaches this function, so no
    payload could ever satisfy it and the branch was unreachable.
    """
    for layer, field, healthy in _TRANSPORT_LAYERS_IN_ORDER:
        state = getattr(event, field)
        if state in _TRANSPORT_STATE_UNREPORTED:
            return "unknown"
        if state not in healthy:
            return layer
    return "none"


async def _ingest_client_telemetry(request: Request) -> dict[str, str]:
    """Validate and aggregate one strict, same-origin client batch."""
    length = request.headers.get("content-length")
    if length is not None:
        try:
            declared_length = int(length)
        except ValueError:
            _client_telemetry_rejected("length_malformed")
            raise HTTPException(
                status_code=400, detail="malformed content-length"
            ) from None
        if declared_length > MAX_CLIENT_TELEMETRY_BYTES:
            _client_telemetry_rejected("too_large")
            raise HTTPException(status_code=413, detail="telemetry batch too large")
    if not _client_origin_allowed(request.headers.get("origin"), request):
        _client_telemetry_rejected("origin_rejected")
        raise HTTPException(status_code=403, detail="same-origin only")
    if not _client_bucket_take():
        _client_telemetry_rejected("rate_limited")
        raise HTTPException(status_code=429, detail="telemetry rate limited")

    raw = await request.body()
    if len(raw) > MAX_CLIENT_TELEMETRY_BYTES:
        _client_telemetry_rejected("too_large")
        raise HTTPException(status_code=413, detail="telemetry batch too large")
    from pydantic import ValidationError

    try:
        body = ClientTelemetryBatch.model_validate_json(raw)
    except ValidationError:
        # Never reflect payload-derived validation details back or into logs.
        _client_telemetry_rejected("schema_error")
        raise HTTPException(status_code=422, detail="invalid telemetry batch") from None

    from therapy.observability.telemetry import record_metric

    # Per-batch accumulator for the SW push lifecycle. Purposely not a module
    # global: each route call is one client batch, and a stale count must not
    # leak into the next one if the loop short-circuits.
    _push_lifecycle_outcomes: dict[str, int] = {}

    for event in body.events:
        candidate = event.candidate_type or "host"
        if event.name == "webrtc_sample":
            if event.rtt_ms is not None:
                record_metric(
                    "therapy_webrtc_rtt_seconds",
                    event.rtt_ms / 1000,
                    {"candidate_type": candidate},
                )
            if event.jitter_ms is not None:
                record_metric(
                    "therapy_webrtc_jitter_seconds",
                    event.jitter_ms / 1000,
                    {"candidate_type": candidate},
                )
            if event.packet_loss_ratio is not None:
                record_metric(
                    "therapy_webrtc_packet_loss_ratio",
                    event.packet_loss_ratio,
                    {"candidate_type": candidate},
                )
            if event.bitrate_kbps is not None:
                record_metric(
                    "therapy_webrtc_bitrate_kbps",
                    event.bitrate_kbps,
                    {"candidate_type": candidate},
                )
            if event.bytes_delta is not None:
                record_metric(
                    "therapy_webrtc_bytes_total",
                    event.bytes_delta,
                    {"candidate_type": candidate},
                )
            if event.concealed_samples is not None:
                record_metric(
                    "therapy_webrtc_concealed_samples_total",
                    event.concealed_samples,
                    {"candidate_type": candidate},
                )
        elif event.name == "transport_state":
            # One counter per transition, so a session that spent its time
            # reconnecting is visible as something other than a quiet one.
            record_metric(
                "therapy_transport_state_total",
                1,
                {"state": event.outcome},
            )
        elif event.name == "audio_capture_dropout" and event.dropout_count is not None:
            record_metric(
                "therapy_client_capture_dropout_packets_total", event.dropout_count
            )
        elif event.name == "voice_turn_check":
            from therapy.observability.logging import emit_event

            emit_event(
                "client_voice_turn_check", component="voice", operation="client_telemetry",
                outcome=event.outcome, provenance=event.provenance, duration_ms=event.duration_ms,
            )
        elif event.name == "audio_capture_backend":
            from therapy.observability.logging import emit_event

            emit_event(
                "client_audio_capture_backend", component="server",
                operation="client_telemetry", outcome=event.outcome,
                capture_producer=event.capture_producer, capture_reason=event.capture_reason,
                capture_ua_ch=event.capture_ua_ch, track_rate_hz=event.track_rate_hz,
                context_rate_hz=event.context_rate_hz,
            )
        elif event.name == "transport_probe":
            record_metric(
                "therapy_transport_probe_total",
                1,
                {
                    "outcome": event.outcome,
                    "failed_layer": _failed_transport_layer(event),
                    "relay_protocol": event.relay_protocol or "none",
                },
            )
        elif (
            event.name == "client_ttfa"
            and event.outcome == "success"
            and event.duration_ms is not None
        ):
            # Only the turns that were actually heard land in the histogram, so
            # a percentile here can never be flattered by a reply the owner
            # never got.
            #
            # Gated on the outcome as well as the duration, because the browser
            # is not trusted anywhere else on this endpoint and must not be
            # trusted here either. The schema admits `duration_ms` on any event,
            # so `{"outcome": "timeout", "duration_ms": 600000}` validates
            # cleanly; keying only off the duration's presence would let one
            # client regression, extension, or replayed batch write a
            # ten-minute observation into the SLI. That is the exact direction
            # the design says must never happen, and the browser's own
            # `settleTtfa` is the wrong place to enforce it alone.
            record_metric(
                "therapy_client_turn_ttfa_seconds",
                event.duration_ms / 1000,
            )
        elif event.name in ("peer_state", "ice_state"):
            record_metric(
                "therapy_webrtc_connection_total",
                1,
                {"candidate_type": candidate, "outcome": event.outcome},
            )
        elif event.name == "data_channel_state" and event.duration_ms is not None:
            record_metric(
                "therapy_webrtc_data_channel_open_seconds",
                event.duration_ms / 1000,
                {"outcome": event.outcome},
            )
        if event.dropped_events:
            record_metric(
                "therapy_client_dropped_events_total",
                event.dropped_events,
                {"name": event.name},
            )
        record_metric(
            "therapy_client_events_total",
            1,
            {"name": event.name, "outcome": event.outcome},
        )
        if event.name == "push_lifecycle" and event.outcome in PUSH_LIFECYCLE_OUTCOMES:
            # The SW and push-settings path report distinct bounded lifecycle
            # outcomes (`received`, `shown`, `clicked`, `refreshed`,
            # `deactivated`, `auto_healed`, `auto_heal_failed`,
            # `permission_default`, `permission_denied`, `granted_no_sub`,
            # `foreign_key`). Emit each distinct allowlisted outcome verbatim
            # with its per-batch count rather than collapsing to `pending`, so
            # operators can distinguish OS permission reset from subscription
            # drop and verify silent recovery directly in broad logs.
            _push_lifecycle_outcomes[event.outcome] = (
                _push_lifecycle_outcomes.get(event.outcome, 0) + 1
            )
    if _push_lifecycle_outcomes:
        from therapy.observability.logging import emit_event

        for outcome, count in _push_lifecycle_outcomes.items():
            emit_event(
                "client_push_lifecycle",
                component="server",
                operation="client_telemetry",
                outcome=outcome,
                count=count,
            )
    return {"status": "accepted"}


@app.post(_CLIENT_TELEMETRY_PATH)
async def client_telemetry(request: Request) -> dict[str, str]:
    """Strict first-party browser telemetry.

    Same-origin only; bounded size + token bucket BEFORE parsing; events
    aggregate to metrics and are never persisted; only fixed-schema
    rejection evidence is logged. A controlled W3C parent correlates this
    content-free span with the page's offer without entering the event body.
    """
    if os.environ.get("THERAPY_CLIENT_TELEMETRY", "0") != "1":
        raise HTTPException(status_code=404, detail="Not found")

    from therapy.observability.telemetry import broad_span

    with _client_trace_parent(request.headers.get("traceparent")):
        with broad_span(
            "client_telemetry", component="server", operation="client_telemetry"
        ):
            return await _ingest_client_telemetry(request)


def _crisis_resources_payload(detected: str | None, override: str | None) -> dict[str, object]:
    detail = None
    try:
        configured = crisis_contacts()
    except CrisisConfigurationError as exc:
        # Config validity only — never crisis activity inference.
        import logging as logging_module

        from therapy.observability.logging import emit_event

        emit_event(
            "crisis_config_invalid",
            severity=logging_module.ERROR,
            component="server",
            operation="crisis_config",
            outcome="error",
        )
        detail = str(exc)
        configured = []
    location = _select_crisis_location(override, detected)
    resources = select_crisis_resources(location, configured)
    payload: dict[str, object] = {
        "contacts": resources.contacts,
        "resources": resources.text,
        "directory": resources.directory,
        "emergency_guidance": resources.emergency_guidance,
        "editing": "environment-only" if configured else "country",
        "location": location,
        "country": "CA" if location == NUNAVUT_CRISIS_LOCATION else location,
        "detected_country": "CA" if detected == NUNAVUT_CRISIS_LOCATION else detected,
        "country_override": override,
        "countries": CRISIS_COUNTRIES,
    }
    if resources.translations is not None:
        payload["translations"] = resources.translations
    if detail is not None:
        payload["detail"] = detail
    return payload


def _crisis_resources_response(request: Request, override: str | None) -> JSONResponse:
    detected = crisis_location_code(request.cookies.get(_DETECTED_CRISIS_COUNTRY))
    payload = _crisis_resources_payload(detected, override)
    return JSONResponse(
        payload, status_code=503 if "detail" in payload else 200,
        headers={"Cache-Control": "no-store"},
    )


def _preferences(store: MemoryStore | None = None) -> dict[str, object]:
    store = store if store is not None else _store()
    style, explicitly_set = store.get_conversation_style_state()
    timing, speed, comfort = store.get_accessibility_preferences()
    return {
        "conversation_style": style,
        "conversation_style_user_set": explicitly_set,
        "styles": list(CONVERSATION_STYLES),
        "voice_timing": timing,
        "voice_speed": speed,
        "reading_comfort": comfort,
        "memory_search": "on" if store.get_memory_search() else "off",
    }


class AccessibilityPreferencesPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    voice_timing: VoiceTiming | None = None
    voice_speed: StrictFloat | None = None
    reading_comfort: ReadingComfort | None = None
    memory_search: MemorySearchSetting | None = None


@app.patch("/api/preferences")
def set_accessibility_preferences(body: AccessibilityPreferencesPatch) -> dict[str, object]:
    try:
        _store().set_accessibility_preferences(
            voice_timing=body.voice_timing, voice_speed=body.voice_speed,
            reading_comfort=body.reading_comfort, memory_search=body.memory_search,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return preferences()


def _supported(store: MemoryStore, owner: str) -> dict[str, object]:
    return {
        "tts_speed_supported": _speech_speed_supported(store, owner),
        "memory_search_supported": chat_provider(store.data_dir) == "anthropic",
    }


def _speech_speed_supported(store: MemoryStore, owner: str) -> bool:
    if worker_policies() or tts_route_resolvers():
        owner = canonical_account_id(owner, store.data_dir)
    return tts_speed_supported(owner)


@app.get("/api/preferences")
def preferences() -> dict[str, object]:
    hooks = tuple(ext.default_preferences for ext in get_extensions() if ext.default_preferences is not None)
    store = _store()
    account = current_account.get()
    owner = account.account_id if account else DEFAULT_ACCOUNT_ID
    if not hooks:
        return {**_preferences(store), **_supported(store, owner)}
    with store.read_snapshot():
        result = _preferences(store)
        saved = store.saved_preference_keys()
    result.update(_supported(store, owner))
    for hook in hooks:
        defaults = hook(owner) or {}
        result.update({
            key: value for key, value in defaults.items()
            if key not in saved and key not in {"styles", "conversation_style_user_set"}
        })
    return result


@app.put("/api/preferences/conversation-style")
def set_conversation_style(body: ConversationStylePut) -> dict[str, object]:
    """The only writer of the style; a live call learns of it over its channel."""
    store = _store()
    store.set_conversation_style(body.style)
    account = current_account.get()
    owner = account.account_id if account else DEFAULT_ACCOUNT_ID
    return {**_preferences(store), **_supported(store, owner)}


@app.get("/api/profile")
def get_profile() -> dict[str, object]:
    """What the person likes to be called, their birthday, and their next birthday week."""
    store = _store()
    profile, zone = store.get_profile(), store.person_zone()
    return {
        "name": profile.name,
        "birthday": profile.birthday.isoformat() if profile.birthday else None,
        "celebrate": profile.celebrate,
        "timezone": zone.key,
        "birthday_week": birthday_week(profile.birthday, zone, datetime.now(UTC))
        if profile.birthday and profile.celebrate else None,
    }


@app.patch("/api/profile")
def set_profile(body: ProfilePatch) -> dict[str, object]:
    _store().set_profile(
        name=body.name,
        birthday=date.fromisoformat(body.birthday) if body.birthday else None,
        celebrate=body.celebrate,
    )
    return get_profile()


@app.get("/api/crisis-resources")
def crisis_resources_config(request: Request) -> JSONResponse:
    override = crisis_country_code(request.cookies.get(_CRISIS_COUNTRY_OVERRIDE))
    return _crisis_resources_response(request, override)


@app.put("/api/crisis-resources")
def set_crisis_country(body: CrisisCountryPatch, request: Request) -> JSONResponse:
    country = crisis_country_code(body.country)
    if body.country is not None and country is None:
        raise HTTPException(status_code=422, detail="Unknown crisis country")
    response = _crisis_resources_response(request, country)
    _set_crisis_country_cookie(
        response, request, _CRISIS_COUNTRY_OVERRIDE, country, max_age=365 * 24 * 60 * 60
    )
    return response


_account_files_served = False


@lru_cache(maxsize=2)
def _deployment_shell(
    static_dir: Path,
    accounts_enabled: bool,
    assets: tuple[ExtensionAsset, ...],
    push_types: tuple[ExtensionPushType, ...],
    presentation_enabled: bool,
) -> ShellManifest:
    return build_shell_manifest(
        static_dir, accounts_enabled=accounts_enabled,
        extension_assets=assets, push_types=push_types,
        presentation_enabled=presentation_enabled,
    )


def _shell_manifest() -> ShellManifest:
    extensions = get_extensions()
    return _deployment_shell(
        STATIC_DIR, _account_files_served,
        tuple(asset for extension in extensions for asset in extension.assets),
        tuple(push for extension in extensions for push in extension.push_types),
        any(extension.on_presentation_receipt or extension.on_capture_onset for extension in extensions),
    )


def _shell_archive() -> ShellManifestArchive:
    return ShellManifestArchive(
        default_data_dir() / ".shell-manifests", accounts_enabled=_account_files_served
    )


def _shell_asset_response(asset: ShellAsset, version: str, scope: Scope) -> Response:
    headers = {
        MANIFEST_HEADER: version,
        "Cache-Control": "no-cache",
        "ETag": asset.etag,
        "X-Content-Type-Options": "nosniff",
    }
    match = Headers(scope=scope).get("if-none-match", "")
    if any(tag.strip().removeprefix("W/") in {"*", asset.etag} for tag in match.split(",")):
        return Response(status_code=304, headers=headers)
    headers["Content-Length"] = str(len(asset.content))
    return Response(
        None if scope.get("method") == "HEAD" else asset.content, media_type=asset.media_type,
        headers=headers,
    )


class _RevalidatedStaticFiles(StaticFiles):
    async def get_response(self, path: str, scope: Scope) -> Response:
        manifest = _shell_manifest()
        public_path = "/" if path == "." else f"/{path}"
        if scope["method"] not in {"GET", "HEAD"}:
            raise HTTPException(status_code=405)
        if alias := split_shell_alias(public_path):
            version, canonical_path = alias
            if version == manifest.version:
                if asset := manifest.assets.get(canonical_path):
                    return _shell_asset_response(asset, version, scope)
            elif archived := await asyncio.to_thread(_shell_archive().lookup, public_path):
                old_version, old_asset = archived
                return _shell_asset_response(old_asset, old_version, scope)
            elif asset := manifest.assets.get(canonical_path):
                # A release no longer kept. "Not found" would break an installed app from it; this
                # label makes its worker use the copy it holds.
                return _shell_asset_response(asset, manifest.version, scope)
            raise HTTPException(status_code=404)
        if (asset := manifest.assets.get(public_path)) is None:
            raise HTTPException(status_code=404)
        return _shell_asset_response(asset, manifest.version, scope)


@app.get("/")
def index(request: Request) -> Response:
    manifest = _shell_manifest()
    return _shell_asset_response(manifest.assets["/"], manifest.version, request.scope)


async def _evict_account(account_id: str) -> None:
    """A disabled account keeps no call, no worker lane and no open voice stream."""
    gateway = _voice_gateway
    if isinstance(gateway, EvictsAccounts):
        gateway.disconnect_account(account_id)
    await voice_stream_hub.close_account(account_id)
    for extension in get_extensions():
        if extension.on_evict_account is not None:
            await extension.on_evict_account(account_id)
    if SUPERVISION.external_evict_account is not None:
        await SUPERVISION.external_evict_account(account_id)


def _reenable_account(account_id: str) -> None:
    """Resume session closing when an account is switched back on."""
    gateway = _voice_gateway
    if isinstance(gateway, ReenablesAccounts):
        gateway.enable_account(account_id)
    if SUPERVISION.external_reenable_account is not None:
        SUPERVISION.external_reenable_account(account_id)


def is_ready_for_cutover() -> bool:
    """Whether this boot is warm, Smart Turn probed, inference compatible, and 1+ worker assignable."""
    if not _prewarm_done or _prewarm_task_failed:
        return False
    if os.getenv("THERAPY_TEST_MODE") != "1":
        if not _smart_turn_warmed:
            return False
        from therapy.inference.supervisor import ExternalInferenceObserver

        supervisor = _inference_supervisor
        if supervisor is None or not supervisor.warm:
            return False
        if isinstance(supervisor, ExternalInferenceObserver) and not supervisor.protocol_compatible:
            return False
    pool = _worker_pool
    if pool is None or pool.health != "ready":
        return False
    return any(worker.assignable for worker in pool.workers)


def residency_snapshot() -> ResidencySnapshot:
    """Current live residency (peers, pages, sessions, turns, page high-water marks)."""
    from therapy.voice.workers.dispatcher import WorkerDispatcher

    gateway = _voice_gateway
    turns = voice_stream_hub.resident_turns
    if isinstance(gateway, WorkerDispatcher):
        return gateway.residency_snapshot(extra_turns=turns)
    accounts = frozenset(acc for acc, _, _ in turns)
    sessions = frozenset((acc, sid) for acc, sid, _ in turns)
    return ResidencySnapshot(accounts=accounts, sessions=sessions, turns=turns)


def quiescence_snapshot() -> QuiescenceSnapshot:
    """Exact quiescence breakdown across HTTP, voice, streams, STT watchers, and extensions."""
    from therapy.memory.finalizer import finalization_pending
    from therapy.voice.workers.dispatcher import WorkerDispatcher

    counts = {
        "active_peers": 0,
        "pending_recoveries": 0,
        "pending_closings": 0,
        "pending_pushes": 0,
    }
    gateway = _voice_gateway
    if isinstance(gateway, WorkerDispatcher):
        counts = gateway.quiescence_counts()
    handles = _serving_handles
    stt_watchers = 0
    if handles is not None:
        if handles.detach_streaming_stt is not None:
            stt_watchers += handles.detach_streaming_stt.active_count
        if handles.detach_live_scribe is not None:
            stt_watchers += handles.detach_live_scribe.active_count
    pool = _worker_pool
    active_workers = 0 if pool is None else pool.active_slot_count
    ext_quiescent = all(
        ext.is_quiescent()
        for ext in get_extensions()
        if ext.is_quiescent is not None
    )
    return QuiescenceSnapshot(
        inflight_http=SUPERVISION.inflight_http,
        active_peers=counts["active_peers"],
        active_workers=active_workers,
        pending_recoveries=counts["pending_recoveries"],
        pending_closings=counts["pending_closings"] + int(handles is not None and handles.archive_closing()),
        pending_finalizers=1 if finalization_pending() else 0,
        open_stream_turns=voice_stream_hub.active_count,
        active_stt_watchers=stt_watchers,
        pending_pushes=counts["pending_pushes"],
        pending_destructive_ops=len(_destructive_operations),
        extensions_quiescent=ext_quiescent,
    )


def strictly_idle_workers() -> tuple[int, ...]:
    """Warm worker indices holding zero active peers, attempts, departures, or jobs."""
    from therapy.voice.workers.dispatcher import WorkerDispatcher

    gateway = _voice_gateway
    if not isinstance(gateway, WorkerDispatcher):
        return ()
    return gateway.strictly_idle_workers()


async def release_idle_worker(index: int | None = None) -> int | None:
    """Stop one strictly idle worker slot and return its freed slot index."""
    pool = _worker_pool
    if pool is None:
        return None
    idle = strictly_idle_workers()
    if not idle:
        return None
    target = idle[-1] if index is None else (index if index in idle else None)
    if target is None:
        return None
    released = await pool.release_slot(target)
    return target if released else None


def grant_worker_slot(index: int | None = None) -> int | None:
    """Activate one deferred worker slot once global budget is available."""
    pool = _worker_pool
    return None if pool is None else pool.grant_slot(index)


async def prepare_drain_boot(*, join_timeout_s: float = 5.0) -> bool:
    """Phase B Step 1: stop singletons with bounded positive join and enable sync route registration."""
    from therapy.voice.workers.dispatcher import WorkerDispatcher

    handles = _serving_handles
    stopped_ok = True
    if handles is not None:
        # A timed-out observer may still commit its last measurement. Keep the replacement running.
        if handles.archive_closing():
            return False
        if handles.scheduler is not None:
            ok = await handles.scheduler.stop_and_join(
                handles.scheduler_task, timeout=join_timeout_s
            )
            handles.scheduler = None
            if not ok:
                return False
            handles.scheduler_task = None
        try:
            proactivity_service().set_delivery_enabled(False)
        except Exception:
            pass
        if handles.catch_up_task is not None and not handles.catch_up_task.done():
            handles.catch_up_task.cancel()
            with suppress(asyncio.CancelledError):
                await asyncio.wait_for(handles.catch_up_task, min(2.0, join_timeout_s))
            handles.catch_up_task = None
        if handles.erase_recovery_task is not None and not handles.erase_recovery_task.done():
            handles.erase_recovery_task.cancel()
            with suppress(asyncio.CancelledError):
                await asyncio.wait_for(
                    handles.erase_recovery_task, min(2.0, join_timeout_s)
                )
            handles.erase_recovery_task = None
        if handles.archive_quality is not None:
            ok = await asyncio.to_thread(
                handles.archive_quality.stop_and_join, timeout=join_timeout_s
            )
            if not ok:
                handles.retiring_archive = handles.archive_quality
                stopped_ok = False
            handles.archive_quality = None
        if handles.capture_runtime is not None:
            await handles.capture_runtime.stop_maintenance(timeout=join_timeout_s)
    gateway = _voice_gateway
    if isinstance(gateway, WorkerDispatcher):
        gateway.pause_sweeps()
        gateway.set_route_register_sync(SUPERVISION.register_route_sync)
    for extension in get_extensions():
        if extension.prepare_drain is not None and handles is not None and handles.app is not None:
            await extension.prepare_drain(handles.app)
    return stopped_ok


async def enter_drain_boot(route_epoch: int) -> None:
    """Post-barrier switch: fence fresh WS turns and close idle sockets."""
    SUPERVISION.draining = True
    SUPERVISION.route_epoch = route_epoch
    voice_stream_hub.fence_new_turns(False)
    await voice_stream_hub.close_idle_connections()


async def activate_boot(
    *,
    external_residency: ResidencySnapshot | None = None,
    live_boot_ids: Collection[str] = (),
    publication_cursor: tuple[str, int] | None = None,
) -> None:
    """Phase B Step 2: transition standby boot to active writer & singleton owner."""
    from therapy.dialogue.outreach import ProactivityScheduler
    from therapy.memory.lease import LeaseClock
    from therapy.observability.audio_quality import ArchiveQualityService
    from therapy.observability.capture import start_capture
    from therapy.observability.config import ObservabilityConfig
    from therapy.voice.workers.dispatcher import WorkerDispatcher

    residency = external_residency or ResidencySnapshot()
    SUPERVISION.standby = False
    SUPERVISION.draining = False
    SUPERVISION.external_residency = residency
    SUPERVISION.external_drain_active = not residency.empty

    handles = _serving_handles
    if handles is not None and handles.capture_runtime is None:
        config = ObservabilityConfig.from_env()
        confined_sqlite_path(config.journal_path)
        all_live = tuple(dict.fromkeys((*live_boot_ids, *(
            (SUPERVISION.boot_id,) if SUPERVISION.boot_id else ()
        ))))
        handles.capture_runtime = await start_capture(
            config,
            build_version=__version__,
            writer_boot_id=SUPERVISION.boot_id,
            live_boot_ids=all_live,
            include_legacy_null=False,
        )

    await asyncio.to_thread(_recover_voice_intakes, exclude_residency=residency)

    store = _store()
    fresh_leases = LeaseClock(await asyncio.to_thread(store.next_boot_epoch))
    gateway = _voice_gateway
    if isinstance(gateway, WorkerDispatcher):
        gateway.activate_supervision(
            leases=fresh_leases,
            external_sessions=residency.sessions,
            page_high_water=residency.page_high_water,
            publication_cursor=publication_cursor,
        )

    if handles is not None:
        if handles.archive_quality is None:
            with suppress(OSError, RuntimeError):
                handles.archive_quality = await asyncio.to_thread(
                    ArchiveQualityService,
                    Path(os.environ.get("THERAPY_DATA_DIR", "data")),
                )
        service = proactivity_service()
        await asyncio.to_thread(service.recover_interrupted_jobs)
        service.set_delivery_enabled(True)
        if handles.scheduler is None:
            handles.scheduler = ProactivityScheduler(_EveryAccountsOutreach())
            handles.scheduler_task = asyncio.create_task(
                handles.scheduler.run(), name="therapy-proactivity"
            )
        handles.catch_up_task = asyncio.create_task(
            _catch_up_on_finalization(), name="therapy-finalizer-catch-up"
        )
        if auth_required():
            handles.erase_recovery_task = asyncio.create_task(
                _finish_interrupted_erases(), name="therapy-erase-recovery"
            )
        await asyncio.to_thread(_shell_archive().persist, _shell_manifest())
        for extension in get_extensions():
            if extension.activate is not None and handles.app is not None:
                await extension.activate(handles.app)


async def resume_active_boot(*, mint_fresh_epoch: bool = False) -> None:
    """Rollback / post-activation crash recovery: return draining boot to ACTIVE."""
    from therapy.dialogue.outreach import ProactivityScheduler
    from therapy.memory.lease import LeaseClock
    from therapy.observability.audio_quality import ArchiveQualityService
    from therapy.voice.workers.dispatcher import WorkerDispatcher

    SUPERVISION.draining = False
    SUPERVISION.standby = False
    voice_stream_hub.fence_new_turns(True)
    gateway = _voice_gateway
    if isinstance(gateway, WorkerDispatcher):
        gateway.set_route_register_sync(None)
        if mint_fresh_epoch:
            fresh = LeaseClock(await asyncio.to_thread(_store().next_boot_epoch))
            gateway.set_leases(fresh)
        gateway.resume_sweeps()
    handles = _serving_handles
    if handles is not None:
        if handles.archive_quality is None:
            with suppress(OSError, RuntimeError):
                handles.archive_quality = await asyncio.to_thread(
                    ArchiveQualityService,
                    Path(os.environ.get("THERAPY_DATA_DIR", "data")),
                )
        if handles.capture_runtime is not None:
            from therapy.observability.config import ObservabilityConfig

            await handles.capture_runtime.start_maintenance(ObservabilityConfig.from_env())
        if auth_required() and handles.erase_recovery_task is None:
            handles.erase_recovery_task = asyncio.create_task(
                _finish_interrupted_erases(), name="therapy-erase-recovery"
            )
        if handles.catch_up_task is None:
            handles.catch_up_task = asyncio.create_task(
                _catch_up_on_finalization(), name="therapy-finalizer-catch-up"
            )
        proactivity_service().set_delivery_enabled(True)
        if handles.scheduler is None:
            previous = handles.scheduler_task
            scheduler = handles.scheduler = ProactivityScheduler(_EveryAccountsOutreach())

            async def restart_scheduler() -> None:
                # A timed-out join leaves the claimed check-in running in its thread.
                if previous is not None:
                    await previous
                await scheduler.run()

            handles.scheduler_task = asyncio.create_task(
                restart_scheduler(), name="therapy-proactivity"
            )
        for extension in get_extensions():
            if extension.resume_active is not None and handles.app is not None:
                await extension.resume_active(handles.app)


async def handle_boot_died(
    dead_boot_id: str,
    *,
    remaining_residency: ResidencySnapshot | None = None,
) -> int:
    """Recover journal attempts, owed voice work, and catch-up after an overlapping boot exits/dies."""
    from therapy.observability.capture import capture_store
    from therapy.voice.workers.dispatcher import WorkerDispatcher

    residency = remaining_residency or ResidencySnapshot()
    SUPERVISION.external_residency = residency
    SUPERVISION.external_drain_active = not residency.empty
    gateway = _voice_gateway
    if isinstance(gateway, WorkerDispatcher):
        gateway.arbiter.clear_external_foreground(dead_boot_id)
        gateway.set_external_resident_sessions(residency.sessions)
        if residency.page_high_water:
            gateway.seed_page_high_water(residency.page_high_water)
    store = capture_store()
    closed = (
        0
        if store is None
        else await asyncio.to_thread(store.close_attempts_of_boot, dead_boot_id)
    )
    await asyncio.to_thread(_recover_voice_intakes, exclude_residency=residency)
    handles = _serving_handles
    if handles is not None:
        handles.catch_up_task = asyncio.create_task(
            _catch_up_on_finalization(), name="therapy-finalizer-catch-up"
        )
    for extension in get_extensions():
        if extension.on_boot_died is not None:
            await extension.on_boot_died(dead_boot_id)
    return closed


def install_accounts() -> Callable[[], None]:
    """Add the account routes and the gated page; returns what puts the app back.

    Called at import when accounts are required, so with them off the app is
    exactly as before accounts. The new routes go ahead of the static mount,
    which would otherwise answer them.
    """
    global _account_files_served
    _account_files_served = True
    before = list(app.router.routes)
    app.include_router(accounts_router)
    app.router.add_api_route(
        "/api/auth/account",
        delete_account,
        methods=["DELETE"],
        response_model=dict[str, bool],
        tags=["accounts"],
        dependencies=[Depends(accounts_on)],
    )
    app.router.add_api_route(
        "/api/auth/accounts/{account_id}",
        remove_account,
        methods=["DELETE"],
        response_model=dict[str, str],
        tags=["accounts"],
        dependencies=[Depends(accounts_on)],
    )
    added = app.router.routes[len(before) :]
    routes: list[BaseRoute] = []
    for route in before:
        if isinstance(route, Mount) and route.name == "static":
            routes.extend(added)
            routes.append(route)
        else:
            routes.append(route)
    if not any(isinstance(route, Mount) and route.name == "static" for route in before):
        routes.extend(added)
    app.router.routes[:] = routes
    app.openapi_schema = None
    # Resolve the included routes before concurrent requests use the router.
    app.url_path_for(sign_in_with_password.__name__)
    restore_admission = peer_admission.install(_peer_admits)
    restore_use = peer_admission.install_use(_peer_uses)
    restore_eviction = on_disable(_evict_account)
    restore_reenable = on_enable(_reenable_account)

    def restore() -> None:
        global _account_files_served
        _account_files_served = False
        app.router.routes[:] = before
        app.openapi_schema = None
        restore_admission()
        restore_use()
        restore_eviction()
        restore_reenable()

    return restore


if auth_required():
    install_accounts()


def _route_paths_overlap(left: str, right: str) -> bool:
    left_parts = left.strip("/").split("/")
    right_parts = right.strip("/").split("/")
    for a, b in zip(left_parts, right_parts, strict=False):
        if a.endswith(":path}") or b.endswith(":path}"):
            return True
        if a != b and "{" not in a and "{" not in b:
            return False
    return len(left_parts) == len(right_parts)


def _extension_audit(operation: str) -> Callable[[], AsyncGenerator[None]]:
    async def audit() -> AsyncGenerator[None]:
        with _audit(operation, "extension"):
            yield

    return audit


def _require_extension_test_mode() -> None:
    if os.getenv("THERAPY_TEST_MODE") != "1":
        raise HTTPException(status_code=404, detail="Not Found")


def install_extension_routes(
    descriptors: tuple[ExtensionRouteDescriptor, ...],
) -> Callable[[], None]:
    """Install routes and their complete policies before the static catch-all."""
    names = {route.name for route in HTTP_ROUTE_MANIFEST}
    paths = [(route.method, route.path) for route in HTTP_ROUTE_MANIFEST]
    for route in descriptors:
        if (
            route.method not in {"GET", "POST", "PUT", "PATCH", "DELETE"}
            or not route.path.startswith("/api/")
            or route.path.endswith("/")
            or route.path.startswith(("/api/auth/", "/api/testing/"))
            or not re.fullmatch(r"[a-z][a-z0-9_]*", route.name)
            or route.name in names
            or route.access not in {"public", "account", "owner"}
            or (route.recent_unlock and (route.access == "public" or route.lock_exempt))
            or (route.no_touch_session and route.method != "GET")
            or any(route.method == method and _route_paths_overlap(route.path, path)
                   for method, path in paths)
            or extension_route_for(route.method, route.path) is not None
        ):
            raise ValueError(f"Invalid or conflicting extension route {route.method} {route.path}")
        names.add(route.name)
        paths.append((route.method, route.path))

    before = list(app.router.routes)
    policies: list[tuple[ExtensionRouteDescriptor, re.Pattern[str]]] = []
    try:
        for descriptor in descriptors:
            dependencies: list[DependParam] = []
            if descriptor.test_only:
                dependencies.append(Depends(_require_extension_test_mode))
            if descriptor.mutation_audit:
                dependencies.append(Depends(_extension_audit(descriptor.name)))
            app.router.add_api_route(
                descriptor.path, descriptor.handler, methods=[descriptor.method],
                name=descriptor.name, dependencies=dependencies,
            )
            route = app.router.routes[-1]
            assert isinstance(route, APIRoute)
            policies.append((descriptor, route.path_regex))
    except BaseException:
        app.router.routes[:] = before
        raise
    installed = list(app.router.routes[len(before):])
    for i, route in enumerate(before):
        if isinstance(route, Mount) and route.name == "static":
            app.router.routes[:] = [*before[:i], *installed, *before[i:]]
            break
    app.openapi_schema = None
    restore_policies = register_extension_route_policy(tuple(policies))
    restore_manifest = register_route_manifest(tuple(
        RoutePolicy(route.method, route.path, route.name, route.broad_traced,
                    route.mutation_audit, route.test_only)
        for route in descriptors
    ))

    def restore() -> None:
        app.router.routes[:] = before
        app.openapi_schema = None
        restore_manifest()
        restore_policies()

    return restore


install_extensions(load_extensions())
install_extension_routes(tuple(route for extension in get_extensions() for route in extension.routes))
app.mount("/", _RevalidatedStaticFiles(directory=STATIC_DIR), name="static")
