"""SQLite session/episodic memory and local audio archive.

This module is framework-free storage for the local-first privacy model:
session transcripts and summaries stay in SQLite, while raw
utterance audio is archived under the same owner-controlled data directory.
Each public method opens its own SQLite connection, so calls from asyncio
callbacks do not share connections across threads.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import math
import os
import re
import secrets
import shutil
import sqlite3
import stat
import struct
import tempfile
import threading
import time
import uuid
import wave
import weakref
from bisect import bisect_right
from collections.abc import Callable, Collection, Generator, Mapping, Sequence
from contextlib import (
    AbstractContextManager,
    ExitStack,
    contextmanager,
    nullcontext,
    suppress,
)
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime, timedelta
from functools import lru_cache
from io import BufferedReader, BytesIO
from pathlib import Path
from time import time as _display_wall_time
from typing import Final, Literal, NamedTuple, ParamSpec, TypeVar, cast
from zoneinfo import ZoneInfo

from therapy import write_fence
from therapy.accounts.catalog import deployment_root
from therapy.control_format import check_compatibility
from therapy.database import (
    open_database_path,
    owner_generation,
    sqlite_busy_timeout,
    sqlite_contention,
    sqlite_timeout,
)
from therapy.dialogue.dispatch import unavailable_reply
from therapy.dialogue.persona import persona_for
from therapy.dialogue.profile import (
    Profile,
    Standing,
    is_birthday,
    names_birthdays,
    person_note,
    wishes_happy_birthday,
)
from therapy.dialogue.reply_framing import answer_body
from therapy.dialogue.styles import (
    CONVERSATION_STYLES,
    ConversationStyle,
    resolve_conversation_style,
)
from therapy.extensions import (
    AssistantTurnCommit,
    LifecycleOperation,
    MemorySearchSetting,
    ReadingComfort,
    VoiceTiming,
    worker_policies,
)
from therapy.knowledge.schema import (
    MAX_BOUNDARY_CHARS,
    MAX_QUOTE_CHARS,
    TombstoneKeyUnavailable,
    normalize_statement,
    read_existing_tombstone_key,
)
from therapy.lifecycle import (
    account_for_root,
    begin_operation,
    complete_operation,
    deliver_assistant_commit,
    lifecycle_enabled,
    wake_user_commit,
)
from therapy.memory.display_lease import publisher_alive, publisher_identity
from therapy.memory.lease import SessionStanding
from therapy.memory.search import (
    MATCH_CLOSE,
    MATCH_OPEN,
    SNIPPET_ELLIPSIS,
    SNIPPET_TOKENS,
    Snippet,
    match_expression,
    snippet_from_marked,
)
from therapy.observability.audio_quality import observe_archived_audio
from therapy.server.data_marker import confined_data_path, confined_sqlite_path
from therapy.voice.departure import (
    DepartureClaim,
    VoiceGeneration,
    current_departure_claim,
)
from therapy.voice.recovery_policy import (
    VOICE_RECOVERY_ATTEMPTS,
    VOICE_REPLY_OUTER_BOUND_S,
    VOICE_SYNTHESIS_ATTEMPTS,
    RecoveryProgress,
    recovery_placement_budget_s,
    voice_commit_wait_s,
)
from therapy.write_fence import DurableWritesRevoked, FencedConnection

_LOG = logging.getLogger(__name__)

_track_display_delivery: ContextVar[bool] = ContextVar("track_display_delivery", default=False)
_snapshot_immediate: ContextVar[bool] = ContextVar("snapshot_immediate", default=False)
_include_causal_fields: ContextVar[bool] = ContextVar("include_causal_fields", default=False)
type DisplayReservation = Literal["legacy", "wait", "reserved", "delivered", "deferred"]


@contextmanager
def track_display_delivery(enabled: bool = True) -> Generator[None]:
    """Include the reply's display event in its writer's existing transaction."""
    token = _track_display_delivery.set(enabled)
    try:
        yield
    finally:
        _track_display_delivery.reset(token)


JsonScalar = str | int | None
RowDict = dict[str, JsonScalar]
P = ParamSpec("P")
R = TypeVar("R")


@dataclass(frozen=True, slots=True)
class EmotionRecording:
    """The accepted audio and the claim that owns its decode."""

    session_id: str
    client_turn_id: str
    generation: str
    claim: str
    sample_rate: int
    sample_count: int
    sha256: str

    def audio_from(self, decoded_pcm: bytes, sample_rate: int) -> bytes | None:
        # Pipecat segments can include zero-filled pre-roll before held audio.
        # Exclude that padding while requiring the complete accepted recording.
        size = self.sample_count * 2
        if sample_rate != self.sample_rate or not size or len(decoded_pcm) < size:
            return None
        recording = decoded_pcm[-size:]
        if any(decoded_pcm[:-size]) or hashlib.sha256(recording).hexdigest() != self.sha256:
            return None
        return recording


@dataclass(frozen=True, slots=True)
class EmotionAnchor:
    """The user message a voice-tone reading was made for, as it was when bound.

    A store generation changes at every restore and a session id is never
    reused, so a later message that took the same turn id does not match.
    """

    turn_id: int
    session_id: str
    ts: str
    client_turn_id: str | None
    generation: str
    words: str
    recording: EmotionRecording | None = None


@dataclass(frozen=True, slots=True)
class RecoveryWork:
    """One currently placeable member and its observed durable placement epoch."""

    turn: str
    epoch: str
    retired: bool


@dataclass(frozen=True, slots=True)
class RecoveryPlacement:
    """A session's currently placeable work from one SQLite snapshot."""

    work: frozenset[RecoveryWork] = frozenset()

    @property
    def turns(self) -> frozenset[str]:
        return frozenset(member.turn for member in self.work)

    @property
    def retired_epochs(self) -> tuple[str, ...]:
        return tuple(sorted(member.epoch for member in self.work if member.retired))


_recovery_filter: ContextVar[tuple[str, tuple[str, ...]] | None] = ContextVar("recovery_filter", default=None)


#: The session a recovery job finishes and the lease it started under.
_recovery_lease: ContextVar[tuple[str, int] | None] = ContextVar("recovery_lease", default=None)


@contextmanager
def recovering_under_lease(session_id: str, lease_g: int) -> Generator[None]:
    """A recovery job claims nothing once a live conversation has taken its session."""
    token = _recovery_lease.set((session_id, lease_g))
    try:
        yield
    finally:
        _recovery_lease.reset(token)


@contextmanager
def place_fenced_voice_work(session_id: str, epochs: tuple[str, ...] | None) -> Generator[None]:
    """An assigned headless job beside a live peer may take only its named fences."""
    token = _recovery_filter.set(None if epochs is None else (session_id, epochs))
    try:
        yield
    finally:
        _recovery_filter.reset(token)


@dataclass(frozen=True, slots=True)
class TurnWriteResult:
    """The durable turn identity and whether this call created it."""

    turn_id: int
    inserted: bool
    emotion_anchor: EmotionAnchor | None = None
    presentation_seq: int | None = field(default=None, compare=False)
    legacy_observation: bool = field(default=False, compare=False)
    observation_completed: bool = field(default=False, compare=False)


#: A write that answers a user turn either holds the stored answer or lost to it.
type AnswerVerdict = Literal["won", "lost"]


@dataclass(frozen=True, slots=True)
class VoiceReplyWriteResult:
    """The one stored answer to a user turn, and the verdict of a write answering it.

    `won`: the answer is this write's to publish, stored now (`inserted`) or earlier
    under the claims it holds (its replay, or a recovery voicing it). `lost`: another
    answer to the turn is the stored one, named by `turn_id`; this write stored nothing,
    and what it held of the turn's intakes now belongs to that answer. The words,
    modality, language and voice (`has_audio`) are always the stored answer's.
    """

    turn_id: int
    inserted: bool
    modality: str
    language: str
    text: str
    verdict: AnswerVerdict
    has_audio: bool


@dataclass(frozen=True, slots=True)
class StoredClientTurn:
    """Observation inputs recoverable for a durably delivered client turn."""

    session_id: str
    text: str
    language: str
    turn_id: int | None = field(default=None, compare=False)


@dataclass(frozen=True, slots=True)
class BlockingUserTurn:
    """The oldest earlier question that oldest-first admission waits behind."""

    turn_id: int
    modality: str
    text: str
    language: str
    presentation_seq: int | None
    client_turn_id: str | None
    reconnect_attempt_count: int
    reconnect_attempt_token: str | None
    reconnect_attempt_expires: float | None
    intake_owned: bool
    has_active_stream: bool = False


type VoiceIntakeState = Literal[
    "pending_transcription",
    "transcribing",
    "transcribed",
    "completed",
    "unheard",
    "failed",
]
type VoiceIntakeTerminalState = Literal["completed", "unheard", "failed"]


@dataclass(frozen=True, slots=True)
class VoiceIntakeRecord:
    """Durable raw-audio work owned by the server."""

    client_turn_id: str
    session_id: str
    session_ordinal: int
    pcm: bytes | None
    sample_rate: int
    sample_count: int
    sha256: str
    state: VoiceIntakeState
    attempts: int
    synthesis_attempts: int
    created_at: str
    updated_at: str
    outcome: str | None
    claim_token: str | None
    claim_expires_at: float | None
    assistant_turn_id: int | None
    revision: int
    generation: str | None = None
    hands_free: bool = False

    def emotion_recording(self) -> EmotionRecording | None:
        if self.generation is None or self.claim_token is None:
            return None
        return EmotionRecording(
            self.session_id, self.client_turn_id, self.generation, self.claim_token,
            self.sample_rate, self.sample_count, self.sha256,
        )

    @property
    def status(
        self,
    ) -> Literal["processing", "completed", "unheard", "failed", "audio_failed"]:
        """Project the one canonical client-visible outcome for this intake."""
        if self.state == "failed" and self.assistant_turn_id is not None:
            return "audio_failed"
        if self.state == "completed":
            return "completed"
        if self.state == "unheard":
            return "unheard"
        if self.state == "failed":
            return "failed"
        return "processing"


@dataclass(frozen=True, slots=True)
class VoiceReplyRecovery:
    """A claimed canonical reply whose voice artifact still needs synthesis."""

    assistant_turn_id: int
    session_id: str
    client_turn_ids: tuple[str, ...]
    claim_token: str
    synthesis_attempts: int
    language: str
    text: str

    @property
    def generation(self) -> VoiceGeneration:
        """The identity that must survive claim commit and scheduler registration."""
        return VoiceGeneration(self.assistant_turn_id, self.claim_token, self.synthesis_attempts, self.client_turn_ids)


@dataclass(slots=True)
class _RecoveryReceiptGroup:
    """Provisional receipts coupled by the same durable generation."""

    commit_by: float
    receipts: list[tuple[int, RecoveryProgress]]
    replies: set[tuple[str, int]]
    inherited: list[RecoveryProgress]

    def writes(self) -> Generator[RecoveryProgress]:
        """Include inherited writes without acknowledging unsent observations."""
        yield from (item for _, item in self.receipts)
        yield from self.inherited


@dataclass(frozen=True, slots=True)
class VoiceReplyPublication:
    """One answer the store holds as published: complete, with the turns it answers.

    Recorded in the transaction that completes those turns' intakes (C3 Part 7), so it
    outlives the worker that published it. `published_by` is the claimant whose claim
    completed it; None when an online or startup repair did.
    """

    assistant_turn_id: int
    session_id: str
    client_turn_ids: tuple[str, ...]
    published_at: str
    published_by: str | None


@dataclass(frozen=True, slots=True)
class PushEligibleReply:
    """One durable assistant reply main can discover for answer push."""

    assistant_turn_id: int
    session_id: str
    client_turn_ids: tuple[str, ...]
    eligible_at: str
    publisher: str | None = None

    @property
    def cursor(self) -> tuple[str, int]:
        """Stable total-order cursor for the next bounded scan page."""
        return self.eligible_at, self.assistant_turn_id


class AnswerMemberWriteError(sqlite3.IntegrityError):
    """A shared write failed at the identified secondary member."""

    def __init__(self, member: int) -> None:
        super().__init__("shared answer member could not be written")
        self.member = member


#: Default short TTL for an `active_reply_streams` lease (renewed on progress).
ACTIVE_REPLY_STREAM_LEASE_S: Final[float] = 15.0
#: How long a reply that may wish a happy birthday keeps the others from it, unless it ends first.
_BIRTHDAY_OFFER_S: Final = 180.0
#: How long after a reply the safety rules decided the birthday stays unsaid.
_BIRTHDAY_HOLD_S: Final = 1800.0
#: The birthday never makes a reply wait longer than this for the database.
_BIRTHDAY_WAIT_MS: Final = 250
#: Retention window for delivered `assistant_commit_outbox` rows before opportunistic pruning.
ASSISTANT_COMMIT_OUTBOX_RETENTION_S: Final[float] = 7 * 24 * 3600.0


class _DbDrainLock:
    """Weak-referenceable holder for a per-database outbox drain lock."""

    __slots__ = ("lock", "__weakref__")

    def __init__(self) -> None:
        self.lock = threading.Lock()


_COMMIT_OUTBOX_DRAIN_LOCKS_GUARD = threading.Lock()
_COMMIT_OUTBOX_DRAIN_LOCKS: weakref.WeakValueDictionary[str, _DbDrainLock] = (
    weakref.WeakValueDictionary()
)
_COMMIT_OUTBOX_INFLIGHT_LOCK = threading.Lock()
_COMMIT_OUTBOX_INFLIGHT: set[tuple[str, str, str, str, int]] = set()
_OUTBOX_DELIVERY_LOCAL = threading.local()


def _drain_lock_for_db(db_key: str) -> _DbDrainLock:
    with _COMMIT_OUTBOX_DRAIN_LOCKS_GUARD:
        holder = _COMMIT_OUTBOX_DRAIN_LOCKS.get(db_key)
        if holder is None:
            holder = _DbDrainLock()
            _COMMIT_OUTBOX_DRAIN_LOCKS[db_key] = holder
        return holder


def _outbox_local_depths(attr: str) -> dict[str, int]:
    depths = cast(dict[str, int] | None, getattr(_OUTBOX_DELIVERY_LOCAL, attr, None))
    if depths is None:
        depths = {}
        setattr(_OUTBOX_DELIVERY_LOCAL, attr, depths)
    return depths


def _resolve_queue_display(queue_display: bool | Callable[[], bool]) -> bool:
    return bool(queue_display()) if callable(queue_display) else bool(queue_display)


@dataclass(frozen=True, slots=True)
class ActiveReplyStream:
    """One durable, lease-fenced active reply stream created at `release_intent=1`."""

    stream_id: str
    session_id: str
    answers_turn_id: int
    covered_turn_ids: tuple[int, ...]
    client_turn_ids: tuple[str, ...]
    voice_reply_id: str | None
    claim_token: str | None
    presentation_seq: int
    language: str
    modality: str
    committed_text: str
    safety_action: bool
    publisher_owner: str
    owner_generation: str
    lease_epoch: int
    segment_ordinal: int
    started_at: float
    lease_expires_at: float


@dataclass(frozen=True, slots=True)
class PromotedStream:
    """One active reply stream materialized into a canonical `turns` row."""

    stream_id: str
    session_id: str
    turn_id: int
    answers_turn_id: int
    covered_turn_ids: tuple[int, ...]
    client_turn_ids: tuple[str, ...]
    presentation_seq: int
    modality: str
    language: str
    text: str
    safety_action: bool
    interrupted_reason: str | None
    account_id: str
    owner_generation: str
    queued_display: bool
    inserted: bool = True

    def to_commit(self) -> AssistantTurnCommit:
        """Return the canonical assistant-turn commit notification payload."""
        return AssistantTurnCommit(
            self.account_id,
            self.owner_generation,
            self.session_id,
            self.turn_id,
            self.safety_action,
        )


@dataclass(frozen=True, slots=True)
class AssistantCommitEvent:
    """One durable assistant-turn commit notification stored in `assistant_commit_outbox`."""

    account_id: str
    owner_generation: str
    session_id: str
    turn_id: int
    safety_action: bool
    interrupted_reason: str | None
    created_at: str
    attempts: int
    last_error: str | None
    delivered_at: str | None

    def to_commit(self) -> AssistantTurnCommit:
        """Return the canonical assistant-turn commit notification payload."""
        return AssistantTurnCommit(
            self.account_id,
            self.owner_generation,
            self.session_id,
            self.turn_id,
            self.safety_action,
        )


class AnswerMembershipConflict(RuntimeError):
    """A proposed shared answer has a member the write cannot settle."""


class ReplyStreamConflictError(AnswerMembershipConflict):
    """An active reply stream or prior answer already owns a target user turn."""


class StaleTranscriptGenerationError(RuntimeError):
    """A request lost ownership when the owner adopted another transcript."""


class StaleVoiceIntakeClaimError(RuntimeError):
    """A worker tried to commit after losing durable intake ownership."""


class VoiceReplyOutOfOrderError(StaleVoiceIntakeClaimError):
    """A reply would answer a later recording while an earlier one of the session,
    recognized and outside its claims, is still unanswered."""


class VoiceIntakeCapacityError(RuntimeError):
    """Durable voice-intake storage has reached its admission limit."""


class VoiceSegmentsMissingError(RuntimeError):
    """A multi-segment recording finalize found missing or mismatched segments."""

    def __init__(self, missing_segments: Sequence[int]) -> None:
        self.missing_segments = tuple(missing_segments)
        super().__init__(f"missing voice segments: {', '.join(map(str, self.missing_segments))}")


class SessionNotStoredError(RuntimeError):
    """A stream has neither a stored session nor an owner allowed to create one."""


class SessionDeletedError(RuntimeError):
    """The owner deleted this conversation; nothing may land in it again."""


VOICE_SEGMENT_RATE: Final = 16_000
VOICE_SEGMENT_MAX_COUNT: Final = 60
VOICE_SEGMENT_MAX_BYTES: Final = VOICE_SEGMENT_RATE * 2 * 600
VOICE_STAGING_TTL_S: Final = 2 * 3600.0
_SEGMENT_GROUP_PATTERN: Final = re.compile(r"^[A-Za-z0-9_.:-]{1,128}$")
_SEGMENT_SHA256_PATTERN: Final = re.compile(r"^[0-9a-f]{64}$")


#: How long one statement waits on the database's write lock before it fails.
CONNECT_TIMEOUT_S = 30.0
# One incumbent receipt may settle using the existing storage commit allowance.
_RECOVERY_RECEIPT_SETTLEMENT_S: Final = voice_commit_wait_s(CONNECT_TIMEOUT_S)

#: How long a voice intake claim lives unrenewed. Every intake scheduler pass renews each
#: claim a hold of work in flight names, to a whole lease from when the renewal holds the
#: write lock (`renew_voice_intake_claims`), and a hold renews only until its phase's
#: deadline; so a claim nothing holds lapses within one lease of its last renewal, and
#: the expiry gives it back to be taken up again (C3 R3 follow-through 4).
#: Derived, bounded by 60 s: a renewal that fails at the write lock's whole wait
#: (`CONNECT_TIMEOUT_S`, 30 s) must leave the claim alive to the next pass's renewal,
#: which follows within the longest gap between two passes (1.97 s over 745 gaps in 18
#: e2e carrier runs, C3 R3 follow-through 3; p50 1.01 s, the pass's 1 s wait) and the
#: longest event-loop stall measured there (4.1 s): about 36 s, inside the 60 s cap,
#: which leaves about a lease minus that 30 s after one such failure.
VOICE_INTAKE_CLAIM_LEASE_S: Final[float] = 60.0


def _recovery_placement_s() -> float:
    return recovery_placement_budget_s(VOICE_INTAKE_CLAIM_LEASE_S)


def _claim_lease(lease_seconds: float | None) -> float:
    """A claim's lease: the one named, else the claim lease as it stands now."""
    return VOICE_INTAKE_CLAIM_LEASE_S if lease_seconds is None else lease_seconds


#: Bumped when `_SEARCH_SCHEMA` changes in a way an existing index must follow.
_SCHEMA_VERSION = 1

#: Two full-text indexes over what is already stored — `content=` means the text
#: is not copied, only indexed — kept current by triggers rather than by every
#: call site remembering to. `remove_diacritics 2` is deliberate: version 1
#: misses codepoints that need more than one substitution, which is the
#: `guitarra`/`guitarrá` class this exists to handle.
#:
#: Turn deletion arrives by foreign-key cascade from `sessions`, never as a
#: direct `DELETE FROM turns`, and the trigger fires either way. An index that
#: outlived its rows would not be a stale cache here — it would be the deleted
#: conversation, still quotable in a snippet.
_SEARCH_SCHEMA = f"""
CREATE VIRTUAL TABLE IF NOT EXISTS turn_search USING fts5(
    text,
    content='turns',
    content_rowid='id',
    tokenize="unicode61 remove_diacritics 2"
);

CREATE TRIGGER IF NOT EXISTS turns_search_insert AFTER INSERT ON turns BEGIN
    INSERT INTO turn_search(rowid, text) VALUES (new.id, new.text);
END;

CREATE TRIGGER IF NOT EXISTS turns_search_delete AFTER DELETE ON turns BEGIN
    INSERT INTO turn_search(turn_search, rowid, text)
    VALUES ('delete', old.id, old.text);
END;

CREATE TRIGGER IF NOT EXISTS turns_search_update AFTER UPDATE OF text ON turns BEGIN
    INSERT INTO turn_search(turn_search, rowid, text)
    VALUES ('delete', old.id, old.text);
    INSERT INTO turn_search(rowid, text) VALUES (new.id, new.text);
END;

CREATE VIRTUAL TABLE IF NOT EXISTS session_search USING fts5(
    title,
    content='sessions',
    tokenize="unicode61 remove_diacritics 2"
);

CREATE TRIGGER IF NOT EXISTS sessions_search_insert AFTER INSERT ON sessions BEGIN
    INSERT INTO session_search(rowid, title) VALUES (new.rowid, new.title);
END;

CREATE TRIGGER IF NOT EXISTS sessions_search_delete AFTER DELETE ON sessions BEGIN
    INSERT INTO session_search(session_search, rowid, title)
    VALUES ('delete', old.rowid, old.title);
END;

CREATE TRIGGER IF NOT EXISTS sessions_search_update
AFTER UPDATE OF title ON sessions BEGIN
    INSERT INTO session_search(session_search, rowid, title)
    VALUES ('delete', old.rowid, old.title);
    INSERT INTO session_search(rowid, title) VALUES (new.rowid, new.title);
END;

INSERT INTO turn_search(turn_search) VALUES('rebuild');
INSERT INTO session_search(session_search) VALUES('rebuild');
PRAGMA user_version = {_SCHEMA_VERSION};
"""

#: Best-matching line per conversation. `bm25` is negative and ascending puts
#: the strongest match first, so the first row seen for a session is its best.
_SEARCH_TURNS = """
    SELECT turns.session_id AS session_id,
           turns.role AS role, turns.text AS text,
           snippet(turn_search, 0, ?, ?, ?, ?) AS marked
    FROM turn_search
    JOIN turns ON turns.id = turn_search.rowid
    WHERE turn_search MATCH ?
    ORDER BY bm25(turn_search)
"""

_SEARCH_TITLES = """
    SELECT sessions.id AS session_id
    FROM session_search
    JOIN sessions ON sessions.rowid = session_search.rowid
    WHERE session_search MATCH ?
    ORDER BY bm25(session_search)
"""


_SESSION_TURNS_PROJECTION = """
    SELECT id, session_id, ts, role, modality, language, text,
           audio_path, peaks, client_turn_id
    FROM turns
    WHERE session_id = ?
"""
_SESSION_TURNS_CAUSAL_PROJECTION = """
    SELECT id, session_id, ts, role, modality, language, text,
           audio_path, peaks, client_turn_id,
           presentation_seq, answers_turn_id, covered_by_reply
    FROM turns
    WHERE session_id = ?
    ORDER BY id ASC
"""
_SESSION_TURNS_BY_INSERTION = _SESSION_TURNS_PROJECTION + "ORDER BY id ASC"
_SESSION_PRESENTATION_WITH_RETRY = """
    SELECT turns.id, turns.session_id, turns.ts, turns.role, turns.modality,
           turns.language, turns.text, turns.audio_path, turns.peaks, turns.client_turn_id,
           turns.presentation_seq, retryable.id AS retry_user_turn_id, turns.covered_by_reply,
           turns.answers_turn_id
    FROM turns LEFT JOIN turns AS retryable
      ON retryable.session_id = ? AND retryable.reconnect_failure_turn = turns.id
    WHERE turns.session_id = ?
"""
_SESSION_TURNS_BY_PRESENTATION = (
    _SESSION_PRESENTATION_WITH_RETRY + "ORDER BY turns.presentation_seq ASC, turns.id ASC"
)
_RECENT_SESSION_TURNS_BY_PRESENTATION = (
    _SESSION_PRESENTATION_WITH_RETRY + "ORDER BY turns.presentation_seq DESC, turns.id DESC LIMIT ?"
)

#: Each session's highest position, across every table that holds one.
_PLACED_SESSIONS = """
    SELECT session_id, MAX(presentation_seq) AS last_seq
    FROM (
        SELECT session_id, presentation_seq FROM turns
        UNION ALL
        SELECT session_id, presentation_seq FROM voice_intake
        UNION ALL
        SELECT session_id, presentation_seq FROM active_reply_streams
    )
    GROUP BY session_id
"""

_UNPLACED_TURNS = f"""
    SELECT COALESCE(placed.last_seq, 0) + ROW_NUMBER() OVER (
               PARTITION BY unplaced.session_id ORDER BY unplaced.id
           ),
           unplaced.id
    FROM turns AS unplaced
    LEFT JOIN ({_PLACED_SESSIONS}) AS placed USING (session_id)
    WHERE unplaced.presentation_seq IS NULL
"""  # noqa: S608 - fixed SQL fragments, no caller input

_PLACE_INTAKES_WITH_THEIR_TURNS = """
    UPDATE voice_intake
    SET presentation_seq = turns.presentation_seq
    FROM turns
    WHERE turns.client_turn_id = voice_intake.client_turn_id
      AND turns.session_id = voice_intake.session_id
      AND voice_intake.presentation_seq IS NULL
"""

_UNPLACED_INTAKES = f"""
    SELECT COALESCE(placed.last_seq, 0) + ROW_NUMBER() OVER (
               PARTITION BY unplaced.session_id ORDER BY unplaced.session_ordinal
           ),
           unplaced.client_turn_id
    FROM voice_intake AS unplaced
    LEFT JOIN ({_PLACED_SESSIONS}) AS placed USING (session_id)
    WHERE unplaced.presentation_seq IS NULL
"""  # noqa: S608 - fixed SQL fragments, no caller input

_VIABLE_VOICE_INTAKE_PREDICATE = """(
    voice_intake.state NOT IN ('unheard', 'failed')
    OR (voice_intake.state = 'failed' AND length(voice_intake.pcm) > 0)
)"""
_RESUME_MEMBERSHIP = f"""(
    EXISTS (SELECT 1 FROM turns WHERE turns.session_id = sessions.id)
    OR EXISTS (
        SELECT 1 FROM voice_intake
        WHERE voice_intake.session_id = sessions.id AND {_VIABLE_VOICE_INTAKE_PREDICATE}
    )
)"""
#: The person said something in it after they last asked for a new conversation.
_SPOKEN_IN_SINCE = f"""(
    EXISTS (
        SELECT 1 FROM turns
        WHERE turns.session_id = sessions.id AND role = 'user' AND ts > :last_new
    )
    OR EXISTS (
        SELECT 1 FROM voice_intake
        WHERE voice_intake.session_id = sessions.id AND created_at > :last_new
          AND {_VIABLE_VOICE_INTAKE_PREDICATE}
    )
)"""
#: Accepted voice work the intake scheduler takes up, every unfinished state: a
#: recording to decode, a recognition with no reply, a voice reply with no voice, and
#: a voice reply published before its intake's completion (a legacy split, which the
#: scheduler completes from the store, `complete_published_voice_replies`). A reply's
#: own publication completes its intakes in one transaction, so no live write leaves
#: that last state behind (C3 Part 7).
_OWED_VOICE_WORK = """
    intake.state IN ('pending_transcription', 'transcribing', 'transcribed')
"""


def _voice_claim_until(prefix: str = "") -> str:
    """SQL boundary for incumbent authority; a receipt never extends the raw lease."""
    lease = f"{prefix}claim_expires_at"
    receipt = f"{prefix}recovery_due + {_RECOVERY_RECEIPT_SETTLEMENT_S!r}"
    return f"COALESCE(MIN({lease}, {receipt}), {lease}, {receipt}, 0.0)"


_CLAIM_UNTIL: Final = _voice_claim_until()
_INTAKE_CLAIM_UNTIL: Final = _voice_claim_until("intake.")
_EXPIRED_CLAIM: Final = f"intake.claim_token IS NOT NULL AND {_INTAKE_CLAIM_UNTIL} <= :now"


_POST_COMMIT_UNLINKS: Final = threading.local()


def _schedule_post_commit_unlink(marker: Path) -> None:
    pending: list[Path] | None = getattr(_POST_COMMIT_UNLINKS, "paths", None)
    if pending is not None:
        pending.append(marker)


@contextmanager
def _voice_write(connection: sqlite3.Connection, *, enforce_process: bool = True) -> Generator[None]:
    """Hold SQLite before the process fence; consult claim clocks only inside."""
    from therapy.database import release_same_thread_handoff

    release_same_thread_handoff()
    previous: list[Path] | None = getattr(_POST_COMMIT_UNLINKS, "paths", None)
    post_commit: list[Path] = []
    _POST_COMMIT_UNLINKS.paths = post_commit
    committed = False
    try:
        with ExitStack() as process, connection:
            connection.execute("BEGIN IMMEDIATE")
            if enforce_process:
                process.enter_context(write_fence.durable())
            yield
        committed = True
    finally:
        _POST_COMMIT_UNLINKS.paths = previous
    if committed:
        for marker in post_commit:
            with suppress(OSError):
                if marker.is_dir():
                    shutil.rmtree(marker, ignore_errors=True)
                else:
                    marker.unlink(missing_ok=True)



#: ...that a claimer could take up now, once retirement has been committed.
#: A reply waiting out its synthesis backoff (no claim, a future expiry) is not yet.
_CLAIMABLE_NOW = """
    intake.claim_token IS NULL
    AND (intake.claim_expires_at IS NULL OR intake.claim_expires_at <= :now)
"""
def _ordinal_blocker(prefix: str = "") -> str:
    """The shared index, placement and claimant predicate for an ordinal blocker."""
    return (
        f"{prefix}state IN ('pending_transcription', 'transcribing') OR "
        f"({prefix}state = 'transcribed' AND {prefix}assistant_turn_id IS NULL)"
    )


_ORDINAL_HEAD: Final = f"""
    SELECT head.client_turn_id FROM voice_intake AS head
    WHERE head.session_id = :session AND ({_ordinal_blocker("head.")})
    ORDER BY head.session_ordinal LIMIT 1
"""
# A bound reply can be re-voiced in any order; only recordings and unbound recognition queue.
_NEXT_IN_SESSION: Final = f"""
    (intake.state = 'transcribed' AND intake.assistant_turn_id IS NOT NULL)
    OR NOT EXISTS (
        SELECT 1 FROM voice_intake AS earlier
        WHERE earlier.session_id = intake.session_id
          AND earlier.session_ordinal < intake.session_ordinal
          AND ({_ordinal_blocker("earlier.")})
    )
"""
#: Which of a reply's `transcribed` intakes a completion takes: those under one claim,
#: those a claimer could take up now (an online repair never revokes a living claim),
#: or all of them (startup, and a caller naming no claim).
_UNDER_THE_CLAIM: Final = "intake.claim_token = :claim"
_UNCLAIMED_NOW: Final = f"({_CLAIMABLE_NOW}) OR ({_EXPIRED_CLAIM})"
_ANY_CLAIM: Final = "1"

_RECOVERY_COLUMNS: Final = {
    "recovery_phase": "TEXT NOT NULL DEFAULT 'admission'",
    "recovery_seq": "INTEGER NOT NULL DEFAULT 0",
    "recovery_observed_at": "REAL",
    "recovery_due": "REAL",
    "recovery_admit_until": "REAL",
    "recovery_placement_paused_at": "REAL",
    "recovery_outage_until": "REAL",
    "recovery_voice_claims": "INTEGER NOT NULL DEFAULT 0",
    "recovery_fenced_headless_token": "TEXT",
}

# Only one headless generation per session can own a slot before it reports peer_over.
_REMEMBER_HEADLESS_FENCE: Final = """
    CASE WHEN claim_token GLOB 'recovery-*:*' THEN claim_token
         ELSE recovery_fenced_headless_token END
"""

_MEMBER_BUDGET_SPENT: Final = f"""
    EXISTS (
        SELECT 1 FROM voice_intake AS history
        WHERE history.assistant_turn_id = intake.assistant_turn_id
          AND MAX(history.synthesis_attempts, history.recovery_voice_claims) >= {VOICE_SYNTHESIS_ATTEMPTS}
    )
"""

_LIVE_REPLY_MEMBER: Final = f"""
    EXISTS (
        SELECT 1 FROM voice_intake AS live
        WHERE live.assistant_turn_id = intake.assistant_turn_id AND live.state = 'transcribed'
          AND live.claim_token IS NOT NULL AND {_voice_claim_until("live.")} > :now
    )
"""


def _placement_cutoff(prefix: str = "") -> str:
    """SQL cutoff for unclaimed work, including a carried placement remainder."""
    return f"COALESCE({prefix}recovery_due, {prefix}recovery_admit_until)"


def _placement_epoch(alias: str) -> str:
    """Existing writer facts; ordinals are immutable within the job's session."""
    return f"""
        json_array({alias}.session_ordinal, {alias}.state, {alias}.assistant_turn_id,
                   {alias}.revision, {alias}.attempts, {alias}.synthesis_attempts,
                   {alias}.recovery_voice_claims, {alias}.updated_at, {alias}.recovery_due)
    """


def _within_recovery_job(
    alias: str, *, include_reply: bool = False,
) -> tuple[str, tuple[str | int, ...]]:
    scope = _recovery_filter.get()
    if scope is None:
        lease = _recovery_lease.get()
        if lease is None:
            return "1", ()
        return (
            f"{alias}.session_id = ? AND EXISTS (SELECT 1 FROM sessions"
            f" WHERE sessions.id = {alias}.session_id AND sessions.lease_g <= ?)",
            lease,
        )
    session_id, epochs = scope
    encoded = json.dumps(epochs)
    own = f"""
        {alias}.recovery_phase = 'retired' AND {alias}.claim_token IS NULL
        AND {_placement_epoch(alias)} IN (SELECT value FROM json_each(?))
    """
    within = f"{alias}.session_id = ? AND"
    if not include_reply:
        return f"{within} ({own})", (session_id, encoded)
    return f"""
        {within} (({own}) OR EXISTS (
            SELECT 1 FROM voice_intake AS fenced INDEXED BY voice_intake_answer_idx
            WHERE fenced.assistant_turn_id = {alias}.assistant_turn_id
              AND fenced.session_id = {alias}.session_id AND fenced.state = 'transcribed'
              AND fenced.recovery_phase = 'retired' AND fenced.claim_token IS NULL
              AND {_placement_epoch("fenced")} IN (SELECT value FROM json_each(?))
        ))
    """, (session_id, encoded, encoded)


_RECOVERY_ACTIONABLE: Final = f"""
    ({_EXPIRED_CLAIM})
    OR (intake.claim_token IS NULL AND (
        (({_NEXT_IN_SESSION}) AND {_placement_cutoff("intake.")} <= :now)
        OR CASE WHEN intake.assistant_turn_id IS NULL THEN intake.attempts >= :attempts
                ELSE {_MEMBER_BUDGET_SPENT} END
    ))
"""


@dataclass(frozen=True, slots=True)
class _SynthesisBudget:
    """Canonical started attempts and placements, including failed member history."""

    started: int
    claimed: int

    @property
    def spent(self) -> bool:
        return max(self.started, self.claimed) >= VOICE_SYNTHESIS_ATTEMPTS


def _reply_budget(connection: sqlite3.Connection, answer_id: int) -> _SynthesisBudget:
    row = connection.execute(
        """
        SELECT COALESCE(MAX(synthesis_attempts), 0), COALESCE(MAX(recovery_voice_claims), 0)
        FROM voice_intake WHERE assistant_turn_id = ?
        """,
        (answer_id,),
    ).fetchone()
    assert row is not None
    return _SynthesisBudget(cast(int, row[0]), cast(int, row[1]))


def _owns_unfinished_reply(
    connection: sqlite3.Connection, answer_id: int, token: str, now: float,
) -> bool:
    row = connection.execute(
        f"""
        SELECT COUNT(*), SUM(claim_token = ? AND {_CLAIM_UNTIL} > ?)
        FROM voice_intake WHERE assistant_turn_id = ? AND state = 'transcribed'
        """,
        (token, now, answer_id),
    ).fetchone()
    return row is not None and cast(int, row[0]) > 0 and row[0] == row[1]


def _recovery_scope(session: str | None, turn: str | None) -> str:
    """Scope reconciliation to a session or turn without a full-table probe."""
    return (
        ("AND intake.session_id = :session" if session is not None else "")
        + (" AND intake.client_turn_id = :turn" if turn is not None else "")
    )


def _pause_ordinal_placement(
    connection: sqlite3.Connection, now: float, *, turn: str | None = None,
) -> None:
    """Pause an unclaimed turn's placement clock behind its own predecessor."""
    connection.execute(
        f"""
        UPDATE voice_intake AS intake SET recovery_placement_paused_at = :now
        WHERE ({_OWED_VOICE_WORK}) AND intake.claim_token IS NULL
          AND NOT ({_NEXT_IN_SESSION})
          {_recovery_scope(None, turn)}
        """,  # noqa: S608 - fixed SQL predicates; values bound separately
        {"turn": turn, "now": now},
    )


def _ordinal_head_among(
    connection: sqlite3.Connection, session: str, members: Sequence[str],
) -> str | None:
    """Name the current head only when this write can remove it."""
    if not members:
        return None
    row = connection.execute(_ORDINAL_HEAD, {"session": session}).fetchone()
    return cast(str, row[0]) if row is not None and row[0] in members else None


def _resume_ordinal_head(
    connection: sqlite3.Connection, session: str, previous_head: str,
) -> None:
    """Restore the next intake's remaining placement allowance at the unblock write."""
    connection.execute(
        f"""
        UPDATE voice_intake
        SET recovery_due = {_placement_cutoff()}
              + MAX(0.0, :now - recovery_placement_paused_at),
            recovery_placement_paused_at = NULL
        WHERE client_turn_id = ({_ORDINAL_HEAD}) AND claim_token IS NULL
          AND recovery_placement_paused_at IS NOT NULL
          AND session_ordinal > (
              SELECT session_ordinal FROM voice_intake WHERE client_turn_id = :previous
          )
        """,  # noqa: S608 - fixed ordinal predicate
        {"session": session, "now": time.time(), "previous": previous_head},
    )


def _active_stream_covers_turn(alias: str) -> str:
    """SQL predicate: an `active_reply_streams` row owns user turn `{alias}`."""
    return (
        "EXISTS ("
        "SELECT 1 FROM active_reply_streams AS stream "
        f"WHERE stream.session_id = {alias}.session_id "
        f"AND (stream.answers_turn_id = {alias}.id "
        "OR EXISTS ("
        "SELECT 1 FROM active_reply_stream_members AS member "
        f"WHERE member.stream_id = stream.stream_id AND member.turn_id = {alias}.id"
        ") OR EXISTS ("
        "SELECT 1 FROM json_each(stream.covered_turn_ids_json) AS cov "
        f"WHERE cov.value = {alias}.id"
        "))"
        ")"
    )


def _stream_covers_turn_before(stream_alias: str, target_alias: str) -> str:
    """SQL predicate: `{stream_alias}` covers any user turn ordered before `{target_alias}`."""
    return (
        "EXISTS ("
        "SELECT 1 FROM turns AS question "
        f"WHERE question.session_id = {stream_alias}.session_id "
        "AND question.role = 'user' "
        f"AND (question.presentation_seq, question.id) < ({target_alias}.presentation_seq, {target_alias}.id) "
        f"AND ({stream_alias}.answers_turn_id = question.id "
        "OR EXISTS ("
        "SELECT 1 FROM active_reply_stream_members AS member "
        f"WHERE member.stream_id = {stream_alias}.stream_id AND member.turn_id = question.id"
        ") OR EXISTS ("
        f"SELECT 1 FROM json_each({stream_alias}.covered_turn_ids_json) AS cov "
        "WHERE cov.value = question.id"
        "))"
        ")"
    )


def _active_stream_covers_intake(alias: str) -> str:
    """SQL predicate: an `active_reply_streams` row owns `voice_intake` `{alias}`."""
    return (
        "EXISTS ("
        "SELECT 1 FROM active_reply_streams AS stream "
        f"WHERE stream.session_id = {alias}.session_id "
        "AND (EXISTS ("
        "SELECT 1 FROM json_each(stream.client_turn_ids_json) AS bound "
        f"WHERE bound.value = {alias}.client_turn_id"
        ") OR EXISTS ("
        "SELECT 1 FROM turns AS spoken "
        f"WHERE spoken.session_id = {alias}.session_id "
        f"AND spoken.client_turn_id = {alias}.client_turn_id "
        "AND spoken.role = 'user' "
        "AND (stream.answers_turn_id = spoken.id "
        "OR EXISTS ("
        "SELECT 1 FROM active_reply_stream_members AS member "
        "WHERE member.stream_id = stream.stream_id AND member.turn_id = spoken.id"
        ") OR EXISTS ("
        "SELECT 1 FROM json_each(stream.covered_turn_ids_json) AS cov "
        "WHERE cov.value = spoken.id"
        "))"
        "))"
        ")"
    )


def _settle_voice_recovery(
    connection: sqlite3.Connection, now: float, *, session: str | None = None,
    turn: str | None = None, limit: int = 1000, expired_only: bool = False,
    claimant_pattern: str | None = None,
    exclude_sessions: Collection[str] = (),
    data_dir: Path | None = None,
    queue_display: bool | Callable[[], bool] = True,
    account_id: str | None = None,
    promoted: list[PromotedStream] | None = None,
) -> int:
    """While holding the write lock, choose publication, retirement, or exhaustion."""
    changed = 0
    if data_dir is not None:
        reap_session = session
        if reap_session is None and turn is not None:
            owner_row = connection.execute(
                "SELECT session_id FROM voice_intake WHERE client_turn_id = ?",
                (turn,),
            ).fetchone()
            if owner_row is not None:
                reap_session = cast(str, owner_row["session_id"])
        if reap_session is not None or turn is None:
            reaped = _reap_dead_reply_streams(
                connection,
                data_dir,
                session_id=reap_session,
                exclude_sessions=exclude_sessions,
                queue_display=queue_display,
                account_id=account_id,
                now=now,
                promoted=promoted,
            )
            changed += len(reaped)
    scopes = _recovery_scope(session, turn)
    scopes += f" AND NOT ({_active_stream_covers_intake('intake')})"
    actionable = _EXPIRED_CLAIM if expired_only else _RECOVERY_ACTIONABLE
    params: dict[str, object] = {
        "session": session,
        "turn": turn,
        "now": now,
        "limit": limit,
        "claimant": claimant_pattern,
        "attempts": VOICE_RECOVERY_ATTEMPTS,
    }
    excluded = tuple(dict.fromkeys(exclude_sessions))
    if excluded:
        placeholders = ", ".join(f":excl_{i}" for i in range(len(excluded)))
        scopes += f" AND intake.session_id NOT IN ({placeholders})"
        for i, sid in enumerate(excluded):
            params[f"excl_{i}"] = sid
    if claimant_pattern is not None:
        scopes += " AND intake.claim_token LIKE :claimant ESCAPE '\\'"
    elif turn is None:
        # An exhausted group cannot settle until its final live member is done.
        scopes += f" AND (reply.audio_path IS NOT NULL OR NOT ({_MEMBER_BUDGET_SPENT} AND {_LIVE_REPLY_MEMBER}))"
    rows = connection.execute(
        f"""
        SELECT intake.client_turn_id, intake.session_id, intake.assistant_turn_id, intake.attempts,
               intake.claim_token, reply.audio_path
        FROM voice_intake AS intake
        LEFT JOIN turns AS reply ON reply.id = intake.assistant_turn_id
        WHERE ({_OWED_VOICE_WORK}) AND ({actionable})
          {scopes}
        LIMIT :limit
        """,  # noqa: S608 - fixed SQL predicates; values bound separately
        params,
    ).fetchall()
    for row in rows:
        reply = cast(int | None, row["assistant_turn_id"])
        if reply is not None and row["audio_path"] is not None:
            changed += len(_complete_published_reply(
                connection, reply, _UNCLAIMED_NOW, now=now,
            ))
            continue
        claim = cast(str | None, row["claim_token"])
        spent = (
            cast(int, row["attempts"]) >= VOICE_RECOVERY_ATTEMPTS
            if reply is None else _reply_budget(connection, reply).spent
        )
        if reply is not None and spent and claimant_pattern is None and turn is None:
            # A page may find one member; a canonical exhaustion verdict cannot split the answer.
            changed += connection.execute(
                f"""
                UPDATE voice_intake AS intake
                SET state = 'failed', outcome = 'failed', claim_token = NULL, claim_expires_at = NULL,
                    recovery_fenced_headless_token = {_REMEMBER_HEADLESS_FENCE},
                    recovery_phase = 'terminal', recovery_due = NULL,
                    revision = revision + 1, updated_at = :updated
                WHERE assistant_turn_id = :answer AND state = 'transcribed'
                  AND NOT ({_LIVE_REPLY_MEMBER})
                """,
                {"updated": _utc_now(), "answer": reply, "now": now},
            ).rowcount
            continue
        terminal = claim is None or spent
        settled = connection.execute(
            f"""
            UPDATE voice_intake AS intake
            SET state = CASE WHEN :terminal THEN 'failed'
                             WHEN state = 'transcribing' THEN 'pending_transcription' ELSE state END,
                outcome = CASE WHEN :terminal THEN 'failed' ELSE NULL END,
                claim_token = NULL, claim_expires_at = NULL,
                recovery_fenced_headless_token = {_REMEMBER_HEADLESS_FENCE},
                recovery_phase = CASE WHEN :terminal THEN 'terminal' ELSE 'retired' END,
                recovery_due = CASE WHEN :terminal THEN NULL ELSE :placement END,
                recovery_placement_paused_at = CASE
                    WHEN NOT :terminal AND NOT ({_NEXT_IN_SESSION}) THEN :now END,
                revision = revision + :terminal, updated_at = :updated
            WHERE client_turn_id = :turn AND claim_token IS :claim
              AND state IN ('pending_transcription', 'transcribing', 'transcribed')
            """,  # noqa: S608 - fixed fence expression; values bound separately
            {"terminal": int(terminal), "turn": cast(str, row["client_turn_id"]),
             "claim": claim, "placement": now + _recovery_placement_s(), "updated": _utc_now(), "now": now},
        ).rowcount
        changed += settled
        if settled and terminal and reply is None:
            _resume_ordinal_head(
                connection, cast(str, row["session_id"]), cast(str, row["client_turn_id"]),
            )
    return changed


def _none_of(column: str, turn_ids: Collection[str]) -> tuple[str, tuple[str, ...]]:
    """A SQL condition that `column` names none of `turn_ids`, with its parameters: the
    turns a claimant still holds work under, which it is not granted again until it has
    let go of that work (C3 R3 follow-through 5 §3)."""
    excluded = tuple(dict.fromkeys(turn_ids))
    if not excluded:
        return "1 = 1", ()
    return f"{column} NOT IN ({', '.join('?' for _ in excluded)})", excluded


def _hands_free(alias: str) -> str:
    """SQL: `alias`'s recording was captured hands-free, as its page said."""
    return f"""
        CASE WHEN json_valid({alias}.stream_provenance)
             THEN json_extract({alias}.stream_provenance, '$.capture_mode') = 'hands_free'
             ELSE 0 END
    """


def _same_message(earlier: str, later: str) -> str:
    """SQL: two recordings of one session are parts of one hands-free message: nothing
    typed or answered stands between them."""
    return f"""
        ({_hands_free(earlier)}) AND ({_hands_free(later)}) AND NOT EXISTS (
            SELECT 1 FROM turns AS between_them
            WHERE between_them.session_id = {earlier}.session_id
              AND between_them.presentation_seq > {earlier}.presentation_seq
              AND between_them.presentation_seq < {later}.presentation_seq
              AND NOT EXISTS (
                  SELECT 1 FROM voice_intake AS spoken
                  WHERE spoken.client_turn_id = between_them.client_turn_id
              )
        )
    """


def _behind_own_claims(
    claims: Mapping[str, str] | None, *, claimant: str, now: float, same_message: bool = False,
) -> tuple[str, tuple[object, ...]]:
    """A SQL condition that `earlier` is a recognized, unanswered turn still held, under
    a live lease, by one of `claims` (turn to claim) that `claimant` made: the open
    request of the claimant asking, which a recording behind it may join. Never true
    when none of `claims` is `claimant`'s. With `same_message`, only the parts of one
    hands-free message join."""
    own = [(turn_id, token) for turn_id, token in (claims or {}).items() if token.startswith(f"{claimant}:")]
    if not own:
        return "0", ()
    pairs = " OR ".join(
        "(earlier.client_turn_id = ? AND earlier.claim_token = ?)" for _ in own
    )
    return (
        "earlier.state = 'transcribed' AND earlier.assistant_turn_id IS NULL"
        f" AND {_voice_claim_until('earlier.')} > ?"
        f" AND NOT ({_active_stream_covers_intake('earlier')}) AND ({pairs})"
        + (f" AND ({_same_message('earlier', 'candidate')})" if same_message else ""),
        (now, *(value for item in own for value in item)),
    )


def _within_departure(column: str, claim: DepartureClaim | None) -> tuple[str, tuple[str, ...]]:
    """Restrict a pipeline's search without skipping older ordinal blockers."""
    allowed = None if claim is None else claim.work.allowed()
    if allowed is None:
        return "1 = 1", ()
    return f"{column} IN (SELECT value FROM json_each(?))", (json.dumps(sorted(allowed)),)


def _utc_now() -> str:
    """Return an ISO-8601 UTC timestamp."""
    return datetime.now(UTC).isoformat(timespec="microseconds")


def ensure_session_artifact_state_table(connection: sqlite3.Connection) -> None:
    """Create the auxiliary per-session artifact state table if missing."""
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS session_artifact_state (
            session_id TEXT NOT NULL
                REFERENCES sessions(id) ON DELETE CASCADE,
            artifact TEXT NOT NULL
                CHECK(artifact IN ('summary','recap','title','distill')),
            status TEXT NOT NULL
                CHECK(status IN ('succeeded','failed','suppressed','pending_graduation')),
            attempts INTEGER NOT NULL DEFAULT 0,
            extractor_version TEXT NOT NULL DEFAULT '',
            updated_at TEXT NOT NULL,
            PRIMARY KEY (session_id, artifact)
        )
        """
    )


def record_session_artifact_state_tx(
    connection: sqlite3.Connection,
    session_id: str,
    artifact: Literal["summary", "recap", "title", "distill"],
    status: Literal["succeeded", "failed", "suppressed", "pending_graduation"],
    *,
    increment_attempts: bool = False,
    extractor_version: str = "",
) -> None:
    """Upsert one session artifact outcome inside an active SQLite transaction."""
    has_sessions = (
        connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'sessions'"
        ).fetchone()
        is not None
    )
    if not has_sessions:
        return
    if (
        connection.execute(
            "SELECT 1 FROM sessions WHERE id = ?", (session_id,)
        ).fetchone()
        is None
    ):
        return
    ensure_session_artifact_state_table(connection)
    now = _utc_now()
    existing = connection.execute(
        """
        SELECT attempts, extractor_version FROM session_artifact_state
        WHERE session_id = ? AND artifact = ?
        """,
        (session_id, artifact),
    ).fetchone()
    prev_attempts = int(existing["attempts"]) if existing is not None else 0
    prev_version = (
        str(existing["extractor_version"] or "") if existing is not None else ""
    )
    if (
        extractor_version
        and prev_version
        and extractor_version != prev_version
    ):
        prev_attempts = 0
    if increment_attempts:
        attempts = prev_attempts + 1
    else:
        attempts = prev_attempts
    version = extractor_version if extractor_version else prev_version
    connection.execute(
        """
        INSERT INTO session_artifact_state (
            session_id, artifact, status, attempts, extractor_version, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(session_id, artifact) DO UPDATE SET
            status = excluded.status,
            attempts = excluded.attempts,
            extractor_version = excluded.extractor_version,
            updated_at = excluded.updated_at
        """,
        (session_id, artifact, status, attempts, version, now),
    )


def _matches_never_store_tx(connection: sqlite3.Connection, text: str) -> bool:
    """Check text against active never_store rules inside an open SQLite transaction."""
    if not text or not text.strip():
        return False
    has_boundaries = (
        connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'boundaries'"
        ).fetchone()
        is not None
    )
    if not has_boundaries:
        return False
    from therapy.knowledge.user_model import boundary_matches

    rows = connection.execute(
        "SELECT value FROM boundaries WHERE kind = 'never_store'"
    ).fetchall()
    return any(boundary_matches(str(row["value"]), text) for row in rows)


def _visible_answer(text: str, language: str) -> str:
    return (answer_body(text) or unavailable_reply(language)) if text else text


def _has_reply_framing(row: sqlite3.Row) -> bool:
    return row["role"] == "assistant" and answer_body(row["text"]) != row["text"]


def _row_dict(row: sqlite3.Row) -> RowDict:
    """Convert a SQLite row into a JSON-serializable dictionary."""
    raw = cast(dict[object, object], dict(row))
    if not all(
        isinstance(key, str) and (value is None or isinstance(value, str | int))
        for key, value in raw.items()
    ):
        raise TypeError("SQLite row contains a non-JSON scalar")
    if raw.get("role") == "assistant" and isinstance(text := raw.get("text"), str):
        visible = _visible_answer(text, str(raw.get("language")))
        if visible != text:
            raw["text"] = visible
            # A legacy WAV may contain the private prefix even after cleaning the text.
            if "audio_path" in raw:
                raw["audio_path"] = raw["peaks"] = None
    return cast(RowDict, raw)


def resume_window_secs() -> float:
    """How long after its last activity a session is still resumable."""
    return float(os.environ.get("THERAPY_RESUME_WINDOW_SECS", "900"))


#: `account_preferences` row saying who closed each recent conversation:
#: `{session id: ["person" | "server", when]}`. Only a closing it names as the
#: server's is resumed, so one it does not know stays closed. Beside them, when the
#: person last ended a conversation and last asked for a new one: neither leaves
#: anything closed before it to come back to.
_CLOSINGS_KEY: Final = "conversation_closings"
_LAST_END: Final = "last_end"
_LAST_NEW: Final = "last_new"
_CLOSINGS_KEPT_S: Final = 24 * 3600.0


def _read_closings(connection: sqlite3.Connection) -> dict[str, tuple[str, str]]:
    row = connection.execute(
        "SELECT value FROM account_preferences WHERE key = ?", (_CLOSINGS_KEY,)
    ).fetchone()
    if row is None:
        return {}
    try:
        stored = cast(dict[str, list[str]], json.loads(row[0]))
        return {session: (by, at) for session, (by, at) in stored.items()}
    except (AttributeError, TypeError, ValueError):
        return {}


def _write_closing_tx(
    connection: sqlite3.Connection,
    session_id: str,
    by: Literal["person", "server"] | None,
    at: str,
) -> None:
    """Record who closed a session, or with None that it is a conversation again."""
    closings = _read_closings(connection)
    if by is None and session_id not in closings:
        return
    closings.pop(session_id, None)
    kept_s = max(_CLOSINGS_KEPT_S, resume_window_secs())
    oldest = (datetime.fromisoformat(at) - timedelta(seconds=kept_s)).isoformat(
        timespec="microseconds"
    )
    closings = {
        key: value
        for key, value in closings.items()
        if value[1] >= oldest or key in {_LAST_END, _LAST_NEW}
    }
    if by is not None:
        closings[session_id] = (by, at)
    connection.execute(
        """
        INSERT INTO account_preferences (key, value, updated_at) VALUES (?, ?, ?)
        ON CONFLICT(key) DO UPDATE SET
            value = excluded.value, updated_at = excluded.updated_at
        """,
        (_CLOSINGS_KEY, json.dumps(closings), at),
    )


#: Long enough to carry a thought, short enough for one line in the history
#: list at 390px. Matches the cap the model titler is asked to respect.
PROVISIONAL_TITLE_CHARS = 48

#: Emotion readings of a user message: SER's record verbatim, with its identity
#: and the thread setting it was computed with (scores drift slightly across them).
#: Created on the first reading, so a database that never had one is as before.
EMOTION_READINGS: Final = "turn_emotion_reading"
EMOTION_READING_IDENTITY: Final = (
    "status",
    "schema_version",
    "ser_version",
    "model_id",
    "model_sha256",
    "label_set_id",
)
EMOTION_READING_COLUMNS: Final = (
    "id",
    "turn_id",
    "created_at",
    *EMOTION_READING_IDENTITY,
    "max_threads",
    "record",
)
EMOTION_READINGS_SCHEMA: Final = f"""
CREATE TABLE IF NOT EXISTS {EMOTION_READINGS} (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    turn_id INTEGER NOT NULL REFERENCES turns(id) ON DELETE CASCADE,
    created_at TEXT NOT NULL,
    status TEXT NOT NULL,
    schema_version TEXT NOT NULL,
    ser_version TEXT NOT NULL,
    model_id TEXT NOT NULL,
    model_sha256 TEXT NOT NULL,
    label_set_id TEXT NOT NULL,
    max_threads INTEGER NOT NULL CHECK (max_threads > 0),
    record TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_{EMOTION_READINGS}_turn ON {EMOTION_READINGS}(turn_id);
"""

EMOTION_REDACTION_TRIGGER: Final = f"""
CREATE TRIGGER IF NOT EXISTS turns_emotion_redact AFTER UPDATE OF text ON turns
WHEN old.text IS NOT new.text BEGIN
    DELETE FROM {EMOTION_READINGS} WHERE turn_id = old.id;
END
"""


_EARLIER_MAX_THREADS: Final = 2
_SQL_WHITESPACE: Final = "\t\n\v\f\r\x1c\x1d\x1e\x1f \x85\xa0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a\u2028\u2029\u202f\u205f\u3000"
PENDING_SER_DELETES: Final = "pending_ser_session_delete"



def emotion_parent_words(text: object) -> bool:
    return isinstance(text, str) and text.strip().lower() not in ("", "[redacted]")


def emotion_readings_exist(connection: sqlite3.Connection) -> bool:
    """Whether this database has the emotion readings table: it has ever stored a reading."""
    return (
        connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
            (EMOTION_READINGS,),
        ).fetchone()
        is not None
    )




def provisional_title(text: str, *, language: str = "en") -> str | None:
    """Name a conversation after its opening line; None if there is nothing to use.

    Deterministic, instant, free, and it is the thing the person actually
    said — which beats any generated title for the first minutes of a
    conversation, when the history list is most likely to be consulted and
    the model has nothing to summarise yet. When the opening carries raw
    crisis wording, return a calm neutral placeholder until the fast model
    generates a gentle title.

    Cuts on a word boundary and appends nothing: a bare truncation reads as a
    sentence someone stopped writing, and an ellipsis would collide with the
    ellipsis the UI itself adds when the line still overflows.
    """
    collapsed = " ".join(text.split())
    if not collapsed:
        return None
    from therapy.knowledge.crisis import is_sensitive_opening, neutral_provisional_title

    if is_sensitive_opening(collapsed):
        return neutral_provisional_title(language)
    if len(collapsed) <= PROVISIONAL_TITLE_CHARS:
        return collapsed
    window = collapsed[: PROVISIONAL_TITLE_CHARS + 1]
    cut = window.rfind(" ")
    # Single word longer than cap: hard slice is better than no title.
    trimmed = (
        window[:cut] if cut > 0 else collapsed[:PROVISIONAL_TITLE_CHARS]
    ).rstrip()
    return trimmed.rstrip(",;:—-") or None


def _traced_storage(
    component: str, operation: str
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Bounded db.operation instrumentation; no SQL/paths."""
    import functools

    def decorate(func: Callable[P, R]) -> Callable[P, R]:
        @functools.wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            from therapy.observability.telemetry import (
                record_storage_result,
                storage_operation,
            )

            with storage_operation(component, operation):
                result = func(*args, **kwargs)
            record_storage_result(component, operation, result)
            return result

        return wrapper

    return decorate


def _catch_up_with_the_schema(connection: sqlite3.Connection) -> None:
    """Read before `DELETE FROM sessions` on a connection that may be cached.

    One older than a schema change made elsewhere, as opening the user model on a
    new database is, gets `no such table: sessions` from that statement with
    foreign keys on, and `turns` from its own delete. Any read of the table brings
    the connection up to date.
    """
    connection.execute("SELECT 1 FROM sessions LIMIT 1").fetchone()


def _detach_insight_deliveries(connection: sqlite3.Connection, session_id: str) -> None:
    if connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'pending_insights'"
    ).fetchone() is None:
        return
    connection.execute(
        """
        UPDATE pending_insights
        SET delivery_session_id = NULL, updated_at = ?
        WHERE delivery_session_id = ?
        """,
        (_utc_now(), session_id),
    )


class _WaveArchive(NamedTuple):
    path: str
    device: int
    inode: int
    size: int
    mtime_ns: int
    ctime_ns: int

    @classmethod
    def from_stat(cls, path: str, metadata: os.stat_result) -> _WaveArchive:
        return cls(
            path, metadata.st_dev, metadata.st_ino, metadata.st_size,
            metadata.st_mtime_ns, metadata.st_ctime_ns,
        )


class MemoryStore:
    """Persistent session transcripts, summaries, facts, and audio."""

    def __init__(
        self,
        data_dir: Path | None = None,
        *,
        voice_intake_max_bytes: int | None = None,
        voice_intake_max_turns: int | None = None,
        _database_path: Path | None = None,
    ) -> None:
        """Create the data directory and initialize the SQLite schema.

        Args:
            data_dir: Base directory for `therapy.db` and the audio archive. When
                omitted, `THERAPY_DATA_DIR` is used, then `./data`.
            voice_intake_max_bytes: Maximum unfinished or retryable PCM bytes admitted.
            voice_intake_max_turns: Maximum unfinished or retryable intake rows admitted.

        Raises:
            ValueError: If either admission limit is not positive.
        """
        self.data_dir = data_dir or Path(os.environ.get("THERAPY_DATA_DIR", "./data"))
        check_compatibility(self.data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._db_path = _database_path or open_database_path(self.data_dir)
        self._audio_dir = self.data_dir / "audio"
        self._voice_intake_max_bytes = (
            voice_intake_max_bytes
            if voice_intake_max_bytes is not None
            else int(
                os.environ.get("THERAPY_VOICE_INTAKE_MAX_BYTES", str(512 * 1024 * 1024))
            )
        )
        self._voice_intake_max_turns = (
            voice_intake_max_turns
            if voice_intake_max_turns is not None
            else int(os.environ.get("THERAPY_VOICE_INTAKE_MAX_TURNS", "256"))
        )
        self._voice_segment_max_bytes = int(
            os.environ.get("THERAPY_VOICE_SEGMENT_MAX_BYTES", str(256 * 1024 * 1024))
        )
        if (
            self._voice_intake_max_bytes <= 0
            or self._voice_intake_max_turns <= 0
            or self._voice_segment_max_bytes <= 0
        ):
            raise ValueError("voice intake admission limits must be positive")
        self._thread_local = threading.local()
        self._admitted_pending_voice_lock = threading.Lock()
        self._admitted_pending_voice: dict[str, bool] = {}
        self._outbox_db_key = str(self._db_path.resolve())
        self._commit_outbox_drain_holder = _drain_lock_for_db(self._outbox_db_key)
        self._commit_outbox_drain_lock = self._commit_outbox_drain_holder.lock
        self._init_schema()
        self._quality_archive = (self._db_path.absolute(), self.data_dir.absolute())
        self._quality_wake_root = deployment_root(self.data_dir)

    @contextmanager
    def _connect(self) -> Generator[sqlite3.Connection, None, None]:
        """Yield a per-thread SQLite connection, reused across calls.

        AC-1 P1-a: one connection per worker thread instead of one per read.
        `journal_mode=WAL` is declared once in `_init_schema`; the only
        connection-scoped pragmas left here are `foreign_keys`,
        `synchronous=FULL` (accepted-audio power-loss durability), and
        `wal_autocheckpoint=0` — the last so no connect/close path ever `fsync`s
        the WAL; the `MAINTENANCE` `checkpoint()` method truncates it instead.
        A connection that raises is dropped so a corrupted or locked handle
        cannot poison later calls on the same thread.
        """
        connection = getattr(self._thread_local, "conn", None)
        if connection is None:
            connection = sqlite3.connect(
                confined_sqlite_path(self._db_path),
                timeout=sqlite_timeout(CONNECT_TIMEOUT_S),
                factory=FencedConnection,
            )
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA foreign_keys=ON")
            # Accepted audio is the server's only copy. FULL makes the commit
            # survive an OS crash or power loss when the storage device honors
            # flushes, rather than covering only process failure as NORMAL does.
            connection.execute("PRAGMA synchronous=FULL")
            # Disable auto-checkpoint; maintenance truncates the WAL explicitly.
            connection.execute("PRAGMA wal_autocheckpoint=0")
            if sqlite_timeout(CONNECT_TIMEOUT_S) != CONNECT_TIMEOUT_S:
                connection.execute(f"PRAGMA busy_timeout={int(CONNECT_TIMEOUT_S * 1000)}")
            self._thread_local.conn = connection
        try:
            with sqlite_busy_timeout(connection):
                yield connection
        except Exception:
            self._invalidate_connection()
            raise

    def _invalidate_connection(self) -> None:
        """Close and discard the current thread's cached connection."""
        connection = getattr(self._thread_local, "conn", None)
        if connection is not None:
            self._thread_local.conn = None
            with suppress(sqlite3.Error):
                connection.close()

    def invalidate_connections(self) -> None:
        """Flush every cached per-thread connection to the product database.

        AC-1 P1-a: after a validated owner-data restore replaces `therapy.db`
        on disk, a handle cached on a live worker thread still points at the old
        inode. Drop it so the next call reopens the restored file.
        """
        self._invalidate_connection()

    @contextmanager
    def read_snapshot(self) -> Generator[None, None, None]:
        """Pin one WAL read view for the caller's read-only work on this thread."""
        with self._connect() as connection:
            connection.execute(
                "BEGIN IMMEDIATE" if _snapshot_immediate.get() else "BEGIN"
            )
            depths = _outbox_local_depths("read_snapshot_depths")
            depth = depths.get(self._outbox_db_key, 0)
            depths[self._outbox_db_key] = depth + 1
            try:
                yield
            finally:
                if depth == 0:
                    depths.pop(self._outbox_db_key, None)
                else:
                    depths[self._outbox_db_key] = depth
                if getattr(self._thread_local, "conn", None) is connection:
                    connection.rollback()

    def _in_active_transaction(self) -> bool:
        depths = cast(
            dict[str, int] | None,
            getattr(_OUTBOX_DELIVERY_LOCAL, "read_snapshot_depths", None),
        )
        if depths is not None and depths.get(self._outbox_db_key, 0) > 0:
            return True
        connection = cast(sqlite3.Connection | None, getattr(self._thread_local, "conn", None))
        return connection is not None and bool(connection.in_transaction)

    def _in_outbox_delivery(self) -> bool:
        depths = cast(
            dict[str, int] | None,
            getattr(_OUTBOX_DELIVERY_LOCAL, "delivering_outbox_depths", None),
        )
        return depths is not None and depths.get(self._outbox_db_key, 0) > 0

    def durability_mode(self) -> int:
        """Return this thread's SQLite synchronous mode for durability checks."""
        with self._connect() as connection:
            row = connection.execute("PRAGMA synchronous").fetchone()
        if row is None or not isinstance(row[0], int):
            raise RuntimeError("SQLite did not report its synchronous mode")
        return row[0]

    def durability_configuration(self) -> tuple[str, int]:
        """Return the journal and synchronous modes used for accepted audio."""
        with self._connect() as connection:
            journal_row = connection.execute("PRAGMA journal_mode").fetchone()
            sync_row = connection.execute("PRAGMA synchronous").fetchone()
        if (
            journal_row is None
            or not isinstance(journal_row[0], str)
            or sync_row is None
            or not isinstance(sync_row[0], int)
        ):
            raise RuntimeError("SQLite did not report its durability configuration")
        return journal_row[0].lower(), sync_row[0]

    @staticmethod
    def _add_column(
        connection: sqlite3.Connection, table: str, column: str, definition: str
    ) -> None:
        """Add a column, treating "someone else just added it" as success.

        Reading `PRAGMA table_info` and then altering is check-then-act, and a
        cold start can race itself — historically the server built a store per
        request, and two arriving together both read the
        column as absent and both tried to add it. The loser raised `duplicate
        column name` out of a request handler, which is how a cold start served
        a 500 for `/api/resumable` and `/api/sessions` while the retry after it
        succeeded. (`MemoryStore` is now a process singleton via `app._store`,
        but the guard stays correct across processes — test workers and any
        second process hit the same file.) SQLite has no `ADD COLUMN IF NOT EXISTS` and no lock that
        would cover a check made before the transaction, so the race is settled
        by letting the loser recognise its own error rather than by trying to
        prevent it -- which also holds across processes, as a mutex would not.
        """
        try:
            with connection:
                # Explicit, so the DDL commits through the write fence (R31).
                connection.execute("BEGIN IMMEDIATE")
                connection.execute(
                    f"ALTER TABLE {table} ADD COLUMN {column} {definition}"  # noqa: S608 - fixed identifiers, no caller input
                )
        except sqlite3.OperationalError as error:
            if "duplicate column name" not in str(error).lower():
                raise

    def _init_schema(self) -> None:
        """Create storage tables if this is a new database."""
        with self._connect() as connection:
            journal_mode = connection.execute("PRAGMA journal_mode=WAL").fetchone()
            if journal_mode is None or str(journal_mode[0]).lower() != "wal":
                raise RuntimeError("SQLite could not enable WAL journal mode")
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    started_at TEXT NOT NULL,
                    ended_at TEXT,
                    summary TEXT,
                    title TEXT,
                    recap TEXT,
                    -- The character the conversation was opened as; bound once
                    -- and never rewritten. 'luna' is the lineage every session
                    -- before personas belonged to, so it is the backfill too.
                    persona TEXT NOT NULL DEFAULT 'luna',
                    -- Whether the owner pinned this conversation to the top of
                    -- the list. 0 for every session that predates pinning.
                    pinned INTEGER NOT NULL DEFAULT 0,
                    -- The lease of the start that last committed to this
                    -- session (C2 LD20); finalizer writes land only under it.
                    -- 0 for every session no start has committed to since.
                    lease_g INTEGER NOT NULL DEFAULT 0
                );

                -- One row: how many times a process has started minting leases
                -- (C2 G6). Not owner data, so neither exported nor restored.
                CREATE TABLE IF NOT EXISTS lease_clock (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    boot_epoch INTEGER NOT NULL
                );

                -- The id of every conversation the owner deleted, and nothing
                -- of its content: a page or device that still holds work for
                -- it can never open it or land a turn in it again.
                CREATE TABLE IF NOT EXISTS session_deletions (
                    id TEXT PRIMARY KEY
                );

                -- Account-wide settings the server reads, such as the
                -- conversation style. Created here and never by a schema
                -- version, so an older build simply ignores it.
                CREATE TABLE IF NOT EXISTS account_preferences (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                -- Per-session background artifact ledger (retryable, exhausted,
                -- pending_graduation, or deliberately suppressed by privacy rules).
                -- Created outside schema_migrations like account_preferences so
                -- schema v7 compatibility stays intact.
                CREATE TABLE IF NOT EXISTS session_artifact_state (
                    session_id TEXT NOT NULL
                        REFERENCES sessions(id) ON DELETE CASCADE,
                    artifact TEXT NOT NULL
                        CHECK(artifact IN ('summary','recap','title','distill')),
                    status TEXT NOT NULL
                        CHECK(status IN ('succeeded','failed','suppressed','pending_graduation')),
                    attempts INTEGER NOT NULL DEFAULT 0,
                    extractor_version TEXT NOT NULL DEFAULT '',
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (session_id, artifact)
                );

                CREATE TABLE IF NOT EXISTS turns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL
                        REFERENCES sessions(id) ON DELETE CASCADE,
                    ts TEXT NOT NULL,
                    role TEXT NOT NULL CHECK(role IN ('user','assistant')),
                    modality TEXT NOT NULL CHECK(modality IN ('voice','text')),
                    language TEXT NOT NULL,
                    text TEXT NOT NULL,
                    audio_path TEXT,
                    peaks TEXT,
                    client_turn_id TEXT,
                    voice_reply_id TEXT,
                    -- Per-session position of when the turn entered the
                    -- conversation, shared with voice_intake. An utterance
                    -- takes its place at acceptance, not when it is decoded.
                    presentation_seq INTEGER,
                    -- The stored user turn this reply answers: one answer per
                    -- user turn, whichever write path stored it.
                    answers_turn_id INTEGER REFERENCES turns(id),
                    reconnect_reply_deferred INTEGER NOT NULL DEFAULT 0,
                    covered_by_reply INTEGER REFERENCES turns(id) DEFERRABLE INITIALLY DEFERRED
                );

                CREATE TABLE IF NOT EXISTS archived_audio_quality (
                    turn_id INTEGER PRIMARY KEY REFERENCES turns(id) ON DELETE CASCADE,
                    state TEXT NOT NULL DEFAULT 'pending'
                        CHECK(state IN ('pending', 'analyzed', 'failed'))
                );
                CREATE INDEX IF NOT EXISTS archived_audio_quality_pending
                    ON archived_audio_quality(turn_id) WHERE state = 'pending';

                CREATE TABLE IF NOT EXISTS archived_audio_quality_totals (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    committed INTEGER NOT NULL DEFAULT 0,
                    analyzed INTEGER NOT NULL DEFAULT 0,
                    failed INTEGER NOT NULL DEFAULT 0
                );
                INSERT OR IGNORE INTO archived_audio_quality_totals(id) VALUES (1);

                CREATE TRIGGER IF NOT EXISTS archived_audio_quality_committed
                AFTER INSERT ON archived_audio_quality
                BEGIN
                    UPDATE archived_audio_quality_totals
                    SET committed = committed + 1 WHERE id = 1;
                END;

                CREATE TRIGGER IF NOT EXISTS archived_audio_quality_resolved
                AFTER UPDATE OF state ON archived_audio_quality
                WHEN OLD.state = 'pending' AND NEW.state <> 'pending'
                BEGIN
                    UPDATE archived_audio_quality_totals
                    SET analyzed = analyzed + (NEW.state = 'analyzed'),
                        failed = failed + (NEW.state = 'failed')
                    WHERE id = 1;
                END;

                CREATE TRIGGER IF NOT EXISTS archived_audio_quality_erased
                AFTER DELETE ON archived_audio_quality
                WHEN OLD.state = 'pending'
                BEGIN
                    UPDATE archived_audio_quality_totals
                    SET failed = failed + 1 WHERE id = 1;
                END;

                CREATE TABLE IF NOT EXISTS answer_display_outbox (
                    answer_id INTEGER PRIMARY KEY REFERENCES turns(id) ON DELETE CASCADE,
                    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                    deadline REAL NOT NULL,
                    token TEXT,
                    publisher_owner TEXT,
                    publisher_expires REAL,
                    state TEXT NOT NULL DEFAULT 'pending'
                        CHECK(state IN ('pending', 'delivered', 'deferred'))
                );
                CREATE INDEX IF NOT EXISTS answer_display_pending
                    ON answer_display_outbox(session_id, answer_id)
                    WHERE state = 'pending';

                CREATE TABLE IF NOT EXISTS voice_intake (
                    client_turn_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL
                        REFERENCES sessions(id) ON DELETE CASCADE,
                    session_ordinal INTEGER NOT NULL,
                    pcm BLOB,
                    sample_rate INTEGER NOT NULL CHECK(sample_rate > 0),
                    sample_count INTEGER NOT NULL CHECK(sample_count > 0),
                    sha256 TEXT NOT NULL,
                    state TEXT NOT NULL CHECK(state IN (
                        'pending_transcription', 'transcribing', 'transcribed',
                        'completed', 'unheard', 'failed'
                    )),
                    attempts INTEGER NOT NULL DEFAULT 0 CHECK(attempts >= 0),
                    synthesis_attempts INTEGER NOT NULL DEFAULT 0
                        CHECK(synthesis_attempts >= 0),
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    outcome TEXT CHECK(outcome IN ('unheard', 'failed')),
                    claim_token TEXT,
                    claim_expires_at REAL,
                    assistant_turn_id INTEGER REFERENCES turns(id),
                    published_by TEXT,
                    revision INTEGER NOT NULL DEFAULT 1,
                    presentation_seq INTEGER,
                    UNIQUE(session_id, session_ordinal)
                );

                CREATE INDEX IF NOT EXISTS voice_intake_pending_idx
                ON voice_intake(session_id, state, session_ordinal);

                -- Keep original acceptance time available without loading PCM.
                CREATE INDEX IF NOT EXISTS voice_intake_created_idx
                ON voice_intake(created_at);

                -- An answer published whole: written in the transaction that
                -- completes the intakes it answers, so it survives the worker
                -- that published it (C3 Part 7). Publication, not push intent.
                CREATE TABLE IF NOT EXISTS voice_reply_publication (
                    assistant_turn_id INTEGER PRIMARY KEY
                        REFERENCES turns(id) ON DELETE CASCADE,
                    session_id TEXT NOT NULL
                        REFERENCES sessions(id) ON DELETE CASCADE,
                    client_turn_ids TEXT NOT NULL,
                    published_at TEXT NOT NULL,
                    published_by TEXT
                );

                CREATE INDEX IF NOT EXISTS voice_reply_publication_scan_idx
                ON voice_reply_publication(published_at, assistant_turn_id);

                -- Main's scan of answers bound with no publication (C3 R4 §1).
                CREATE INDEX IF NOT EXISTS voice_intake_settled_idx
                ON voice_intake(state, updated_at);

                -- Ephemeral sidecar holding an in-flight reply stream past
                -- release intent so `turns` stays strictly append-only and
                -- immutable until canonical finalization or crash promotion.
                -- Not owner data; cleared on restore, wipe, and session delete.
                CREATE TABLE IF NOT EXISTS active_reply_streams (
                    stream_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                    answers_turn_id INTEGER NOT NULL UNIQUE REFERENCES turns(id) ON DELETE CASCADE,
                    covered_turn_ids_json TEXT NOT NULL,
                    client_turn_ids_json TEXT NOT NULL,
                    voice_reply_id TEXT UNIQUE,
                    claim_token TEXT,
                    presentation_seq INTEGER NOT NULL,
                    language TEXT NOT NULL,
                    modality TEXT NOT NULL DEFAULT 'voice' CHECK(modality IN ('voice', 'text')),
                    committed_text TEXT NOT NULL,
                    safety_action INTEGER NOT NULL DEFAULT 0 CHECK(safety_action = 0),
                    publisher_owner TEXT NOT NULL,
                    owner_generation TEXT NOT NULL DEFAULT '',
                    lease_epoch INTEGER NOT NULL DEFAULT 1,
                    segment_ordinal INTEGER NOT NULL DEFAULT 1,
                    started_at REAL NOT NULL,
                    lease_expires_at REAL NOT NULL
                );
                CREATE UNIQUE INDEX IF NOT EXISTS active_reply_streams_session_seq_idx
                ON active_reply_streams(session_id, presentation_seq);
                CREATE TABLE IF NOT EXISTS active_reply_stream_members (
                    stream_id TEXT NOT NULL REFERENCES active_reply_streams(stream_id) ON DELETE CASCADE,
                    turn_id INTEGER NOT NULL UNIQUE REFERENCES turns(id) ON DELETE CASCADE,
                    PRIMARY KEY (stream_id, turn_id)
                );

                -- Durable at-least-once outbox for assistant-turn commit hooks
                -- so a worker dying between SQLite commit and hook delivery
                -- cannot drop `on_assistant_turn_committed`.
                CREATE TABLE IF NOT EXISTS assistant_commit_outbox (
                    account_id TEXT NOT NULL,
                    owner_generation TEXT NOT NULL,
                    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                    turn_id INTEGER NOT NULL REFERENCES turns(id) ON DELETE CASCADE,
                    safety_action INTEGER NOT NULL DEFAULT 0,
                    interrupted_reason TEXT,
                    created_at TEXT NOT NULL,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    last_error TEXT,
                    delivered_at TEXT,
                    PRIMARY KEY (account_id, owner_generation, session_id, turn_id)
                );
                CREATE INDEX IF NOT EXISTS assistant_commit_outbox_pending_idx
                ON assistant_commit_outbox(created_at, turn_id)
                WHERE delivered_at IS NULL;

                """
            )
            # Databases created before titles existed (2026-07-10) lack the
            # column; CREATE TABLE IF NOT EXISTS won't add it.
            columns = {
                row["name"] for row in connection.execute("PRAGMA table_info(sessions)")
            }
            if "title" not in columns:
                self._add_column(connection, "sessions", "title", "TEXT")
            if "recap" not in columns:
                self._add_column(connection, "sessions", "recap", "TEXT")
            # Which hand last named the session. 'user' is a latch: once a
            # person renames a conversation, no generated title may replace
            # it — not the provisional one, not the model's upgrade. Existing
            # rows backfill to 'auto', which is what they were.
            if "title_source" not in columns:
                self._add_column(
                    connection,
                    "sessions",
                    "title_source",
                    "TEXT NOT NULL DEFAULT 'auto'",
                )
            # Databases created before personas existed (2026-07-21) have no
            # persona; every conversation in them was the one hardcoded
            # character, which the default backfills to.
            if "persona" not in columns:
                self._add_column(
                    connection, "sessions", "persona", "TEXT NOT NULL DEFAULT 'luna'"
                )
            # Databases created before pinning (2026-07-21) have no pinned
            # column; every conversation in them was unpinned, which the
            # default backfills to.
            if "pinned" not in columns:
                self._add_column(
                    connection, "sessions", "pinned", "INTEGER NOT NULL DEFAULT 0"
                )
            # Guarded here and never by `_SCHEMA_VERSION`, which would rebuild
            # the whole search index for a column search never reads (C2 G7).
            if "lease_g" not in columns:
                self._add_column(
                    connection, "sessions", "lease_g", "INTEGER NOT NULL DEFAULT 0"
                )
            turns_columns = {
                row["name"] for row in connection.execute("PRAGMA table_info(turns)")
            }
            if "peaks" not in turns_columns:
                self._add_column(connection, "turns", "peaks", "TEXT")
            # A client keeps a voice turn until its id is durably recognizable.
            # Older databases have no such ids; NULL is their honest backfill.
            if "client_turn_id" not in turns_columns:
                self._add_column(connection, "turns", "client_turn_id", "TEXT")
            if "voice_reply_id" not in turns_columns:
                self._add_column(connection, "turns", "voice_reply_id", "TEXT")
            if "presentation_seq" not in turns_columns:
                self._add_column(connection, "turns", "presentation_seq", "INTEGER")
            # Replies stored before it answered no turn by name; NULL is honest.
            if "answers_turn_id" not in turns_columns:
                self._add_column(
                    connection,
                    "turns",
                    "answers_turn_id",
                    "INTEGER REFERENCES turns(id)",
                )
            if "reconnect_reply_deferred" not in turns_columns:
                self._add_column(
                    connection, "turns", "reconnect_reply_deferred", "INTEGER NOT NULL DEFAULT 0"
                )
            if "covered_by_reply" not in turns_columns:
                self._add_column(connection, "turns", "covered_by_reply", "INTEGER REFERENCES turns(id) DEFERRABLE INITIALLY DEFERRED")
            for column, definition in (
                ("reconnect_attempt_count", "INTEGER NOT NULL DEFAULT 0"),
                ("reconnect_attempt_token", "TEXT"),
                ("reconnect_attempt_expires", "REAL"),
                ("reconnect_refund_until", "REAL"),
                ("reconnect_failure_turn", "INTEGER REFERENCES turns(id) DEFERRABLE INITIALLY DEFERRED"),
            ):
                if column not in turns_columns:
                    self._add_column(connection, "turns", column, definition)
            display_columns = {
                row["name"] for row in connection.execute("PRAGMA table_info(answer_display_outbox)")
            }
            for column, definition in (("publisher_owner", "TEXT"), ("publisher_expires", "REAL")):
                if column not in display_columns:
                    self._add_column(connection, "answer_display_outbox", column, definition)
            if connection.execute(
                "SELECT 1 FROM sqlite_schema WHERE name = 'turns_reconnect_failure_idx'"
            ).fetchone() is None:
                with _voice_write(connection):
                    connection.execute(
                        "CREATE INDEX IF NOT EXISTS turns_reconnect_failure_idx "
                        "ON turns(session_id, reconnect_failure_turn) "
                        "WHERE reconnect_failure_turn IS NOT NULL"
                    )
            self._install_voice_reply_id_index(connection)
            self._install_answers_turn_id_index(connection)
            if "reconnect_history_settled" not in turns_columns:
                self._settle_legacy_reconnect_history(connection)
            if "observation_state" not in turns_columns:
                with _voice_write(connection):
                    if not any(
                        row["name"] == "observation_state"
                        for row in connection.execute("PRAGMA table_info(turns)")
                    ):
                        connection.execute(
                            "ALTER TABLE turns ADD COLUMN observation_state TEXT"
                        )
                        if privacy_history_exists(connection):
                            connection.execute(
                                "UPDATE turns SET observation_state = 'recorded' "
                                "WHERE role = 'user'"
                            )
            # Ensure any pre-existing `active_reply_streams` table without the
            # `safety_action = 0` CHECK constraint is rebuilt if empty or rejected
            # via reserve_reply_stream; active_reply_streams is purely ephemeral.
            stream_sql_row = connection.execute(
                "SELECT sql FROM sqlite_schema WHERE type = 'table' AND name = 'active_reply_streams'"
            ).fetchone()
            if (
                stream_sql_row is not None
                and isinstance(stream_sql_row["sql"], str)
                and "safety_action = 0" not in stream_sql_row["sql"]
            ):
                with _voice_write(connection):
                    if (
                        connection.execute("SELECT 1 FROM active_reply_streams LIMIT 1").fetchone()
                        is None
                    ):
                        connection.execute("DROP TABLE IF EXISTS active_reply_stream_members")
                        connection.execute("DROP TABLE active_reply_streams")
                        connection.execute(
                            """
                            CREATE TABLE active_reply_streams (
                                stream_id TEXT PRIMARY KEY,
                                session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                                answers_turn_id INTEGER NOT NULL UNIQUE REFERENCES turns(id) ON DELETE CASCADE,
                                covered_turn_ids_json TEXT NOT NULL,
                                client_turn_ids_json TEXT NOT NULL,
                                voice_reply_id TEXT UNIQUE,
                                claim_token TEXT,
                                presentation_seq INTEGER NOT NULL,
                                language TEXT NOT NULL,
                                modality TEXT NOT NULL DEFAULT 'voice' CHECK(modality IN ('voice', 'text')),
                                committed_text TEXT NOT NULL,
                                safety_action INTEGER NOT NULL DEFAULT 0 CHECK(safety_action = 0),
                                publisher_owner TEXT NOT NULL,
                                owner_generation TEXT NOT NULL DEFAULT '',
                                lease_epoch INTEGER NOT NULL DEFAULT 1,
                                segment_ordinal INTEGER NOT NULL DEFAULT 1,
                                started_at REAL NOT NULL,
                                lease_expires_at REAL NOT NULL
                            )
                            """
                        )
                        connection.execute(
                            "CREATE UNIQUE INDEX IF NOT EXISTS active_reply_streams_session_seq_idx "
                            "ON active_reply_streams(session_id, presentation_seq)"
                        )
                        connection.execute(
                            """
                            CREATE TABLE IF NOT EXISTS active_reply_stream_members (
                                stream_id TEXT NOT NULL REFERENCES active_reply_streams(stream_id) ON DELETE CASCADE,
                                turn_id INTEGER NOT NULL UNIQUE REFERENCES turns(id) ON DELETE CASCADE,
                                PRIMARY KEY (stream_id, turn_id)
                            )
                            """
                        )
            # Last, so a new and an upgraded database list the columns in one order.
            if "interrupted_reason" not in turns_columns:
                self._add_column(connection, "turns", "interrupted_reason", "TEXT")
            # A damaged key leaves observation repair pending while the database opens.
            with suppress(TombstoneKeyUnavailable):
                if not observation_seal_current(connection, self.data_dir):
                    with observation_write(connection, self.data_dir, enforce_process=True):
                        pass
            if _table_present(connection, "observation_inbox") and any(
                not _table_present(connection, table)
                for table in (
                    "observation_sources", "ambiguous_observation_turns", "ambiguous_observations"
                )
            ):
                with _voice_write(connection):
                    ensure_observation_sources(connection)
            intake_columns = {
                row["name"]
                for row in connection.execute("PRAGMA table_info(voice_intake)")
            }
            if "claim_expires_at" not in intake_columns:
                self._add_column(connection, "voice_intake", "claim_expires_at", "REAL")
            if "assistant_turn_id" not in intake_columns:
                self._add_column(
                    connection, "voice_intake", "assistant_turn_id", "INTEGER"
                )
            if "published_by" not in intake_columns:
                self._add_column(connection, "voice_intake", "published_by", "TEXT")
            if "revision" not in intake_columns:
                self._add_column(
                    connection,
                    "voice_intake",
                    "revision",
                    "INTEGER NOT NULL DEFAULT 1",
                )
            if "synthesis_attempts" not in intake_columns:
                self._add_column(
                    connection,
                    "voice_intake",
                    "synthesis_attempts",
                    "INTEGER NOT NULL DEFAULT 0",
                )
            if "presentation_seq" not in intake_columns:
                self._add_column(
                    connection, "voice_intake", "presentation_seq", "INTEGER"
                )
            for column, definition in _RECOVERY_COLUMNS.items():
                if column not in intake_columns:
                    self._add_column(connection, "voice_intake", column, definition)
            # Last, so a new and an upgraded database list the columns in one order.
            if "stream_provenance" not in intake_columns:
                self._add_column(connection, "voice_intake", "stream_provenance", "TEXT")
            self._install_voice_authority_indexes(connection)
            connection.execute(
                "CREATE INDEX IF NOT EXISTS voice_intake_headless_fence_idx "
                "ON voice_intake(recovery_fenced_headless_token) "
                "WHERE recovery_fenced_headless_token IS NOT NULL"
            )
            missing_recovery = """state IN ('pending_transcription', 'transcribing', 'transcribed')
                AND recovery_admit_until IS NULL"""
            if connection.execute(
                f"SELECT 1 FROM voice_intake WHERE {missing_recovery} LIMIT 1"
            ).fetchone() is not None:
                with connection:
                    connection.execute(
                        f"""
                        UPDATE voice_intake SET recovery_admit_until = ?,
                            recovery_due = CASE WHEN claim_token IS NOT NULL THEN claim_expires_at END
                        WHERE {missing_recovery}
                        """,
                        (time.time() + _recovery_placement_s(),),
                    )
            if "recovery_placement_paused_at" not in intake_columns:
                with _voice_write(connection):
                    _pause_ordinal_placement(connection, time.time())
            self._install_client_turn_id_index(connection)
            self._install_implicit_resume_indexes(connection)
            self._install_presentation_order(connection)
            self._install_search_index(connection)
            self._upgrade_emotion_readings(connection)

    @staticmethod
    def _upgrade_emotion_readings(connection: sqlite3.Connection) -> None:
        """Upgrade earlier readings and remove those without readable user words."""
        if not emotion_readings_exist(connection):
            return
        with connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                f"DELETE FROM {EMOTION_READINGS} WHERE NOT EXISTS ("
                f"SELECT 1 FROM turns WHERE id = {EMOTION_READINGS}.turn_id "
                "AND role = 'user' AND lower(trim(text, ?)) NOT IN ('', '[redacted]'))",
                (_SQL_WHITESPACE,),
            )
            if not any(
                row[1] == "max_threads"
                for row in connection.execute(f"PRAGMA table_info({EMOTION_READINGS})")
            ):
                earlier = f"{EMOTION_READINGS}_earlier"
                kept = ", ".join(name for name in EMOTION_READING_COLUMNS if name != "max_threads")
                connection.execute("DROP TRIGGER IF EXISTS turns_emotion_redact")
                connection.execute(f"DROP INDEX IF EXISTS idx_{EMOTION_READINGS}_turn")
                connection.execute(f"ALTER TABLE {EMOTION_READINGS} RENAME TO {earlier}")
                for statement in EMOTION_READINGS_SCHEMA.split(";"):
                    if statement.strip():
                        connection.execute(statement)
                connection.execute(
                    f"INSERT INTO {EMOTION_READINGS} ({kept}, max_threads)"
                    f" SELECT {kept}, ? FROM {earlier} ORDER BY id",
                    (_EARLIER_MAX_THREADS,),
                )
                connection.execute(f"DROP TABLE {earlier}")
            connection.execute(EMOTION_REDACTION_TRIGGER)

    @staticmethod
    def _settle_legacy_reconnect_history(connection: sqlite3.Connection) -> None:
        """Preserve the old reconnect disposition without inventing answer keys."""
        with _voice_write(connection):
            # Column presence is the migration latch. Recheck after taking the
            # writer lock so concurrent openers cannot sweep new rows.
            if any(row["name"] == "reconnect_history_settled"
                   for row in connection.execute("PRAGMA table_info(turns)")):
                return
            connection.execute(
                "ALTER TABLE turns ADD COLUMN reconnect_history_settled "
                "INTEGER NOT NULL DEFAULT 0 CHECK (reconnect_history_settled IN (0, 1))"
            )
            connection.execute(
                """
                UPDATE turns AS question SET reconnect_history_settled = 1
                FROM (
                    SELECT session_id, MAX(id) AS last_reply_id
                    FROM turns WHERE role = 'assistant' GROUP BY session_id
                ) AS history
                WHERE question.session_id = history.session_id
                  AND question.role = 'user' AND question.id < history.last_reply_id
                  AND question.covered_by_reply IS NULL
                  AND NOT EXISTS (SELECT 1 FROM turns WHERE answers_turn_id = question.id)
                """
            )

    @staticmethod
    def _install_voice_authority_indexes(connection: sqlite3.Connection) -> None:
        """Install private recovery indexes only after their legacy columns exist."""
        indexes = {
            "voice_intake_answer_idx": "ON voice_intake(assistant_turn_id) WHERE assistant_turn_id IS NOT NULL",
            "voice_intake_ordinal_head_idx": (
                f"ON voice_intake(session_id, session_ordinal) WHERE ({_ordinal_blocker()})"
            ),
        }
        [count] = connection.execute(
            "SELECT count(*) FROM sqlite_master WHERE type = 'index' AND name IN (?, ?)",
            tuple(indexes),
        ).fetchone()
        if count == len(indexes):
            return
        with _voice_write(connection):
            for name, definition in indexes.items():
                connection.execute(f"CREATE INDEX IF NOT EXISTS {name} {definition}")  # noqa: S608 - fixed definitions

    @staticmethod
    def _install_implicit_resume_indexes(connection: sqlite3.Connection) -> None:
        """Install bounded activity seeks and migrate the indexed candidate set once."""
        candidate_index = "sessions_eligible_resume_idx"
        activity_indexes = {
            "turns_implicit_resume_activity_idx": "ON turns(session_id, ts)",
            "voice_intake_implicit_resume_activity_idx": (
                "ON voice_intake(session_id, created_at) "
                f"WHERE {_VIABLE_VOICE_INTAKE_PREDICATE}"
            ),
        }
        installed = connection.execute(
            "SELECT count(*) FROM sqlite_master WHERE type = 'index' AND name IN (?, ?, ?)",
            (*activity_indexes, candidate_index),
        ).fetchone()[0]
        if installed == len(activity_indexes) + 1:
            return
        with connection:
            connection.execute("BEGIN IMMEDIATE")
            for name, definition in activity_indexes.items():
                connection.execute(f"CREATE INDEX IF NOT EXISTS {name} {definition}")  # noqa: S608 - fixed module SQL
            # The index is the migration marker; check again after acquiring the writer.
            if connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'index' AND name = ?", (candidate_index,),
            ).fetchone() is not None:
                return
            if not any(row[1] == "resume_eligible" for row in connection.execute("PRAGMA table_info(sessions)")):
                connection.execute(
                    "ALTER TABLE sessions ADD COLUMN resume_eligible "
                    "INTEGER NOT NULL DEFAULT 0 CHECK (resume_eligible IN (0, 1))"
                )
            changes = (
                ("insert", "AFTER INSERT", "id = NEW.session_id"),
                ("delete", "AFTER DELETE", "id = OLD.session_id"),
            )
            for table, update_columns in (("turns", "session_id"), ("voice_intake", "session_id, state, pcm")):
                for name, operation, scope in (
                    *changes, ("update", f"AFTER UPDATE OF {update_columns}", "id IN (OLD.session_id, NEW.session_id)"),
                ):
                    connection.execute(
                        f"""CREATE TRIGGER IF NOT EXISTS {table}_resume_membership_{name}
                        {operation} ON {table} BEGIN
                            UPDATE sessions SET resume_eligible = {_RESUME_MEMBERSHIP}
                            WHERE {scope} AND resume_eligible <> {_RESUME_MEMBERSHIP};
                        END"""
                    )
            connection.execute(f"UPDATE sessions SET resume_eligible = {_RESUME_MEMBERSHIP}")  # noqa: S608 - fixed SQL
            connection.execute("DROP INDEX IF EXISTS sessions_implicit_resume_idx")
            # Reverse order preserves the sessions table's implicit rowid tie-break.
            connection.execute(
                "CREATE INDEX sessions_eligible_resume_idx ON sessions(started_at) "
                "WHERE ended_at IS NULL AND resume_eligible = 1"
            )

    @staticmethod
    def _install_voice_reply_id_index(connection: sqlite3.Connection) -> None:
        """One stored reply per voice reply id, enforced in a fenced transaction (R31).

        Checked first, so a warm start never queues behind a live writer for it.
        """
        installed = connection.execute(
            "SELECT 1 FROM sqlite_master "
            "WHERE type = 'index' AND name = 'turns_voice_reply_id_idx'"
        ).fetchone()
        if installed is not None:
            return
        with connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS turns_voice_reply_id_idx "
                "ON turns(voice_reply_id) WHERE voice_reply_id IS NOT NULL"
            )

    @staticmethod
    def _install_answers_turn_id_index(connection: sqlite3.Connection) -> None:
        """One stored answer per user turn, enforced in a fenced transaction (R31).

        Checked first, so a warm start never queues behind a live writer for it.
        """
        installed = connection.execute(
            "SELECT 1 FROM sqlite_master "
            "WHERE type = 'index' AND name = 'turns_answers_turn_id_idx'"
        ).fetchone()
        if installed is not None:
            return
        with connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS turns_answers_turn_id_idx "
                "ON turns(answers_turn_id) WHERE answers_turn_id IS NOT NULL"
            )

    @staticmethod
    def _install_client_turn_id_index(connection: sqlite3.Connection) -> None:
        """Migrate duplicate ids before enforcing durable uniqueness."""
        index = next(
            (
                row
                for row in connection.execute("PRAGMA index_list(turns)")
                if row["name"] == "turns_client_turn_id_idx"
            ),
            None,
        )
        if index is not None and index["unique"] == 1 and index["partial"] == 1:
            return

        with connection:
            # Explicit, so the migration's DDL commits through the write fence (R31).
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                """
                UPDATE turns
                SET client_turn_id = NULL
                WHERE id IN (
                    SELECT duplicate.id
                    FROM turns AS duplicate
                    JOIN (
                        SELECT client_turn_id, MIN(id) AS earliest_id
                        FROM turns
                        WHERE client_turn_id IS NOT NULL
                        GROUP BY client_turn_id
                    ) AS identities
                    USING (client_turn_id)
                    WHERE duplicate.id <> identities.earliest_id
                )
                """
            )
            connection.execute("DROP INDEX IF EXISTS turns_client_turn_id_idx")
            connection.execute(
                """
                CREATE UNIQUE INDEX turns_client_turn_id_idx
                ON turns(client_turn_id)
                WHERE client_turn_id IS NOT NULL
                """
            )
            # Index session lookups; startup installation covers existing databases.
            connection.execute(
                "CREATE INDEX IF NOT EXISTS turns_session_id_idx ON turns(session_id)"
            )

    @staticmethod
    def _install_presentation_order(connection: sqlite3.Connection) -> None:
        """Place rows written before presentation order existed, then enforce it.

        History keeps the order it already read in: turns by `id`, never by
        `ts`. An intake whose words were stored shares its turn's position; one
        still in flight follows the session's history in ordinal order. Only
        NULL positions are touched, so running on every start is idempotent,
        and the immediate lock makes a concurrent cold start see the winner's
        placement instead of placing the same rows twice.
        """
        # A warm start must not queue behind a live writer for nothing.
        placed = connection.execute(
            """
            SELECT NOT EXISTS (SELECT 1 FROM turns WHERE presentation_seq IS NULL)
               AND NOT EXISTS (
                   SELECT 1 FROM voice_intake WHERE presentation_seq IS NULL
               )
               AND EXISTS (
                   SELECT 1 FROM sqlite_master
                   WHERE type = 'index' AND name = 'turns_presentation_seq_idx'
               )
               AND EXISTS (
                   SELECT 1 FROM sqlite_master
                   WHERE type = 'index' AND name = 'turns_recent_presentation_idx'
               )
            """
        ).fetchone()
        if placed is not None and placed[0] == 1:
            return
        with connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.executemany(
                "UPDATE turns SET presentation_seq = ? WHERE id = ?",
                connection.execute(_UNPLACED_TURNS).fetchall(),
            )
            connection.execute(_PLACE_INTAKES_WITH_THEIR_TURNS)
            connection.executemany(
                "UPDATE voice_intake SET presentation_seq = ? WHERE client_turn_id = ?",
                connection.execute(_UNPLACED_INTAKES).fetchall(),
            )
            # Safe on any placed database: every allocation and backfill takes a
            # position past the session's maximum, and only one turn can carry
            # an intake's position because `client_turn_id` is unique on turns.
            connection.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS turns_presentation_seq_idx "
                "ON turns(session_id, presentation_seq) "
                "WHERE presentation_seq IS NOT NULL"
            )
            # The partial unique index cannot serve a tail read that includes unplaced rows.
            connection.execute(
                "CREATE INDEX IF NOT EXISTS turns_recent_presentation_idx "
                "ON turns(session_id, presentation_seq, id)"
            )

    def _install_search_index(self, connection: sqlite3.Connection) -> None:
        """Build the search index and backfill it, once per database.

        Every conversation the owner has already had predates the index, so
        creating it without a backfill would leave search returning nothing for
        all of them — a failure that reads as "search is broken" rather than as
        "the index is empty". `rebuild` is how FTS5 fills itself from content it
        does not own.

        Guarded by `user_version` rather than by the tables existing, so a later
        change to the tokenizer or the columns can rebuild an index that is
        present but no longer right.
        """
        version = cast(int, connection.execute("PRAGMA user_version").fetchone()[0])
        if version >= _SCHEMA_VERSION:
            return
        connection.executescript(_SEARCH_SCHEMA)

    @_traced_storage("memory", "create_session")
    def create_session(self, persona: str | None = None) -> str:
        """Create a session row and return its UUID4 hex id.

        `persona` is the character the conversation opens as; it is resolved and
        stored once here and never changes for this session.
        """
        while True:
            session_id = uuid.uuid4().hex
            try:
                self.ensure_session(session_id, persona=persona)
            except SessionDeletedError:
                continue
            return session_id

    def open_check_in(
        self, job_id: str, persona: str, language: str, text: str,
        *, allowed: Callable[[sqlite3.Connection], bool],
    ) -> tuple[str, int, tuple[str, str, str] | None] | None:
        """Claim the delivered message and its opening together, before audio synthesis."""
        def check(db: sqlite3.Connection) -> bool:
            return bool(db.execute(
                "SELECT 1 FROM in_app_messages WHERE job_id=? AND insight_id IS NULL "
                "AND channel='check_in' AND disposition IS NOT 'dismissed'", (job_id,),
            ).fetchone()) and allowed(db)

        return self.open_discussion(job_id, None, persona, language, text, allowed=check)

    def open_discussion(
        self, job_id: str | None, insight_id: str | None, persona: str, language: str, text: str,
        *, allowed: Callable[[sqlite3.Connection], bool],
    ) -> tuple[str, int, tuple[str, str, str] | None] | None:
        from therapy.knowledge.insight import InsightService

        with self._connect() as connection, _voice_write(connection, enforce_process=False):
            if not allowed(connection) or matches_never_store(connection, text):
                return None
            row = connection.execute(
                "SELECT discussed_session_id FROM in_app_messages WHERE job_id=? AND disposition IS NOT 'dismissed' "
                "AND insight_id IS ?", (job_id, insight_id),
            ).fetchone() if job_id else None
            if job_id and row is None and connection.execute(
                "SELECT 1 FROM proactivity_jobs WHERE id=? AND channel='check_in'", (job_id,),
            ).fetchone():
                return None
            if insight_id and not (row and row[0]):
                row = connection.execute(
                    """SELECT h.session_id FROM insight_history h JOIN sessions s ON s.id=h.session_id
                       WHERE h.insight_id=? AND h.event_type='discussion_started' AND s.ended_at IS NULL
                       ORDER BY h.id DESC LIMIT 1""", (insight_id,),
                ).fetchone()
            if row and row[0]:
                session_id = str(row[0])
                if _session_deleted(connection, session_id):
                    return None
                opening = connection.execute(
                    "SELECT t.id, t.language, t.text, s.persona FROM turns t "
                    "JOIN sessions s ON s.id = t.session_id WHERE s.id = ? ORDER BY t.id LIMIT 1",
                    (session_id,),
                ).fetchone()
                if opening is None or matches_never_store(connection, opening["text"]):
                    return None
                if job_id:
                    connection.execute(
                        "UPDATE in_app_messages SET disposition='acted',snoozed_until=NULL,discussed_session_id=? "
                        "WHERE job_id=?", (session_id, job_id),
                    )
                return session_id, opening["id"], (opening["persona"], opening["language"], opening["text"])

            session_id = uuid.uuid4().hex
            now = _utc_now()
            connection.execute(
                "INSERT INTO sessions (id, started_at, persona) VALUES (?, ?, ?)",
                (session_id, now, persona_for(persona).id),
            )
            opening = connection.execute(
                "INSERT INTO turns (session_id, ts, role, modality, language, text, presentation_seq) "
                "VALUES (?, ?, 'assistant', 'voice', ?, ?, ?) RETURNING id",
                (session_id, now, language, text, _next_presentation_seq(connection, session_id)),
            ).fetchone()
            assert opening is not None
            turn_id = int(opening["id"])
            _queue_answer_display(connection, session_id, turn_id)
            _record_birthday_wish(connection, text)
            connection.execute(
                "UPDATE in_app_messages SET disposition = 'acted', snoozed_until = NULL, "
                "discussed_session_id = ? WHERE job_id = ?", (session_id, job_id),
            )
            if insight_id:
                InsightService.record_discussion_tx(connection, insight_id, session_id, now)
            return session_id, turn_id, None

    @_traced_storage("memory", "ensure_session")
    def ensure_session(
        self, session_id: str, persona: str | None = None, *, lease_g: int = 0
    ) -> bool:
        """Persist an internally generated session id once its first user turn arrives.

        Args:
            session_id: Canonical UUID hex generated by the voice pipeline.
            persona: The character the conversation opened as, resolved to a
                canonical id. Recorded only on the insert that creates the row,
                so re-ensuring the same session at every later turn — with the
                picker possibly since moved — leaves the first persona standing.
            lease_g: The lease of the start that committed to this session,
                recorded on the insert like `persona` (C2 G6): a row created
                after the commit is already that start's.

        Returns:
            True when a row was inserted, False when it already existed.

        Raises:
            ValueError: If ``session_id`` is not canonical UUID hex.
            SessionDeletedError: If the owner deleted a conversation under this id.
        """
        try:
            canonical = uuid.UUID(hex=session_id).hex
        except (AttributeError, ValueError) as exc:
            raise ValueError("session_id must be canonical UUID hex") from exc
        if canonical != session_id:
            raise ValueError("session_id must be canonical UUID hex")
        with self._connect() as connection:
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                if _session_deleted(connection, session_id):
                    raise SessionDeletedError(session_id)
                cursor = connection.execute(
                    "INSERT OR IGNORE INTO sessions "
                    "(id, started_at, persona, lease_g) VALUES (?, ?, ?, ?)",
                    (session_id, _utc_now(), persona_for(persona).id, lease_g),
                )
        return cursor.rowcount > 0

    @_traced_storage("memory", "accept_voice_intake")
    def accept_voice_intake(
        self,
        session_id: str,
        client_turn_id: str,
        pcm: bytes,
        sample_rate: int,
        *,
        persona: str | None = None,
        lease_g: int = 0,
        first_turn: Callable[[str], tuple[str | None, int] | None] | None = None,
        capture_generation: bool = False,
        capture_mode: str | None = None,
    ) -> VoiceIntakeRecord:
        """Atomically materialize a session and accept its raw PCM work item.

        A repeated identity returns the original row when its audio metadata
        matches. Its original session remains immutable across reconnects.
        Conflicting audio is rejected rather than silently acknowledged under
        one dedupe key. A session this creates carries `lease_g`, as
        `ensure_session` records it. `capture_mode` is kept with the recording: which
        ones are parts of one message is not in the audio.

        Raises:
            ValueError: If identifiers or PCM metadata are invalid or conflict.
        """
        try:
            canonical_session_id = uuid.UUID(hex=session_id).hex
        except (AttributeError, ValueError) as exc:
            raise ValueError("session_id must be canonical UUID hex") from exc
        if canonical_session_id != session_id:
            raise ValueError("session_id must be canonical UUID hex")
        if not client_turn_id or len(client_turn_id) > 256:
            raise ValueError("client_turn_id must contain 1..256 characters")
        if sample_rate <= 0:
            raise ValueError("sample_rate must be > 0")
        if not pcm or len(pcm) % 2:
            raise ValueError("pcm must be non-empty 16-bit mono audio")

        digest = hashlib.sha256(pcm).hexdigest()
        sample_count = len(pcm) // 2
        with self._connect() as connection:
            # Serialize ordinal allocation and its placement clock.
            with _voice_write(connection):
                # A later promotion must see our insert. An earlier one may already
                # have updated zero rows, so resolve the owner only after BEGIN IMMEDIATE.
                if first_turn is not None and connection.execute(
                    "SELECT 1 FROM sessions WHERE id = ?", (session_id,)
                ).fetchone() is None:
                    if _session_deleted(connection, session_id):
                        raise SessionDeletedError(session_id)
                    binding = first_turn(session_id)
                    if binding is None:
                        raise SessionNotStoredError(session_id)
                    persona, lease_g = binding
                return self._accept_voice_intake_in_tx(
                    connection,
                    session_id,
                    client_turn_id,
                    pcm,
                    sample_rate,
                    digest=digest,
                    sample_count=sample_count,
                    persona=persona,
                    lease_g=lease_g,
                    capture_generation=capture_generation,
                    capture_mode=capture_mode,
                )

    def _accept_voice_intake_in_tx(
        self,
        connection: sqlite3.Connection,
        session_id: str,
        client_turn_id: str,
        pcm: bytes,
        sample_rate: int,
        *,
        digest: str,
        sample_count: int,
        persona: str | None = None,
        lease_g: int = 0,
        capture_generation: bool = False,
        capture_mode: str | None = None,
        segment_sha256s: Sequence[str] | None = None,
    ) -> VoiceIntakeRecord:
        now = _utc_now()
        # Before quota and dedupe: a deleted conversation is said so.
        if _session_deleted(connection, session_id):
            raise SessionDeletedError(session_id)
        existing = connection.execute(
            "SELECT * FROM voice_intake WHERE client_turn_id = ?",
            (client_turn_id,),
        ).fetchone()
        if existing is None:
            usage = connection.execute(
                """
                SELECT COUNT(*) AS turn_count,
                       COALESCE(SUM(length(pcm)), 0) AS byte_count
                FROM voice_intake
                WHERE state NOT IN ('completed', 'unheard', 'failed')
                   OR (state = 'failed' AND length(pcm) > 0)
                """
            ).fetchone()
            assert usage is not None
            pending_count = cast(int, usage["turn_count"])
            pending_bytes = cast(int, usage["byte_count"])
            if (
                pending_count >= self._voice_intake_max_turns
                or pending_bytes + len(pcm) > self._voice_intake_max_bytes
            ):
                raise VoiceIntakeCapacityError(
                    "durable voice intake storage is full"
                )
            connection.execute(
                "INSERT OR IGNORE INTO sessions "
                "(id, started_at, persona, lease_g) VALUES (?, ?, ?, ?)",
                (session_id, now, persona_for(persona).id, lease_g),
            )
            ordinal = cast(
                int,
                connection.execute(
                    "SELECT COALESCE(MAX(session_ordinal), 0) + 1 "
                    "FROM voice_intake WHERE session_id = ?",
                    (session_id,),
                ).fetchone()[0],
            )
            # Placed at acceptance: an utterance enters the conversation
            # when it is sent, not when its words are decoded.
            position = _next_presentation_seq(connection, session_id)
            admitted_at = time.time()
            provenance_obj: dict[str, object] = {}
            if capture_mode in ("manual", "hands_free"):
                provenance_obj["capture_mode"] = capture_mode
            if segment_sha256s is not None:
                provenance_obj["segment_sha256s"] = list(segment_sha256s)
            connection.execute(
                """
                INSERT INTO voice_intake (
                    client_turn_id, session_id, session_ordinal, pcm,
                    sample_rate, sample_count, sha256, state, attempts,
                    created_at, updated_at, outcome, claim_token,
                    claim_expires_at, assistant_turn_id, revision,
                    presentation_seq, recovery_admit_until, stream_provenance
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'pending_transcription',
                          0, ?, ?, NULL, NULL, NULL, NULL, 1, ?, ?, ?)
                """,
                (
                    client_turn_id,
                    session_id,
                    ordinal,
                    pcm,
                    sample_rate,
                    sample_count,
                    digest,
                    now,
                    now,
                    position,
                    admitted_at + _recovery_placement_s(),
                    json.dumps(provenance_obj) if provenance_obj else None,
                ),
            )
            _pause_ordinal_placement(connection, admitted_at, turn=client_turn_id)
            existing = connection.execute(
                "SELECT * FROM voice_intake WHERE client_turn_id = ?",
                (client_turn_id,),
            ).fetchone()
        assert existing is not None
        record = _voice_intake_record(
            existing, owner_generation(connection) if capture_generation else None,
        )
        if (
            record.sample_rate != sample_rate
            or record.sample_count != sample_count
            or record.sha256 != digest
        ):
            raise ValueError("client_turn_id conflicts with accepted audio")
        return record

    def _validated_segment_dir(self, session_id: str, group_id: str) -> tuple[str, Path]:
        try:
            canonical_session_id = uuid.UUID(hex=session_id).hex
        except (AttributeError, ValueError) as exc:
            raise ValueError("session_id must be canonical UUID hex") from exc
        if canonical_session_id != session_id:
            raise ValueError("session_id must be canonical UUID hex")
        if not group_id or not _SEGMENT_GROUP_PATTERN.fullmatch(group_id):
            raise ValueError("group_id must contain 1..128 safe characters")
        if group_id in (".", "..") or ".." in group_id:
            raise ValueError("group_id must not traverse directories")
        directory = confined_data_path(
            self._audio_dir / canonical_session_id / ".segments" / group_id
        )
        return canonical_session_id, directory

    def _sweep_abandoned_voice_segments(self, *, now: float | None = None) -> int:
        """Delete stale unfinalized staged segment directories and return live bytes."""
        cutoff = (time.time() if now is None else now) - VOICE_STAGING_TTL_S
        total_bytes = 0
        if not self._audio_dir.exists():
            return 0
        for session_dir in self._audio_dir.iterdir():
            segments_root = session_dir / ".segments"
            if not segments_root.is_dir():
                continue
            for group_dir in list(segments_root.iterdir()):
                if not group_dir.is_dir():
                    continue
                newest_mtime = 0.0
                group_bytes = 0
                for child in group_dir.iterdir():
                    try:
                        stat = child.stat()
                    except OSError:
                        continue
                    newest_mtime = max(newest_mtime, stat.st_mtime)
                    if child.suffix == ".pcm":
                        group_bytes += stat.st_size
                if newest_mtime == 0.0:
                    try:
                        newest_mtime = group_dir.stat().st_mtime
                    except OSError:
                        newest_mtime = 0.0
                if newest_mtime < cutoff:
                    shutil.rmtree(group_dir, ignore_errors=True)
                else:
                    total_bytes += group_bytes
        return total_bytes

    def stage_voice_segment(
        self,
        session_id: str,
        group_id: str,
        segment_index: int,
        pcm: bytes,
        sample_rate: int = VOICE_SEGMENT_RATE,
        *,
        existing: bool = False,
    ) -> dict[str, object]:
        """Stage one bounded PCM segment of an in-progress multi-segment recording.

        Staged segments live outside `voice_intake` (under `audio/<session>/.segments/`)
        until the user explicitly finishes the recording and calls `finalize_voice_segments`,
        so abandoned or cancelled recordings never auto-commit or block ordinal intake.
        """
        canonical_session_id, group_dir = self._validated_segment_dir(session_id, group_id)
        if isinstance(segment_index, bool) or not (0 <= segment_index < VOICE_SEGMENT_MAX_COUNT):
            raise ValueError("segment_index out of range")
        if sample_rate != VOICE_SEGMENT_RATE:
            raise ValueError("sample_rate must be 16000")
        if not pcm or len(pcm) % 2 or len(pcm) > VOICE_SEGMENT_MAX_BYTES:
            raise ValueError("pcm must be non-empty 16-bit mono audio within segment limit")

        digest = hashlib.sha256(pcm).hexdigest()
        with self._connect() as connection:
            with _voice_write(connection):
                if _session_deleted(connection, canonical_session_id):
                    raise SessionDeletedError(canonical_session_id)
                if existing and not self.has_session(canonical_session_id):
                    raise KeyError(canonical_session_id)
                staged_bytes = self._sweep_abandoned_voice_segments()
                segment_path = confined_data_path(group_dir / f"{segment_index:04d}.pcm")
                if segment_path.exists():
                    existing_bytes = segment_path.read_bytes()
                    if hashlib.sha256(existing_bytes).hexdigest() == digest:
                        return {
                            "status": "staged",
                            "group_id": group_id,
                            "segment_index": segment_index,
                            "sha256": digest,
                            "bytes": len(pcm),
                        }
                    raise ValueError("segment conflicts with staged audio")
                if staged_bytes + len(pcm) > self._voice_segment_max_bytes:
                    raise VoiceIntakeCapacityError("staged voice segment storage is full")
                group_dir.mkdir(parents=True, exist_ok=True)
                fd, tmp_name = tempfile.mkstemp(
                    dir=group_dir, prefix=f".{segment_index:04d}-", suffix=".tmp"
                )
                tmp_path = Path(tmp_name)
                try:
                    with os.fdopen(fd, "wb") as handle:
                        handle.write(pcm)
                        handle.flush()
                        os.fsync(handle.fileno())
                    os.replace(tmp_path, segment_path)
                except BaseException:
                    tmp_path.unlink(missing_ok=True)
                    raise
        return {
            "status": "staged",
            "group_id": group_id,
            "segment_index": segment_index,
            "sha256": digest,
            "bytes": len(pcm),
        }

    def finalize_voice_segments(
        self,
        session_id: str,
        group_id: str,
        *,
        total_segments: int,
        segment_sha256s: Sequence[str],
        stitched_sha256: str | None = None,
        client_turn_id: str | None = None,
        persona: str | None = None,
        lease_g: int = 0,
        capture_mode: str | None = "manual",
        existing: bool = False,
    ) -> VoiceIntakeRecord:
        """Verify and stitch staged segments `0..total_segments-1` into one durable voice intake."""
        canonical_session_id, group_dir = self._validated_segment_dir(session_id, group_id)
        if isinstance(total_segments, bool) or not (1 <= total_segments <= VOICE_SEGMENT_MAX_COUNT):
            raise ValueError("total_segments out of range")
        if len(segment_sha256s) != total_segments or any(
            not _SEGMENT_SHA256_PATTERN.fullmatch(item) for item in segment_sha256s
        ):
            raise ValueError("segment_sha256s must match total_segments hex digests")
        if stitched_sha256 is not None and not _SEGMENT_SHA256_PATTERN.fullmatch(stitched_sha256):
            raise ValueError("stitched_sha256 must be a hex sha256 digest")
        turn_id = client_turn_id or group_id
        if not turn_id or len(turn_id) > 256:
            raise ValueError("client_turn_id must contain 1..256 characters")

        expected_manifest = list(segment_sha256s)
        with self._connect() as connection:
            with _voice_write(connection):
                if _session_deleted(connection, canonical_session_id):
                    shutil.rmtree(group_dir, ignore_errors=True)
                    raise SessionDeletedError(canonical_session_id)
                if existing and not self.has_session(canonical_session_id):
                    raise KeyError(canonical_session_id)
                already = connection.execute(
                    "SELECT * FROM voice_intake WHERE client_turn_id = ?",
                    (turn_id,),
                ).fetchone()
                if already is not None:
                    record = _voice_intake_record(already)
                    if record.session_id != canonical_session_id:
                        raise ValueError("client_turn_id conflicts with accepted audio")
                    if stitched_sha256 is not None and record.sha256 != stitched_sha256:
                        raise ValueError("client_turn_id conflicts with accepted audio")
                    raw_prov = cast(str | None, already["stream_provenance"])
                    stored_manifest: object = None
                    if raw_prov:
                        try:
                            parsed = json.loads(raw_prov)
                            if isinstance(parsed, dict):
                                stored_manifest = cast(dict[str, object], parsed).get("segment_sha256s")
                        except (TypeError, ValueError):
                            stored_manifest = None
                    if stored_manifest is not None:
                        if stored_manifest != expected_manifest:
                            raise ValueError("client_turn_id conflicts with accepted audio")
                    elif stitched_sha256 is None:
                        raise ValueError("client_turn_id conflicts with accepted audio")
                    shutil.rmtree(group_dir, ignore_errors=True)
                    return record

                missing: list[int] = []
                pieces: list[bytes] = []
                total_bytes = 0
                for index in range(total_segments):
                    segment_path = confined_data_path(group_dir / f"{index:04d}.pcm")
                    if not segment_path.is_file():
                        missing.append(index)
                        continue
                    chunk = segment_path.read_bytes()
                    if (
                        not chunk
                        or len(chunk) % 2
                        or hashlib.sha256(chunk).hexdigest() != expected_manifest[index]
                    ):
                        # Remove corrupted/conflicting staged file so the client's 409 retry
                        # can cleanly replace it instead of hitting a stale-conflict error.
                        segment_path.unlink(missing_ok=True)
                        missing.append(index)
                        continue
                    total_bytes += len(chunk)
                    if total_bytes > self._voice_intake_max_bytes:
                        raise VoiceIntakeCapacityError("durable voice intake storage is full")
                    pieces.append(chunk)
                if missing:
                    raise VoiceSegmentsMissingError(missing)
                stitched = b"".join(pieces)
                stitched_digest = hashlib.sha256(stitched).hexdigest()
                if stitched_sha256 is not None and stitched_digest != stitched_sha256:
                    raise ValueError("stitched audio digest conflicts with staged segments")

                record = self._accept_voice_intake_in_tx(
                    connection,
                    canonical_session_id,
                    turn_id,
                    stitched,
                    VOICE_SEGMENT_RATE,
                    digest=stitched_digest,
                    sample_count=len(stitched) // 2,
                    persona=persona,
                    lease_g=lease_g,
                    capture_mode=capture_mode,
                    segment_sha256s=expected_manifest,
                )
                # Defer deleting staged files until SQLite commits durably.
                _schedule_post_commit_unlink(group_dir)
                return record

    def discard_voice_segments(self, session_id: str, group_id: str) -> bool:
        """Delete staged segments for a cancelled or discarded multi-segment recording."""
        _, group_dir = self._validated_segment_dir(session_id, group_id)
        with self._connect() as connection:
            with _voice_write(connection):
                existed = group_dir.exists()
                if existed:
                    shutil.rmtree(group_dir, ignore_errors=True)
                self._sweep_abandoned_voice_segments()
                return existed

    def record_stream_provenance(
        self, session_id: str, client_turn_id: str, sha256: str, provenance: str
    ) -> bool:
        """Keep a streamed turn's capture records and marks (JSON) on its intake row.

        Only on the row this turn's own session and audio stored, and only once. The
        capture mode the row was accepted with stays.
        """
        with self._connect() as connection, connection:
            cursor = connection.execute(
                "UPDATE voice_intake SET stream_provenance = CASE WHEN stream_provenance IS NULL"
                " THEN ? ELSE json_patch(?, stream_provenance) END WHERE client_turn_id = ?"
                " AND session_id = ? AND sha256 = ? AND json_type(stream_provenance, '$.version') IS NULL",
                (provenance, provenance, client_turn_id, session_id, sha256),
            )
        return cursor.rowcount > 0

    def voice_stream_provenance(self, client_turn_id: str) -> str | None:
        """The capture records and timeline marks a streamed turn was stored with (JSON)."""
        with self._connect() as connection:
            row = connection.execute(
                "SELECT stream_provenance FROM voice_intake WHERE client_turn_id = ?",
                (client_turn_id,),
            ).fetchone()
        return None if row is None else cast(str | None, row["stream_provenance"])

    def voice_intake(
        self, client_turn_id: str, *, include_pcm: bool = True
    ) -> VoiceIntakeRecord | None:
        """Return one durable audio intake row by client identity."""
        columns = (
            "*"
            if include_pcm
            else """
            client_turn_id, session_id, session_ordinal, NULL AS pcm,
            sample_rate, sample_count, sha256, state, attempts, created_at,
            synthesis_attempts, updated_at, outcome, claim_token, claim_expires_at,
            assistant_turn_id, revision, stream_provenance
        """
        )
        with self._connect() as connection:
            row = connection.execute(
                f"SELECT {columns} FROM voice_intake WHERE client_turn_id = ?",  # noqa: S608 - fixed projection
                (client_turn_id,),
            ).fetchone()
        return None if row is None else _voice_intake_record(row)

    @_traced_storage("memory", "claim_voice_intake")
    def claim_pending_voice_intakes(
        self,
        session_id: str,
        *,
        claimant: str,
        limit: int = 100,
        max_bytes: int = 32 * 1024 * 1024,
        lease_seconds: float | None = None,
        excluding: Collection[str] = (),
        capture_generation: bool = False,
        allow_behind_claims: Mapping[str, str] | None = None,
        same_message: bool = False,
    ) -> list[VoiceIntakeRecord]:
        """Fence and return pending rows for one session in ordinal order; none of the
        turns `excluding` names (the claimant still holds work under an older claim of
        it), which then holds back what follows it in the session. A recognized turn
        still unanswered under a live claim `allow_behind_claims` names for it (turn to
        claim: the caller's open request holds it) holds nothing back: what follows
        joins that request's reply. With `same_message`, only a further part of its
        hands-free message does."""
        if not claimant:
            raise ValueError("claimant must not be empty")
        if not 1 <= limit <= 1000:
            raise ValueError("limit must be between 1 and 1000")
        if max_bytes <= 0:
            raise ValueError("max_bytes must be positive")
        lease_seconds = _claim_lease(lease_seconds)
        if lease_seconds < 0:
            raise ValueError("lease_seconds must not be negative")
        claimed: list[VoiceIntakeRecord] = []
        claimed_bytes = 0
        held_back, held_back_ids = _none_of("candidate.client_turn_id", excluding)
        departure = current_departure_claim()
        with self._promoted_commits() as promoted, self._connect() as connection:
            account_id = self._account_id_for_active_streams(connection, session_id=session_id)
            with _voice_write(connection):
                now = time.time()
                _settle_voice_recovery(
                    connection,
                    now,
                    session=session_id,
                    data_dir=self.data_dir,
                    queue_display=True,
                    account_id=account_id,
                    promoted=promoted,
                )
                within, within_ids = _within_departure("candidate.client_turn_id", departure)
                permitted, epochs = _within_recovery_job("candidate")
                behind, behind_params = _behind_own_claims(
                    allow_behind_claims, claimant=claimant, now=now, same_message=same_message,
                )
                rows = connection.execute(
                    f"""
                    SELECT candidate.client_turn_id, length(candidate.pcm) AS byte_count
                    FROM voice_intake AS candidate
                    WHERE candidate.session_id = ?
                      AND candidate.state = 'pending_transcription'
                      AND {_placement_cutoff("candidate.")} > ?
                      AND {held_back}
                      AND {within}
                      AND ({permitted})
                      AND NOT EXISTS (
                          SELECT 1 FROM voice_intake AS earlier
                          WHERE earlier.session_id = candidate.session_id
                            AND earlier.session_ordinal < candidate.session_ordinal
                            AND ({_ordinal_blocker("earlier.")})
                            AND NOT COALESCE(({behind}), 0)
                      )
                    ORDER BY candidate.session_ordinal ASC
                    LIMIT ?
                    """,  # noqa: S608 - placeholders match the excluded turn ids
                    (
                        session_id, now, *held_back_ids, *within_ids, *epochs,
                        *behind_params, limit,
                    ),
                ).fetchall()
                generation = owner_generation(connection) if rows and capture_generation else None
                for row in rows:
                    turn_id = cast(str, row["client_turn_id"])
                    byte_count = cast(int, row["byte_count"])
                    if claimed and claimed_bytes + byte_count > max_bytes:
                        break
                    if departure is not None and not departure.reserve((turn_id,)):
                        break
                    claim_token = f"{claimant}:{uuid.uuid4().hex}"
                    cursor = connection.execute(
                        """
                        UPDATE voice_intake
                        SET state = 'transcribing', claim_token = ?,
                            claim_expires_at = ?, attempts = attempts + 1,
                            updated_at = ?, recovery_phase = 'claimed',
                            recovery_placement_paused_at = NULL,
                            recovery_seq = 0, recovery_observed_at = NULL, recovery_due = ?
                        WHERE client_turn_id = ?
                          AND state = 'pending_transcription'
                          AND claim_token IS NULL AND attempts < ?
                        """,
                        (
                            claim_token,
                            now + lease_seconds,
                            _utc_now(),
                            now + lease_seconds,
                            turn_id,
                            VOICE_RECOVERY_ATTEMPTS,
                        ),
                    )
                    if cursor.rowcount != 1:
                        continue
                    claimed_row = connection.execute(
                        "SELECT * FROM voice_intake WHERE client_turn_id = ?",
                        (turn_id,),
                    ).fetchone()
                    assert claimed_row is not None
                    claimed.append(_voice_intake_record(claimed_row, generation))
                    claimed_bytes += byte_count
        return claimed

    def hands_free_message_goes_on(
        self,
        session_id: str,
        turn_ids: Collection[str],
        *,
        claimant: str,
        pause_s: float,
    ) -> bool:
        """Whether more of the hands-free message `turn_ids` are parts of is still to be
        answered with them by `claimant`: its next part is stored, or the newest of them
        was stored less than `pause_s` ago and nothing after it. False for any other
        recording, and once `claimant` may claim no more here."""
        departure = current_departure_claim()
        within, within_ids = _within_departure("candidate.client_turn_id", departure)
        permitted, epochs = _within_recovery_job("candidate")
        with self._connect() as connection:
            newest = connection.execute(
                f"""
                SELECT session_ordinal, created_at FROM voice_intake AS newest
                WHERE newest.session_id = ? AND ({_hands_free("newest")})
                  AND newest.client_turn_id IN (SELECT value FROM json_each(?))
                ORDER BY newest.session_ordinal DESC LIMIT 1
                """,  # noqa: S608 - fixed predicate, values bound
                (session_id, json.dumps(tuple(turn_ids))),
            ).fetchone()
            if newest is None:
                return False
            following = connection.execute(
                f"""
                SELECT candidate.claim_token,
                       ({within}) AND ({permitted}) AS claimable,
                       ({_same_message("newest", "candidate")}) AS same_message
                FROM voice_intake AS candidate
                JOIN voice_intake AS newest
                  ON newest.session_id = candidate.session_id AND newest.session_ordinal = ?
                WHERE candidate.session_id = ? AND candidate.session_ordinal > ?
                  AND ({_ordinal_blocker("candidate.")})
                ORDER BY candidate.session_ordinal LIMIT 1
                """,  # noqa: S608 - fixed predicates, values bound
                (
                    *within_ids, *epochs, newest["session_ordinal"], session_id,
                    newest["session_ordinal"],
                ),
            ).fetchone()
            if following is not None:
                claim = cast(str | None, following["claim_token"])
                return bool(following["same_message"]) and (
                    bool(following["claimable"]) if claim is None else claim.startswith(f"{claimant}:")
                )
            stored_at = datetime.fromisoformat(cast(str, newest["created_at"])).timestamp()
            if time.time() - stored_at >= pause_s:
                return False
            return connection.execute(
                f"""
                SELECT 1 FROM voice_intake AS candidate
                WHERE candidate.session_id = ? AND candidate.session_ordinal = ? AND ({permitted})
                """,  # noqa: S608 - fixed predicate, values bound
                (session_id, newest["session_ordinal"], *epochs),
            ).fetchone() is not None

    def claim_voice_intake(
        self,
        client_turn_id: str,
        *,
        claimant: str,
        lease_seconds: float | None = None,
    ) -> VoiceIntakeRecord | None:
        """Fence one pending intake row for a processing connection."""
        if not claimant:
            raise ValueError("claimant must not be empty")
        lease_seconds = _claim_lease(lease_seconds)
        if lease_seconds < 0:
            raise ValueError("lease_seconds must not be negative")
        claim_token = f"{claimant}:{uuid.uuid4().hex}"
        promoted: list[PromotedStream] = []
        claimed_record: VoiceIntakeRecord | None = None
        with self._connect() as connection:
            account_id = self._account_id_for_active_streams(connection)
            with _voice_write(connection):
                now = time.time()
                _settle_voice_recovery(
                    connection,
                    now,
                    turn=client_turn_id,
                    data_dir=self.data_dir,
                    queue_display=True,
                    account_id=account_id,
                    promoted=promoted,
                )
                cursor = connection.execute(
                    f"""
                    UPDATE voice_intake
                    SET state = 'transcribing', claim_token = ?,
                        claim_expires_at = ?, attempts = attempts + 1,
                        updated_at = ?, recovery_phase = 'claimed',
                        recovery_placement_paused_at = NULL,
                        recovery_seq = 0, recovery_observed_at = NULL, recovery_due = ?
                    WHERE client_turn_id = ?
                      AND state = 'pending_transcription'
                      AND claim_token IS NULL AND attempts < ?
                      AND {_placement_cutoff()} > ?
                      AND NOT EXISTS (
                          SELECT 1 FROM voice_intake AS earlier
                          WHERE earlier.session_id = voice_intake.session_id
                            AND earlier.session_ordinal < voice_intake.session_ordinal
                            AND ({_ordinal_blocker("earlier.")})
                      )
                    """,
                    (
                        claim_token,
                        now + lease_seconds,
                        _utc_now(),
                        now + lease_seconds,
                        client_turn_id,
                        VOICE_RECOVERY_ATTEMPTS,
                        now,
                    ),
                )
                if cursor.rowcount == 1:
                    row = connection.execute(
                        "SELECT * FROM voice_intake WHERE client_turn_id = ?",
                        (client_turn_id,),
                    ).fetchone()
                    assert row is not None
                    claimed_record = _voice_intake_record(row)
        self._dispatch_promoted_commits(promoted)
        return claimed_record

    @_traced_storage("memory", "recover_voice_intakes")
    def recover_voice_intakes(
        self,
        *,
        exclude_sessions: Collection[str] = (),
    ) -> int:
        """Return work left in progress by a stopped process to pending.

        When `exclude_sessions` is provided, BOTH SQL passes skip rows belonging
        to those sessions so an overlapping draining boot keeps exclusive ownership.
        """
        excluded_sql, excluded_params = _none_of("intake.session_id", exclude_sessions)
        promoted: list[PromotedStream] = []
        with self._connect() as connection:
            account_id = self._account_id_for_active_streams(connection)
            with _voice_write(connection):
                published = connection.execute(
                    f"""
                    SELECT DISTINCT intake.assistant_turn_id AS turn
                    FROM voice_intake AS intake
                    JOIN turns AS reply ON reply.id = intake.assistant_turn_id
                    WHERE intake.state = 'transcribed' AND reply.audio_path IS NOT NULL
                      AND {excluded_sql}
                    """,  # noqa: S608 - fixed SQL predicate with bound session exclusions
                    excluded_params,
                ).fetchall()
                # A legacy split: completed as the online repair completes it.
                completed = sum(
                    len(
                        _complete_published_reply(
                            connection, cast(int, row["turn"]), _ANY_CLAIM
                        )
                    )
                    for row in published
                )
                settled = completed + _settle_voice_recovery(
                    connection,
                    time.time(),
                    expired_only=True,
                    exclude_sessions=exclude_sessions,
                    data_dir=self.data_dir,
                    queue_display=True,
                    account_id=account_id,
                    promoted=promoted,
                )
        self._dispatch_promoted_commits(promoted)
        self._maybe_drain_assistant_commit_outbox()
        return settled

    def release_expired_voice_intake_claims(self) -> int:
        """Fence unfinished claims whose bounded processing lease expired."""
        promoted: list[PromotedStream] = []
        with self._connect() as connection:
            account_id = self._account_id_for_active_streams(connection)
            with _voice_write(connection):
                settled = _settle_voice_recovery(
                    connection,
                    time.time(),
                    expired_only=True,
                    data_dir=self.data_dir,
                    queue_display=True,
                    account_id=account_id,
                    promoted=promoted,
                )
        self._dispatch_promoted_commits(promoted)
        return settled

    def fenced_headless_work(self, claimant: str) -> str | None:
        """Return an involuntarily lost token for this exact recovery-slot generation."""
        # Semicolon immediately follows colon in the index's binary ordering.
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT recovery_fenced_headless_token FROM voice_intake
                WHERE recovery_fenced_headless_token >= ? AND recovery_fenced_headless_token < ?
                LIMIT 1
                """,
                (f"{claimant}:", f"{claimant};"),
            ).fetchone()
        return None if row is None else cast(str, row[0])

    def claim_pending_voice_replies(
        self,
        session_id: str,
        *,
        claimant: str,
        lease_seconds: float | None = None,
        excluding: Collection[str] = (),
    ) -> list[VoiceReplyRecovery]:
        """Claim the earliest committed voice reply that still lacks audio; none that
        answers a turn `excluding` names (as `claim_pending_voice_intakes`)."""
        if not claimant:
            raise ValueError("claimant must not be empty")
        lease_seconds = _claim_lease(lease_seconds)
        if lease_seconds < 0:
            raise ValueError("lease_seconds must not be negative")
        held_back, held_back_ids = _none_of("held.client_turn_id", excluding)
        departure = current_departure_claim()
        with self._promoted_commits() as promoted, self._connect() as connection:
            account_id = self._account_id_for_active_streams(connection, session_id=session_id)
            with _voice_write(connection):
                now = time.time()
                _settle_voice_recovery(
                    connection,
                    now,
                    session=session_id,
                    data_dir=self.data_dir,
                    queue_display=True,
                    account_id=account_id,
                    promoted=promoted,
                )
                within, within_ids = _within_departure("held.client_turn_id", departure)
                permitted, epochs = _within_recovery_job("intake", include_reply=True)
                row = connection.execute(
                    f"""
                    SELECT reply.id, reply.session_id, reply.language, reply.text
                    FROM turns AS reply
                    JOIN voice_intake AS intake
                      ON intake.assistant_turn_id = reply.id
                    WHERE intake.session_id = ?
                      AND intake.state = 'transcribed'
                      AND intake.claim_token IS NULL
                      AND (intake.claim_expires_at IS NULL
                           OR intake.claim_expires_at <= ?)
                      AND reply.modality = 'voice'
                      AND reply.audio_path IS NULL
                      AND NOT ({_MEMBER_BUDGET_SPENT})
                      AND ({permitted})
                      AND NOT EXISTS (
                          SELECT 1 FROM voice_intake AS held
                          WHERE held.assistant_turn_id = reply.id
                            AND (NOT ({held_back})
                                 OR (held.state = 'transcribed' AND NOT ({within})))
                      )
                      AND NOT EXISTS (
                          SELECT 1 FROM voice_intake AS sibling
                          WHERE sibling.assistant_turn_id = reply.id
                            AND sibling.state = 'transcribed'
                            AND (sibling.claim_token IS NOT NULL OR sibling.claim_expires_at > ?)
                      )
                    ORDER BY intake.session_ordinal ASC
                    LIMIT 1
                    """,  # noqa: S608 - placeholders match the excluded turn ids
                    (session_id, now, *epochs, *held_back_ids, *within_ids, now),
                ).fetchone()
                if row is None:
                    return []
                assistant_turn_id = cast(int, row["id"])
                budget = _reply_budget(connection, assistant_turn_id)
                intake_rows = connection.execute(
                    """
                    SELECT client_turn_id
                    FROM voice_intake
                    WHERE assistant_turn_id = ? AND state = 'transcribed'
                      AND claim_token IS NULL
                    ORDER BY session_ordinal ASC
                    """,
                    (assistant_turn_id,),
                ).fetchall()
                if not intake_rows:
                    return []
                claim_token = f"{claimant}:{uuid.uuid4().hex}"
                turn_ids = tuple(
                    cast(str, item["client_turn_id"]) for item in intake_rows
                )
                recovery = VoiceReplyRecovery(
                    assistant_turn_id=assistant_turn_id,
                    session_id=cast(str, row["session_id"]),
                    client_turn_ids=turn_ids,
                    claim_token=claim_token,
                    synthesis_attempts=budget.started,
                    language=cast(str, row["language"]),
                    text=_visible_answer(row["text"], row["language"]),
                )
                if departure is not None and not departure.reserve_voice(recovery.generation, lease_until=now + lease_seconds):
                    return []
                placeholders = ", ".join("?" for _ in turn_ids)
                claimed = connection.execute(
                    f"""
                    UPDATE voice_intake
                    SET claim_token = ?, claim_expires_at = ?,
                        updated_at = ?, recovery_phase = 'claimed',
                        recovery_seq = 0, recovery_observed_at = NULL, recovery_due = ?,
                        synthesis_attempts = ?, recovery_voice_claims = ?
                    WHERE client_turn_id IN ({placeholders})
                      AND state = 'transcribed' AND claim_token IS NULL
                    """,  # noqa: S608 - placeholders match the selected ids
                    (
                        claim_token,
                        now + lease_seconds,
                        _utc_now(),
                        now + lease_seconds,
                        budget.started,
                        max(budget.claimed, budget.started) + 1,
                        *turn_ids,
                    ),
                )
                if claimed.rowcount != len(turn_ids):
                    promoted.clear()
                    connection.rollback()
                    return []
        if departure is not None:
            departure.commit_voice(recovery.generation)
        return [recovery]

    def voice_reply_claim_is_current(self, recovery: VoiceReplyRecovery) -> bool:
        """Verify the exact still-owed bound set when a claim returns for dispatch."""
        with self._connect() as connection:
            rows = connection.execute(
                f"""
                SELECT client_turn_id, claim_token = ? AND {_CLAIM_UNTIL} > ? AS owned
                FROM voice_intake
                WHERE session_id = ? AND assistant_turn_id = ? AND state = 'transcribed'
                """,
                (recovery.claim_token, time.time(), recovery.session_id, recovery.assistant_turn_id),
            ).fetchall()
        return bool(rows) and all(row["owned"] for row in rows) and (
            {row["client_turn_id"] for row in rows} == set(recovery.client_turn_ids)
        )

    def expire_voice_reply_recovery(
        self,
        assistant_turn_id: int,
        *,
        claim_token: str,
        permanent: bool,
        retry_delay: float,
        count_unstarted: int | None = None,
    ) -> bool:
        """Release a synthesis generation or report permanent audio failure.

        `count_unstarted` is the count an attempt that never started was
        dispatched at: that attempt is spent, so the count is made at least one
        more under the same claim fence, and a start that raced it counts once.
        """
        if retry_delay < 0:
            raise ValueError("retry_delay must not be negative")
        with self._connect() as connection:
            with _voice_write(connection):
                now = time.time()
                if not _owns_unfinished_reply(connection, assistant_turn_id, claim_token, now):
                    return False
                budget = _reply_budget(connection, assistant_turn_id)
                started = budget.started if count_unstarted is None else max(budget.started, count_unstarted + 1)
                cursor = connection.execute(
                    f"""
                    UPDATE voice_intake
                    SET state = CASE WHEN ? THEN 'failed' ELSE state END,
                        outcome = CASE WHEN ? THEN 'failed' ELSE outcome END,
                        claim_token = NULL,
                        claim_expires_at = CASE WHEN ? THEN NULL ELSE ? END,
                        recovery_phase = CASE WHEN ? THEN 'terminal' ELSE 'placement' END,
                        recovery_due = CASE WHEN ? THEN NULL ELSE ? END,
                        revision = CASE WHEN ? THEN revision + 1 ELSE revision END,
                        synthesis_attempts = ?, recovery_voice_claims = ?,
                        updated_at = ?
                    WHERE assistant_turn_id = ?
                      AND state = 'transcribed'
                      AND claim_token = ?
                      AND {_CLAIM_UNTIL} > ?
                      AND EXISTS (
                          SELECT 1 FROM turns
                          WHERE turns.id = voice_intake.assistant_turn_id
                            AND turns.audio_path IS NULL
                      )
                    """,
                    (
                        permanent,
                        permanent,
                        permanent,
                        now + retry_delay,
                        permanent,
                        permanent,
                        now + retry_delay + _recovery_placement_s(),
                        permanent,
                        started,
                        max(budget.claimed, started),
                        _utc_now(),
                        assistant_turn_id,
                        claim_token,
                        now,
                    ),
                )
        return cursor.rowcount > 0

    def settle_barge_in_voice_reply(
        self, session_id: str, assistant_turn_id: int, *, claim_token: str
    ) -> bool:
        """Settle as words a voice reply the owner talked over, under its live claim.

        The one exception to C3 Part 6: what the owner did not hear is never voiced
        again over what they say next. Its intakes complete and it is recorded
        published, with no voice; its stored words are untouched. False, changing
        nothing, when `claim_token` does not hold every intake it still owes or its
        voice is already stored.
        """
        with self._connect() as connection:
            with _voice_write(connection):
                now = time.time()
                reply = connection.execute(
                    """
                    SELECT 1 FROM turns
                    WHERE id = ? AND session_id = ? AND role = 'assistant'
                      AND modality = 'voice' AND audio_path IS NULL
                    """,
                    (assistant_turn_id, session_id),
                ).fetchone()
                if reply is None or not _owns_unfinished_reply(
                    connection, assistant_turn_id, claim_token, now
                ):
                    return False
                return bool(
                    _complete_published_reply(
                        connection, assistant_turn_id, _UNDER_THE_CLAIM,
                        claim_token=claim_token, now=now,
                    )
                )

    def begin_voice_reply_synthesis(
        self, assistant_turn_id: int, *, claim_token: str
    ) -> int | None:
        """Count a synthesis only when its fenced execution starts."""
        with self._connect() as connection:
            with _voice_write(connection):
                now = time.time()
                budget = _reply_budget(connection, assistant_turn_id)
                if budget.started >= VOICE_SYNTHESIS_ATTEMPTS or not _owns_unfinished_reply(
                    connection, assistant_turn_id, claim_token, now,
                ):
                    return None
                started = budget.started + 1
                cursor = connection.execute(
                    f"""
                    UPDATE voice_intake
                    SET synthesis_attempts = ?, recovery_voice_claims = ?,
                        updated_at = ?
                    WHERE assistant_turn_id = ?
                      AND state = 'transcribed'
                      AND claim_token = ?
                      AND {_CLAIM_UNTIL} > ?
                      AND EXISTS (
                          SELECT 1 FROM turns
                          WHERE turns.id = voice_intake.assistant_turn_id
                            AND turns.modality = 'voice'
                            AND turns.audio_path IS NULL
                      )
                    """,
                    (started, max(started, budget.claimed), _utc_now(), assistant_turn_id, claim_token, now),
                )
                return started if cursor.rowcount else None

    def claim_recognized_voice_intakes(
        self,
        session_id: str,
        *,
        claimant: str,
        lease_seconds: float | None = None,
        excluding: Collection[str] = (),
        allow_behind_claims: Mapping[str, str] | None = None,
        same_message: bool = False,
    ) -> list[VoiceIntakeRecord]:
        """Claim canonical recognition whose reply text has not been committed; none of
        the turns `excluding` names, and behind which claims (as
        `claim_pending_voice_intakes`)."""
        if not claimant:
            raise ValueError("claimant must not be empty")
        lease_seconds = _claim_lease(lease_seconds)
        if lease_seconds < 0:
            raise ValueError("lease_seconds must not be negative")
        held_back, held_back_ids = _none_of("candidate.client_turn_id", excluding)
        departure = current_departure_claim()
        with self._promoted_commits() as promoted, self._connect() as connection:
            account_id = self._account_id_for_active_streams(connection, session_id=session_id)
            with _voice_write(connection):
                now = time.time()
                _settle_voice_recovery(
                    connection,
                    now,
                    session=session_id,
                    data_dir=self.data_dir,
                    queue_display=True,
                    account_id=account_id,
                    promoted=promoted,
                )
                within, within_ids = _within_departure("candidate.client_turn_id", departure)
                permitted, epochs = _within_recovery_job("candidate")
                behind, behind_params = _behind_own_claims(
                    allow_behind_claims, claimant=claimant, now=now, same_message=same_message,
                )
                row = connection.execute(
                    f"""
                    SELECT client_turn_id
                    FROM voice_intake AS candidate
                    WHERE candidate.session_id = ?
                      AND candidate.state = 'transcribed'
                      AND candidate.assistant_turn_id IS NULL
                      AND candidate.claim_token IS NULL
                      AND {_placement_cutoff("candidate.")} > ?
                      AND (candidate.claim_expires_at IS NULL
                           OR candidate.claim_expires_at <= ?)
                      AND {held_back}
                      AND {within}
                      AND ({permitted})
                      AND NOT ({_active_stream_covers_intake("candidate")})
                      AND NOT EXISTS (
                          SELECT 1 FROM voice_intake AS earlier
                          WHERE earlier.session_id = candidate.session_id
                            AND earlier.session_ordinal < candidate.session_ordinal
                            AND ({_ordinal_blocker("earlier.")})
                            AND NOT COALESCE(({behind}), 0)
                      )
                    ORDER BY candidate.session_ordinal ASC
                    LIMIT 1
                    """,  # noqa: S608 - placeholders match the excluded turn ids
                    (
                        session_id, now, now, *held_back_ids, *within_ids, *epochs,
                        *behind_params,
                    ),
                ).fetchone()
                if row is None:
                    claimed_result: list[VoiceIntakeRecord] = []
                else:
                    turn_id = cast(str, row["client_turn_id"])
                    if departure is not None and not departure.reserve((turn_id,)):
                        claimed_result = []
                    else:
                        claim_token = f"{claimant}:{uuid.uuid4().hex}"
                        claimed = connection.execute(
                            """
                            UPDATE voice_intake
                            SET claim_token = ?, claim_expires_at = ?,
                                attempts = attempts + 1, updated_at = ?,
                                recovery_placement_paused_at = NULL,
                                recovery_phase = 'claimed', recovery_seq = 0,
                                recovery_observed_at = NULL, recovery_due = ?
                            WHERE client_turn_id = ? AND state = 'transcribed'
                              AND assistant_turn_id IS NULL AND claim_token IS NULL
                              AND attempts < ?
                            """,
                            (
                                claim_token,
                                now + lease_seconds,
                                _utc_now(),
                                now + lease_seconds,
                                turn_id,
                                VOICE_RECOVERY_ATTEMPTS,
                            ),
                        )
                        if claimed.rowcount != 1:
                            claimed_result = []
                        else:
                            # A transcript an earlier build stored before it owed observations
                            # owes one now, durably, whatever becomes of this claim.
                            if observation_seal_current(connection, self.data_dir):
                                connection.execute(
                                    "UPDATE turns SET observation_state = 'pending' "
                                    "WHERE role = 'user' AND modality = 'voice' AND client_turn_id = ? "
                                    "AND session_id = ? AND observation_state IS NULL",
                                    (turn_id, session_id),
                                )
                            claimed_row = connection.execute(
                                """
                                SELECT client_turn_id, session_id, session_ordinal, NULL AS pcm,
                                       sample_rate, sample_count, sha256, state, attempts,
                                       synthesis_attempts,
                                       created_at, updated_at, outcome, claim_token,
                                       claim_expires_at, assistant_turn_id, revision,
                                       stream_provenance
                                FROM voice_intake WHERE client_turn_id = ?
                                """,
                                (turn_id,),
                            ).fetchone()
                            assert claimed_row is not None
                            claimed_result = [_voice_intake_record(claimed_row)]
        self._maybe_drain_assistant_commit_outbox(session_id=session_id)
        return claimed_result

    @_traced_storage("memory", "claim_voice_intake")
    def renew_voice_intake_claims(
        self,
        claim_tokens: Sequence[str],
        *,
        lease_seconds: float | None = None,
    ) -> int:
        """Extend the lease of every unfinished intake under these claims, the ones work
        in flight holds, to a whole lease from now, so orphan recovery cannot steal live
        work; the intakes renewed. Every other claim lapses and
        `release_expired_voice_intake_claims` gives it back.

        `now` is read once the write lock is held, so a renewal that waited for it still
        grants a whole lease, and a lease is never shortened (F2).
        """
        lease_seconds = _claim_lease(lease_seconds)
        if lease_seconds <= 0:
            raise ValueError("lease_seconds must be positive")
        if not claim_tokens:
            return 0
        if any(not token for token in claim_tokens):
            raise ValueError("claim tokens must not be empty")
        with self._connect() as connection:
            with _voice_write(connection):
                now = time.time()
                cursor = connection.execute(
                    f"""
                    UPDATE voice_intake
                    SET claim_expires_at = MAX(COALESCE(claim_expires_at, 0), ?),
                        updated_at = ?
                    WHERE claim_token IN ({", ".join("?" for _ in claim_tokens)})
                      AND state IN ('transcribing', 'transcribed')
                      AND {_CLAIM_UNTIL} > ?
                      AND COALESCE(recovery_due, claim_expires_at) > ?
                    """,  # noqa: S608 - placeholders match a bounded token list
                    (now + lease_seconds, _utc_now(), *claim_tokens, now, now),
                )
        return cursor.rowcount

    def live_voice_intake_claims(self, claim_tokens: Sequence[str]) -> frozenset[str]:
        """Return the generations still entitled to finish or file timely receipts."""
        tokens = tuple(dict.fromkeys(claim_tokens))
        if not tokens:
            return frozenset()
        with self._connect() as connection:
            rows = connection.execute(
                f"""
                SELECT DISTINCT claim_token FROM voice_intake
                WHERE claim_token IN ({", ".join("?" for _ in tokens)})
                  AND state IN ('transcribing', 'transcribed')
                  AND {_CLAIM_UNTIL} > ?
                """,  # noqa: S608 - placeholders match a bounded token list
                (*tokens, time.time()),
            ).fetchall()
        return frozenset(cast(str, row["claim_token"]) for row in rows)

    def record_voice_recovery_progress(
        self, observations: Sequence[RecoveryProgress],
    ) -> tuple[RecoveryProgress, ...]:
        """Persist continuous progress and return only the observations accepted."""
        if not observations:
            return ()
        with self._connect() as connection:
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                groups = self._plan_recovery_receipts(connection, observations, time.time())
                if not groups:
                    return ()
                # Later cutoffs first: rollback of an expired suffix never gives up the writer lock.
                for index, group in enumerate(groups):
                    connection.execute(f"SAVEPOINT receipt_{index}")  # noqa: S608 - internal integer
                    for item in group.writes():
                        connection.execute(
                            """
                            UPDATE voice_intake SET recovery_phase = ?, recovery_seq = ?,
                                recovery_due = ?, recovery_observed_at = ?
                            WHERE client_turn_id = ? AND claim_token = ?
                            """,
                            (item.phase, item.sequence, item.deadline, item.observed_at,
                             item.turn_id, item.claim),
                        )
                with write_fence.durable():
                    committed = self._commit_recovery_receipts(connection, groups)
        return tuple(item for _, item in sorted(committed, key=lambda indexed: indexed[0]))

    @staticmethod
    def _plan_recovery_receipts(
        connection: sqlite3.Connection, observations: Sequence[RecoveryProgress], now: float,
    ) -> list[_RecoveryReceiptGroup]:
        """Group admissible observations by verified token, latest cutoff first."""
        groups: dict[str, _RecoveryReceiptGroup] = {}
        staged: dict[tuple[str, str], RecoveryProgress] = {}
        for index, item in enumerate(observations):
            start = item.observed_at if item.bridged_since is None else item.bridged_since
            if not (
                math.isfinite(start) and math.isfinite(item.deadline)
                and start <= item.observed_at <= now < item.deadline
            ):
                continue
            key = (item.turn_id, item.claim)
            prior = staged.get(key)
            if prior is not None and (
                item.sequence <= prior.sequence or item.observed_at <= prior.observed_at
                or start >= prior.deadline
            ):
                continue
            current = connection.execute(
                f"""
                SELECT {_CLAIM_UNTIL} AS settle_by, session_id, assistant_turn_id
                FROM voice_intake
                WHERE client_turn_id = ? AND claim_token = ? AND recovery_seq < ?
                  AND recovery_due > ? AND state IN ('transcribing', 'transcribed')
                  AND (recovery_observed_at IS NULL OR recovery_observed_at < ?)
                """,
                (item.turn_id, item.claim, item.sequence, start, item.observed_at),
            ).fetchone()
            if current is None or (settle_by := cast(float, current[0])) <= now:
                continue
            staged[key] = item
            cutoff = min(settle_by, item.deadline)
            if (group := groups.get(item.claim)) is None:
                group = groups[item.claim] = _RecoveryReceiptGroup(cutoff, [(index, item)], set(), [])
            else:
                group.commit_by = min(group.commit_by, cutoff)
                group.receipts.append((index, item))
            if current["assistant_turn_id"] is not None:
                group.replies.add((cast(str, current["session_id"]), cast(int, current["assistant_turn_id"])))
        complete: list[_RecoveryReceiptGroup] = []
        for token, group in groups.items():
            commit_by = MemoryStore._bound_receipt_commit_by(connection, token, group, now)
            if commit_by is not None:
                group.commit_by = commit_by
                complete.append(group)
        return sorted(complete, key=lambda group: group.commit_by, reverse=True)

    @staticmethod
    def _bound_receipt_commit_by(
        connection: sqlite3.Connection, token: str, group: _RecoveryReceiptGroup, now: float,
    ) -> float | None:
        """Include every unfinished member of a touched reply in its commit fence."""
        if not group.replies:
            return group.commit_by
        pending = {item.turn_id: item for _, item in group.receipts}
        commit_by = group.commit_by
        for session, reply in group.replies:
            rows = connection.execute(
                f"""
                SELECT client_turn_id, claim_token, recovery_phase, recovery_seq,
                       recovery_observed_at, recovery_due, {_CLAIM_UNTIL} AS settle_by
                FROM voice_intake
                WHERE session_id = ? AND state = 'transcribed' AND assistant_turn_id = ?
                """,
                (session, reply),
            )
            members = {cast(str, row["client_turn_id"]): row for row in rows}
            latest = max(
                (pending[turn_id] for turn_id in members if turn_id in pending),
                key=lambda item: item.sequence, default=None,
            )
            if latest is None:
                return None
            epoch = (latest.phase, latest.sequence, latest.observed_at, latest.deadline)
            audio = latest.reply_audio
            inherited_from = (
                _receipt_epoch(members[latest.turn_id])
                if audio is not None and latest.phase == "voice" and audio.assistant_turn_id == reply
                and latest.turn_id in audio.held_members and members.keys() >= set(audio.held_members)
                else None
            )
            for turn_id, row in members.items():
                settle_by = cast(float, row["settle_by"])
                if row["claim_token"] != token or settle_by <= now:
                    return None
                if turn_id not in pending:
                    durable = _receipt_epoch(row)
                    if durable != epoch:
                        # A late join copies the incumbent checkpoint; a missing original member cannot inherit.
                        if audio is None or inherited_from != durable or turn_id in audio.held_members:
                            return None
                        group.inherited.append(replace(latest, turn_id=turn_id))
                commit_by = min(commit_by, settle_by)
        return commit_by

    @staticmethod
    def _commit_recovery_receipts(
        connection: sqlite3.Connection, groups: Sequence[_RecoveryReceiptGroup],
    ) -> list[tuple[int, RecoveryProgress]]:
        """Under both fences, prune expired groups before the atomic SQLite commit."""
        count = len(groups)
        while count:
            now = time.time()
            surviving = count
            while surviving and groups[surviving - 1].commit_by <= now:
                surviving -= 1
            if surviving == count:
                connection.commit()
                return [receipt for group in groups[:count] for receipt in group.receipts]
            if not surviving:
                break
            connection.execute(f"ROLLBACK TO receipt_{surviving}")  # noqa: S608 - internal integer
            count = surviving
        connection.rollback()
        return []

    def begin_voice_recovery_outage(
        self, client_turn_id: str, *, claim_token: str, deadline: float,
    ) -> float | None:
        """Keep the first outage horizon across replacements of the same recording."""
        with self._connect() as connection:
            with _voice_write(connection):
                row = connection.execute(
                    f"""
                    UPDATE voice_intake
                    SET recovery_outage_until = COALESCE(recovery_outage_until, ?)
                    WHERE client_turn_id = ? AND claim_token = ? AND state = 'transcribing'
                      AND {_CLAIM_UNTIL} > ?
                    RETURNING recovery_outage_until
                    """,
                    (deadline, client_turn_id, claim_token, time.time()),
                ).fetchone()
        return None if row is None else cast(float, row[0])

    def session_owes_voice_work(self, session_id: str) -> frozenset[str]:
        """The session's accepted voice work a claimer could take up now, by turn id.

        One question for main's recovery and a recovery job's end alike (C3): what the
        intake scheduler's claims would take now, unclaimed or under a claim that
        expired, and next in its session. Work a living claimant holds, and what waits
        behind it, is that claimant's, not owed a claimer. Empty when none is.
        """
        permitted, epochs = _within_recovery_job("intake", include_reply=True)
        with self._connect() as connection:
            rows = connection.execute(
                f"""
                SELECT intake.client_turn_id FROM voice_intake AS intake
                WHERE intake.session_id = ?
                  AND ({_OWED_VOICE_WORK})
                  AND ({_CLAIMABLE_NOW.replace(":now", "?")})
                  AND ({_NEXT_IN_SESSION})
                  AND ({permitted})
                """,  # noqa: S608 - module constants, values bound
                (session_id, time.time(), *epochs),
            ).fetchall()
        return frozenset(cast(str, row["client_turn_id"]) for row in rows)

    def voice_recovery_placement(self, session_id: str) -> RecoveryPlacement:
        """Main's off-loop read at a placement opportunity."""
        return self.voice_recovery_placements((session_id,)).get(session_id, RecoveryPlacement())

    def voice_recovery_placements(self, sessions: Sequence[str]) -> dict[str, RecoveryPlacement]:
        """Project a sweep page's current work, without PCM or any placement write."""
        if not sessions:
            return {}
        with self._connect() as connection:
            rows = connection.execute(
                f"""
                SELECT intake.session_id, intake.client_turn_id,
                       {_placement_epoch("intake")} AS epoch, intake.recovery_phase = 'retired' AS retired
                FROM voice_intake AS intake
                LEFT JOIN turns AS reply ON reply.id = intake.assistant_turn_id
                WHERE intake.session_id IN (SELECT value FROM json_each(:sessions))
                  AND ({_OWED_VOICE_WORK}) AND ({_CLAIMABLE_NOW}) AND ({_NEXT_IN_SESSION})
                  AND (reply.audio_path IS NOT NULL OR (
                      {_placement_cutoff("intake.")} > :now
                      AND CASE WHEN reply.id IS NULL THEN intake.attempts < :attempts
                               ELSE NOT ({_MEMBER_BUDGET_SPENT}) END
                      AND NOT EXISTS (
                          SELECT 1 FROM voice_intake AS busy
                          WHERE busy.assistant_turn_id = intake.assistant_turn_id
                            AND busy.state = 'transcribed'
                            AND (busy.claim_token IS NOT NULL OR busy.claim_expires_at > :now)
                      )
                  ))
                """,  # noqa: S608 - fixed projections; values bound
                {"sessions": json.dumps(tuple(sessions)), "now": time.time(), "attempts": VOICE_RECOVERY_ATTEMPTS},
            ).fetchall()
        grouped: dict[str, set[RecoveryWork]] = {}
        for row in rows:
            grouped.setdefault(cast(str, row["session_id"]), set()).add(
                RecoveryWork(cast(str, row["client_turn_id"]), cast(str, row["epoch"]), bool(row["retired"])),
            )
        return {session: RecoveryPlacement(frozenset(work)) for session, work in grouped.items()}

    def sessions_owing_voice_work(
        self, accepted_since: datetime, after: str | None, limit: int
    ) -> list[str]:
        """Reconcile stale phases, then page claimable sessions regardless of boot."""
        del accepted_since  # Publication scanning still has its separate boot cursor.
        if not 1 <= limit <= 1000:
            raise ValueError("limit must be between 1 and 1000")
        with self._promoted_commits() as promoted, self._connect() as connection:
            account_id = self._account_id_for_active_streams(connection)
            with _voice_write(connection):
                now = time.time()
                _settle_voice_recovery(
                    connection,
                    now,
                    limit=limit,
                    data_dir=self.data_dir,
                    queue_display=True,
                    account_id=account_id,
                    promoted=promoted,
                )
                rows = connection.execute(
                f"""
                SELECT DISTINCT intake.session_id FROM voice_intake AS intake
                WHERE intake.session_id > :after AND ({_OWED_VOICE_WORK})
                  AND ({_CLAIMABLE_NOW}) AND ({_NEXT_IN_SESSION})
                ORDER BY intake.session_id ASC
                LIMIT :limit
                """,  # noqa: S608 - module constants, values bound
                    {"after": after or "", "now": now, "limit": limit},
                ).fetchall()
        return [cast(str, row["session_id"]) for row in rows]

    def sessions_with_retired_voice_claims(self, sessions: Sequence[str]) -> frozenset[str]:
        """Within a discovery page, identify fenced work that may need a new worker."""
        if not sessions:
            return frozenset()
        with self._connect() as connection:
            rows = connection.execute(
                f"""
                SELECT DISTINCT intake.session_id FROM voice_intake AS intake
                WHERE intake.session_id IN ({', '.join('?' for _ in sessions)})
                  AND intake.recovery_phase = 'retired' AND intake.claim_token IS NULL
                  AND ({_OWED_VOICE_WORK}) AND ({_NEXT_IN_SESSION})
                """,  # noqa: S608 - placeholders match the selected session page
                tuple(sessions),
            ).fetchall()
        return frozenset(cast(str, row[0]) for row in rows)

    def release_voice_intake_claims(self, claimant: str) -> int:
        """Return one stopped pipeline's unfinished claims to pending."""
        return len(self.release_voice_intake_claims_with_ids(claimant))

    def release_voice_intake_claims_with_ids(self, claimant: str) -> tuple[str, ...]:
        """Return the exact intake IDs released by this claimant's transaction."""
        pattern = claimant.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + ":%"
        with self._promoted_commits() as promoted, self._connect() as connection:
            account_id = self._account_id_for_active_streams(connection)
            with _voice_write(connection):
                now = time.time()
                _settle_voice_recovery(
                    connection,
                    now,
                    expired_only=True,
                    claimant_pattern=pattern,
                    data_dir=self.data_dir,
                    queue_display=True,
                    account_id=account_id,
                    promoted=promoted,
                )
                cursor = connection.execute(
                    f"""
                    UPDATE voice_intake AS intake
                    SET state = CASE
                            WHEN state = 'transcribing' THEN 'pending_transcription'
                            ELSE state
                        END,
                        claim_token = NULL,
                        claim_expires_at = NULL,
                        recovery_phase = 'placement', recovery_due = :placement,
                        recovery_placement_paused_at = CASE WHEN NOT ({_NEXT_IN_SESSION}) THEN :now END,
                        updated_at = :updated
                    WHERE claim_token LIKE :pattern ESCAPE '\\'
                      AND state IN ('transcribing', 'transcribed')
                      AND {_CLAIM_UNTIL} > :now
                      AND NOT ({_active_stream_covers_intake("intake")})
                    RETURNING client_turn_id
                    """,
                    {"placement": now + _recovery_placement_s(), "updated": _utc_now(), "pattern": pattern, "now": now},
                )
                return tuple(str(row[0]) for row in cursor)

    @_traced_storage("memory", "claim_voice_intake")
    def release_voice_intake(
        self, client_turn_id: str, *, claim_token: str, uncounted: bool = False
    ) -> bool:
        """Return one claimed, still undecoded intake to pending, under its claim.

        For a decode the inference service failed: the recording is decoded
        again from its durable PCM by whichever claim takes it next. A stale
        claim changes nothing. `uncounted` gives back, in the same write, the
        attempt this claim counted when it was taken: its decode was never handed
        to a model, so nothing was tried.
        """
        with self._connect() as connection:
            with _voice_write(connection):
                now = time.time()
                cursor = connection.execute(
                    f"""
                    UPDATE voice_intake AS intake
                    SET state = 'pending_transcription', claim_token = NULL,
                        claim_expires_at = NULL,
                        recovery_phase = 'placement', recovery_due = :placement,
                        recovery_placement_paused_at = CASE WHEN NOT ({_NEXT_IN_SESSION}) THEN :now END,
                        attempts = MAX(attempts - CASE WHEN :uncounted AND recovery_outage_until > :now
                            THEN 1 ELSE 0 END, 0), updated_at = :updated
                    WHERE client_turn_id = :turn
                      AND state = 'transcribing'
                      AND claim_token = :claim
                      AND {_CLAIM_UNTIL} > :now
                    """,
                    {"placement": now + _recovery_placement_s(), "uncounted": uncounted, "now": now,
                     "updated": _utc_now(), "turn": client_turn_id, "claim": claim_token},
                )
        return cursor.rowcount == 1

    @_traced_storage("memory", "finish_voice_intake")
    def retry_voice_intake(self, client_turn_id: str, *, claim_token: str) -> bool:
        """Release canonical recognition for reply-only recovery."""
        with self._connect() as connection:
            with _voice_write(connection):
                now = time.time()
                cursor = connection.execute(
                    f"""
                    UPDATE voice_intake AS intake
                    SET claim_token = NULL,
                        claim_expires_at = NULL, updated_at = :updated,
                        recovery_phase = 'placement', recovery_due = :placement,
                        recovery_placement_paused_at = CASE WHEN NOT ({_NEXT_IN_SESSION}) THEN :now END
                    WHERE client_turn_id = :turn
                      AND state = 'transcribed'
                      AND assistant_turn_id IS NULL
                      AND claim_token = :claim
                      AND {_CLAIM_UNTIL} > :now
                      AND NOT ({_active_stream_covers_intake("intake")})
                    """,
                    {"placement": now + _recovery_placement_s(), "now": now,
                     "updated": _utc_now(), "turn": client_turn_id, "claim": claim_token},
                )
        return cursor.rowcount == 1

    @_traced_storage("memory", "finish_voice_intake")
    def finish_voice_intake(
        self,
        client_turn_id: str,
        terminal_state: VoiceIntakeTerminalState,
        *,
        claim_token: str,
    ) -> bool:
        """Terminalize a claimed intake once; stale workers change nothing."""
        outcome = terminal_state if terminal_state in {"unheard", "failed"} else None
        permitted_states = (
            ("transcribing",)
            if terminal_state == "unheard"
            else ("transcribing", "transcribed")
        )
        placeholders = ", ".join("?" for _ in permitted_states)
        with self._connect() as connection:
            with _voice_write(connection):
                finished = connection.execute(
                    f"""
                    UPDATE voice_intake
                    SET state = ?, outcome = ?, claim_token = NULL,
                        claim_expires_at = NULL, revision = revision + 1,
                        pcm = CASE WHEN ? = 'failed' THEN pcm ELSE X'' END,
                        recovery_phase = 'terminal', recovery_due = NULL,
                        recovery_placement_paused_at = NULL, updated_at = ?
                    WHERE client_turn_id = ?
                      AND claim_token = ?
                      AND {_CLAIM_UNTIL} > ?
                      AND state IN ({placeholders})
                      AND (assistant_turn_id IS NOT NULL OR NOT ({_active_stream_covers_intake("voice_intake")}))
                    RETURNING session_id, assistant_turn_id
                    """,  # noqa: S608 - placeholders generated from a fixed tuple
                    (
                        terminal_state,
                        outcome,
                        terminal_state,
                        _utc_now(),
                        client_turn_id,
                        claim_token,
                        time.time(),
                        *permitted_states,
                    ),
                ).fetchone()
                if finished is not None and finished["assistant_turn_id"] is None:
                    _resume_ordinal_head(connection, cast(str, finished["session_id"]), client_turn_id)
        return finished is not None

    def retry_failed_voice_intake(
        self, session_id: str, client_turn_id: str, *, revision: int,
    ) -> Literal["queued", "already_queued", "missing", "conflict"]:
        """Idempotently requeue retained input, without rebinding an existing answer."""
        with self._connect() as connection:
            with _voice_write(connection):
                row = connection.execute(
                    """
                    SELECT state, revision, assistant_turn_id, length(pcm) AS bytes
                    FROM voice_intake WHERE session_id = ? AND client_turn_id = ?
                    """,
                    (session_id, client_turn_id),
                ).fetchone()
                if row is None:
                    return "missing"
                if row["state"] in {"pending_transcription", "transcribing", "transcribed"}:
                    return "already_queued"
                if row["state"] != "failed" or row["revision"] != revision or not row["bytes"]:
                    return "conflict"
                reply = cast(int | None, row["assistant_turn_id"])
                if reply is not None:
                    answer = connection.execute("SELECT audio_path FROM turns WHERE id = ?", (reply,)).fetchone()
                    if answer is not None and answer["audio_path"] is None:
                        if connection.execute(
                            """SELECT 1 FROM voice_intake
                               WHERE assistant_turn_id = ? AND state = 'transcribed' LIMIT 1""",
                            (reply,),
                        ).fetchone() is not None:
                            return "already_queued"
                        # Failed history is evidence of this budget until an authorized owner resets it.
                        connection.execute(
                            """UPDATE voice_intake SET synthesis_attempts = 0, recovery_voice_claims = 0
                               WHERE assistant_turn_id = ?""",
                            (reply,),
                        )
                now = time.time()
                previous_head = (
                    connection.execute(_ORDINAL_HEAD, {"session": session_id}).fetchone()
                    if reply is None else None
                )
                connection.execute(
                    """
                    UPDATE voice_intake
                    SET state = CASE WHEN assistant_turn_id IS NOT NULL OR EXISTS (
                            SELECT 1 FROM turns
                            WHERE role = 'user' AND session_id = voice_intake.session_id
                              AND client_turn_id = voice_intake.client_turn_id
                        ) THEN 'transcribed' ELSE 'pending_transcription' END,
                        outcome = NULL, attempts = CASE WHEN assistant_turn_id IS NULL THEN 0 ELSE attempts END,
                        recovery_seq = 0, recovery_observed_at = NULL,
                        recovery_phase = 'admission', recovery_due = NULL,
                        recovery_admit_until = ?, recovery_outage_until = NULL,
                        recovery_placement_paused_at = NULL,
                        claim_token = NULL, claim_expires_at = NULL,
                        revision = revision + 1, updated_at = ?
                    WHERE session_id = ? AND state = 'failed' AND length(pcm) > 0
                      AND (client_turn_id = ? OR assistant_turn_id = ?)
                    """,
                    (now + _recovery_placement_s(), _utc_now(), session_id, client_turn_id, reply),
                )
                if reply is None:
                    _pause_ordinal_placement(connection, now, turn=client_turn_id)
                    if previous_head is not None:
                        _pause_ordinal_placement(connection, now, turn=cast(str, previous_head[0]))
                return "queued"

    @_traced_storage("memory", "commit_voice_reply")
    def commit_voice_reply(
        self,
        session_id: str,
        client_turn_ids: list[str],
        claim_tokens: dict[str, str],
        modality: str,
        language: str,
        text: str,
        *,
        covered_turn_ids: Sequence[int] = (),
        reap_queue_display: bool | Callable[[], bool] = True,
    ) -> VoiceReplyWriteResult:
        """Answer one claimed reply boundary: the stored user turn of its newest intake,
        through the one operation that answers a user turn (`_answer_user_turn`).

        A replay of the boundary, or a recovery holding its claims, gets the stored answer
        back, `won`; a boundary whose turn another path answered first is `lost` to that
        answer, its claims ended as answered by it.

        Raises:
            ValueError: If the boundary or its claims are malformed, or the modality is
                invalid.
            StaleVoiceIntakeClaimError: If an intake is gone, or a claim is no longer
                current while the turn is unanswered or holds this boundary's own reply.
        """
        if not client_turn_ids or len(set(client_turn_ids)) != len(client_turn_ids):
            raise ValueError("client_turn_ids must be a non-empty unique list")
        _validate_turn("assistant", modality, 16_000)
        if set(claim_tokens) != set(client_turn_ids):
            raise ValueError("every reply intake requires one claim token")
        with self._promoted_commits() as promoted, self._connect() as connection:
            account_id = self._account_id_for_active_streams(connection, session_id=session_id)
            with _voice_write(connection):
                _reap_dead_reply_streams(
                    connection,
                    self.data_dir,
                    session_id=session_id,
                    queue_display=reap_queue_display,
                    account_id=account_id,
                    promoted=promoted,
                )
                if _answers_ahead_of_an_earlier_turn(connection, client_turn_ids):
                    raise VoiceReplyOutOfOrderError(
                        "an earlier recognized voice turn is still unanswered"
                    )
                return _answer_user_turn(
                    connection,
                    session_id,
                    answers_turn_id=None,
                    claim_tokens={turn: claim_tokens[turn] for turn in client_turn_ids},
                    answer=_NewAnswer(modality, language, text),
                    covered_turn_ids=covered_turn_ids,
                    data_dir=self.data_dir,
                    queue_display_on_reap=reap_queue_display,
                    account_id=account_id,
                    promoted=promoted,
                )

    @_traced_storage("memory", "add_turn")
    def commit_answer(
        self,
        session_id: str,
        answers_turn_id: int,
        modality: str,
        language: str,
        text: str,
        *,
        claims: Mapping[str, str] | None = None,
        covered_turn_ids: Sequence[int] = (),
        reconnect_token: str | None = None,
        expected_generation: str | None = None,
        reap_queue_display: bool | Callable[[], bool] = True,
    ) -> VoiceReplyWriteResult:
        """Answer one stored user turn by whichever path wrote the reply (a typed turn,
        `/api/turn`, the acceptance agent, a return's courtesy), through the one
        operation that answers a user turn (`_answer_user_turn`).

        `claims` names claimed boundary intakes the reply answers too (a voice boundary
        whose own request it superseded), in boundary order. A turn answered first by
        another path makes this write `lost`, its words stored nowhere.

        Raises:
            ValueError: If `answers_turn_id` is not a user turn of `session_id`, or the
                modality is invalid.
            StaleVoiceIntakeClaimError: If a named intake is gone, or its claim is no
                longer current while the turn is unanswered.
        """
        _validate_turn("assistant", modality, 16_000)
        with self._promoted_commits() as promoted, self._connect() as connection:
            account_id = self._account_id_for_active_streams(connection, session_id=session_id)
            with _voice_write(connection):
                if expected_generation is not None and owner_generation(connection) != expected_generation:
                    raise StaleTranscriptGenerationError("Transcript changed before the write")
                target = connection.execute(
                    "SELECT role, session_id FROM turns WHERE id = ?",
                    (answers_turn_id,),
                ).fetchone()
                if (
                    target is None
                    or target["role"] != "user"
                    or target["session_id"] != session_id
                ):
                    raise ValueError(
                        "answers_turn_id must name a user turn of the session"
                    )
                if reconnect_token is not None:
                    _consume_reconnect_attempt(connection, answers_turn_id, reconnect_token)
                return _answer_user_turn(
                    connection,
                    session_id,
                    answers_turn_id=answers_turn_id,
                    claim_tokens=dict(claims or {}),
                    answer=_NewAnswer(modality, language, text),
                    covered_turn_ids=covered_turn_ids,
                    data_dir=self.data_dir,
                    queue_display_on_reap=reap_queue_display,
                    account_id=account_id,
                    promoted=promoted,
                )

    @_traced_storage("memory", "claim_voice_intake")
    def hand_over_voice_intake_claims(
        self, claims: Mapping[str, str], *, to_claim: str
    ) -> tuple[str, ...]:
        """Hand these recognized, unanswered intakes' claims over to `to_claim`, in one
        transaction: a reply boundary that replaced an unfinished one answers both under
        one claim, its own. Each is taken only while still held, live, under the claim
        named for it; it then lives as long as `to_claim` does. The intakes taken; one
        not taken (expired, or taken by another) keeps its own claim.

        Raises:
            ValueError: If `to_claim` holds no recognized intake still unanswered and
                live, here in this transaction: it answers nothing the handed claims
                could join.
        """
        if not claims:
            return ()
        with self._promoted_commits() as promoted, self._connect() as connection:
            account_id = self._account_id_for_active_streams(connection)
            with _voice_write(connection):
                now = time.time()
                if connection.execute("SELECT 1 FROM active_reply_streams LIMIT 1").fetchone() is not None:
                    sessions = {
                        cast(str, found["session_id"])
                        for found in connection.execute(
                            f"""
                            SELECT DISTINCT session_id FROM voice_intake
                            WHERE claim_token = ?
                               OR client_turn_id IN ({", ".join("?" for _ in claims)})
                            """,  # noqa: S608 - placeholders match the caller's ids
                            [to_claim, *claims],
                        )
                    }
                    for sid in sessions:
                        _reap_dead_reply_streams(
                            connection,
                            self.data_dir,
                            session_id=sid,
                            queue_display=True,
                            account_id=account_id,
                            now=now,
                            promoted=promoted,
                        )
                row = connection.execute(
                    f"""
                    SELECT {_CLAIM_AUTHORITY_FIELDS} FROM voice_intake
                    WHERE claim_token = ? AND state = 'transcribed'
                      AND assistant_turn_id IS NULL AND {_CLAIM_UNTIL} > ?
                      AND NOT ({_active_stream_covers_intake("voice_intake")})
                    ORDER BY {_CLAIM_UNTIL}
                    LIMIT 1
                    """,
                    (to_claim, now),
                ).fetchone()
                if row is None:
                    raise ValueError(
                        "to_claim holds no recognized intake, unanswered and live"
                    )
                unanswered = {
                    cast(str, found["client_turn_id"])
                    for found in connection.execute(
                        f"""
                        SELECT client_turn_id FROM voice_intake
                        WHERE assistant_turn_id IS NULL
                          AND client_turn_id IN ({", ".join("?" for _ in claims)})
                          AND NOT ({_active_stream_covers_intake("voice_intake")})
                        """,  # noqa: S608 - placeholders match the caller's ids
                        list(claims),
                    )
                }
                return _take_under_one_claim(
                    connection,
                    {
                        turn: claim
                        for turn, claim in claims.items()
                        if turn in unanswered
                    },
                    _VoiceClaimAuthority.read(row),
                    now=now,
                )

    @_traced_storage("memory", "commit_voice_reply")
    def answer_with_stored_reply(
        self,
        session_id: str,
        reply_turn_id: int,
        claim_tokens: Mapping[str, str],
        *,
        reap_queue_display: bool | Callable[[], bool] = True,
    ) -> VoiceReplyWriteResult:
        """Answer a claimed reply boundary with a reply already stored for it while its
        intakes were still being recognized: the intake deadline's note, which the owner
        was given. Through the one operation that answers a user turn
        (`_answer_user_turn`) the note is keyed to the turn and the intakes are bound to
        it; no second answer is stored. An answer stored first to the turn wins, as
        against any write.

        Raises:
            ValueError: If no claim is named, or the reply is not one of the session's.
            StaleVoiceIntakeClaimError: If an intake is gone, or a claim is no longer
                current while the turn is unanswered.
        """
        if not claim_tokens:
            raise ValueError("a stored reply answers at least one claimed intake")
        with self._promoted_commits() as promoted, self._connect() as connection:
            account_id = self._account_id_for_active_streams(connection, session_id=session_id)
            with _voice_write(connection):
                return _answer_user_turn(
                    connection,
                    session_id,
                    answers_turn_id=None,
                    claim_tokens=dict(claim_tokens),
                    answer=reply_turn_id,
                    data_dir=self.data_dir,
                    queue_display_on_reap=reap_queue_display,
                    account_id=account_id,
                    promoted=promoted,
                )

    @_traced_storage("memory", "complete_voice_reply")
    def complete_published_voice_replies(self, session_id: str) -> tuple[int, ...]:
        """Complete, online, the session's answers published before their completion.

        A legacy split (C3 Part 7): the reply's audio is stored and an intake it answers
        is still `transcribed`, with no claimer holding it. Completed from what is
        stored, nothing synthesized, and recorded published; idempotent, and a living
        claim's work is left to its claimant. Returns the replies completed.
        """
        query = f"""
            SELECT DISTINCT intake.assistant_turn_id AS turn
            FROM voice_intake AS intake
            JOIN turns AS reply ON reply.id = intake.assistant_turn_id
            WHERE intake.session_id = :session
              AND intake.state = 'transcribed'
              AND reply.audio_path IS NOT NULL
              AND ({_UNCLAIMED_NOW})
        """  # noqa: S608 - module constants, values bound
        with self._connect() as connection:
            # Read first: a pass with nothing to repair takes no write lock.
            if not connection.execute(
                query, {"session": session_id, "now": time.time()}
            ).fetchall():
                return ()
            with _voice_write(connection):
                published = connection.execute(
                    query, {"session": session_id, "now": time.time()}
                ).fetchall()
                return tuple(
                    turn
                    for row in published
                    if _complete_published_reply(
                        connection, turn := cast(int, row["turn"]), _UNCLAIMED_NOW
                    )
                )

    def voice_reply_publications(self, session_id: str) -> list[VoiceReplyPublication]:
        """The answers the session holds as published, in publication order."""
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT assistant_turn_id, session_id, client_turn_ids, published_at,
                       published_by
                FROM voice_reply_publication
                WHERE session_id = ?
                ORDER BY published_at ASC, assistant_turn_id ASC
                """,
                (session_id,),
            ).fetchall()
        return [
            VoiceReplyPublication(
                assistant_turn_id=cast(int, row["assistant_turn_id"]),
                session_id=cast(str, row["session_id"]),
                client_turn_ids=tuple(
                    cast(list[str], json.loads(cast(str, row["client_turn_ids"])))
                ),
                published_at=cast(str, row["published_at"]),
                published_by=cast(str | None, row["published_by"]),
            )
            for row in rows
        ]

    def push_eligible_replies(
        self, after: tuple[str, int] | None, limit: int
    ) -> list[PushEligibleReply]:
        """Return one bounded page of the answers main can push, in cursor order.

        An answer is eligible once it is whole in the store, at the time it became so,
        stamped inside the write that made it so: a spoken or written answer at its
        publication (`voice_reply_publication`), and the intake deadline's note, which
        has no audio and no publication row by design (L8), at its binding to the
        intakes it answers, which completes them. A reply still to be voiced completes
        nothing, and a reply with no intake (a typed turn's) is published by no write,
        so neither is ever read here as eligible, nor a note as voice owed.

        Args:
            after: Exclusive `(eligible_at, assistant_turn_id)` cursor, or the start.
            limit: Page size from 1 through 256.

        Returns:
            Eligible replies in stable cursor order.

        Raises:
            ValueError: If `limit` is outside the bounded range.
        """
        if not 1 <= limit <= 256:
            raise ValueError("limit must be between 1 and 256")
        eligible_at, assistant_turn_id = after or ("", 0)
        with self._connect() as connection:
            rows = connection.execute(
                """
                WITH eligible AS (
                    SELECT publication.assistant_turn_id,
                           publication.session_id,
                           publication.client_turn_ids,
                           publication.published_at AS eligible_at,
                           publication.published_by
                    FROM voice_reply_publication AS publication
                    WHERE publication.published_at >= :eligible_at
                    UNION ALL
                    SELECT intake.assistant_turn_id,
                           intake.session_id,
                           json_group_array(intake.client_turn_id) AS client_turn_ids,
                           MIN(intake.updated_at) AS eligible_at,
                           MIN(intake.published_by) AS published_by
                    FROM (
                        SELECT assistant_turn_id, session_id, client_turn_id,
                               updated_at, published_by
                        FROM voice_intake
                        WHERE state = 'completed'
                          AND updated_at >= :eligible_at
                          AND assistant_turn_id IS NOT NULL
                        ORDER BY session_ordinal ASC
                    ) AS intake
                    WHERE NOT EXISTS (
                        SELECT 1 FROM voice_reply_publication AS publication
                        WHERE publication.assistant_turn_id = intake.assistant_turn_id
                    )
                    GROUP BY intake.assistant_turn_id, intake.session_id
                )
                SELECT assistant_turn_id, session_id, client_turn_ids, eligible_at,
                       published_by
                FROM eligible
                WHERE eligible_at > :eligible_at
                   OR (eligible_at = :eligible_at AND assistant_turn_id > :turn)
                ORDER BY eligible_at ASC, assistant_turn_id ASC
                LIMIT :limit
                """,
                {
                    "eligible_at": eligible_at,
                    "turn": assistant_turn_id,
                    "limit": limit,
                },
            ).fetchall()
        return [
            PushEligibleReply(
                assistant_turn_id=cast(int, row["assistant_turn_id"]),
                session_id=cast(str, row["session_id"]),
                client_turn_ids=tuple(
                    cast(list[str], json.loads(cast(str, row["client_turn_ids"])))
                ),
                eligible_at=cast(str, row["eligible_at"]),
                publisher=(
                    None
                    if row["published_by"] is None
                    else _claimant_of(cast(str, row["published_by"]))
                ),
            )
            for row in rows
        ]

    def session_voice_intakes(
        self, session_id: str, *, limit: int | None = None,
        after: int | None = None, naming: Collection[str] = (),
    ) -> list[RowDict]:
        """Return intake statuses in session order, optionally just the latest window.

        `after` keeps the intakes accepted after that ordinal, those still being
        worked on or retryable, and those `naming` lists.
        """
        if limit is not None and limit < 1:
            raise ValueError("limit must be positive")
        order = "ASC" if limit is None else "DESC LIMIT ?"
        parameters: tuple[object, ...] = (session_id,) if limit is None else (session_id, limit)
        changed = ""
        if after is not None:
            changed = """AND (session_ordinal > ? OR state NOT IN ('completed', 'unheard', 'failed')
                     OR (state = 'failed' AND length(pcm) > 0)
                     OR client_turn_id IN (SELECT value FROM json_each(?)))"""
            parameters = (session_id, after, json.dumps(list(naming)), *parameters[1:])
        with self._connect() as connection:
            rows = connection.execute(
                f"""
                SELECT client_turn_id, session_id, session_ordinal,
                       NULL AS pcm, sample_rate, sample_count, sha256, state,
                       attempts, synthesis_attempts, created_at, updated_at,
                       outcome, claim_token, claim_expires_at,
                       assistant_turn_id, revision, stream_provenance, length(pcm) AS retained_bytes
                FROM voice_intake
                WHERE session_id = ? {changed}
                ORDER BY session_ordinal {order}
                """,  # noqa: S608 - fixed SQL clauses
                parameters,
            ).fetchall()
        if not rows:
            return []
        read_at = datetime.fromisoformat(_utc_now())
        projected: list[RowDict] = []
        for row in rows if limit is None else reversed(rows):
            intake = _voice_intake_record(row)
            status = intake.status
            created_at = datetime.fromisoformat(intake.created_at)
            age_ms = max(0, int((read_at - created_at).total_seconds() * 1000))
            projected.append(
                {
                    "turn_id": intake.client_turn_id,
                    "session_id": intake.session_id,
                    "ordinal": intake.session_ordinal,
                    "status": status,
                    "outcome": "audio_failed"
                    if status == "audio_failed"
                    else intake.outcome,
                    "revision": intake.revision,
                    "accepted_at": intake.created_at,
                    "age_ms": age_ms,
                }
            )
            if intake.assistant_turn_id is not None:
                projected[-1]["assistant_turn_id"] = intake.assistant_turn_id
            if status in {"failed", "audio_failed"} and row["retained_bytes"]:
                projected[-1]["retryable"] = True
        return projected

    def get_conversation_style(self) -> ConversationStyle:
        return self.get_conversation_style_state()[0]

    def get_conversation_style_state(self) -> tuple[ConversationStyle, bool]:
        """Return the style and whether the account has explicitly saved it."""
        with self._connect() as connection:
            row = connection.execute(
                "SELECT value FROM account_preferences WHERE key = 'conversation_style'"
            ).fetchone()
        return resolve_conversation_style(row["value"] if row is not None else None), row is not None

    def set_conversation_style(self, style: ConversationStyle) -> ConversationStyle:
        if style not in CONVERSATION_STYLES:
            raise ValueError(f"unknown conversation style: {style!r}")
        with self._connect() as connection:
            with connection:
                connection.execute(
                    """
                    INSERT INTO account_preferences (key, value, updated_at)
                    VALUES ('conversation_style', ?, ?)
                    ON CONFLICT(key) DO UPDATE SET
                        value = excluded.value, updated_at = excluded.updated_at
                    """,
                    (style, _utc_now()),
                )
        return style

    def saved_preference_keys(self) -> set[str]:
        with self._connect() as connection:
            return {str(row["key"]) for row in connection.execute("SELECT key FROM account_preferences")}

    def get_accessibility_preferences(self) -> tuple[VoiceTiming, float, ReadingComfort]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT key, value FROM account_preferences"
                " WHERE key IN ('voice_timing', 'voice_speed', 'reading_comfort')"
            )
            values = {str(row["key"]): str(row["value"]) for row in rows}
        timing = values.get("voice_timing", "normal")
        speed = values.get("voice_speed", "1.0")
        return (
            cast("VoiceTiming", timing) if timing in {"quick", "normal", "patient", "extra_patient"} else "normal",
            float(speed) if speed in {"0.85", "1.0", "1.15"} else 1.0,
            "spacious" if values.get("reading_comfort") == "spacious" else "normal",
        )

    def get_voice_timing(self) -> VoiceTiming:
        return self.get_accessibility_preferences()[0]

    def get_voice_speed(self) -> float:
        return self.get_accessibility_preferences()[1]

    def get_memory_search(self) -> bool:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT value FROM account_preferences WHERE key = 'memory_search'"
            ).fetchone()
        return row is not None and row["value"] == "on"

    def get_profile(self) -> Profile:
        with self._connect() as connection:
            values = {
                str(row["key"]): str(row["value"])
                for row in connection.execute(
                    "SELECT key, value FROM account_preferences"
                    " WHERE key IN ('preferred_name', 'birthday', 'birthday_celebration')"
                )
            }
        birthday = values.get("birthday")
        return Profile(
            name=values.get("preferred_name"),
            birthday=date.fromisoformat(birthday) if birthday else None,
            celebrate=values.get("birthday_celebration") != "off",
        )

    def set_profile(
        self, *, name: str | None = None, birthday: date | None = None, celebrate: bool | None = None,
    ) -> None:
        """Save the answers given; the others keep what they had."""
        self._save_preferences({
            "preferred_name": name,
            "birthday": birthday.isoformat() if birthday else None,
            "birthday_celebration": None if celebrate is None else "on" if celebrate else "off",
        })

    def person_zone(self) -> ZoneInfo:
        """The clock the person's days follow, as reported by their browser or set by them."""
        with self._connect() as connection:
            return _person_zone_tx(connection)

    def person_note(self, turn_id: int | None, *, withheld: bool = False) -> str:
        """What the reply to `turn_id` is told about the person.

        On their birthday one reply at a time may wish them a happy one, until a stored
        reply has said it. `withheld`: the safety rules decide this reply, so it and
        the ones of the next minutes hear nothing of the day.
        """
        profile = self.get_profile()
        today = datetime.now(self.person_zone()).date()
        standing: Standing = "held"
        if profile.celebrate and profile.birthday is not None and is_birthday(profile.birthday, today):
            with suppress(sqlite3.Error):
                standing = self._birthday_standing(turn_id, today, withheld=withheld)
        return person_note(profile, today, standing)

    def _birthday_standing(self, turn_id: int | None, today: date, *, withheld: bool) -> Standing:
        now = datetime.now(UTC).timestamp()
        with (
            self._connect() as connection,
            sqlite_busy_timeout(connection, _BIRTHDAY_WAIT_MS),
            _voice_write(connection, enforce_process=False),
        ):
            saved = {
                str(row["key"]): str(row["value"])
                for row in connection.execute(
                    "SELECT key, value FROM account_preferences"
                    " WHERE key IN ('birthday_wished', 'birthday_offer')"
                )
            }
            if saved.get("birthday_wished") == today.isoformat():
                return "held" if withheld else "said"
            if _table_present(connection, "boundaries") and any(
                names_birthdays(str(row["value"]))
                for row in connection.execute("SELECT value FROM boundaries WHERE kind = 'never_initiate'")
            ):
                return "held"
            offered, until = (saved.get("birthday_offer") or " 0").split(" ")
            if not withheld and float(until) > now and offered != str(turn_id) and (
                not offered or not _turn_settled(connection, int(offered))
            ):
                return "held"
            holder = "" if withheld or turn_id is None else turn_id
            until = now + (_BIRTHDAY_HOLD_S if withheld else _BIRTHDAY_OFFER_S)
            _save_preferences_tx(connection, {"birthday_offer": f"{holder} {until}"})
        return "held" if withheld else "say"

    def set_accessibility_preferences(
        self, *, voice_timing: VoiceTiming | None = None, voice_speed: float | None = None,
        reading_comfort: ReadingComfort | None = None, memory_search: MemorySearchSetting | None = None,
    ) -> None:
        values = {
            "voice_timing": voice_timing,
            "voice_speed": float(voice_speed) if voice_speed is not None else None,
            "reading_comfort": reading_comfort,
            "memory_search": memory_search,
        }
        if voice_speed is not None and voice_speed not in (0.85, 1.0, 1.15):
            raise ValueError("unsupported voice speed")
        self._save_preferences(values)

    def _save_preferences(self, values: Mapping[str, object]) -> None:
        with self._connect() as connection, connection:
            _save_preferences_tx(connection, values)

    def session_persona(self, session_id: str) -> str:
        """The persona this session was opened under, resolved to a real id.

        Reads retired persona ids through their aliases. Sessions with no
        recognized persona and unknown session ids fall back to Luna.
        """
        with self._connect() as connection:
            row = connection.execute(
                "SELECT persona FROM sessions WHERE id = ?", (session_id,)
            ).fetchone()
        stored = row["persona"] if row is not None else None
        return persona_for(stored).id

    @staticmethod
    def _ensure_artifact_state_table(connection: sqlite3.Connection) -> None:
        ensure_session_artifact_state_table(connection)

    def artifact_states(
        self, session_id: str
    ) -> dict[str, dict[str, object]]:
        """Return persisted per-artifact outcomes for one session."""
        with self._connect() as connection:
            has_table = (
                connection.execute(
                    "SELECT 1 FROM sqlite_master WHERE type = 'table' "
                    "AND name = 'session_artifact_state'"
                ).fetchone()
                is not None
            )
            if not has_table:
                return {}
            rows = connection.execute(
                """
                SELECT artifact, status, attempts, extractor_version, updated_at
                FROM session_artifact_state
                WHERE session_id = ?
                """,
                (session_id,),
            ).fetchall()
        return {
            str(row["artifact"]): {
                "status": str(row["status"]),
                "attempts": int(row["attempts"]),
                "extractor_version": str(row["extractor_version"] or ""),
                "updated_at": str(row["updated_at"]),
            }
            for row in rows
        }

    def record_artifact_state(
        self,
        session_id: str,
        artifact: Literal["summary", "recap", "title", "distill"],
        status: Literal["succeeded", "failed", "suppressed", "pending_graduation"],
        *,
        increment_attempts: bool = False,
        extractor_version: str = "",
        lease_g: int | None = None,
    ) -> bool:
        """Persist one per-session artifact outcome under optional lease fencing."""
        with self._connect() as connection:
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                if lease_g is not None:
                    row = connection.execute(
                        "SELECT lease_g FROM sessions WHERE id = ?",
                        (session_id,),
                    ).fetchone()
                    if row is None or int(row["lease_g"]) != lease_g:
                        return False
                record_session_artifact_state_tx(
                    connection,
                    session_id,
                    artifact,
                    status,
                    increment_attempts=increment_attempts,
                    extractor_version=extractor_version,
                )
        return True

    @_traced_storage("memory", "end_session")
    def end_session(
        self,
        session_id: str,
        summary: str | None = None,
        *,
        lease_g: int | None = None,
    ) -> bool:
        """Mark a session ended and store its summary.

        Args:
            session_id: The session to close.
            summary: Its internal summary.
            lease_g: The lease the finalizer read when it started. Given, the
                write lands only while the session still carries it: a start
                that committed since has revoked it (C2 LD20). None for a
                caller that is not a finalizer, whose closing is the person's.

        Returns:
            Whether the session was written.
        """
        with self._connect() as connection:
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                suppressed = False
                effective_summary = summary
                if effective_summary is not None and _matches_never_store_tx(
                    connection, effective_summary
                ):
                    effective_summary = None
                    suppressed = True
                now = _utc_now()
                was_open = connection.execute(
                    "SELECT 1 FROM sessions WHERE id = ? AND ended_at IS NULL",
                    (session_id,),
                ).fetchone() is not None
                cursor = connection.execute(
                    """
                    UPDATE sessions
                    SET ended_at = COALESCE(ended_at, ?),
                        summary = COALESCE(?, summary)
                    WHERE id = ? AND (? IS NULL OR lease_g = ?)
                    """,
                    (now, effective_summary, session_id, lease_g, lease_g),
                )
                if cursor.rowcount > 0:
                    if lease_g is None:
                        _write_closing_tx(connection, session_id, "person", now)
                        _write_closing_tx(connection, _LAST_END, "person", now)
                    elif was_open and _read_closings(connection).get(
                        session_id, ("", "")
                    )[0] != "person":
                        _write_closing_tx(connection, session_id, "server", now)
                if cursor.rowcount > 0 and suppressed:
                    record_session_artifact_state_tx(
                        connection, session_id, "summary", "suppressed"
                    )
        return cursor.rowcount > 0

    def record_ended_by_person(
        self, session_id: str | None, *, for_new: bool = False
    ) -> None:
        """The person ended this conversation, or left it for a new one: only they continue it.

        None for one with nothing said in it, or a new one asked for from no other.
        """
        now = _utc_now()
        with self._connect() as connection:
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                if session_id is not None:
                    _write_closing_tx(connection, session_id, "person", now)
                _write_closing_tx(
                    connection, _LAST_NEW if for_new else _LAST_END, "person", now
                )

    def sessions_needing_artifact_retry(
        self,
        *,
        max_attempts: int = 3,
        extractor_version: str | None = None,
    ) -> list[str]:
        """Ended sessions with retryable artifact failures or pending graduation."""
        if max_attempts <= 0:
            return []
        from therapy.knowledge.distill import EXTRACTOR_VERSION
        from therapy.knowledge.user_model import boundary_matches

        current_version = extractor_version or EXTRACTOR_VERSION
        with self._connect() as connection:
            sessions = connection.execute(
                """
                SELECT s.id, s.summary
                FROM sessions s
                WHERE s.ended_at IS NOT NULL
                  AND EXISTS (
                    SELECT 1 FROM turns t
                    WHERE t.session_id = s.id AND t.role = 'user'
                  )
                ORDER BY s.started_at ASC, s.id ASC
                """
            ).fetchall()
            if not sessions:
                return []
            has_runs = (
                connection.execute(
                    "SELECT 1 FROM sqlite_master WHERE type = 'table' "
                    "AND name = 'distillation_runs'"
                ).fetchone()
                is not None
            )
            has_state = (
                connection.execute(
                    "SELECT 1 FROM sqlite_master WHERE type = 'table' "
                    "AND name = 'session_artifact_state'"
                ).fetchone()
                is not None
            )
            has_boundaries = (
                connection.execute(
                    "SELECT 1 FROM sqlite_master WHERE type = 'table' "
                    "AND name = 'boundaries'"
                ).fetchone()
                is not None
            )
            never_store = (
                [
                    str(row["value"])
                    for row in connection.execute(
                        "SELECT value FROM boundaries WHERE kind = 'never_store'"
                    )
                ]
                if has_boundaries
                else []
            )
            states_by_session: dict[str, dict[str, tuple[str, int, str]]] = {}
            if has_state:
                for row in connection.execute(
                    """
                    SELECT session_id, artifact, status, attempts, extractor_version
                    FROM session_artifact_state
                    """
                ):
                    states_by_session.setdefault(str(row["session_id"]), {})[
                        str(row["artifact"])
                    ] = (
                        str(row["status"]),
                        int(row["attempts"]),
                        str(row["extractor_version"] or ""),
                    )
            runs_by_session: dict[str, list[tuple[str, str, int]]] = {}
            if has_runs:
                for row in connection.execute(
                    """
                    SELECT session_id, extractor_version, state, attempt_count
                    FROM distillation_runs
                    """
                ):
                    runs_by_session.setdefault(str(row["session_id"]), []).append(
                        (
                            str(row["extractor_version"]),
                            str(row["state"]),
                            int(row["attempt_count"]),
                        )
                    )
            pending_sessions = {
                str(row["session_id"]) for row in pending_distillation_sources(connection)
            }
            eligible: list[str] = []
            for row in sessions:
                sid = str(row["id"])
                s_states = states_by_session.get(sid, {})
                needs_retry = False

                # 1. Summary
                summary_state = s_states.get("summary")
                if summary_state is not None:
                    if summary_state[0] == "failed" and summary_state[1] < max_attempts:
                        needs_retry = True
                elif row["summary"] is None:
                    if not never_store:
                        needs_retry = True
                    else:
                        user_texts = [
                            str(t["text"] or "")
                            for t in connection.execute(
                                "SELECT text FROM turns WHERE session_id = ? AND role = 'user'",
                                (sid,),
                            )
                        ]
                        if any(
                            not any(
                                boundary_matches(pattern, text)
                                for pattern in never_store
                            )
                            for text in user_texts
                        ):
                            needs_retry = True

                # 2. Recap and Title (only retry explicit failures, bounded by max_attempts)
                if not needs_retry:
                    for art in ("recap", "title"):
                        art_state = s_states.get(art)
                        if (
                            art_state is not None
                            and art_state[0] == "failed"
                            and art_state[1] < max_attempts
                        ):
                            needs_retry = True
                            break

                # 3. Distillation & interrupted graduation
                if not needs_retry:
                    runs = runs_by_session.get(sid, [])
                    current_succeeded = any(
                        ver == current_version and st == "succeeded"
                        for ver, st, _ in runs
                    )
                    current_exhausted = any(
                        ver == current_version
                        and st == "failed"
                        and attempts >= max_attempts
                        for ver, st, attempts in runs
                    )
                    distill_state = s_states.get("distill")
                    if (
                        sid in pending_sessions
                        and current_succeeded
                        and (distill_state is None or distill_state[0] == "succeeded")
                    ):
                        needs_retry = True
                    if distill_state is not None:
                        d_status, d_attempts, d_version = distill_state
                        if d_status == "pending_graduation":
                            effective_attempts = (
                                0
                                if (d_version and d_version != current_version)
                                else d_attempts
                            )
                            if effective_attempts < max_attempts:
                                needs_retry = True
                        elif d_status == "failed":
                            effective_attempts = (
                                0
                                if (d_version and d_version != current_version)
                                else d_attempts
                            )
                            if (
                                (not current_succeeded or sid in pending_sessions)
                                and not current_exhausted
                                and effective_attempts < max_attempts
                            ):
                                needs_retry = True
                    if not needs_retry and (
                        distill_state is None
                        or distill_state[0] not in {"suppressed", "succeeded"}
                    ):
                        if (
                            not current_succeeded
                            and not current_exhausted
                            and any(
                                st == "failed"
                                and (
                                    (ver and ver != current_version)
                                    or attempts < max_attempts
                                )
                                for ver, st, attempts in runs
                            )
                        ):
                            needs_retry = True

                if needs_retry:
                    eligible.append(sid)
        return eligible

    def sessions_awaiting_finalization(self) -> list[str]:
        """Sessions a previous run left unfinished, oldest first.

        `end_session` is the last thing finalization does, after the summary,
        the distillation, the recap and the title are all written. That
        ordering is what makes this query possible: a session with turns in it
        and no `ended_at` is one whose finalization never reached the end —
        the process was stopped, or died, while the work was still deferred or
        still running.

        Sessions are only ever left this way by a run that is now over, so
        nothing here can be in flight. The caller still checks `live` before
        touching one, because a session resumed by a reconnect belongs to the
        pipeline that resumed it.
        """
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT s.id
                FROM sessions s
                WHERE s.ended_at IS NULL
                  AND EXISTS (
                    SELECT 1 FROM turns t
                    WHERE t.session_id = s.id AND t.role = 'user'
                  )
                ORDER BY s.started_at ASC, s.id ASC
                """
            ).fetchall()
        return [str(row[0]) for row in rows]

    def landing_sessions(
        self, resumable: str | None = None
    ) -> tuple[str | None, list[str]]:
        """The conversation to arrive in and the two most recent others with content.

        `resumable`, else the newest open one the person did not end.
        """
        with self._connect() as connection:
            current = resumable or self._newest_open(connection)
            previous = connection.execute(
                """
                SELECT id FROM sessions
                WHERE resume_eligible = 1 AND id IS NOT ?
                  AND id NOT IN (SELECT id FROM session_deletions)
                ORDER BY started_at DESC, rowid DESC LIMIT 2
                """,
                (current,),
            ).fetchall()
        return current, [str(row["id"]) for row in previous]

    @staticmethod
    def _newest_open(connection: sqlite3.Connection) -> str | None:
        closings = _read_closings(connection)
        ended = [session for session, (by, _) in closings.items() if by == "person"]
        _, last_new = closings.get(_LAST_NEW, ("", None))
        row = connection.execute(
            f"""
            SELECT id FROM sessions
            WHERE ended_at IS NULL AND resume_eligible = 1
              AND id NOT IN (SELECT id FROM session_deletions)
              AND id NOT IN (SELECT value FROM json_each(:ended))
              AND (:last_new IS NULL OR {_SPOKEN_IN_SINCE})
            ORDER BY started_at DESC, rowid DESC LIMIT 1
            """,  # noqa: S608 - fixed module-level SQL predicate
            {"ended": json.dumps(ended), "last_new": last_new},
        ).fetchone()
        return None if row is None else str(row["id"])

    def usual_user_language(self) -> str | None:
        """The language most of the user's recent messages were in."""
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT language FROM (
                    SELECT id, language FROM turns
                    WHERE role = 'user' AND language IN ('en', 'es', 'pt')
                    ORDER BY id DESC LIMIT 20
                )
                GROUP BY language ORDER BY COUNT(*) DESC, MAX(id) DESC LIMIT 1
                """
            ).fetchone()
        return None if row is None else str(row["language"])

    def resume_candidate(
        self, window_secs: float, now: datetime | None = None
    ) -> str | None:
        """Return the recent session with something said in it that coming back continues.

        This backs reconnect-resume: a dropped WebRTC connection should not
        split one conversation into two sessions, whether or not the server has
        closed it since. One the person ended is deliberately excluded, so launch
        never reopens it.

        A connectivity probe, a `netcheck` run, or a connect that dropped
        before the user said anything creates an empty session; offering it as
        resumable would put a "Resume conversation" action in front of the user
        with nothing to resume. A recording the server has accepted but not yet
        transcribed is something said — skipping it would resume an older
        conversation over the one the owner just spoke in — while one that came
        back unheard or failed without retained PCM is not.
        """
        if window_secs <= 0:
            return None
        if now is None:
            now = datetime.now(UTC)

        def last_activity(session_id: str) -> datetime | None:
            turn = connection.execute(
                """
                SELECT ts
                FROM turns
                WHERE session_id = ?
                ORDER BY ts DESC, id DESC
                LIMIT 1
                """,
                (session_id,),
            ).fetchone()
            intake = connection.execute(
                f"""
                SELECT created_at
                FROM voice_intake
                WHERE session_id = ? AND {_VIABLE_VOICE_INTAKE_PREDICATE}
                ORDER BY created_at DESC
                LIMIT 1
                """,  # noqa: S608 - fixed module-level SQL predicate
                (session_id,),
            ).fetchone()
            stamps = [str(row[0]) for row in (turn, intake) if row is not None]
            return max(map(datetime.fromisoformat, stamps), default=None)

        with self._connect() as connection, (nullcontext() if connection.in_transaction else self.read_snapshot()):
            newest_open = self._newest_open(connection)
            candidates = [] if newest_open is None else [newest_open]
            closings = _read_closings(connection)
            _, last_end = closings.get(_LAST_END, ("", ""))
            _, last_new = closings.get(_LAST_NEW, ("", None))
            for session_id, (by, at) in closings.items():
                if (
                    by == "server"
                    and at > last_end
                    and (now - datetime.fromisoformat(at)).total_seconds() <= window_secs
                    # Reopened since by a version that keeps no record: not this closing.
                    and connection.execute(
                        f"""
                        SELECT 1 FROM sessions
                        WHERE id = :id AND ended_at = :at AND resume_eligible = 1
                          AND id NOT IN (SELECT id FROM session_deletions)
                          AND (:last_new IS NULL OR {_SPOKEN_IN_SINCE})
                        """,  # noqa: S608 - fixed module-level SQL predicate
                        {"id": session_id, "at": at, "last_new": last_new},
                    ).fetchone()
                    is not None
                ):
                    candidates.append(session_id)
            active = [
                (activity, session_id)
                for session_id in candidates
                if (activity := last_activity(session_id)) is not None
            ]

        if not active:
            return None
        latest, session_id = max(active)
        if (now - latest).total_seconds() <= window_secs:
            return session_id
        return None

    def has_session(self, session_id: str) -> bool:
        """Whether a session row exists (guards explicit-resume requests)."""
        with self._connect() as connection:
            row = connection.execute(
                "SELECT 1 FROM sessions WHERE id = ?", (session_id,)
            ).fetchone()
        return row is not None

    def session_deleted(self, session_id: str) -> bool:
        """Whether the owner deleted this conversation."""
        with self._connect() as connection:
            return _session_deleted(connection, session_id)

    @_traced_storage("memory", "delete_session")
    def delete_session(
        self, session_id: str, *, track_physical_erase: bool = False, mode: str = "keep_knowledge",
        notify_extension: bool = True,
    ) -> bool:
        """Delete one session, its turns (FK cascade), and its audio archive.

        The owner asked for it, so the id is fenced even when housekeeping removed
        its empty row first.

        Returns:
            True when a session row was deleted, False for an unknown id.
        """
        from therapy.observability.telemetry import broad_span

        operation = None
        if notify_extension and lifecycle_enabled():
            operation = self.session_delete_operation(session_id, mode)
            begin_operation(operation)

        # Distinct db-delete/audio-delete children — the two can
        # fail independently and the waterfall must show which.
        with broad_span(
            "session_delete.db_delete", component="memory", operation="delete"
        ):
            with self._connect() as connection:
                with connection:
                    _catch_up_with_the_schema(connection)
                    connection.execute("BEGIN IMMEDIATE")
                    had_readings = emotion_readings_exist(connection)
                    if had_readings:
                        connection.execute("PRAGMA secure_delete=ON")
                        connection.execute(
                            f"DELETE FROM {EMOTION_READINGS} WHERE turn_id IN"
                            " (SELECT id FROM turns WHERE session_id = ?)",
                            (session_id,),
                        )
                    max_turn_id = current_max_user_turn_id(connection)
                    cursor = connection.execute(
                        "DELETE FROM sessions WHERE id = ?", (session_id,)
                    )
                    if cursor.rowcount:
                        _detach_insight_deliveries(connection, session_id)
                        _lower_observation_turn_watermark(connection, max_turn_id)
                    connection.execute(
                        "INSERT OR IGNORE INTO session_deletions (id) VALUES (?)",
                        (session_id,),
                    )
                    if track_physical_erase and had_readings and cursor.rowcount:
                        connection.execute(
                            f"CREATE TABLE IF NOT EXISTS {PENDING_SER_DELETES} "
                            "(session_id TEXT PRIMARY KEY, token TEXT NOT NULL, mode TEXT)"
                        )
                        _record_pending_delete_modes(connection)
                        connection.execute(
                            f"INSERT OR REPLACE INTO {PENDING_SER_DELETES} (session_id, token, mode)"
                            " VALUES (?, ?, ?)",
                            (session_id, uuid.uuid4().hex, mode),
                        )
                    if cursor.rowcount > 0:
                        from therapy.database import bump_owner_memory_revision

                        bump_owner_memory_revision(connection)
        with broad_span(
            "session_delete.audio_delete", component="memory", operation="delete"
        ):
            if lifecycle_enabled():
                with suppress(FileNotFoundError):
                    shutil.rmtree(self._audio_dir / session_id)
            else:
                shutil.rmtree(self._audio_dir / session_id, ignore_errors=True)
        if operation is not None:
            complete_operation(operation)
        return cursor.rowcount > 0

    def session_delete_operation(self, session_id: str, mode: str | None) -> LifecycleOperation:
        if mode not in (None, "keep_knowledge", "remove_derived"):
            raise ValueError("Invalid session deletion mode")
        generation = self.transcript_generation()
        return LifecycleOperation(
            operation_id=f"session_delete:{generation}:{session_id}",
            kind="session_delete",
            account_id=account_for_root(self.data_dir),
            session_id=session_id,
            delete_mode=mode,
            source_restore_token=generation,
        )

    def session_delete_pending(self, session_id: str) -> str | None:
        with self._connect() as connection:
            if not self._has_pending_session_deletes(connection):
                return None
            row = connection.execute(
                f"SELECT token FROM {PENDING_SER_DELETES} WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            return cast(str, row["token"]) if row is not None else None

    def complete_session_delete(self, session_id: str, token: str) -> tuple[bool, str | None]:
        """Consume this delete's pending erase.

        Returns whether it was still pending, and its knowledge mode; a delete
        recorded before the mode was kept has none.
        """
        with self._connect() as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            if not self._has_pending_session_deletes(connection):
                return False, None
            _record_pending_delete_modes(connection)
            row = connection.execute(
                f"DELETE FROM {PENDING_SER_DELETES} WHERE session_id = ? AND token = ?"
                " RETURNING mode",
                (session_id, token),
            ).fetchone()
            return (True, cast(str | None, row["mode"])) if row is not None else (False, None)

    @staticmethod
    def _has_pending_session_deletes(connection: sqlite3.Connection) -> bool:
        return connection.execute(
            "SELECT 1 FROM sqlite_schema WHERE type = 'table' AND name = ?",
            (PENDING_SER_DELETES,),
        ).fetchone() is not None

    @_traced_storage("memory", "delete_session")
    def delete_session_if_empty(
        self, session_id: str, *, lease_g: int | None = None
    ) -> bool:
        """Delete a session only if no user turn or viable voice intake exists.

        The predicates and delete share one immediate write transaction, so a
        voice admission cannot commit between the empty check and deletion.
        With `lease_g`, only while the session still carries that lease, as
        `end_session` (C2 LD20).

        Returns:
            True when an empty session was deleted, otherwise False.
        """
        from therapy.observability.telemetry import broad_span

        with broad_span(
            "session_delete.db_delete", component="memory", operation="delete"
        ):
            with self._connect() as connection:
                with connection:
                    connection.execute("BEGIN IMMEDIATE")
                    _catch_up_with_the_schema(connection)
                    cursor = connection.execute(
                        f"""
                        DELETE FROM sessions
                        WHERE id = ?
                          AND (? IS NULL OR lease_g = ?)
                          AND NOT EXISTS (
                              SELECT 1 FROM turns
                              WHERE turns.session_id = sessions.id
                                AND turns.role = 'user'
                          )
                          AND NOT EXISTS (
                              SELECT 1 FROM voice_intake
                              WHERE voice_intake.session_id = sessions.id
                                AND {_VIABLE_VOICE_INTAKE_PREDICATE}
                          )
                        """,  # noqa: S608 - fixed module-level SQL predicate
                        (session_id, lease_g, lease_g),
                    )
                    if cursor.rowcount or (
                        lease_g in (None, 0)
                        and connection.execute(
                            "SELECT 1 FROM sessions WHERE id = ?", (session_id,)
                        ).fetchone() is None
                    ):
                        _detach_insight_deliveries(connection, session_id)
        deleted = cursor.rowcount > 0
        if deleted:
            with broad_span(
                "session_delete.audio_delete",
                component="memory",
                operation="delete",
            ):
                shutil.rmtree(self._audio_dir / session_id, ignore_errors=True)
        return deleted

    @_traced_storage("memory", "reopen_session")
    def reopen_session(self, session_id: str) -> None:
        """Clear finalization fields so an interrupted session can continue."""
        with self._connect() as connection:
            with connection:
                connection.execute(
                    """
                    UPDATE sessions
                    SET ended_at = NULL, summary = NULL
                    WHERE id = ?
                    """,
                    (session_id,),
                )
                _write_closing_tx(connection, session_id, None, _utc_now())

    @_traced_storage("memory", "commit_session_lease")
    def commit_session_lease(self, session_id: str, lease_g: int) -> bool:
        """Reopen a session and hand it a new lease, in one transaction (C2 LD20).

        A start's commit. It clears what `reopen_session` clears, so a
        finalizer that closed the session between the start's own reopen and
        this commit is undone; and every finalizer still holding the previous
        lease (`end_session`, `set_auto_title`, `ensure_recap`,
        `delete_session_if_empty`, `UserModel.apply_distillation`) writes
        nothing from here on. Leases only grow, so overlapping commits settle on
        the newest whatever order they land in: one that lands after a newer
        one changes nothing, or it would reopen what that one's finalizer closed.

        Returns:
            Whether the session took the lease. False for a session not stored
            yet, whose row `ensure_session` creates with it, and for a commit
            a newer one has overtaken, which lands nowhere.
        """
        with self._connect() as connection:
            with connection:
                cursor = connection.execute(
                    """
                    UPDATE sessions
                    SET lease_g = ?, ended_at = NULL, summary = NULL
                    WHERE id = ? AND lease_g < ?
                    """,
                    (lease_g, session_id, lease_g),
                )
                if cursor.rowcount > 0:
                    _write_closing_tx(connection, session_id, None, _utc_now())
        return cursor.rowcount > 0

    def session_lease(self, session_id: str) -> int:
        """The lease a finalizer of this session writes under (C2 LD20).

        0 for a session not stored yet: a row a committed start creates later
        carries that start's lease, so a write under 0 misses it.
        """
        with self._connect() as connection:
            row = connection.execute(
                "SELECT lease_g FROM sessions WHERE id = ?", (session_id,)
            ).fetchone()
        return 0 if row is None else cast(int, row["lease_g"])

    def session_standing(self, session_id: str) -> SessionStanding:
        """Its lease and whether its row is still open, in one read (C2 §6.3).

        Main's closing reads both at its expiry: a row already closed is owed nothing,
        as manual finalize and catch-up hold.
        """
        with self._connect() as connection:
            row = connection.execute(
                "SELECT lease_g, ended_at FROM sessions WHERE id = ?", (session_id,)
            ).fetchone()
        if row is None:
            return SessionStanding(lease_g=0, is_open=False, is_stored=False)
        return SessionStanding(
            lease_g=cast(int, row["lease_g"]), is_open=row["ended_at"] is None
        )

    def next_boot_epoch(self) -> int:
        """Take this process start's lease epoch, past every earlier one (C2 G6)."""
        with self._connect() as connection:
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                connection.execute(
                    "INSERT OR IGNORE INTO lease_clock (id, boot_epoch) VALUES (1, 0)"
                )
                connection.execute(
                    "UPDATE lease_clock SET boot_epoch = boot_epoch + 1 WHERE id = 1"
                )
                row = connection.execute(
                    "SELECT boot_epoch FROM lease_clock WHERE id = 1"
                ).fetchone()
        assert row is not None
        return cast(int, row[0])

    def add_turn(
        self,
        session_id: str,
        role: str,
        modality: str,
        language: str,
        text: str,
        *,
        audio: bytes | None = None,
        sample_rate: int = 16000,
        client_turn_id: str | None = None,
        pending_observation: bool = False,
    ) -> int:
        """Insert or resolve a turn while preserving the integer return contract.

        Args:
            session_id: Existing session id.
            role: `user` or `assistant`.
            modality: `voice` or `text`.
            language: Language tag recorded for the turn.
            text: Transcript text.
            audio: Raw little-endian int16 PCM bytes to archive as a mono WAV.
            sample_rate: WAV framerate used when `audio` is provided.
            client_turn_id: Client id used to recognize a replayed voice turn.
            pending_observation: Store a user turn's observation as owed, so a
                crash before it is written leaves the obligation durable.

        Returns:
            The persisted turn id.

        Raises:
            ValueError: If role, modality, or sample_rate is invalid, or if a
                `client_turn_id` is supplied for a turn that is not the user's.
            sqlite3.IntegrityError: If `session_id` does not exist.
        """
        return self.add_turn_once(
            session_id,
            role,
            modality,
            language,
            text,
            audio=audio,
            sample_rate=sample_rate,
            client_turn_id=client_turn_id,
            pending_observation=pending_observation,
        ).turn_id

    def accept_http_turn(
        self, session_id: str | None, text: str, language: str, *,
        submission_id: str | None, expected_generation: str,
    ) -> tuple[str, TurnWriteResult, str, str]:
        """Accept the HTTP submission and its implicit session in one transaction."""
        with self._connect() as connection, _voice_write(connection, enforce_process=False):
            if owner_generation(connection) != expected_generation:
                raise StaleTranscriptGenerationError("Transcript changed before acceptance")
            seal_current = observation_seal_current(connection, self.data_dir)
            if submission_id is not None:
                row = connection.execute(
                    "SELECT id, session_id, text, language, presentation_seq, observation_state "
                    "FROM turns "
                    "WHERE client_turn_id = ? AND role = 'user' AND modality = 'text'",
                    (submission_id,),
                ).fetchone()
                if row is not None:
                    return (
                        row["session_id"],
                        TurnWriteResult(
                            row["id"],
                            False,
                            presentation_seq=cast(int | None, row["presentation_seq"]),
                            legacy_observation=row["observation_state"] is None,
                            observation_completed=str(row["observation_state"] or "")
                            == "recorded",
                        ),
                        row["text"],
                        row["language"],
                    )
            now = _utc_now()
            if session_id is None:
                session_id = uuid.uuid4().hex
                while _session_deleted(connection, session_id):
                    session_id = uuid.uuid4().hex
                connection.execute(
                    "INSERT INTO sessions (id, started_at, persona) VALUES (?, ?, ?)",
                    (session_id, now, persona_for(None).id),
                )
            elif connection.execute("SELECT 1 FROM sessions WHERE id = ?", (session_id,)).fetchone() is None:
                raise KeyError(session_id)
            stored_client_turn_id = (
                submission_id
                if submission_id is not None
                else f"http-text:{secrets.token_hex(16)}"
            )
            presentation_seq = _next_presentation_seq(connection, session_id)
            suppressed_at_accept = matches_never_store(connection, text)
            if suppressed_at_accept:
                row = connection.execute(
                    """
                    INSERT INTO turns (
                        session_id, ts, role, modality, language, text,
                        client_turn_id, presentation_seq, observation_state
                    )
                    VALUES (?, ?, 'user', 'text', ?, ?, ?, ?, 'recorded') RETURNING id
                    """,
                    (
                        session_id,
                        now,
                        language,
                        text,
                        stored_client_turn_id,
                        presentation_seq,
                    ),
                ).fetchone()
            else:
                row = connection.execute(
                    """
                    INSERT INTO turns (
                        session_id, ts, role, modality, language, text,
                        client_turn_id, presentation_seq, observation_state
                    )
                    VALUES (?, ?, 'user', 'text', ?, ?, ?, ?, 'pending') RETURNING id
                    """,
                    (
                        session_id,
                        now,
                        language,
                        text,
                        stored_client_turn_id,
                        presentation_seq,
                    ),
                ).fetchone()
            assert row is not None
            title = provisional_title(text, language=language)
            if (
                title
                and not _matches_never_store_tx(connection, text)
                and not _matches_never_store_tx(connection, title)
            ):
                connection.execute(
                    "UPDATE sessions SET title = ?, title_source = 'provisional' WHERE id = ? AND title IS NULL",
                    (title, session_id),
                )
            turn_id = cast(int, row["id"])
            if seal_current:
                _advance_observation_turn_watermark(connection, turn_id)
        if suppressed_at_accept:
            from therapy.observability import telemetry

            telemetry.record_metric(
                "therapy_never_store_suppressions_total",
                1,
                {"table_class": "turn"},
            )
        wake_user_commit(self.data_dir, session_id, turn_id, expected_generation)
        return (
            session_id,
            TurnWriteResult(
                turn_id,
                True,
                presentation_seq=presentation_seq,
                legacy_observation=False,
                observation_completed=suppressed_at_accept,
            ),
            text,
            language,
        )

    @_traced_storage("memory", "add_turn")
    def add_turn_once(
        self,
        session_id: str,
        role: str,
        modality: str,
        language: str,
        text: str,
        *,
        audio: bytes | None = None,
        sample_rate: int = 16000,
        client_turn_id: str | None = None,
        voice_intake_claim: str | None = None,
        expected_generation: str | None = None,
        emotion_recording: EmotionRecording | None = None,
        pending_observation: bool = False,
    ) -> TurnWriteResult:
        """Atomically insert a turn or resolve its existing client identity.

        Args:
            session_id: Existing session id.
            role: `user` or `assistant`.
            modality: `voice` or `text`.
            language: Language tag recorded for the turn.
            text: Transcript text.
            audio: Raw little-endian int16 PCM bytes to archive as a mono WAV.
            sample_rate: WAV framerate used when `audio` is provided.
            client_turn_id: Client id used to recognize a replayed voice turn.
            voice_intake_claim: Fencing token for accepted raw-audio work.
            pending_observation: Store a user turn's observation as owed, so a
                crash before it is written leaves the obligation durable.

        Returns:
            The durable turn id and whether this call inserted the row.

        Raises:
            ValueError: If role, modality, or sample_rate is invalid, or if a
                `client_turn_id` is supplied for a turn that is not the user's.
            sqlite3.IntegrityError: If `session_id` does not exist.
        """
        _validate_turn(role, modality, sample_rate)
        # The client turn id namespace belongs to user turns alone, and the
        # readers below depend on that rather than restating it. This method
        # resolves a losing insert by `client_turn_id` with no role filter,
        # while `stored_client_turn` filters on `role = 'user'`; the two agree
        # only because no other role can hold an id. Enforcing it at the single
        # write path makes them equivalent by construction instead of by
        # convention -- otherwise an assistant turn carrying a borrowed id
        # would let the dedupe loser resolve to a row `stored_client_turn`
        # then reports as missing, and the pipeline would treat a stored
        # utterance as lost.
        if client_turn_id is not None and role != "user":
            raise ValueError("client_turn_id is reserved for user turns")
        if voice_intake_claim is not None and client_turn_id is None:
            raise ValueError("voice_intake_claim requires client_turn_id")
        # Computed OUTSIDE the write transaction on purpose: it reads every
        # PCM sample, and as a Python loop inside `with connection:` it
        # held SQLite's single writer lock for as long as the utterance was
        # long — the shape behind every "database is locked" report. The WAV
        # write below stays inside deliberately: it needs the turn id the
        # insert returns, and moving it out would let a committed row claim
        # audio that does not exist.
        peaks = _peaks_from_pcm(audio) if audio is not None else None
        archive_path: Path | None = None
        recording = emotion_recording
        can_anchor = (
            recording is not None
            and role == "user" and modality == "voice" and emotion_parent_words(text)
            and session_id == recording.session_id
            and client_turn_id == recording.client_turn_id
            and voice_intake_claim == recording.claim
            and audio is not None and recording.audio_from(audio, sample_rate) is not None
        )
        anchor = None
        generation = None
        notify = role == "user" and any(policy.on_user_turn_committed for policy in worker_policies())
        with self._connect() as connection, ExitStack() as publication:
            with _voice_write(connection, enforce_process=voice_intake_claim is not None or audio is not None):
                if expected_generation is not None and owner_generation(connection) != expected_generation:
                    raise StaleTranscriptGenerationError("Transcript changed before the write")
                if voice_intake_claim is not None:
                    intake = connection.execute(
                        f"""
                        UPDATE voice_intake
                        SET state = 'transcribed', updated_at = ?
                        WHERE client_turn_id = ?
                          AND state = 'transcribing'
                          AND claim_token = ?
                          AND {_CLAIM_UNTIL} > ?
                        """,
                        (_utc_now(), client_turn_id, voice_intake_claim, time.time()),
                    )
                    if intake.rowcount != 1:
                        raise StaleVoiceIntakeClaimError(
                            "voice intake claim is no longer current"
                        )
                ts = _utc_now()
                presentation_seq = _turn_presentation_seq(
                    connection, session_id, client_turn_id
                )
                observation_state: str | None = None
                seal_current = role == "user" and observation_seal_current(connection, self.data_dir)
                if role == "user":
                    if matches_never_store(connection, text):
                        observation_state = "recorded"
                    elif pending_observation or (
                        modality == "text"
                        and (client_turn_id or "").startswith("webrtc-text:")
                    ):
                        observation_state = "pending"
                cursor = connection.execute(
                    """
                    INSERT INTO turns (
                        session_id, ts, role, modality, language, text,
                        client_turn_id, presentation_seq, observation_state
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(client_turn_id) WHERE client_turn_id IS NOT NULL
                    DO NOTHING
                    RETURNING id
                    """,
                    (
                        session_id,
                        ts,
                        role,
                        modality,
                        language,
                        text,
                        client_turn_id,
                        presentation_seq,
                        observation_state,
                    ),
                )
                inserted_row = cursor.fetchone()
                if inserted_row is None:
                    if client_turn_id is None:
                        raise RuntimeError("SQLite did not return a turn id")
                    existing_row = connection.execute(
                        "SELECT id, presentation_seq FROM turns WHERE client_turn_id = ?",
                        (client_turn_id,),
                    ).fetchone()
                    if existing_row is None:
                        raise RuntimeError(
                            "SQLite did not resolve the existing turn id"
                        )
                    return TurnWriteResult(
                        turn_id=cast(int, existing_row["id"]),
                        inserted=False,
                        presentation_seq=cast(int | None, existing_row["presentation_seq"]),
                    )
                turn_id = cast(int, inserted_row["id"])
                if seal_current:
                    _advance_observation_turn_watermark(connection, turn_id)
                if notify:
                    generation = owner_generation(connection)
                if can_anchor and recording is not None and _emotion_intake_matches(connection, recording):
                    anchor = EmotionAnchor(
                        turn_id, session_id, ts, client_turn_id, recording.generation,
                        text, recording,
                    )
                if role == "assistant":
                    _queue_answer_display(connection, session_id, turn_id)
                    _record_birthday_wish(connection, text)

                # Named from the opening line, in the same transaction that
                # records it. A session is therefore never title-less between
                # its first user turn and finalization — which is the window
                # the history browser actually looks at. Assistant turns are
                # excluded here for the same reason they are excluded from
                # the model titler: the companion clearing its throat is not
                # what the conversation is about.
                if role == "user":
                    provisional = provisional_title(text)
                    if (
                        provisional
                        and not _matches_never_store_tx(connection, text)
                        and not _matches_never_store_tx(connection, provisional)
                    ):
                        connection.execute(
                            "UPDATE sessions SET title = ?, title_source = 'provisional' "
                            "WHERE id = ? AND title IS NULL",
                            (provisional, session_id),
                        )

                if audio is not None:
                    relative_path = _wav_archive_name(session_id, turn_id)
                    archive_path = confined_data_path(self.data_dir / relative_path)
                    archive_path.parent.mkdir(parents=True, exist_ok=True)
                    if voice_intake_claim is None:
                        _write_wav(archive_path, audio, sample_rate)
                    else:
                        publish = publication.enter_context(
                            _wav_attempt(archive_path, audio, sample_rate, owns_destination=True),
                        )
                        publish()
                    connection.execute(
                        "UPDATE turns SET audio_path = ?, peaks = ? WHERE id = ?",
                        (relative_path.as_posix(), peaks, turn_id),
                    )
                    if role == "user":
                        connection.execute(
                            "INSERT INTO archived_audio_quality(turn_id) VALUES (?)",
                            (turn_id,),
                        )

        if generation is not None:
            wake_user_commit(self.data_dir, session_id, turn_id, generation)
        if observation_state == "recorded":
            from therapy.observability import telemetry

            telemetry.record_metric(
                "therapy_never_store_suppressions_total",
                1,
                {"table_class": "turn"},
            )
        if role == "user" and archive_path is not None:
            observe_archived_audio(self._quality_archive, wake_root=self._quality_wake_root)
        return TurnWriteResult(
            turn_id=turn_id,
            inserted=True,
            emotion_anchor=anchor,
            presentation_seq=presentation_seq,
        )

    def client_turn_delivered(self, client_turn_id: str | None) -> bool:
        """Whether a non-null client turn id was durably stored."""
        if client_turn_id is None:
            return False
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT 1 FROM turns WHERE client_turn_id = ?
                UNION ALL
                SELECT 1 FROM voice_intake WHERE client_turn_id = ?
                LIMIT 1
                """,
                (client_turn_id, client_turn_id),
            ).fetchone()
        return row is not None

    def stored_client_turn(self, client_turn_id: str) -> StoredClientTurn | None:
        """Return the user text needed to repair replay side effects."""
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT id, session_id, text, language
                FROM turns
                WHERE client_turn_id = ? AND role = 'user'
                LIMIT 1
                """,
                (client_turn_id,),
            ).fetchone()
        if row is None:
            return None
        return StoredClientTurn(
            session_id=cast(str, row["session_id"]),
            text=cast(str, row["text"]),
            language=cast(str, row["language"]),
            turn_id=cast(int, row["id"]),
        )

    def set_turn_audio(
        self,
        session_id: str,
        turn_id: int,
        audio: bytes,
        sample_rate: int = 16000,
        *,
        allowed: Callable[[sqlite3.Connection], bool] | None = None,
        voice_intake_claim: str | None = None,
    ) -> bool:
        """Attach synthesized speech to an assistant turn already recorded as text.

        The assistant's reply text is persisted upstream of TTS, so its spoken
        audio only exists a few processors later. This archives that audio
        against the turn the way `add_turn` does for a user's voice, so a spoken
        reply reads back as voice+text rather than text alone.

        Scoped to assistant turns in this session; anything else is left
        untouched, and empty audio writes nothing. Under `voice_intake_claim` the
        publication also completes every intake the reply answers and records the
        reply published, in the same short fenced transaction (C3 Part 7): no state
        with the audio stored and its intakes still owed is ever committed.

        Raises:
            ValueError: If sample_rate is invalid.
        """
        if sample_rate <= 0:
            raise ValueError("sample_rate must be > 0")
        if not audio:
            return False
        # Same reasoning as `add_turn_once`: the peaks are summarized
        # before the transaction opens, never under the writer lock.
        peaks = _peaks_from_pcm(audio)
        relative_path = _wav_archive_name(session_id, turn_id)
        archive_path = confined_data_path(self.data_dir / relative_path)
        archive_path.parent.mkdir(parents=True, exist_ok=True)
        with (
            self._connect() as connection,
            _wav_attempt(
                archive_path, audio, sample_rate, owns_destination=True,
            ) as publish,
            _voice_write(connection),
        ):
            if allowed and not allowed(connection):
                return False
            row = connection.execute(
                "SELECT role FROM turns WHERE id = ? AND session_id = ?",
                (turn_id, session_id),
            ).fetchone()
            if row is None or row["role"] != "assistant":
                return False
            now = time.time()
            if voice_intake_claim is not None:
                current = connection.execute(
                    f"""
                    SELECT COUNT(*) AS intake_count,
                           SUM(claim_token = ? AND {_CLAIM_UNTIL} > ?) AS owned_count
                    FROM voice_intake
                    WHERE assistant_turn_id = ? AND state = 'transcribed'
                    """,
                    (voice_intake_claim, now, turn_id),
                ).fetchone()
                if (
                    current is None
                    or cast(int, current["intake_count"]) == 0
                    or current["owned_count"] != current["intake_count"]
                ):
                    raise StaleVoiceIntakeClaimError("voice reply artifact claim is no longer current")
            publish()
            connection.execute(
                "UPDATE turns SET audio_path = ?, peaks = ? WHERE id = ?",
                (relative_path.as_posix(), peaks, turn_id),
            )
            if voice_intake_claim is not None:
                _complete_published_reply(
                    connection, turn_id, _UNDER_THE_CLAIM, claim_token=voice_intake_claim, now=now,
                )
        return True

    def turn_audio_path(self, session_id: str, turn_id: int) -> Path | None:
        """Absolute path to a turn's archived WAV, or None.

        The path is resolved from the turn's own stored (relative)
        `audio_path` — the caller supplies only ids, never a path, so the
        review UI cannot request a file outside the archive. Returns None
        when the turn is not in this session, has no audio, or the file is
        gone; the resolved path is confirmed to sit under the audio archive
        as defense in depth.
        """
        archive = self._turn_audio_archive(session_id, turn_id)
        return Path(archive.path) if archive is not None else None

    def merged_user_turn_audio(self, session_id: str, turn_ids: Sequence[int]) -> bytes | None:
        """One WAV of these user turns' recordings, end to end in the order named.

        Joined sample for sample with nothing between them, so its length is the sum
        of theirs. A piece archived at another rate is converted to the first piece's
        rate, and a stereo one mixed down to mono. None when any turn is not a user
        turn of this session with an archive on disk.

        Raises:
            ValueError: If an archive is not 16-bit PCM WAV.
        """
        import numpy as np

        marks = ", ".join("?" for _ in turn_ids)
        with self._connect() as connection:
            rows = {
                cast(int, row["id"]): row
                for row in connection.execute(
                    f"SELECT id, role, audio_path FROM turns WHERE session_id = ? AND id IN ({marks})",  # noqa: S608 - placeholders match the caller's ids
                    (session_id, *turn_ids),
                )
            }
        paths: list[str] = []
        for turn_id in turn_ids:
            row = rows.get(turn_id)
            archive = self._turn_archive(row["audio_path"]) if row is not None and row["role"] == "user" else None
            if archive is None:
                return None
            paths.append(archive.path)
        rate = 0
        pieces: list[bytes] = []
        for path in paths:
            try:
                with wave.open(path, "rb") as source:
                    if source.getsampwidth() != 2 or source.getcomptype() != "NONE":
                        raise ValueError("archived audio is not 16-bit PCM")
                    piece_rate, channels = source.getframerate(), source.getnchannels()
                    frames = source.readframes(source.getnframes())
            except FileNotFoundError:
                return None
            except (wave.Error, EOFError) as failure:
                raise ValueError("archived audio is not a readable WAV") from failure
            rate = rate or piece_rate
            if channels == 1 and piece_rate == rate:
                pieces.append(frames)
                continue
            samples = np.frombuffer(frames, dtype="<i2").reshape(-1, channels).mean(axis=1)
            if piece_rate != rate:
                import soxr

                samples = soxr.resample(samples, piece_rate, rate)
            pieces.append(np.clip(np.rint(samples), -32768, 32767).astype("<i2").tobytes())
        merged = BytesIO()
        with wave.open(merged, "wb") as target:
            target.setnchannels(1)
            target.setsampwidth(2)
            target.setframerate(rate)
            target.writeframes(b"".join(pieces))
        return merged.getvalue()

    def turn_presentation_seq(self, session_id: str, turn_id: int) -> int | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT presentation_seq FROM turns WHERE session_id = ? AND id = ?",
                (session_id, turn_id),
            ).fetchone()
        return cast(int | None, row["presentation_seq"]) if row is not None else None

    def turn_id_for_client_turn(
        self, session_id: str, client_turn_id: str
    ) -> int | None:
        """Return the durable user turn id for `(session_id, client_turn_id)`, if stored."""
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT id FROM turns
                WHERE session_id = ? AND client_turn_id = ? AND role = 'user'
                LIMIT 1
                """,
                (session_id, client_turn_id),
            ).fetchone()
        return int(row["id"]) if row is not None else None

    def has_earlier_pending_voice_intakes(
        self, session_id: str, before_presentation_seq: int
    ) -> bool:
        """Whether an earlier voice intake is still queued or transcribing."""
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT 1 FROM voice_intake
                WHERE session_id = ?
                  AND presentation_seq < ?
                  AND state IN ('pending_transcription', 'transcribing')
                LIMIT 1
                """,
                (session_id, before_presentation_seq),
            ).fetchone()
        return row is not None

    def turn_audio_metadata(
        self, session_id: str, turn_id: int
    ) -> tuple[int | None, str | None]:
        """Duration and waveform peaks of the committed archive for a live or late publication."""
        had_connection = getattr(self._thread_local, "conn", None) is not None
        try:
            with self._connect() as connection:
                row = connection.execute(
                    "SELECT role, text, audio_path, peaks FROM turns WHERE id = ? AND session_id = ?",
                    (turn_id, session_id),
                ).fetchone()
            if row is not None and _has_reply_framing(row):
                return None, None
            archive = self._turn_archive(row["audio_path"]) if row is not None else None
            raw_peaks = row["peaks"] if row is not None and row["audio_path"] else None
            peaks = raw_peaks if isinstance(raw_peaks, str) and raw_peaks else None
        finally:
            if not had_connection:
                self._invalidate_connection()
        return self._wav_duration_ms(archive), peaks

    def turn_audio_duration_ms(self, session_id: str, turn_id: int) -> int | None:
        """Duration of the committed archive for a live or late publication."""
        duration, _peaks = self.turn_audio_metadata(session_id, turn_id)
        return duration

    def _turn_audio_archive(self, session_id: str, turn_id: int) -> _WaveArchive | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT role, text, audio_path FROM turns WHERE id = ? AND session_id = ?",
                (turn_id, session_id),
            ).fetchone()
        if row is None or _has_reply_framing(row):
            return None
        return self._turn_archive(row["audio_path"])

    def _turn_archive(
        self, relative_path: object, directories: dict[str, str | None] | None = None,
    ) -> _WaveArchive | None:
        if not isinstance(relative_path, str) or not relative_path:
            return None
        try:
            if directories is not None:
                directory, _, name = relative_path.rpartition("/")
                if directory and name not in ("", ".", ".."):
                    if directory not in directories:
                        parent = (self.data_dir / directory).resolve()
                        directories[directory] = (
                            str(parent) if parent.is_relative_to(self._audio_dir.resolve()) else None
                        )
                    prefix = directories[directory]
                    if prefix is not None:
                        path = os.path.join(prefix, name)
                        metadata = os.stat(path, follow_symlinks=False)
                        if stat.S_ISREG(metadata.st_mode):
                            return _WaveArchive.from_stat(path, metadata)
                        if not stat.S_ISLNK(metadata.st_mode):
                            return None

            # Resolve unusual paths and symlink targets with the same containment check
            # used for a single live lookup or audio response.
            resolved = (self.data_dir / relative_path).resolve()
            if not resolved.is_relative_to(self._audio_dir.resolve()):
                return None
            metadata = resolved.stat()
            if stat.S_ISREG(metadata.st_mode):
                return _WaveArchive.from_stat(str(resolved), metadata)
        except (OSError, RuntimeError):
            pass
        return None

    @staticmethod
    def _wav_duration_ms(archive: _WaveArchive | None) -> int | None:
        if archive is None:
            return None
        try:
            return MemoryStore._read_wav_duration_ms(archive)
        except (OSError, RuntimeError):
            return None

    @staticmethod
    @lru_cache(maxsize=2048)
    def _read_wav_duration_ms(archive: _WaveArchive) -> int | None:
        path = Path(archive.path)
        # The directory may have moved since its path was resolved for this transcript.
        if path.resolve() != path:
            raise OSError("Archive path changed during duration lookup")
        with path.open("rb") as source:
            descriptor = source.fileno()
            if _WaveArchive.from_stat(archive.path, os.fstat(descriptor)) != archive:
                raise OSError("Archive changed before the duration read")
            duration = _pcm_wav_duration(source, archive.size)
            if _WaveArchive.from_stat(archive.path, os.fstat(descriptor)) != archive:
                raise OSError("Archive changed during the duration read")
        return duration

    def sessions(self) -> list[RowDict]:
        """Return all sessions, newest first by start time."""
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT id, started_at, ended_at, summary, title, recap,
                       title_source, persona, pinned
                FROM sessions
                ORDER BY started_at DESC, rowid DESC
                """
            ).fetchall()
        return [_row_dict(row) for row in rows]

    def session(self, session_id: str) -> RowDict | None:
        """Return one session's row, or None when the id is unknown."""
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT id, started_at, ended_at, summary, title, recap,
                       title_source, persona, pinned
                FROM sessions
                WHERE id = ?
                """,
                (session_id,),
            ).fetchone()
        return _row_dict(row) if row is not None else None

    def turn_summary_stats(self) -> dict[str, tuple[int, str]]:
        """Per-session `(turn_count, last_turn_text)` in two indexed passes.

        The review list used to call `session_turns()` once per session —
        `1 + S` connections, each dragging every turn row's text and peaks
        blobs out of the database — to read these two fields. Sessions absent
        from the result have no turns.
        """
        with self._connect() as connection:
            counts = dict(
                connection.execute(
                    "SELECT session_id, COUNT(*) FROM turns GROUP BY session_id"
                ).fetchall()
            )
            lasts = {
                row["session_id"]: _row_dict(row)["text"]
                for row in connection.execute(
                    """
                    SELECT session_id, role, language, text FROM turns
                    WHERE id IN
                        (SELECT MAX(id) FROM turns GROUP BY session_id)
                    """
                )
            }
        return {
            session_id: (count, str(lasts.get(session_id, "")))
            for session_id, count in counts.items()
        }

    def viable_voice_intake_counts(self) -> dict[str, int]:
        """Return viable voice-intake counts by session in one aggregate pass."""
        with self._connect() as connection:
            rows = connection.execute(
                f"""
                SELECT session_id, COUNT(*)
                FROM voice_intake
                WHERE {_VIABLE_VOICE_INTAKE_PREDICATE}
                GROUP BY session_id
                """  # noqa: S608 - fixed module-level SQL predicate
            ).fetchall()
        return {str(session_id): int(count) for session_id, count in rows}

    def set_title(self, session_id: str, title: str) -> bool:
        """Set a session's title from a user edit; False if unknown id.

        Latches `title_source` to 'user', which is what stops every later
        generated title — provisional or upgraded — from touching this row.
        """
        with self._connect() as connection:
            with connection:
                cursor = connection.execute(
                    "UPDATE sessions SET title = ?, title_source = 'user' WHERE id = ?",
                    (title, session_id),
                )
        return cursor.rowcount > 0

    def set_pinned(self, session_id: str, pinned: bool) -> bool:
        """Pin or unpin a session; False if the id is unknown."""
        with self._connect() as connection:
            with connection:
                cursor = connection.execute(
                    "UPDATE sessions SET pinned = ? WHERE id = ?",
                    (1 if pinned else 0, session_id),
                )
        return cursor.rowcount > 0

    @_traced_storage("memory", "set_auto_title")
    def set_auto_title(
        self, session_id: str, title: str, *, lease_g: int | None = None
    ) -> None:
        """Write a generated title, unless a person has already named this one.

        Deliberately *not* fill-only: the provisional title taken from the
        opening line is meant to be upgraded once the conversation has enough
        substance to summarise. The only thing that blocks a write is a user
        rename, and that block is permanent — and, for a finalizer, a lease
        revoked since it started (`lease_g`, as `end_session`).
        """
        with self._connect() as connection:
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                if _matches_never_store_tx(connection, title):
                    row = connection.execute(
                        "SELECT lease_g FROM sessions WHERE id = ?", (session_id,)
                    ).fetchone()
                    if row is not None and (
                        lease_g is None or int(row["lease_g"]) == lease_g
                    ):
                        record_session_artifact_state_tx(
                            connection, session_id, "title", "suppressed"
                        )
                    return
                connection.execute(
                    "UPDATE sessions SET title = ?, title_source = 'auto' "
                    "WHERE id = ? AND title_source <> 'user' "
                    "AND (? IS NULL OR lease_g = ?)",
                    (title, session_id, lease_g, lease_g),
                )

    @_traced_storage("memory", "ensure_recap")
    def ensure_recap(
        self, session_id: str, recap: str, *, lease_g: int | None = None
    ) -> None:
        """Fill user-facing recap once, independently of internal summary.

        `lease_g` fences a finalizer's write, as `end_session`.
        """
        with self._connect() as connection:
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                if _matches_never_store_tx(connection, recap):
                    row = connection.execute(
                        "SELECT lease_g FROM sessions WHERE id = ?", (session_id,)
                    ).fetchone()
                    if row is not None and (
                        lease_g is None or int(row["lease_g"]) == lease_g
                    ):
                        record_session_artifact_state_tx(
                            connection, session_id, "recap", "suppressed"
                        )
                    return
                connection.execute(
                    "UPDATE sessions SET recap = COALESCE(recap, ?) "
                    "WHERE id = ? AND (? IS NULL OR lease_g = ?)",
                    (recap, session_id, lease_g, lease_g),
                )

    def search_sessions(self, query: str) -> list[tuple[str, Snippet | None]]:
        """Find conversations matching `query`, best match first.

        Returns each matching session id with the strongest matching line from
        inside it, or None when only the title matched.

        Titles come first, and within each group `bm25` decides: naming a
        conversation is the one deliberate label a person gives it, so a title
        hit outranks any number of passing mentions. The two indexes score
        against different corpora, so their scores are ordered separately rather
        than pretended to be comparable.
        """
        expression = match_expression(query)
        if not expression:
            return []
        with self._connect() as connection:
            lines = connection.execute(
                _SEARCH_TURNS,
                (
                    MATCH_OPEN,
                    MATCH_CLOSE,
                    SNIPPET_ELLIPSIS,
                    SNIPPET_TOKENS,
                    expression,
                ),
            ).fetchall()
            titled = connection.execute(_SEARCH_TITLES, (expression,)).fetchall()

        best: dict[str, Snippet] = {}
        for row in lines:
            # The index may have clipped the framing away from a private snippet.
            if _has_reply_framing(row):
                continue
            session_id = str(row["session_id"])
            if session_id not in best:  # rows arrive best-first
                best[session_id] = snippet_from_marked(
                    str(row["marked"]), str(row["role"])
                )

        by_title = [str(row["session_id"]) for row in titled]
        named = set(by_title)
        return [(session_id, best.get(session_id)) for session_id in by_title] + [
            (session_id, snippet)
            for session_id, snippet in best.items()
            if session_id not in named
        ]

    def reserve_answer_display(
        self, session_id: str, answer_id: int, token: str, generation: str | None = None,
    ) -> DisplayReservation:
        """Give the oldest live display event to exactly one publisher."""
        with self._connect() as connection, _voice_write(connection):
            if generation is not None and generation != owner_generation(connection):
                return "deferred"
            now = _display_wall_time()
            connection.execute(
                """
                UPDATE answer_display_outbox SET state = 'deferred', token = NULL,
                    publisher_owner = NULL, publisher_expires = NULL
                WHERE session_id = ? AND state = 'pending' AND deadline <= ?
                """,
                (session_id, now),
            )
            row = connection.execute(
                "SELECT outbox.state, outbox.token, outbox.publisher_owner, "
                "outbox.publisher_expires, outbox.deadline, turn.presentation_seq "
                "FROM answer_display_outbox AS outbox "
                "JOIN turns AS turn ON turn.id = outbox.answer_id "
                "WHERE outbox.session_id = ? AND outbox.answer_id = ?",
                (session_id, answer_id),
            ).fetchone()
            if row is None:
                return "legacy"
            if row["state"] == "delivered":
                return "delivered"
            if row["state"] == "deferred":
                return "deferred"
            if self._display_publisher_holds(row, now):
                return "reserved" if row["token"] == token else "wait"
            target_seq = cast(int | None, row["presentation_seq"])
            target_seq_null = 1 if target_seq is None else 0
            if connection.execute(
                """
                SELECT 1
                FROM answer_display_outbox AS other
                JOIN turns AS other_turn ON other_turn.id = other.answer_id
                WHERE other.session_id = ? AND other.state = 'pending' AND other.answer_id <> ?
                  AND (
                      (other_turn.presentation_seq IS NULL) < ?
                      OR (
                          (other_turn.presentation_seq IS NULL) = ?
                          AND (
                              (? = 0 AND other_turn.presentation_seq < ?)
                              OR (
                                  (? = 1 OR other_turn.presentation_seq = ?)
                                  AND other.answer_id < ?
                              )
                          )
                      )
                  )
                LIMIT 1
                """,
                (
                    session_id,
                    answer_id,
                    target_seq_null,
                    target_seq_null,
                    target_seq_null,
                    target_seq,
                    target_seq_null,
                    target_seq,
                    answer_id,
                ),
            ).fetchone() is not None:
                return "wait"
            connection.execute(
                "UPDATE answer_display_outbox SET token = ?, publisher_owner = ?, publisher_expires = ? "
                "WHERE answer_id = ?",
                (token, publisher_identity(self.data_dir), row["deadline"], answer_id),
            )
            return "reserved"

    def _display_publisher_holds(self, row: sqlite3.Row, now: float) -> bool:
        if row["token"] is None:
            return False
        owner = row["publisher_owner"]
        # An old-schema reservation has no recoverable owner. Its old
        # deadline still governs when it stops blocking.
        if owner is None:
            return True
        expiry = row["publisher_expires"]
        return isinstance(expiry, (int, float)) and expiry > now and publisher_alive(self.data_dir, owner)

    def recoverable_answer_display(
        self, session_id: str, generation: str, *, before: int | None = None,
    ) -> VoiceReplyWriteResult | None:
        """Read the earliest pending answer if its publisher exited before receipt."""
        with self.read_snapshot(), self._connect() as connection:
            if generation != owner_generation(connection):
                return None
            now = _display_wall_time()
            before_seq: int | None = None
            if before is not None:
                before_row = connection.execute(
                    "SELECT presentation_seq FROM turns WHERE session_id = ? AND id = ?",
                    (session_id, before),
                ).fetchone()
                if before_row is not None:
                    before_seq = cast(int | None, before_row["presentation_seq"])
            before_seq_null = 1 if before_seq is None else 0
            row = connection.execute(
                """
                SELECT outbox.answer_id, outbox.token, outbox.publisher_owner, outbox.publisher_expires
                FROM answer_display_outbox AS outbox
                JOIN turns AS outbox_turn ON outbox_turn.id = outbox.answer_id
                WHERE outbox.session_id = ? AND outbox.state = 'pending' AND outbox.deadline > ?
                  AND (
                      ? IS NULL
                      OR (
                          (outbox_turn.presentation_seq IS NULL) < ?
                          OR (
                              (outbox_turn.presentation_seq IS NULL) = ?
                              AND (
                                  (? = 0 AND outbox_turn.presentation_seq < ?)
                                  OR (
                                      (? = 1 OR outbox_turn.presentation_seq = ?)
                                      AND outbox.answer_id < ?
                                  )
                              )
                          )
                      )
                  )
                ORDER BY (outbox_turn.presentation_seq IS NULL), outbox_turn.presentation_seq, outbox.answer_id
                LIMIT 1
                """,
                (
                    session_id,
                    now,
                    before,
                    before_seq_null,
                    before_seq_null,
                    before_seq_null,
                    before_seq,
                    before_seq_null,
                    before_seq,
                    before,
                ),
            ).fetchone()
            if row is None or row["publisher_owner"] is None or self._display_publisher_holds(row, now):
                return None
            return _stored_answer(connection, cast(int, row["answer_id"]), inserted=False, verdict="lost")

    def defer_orphaned_promoted_displays(
        self,
        session_id: str,
        *,
        before_answer_id: int | None = None,
        expected_generation: str | None = None,
        should_defer: Callable[[], bool] | None = None,
        hosting_guard: Callable[[], AbstractContextManager[object]] | None = None,
    ) -> int:
        """Defer pending crash-promoted display entries when no host can recover them.

        Only reconciles unreserved (`token IS NULL`) stream-takeover rows
        (`interrupted_reason IN ('publisher_lost', 'lease_expired')`) whose
        stamped `publisher_owner` is dead, leaving live-publisher rows and
        non-promoted replies untouched. When `hosting_guard` is provided, it is
        entered strictly after acquiring `_voice_write` and locating orphaned
        rows, and held across `should_defer()`, the `UPDATE`, and the explicit
        `connection.commit()` so a host cannot register between the deferral
        decision and durable visibility.
        """
        with self._connect() as connection, _voice_write(connection):
            if (
                expected_generation is not None
                and expected_generation != owner_generation(connection)
            ):
                return 0
            before_seq: int | None = None
            if before_answer_id is not None:
                before_row = connection.execute(
                    "SELECT presentation_seq FROM turns WHERE session_id = ? AND id = ?",
                    (session_id, before_answer_id),
                ).fetchone()
                if before_row is not None:
                    before_seq = cast(int | None, before_row["presentation_seq"])
            before_seq_null = 1 if before_seq is None else 0
            rows = connection.execute(
                """
                SELECT outbox.answer_id, outbox.publisher_owner
                FROM answer_display_outbox AS outbox
                JOIN turns AS outbox_turn ON outbox_turn.id = outbox.answer_id
                WHERE outbox.session_id = ?
                  AND outbox.state = 'pending'
                  AND outbox.token IS NULL
                  AND outbox.publisher_owner IS NOT NULL
                  AND outbox_turn.interrupted_reason IN ('publisher_lost', 'lease_expired')
                  AND (
                      ? IS NULL
                      OR (
                          (outbox_turn.presentation_seq IS NULL) < ?
                          OR (
                              (outbox_turn.presentation_seq IS NULL) = ?
                              AND (
                                  (? = 0 AND outbox_turn.presentation_seq < ?)
                                  OR (
                                      (? = 1 OR outbox_turn.presentation_seq = ?)
                                      AND outbox.answer_id < ?
                                  )
                              )
                          )
                      )
                  )
                """,
                (
                    session_id,
                    before_answer_id,
                    before_seq_null,
                    before_seq_null,
                    before_seq_null,
                    before_seq,
                    before_seq_null,
                    before_seq,
                    before_answer_id,
                ),
            ).fetchall()
            orphaned_ids = [
                cast(int, row["answer_id"])
                for row in rows
                if not publisher_alive(self.data_dir, cast(str, row["publisher_owner"]))
            ]
            if not orphaned_ids:
                return 0
            with hosting_guard() if hosting_guard is not None else nullcontext():
                if should_defer is not None and not should_defer():
                    return 0
                placeholders = ", ".join("?" for _ in orphaned_ids)
                updated = connection.execute(
                    f"""
                    UPDATE answer_display_outbox
                    SET state = 'deferred', token = NULL,
                        publisher_owner = NULL, publisher_expires = NULL
                    WHERE session_id = ? AND state = 'pending' AND token IS NULL
                      AND answer_id IN ({placeholders})
                    """,  # noqa: S608 - placeholders match bounded orphaned answer ids
                    (session_id, *orphaned_ids),
                )
                count = updated.rowcount
                if count:
                    # Commit while still inside both `write_fence.durable()` and
                    # `hosting_guard` so a slot attaching next never observes an
                    # uncommitted pending row that is about to turn deferred.
                    connection.commit()
                return count

    def conversation_marks(self, session_id: str) -> tuple[int, int]:
        """The newest turn id and intake ordinal of a session, 0 for none."""
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT (SELECT COALESCE(MAX(id), 0) FROM turns WHERE session_id = ?),
                       (SELECT COALESCE(MAX(session_ordinal), 0) FROM voice_intake
                        WHERE session_id = ?)
                """,
                (session_id, session_id),
            ).fetchone()
            return int(row[0]), int(row[1])

    def holds_conversation_marks(self, session_id: str, turn_id: int, ordinal: int) -> bool:
        """Whether this session still holds the turn and intake an earlier read ended on."""
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT (? = 0 OR EXISTS (SELECT 1 FROM turns WHERE session_id = ? AND id = ?))
                   AND (? = 0 OR EXISTS (SELECT 1 FROM voice_intake
                                         WHERE session_id = ? AND session_ordinal = ?))
                """,
                (turn_id, session_id, turn_id, ordinal, session_id, ordinal),
            ).fetchone()
            return bool(row[0])

    def publication_watermark(self, session_id: str) -> int:
        """Highest queued answer ID visible in the caller's read snapshot."""
        with self._connect() as connection:
            row = connection.execute(
                "SELECT COALESCE(MAX(answer_id), 0) FROM answer_display_outbox WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            return int(row[0])

    def transcript_generation(self) -> str:
        with self._connect() as connection:
            return owner_generation(connection)

    def presentation_generation(self, session_id: str, answer_turn_id: int) -> str | None:
        """Read an answer's membership and generation from the same snapshot."""
        with self.read_snapshot(), self._connect() as connection:
            answer = connection.execute(
                "SELECT 1 FROM turns WHERE session_id = ? AND id = ? AND role = 'assistant'",
                (session_id, answer_turn_id),
            ).fetchone()
            return None if answer is None else owner_generation(connection)

    def _check_turn_admission_in_conn(
        self,
        connection: sqlite3.Connection,
        session_id: str,
        expected_generation: str,
    ) -> tuple[str, int, int]:
        from therapy.database import owner_memory_revision as db_owner_memory_revision

        live_gen = owner_generation(connection)
        if live_gen != expected_generation:
            raise StaleTranscriptGenerationError(
                "Transcript changed before provider dispatch"
            )
        if _session_deleted(connection, session_id):
            raise AnswerMembershipConflict(
                "Conversation deleted before provider dispatch"
            )
        row = connection.execute(
            "SELECT 1 FROM sessions WHERE id = ?", (session_id,)
        ).fetchone()
        if row is None:
            raise AnswerMembershipConflict(
                "Conversation deleted before provider dispatch"
            )
        return db_owner_memory_revision(connection)

    def verify_turn_admission(
        self, session_id: str, expected_generation: str
    ) -> tuple[str, int, int]:
        """Atomically verify generation, session membership, and live memory revision under BEGIN IMMEDIATE."""
        # Acquire write intent BEFORE reading via BEGIN IMMEDIATE (honoring
        # SQLite busy_timeout across concurrent writers instead of failing on a
        # deferred read-to-write upgrade with immediate SQLITE_BUSY).
        token = _snapshot_immediate.set(True)
        try:
            with self.read_snapshot(), self._connect() as connection:
                return self._check_turn_admission_in_conn(
                    connection, session_id, expected_generation
                )
        finally:
            _snapshot_immediate.reset(token)

    @contextmanager
    def hold_memory_revision_guard(self) -> Generator[tuple[str, int, int] | None, None, None]:
        """Hold the memory revision stable at voice handoff, or yield None if a writer is active."""
        from therapy.database import owner_memory_revision as db_owner_memory_revision

        with self._connect() as connection, sqlite_busy_timeout(connection, 50):
            try:
                connection.execute("BEGIN IMMEDIATE")
            except sqlite3.OperationalError as exc:
                if not sqlite_contention(exc):
                    raise
                yield None
                return
            try:
                yield db_owner_memory_revision(connection)
            finally:
                if getattr(self._thread_local, "conn", None) is connection:
                    connection.rollback()

    @contextmanager
    def hold_responder_handoff(
        self, session_id: str, expected_generation: str
    ) -> Generator[tuple[str, int, int], None, None]:
        """Hold an off-loop BEGIN IMMEDIATE admission lock across responder entry.

        Verifies transcript generation, session membership, and live owner
        memory revision under ``BEGIN IMMEDIATE``, then keeps the SQLite
        RESERVED write lock held until the caller exits the context (rolling
        back cleanly). Callers must run this off the event loop and release it
        immediately after the responder has accepted the payload and before
        awaiting provider I/O.
        """
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                yield self._check_turn_admission_in_conn(
                    connection, session_id, expected_generation
                )
            finally:
                if getattr(self._thread_local, "conn", None) is connection:
                    connection.rollback()

    def confirm_responder_handoff(
        self, session_id: str, expected_generation: str
    ) -> tuple[str, int, int]:
        """Final off-loop BEGIN IMMEDIATE verification right before responder invocation."""
        with self.hold_responder_handoff(session_id, expected_generation) as rev:
            return rev

    def pending_http_display_token(self, session_id: str, answer_id: int, generation: str | None) -> str | None:
        """Replay a negotiated HTTP receipt from this publisher, without extending the bound."""
        with self.read_snapshot(), self._connect() as connection:
            if generation != owner_generation(connection):
                return None
            row = connection.execute(
                """
                SELECT token, publisher_owner FROM answer_display_outbox
                WHERE session_id = ? AND answer_id = ? AND state = 'pending'
                  AND deadline > ? AND publisher_expires > ? AND token LIKE 'http:%'
                """,
                (session_id, answer_id, _display_wall_time(), _display_wall_time()),
            ).fetchone()
            if row is None or row["publisher_owner"] != publisher_identity(self.data_dir):
                return None
            return cast(str, row["token"])

    def acknowledge_answer_display(
        self, session_id: str, answer_id: int, token: str, generation: str | None = None, *,
        allow_repeat: bool = False,
    ) -> bool:
        """Record a receipt once. A different or retired publisher has no authority."""
        with self._connect() as connection, _voice_write(connection):
            if generation is not None and generation != owner_generation(connection):
                return False
            result = connection.execute(
                """
                UPDATE answer_display_outbox SET state = 'delivered'
                WHERE session_id = ? AND answer_id = ? AND token = ? AND state = 'pending'
                  AND deadline > ?
                """,
                (session_id, answer_id, token, _display_wall_time()),
            )
            if result.rowcount == 1:
                return True
            return allow_repeat and connection.execute(
                """
                SELECT 1 FROM answer_display_outbox
                WHERE session_id = ? AND answer_id = ? AND token = ? AND state = 'delivered'
                """,
                (session_id, answer_id, token),
            ).fetchone() is not None

    def release_answer_display(
        self, session_id: str, answer_id: int, token: str, generation: str,
    ) -> None:
        """Withdraw a failed handoff without changing the delivery deadline."""
        with self._connect() as connection, _voice_write(connection):
            if generation != owner_generation(connection):
                return
            connection.execute(
                """
                UPDATE answer_display_outbox
                SET token = NULL, publisher_owner = NULL, publisher_expires = NULL
                WHERE session_id = ? AND answer_id = ? AND token = ? AND state = 'pending'
                """,
                (session_id, answer_id, token),
            )

    def retry_reconnect_failure(
        self, session_id: str, user_turn_id: int, failed_turn_id: int,
    ) -> bool:
        """Open one new bounded epoch for the current processing disposition."""
        with self._connect() as connection, _voice_write(connection):
            updated = connection.execute(
                """
                UPDATE turns AS question
                SET reconnect_failure_turn = NULL, reconnect_attempt_count = 0,
                    reconnect_attempt_token = NULL, reconnect_attempt_expires = NULL,
                    reconnect_refund_until = NULL
                WHERE question.id = ? AND question.session_id = ? AND question.role = 'user'
                  AND question.reconnect_failure_turn = ?
                  AND question.reconnect_history_settled = 0 AND question.covered_by_reply IS NULL
                  AND NOT EXISTS (SELECT 1 FROM turns WHERE answers_turn_id = question.id)
                """,
                (user_turn_id, session_id, failed_turn_id),
            )
            return updated.rowcount == 1

    def retire_exhausted_reconnect_answer(
        self, session_id: str, *, turn_id: int | None = None,
        expected_generation: str | None = None, track_display: bool | None = None,
        reap_queue_display: bool | Callable[[], bool] = True,
    ) -> tuple[int, str] | None:
        """Settle the exhausted head if its last admitted worker died."""
        with self._promoted_commits() as promoted, self._connect() as connection:
            account_id = self._account_id_for_active_streams(connection, session_id=session_id)
            with _voice_write(connection):
                if expected_generation is not None and owner_generation(connection) != expected_generation:
                    return None
                _reap_dead_reply_streams(
                    connection,
                    self.data_dir,
                    session_id=session_id,
                    queue_display=reap_queue_display,
                    account_id=account_id,
                    promoted=promoted,
                )
                expired = connection.execute(
                    f"""
                    SELECT question.id, question.language FROM turns AS question
                    WHERE question.session_id = ? AND question.role = 'user'
                      AND (? IS NULL OR question.id = ?)
                      AND question.reconnect_failure_turn IS NULL
                      AND question.reconnect_attempt_count >= ?
                      AND (question.reconnect_attempt_expires IS NULL OR question.reconnect_attempt_expires <= ?)
                      AND question.reconnect_history_settled = 0 AND question.covered_by_reply IS NULL
                      AND NOT EXISTS (SELECT 1 FROM turns WHERE answers_turn_id = question.id)
                      AND NOT ({_active_stream_covers_turn("question")})
                    ORDER BY question.presentation_seq, question.id LIMIT 1
                    """,
                    (session_id, turn_id, turn_id, VOICE_RECOVERY_ATTEMPTS, time.time()),
                ).fetchone()
                if expired is None:
                    return None
                if track_display is None:
                    return _record_reconnect_failure(
                        connection, session_id, cast(int, expired["id"]), cast(str, expired["language"]),
                    )
                with track_display_delivery(track_display):
                    return _record_reconnect_failure(
                        connection, session_id, cast(int, expired["id"]), cast(str, expired["language"]),
                    )

    def is_turn_exhausted(self, session_id: str, turn_id: int) -> bool:
        """Whether an unsettled question used every attempt and holds no live reservation."""
        with self._connect() as connection:
            return connection.execute(
                f"""
                SELECT 1 FROM turns AS question
                WHERE question.id = ? AND question.session_id = ? AND question.role = 'user'
                  AND question.reconnect_failure_turn IS NULL
                  AND question.reconnect_attempt_count >= ?
                  AND (question.reconnect_attempt_expires IS NULL OR question.reconnect_attempt_expires <= ?)
                  AND question.reconnect_history_settled = 0 AND question.covered_by_reply IS NULL
                  AND NOT EXISTS (SELECT 1 FROM turns WHERE answers_turn_id = question.id)
                  AND NOT ({_active_stream_covers_turn("question")})
                """,
                (turn_id, session_id, VOICE_RECOVERY_ATTEMPTS, time.time()),
            ).fetchone() is not None

    def reconnect_answer(self, session_id: str, user_turn_id: int) -> VoiceReplyWriteResult | None:
        """Read the canonical answer to replay when a courtesy loses before admission."""
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT answer.id FROM turns AS question
                JOIN turns AS answer ON answer.id = question.covered_by_reply
                                     OR answer.answers_turn_id = question.id
                WHERE question.id = ? AND question.session_id = ?
                  AND answer.session_id = question.session_id
                """,
                (user_turn_id, session_id),
            ).fetchone()
            if row is None:
                return None
            return _stored_answer(connection, cast(int, row["id"]), inserted=False, verdict="lost")

    def resolved_http_reply(
        self, session_id: str, turn_id: int, generation: str,
    ) -> tuple[VoiceReplyWriteResult | None, bool]:
        """Read canonical membership or an explicit disposition in the same generation."""
        with self.read_snapshot(), self._connect() as connection:
            if owner_generation(connection) != generation:
                raise StaleTranscriptGenerationError("Transcript changed during reply lookup")
            row = connection.execute(
                """
                SELECT COALESCE(question.covered_by_reply, answer.id, question.reconnect_failure_turn) AS reply_id,
                       question.reconnect_failure_turn IS NOT NULL AS failed
                FROM turns AS question
                LEFT JOIN turns AS answer ON answer.answers_turn_id = question.id
                WHERE question.session_id = ? AND question.id = ? AND question.role = 'user'
                """,
                (session_id, turn_id),
            ).fetchone()
            if row is None or row["reply_id"] is None:
                return None, False
            return _stored_answer(connection, row["reply_id"], inserted=False, verdict="lost"), bool(row["failed"])

    def admit_reconnect_answer(
        self, session_id: str, user_turn_id: int, token: str, *,
        hold_seconds: float, refund_window_seconds: float = 0.0, expected_generation: str | None = None,
        oldest_first: bool = False, allow_earlier_pending_voice: bool = False,
        allow_earlier_active_streams: bool = False,
        reap_queue_display: bool | Callable[[], bool] = True,
    ) -> bool:
        """Reserve a reply attempt and retain the first verified-refund horizon."""
        with self._promoted_commits() as promoted, self._connect() as connection:
            account_id = self._account_id_for_active_streams(connection, session_id=session_id)
            with _voice_write(connection):
                if expected_generation is not None and owner_generation(connection) != expected_generation:
                    raise StaleTranscriptGenerationError("Transcript changed before admission")
                now = time.time()
                _reap_dead_reply_streams(
                    connection,
                    self.data_dir,
                    session_id=session_id,
                    queue_display=reap_queue_display,
                    account_id=account_id,
                    now=now,
                    promoted=promoted,
                )
                admitted = connection.execute(
                    f"""
                    UPDATE turns AS question SET reconnect_attempt_count = reconnect_attempt_count + 1,
                        reconnect_attempt_token = ?, reconnect_attempt_expires = ?,
                        reconnect_refund_until = COALESCE(reconnect_refund_until, ?)
                    WHERE question.id = ? AND question.session_id = ? AND question.role = 'user'
                      AND question.reconnect_history_settled = 0 AND question.covered_by_reply IS NULL
                      AND question.reconnect_failure_turn IS NULL
                      AND NOT EXISTS (SELECT 1 FROM turns WHERE answers_turn_id = question.id)
                      AND NOT ({_active_stream_covers_turn("question")})
                      AND question.reconnect_attempt_count < ?
                      AND (question.reconnect_attempt_token IS NULL OR question.reconnect_attempt_expires <= ?)
                      AND (NOT ? OR (
                          NOT EXISTS (
                              SELECT 1 FROM turns AS older
                              WHERE older.session_id = question.session_id AND older.role = 'user'
                                AND (older.presentation_seq, older.id) < (question.presentation_seq, question.id)
                                AND older.reconnect_history_settled = 0 AND older.covered_by_reply IS NULL
                                AND older.reconnect_failure_turn IS NULL
                                AND NOT EXISTS (SELECT 1 FROM turns WHERE answers_turn_id = older.id)
                                AND (NOT ? OR NOT ({_active_stream_covers_turn("older")}))
                          )
                          AND (? OR NOT EXISTS (
                              SELECT 1 FROM voice_intake AS intake
                              WHERE intake.session_id = question.session_id
                                AND intake.presentation_seq < question.presentation_seq
                                AND intake.state IN ('pending_transcription', 'transcribing')
                          ))
                      ))
                    """,  # noqa: S608 - fixed active-stream predicate
                    (
                        token, now + hold_seconds, now + refund_window_seconds,
                        user_turn_id, session_id, VOICE_RECOVERY_ATTEMPTS, now,
                        oldest_first, allow_earlier_active_streams, allow_earlier_pending_voice,
                    ),
                ).rowcount == 1
                if admitted:
                    has_pending_voice = bool(
                        allow_earlier_pending_voice
                        and connection.execute(
                            """
                            SELECT 1 FROM voice_intake AS intake
                            JOIN turns AS question
                              ON question.id = ? AND question.session_id = intake.session_id
                            WHERE intake.session_id = ?
                              AND intake.presentation_seq < question.presentation_seq
                              AND intake.state IN ('pending_transcription', 'transcribing')
                            LIMIT 1
                            """,
                            (user_turn_id, session_id),
                        ).fetchone()
                        is not None
                    )
                    with self._admitted_pending_voice_lock:
                        self._admitted_pending_voice[token] = has_pending_voice
                        if len(self._admitted_pending_voice) > 512:
                            oldest_key = next(iter(self._admitted_pending_voice))
                            self._admitted_pending_voice.pop(oldest_key, None)
        self._maybe_drain_assistant_commit_outbox(session_id=session_id)
        return admitted

    def consume_admitted_pending_voice(self, token: str) -> bool | None:
        """Consume whether an earlier pending voice intake existed inside the admission transaction."""
        with self._admitted_pending_voice_lock:
            return self._admitted_pending_voice.pop(token, None)

    def reconnect_lease_expiry(self, session_id: str, turn_id: int) -> float | None:
        """Read the current reservation, including a reservation on the last attempt."""
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT reconnect_attempt_expires FROM turns
                WHERE session_id = ? AND id = ? AND reconnect_attempt_token IS NOT NULL
                """,
                (session_id, turn_id),
            ).fetchone()
            return None if row is None else cast(float | None, row["reconnect_attempt_expires"])

    def shared_reply_has_retry_capacity(
        self, session_id: str, members: Sequence[int], *, claims: Mapping[str, str] | None = None,
    ) -> bool:
        """Check that a shared group leaves one singleton attempt for each member."""
        with self._connect() as connection:
            return _shared_retry_rows(connection, session_id, members, claims or {}, time.time()) is not None

    def charge_unattributed_shared_failure(
        self, session_id: str, members: Sequence[int], *, claims: Mapping[str, str] | None = None,
    ) -> tuple[int, ...] | None:
        """Charge all still-owned members together and release their recording claims."""
        held = claims or {}
        with self._connect() as connection, _voice_write(connection):
            now = time.time()
            rows = _shared_retry_rows(connection, session_id, members, held, now)
            if rows is None:
                return None
            connection.execute(
                """
                UPDATE turns SET reconnect_attempt_count = reconnect_attempt_count + 1
                WHERE session_id = ? AND id IN (SELECT value FROM json_each(?))
                """,
                (session_id, json.dumps(tuple(members))),
            )
            if held:
                connection.execute(
                    f"""
                    UPDATE voice_intake AS intake
                    SET attempts = attempts + 1, claim_token = NULL, claim_expires_at = NULL,
                        recovery_fenced_headless_token = {_REMEMBER_HEADLESS_FENCE},
                        recovery_phase = 'placement', recovery_due = :placement,
                        recovery_placement_paused_at = CASE WHEN NOT ({_NEXT_IN_SESSION}) THEN :now END,
                        updated_at = :updated
                    WHERE session_id = :session AND client_turn_id IN (SELECT value FROM json_each(:members))
                    """,  # noqa: S608 - fixed recovery predicates, inputs bound separately
                    {
                        "session": session_id, "members": json.dumps(tuple(held)),
                        "now": now, "placement": now + _recovery_placement_s(), "updated": _utc_now(),
                    },
                )
            return rows

    def charge_failed_shared_member(
        self, session_id: str, user_turn_id: int, *, language: str,
        reap_queue_display: bool | Callable[[], bool] = True,
    ) -> tuple[int, str] | None:
        """After shared rollback, count only the identified unclaimed write failure."""
        with self._promoted_commits() as promoted, self._connect() as connection:
            account_id = self._account_id_for_active_streams(connection, session_id=session_id)
            with _voice_write(connection):
                _reap_dead_reply_streams(
                    connection,
                    self.data_dir,
                    session_id=session_id,
                    queue_display=reap_queue_display,
                    account_id=account_id,
                    promoted=promoted,
                )
                row = connection.execute(
                    f"""
                    UPDATE turns AS question
                    SET reconnect_attempt_count = reconnect_attempt_count + 1
                    WHERE id = ? AND session_id = ? AND role = 'user'
                      AND reconnect_attempt_token IS NULL AND reconnect_failure_turn IS NULL
                      AND reconnect_history_settled = 0 AND covered_by_reply IS NULL
                      AND reconnect_attempt_count < ?
                      AND NOT EXISTS (SELECT 1 FROM turns WHERE answers_turn_id = question.id)
                      AND NOT ({_active_stream_covers_turn("question")})
                    RETURNING reconnect_attempt_count
                    """,  # noqa: S608 - fixed active-stream predicate
                    (user_turn_id, session_id, VOICE_RECOVERY_ATTEMPTS),
                ).fetchone()
                if row is None or row["reconnect_attempt_count"] < VOICE_RECOVERY_ATTEMPTS:
                    return None
                return _record_reconnect_failure(connection, session_id, user_turn_id, language)

    def release_reconnect_answer(
        self, session_id: str, user_turn_id: int, token: str, *,
        language: str, never_dispatched: bool = False,
        reap_queue_display: bool | Callable[[], bool] = True,
    ) -> tuple[int, str] | None:
        """Release this token, refund verified nondispatch, and settle exhaustion."""
        with self._promoted_commits() as promoted, self._connect() as connection:
            account_id = self._account_id_for_active_streams(connection, session_id=session_id)
            with _voice_write(connection):
                now = time.time()
                _reap_dead_reply_streams(
                    connection,
                    self.data_dir,
                    session_id=session_id,
                    queue_display=reap_queue_display,
                    account_id=account_id,
                    now=now,
                    promoted=promoted,
                )
                if connection.execute(
                    f"""
                    SELECT 1 FROM turns AS question
                    WHERE question.id = ? AND question.session_id = ?
                      AND ({_active_stream_covers_turn("question")})
                    LIMIT 1
                    """,  # noqa: S608 - fixed active-stream predicate
                    (user_turn_id, session_id),
                ).fetchone() is not None:
                    return None
                attempt = connection.execute(
                    """
                    UPDATE turns SET reconnect_attempt_token = NULL, reconnect_attempt_expires = NULL,
                        reconnect_attempt_count = reconnect_attempt_count -
                            CASE WHEN ? AND reconnect_refund_until > ? THEN 1 ELSE 0 END
                    WHERE id = ? AND session_id = ? AND reconnect_attempt_token = ?
                    RETURNING reconnect_attempt_count
                    """,
                    (never_dispatched, now, user_turn_id, session_id, token),
                ).fetchone()
                if attempt is None or attempt["reconnect_attempt_count"] < VOICE_RECOVERY_ATTEMPTS:
                    return None
                return _record_reconnect_failure(connection, session_id, user_turn_id, language)

    def defer_reconnect_reply(self, session_id: str, turn_id: int) -> None:
        """Remember the exact question whose reconnect reply yielded."""
        with self._connect() as connection:
            with _voice_write(connection):
                connection.execute(
                    "UPDATE turns SET reconnect_reply_deferred = 1 "
                    "WHERE session_id = ? AND id = ? AND role = 'user'",
                    (session_id, turn_id),
                )

    def owed_reconnect_reply(
        self, session_id: str, *, turn_id: int | None = None, before_turn_id: int | None = None,
        excluding_turn_ids: tuple[int, ...] = (),
        reap_queue_display: bool | Callable[[], bool] = True,
    ) -> int | None:
        """Find the next uncovered user row outside the voice intake scheduler."""
        sql = """
            SELECT question.id FROM turns AS question
            WHERE question.session_id = ? AND question.role = 'user'
              AND question.reconnect_history_settled = 0
              AND question.covered_by_reply IS NULL
              AND question.reconnect_failure_turn IS NULL
              AND NOT EXISTS (SELECT 1 FROM turns WHERE answers_turn_id = question.id)
              AND NOT EXISTS (
                  SELECT 1 FROM voice_intake
                  WHERE session_id = question.session_id AND client_turn_id = question.client_turn_id
              )
        """
        parameters: tuple[str | int, ...] = (session_id,)
        if turn_id is not None:
            sql += " AND question.id = ?"
            parameters += (turn_id,)
        if before_turn_id is not None:
            sql += """
                AND (question.presentation_seq, question.id) < (
                    SELECT presentation_seq, id FROM turns WHERE session_id = ? AND id = ?
                )
            """
            parameters += (session_id, before_turn_id)
        if excluding_turn_ids:
            placeholders = ", ".join("?" for _ in excluding_turn_ids)
            sql += f" AND question.id NOT IN ({placeholders})"
            parameters += excluding_turn_ids
        with self._promoted_commits() as promoted, self._connect() as connection:
            promoted.extend(
                self._reap_dead_reply_streams_if_needed(
                    connection, session_id=session_id, queue_display=reap_queue_display
                )
            )
            row = connection.execute(sql + " ORDER BY question.presentation_seq, question.id LIMIT 1", parameters).fetchone()
        return None if row is None else cast(int, row["id"])

    def oldest_blocking_user_turn(
        self,
        session_id: str,
        *,
        before_turn_id: int,
        allow_earlier_active_streams: bool = False,
        reap_queue_display: bool | Callable[[], bool] = True,
    ) -> BlockingUserTurn | None:
        """The earlier question that `admit_reconnect_answer(oldest_first=True)` waits behind."""
        with self._promoted_commits() as promoted, self._connect() as connection:
            promoted.extend(
                self._reap_dead_reply_streams_if_needed(
                    connection, session_id=session_id, queue_display=reap_queue_display
                )
            )
            row = connection.execute(
                f"""
                SELECT older.id, older.modality, older.text, older.language,
                       older.presentation_seq, older.client_turn_id,
                       older.reconnect_attempt_count, older.reconnect_attempt_token,
                       older.reconnect_attempt_expires,
                       EXISTS (
                           SELECT 1 FROM voice_intake
                           WHERE session_id = older.session_id
                             AND client_turn_id = older.client_turn_id
                       ) AS intake_owned,
                       ({_active_stream_covers_turn("older")}) AS has_active_stream
                FROM turns AS question
                JOIN turns AS older ON older.session_id = question.session_id
                WHERE question.id = ? AND question.session_id = ?
                  AND older.role = 'user'
                  AND (older.presentation_seq, older.id) < (question.presentation_seq, question.id)
                  AND older.reconnect_history_settled = 0 AND older.covered_by_reply IS NULL
                  AND older.reconnect_failure_turn IS NULL
                  AND NOT EXISTS (SELECT 1 FROM turns WHERE answers_turn_id = older.id)
                  AND (NOT ? OR NOT ({_active_stream_covers_turn("older")}))
                ORDER BY older.presentation_seq, older.id
                LIMIT 1
                """,  # noqa: S608 - fixed active-stream predicate
                (before_turn_id, session_id, allow_earlier_active_streams),
            ).fetchone()
        if row is None:
            return None
        return BlockingUserTurn(
            turn_id=cast(int, row["id"]),
            modality=str(row["modality"]),
            text=str(row["text"] or ""),
            language=str(row["language"] or "en"),
            presentation_seq=cast(int | None, row["presentation_seq"]),
            client_turn_id=cast(str | None, row["client_turn_id"]),
            reconnect_attempt_count=int(row["reconnect_attempt_count"] or 0),
            reconnect_attempt_token=cast(str | None, row["reconnect_attempt_token"]),
            reconnect_attempt_expires=cast(float | None, row["reconnect_attempt_expires"]),
            intake_owned=bool(row["intake_owned"]),
            has_active_stream=bool(row["has_active_stream"]),
        )

    def resolved_http_history(self, session_id: str, before_turn_id: int) -> list[RowDict]:
        """Read prior resolved questions and their replies without other owed work."""
        history, _ = self.resolved_http_history_with_pending_voice(session_id, before_turn_id)
        return history

    def resolved_http_history_with_pending_voice(
        self,
        session_id: str,
        before_turn_id: int,
        *,
        reap_queue_display: bool | Callable[[], bool] = True,
    ) -> tuple[list[RowDict], bool]:
        """Read prior resolved history and whether an earlier pending voice intake exists in the same snapshot."""
        with self._promoted_commits() as promoted, self._connect() as prep_conn:
            promoted.extend(
                self._reap_dead_reply_streams_if_needed(
                    prep_conn, session_id=session_id, queue_display=reap_queue_display
                )
            )
        with self.read_snapshot(), self._connect() as connection:
            rows = connection.execute(
                """
                WITH earlier AS (
                    SELECT question.id, question.covered_by_reply, question.reconnect_failure_turn,
                           question.reconnect_history_settled
                    FROM turns AS question JOIN turns AS target ON target.id = ?
                    WHERE question.session_id = ? AND question.role = 'user'
                      AND (question.presentation_seq, question.id) < (target.presentation_seq, target.id)
                ), resolved AS (
                    SELECT earlier.id, earlier.reconnect_history_settled,
                           COALESCE(earlier.covered_by_reply, earlier.reconnect_failure_turn, answer.id) AS reply_id
                    FROM earlier LEFT JOIN turns AS answer ON answer.answers_turn_id = earlier.id
                )
                SELECT turn.id, turn.role, turn.text, turn.language, turn.presentation_seq,
                       turn.answers_turn_id, turn.covered_by_reply
                FROM turns AS turn
                WHERE turn.session_id = ? AND (
                    turn.id IN (SELECT id FROM resolved WHERE reconnect_history_settled = 1 OR reply_id IS NOT NULL)
                    OR turn.id IN (SELECT reply_id FROM resolved)
                    OR (turn.role = 'assistant' AND turn.id < ? AND turn.answers_turn_id IS NULL)
                )
                ORDER BY turn.id
                """,
                (before_turn_id, session_id, session_id, before_turn_id),
            ).fetchall()
            live_streams = connection.execute(
                f"""
                SELECT stream.stream_id, stream.answers_turn_id, stream.covered_turn_ids_json,
                       stream.presentation_seq, stream.committed_text
                FROM active_reply_streams AS stream
                JOIN turns AS target ON target.id = ? AND target.session_id = stream.session_id
                WHERE stream.session_id = ?
                  AND {_stream_covers_turn_before("stream", "target")}
                ORDER BY stream.presentation_seq ASC, stream.started_at ASC, stream.stream_id ASC
                """,  # noqa: S608 - fixed active-stream predicate
                (before_turn_id, session_id),
            ).fetchall()
            has_pending_voice = (
                connection.execute(
                    """
                    SELECT 1 FROM voice_intake AS intake
                    JOIN turns AS target
                      ON target.id = ? AND target.session_id = intake.session_id
                    WHERE intake.session_id = ?
                      AND intake.presentation_seq < target.presentation_seq
                      AND intake.state IN ('pending_transcription', 'transcribing')
                    LIMIT 1
                    """,
                    (before_turn_id, session_id),
                ).fetchone()
                is not None
            )
            raw = [dict(row) for row in rows]
            if live_streams:
                existing_ids = {
                    cast(int, item["id"]) for item in raw if isinstance(item.get("id"), int)
                }
                existing_answered = {
                    cast(int, item["answers_turn_id"])
                    for item in raw
                    if item.get("role") == "assistant"
                    and isinstance(item.get("answers_turn_id"), int)
                }
                stream_ids = tuple(cast(str, srow["stream_id"]) for srow in live_streams)
                member_placeholders = ", ".join("?" for _ in stream_ids)
                members_by_stream: dict[str, set[int]] = {}
                for mrow in connection.execute(
                    f"SELECT stream_id, turn_id FROM active_reply_stream_members "
                    f"WHERE stream_id IN ({member_placeholders})",  # noqa: S608 - bounded stream placeholders
                    stream_ids,
                ):
                    members_by_stream.setdefault(cast(str, mrow["stream_id"]), set()).add(
                        cast(int, mrow["turn_id"])
                    )
                all_real_ids = set(existing_ids)
                all_real_ids.add(before_turn_id)
                covered_by_stream: dict[str, set[int]] = {}
                for srow in live_streams:
                    sid_key = cast(str, srow["stream_id"])
                    ans_tid = cast(int, srow["answers_turn_id"])
                    covered_raw = cast(
                        list[int], json.loads(cast(str, srow["covered_turn_ids_json"]))
                    )
                    covered_ids = {
                        ans_tid,
                        *(int(cid) for cid in covered_raw),
                        *members_by_stream.get(sid_key, ()),
                    }
                    covered_by_stream[sid_key] = covered_ids
                    all_real_ids.update(covered_ids)
                next_synthetic_id = max(all_real_ids) + 1
                missing_user_cover: dict[int, int] = {}
                projected: list[dict[str, object]] = []
                for srow in live_streams:
                    ans_tid = cast(int, srow["answers_turn_id"])
                    if ans_tid in existing_answered:
                        continue
                    sid_key = cast(str, srow["stream_id"])
                    covered_ids = covered_by_stream[sid_key]
                    synthetic_id = next_synthetic_id
                    next_synthetic_id += 1
                    for cid in covered_ids:
                        if cid not in existing_ids:
                            missing_user_cover[cid] = synthetic_id
                    projected.append(
                        {
                            "id": synthetic_id,
                            "role": "assistant",
                            "text": cast(str, srow["committed_text"]),
                            "presentation_seq": cast(int, srow["presentation_seq"]),
                            "answers_turn_id": ans_tid,
                            "covered_by_reply": None,
                        }
                    )
                if missing_user_cover:
                    m_ids = tuple(sorted(missing_user_cover))
                    placeholders = ", ".join("?" for _ in m_ids)
                    for urow in connection.execute(
                        f"""
                        SELECT question.id, question.role, question.text, question.presentation_seq
                        FROM turns AS question
                        JOIN turns AS target ON target.id = ? AND target.session_id = question.session_id
                        WHERE question.session_id = ? AND question.role = 'user'
                          AND question.id IN ({placeholders})
                          AND (question.presentation_seq, question.id) < (target.presentation_seq, target.id)
                        ORDER BY question.presentation_seq, question.id
                        """,  # noqa: S608 - placeholders match bounded active stream members
                        (before_turn_id, session_id, *m_ids),
                    ):
                        uid = cast(int, urow["id"])
                        raw.append(
                            {
                                "id": uid,
                                "role": urow["role"],
                                "text": urow["text"],
                                "presentation_seq": urow["presentation_seq"],
                                "answers_turn_id": None,
                                "covered_by_reply": missing_user_cover[uid],
                            }
                        )
                raw.extend(projected)
        # Order turns in O(N log N) preserving causal reply order, co-covered
        # presentation_seq groups, and late-arriving voice turns answered separately.
        from bisect import bisect_right

        reply_for_user: dict[int, int] = {}
        min_user_by_reply: dict[int, int] = {}
        user_pseq: dict[int, int] = {}
        user_ids: list[int] = []
        legacy_assistants: list[int] = []
        max_asst_id = 0
        for item in raw:
            tid = item.get("id")
            if not isinstance(tid, int):
                continue
            raw_pseq = item.get("presentation_seq")
            pseq = raw_pseq if isinstance(raw_pseq, int) else tid
            if item.get("role") == "assistant":
                if tid > max_asst_id:
                    max_asst_id = tid
                answered = item.get("answers_turn_id")
                if isinstance(answered, int):
                    reply_for_user[answered] = tid
                else:
                    legacy_assistants.append(tid)
            elif item.get("role") == "user":
                user_ids.append(tid)
                user_pseq[tid] = pseq
                covered = item.get("covered_by_reply")
                if isinstance(covered, int):
                    reply_for_user[tid] = covered
        legacy_assistants.sort()
        user_ids.sort()
        for uid, rid in reply_for_user.items():
            if uid < rid:
                prev_min = min_user_by_reply.get(rid)
                if prev_min is None or uid < prev_min:
                    min_user_by_reply[rid] = uid
        # O(N) inversion detection: track the two highest presentation_seq values
        # seen so far from distinct reply groups.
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

        def _order_key(item: dict[str, object]) -> tuple[int, int, int, int]:
            tid = cast(int, item["id"])
            raw_pseq = item.get("presentation_seq")
            pseq = raw_pseq if isinstance(raw_pseq, int) else tid
            if item.get("role") == "assistant":
                return (tid, 1, pseq, tid)
            rid = reply_for_user.get(tid)
            if rid is not None:
                if tid > rid:
                    return (rid, 2, pseq, tid)
                if rid in late_replies:
                    return (rid, 0, pseq, tid)
                anchor = min_user_by_reply.get(rid, tid)
                return (anchor, 0, pseq, tid)
            leg_idx = bisect_right(legacy_assistants, tid)
            if leg_idx < len(legacy_assistants):
                return (legacy_assistants[leg_idx], 0, pseq, tid)
            return (unanswered_anchor, 0, pseq, tid)

        raw.sort(key=_order_key)
        # Keep assistant turns carrying an earlier reserved presentation_seq
        # (live projected streams or replies finalized after a later turn) in
        # exact presentation_seq order without crossing ahead of any user turn
        # they cover or splitting a late-reply group.
        movable_ids: list[tuple[int, int]] = []
        max_seen_pseq: int | None = None
        for item in raw:
            raw_pseq = item.get("presentation_seq")
            if not isinstance(raw_pseq, int):
                continue
            if (
                item.get("role") == "assistant"
                and max_seen_pseq is not None
                and raw_pseq < max_seen_pseq
            ):
                movable_ids.append((raw_pseq, cast(int, item["id"])))
            if max_seen_pseq is None or raw_pseq > max_seen_pseq:
                max_seen_pseq = raw_pseq
        if movable_ids:
            reply_pseq: dict[int, int] = {
                cast(int, item["id"]): cast(int, item["presentation_seq"])
                for item in raw
                if item.get("role") == "assistant"
                and isinstance(item.get("id"), int)
                and isinstance(item.get("presentation_seq"), int)
            }
            movable_ids.sort()
            for target_pseq, move_tid in movable_ids:
                cur_idx = next(
                    idx
                    for idx, item in enumerate(raw)
                    if item.get("role") == "assistant" and item.get("id") == move_tid
                )
                covered_indices = [
                    idx
                    for idx in range(cur_idx)
                    if raw[idx].get("role") == "user"
                    and isinstance(raw[idx].get("id"), int)
                    and reply_for_user.get(cast(int, raw[idx]["id"])) == move_tid
                ]
                if move_tid in late_replies and covered_indices:
                    group_indices = [*covered_indices, cur_idx]
                    group_start = group_indices[0]
                    dest_idx = group_start
                    for idx in range(group_start):
                        other = raw[idx]
                        other_raw_pseq = other.get("presentation_seq")
                        if not isinstance(other_raw_pseq, int):
                            continue
                        other_eff_pseq = other_raw_pseq
                        if other.get("role") == "user":
                            oid = other.get("id")
                            other_rid = (
                                reply_for_user.get(oid) if isinstance(oid, int) else None
                            )
                            if other_rid is not None and other_rid in late_replies:
                                other_eff_pseq = reply_pseq.get(other_rid, other_raw_pseq)
                        if other_eff_pseq > target_pseq:
                            dest_idx = idx
                            break
                    if dest_idx < group_start:
                        while dest_idx > 0:
                            prev = raw[dest_idx - 1]
                            if prev.get("role") != "user":
                                break
                            prev_id = prev.get("id")
                            if not isinstance(prev_id, int):
                                break
                            prev_rid = reply_for_user.get(prev_id)
                            if prev_rid is None or prev_id >= prev_rid:
                                break
                            prev_reply_pseq = reply_pseq.get(prev_rid)
                            if prev_reply_pseq is None or prev_reply_pseq <= target_pseq:
                                break
                            dest_idx -= 1
                        group_set = set(group_indices)
                        group_items = [raw[idx] for idx in group_indices]
                        raw = (
                            [raw[idx] for idx in range(dest_idx) if idx not in group_set]
                            + group_items
                            + [
                                raw[idx]
                                for idx in range(dest_idx, len(raw))
                                if idx not in group_set
                            ]
                        )
                    continue
                floor_idx = covered_indices[-1] + 1 if covered_indices else 0
                dest_idx = cur_idx
                for idx in range(floor_idx, cur_idx):
                    other = raw[idx]
                    other_raw_pseq = other.get("presentation_seq")
                    if not isinstance(other_raw_pseq, int):
                        continue
                    other_eff_pseq = other_raw_pseq
                    if other.get("role") == "user":
                        oid = other.get("id")
                        other_rid = reply_for_user.get(oid) if isinstance(oid, int) else None
                        if other_rid is not None and other_rid in late_replies:
                            other_eff_pseq = reply_pseq.get(other_rid, other_raw_pseq)
                    if other_eff_pseq > target_pseq:
                        dest_idx = idx
                        break
                if dest_idx < cur_idx:
                    raw.insert(dest_idx, raw.pop(cur_idx))
        history: list[RowDict] = []
        for item in raw:
            text = str(item["text"])
            if item["role"] == "assistant":
                text = _visible_answer(text, str(item.get("language")))
            history.append({"role": str(item["role"]), "text": text})
        return history, has_pending_voice

    def active_later_reconnect_turn_ids(
        self, session_id: str, after_pseq: int
    ) -> tuple[int, ...]:
        """Return unanswered user turns accepted after `after_pseq` with an active HTTP/reconnect reservation."""
        now = time.time()
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT id FROM turns AS question
                WHERE question.session_id = ?
                  AND question.role = 'user'
                  AND question.presentation_seq > ?
                  AND question.reconnect_history_settled = 0
                  AND question.covered_by_reply IS NULL
                  AND question.reconnect_failure_turn IS NULL
                  AND NOT EXISTS (
                      SELECT 1 FROM turns AS ans WHERE ans.answers_turn_id = question.id
                  )
                  AND question.reconnect_attempt_token IS NOT NULL
                  AND question.reconnect_attempt_expires > ?
                ORDER BY question.presentation_seq ASC, question.id ASC
                """,
                (session_id, after_pseq, now),
            ).fetchall()
        return tuple(int(row["id"]) for row in rows)

    def unanswered_later_text_turns(
        self, session_id: str, after_pseq: int
    ) -> list[RowDict]:
        """Return unanswered, unreserved typed user turns accepted after `after_pseq`."""
        now = time.time()
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT id, session_id, ts, role, modality, language, text,
                       presentation_seq
                FROM turns AS question
                WHERE question.session_id = ?
                  AND question.role = 'user'
                  AND question.modality = 'text'
                  AND question.presentation_seq > ?
                  AND question.reconnect_history_settled = 0
                  AND question.covered_by_reply IS NULL
                  AND question.reconnect_failure_turn IS NULL
                  AND NOT EXISTS (
                      SELECT 1 FROM turns AS ans WHERE ans.answers_turn_id = question.id
                  )
                  AND (
                      question.reconnect_attempt_token IS NULL
                      OR question.reconnect_attempt_expires <= ?
                  )
                ORDER BY question.presentation_seq ASC, question.id ASC
                """,
                (session_id, after_pseq, now),
            ).fetchall()
        return [_row_dict(row) for row in rows]

    def session_turns(self, session_id: str) -> list[RowDict]:
        """Return a session's turns in durable insertion order.

        This is causal order -- a reply follows exactly what had been stored
        when it was archived -- which is what model context must rebuild.
        """
        query = (
            _SESSION_TURNS_CAUSAL_PROJECTION
            if _include_causal_fields.get()
            else _SESSION_TURNS_BY_INSERTION
        )
        return self._session_turn_rows(query, session_id)

    def session_turns_with_causal_fields(self, session_id: str) -> list[RowDict]:
        """Return durable turns with presentation_seq and reply linkage in one snapshot."""
        token = _include_causal_fields.set(True)
        try:
            return self.session_turns(session_id)
        finally:
            _include_causal_fields.reset(token)

    def session_turns_with_emotion_anchors(
        self, session_id: str, anchors: tuple[EmotionAnchor, ...],
    ) -> tuple[list[RowDict], frozenset[int]]:
        """Read the normal context and confirm its note anchors in one snapshot."""
        with self._connect() as connection, connection:
            connection.execute("BEGIN")
            rows = connection.execute(_SESSION_TURNS_CAUSAL_PROJECTION, (session_id,)).fetchall()
            generation = owner_generation(connection)
        by_id = {row["id"]: row for row in rows}
        confirmed: set[int] = set()
        for anchor in anchors:
            row = by_id.get(anchor.turn_id)
            if (
                row is not None and anchor.generation == generation and anchor.session_id == session_id
                and row["role"] == "user" and row["modality"] == "voice"
                and row["ts"] == anchor.ts and row["client_turn_id"] == anchor.client_turn_id
                and row["text"] == anchor.words
            ):
                confirmed.add(anchor.turn_id)
        return [_row_dict(row) for row in rows], frozenset(confirmed)

    def session_transcript(
        self, session_id: str, *, limit: int | None = None, include_audio_duration: bool = True,
        after: int | None = None, naming: Collection[int] = (), before: int | None = None,
    ) -> list[RowDict]:
        """Return a session's turns in the order they entered the conversation.

        AC-3: an utterance accepted before a reply was archived reads before
        that reply, however late its words were decoded. A limit selects a tail
        window. Presentation can include the duration read from each WAV header.
        `after` keeps the turns stored after that id, plus those `naming` lists.

        A user turn one reply answers together with others carries that reply's id
        as `covered_by_reply`, the newest of them too, which the store links
        through the reply's `answers_turn_id` instead.
        """
        if limit is not None and limit < 1:
            raise ValueError("limit must be positive")
        with self._connect() as connection:
            if after is not None:
                rows = connection.execute(
                    _SESSION_PRESENTATION_WITH_RETRY
                    + "AND (turns.id > ? OR turns.id IN (SELECT value FROM json_each(?))) "
                    + "ORDER BY turns.presentation_seq ASC, turns.id ASC",
                    (session_id, session_id, after, json.dumps(list(naming))),
                ).fetchall()
            elif before is not None and limit is not None:
                rows = connection.execute(
                    _SESSION_PRESENTATION_WITH_RETRY
                    + "AND turns.presentation_seq < ? "
                    + "ORDER BY turns.presentation_seq DESC, turns.id DESC LIMIT ?",
                    (session_id, session_id, before, limit),
                ).fetchall()
                rows.reverse()
            elif limit is None:
                rows = connection.execute(
                    _SESSION_TURNS_BY_PRESENTATION, (session_id, session_id),
                ).fetchall()
            else:
                rows = connection.execute(
                    _RECENT_SESSION_TURNS_BY_PRESENTATION, (session_id, session_id, limit),
                ).fetchall()
                rows.reverse()
            shared_answers = dict(connection.execute(
                """
                SELECT answers_turn_id, id FROM turns
                WHERE answers_turn_id IS NOT NULL AND id IN (
                    SELECT covered_by_reply FROM turns
                    WHERE session_id = ? AND covered_by_reply IS NOT NULL
                )
                """,
                (session_id,),
            ).fetchall())
        transcript = [_row_dict(row) for row in rows]
        directories: dict[str, str | None] = {}
        for row in transcript:
            if row["retry_user_turn_id"] is None:
                del row["retry_user_turn_id"]
            if row["covered_by_reply"] is None and row["role"] == "user":
                row["covered_by_reply"] = shared_answers.get(row["id"])
            if row["covered_by_reply"] is None:
                del row["covered_by_reply"]
            if include_audio_duration and row["audio_path"]:
                duration = self._wav_duration_ms(self._turn_archive(row["audio_path"], directories))
                if duration is not None:
                    row["audio_duration_ms"] = duration
        return transcript

    def _session_turn_rows(
        self, query: str, session_id: str, *, limit: int | None = None,
    ) -> list[RowDict]:
        """Run one of the fixed session-turn projections."""
        parameters = (session_id,) if limit is None else (session_id, limit)
        with self._connect() as connection:
            rows = connection.execute(query, parameters).fetchall()
        return [_row_dict(row) for row in (rows if limit is None else reversed(rows))]

    def recent_summaries(self, limit: int = 10) -> list[RowDict]:
        """Return recent ended-session summaries in reading order."""
        if limit < 0:
            raise ValueError("limit must be >= 0")
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT started_at, ended_at, summary
                FROM sessions
                WHERE ended_at IS NOT NULL AND summary IS NOT NULL
                ORDER BY started_at DESC, rowid DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [_row_dict(row) for row in reversed(rows)]

    def episodic_summaries(self) -> list[RowDict]:
        """Return all active episodic summaries for relevance retrieval."""
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT id, started_at, ended_at, summary, recap
                FROM sessions
                WHERE ended_at IS NOT NULL AND summary IS NOT NULL
                ORDER BY started_at DESC, rowid DESC
                """
            ).fetchall()
        return [_row_dict(row) for row in rows]

    def upsert_fact(self, statement: str, kind: str = "observation") -> None:
        """Reject retired Phase-2 flat-fact writes."""
        del statement, kind
        raise RuntimeError("flat facts are retired; use UserModel graph writes")

    @property
    def db_path(self) -> Path:
        """Expose the product database path for maintenance tooling."""
        return self._db_path

    def checkpoint(self, *, wal_escalation_bytes: int = 16 * 1024 * 1024) -> None:
        """Truncate the product-database WAL off the hot path.

        AC-1 P1-a sets `wal_autocheckpoint=0` on every connection so no
        connect/close path ever `fsync`s; this `MAINTENANCE`-class job is the
        only thing that checkpoints `therapy.db`, keeping the WAL bounded by
        size rather than by a silent per-call flush. Uses a fresh connection so
        it runs even when the per-thread cache is mid-transaction.
        """
        with sqlite3.connect(
            confined_sqlite_path(self._db_path), timeout=CONNECT_TIMEOUT_S
        ) as connection:
            connection.execute("PRAGMA wal_checkpoint(PASSIVE)")
            if self._wal_bytes() > wal_escalation_bytes:
                connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")

    def _wal_bytes(self) -> int:
        """Current WAL size in bytes, or 0 when no WAL file is present."""
        wal_path = self._db_path.with_suffix(self._db_path.suffix + "-wal")
        try:
            return wal_path.stat().st_size
        except OSError:
            return 0

    def facts(self) -> list[RowDict]:
        """Reject retired Phase-2 flat-fact reads."""
        raise RuntimeError("flat facts are retired; use UserModel.nodes")

    def emotion_anchor(
        self, turn_id: int, client_turn_id: str | None = None
    ) -> EmotionAnchor | None:
        """Bind a reading to a stored user message; None if it is not one.

        With `client_turn_id`, the message must be the one that recording made.
        """
        with self._connect() as connection, connection:
            connection.execute("BEGIN")
            row = connection.execute(
                "SELECT session_id, ts, client_turn_id, text FROM turns WHERE id = ? AND role = 'user'",
                (turn_id,),
            ).fetchone()
            generation = owner_generation(connection)
        if row is None:
            return None
        if client_turn_id is not None and row["client_turn_id"] != client_turn_id:
            return None
        return EmotionAnchor(
            turn_id, row["session_id"], row["ts"], row["client_turn_id"], generation, row["text"]
        )

    @_traced_storage("memory", "add_emotion_reading")
    def add_emotion_reading(
        self,
        message: int | EmotionAnchor,
        record: Mapping[str, object],
        *,
        max_threads: int,
    ) -> int | None:
        """Store SER's record for a user message, unchanged; None if it cannot belong.

        `message` is a turn id for a reading of the message as it is now, or the
        anchor taken when the reading was bound to it: the anchor is checked in
        the insert's own transaction, so a reading of a message deleted or
        replaced since is not stored. A record without its identity or thread
        setting is not stored either.
        """
        identity = [record.get(name) for name in EMOTION_READING_IDENTITY]
        if not all(isinstance(value, str) and value for value in identity):
            return None
        if type(max_threads) is not int or max_threads < 1:
            return None
        with self._connect() as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            if isinstance(message, EmotionAnchor):
                if owner_generation(connection) != message.generation:
                    return None
                if message.recording is not None and not _emotion_intake_matches(
                    connection, message.recording, require_claim=False,
                ):
                    return None
                turn_id = message.turn_id
                belongs = connection.execute(
                    "SELECT 1 FROM turns WHERE id = ? AND role = 'user' AND session_id = ?"
                    " AND ts = ? AND client_turn_id IS ? AND text = ? AND lower(trim(text, ?)) NOT IN ('', '[redacted]')",
                    (turn_id, message.session_id, message.ts, message.client_turn_id, message.words, _SQL_WHITESPACE),
                ).fetchone()
            else:
                turn_id = message
                belongs = connection.execute(
                    "SELECT 1 FROM turns WHERE id = ? AND role = 'user'"
                    " AND lower(trim(text, ?)) NOT IN ('', '[redacted]')",
                    (turn_id, _SQL_WHITESPACE),
                ).fetchone()
            if belongs is None:
                return None
            if not emotion_readings_exist(connection):
                for statement in EMOTION_READINGS_SCHEMA.split(";"):
                    if statement.strip():
                        connection.execute(statement)
            if isinstance(message, EmotionAnchor) and message.recording is not None:
                prior = connection.execute(
                    f"SELECT id FROM {EMOTION_READINGS} WHERE turn_id = ? ORDER BY id LIMIT 1", (turn_id,)
                ).fetchone()
                if prior is not None:
                    return cast(int, prior["id"])
            connection.execute(EMOTION_REDACTION_TRIGGER)
            cursor = connection.execute(
                f"""
                INSERT INTO {EMOTION_READINGS}
                    (turn_id, created_at, {", ".join(EMOTION_READING_IDENTITY)}, max_threads, record)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (turn_id, _utc_now(), *identity, max_threads, json.dumps(dict(record))),
            )
        return cursor.lastrowid

    def emotion_readings(self, turn_id: int) -> list[dict[str, object]]:
        """A message's readings, oldest first, each with SER's record decoded."""
        with self._connect() as connection:
            if not emotion_readings_exist(connection):
                return []
            rows = connection.execute(
                f"SELECT {', '.join(EMOTION_READING_COLUMNS)} FROM {EMOTION_READINGS}"
                " WHERE turn_id = ? ORDER BY id",
                (turn_id,),
            ).fetchall()
        return [{**dict(row), "record": json.loads(row["record"])} for row in rows]

    @staticmethod
    def allocate_presentation_seq(connection: sqlite3.Connection, session_id: str) -> int:
        """Allocate the next `presentation_seq` inside an active SQLite write transaction.

        Counts `turns`, `voice_intake`, and `active_reply_streams` so external
        writers sharing a database never collide with a reserved stream position.
        """
        return _next_presentation_seq(connection, session_id)

    @contextmanager
    def _promoted_commits(
        self, *, deliver: bool = True
    ) -> Generator[list[PromotedStream]]:
        """Dispatch any promoted stream commits only after the enclosing write commits."""
        promoted: list[PromotedStream] = []
        yield promoted
        if deliver and promoted:
            self._dispatch_promoted_commits(promoted)

    def _account_id_for_active_streams(
        self, connection: sqlite3.Connection, *, session_id: str | None = None
    ) -> str | None:
        """Resolve `account_id` outside `_voice_write` only when a stream row exists."""
        if session_id is None:
            row = connection.execute(
                "SELECT 1 FROM active_reply_streams LIMIT 1"
            ).fetchone()
        else:
            row = connection.execute(
                "SELECT 1 FROM active_reply_streams WHERE session_id = ? LIMIT 1",
                (session_id,),
            ).fetchone()
        if row is None:
            return None
        return account_for_root(self.data_dir)

    def _reap_dead_reply_streams_if_needed(
        self,
        connection: sqlite3.Connection,
        *,
        session_id: str | None,
        queue_display: bool | Callable[[], bool],
        now: float | None = None,
    ) -> list[PromotedStream]:
        """Read-first reap: take no write lock when no stream is dead or expired."""
        if connection.in_transaction or self._in_active_transaction():
            return []
        if session_id is None:
            rows = connection.execute(
                "SELECT stream_id, publisher_owner, lease_epoch, owner_generation, lease_expires_at "
                "FROM active_reply_streams"
            ).fetchall()
        else:
            rows = connection.execute(
                "SELECT stream_id, publisher_owner, lease_epoch, owner_generation, lease_expires_at "
                "FROM active_reply_streams WHERE session_id = ?",
                (session_id,),
            ).fetchall()
        if not rows:
            return []
        wall_now = time.time() if now is None else now
        if not any(
            _is_pending_stream_withdrawal(
                _pending_withdrawal_marker(
                    self.data_dir,
                    cast(str, row["stream_id"]),
                    cast(str, row["publisher_owner"]),
                    cast(int, row["lease_epoch"]),
                    cast(str, row["owner_generation"]),
                )
            )
            or cast(float, row["lease_expires_at"]) <= wall_now
            or not publisher_alive(self.data_dir, cast(str, row["publisher_owner"]))
            for row in rows
        ):
            return []
        account_id = account_for_root(self.data_dir)
        with _voice_write(connection):
            return _reap_dead_reply_streams(
                connection,
                self.data_dir,
                session_id=session_id,
                queue_display=queue_display,
                account_id=account_id,
                now=now,
            )

    def _has_pending_assistant_commits(self, *, session_id: str | None = None) -> bool:
        with self._connect() as connection:
            if session_id is None:
                row = connection.execute(
                    "SELECT 1 FROM assistant_commit_outbox WHERE delivered_at IS NULL LIMIT 1"
                ).fetchone()
            else:
                row = connection.execute(
                    "SELECT 1 FROM assistant_commit_outbox "
                    "WHERE delivered_at IS NULL AND session_id = ? LIMIT 1",
                    (session_id,),
                ).fetchone()
        return row is not None

    def _deliver_outbox_event(self, commit: AssistantTurnCommit) -> bool:
        """Deliver one durable outbox event outside any write transaction."""
        if self._in_active_transaction() or self._in_outbox_delivery():
            return False
        key = (
            self._outbox_db_key,
            commit.account_id,
            commit.generation,
            commit.session_id,
            commit.turn_id,
        )
        with _COMMIT_OUTBOX_INFLIGHT_LOCK:
            if key in _COMMIT_OUTBOX_INFLIGHT:
                return False
            _COMMIT_OUTBOX_INFLIGHT.add(key)
        depths = _outbox_local_depths("delivering_outbox_depths")
        depth = depths.get(self._outbox_db_key, 0)
        depths[self._outbox_db_key] = depth + 1
        try:
            try:
                with self._connect() as connection:
                    if owner_generation(connection) != commit.generation:
                        return False
                    pending = connection.execute(
                        """
                        SELECT 1 FROM assistant_commit_outbox
                        WHERE account_id = ? AND owner_generation = ?
                          AND session_id = ? AND turn_id = ? AND delivered_at IS NULL
                        """,
                        (
                            commit.account_id,
                            commit.generation,
                            commit.session_id,
                            commit.turn_id,
                        ),
                    ).fetchone()
                    if pending is None:
                        return False
            except (DurableWritesRevoked, sqlite3.Error):
                return False
            try:
                deliver_assistant_commit(commit)
            except Exception as exc:
                error_name = type(exc).__name__
                with suppress(DurableWritesRevoked, sqlite3.Error):
                    with self._connect() as connection, _voice_write(connection):
                        if owner_generation(connection) != commit.generation:
                            return False
                        connection.execute(
                            """
                            UPDATE assistant_commit_outbox
                            SET attempts = attempts + 1, last_error = ?
                            WHERE account_id = ? AND owner_generation = ?
                              AND session_id = ? AND turn_id = ? AND delivered_at IS NULL
                            """,
                            (
                                error_name,
                                commit.account_id,
                                commit.generation,
                                commit.session_id,
                                commit.turn_id,
                            ),
                        )
                return False
            try:
                with self._connect() as connection, _voice_write(connection):
                    if owner_generation(connection) != commit.generation:
                        return False
                    result = connection.execute(
                        """
                        UPDATE assistant_commit_outbox
                        SET delivered_at = ?, attempts = attempts + 1, last_error = NULL
                        WHERE account_id = ? AND owner_generation = ?
                          AND session_id = ? AND turn_id = ? AND delivered_at IS NULL
                        """,
                        (
                            _utc_now(),
                            commit.account_id,
                            commit.generation,
                            commit.session_id,
                            commit.turn_id,
                        ),
                    )
            except (DurableWritesRevoked, sqlite3.Error) as exc:
                _LOG.warning(
                    "Could not mark assistant commit outbox delivered (%s)",
                    type(exc).__name__,
                )
                return False
            return result.rowcount == 1
        finally:
            if depth == 0:
                depths.pop(self._outbox_db_key, None)
            else:
                depths[self._outbox_db_key] = depth
            with _COMMIT_OUTBOX_INFLIGHT_LOCK:
                _COMMIT_OUTBOX_INFLIGHT.discard(key)

    def _maybe_drain_assistant_commit_outbox(
        self,
        *,
        session_id: str | None = None,
        exclude_turn_ids: Collection[int] = (),
    ) -> None:
        """Opportunistically drain pending outbox rows outside any write lock."""
        if (
            self._in_active_transaction()
            or self._in_outbox_delivery()
            or self._commit_outbox_drain_lock.locked()
        ):
            return
        with suppress(DurableWritesRevoked, sqlite3.Error, OSError):
            if self._has_pending_assistant_commits(session_id=session_id):
                self.drain_assistant_commit_outbox(
                    session_id=session_id,
                    exclude_turn_ids=exclude_turn_ids,
                )

    def _dispatch_promoted_commits(self, promoted: Sequence[PromotedStream]) -> None:
        for item in promoted:
            if item.inserted:
                self._deliver_outbox_event(item.to_commit())

    def reserve_reply_stream(
        self,
        session_id: str,
        answers_turn_id: int | None,
        *,
        committed_text: str,
        language: str,
        modality: str = "voice",
        stream_id: str | None = None,
        client_turn_ids: Sequence[str] = (),
        claim_token: str | None = None,
        claim_tokens: Mapping[str, str] | None = None,
        covered_turn_ids: Sequence[int] = (),
        safety_action: bool = False,
        publisher_owner: str | None = None,
        expected_generation: str | None = None,
        reconnect_token: str | None = None,
        lease_ttl_s: float = ACTIVE_REPLY_STREAM_LEASE_S,
        cancelled: threading.Event | None = None,
        reap_queue_display: bool | Callable[[], bool] = True,
        now: float | None = None,
    ) -> ActiveReplyStream | None:
        """Arbitrate and reserve an `active_reply_streams` row at `release_intent=1`.

        Never call this before release intent (`release_intent=0`): callers retain
        their `voice_intake` or reconnect claim until the first segment is cleared
        for release. Returns `None` without inserting or allocating a
        `presentation_seq` when `cancelled` is set.
        """
        if cancelled is not None and cancelled.is_set():
            return None
        if safety_action:
            raise ValueError("safety-action replies must be published whole")
        _validate_turn("assistant", modality, 16_000)
        if not committed_text or not committed_text.strip():
            raise ValueError("committed_text must not be empty")
        if not math.isfinite(lease_ttl_s) or lease_ttl_s <= 0:
            raise ValueError("lease_ttl_s must be positive")
        ordered_client_ids = tuple(client_turn_ids)
        if len(set(ordered_client_ids)) != len(ordered_client_ids):
            raise ValueError("client_turn_ids must not contain duplicates")
        if claim_tokens is not None:
            if set(claim_tokens) != set(ordered_client_ids):
                raise ValueError("every reply intake requires one claim token")
            claim_map = {cid: claim_tokens[cid] for cid in ordered_client_ids}
            unique_tokens = set(claim_map.values())
            if len(unique_tokens) > 1:
                raise ValueError(
                    "all claimed intakes in a reply stream must share one claim_token"
                )
            resolved_claim_token = next(iter(unique_tokens), claim_token)
        elif ordered_client_ids:
            if not claim_token:
                raise ValueError(
                    "claim_token is required when client_turn_ids is non-empty"
                )
            claim_map = {cid: claim_token for cid in ordered_client_ids}
            resolved_claim_token = claim_token
        else:
            claim_map = {}
            resolved_claim_token = claim_token

        owner = publisher_owner or publisher_identity(self.data_dir)
        account_id = account_for_root(self.data_dir)
        with self._promoted_commits() as promoted, self._connect() as connection:
            with _voice_write(connection):
                wall_now = time.time() if now is None else now
                generation = owner_generation(connection)
                if expected_generation is not None and generation != expected_generation:
                    raise StaleTranscriptGenerationError(
                        "Transcript changed before reserving reply stream"
                    )
                if _session_deleted(connection, session_id):
                    raise SessionDeletedError("Conversation was deleted")
                if (
                    connection.execute(
                        "SELECT 1 FROM sessions WHERE id = ?", (session_id,)
                    ).fetchone()
                    is None
                ):
                    raise ValueError("session_id does not exist")
                _reap_dead_reply_streams(
                    connection,
                    self.data_dir,
                    session_id=session_id,
                    queue_display=reap_queue_display,
                    account_id=account_id,
                    now=wall_now,
                    promoted=promoted,
                )
                if cancelled is not None and cancelled.is_set():
                    return None
                intake_rows: dict[str, sqlite3.Row] = {}
                if ordered_client_ids:
                    intake_rows = {
                        cast(str, row["client_turn_id"]): row
                        for row in connection.execute(
                            f"""
                            SELECT client_turn_id, session_id, state, claim_token,
                                   assistant_turn_id, {_CLAIM_UNTIL} > ? AS claim_current,
                                   (SELECT id FROM turns
                                    WHERE turns.client_turn_id = voice_intake.client_turn_id
                                      AND turns.session_id = voice_intake.session_id
                                      AND role = 'user') AS user_turn_id
                            FROM voice_intake
                            WHERE client_turn_id IN ({", ".join("?" for _ in ordered_client_ids)})
                            """,  # noqa: S608 - placeholders match caller list
                            (wall_now, *ordered_client_ids),
                        )
                    }
                    if set(intake_rows) != set(ordered_client_ids):
                        raise StaleVoiceIntakeClaimError("voice reply intake disappeared")
                    for cid in ordered_client_ids:
                        row = intake_rows[cid]
                        if row["assistant_turn_id"] is not None:
                            raise ReplyStreamConflictError(
                                "voice intake already has a stored answer"
                            )
                        if (
                            row["session_id"] != session_id
                            or row["state"] != "transcribed"
                            or row["claim_token"] != claim_map[cid]
                            or not row["claim_current"]
                        ):
                            raise StaleVoiceIntakeClaimError(
                                "voice intake claim is no longer current"
                            )
                    if _answers_ahead_of_an_earlier_turn(connection, ordered_client_ids):
                        raise VoiceReplyOutOfOrderError(
                            "an earlier recognized voice turn is still unanswered"
                        )
                    if answers_turn_id is None:
                        answers_turn_id = cast(
                            int | None, intake_rows[ordered_client_ids[-1]]["user_turn_id"]
                        )
                if answers_turn_id is None:
                    raise ValueError(
                        "answers_turn_id is required or must resolve from client_turn_ids"
                    )
                intake_user_turns = [
                    cast(int, row["user_turn_id"])
                    for row in intake_rows.values()
                    if row["user_turn_id"] is not None
                ]
                all_covered = tuple(
                    sorted({answers_turn_id, *covered_turn_ids, *intake_user_turns})
                )
                turn_rows = {
                    cast(int, row["id"]): row
                    for row in connection.execute(
                        f"""
                        SELECT id, session_id, role, client_turn_id,
                               reconnect_history_settled, covered_by_reply,
                               reconnect_failure_turn, reconnect_attempt_token,
                               reconnect_attempt_expires
                        FROM turns
                        WHERE id IN ({", ".join("?" for _ in all_covered)})
                        """,  # noqa: S608 - placeholders match bounded caller list
                        all_covered,
                    )
                }
                primary_row = turn_rows.get(answers_turn_id)
                if (
                    primary_row is None
                    or primary_row["role"] != "user"
                    or primary_row["session_id"] != session_id
                ):
                    raise ValueError(
                        "answers_turn_id must name a user turn of the session"
                    )
                if reconnect_token is not None:
                    expires = cast(float | None, primary_row["reconnect_attempt_expires"])
                    if (
                        primary_row["reconnect_attempt_token"] != reconnect_token
                        or expires is None
                        or expires <= wall_now
                    ):
                        raise ReplyStreamConflictError(
                            "reconnect attempt no longer owns the question"
                        )
                else:
                    expires = cast(float | None, primary_row["reconnect_attempt_expires"])
                    if (
                        primary_row["reconnect_attempt_token"] is not None
                        and expires is not None
                        and expires > wall_now
                    ):
                        raise ReplyStreamConflictError(
                            "the user turn has a live reconnect attempt"
                        )
                all_client_ids_set = set(ordered_client_ids)
                for tid in all_covered:
                    trow = turn_rows.get(tid)
                    if (
                        trow is None
                        or trow["role"] != "user"
                        or trow["session_id"] != session_id
                    ):
                        raise ReplyStreamConflictError(
                            "covered turn does not belong to the session"
                        )
                    if (
                        trow["reconnect_history_settled"] != 0
                        or trow["covered_by_reply"] is not None
                        or trow["reconnect_failure_turn"] is not None
                    ):
                        raise ReplyStreamConflictError(
                            "covered turn already has a settlement"
                        )
                    if tid != answers_turn_id:
                        m_exp = cast(float | None, trow["reconnect_attempt_expires"])
                        if (
                            trow["reconnect_attempt_token"] is not None
                            and m_exp is not None
                            and m_exp > wall_now
                        ):
                            raise ReplyStreamConflictError(
                                "covered turn has a live reconnect attempt"
                            )
                    if (
                        connection.execute(
                            "SELECT 1 FROM turns WHERE answers_turn_id = ? LIMIT 1",
                            (tid,),
                        ).fetchone()
                        is not None
                    ):
                        raise ReplyStreamConflictError(
                            "covered turn already has a stored answer"
                        )
                    turn_cid = cast(str | None, trow["client_turn_id"])
                    if turn_cid is not None:
                        all_client_ids_set.add(turn_cid)
                        if (
                            connection.execute(
                                """
                                SELECT 1 FROM voice_intake
                                WHERE session_id = ? AND client_turn_id = ?
                                  AND assistant_turn_id IS NOT NULL
                                LIMIT 1
                                """,
                                (session_id, turn_cid),
                            ).fetchone()
                            is not None
                        ):
                            raise ReplyStreamConflictError(
                                "covered turn's intake already has a stored answer"
                            )
                covered_json = json.dumps(list(all_covered))
                overlap = connection.execute(
                    """
                    SELECT 1 FROM active_reply_streams AS stream
                    WHERE stream.session_id = ?
                      AND (
                          stream.answers_turn_id IN (SELECT value FROM json_each(?))
                          OR EXISTS (
                              SELECT 1 FROM json_each(stream.covered_turn_ids_json) AS cov
                              WHERE cov.value IN (SELECT value FROM json_each(?))
                          )
                      )
                    LIMIT 1
                    """,
                    (session_id, covered_json, covered_json),
                ).fetchone()
                if overlap is not None:
                    raise ReplyStreamConflictError(
                        "a covered user turn already belongs to an active reply stream"
                    )
                if all_client_ids_set:
                    cid_overlap = connection.execute(
                        """
                        SELECT 1 FROM active_reply_streams AS stream,
                                      json_each(stream.client_turn_ids_json) AS bound
                        WHERE stream.session_id = ?
                          AND bound.value IN (SELECT value FROM json_each(?))
                        LIMIT 1
                        """,
                        (session_id, json.dumps(sorted(all_client_ids_set))),
                    ).fetchone()
                    if cid_overlap is not None:
                        raise ReplyStreamConflictError(
                            "a covered intake already belongs to an active reply stream"
                        )
                voice_reply_id = (
                    _boundary_identity(session_id, ordered_client_ids)
                    if ordered_client_ids
                    else None
                )
                if voice_reply_id is not None:
                    if (
                        connection.execute(
                            "SELECT 1 FROM turns WHERE voice_reply_id = ? LIMIT 1",
                            (voice_reply_id,),
                        ).fetchone()
                        is not None
                        or connection.execute(
                            "SELECT 1 FROM active_reply_streams WHERE voice_reply_id = ? LIMIT 1",
                            (voice_reply_id,),
                        ).fetchone()
                        is not None
                    ):
                        raise ReplyStreamConflictError(
                            "voice reply boundary already exists"
                        )
                ordered_stored_clients = tuple(ordered_client_ids)
                if all_client_ids_set - set(ordered_stored_clients):
                    extra_clients = [
                        cast(str, erow["client_turn_id"])
                        for erow in connection.execute(
                            f"""
                            SELECT client_turn_id FROM voice_intake
                            WHERE session_id = ?
                              AND client_turn_id IN ({", ".join("?" for _ in all_client_ids_set)})
                              AND assistant_turn_id IS NULL
                            ORDER BY session_ordinal ASC, client_turn_id ASC
                            """,  # noqa: S608 - placeholders match bounded covered turns
                            (session_id, *sorted(all_client_ids_set)),
                        )
                    ]
                    ordered_stored_clients = tuple(
                        dict.fromkeys((*ordered_stored_clients, *extra_clients))
                    )
                presentation_seq = _next_presentation_seq(connection, session_id)
                resolved_stream_id = stream_id or uuid.uuid4().hex
                lease_expires_at = wall_now + lease_ttl_s
                try:
                    connection.execute(
                        """
                        INSERT INTO active_reply_streams (
                            stream_id, session_id, answers_turn_id, covered_turn_ids_json,
                            client_turn_ids_json, voice_reply_id, claim_token,
                            presentation_seq, language, modality, committed_text,
                            safety_action, publisher_owner, owner_generation,
                            lease_epoch, segment_ordinal, started_at, lease_expires_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, 1, ?, ?)
                        """,
                        (
                            resolved_stream_id,
                            session_id,
                            answers_turn_id,
                            covered_json,
                            json.dumps(list(ordered_stored_clients)),
                            voice_reply_id,
                            resolved_claim_token,
                            presentation_seq,
                            language,
                            modality,
                            committed_text,
                            0,
                            owner,
                            generation,
                            wall_now,
                            lease_expires_at,
                        ),
                    )
                    connection.executemany(
                        "INSERT INTO active_reply_stream_members (stream_id, turn_id) VALUES (?, ?)",
                        [(resolved_stream_id, tid) for tid in all_covered],
                    )
                except sqlite3.IntegrityError as exc:
                    raise ReplyStreamConflictError(
                        "could not reserve active reply stream"
                    ) from exc
                return ActiveReplyStream(
                    stream_id=resolved_stream_id,
                    session_id=session_id,
                    answers_turn_id=answers_turn_id,
                    covered_turn_ids=all_covered,
                    client_turn_ids=ordered_stored_clients,
                    voice_reply_id=voice_reply_id,
                    claim_token=resolved_claim_token,
                    presentation_seq=presentation_seq,
                    language=language,
                    modality=modality,
                    committed_text=committed_text,
                    safety_action=bool(safety_action),
                    publisher_owner=owner,
                    owner_generation=generation,
                    lease_epoch=1,
                    segment_ordinal=1,
                    started_at=wall_now,
                    lease_expires_at=lease_expires_at,
                )

    def append_reply_stream(
        self,
        stream_id: str,
        text: str,
        *,
        publisher_owner: str,
        lease_epoch: int,
        owner_generation: str,
        segment_ordinal: int | None = None,
        lease_ttl_s: float = ACTIVE_REPLY_STREAM_LEASE_S,
        now: float | None = None,
    ) -> ActiveReplyStream | None:
        """Append released text monotonically under CAS, bumping `lease_epoch`."""
        if not text:
            raise ValueError("text must not be empty; use renew_reply_stream for renewal")
        if not math.isfinite(lease_ttl_s) or lease_ttl_s <= 0:
            raise ValueError("lease_ttl_s must be positive")
        if segment_ordinal is not None and segment_ordinal <= 1:
            return None
        from therapy.database import owner_generation as current_owner_generation

        with self._connect() as connection, _voice_write(connection):
            if current_owner_generation(connection) != owner_generation:
                return None
            wall_now = time.time() if now is None else now
            new_expiry = wall_now + lease_ttl_s
            if segment_ordinal is None:
                row = connection.execute(
                    """
                    UPDATE active_reply_streams
                    SET committed_text = committed_text || ?,
                        segment_ordinal = segment_ordinal + 1,
                        lease_epoch = lease_epoch + 1,
                        lease_expires_at = MAX(lease_expires_at, ?)
                    WHERE stream_id = ?
                      AND publisher_owner = ?
                      AND lease_epoch = ?
                      AND owner_generation = ?
                      AND lease_expires_at > ?
                    RETURNING *
                    """,
                    (
                        text,
                        new_expiry,
                        stream_id,
                        publisher_owner,
                        lease_epoch,
                        owner_generation,
                        wall_now,
                    ),
                ).fetchone()
            else:
                row = connection.execute(
                    """
                    UPDATE active_reply_streams
                    SET committed_text = committed_text || ?,
                        segment_ordinal = ?,
                        lease_epoch = lease_epoch + 1,
                        lease_expires_at = MAX(lease_expires_at, ?)
                    WHERE stream_id = ?
                      AND publisher_owner = ?
                      AND lease_epoch = ?
                      AND owner_generation = ?
                      AND lease_expires_at > ?
                      AND segment_ordinal < ?
                    RETURNING *
                    """,
                    (
                        text,
                        segment_ordinal,
                        new_expiry,
                        stream_id,
                        publisher_owner,
                        lease_epoch,
                        owner_generation,
                        wall_now,
                        segment_ordinal,
                    ),
                ).fetchone()
            return None if row is None else _active_reply_stream_from_row(row)

    def renew_reply_stream(
        self,
        stream_id: str,
        *,
        publisher_owner: str,
        lease_epoch: int,
        owner_generation: str,
        lease_ttl_s: float = ACTIVE_REPLY_STREAM_LEASE_S,
        now: float | None = None,
    ) -> ActiveReplyStream | None:
        """Refresh a live stream's lease deadline under CAS, bumping `lease_epoch`."""
        if not math.isfinite(lease_ttl_s) or lease_ttl_s <= 0:
            raise ValueError("lease_ttl_s must be positive")
        from therapy.database import owner_generation as current_owner_generation

        with self._connect() as connection, _voice_write(connection):
            if current_owner_generation(connection) != owner_generation:
                return None
            wall_now = time.time() if now is None else now
            new_expiry = wall_now + lease_ttl_s
            row = connection.execute(
                """
                UPDATE active_reply_streams
                SET lease_epoch = lease_epoch + 1,
                    lease_expires_at = MAX(lease_expires_at, ?)
                WHERE stream_id = ?
                  AND publisher_owner = ?
                  AND lease_epoch = ?
                  AND owner_generation = ?
                  AND lease_expires_at > ?
                RETURNING *
                """,
                (
                    new_expiry,
                    stream_id,
                    publisher_owner,
                    lease_epoch,
                    owner_generation,
                    wall_now,
                ),
            ).fetchone()
            return None if row is None else _active_reply_stream_from_row(row)

    def finalize_reply_stream(
        self,
        stream_id: str,
        *,
        publisher_owner: str,
        lease_epoch: int,
        owner_generation: str,
        final_text: str | None = None,
        modality: str | None = None,
        safety_action: bool = False,
        interrupted_reason: str | None = None,
        queue_display: bool | None = None,
        deliver_commits: bool = True,
        now: float | None = None,
    ) -> PromotedStream | None:
        """Atomically materialize a live stream into one canonical `turns` row under CAS."""
        account_id = account_for_root(self.data_dir)
        with self._promoted_commits(deliver=deliver_commits) as promoted:
            with self._connect() as connection, _voice_write(connection):
                result = _materialize_reply_stream(
                    connection,
                    self.data_dir,
                    stream_id=stream_id,
                    account_id=account_id,
                    publisher_owner=publisher_owner,
                    lease_epoch=lease_epoch,
                    expected_owner_generation=owner_generation,
                    takeover=False,
                    final_text=final_text,
                    modality=modality,
                    safety_action=safety_action,
                    interrupted_reason=interrupted_reason,
                    queue_display=queue_display,
                    now=now,
                )
                if result is not None:
                    promoted.append(result)
                return result

    def note_pending_reply_stream_withdrawal(
        self,
        stream_id: str,
        *,
        publisher_owner: str,
        lease_epoch: int,
        owner_generation: str,
    ) -> None:
        """Record that this publisher is withdrawing `stream_id` so any worker's reaper
        or takeover deletes the reservation instead of promoting it if it acquires the
        write lock first."""
        _note_pending_stream_withdrawal(
            _pending_withdrawal_marker(
                self.data_dir, stream_id, publisher_owner, lease_epoch, owner_generation
            )
        )

    def withdraw_reply_stream(
        self,
        stream_id: str,
        *,
        publisher_owner: str,
        lease_epoch: int,
        owner_generation: str,
    ) -> bool:
        """Drop a live stream under CAS with no turn committed from it: the turns it
        answered stay unanswered, their intakes still under their claims. Whether it was
        still this publisher's to drop."""
        marker = _pending_withdrawal_marker(
            self.data_dir, stream_id, publisher_owner, lease_epoch, owner_generation
        )
        _note_pending_stream_withdrawal(marker)
        with self._connect() as connection, _voice_write(connection):
            deleted = connection.execute(
                "DELETE FROM active_reply_streams WHERE stream_id = ? AND publisher_owner = ? "
                "AND lease_epoch = ? AND owner_generation = ?",
                (stream_id, publisher_owner, lease_epoch, owner_generation),
            )
            _schedule_post_commit_unlink(marker)
            return deleted.rowcount == 1

    def takeover_reply_stream(
        self,
        stream_id: str,
        *,
        publisher_owner: str,
        lease_epoch: int,
        owner_generation: str,
        interrupted_reason: str | None = None,
        queue_display: bool | Callable[[], bool] = True,
        deliver_commits: bool = True,
        now: float | None = None,
    ) -> PromotedStream | None:
        """Promote a confirmed dead or expired stream under `(owner, lease_epoch, generation)` CAS."""
        marker = _pending_withdrawal_marker(
            self.data_dir, stream_id, publisher_owner, lease_epoch, owner_generation
        )
        account_id = account_for_root(self.data_dir)
        with self._promoted_commits(deliver=deliver_commits) as promoted:
            with self._connect() as connection, _voice_write(connection):
                if _is_pending_stream_withdrawal(marker):
                    connection.execute(
                        "DELETE FROM active_reply_streams WHERE stream_id = ? AND publisher_owner = ? "
                        "AND lease_epoch = ? AND owner_generation = ?",
                        (stream_id, publisher_owner, lease_epoch, owner_generation),
                    )
                    _schedule_post_commit_unlink(marker)
                    return None
                result = _materialize_reply_stream(
                    connection,
                    self.data_dir,
                    stream_id=stream_id,
                    account_id=account_id,
                    publisher_owner=publisher_owner,
                    lease_epoch=lease_epoch,
                    expected_owner_generation=owner_generation,
                    takeover=True,
                    interrupted_reason=interrupted_reason,
                    queue_display=queue_display,
                    now=now,
                )
                if result is not None:
                    promoted.append(result)
                return result

    def reap_dead_reply_streams(
        self,
        *,
        session_id: str | None = None,
        queue_display: bool | Callable[[], bool] = True,
        deliver_commits: bool = True,
        now: float | None = None,
    ) -> list[PromotedStream]:
        """Promote every dead or lease-expired stream (taking no write lock if none)."""
        with self._promoted_commits(deliver=deliver_commits) as promoted:
            with self._connect() as connection:
                reaped = self._reap_dead_reply_streams_if_needed(
                    connection,
                    session_id=session_id,
                    queue_display=queue_display,
                    now=now,
                )
                promoted.extend(reaped)
        if deliver_commits:
            self._maybe_drain_assistant_commit_outbox(
                session_id=session_id,
                exclude_turn_ids={item.turn_id for item in reaped if item.inserted},
            )
        return list(reaped)

    def get_reply_stream(self, stream_id: str) -> ActiveReplyStream | None:
        """Read one `active_reply_streams` row by id without mutating state."""
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM active_reply_streams WHERE stream_id = ?",
                (stream_id,),
            ).fetchone()
        return None if row is None else _active_reply_stream_from_row(row)

    def active_reply_streams(self, session_id: str) -> list[ActiveReplyStream]:
        """List active reply streams in `session_id` ordered by `presentation_seq`."""
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT * FROM active_reply_streams
                WHERE session_id = ?
                ORDER BY presentation_seq ASC, started_at ASC, stream_id ASC
                """,
                (session_id,),
            ).fetchall()
        return [_active_reply_stream_from_row(row) for row in rows]

    def earlier_active_reply_streams(
        self,
        session_id: str,
        before_turn_id: int,
        *,
        reap_queue_display: bool | Callable[[], bool] = True,
    ) -> list[ActiveReplyStream]:
        """Reap dead streams, then return live streams covering turns before `before_turn_id`."""
        with self._promoted_commits() as promoted, self._connect() as connection:
            promoted.extend(
                self._reap_dead_reply_streams_if_needed(
                    connection,
                    session_id=session_id,
                    queue_display=reap_queue_display,
                )
            )
            rows = connection.execute(
                f"""
                SELECT stream.*
                FROM active_reply_streams AS stream
                JOIN turns AS target ON target.id = ? AND target.session_id = stream.session_id
                WHERE stream.session_id = ?
                  AND {_stream_covers_turn_before("stream", "target")}
                ORDER BY stream.presentation_seq ASC, stream.started_at ASC, stream.stream_id ASC
                """,  # noqa: S608 - fixed active-stream predicate
                (before_turn_id, session_id),
            ).fetchall()
        return [_active_reply_stream_from_row(row) for row in rows]

    def pending_assistant_commits(
        self, *, session_id: str | None = None, limit: int = 100
    ) -> list[AssistantCommitEvent]:
        """Return undelivered rows from `assistant_commit_outbox` in creation order."""
        if limit <= 0:
            return []
        with self._connect() as connection:
            if session_id is None:
                rows = connection.execute(
                    """
                    SELECT * FROM assistant_commit_outbox
                    WHERE delivered_at IS NULL
                    ORDER BY created_at ASC, turn_id ASC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
            else:
                rows = connection.execute(
                    """
                    SELECT * FROM assistant_commit_outbox
                    WHERE delivered_at IS NULL AND session_id = ?
                    ORDER BY created_at ASC, turn_id ASC
                    LIMIT ?
                    """,
                    (session_id, limit),
                ).fetchall()
        return [_assistant_commit_event_from_row(row) for row in rows]

    def drain_assistant_commit_outbox(
        self,
        *,
        session_id: str | None = None,
        limit: int | None = None,
        batch_size: int = 100,
        exclude_turn_ids: Collection[int] = (),
        retention_s: float = ASSISTANT_COMMIT_OUTBOX_RETENTION_S,
    ) -> int:
        """Replay pending `assistant_commit_outbox` events at least once outside write locks.

        Loops across batches of `batch_size` using a `(created_at, turn_id)` cursor
        so every pending row is attempted at most once per call (even when `limit`
        is omitted and >100 rows are queued, and without spinning on a failing hook).
        Delivered rows are retained for idempotency auditing (and excluded from reads
        by the `WHERE delivered_at IS NULL` partial index) and pruned once older than
        `retention_s`.
        """
        if batch_size <= 0 or (limit is not None and limit <= 0):
            return 0
        if self._in_active_transaction() or self._in_outbox_delivery():
            return 0
        if not self._commit_outbox_drain_lock.acquire(blocking=False):
            return 0
        try:
            initial_gen: str | None = None
            generation_changed = False
            excluded = set(exclude_turn_ids)
            delivered = 0
            attempted = 0
            cursor_created: str | None = None
            cursor_turn_id = 0
            while True:
                page_limit = batch_size if limit is None else min(batch_size, limit - attempted)
                if page_limit <= 0:
                    break
                with self.read_snapshot(), self._connect() as connection:
                    page_gen = owner_generation(connection)
                    if initial_gen is None:
                        initial_gen = page_gen
                    elif page_gen != initial_gen:
                        generation_changed = True
                        break
                    clauses = ["delivered_at IS NULL"]
                    params: list[object] = []
                    if session_id is not None:
                        clauses.append("session_id = ?")
                        params.append(session_id)
                    if cursor_created is not None:
                        clauses.append("(created_at > ? OR (created_at = ? AND turn_id > ?))")
                        params.extend((cursor_created, cursor_created, cursor_turn_id))
                    params.append(page_limit)
                    rows = connection.execute(
                        f"""
                        SELECT * FROM assistant_commit_outbox
                        WHERE {' AND '.join(clauses)}
                        ORDER BY created_at ASC, turn_id ASC
                        LIMIT ?
                        """,  # noqa: S608 - fixed predicates, values bound separately
                        params,
                    ).fetchall()
                if not rows:
                    break
                events = [_assistant_commit_event_from_row(row) for row in rows]
                for event_index, event in enumerate(events):
                    cursor_created = event.created_at
                    cursor_turn_id = event.turn_id
                    if event.turn_id in excluded:
                        continue
                    if event_index > 0 and self.transcript_generation() != initial_gen:
                        generation_changed = True
                        break
                    attempted += 1
                    if event.owner_generation != initial_gen:
                        with suppress(DurableWritesRevoked, sqlite3.Error):
                            with self._connect() as connection, _voice_write(connection):
                                live_gen = owner_generation(connection)
                                if live_gen != initial_gen:
                                    generation_changed = True
                                elif event.owner_generation != live_gen:
                                    connection.execute(
                                        """
                                        DELETE FROM assistant_commit_outbox
                                        WHERE account_id = ? AND owner_generation = ?
                                          AND session_id = ? AND turn_id = ?
                                        """,
                                        (
                                            event.account_id,
                                            event.owner_generation,
                                            event.session_id,
                                            event.turn_id,
                                        ),
                                    )
                        if generation_changed:
                            break
                        continue
                    if self._deliver_outbox_event(event.to_commit()):
                        delivered += 1
                    if limit is not None and attempted >= limit:
                        break
                if generation_changed or len(events) < page_limit:
                    break
            if (
                not generation_changed
                and initial_gen is not None
                and retention_s >= 0
                and (delivered > 0 or limit is None)
            ):
                cutoff = (datetime.now(UTC) - timedelta(seconds=retention_s)).isoformat(
                    timespec="microseconds"
                )
                with suppress(DurableWritesRevoked, sqlite3.Error):
                    with self._connect() as connection:
                        if owner_generation(connection) == initial_gen:
                            has_old = connection.execute(
                                "SELECT 1 FROM assistant_commit_outbox "
                                "WHERE delivered_at IS NOT NULL AND delivered_at <= ? LIMIT 1",
                                (cutoff,),
                            ).fetchone()
                            if has_old is not None:
                                with _voice_write(connection):
                                    if owner_generation(connection) == initial_gen:
                                        connection.execute(
                                            "DELETE FROM assistant_commit_outbox "
                                            "WHERE delivered_at IS NOT NULL AND delivered_at <= ?",
                                            (cutoff,),
                                        )
            return delivered
        finally:
            self._commit_outbox_drain_lock.release()

    def export_all(self) -> dict[str, object]:
        """Return a JSON-serializable snapshot of sessions and turns."""
        sessions: list[dict[str, object]] = []
        for session in self.sessions():
            session_export: dict[str, object] = dict(session)
            turns = self.session_transcript(str(session["id"]), include_audio_duration=False)
            for turn in turns:
                turn.pop("presentation_seq")
            session_export["turns"] = turns
            sessions.append(session_export)
        return {
            "exported_at": _utc_now(),
            "sessions": sessions,
        }

    def delete_all(self) -> None:
        """Delete stored rows and remove the audio archive tree."""
        with self._connect() as connection:
            with connection:
                _catch_up_with_the_schema(connection)
                if emotion_readings_exist(connection):
                    connection.execute("PRAGMA secure_delete=ON")
                    connection.execute(f"DELETE FROM {EMOTION_READINGS}")
                if self._has_pending_session_deletes(connection):
                    connection.execute(f"DELETE FROM {PENDING_SER_DELETES}")
                if _table_present(connection, "active_reply_stream_members"):
                    connection.execute("DELETE FROM active_reply_stream_members")
                if _table_present(connection, "active_reply_streams"):
                    connection.execute("DELETE FROM active_reply_streams")
                if _table_present(connection, "assistant_commit_outbox"):
                    connection.execute("DELETE FROM assistant_commit_outbox")
                connection.execute("DELETE FROM voice_intake")
                connection.execute("DELETE FROM turns")
                connection.execute("DELETE FROM sessions")
                connection.execute("DELETE FROM session_deletions")
                connection.execute("DELETE FROM account_preferences")
        shutil.rmtree(self._audio_dir, ignore_errors=True)


def _save_preferences_tx(connection: sqlite3.Connection, values: Mapping[str, object]) -> None:
    now = _utc_now()
    connection.executemany(
        """
        INSERT INTO account_preferences (key, value, updated_at)
        VALUES (?, ?, ?)
        ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
        """,
        [(key, str(value), now) for key, value in values.items() if value is not None],
    )


def _person_zone_tx(connection: sqlite3.Connection) -> ZoneInfo:
    row = connection.execute(
        "SELECT timezone FROM proactivity_settings WHERE channel = 'check_in'"
    ).fetchone() if _table_present(connection, "proactivity_settings") else None
    return ZoneInfo(str(row["timezone"]) if row is not None else "UTC")


def _turn_settled(connection: sqlite3.Connection, turn_id: int) -> bool:
    """Whether the reply to a user turn is stored, given up on, or gone with its conversation."""
    return connection.execute(
        """
        SELECT 1 FROM turns WHERE id = ? AND covered_by_reply IS NULL AND reconnect_failure_turn IS NULL
          AND NOT EXISTS (SELECT 1 FROM turns AS answer WHERE answer.answers_turn_id = turns.id)
        """,
        (turn_id,),
    ).fetchone() is None


def _record_birthday_wish(connection: sqlite3.Connection, text: str) -> None:
    """Remember, with the reply that says it, that this birthday has been wished."""
    if not wishes_happy_birthday(text):
        return
    row = connection.execute("SELECT value FROM account_preferences WHERE key = 'birthday'").fetchone()
    today = datetime.now(_person_zone_tx(connection)).date()
    if row is not None and is_birthday(date.fromisoformat(row["value"]), today):
        _save_preferences_tx(connection, {"birthday_wished": today.isoformat()})


def _record_pending_delete_modes(connection: sqlite3.Connection) -> None:
    columns = {row["name"] for row in connection.execute(f"PRAGMA table_info({PENDING_SER_DELETES})")}
    if "mode" not in columns:
        connection.execute(f"ALTER TABLE {PENDING_SER_DELETES} ADD COLUMN mode TEXT")


def _session_deleted(connection: sqlite3.Connection, session_id: str) -> bool:
    row = connection.execute(
        "SELECT 1 FROM session_deletions WHERE id = ?", (session_id,)
    ).fetchone()
    return row is not None


def _table_present(connection: sqlite3.Connection, table: str) -> bool:
    return connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (table,)
    ).fetchone() is not None


def matches_never_store(connection: sqlite3.Connection, text: str) -> bool:
    """Whether an active never_store rule covers these words, read in the caller's transaction."""
    cleaned = text.strip()
    lowered = cleaned.casefold()
    if not lowered or not _table_present(connection, "boundaries"):
        return False
    from therapy.knowledge.user_model import boundary_matches

    return any(
        (raw := str(row[0])).casefold() in lowered or boundary_matches(raw, cleaned)
        for row in connection.execute("SELECT value FROM boundaries WHERE kind = 'never_store'")
        if row[0]
    )


def privacy_history_exists(connection: sqlite3.Connection) -> bool:
    """Whether a purge ran or a never_store rule exists, so an old turn may hide a suppression."""
    if _table_present(connection, "privacy_purge_events") and connection.execute(
        "SELECT 1 FROM privacy_purge_events LIMIT 1"
    ).fetchone() is not None:
        return True
    if not any(row[1] == "kind" for row in connection.execute("PRAGMA table_info(boundaries)")):
        return False
    return connection.execute(
        "SELECT 1 FROM boundaries WHERE kind = 'never_store' LIMIT 1"
    ).fetchone() is not None


OBSERVATION_SEAL_VERSION: Final = 4


def ensure_observation_seal_schema(connection: sqlite3.Connection) -> None:
    """Add the seal fields without breaking readers of an older seal."""
    connection.execute(
        "CREATE TABLE IF NOT EXISTS observation_seal "
        "(id INTEGER PRIMARY KEY CHECK(id = 1), version INTEGER NOT NULL)"
    )
    columns = {str(row[1]) for row in connection.execute("PRAGMA table_info(observation_seal)")}
    for name, definition in (
        ("generation", "TEXT NOT NULL DEFAULT ''"),
        ("max_purge_id", "INTEGER NOT NULL DEFAULT 0"),
        ("max_turn_id", "INTEGER NOT NULL DEFAULT 0"),
        ("key_fingerprint", "TEXT NOT NULL DEFAULT ''"),
    ):
        if name not in columns:
            connection.execute(f"ALTER TABLE observation_seal ADD COLUMN {name} {definition}")


def current_max_purge_id(connection: sqlite3.Connection) -> int:
    """The newest purge event's id in the caller's view, 0 when none ran."""
    if not _table_present(connection, "privacy_purge_events"):
        return 0
    row = connection.execute("SELECT COALESCE(MAX(id), 0) FROM privacy_purge_events").fetchone()
    return int(row[0])


def current_max_user_turn_id(connection: sqlite3.Connection) -> int:
    """The newest user turn in the caller's view, 0 when none exists."""
    columns = {str(row[1]) for row in connection.execute("PRAGMA table_info(turns)")}
    if not {"id", "role"} <= columns:
        return 0
    row = connection.execute("SELECT COALESCE(MAX(id), 0) FROM turns WHERE role = 'user'").fetchone()
    return int(row[0])


def tombstone_key_fingerprint(key: bytes) -> str:
    return hmac.new(key, b"tombstone-key-check", "sha256").hexdigest()


def authoritative_tombstone_key_fingerprint(connection: sqlite3.Connection) -> str | None:
    if not _table_present(connection, "tombstone_key_identity"):
        return None
    row = connection.execute(
        "SELECT fingerprint FROM tombstone_key_identity WHERE generation = ? AND authoritative = 1",
        (owner_generation(connection),),
    ).fetchone()
    return str(row[0]) if row is not None else None


def verify_tombstone_key(connection: sqlite3.Connection, key: bytes) -> str:
    """Reject a key that conflicts with a known digest writer for this generation."""
    fingerprint = tombstone_key_fingerprint(key)
    expected = authoritative_tombstone_key_fingerprint(connection)
    if expected is not None and not hmac.compare_digest(expected, fingerprint):
        raise TombstoneKeyUnavailable()
    return fingerprint


def record_tombstone_key_identity(connection: sqlite3.Connection, key: bytes) -> None:
    """Record the key used to create or verify digests in this generation."""
    connection.execute(
        "CREATE TABLE IF NOT EXISTS tombstone_key_identity ("
        "generation TEXT PRIMARY KEY, fingerprint TEXT NOT NULL, "
        "authoritative INTEGER NOT NULL DEFAULT 0)"
    )
    connection.execute(
        "INSERT INTO tombstone_key_identity (generation, fingerprint, authoritative) VALUES (?, ?, 1) "
        "ON CONFLICT(generation) DO UPDATE SET fingerprint = excluded.fingerprint, authoritative = 1 "
        "WHERE fingerprint != excluded.fingerprint OR authoritative != 1",
        (owner_generation(connection), tombstone_key_fingerprint(key)),
    )


class _ObservationSeal(NamedTuple):
    version: int
    generation: str
    purge_id: int
    turn_id: int
    key_fingerprint: str


def _observation_seal_row(connection: sqlite3.Connection) -> _ObservationSeal:
    columns = {str(row[1]) for row in connection.execute("PRAGMA table_info(observation_seal)")}
    if not columns:
        return _ObservationSeal(0, "", 0, 0, "")
    generation = "generation" if "generation" in columns else "''"
    purge = "max_purge_id" if "max_purge_id" in columns else "0"
    turn = "max_turn_id" if "max_turn_id" in columns else "0"
    key = "key_fingerprint" if "key_fingerprint" in columns else "''"
    row = connection.execute(
        f"SELECT version, {generation}, {purge}, {turn}, {key} FROM observation_seal WHERE id = 1"  # noqa: S608
    ).fetchone()
    if row is None:
        return _ObservationSeal(0, "", 0, 0, "")
    version, generation, purge, turn, key = row
    if type(version) is not int or type(purge) is not int or type(turn) is not int:
        raise ValueError("Observation seal version and watermarks must be integers")
    return _ObservationSeal(version, str(generation), purge, turn, str(key))


def observation_seal_version(connection: sqlite3.Connection) -> int:
    """The observation seal this database completed, 0 before any."""
    return _observation_seal_row(connection).version


def observation_seal_current(connection: sqlite3.Connection, data_dir: Path | None = None) -> bool:
    """Whether the seal still covers this generation, purge history, turns and key."""
    stamp, _ = _observation_stamp(connection, data_dir)
    return stamp.current


def stamp_observation_seal(connection: sqlite3.Connection, *, key_fingerprint: str = "") -> None:
    """Record the current seal in the caller's write transaction."""
    ensure_observation_seal_schema(connection)
    connection.execute(
        "INSERT INTO observation_seal (id, version, generation, max_purge_id, max_turn_id, key_fingerprint) "
        "VALUES (1, ?, ?, ?, ?, ?) ON CONFLICT(id) DO UPDATE SET version = excluded.version, "
        "generation = excluded.generation, max_purge_id = excluded.max_purge_id, "
        "max_turn_id = excluded.max_turn_id, key_fingerprint = excluded.key_fingerprint",
        (
            OBSERVATION_SEAL_VERSION, owner_generation(connection), current_max_purge_id(connection),
            current_max_user_turn_id(connection), key_fingerprint,
        ),
    )


def _advance_observation_turn_watermark(connection: sqlite3.Connection, turn_id: int) -> None:
    connection.execute(
        "UPDATE observation_seal SET max_turn_id = MAX(max_turn_id, ?) WHERE id = 1", (turn_id,),
    )


def _lower_observation_turn_watermark(connection: sqlite3.Connection, previous_max: int) -> None:
    if _observation_seal_row(connection).version == OBSERVATION_SEAL_VERSION:
        current_max = current_max_user_turn_id(connection)
        if current_max < previous_max:
            connection.execute(
                "UPDATE observation_seal SET max_turn_id = ? WHERE id = 1 AND max_turn_id = ?",
                (current_max, previous_max),
            )


PURGE_UNRESOLVED: Final = "purge_unresolved"
type PurgeDigestMatch = Literal["exact", "ambiguous"]


def literal_purge_digest(key: bytes, rule: str) -> str:
    """Identify the same folded substring as the live rule, including its whitespace."""
    folded = rule.strip().casefold()
    digest = hmac.new(key, b"literal-boundary:" + folded.encode("utf-8"), "sha256")
    return f"literal:{len(folded)}:{digest.hexdigest()}"


def _utf8_offsets(text: str) -> list[int]:
    offsets = [0]
    for char in text:
        offsets.append(offsets[-1] + len(char.encode("utf-8")))
    return offsets


def matches_purge_digest(text: str, key: bytes, digests: Collection[str]) -> PurgeDigestMatch | None:
    """Distinguish exact historical matches from ones that lost whitespace identity."""
    if not digests:
        return None
    literal: dict[int, set[bytes]] = {}
    legacy: set[bytes] = set()
    # Full case folding can expand one character to three.
    max_length = MAX_BOUNDARY_CHARS * 3
    for digest in digests:
        try:
            if len(digest) == 64:
                legacy.add(bytes.fromhex(digest))
            elif digest.startswith("literal:"):
                _, length, value = digest.split(":")
                if 0 < (size := int(length)) <= max_length and len(value) == 64:
                    literal.setdefault(size, set()).add(bytes.fromhex(value))
        except ValueError:
            continue

    if literal:
        folded = text.strip().casefold()
        encoded = folded.encode("utf-8")
        offsets = _utf8_offsets(folded)
        prefix = hmac.new(key, b"literal-boundary:", "sha256")
        for length, targets in literal.items():
            for start in range(len(folded) - length + 1):
                end = start + length
                if folded[start].isspace() or folded[end - 1].isspace():
                    continue
                candidate = prefix.copy()
                candidate.update(encoded[offsets[start]:offsets[end]])
                if candidate.digest() in targets:
                    return "exact"
    if not legacy:
        return None

    normalized = normalize_statement(text)
    encoded = normalized.encode("utf-8")
    offsets = _utf8_offsets(normalized)
    non_space = [index for index, char in enumerate(normalized) if char != " "]
    byte_ends = [offsets[index + 1] for index in non_space]
    next_space = len(normalized)
    word_ends = [next_space] * len(normalized)
    for index in range(len(normalized) - 1, -1, -1):
        if normalized[index] == " ":
            next_space = index
        word_ends[index] = next_space

    # Reuse the inner SHA-256 state as each candidate grows, so long
    # candidates hash each byte once per starting point. The key is 32 bytes.
    block = key.ljust(hashlib.sha256().block_size, b"\0")
    inner_prefix = hashlib.sha256(bytes(byte ^ 0x36 for byte in block) + b"boundary:")
    outer_prefix = hashlib.sha256(bytes(byte ^ 0x5C for byte in block))
    ambiguous = False
    for first, start in enumerate(non_space):
        stop = bisect_right(non_space, start + max_length - 1, lo=first)
        byte_start = offsets[start]
        byte_stop = byte_ends[stop - 1]
        # An earlier occurrence has already covered every shorter prefix.
        if encoded.find(encoded[byte_start:byte_stop], 0, byte_stop - 1) >= 0:
            continue
        inner = inner_prefix.copy()
        for last in range(first, stop):
            end = byte_ends[last]
            inner.update(encoded[byte_start:end])
            byte_start = end
            outer = outer_prefix.copy()
            outer.update(inner.digest())
            if (found := outer.digest()) in legacy:
                # The old normalization can only change internal whitespace.
                if non_space[last] < word_ends[start]:
                    return "exact"
                legacy.remove(found)
                ambiguous = True
                if not legacy:
                    return "ambiguous"
    return "ambiguous" if ambiguous else None


def parse_purge_timestamp(value: object) -> datetime | None:
    if isinstance(value, str):
        with suppress(ValueError):
            stamp = datetime.fromisoformat(value)
            if stamp.tzinfo is not None:
                return stamp
    return None


class PurgeEvent(NamedTuple):
    created_at: datetime | None
    withdrawn_at: datetime | None
    digest: str


def applicable_purge_digests(
    events: Collection[PurgeEvent], turn_at: datetime | None,
) -> tuple[set[str], set[str]]:
    """Return digests for confirmed and unknown purge intervals, respectively."""
    confirmed: set[str] = set()
    unknown: set[str] = set()
    for created_at, withdrawn_at, digest in events:
        if turn_at is not None and withdrawn_at is not None and turn_at > withdrawn_at:
            continue
        if turn_at is None:
            unknown.add(digest)
        elif created_at is not None and turn_at <= created_at:
            confirmed.add(digest)
        elif withdrawn_at is None:
            unknown.add(digest)
        elif turn_at <= withdrawn_at:
            confirmed.add(digest)
    return confirmed, unknown


def purge_observation_state(
    text: str, key: bytes, confirmed: Collection[str], unknown: Collection[str],
) -> str | None:
    match = matches_purge_digest(text, key, confirmed)
    if match == "exact":
        return "recorded"
    if match == "ambiguous" or matches_purge_digest(text, key, unknown) is not None:
        return PURGE_UNRESOLVED
    return None


class _ObservationStamp(NamedTuple):
    generation: str
    purge_id: int
    turn_id: int
    key_fingerprint: str | None
    seal: _ObservationSeal

    @property
    def valid(self) -> bool:
        return (
            self.seal.version == OBSERVATION_SEAL_VERSION
            and self.seal.generation == self.generation
            and 0 <= self.seal.purge_id <= self.purge_id
            and 0 <= self.seal.turn_id <= self.turn_id
            and (self.key_fingerprint is None or self.seal.key_fingerprint == self.key_fingerprint)
        )

    @property
    def current(self) -> bool:
        return self.valid and self.seal.purge_id == self.purge_id and self.seal.turn_id == self.turn_id

    @property
    def watermarks(self) -> tuple[int, int]:
        return (self.seal.purge_id, self.seal.turn_id) if self.valid else (0, 0)


def _observation_stamp(
    connection: sqlite3.Connection, data_dir: Path | None,
) -> tuple[_ObservationStamp, bytes | None]:
    seal = _observation_seal_row(connection)
    key = None
    fingerprint = None
    if data_dir is not None:
        has_history = privacy_history_exists(connection)
        if has_history or _table_present(connection, "tombstone_key_identity"):
            key = read_existing_tombstone_key(data_dir, connection=connection)
            disk_fingerprint = "" if key is None else verify_tombstone_key(connection, key)
            if has_history:
                fingerprint = disk_fingerprint
    return _ObservationStamp(
        owner_generation(connection), current_max_purge_id(connection),
        current_max_user_turn_id(connection), fingerprint, seal,
    ), key


class _PurgeCandidate(NamedTuple):
    turn_id: int | None
    observation_id: int | None
    words: str
    created_at: datetime | None


class _ObservationRepairInputs(NamedTuple):
    stamp: _ObservationStamp
    candidates: list[_PurgeCandidate]
    events: list[tuple[int, PurgeEvent]]
    rules: tuple[str, ...]


class _ObservationRepair(NamedTuple):
    inputs: _ObservationRepairInputs
    changes: list[tuple[str, _PurgeCandidate]]
    verified_key: bool


def _read_purge_events(connection: sqlite3.Connection) -> list[tuple[int, PurgeEvent]]:
    # MemoryStore can open a database before the knowledge migration runs.
    withdrawn_at = "withdrawn_at" if any(
        row[1] == "withdrawn_at" for row in connection.execute("PRAGMA table_info(privacy_purge_events)")
    ) else "NULL"
    return [
        (int(row[0]), PurgeEvent(
            parse_purge_timestamp(row[1]), parse_purge_timestamp(row[2]), str(row[3]),
        ))
        for row in connection.execute(
            f"SELECT id, created_at, {withdrawn_at}, boundary_digest FROM privacy_purge_events ORDER BY id",  # noqa: S608
        )
    ]


def _read_purge_candidates(
    connection: sqlite3.Connection, stamp: _ObservationStamp,
) -> list[_PurgeCandidate]:
    sealed_purge, sealed_turn = stamp.watermarks
    linked: dict[int, int] = {}
    unlinked: dict[tuple[object, str], list[tuple[int, datetime | None]]] = {}
    if _table_present(connection, "observation_inbox"):
        source_column, join = "NULL", ""
        if _table_present(connection, "observation_sources"):
            source_column = "source.turn_id"
            join = "LEFT JOIN observation_sources AS source ON source.observation_id = inbox.id"
        for row in connection.execute(
            f"SELECT inbox.id, inbox.session_id, inbox.text, inbox.created_at, {source_column} "  # noqa: S608
            f"FROM observation_inbox AS inbox {join} ORDER BY inbox.id"
        ):
            observation_id = int(row[0])
            if row[4] is None:
                identity = row[1], str(row[2] or "").strip()
                unlinked.setdefault(identity, []).append((observation_id, parse_purge_timestamp(row[3])))
            else:
                linked[int(row[4])] = observation_id

    candidates: list[_PurgeCandidate] = []
    matched: set[tuple[object, str]] = set()
    if _table_present(connection, "turns") and any(
        row[1] == "observation_state" for row in connection.execute("PRAGMA table_info(turns)")
    ):
        minimum = 0 if stamp.purge_id > sealed_purge else sealed_turn
        for row in connection.execute(
            "SELECT id, session_id, text, ts, observation_state FROM turns "
            "WHERE role = 'user' AND id > ? ORDER BY id", (minimum,),
        ):
            turn_id, words, created_at = int(row[0]), str(row[2] or "").strip(), parse_purge_timestamp(row[3])
            identity = row[1], words
            if identity in unlinked:
                matched.add(identity)
                candidates.extend(
                    _PurgeCandidate(turn_id, obs_id, words, created_at) for obs_id, _ in unlinked[identity]
                )
            if turn_id in linked or row[4] in ("pending", PURGE_UNRESOLVED):
                candidates.append(_PurgeCandidate(turn_id, linked.get(turn_id), words, created_at))
    if not stamp.valid:
        candidates.extend(
            _PurgeCandidate(None, obs_id, identity[1], created_at)
            for identity, observations in unlinked.items() if identity not in matched
            for obs_id, created_at in observations
        )
    return candidates


def _observation_repair_inputs(
    connection: sqlite3.Connection, stamp: _ObservationStamp,
) -> _ObservationRepairInputs:
    if stamp.purge_id == 0:
        return _ObservationRepairInputs(stamp, [], [], ())
    rules = (
        tuple(str(row[0]).casefold() for row in connection.execute(
            "SELECT value FROM boundaries WHERE kind = 'never_store' ORDER BY id"
        ) if row[0])
        if _table_present(connection, "boundaries") else ()
    )
    return _ObservationRepairInputs(
        stamp, _read_purge_candidates(connection, stamp), _read_purge_events(connection), rules,
    )


def _evaluate_observation_repair(
    inputs: _ObservationRepairInputs, key: bytes | None,
) -> _ObservationRepair:
    sealed_purge, sealed_turn = inputs.stamp.watermarks
    new_events = [event for event_id, event in inputs.events if event_id > sealed_purge]
    all_events = [event for _, event in inputs.events]
    changes: list[tuple[str, _PurgeCandidate]] = []
    verified_key = False
    for candidate in inputs.candidates:
        events = all_events if candidate.turn_id is not None and candidate.turn_id > sealed_turn else new_events
        confirmed, unknown = applicable_purge_digests(events, candidate.created_at)
        if not confirmed and not unknown:
            continue
        if key is None or len(candidate.words) > MAX_QUOTE_CHARS:
            state = "recorded"
        else:
            state = purge_observation_state(candidate.words, key, confirmed, unknown)
            verified_key |= state is not None
            if any(rule in candidate.words.casefold() for rule in inputs.rules):
                state = "recorded"
        if state is not None:
            changes.append((state, candidate))
    return _ObservationRepair(inputs, changes, verified_key)


def _plan_observation_repair(
    connection: sqlite3.Connection, data_dir: Path,
) -> _ObservationRepair:
    connection.execute("BEGIN")
    try:
        stamp, key = _observation_stamp(connection, data_dir)
        inputs = _observation_repair_inputs(connection, stamp)
    finally:
        connection.rollback()
    return _evaluate_observation_repair(inputs, key)


def _apply_observation_repair(
    connection: sqlite3.Connection, plan: _ObservationRepair, key: bytes | None,
) -> None:
    if privacy_history_exists(connection):
        removals = {
            (candidate.observation_id,) for _, candidate in plan.changes if candidate.observation_id is not None
        }
        if removals:
            connection.executemany("DELETE FROM observation_inbox WHERE id = ?", removals)
        if _table_present(connection, "turns"):
            connection.execute(
                "UPDATE turns SET observation_state = 'recorded' WHERE role = 'user' "
                "AND observation_state IS NULL"
            )
            connection.executemany(
                "UPDATE turns SET observation_state = ? WHERE id = ?",
                [(state, candidate.turn_id) for state, candidate in plan.changes if candidate.turn_id is not None],
            )
    if plan.verified_key and key is not None:
        record_tombstone_key_identity(connection, key)
    stamp_observation_seal(connection, key_fingerprint=plan.inputs.stamp.key_fingerprint or "")


def repair_before_tombstone_key_creation(connection: sqlite3.Connection, data_dir: Path) -> bool:
    """Settle historical turns under the write lock while the key is still missing."""
    if not privacy_history_exists(connection):
        return False
    if _table_present(connection, "turns") and not any(
        row[1] == "observation_state" for row in connection.execute("PRAGMA table_info(turns)")
    ):
        connection.execute("ALTER TABLE turns ADD COLUMN observation_state TEXT")
    stamp, key = _observation_stamp(connection, data_dir)
    if not stamp.current:
        plan = _evaluate_observation_repair(_observation_repair_inputs(connection, stamp), key)
        _apply_observation_repair(connection, plan, key)
    return True


@contextmanager
def observation_write(
    connection: sqlite3.Connection, data_dir: Path, *, enforce_process: bool = False,
) -> Generator[None, None, None]:
    """Apply a current purge decision before writing or publishing observations."""
    while True:
        plan = (
            None if observation_seal_current(connection, data_dir)
            else _plan_observation_repair(connection, data_dir)
        )
        with _voice_write(connection, enforce_process=enforce_process):
            stamp, key = _observation_stamp(connection, data_dir)
            if not stamp.current:
                if (
                    plan is None or plan.inputs.stamp != stamp
                    or plan.inputs != _observation_repair_inputs(connection, stamp)
                ):
                    continue
                _apply_observation_repair(connection, plan, key)
            yield
            return


def pending_distillation_sources(
    connection: sqlite3.Connection, session_id: str | None = None,
) -> list[sqlite3.Row]:
    """Only unambiguous, still recorded links can extend a completed run."""
    if not _table_present(connection, "observation_sources"):
        return []
    query = """
        SELECT inbox.session_id, source.observation_id, source.turn_id
        FROM observation_inbox AS inbox
        JOIN observation_sources AS source ON source.observation_id = inbox.id
        JOIN turns AS turn ON turn.id = source.turn_id AND turn.session_id = inbox.session_id
        WHERE inbox.processed_at IS NULL AND turn.role = 'user'
          AND turn.observation_state = 'recorded'
          AND source.observation_id NOT IN (SELECT observation_id FROM ambiguous_observations)
          AND source.turn_id NOT IN (SELECT turn_id FROM ambiguous_observation_turns)
    """
    if session_id is not None:
        return connection.execute(query + " AND inbox.session_id = ?", (session_id,)).fetchall()
    return connection.execute(query).fetchall()


def ensure_observation_sources(connection: sqlite3.Connection) -> bool:
    """Install the internal tables for reconciling observations with their turns."""
    if not (_table_present(connection, "observation_inbox") and _table_present(connection, "turns")):
        return False
    connection.execute(
        "CREATE TABLE IF NOT EXISTS observation_sources ("
        "observation_id INTEGER PRIMARY KEY REFERENCES observation_inbox(id) ON DELETE CASCADE, "
        "turn_id INTEGER NOT NULL UNIQUE REFERENCES turns(id) ON DELETE CASCADE)"
    )
    connection.execute(
        "CREATE TABLE IF NOT EXISTS ambiguous_observation_turns ("
        "turn_id INTEGER PRIMARY KEY REFERENCES turns(id) ON DELETE CASCADE)"
    )
    connection.execute(
        "CREATE TABLE IF NOT EXISTS ambiguous_observations ("
        "observation_id INTEGER PRIMARY KEY REFERENCES observation_inbox(id) ON DELETE CASCADE)"
    )
    return True


def _emotion_intake_matches(
    connection: sqlite3.Connection, recording: EmotionRecording, *, require_claim: bool = True,
) -> bool:
    if require_claim and owner_generation(connection) != recording.generation:
        return False
    row = connection.execute(
        "SELECT claim_token FROM voice_intake WHERE client_turn_id = ? AND session_id = ?"
        " AND sample_rate = ? AND sample_count = ? AND sha256 = ?",
        (
            recording.client_turn_id, recording.session_id, recording.sample_rate,
            recording.sample_count, recording.sha256,
        ),
    ).fetchone()
    return row is not None and (not require_claim or row["claim_token"] == recording.claim)


def _next_presentation_seq(connection: sqlite3.Connection, session_id: str) -> int:
    """The session's next position; the caller must hold the write lock."""
    row = connection.execute(
        """
        SELECT COALESCE(MAX(seq), 0) + 1
        FROM (
            SELECT presentation_seq AS seq FROM turns WHERE session_id = ?
            UNION ALL
            SELECT presentation_seq FROM voice_intake WHERE session_id = ?
            UNION ALL
            SELECT presentation_seq FROM active_reply_streams WHERE session_id = ?
        )
        """,
        (session_id, session_id, session_id),
    ).fetchone()
    assert row is not None
    return cast(int, row[0])


def allocate_presentation_seq(connection: sqlite3.Connection, session_id: str) -> int:
    """Return the next `presentation_seq` for `session_id` inside an active write transaction.

    Shared transaction-bound allocator counting `turns`, `voice_intake`, and
    `active_reply_streams` so external writers cannot collide with an in-flight
    reply stream's reserved sequence upon finalization or crash promotion.
    The caller must hold an active SQLite write transaction (`BEGIN IMMEDIATE`).
    """
    return _next_presentation_seq(connection, session_id)


def _turn_presentation_seq(
    connection: sqlite3.Connection, session_id: str, client_turn_id: str | None
) -> int:
    """An accepted utterance keeps the place it took at acceptance."""
    if client_turn_id is not None:
        intake = connection.execute(
            """
            SELECT presentation_seq FROM voice_intake
            WHERE client_turn_id = ? AND session_id = ?
            """,
            (client_turn_id, session_id),
        ).fetchone()
        if intake is not None and intake["presentation_seq"] is not None:
            return cast(int, intake["presentation_seq"])
    return _next_presentation_seq(connection, session_id)


def _validate_turn(role: str, modality: str, sample_rate: int) -> None:
    """Validate turn metadata before SQLite or WAV writes."""
    if role not in {"user", "assistant"}:
        raise ValueError(f"Unknown role: {role!r}")
    if modality not in {"voice", "text"}:
        raise ValueError(f"Unknown modality: {modality!r}")
    if sample_rate <= 0:
        raise ValueError("sample_rate must be > 0")


def _receipt_epoch(row: sqlite3.Row) -> tuple[object, object, object, object]:
    """Read the durable observation transferred to a member at a canonical join."""
    return row["recovery_phase"], row["recovery_seq"], row["recovery_observed_at"], row["recovery_due"]


def _voice_intake_record(
    row: sqlite3.Row, generation: str | None = None,
) -> VoiceIntakeRecord:
    """Convert a validated voice-intake SQLite row to its typed record."""
    state = cast(VoiceIntakeState, row["state"])
    pcm = row["pcm"]
    if pcm is not None and not isinstance(pcm, bytes):
        raise TypeError("voice intake PCM is not bytes")
    return VoiceIntakeRecord(
        client_turn_id=cast(str, row["client_turn_id"]),
        session_id=cast(str, row["session_id"]),
        session_ordinal=cast(int, row["session_ordinal"]),
        pcm=pcm,
        sample_rate=cast(int, row["sample_rate"]),
        sample_count=cast(int, row["sample_count"]),
        sha256=cast(str, row["sha256"]),
        state=state,
        attempts=cast(int, row["attempts"]),
        synthesis_attempts=cast(int, row["synthesis_attempts"]),
        created_at=cast(str, row["created_at"]),
        updated_at=cast(str, row["updated_at"]),
        outcome=cast(str | None, row["outcome"]),
        claim_token=cast(str | None, row["claim_token"]),
        claim_expires_at=cast(float | None, row["claim_expires_at"]),
        assistant_turn_id=cast(int | None, row["assistant_turn_id"]),
        revision=cast(int, row["revision"]),
        generation=generation,
        hands_free=_captured_hands_free(cast(str | None, row["stream_provenance"])),
    )


def _captured_hands_free(provenance: str | None) -> bool:
    try:
        record: object = json.loads(provenance or "null")
    except ValueError:
        return False
    return isinstance(record, dict) and cast("dict[str, object]", record).get("capture_mode") == "hands_free"


def _claimant_of(claim_token: str) -> str:
    """The claimant a claim token names (`<claimant>:<uuid>`)."""
    return claim_token.rpartition(":")[0] or claim_token


def _complete_published_reply(
    connection: sqlite3.Connection,
    assistant_turn_id: int,
    ownership: str,
    *,
    claim_token: str | None = None,
    now: float | None = None,
) -> tuple[str, ...]:
    """Complete the `transcribed` intakes of a whole reply that `ownership` takes, and
    record the reply published, in the caller's write transaction (C3 Part 7).

    The caller has established the reply is whole (a voice reply's audio is stored).
    Returns the turns completed; none when nothing was owed its completion, and then
    nothing is recorded either.
    """
    now = time.time() if now is None else now
    rows = connection.execute(
        f"""
        SELECT intake.client_turn_id, intake.session_id
        FROM voice_intake AS intake
        WHERE intake.assistant_turn_id = :turn
          AND intake.state = 'transcribed'
          AND ({ownership})
        ORDER BY intake.session_ordinal ASC
        """,  # noqa: S608 - `ownership` is one of this module's fixed filters
        {"turn": assistant_turn_id, "claim": claim_token, "now": now},
    ).fetchall()
    if not rows:
        return ()
    turn_ids = tuple(cast(str, row["client_turn_id"]) for row in rows)
    placeholders = ", ".join("?" for _ in turn_ids)
    connection.execute(
        f"""
        UPDATE voice_intake
        SET state = 'completed', claim_token = NULL, claim_expires_at = NULL,
            recovery_fenced_headless_token = CASE WHEN {_CLAIM_UNTIL} <= ?
                THEN ({_REMEMBER_HEADLESS_FENCE}) ELSE recovery_fenced_headless_token END,
            published_by = COALESCE(published_by, ?), pcm = X'',
            revision = revision + 1, updated_at = ?
        WHERE client_turn_id IN ({placeholders}) AND state = 'transcribed'
        """,  # noqa: S608 - placeholders match the selected ids
        (
            now,
            None if claim_token is None else _claimant_of(claim_token),
            _utc_now(),
            *turn_ids,
        ),
    )
    # The whole bound set: a later completion merges its turns into the row the first
    # one wrote, whose publication time and publisher stand.
    bound = [
        cast(str, row["client_turn_id"])
        for row in connection.execute(
            """
            SELECT client_turn_id FROM voice_intake
            WHERE assistant_turn_id = ? AND state = 'completed'
            ORDER BY session_ordinal ASC
            """,
            (assistant_turn_id,),
        )
    ]
    recorded = connection.execute(
        "SELECT client_turn_ids FROM voice_reply_publication WHERE assistant_turn_id = ?",
        (assistant_turn_id,),
    ).fetchone()
    earlier = (
        []
        if recorded is None
        else cast(list[str], json.loads(cast(str, recorded["client_turn_ids"])))
    )
    connection.execute(
        """
        INSERT INTO voice_reply_publication (
            assistant_turn_id, session_id, client_turn_ids, published_at, published_by
        ) VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(assistant_turn_id) DO UPDATE
        SET client_turn_ids = excluded.client_turn_ids
        """,
        (
            assistant_turn_id,
            cast(str, rows[0]["session_id"]),
            json.dumps([*bound, *(turn for turn in earlier if turn not in bound)]),
            _utc_now(),
            None if claim_token is None else _claimant_of(claim_token),
        ),
    )
    return turn_ids


def _boundary_identity(session_id: str, client_turn_ids: Sequence[str]) -> str:
    """A claimed reply boundary's own key (`turns.voice_reply_id`)."""
    boundary = "\0".join(client_turn_ids)
    return hashlib.sha256(f"{session_id}\0{boundary}".encode()).hexdigest()


def _stored_answer(
    connection: sqlite3.Connection,
    answer_id: int,
    *,
    inserted: bool,
    verdict: AnswerVerdict,
) -> VoiceReplyWriteResult:
    """The stored answer `answer_id`, as a write answering its turn is told it."""
    row = connection.execute(
        "SELECT modality, language, text, audio_path FROM turns WHERE id = ?",
        (answer_id,),
    ).fetchone()
    if row is None:
        raise RuntimeError("SQLite did not resolve the stored answer")
    visible = _visible_answer(row["text"], row["language"])
    return VoiceReplyWriteResult(
        turn_id=answer_id,
        inserted=inserted,
        modality=cast(str, row["modality"]),
        language=cast(str, row["language"]),
        text=visible,
        verdict=verdict,
        has_audio=row["audio_path"] is not None and visible == row["text"],
    )


def _join_answer(
    connection: sqlite3.Connection, answer_id: int, turn_ids: Sequence[str]
) -> None:
    """Bind these `transcribed` intakes to a stored answer, their claims ended as
    answered by it, in the caller's write transaction.

    Whole (words, or a voice already published), the answer completes them now and
    records them published with it. Still to be voiced, they join the one living claim
    its other intakes are under, whose publication then completes them all; with none,
    they wait unclaimed for the store's re-voice of it (C3 Part 6).
    """
    if not turn_ids:
        return
    answer = connection.execute(
        "SELECT modality, audio_path, interrupted_reason FROM turns WHERE id = ?",
        (answer_id,),
    ).fetchone()
    if answer is None:
        raise RuntimeError("SQLite did not resolve the stored answer")
    placeholders = ", ".join("?" for _ in turn_ids)
    whole = (
        answer["modality"] != "voice"
        or answer["audio_path"] is not None
        or answer["interrupted_reason"] is not None
    )
    budget = _reply_budget(connection, answer_id)
    owner: _VoiceClaimAuthority | None = None
    now = time.time()
    if not whole:
        publishers = connection.execute(
            f"""
            SELECT {_CLAIM_AUTHORITY_FIELDS} FROM voice_intake
            WHERE assistant_turn_id = ? AND state = 'transcribed'
              AND claim_token IS NOT NULL AND {_CLAIM_UNTIL} > ?
              AND client_turn_id NOT IN ({placeholders})
            ORDER BY {_CLAIM_UNTIL}
            """,  # noqa: S608 - placeholders match the caller's ids
            (answer_id, now, *turn_ids),
        ).fetchall()
        if len({cast(str, row["claim_token"]) for row in publishers}) == 1:
            owner = _VoiceClaimAuthority.read(publishers[0])
    connection.execute(
        f"""
        UPDATE voice_intake
        SET assistant_turn_id = ?, synthesis_attempts = ?, recovery_voice_claims = ?, updated_at = ?
        WHERE client_turn_id IN ({placeholders}) AND state = 'transcribed'
        """,  # noqa: S608 - placeholders match the caller's ids
        (answer_id, budget.started, budget.claimed, _utc_now(), *turn_ids),
    )
    taken = _take_under_one_claim(connection, dict.fromkeys(turn_ids), owner, now=now)
    if whole:
        _complete_published_reply(connection, answer_id, _ANY_CLAIM, now=now)
    elif owner is None and budget.spent and taken:
        connection.execute(
            f"""
            UPDATE voice_intake SET state = 'failed', outcome = 'failed', recovery_phase = 'terminal',
                recovery_due = NULL, revision = revision + 1
            WHERE client_turn_id IN ({", ".join("?" for _ in taken)})
            """,  # noqa: S608 - placeholders match the joined ids
            taken,
        )


@dataclass(frozen=True, slots=True)
class _NewAnswer:
    """The words of an answer a write would store."""

    modality: str
    language: str
    text: str


_CLAIM_AUTHORITY_FIELDS: Final = """
    claim_token, claim_expires_at, recovery_phase, recovery_due,
    recovery_seq, recovery_observed_at
"""


@dataclass(frozen=True, slots=True)
class _VoiceClaimAuthority:
    """The incumbent generation and both of its clocks, copied together on handover."""

    token: str
    lease: float | None
    phase: str
    due: float | None
    sequence: int
    observed_at: float | None

    @classmethod
    def read(cls, row: sqlite3.Row) -> _VoiceClaimAuthority:
        """Read the private claim projection selected under SQLite's write lock."""
        return cls(
            cast(str, row["claim_token"]), cast(float | None, row["claim_expires_at"]),
            cast(str, row["recovery_phase"]), cast(float | None, row["recovery_due"]),
            cast(int, row["recovery_seq"]), cast(float | None, row["recovery_observed_at"]),
        )


def _take_under_one_claim(
    connection: sqlite3.Connection,
    held_under: Mapping[str, str | None],
    owner: _VoiceClaimAuthority | None,
    *,
    now: float,
) -> tuple[str, ...]:
    """Put these `transcribed` intakes under one claim (`claim`, None for none), in the
    caller's write transaction: each only while it is still held under the claim named
    for it, live, or whatever holds it when none is named. The intakes taken."""
    taken: list[str] = []
    authority = (
        (None, None, "placement", now + _recovery_placement_s(), 0, None) if owner is None
        else (owner.token, owner.lease, owner.phase, owner.due, owner.sequence, owner.observed_at)
    )
    for client_turn_id, held in held_under.items():
        cursor = connection.execute(
            f"""
            UPDATE voice_intake
            SET claim_token = ?, claim_expires_at = ?, recovery_phase = ?, recovery_due = ?,
                recovery_seq = ?, recovery_observed_at = ?, updated_at = ?,
                recovery_fenced_headless_token = CASE WHEN {_CLAIM_UNTIL} <= ?
                    THEN ({_REMEMBER_HEADLESS_FENCE}) ELSE recovery_fenced_headless_token END
            WHERE client_turn_id = ? AND state = 'transcribed'
              AND (? IS NULL OR (claim_token = ? AND {_CLAIM_UNTIL} > ?))
            """,  # noqa: S608 - recovery expressions are fixed module constants
            (*authority, _utc_now(), now, client_turn_id, held, held, now),
        )
        if cursor.rowcount == 1:
            taken.append(client_turn_id)
    return tuple(taken)


def _shared_retry_rows(
    connection: sqlite3.Connection, session_id: str, members: Sequence[int],
    claims: Mapping[str, str], now: float,
) -> tuple[int, ...] | None:
    unique = frozenset(members)
    if len(unique) + len(claims) < 2:
        return None
    [count] = connection.execute(
        f"""
        SELECT COUNT(*) FROM turns AS question
        WHERE question.session_id = ? AND question.role = 'user'
          AND question.id IN (SELECT value FROM json_each(?))
          AND question.reconnect_attempt_count + 1 < ?
          AND question.reconnect_attempt_token IS NULL AND question.reconnect_failure_turn IS NULL
          AND question.reconnect_history_settled = 0 AND question.covered_by_reply IS NULL
          AND NOT EXISTS (SELECT 1 FROM turns WHERE answers_turn_id = question.id)
          AND NOT ({_active_stream_covers_turn("question")})
          AND NOT EXISTS (
              SELECT 1 FROM voice_intake
              WHERE session_id = question.session_id AND client_turn_id = question.client_turn_id
          )
        """,  # noqa: S608 - fixed active-stream predicate
        (session_id, json.dumps(tuple(members)), VOICE_RECOVERY_ATTEMPTS),
    ).fetchone()
    if count != len(unique):
        return None
    if not claims:
        return tuple(unique)
    recognized = connection.execute(
        f"""
        SELECT question.id
        FROM voice_intake AS intake
        JOIN json_each(?) AS held
          ON held.key = intake.client_turn_id AND held.value = intake.claim_token
        JOIN turns AS question
          ON question.session_id = intake.session_id AND question.client_turn_id = intake.client_turn_id
        WHERE intake.session_id = ? AND intake.state = 'transcribed'
          AND intake.assistant_turn_id IS NULL AND {_INTAKE_CLAIM_UNTIL} > ?
          AND intake.attempts + 1 < ?
          AND question.role = 'user' AND question.covered_by_reply IS NULL
          AND question.reconnect_failure_turn IS NULL AND question.reconnect_history_settled = 0
          AND NOT EXISTS (SELECT 1 FROM turns WHERE answers_turn_id = question.id)
          AND NOT ({_active_stream_covers_turn("question")})
        """,  # noqa: S608 - fixed claim authority predicate
        (json.dumps(dict(claims)), session_id, now, VOICE_RECOVERY_ATTEMPTS),
    ).fetchall()
    if len(recognized) != len(claims):
        return None
    return (*unique, *(cast(int, row["id"]) for row in recognized))


def _consume_reconnect_attempt(connection: sqlite3.Connection, user_turn_id: int, token: str) -> None:
    deleted = connection.execute(
        """
        UPDATE turns SET reconnect_attempt_token = NULL, reconnect_attempt_expires = NULL,
                         reconnect_attempt_count = 0
        WHERE id = ? AND reconnect_attempt_token = ? AND reconnect_attempt_expires > ?
        """,
        (user_turn_id, token, time.time()),
    )
    if deleted.rowcount != 1:
        raise AnswerMembershipConflict("reconnect attempt no longer owns the question")


def _queue_answer_display(
    connection: sqlite3.Connection,
    session_id: str,
    answer_id: int,
    *,
    enabled: bool | None = None,
    publisher_owner: str | None = None,
) -> None:
    should_queue = _track_display_delivery.get() if enabled is None else enabled
    if should_queue:
        connection.execute(
            "INSERT INTO answer_display_outbox "
            "(answer_id, session_id, deadline, publisher_owner) VALUES (?, ?, ?, ?)",
            (
                answer_id,
                session_id,
                _display_wall_time() + VOICE_REPLY_OUTER_BOUND_S,
                publisher_owner,
            ),
        )


def _record_reconnect_failure(
    connection: sqlite3.Connection, session_id: str, user_turn_id: int, language: str,
) -> tuple[int, str] | None:
    """Insert a visible settlement separately from the canonical answer relation."""
    text = {
        "es": "No se pudo procesar tu pregunta.",
        "pt": "Sua pergunta não pôde ser processada.",
        "ru": "Не удалось обработать ваш вопрос.",
    }.get(language, "Your question couldn't be processed.")
    row = connection.execute(
        f"""
        INSERT INTO turns (session_id, ts, role, modality, language, text, presentation_seq)
        SELECT session_id, ?, 'assistant', 'text', ?, ?, ?
        FROM turns AS question
        WHERE question.id = ? AND question.session_id = ?
          AND question.reconnect_history_settled = 0 AND question.covered_by_reply IS NULL
          AND NOT EXISTS (SELECT 1 FROM turns WHERE answers_turn_id = question.id)
          AND NOT ({_active_stream_covers_turn("question")})
        RETURNING id
        """,  # noqa: S608 - fixed active-stream predicate
        (_utc_now(), language, text, _next_presentation_seq(connection, session_id), user_turn_id, session_id),
    ).fetchone()
    if row is None:
        return None
    failure_turn_id = cast(int, row["id"])
    _queue_answer_display(connection, session_id, failure_turn_id)
    connection.execute(
        """
        UPDATE turns SET reconnect_failure_turn = ?,
                         reconnect_attempt_token = NULL, reconnect_attempt_expires = NULL
        WHERE id = ?
        """,
        (failure_turn_id, user_turn_id),
    )
    return failure_turn_id, text


def _settle_answer_members(
    connection: sqlite3.Connection,
    session_id: str,
    answer_id: int,
    primary: int | None,
    members: Sequence[int],
) -> None:
    """Compare and set secondary memberships inside the answer transaction."""
    for member in dict.fromkeys(members):
        if member == primary:
            continue
        try:
            updated = connection.execute(
                f"""
                UPDATE turns SET covered_by_reply = ?
                WHERE session_id = ? AND id = ? AND role = 'user'
                  AND reconnect_history_settled = 0 AND covered_by_reply IS NULL
                  AND reconnect_failure_turn IS NULL
                  AND NOT EXISTS (SELECT 1 FROM turns AS answer WHERE answer.answers_turn_id = turns.id)
                  AND NOT ({_active_stream_covers_turn("turns")})
                  AND NOT EXISTS (
                      SELECT 1 FROM voice_intake AS intake
                      WHERE intake.client_turn_id = turns.client_turn_id
                        AND intake.session_id = turns.session_id
                        AND intake.assistant_turn_id IS NOT NULL
                  )
                """,  # noqa: S608 - fixed active-stream predicate
                (answer_id, session_id, member),
            )
        except sqlite3.IntegrityError as failure:
            raise AnswerMemberWriteError(member) from failure
        if updated.rowcount != 1:
            raise AnswerMembershipConflict("shared answer member is unavailable")


def _answers_ahead_of_an_earlier_turn(
    connection: sqlite3.Connection, client_turn_ids: Sequence[str]
) -> bool:
    """Whether a new reply to these intakes would answer the newest of them while an
    earlier recognized turn of its session, none of them, is still unanswered."""
    marks = ", ".join("?" for _ in client_turn_ids)
    row = connection.execute(
        f"""
        SELECT 1 FROM voice_intake AS newest
        WHERE newest.client_turn_id = ? AND newest.assistant_turn_id IS NULL
          AND EXISTS (
              SELECT 1 FROM voice_intake AS earlier
              WHERE earlier.session_id = newest.session_id
                AND earlier.session_ordinal < newest.session_ordinal
                AND earlier.state = 'transcribed'
                AND earlier.assistant_turn_id IS NULL
                AND earlier.client_turn_id NOT IN ({marks})
          )
        """,  # noqa: S608 - placeholders match a bounded caller list
        (client_turn_ids[-1], *client_turn_ids),
    ).fetchone()
    return row is not None


def _answer_user_turn(
    connection: sqlite3.Connection,
    session_id: str,
    *,
    answers_turn_id: int | None,
    claim_tokens: Mapping[str, str],
    answer: _NewAnswer | int,
    covered_turn_ids: Sequence[int] = (),
    reserved_presentation_seq: int | None = None,
    interrupted_reason: str | None = None,
    queue_display: bool | None = None,
    display_publisher_owner: str | None = None,
    allow_expired_claims: bool = False,
    settle_words_only: bool = False,
    published_by_claim: str | None = None,
    data_dir: Path | None = None,
    queue_display_on_reap: bool | Callable[[], bool] = True,
    account_id: str | None = None,
    promoted: list[PromotedStream] | None = None,
    reap_dead_streams: bool = True,
    now_wall: float | None = None,
) -> VoiceReplyWriteResult:
    """The one operation that answers a user turn, in the caller's write transaction.

    The turn is `answers_turn_id`, else the stored user turn of the newest claimed
    boundary intake (`claim_tokens`, in boundary order). Compare-and-set on
    `turns.answers_turn_id`: the first answer stored for the turn wins, whichever path
    wrote it. Every intake whose stored user turn it is, and every intake of the
    boundary, is bound to the winning answer here (C3 R3 follow-through); completion
    follows: a text answer completes them at this commit, a voice answer when its audio
    is published (`MemoryStore.set_turn_audio`).

    `answer` is the new answer's words, or a reply stored before its turn was
    recognized, which is keyed to the turn instead of a second answer being stored
    (`_answer_with_stored_reply`).
    """
    wall_now = time.time() if now_wall is None else now_wall
    if reap_dead_streams and data_dir is not None:
        _reap_dead_reply_streams(
            connection,
            data_dir,
            session_id=session_id,
            queue_display=queue_display_on_reap,
            account_id=account_id,
            now=wall_now,
            promoted=promoted,
        )
    claimed = list(claim_tokens)
    rows: dict[str, sqlite3.Row] = {}
    if claimed:
        rows = {
            cast(str, row["client_turn_id"]): row
            for row in connection.execute(
                f"""
                SELECT client_turn_id, session_id, state, claim_token,
                       assistant_turn_id, {_CLAIM_UNTIL} > ? AS claim_current,
                       (SELECT id FROM turns
                        WHERE turns.client_turn_id = voice_intake.client_turn_id
                          AND turns.session_id = voice_intake.session_id AND role = 'user')
                           AS user_turn_id
                FROM voice_intake
                WHERE client_turn_id IN ({", ".join("?" for _ in claimed)})
                """,  # noqa: S608 - placeholders match a bounded caller list
                (wall_now, *claimed),
            )
        }
        if not allow_expired_claims and set(rows) != set(claimed):
            raise StaleVoiceIntakeClaimError("voice reply intake disappeared")
        if answers_turn_id is None and claimed[-1] in rows:
            answers_turn_id = cast(int | None, rows[claimed[-1]]["user_turn_id"])
    claimed_members = {
        turn: cast(int, row["user_turn_id"])
        for turn, row in rows.items()
        if row["user_turn_id"] is not None and row["user_turn_id"] != answers_turn_id
    }
    if allow_expired_claims:
        held = [
            turn
            for turn, row in rows.items()
            if row["session_id"] == session_id
            and row["state"] == "transcribed"
            and row["assistant_turn_id"] is None
        ]
    else:
        held = [
            turn
            for turn, row in rows.items()
            if row["session_id"] == session_id
            and row["state"] == "transcribed"
            and row["claim_token"] == claim_tokens[turn]
            and row["claim_current"]
        ]
    unbound_of_the_turn: list[str] = []
    stored: set[int] = {
        cast(int, row["assistant_turn_id"])
        for row in rows.values()
        if row["assistant_turn_id"] is not None
    }
    primary_stored: set[int] = set()
    if answers_turn_id is not None:
        for row in connection.execute(
            """
            SELECT intake.client_turn_id, intake.state, intake.assistant_turn_id
            FROM voice_intake AS intake
            JOIN turns AS spoken ON spoken.client_turn_id = intake.client_turn_id
            WHERE spoken.id = ? AND intake.session_id = ?
            """,
            (answers_turn_id, session_id),
        ):
            if row["assistant_turn_id"] is not None:
                primary_stored.add(cast(int, row["assistant_turn_id"]))
            elif row["state"] == "transcribed" and row["client_turn_id"] not in rows:
                unbound_of_the_turn.append(cast(str, row["client_turn_id"]))
        for first in connection.execute(
            """
            SELECT id FROM turns WHERE answers_turn_id = ?
            UNION
            SELECT covered_by_reply FROM turns WHERE id = ? AND covered_by_reply IS NOT NULL
            """,
            (answers_turn_id, answers_turn_id),
        ):
            primary_stored.add(cast(int, first[0]))
    stored.update(primary_stored)
    identity = _boundary_identity(session_id, claimed) if claimed else None
    if identity is not None:
        own = connection.execute(
            "SELECT id FROM turns WHERE voice_reply_id = ?", (identity,)
        ).fetchone()
        if own is not None:
            stored.add(cast(int, own["id"]))
    if len(stored) > 1:
        raise RuntimeError("the turn's intakes are bound to more than one answer")
    previous_head = _ordinal_head_among(connection, session_id, [*held, *unbound_of_the_turn])
    if stored:
        (answer_id,) = stored
        if isinstance(answer, _NewAnswer) and claimed_members and (
            answer_id not in primary_stored
            or any(rows[turn]["assistant_turn_id"] != answer_id for turn in claimed_members)
        ):
            raise AnswerMembershipConflict("claimed members do not belong to the stored answer")
        if (
            claimed
            and len(held) == len(claimed)
            and all(row["assistant_turn_id"] == answer_id for row in rows.values())
        ):
            # The claims this writer holds are on the stored answer: it voices it.
            return _stored_answer(connection, answer_id, inserted=False, verdict="won")
        if (
            identity is not None
            and connection.execute(
                "SELECT 1 FROM turns WHERE id = ? AND voice_reply_id = ?",
                (answer_id, identity),
            ).fetchone()
            is not None
        ):
            if (
                claimed
                and all(
                    row["state"] == "completed" and row["assistant_turn_id"] == answer_id
                    for row in rows.values()
                )
                and connection.execute(
                    "SELECT 1 FROM turns WHERE id = ? AND interrupted_reason IS NOT NULL",
                    (answer_id,),
                ).fetchone()
                is not None
            ):
                # An interrupted reply stream already materialized and settled
                # this exact boundary; treat the late write as lost so the reap
                # commits and the caller observes the canonical prefix.
                return _stored_answer(connection, answer_id, inserted=False, verdict="lost")
            if len(held) == len(claimed):
                raise RuntimeError("voice reply boundary was partially committed")
            raise StaleVoiceIntakeClaimError("voice intake claim is no longer current")
        _join_answer(connection, answer_id, [*held, *unbound_of_the_turn])
        if previous_head is not None:
            _resume_ordinal_head(connection, session_id, previous_head)
        return _stored_answer(connection, answer_id, inserted=False, verdict="lost")
    if not allow_expired_claims and len(held) != len(claimed):
        raise StaleVoiceIntakeClaimError("voice intake claim is no longer current")
    if answers_turn_id is not None and connection.execute(
        f"""
        SELECT 1 FROM turns
        WHERE id = ? AND session_id = ? AND ({_active_stream_covers_turn("turns")})
        """,  # noqa: S608 - fixed active-stream predicate
        (answers_turn_id, session_id),
    ).fetchone() is not None:
        raise ReplyStreamConflictError("the user turn has an active reply stream")
    if claimed and connection.execute(
        f"""
        SELECT 1 FROM voice_intake AS intake
        WHERE intake.session_id = ?
          AND intake.client_turn_id IN ({", ".join("?" for _ in claimed)})
          AND ({_active_stream_covers_intake("intake")})
        LIMIT 1
        """,  # noqa: S608 - fixed active-stream predicate, values bound
        (session_id, *claimed),
    ).fetchone() is not None:
        raise ReplyStreamConflictError("a claimed intake has an active reply stream")
    if answers_turn_id is not None and connection.execute(
        """
        SELECT 1 FROM turns WHERE id = ?
          AND (reconnect_history_settled = 1 OR reconnect_failure_turn IS NOT NULL)
        """,
        (answers_turn_id,),
    ).fetchone() is not None:
        raise AnswerMembershipConflict("the user turn already has a settlement")
    if isinstance(answer, int):
        result = _answer_with_stored_reply(
            connection,
            session_id,
            answer,
            answers_turn_id=answers_turn_id,
            claim_tokens=claim_tokens,
            unbound_of_the_turn=unbound_of_the_turn,
            member_turn_ids=(*covered_turn_ids, *claimed_members.values()),
        )
        if previous_head is not None:
            _resume_ordinal_head(connection, session_id, previous_head)
        return result
    now = _utc_now()
    presentation_seq = (
        reserved_presentation_seq
        if reserved_presentation_seq is not None
        else _next_presentation_seq(connection, session_id)
    )
    inserted = connection.execute(
        """
        INSERT INTO turns (
            session_id, ts, role, modality, language, text,
            voice_reply_id, presentation_seq, answers_turn_id, interrupted_reason
        ) VALUES (?, ?, 'assistant', ?, ?, ?, ?, ?, ?, ?)
        RETURNING id
        """,
        (
            session_id,
            now,
            answer.modality,
            answer.language,
            answer.text,
            identity,
            presentation_seq,
            answers_turn_id,
            interrupted_reason,
        ),
    ).fetchone()
    if inserted is None:
        raise RuntimeError("SQLite did not return the answer's id")
    _record_birthday_wish(connection, answer.text)
    answer_id = cast(int, inserted["id"])
    _queue_answer_display(
        connection,
        session_id,
        answer_id,
        enabled=queue_display,
        publisher_owner=display_publisher_owner,
    )
    _settle_answer_members(
        connection, session_id, answer_id, answers_turn_id,
        (*covered_turn_ids, *claimed_members.values()),
    )
    if allow_expired_claims:
        for turn in held:
            connection.execute(
                """
                UPDATE voice_intake
                SET assistant_turn_id = ?, updated_at = ?
                WHERE client_turn_id = ? AND session_id = ?
                  AND state = 'transcribed' AND assistant_turn_id IS NULL
                """,
                (answer_id, now, turn, session_id),
            )
    else:
        for turn in claimed:
            update = connection.execute(
                """
                UPDATE voice_intake
                SET assistant_turn_id = ?, updated_at = ?
                WHERE client_turn_id = ? AND state = 'transcribed' AND claim_token = ?
                """,
                (answer_id, now, turn, claim_tokens[turn]),
            )
            if update.rowcount != 1:
                raise StaleVoiceIntakeClaimError(
                    "voice intake claim changed during reply commit"
                )
    if settle_words_only:
        _join_answer(connection, answer_id, unbound_of_the_turn)
        _complete_published_reply(
            connection,
            answer_id,
            _ANY_CLAIM,
            claim_token=published_by_claim,
            now=wall_now,
        )
    else:
        if answer.modality != "voice":
            # Words alone are whole at this commit, published by the claims answered.
            for claim in dict.fromkeys(claim_tokens.values()):
                _complete_published_reply(
                    connection, answer_id, _UNDER_THE_CLAIM, claim_token=claim
                )
        _join_answer(connection, answer_id, unbound_of_the_turn)
    if previous_head is not None:
        _resume_ordinal_head(connection, session_id, previous_head)
    return _stored_answer(connection, answer_id, inserted=True, verdict="won")


def _active_reply_stream_from_row(row: sqlite3.Row) -> ActiveReplyStream:
    covered = tuple(
        int(item) for item in cast(list[int], json.loads(cast(str, row["covered_turn_ids_json"])))
    )
    clients = tuple(
        str(item) for item in cast(list[str], json.loads(cast(str, row["client_turn_ids_json"])))
    )
    return ActiveReplyStream(
        stream_id=cast(str, row["stream_id"]),
        session_id=cast(str, row["session_id"]),
        answers_turn_id=cast(int, row["answers_turn_id"]),
        covered_turn_ids=covered,
        client_turn_ids=clients,
        voice_reply_id=cast(str | None, row["voice_reply_id"]),
        claim_token=cast(str | None, row["claim_token"]),
        presentation_seq=cast(int, row["presentation_seq"]),
        language=cast(str, row["language"]),
        modality=cast(str, row["modality"]),
        committed_text=cast(str, row["committed_text"]),
        safety_action=bool(row["safety_action"]),
        publisher_owner=cast(str, row["publisher_owner"]),
        owner_generation=cast(str, row["owner_generation"]),
        lease_epoch=cast(int, row["lease_epoch"]),
        segment_ordinal=cast(int, row["segment_ordinal"]),
        started_at=cast(float, row["started_at"]),
        lease_expires_at=cast(float, row["lease_expires_at"]),
    )


def _assistant_commit_event_from_row(row: sqlite3.Row) -> AssistantCommitEvent:
    return AssistantCommitEvent(
        account_id=cast(str, row["account_id"]),
        owner_generation=cast(str, row["owner_generation"]),
        session_id=cast(str, row["session_id"]),
        turn_id=cast(int, row["turn_id"]),
        safety_action=bool(row["safety_action"]),
        interrupted_reason=cast(str | None, row["interrupted_reason"]),
        created_at=cast(str, row["created_at"]),
        attempts=cast(int, row["attempts"]),
        last_error=cast(str | None, row["last_error"]),
        delivered_at=cast(str | None, row["delivered_at"]),
    )


def _materialize_reply_stream(
    connection: sqlite3.Connection,
    data_dir: Path,
    *,
    stream_id: str,
    account_id: str,
    publisher_owner: str,
    lease_epoch: int,
    expected_owner_generation: str,
    takeover: bool,
    final_text: str | None = None,
    modality: str | None = None,
    safety_action: bool = False,
    interrupted_reason: str | None = None,
    queue_display: bool | Callable[[], bool] | None = None,
    now: float | None = None,
) -> PromotedStream | None:
    """Single canonical commit shared by normal finalize and crash promotion.

    Must run inside an active `_voice_write` transaction. Verifies
    `(stream_id, publisher_owner, lease_epoch, owner_generation)` CAS, rechecks
    `publisher_alive` and `lease_expires_at` under the write lock, deletes the
    `active_reply_streams` row, inserts one immutable `turns` row at the
    reserved `presentation_seq`, settles bound `voice_intake` rows as words-only
    when interrupted, and records a durable `assistant_commit_outbox` event in
    the exact same transaction.
    """
    cas_where = (
        "stream_id = ? AND publisher_owner = ? AND lease_epoch = ? AND owner_generation = ?"
    )
    cas_params: tuple[object, ...] = (
        stream_id,
        publisher_owner,
        lease_epoch,
        expected_owner_generation,
    )
    row = connection.execute(
        f"SELECT * FROM active_reply_streams WHERE {cas_where}",  # noqa: S608 - fixed CAS clause
        cas_params,
    ).fetchone()
    if row is None:
        return None
    if owner_generation(connection) != expected_owner_generation:
        return None
    stream = _active_reply_stream_from_row(row)
    effective_safety_action = stream.safety_action or (safety_action and not takeover)
    wall_now = time.time() if now is None else now
    if takeover:
        alive = publisher_alive(data_dir, stream.publisher_owner)
        expired = stream.lease_expires_at <= wall_now
        if alive and not expired:
            return None
        effective_reason: str | None = interrupted_reason or (
            "publisher_lost" if not alive else "lease_expired"
        )
    else:
        if stream.lease_expires_at <= wall_now:
            return None
        if not publisher_alive(data_dir, stream.publisher_owner):
            return None
        effective_reason = interrupted_reason

    effective_text = stream.committed_text if final_text is None else final_text
    if not effective_text or not effective_text.strip():
        raise ValueError("final_text must not be empty")
    effective_modality = stream.modality if modality is None else modality
    _validate_turn("assistant", effective_modality, 16_000)

    # Intersect covered_turn_ids against still-existing user turns (if a secondary
    # turn was deleted while the stream was live, settle the remaining valid members
    # instead of raising AnswerMembershipConflict and stranding the stream).
    candidate_covered = tuple(
        sorted({stream.answers_turn_id, *stream.covered_turn_ids})
    )
    existing_covered = tuple(
        sorted(
            cast(int, crow["id"])
            for crow in connection.execute(
                f"""
                SELECT id FROM turns
                WHERE session_id = ? AND role = 'user'
                  AND id IN ({", ".join("?" for _ in candidate_covered)})
                """,  # noqa: S608 - placeholders match bounded covered turn ids
                (stream.session_id, *candidate_covered),
            )
        )
    )
    if stream.answers_turn_id not in existing_covered:
        connection.execute(
            f"DELETE FROM active_reply_streams WHERE {cas_where}",  # noqa: S608 - fixed CAS clause
            cas_params,
        )
        return None

    # Discover every voice_intake row belonging to answers_turn_id or any covered
    # turn (in addition to client_turn_ids_json) so secondary covered voice turns
    # are never left transcribed with assistant_turn_id IS NULL.
    covered_client_ids = [
        cast(str, irow["client_turn_id"])
        for irow in connection.execute(
            f"""
            SELECT DISTINCT intake.client_turn_id
            FROM voice_intake AS intake
            JOIN turns AS spoken
              ON spoken.session_id = intake.session_id
             AND spoken.client_turn_id = intake.client_turn_id
             AND spoken.role = 'user'
            WHERE intake.session_id = ?
              AND spoken.id IN ({", ".join("?" for _ in existing_covered)})
              AND intake.assistant_turn_id IS NULL
            ORDER BY intake.session_ordinal ASC, intake.client_turn_id ASC
            """,  # noqa: S608 - placeholders match bounded covered turn ids
            (stream.session_id, *existing_covered),
        )
    ]
    all_client_ids = tuple(dict.fromkeys((*stream.client_turn_ids, *covered_client_ids)))

    deleted = connection.execute(
        f"DELETE FROM active_reply_streams WHERE {cas_where}",  # noqa: S608 - fixed CAS clause
        cas_params,
    )
    if deleted.rowcount != 1:
        return None

    # Clear any reconnect attempt held by this reserved turn before committing.
    connection.execute(
        """
        UPDATE turns
        SET reconnect_attempt_token = NULL,
            reconnect_attempt_expires = NULL,
            reconnect_attempt_count = 0
        WHERE id = ? AND session_id = ? AND reconnect_attempt_token IS NOT NULL
        """,
        (stream.answers_turn_id, stream.session_id),
    )

    claim_tokens = {
        cid: (stream.claim_token or "") for cid in all_client_ids
    }
    is_interrupted = effective_reason is not None
    # Once a stream lease is verified live under CAS, it authorizes the canonical
    # commit even if the underlying voice_intake claim has lapsed (or a covered
    # secondary voice intake held a different/expired claim). Check whether every
    # bound intake still holds the stream's live claim; if not, fall back to
    # atomic words-only settlement under _ANY_CLAIM so the released reply is never
    # rolled back and the voice queue never stalls.
    claims_all_current = True
    if all_client_ids:
        if not stream.claim_token:
            claims_all_current = False
        else:
            intake_check = connection.execute(
                f"""
                SELECT COUNT(*) AS total,
                       SUM(
                           CASE
                               WHEN state = 'transcribed'
                                AND assistant_turn_id IS NULL
                                AND claim_token = ?
                                AND {_CLAIM_UNTIL} > ?
                               THEN 1 ELSE 0
                           END
                       ) AS current_count
                FROM voice_intake
                WHERE session_id = ?
                  AND client_turn_id IN ({", ".join("?" for _ in all_client_ids)})
                """,  # noqa: S608 - fixed predicate, placeholders match bound ids
                (stream.claim_token, wall_now, stream.session_id, *all_client_ids),
            ).fetchone()
            if (
                intake_check is None
                or cast(int, intake_check["total"]) != len(all_client_ids)
                or cast(int, intake_check["current_count"] or 0) != len(all_client_ids)
            ):
                claims_all_current = False
    allow_expired = takeover or is_interrupted or not claims_all_current
    words_only = is_interrupted or not claims_all_current
    effective_queue_display = (
        _track_display_delivery.get()
        if queue_display is None
        else _resolve_queue_display(queue_display)
    )
    # On crash takeover, stamp a dead publisher_owner (with token=NULL) so
    # recoverable_answer_display picks A1 up immediately instead of skipping
    # unowned rows while later answers wait until the display deadline.
    # For lease_expired takeover where the original publisher is still alive,
    # synthesize a fresh dead owner hex (no flock marker) so the row is also
    # immediately recoverable without stealing from an active display reservation.
    promoted_display_owner: str | None = None
    if takeover and effective_queue_display:
        promoted_display_owner = (
            stream.publisher_owner
            if not publisher_alive(data_dir, stream.publisher_owner)
            else uuid.uuid4().hex
        )
    result = _answer_user_turn(
        connection,
        stream.session_id,
        answers_turn_id=stream.answers_turn_id,
        claim_tokens=claim_tokens,
        answer=_NewAnswer(effective_modality, stream.language, effective_text),
        covered_turn_ids=existing_covered,
        reserved_presentation_seq=stream.presentation_seq,
        interrupted_reason=effective_reason,
        queue_display=effective_queue_display,
        display_publisher_owner=promoted_display_owner,
        allow_expired_claims=allow_expired,
        settle_words_only=words_only,
        published_by_claim=None if (takeover or not claims_all_current) else stream.claim_token,
        reap_dead_streams=False,
        now_wall=wall_now,
    )
    resolved_generation = stream.owner_generation or owner_generation(connection)
    if result.inserted:
        connection.execute(
            """
            INSERT OR IGNORE INTO assistant_commit_outbox (
                account_id, owner_generation, session_id, turn_id,
                safety_action, interrupted_reason, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                account_id,
                resolved_generation,
                stream.session_id,
                result.turn_id,
                int(effective_safety_action),
                effective_reason,
                _utc_now(),
            ),
        )
    return PromotedStream(
        stream_id=stream.stream_id,
        session_id=stream.session_id,
        turn_id=result.turn_id,
        answers_turn_id=stream.answers_turn_id,
        covered_turn_ids=existing_covered,
        client_turn_ids=all_client_ids,
        presentation_seq=stream.presentation_seq,
        modality=result.modality,
        language=result.language,
        text=result.text,
        safety_action=effective_safety_action,
        interrupted_reason=effective_reason,
        account_id=account_id,
        owner_generation=resolved_generation,
        queued_display=effective_queue_display and result.inserted,
        inserted=result.inserted,
    )


PENDING_STREAM_WITHDRAWALS_DIR: Final = ".pending-stream-withdrawals"


def _pending_withdrawal_marker(
    data_dir: Path,
    stream_id: str,
    publisher_owner: str,
    lease_epoch: int,
    owner_generation: str,
) -> Path:
    digest = hashlib.blake2s(
        f"{stream_id}\0{publisher_owner}\0{lease_epoch}\0{owner_generation}".encode(),
        digest_size=16,
    ).hexdigest()
    return data_dir.resolve() / PENDING_STREAM_WITHDRAWALS_DIR / digest


def _note_pending_stream_withdrawal(marker: Path) -> None:
    with write_fence.durable():
        try:
            os.mkdir(marker.parent, 0o700)
        except FileExistsError:
            pass
        except FileNotFoundError:
            return
        try:
            descriptor = os.open(marker, os.O_WRONLY | os.O_CREAT, 0o600)
        except FileNotFoundError:
            return
        os.close(descriptor)


def _is_pending_stream_withdrawal(marker: Path) -> bool:
    return marker.exists()


def _reap_dead_reply_streams(
    connection: sqlite3.Connection,
    data_dir: Path,
    *,
    session_id: str | None = None,
    exclude_sessions: Collection[str] = (),
    queue_display: bool | Callable[[], bool],
    account_id: str | None = None,
    now: float | None = None,
    promoted: list[PromotedStream] | None = None,
) -> list[PromotedStream]:
    """Promote dead or expired `active_reply_streams` rows inside the write lock.

    Process liveness uses `publisher_alive(data_dir, publisher_owner)`, which
    assumes a shared local POSIX filesystem (matching `answer_display_outbox`).
    A stream remains live while both `publisher_alive(...)` is True and
    `lease_expires_at > now`.
    """
    clauses: list[str] = []
    params: list[object] = []
    if session_id is not None:
        clauses.append("session_id = ?")
        params.append(session_id)
    excluded = tuple(dict.fromkeys(exclude_sessions))
    if excluded:
        clauses.append(f"session_id NOT IN ({', '.join('?' for _ in excluded)})")
        params.extend(excluded)
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    rows = connection.execute(
        f"""
        SELECT stream_id, publisher_owner, lease_epoch, owner_generation, lease_expires_at
        FROM active_reply_streams
        {where}
        ORDER BY presentation_seq ASC, started_at ASC, stream_id ASC
        """,  # noqa: S608 - fixed predicates, values bound
        params,
    ).fetchall()
    if not rows:
        return []
    wall_now = time.time() if now is None else now
    results: list[PromotedStream] = []
    resolved_account: str | None = account_id
    for row in rows:
        stream_id = cast(str, row["stream_id"])
        owner = cast(str, row["publisher_owner"])
        lease_epoch = cast(int, row["lease_epoch"])
        generation = cast(str, row["owner_generation"])
        withdrawal_marker = _pending_withdrawal_marker(
            data_dir, stream_id, owner, lease_epoch, generation
        )
        if _is_pending_stream_withdrawal(withdrawal_marker):
            connection.execute(
                "DELETE FROM active_reply_streams WHERE stream_id = ? AND publisher_owner = ? "
                "AND lease_epoch = ? AND owner_generation = ?",
                (stream_id, owner, lease_epoch, generation),
            )
            _schedule_post_commit_unlink(withdrawal_marker)
            continue
        expired = cast(float, row["lease_expires_at"]) <= wall_now
        alive = publisher_alive(data_dir, owner)
        if alive and not expired:
            continue
        if resolved_account is None:
            resolved_account = account_for_root(data_dir)
        item = _materialize_reply_stream(
            connection,
            data_dir,
            stream_id=stream_id,
            account_id=resolved_account,
            publisher_owner=owner,
            lease_epoch=lease_epoch,
            expected_owner_generation=generation,
            takeover=True,
            interrupted_reason="publisher_lost" if not alive else "lease_expired",
            queue_display=queue_display,
            now=wall_now,
        )
        if item is not None:
            results.append(item)
            if promoted is not None:
                promoted.append(item)
    return results


def _answer_with_stored_reply(
    connection: sqlite3.Connection,
    session_id: str,
    reply_turn_id: int,
    *,
    answers_turn_id: int | None,
    claim_tokens: Mapping[str, str],
    unbound_of_the_turn: Sequence[str],
    member_turn_ids: Sequence[int] = (),
) -> VoiceReplyWriteResult:
    """Key a reply stored before its turn was recognized (the intake deadline's note)
    to that turn and bind the turn's intakes to it, in the caller's write transaction.

    The note is whole at its words: it was spoken as it was given, while its turn was
    still being recognized, and the store never voices it again. Its intakes complete
    here, recorded published with it once its voice is stored, as any answer's are.
    """
    note = connection.execute(
        "SELECT role, session_id, answers_turn_id, modality, audio_path FROM turns"
        " WHERE id = ?",
        (reply_turn_id,),
    ).fetchone()
    if note is None or note["role"] != "assistant" or note["session_id"] != session_id:
        raise ValueError("reply_turn_id must name a reply of the session")
    if note["answers_turn_id"] is not None:
        raise RuntimeError("the stored reply already answers another turn")
    now = _utc_now()
    if answers_turn_id is not None:
        connection.execute(
            "UPDATE turns SET answers_turn_id = ? WHERE id = ?",
            (answers_turn_id, reply_turn_id),
        )
    if member_turn_ids:
        _settle_answer_members(
            connection, session_id, reply_turn_id, answers_turn_id, member_turn_ids
        )
    for turn, claim in claim_tokens.items():
        update = connection.execute(
            """
            UPDATE voice_intake
            SET assistant_turn_id = ?, updated_at = ?
            WHERE client_turn_id = ? AND state = 'transcribed' AND claim_token = ?
            """,
            (reply_turn_id, now, turn, claim),
        )
        if update.rowcount != 1:
            raise StaleVoiceIntakeClaimError(
                "voice intake claim changed during reply commit"
            )
    if note["modality"] != "voice" or note["audio_path"] is not None:
        for claim in dict.fromkeys(claim_tokens.values()):
            _complete_published_reply(
                connection, reply_turn_id, _UNDER_THE_CLAIM, claim_token=claim
            )
        _join_answer(connection, reply_turn_id, unbound_of_the_turn)
    else:
        if unbound_of_the_turn:
            placeholders = ", ".join("?" for _ in unbound_of_the_turn)
            connection.execute(
                f"""
                UPDATE voice_intake SET assistant_turn_id = ?, updated_at = ?
                WHERE client_turn_id IN ({placeholders}) AND state = 'transcribed'
                """,  # noqa: S608 - placeholders match the caller's ids
                (reply_turn_id, now, *unbound_of_the_turn),
            )
        publishers = {_claimant_of(claim) for claim in claim_tokens.values() if claim}
        if len(publishers) > 1:
            raise RuntimeError("stored reply crossed claimant publishers")
        publisher = next(iter(publishers), None)
        connection.execute(
            """
            UPDATE voice_intake
            SET state = 'completed', claim_token = NULL, claim_expires_at = NULL,
                published_by = COALESCE(published_by, ?), pcm = X'',
                revision = revision + 1, updated_at = ?
            WHERE assistant_turn_id = ? AND state = 'transcribed'
            """,
            (publisher, now, reply_turn_id),
        )
    return _stored_answer(connection, reply_turn_id, inserted=False, verdict="won")


def _peaks_from_pcm(audio: bytes, buckets: int = 40) -> str:
    """Summarize little-endian int16 mono PCM into base64 peak buckets."""
    import numpy as np

    sample_count = len(audio) // 2
    if sample_count == 0 or buckets <= 0:
        return base64.b64encode(bytes(buckets)).decode("ascii")

    # int32 before abs: -32768 has no int16 magnitude.
    magnitudes = np.abs(np.frombuffer(audio, dtype="<i2", count=sample_count).astype(np.int32))
    edges = np.arange(buckets + 1, dtype=np.int64) * sample_count // buckets
    starts = edges[:-1]
    # With fewer samples than buckets some buckets are empty and stay 0; the
    # others tile the clip, so each runs up to the next one's start.
    filled = edges[1:] > starts
    peaks = np.zeros(buckets, dtype=np.int64)
    peaks[filled] = np.maximum.reduceat(magnitudes, starts[filled])
    scaled = np.minimum(peaks, 32767) * 255 // 32767
    return base64.b64encode(scaled.astype(np.uint8).tobytes()).decode("ascii")


def _pcm_wav_duration(source: BufferedReader, file_size: int) -> int | None:
    header = source.read(12)
    if len(header) != 12:
        return None
    riff, riff_size, wave_type = struct.unpack("<4sI4s", header)
    riff_end = riff_size + 8
    if riff != b"RIFF" or wave_type != b"WAVE" or riff_end > file_size:
        return None

    frame_size = sample_rate = 0
    # Skip payloads by offset and cap the work for files with many tiny chunks.
    for _ in range(512):
        if source.tell() + 8 > riff_end:
            return None
        header = source.read(8)
        if len(header) != 8:
            return None
        chunk_type, chunk_size = struct.unpack("<4sI", header)
        next_chunk = source.tell() + chunk_size + (chunk_size & 1)
        if next_chunk > riff_end:
            return None
        if chunk_type == b"fmt ":
            fmt = source.read(min(chunk_size, 40))
            if len(fmt) < 16:
                return None
            encoding, channels, sample_rate, _, frame_size, bits = struct.unpack_from("<HHIIHH", fmt)
            if encoding == 0xFFFE and len(fmt) >= 40:
                extension_size = int.from_bytes(fmt[16:18], "little")
                pcm_subtype = bytes.fromhex("0100000000001000800000aa00389b71")
                if extension_size >= 22 and fmt[24:40] == pcm_subtype:
                    encoding = 1
            if (
                encoding != 1 or not sample_rate or not frame_size
                or frame_size != channels * ((bits + 7) // 8)
            ):
                return None
        elif chunk_type == b"data":
            if not frame_size or chunk_size % frame_size:
                return None
            return (chunk_size // frame_size) * 1000 // sample_rate
        source.seek(next_chunk)
    return None


def _wav_archive_name(session_id: str, turn_id: int) -> Path:
    """A new audio version never overwrites a file referenced by a read view."""
    filename = f"{turn_id}.{uuid.uuid4().hex}.wav"
    return Path("audio") / session_id / filename


def _discard_wav(path: Path, failure: BaseException) -> None:
    """Clean up only owned artifacts without replacing the primary failure."""
    try:
        path.unlink(missing_ok=True)
    except OSError as cleanup:
        failure.add_note(f"Uncommitted voice archive cleanup failed for {path.name}: {cleanup}")


def _prepare_wav(path: Path, audio: bytes, sample_rate: int) -> Path:
    """Write and sync a generation-unique WAV without holding SQLite ownership."""
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with wave.open(str(temporary), "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(sample_rate)
            wav_file.writeframes(audio)
        file_fd = os.open(temporary, os.O_RDONLY)
        try:
            os.fsync(file_fd)
        finally:
            os.close(file_fd)
    except BaseException as failure:
        _discard_wav(temporary, failure)
        raise
    return temporary


def _publish_wav(temporary: Path, path: Path) -> None:
    """Atomically publish a prepared WAV and sync its directory, under the fence."""
    with write_fence.durable():
        os.replace(temporary, path)
        directory_fd = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)


@dataclass(slots=True)
class _PreparedWav:
    """Track the staging file until rename and directory sync both succeed."""

    path: Path
    temporary: Path | None

    def publish(self) -> None:
        if self.temporary is None:
            raise RuntimeError("the prepared WAV has already been published")
        _publish_wav(self.temporary, self.path)
        self.temporary = None


@contextmanager
def _wav_attempt(
    path: Path, audio: bytes, sample_rate: int, *, owns_destination: bool,
) -> Generator[Callable[[], None]]:
    """Keep an owned destination provisional until the enclosing commit finishes."""
    staged = _PreparedWav(path, _prepare_wav(path, audio, sample_rate))
    try:
        yield staged.publish
    except BaseException as failure:
        if owns_destination:
            _discard_wav(path, failure)
        if staged.temporary is not None:
            _discard_wav(staged.temporary, failure)
        raise
    else:
        if staged.temporary is not None:
            staged.temporary.unlink(missing_ok=True)


def _write_wav(path: Path, audio: bytes, sample_rate: int) -> None:
    """Atomically prepare and publish a WAV at the caller's stable destination."""
    with _wav_attempt(path, audio, sample_rate, owns_destination=False) as publish:
        publish()
