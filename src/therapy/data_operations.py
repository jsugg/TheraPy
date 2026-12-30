"""Isolated control storage. No production startup path activates this module."""

from __future__ import annotations

import asyncio
import fcntl
import inspect
import json
import math
import os
import re
import shutil
import sqlite3
import stat
import tempfile
import time
from collections.abc import (
    Awaitable,
    Callable,
    Coroutine,
    Generator,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from contextlib import ExitStack, closing, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from pathlib import Path
from tempfile import mkdtemp
from types import MappingProxyType
from typing import Any, BinaryIO, Literal, TypeGuard, cast
from uuid import UUID, uuid4, uuid5

from therapy import root_publication as publication
from therapy.backup_receipts import (
    BackupBinding,
    BackupReceipt,
    BackupRefused,
    verify_receipt,
)
from therapy.control_format import (
    FORMAT_MARKER,
    ControlFormatError,
    ControlFormatUnavailable,
    check_compatibility,
)
from therapy.database import LEGACY_DATABASE_NAME, database_path
from therapy.owned_sockets import OwnedSocket, OwnedSocketPath
from therapy.root_publication import exchange as _exchange_roots
from therapy.root_publication import preflight as _preflight_exchange
from therapy.voice.workers.boot_record import (
    DataDirOwnership,
    RecordHeldElsewhere,
    ownership_lock,
)

CONTROL_FORMAT_VERSION = 3
_KINDS = {"restore", "erase", "delete", "export", "maintenance", "conversation_delete", "memory_delete", "link_delete", "erase_all", "targeted_purge"}
_TERMINAL = {"COMPLETED", "NOT_APPLIED"}
_ACCEPTED_RESTORE_PHASES = {"CHECKING", "DRAINING", "APPLYING", "RESOLVING"}
_PHASES = {"BOOT", "OPEN", "RECEIVING", "CHECKING", "DRAINING", "APPLYING", "RESOLVING", "RELOADING", "RETRYING", "OTHER"}
_TRANSITION_CALLERS: dict[tuple[str | None, str, str], str] = {(None, "BOOT", "OPEN"): "transition"}
for _kind in sorted(_KINDS):
    _TRANSITION_CALLERS.update({
        (_kind, "DRAINING", "APPLYING"): "transition",
        (_kind, "DRAINING", "RESOLVING"): "transition",
        (_kind, "APPLYING", "RESOLVING"): "transition",
        (_kind, "RELOADING", "RETRYING"): "transition",
        (_kind, "RETRYING", "RELOADING"): "transition",
        (_kind, "RETRYING", "RESOLVING"): "transition",
        (_kind, "RESOLVING", "RELOADING"): "transition",
        (_kind, "RESOLVING", "RETRYING"): "transition",
        (_kind, "CHECKING", "DRAINING"): "transition" if _kind in {"restore", "export"} else "record_backup_receipt",
    })
    if _kind in {"restore", "export"}:
        _TRANSITION_CALLERS[_kind, "RECEIVING", "CHECKING"] = "begin_checking"
_TRANSITION_CALLERS["erase", "OTHER", "APPLYING"] = "transaction"
_RECOVERY_APPLY_CALLERS: dict[tuple[str | None, str, str], str] = {
    (kind, "RESOLVING", "APPLYING"): "recover_owner" for kind in _KINDS
}
_OWNER_COLUMNS = {
    'answer_display_outbox': frozenset('answer_id session_id deadline token publisher_owner publisher_expires state'.split()),
    'boundaries': frozenset('id kind value created_at'.split()),
    'claim_evidence': frozenset('id claim_kind claim_id source_type source_session_id source_turn_id observed_at language quote_text rationale source_state source_deleted_at source_marker extractor_version validation_event_id evidence_key'.split()),
    'crisis_arcs': frozenset('session_id severity recorded_at source summary_note caring_followup_sent_at'.split()),
    'digests': frozenset('id job_id period_start period_end content state created_at read_at insight_ids_json'.split()),
    'distillation_runs': frozenset('id session_id extractor_version state attempt_count started_at finished_at error result_json'.split()),
    'edges': frozenset('id src dst type statement statement_key status source user_edited first_seen last_seen n_occurrences n_sessions n_auditable_occurrences n_auditable_sessions revalidation_due_at superseded_by'.split()),
    # disposition, snoozed_until, discussed_session_id are optional additive columns in knowledge schema 10.
    'in_app_messages': frozenset('id job_id channel message state created_at seen_at insight_id'.split()),
    'insight_history': frozenset('id insight_id event_type session_id details_json created_at'.split()),
    'lease_clock': frozenset('id boot_epoch'.split()),
    'lifecycle_events': frozenset('id claim_kind claim_id from_status to_status event_type session_id delivery_id details_json created_at'.split()),
    'node_aliases': frozenset('node_id alias alias_key language created_at'.split()),
    'nodes': frozenset('id type statement statement_key status source never_initiate sensitivity user_edited first_seen last_seen n_occurrences n_sessions n_auditable_occurrences n_auditable_sessions revalidation_due_at superseded_by'.split()),
    'observation_inbox': frozenset('id session_id text language client_turn_id created_at processed_at distillation_run_id'.split()),
    'outreach_topic_suppressions': frozenset('topic created_at'.split()),
    'pending_insights': frozenset('id claim_kind claim_id proposal_event_id statement_snapshot evidence_snapshot_json proposed_at state delivery_token delivery_session_id delivery_turn_id delivered_at snoozed_until snooze_count resolved_at note_payload_json created_at updated_at'.split()),
    # withdrawn_at is optional in knowledge schema 7.
    'privacy_purge_events': frozenset('id boundary_digest graph_claims_removed inbox_rows_removed summaries_removed research_documents_removed created_at'.split()),
    'proactivity_jobs': frozenset('id channel due_at idempotency_key topic payload_json state attempt_count next_attempt_at result_json created_at updated_at delivered_at opened_at'.split()),
    'proactivity_settings': frozenset('channel enabled timezone quiet_start quiet_end schedule_time schedule_day frequency topic updated_at timezone_source timezone_declined'.split()),
    'push_subscriptions': frozenset('id endpoint p256dh auth active created_at updated_at'.split()),
    'research_blocks': frozenset('id doc_id anchor page heading text extraction_method confidence needs_review bbox_json edited_at'.split()),
    'research_documents': frozenset('id source_title source_ref filename media_type format content_hash original_size artifact_path extracted_markdown status corpus_state ocr_metadata_json index_model_name index_model_revision index_dimension chunk_policy_version ingested_at updated_at'.split()),
    'research_index': frozenset('id doc_id block_id chunk_ord anchor text content_hash vector model_name model_revision dimension chunk_policy_version indexed_at'.split()),
    'schema_migrations': frozenset('component version applied_at'.split()),
    'semantic_embeddings': frozenset('entity_kind entity_id model_name model_revision dimension content_hash vector indexed_at'.split()),
    'sessions': frozenset('id started_at ended_at summary title recap persona pinned lease_g title_source resume_eligible'.split()),
    'tombstones': frozenset('digest claim_kind created_at'.split()),
    'turns': frozenset('id session_id ts role modality language text audio_path peaks client_turn_id voice_reply_id presentation_seq answers_turn_id reconnect_reply_deferred covered_by_reply reconnect_attempt_count reconnect_attempt_token reconnect_attempt_expires reconnect_refund_until reconnect_failure_turn reconnect_history_settled'.split()),
    'voice_intake': frozenset('client_turn_id session_id session_ordinal pcm sample_rate sample_count sha256 state attempts synthesis_attempts created_at updated_at outcome claim_token claim_expires_at assistant_turn_id published_by revision presentation_seq recovery_phase recovery_seq recovery_observed_at recovery_due recovery_admit_until recovery_placement_paused_at recovery_outage_until recovery_voice_claims recovery_fenced_headless_token stream_provenance'.split()),
    'voice_reply_publication': frozenset('assistant_turn_id session_id client_turn_ids published_at published_by'.split()),
}
_OWNER_IDENTITY_SCHEMAS = {'answer_display_outbox': 'cd3e4bacece44d0ec7a3fd2572acc2693ed8f4c6d345c45ba3bb3362c0dfcd23', 'lease_clock': '03b83cba7dcd4da8624fc041c148c94b9fb7a769d7058a0fe2b13affbfcecd83', 'observation_inbox': '53da9d90fa94e71259a34f682876820a9a42df1e0290017dc1597b0acfea4d2d', 'schema_migrations': 'a792fb9666619f7af415f037640580998678bf0ee3a38ef4cf9f9699ace5d057', 'sessions': '1f15ac95375ad268cb243dc584b8446989ba56858cea3834ce0efb074ef0ced2', 'turns': '69b63f76c14f41effa70daabd2f211b28273967cc39b3731ba19e5bc58ba7f49', 'voice_intake': '1f6283f800ea0f5fa26fbf9fa14fffc3a72aaf2b3adddd4dcce55d18b88fd1aa', 'voice_reply_publication': 'd3889d5a526a6af6743c0a298bdd2ee848d930decf092a2b6629229acef56be3', 'owner_restore_generation': 'a19bc2d67cb71a520da2ebe221e0738c57b2178b3880a92d2e5c00289a84e6dd'}
_OPTIONAL_OWNER_COLUMNS = {
    "owner_restore_generation": frozenset({"id", "token"}),
    "owner_memory_revision": frozenset({"id", "rev"}),
}
#: turns before observation_state and before interrupted_reason, kept until the store opens them.
_EARLIER_OWNER_IDENTITY_SCHEMAS = {
    "turns": frozenset({
        "880937929f2679a840fc6ee654efb07d017de00ce17393e4c3b1fbd5cd1695eb",
        "66e9407e5ca8227a8ce18db05fedb10709a33eb31fb13aeb7ef2188d134b1e1f",
    })
}
_SCHEMA = (
    "CREATE TABLE IF NOT EXISTS schema_migrations(component TEXT PRIMARY KEY, version INTEGER NOT NULL, applied_at TEXT NOT NULL)",
    """CREATE TABLE data_control(
        id INTEGER PRIMARY KEY CHECK(id=1), format_version INTEGER NOT NULL,
        installation_id TEXT NOT NULL, active_epoch INTEGER NOT NULL CHECK(active_epoch>=0),
        main_boot_id TEXT NOT NULL, revision INTEGER NOT NULL CHECK(revision>=0),
        phase TEXT NOT NULL, active_operation TEXT,
        legacy_fingerprint TEXT, legacy_operation_id TEXT, legacy_plan_digest TEXT, legacy_retired INTEGER NOT NULL CHECK(legacy_retired IN (0,1)),
        outage_started_at REAL, outage_elapsed_floor REAL NOT NULL DEFAULT 0,
        overdue INTEGER NOT NULL DEFAULT 0 CHECK(overdue IN (0,1)),
        evidence_generation TEXT NOT NULL DEFAULT '00000000-0000-0000-0000-000000000000',
        required_workers_json TEXT NOT NULL DEFAULT '[]')""",
    """CREATE TABLE data_operation_ids(
        id TEXT PRIMARY KEY, installation_id TEXT NOT NULL, kind TEXT,
        consumed INTEGER NOT NULL CHECK(consumed IN (0,1)), outcome TEXT, committed_epoch INTEGER,
        issued_epoch INTEGER NOT NULL DEFAULT 0, binding_digest TEXT)""",
    """CREATE TABLE data_issued_intents(id TEXT PRIMARY KEY REFERENCES data_operation_ids(id), intent_json TEXT NOT NULL)""",
    """CREATE TABLE data_operations(
        id TEXT PRIMARY KEY REFERENCES data_operation_ids(id), kind TEXT NOT NULL, phase TEXT NOT NULL,
        previous_epoch INTEGER NOT NULL, target_epoch INTEGER, revision INTEGER NOT NULL,
        attempt_id TEXT NOT NULL, plan_json TEXT, plan_digest TEXT,
        deadline REAL, deadline_stage TEXT, stage_started REAL, next_retry REAL, last_failure TEXT,
        binding_json TEXT, binding_digest TEXT, policy_json TEXT, backup_receipt_json TEXT,
        commit_epoch INTEGER, external_work_json TEXT NOT NULL DEFAULT '{}',
        accepted_work_json TEXT NOT NULL DEFAULT '{}', retention_json TEXT NOT NULL DEFAULT '{}',
        physical_settled INTEGER NOT NULL DEFAULT 0, cleanup_attempts INTEGER NOT NULL DEFAULT 0)""",
    """CREATE TABLE data_recovery_evidence(
        id INTEGER PRIMARY KEY CHECK(id=1), installation_id TEXT NOT NULL, epoch INTEGER NOT NULL,
        main_boot_id TEXT NOT NULL, operation_id TEXT NOT NULL, attempt_id TEXT NOT NULL,
        generation TEXT NOT NULL, physical_json TEXT NOT NULL, store_json TEXT, workers_json TEXT NOT NULL)""",
    "CREATE UNIQUE INDEX data_single_active ON data_operations((1)) WHERE phase NOT IN ('COMPLETED','NOT_APPLIED')",
)


class ControlDamaged(RuntimeError):
    pass


class StorageUnavailable(RuntimeError):
    pass


@contextmanager
def _translate_sqlite_busy() -> Generator[None]:
    try:
        yield
    except (sqlite3.OperationalError, ControlDamaged) as exc:
        error = exc if isinstance(exc, sqlite3.OperationalError) else exc.__cause__
        code = getattr(error, "sqlite_errorcode", None)
        if code is not None and code & 0xFF in {sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED}:
            raise StorageUnavailable("SQLite storage is busy") from error
        raise


class OwnershipRequired(RuntimeError):
    pass


class StateConflict(RuntimeError):
    pass


class SourceUnavailable(StateConflict):
    pass


@contextmanager
def _translate_sqlite_storage() -> Generator[None]:
    try:
        yield
    except ControlFormatUnavailable as exc:
        raise StorageUnavailable("SQLite storage is busy") from exc
    except (sqlite3.Error, ControlDamaged) as exc:
        error = exc if isinstance(exc, sqlite3.Error) else exc.__cause__
        code = getattr(error, "sqlite_errorcode", None)
        if code is not None and code & 0xFF in {
            sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED, sqlite3.SQLITE_IOERR,
            sqlite3.SQLITE_CANTOPEN, sqlite3.SQLITE_FULL, sqlite3.SQLITE_READONLY,
            sqlite3.SQLITE_NOMEM, sqlite3.SQLITE_INTERRUPT,
        }:
            raise StorageUnavailable("SQLite storage is unavailable or busy") from error
        raise


@contextmanager
def _recovery_sqlite_errors() -> Generator[None]:
    try:
        with _translate_sqlite_storage():
            yield
    except sqlite3.Error as exc:
        raise ControlDamaged("SQLite refused the elected recovery operation") from exc


@contextmanager
def _publication_errors() -> Generator[None]:
    with _recovery_sqlite_errors():
        try:
            yield
        except publication.PublicationConflict as exc:
            raise StateConflict(str(exc)) from exc
        except BlockingIOError:
            raise
        except (OSError, NotImplementedError, RecordHeldElsewhere) as exc:
            raise StorageUnavailable("Root publication storage is unavailable") from exc


class UnknownOperation(RuntimeError):
    pass


class AlreadyConsumed(StateConflict):
    pass


class IntentConflict(StateConflict):
    pass


def _freeze(value: object) -> object:
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in cast(Mapping[object, object], value).items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in cast(Sequence[object], value))
    return value


def _plain(value: object) -> Any:
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in cast(Mapping[object, object], value).items()}
    if isinstance(value, tuple):
        return [_plain(item) for item in cast(tuple[object, ...], value)]
    return value


def _is_object(value: object) -> TypeGuard[dict[str, Any]]:
    return isinstance(value, dict)


def _is_sequence(value: object) -> TypeGuard[tuple[object, ...] | list[object]]:
    return isinstance(value, (tuple, list))


@dataclass(frozen=True)
class OperationBundle:
    external_work: Mapping[str, Any]
    accepted_work: Mapping[str, Any]
    retention: Mapping[str, Any]

    def __post_init__(self) -> None:
        for name in ("external_work", "accepted_work", "retention"):
            value = getattr(self, name)
            if not isinstance(value, Mapping):
                raise ValueError("Operation bundle fields must be mappings")
            object.__setattr__(self, name, _freeze(json.loads(_bounded(_plain(cast(Mapping[str, object], value))))))


class _OwnerCursor:
    __slots__ = ("__writer", "__rows", "__position", "rowcount", "lastrowid", "description")

    def __init__(self, writer: OwnerWriter, cursor: sqlite3.Cursor | None = None) -> None:
        self.__writer = writer
        self.__rows: list[Any] = [] if cursor is None or cursor.description is None else cursor.fetchall()
        self.__position = 0
        self.rowcount = -1 if cursor is None else cursor.rowcount
        self.lastrowid = None if cursor is None else cursor.lastrowid
        self.description = None if cursor is None else cursor.description

    def execute(self, sql: str, parameters: Sequence[object] | Mapping[str, object] = ()) -> _OwnerCursor:
        return self.__writer.execute(sql, parameters)

    def executemany(self, sql: str, parameters: Iterable[Sequence[object] | Mapping[str, object]]) -> _OwnerCursor:
        return self.__writer.executemany(sql, parameters)

    def fetchone(self) -> Any:
        self.__writer.check()
        if self.__position == len(self.__rows):
            return None
        value = self.__rows[self.__position]
        self.__position += 1
        return value

    def fetchall(self) -> list[Any]:
        self.__writer.check()
        values = self.__rows[self.__position:]
        self.__position = len(self.__rows)
        return values

    def __iter__(self) -> Iterator[Any]:
        while (value := self.fetchone()) is not None:
            yield value


class OwnerWriter:
    __slots__ = ("__run", "__savepoint", "__live", "__active", "__depth")

    def __init__(self, run: Callable[[str, object, bool], sqlite3.Cursor], savepoint: Callable[[str, int], None], live: Callable[[], bool]) -> None:
        self.__live = live
        self.__run = run
        self.__savepoint = savepoint
        self.__active = True
        self.__depth = 0

    def check(self) -> None:
        if not self.__active or not self.__live():
            self.invalidate()
            raise StateConflict("Owner writer is outside its operation")

    def invalidate(self) -> None:
        self.__active = False

    def execute(self, sql: str, parameters: Sequence[object] | Mapping[str, object] = ()) -> _OwnerCursor:
        self.check()
        return _OwnerCursor(self, self.__run(sql, parameters, False))

    def executemany(self, sql: str, parameters: Iterable[Sequence[object] | Mapping[str, object]]) -> _OwnerCursor:
        self.check()
        return _OwnerCursor(self, self.__run(sql, parameters, True))

    def cursor(self) -> _OwnerCursor:
        self.check()
        return _OwnerCursor(self)

    def __enter__(self) -> OwnerWriter:
        self.check()
        self.__depth += 1
        self.__savepoint("SAVEPOINT", self.__depth)
        return self

    def __exit__(self, kind: type[BaseException] | None, value: BaseException | None, trace: object) -> None:
        self.check()
        if kind is not None:
            self.__savepoint("ROLLBACK TO", self.__depth)
        self.__savepoint("RELEASE", self.__depth)
        self.__depth -= 1


def kind_policy(kind: str | None) -> dict[str, Any]:
    if kind not in _KINDS:
        raise ValueError("Unknown operation kind")
    modes = {"conversation_delete": ["session"], "memory_delete": ["node"], "link_delete": ["edge"], "erase_all": ["all"], "targeted_purge": ["purge"]}
    return {"version": 1, "kind": kind, "modes": modes.get(kind, ["all", "single"]),
            "requires_backup": kind not in {"restore", "export"}, "increments_epoch": kind == "restore",
            "receives_bytes": kind in {"restore", "export"},
            "entry_phase": "RECEIVING" if kind in {"restore", "export"} else "CHECKING", "apply_phase": "APPLYING", "release": ["logical", "physical", "text", "voice", "external"]}


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _bounded(value: object) -> str:
    encoded = _canonical(value)
    if len(encoded.encode()) > 65536:
        raise ValueError("Control metadata exceeds its bound")
    return encoded


@dataclass(frozen=True)
class Control:
    installation_id: str
    active_epoch: int
    main_boot_id: str
    revision: int
    phase: str
    operation_id: str | None
    kind: str | None
    attempt_id: str | None
    previous_epoch: int | None
    target_epoch: int | None


@dataclass(frozen=True)
class ResumeOperation:
    expected: Control


@dataclass(frozen=True)
class PublicationSource:
    root: tuple[int, int]
    main_lock: tuple[int, int]
    physical_lock: tuple[int, int] | None
    expected: Control | None
    evidence_generation: str | None


@dataclass(frozen=True)
class RestoreChosenFile:
    source: PublicationSource
    archive: Path
    archive_sha256: str
    boot_id: str


@dataclass(frozen=True)
class RecoverEnrollment:
    source: PublicationSource
    boot_id: str


@dataclass(frozen=True)
class IncompleteOperation:
    operation_id: str
    kind: str
    message: str
    owner_effect: Literal["committed", "not_committed", "unknown"]


@dataclass(frozen=True)
class RootPublication:
    installation_id: str
    epoch: int
    preserved_root: Path
    incomplete: tuple[IncompleteOperation, ...]


@dataclass(frozen=True)
class RecoveryProofs:
    worker_proofs: tuple[dict[str, object], ...]
    external_work: dict[str, object]


@dataclass(frozen=True)
class RecoveryActions:
    validate_restore: Callable[[BinaryIO], None]
    apply_restore: Callable[[OwnerWriter, BinaryIO], OperationBundle]
    apply_local: Callable[[OwnerWriter, Control, dict[str, object]], OperationBundle]
    settle: Callable[[Control, dict[str, object]], RecoveryProofs]


@dataclass(frozen=True)
class _RecoveryLease:
    root_fd: int
    owner_fd: int
    lock_fd: int


@dataclass(frozen=True)
class Receipt:
    id: str
    consumed: bool
    kind: str | None
    outcome: str | None
    committed_epoch: int | None
    detail_expired: bool
    issued_epoch: int
    binding_digest: str | None


def _completed_outcome(external: str, retention: str) -> str:
    obligations = [*json.loads(external).values(), *json.loads(retention).values()]
    return "partial" if any(item["class"] == "non_actionable_partial" for item in obligations) else "complete"


def _unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate legacy intent field")
        result[key] = value
    return result


def _uuid(value: str) -> str:
    if str(UUID(value)) != value:
        raise ValueError("Noncanonical operation identity")
    return value


def _sync_directory(root: Path) -> None:
    descriptor = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


@dataclass(frozen=True)
class RecoveryIssue:
    category: str
    table: str | None = None
    row: str | int | None = None
    field: str | None = None
    path: str | None = None


@dataclass(frozen=True)
class RecoveryControl:
    installation_id: str | None
    active_epoch: int | None
    main_boot_id: str | None
    revision: int | None
    phase: str | None
    operation_id: str | None
    kind: str | None
    attempt_id: str | None
    previous_epoch: int | None
    target_epoch: int | None


@dataclass(frozen=True)
class RecoveryOperation:
    key: str | None
    installation_id: str | None
    receipt: Receipt | None
    commit: str
    ack: str


@dataclass(frozen=True)
class RecoveryHistoryCursor:
    last_key: str
    snapshot: str


@dataclass(frozen=True)
class RecoveryStatus:
    format_version: int | None
    control: RecoveryControl | None
    operations: tuple[RecoveryOperation, ...]
    issues: tuple[RecoveryIssue, ...]
    next_actions: tuple[str, ...]
    next_after: RecoveryHistoryCursor | None = None
    published_recoveries: tuple[RootPublication, ...] = ()


def _status_uuid(value: object, *, canonical: bool = True) -> bool:
    if not isinstance(value, str):
        return False
    try:
        identifier = UUID(value)
    except ValueError:
        return False
    return not canonical or str(identifier) == value


def _status_epoch(value: object) -> bool:
    return type(value) is int and value >= 0


def _status_digest(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _status_time(value: Any) -> bool:
    return type(value) in {int, float} and math.isfinite(value)


class _StatusInspection:
    """Read-only diagnostics. Values in this projection do not authorize work."""

    def __init__(self, reader: sqlite3.Connection, store: DataOperations) -> None:
        self.reader = reader
        self.store = store
        self.issues: list[RecoveryIssue] = []
        self.header: Any = None
        self.installation: Any = None

    def malformed(self, table: str, key: Any, field: str | None = None) -> None:
        issue = RecoveryIssue("malformed", table, key, field)
        if issue not in self.issues:
            self.issues.append(issue)

    def checked(self, table: str, row: sqlite3.Row, field: str, valid: Callable[[Any], bool], *, nullable: bool = False) -> Any:
        value = row[field]
        if (value is None and nullable) or valid(value):
            return value
        self.malformed(table, row["id"], field)
        return None

    def object(self, table: str, row: sqlite3.Row, field: str, *, nullable: bool = False) -> dict[str, Any] | None:
        value = row[field]
        if value is None and nullable:
            return None
        try:
            if isinstance(value, str):
                decoded = json.loads(value, object_pairs_hook=_unique_fields)
                if type(decoded) is dict:
                    return cast(dict[str, Any], decoded)
        except (ValueError, RecursionError):
            pass
        self.malformed(table, row["id"], field)
        return None

    def row(self, table: str, key: object) -> sqlite3.Row | None:
        return self.reader.execute(f'SELECT * FROM "{table}" WHERE id=?', (key,)).fetchone()

    def marker_installation(self) -> Any:
        try:
            marker: object = json.loads((self.store.root / FORMAT_MARKER).read_bytes(), object_pairs_hook=_unique_fields)
        except FileNotFoundError:
            category = "marker_missing"
        except OSError:
            category = "marker_unreadable"
        except (ValueError, RecursionError):
            category = "marker_malformed"
        else:
            if (_is_object(marker) and type(marker.get("format_version")) is int
                and marker["format_version"] == CONTROL_FORMAT_VERSION and _status_uuid(marker.get("installation_id"))):
                return marker["installation_id"]
            category = "marker_malformed"
        self.issues.append(RecoveryIssue(category, path=FORMAT_MARKER))
        return None

    def control(self, header: sqlite3.Row, active: sqlite3.Row | None) -> RecoveryControl:
        def get(field: str, valid: Callable[[Any], bool], **flags: bool) -> Any:
            return self.checked("data_control", header, field, valid, **flags)

        installation = get("installation_id", _status_uuid)
        marker_installation = self.marker_installation()
        if marker_installation is not None and marker_installation != installation:
            self.malformed("data_control", 1, "installation_id")
        if marker_installation != installation:
            installation = None
        self.installation = installation

        epoch = get("active_epoch", _status_epoch)
        if epoch is not None:
            # A nonzero header epoch needs a surviving permanent restore witness.
            if epoch and not self.reader.execute(
                "SELECT 1 FROM data_operation_ids WHERE kind='restore' AND consumed=1 AND committed_epoch=? AND issued_epoch=? LIMIT 1",
                (epoch, epoch - 1),
            ).fetchone():
                self.malformed("data_control", 1, "active_epoch")
                epoch = None

        get("legacy_fingerprint", _status_digest, nullable=True)
        get("legacy_plan_digest", _status_digest, nullable=True)
        legacy_key = get("legacy_operation_id", _status_uuid, nullable=True)
        legacy_fields = ("legacy_fingerprint", "legacy_operation_id", "legacy_plan_digest")
        if 0 < sum(header[field] is not None for field in legacy_fields) < len(legacy_fields):
            for field in legacy_fields:
                if header[field] is not None:
                    self.malformed("data_control", 1, field)
        if legacy_key is not None and self.row("data_operation_ids", legacy_key) is None:
            self.malformed("data_control", 1, "legacy_operation_id")
        try:
            slots = self.store._slots(json.loads(header["required_workers_json"]))  # pyright: ignore[reportPrivateUsage]
        except (ValueError, TypeError, RecursionError):
            self.malformed("data_control", 1, "required_workers_json")
        else:
            if slots != set(self.store.required_workers):
                self.issues.append(RecoveryIssue("configuration", "data_control", 1, "required_workers_json"))

        phase = get("phase", lambda value: isinstance(value, str) and value in _PHASES)
        revision = get("revision", _status_epoch)
        operation = get("active_operation", _status_uuid, nullable=True)
        if active is None:
            kind = attempt = previous = target = None
            if operation is not None:
                self.malformed("data_operations", operation, "id")
                operation = None
        else:
            kind, attempt, previous, target = self.detail_identity(active)
            if active["phase"] != phase or active["revision"] != revision:
                self.malformed("data_operations", active["id"], "phase")
                phase = None
        return RecoveryControl(installation, epoch, get("main_boot_id", lambda value: _status_uuid(value, canonical=False)),
            revision, phase, operation, kind, attempt, previous, target)

    def detail_identity(self, detail: sqlite3.Row) -> tuple[Any, Any, Any, Any]:
        table = "data_operations"
        return (
            self.checked(table, detail, "kind", lambda value: isinstance(value, str) and value in _KINDS),
            self.checked(table, detail, "attempt_id", _status_uuid),
            self.checked(table, detail, "previous_epoch", _status_epoch),
            self.checked(table, detail, "target_epoch", _status_epoch, nullable=True),
        )

    def permanent(self, key: str, row: sqlite3.Row, detail: sqlite3.Row | None,
                  private: sqlite3.Row | None) -> tuple[Any, Receipt | None]:
        table = "data_operation_ids"
        def get(field: str, valid: Callable[[Any], bool], **flags: bool) -> Any:
            return self.checked(table, row, field, valid, **flags)

        installation = get("installation_id", _status_uuid)
        if self.installation is not None and installation != self.installation:
            self.malformed(table, key, "installation_id")
            installation = None
        before = len(self.issues)
        kind = get("kind", lambda value: isinstance(value, str) and value in _KINDS, nullable=detail is None)
        consumed = get("consumed", lambda value: type(value) is int and value in (0, 1))
        outcome = get("outcome", lambda value: value in ("complete", "partial", "not_applied"), nullable=True)
        committed = get("committed_epoch", _status_epoch, nullable=True)
        issued = get("issued_epoch", _status_epoch)
        legacy = key == self.header["legacy_operation_id"]
        digest = get("binding_digest", _status_digest, nullable=legacy)
        if committed is not None and issued is not None and committed != issued + (kind == "restore"):
            self.malformed(table, key, "committed_epoch")
        active_epoch = self.header["active_epoch"]
        if issued is not None and _status_epoch(active_epoch) and issued > active_epoch:
            self.malformed(table, key, "issued_epoch")
        if consumed == 0 and (outcome is not None or committed is not None):
            self.malformed(table, key, "outcome" if outcome is not None else "committed_epoch")
        if consumed == 1 and detail is None and (
            outcome is None or (outcome == "not_applied") != (committed is None)
        ):
            self.malformed(table, key, "outcome")

        intent_table = "data_issued_intents"
        if private is None:
            if consumed != 1 or (detail is not None and not legacy):
                self.malformed(intent_table, key, "id")
        else:
            intent = self.object(intent_table, private, "intent_json")
            if intent is not None and installation is not None and issued is not None:
                # The private intent binds to the issuance epoch, even after a restore.
                issued_state = Control(installation, issued, self.header["main_boot_id"],
                    self.header["revision"], self.header["phase"], None, None, None, None, None)
                try:
                    self.store._intent(issued_state, kind, intent)  # pyright: ignore[reportPrivateUsage]
                    matches = sha256(_bounded(intent).encode()).hexdigest() == digest
                except (IntentConflict, ValueError, TypeError, RecursionError):
                    matches = False
                if not matches:
                    self.malformed(intent_table, key, "intent_json")
        if detail is not None and (detail["kind"] != kind or consumed != 1):
            self.malformed(table, key, "kind" if detail["kind"] != kind else "consumed")
        if self.installation is None:
            return None, None
        if len(self.issues) != before or installation is None:
            return installation, None
        return installation, Receipt(key, bool(consumed), kind, outcome, committed, bool(consumed and detail is None), cast(int, issued), digest)

    def record(self, key: Any, detail: sqlite3.Row | None = None) -> RecoveryOperation:
        table = "data_operations"
        permanent = self.row("data_operation_ids", key)
        detail = self.row(table, key) if detail is None else detail
        private = self.row("data_issued_intents", key)
        if not _status_uuid(key):
            for name, row in (("data_operation_ids", permanent), (table, detail), ("data_issued_intents", private)):
                if row is not None:
                    self.malformed(name, key, "id")
            return RecoveryOperation(None, None, None, "unknown", "unknown")
        if permanent is None:
            if detail is not None:
                self.malformed(table, key, "id")
            if private is not None:
                self.malformed("data_issued_intents", key, "id")
            return RecoveryOperation(key, None, None, "unknown", "unknown")
        installation, receipt = self.permanent(key, permanent, detail, private)
        if detail is None:
            known_uncommitted = receipt is not None and receipt.committed_epoch is None and (
                not receipt.consumed or receipt.outcome == "not_applied")
            return RecoveryOperation(key, installation, receipt, "not_committed" if known_uncommitted else "unknown", "unknown")

        kind, _, previous, target = self.detail_identity(detail)
        phase = self.checked(table, detail, "phase", lambda value: isinstance(value, str) and value in _PHASES | _TERMINAL)
        for field in ("revision", "cleanup_attempts"):
            self.checked(table, detail, field, _status_epoch)
        self.checked(table, detail, "physical_settled", lambda value: type(value) is int and value in (0, 1))
        self.checked(table, detail, "next_retry", _status_time, nullable=True)
        self.checked(table, detail, "last_failure",
            lambda value: isinstance(value, str) and re.fullmatch(r"[a-z_]{1,64}", value) is not None, nullable=True)
        self.object(table, detail, "plan_json", nullable=True)
        self.checked(table, detail, "plan_digest", _status_digest, nullable=True)
        for field in ("external_work_json", "retention_json", "accepted_work_json"):
            work = self.object(table, detail, field)
            if work is not None and not self.well_formed_work(field, work):
                self.malformed(table, key, field)
        if phase in ("CHECKING", "DRAINING"):
            start = self.checked(table, detail, "stage_started", _status_time)
            end = self.checked(table, detail, "deadline", _status_time)
            now = self.store.clock()
            if start is not None and (not _status_time(now) or now < start):
                self.malformed(table, key, "stage_started")
            if start is not None and end is not None and not 0 < end - start <= (30 if phase == "CHECKING" else 300):
                self.malformed(table, key, "deadline")
            if detail["deadline_stage"] != phase:
                self.malformed(table, key, "deadline_stage")

        legacy = key == self.header["legacy_operation_id"]
        policy = self.object(table, detail, "policy_json", nullable=legacy)
        commit = self.commit(detail, receipt, kind, phase, previous, target)
        ack = self.ack(detail, receipt, kind, phase, policy, legacy)
        return RecoveryOperation(key, installation, receipt, commit, ack)

    @staticmethod
    def well_formed_work(field: str, work: dict[str, Any]) -> bool:
        if field == "accepted_work_json":
            return all(_is_object(item) and item.get("source_incarnation")
                and item.get("state") in ("owed", "cancelled", "replied", "delivery_unknown", "acknowledged")
                for item in work.values())
        try:
            DataOperations._obligations(work)  # pyright: ignore[reportPrivateUsage]
        except (ValueError, TypeError, AttributeError, RecursionError):
            return False
        return all(item.get("class") != "executable" or bool(item.get("store")) and field != "retention_json"
            for item in work.values())

    def commit(self, detail: sqlite3.Row, receipt: Receipt | None, kind: Any, phase: Any, previous: Any, target: Any) -> str:
        key = detail["id"]
        witness = self.checked("data_operations", detail, "commit_epoch", _status_epoch, nullable=True)
        if receipt is None or kind is None or previous is None or phase is None:
            return "unknown"
        valid = (target == previous + 1 if kind == "restore" else target is None)
        allowed = phase in ("RESOLVING", "RELOADING", "RETRYING", "COMPLETED") if witness is not None else phase not in ("RELOADING", "RETRYING", "COMPLETED")
        if (not valid or not allowed or detail["commit_epoch"] != witness
            or receipt.committed_epoch != witness or receipt.issued_epoch != previous
            or witness is not None and witness != (target if kind == "restore" else previous)
            or key == self.header["active_operation"] and self.header["active_epoch"] != (previous if witness is None else witness)):
            self.malformed("data_operations", key, "commit_epoch")
            return "unknown"
        return "not_committed" if witness is None else "committed"

    def ack(self, detail: sqlite3.Row, receipt: Receipt | None, kind: Any, phase: Any,
            policy: dict[str, Any] | None, legacy: bool) -> str:
        table, key = "data_operations", detail["id"]
        payload = self.object(table, detail, "backup_receipt_json", nullable=True)
        if kind is None or phase is None:
            return "unknown"
        if not legacy:
            if policy is None:
                return "unknown"
            if policy != {**kind_policy(kind), "backup_server": policy.get("backup_server")}:
                self.malformed(table, key, "policy_json")
                return "unknown"
        required = not legacy and policy is not None and policy["requires_backup"]
        if detail["backup_receipt_json"] is None:
            if required and phase not in ("CHECKING", "RECEIVING", "NOT_APPLIED"):
                self.malformed(table, key, "backup_receipt_json")
                return "unknown"
            return "absent"
        if payload is None:
            return "unknown"
        if not required or phase in ("CHECKING", "RECEIVING"):
            self.malformed(table, key, "backup_receipt_json")
            return "unknown"
        if receipt is None:
            return "unknown"
        assert policy is not None
        if (receipt.binding_digest != detail["binding_digest"]
            or not isinstance(policy["backup_server"], str)
            or (payload.get("server"), payload.get("installation"), payload.get("operation_id"), payload.get("binding_digest"))
                != (policy["backup_server"], self.installation, key, receipt.binding_digest)):
            self.malformed(table, key, "backup_receipt_json")
            return "unknown"
        return "retained"

    def evidence(self) -> None:
        row = self.row("data_recovery_evidence", 1)
        if row is None:
            return
        table = "data_recovery_evidence"
        operation = self.checked(table, row, "operation_id", _status_uuid)
        attempt = self.checked(table, row, "attempt_id", _status_uuid)
        receipt = None if operation is None else self.row("data_operation_ids", operation)
        detail = None if operation is None else self.row("data_operations", operation)
        if receipt is None:
            self.malformed(table, 1, "operation_id")
        if detail is not None and detail["attempt_id"] != attempt:
            self.malformed(table, 1, "attempt_id")
            self.malformed("data_operations", operation, "attempt_id")
        installation = self.checked(table, row, "installation_id", _status_uuid)
        if self.installation is not None and installation != self.installation:
            self.malformed(table, 1, "installation_id")
        for column, expected in (("epoch", self.header["active_epoch"]),
                                 ("main_boot_id", self.header["main_boot_id"]), ("generation", self.header["evidence_generation"])):
            if row[column] != expected:
                self.malformed(table, 1, column)

    def history_snapshot(self) -> str:
        identity = (str(self.store.root), self.installation, self.header["installation_id"],
                    self.header["active_epoch"], self.header["active_operation"], self.header["legacy_operation_id"])
        digest = sha256(ascii(identity).encode("ascii") + b"\n")
        for table in ("data_operation_ids", "data_operations", "data_issued_intents"):
            digest.update(table.encode("ascii") + b"\n")
            for row in self.reader.execute(f'SELECT rowid, * FROM "{table}" ORDER BY id, rowid'):
                # SQLite returns scalar values. The escaped tuple preserves their types and boundaries.
                digest.update(ascii(tuple(row)).encode("ascii") + b"\n")
        return digest.hexdigest()

    def run(self, key: str | None, after: RecoveryHistoryCursor | None) -> RecoveryStatus:

        migration = self.reader.execute("SELECT version FROM schema_migrations WHERE component=?", ("data_control",)).fetchone()
        self.header = self.row("data_control", 1)
        if self.header is None:
            self.malformed("data_control", 1)
            return RecoveryStatus(None, None, (), tuple(self.issues), ("inspect_owner_archive",))
        version = self.header["format_version"]
        if type(version) is not int or version != CONTROL_FORMAT_VERSION or migration is None or migration[0] != version:
            self.malformed("data_control", 1, "format_version")
            version = None
        active_key = self.header["active_operation"]
        active = self.row("data_operations", active_key) if _status_uuid(active_key) else None
        control = self.control(self.header, active)
        self.evidence()
        next_after = None
        if key is None:
            snapshot = None
            last_key = ""
            if after is not None:
                snapshot = self.history_snapshot()
                if snapshot != after.snapshot:
                    self.issues.append(RecoveryIssue("history_changed"))
                    return RecoveryStatus(version, control, (), tuple(self.issues), ("restart_history",))
                last_key = after.last_key
            comparison = ">=" if after is None else ">"
            rows = self.reader.execute(f"""
                SELECT id FROM data_operation_ids WHERE typeof(id)='text' AND id {comparison} ?
                UNION SELECT id FROM data_operations WHERE typeof(id)='text' AND id {comparison} ?
                UNION SELECT id FROM data_issued_intents WHERE typeof(id)='text' AND id {comparison} ?
                ORDER BY id LIMIT 51
            """, (last_key,) * 3).fetchall()
            keys = [row[0] for row in rows[:50]]
            if len(rows) > 50:
                next_after = RecoveryHistoryCursor(keys[-1], snapshot or self.history_snapshot())
            if after is None:
                for table in ("data_operation_ids", "data_operations", "data_issued_intents"):
                    for (row_id,) in self.reader.execute(f'SELECT rowid FROM "{table}" WHERE typeof(id) != ? ORDER BY rowid LIMIT 50', ("text",)):
                        self.malformed(table, row_id, "id")
        else:
            keys = [key]
            if all(self.row(table, key) is None for table in ("data_operation_ids", "data_operations", "data_issued_intents")):
                self.issues.append(RecoveryIssue("missing_key", "data_operation_ids", key, "id"))
                keys = []
        operations = tuple(self.record(item, active if item == active_key else None) for item in keys)
        actions = ("inspect_owner_archive",)
        if next_after is not None:
            actions += ("inspect_history",)
        return RecoveryStatus(version, control, operations, tuple(self.issues), actions, next_after)


class DataOperations:
    def __init__(self, root: Path, *, backup_server: str | None = None,
                 verify_backup: Callable[[dict[str, object]], None] | None = None,
                 required_workers: tuple[str, ...] = ("1", "2"),
                 verify_workers: Callable[[Control, tuple[dict[str, object], ...]], set[str]] | None = None,
                 verify_recovery: Callable[[sqlite3.Connection, Control, dict[str, object]], None] | None = None,
                 clock: Callable[[], float] = time.time,
                 recovery_actions: RecoveryActions | None = None) -> None:
        self.clock = clock
        self.root = root.resolve()
        self.db_path = database_path(self.root)
        self.backup_server = backup_server
        self.verify_backup = verify_backup
        self._slots(required_workers)
        self.required_workers = tuple(required_workers)
        self.verify_workers = verify_workers
        self.verify_recovery = verify_recovery
        self.recovery_actions = recovery_actions
        self._publication_fd: ContextVar[int | None] = ContextVar("publication_fd", default=None)
        self._staging = False
        self._backup_rpcs: set[asyncio.Future[BackupReceipt]] = set()

    @contextmanager
    def _directory_access(self, *, admission: bool = True) -> Generator[None]:
        held = self._publication_fd.get()
        try:
            with publication.lock_directory(self.root, exclusive=False) if held is None else nullcontext(held) as fd:
                if publication.identity(fd) != publication.identity(self.root):
                    raise StateConflict("The held data directory changed")
                if admission:
                    publication.require_admission(self.root)
                yield
        except publication.PublicationConflict as exc:
            raise StateConflict(str(exc)) from exc
        except BlockingIOError as exc:
            raise StorageUnavailable("A root publication holds the directory") from exc

    def _connect(self, *, readonly: bool = False) -> sqlite3.Connection:
        mode = "ro" if readonly else "rw"
        connection = sqlite3.connect(f"{self.db_path.as_uri()}?mode={mode}", uri=True, timeout=0.1, isolation_level=None)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")
        if not readonly:
            connection.execute("PRAGMA synchronous=FULL")
        return connection

    @contextmanager
    def _transaction(self, *, translate_storage: bool = False) -> Generator[sqlite3.Connection]:
        with self._directory_access(admission=True):
            errors = _translate_sqlite_storage if translate_storage else nullcontext
            with errors():
                connection = self._connect()
            try:
                with errors():
                    connection.execute("BEGIN IMMEDIATE")
                    initialized = connection.execute("SELECT 1 FROM sqlite_schema WHERE name='data_control' AND type='table'").fetchone() is not None
                    if initialized:
                        self._load(connection)
                yield connection
                with errors():
                    if initialized or connection.execute("SELECT 1 FROM sqlite_schema WHERE name='data_control' AND type='table'").fetchone() is not None:
                        self._load(connection)
                    connection.commit()
            except BaseException:
                connection.rollback()
                raise
            finally:
                connection.close()

    def transaction(self, expected: Control, action: Callable[[OwnerWriter], OperationBundle]) -> Control:
        if not callable(action) or inspect.iscoroutinefunction(action):
            raise TypeError("Operation action must be synchronous")
        with self._transaction(translate_storage=True) as connection:
            state = self._checked(connection, expected)
            if self._restore_requires_recovery(state):
                raise StateConflict("An accepted restore must apply under elected recovery")
            if state.phase == "OTHER":
                migration = connection.execute("SELECT legacy_operation_id,legacy_retired FROM data_control WHERE id=1").fetchone()
                if state.kind != "erase" or migration[0] != state.operation_id or not migration[1]:
                    raise StateConflict("Only a retired legacy import may reconcile")
                state = self._advance(connection, state, phase="APPLYING")
            else:
                self._validate_intent(connection, state)
            return self._run_owner_action(connection, state, action)

    @contextmanager
    def _owner_writer(self, connection: sqlite3.Connection) -> Generator[OwnerWriter]:
        trusted = [False]
        def authorize(code: int, first: str | None, second: str | None, database: str | None, source: str | None) -> int:
            if trusted[0] or code == sqlite3.SQLITE_PRAGMA and first == "data_version" and second is None:
                return sqlite3.SQLITE_OK
            if code in {sqlite3.SQLITE_TRANSACTION, sqlite3.SQLITE_SAVEPOINT, sqlite3.SQLITE_ATTACH, sqlite3.SQLITE_DETACH, sqlite3.SQLITE_PRAGMA}:
                return sqlite3.SQLITE_DENY
            if code in {sqlite3.SQLITE_INSERT, sqlite3.SQLITE_UPDATE, sqlite3.SQLITE_DELETE, sqlite3.SQLITE_DROP_TABLE, sqlite3.SQLITE_ALTER_TABLE} and first and (first.startswith("data_") or first == "schema_migrations"):
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK
        connection.set_authorizer(authorize)
        def run(sql: str, parameters: object, many: bool) -> sqlite3.Cursor:
            def checked_row(row: Sequence[object] | Mapping[str, object]) -> Sequence[object] | Mapping[str, object]:
                evaluated = dict(row) if isinstance(row, Mapping) else tuple(row)
                writer.check()
                return evaluated
            def checked_rows() -> Iterator[Sequence[object] | Mapping[str, object]]:
                for row in cast(Iterable[Sequence[object] | Mapping[str, object]], parameters):
                    yield checked_row(row)
            try:
                return connection.executemany(sql, checked_rows()) if many else connection.execute(sql, checked_row(cast(Sequence[object] | Mapping[str, object], parameters)))
            finally:
                if not connection.in_transaction:
                    writer.invalidate()
        def savepoint(command: str, depth: int) -> None:
            writer.check()
            trusted[0] = True
            try:
                connection.execute(f"{command} owner_scope_{depth}")
            finally:
                trusted[0] = False
                if not connection.in_transaction:
                    writer.invalidate()
        writer = OwnerWriter(run, savepoint, lambda: connection.in_transaction)
        try:
            yield writer
            writer.check()
        finally:
            writer.invalidate()
            connection.set_authorizer(None)

    def _run_owner_action(
        self, connection: sqlite3.Connection, state: Control, action: Callable[[OwnerWriter], OperationBundle]
    ) -> Control:
        with self._owner_writer(connection) as writer:
            bundle = action(writer)
            if inspect.isawaitable(bundle):
                if inspect.iscoroutine(bundle):
                    bundle.close()
                raise TypeError("Operation action must be synchronous")
            if type(bundle) is not OperationBundle:
                raise TypeError("Operation action must return OperationBundle")
        if any(item.get("class") == "executable" for item in bundle.retention.values()):
            raise ValueError("Retention cannot contain executable work")
        if state.kind == "restore":
            external = self._obligations(_plain(bundle.external_work))
            retained = self._obligations(_plain(bundle.retention))
            result = self._record_restore_commit(connection, state)
            connection.execute("UPDATE data_operations SET external_work_json=?,accepted_work_json=?,retention_json=? WHERE id=?", (external, _bounded(_plain(bundle.accepted_work)), retained, state.operation_id))
        else:
            result = self._record_operation_commit(connection, state, external_work=_plain(bundle.external_work), accepted_work=_plain(bundle.accepted_work), retention=_plain(bundle.retention))
        return result

    @contextmanager
    def _view(self, *, translate_storage: bool = False, admission: bool = True) -> Generator[sqlite3.Connection]:
        with self._directory_access(admission=admission):
            errors = _translate_sqlite_storage if translate_storage else nullcontext
            with errors():
                connection = self._connect(readonly=True)
            try:
                with errors():
                    connection.execute("BEGIN")
                yield connection
            finally:
                connection.close()

    def _load(self, reader: sqlite3.Connection, operation_id: str | None = None, *, full_history: bool = False) -> Control:
        try:
            marker = reader.execute("SELECT version FROM schema_migrations WHERE component='data_control'").fetchone()
            row = reader.execute("SELECT * FROM data_control WHERE id=1").fetchone()
            if marker is None or marker[0] != CONTROL_FORMAT_VERSION or row is None or row["format_version"] != CONTROL_FORMAT_VERSION:
                raise ValueError("Missing control or migration record")
            _uuid(row["installation_id"])
            if not self._staging:
                self._verify_format_identity(row["installation_id"], required=True)
            UUID(row["main_boot_id"])
            if row["active_epoch"] < 0 or row["revision"] < 0 or row["phase"] not in _PHASES:
                raise ValueError("Invalid control state")
            operation = None
            active = row["active_operation"]
            count = reader.execute("SELECT COUNT(*) FROM data_operations WHERE phase NOT IN ('COMPLETED','NOT_APPLIED')").fetchone()[0]
            if active is not None:
                _uuid(active)
                operation = reader.execute("SELECT * FROM data_operations WHERE id=?", (active,)).fetchone()
                receipt = reader.execute("SELECT * FROM data_operation_ids WHERE id=?", (active,)).fetchone()
                if operation is None or receipt is None or not receipt["consumed"] or receipt["installation_id"] != row["installation_id"] or receipt["kind"] != operation["kind"]:
                    raise ValueError("Missing active operation authority")
                _uuid(operation["attempt_id"])
                if count != 1 or operation["kind"] not in _KINDS or operation["phase"] != row["phase"] or operation["revision"] != row["revision"]:
                    raise ValueError("Contradictory active operation")
                if operation["previous_epoch"] > row["active_epoch"]:
                    raise ValueError("Contradictory epoch")
                if operation["kind"] == "restore":
                    if operation["target_epoch"] != operation["previous_epoch"] + 1:
                        raise ValueError("Invalid target epoch")
                    committed = row["phase"] in {"RELOADING", "RETRYING"}
                    wanted = operation["target_epoch"] if committed else operation["previous_epoch"]
                    if row["phase"] != "RESOLVING" and row["active_epoch"] != wanted:
                        raise ValueError("Commit witness disagrees with phase")
            elif count or row["phase"] not in {"BOOT", "OPEN"}:
                raise ValueError("Orphan operation")
            details = reader.execute("SELECT * FROM data_operations") if full_history else reader.execute("SELECT * FROM data_operations WHERE id IN (?,?)", (active, operation_id))
            for detail in details:
                permanent = receipt if detail["id"] == active else reader.execute("SELECT * FROM data_operation_ids WHERE id=?", (detail["id"],)).fetchone()  # pyright: ignore[reportPossiblyUnboundVariable]
                if permanent is None or not permanent["consumed"] or permanent["installation_id"] != row["installation_id"] or permanent["kind"] != detail["kind"]:
                    raise ValueError("Operation and receipt disagree")
                terminal_outcome = {"COMPLETED": "complete", "NOT_APPLIED": "not_applied"}.get(detail["phase"])
                if detail["phase"] == "COMPLETED":
                    terminal_outcome = _completed_outcome(detail["external_work_json"], detail["retention_json"])
                if permanent["outcome"] != terminal_outcome:
                    raise ValueError("Receipt contradicts operation outcome")
                if detail["binding_json"] is not None:
                    digest = sha256(_bounded(json.loads(detail["binding_json"])).encode()).hexdigest()
                    if detail["binding_digest"] != digest or permanent["binding_digest"] != digest or permanent["issued_epoch"] != detail["previous_epoch"]:
                        raise ValueError("Frozen intent contradicts its permanent binding")
                elif detail["id"] != row["legacy_operation_id"]:
                    raise ValueError("Operation has no bound intent")
                if detail["id"] == row["legacy_operation_id"] and detail["phase"] not in _TERMINAL:
                    planned = detail["plan_json"]
                    if not isinstance(planned, str) or _canonical(json.loads(planned)) != planned or sha256(planned.encode()).hexdigest() != row["legacy_plan_digest"] or detail["plan_digest"] != row["legacy_fingerprint"]:
                        raise ValueError("Imported recovery plan is missing or contradictory")
                    if detail["id"] != str(uuid5(UUID(row["installation_id"]), "legacy-erase:" + row["legacy_fingerprint"])):
                        raise ValueError("Imported recovery identity is contradictory")
                if permanent["committed_epoch"] != detail["commit_epoch"]:
                    raise ValueError("Receipt contradicts owner transaction witness")
                self._validate_detail(row, detail, permanent)
                if detail["kind"] == "restore":
                    committed = detail["commit_epoch"] is not None
                    if permanent["committed_epoch"] != (detail["target_epoch"] if committed else None):
                        raise ValueError("Receipt contradicts restore commit")
            state = Control(row["installation_id"], row["active_epoch"], row["main_boot_id"], row["revision"], row["phase"], active,
                           None if operation is None else operation["kind"],
                           None if operation is None else operation["attempt_id"],
                           None if operation is None else operation["previous_epoch"],
                           None if operation is None else operation["target_epoch"])
            self._restore_requires_recovery(state)
            self._evidence(reader, state)
            if full_history:
                for ticket in reader.execute("SELECT * FROM data_operation_ids"):
                    self._validate_ticket(reader, state, ticket)
                if reader.execute("PRAGMA foreign_key_check").fetchone() is not None:
                    raise ValueError("Orphan control history")
            if operation_id is not None:
                ticket = reader.execute("SELECT * FROM data_operation_ids WHERE id=?", (operation_id,)).fetchone()
                if ticket is None:
                    raise UnknownOperation("Operation ID was not issued by this installation")
                self._validate_ticket(reader, state, ticket)
            return state
        except (sqlite3.Error, ValueError, TypeError, KeyError, IndexError, OSError) as exc:
            raise ControlDamaged("Data control is missing or contradictory") from exc

    def _validate_detail(self, control: sqlite3.Row, detail: sqlite3.Row, receipt: sqlite3.Row) -> None:
        phase, kind = detail["phase"], detail["kind"]
        allowed = {value for (operation_kind, source, target) in _TRANSITION_CALLERS if operation_kind == kind for value in (source, target)} | _TERMINAL
        if kind not in _KINDS or phase not in allowed or phase == "OTHER" and (kind != "erase" or detail["id"] != control["legacy_operation_id"]):
            raise ValueError("Invalid operation kind or phase")
        external = json.loads(detail["external_work_json"])
        retained = json.loads(detail["retention_json"])
        self._obligations(external)
        self._obligations(retained)
        if any(item["class"] == "executable" for item in retained.values()):
            raise ValueError("Retention contains executable debt")
        if phase != "OTHER" and detail["id"] != control["legacy_operation_id"]:
            policy = json.loads(detail["policy_json"])
            expected = {**kind_policy(kind), "backup_server": policy.get("backup_server")}
            if policy != expected:
                raise ValueError("Frozen kind policy is inconsistent")
            if phase == "RECEIVING" and not policy["receives_bytes"]:
                raise ValueError("Maintenance has no receiving stage")
            if policy["requires_backup"] and phase not in {"RECEIVING", "CHECKING", "NOT_APPLIED"}:
                acknowledgement = json.loads(detail["backup_receipt_json"]) if detail["backup_receipt_json"] is not None else None
                if not _is_object(acknowledgement) or policy["backup_server"] is None or (acknowledgement.get("server"), acknowledgement.get("installation"), acknowledgement.get("operation_id"), acknowledgement.get("binding_digest")) != (policy["backup_server"], control["installation_id"], detail["id"], detail["binding_digest"]):
                    raise ValueError("Stored backup receipt contradicts the frozen operation")
        if phase in {"CHECKING", "DRAINING"}:
            deadline, start = detail["deadline"], detail["stage_started"]
            if deadline is None or start is None or not math.isfinite(deadline) or not math.isfinite(start) or detail["deadline_stage"] != phase or not 0 < deadline - start <= (30 if phase == "CHECKING" else 300):
                raise ValueError("Stage has no valid independent deadline")
            if not math.isfinite(self.clock()) or self.clock() < start:
                raise ValueError("Stage clock moved backwards")
        elif any(detail[name] is not None for name in ("deadline", "deadline_stage", "stage_started")):
            raise ValueError("Deadline leaked across stages")
        previous, target, committed = detail["previous_epoch"], detail["target_epoch"], detail["commit_epoch"]
        if type(previous) is not int or previous < 0:
            raise ValueError("Invalid previous epoch")
        if kind == "restore":
            if target != previous + 1 or committed not in {None, target}:
                raise ValueError("Invalid restore witness")
        elif target is not None or committed not in {None, previous}:
            raise ValueError("Invalid maintenance witness")
        if phase in {"RELOADING", "RETRYING", "COMPLETED"} and committed is None:
            raise ValueError("Committed phase lost both witnesses")
        if phase in {"RECEIVING", "CHECKING", "DRAINING", "APPLYING", "OTHER", "NOT_APPLIED"} and committed is not None:
            raise ValueError("Uncommitted phase has a commit witness")
        if detail["id"] == control["active_operation"]:
            if control["active_epoch"] != (previous if committed is None else committed):
                raise ValueError("Owner epoch contradicts both witnesses")
        if phase == "COMPLETED" and any(item["class"] == "executable" and item["state"] != "done" for item in external.values()):
            raise ValueError("Terminal operation has executable debt")
        if receipt["issued_epoch"] != previous:
            raise ValueError("Receipt was issued for another epoch")

    def inspect_status(self, ownership: DataDirOwnership | None, K: str | None = None, *, after: RecoveryHistoryCursor | None = None) -> RecoveryStatus:
        """Inspect the elected root in one SQLite read transaction."""
        if not isinstance(ownership, DataDirOwnership) or not ownership.subprocess_fds(ownership_lock(self.root / "voice-workers.json")):
            raise OwnershipRequired("Status requires this root's elected main")
        if K is not None and not _status_uuid(K):
            return RecoveryStatus(None, None, (), (RecoveryIssue("missing_key", "data_operation_ids"),), ())
        if K is not None and after is not None:
            raise ValueError("Choose an operation key or a history cursor")
        if after is not None and not isinstance(cast(object, after), RecoveryHistoryCursor):
            raise TypeError("Pass the history cursor returned by inspect_status")
        try:
            with self._view(admission=False) as reader:
                status = _StatusInspection(reader, self).run(K, after)
                try:
                    recovered = tuple(self._publication_result(pair) for pair in publication.publications(self.root))
                except (OSError, publication.PublicationConflict):
                    return replace(status, issues=(*status.issues, RecoveryIssue("publication_unavailable")))
                return replace(status, published_recoveries=recovered)
        except sqlite3.Error as exc:
            code = getattr(exc, "sqlite_errorcode", 0) & 0xFF
            if code in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
                category = "busy"
            elif code in (sqlite3.SQLITE_ERROR, sqlite3.SQLITE_CORRUPT, sqlite3.SQLITE_NOTADB):
                category = "malformed"
            else:
                category = "io"
        except (OSError, publication.PublicationConflict):
            category = "io"
        except StorageUnavailable:
            category = "busy"
        return RecoveryStatus(None, None, (), (RecoveryIssue(category),), ("retry_status",))

    def read(self) -> Control:
        try:
            with self._view() as reader:
                return self._load(reader)
        except sqlite3.Error as exc:
            raise ControlDamaged("Data control cannot be read") from exc

    def check_integrity(self) -> None:
        with self._view() as reader:
            self._load(reader, full_history=True)

    def _checked(self, connection: sqlite3.Connection, expected: Control) -> Control:
        current = self._load(connection)
        if not connection.execute("SELECT legacy_retired FROM data_control WHERE id=1").fetchone()[0]:
            raise StateConflict("Legacy source retirement must finish before operation dispatch")
        if current != expected:
            raise StateConflict("The operation, epoch, boot, revision or attempt changed")
        return current

    def _legacy(self) -> tuple[str, str] | None:
        path = self.root / ".erase-pending.json"
        try:
            payload = path.read_bytes()
        except FileNotFoundError:
            return None
        try:
            raw = json.loads(payload, object_pairs_hook=_unique_fields)
            rows = raw.get("operations", [raw])
            if not isinstance(rows, list) or not rows:
                raise ValueError
            identities: set[object] = set()
            for item in cast(list[object], rows):
                if not _is_object(item):
                    raise ValueError
                if "operation_id" in item:
                    if not item["operation_id"] or item["operation_id"] in identities:
                        raise ValueError
                    identities.add(item["operation_id"])
                scope = item.get("scope")
                session = item.get("session_id")
                claim = item.get("claim_id")
                if scope not in {"all", "session", "node", "edge", "restore"} or type(item.get("remove_derived")) is not bool:
                    raise ValueError
                if scope == "session":
                    if not isinstance(session, str) or session in {"", ".", ".."} or Path(session).name != session:
                        raise ValueError
                elif session is not None:
                    raise ValueError
                if scope in {"node", "edge"}:
                    if type(claim) is not int:
                        raise ValueError
                elif claim is not None:
                    raise ValueError
                if not isinstance(item.get("client_turn_ids"), list) or not all(isinstance(item, str) for item in item["client_turn_ids"]):
                    raise ValueError
                if any(item.get(key) is not None and not isinstance(item[key], str) for key in ["journal", "dump_directory", "journal_since"]):
                    raise ValueError
                for name in ("database_done", "journal_done"):
                    if name in item and type(item[name]) is not bool:
                        raise ValueError
                for name in ("operation_id", "error_path", "error_reason"):
                    if name in item and item[name] is not None and not isinstance(item[name], str):
                        raise ValueError
                if "media_paths" in item and (not isinstance(item["media_paths"], list) or not all(isinstance(path, str) for path in cast(list[object], item["media_paths"]))):
                    raise ValueError
            return sha256(payload).hexdigest(), json.dumps(raw, sort_keys=True, separators=(",", ":"))
        except (ValueError, TypeError, AttributeError) as exc:
            raise ControlDamaged("Invalid pending legacy erase") from exc

    @staticmethod
    def _identity_schema(reader: sqlite3.Connection, table: str) -> dict[str, list[Any]]:
        columns = [list(row[1:]) for row in reader.execute(f'PRAGMA table_info("{table}")')]
        foreign = sorted(list(row[2:]) for row in reader.execute(f'PRAGMA foreign_key_list("{table}")'))
        unique: list[Any] = []
        for row in reader.execute(f'PRAGMA index_list("{table}")'):
            if row[2]:
                sql = reader.execute("SELECT sql FROM sqlite_schema WHERE name=?", (row[1],)).fetchone()[0]
                unique.append([bool(row[4]), [item[2] for item in reader.execute(f'PRAGMA index_info("{row[1]}")')], None if sql is None else re.sub(r"\s+", "", sql)])
        sql = reader.execute("SELECT sql FROM sqlite_schema WHERE name=?", (table,)).fetchone()[0]
        checks: list[str] = []
        for match in re.finditer(r"\bCHECK\s*\(", sql, re.I):
            depth, end, quoted = 1, match.end(), False
            while depth:
                char = sql[end]
                if char == "'":
                    if quoted and end + 1 < len(sql) and sql[end + 1] == "'":
                        end += 2
                        continue
                    quoted = not quoted
                elif not quoted:
                    depth += (char == "(") - (char == ")")
                end += 1
            expression = sql[match.end():end - 1]
            tokens = re.findall(r"'(?:[^']|'')*'|[A-Za-z_][A-Za-z_0-9]*|[^\s]", expression)
            checks.append("".join(token if token.startswith("'") else token.lower() for token in tokens))
        return {"columns": columns, "foreign": foreign, "unique": sorted(unique), "checks": sorted(checks)}

    def _validate_identity_schema(self, reader: sqlite3.Connection, names: set[str]) -> None:
        for table, expected in _OWNER_IDENTITY_SCHEMAS.items():
            if table == "owner_restore_generation" and table not in names:
                continue
            actual = sha256(_canonical(self._identity_schema(reader, table)).encode()).hexdigest()
            if actual != expected and actual not in _EARLIER_OWNER_IDENTITY_SCHEMAS.get(table, ()):
                raise ControlDamaged(f"Unrecognized owner identity constraints: {table}")

    def initialize(self, ownership: DataDirOwnership | None, *, boot_id: str) -> Control:
        UUID(boot_id)
        with _publication_errors(), self._owned_root(ownership) as (_, owner_fd), self._publication_lock() as root_fd:
            self._complete_publication()
            with self._enrollment_lease(root_fd, owner_fd) as lease:
                image = self._root_image()
                if image == "coherent":
                    return self._initialize_locked(boot_id, ownership)
                if image != "unenrolled":
                    raise ControlDamaged("Ambiguous enrollment requires elected recovery")
                self._publish_enrollment(cast(DataDirOwnership, ownership), lease, boot_id)
        with _publication_errors():
            return self._retire_import()

    @contextmanager
    def _publication_lock(self) -> Generator[int]:
        with publication.lock_directory(self.root, exclusive=True) as fd:
            publication.incoming(self.root)
            token = self._publication_fd.set(fd)
            try:
                yield fd
            finally:
                self._publication_fd.reset(token)

    @contextmanager
    def _enrollment_lease(self, root_fd: int, owner_fd: int) -> Generator[_RecoveryLease]:
        fd = os.open(".data-operation.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC,
                     0o600, dir_fd=root_fd)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            lease = _RecoveryLease(root_fd, owner_fd, fd)
            self._verify_recovery_lease(lease)
            yield lease
        finally:
            os.close(fd)

    def _root_image(self) -> str:
        marker = publication.read_json(self.root / FORMAT_MARKER)
        if marker is not None and marker.get("format_version") != CONTROL_FORMAT_VERSION:
            raise ControlDamaged("Unsupported control format marker")
        if not self.db_path.exists():
            return "ambiguous" if marker is not None else "unenrolled"
        with self._view(admission=False) as reader:
            names = {row[0] for row in reader.execute("SELECT name FROM sqlite_schema WHERE type='table'")}
            tables = {"data_control", "data_operation_ids", "data_issued_intents", "data_operations", "data_recovery_evidence"}
            migration = None if "schema_migrations" not in names else reader.execute(
                "SELECT version FROM schema_migrations WHERE component='data_control'"
            ).fetchone()
            owned = names & tables
            if marker is None and not owned and migration is None:
                return "unenrolled"
            if marker is None or owned != tables or migration is None:
                return "ambiguous"
            if migration[0] != CONTROL_FORMAT_VERSION:
                raise ControlDamaged("Unsupported SQL control format")
            return "coherent"

    def _complete_publication(self) -> None:
        publication.clear_unexchanged(self.root)
        pair = publication.incoming(self.root)
        if pair is None or not os.path.lexists(self.root / publication.CANDIDATE):
            return
        old = pair.old_path(self.root.parent)
        if not os.path.lexists(old):
            if (list(publication.identity(self.root.parent)) != pair.parent_id
                    or list(publication.identity(self.root)) != pair.new_id):
                raise StateConflict("The published root pair cannot be verified")
            self._verify_published_installation(pair)
            if not publication.seal_completed(self.root, pair):
                raise StateConflict("The preserved root's seal cannot be verified")
            publication.finalize(self.root)
            return
        old = pair.verify(self.root)
        self._verify_published_installation(pair)
        if publication.sealed(old):
            publication.sync(publication.evidence(old))
            publication.sync(old)
            if not publication.seal_completed(self.root, pair):
                pair.write(self.root / publication.CANDIDATE)
        else:
            if [list(publication.identity(old / name)) for name in publication.LOCK_NAMES] != pair.old_locks:
                raise StateConflict("The preserved root's locks changed")
            lock = ownership_lock(old / "voice-workers.json")
            owner = DataDirOwnership.take(lock)
            if owner is None:
                raise StorageUnavailable("Cannot verify the former main lock for sealing")
            try:
                with publication.lock_directory(old, exclusive=True) as old_fd:
                    with closing(os.fdopen(os.open(".data-operation.lock", os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC,
                                                    dir_fd=old_fd), "rb")) as physical:
                        fcntl.flock(physical, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        fds = owner.subprocess_fds(lock)
                        held = [list(publication.identity(fd)) for fd in (physical.fileno(), *fds)]
                        if held != pair.old_locks:
                            raise StateConflict("The preserved root's locks changed")
                        pair.verify(self.root)
                        _sync_directory(self.root.parent)
                        publication.seal(old)
            finally:
                owner.release()
        publication.finalize(self.root)

    def _verify_published_installation(self, pair: publication.RootPair) -> None:
        with self._view(admission=False, translate_storage=True) as reader:
            if self._load(reader).installation_id != pair.installation:
                raise ControlDamaged("The published installation disagrees with its root record")

    def _backup_database(self, destination: Path, auxiliary: Path) -> bool:
        if not self.db_path.exists():
            return False
        publication.capture_auxiliary(self.root, auxiliary)
        with closing(self._connect()) as fence:
            fence.execute("BEGIN IMMEDIATE")
            with closing(self._connect(readonly=True)) as source, closing(sqlite3.connect(destination, timeout=0.1)) as dest:
                source.backup(dest)
                dest.execute("PRAGMA journal_mode=DELETE")
        os.chmod(destination, 0o600)
        return True

    @contextmanager
    def _candidate(self, parent_fd: int) -> Generator[Path]:
        root_fd = self._publication_fd.get()
        if root_fd is None:
            raise OwnershipRequired("Candidate preparation requires the held root")
        if not publication.same_mount(root_fd, parent_fd):
            raise StateConflict("The active root and staging parent must share a mount")
        _preflight_exchange(parent_fd)
        stage = Path(mkdtemp(prefix=f".{self.root.name}.recovery-", dir=self.root.parent))
        staged_id = publication.identity(stage)
        try:
            with publication.private_candidate(stage):
                yield stage
        finally:
            if stage.exists() and publication.identity(stage) == staged_id:
                shutil.rmtree(stage)

    def _publish_candidate(self, stage: Path, parent_fd: int, ownership: DataDirOwnership, lease: _RecoveryLease,
                           state: Control, request: str, incomplete: list[dict[str, Any]]) -> publication.RootPair:
        lock = ownership_lock(stage / "voice-workers.json")
        staged_owner = DataDirOwnership.take(lock)
        if staged_owner is None:
            raise StorageUnavailable("Cannot own the staged root")
        try:
            staged = DataOperations(stage)
            with staged._owned_root(staged_owner) as (staged_fd, staged_main), staged._enrollment_lease(staged_fd, staged_main) as next_lease:
                with publication.lock_directory(stage, exclusive=True):
                    pair = publication.RootPair(
                        self.root.name, stage.name, list(publication.identity(parent_fd)),
                        list(publication.identity(lease.root_fd)), list(publication.identity(staged_fd)),
                        [list(publication.identity(item)) for item in (lease.lock_fd, lease.owner_fd)],
                        [list(publication.identity(item)) for item in (next_lease.lock_fd, next_lease.owner_fd)],
                        request, state.installation_id, state.active_epoch, incomplete,
                        parent_path=str(self.root.parent),
                    )
                    exchanged = False
                    try:
                        pair.write(stage / publication.INCOMING)
                        publication.sync_tree(stage)
                        publication.prepare_seal(self.root)
                        pair.write(publication.evidence(self.root) / publication.OUTGOING)
                        os.fsync(parent_fd)
                        self._verify_recovery_lease(lease)
                        staged._verify_recovery_lease(next_lease)
                        if publication.identity(self.root.parent) != publication.identity(parent_fd):
                            raise StateConflict("The publication parent changed")
                        _exchange_roots(parent_fd, self.root.name, stage.name)
                        exchanged = True
                    except BaseException:
                        if not exchanged:
                            try:
                                publication.clear_unexchanged(self.root)
                            except (OSError, publication.PublicationConflict):
                                pass
                        raise
                    os.fsync(parent_fd)
                    old = pair.verify(self.root)
                    ownership.adopt(staged_owner, ownership_lock(self.root / "voice-workers.json"))
                    publication.seal(old)
                    publication.finalize(self.root)
                    os.fsync(parent_fd)
                    return pair
        finally:
            staged_owner.release()

    def _publish_enrollment(self, ownership: DataDirOwnership, lease: _RecoveryLease, boot_id: str, *,
                            repair: bool = False, request: str = "enrollment") -> publication.RootPair:
        parent_fd = os.open(self.root.parent, publication.DIRECTORY_FLAGS)
        try:
            with self._candidate(parent_fd) as stage:
                staged = DataOperations(stage, required_workers=self.required_workers)
                auxiliary = stage / ".source-auxiliary"
                copied = self._backup_database(staged.db_path, auxiliary)
                if copied:
                    publication.save_backup(self.root, staged.db_path, auxiliary)
                if repair and copied:
                    self._strip_control(staged.db_path)
                publication.copy_payload(self.root, stage)
                staged._staging = True
                state = staged._initialize_locked(boot_id, ownership=None)
                staged._staging = False
                return self._publish_candidate(stage, parent_fd, ownership, lease, state, request, [])
        finally:
            os.close(parent_fd)

    @staticmethod
    def _strip_control(path: Path) -> None:
        with closing(sqlite3.connect(path, timeout=0.1)) as writer, writer:
            for table in ("data_recovery_evidence", "data_issued_intents", "data_operations", "data_operation_ids", "data_control"):
                writer.execute(f"DROP TABLE IF EXISTS {table}")
            if writer.execute("SELECT 1 FROM sqlite_schema WHERE name='schema_migrations'").fetchone():
                writer.execute("DELETE FROM schema_migrations WHERE component='data_control'")
                if not writer.execute("SELECT 1 FROM schema_migrations").fetchone():
                    writer.execute("DROP TABLE schema_migrations")

    def _initialize_locked(self, boot_id: str, ownership: DataDirOwnership | None) -> Control:
        try:
            format_version = check_compatibility(self.root, supported=CONTROL_FORMAT_VERSION)
        except ControlFormatError as exc:
            raise ControlDamaged("Unsupported or damaged data control format") from exc
        if format_version not in {0, CONTROL_FORMAT_VERSION}:
            raise ControlDamaged("Unshipped control formats 1 and 2 require explicit reconciliation")
        legacy = self._legacy()
        if not self.db_path.exists():
            artifacts = [path for path in self.root.iterdir() if path.name not in (*publication.LOCK_NAMES, publication.CANDIDATE)]
            if format_version or legacy is not None or artifacts or (self.root / LEGACY_DATABASE_NAME).exists():
                raise ControlDamaged("Existing data requires reconciliation before control initialization")
            descriptor = os.open(self.db_path, os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
            os.close(descriptor)
        with self._transaction() as writer:
            names = {row[0] for row in writer.execute("SELECT name FROM sqlite_schema WHERE type='table' AND name NOT LIKE 'sqlite_%'")}
            marker = None if "schema_migrations" not in names else writer.execute("SELECT version FROM schema_migrations WHERE component='data_control'").fetchone()
            if marker is not None or "data_control" in names or format_version:
                state = self._load(writer)
                self._verify_format_identity(state.installation_id)
                if legacy is not None:
                    self._verify_import(writer, legacy)
                if state.main_boot_id != boot_id:
                    phase = "BOOT" if state.operation_id is None else state.phase
                    self._revoke_evidence(writer)
                    writer.execute("UPDATE data_control SET main_boot_id=?, phase=?, required_workers_json=?, revision=revision+1 WHERE id=1", (boot_id, phase, _canonical(self.required_workers)))
                    if state.operation_id is not None:
                        attempt = self._next_attempt(state, state.phase, boot_id=boot_id)
                        writer.execute("UPDATE data_operations SET revision=revision+1, attempt_id=?, physical_settled=0 WHERE id=?", (attempt, state.operation_id))
                    if state.phase == "RECEIVING":
                        with self._owned_root(ownership) as (root_fd, owner_fd):
                            self._abort_receiving(writer, self._load(writer), root_fd, owner_fd)
            else:
                if not names:
                    allowed = {self.db_path.name + suffix for suffix in ("", "-wal", "-shm", "-journal")}
                    allowed.update((*publication.LOCK_NAMES, publication.CANDIDATE))
                    if legacy is not None or any(path.name not in allowed for path in self.root.iterdir()):
                        raise ControlDamaged("Empty database has unreconciled owner artifacts")
                if names:
                    known = None if "schema_migrations" not in names else writer.execute("SELECT version FROM schema_migrations WHERE component='knowledge'").fetchone()
                    required = {**_OWNER_COLUMNS, **{name: columns for name, columns in _OPTIONAL_OWNER_COLUMNS.items() if name in names}}
                    valid = known is not None and known[0] == 10 and _OWNER_COLUMNS.keys() <= names
                    for table, columns in required.items():
                        actual = {item[1] for item in writer.execute(f"PRAGMA table_info({table})")}
                        valid = valid and columns.issubset(actual)
                    if not valid or writer.execute("PRAGMA quick_check").fetchone()[0] != "ok" or writer.execute("PRAGMA foreign_key_check").fetchone():
                        raise ControlDamaged("Unrecognized legacy schema")
                    self._validate_identity_schema(writer, names)
                for statement in _SCHEMA:
                    writer.execute(statement)
                installation = str(uuid4())
                operation_id = None if legacy is None else str(uuid5(UUID(installation), "legacy-erase:" + legacy[0]))
                writer.execute("INSERT INTO data_control(id,format_version,installation_id,active_epoch,main_boot_id,revision,phase,active_operation,legacy_fingerprint,legacy_operation_id,legacy_retired) VALUES (1,?,?,0,?,0,?,?,?, ?,?)",
                               (CONTROL_FORMAT_VERSION, installation, boot_id, "BOOT" if legacy is None else "OTHER", operation_id,
                                None if legacy is None else legacy[0], operation_id, int(legacy is None)))
                writer.execute("UPDATE data_control SET required_workers_json=?,legacy_plan_digest=?,evidence_generation=? WHERE id=1", (_canonical(self.required_workers), None if legacy is None else sha256(legacy[1].encode()).hexdigest(), str(uuid4())))
                if legacy is not None:
                    writer.execute("INSERT INTO data_operation_ids(id,installation_id,kind,consumed) VALUES (?,?,'erase',1)", (operation_id, installation))
                    writer.execute("INSERT INTO data_operations(id,kind,phase,previous_epoch,revision,attempt_id,plan_json,plan_digest) VALUES (?,'erase','OTHER',0,0,?,?,?)", (operation_id, str(uuid4()), legacy[1], legacy[0]))
                writer.execute("INSERT INTO schema_migrations(component,version,applied_at) VALUES ('data_control',?,strftime('%Y-%m-%dT%H:%M:%fZ','now'))", (CONTROL_FORMAT_VERSION,))
                self._load(writer)
        state = self.read()
        self._publish_format(state.installation_id)
        return state if self._staging else self._retire_import()

    def _retire_import(self) -> Control:
        with self._view() as reader:
            migration = reader.execute("SELECT legacy_fingerprint,legacy_retired FROM data_control WHERE id=1").fetchone()
        if migration[0] is not None:
            pending = self._legacy()
            if pending is not None:
                with self._view() as reader:
                    self._verify_import(reader, pending)
                (self.root / ".erase-pending.json").unlink()
            _sync_directory(self.root)
            if not migration[1]:
                with self._transaction() as writer:
                    writer.execute("UPDATE data_control SET legacy_retired=1 WHERE id=1")
        return self.read()

    def _verify_import(self, reader: sqlite3.Connection, legacy: tuple[str, str]) -> None:
        row = reader.execute("SELECT * FROM data_control WHERE id=1").fetchone()
        expected_id = str(uuid5(UUID(row["installation_id"]), "legacy-erase:" + legacy[0]))
        detail = reader.execute("SELECT * FROM data_operations WHERE id=?", (expected_id,)).fetchone()
        receipt = reader.execute("SELECT * FROM data_operation_ids WHERE id=?", (expected_id,)).fetchone()
        if row["legacy_retired"] or row["legacy_fingerprint"] != legacy[0] or row["legacy_operation_id"] != expected_id or row["active_operation"] != expected_id or row["phase"] != "OTHER":
            raise ControlDamaged("Legacy source conflicts with import retirement")
        if detail is None or receipt is None or detail["kind"] != "erase" or detail["phase"] != "OTHER" or detail["plan_digest"] != legacy[0] or detail["plan_json"] != legacy[1] or receipt["outcome"] is not None or receipt["committed_epoch"] is not None:
            raise ControlDamaged("Legacy import lost its recoverable plan")
        self._load(reader)

    def _verify_format_identity(self, installation: str, *, required: bool = False) -> None:
        try:
            value = publication.read_json(self.root / FORMAT_MARKER)
        except publication.PublicationConflict as exc:
            raise ControlDamaged("Invalid format marker") from exc
        if value is None:
            if required:
                raise ControlDamaged("Missing format marker")
        elif type(value.get("format_version")) is not int or value["format_version"] != CONTROL_FORMAT_VERSION:
            raise ControlDamaged("Unsupported format marker")
        elif value.get("installation_id") != installation:
            raise ControlDamaged("Control marker names another installation")

    def _publish_format(self, installation: str) -> None:
        marker = self.root / FORMAT_MARKER
        if marker.exists():
            self._verify_format_identity(installation)
            _sync_directory(self.root)
            return
        temporary = marker.with_name(marker.name + ".tmp")
        descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
        with os.fdopen(descriptor, "wb") as output:
            output.write(json.dumps({"format_version": CONTROL_FORMAT_VERSION, "installation_id": installation}, sort_keys=True).encode())
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, marker)
        _sync_directory(self.root)

    def issue_id(self, *, kind: str | None = None, intent: dict[str, object] | None = None) -> str:
        operation_id = str(uuid4())
        with self._transaction() as writer:
            state = self._load(writer)
            binding = self._intent(state, kind, intent)
            encoded = _bounded(binding)
            digest = sha256(encoded.encode()).hexdigest()
            writer.execute("INSERT INTO data_operation_ids(id,installation_id,kind,consumed,issued_epoch,binding_digest) VALUES (?,?,?,0,?,?)", (operation_id, state.installation_id, kind, state.active_epoch, digest))
            writer.execute("INSERT INTO data_issued_intents VALUES (?,?)", (operation_id, encoded))
            self._load(writer, operation_id)
        return operation_id

    def issue_reservation(self, *, nonce: str, kind: str, intent: dict[str, object]) -> Receipt:
        """Issue or resolve a retained request. Retry the same request if storage is busy."""
        with _translate_sqlite_busy(), self._transaction() as writer:
            state = self._load(writer)
            if (not isinstance(cast(object, nonce), str) or not isinstance(cast(object, kind), str) or kind not in _KINDS
                    or not isinstance(cast(object, intent), dict)):
                raise IntentConflict("Reservation requires a nonce, an explicit kind and a displayed intent")
            installation, epoch = intent.get("installation"), intent.get("epoch")
            if not isinstance(installation, str) or type(epoch) is not int or epoch < 0:
                raise IntentConflict("Reservation requires a displayed installation and epoch")
            try:
                operation_id = str(uuid5(UUID(_uuid(installation)), "reservation-v1:" + _uuid(nonce)))
                displayed = replace(state, installation_id=installation, active_epoch=epoch)
                encoded = _bounded(self._intent(displayed, kind, intent))
            except (ValueError, TypeError) as exc:
                raise IntentConflict("Invalid reservation request") from exc
            digest = sha256(encoded.encode()).hexdigest()

            stored = writer.execute(
                """SELECT CASE WHEN typeof(installation_id) = 'text' THEN CAST(installation_id AS BLOB) END,
                          CASE WHEN typeof(kind) = 'text' THEN CAST(kind AS BLOB) END,
                          CASE WHEN typeof(issued_epoch) = 'integer' THEN issued_epoch END,
                          CASE WHEN typeof(binding_digest) = 'text' THEN CAST(binding_digest AS BLOB) END
                   FROM data_operation_ids WHERE id=?""",
                (operation_id,),
            ).fetchone()
            if stored is None:
                if (installation, epoch) != (state.installation_id, state.active_epoch):
                    raise IntentConflict("Intent does not name this installation and displayed epoch")
                writer.execute("INSERT INTO data_operation_ids(id,installation_id,kind,consumed,issued_epoch,binding_digest) VALUES (?,?,?,0,?,?)", (operation_id, installation, kind, epoch, digest))
                writer.execute("INSERT INTO data_issued_intents VALUES (?,?)", (operation_id, encoded))
            else:
                raw_installation, raw_kind, stored_epoch, raw_digest = stored
                encoding = writer.execute("PRAGMA encoding").fetchone()[0]
                try:
                    stored_installation = _uuid((raw_installation or b"").decode(encoding))
                    stored_kind = (raw_kind or b"").decode(encoding)
                    stored_digest = (raw_digest or b"").decode(encoding)
                except ValueError as exc:
                    raise ControlDamaged("Undecodable permanent reservation binding") from exc
                if stored_kind not in _KINDS or type(stored_epoch) is not int or stored_epoch < 0 or not re.fullmatch(r"[0-9a-f]{64}", stored_digest):
                    raise ControlDamaged("Undecodable permanent reservation binding")
                if (stored_installation, stored_kind, stored_epoch, stored_digest) != (installation, kind, epoch, digest):
                    raise IntentConflict("Known reservation has different arguments")

            self._load(writer, operation_id)
            row = writer.execute("SELECT * FROM data_operation_ids WHERE id=?", (operation_id,)).fetchone()
            detailed = writer.execute("SELECT 1 FROM data_operations WHERE id=?", (operation_id,)).fetchone()
            return Receipt(operation_id, bool(row["consumed"]), row["kind"], row["outcome"], row["committed_epoch"], bool(row["consumed"] and detailed is None), row["issued_epoch"], row["binding_digest"])

    def _intent(self, state: Control, kind: str | None, intent: dict[str, object] | None) -> dict[str, object]:
        binding: dict[str, Any] = dict(intent) if intent is not None else {"installation": state.installation_id, "epoch": state.active_epoch, "table": None, "key": None, "incarnation": None, "key_column": None, "incarnation_column": None, "mode": "all", "policy": "default-v1"}
        fields = {"installation", "epoch", "table", "key", "incarnation", "key_column", "incarnation_column", "mode", "policy"}
        if set(binding) != fields or binding["installation"] != state.installation_id or type(binding["epoch"]) is not int or binding["epoch"] != state.active_epoch or not isinstance(binding["policy"], str) or not binding["policy"]:
            raise IntentConflict("Intent does not name this installation and displayed epoch")
        if kind is not None and binding["policy"] not in {"default-v1", kind.replace("_", "-") + "-v1"}:
            raise IntentConflict("Unsupported intent policy version")
        if kind is not None and binding["mode"] not in kind_policy(kind)["modes"]:
            raise IntentConflict("Intent mode is not valid for this policy")
        if binding["table"] is not None:
            for name in ["table", "key_column", "incarnation_column"]:
                value = binding[name]
                if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", value) or value.startswith(("data_", "sqlite_", "schema_")):
                    raise IntentConflict("Invalid target identity")
            if not isinstance(binding["key"], (str, int)) or isinstance(binding["key"], bool) or not isinstance(binding["incarnation"], (str, int)) or isinstance(binding["incarnation"], bool):
                raise IntentConflict("Target identity lacks an incarnation")
            if binding["key_column"].casefold() == binding["incarnation_column"].casefold() or (isinstance(binding["incarnation"], str) and not binding["incarnation"].strip()):
                raise IntentConflict("A selected target needs a distinct nonblank incarnation field")
        elif any(binding[name] is not None for name in ["key", "incarnation", "key_column", "incarnation_column"]) or binding["mode"] != "all":
            raise IntentConflict("A selected scope requires its complete incarnation")
        return binding

    def _validate_ticket(self, reader: sqlite3.Connection, state: Control, receipt: sqlite3.Row) -> None:
        if receipt["installation_id"] != state.installation_id or type(receipt["issued_epoch"]) is not int or not 0 <= receipt["issued_epoch"] <= state.active_epoch:
            raise ControlDamaged("Ticket contradicts installation or issued epoch")
        if receipt["consumed"]:
            detail = reader.execute("SELECT 1 FROM data_operations WHERE id=?", (receipt["id"],)).fetchone()
            if detail is None and (receipt["outcome"] not in {"complete", "partial", "not_applied"} or (receipt["outcome"] == "not_applied") != (receipt["committed_epoch"] is None)):
                raise ControlDamaged("Expired ticket has no consistent terminal receipt")
            return
        issued = reader.execute("SELECT intent_json FROM data_issued_intents WHERE id=?", (receipt["id"],)).fetchone()
        try:
            if receipt["outcome"] is not None or receipt["committed_epoch"] is not None or issued is None:
                raise ValueError("Unused ticket lost its issued intent")
            intent = json.loads(issued[0])
            if sha256(_bounded(intent).encode()).hexdigest() != receipt["binding_digest"]:
                raise ValueError("Unused ticket contradicts its binding")
            self._intent(replace(state, active_epoch=receipt["issued_epoch"]), receipt["kind"], intent)
        except (ValueError, TypeError, KeyError, IntentConflict) as exc:
            raise ControlDamaged("Issued ticket is missing or contradictory") from exc

    def abandon_id(self, operation_id: str) -> None:
        _uuid(operation_id)
        with self._transaction() as writer:
            state = self._load(writer, operation_id)
            receipt = writer.execute("SELECT * FROM data_operation_ids WHERE id=?", (operation_id,)).fetchone()
            if receipt is None or receipt["installation_id"] != state.installation_id:
                raise UnknownOperation("Operation ID was not issued by this installation")
            if receipt["consumed"]:
                raise AlreadyConsumed("Operation ID was already consumed; look up its result")
            writer.execute("UPDATE data_operation_ids SET consumed=1,outcome='not_applied' WHERE id=?", (operation_id,))
            writer.execute("DELETE FROM data_issued_intents WHERE id=?", (operation_id,))
            self._load(writer, operation_id)

    def begin(self, operation_id: str, *, kind: str, expected: Control, intent: dict[str, object] | None = None) -> Control:
        _uuid(operation_id)
        if kind not in _KINDS:
            raise ValueError("Unknown operation kind")
        with self._transaction() as writer:
            receipt = writer.execute("SELECT * FROM data_operation_ids WHERE id=?", (operation_id,)).fetchone()
            if receipt is None or receipt["installation_id"] != expected.installation_id:
                raise UnknownOperation("Operation ID was not issued by this installation")
            self._load(writer, operation_id)
            issued = writer.execute("SELECT intent_json FROM data_issued_intents WHERE id=?", (operation_id,)).fetchone()
            if intent is not None:
                incoming = sha256(_bounded(intent).encode()).hexdigest()
                if incoming != receipt["binding_digest"]:
                    raise IntentConflict("Known operation key has different arguments")
            if receipt["kind"] is not None and receipt["kind"] != kind:
                raise IntentConflict("Known operation key has another kind")
            if receipt["consumed"]:
                raise AlreadyConsumed("Operation ID was already consumed; look up its result")
            state = self._checked(writer, expected)
            if issued is None or receipt["issued_epoch"] != state.active_epoch:
                raise IntentConflict("Operation key belongs to a superseded data epoch")
            if sha256(_bounded(json.loads(issued[0])).encode()).hexdigest() != receipt["binding_digest"]:
                raise ControlDamaged("Issued intent contradicts its permanent binding")
            binding = self._intent(state, kind, json.loads(issued[0]))
            if state.phase != "OPEN" or state.operation_id is not None:
                raise StateConflict("Another operation owns admission")
            phase = kind_policy(kind)["entry_phase"]
            writer.execute("INSERT INTO data_operations(id,kind,phase,previous_epoch,target_epoch,revision,attempt_id) VALUES (?,?,?,?,?,?,?)",
                           (operation_id, kind, phase, state.active_epoch, state.active_epoch + 1 if kind == "restore" else None, state.revision + 1, str(uuid4())))
            writer.execute("UPDATE data_operations SET binding_json=?,binding_digest=?,policy_json=? WHERE id=?", (_bounded(binding), receipt["binding_digest"], _canonical({**kind_policy(kind), "backup_server": self.backup_server}), operation_id))
            deadline, stage, started = self._stage_values(phase)
            writer.execute("UPDATE data_operations SET deadline=?,deadline_stage=?,stage_started=? WHERE id=?", (deadline, stage, started, operation_id))
            writer.execute("UPDATE data_operation_ids SET consumed=1,kind=? WHERE id=?", (kind, operation_id))
            writer.execute("UPDATE data_control SET active_operation=?,phase=?,revision=revision+1 WHERE id=1", (operation_id, phase))
            return self._load(writer)

    def _stage_values(self, phase: str, *, now: float | None = None) -> tuple[float, str, float] | tuple[None, None, None]:
        if phase not in {"CHECKING", "DRAINING"}:
            return None, None, None
        if now is None:
            now = self.clock()
        if not math.isfinite(now):
            raise ControlDamaged("Stage clock is not finite")
        return now + (30 if phase == "CHECKING" else 300), phase, now

    @staticmethod
    def _restore_files(operation_id: str) -> tuple[str, str]:
        name = f".restore-{_uuid(operation_id)}"
        return name + ".part", name + ".json"

    def _restore_artifact_names(self, directory: Path | int, operation_id: str) -> tuple[str, ...]:
        part, installed = self._restore_files(operation_id)
        prefix = part.removesuffix(".part") + "-"
        return tuple(
            name for name in os.listdir(directory)
            if name in (part, installed) or (name.startswith(prefix) and name.endswith(".part"))
        )

    @staticmethod
    def _discard_archive(root_fd: int, name: str) -> None:
        try:
            os.unlink(name, dir_fd=root_fd)
        except FileNotFoundError:
            pass

    @staticmethod
    def _accepted_restore_attempt(state: Control) -> str:
        fields = (state.installation_id, state.operation_id, state.active_epoch,
                  state.main_boot_id, state.revision, state.phase)
        return str(uuid5(UUID(state.installation_id), "accepted-restore-v1:" + _canonical(fields)))

    def _restore_requires_recovery(self, state: Control) -> bool:
        if state.kind != "restore" or state.attempt_id is None:
            return False
        if UUID(state.attempt_id).version != 5:
            # RECEIVING can hold an unpublished upload. Committed recovery can retain its archive.
            if (state.phase in _ACCEPTED_RESTORE_PHASES and state.active_epoch == state.previous_epoch
                    and state.operation_id is not None and self._restore_artifact_names(self.root, state.operation_id)):
                raise ControlDamaged("Legacy restore attempt contradicts its acceptance artifacts")
            return False
        if state.phase not in _ACCEPTED_RESTORE_PHASES or state.attempt_id != self._accepted_restore_attempt(state):
            raise ControlDamaged("Invalid accepted restore attempt identity")
        return True

    def _next_attempt(self, state: Control, phase: str, *, boot_id: str | None = None, accepted: bool = False) -> str:
        if not accepted and not self._restore_requires_recovery(state):
            return str(uuid4())
        return self._accepted_restore_attempt(replace(
            state, phase=phase, revision=state.revision + 1,
            main_boot_id=state.main_boot_id if boot_id is None else boot_id,
        ))

    @contextmanager
    def _owned_root(self, ownership: DataDirOwnership | None) -> Generator[tuple[int, int]]:
        lock = ownership_lock(self.root / "voice-workers.json")
        fds = () if ownership is None else ownership.subprocess_fds(lock)
        if not fds:
            raise OwnershipRequired("This operation requires the elected main for this root")
        owner_fd = os.dup(fds[0])
        try:
            root_fd = os.open(self.root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
            try:
                self._verify_held_root(root_fd, owner_fd)
                yield root_fd, owner_fd
            finally:
                os.close(root_fd)
        finally:
            os.close(owner_fd)

    def _verify_held_root(self, root_fd: int, owner_fd: int) -> None:
        lock = ownership_lock(self.root / "voice-workers.json")
        if (not os.path.samestat(os.fstat(root_fd), self.root.stat(follow_symlinks=False)) or
                not os.path.samestat(os.fstat(owner_fd), lock.stat(follow_symlinks=False))):
            raise StateConflict("The held root or main lock inode changed")

    def _checked_elected(self, writer: sqlite3.Connection, expected: Control, root_fd: int, owner_fd: int) -> Control:
        state = self._checked(writer, expected)
        self._verify_held_root(root_fd, owner_fd)
        self._verify_format_identity(state.installation_id)
        return state

    def accept_restore(self, expected: Control, source: BinaryIO, *, ownership: DataDirOwnership) -> Control:
        actions = self.recovery_actions
        if actions is None:
            raise StateConflict("The restore archive provider is unavailable")
        with _recovery_sqlite_errors(), self._owned_root(ownership) as (root_fd, owner_fd), ExitStack() as files:
            with self._transaction() as writer:
                state = self._checked_elected(writer, expected, root_fd, owner_fd)
                if state.phase != "RECEIVING" or state.kind != "restore" or state.operation_id is None:
                    raise StateConflict("Only the current receiving restore can accept an archive")
                part, installed = self._restore_files(state.operation_id)
                staging = f"{part.removesuffix('.part')}-{uuid4()}.part"
                fd = os.open(staging, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600, dir_fd=root_fd)
                output = files.enter_context(os.fdopen(fd, "wb"))
                prepared = files.enter_context(self._open_archive(root_fd, staging))

            shutil.copyfileobj(source, output, 1024 * 1024)
            output.flush()
            actions.validate_restore(prepared)
            os.fsync(output.fileno())
            output.close()

            with self._transaction() as writer:
                state = self._checked_elected(writer, expected, root_fd, owner_fd)
                try:
                    staged = os.stat(staging, dir_fd=root_fd, follow_symlinks=False)
                except FileNotFoundError as exc:
                    raise StateConflict("The staged archive was revoked") from exc
                if not os.path.samestat(os.fstat(prepared.fileno()), staged):
                    raise StateConflict("The staged archive inode changed")
                for name in self._restore_artifact_names(root_fd, cast(str, state.operation_id)):
                    if name not in (staging, installed):
                        self._discard_archive(root_fd, name)
                os.replace(staging, installed, src_dir_fd=root_fd, dst_dir_fd=root_fd)
                os.fsync(root_fd)
                return self._transition(writer, state, "CHECKING", "begin_checking", accepted=True)

    @staticmethod
    @contextmanager
    def _open_archive(root_fd: int, name: str) -> Generator[BinaryIO]:
        fd = os.open(name, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=root_fd)
        with os.fdopen(fd, "rb") as source:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise ControlDamaged("The restore source is not a regular archive")
            yield source

    @contextmanager
    def _restore_source(self, root_fd: int, state: Control) -> Generator[BinaryIO]:
        if not self._restore_requires_recovery(state):
            raise SourceUnavailable("source_unavailable: no durable restore acceptance")
        _, name = self._restore_files(cast(str, state.operation_id))
        with ExitStack() as archive:
            try:
                source = archive.enter_context(self._open_archive(root_fd, name))
            except FileNotFoundError as exc:
                raise SourceUnavailable("source_unavailable: accepted restore archive is missing") from exc
            yield source

    def abort_receiving(self, expected: Control, ownership: DataDirOwnership) -> Control:
        with _recovery_sqlite_errors(), self._owned_root(ownership) as (root_fd, owner_fd), self._transaction() as writer:
            return self._abort_receiving(writer, self._checked_elected(writer, expected, root_fd, owner_fd), root_fd, owner_fd)

    def _abort_receiving(self, writer: sqlite3.Connection, state: Control, root_fd: int, owner_fd: int) -> Control:
        self._verify_held_root(root_fd, owner_fd)
        if state.phase != "RECEIVING" or state.kind not in {"restore", "export"} or state.operation_id is None:
            raise StateConflict("Only the current receiving operation can be aborted")
        for name in self._restore_artifact_names(root_fd, state.operation_id):
            self._discard_archive(root_fd, name)
        os.fsync(root_fd)
        self._verify_held_root(root_fd, owner_fd)
        writer.execute("UPDATE data_operations SET next_retry=NULL,last_failure=NULL WHERE id=?", (state.operation_id,))
        return self._release_unapplied(writer, state)

    def begin_checking(self, expected: Control) -> Control:
        with self._transaction(translate_storage=True) as writer:
            state = self._checked(writer, expected)
            if (state.phase == "RECEIVING" and state.kind == "restore" and state.operation_id is not None
                    and self._restore_artifact_names(self.root, state.operation_id)):
                raise StateConflict("Received restore bytes require a durable acceptance")
            return self._transition(writer, state, "CHECKING", "begin_checking")

    def transition(self, expected: Control, *, phase: str) -> Control:
        with self._transaction(translate_storage=True) as writer:
            return self._transition(writer, expected, phase, "transition")

    def _transition(self, writer: sqlite3.Connection, expected: Control, phase: str, caller: str, *,
                    stage_time: float | None = None, accepted: bool = False) -> Control:
        state = self._checked(writer, expected)
        if caller == "transition" and phase == "APPLYING" and self._restore_requires_recovery(state):
            raise StateConflict("An accepted restore must apply under elected recovery")
        transitions = _RECOVERY_APPLY_CALLERS if caller == "recover_owner" and state.phase == "RESOLVING" else _TRANSITION_CALLERS
        if caller == "recover_owner" and state.phase == "DRAINING" and phase == "APPLYING":
            caller = "transition"
        if transitions.get((state.kind, state.phase, phase)) != caller:
            raise StateConflict("Unsupported kind, phase or transition caller")
        if phase == "DRAINING" and kind_policy(state.kind)["requires_backup"]:
            detail = writer.execute("SELECT backup_receipt_json FROM data_operations WHERE id=?", (state.operation_id,)).fetchone()
            if detail is None or detail[0] is None:
                raise StateConflict("The authenticated durable backup receipt is not recorded")
        if phase not in {"RECEIVING", "CHECKING"}:
            self._revoke_evidence(writer)
        deadline, stage, started = self._stage_values(phase, now=stage_time)
        writer.execute("UPDATE data_control SET phase=?,revision=revision+1 WHERE id=1", (phase,))
        if state.operation_id is not None:
            attempt = self._next_attempt(state, phase, accepted=accepted)
            writer.execute("UPDATE data_operations SET phase=?,revision=revision+1,attempt_id=?,deadline=?,deadline_stage=?,stage_started=? WHERE id=?", (phase, attempt, deadline, stage, started, state.operation_id))
        return self._load(writer)

    def _record_restore_commit(self, writer: sqlite3.Connection, expected: Control) -> Control:
        databases = writer.execute("PRAGMA database_list").fetchall()
        if not writer.in_transaction or Path(databases[0][2]).resolve() != self.db_path:
            raise StateConflict("Restore witness must share the owner transaction")
        state = self._checked(writer, expected)
        if state.kind != "restore" or state.phase != "APPLYING":
            raise StateConflict("This restore attempt cannot commit")
        self._revoke_evidence(writer)
        writer.execute("UPDATE data_control SET active_epoch=active_epoch+1,phase='RELOADING',revision=revision+1 WHERE id=1")
        writer.execute("UPDATE data_operations SET phase='RELOADING',revision=revision+1,attempt_id=?,commit_epoch=? WHERE id=?", (str(uuid4()), state.target_epoch, state.operation_id))
        writer.execute("UPDATE data_operation_ids SET committed_epoch=? WHERE id=?", (state.target_epoch, state.operation_id))
        return self._load(writer)

    def finish(self, expected: Control, *, outcome: str) -> Control:
        if outcome not in {"complete", "not_applied"}:
            raise ValueError("Invalid terminal outcome")
        with self._transaction(translate_storage=True) as writer:
            return self._finish(writer, expected, outcome)

    def _finish(self, writer: sqlite3.Connection, expected: Control, outcome: str) -> Control:
        state = self._checked(writer, expected)
        if state.operation_id is None:
            raise StateConflict("There is no operation to finish")
        detail = writer.execute("SELECT * FROM data_operations WHERE id=?", (state.operation_id,)).fetchone()
        if outcome == "complete":
            capabilities = self._evidence(writer, state)
            if detail["commit_epoch"] is None or not detail["physical_settled"] or not all(capabilities.values()) or any(item["class"] == "executable" and item["state"] != "done" for item in json.loads(detail["external_work_json"]).values()):
                raise StateConflict("Commit, cleanup and capability evidence is incomplete")
        if outcome == "not_applied":
            raise StateConflict("Unapplied release requires an explicit physical proof")
        actual_outcome = _completed_outcome(detail["external_work_json"], detail["retention_json"])
        writer.execute("UPDATE data_operation_ids SET outcome=?,committed_epoch=? WHERE id=?", (actual_outcome, state.active_epoch, state.operation_id))
        writer.execute("UPDATE data_operations SET phase=?,revision=revision+1,plan_json=NULL,plan_digest=NULL,last_failure=NULL,deadline=NULL,deadline_stage=NULL,stage_started=NULL,next_retry=NULL WHERE id=?", ("COMPLETED" if outcome == "complete" else "NOT_APPLIED", state.operation_id))
        writer.execute("UPDATE data_control SET phase='OPEN',active_operation=NULL,revision=revision+1 WHERE id=1")
        return self._load(writer, state.operation_id)

    def read_operation(self, operation_id: str) -> dict[str, object]:
        with self._view() as reader:
            self._load(reader, operation_id)
            row = reader.execute("SELECT * FROM data_operations WHERE id=?", (operation_id,)).fetchone()
            if row is None:
                raise UnknownOperation("Operation detail is unavailable")
            return dict(row)

    def lookup(self, operation_id: str) -> Receipt:
        with self._view() as reader:
            state = self._load(reader, operation_id)
            row = reader.execute("SELECT * FROM data_operation_ids WHERE id=?", (operation_id,)).fetchone()
            if row is None or row["installation_id"] != state.installation_id:
                raise UnknownOperation("Unknown operation")
            detailed = reader.execute("SELECT 1 FROM data_operations WHERE id=?", (operation_id,)).fetchone()
            return Receipt(operation_id, bool(row["consumed"]), row["kind"], row["outcome"], row["committed_epoch"], bool(row["consumed"] and detailed is None), row["issued_epoch"], row["binding_digest"])

    def forget_details(self, operation_id: str) -> None:
        with self._transaction() as writer:
            self._load(writer, operation_id)
            receipt = writer.execute("SELECT consumed,outcome FROM data_operation_ids WHERE id=?", (operation_id,)).fetchone()
            row = writer.execute("SELECT phase FROM data_operations WHERE id=?", (operation_id,)).fetchone()
            if receipt is None or not receipt[0] or receipt[1] not in {"complete", "partial", "not_applied"} or row is not None and row[0] not in _TERMINAL:
                raise StateConflict("An active plan cannot expire")
            writer.execute("DELETE FROM data_operations WHERE id=?", (operation_id,))
            writer.execute("DELETE FROM data_issued_intents WHERE id=?", (operation_id,))
            self._load(writer, operation_id)

    def _owner_transaction(self, writer: sqlite3.Connection) -> None:
        databases = writer.execute("PRAGMA database_list").fetchall()
        if not writer.in_transaction or Path(databases[0][2]).resolve() != self.db_path:
            raise StateConflict("Witness must share the owner transaction")

    def _validate_intent(self, writer: sqlite3.Connection, expected: Control, *, intent: dict[str, object] | None = None, elected: bool = False) -> dict[str, object]:
        self._owner_transaction(writer)
        state = self._checked(writer, expected)
        if state.phase != "APPLYING":
            raise StateConflict("Only an accepted apply attempt may access the selected target")
        row = writer.execute("SELECT binding_json FROM data_operations WHERE id=?", (state.operation_id,)).fetchone()
        if row is None or row[0] is None:
            raise StateConflict("Operation has no frozen intent")
        binding = self._intent(state, state.kind, json.loads(row[0]))
        detail = writer.execute("SELECT policy_json,backup_receipt_json FROM data_operations WHERE id=?", (state.operation_id,)).fetchone()
        self._authenticate_recovery_ack(state.kind, detail[0], detail[1])
        if intent is not None and binding != intent:
            raise IntentConflict("Owner transaction has different arguments")
        if binding["table"] is not None:
            table, key, incarnation = binding["table"], binding["key_column"], binding["incarnation_column"]
            matching = writer.execute(f'SELECT "{incarnation}" FROM "{table}" WHERE "{key}"=?', (binding["key"],))
            found = matching.fetchone()
            if elected and matching.fetchone() is not None:
                raise IntentConflict("Displayed owner identity is ambiguous")
            if found is None or found[0] != binding["incarnation"]:
                raise IntentConflict("Displayed target incarnation has been replaced")
        return binding

    def _authenticate_recovery_ack(self, kind: str | None, policy_json: str, receipt_json: str) -> None:
        if kind_policy(kind)["requires_backup"]:
            policy = json.loads(policy_json)
            if self.backup_server != policy["backup_server"] or self.verify_backup is None:
                raise StateConflict("Apply requires the frozen backup server's offline verifier")
            if self.verify_backup(json.loads(receipt_json)) is not None:
                raise StateConflict("Stored backup receipt is not authenticated")

    def record_backup_receipt(self, expected: Control, receipt: dict[str, object]) -> Control:
        with self._transaction() as writer:
            return self._record_backup_receipt(writer, expected, receipt)

    def _record_backup_receipt(self, writer: sqlite3.Connection, expected: Control, receipt: dict[str, object]) -> Control:
        encoded = _bounded(receipt)
        state = self._checked(writer, expected)
        detail = writer.execute("SELECT * FROM data_operations WHERE id=?", (state.operation_id,)).fetchone()
        if state.phase != "CHECKING" or detail is None or self.verify_backup is None or self.backup_server is None:
            raise StateConflict("Backup receipt has no current authenticated wait")
        if (receipt.get("server"), receipt.get("installation"), receipt.get("operation_id"), receipt.get("binding_digest")) != (self.backup_server, state.installation_id, state.operation_id, detail["binding_digest"]):
            raise IntentConflict("Backup receipt does not match the frozen intent")
        if json.loads(detail["policy_json"])["backup_server"] != self.backup_server:
            raise IntentConflict("Configured backup server changed after intent freeze")
        if self.verify_backup(dict(receipt)) is not None:
            raise StateConflict("Backup verifier did not attest authentication and durability")
        if detail["backup_receipt_json"] is not None and detail["backup_receipt_json"] != encoded:
            raise IntentConflict("A different backup receipt is already recorded")
        now = self.clock()
        if not math.isfinite(now) or now < detail["stage_started"]:
            raise ControlDamaged("Backup checking clock is invalid")
        if now >= detail["deadline"]:
            raise StateConflict("Backup acknowledgement arrived after its checking deadline")
        self._set_backup_status(writer, state, "recorded", receipt=receipt)
        writer.execute("UPDATE data_operations SET backup_receipt_json=? WHERE id=?", (encoded, state.operation_id))
        return self._transition(writer, state, "DRAINING", "record_backup_receipt")

    def _advance(self, writer: sqlite3.Connection, state: Control, *, phase: str | None = None) -> Control:
        phase = state.phase if phase is None else phase
        if phase != state.phase and (state.kind, state.phase, phase) not in _TRANSITION_CALLERS:
            raise StateConflict("Unsupported internal phase transition")
        deadline, stage, started = self._stage_values(phase)
        writer.execute("UPDATE data_control SET phase=?,revision=revision+1 WHERE id=1", (phase,))
        if state.operation_id is not None:
            writer.execute("UPDATE data_operations SET phase=?,revision=revision+1,deadline=?,deadline_stage=?,stage_started=? WHERE id=?", (phase, deadline, stage, started, state.operation_id))
        return self._load(writer)

    @contextmanager
    def _physical_barrier(self, ownership: DataDirOwnership | None) -> Generator[os.stat_result]:
        if ownership is None or not ownership.subprocess_fds(ownership_lock(self.root / "voice-workers.json")):
            raise OwnershipRequired("Recovery requires this root's elected main")
        descriptor = os.open(self.root / ".data-operation.lock", os.O_RDWR | os.O_NOFOLLOW | os.O_CLOEXEC)
        try:
            if not os.path.samestat(os.fstat(descriptor), (self.root / ".data-operation.lock").stat()):
                raise StateConflict("The data lock inode changed")
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            yield os.fstat(descriptor)
        finally:
            os.close(descriptor)

    def record_proved_unapplied(self, expected: Control, *, ownership: DataDirOwnership | None) -> Control:
        if ownership is None or not ownership.subprocess_fds(ownership_lock(self.root / "voice-workers.json")):
            raise OwnershipRequired("Timeout publication requires this root's elected main")
        if expected.kind == "restore":
            with _recovery_sqlite_errors(), self._owned_root(ownership) as (root_fd, owner_fd), self._transaction() as writer:
                state = self._checked_elected(writer, expected, root_fd, owner_fd)
                self._recovery_group(writer, state)
                if state.phase == "DRAINING":
                    self._require_elapsed_wait(writer, state, "DRAINING")
                    return self._expire_restore_drain(writer, state, root_fd)
                detail, now = self._require_elapsed_wait(writer, state, "CHECKING")
                if detail["backup_receipt_json"] is not None:
                    raise ControlDamaged("A restore cannot have a backup acknowledgement")
                with self._restore_source(root_fd, state):
                    return self._transition(writer, state, "DRAINING", "transition", stage_time=now)
        with _recovery_sqlite_errors(), self._transaction() as writer:
            state = self._checked(writer, expected)
            detail, _ = self._require_elapsed_wait(writer, state, "CHECKING")
            if detail["commit_epoch"] is not None or detail["backup_receipt_json"] is not None:
                raise StateConflict("Unapplied timeout is not proved")
            return self._release_unapplied(writer, state)

    def _elapsed_wait(self, writer: sqlite3.Connection, state: Control, phase: str) -> tuple[sqlite3.Row, float] | None:
        detail = writer.execute("SELECT * FROM data_operations WHERE id=?", (state.operation_id,)).fetchone()
        now = self.clock()
        if state.phase == phase and detail is not None and detail["deadline"] is not None and math.isfinite(now) and now >= detail["deadline"]:
            return detail, now
        return None

    def _require_elapsed_wait(self, writer: sqlite3.Connection, state: Control, phase: str) -> tuple[sqlite3.Row, float]:
        waited = self._elapsed_wait(writer, state, phase)
        if waited is None:
            raise StateConflict("Unapplied timeout is not proved")
        return waited

    def _expire_restore_drain(self, writer: sqlite3.Connection, state: Control, root_fd: int) -> Control:
        with self._restore_source(root_fd, state):
            return self._transition(writer, state, "RESOLVING", "transition")

    def _release_unapplied(self, writer: sqlite3.Connection, state: Control) -> Control:
        self._set_backup_status(writer, state, "not_applied")
        writer.execute("UPDATE data_operation_ids SET outcome='not_applied' WHERE id=?", (state.operation_id,))
        writer.execute("UPDATE data_operations SET phase='NOT_APPLIED',revision=revision+1,plan_json=NULL,plan_digest=NULL,deadline=NULL,deadline_stage=NULL,stage_started=NULL WHERE id=?", (state.operation_id,))
        writer.execute("UPDATE data_control SET phase='OPEN',active_operation=NULL,revision=revision+1 WHERE id=1")
        return self._load(writer, state.operation_id)

    @contextmanager
    def _take_recovery_lease(self, root_fd: int, owner_fd: int) -> Generator[_RecoveryLease]:
        fd = os.open(".data-operation.lock", os.O_RDWR | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=root_fd)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            lease = _RecoveryLease(root_fd, owner_fd, fd)
            self._verify_recovery_lease(lease)
            yield lease
        finally:
            os.close(fd)

    def _verify_recovery_lease(self, lease: _RecoveryLease) -> None:
        self._verify_held_root(lease.root_fd, lease.owner_fd)
        current = os.stat(".data-operation.lock", dir_fd=lease.root_fd, follow_symlinks=False)
        if not os.path.samestat(os.fstat(lease.lock_fd), current):
            raise StateConflict("The held physical lock inode changed")

    def _recovery_group(self, reader: sqlite3.Connection, state: Control) -> sqlite3.Row:
        detail = reader.execute("SELECT * FROM data_operations WHERE id=?", (state.operation_id,)).fetchone()
        ticket = reader.execute("SELECT consumed,issued_epoch,committed_epoch FROM data_operation_ids WHERE id=?", (state.operation_id,)).fetchone()
        private = reader.execute("SELECT intent_json FROM data_issued_intents WHERE id=?", (state.operation_id,)).fetchone()
        try:
            if detail is None or ticket is None or private is None:
                raise ValueError("Missing resume detail, receipt or private intent")
            if ticket["consumed"] != 1 or type(ticket["issued_epoch"]) is not int or (
                ticket["committed_epoch"] is not None and type(ticket["committed_epoch"]) is not int
            ):
                raise ValueError("The permanent witness has invalid fields")
            if state.kind == "restore" and detail["backup_receipt_json"] is not None:
                raise ValueError("Restore cannot have a backup acknowledgement")
            if detail["commit_epoch"] is not None and type(detail["commit_epoch"]) is not int:
                raise ValueError("The detailed witness has an invalid epoch")
            stored_intent = json.loads(private[0], object_pairs_hook=_unique_fields)
            if not _is_object(stored_intent):
                raise ValueError("The private intent is not an object")
            intent = self._intent(replace(state, active_epoch=state.previous_epoch), state.kind, stored_intent)
            if sha256(_bounded(intent).encode()).hexdigest() != detail["binding_digest"]:
                raise ValueError("Private intent contradicts the permanent binding")
        except (ValueError, TypeError, KeyError, IntentConflict) as exc:
            raise ControlDamaged("The named recovery group contradicts its frozen intent") from exc
        return detail

    @staticmethod
    def _verify_owner_integrity(reader: sqlite3.Connection) -> None:
        control_tables = {"data_control", "data_operation_ids", "data_issued_intents",
                          "data_operations", "data_recovery_evidence"}
        for (table,) in reader.execute("SELECT name FROM sqlite_schema WHERE type='table'"):
            if table not in control_tables:
                escaped = table.replace('"', '""')
                if reader.execute(f'PRAGMA quick_check("{escaped}")').fetchone()[0] != "ok":
                    raise ControlDamaged("Owner database integrity is not proved")
                if reader.execute(f'PRAGMA foreign_key_check("{escaped}")').fetchone() is not None:
                    raise ControlDamaged("Owner database foreign keys are not proved")

    def recover_owner(
        self, request: ResumeOperation | RestoreChosenFile | RecoverEnrollment, ownership: DataDirOwnership,
    ) -> Control | RootPublication:
        if type(request) in (RestoreChosenFile, RecoverEnrollment):
            return self._recover_publication(cast(RestoreChosenFile | RecoverEnrollment, request), ownership)
        if type(request) is not ResumeOperation:
            raise TypeError("Unsupported owner recovery request")
        expected = request.expected
        with _recovery_sqlite_errors(), self._owned_root(ownership) as (root_fd, owner_fd):
            if expected.kind == "restore" and expected.phase == "CHECKING":
                return self._continue_accepted_checking(expected, root_fd, owner_fd)
            with ExitStack() as held:
                try:
                    lease = held.enter_context(self._take_recovery_lease(root_fd, owner_fd))
                except BlockingIOError:
                    if expected.kind == "restore" and expected.phase in _ACCEPTED_RESTORE_PHASES:
                        with self._transaction() as writer:
                            state = self._checked_elected(writer, expected, root_fd, owner_fd)
                            with self._restore_source(root_fd, state):
                                if state.phase == "DRAINING" and self._elapsed_wait(writer, state, "DRAINING") is not None:
                                    self._recovery_group(writer, state)
                                    return self._expire_restore_drain(writer, state, root_fd)
                    raise
                return self._resume_under_lease(expected, lease)

    def _continue_accepted_checking(self, expected: Control, root_fd: int, owner_fd: int) -> Control:
        with self._transaction() as writer:
            state = self._checked_elected(writer, expected, root_fd, owner_fd)
            self._recovery_group(writer, state)
            with self._restore_source(root_fd, state):
                return self._transition(writer, state, "DRAINING", "transition")

    def _publication_result(self, pair: publication.RootPair) -> RootPublication:
        try:
            incomplete = tuple(IncompleteOperation(**item) for item in pair.incomplete)
        except (TypeError, ValueError) as exc:
            raise publication.PublicationConflict("The recovery result is invalid") from exc
        return RootPublication(pair.installation, pair.epoch, pair.old_path(self.root.parent), incomplete)

    @staticmethod
    def _publication_request(request: RestoreChosenFile | RecoverEnrollment) -> str:
        if type(request.source) is not PublicationSource:
            raise TypeError("Pass a verified publication source")
        fields = asdict(request)
        fields.pop("archive", None)
        UUID(request.boot_id)
        if type(request) is RestoreChosenFile and not _status_digest(request.archive_sha256):
            raise ValueError("A chosen file requires its SHA-256 digest")
        return sha256(_canonical([type(request).__name__, fields]).encode()).hexdigest()

    def _verify_publication_source(self, source: PublicationSource, lease: _RecoveryLease) -> None:
        self._verify_recovery_lease(lease)
        held_root = publication.identity(lease.root_fd)
        held_main = publication.identity(lease.owner_fd)
        held_physical = publication.identity(lease.lock_fd)
        if ((source.root, source.main_lock) != (held_root, held_main)
                or (source.physical_lock is not None and source.physical_lock != held_physical)
                or (source.expected is not None and source.physical_lock != held_physical)):
            raise StateConflict("The publication source or ownership identity changed")

    def _recover_publication(self, request: RestoreChosenFile | RecoverEnrollment, ownership: DataDirOwnership) -> RootPublication:
        identity = self._publication_request(request)
        with _publication_errors(), self._owned_root(ownership) as (_, owner_fd), self._publication_lock() as root_fd:
            with self._enrollment_lease(root_fd, owner_fd) as lease:
                self._complete_publication()
                replay = None
                active = None
                try:
                    for pair in publication.publications(self.root):
                        if active is None:
                            active = pair
                        if pair.request == identity:
                            replay = pair
                            break
                except (OSError, publication.PublicationConflict):
                    pass
                if replay is not None:
                    self._verify_published_installation(cast(publication.RootPair, active))
                    return self._publication_result(replay)
                self._verify_publication_source(request.source, lease)
                image = self._root_image()
                if type(request) is RecoverEnrollment:
                    if image != "ambiguous" or request.source.expected is not None or request.source.evidence_generation is not None:
                        raise StateConflict("Explicit enrollment recovery requires an ambiguous root")
                    pair = self._publish_enrollment(ownership, lease, request.boot_id, repair=True, request=identity)
                else:
                    if image != "coherent" or type(request.source.expected) is not Control:
                        raise StateConflict("Chosen-file recovery requires a verified enrolled source")
                    pair = self._publish_chosen(cast(RestoreChosenFile, request), ownership, lease, identity)
        with _publication_errors():
            self._retire_import()
            return self._publication_result(pair)

    def _publication_state(self) -> tuple[Control, str]:
        with self._view(translate_storage=True) as reader:
            state = self._load(reader)
            generation = reader.execute("SELECT evidence_generation FROM data_control WHERE id=1").fetchone()[0]
            if not _status_uuid(generation):
                raise ControlDamaged("Source evidence generation is malformed")
            self._verify_owner_integrity(reader)
            return state, generation

    def _read_source_privacy_state(
        self, source_db: Path
    ) -> tuple[tuple[str, ...], tuple[dict[str, object], ...], bytes | None, tuple[tuple[str, str], ...]]:
        """Read verified source account `never_store` rules and tombstones from a backup image."""
        from therapy.database import owner_key_directory
        from therapy.knowledge.schema import TOMBSTONE_KEY_FILE

        if not source_db.is_file():
            return (), (), None, ()
        with closing(
            sqlite3.connect(f"{source_db.resolve().as_uri()}?mode=ro", uri=True, timeout=30.0)
        ) as reader:
            reader.row_factory = sqlite3.Row
            key_path = owner_key_directory(self.root, reader) / TOMBSTONE_KEY_FILE
            source_key = key_path.read_bytes() if key_path.is_file() else None
            tables = {
                str(row[0])
                for row in reader.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                )
            }
            never_store = (
                tuple(
                    str(row["value"])
                    for row in reader.execute(
                        "SELECT value FROM boundaries WHERE kind = 'never_store' ORDER BY id"
                    )
                )
                if "boundaries" in tables
                else ()
            )
            tombstones = (
                tuple(
                    dict(row)
                    for row in reader.execute(
                        "SELECT digest, claim_kind, created_at FROM tombstones "
                        "ORDER BY created_at, digest"
                    )
                )
                if "tombstones" in tables
                else ()
            )
            mutes = tuple(
                (str(row[0]), str(row[1])) for row in reader.execute(
                    "SELECT topic, created_at FROM outreach_topic_suppressions"
                )
            ) if "outreach_topic_suppressions" in tables else ()
        return never_store, tombstones, source_key, mutes

    def _publish_chosen(self, request: RestoreChosenFile, ownership: DataDirOwnership, lease: _RecoveryLease,
                        identity: str) -> publication.RootPair:
        from therapy.data import DataSovereignty

        state, generation = self._publication_state()
        if (state, generation) != (request.source.expected, request.source.evidence_generation):
            raise StateConflict("The publication source state changed")
        parent_fd = os.open(self.root.parent, publication.DIRECTORY_FLAGS)
        try:
            with self._candidate(parent_fd) as stage:
                archive_fd = os.open(request.archive, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
                with os.fdopen(archive_fd, "rb") as archive:
                    if not stat.S_ISREG(os.fstat(archive.fileno()).st_mode):
                        raise StateConflict("The chosen source is not a regular file")
                    data = archive.read()
                if sha256(data).hexdigest() != request.archive_sha256:
                    raise StateConflict("The chosen file bytes changed")
                try:
                    snapshot = json.loads(data)
                    if not _is_object(snapshot):
                        raise ValueError("The archive must contain an object")
                except (ValueError, RecursionError) as exc:
                    raise StateConflict("The chosen file is not a valid owner archive") from exc

                # Validate the candidate archive in the disposable stage BEFORE
                # backing up or touching the source database so an invalid choice
                # never checkpoints or replaces the original before_settlement WAL.
                sovereignty = DataSovereignty(stage)
                try:
                    sovereignty.validate_snapshot(snapshot, verify_constraints=True)
                except (ValueError, RecursionError) as exc:
                    raise StateConflict("The chosen file is not a valid owner archive") from exc

                # Capture the original auxiliary/WAL files and consistent backup image
                # BEFORE opening any SQLite reader on the source data so therapy-v2.db-wal
                # is preserved untouched in the recovery evidence.
                backup = stage / ".source-backup.sqlite3"
                auxiliary = stage / ".source-auxiliary"
                backed_up = self._backup_database(backup, auxiliary)
                publication.save_backup(self.root, backup, auxiliary)
                source_never_store, source_tombstones, source_key, mutes = (
                    self._read_source_privacy_state(backup)
                    if backed_up
                    else ((), (), None, ())
                )
                if backup.exists():
                    backup.unlink()

                if mutes:
                    with closing(sqlite3.connect(database_path(stage))) as db, db:
                        db.executemany(
                            "INSERT OR IGNORE INTO outreach_topic_suppressions(topic,created_at) VALUES (?,?)", mutes,
                        )
                try:
                    sovereignty.restore_snapshot(
                        snapshot,
                        extra_never_store=source_never_store,
                        extra_tombstones=source_tombstones,
                        source_tombstone_key=source_key,
                    )
                except (ValueError, RecursionError) as exc:
                    raise StateConflict("The chosen file is not a valid owner archive") from exc

                incomplete = self._settle_for_publication(state, lease)
                verified = self._publication_state()
                staged = DataOperations(stage, required_workers=self.required_workers)
                staged._staging = True
                new = staged._initialize_locked(request.boot_id, ownership=None)
                if incomplete is None and self._certify_history(verified[0]):
                    new = self._retain_history(staged, verified[0])
                staged._staging = False
                staged.check_integrity()
                if self._publication_state() != verified:
                    raise StateConflict("The publication source state changed")
                notices = [] if incomplete is None else [asdict(incomplete)]
                return self._publish_candidate(stage, parent_fd, ownership, lease, new, identity, notices)
        finally:
            os.close(parent_fd)

    def _settle_for_publication(self, state: Control, lease: _RecoveryLease) -> IncompleteOperation | None:
        if state.operation_id is None:
            return None
        if state.phase == "RECEIVING":
            with self._transaction() as writer:
                self._abort_receiving(writer, self._checked(writer, state), lease.root_fd, lease.owner_fd)
            return None

        with self._view(translate_storage=True) as reader:
            if state.phase != "OTHER":
                detail = self._recovery_group(reader, state)
                if state.phase == "CHECKING" and kind_policy(state.kind)["requires_backup"] \
                        and detail["backup_receipt_json"] is None:
                    return None
                self._authenticate_recovery_ack(state.kind, detail["policy_json"], detail["backup_receipt_json"])
            else:
                detail = None
        try:
            if detail is not None and self.recovery_actions is not None:
                if state.kind == "restore" and state.phase == "CHECKING":
                    state = self._continue_accepted_checking(state, lease.root_fd, lease.owner_fd)
                if state.phase != "CHECKING" and self._resume_under_lease(state, lease).phase == "OPEN":
                    return None
        except SourceUnavailable:
            pass

        operation_id, kind = cast(str, state.operation_id), cast(str, state.kind)
        receipt = self.lookup(operation_id)
        return IncompleteOperation(
            operation_id, kind,
            f"The {state.kind} did not complete and must be asked again.",
            "committed" if receipt.committed_epoch is not None else "not_committed",
        )

    def _certify_history(self, state: Control) -> bool:
        if state.operation_id is not None:
            return False
        with self._view(translate_storage=True) as reader:
            try:
                with _translate_sqlite_storage():
                    self._load(reader, full_history=True)
            except ControlDamaged:
                return False
            head = 0
            for issued, committed in reader.execute(
                "SELECT issued_epoch,committed_epoch FROM data_operation_ids "
                "WHERE kind='restore' AND committed_epoch IS NOT NULL ORDER BY committed_epoch"
            ):
                if type(issued) is not int or type(committed) is not int or (issued, committed) != (head, head + 1):
                    return False
                head = committed
            return head == state.active_epoch

    def _retain_history(self, staged: DataOperations, old: Control) -> Control:
        with self._view(translate_storage=True) as reader, staged._transaction() as writer:
            for table in ("data_operation_ids", "data_issued_intents", "data_operations"):
                rows = reader.execute(f"SELECT * FROM {table}")
                parameters = ",".join("?" for _ in rows.description)
                writer.executemany(f"INSERT INTO {table} VALUES ({parameters})", rows)
            legacy = reader.execute(
                "SELECT legacy_fingerprint,legacy_operation_id,legacy_plan_digest,legacy_retired FROM data_control WHERE id=1"
            ).fetchone()
            writer.execute(
                "UPDATE data_control SET installation_id=?,active_epoch=?,legacy_fingerprint=?,legacy_operation_id=?,"
                "legacy_plan_digest=?,legacy_retired=? WHERE id=1",
                (old.installation_id, old.active_epoch + 1, *legacy),
            )
            intent = self._intent(old, "restore", None)
            encoded = _bounded(intent)
            issued = str(uuid4())
            writer.execute(
                "INSERT INTO data_operation_ids(id,installation_id,kind,consumed,outcome,committed_epoch,issued_epoch,binding_digest) "
                "VALUES (?,?,'restore',1,'complete',?,?,?)",
                (issued, old.installation_id, old.active_epoch + 1, old.active_epoch, sha256(encoded.encode()).hexdigest()),
            )
            writer.execute("INSERT INTO data_issued_intents VALUES (?,?)", (issued, encoded))
            result = staged._load(writer, full_history=True)
        (staged.root / FORMAT_MARKER).unlink()
        staged._publish_format(result.installation_id)
        return result

    def _resume_under_lease(self, expected: Control, lease: _RecoveryLease) -> Control:
        actions = self.recovery_actions
        with self._transaction() as writer:
            state = self._checked_elected(writer, expected, lease.root_fd, lease.owner_fd)
            self._verify_recovery_lease(lease)
            if state.phase not in {"DRAINING", "APPLYING", "RESOLVING", "RELOADING", "RETRYING"}:
                raise StateConflict("This phase has no accepted operation to recover")
            detail = self._recovery_group(writer, state)
            self._verify_owner_integrity(writer)
            if detail["commit_epoch"] is None:
                with self._restore_source(lease.root_fd, state) if state.kind == "restore" else nullcontext() as archive:
                    if archive is not None and state.phase == "DRAINING" and self._elapsed_wait(writer, state, "DRAINING") is not None:
                        return self._transition(writer, state, "RESOLVING", "transition")
                    if actions is None:
                        raise StateConflict("The owner recovery provider is unavailable")
                    if archive is not None:
                        actions.validate_restore(archive)
                        archive.seek(0)
                    if state.phase != "APPLYING":
                        state = self._transition(writer, state, "APPLYING", "recover_owner")
                    intent = self._validate_intent(writer, state, elected=True)
                    def apply(owner: OwnerWriter) -> OperationBundle:
                        if archive is not None:
                            return actions.apply_restore(owner, archive)
                        return actions.apply_local(owner, state, intent)
                    state = self._run_owner_action(writer, state, apply)
                    self._verify_owner_integrity(writer)
                    self._verify_recovery_lease(lease)
            else:
                self._authenticate_recovery_ack(state.kind, detail["policy_json"], detail["backup_receipt_json"])
            if actions is None:
                raise StateConflict("The owner recovery provider is unavailable")
        state = self._record_recovery(state, lease=lease, settle=actions.settle)
        with self._transaction() as writer:
            self._verify_recovery_lease(lease)
            return self._finish(writer, state, "complete")

    @staticmethod
    def _obligations(work: dict[str, object]) -> str:
        for identity, item in work.items():
            if not isinstance(cast(object, identity), str) or not identity or not _is_object(item) or item.get("class") not in {"executable", "authorized_retention", "non_actionable_partial"} or item.get("state") not in {"pending", "done", "retained"}:
                raise ValueError("Invalid typed external obligation")
            if item["class"] == "executable" and (not isinstance(item.get("identity"), str) or not item["identity"] or not isinstance(item.get("store"), str) or type(item.get("blocks_reads")) is not bool or item["state"] == "retained"):
                raise ValueError("Executable cleanup requires an exact store identity")
            if item["class"] != "executable" and item["state"] != "retained":
                raise ValueError("Retention is distinct from executable debt")
        return _bounded(work)

    def _record_operation_commit(self, writer: sqlite3.Connection, expected: Control, *, external_work: dict[str, object], accepted_work: dict[str, object], retention: dict[str, object]) -> Control:
        self._owner_transaction(writer)
        state = self._checked(writer, expected)
        if state.kind == "restore" or state.phase != "APPLYING":
            raise StateConflict("This operation attempt cannot commit")
        for disposition in accepted_work.values():
            if not _is_object(disposition) or not disposition.get("source_incarnation") or disposition.get("state") not in {"owed", "cancelled", "replied", "delivery_unknown", "acknowledged"}:
                raise ValueError("Accepted work requires its source incarnation and disposition")
        external, retained = self._obligations(external_work), self._obligations(retention)
        self._set_backup_status(writer, state, "committed")
        writer.execute("UPDATE data_operations SET phase='RELOADING',revision=revision+1,attempt_id=?,commit_epoch=?,external_work_json=?,accepted_work_json=?,retention_json=? WHERE id=?", (str(uuid4()), state.active_epoch, external, _bounded(accepted_work), retained, state.operation_id))
        writer.execute("UPDATE data_operation_ids SET committed_epoch=? WHERE id=?", (state.active_epoch, state.operation_id))
        self._revoke_evidence(writer)
        writer.execute("UPDATE data_control SET phase='RELOADING',revision=revision+1 WHERE id=1")
        return self._load(writer)

    @staticmethod
    def _slots(value: object) -> set[str]:
        if not _is_sequence(value) or not value or any(type(slot) is not str or not slot.strip() for slot in value) or len(set(value)) != len(value):
            raise ValueError("Configured workers must be a nonempty set of slot IDs")
        return cast(set[str], set(value))

    def _revoke_evidence(self, writer: sqlite3.Connection) -> None:
        writer.execute("DELETE FROM data_recovery_evidence")
        writer.execute("UPDATE data_control SET evidence_generation=? WHERE id=1", (str(uuid4()),))
        writer.execute("UPDATE data_operations SET physical_settled=0 WHERE id=(SELECT active_operation FROM data_control WHERE id=1)")

    @staticmethod
    def _proofs(state: Control, values: object, required: set[str]) -> set[str]:
        if type(values) not in {tuple, list}:
            raise StateConflict("Worker proofs must be structured records")
        slots: list[str] = []
        for proof in cast(Sequence[object], values):
            if not _is_object(proof) or type(proof.get("epoch")) is not int or (proof.get("installation"), proof.get("epoch"), proof.get("boot")) != (state.installation_id, state.active_epoch, state.main_boot_id):
                raise StateConflict("Worker proof belongs to another installation, epoch or boot")
            if type(proof.get("slot")) is not str or not proof["slot"].strip() or proof.get("protocol") != 1 or type(proof.get("protocol")) is not int or not isinstance(proof.get("incarnation"), str) or not proof["incarnation"] or not isinstance(proof.get("key_digest"), str) or not proof["key_digest"]:
                raise StateConflict("Worker proof has no current protocol, incarnation or key evidence")
            slots.append(proof["slot"])
        if values and (len(slots) != len(set(slots)) or set(slots) != required):
            raise StateConflict("Worker proofs must cover exactly the configured slots")
        return set(slots)

    @staticmethod
    def _read_debt(work: dict[str, Any]) -> list[str]:
        return sorted(sha256(_canonical(item).encode()).hexdigest() for item in work.values() if item["class"] == "executable" and item["state"] == "pending" and item["blocks_reads"])

    def _evidence(self, reader: sqlite3.Connection, state: Control) -> dict[str, bool]:
        header = reader.execute("SELECT required_workers_json,evidence_generation FROM data_control WHERE id=1").fetchone()
        required = self._slots(json.loads(header[0]))
        _uuid(header[1])
        row = reader.execute("SELECT * FROM data_recovery_evidence WHERE id=1").fetchone()
        if row is None:
            return {"text": False, "voice": False}
        if state.phase not in {"OPEN", "RECEIVING", "CHECKING", "RELOADING"} or (row["installation_id"], row["epoch"], row["main_boot_id"], row["generation"]) != (state.installation_id, state.active_epoch, state.main_boot_id, header[1]):
            raise ValueError("Recovery evidence contradicts phase, installation, epoch or boot")
        _uuid(row["operation_id"])
        _uuid(row["attempt_id"])
        if state.phase == "RELOADING" and row["operation_id"] != state.operation_id:
            raise ValueError("Recovery evidence belongs to another active operation")
        if row["operation_id"] == state.operation_id and row["attempt_id"] != state.attempt_id:
            raise ValueError("Recovery evidence belongs to an obsolete attempt")
        physical = json.loads(row["physical_json"])
        held = (self.root / ".data-operation.lock").stat()
        if not _is_object(physical) or set(physical) != {"device", "inode"} or physical != {"device": held.st_dev, "inode": held.st_ino}:
            raise ValueError("Recovery evidence has no matching physical lock identity")
        worker_rows = json.loads(row["workers_json"])
        if type(worker_rows) is not list:
            raise ValueError("Worker evidence is not a list of structured proofs")
        try:
            slots = self._proofs(state, cast(list[object], worker_rows), required)
        except StateConflict as exc:
            raise ValueError("Stored worker evidence is contradictory") from exc
        store = None if row["store_json"] is None else json.loads(row["store_json"])
        if store is not None:
            if not _is_object(store) or set(store) != {"read_obligations", "backup_digest"} or not isinstance(store["read_obligations"], list) or any(not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value) for value in cast(list[object], store["read_obligations"])):
                raise ValueError("Stored recovery attestation is malformed")
            if row["operation_id"] == state.operation_id:
                detail = reader.execute("SELECT external_work_json,backup_receipt_json FROM data_operations WHERE id=?", (state.operation_id,)).fetchone()
                wanted = None if detail[1] is None else sha256(detail[1].encode()).hexdigest()
                if store["read_obligations"] != self._read_debt(json.loads(detail[0])) or store["backup_digest"] != wanted:
                    raise ValueError("Recovery evidence contradicts obligations or its recorded receipt")
        text = store is not None and not store["read_obligations"]
        return {"text": text, "voice": text and slots == required}

    def capabilities(self) -> dict[str, bool]:
        with self._view() as reader:
            state = self._load(reader)
            return self._evidence(reader, state)

    def record_recovery(self, expected: Control, *, ownership: DataDirOwnership, worker_proofs: tuple[dict[str, object], ...], external_work: dict[str, object], next_retry: float | None = None, last_failure: str | None = None) -> Control:
        return self._record_recovery(expected, ownership=ownership, worker_proofs=worker_proofs,
                                     external_work=external_work, next_retry=next_retry, last_failure=last_failure)

    def _record_recovery(self, expected: Control, *, ownership: DataDirOwnership | None = None,
                         worker_proofs: tuple[dict[str, object], ...] = (), external_work: dict[str, object] | None = None,
                         next_retry: float | None = None, last_failure: str | None = None,
                         lease: _RecoveryLease | None = None,
                         settle: Callable[[Control, dict[str, object]], RecoveryProofs] | None = None) -> Control:

        with self._transaction(translate_storage=True) as writer:
            state = self._checked(writer, expected)
            detail = writer.execute("SELECT * FROM data_operations WHERE id=?", (state.operation_id,)).fetchone()
            if detail is None or detail["commit_epoch"] is None or state.phase not in {"RELOADING", "RETRYING", "RESOLVING"}:
                raise StateConflict("Recovery needs a resolved committed operation")
            self._revoke_evidence(writer)
            state = self._advance(writer, state)
            generation = writer.execute("SELECT evidence_generation FROM data_control WHERE id=1").fetchone()[0]
        previous = json.loads(detail["external_work_json"])
        if lease is not None:
            self._verify_recovery_lease(lease)
            assert settle is not None
            proofs = settle(state, json.loads(detail["external_work_json"]))
            worker_proofs, external_work = proofs.worker_proofs, proofs.external_work
        assert external_work is not None
        encoded = self._obligations(external_work)
        if next_retry is not None and not math.isfinite(next_retry):
            raise ValueError("Retry deadline must be finite")
        if last_failure is not None and not re.fullmatch(r"[a-z_]{1,64}", last_failure):
            raise ValueError("Failure must be a bounded category")
        if previous.keys() != external_work.keys():
            raise StateConflict("Recovery cannot discard or invent obligations")
        for key, item in previous.items():
            new = cast(dict[str, Any], external_work[key])

            if {k: v for k, v in item.items() if k != "state"} != {k: v for k, v in new.items() if k != "state"} or (item["state"] != "pending" and item["state"] != new["state"]):
                raise StateConflict("Cleanup identity changed or progress regressed")
        physical_barrier = self._physical_barrier(ownership) if lease is None else nullcontext(os.fstat(lease.lock_fd))
        with physical_barrier as physical:
            with self._view(translate_storage=True) as evidence:
                if self._load(evidence) != state:
                    raise StateConflict("Store evidence belongs to another control snapshot")
                if lease is not None:
                    self._recovery_group(evidence, state)
                    self._verify_owner_integrity(evidence)
                elif evidence.execute("PRAGMA quick_check").fetchone()[0] != "ok" or evidence.execute("PRAGMA foreign_key_check").fetchone() is not None:
                    raise ControlDamaged("Owner database integrity is not proved")
                stores = None
                if self.verify_recovery is not None:
                    if self.verify_recovery(evidence, state, json.loads(encoded)) is not None:
                        raise StateConflict("Store verifier did not attest recovery evidence")
                    stores = {"read_obligations": self._read_debt(external_work), "backup_digest": None if detail["backup_receipt_json"] is None else sha256(detail["backup_receipt_json"].encode()).hexdigest()}
                required = self._slots(json.loads(evidence.execute("SELECT required_workers_json FROM data_control WHERE id=1").fetchone()[0]))
            workers = ()
            if self.verify_workers is not None:
                result = self.verify_workers(state, worker_proofs)
                if type(result) is not set or any(type(slot) is not str or not slot.strip() for slot in result) or result != required:
                    raise StateConflict("Worker verifier must return exactly the configured slot set")
                if self._proofs(state, worker_proofs, required) != result:
                    raise StateConflict("Worker verifier has no matching structured proofs")
                workers = worker_proofs
            elif worker_proofs:
                raise StateConflict("Worker evidence has no current-protocol verifier")
            with self._transaction(translate_storage=True) as writer:
                current = self._checked(writer, state)
                if lease is not None:
                    self._recovery_group(writer, current)
                    self._verify_owner_integrity(writer)
                    self._verify_recovery_lease(lease)
                    self._verify_format_identity(current.installation_id)
                if writer.execute("SELECT evidence_generation FROM data_control WHERE id=1").fetchone()[0] != generation:
                    raise StateConflict("Recovery proof generation changed")
                writer.execute("UPDATE data_operations SET external_work_json=?,physical_settled=1,next_retry=?,last_failure=? WHERE id=?", (encoded, next_retry, last_failure, current.operation_id))
                writer.execute("INSERT INTO data_recovery_evidence VALUES(1,?,?,?,?,?,?,?,?,?)", (current.installation_id, current.active_epoch, current.main_boot_id, current.operation_id, current.attempt_id, generation, _bounded({"device": physical.st_dev, "inode": physical.st_ino}), None if stores is None else _bounded(stores), _bounded(workers)))
                return self._advance(writer, current, phase="RELOADING")

    def _record_legacy_reconciliation(self, writer: sqlite3.Connection, expected: Control, *, external_work: dict[str, object], accepted_work: dict[str, object], retention: dict[str, object]) -> Control:
        self._owner_transaction(writer)
        state = self._checked(writer, expected)
        migration = writer.execute("SELECT legacy_operation_id,legacy_retired FROM data_control WHERE id=1").fetchone()
        if state.phase != "OTHER" or state.kind != "erase" or migration[0] != state.operation_id or not migration[1]:
            raise StateConflict("Only the retired imported queue may reconcile this way")
        state = self._advance(writer, state, phase="APPLYING")
        return self._record_operation_commit(writer, state, external_work=external_work, accepted_work=accepted_work, retention=retention)

    def _prepare_owned_runtime(self, ownership: DataDirOwnership, *, expected: Control, force_alias: bool = False) -> OwnedRuntime:
        check_compatibility(self.root, supported=CONTROL_FORMAT_VERSION)
        if not ownership.subprocess_fds(ownership_lock(self.root / "voice-workers.json")):
            raise OwnershipRequired("Runtime setup requires this root's main ownership")
        runtime_id = uuid4().hex
        directory = self.root / (".runtime-" + runtime_id)
        alias = Path(tempfile.gettempdir()) / (".therapy-runtime-" + runtime_id)
        use_alias = force_alias or len(os.fsencode(directory / "inference.sock")) > 96
        selected = (alias / "r" if use_alias else directory) / "inference.sock"
        if len(os.fsencode(selected)) > 96:
            raise StateConflict("No short owned socket path is available; configure a shorter temporary directory")
        with self._transaction() as writer:
            self._checked(writer, expected)
            writer.execute("CREATE TABLE IF NOT EXISTS data_owned_runtime(id TEXT PRIMARY KEY, installation_id TEXT NOT NULL, main_boot_id TEXT NOT NULL, manifest_json TEXT NOT NULL)")
            writer.execute("INSERT INTO data_owned_runtime VALUES (?,?,?,?)", (runtime_id, expected.installation_id, expected.main_boot_id, json.dumps({"directory": str(directory), "alias": str(alias) if use_alias else None})))
        directory.mkdir(mode=0o700)
        paths = [self.root, directory]
        socket = directory / "inference.sock"
        if use_alias:
            alias.mkdir(mode=0o700)
            link = alias / "r"
            link.symlink_to(directory, target_is_directory=True)
            paths.extend([alias, link])
            socket = link / "inference.sock"
            _sync_directory(alias)
            _sync_directory(alias.parent)
        identities = tuple((path, path.lstat().st_dev, path.lstat().st_ino) for path in paths)
        _sync_directory(directory)
        _sync_directory(self.root)
        with self._transaction() as writer:
            self._checked(writer, expected)
            writer.execute("UPDATE data_owned_runtime SET manifest_json=? WHERE id=?", (json.dumps({"identities": [(str(path), dev, ino) for path, dev, ino in identities], "socket": str(socket)}), runtime_id))
        current = directory.lstat()
        binding = OwnedSocket.open(directory, socket.name, device=current.st_dev, inode=current.st_ino)
        return OwnedRuntime(socket, identities, binding)


    def _configure_backup_verifier(self, *, server_id: str, auth_key: bytes) -> None:
        _uuid(server_id)
        if not isinstance(cast(object, auth_key), bytes) or not auth_key:
            raise ValueError("Backup authentication key is required")
        if self.backup_server != server_id:
            raise StateConflict("Configured backup identity differs from the frozen policy")
        def authenticate(payload: dict[str, object]) -> None:
            try:
                binding = BackupBinding(**json.loads(_bounded(payload["binding"])))
                receipt = BackupReceipt(**json.loads(_bounded(payload["receipt"])))
                valid = verify_receipt(receipt, binding, server_id=server_id, auth_key=auth_key)
                aliases = (payload["server"], payload["installation"], payload["operation_id"])
                if not valid or aliases != (server_id, binding.installation_id, binding.operation_id):
                    raise ValueError("Contradictory signed receipt")
                with self._view() as reader:
                    row = self._backup_row(reader, binding.operation_id)
                    if binding.encoded != row["binding_json"] or server_id != row["server_id"] or row["receipt_json"] is not None and json.loads(row["receipt_json"]) != asdict(receipt):
                        raise ValueError("Signed receipt differs from the reserved request")
            except (TypeError, ValueError, KeyError) as exc:
                raise ControlDamaged("Stored backup receipt is not authentic") from exc
        self._backup_server_id = server_id
        self._backup_auth_key = auth_key
        self.verify_backup = authenticate

    def _verified_backup(self, reader: sqlite3.Connection, state: Control) -> sqlite3.Row:
        row = self._backup_row(reader, state.operation_id)
        binding = BackupBinding(**json.loads(row["binding_json"]))
        server = getattr(self, "_backup_server_id", None)
        key = getattr(self, "_backup_auth_key", None)
        if server is None or key is None:
            raise StateConflict("Configured backup verification is required before apply")
        if (binding.installation_id, binding.operation_id, binding.epoch) != (state.installation_id, state.operation_id, state.active_epoch):
            raise ControlDamaged("Recorded backup binding disagrees with current control")
        try:
            receipt = BackupReceipt(**json.loads(row["receipt_json"]))
            valid = verify_receipt(receipt, binding, server_id=server, auth_key=key)
        except (TypeError, ValueError, KeyError) as exc:
            raise ControlDamaged("Recorded backup receipt is unreadable") from exc
        if server != row["server_id"] or not valid:
            raise ControlDamaged("Recorded backup receipt is not authentic")
        detail = reader.execute("SELECT backup_receipt_json,binding_digest FROM data_operations WHERE id=?", (state.operation_id,)).fetchone()
        try:
            payload = json.loads(detail[0])
            if payload != {"server": server, "installation": binding.installation_id, "operation_id": binding.operation_id,
                           "binding_digest": detail[1], "binding": asdict(binding), "receipt": asdict(receipt)}:
                raise ValueError("Conflicting backup witnesses")
        except (TypeError, ValueError, KeyError) as exc:
            raise ControlDamaged("Shared and adapter backup witnesses disagree") from exc
        return row

    def _start_backup_wait(self, expected: Control, *, binding: BackupBinding, server_id: str, now: float) -> Control:
        _uuid(server_id)
        if not math.isfinite(now):
            raise ValueError("Invalid backup wait clock")
        with self._transaction() as writer:
            state = self._checked(writer, expected)
            kinds = {"delete_conversation": "delete", "delete_memory": "delete", "delete_link": "delete", "erase_all": "erase", "targeted_purge": "maintenance"}
            if state.phase != "CHECKING" or state.kind != kinds[binding.kind] or (binding.installation_id, binding.operation_id, binding.epoch) != (state.installation_id, state.operation_id, state.active_epoch):
                raise StateConflict("Backup request does not name this operation")
            writer.execute("CREATE TABLE IF NOT EXISTS data_backup_requests(operation_id TEXT PRIMARY KEY REFERENCES data_operation_ids(id), binding_json TEXT NOT NULL, binding_digest TEXT NOT NULL, server_id TEXT NOT NULL, deadline REAL NOT NULL, status TEXT NOT NULL CHECK(status IN ('waiting','recorded','committed','not_applied')), receipt_json TEXT)")
            writer.execute("CREATE TRIGGER IF NOT EXISTS data_backup_detail_expiry AFTER DELETE ON data_operations BEGIN DELETE FROM data_backup_requests WHERE operation_id=OLD.id; END")
            detail = writer.execute("SELECT deadline,stage_started FROM data_operations WHERE id=?", (state.operation_id,)).fetchone()
            if not detail[1] <= now < detail[0] or self.backup_server != server_id:
                raise StateConflict("Backup setup must retain the reserved checking budget and server")
            writer.execute("INSERT INTO data_backup_requests VALUES (?,?,?,?,?,'waiting',NULL)", (state.operation_id, binding.encoded, binding.digest, server_id, detail[0]))
            return state

    def _backup_row(self, reader: sqlite3.Connection, operation_id: str | None) -> sqlite3.Row:
        try:
            row = reader.execute("SELECT * FROM data_backup_requests WHERE operation_id=?", (operation_id,)).fetchone()
            if row is None:
                raise ValueError("Missing backup request witness")
            binding = BackupBinding(**json.loads(row["binding_json"]))
            if binding.operation_id != operation_id or binding.digest != row["binding_digest"] or not math.isfinite(row["deadline"]):
                raise ValueError("Contradictory backup request witness")
            _uuid(row["server_id"])
            if row["status"] in {"recorded", "committed"}:
                receipt = BackupReceipt(**json.loads(row["receipt_json"]))
                if (receipt.server_id, receipt.installation_id, receipt.operation_id, receipt.binding_digest) != (row["server_id"], binding.installation_id, binding.operation_id, binding.digest):
                    raise ValueError("Contradictory recorded receipt")
            elif row["receipt_json"] is not None:
                raise ValueError("Unrecorded receipt")
            if row["status"] == "waiting":
                detail = reader.execute("SELECT deadline,deadline_stage FROM data_operations WHERE id=?", (operation_id,)).fetchone()
                if detail is None or detail[1] != "CHECKING" or detail[0] != row["deadline"]:
                    raise ValueError("Backup wait disagrees with the shared stage budget")
            return row
        except (sqlite3.Error, TypeError, ValueError, KeyError) as exc:
            raise ControlDamaged("Backup request witness is unavailable") from exc

    def _set_backup_status(self, writer: sqlite3.Connection, state: Control, status: str, *, receipt: dict[str, object] | None = None) -> None:
        if writer.execute("SELECT 1 FROM sqlite_schema WHERE type='table' AND name='data_backup_requests'").fetchone() is None:
            return
        if writer.execute("SELECT 1 FROM data_backup_requests WHERE operation_id=?", (state.operation_id,)).fetchone() is None:
            return
        row = self._backup_row(writer, state.operation_id)
        if status == "recorded":
            if receipt is None or receipt.get("binding") != json.loads(row["binding_json"]) or receipt.get("server") != row["server_id"]:
                raise StateConflict("Backup receipt differs from the registered request")
            signed = json.dumps(receipt["receipt"], sort_keys=True)
            if row["status"] != "waiting" and (row["status"] != "recorded" or json.loads(row["receipt_json"]) != receipt["receipt"]):
                raise StateConflict("Registered backup receipt is no longer pending")
            writer.execute("UPDATE data_backup_requests SET status='recorded',receipt_json=? WHERE operation_id=?", (signed, state.operation_id))
        else:
            required = "waiting" if status == "not_applied" else "recorded"
            if status not in {"not_applied", "committed"} or row["status"] != required:
                raise StateConflict("Registered backup status contradicts the shared outcome")
            writer.execute("UPDATE data_backup_requests SET status=? WHERE operation_id=?", (status, state.operation_id))

    def _backup_wait_status(self, operation_id: str) -> str:
        with self._view() as reader:
            self._load(reader)
            row = self._backup_row(reader, operation_id)
            return "Waiting for the backup machine. Nothing has been deleted." if row["status"] == "waiting" else row["status"]

    def _persist_backup_receipt(self, expected: Control, receipt: BackupReceipt, *, auth_key: bytes, now: float) -> Control:
        with self._transaction() as writer:
            state = self._checked(writer, expected)
            if state.phase != "CHECKING" or state.operation_id is None:
                raise StateConflict("This attempt cannot record a backup receipt")
            row = self._backup_row(writer, state.operation_id)
            binding = BackupBinding(**json.loads(row["binding_json"]))
            if row["status"] != "waiting" or not math.isfinite(now) or now < row["deadline"] - 30.0 or now >= row["deadline"]:
                raise StateConflict("The backup receipt wait is no longer live")
            if not verify_receipt(receipt, binding, server_id=row["server_id"], auth_key=auth_key):
                raise BackupRefused("receipt_mismatch")
            self._configure_backup_verifier(server_id=row["server_id"], auth_key=auth_key)
            detail = writer.execute("SELECT binding_digest FROM data_operations WHERE id=?", (state.operation_id,)).fetchone()
            payload: dict[str, object] = {"server": row["server_id"], "installation": state.installation_id, "operation_id": state.operation_id,
                       "binding_digest": detail[0], "binding": asdict(binding), "receipt": asdict(receipt)}
            return self._record_backup_receipt(writer, state, payload)

    def _settle_backup_rpc(self, task: asyncio.Future[BackupReceipt]) -> None:
        self._backup_rpcs.discard(task)
        if not task.cancelled():
            task.exception()

    def _request_backup_receipt(self, expected: Control, *, rpc: Callable[[BackupBinding, str], Awaitable[BackupReceipt]], ownership: DataDirOwnership | None = None, auth_key: bytes, now: Callable[[], float] = time.time) -> Coroutine[object, object, Control]:
        async def request() -> Control:
            with self._view() as reader:
                state = self._checked(reader, expected)
                row = self._backup_row(reader, state.operation_id)
            if row["status"] in {"recorded", "committed"}:
                self._configure_backup_verifier(server_id=row["server_id"], auth_key=auth_key)
                with self._view() as reader:
                    self._checked(reader, state)
                    self._verified_backup(reader, state)
                return state
            wall_started = now()
            if not math.isfinite(wall_started) or wall_started < row["deadline"] - 30.0:
                raise ControlDamaged("Backup wait clock moved backwards or is unavailable")
            remaining = row["deadline"] - wall_started
            if remaining <= 0:
                return self._expire_backup_wait(state, ownership=ownership, now=wall_started)
            budget = min(10.0, remaining)
            started = time.monotonic()
            binding = BackupBinding(**json.loads(row["binding_json"]))
            task = None
            try:
                if self._backup_rpcs:
                    raise BackupRefused("previous_rpc_has_not_settled")
                task = asyncio.ensure_future(rpc(binding, binding.authenticate(row["server_id"], auth_key)))
                self._backup_rpcs.add(task)
                task.add_done_callback(self._settle_backup_rpc)
                receipt = await asyncio.wait_for(asyncio.shield(task), timeout=budget)
                wall_finished = now()
                if not math.isfinite(wall_finished) or wall_finished < wall_started:
                    raise ControlDamaged("Backup wait clock moved backwards or is unavailable")
                if time.monotonic() - started >= budget or wall_finished - wall_started >= budget:
                    raise BackupRefused("rpc_result_arrived_after_deadline")
                if wall_finished >= row["deadline"]:
                    return self._expire_backup_wait(state, ownership=ownership, now=wall_finished)
                return self._persist_backup_receipt(state, receipt, auth_key=auth_key, now=wall_finished)
            except (BackupRefused, OSError, TimeoutError):
                wall_finished = now()
                if not math.isfinite(wall_finished) or wall_finished < wall_started:
                    raise ControlDamaged("Backup wait clock moved backwards or is unavailable") from None
                with self._view() as reader:
                    current = self._checked(reader, state)
                return self._expire_backup_wait(current, ownership=ownership, now=wall_finished) if wall_finished >= row["deadline"] else current
            finally:
                if task is not None and not task.done():
                    task.cancel()

        return request()

    def _expire_backup_wait(self, expected: Control, *, ownership: DataDirOwnership | None, now: float) -> Control:
        if ownership is None or not ownership.subprocess_fds(ownership_lock(self.root / "voice-workers.json")):
            raise OwnershipRequired("Backup refusal requires this root's elected main")
        with self._transaction() as writer:
            state = self._checked(writer, expected)
            row = self._backup_row(writer, state.operation_id)
            receipt = writer.execute("SELECT committed_epoch FROM data_operation_ids WHERE id=?", (state.operation_id,)).fetchone()
            if state.phase != "CHECKING" or row["status"] != "waiting" or not math.isfinite(now) or now < row["deadline"] or state.active_epoch != state.previous_epoch or receipt is None or receipt[0] is not None:
                raise StateConflict("An unapplied backup refusal cannot be proved")
            return self._release_unapplied(writer, state)

    @contextmanager
    def _backup_change_transaction(self, expected: Control) -> Generator[OwnerWriter]:
        with self._transaction() as writer:
            state = self._checked(writer, expected)
            if state.phase != "APPLYING" or state.operation_id is None:
                raise StateConflict("This attempt has no destructive grant")
            row = self._backup_row(writer, state.operation_id)
            if row["status"] != "recorded" or row["receipt_json"] is None:
                raise StateConflict("An exact durable backup receipt is required")
            self._verified_backup(writer, state)
            self._validate_intent(writer, state)
            writer.execute("PRAGMA secure_delete=ON")
            with self._owner_writer(writer) as owner_writer:
                yield owner_writer
            self._checked(writer, state)
            self._record_operation_commit(writer, state, external_work={}, accepted_work={}, retention={})


@dataclass(frozen=True)
class OwnedRuntime:
    socket: Path
    identities: tuple[tuple[Path, int, int], ...]
    binding: OwnedSocket

    def checked_socket(self) -> Path:
        try:
            for path, device, inode in self.identities:
                current = path.lstat()
                if (current.st_dev, current.st_ino) != (device, inode):
                    raise StateConflict("Owned runtime identity changed")
        except OSError as exc:
            raise StateConflict("Owned runtime parent is unavailable") from exc
        return OwnedSocketPath(self.socket, binding=self.binding)
