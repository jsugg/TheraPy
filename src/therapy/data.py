"""One-command export, validated restore, and complete Phase 4 data erasure."""

from __future__ import annotations

import base64
import json
import logging
import os
import shutil
import sqlite3
import time
import wave
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager, suppress
from datetime import UTC, datetime
from functools import partial
from io import BytesIO
from os import environ
from pathlib import Path
from typing import Final, Literal, cast
from uuid import uuid4

from therapy.control_format import check_compatibility
from therapy.database import (
    LEGACY_DATABASE_NAME,
    open_database_path,
    owner_key_directory,
)
from therapy.dialogue.outreach import ProactivityService
from therapy.dialogue.styles import (
    CONVERSATION_STYLES,
    resolve_conversation_style,
)
from therapy.extensions import LifecycleOperation
from therapy.knowledge.research import ResearchKB
from therapy.knowledge.schema import (
    SCHEMA_VERSION,
    TOMBSTONE_KEY_FILE,
    canonical_node_type,
    edge_base_tombstone_signature,
    migrate_database,
    normalize_statement,
    tombstone_digest,
)
from therapy.knowledge.user_model import UserModel, boundary_matches
from therapy.lifecycle import (
    account_for_root,
    begin_operation,
    complete_operation,
    lifecycle_enabled,
)
from therapy.memory import MemoryStore
from therapy.memory.store import (
    EMOTION_READING_COLUMNS,
    EMOTION_READING_IDENTITY,
    EMOTION_READINGS,
    EMOTION_READINGS_SCHEMA,
    EMOTION_REDACTION_TRIGGER,
    PENDING_SER_DELETES,
    emotion_parent_words,
    emotion_readings_exist,
)
from therapy.perception.ser_switch import emotion_enabled
from therapy.server.data_marker import (
    EXPORTS_DIR,
    DataVolumeRefused,
    confined_data_path,
    confined_sqlite_path,
    live_storage_paths,
)

EXPORT_FORMAT: Final = "therapy-owner-data"
EXPORT_VERSION: Final = 2
#: An archive that carries emotion readings; older builds refuse it rather than drop them.
READINGS_EXPORT_VERSION: Final = 3
#: The account an archive of the owner's data names; members' name their account id.
OWNER_ARCHIVE: Final = "owner"
MAX_RESTORE_BYTES: Final = 512 * 1024 * 1024
_ERASE_CHECKPOINT_TRIES: Final = 5
_ERASE_CHECKPOINT_WAIT_MS: Final = 1000


class DataPartialErase(RuntimeError):
    """The rows are gone but erased bytes may still be in the database's WAL."""


class DataPartialRestore(RuntimeError):
    """The replacement is active and old bytes may still be in the WAL."""

    def __init__(self, restored: dict[str, int | str], token: str) -> None:
        super().__init__("the restore activated but the WAL checkpoint did not finish")
        self.restored = restored
        self.token = token


class DataOperationSuperseded(RuntimeError):
    """A later restore or erase replaced the operation a retry names."""


_PENDING_RESTORE: Final = "pending_restore_checkpoint"


_V1_TABLES: Final[tuple[str, ...]] = (
    "sessions",
    "turns",
    "nodes",
    "edges",
    "claim_evidence",
    "lifecycle_events",
    "node_aliases",
    "observation_inbox",
    "distillation_runs",
    "boundaries",
    "tombstones",
    "privacy_purge_events",
    "pending_insights",
    "insight_history",
    "semantic_embeddings",
    "proactivity_settings",
    "proactivity_jobs",
    "push_subscriptions",
    "in_app_messages",
    "digests",
    "research_documents",
    "research_blocks",
    "research_index",
)
_OUTBOX_ARCHIVE_TABLES: Final = (*_V1_TABLES, "answer_display_outbox")
_INTAKE_ARCHIVE_TABLES: Final = (
    *_OUTBOX_ARCHIVE_TABLES, "voice_intake", "voice_reply_publication",
)
TABLES: Final = (*_INTAKE_ARCHIVE_TABLES, "session_deletions")

#: Derived columns and fences, rather than records of the owner's data: never
#: exported, so an older build still takes a newer snapshot, and refused on
#: restore, except for the discarded format-v1 membership field below. A default lease is
#: safe there: restore runs frozen with no live or finalizing session (LD13,
#: LD19), so no finalizer holds a lease read from a replaced row, and the next
#: commit mints one past it (`lease_clock` is not owner data and survives).
_INTERNAL_COLUMNS: Final[Mapping[str, frozenset[str]]] = {
    "answer_display_outbox": frozenset({"token", "publisher_owner", "publisher_expires"}),
    "voice_intake": frozenset({"claim_token", "claim_expires_at", "recovery_fenced_headless_token"}),
    "sessions": frozenset({"lease_g", "resume_eligible"}),
    "turns": frozenset({"reconnect_attempt_token", "reconnect_attempt_expires"}),
}
_PRIVATE_FILES: Final = {"tombstone.key", "vapid-private.pem"}
_PRIVATE_PREFIXES: Final = ("audio/", "research/sources/")

type SovereigntyOperation = Literal["export", "restore", "delete"]
type SovereigntyOutcome = Literal["success", "error", "timeout", "rejected"]
type SnapshotRejectionCategory = Literal["format", "schema", "table", "file"]

EXPORT_STAGES: Final = frozenset({"tables", "files", "json"})
RESTORE_STAGES: Final = frozenset(
    {
        "validate",
        "stage_files",
        "database_clear",
        "activate",
        "refresh_keys",
        "wal_checkpoint",
        "cleanup_staged_files",
        *(f"table_{table}" for table in (*TABLES, EMOTION_READINGS)),
    }
)
DELETE_STAGES: Final = frozenset(
    {
        "proactivity",
        "research",
        "model",
        "sessions_audio",
        "private_files_backups",
        "wal_checkpoint",
        "vacuum",
    }
)
#: With accounts on, an erase also purges the account's journal rows.
ACCOUNT_DELETE_STAGES: Final = DELETE_STAGES | {"journal"}
SOVEREIGNTY_STAGES: Final[dict[SovereigntyOperation, frozenset[str]]] = {
    "export": EXPORT_STAGES,
    "restore": RESTORE_STAGES,
    "delete": ACCOUNT_DELETE_STAGES,
}


class RestoreCommittedError(RuntimeError):
    """The archive committed, but postcommit work failed."""


class _SnapshotRejection(ValueError):
    """Validated owner-snapshot rejection with a finite broad category."""

    def __init__(self, category: SnapshotRejectionCategory, message: str) -> None:
        super().__init__(message)
        self.category = category


@contextmanager
def _sovereignty_stage(
    operation: SovereigntyOperation, stage: str
) -> Generator[object | None, None, None]:
    """Trace and count one registered sovereignty stage without content labels."""
    if stage not in SOVEREIGNTY_STAGES[operation]:
        raise ValueError("unregistered sovereignty stage")

    from therapy.observability.logging import emit_event
    from therapy.observability.telemetry import broad_span, record_metric

    outcome: SovereigntyOutcome = "success"
    with broad_span(
        f"sovereignty.{operation}.{stage}",
        component="sovereignty",
        operation=operation,
    ) as span:
        try:
            yield span
        except _SnapshotRejection as exc:
            outcome = "rejected"
            setter = getattr(span, "set_attribute", None)
            if callable(setter):
                setter("rejection.category", exc.category)
            emit_event(
                "sovereignty.restore_rejected",
                severity=logging.WARNING,
                component="sovereignty",
                operation="restore",
                outcome=exc.category,
            )
            raise
        except TimeoutError:
            outcome = "timeout"
            raise
        except Exception:
            outcome = "error"
            raise
        finally:
            record_metric(
                "therapy_sovereignty_stages_total",
                1,
                {"operation": operation, "stage": stage, "outcome": outcome},
            )


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds")


def _encode(value: object) -> object:
    if isinstance(value, bytes):
        return {"$base64": base64.b64encode(value).decode("ascii")}
    if value is None or isinstance(value, (str, int, float)):
        return value
    raise TypeError(f"Unsupported SQLite value: {type(value).__name__}")


def _decode(value: object) -> object:
    if isinstance(value, dict):
        raw_value = cast(dict[object, object], value)
        if set(raw_value) != {"$base64"}:
            raise ValueError("snapshot row contains unsupported value")
        payload = raw_value["$base64"]
        if not isinstance(payload, str):
            raise ValueError("invalid base64 database value")
        try:
            return base64.b64decode(payload, validate=True)
        except ValueError as exc:
            raise ValueError("invalid base64 database value") from exc
    if (
        value is None
        or isinstance(value, (str, int, float))
        and not isinstance(value, bool)
    ):
        return value
    raise ValueError("snapshot row contains unsupported value")


def _allowed_file(relative: str) -> bool:
    return relative in _PRIVATE_FILES or relative.startswith(_PRIVATE_PREFIXES)


def _media_references(
    tables: Mapping[str, list[dict[str, object]]],
) -> Generator[tuple[str, dict[str, object]], None, None]:
    for table, column, prefix in (
        ("turns", "audio_path", "audio/"),
        ("research_documents", "artifact_path", "research/sources/"),
    ):
        for row in tables[table]:
            relative = row.get(column)
            if relative is None:
                continue
            if (
                not isinstance(relative, str)
                or not relative.startswith(prefix)
                or ".." in Path(relative).parts
                or (
                    column == "audio_path"
                    and (
                        len(Path(relative).parts) < 3
                        or Path(relative).parts[1] != row.get("session_id")
                    )
                )
            ):
                raise _SnapshotRejection("file", "snapshot contains an invalid media reference")
            yield relative, row


def _validate_owner_keys(payloads: Mapping[str, bytes]) -> None:
    tombstone = payloads.get("tombstone.key")
    if tombstone is not None and len(tombstone) != 32:
        raise _SnapshotRejection("file", "snapshot contains an invalid tombstone key")
    vapid = payloads.get("vapid-private.pem")
    if vapid is not None:
        from cryptography.exceptions import UnsupportedAlgorithm
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric import ec

        try:
            private = serialization.load_pem_private_key(vapid, password=None)
        except (TypeError, UnsupportedAlgorithm, ValueError) as exc:
            raise _SnapshotRejection("file", "snapshot contains an invalid VAPID key") from exc
        if not isinstance(private, ec.EllipticCurvePrivateKey) or not isinstance(private.curve, ec.SECP256R1):
            raise _SnapshotRejection("file", "snapshot contains an invalid VAPID key")


def _validate_wav(payload: bytes) -> None:
    try:
        with wave.open(BytesIO(payload), "rb") as audio:
            frame_bytes = audio.getsampwidth() * audio.getnchannels()
            remaining = audio.getnframes()
            while remaining:
                count = min(remaining, 65_536)
                if len(audio.readframes(count)) != count * frame_bytes:
                    raise wave.Error("truncated audio frames")
                remaining -= count
    except (EOFError, wave.Error) as exc:
        raise _SnapshotRejection("file", "snapshot contains an invalid WAV") from exc


def _write_restore_file(destination: Path, payload: bytes, staged: list[Path]) -> None:
    confined_data_path(destination)
    destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    descriptor = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    staged.append(destination)
    with os.fdopen(descriptor, "wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())


def _sqlite_row(row: sqlite3.Row) -> dict[str, object]:
    """Convert one SQLite row after validating its runtime key contract."""
    raw = cast(dict[object, object], dict(row))
    if not all(isinstance(key, str) for key in raw):
        raise TypeError("SQLite row contains a non-string column name")
    return cast(dict[str, object], raw)


def _table_exists(connection: sqlite3.Connection, name: str) -> bool:
    return connection.execute(
        "SELECT 1 FROM sqlite_schema WHERE type = 'table' AND name = ?", (name,)
    ).fetchone() is not None


def _is_html_document(row: Mapping[str, object]) -> bool:
    """An HTML extraction with no visible text is an authoritative empty original."""
    return str(row.get("filename") or "").casefold().endswith((".html", ".htm"))


def _is_json_object(value: object) -> bool:
    if not isinstance(value, str):
        return False
    try:
        return isinstance(json.loads(value), dict)
    except ValueError:
        return False


def _validate_emotion_parents(
    turns: list[dict[str, object]], readings: list[dict[str, object]],
) -> None:
    parents: set[int] = set()
    seen: set[int] = set()
    for turn in turns:
        turn_id, text = turn.get("id"), turn.get("text")
        if type(turn_id) is not int:
            continue
        if turn_id in seen:
            raise _SnapshotRejection("table", "snapshot has duplicate message identities")
        seen.add(turn_id)
        if turn.get("role") == "user" and emotion_parent_words(text):
            parents.add(turn_id)
    for reading in readings:
        turn_id = reading.get("turn_id")
        if type(turn_id) is not int or turn_id not in parents:
            raise _SnapshotRejection(
                "table", "snapshot contains an emotion reading without its user message"
            )
        raw = reading.get("record")
        if not isinstance(raw, str) or not _is_json_object(raw):
            raise _SnapshotRejection(
                "table", "snapshot contains an emotion reading that is not a record"
            )
        record = cast(dict[str, object], json.loads(raw))
        if (
            reading.keys() != set(EMOTION_READING_COLUMNS)
            or type(reading["max_threads"]) is not int
            or reading["max_threads"] < 1
            or any(
                not isinstance(reading[name], str) or not reading[name]
                or reading[name] != record.get(name)
                for name in EMOTION_READING_IDENTITY
            )
        ):
            raise _SnapshotRejection("table", "snapshot contains an invalid emotion reading")


def _insert_emotion_readings(
    connection: sqlite3.Connection, readings: list[dict[str, object]]
) -> None:
    with _sovereignty_stage("restore", f"table_{EMOTION_READINGS}"):
        for statement in EMOTION_READINGS_SCHEMA.split(";"):
            if statement.strip():
                connection.execute(statement)
        connection.execute(EMOTION_REDACTION_TRIGGER)
        try:
            for row in readings:
                names = tuple(row)
                connection.execute(
                    f"INSERT INTO {EMOTION_READINGS} ({','.join(names)})"
                    f" VALUES ({','.join('?' for _ in names)})",
                    tuple(row[name] for name in names),
                )
        except sqlite3.IntegrityError as exc:
            raise _SnapshotRejection(
                "table", "snapshot emotion reading rows violate database constraints"
            ) from exc


def _normalize_v1_reconnect_history(turns: list[dict[str, object]]) -> None:
    """Reconstruct compatibility settlements only for archives predating the flag."""
    flag = "reconnect_history_settled"
    marked = [row for row in turns if flag in row]
    if marked:
        if len(marked) != len(turns) or any(
            type(row[flag]) is not int or row[flag] not in (0, 1) for row in marked
        ):
            raise _SnapshotRejection("table", "snapshot has invalid reconnect settlement flags")
        return

    last_reply: dict[str, int] = {}
    answered: set[int] = set()
    for row in turns:
        if row.get("role") != "assistant":
            continue
        session, turn_id = row.get("session_id"), row.get("id")
        if isinstance(session, str) and type(turn_id) is int:
            previous = last_reply.get(session)
            if previous is None or turn_id > previous:
                last_reply[session] = turn_id
        answer_target = row.get("answers_turn_id")
        if type(answer_target) is int:
            answered.add(answer_target)

    for row in turns:
        session, turn_id = row.get("session_id"), row.get("id")
        if (
            row.get("role") == "user"
            and isinstance(session, str)
            and type(turn_id) is int
            and session in last_reply
            and turn_id < last_reply[session]
            and turn_id not in answered
            and row.get("covered_by_reply") is None
            and row.get("reconnect_failure_turn") is None
        ):
            row[flag] = 1


_PREFERENCE_CHOICES: Final[dict[str, tuple[str | float, ...]]] = {
    "conversation_style": CONVERSATION_STYLES,
    "voice_timing": ("quick", "normal", "patient", "extra_patient"),
    "voice_speed": (0.85, 1.0, 1.15),
    "reading_comfort": ("normal", "spacious"),
}


def _archived_preferences(value: object) -> dict[str, str | float]:
    """Keep supported choices and let malformed preferences fall back to defaults."""
    if not isinstance(value, dict):
        return {}
    raw = cast(dict[object, object], value)
    return {
        key: choice
        for key, choices in _PREFERENCE_CHOICES.items()
        for choice in choices
        if type(raw.get(key)) in (str, int, float) and raw[key] == choice
    }


def _export_preferences(connection: sqlite3.Connection) -> dict[str, str | float]:
    if not _table_exists(connection, "account_preferences"):
        return {}
    choices: dict[str, str | float] = {}
    for row in connection.execute("SELECT key, value FROM account_preferences"):
        key, value = str(row["key"]), str(row["value"])
        if key == "conversation_style":
            choices[key] = resolve_conversation_style(value)
        else:
            for choice in _PREFERENCE_CHOICES.get(key, ()):
                if value == str(choice):
                    choices[key] = choice
    return choices


_VALID_ARTIFACT_NAMES: Final[frozenset[str]] = frozenset(
    {"summary", "recap", "title", "distill"}
)
_VALID_ARTIFACT_STATUSES: Final[frozenset[str]] = frozenset(
    {"succeeded", "failed", "suppressed", "pending_graduation"}
)


def _export_artifact_states(connection: sqlite3.Connection) -> list[dict[str, object]]:
    if not _table_exists(connection, "session_artifact_state"):
        return []
    return [
        {
            "session_id": str(row["session_id"]),
            "artifact": str(row["artifact"]),
            "status": str(row["status"]),
            "attempts": int(row["attempts"]),
            "extractor_version": str(row["extractor_version"] or ""),
            "updated_at": str(row["updated_at"]),
        }
        for row in connection.execute(
            """
            SELECT session_id, artifact, status, attempts, extractor_version, updated_at
            FROM session_artifact_state
            ORDER BY session_id, artifact
            """
        )
    ]


_ARTIFACT_STATE_KEYS: Final[frozenset[str]] = frozenset(
    {"session_id", "artifact", "status", "attempts", "extractor_version", "updated_at"}
)


def _archived_artifact_states(
    value: object, *, valid_session_ids: set[str] | None = None
) -> list[dict[str, object]]:
    """Strictly validate a present `artifact_states` ledger before replacing live state."""
    if not isinstance(value, list):
        raise _SnapshotRejection("table", "snapshot artifact_states must be a list")
    items: list[dict[str, object]] = []
    seen_keys: set[tuple[str, str]] = set()
    for raw in cast(list[object], value):
        if not isinstance(raw, dict):
            raise _SnapshotRejection(
                "table", "snapshot artifact_states entry must be an object"
            )
        entry = cast(dict[object, object], raw)
        if not all(
            isinstance(key, str) and key in _ARTIFACT_STATE_KEYS for key in entry
        ):
            raise _SnapshotRejection(
                "table", "snapshot artifact_states entry has invalid fields"
            )
        sid = entry.get("session_id")
        artifact = entry.get("artifact")
        status = entry.get("status")
        attempts = entry.get("attempts", 0)
        extractor_version = entry.get("extractor_version", "")
        updated_at = entry.get("updated_at")
        if not (
            isinstance(sid, str)
            and sid
            and (valid_session_ids is None or sid in valid_session_ids)
            and isinstance(artifact, str)
            and artifact in _VALID_ARTIFACT_NAMES
            and isinstance(status, str)
            and status in _VALID_ARTIFACT_STATUSES
            and type(attempts) is int
            and 0 <= attempts <= (1 << 63) - 1
            and isinstance(extractor_version, str)
            and isinstance(updated_at, str)
            and updated_at
        ):
            raise _SnapshotRejection(
                "table", "snapshot artifact_states contains an invalid entry"
            )
        logical_key = (sid, artifact)
        if logical_key in seen_keys:
            raise _SnapshotRejection(
                "table",
                "snapshot artifact_states contains duplicate session/artifact entries",
            )
        seen_keys.add(logical_key)
        items.append(
            {
                "session_id": sid,
                "artifact": artifact,
                "status": status,
                "attempts": attempts,
                "extractor_version": extractor_version,
                "updated_at": updated_at,
            }
        )
    return items


class DataSovereignty:
    """Coordinate every personal store without leaking framework concerns inward."""

    def __init__(
        self,
        data_dir: Path | None = None,
        *,
        store: MemoryStore | None = None,
        model: UserModel | None = None,
        research: ResearchKB | None = None,
        proactivity: ProactivityService | None = None,
    ) -> None:
        self.data_dir = Path(
            data_dir or os.getenv("THERAPY_DATA_DIR", str(Path("./data")))
        )
        check_compatibility(self.data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = open_database_path(self.data_dir)
        migrate_database(self.db_path)
        self.store = store or MemoryStore(self.data_dir)
        self.model = model or UserModel(self.data_dir)
        self.research = research or ResearchKB(self.data_dir)
        self.proactivity = proactivity or ProactivityService(
            self.data_dir, model=self.model
        )

    @contextmanager
    def _connect(self) -> Generator[sqlite3.Connection, None, None]:
        connection = sqlite3.connect(confined_sqlite_path(self.db_path), timeout=30.0)
        connection.row_factory = sqlite3.Row
        try:
            connection.execute("PRAGMA foreign_keys=ON")
            connection.execute("PRAGMA busy_timeout=30000")
            yield connection
        finally:
            connection.close()

    def export_snapshot(self) -> dict[str, object]:
        """Return complete inspectable personal rows and owner-owned source/audio files."""
        from therapy.knowledge.research import refresh_stale_html_documents

        with self._connect() as prep_conn:
            try:
                refresh_stale_html_documents(prep_conn, self.data_dir)
            except (OSError, sqlite3.Error):
                pass
        with _sovereignty_stage("export", "tables"):
            with self._connect() as connection:
                connection.execute("BEGIN")
                tables = {
                    table: [
                        {
                            key: _encode(value)
                            for key, value in _sqlite_row(row).items()
                            if key not in _INTERNAL_COLUMNS.get(table, frozenset())
                        }
                        for row in connection.execute(f"SELECT * FROM {table}")
                    ]
                    for table in TABLES
                }
                readings = (
                    [
                        _sqlite_row(row)
                        for row in connection.execute(
                            f"SELECT * FROM {EMOTION_READINGS} ORDER BY id"
                        )
                    ]
                    if emotion_readings_exist(connection)
                    else []
                )
                # The readings version only when there are readings, so an
                # archive without any opens in a TheraPy that has never had them.
                if readings:
                    tables[EMOTION_READINGS] = readings
                preferences = _export_preferences(connection)
                artifact_states = _export_artifact_states(connection)
                from therapy.knowledge.research_ingest import (
                    ERASURE_TEXT_VERSION,
                    extract_searchable_source_text,
                    min_trusted_original_text_version,
                )

                research_original_texts: dict[str, str] = {}
                cached_versions: dict[str, int] = {}
                if _table_exists(connection, "research_original_text"):
                    orig_cols = {
                        str(r["name"])
                        for r in connection.execute(
                            "PRAGMA table_info(research_original_text)"
                        )
                    }
                    has_ver_col = "extractor_version" in orig_cols
                    for row in connection.execute(
                        "SELECT doc_id, text, extractor_version FROM research_original_text ORDER BY doc_id"
                        if has_ver_col
                        else "SELECT doc_id, text FROM research_original_text ORDER BY doc_id"
                    ):
                        if row["text"] is not None:
                            key_id = str(row["doc_id"])
                            research_original_texts[key_id] = str(row["text"])
                            cached_versions[key_id] = (
                                int(row["extractor_version"]) if has_ver_col else 1
                            )
                # Refresh any missing or pre-current cached original text from the
                # preserved artifact on disk so upgraded exports carry complete text.
                # Record per-document extractor versions so an unavailable offline
                # refresh never promotes an incomplete cache to the current version.
                research_root = (self.data_dir / "research" / "sources").resolve()
                for doc_row in tables.get("research_documents", ()):
                    raw_doc_id = doc_row.get("id")
                    if not isinstance(raw_doc_id, int):
                        continue
                    key_id = str(raw_doc_id)
                    min_ver = min_trusted_original_text_version(
                        fmt=str(doc_row.get("format") or ""),
                        filename=str(doc_row.get("filename") or ""),
                        media_type=str(doc_row.get("media_type") or ""),
                    )
                    if cached_versions.get(key_id, 0) >= min_ver:
                        continue
                    rel_art = doc_row.get("artifact_path")
                    if not isinstance(rel_art, str) or not rel_art:
                        continue
                    art_file = (self.data_dir / rel_art).resolve()
                    if not art_file.is_relative_to(research_root) or not art_file.is_file():
                        continue
                    try:
                        raw_bytes = art_file.read_bytes()
                    except OSError:
                        continue
                    try:
                        refreshed = extract_searchable_source_text(
                            raw_bytes,
                            str(doc_row.get("filename") or art_file.name),
                            str(doc_row.get("media_type") or "") or None,
                            raise_on_error=True,
                        )
                    except Exception:
                        continue
                    if refreshed or _is_html_document(doc_row):
                        research_original_texts[key_id] = refreshed
                        cached_versions[key_id] = ERASURE_TEXT_VERSION
                key_root = owner_key_directory(self.data_dir, connection)
                files = self._export_files(tables, key_root)
        snapshot: dict[str, object] = {
            "format": EXPORT_FORMAT,
            "version": READINGS_EXPORT_VERSION if EMOTION_READINGS in tables else EXPORT_VERSION,
            "knowledge_schema_version": SCHEMA_VERSION,
            "exported_at": _utc_now(),
            "tables": tables,
            "files": files,
        }
        if preferences:
            snapshot["preferences"] = preferences
        if artifact_states:
            snapshot["artifact_states"] = artifact_states
        if research_original_texts:
            exported_versions = {
                k: cached_versions.get(k, 1) for k in research_original_texts
            }
            snapshot["research_original_texts"] = research_original_texts
            snapshot["research_original_text_versions"] = exported_versions
            snapshot["research_original_texts_version"] = min(
                exported_versions.values(), default=1
            )
        from therapy.accounts.scope import auth_required

        if auth_required():
            snapshot["account"] = self._archive_account()
        return snapshot

    def _archive_account(self) -> str:
        from therapy.accounts.catalog import root_account

        return root_account(self.data_dir) or OWNER_ARCHIVE

    def _export_files(
        self, tables: Mapping[str, list[dict[str, object]]], key_root: Path
    ) -> list[dict[str, object]]:
        files: list[dict[str, object]] = []
        with _sovereignty_stage("export", "files"):
            paths = {
                relative: self.data_dir / relative
                for relative, _ in _media_references(tables)
            }
            paths.update({name: key_root / name for name in _PRIVATE_FILES})
            for relative, path in sorted(paths.items()):
                if relative in _PRIVATE_FILES and not path.exists():
                    continue
                if path.resolve() != self.data_dir.resolve() / path.relative_to(self.data_dir):
                    raise _SnapshotRejection("file", "owner media resolves through a symbolic link")
                payload = confined_data_path(path).read_bytes()
                files.append(
                    {
                        "path": relative,
                        "size": len(payload),
                        "content_base64": base64.b64encode(payload).decode("ascii"),
                    }
                )
        return files

    def export_json(self) -> bytes:
        """Encode a deterministic UTF-8 owner snapshot."""
        with _sovereignty_stage("export", "json"):
            return json.dumps(
                self.export_snapshot(),
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")

    def _validate_snapshot(
        self, snapshot: Mapping[str, object]
    ) -> tuple[
        dict[str, list[dict[str, object]]],
        dict[str, bytes],
        list[tuple[str, dict[str, object]]],
        dict[str, str | float],
        list[dict[str, object]],
    ]:
        from therapy.accounts.scope import auth_required

        with _sovereignty_stage("restore", "validate"):
            # With accounts off the stamp is ignored. With accounts on, an
            # archive made before accounts names none and is the owner's.
            if (
                auth_required()
                and snapshot.get("account", OWNER_ARCHIVE) != self._archive_account()
            ):
                raise _SnapshotRejection(
                    "format", "This archive belongs to another account; nothing was restored."
                )
            version = snapshot.get("version")
            if (
                snapshot.get("format") != EXPORT_FORMAT
                or type(version) is not int
                or version not in (1, EXPORT_VERSION, READINGS_EXPORT_VERSION)
            ):
                raise _SnapshotRejection(
                    "format", "unsupported TheraPy export format/version"
                )
            if version == READINGS_EXPORT_VERSION and not emotion_enabled(environ):
                raise _SnapshotRejection(
                    "format", "enable speech emotion recognition to restore this archive"
                )
            if snapshot.get("knowledge_schema_version") != SCHEMA_VERSION:
                raise _SnapshotRejection(
                    "schema", "unsupported knowledge schema version"
                )
            raw_tables = snapshot.get("tables")
            if not isinstance(raw_tables, dict):
                raise _SnapshotRejection(
                    "table", "snapshot does not contain the complete table set"
                )
            raw_table_mapping = cast(dict[object, object], raw_tables)
            archived_names = set(raw_table_mapping)
            archive_tables = (
                (set(_V1_TABLES),) if version == 1
                else (
                    {*_INTAKE_ARCHIVE_TABLES, EMOTION_READINGS}, {*TABLES, EMOTION_READINGS},
                ) if version == READINGS_EXPORT_VERSION
                else (
                    set(_OUTBOX_ARCHIVE_TABLES), set(_INTAKE_ARCHIVE_TABLES), set(TABLES),
                )
            )
            if archived_names not in archive_tables:
                raise _SnapshotRejection(
                    "table", "snapshot does not contain the complete table set"
                )
            table_mapping = cast(dict[str, object], raw_table_mapping)
            with self._connect() as connection:
                columns = {
                    table: {
                        str(_sqlite_row(row)["name"])
                        for row in connection.execute(f"PRAGMA table_info({table})")
                    }
                    - _INTERNAL_COLUMNS.get(table, frozenset())
                    for table in TABLES
                }
            columns[EMOTION_READINGS] = set(EMOTION_READING_COLUMNS)
            archived = (*TABLES, EMOTION_READINGS) if EMOTION_READINGS in archived_names else TABLES
            tables: dict[str, list[dict[str, object]]] = {}
            for table in archived:
                raw_rows = table_mapping.get(table, [])
                if not isinstance(raw_rows, list):
                    raise _SnapshotRejection(
                        "table", f"snapshot table {table} must be a list"
                    )
                rows: list[dict[str, object]] = []
                for raw_row in cast(list[object], raw_rows):
                    if not isinstance(raw_row, dict):
                        raise _SnapshotRejection(
                            "table", f"snapshot table {table} has invalid columns"
                        )
                    raw_row_mapping = cast(dict[object, object], raw_row)
                    if table == "sessions":
                        membership = raw_row_mapping.get("resume_eligible")
                        if type(membership) is int and membership in (0, 1):
                            # A v1 exporter on an upgraded DB can include this; restore rederives it.
                            raw_row_mapping = {
                                key: value for key, value in raw_row_mapping.items()
                                if key != "resume_eligible"
                            }
                    if not all(
                        isinstance(key, str) and key in columns[table]
                        for key in raw_row_mapping
                    ):
                        raise _SnapshotRejection(
                            "table", f"snapshot table {table} has invalid columns"
                        )
                    row_mapping = cast(dict[str, object], raw_row_mapping)
                    try:
                        rows.append(
                            {key: _decode(value) for key, value in row_mapping.items()}
                        )
                    except ValueError as exc:
                        raise _SnapshotRejection(
                            "table", "snapshot table contains an invalid value"
                        ) from exc
                tables[table] = rows
            fenced = {row.get("id") for row in tables["session_deletions"]}
            if any(row.get("id") in fenced for row in tables["sessions"]):
                raise _SnapshotRejection(
                    "table", "snapshot keeps a conversation it says was deleted"
                )
            if EMOTION_READINGS in tables:
                _validate_emotion_parents(tables["turns"], tables[EMOTION_READINGS])
            _normalize_v1_reconnect_history(tables["turns"])
            for intake in tables["voice_intake"]:
                if intake.get("state") == "transcribing":
                    intake["state"] = "pending_transcription"
                    intake["recovery_phase"] = "placement"
            raw_files = snapshot.get("files")
            if not isinstance(raw_files, list):
                raise _SnapshotRejection("file", "snapshot files must be a list")
            files: dict[str, bytes] = {}
            total = 0
            for item in cast(list[object], raw_files):
                if not isinstance(item, dict):
                    raise _SnapshotRejection(
                        "file", "snapshot file entry must be an object"
                    )
                raw_item = cast(dict[object, object], item)
                if not all(isinstance(key, str) for key in raw_item):
                    raise _SnapshotRejection(
                        "file", "snapshot file entry has invalid fields"
                    )
                file_item = cast(dict[str, object], raw_item)
                relative = file_item.get("path")
                encoded = file_item.get("content_base64")
                if (
                    not isinstance(relative, str)
                    or relative in files
                    or not _allowed_file(relative)
                    or Path(relative).is_absolute()
                    or ".." in Path(relative).parts
                    or not isinstance(encoded, str)
                ):
                    raise _SnapshotRejection(
                        "file", "snapshot contains unsafe file path"
                    )
                try:
                    payload = base64.b64decode(encoded, validate=True)
                except ValueError as exc:
                    raise _SnapshotRejection(
                        "file", "snapshot file is not valid base64"
                    ) from exc
                if file_item.get("size") != len(payload):
                    raise _SnapshotRejection(
                        "file", "snapshot file size does not match payload"
                    )
                total += len(payload)
                if total > MAX_RESTORE_BYTES:
                    raise _SnapshotRejection(
                        "file", "snapshot files exceed restore size limit"
                    )
                files[relative] = payload
            references = list(_media_references(tables))
            if any(relative not in files for relative, _ in references):
                raise _SnapshotRejection("file", "snapshot omits referenced media")
            _validate_owner_keys(files)
            for relative in {
                path for path, _ in references if path.startswith("audio/")
            }:
                _validate_wav(files[relative])
            artifact_states: list[dict[str, object]] = []
            if "artifact_states" in snapshot:
                valid_session_ids = {
                    str(row["id"])
                    for row in tables["sessions"]
                    if isinstance(row.get("id"), str) and row.get("id")
                }
                artifact_states = _archived_artifact_states(
                    snapshot["artifact_states"],
                    valid_session_ids=valid_session_ids,
                )
            return (
                tables,
                files,
                references,
                _archived_preferences(snapshot.get("preferences")),
                artifact_states,
            )

    def validate_snapshot(
        self, snapshot: Mapping[str, object], *, verify_constraints: bool = False
    ) -> None:
        """Validate archive structure, payloads, and optionally SQLite constraints."""
        tables, _files, _refs, _prefs, artifact_states = self._validate_snapshot(
            snapshot
        )
        if not verify_constraints:
            return
        try:
            with self._connect() as connection:
                connection.execute("BEGIN IMMEDIATE")
                try:
                    connection.execute("PRAGMA defer_foreign_keys=ON")
                    if emotion_readings_exist(connection):
                        connection.execute(f"DELETE FROM {EMOTION_READINGS}")
                    if _table_exists(connection, "session_artifact_state"):
                        connection.execute("DELETE FROM session_artifact_state")
                    for table in reversed(TABLES):
                        connection.execute(f"DELETE FROM {table}")
                    self._insert_snapshot_rows(connection, tables)
                    if artifact_states:
                        from therapy.memory.store import (
                            ensure_session_artifact_state_table,
                        )

                        ensure_session_artifact_state_table(connection)
                        for item in artifact_states:
                            connection.execute(
                                """
                                INSERT INTO session_artifact_state (
                                    session_id, artifact, status, attempts,
                                    extractor_version, updated_at
                                ) VALUES (?, ?, ?, ?, ?, ?)
                                """,
                                (
                                    str(item["session_id"]),
                                    str(item["artifact"]),
                                    str(item["status"]),
                                    int(cast(int, item["attempts"])),
                                    str(item["extractor_version"]),
                                    str(item["updated_at"]),
                                ),
                            )
                    fk_violations = connection.execute(
                        "PRAGMA foreign_key_check"
                    ).fetchall()
                    if fk_violations:
                        raise _SnapshotRejection(
                            "table", "snapshot violates foreign key constraints"
                        )
                finally:
                    connection.rollback()
        except (sqlite3.Error, OverflowError) as exc:
            raise _SnapshotRejection(
                "table", "snapshot violates database constraints"
            ) from exc

    def prepare_restore(
        self,
        snapshot: Mapping[str, object],
        *,
        target_restore_token: str | None = None,
        extra_never_store: Sequence[str] = (),
        extra_tombstones: Sequence[Mapping[str, object]] = (),
        source_tombstone_key: bytes | None = None,
    ) -> Callable[[], dict[str, int | str]]:
        """Validate an archive and return the operation that applies it."""
        tables, files, references, preferences, artifact_states = (
            self._validate_snapshot(snapshot)
        )
        raw_orig = snapshot.get("research_original_texts")
        research_original_texts: dict[str, str] = (
            {
                str(k): str(v)
                for k, v in cast(dict[object, object], raw_orig).items()
                if isinstance(k, str) and isinstance(v, str)
            }
            if isinstance(raw_orig, dict)
            else {}
        )
        raw_orig_ver = snapshot.get("research_original_texts_version")
        research_original_texts_version = (
            raw_orig_ver if type(raw_orig_ver) is int else 1
        )
        raw_orig_vers = snapshot.get("research_original_text_versions")
        research_original_text_versions: dict[str, int] = (
            {
                str(k): v
                for k, v in cast(dict[object, object], raw_orig_vers).items()
                if isinstance(k, str) and type(v) is int
            }
            if isinstance(raw_orig_vers, dict)
            else {}
        )
        return partial(
            self._apply_restore,
            tables,
            files,
            references,
            legacy=snapshot["version"] == 1,
            preferences=preferences,
            artifact_states=artifact_states,
            research_original_texts=research_original_texts,
            research_original_texts_version=research_original_texts_version,
            research_original_text_versions=research_original_text_versions,
            target_restore_token=target_restore_token,
            extra_never_store=tuple(extra_never_store),
            extra_tombstones=tuple(dict(row) for row in extra_tombstones),
            source_tombstone_key=source_tombstone_key,
        )

    def restore_snapshot(
        self,
        snapshot: Mapping[str, object],
        *,
        target_restore_token: str | None = None,
        extra_never_store: Sequence[str] = (),
        extra_tombstones: Sequence[Mapping[str, object]] = (),
        source_tombstone_key: bytes | None = None,
    ) -> dict[str, int | str]:
        """Validate the snapshot, then stage and activate its data."""
        return self.prepare_restore(
            snapshot,
            target_restore_token=target_restore_token,
            extra_never_store=extra_never_store,
            extra_tombstones=extra_tombstones,
            source_tombstone_key=source_tombstone_key,
        )()

    @staticmethod
    def _read_live_privacy_state(
        connection: sqlite3.Connection,
    ) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
        """Read live `never_store` rules and tombstones inside the restore transaction."""
        never_store_rows: list[dict[str, object]] = []
        tombstone_rows: list[dict[str, object]] = []
        if _table_exists(connection, "boundaries"):
            never_store_rows = [
                dict(row)
                for row in connection.execute(
                    "SELECT kind, value, created_at FROM boundaries "
                    "WHERE kind = 'never_store' ORDER BY id"
                )
            ]
        if _table_exists(connection, "tombstones"):
            tombstone_rows = [
                dict(row)
                for row in connection.execute(
                    "SELECT digest, claim_kind, created_at FROM tombstones "
                    "ORDER BY created_at, digest"
                )
            ]
        return never_store_rows, tombstone_rows

    def _effective_tombstone_key(
        self, files: Mapping[str, bytes]
    ) -> tuple[bytes | None, bytes | None]:
        """Return (live_key_bytes, restored_key_bytes) for tombstone key compatibility."""
        key_path = owner_key_directory(self.data_dir) / TOMBSTONE_KEY_FILE
        live_key = key_path.read_bytes() if key_path.is_file() else None
        restored_key = files.get(TOMBSTONE_KEY_FILE) or live_key
        return live_key, restored_key

    def _read_live_tombstone_key(
        self, connection: sqlite3.Connection
    ) -> bytes | None:
        """Read the active generation's tombstone key inside the restore writer transaction."""
        key_path = owner_key_directory(self.data_dir, connection) / TOMBSTONE_KEY_FILE
        return key_path.read_bytes() if key_path.is_file() else None

    @staticmethod
    def _filter_tables_for_never_store(
        tables: Mapping[str, list[dict[str, object]]],
        *,
        live_never_store_rows: Sequence[Mapping[str, object]],
        extra_never_store: Sequence[str],
        preserved_tombstones: Sequence[Mapping[str, object]],
        effective_key: bytes | None,
        files: Mapping[str, bytes] | None = None,
        data_dir: Path | None = None,
        research_original_texts: Mapping[str, str] | None = None,
        research_original_texts_version: int = 1,
        research_original_text_versions: Mapping[str, int] | None = None,
    ) -> tuple[
        dict[str, list[dict[str, object]]],
        set[str],
        int,
        list[tuple[str, Literal["summary", "title", "recap"]]],
        int,
        int,
        dict[str, tuple[str, int]],
    ]:
        """Filter derived snapshot rows matching active `never_store` rules before insert."""
        filtered: dict[str, list[dict[str, object]]] = {
            name: [dict(row) for row in rows] for name, rows in tables.items()
        }
        now = _utc_now()
        preserved_live_rows = 0
        generated_rows = 0
        boundary_rows = filtered["boundaries"]
        existing_pairs = {
            (str(row.get("kind", "")), str(row.get("value", "")))
            for row in boundary_rows
        }
        next_boundary_id = max(
            (int(cast(int, row["id"])) for row in boundary_rows if isinstance(row.get("id"), int)),
            default=0,
        ) + 1
        for src_row in live_never_store_rows:
            val = str(src_row.get("value", "")).strip()
            if val and ("never_store", val) not in existing_pairs:
                boundary_rows.append(
                    {
                        "id": next_boundary_id,
                        "kind": "never_store",
                        "value": val,
                        "created_at": str(src_row.get("created_at") or now),
                    }
                )
                existing_pairs.add(("never_store", val))
                next_boundary_id += 1
                preserved_live_rows += 1
        for raw_val in extra_never_store:
            val = raw_val.strip()
            if val and ("never_store", val) not in existing_pairs:
                boundary_rows.append(
                    {
                        "id": next_boundary_id,
                        "kind": "never_store",
                        "value": val,
                        "created_at": now,
                    }
                )
                existing_pairs.add(("never_store", val))
                next_boundary_id += 1
                preserved_live_rows += 1

        # Preserve deletion tombstones keyed by the same tombstone key.
        tombstone_rows = filtered["tombstones"]
        existing_tombstones = {
            (str(row.get("claim_kind", "")), str(row.get("digest", "")))
            for row in tombstone_rows
        }
        for tomb in preserved_tombstones:
            kind = str(tomb.get("claim_kind", ""))
            digest = str(tomb.get("digest", ""))
            if kind and digest and (kind, digest) not in existing_tombstones:
                tombstone_rows.append(
                    {
                        "digest": digest,
                        "claim_kind": kind,
                        "created_at": str(tomb.get("created_at") or now),
                    }
                )
                existing_tombstones.add((kind, digest))
                preserved_live_rows += 1

        active_patterns = [
            str(row.get("value", "")).strip()
            for row in boundary_rows
            if row.get("kind") == "never_store" and str(row.get("value", "")).strip()
        ]
        if not active_patterns:
            return filtered, set(), 0, [], preserved_live_rows, generated_rows, {}

        def matches_any(text: object) -> bool:
            if not isinstance(text, str) or not text:
                return False
            return any(boundary_matches(pattern, text) for pattern in active_patterns)

        rows_filtered = 0
        nodes_by_id: dict[int, dict[str, object]] = {
            int(cast(int, row["id"])): row
            for row in filtered["nodes"]
            if isinstance(row.get("id"), int)
        }
        matched_node_ids: set[int] = {
            nid for nid, row in nodes_by_id.items() if matches_any(row.get("statement"))
        }
        for row in filtered["node_aliases"]:
            if isinstance(row.get("node_id"), int) and matches_any(row.get("alias")):
                matched_node_ids.add(int(cast(int, row["node_id"])))
        edges_by_id: dict[int, dict[str, object]] = {
            int(cast(int, row["id"])): row
            for row in filtered["edges"]
            if isinstance(row.get("id"), int)
        }
        matched_edge_ids: set[int] = {
            eid for eid, row in edges_by_id.items() if matches_any(row.get("statement"))
        }
        for row in filtered["claim_evidence"]:
            if not matches_any(row.get("quote_text")):
                continue
            cid = row.get("claim_id")
            if isinstance(cid, int):
                if row.get("claim_kind") == "node":
                    matched_node_ids.add(cid)
                elif row.get("claim_kind") == "edge":
                    matched_edge_ids.add(cid)
        for eid, row in edges_by_id.items():
            if row.get("src") in matched_node_ids or row.get("dst") in matched_node_ids:
                matched_edge_ids.add(eid)

        if effective_key is not None:
            for nid in sorted(matched_node_ids):
                node = nodes_by_id.get(nid)
                if node is None:
                    continue
                sig = f"node:{canonical_node_type(str(node.get('type', '')))}:{normalize_statement(str(node.get('statement', '')))}"
                digest = tombstone_digest(effective_key, sig)
                if ("node", digest) not in existing_tombstones:
                    tombstone_rows.append(
                        {
                            "digest": digest,
                            "claim_kind": "node",
                            "created_at": now,
                        }
                    )
                    existing_tombstones.add(("node", digest))
                    generated_rows += 1
            for eid in sorted(matched_edge_ids):
                edge = edges_by_id.get(eid)
                if edge is None:
                    continue
                src_node = (
                    nodes_by_id.get(int(cast(int, edge["src"])))
                    if isinstance(edge.get("src"), int)
                    else None
                )
                dst_node = (
                    nodes_by_id.get(int(cast(int, edge["dst"])))
                    if isinstance(edge.get("dst"), int)
                    else None
                )
                if src_node is None or dst_node is None:
                    continue
                base_sig = edge_base_tombstone_signature(
                    str(edge.get("type", "")),
                    str(src_node.get("type", "")),
                    str(src_node.get("statement", "")),
                    str(dst_node.get("type", "")),
                    str(dst_node.get("statement", "")),
                )
                stmt_sig = f"{base_sig}:{normalize_statement(str(edge.get('statement', '')))}"
                for sig in (stmt_sig, base_sig):
                    digest = tombstone_digest(effective_key, sig)
                    if ("edge", digest) not in existing_tombstones:
                        tombstone_rows.append(
                            {
                                "digest": digest,
                                "claim_kind": "edge",
                                "created_at": now,
                            }
                        )
                        existing_tombstones.add(("edge", digest))
                        generated_rows += 1

        # Filter graph & dependent tables.
        def drop_where(table_name: str, predicate: Callable[[dict[str, object]], bool]) -> None:
            nonlocal rows_filtered
            before = filtered[table_name]
            kept = [row for row in before if not predicate(row)]
            rows_filtered += len(before) - len(kept)
            filtered[table_name] = kept

        if matched_node_ids:
            drop_where("nodes", lambda r: r.get("id") in matched_node_ids)
            drop_where("node_aliases", lambda r: r.get("node_id") in matched_node_ids)
        if matched_edge_ids:
            drop_where("edges", lambda r: r.get("id") in matched_edge_ids)
        if matched_node_ids or matched_edge_ids:
            def matched_claim(r: dict[str, object]) -> bool:
                return (
                    (r.get("claim_kind") == "node" and r.get("claim_id") in matched_node_ids)
                    or (r.get("claim_kind") == "edge" and r.get("claim_id") in matched_edge_ids)
                )

            drop_where("claim_evidence", matched_claim)
            drop_where("lifecycle_events", matched_claim)
            drop_where("pending_insights", matched_claim)
            dropped_insight_ids = {
                str(row.get("id"))
                for row in tables["pending_insights"]
                if matched_claim(row)
            }
            if dropped_insight_ids:
                drop_where(
                    "insight_history",
                    lambda r: str(r.get("insight_id")) in dropped_insight_ids,
                )
            matched_node_strs = {str(nid) for nid in matched_node_ids}
            drop_where(
                "semantic_embeddings",
                lambda r: r.get("entity_kind") == "node"
                and str(r.get("entity_id")) in matched_node_strs,
            )

        drop_where("observation_inbox", lambda r: matches_any(r.get("text")))

        # Filter sessions fields independently (summary, title, recap).
        cleared_summary_sids: set[str] = set()
        suppressed_session_artifacts: list[
            tuple[str, Literal["summary", "title", "recap"]]
        ] = []
        for row in filtered["sessions"]:
            sid = str(row.get("id"))
            if matches_any(row.get("summary")):
                row["summary"] = None
                cleared_summary_sids.add(sid)
                suppressed_session_artifacts.append((sid, "summary"))
            if matches_any(row.get("title")):
                row["title"] = None
                suppressed_session_artifacts.append((sid, "title"))
            if "recap" in row and matches_any(row.get("recap")):
                row["recap"] = None
                suppressed_session_artifacts.append((sid, "recap"))
        if cleared_summary_sids:
            drop_where(
                "semantic_embeddings",
                lambda r: r.get("entity_kind") == "episode"
                and str(r.get("entity_id")) in cleared_summary_sids,
            )

        # Filter research documents, blocks, index, and collect their staged artifact paths.
        from therapy.knowledge.research_ingest import (
            ERASURE_TEXT_VERSION,
            extract_searchable_source_text,
            min_trusted_original_text_version,
            strip_generated_markdown_markup,
        )

        matched_doc_ids: set[int] = set()
        docs_with_blocks: set[int] = {
            int(cast(int, row["doc_id"]))
            for row in filtered["research_blocks"]
            if isinstance(row.get("doc_id"), int)
        }
        html_authoritative_orig: set[int] = set()
        research_root = (
            (data_dir / "research" / "sources").resolve()
            if data_dir is not None
            else None
        )
        for row in filtered["research_documents"]:
            raw_id = row.get("id")
            if not isinstance(raw_id, int):
                continue
            key_id = str(raw_id)
            doc_ver = (
                research_original_text_versions.get(
                    key_id, research_original_texts_version
                )
                if research_original_text_versions
                else research_original_texts_version
            )
            fmt = str(row.get("format") or "").casefold()
            fname = str(row.get("filename") or "").casefold()
            mtype = str(row.get("media_type") or "").casefold()
            is_html = fmt == "html" or fname.endswith((".html", ".htm")) or mtype == "text/html"
            if not is_html:
                continue
            min_ver = min_trusted_original_text_version(
                fmt=fmt, filename=fname, media_type=mtype
            )
            has_current_cache = (
                research_original_texts is not None
                and key_id in research_original_texts
                and doc_ver >= min_ver
            )
            artifact_path = row.get("artifact_path")
            has_bytes = False
            if isinstance(artifact_path, str):
                if files and artifact_path in files:
                    has_bytes = True
                elif data_dir is not None and research_root is not None:
                    staged_path = (data_dir / artifact_path).resolve()
                    has_bytes = (
                        staged_path.is_relative_to(research_root)
                        and staged_path.is_file()
                    )
            # For HTML documents with a current original-text cache or artifact
            # bytes, the HTML visible-text extractor is authoritative for all
            # unedited content; generated blocks from earlier extractor versions
            # (e.g. v3 joined summary/body or v5 <template>/<noscript>) are ignored
            # even after an export/restore round trip, while owner-edited blocks
            # always remain authoritative.
            if has_current_cache or has_bytes:
                html_authoritative_orig.add(raw_id)
        doc_text_cols = (
            "source_title",
            "source_ref",
            "filename",
            "extracted_markdown",
        )
        for row in filtered["research_documents"]:
            raw_id = row.get("id")
            if not isinstance(raw_id, int):
                continue
            for col in doc_text_cols:
                if col == "extracted_markdown" and (
                    raw_id in docs_with_blocks or raw_id in html_authoritative_orig
                ):
                    continue
                raw_col = row.get(col)
                if not isinstance(raw_col, str) or not raw_col:
                    continue
                candidate = (
                    strip_generated_markdown_markup(raw_col)
                    if col == "extracted_markdown"
                    else raw_col
                )
                if matches_any(candidate):
                    matched_doc_ids.add(raw_id)
                    break
        for row in filtered["research_blocks"]:
            blk_doc_id = row.get("doc_id")
            if not isinstance(blk_doc_id, int):
                continue
            if blk_doc_id in html_authoritative_orig:
                is_owner_edit = (
                    row.get("extraction_method") == "owner_edit"
                    or bool(row.get("edited_at"))
                )
                if not is_owner_edit:
                    continue
                # Owner corrections edit only block text, not inherited generated headings.
                if matches_any(row.get("text")):
                    matched_doc_ids.add(blk_doc_id)
                continue
            if matches_any(row.get("text")) or matches_any(row.get("heading")):
                matched_doc_ids.add(blk_doc_id)
        extracted_original_texts: dict[str, tuple[str, int]] = {}
        if active_patterns and (files or data_dir is not None or research_original_texts):
            for row in filtered["research_documents"]:
                doc_id = row.get("id")
                artifact_path = row.get("artifact_path")
                if not isinstance(doc_id, int) or doc_id in matched_doc_ids:
                    continue
                key_id = str(doc_id)
                cached_orig = (
                    research_original_texts.get(key_id)
                    if research_original_texts
                    else None
                )
                doc_ver = (
                    research_original_text_versions.get(
                        key_id, research_original_texts_version
                    )
                    if research_original_text_versions
                    else research_original_texts_version
                )
                min_ver = min_trusted_original_text_version(
                    fmt=str(row.get("format") or ""),
                    filename=str(row.get("filename") or ""),
                    media_type=str(row.get("media_type") or ""),
                )
                cache_is_current = doc_ver >= min_ver
                if cached_orig is not None and cache_is_current:
                    if matches_any(cached_orig):
                        matched_doc_ids.add(doc_id)
                    continue
                if not isinstance(artifact_path, str):
                    if cached_orig is not None and matches_any(cached_orig):
                        matched_doc_ids.add(doc_id)
                    continue
                raw_bytes: bytes | None = None
                if files and artifact_path in files:
                    raw_bytes = files[artifact_path]
                elif data_dir is not None and research_root is not None:
                    staged_path = (data_dir / artifact_path).resolve()
                    if staged_path.is_relative_to(research_root) and staged_path.is_file():
                        try:
                            raw_bytes = staged_path.read_bytes()
                        except OSError:
                            raw_bytes = None
                if raw_bytes is None:
                    if cached_orig is not None and matches_any(cached_orig):
                        matched_doc_ids.add(doc_id)
                    continue
                # Fail closed during restore if an active never_store rule
                # cannot evaluate a preserved source artifact (for example when
                # OCR data is unavailable for an older backup lacking current cached text).
                searchable = extract_searchable_source_text(
                    raw_bytes,
                    str(row.get("filename") or artifact_path),
                    str(row.get("media_type") or "") or None,
                    raise_on_error=True,
                )
                if searchable or _is_html_document(row):
                    extracted_original_texts[key_id] = (
                        searchable,
                        ERASURE_TEXT_VERSION,
                    )
                # Once fresh format-aware extraction succeeds from the preserved
                # bytes, treat it as authoritative rather than ORing with a stale
                # pre-current cached positive (e.g. R15 v3 HTML "Car"+"pet" -> "Carpet").
                if searchable and matches_any(searchable):
                    matched_doc_ids.add(doc_id)
        dropped_artifact_paths: set[str] = set()
        if matched_doc_ids:
            for row in filtered["research_documents"]:
                if row.get("id") in matched_doc_ids and isinstance(row.get("artifact_path"), str):
                    dropped_artifact_paths.add(str(row["artifact_path"]))
            drop_where("research_documents", lambda r: r.get("id") in matched_doc_ids)
            drop_where("research_blocks", lambda r: r.get("doc_id") in matched_doc_ids)
            drop_where("research_index", lambda r: r.get("doc_id") in matched_doc_ids)

        return (
            filtered,
            dropped_artifact_paths,
            rows_filtered,
            suppressed_session_artifacts,
            preserved_live_rows,
            generated_rows,
            extracted_original_texts,
        )

    def _apply_restore(
        self,
        tables: dict[str, list[dict[str, object]]],
        files: dict[str, bytes],
        references: list[tuple[str, dict[str, object]]],
        *,
        legacy: bool,
        preferences: Mapping[str, str | float] | None = None,
        artifact_states: Sequence[Mapping[str, object]] = (),
        research_original_texts: Mapping[str, str] | None = None,
        research_original_texts_version: int = 1,
        research_original_text_versions: Mapping[str, int] | None = None,
        target_restore_token: str | None = None,
        extra_never_store: tuple[str, ...] = (),
        extra_tombstones: tuple[dict[str, object], ...] = (),
        source_tombstone_key: bytes | None = None,
    ) -> dict[str, int | str]:
        from therapy.database import release_same_thread_handoff

        release_same_thread_handoff()
        self._check_restore_private_paths()
        token = uuid4().hex if target_restore_token is None else target_restore_token
        if len(token) != 32 or any(character not in "0123456789abcdef" for character in token):
            raise ValueError("Invalid target restore token")
        operation: LifecycleOperation | None = None
        if target_restore_token is not None or lifecycle_enabled():
            source = self.store.transcript_generation()
            if token == source or (self.data_dir / ".owner-keys" / token).exists():
                raise ValueError("Restore target token has already been used")
            if lifecycle_enabled():
                operation = self._restore_intent(tables, source, token)
                begin_operation(operation)
        staged: list[Path] = []
        copied_key_files: list[Path] = []
        staging_root = self.data_dir / ".owner-keys" / token
        activation_started = False
        committed = False
        primary_error: BaseException | None = None
        try:
            with _sovereignty_stage("restore", "stage_files"):
                self._stage_restore_files(files, references, staging_root, staged)
            # Sample pre-lock key (also keeps interleaving hooks observable), then
            # re-read the authoritative active generation's key inside BEGIN IMMEDIATE.
            self._effective_tombstone_key(files)
            dropped_artifact_paths: set[str] = set()
            superseded_artifact_paths: set[str] = set()
            rows_filtered = 0
            preserved_live_rows = 0
            generated_rows = 0
            generated_artifact_state_rows = 0
            artifact_states_restored = 0
            retained_tables: dict[str, list[dict[str, object]]] = tables
            with self._connect() as connection, connection:
                connection.execute("PRAGMA synchronous=FULL")
                connection.execute("PRAGMA secure_delete=ON")
                connection.execute("BEGIN IMMEDIATE")
                connection.execute("PRAGMA defer_foreign_keys=ON")
                live_never_store, live_tombstones = self._read_live_privacy_state(
                    connection
                )
                live_key = self._read_live_tombstone_key(connection)
                if TOMBSTONE_KEY_FILE in files:
                    effective_key: bytes | None = files[TOMBSTONE_KEY_FILE]
                elif source_tombstone_key is not None:
                    effective_key = source_tombstone_key
                else:
                    effective_key = live_key
                preserved_tombstones: list[Mapping[str, object]] = []
                if effective_key is not None and live_key == effective_key:
                    preserved_tombstones.extend(live_tombstones)
                if effective_key is not None and source_tombstone_key == effective_key:
                    preserved_tombstones.extend(extra_tombstones)
                (
                    retained_tables,
                    dropped_artifact_paths,
                    rows_filtered,
                    suppressed_session_artifacts,
                    preserved_live_rows,
                    generated_rows,
                    extracted_original_texts,
                ) = self._filter_tables_for_never_store(
                    tables,
                    live_never_store_rows=live_never_store,
                    extra_never_store=extra_never_store,
                    preserved_tombstones=preserved_tombstones,
                    effective_key=effective_key,
                    files=files,
                    data_dir=self.data_dir,
                    research_original_texts=research_original_texts,
                    research_original_texts_version=research_original_texts_version,
                    research_original_text_versions=research_original_text_versions,
                )
                # R2 #9 / R3 #8: if the archive omitted tombstone.key and we have an
                # effective key (source key for chosen-file recovery or live key for
                # ordinary restore), stage that exact key into staging_root BEFORE
                # activating owner_restore_generation, without counting it as an archive file.
                if (
                    TOMBSTONE_KEY_FILE not in files
                    and effective_key is not None
                    and not (staging_root / TOMBSTONE_KEY_FILE).exists()
                ):
                    _write_restore_file(
                        staging_root / TOMBSTONE_KEY_FILE,
                        effective_key,
                        copied_key_files,
                    )
                    key_dir_fd = os.open(staging_root, os.O_RDONLY)
                    try:
                        os.fsync(key_dir_fd)
                    finally:
                        os.close(key_dir_fd)
                artifacts_query = "SELECT artifact_path FROM research_documents WHERE artifact_path IS NOT NULL"
                superseded_artifact_paths = {str(row[0]) for row in connection.execute(artifacts_query)}
                with _sovereignty_stage("restore", "database_clear"):
                    had_reading_table = emotion_readings_exist(connection)
                    if had_reading_table:
                        connection.execute(f"DELETE FROM {EMOTION_READINGS}")
                    if _table_exists(connection, "session_artifact_state"):
                        connection.execute("DELETE FROM session_artifact_state")
                    for table in reversed(TABLES):
                        connection.execute(f"DELETE FROM {table}")
                self._insert_snapshot_rows(connection, retained_tables)
                # The replaced generation's originals: erasing or deleting the restored copy must
                # leave none of them behind.
                superseded_artifact_paths -= {str(row[0]) for row in connection.execute(artifacts_query)}
                if _table_exists(connection, "research_original_text"):
                    connection.execute("DELETE FROM research_original_text")
                producer_versions: dict[int, int] = {}
                if retained_tables.get("research_documents"):
                    from therapy.knowledge.research_ingest import (
                        ERASURE_TEXT_VERSION,
                        extract_searchable_source_text,
                    )

                    merged_orig: dict[str, tuple[str, int]] = {}
                    if research_original_texts:
                        for key_id, text_val in research_original_texts.items():
                            ver_val = (
                                research_original_text_versions.get(
                                    key_id, research_original_texts_version
                                )
                                if research_original_text_versions
                                else research_original_texts_version
                            )
                            merged_orig[key_id] = (text_val, ver_val)
                    for doc_row in retained_tables["research_documents"]:
                        raw_doc_id = doc_row.get("id")
                        if not isinstance(raw_doc_id, int):
                            continue
                        if not (
                            str(doc_row.get("format") or "").casefold() == "html"
                            or str(doc_row.get("filename") or "").casefold().endswith((".html", ".htm"))
                            or str(doc_row.get("media_type") or "").casefold() == "text/html"
                        ):
                            continue
                        incoming = doc_row.get("blocks_extractor_version")
                        if not isinstance(incoming, int):
                            incoming = (research_original_text_versions or {}).get(
                                str(raw_doc_id), research_original_texts_version
                            )
                            connection.execute(
                                "UPDATE research_documents SET blocks_extractor_version = ? WHERE id = ?",
                                (incoming, raw_doc_id),
                            )
                        producer_versions[raw_doc_id] = incoming
                    merged_orig.update(extracted_original_texts)
                    # For retained documents from legacy backups restored with
                    # no active never_store rules, also populate current-version
                    # original text when extraction is available so later offline
                    # privacy rules can evaluate them without needing OCR again.
                    research_root = (self.data_dir / "research" / "sources").resolve()
                    for doc_row in retained_tables["research_documents"]:
                        raw_doc_id = doc_row.get("id")
                        if not isinstance(raw_doc_id, int):
                            continue
                        key_id = str(raw_doc_id)
                        existing = merged_orig.get(key_id)
                        if existing is not None and existing[1] >= ERASURE_TEXT_VERSION:
                            continue
                        rel_art = doc_row.get("artifact_path")
                        if not isinstance(rel_art, str) or not rel_art:
                            continue
                        art_bytes: bytes | None = files.get(rel_art)
                        if art_bytes is None:
                            staged_art = (self.data_dir / rel_art).resolve()
                            if staged_art.is_relative_to(research_root) and staged_art.is_file():
                                try:
                                    art_bytes = staged_art.read_bytes()
                                except OSError:
                                    art_bytes = None
                        if art_bytes is None:
                            continue
                        try:
                            refreshed = extract_searchable_source_text(
                                art_bytes,
                                str(doc_row.get("filename") or rel_art),
                                str(doc_row.get("media_type") or "") or None,
                                raise_on_error=True,
                            )
                        except Exception:
                            continue
                        if refreshed or _is_html_document(doc_row):
                            merged_orig[key_id] = (
                                refreshed,
                                ERASURE_TEXT_VERSION,
                            )
                    if merged_orig:
                        connection.execute(
                            "CREATE TABLE IF NOT EXISTS research_original_text ("
                            "doc_id INTEGER PRIMARY KEY "
                            "REFERENCES research_documents(id) ON DELETE CASCADE, "
                            "text TEXT NOT NULL, "
                            "extractor_version INTEGER NOT NULL DEFAULT 1)"
                        )
                        orig_cols_r = {
                            str(r["name"])
                            for r in connection.execute(
                                "PRAGMA table_info(research_original_text)"
                            )
                        }
                        if "extractor_version" not in orig_cols_r:
                            connection.execute(
                                "ALTER TABLE research_original_text "
                                "ADD COLUMN extractor_version INTEGER NOT NULL DEFAULT 1"
                            )
                        for doc_row in retained_tables["research_documents"]:
                            raw_doc_id = doc_row.get("id")
                            if not isinstance(raw_doc_id, int):
                                continue
                            entry = merged_orig.get(str(raw_doc_id))
                            if entry is not None:
                                connection.execute(
                                    "INSERT OR REPLACE INTO research_original_text "
                                    "(doc_id, text, extractor_version) VALUES (?, ?, ?)",
                                    (raw_doc_id, entry[0], entry[1]),
                                )
                if artifact_states or suppressed_session_artifacts:
                    from therapy.memory.store import (
                        ensure_session_artifact_state_table,
                        record_session_artifact_state_tx,
                    )

                    retained_session_ids = {
                        str(row["id"]) for row in retained_tables["sessions"]
                    }
                    suppressed_keys = set(suppressed_session_artifacts)
                    if artifact_states:
                        ensure_session_artifact_state_table(connection)
                        for item in artifact_states:
                            sid = str(item["session_id"])
                            art_name = str(item["artifact"])
                            if sid not in retained_session_ids:
                                continue
                            if (sid, art_name) in suppressed_keys:
                                # Superseded by a generated suppression row below.
                                continue
                            connection.execute(
                                """
                                INSERT INTO session_artifact_state (
                                    session_id, artifact, status, attempts,
                                    extractor_version, updated_at
                                ) VALUES (?, ?, ?, ?, ?, ?)
                                ON CONFLICT(session_id, artifact) DO UPDATE SET
                                    status = excluded.status,
                                    attempts = excluded.attempts,
                                    extractor_version = excluded.extractor_version,
                                    updated_at = excluded.updated_at
                                """,
                                (
                                    sid,
                                    art_name,
                                    str(item["status"]),
                                    int(cast(int, item["attempts"])),
                                    str(item["extractor_version"]),
                                    str(item["updated_at"]),
                                ),
                            )
                            artifact_states_restored += 1
                    for sid, artifact_col in sorted(suppressed_keys):
                        record_session_artifact_state_tx(
                            connection, sid, artifact_col, "suppressed"
                        )
                        generated_artifact_state_rows += 1
                if dropped_artifact_paths or superseded_artifact_paths:
                    connection.execute(
                        "CREATE TABLE IF NOT EXISTS pending_research_unlinks ("
                        "path TEXT PRIMARY KEY, created_at TEXT NOT NULL)"
                    )
                    now_unlink = _utc_now()
                    for rel_path in sorted(dropped_artifact_paths | superseded_artifact_paths):
                        connection.execute(
                            "INSERT OR IGNORE INTO pending_research_unlinks (path, created_at) "
                            "VALUES (?, ?)",
                            (rel_path, now_unlink),
                        )
                connection.execute(
                    "CREATE TABLE IF NOT EXISTS owner_restore_generation "
                    "(id INTEGER PRIMARY KEY CHECK(id = 1), token TEXT NOT NULL)"
                )
                connection.execute(
                    "INSERT INTO owner_restore_generation (id, token) VALUES (1, ?) "
                    "ON CONFLICT(id) DO UPDATE SET token = excluded.token",
                    (token,),
                )
                # On this connection, never through MemoryStore: a staged
                # database may not have the table, and the restore is one commit.
                connection.execute(
                    "CREATE TABLE IF NOT EXISTS account_preferences "
                    "(key TEXT PRIMARY KEY, value TEXT NOT NULL, updated_at TEXT NOT NULL)"
                )
                connection.execute("DELETE FROM account_preferences")
                if preferences:
                    now = _utc_now()
                    connection.executemany(
                        "INSERT INTO account_preferences (key, value, updated_at) VALUES (?, ?, ?)",
                        [(key, str(value), now) for key, value in preferences.items()],
                    )
                needs_checkpoint = had_reading_table or EMOTION_READINGS in retained_tables
                if _table_exists(connection, PENDING_SER_DELETES):
                    connection.execute(f"DELETE FROM {PENDING_SER_DELETES}")
                if _table_exists(connection, _PENDING_RESTORE):
                    connection.execute(f"DELETE FROM {_PENDING_RESTORE}")
                if needs_checkpoint:
                    connection.execute(
                        f"CREATE TABLE IF NOT EXISTS {_PENDING_RESTORE} "
                        "(id INTEGER PRIMARY KEY CHECK(id = 1), token TEXT NOT NULL, result TEXT)"
                    )
                    connection.execute(
                        f"INSERT INTO {_PENDING_RESTORE} (id, token) VALUES (1, ?)", (token,)
                    )
                with _sovereignty_stage("restore", "activate"):
                    # If SQLite reports an I/O error during commit, leave the
                    # staged files available for either recovery outcome.
                    activation_started = True
                    connection.commit()
                    committed = True
            files_filtered = 0
            if dropped_artifact_paths or superseded_artifact_paths:
                research_root = (self.data_dir / "research" / "sources").resolve()
                completed_unlinks: list[str] = []
                try:
                    for rel_path in sorted(dropped_artifact_paths | superseded_artifact_paths):
                        target = (self.data_dir / rel_path).resolve()
                        if target.is_relative_to(research_root) and target.exists():
                            target.unlink(missing_ok=True)
                            if rel_path in dropped_artifact_paths:
                                files_filtered += 1
                            if target.parent != research_root and target.parent.name.startswith(".restore-"):
                                with suppress(OSError):
                                    target.parent.rmdir()
                        completed_unlinks.append(rel_path)
                finally:
                    if completed_unlinks:
                        with self._connect() as connection:
                            if _table_exists(connection, "pending_research_unlinks"):
                                with connection:
                                    connection.executemany(
                                        "DELETE FROM pending_research_unlinks WHERE path = ?",
                                        [(rel,) for rel in completed_unlinks],
                                    )
            with _sovereignty_stage("restore", "refresh_keys"):
                self._refresh_keys()
            from therapy.knowledge.research import refresh_stale_html_documents

            with self._connect() as post_conn:
                try:
                    refresh_stale_html_documents(
                        post_conn,
                        self.data_dir,
                        producer_versions=producer_versions,
                    )
                except (OSError, sqlite3.Error):
                    pass
            if operation is not None:
                complete_operation(operation)
            retained_table_rows = max(
                0,
                sum(len(rows) for rows in retained_tables.values())
                - preserved_live_rows
                - generated_rows,
            )
            total_generated = generated_rows + generated_artifact_state_rows
            restored: dict[str, int | str] = {
                "rows_restored": retained_table_rows + artifact_states_restored,
                "files_restored": max(0, len(staged) - files_filtered),
            }
            if preserved_live_rows:
                restored["rows_preserved"] = preserved_live_rows
            if total_generated:
                restored["rows_generated"] = total_generated
            if rows_filtered:
                restored["rows_filtered"] = rows_filtered
            if files_filtered:
                restored["files_filtered"] = files_filtered
            if legacy:
                restored["archive_notice"] = "Version 1 archives omit accepted recordings and their bindings."
            if needs_checkpoint:
                with self._connect() as connection, connection:
                    connection.execute(
                        f"UPDATE {_PENDING_RESTORE} SET result = ? WHERE token = ?",
                        (json.dumps(restored), token),
                    )
                with _sovereignty_stage("restore", "wal_checkpoint"):
                    self._finish_restore_checkpoint(token, restored)
            return restored
        except BaseException as exc:
            primary_error = exc
            if committed and not isinstance(exc, DataPartialRestore):
                raise RestoreCommittedError("The archive committed before postcommit work failed") from exc
            if not activation_started:
                from therapy.observability.telemetry import record_metric

                for outcome in ("attempted", "succeeded"):
                    record_metric("therapy_sovereignty_rollbacks_total", 1, {"outcome": outcome})
            raise
        finally:
            if not activation_started:
                try:
                    with _sovereignty_stage("restore", "cleanup_staged_files"):
                        for path in (*staged, *copied_key_files):
                            path.unlink(missing_ok=True)
                        if staging_root.exists():
                            confined_data_path(staging_root)
                            shutil.rmtree(staging_root)
                except Exception as cleanup:
                    if primary_error is None:
                        raise
                    primary_error.add_note(f"Restore staging cleanup failed: {type(cleanup).__name__}")

    def _restore_intent(
        self,
        tables: dict[str, list[dict[str, object]]],
        source: str,
        target: str,
    ) -> LifecycleOperation:
        turn_ids = [row.get("id") for row in tables["turns"]]
        voice_ids = [row.get("client_turn_id") for row in tables["voice_intake"]]
        # These IDs must be explicit so the intent records the same boundary
        # that SQLite installs, including when the process dies after commit.
        if any(type(turn_id) is not int for turn_id in turn_ids):
            raise ValueError("Restore archive needs explicit turn IDs")
        if any(not isinstance(voice_id, str) for voice_id in voice_ids):
            raise ValueError("Restore archive needs explicit voice intake IDs")
        return LifecycleOperation(
            target,
            "transcript_restore",
            account_for_root(self.data_dir),
            source_restore_token=source,
            target_restore_token=target,
            imported_max_turn_id=max(cast(list[int], turn_ids), default=0),
            imported_voice_ids=frozenset(cast(list[str], voice_ids)),
        )

    def _stage_restore_files(
        self,
        payloads: Mapping[str, bytes],
        references: list[tuple[str, dict[str, object]]],
        key_root: Path,
        staged: list[Path],
    ) -> None:
        confined_data_path(key_root)
        key_root.mkdir(mode=0o700, parents=True)
        staged_paths: dict[str, Path] = {}
        for relative, row in references:
            destination = staged_paths.get(relative)
            if destination is None:
                root = (
                    Path("audio") / str(row["session_id"])
                    if relative.startswith("audio/")
                    else Path("research/sources")
                )
                if root.is_absolute() or ".." in root.parts or root.parts[0] not in {"audio", "research"}:
                    raise _SnapshotRejection("file", "snapshot contains invalid media ownership")
                destination = self.data_dir / root / f".restore-{key_root.name}" / (
                    uuid4().hex + Path(relative).suffix
                )
                if destination.resolve() != self.data_dir.resolve() / destination.relative_to(self.data_dir):
                    raise _SnapshotRejection("file", "restore media resolves through a symbolic link")
                _write_restore_file(destination, payloads[relative], staged)
                staged_paths[relative] = destination
            column = "audio_path" if relative.startswith("audio/") else "artifact_path"
            row[column] = destination.relative_to(self.data_dir).as_posix()
        for name in _PRIVATE_FILES:
            payload = payloads.get(name)
            if payload is not None:
                _write_restore_file(key_root / name, payload, staged)
        directories = {key_root, key_root.parent, self.data_dir}
        for path in staged:
            for ancestor in path.parents:
                directories.add(ancestor)
                if ancestor == self.data_dir:
                    break
        for directory in sorted(directories, key=lambda path: len(path.parts), reverse=True):
            descriptor = os.open(directory, os.O_RDONLY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)

    @staticmethod
    def _insert_snapshot_rows(
        connection: sqlite3.Connection, tables: Mapping[str, list[dict[str, object]]]
    ) -> None:
        for table in TABLES:
            with _sovereignty_stage("restore", f"table_{table}"):
                try:
                    for row in tables[table]:
                        if not row:
                            continue
                        names = tuple(row)
                        placeholders = ",".join("?" for _ in names)
                        connection.execute(
                            f"INSERT INTO {table} ({','.join(names)}) VALUES ({placeholders})",
                            tuple(row[name] for name in names),
                        )
                except sqlite3.IntegrityError as exc:
                    raise _SnapshotRejection(
                        "table", "snapshot table rows violate database constraints"
                    ) from exc
        if EMOTION_READINGS in tables:
            _insert_emotion_readings(connection, tables[EMOTION_READINGS])
        invalid_ownership = connection.execute(
            """
            WITH ownership(question_id, reply_id) AS (
                SELECT answers_turn_id, id FROM turns WHERE answers_turn_id IS NOT NULL
                UNION ALL SELECT id, covered_by_reply FROM turns WHERE covered_by_reply IS NOT NULL
                UNION ALL SELECT id, reconnect_failure_turn FROM turns
                    WHERE reconnect_failure_turn IS NOT NULL
            )
            SELECT 1
            FROM ownership
            JOIN turns AS question ON question.id = ownership.question_id
            JOIN turns AS reply ON reply.id = ownership.reply_id
            WHERE question.role != 'user' OR reply.role != 'assistant'
               OR question.session_id != reply.session_id
               OR question.reconnect_history_settled != 0
            UNION ALL
            SELECT 1 FROM ownership GROUP BY question_id HAVING COUNT(*) > 1
            LIMIT 1
            """
        ).fetchone()
        if invalid_ownership is not None:
            raise _SnapshotRejection("table", "snapshot contains invalid answer ownership")
        bad_outbox = connection.execute(
            """SELECT 1 FROM answer_display_outbox AS event
            JOIN turns AS answer ON answer.id = event.answer_id
            WHERE answer.role != 'assistant' OR answer.session_id != event.session_id
            LIMIT 1"""
        ).fetchone()
        if bad_outbox is not None:
            raise _SnapshotRejection("table", "snapshot outbox has an invalid answer")
        for table in ("voice_intake", "voice_reply_publication"):
            invalid_link = connection.execute(
                f"""
                SELECT 1 FROM {table} AS binding
                JOIN turns AS answer ON answer.id = binding.assistant_turn_id
                WHERE answer.role != 'assistant' OR answer.session_id != binding.session_id
                LIMIT 1
                """
            ).fetchone()
            if invalid_link is not None:
                raise _SnapshotRejection("table", "snapshot voice binding has an invalid answer")
        if connection.execute("PRAGMA foreign_key_check").fetchone() is not None:
            raise _SnapshotRejection("table", "snapshot table rows violate database constraints")

    def _check_restore_private_paths(self) -> None:
        for name in ("audio", "research", ".owner-keys", *_PRIVATE_FILES):
            confined_data_path(self.data_dir / name)

    def _remove_private_files(self) -> None:
        shutil.rmtree(self.data_dir / "audio", ignore_errors=True)
        shutil.rmtree(self.data_dir / "research", ignore_errors=True)
        for filename in _PRIVATE_FILES:
            (self.data_dir / filename).unlink(missing_ok=True)

    def _refresh_keys(self) -> None:
        self.model.reload_tombstone_key()
        # Drop thread-local views cached before the restore transaction.
        self.model.invalidate_connections()
        self.store.invalidate_connections()

    def _delete_private_files_and_backups(self) -> None:
        """Remove non-database private artifacts and migration backups."""
        self._remove_private_files()
        shutil.rmtree(self.data_dir / ".owner-keys", ignore_errors=True)
        with self._connect() as connection, connection:
            connection.execute("DROP TABLE IF EXISTS owner_restore_generation")
            connection.execute("DROP TABLE IF EXISTS owner_memory_revision")
            connection.execute(f"DROP TABLE IF EXISTS {_PENDING_RESTORE}")
        # An explicit owner erase includes the database retained for rollback.
        for suffix in ("", "-wal", "-shm", "-journal"):
            (self.data_dir / f"{LEGACY_DATABASE_NAME}{suffix}").unlink(missing_ok=True)
        for backup in self.data_dir.glob("therapy*.db*.bak"):
            backup.unlink(missing_ok=True)

    def _purge_journal(self) -> None:
        """Erase this root's account's rows from the deployment's interaction journal."""
        from therapy.accounts.catalog import root_account
        from therapy.observability.capture import capture_store
        from therapy.observability.config import ObservabilityConfig
        from therapy.observability.journal import JournalPartialErase, JournalStore

        account = root_account(self.data_dir)
        try:
            running = capture_store()
            if running is not None:
                running.purge_account(account)
                return
            path = ObservabilityConfig.from_env().journal_path
            if not path.exists():
                return
            journal = JournalStore(path)
            try:
                journal.purge_account(account)
            finally:
                journal.close()
        except JournalPartialErase as exc:
            raise DataPartialErase(str(exc)) from exc

    def finish_session_delete(self, session_id: str, token: str) -> tuple[bool, str | None]:
        self._checkpoint_wal()
        return self.store.complete_session_delete(session_id, token)

    def finish_restore(self, token: str) -> dict[str, int | str]:
        """Finish only the WAL checkpoint of the restore that committed as `token`."""
        with self._connect() as connection, connection:
            connection.execute("BEGIN")
            pending = (
                connection.execute(f"SELECT token, result FROM {_PENDING_RESTORE}").fetchone()
                if _table_exists(connection, _PENDING_RESTORE)
                else None
            )
            generation = (
                connection.execute("SELECT token FROM owner_restore_generation").fetchone()
                if _table_exists(connection, "owner_restore_generation")
                else None
            )
        if pending is None or pending[0] != token or generation is None or generation[0] != token:
            raise DataOperationSuperseded("a later restore or erase replaced this restore")
        restored = cast(dict[str, int | str], json.loads(pending[1] or "{}"))
        if not self._finish_restore_checkpoint(token, restored):
            raise DataOperationSuperseded("a later restore or erase replaced this restore")
        return restored

    def _finish_restore_checkpoint(self, token: str, restored: dict[str, int | str]) -> bool:
        try:
            self._checkpoint_wal()
        except DataPartialErase as exc:
            raise DataPartialRestore(restored, token) from exc
        with self._connect() as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            if not _table_exists(connection, _PENDING_RESTORE):
                return False
            return connection.execute(
                f"DELETE FROM {_PENDING_RESTORE} WHERE token = ?", (token,)
            ).rowcount > 0

    def _checkpoint_wal(self) -> None:
        """Truncate the product database WAL after destructive erasure.

        A reader's open transaction keeps the checkpoint from finishing; after a
        bounded wait the erase is partial, never reported as done.
        """
        with self._connect() as connection:
            connection.execute(f"PRAGMA busy_timeout={_ERASE_CHECKPOINT_WAIT_MS}")
            for attempt in range(_ERASE_CHECKPOINT_TRIES):
                try:
                    busy, _, _ = connection.execute(
                        "PRAGMA wal_checkpoint(TRUNCATE)"
                    ).fetchone()
                except sqlite3.OperationalError as exc:
                    raise DataPartialErase("the WAL checkpoint could not run") from exc
                if not busy:
                    return
                time.sleep(0.05 * (attempt + 1))
        raise DataPartialErase("the WAL checkpoint did not finish")

    def _vacuum(self) -> None:
        """Rewrite the product database after destructive erasure."""
        with self._connect() as connection:
            try:
                connection.execute("VACUUM")
            except sqlite3.OperationalError as exc:
                raise DataPartialErase("the database could not be rewritten") from exc

    def delete_all(self) -> Literal["directory", "symlink"] | None:
        """Erase owner data and report what was removed at exports/."""
        from therapy.accounts.scope import auth_required

        exports = self.data_dir / EXPORTS_DIR
        if exports.is_dir() and not exports.is_symlink():
            exports_root = confined_data_path(exports).resolve()
            for live in live_storage_paths(self.data_dir):
                if live.resolve().is_relative_to(exports_root):
                    raise DataVolumeRefused(f"Cannot remove {exports}/ containing live storage {live}")

        removed_exports: Literal["directory", "symlink"] | None = None

        def delete_private_files_backups_and_exports() -> None:
            nonlocal removed_exports
            self._delete_private_files_and_backups()
            if exports.is_symlink():
                exports.unlink()
                removed_exports = "symlink"
            elif exports.is_dir():
                confined_data_path(exports)
                shutil.rmtree(exports)
                removed_exports = "directory"

        operation: LifecycleOperation | None = None
        if lifecycle_enabled():
            operation = LifecycleOperation(
                uuid4().hex, "owner_wipe", account_for_root(self.data_dir)
            )
            begin_operation(operation)

        stages = (
            ("proactivity", self.proactivity.delete_all),
            ("research", self.research.delete_all),
            ("model", self.model.delete_all),
            ("sessions_audio", self.store.delete_all),
            *((("journal", self._purge_journal),) if auth_required() else ()),
            ("private_files_backups", delete_private_files_backups_and_exports),
            ("vacuum", self._vacuum),
            ("wal_checkpoint", self._checkpoint_wal),
        )
        succeeded = 0
        partial: DataPartialErase | None = None
        for stage, action in stages:
            try:
                with _sovereignty_stage("delete", stage):
                    action()
            except DataPartialErase as exc:
                # The rows are gone; rewrite the rest before reporting it.
                partial = partial or exc
                continue
            except Exception as exc:
                if succeeded or partial:
                    _emit_delete_partial(exc)
                raise
            succeeded += 1
        if partial is not None:
            _emit_delete_partial(partial)
            raise partial
        if operation is not None:
            complete_operation(operation)
        return removed_exports


def _emit_delete_partial(exc: Exception) -> None:
    from therapy.observability.logging import emit_event

    emit_event(
        "sovereignty.delete_partial",
        severity=logging.CRITICAL,
        component="sovereignty",
        operation="delete",
        outcome="partial",
        error_type=type(exc).__name__,
    )


__all__ = [
    "DataPartialErase",
    "DataOperationSuperseded",
    "DataPartialRestore",
    "DataSovereignty",
    "EXPORT_FORMAT",
    "EXPORT_VERSION",
    "MAX_RESTORE_BYTES",
]
