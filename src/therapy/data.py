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
from collections import Counter
from collections.abc import Callable, Collection, Generator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from functools import partial
from io import BytesIO
from os import environ
from pathlib import Path
from typing import Final, Literal, cast
from uuid import uuid4

from therapy.control_format import ControlFormatBusy, check_compatibility
from therapy.database import (
    LEGACY_DATABASE_NAME,
    open_database_path,
    owner_key_directory,
    sqlite_contention,
    sqlite_time_limit,
    sqlite_timeout,
)
from therapy.dialogue.outreach import ProactivityService
from therapy.dialogue.styles import (
    CONVERSATION_STYLES,
    resolve_conversation_style,
)
from therapy.extensions import LifecycleOperation
from therapy.knowledge.research import ResearchKB
from therapy.knowledge.schema import (
    MAX_QUOTE_CHARS,
    SCHEMA_VERSION,
    TOMBSTONE_KEY_FILE,
    migrate_database,
)
from therapy.knowledge.user_model import UserModel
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
    OBSERVATION_SEAL_VERSION,
    PENDING_SER_DELETES,
    PURGE_UNRESOLVED,
    PurgeEvent,
    applicable_purge_digests,
    authoritative_tombstone_key_fingerprint,
    emotion_parent_words,
    emotion_readings_exist,
    ensure_observation_sources,
    matches_purge_digest,
    observation_seal_current,
    observation_write,
    parse_purge_timestamp,
    privacy_history_exists,
    purge_observation_state,
    record_tombstone_key_identity,
    stamp_observation_seal,
    tombstone_key_fingerprint,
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
#: Bound on the ids one SQLite statement binds, under every build's variable limit.
_ID_CHUNK: Final = 500
_ERASE_CHECKPOINT_TRIES: Final = 5
_ERASE_CHECKPOINT_WAIT_MS: Final = 1000
_EXPORT_BUSY_MS: Final = 1500
# Archive seal versions are independent of the local database repair version.
_OBSERVATION_ARCHIVE_SEAL: Final = 2
# Older readers take their unsealed fallback for archives with unresolved purges.
_UNRESOLVED_PURGE_SEAL: Final = 3


class DataExportRetry(RuntimeError):
    """The export could not establish a current observation seal."""

    def __init__(self) -> None:
        super().__init__("Observation recovery is waiting for a write. Retry the export.")


@contextmanager
def export_database_access() -> Generator[None, None, None]:
    """Bound SQLite lock waits, including first-use service construction."""
    with sqlite_time_limit(_EXPORT_BUSY_MS):
        try:
            yield
        except ControlFormatBusy as error:
            raise DataExportRetry() from error
        except sqlite3.Error as error:
            if sqlite_contention(error):
                raise DataExportRetry() from error
            raise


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
    "turns": frozenset(
        {"reconnect_attempt_token", "reconnect_attempt_expires", "observation_state"}
    ),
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


def validate_snapshot_tombstone_key(snapshot: Mapping[str, object]) -> None:
    """Reject an unusable graph deletion key before opening the destination."""
    raw_tables = snapshot.get("tables")
    if not isinstance(raw_tables, dict):
        return
    tombstones = cast(dict[object, object], raw_tables).get("tombstones")
    if not isinstance(tombstones, list) or not tombstones:
        return
    raw_files = snapshot.get("files")
    if isinstance(raw_files, list):
        for entry in cast(list[object], raw_files):
            if not isinstance(entry, dict):
                continue
            item = cast(dict[object, object], entry)
            if item.get("path") != TOMBSTONE_KEY_FILE:
                continue
            encoded = item.get("content_base64")
            if not isinstance(encoded, str) or len(encoded) != 44:
                raise _SnapshotRejection("file", "snapshot contains an invalid tombstone key")
            try:
                key = base64.b64decode(encoded, validate=True)
            except ValueError as exc:
                raise _SnapshotRejection("file", "snapshot contains an invalid tombstone key") from exc
            if len(key) != 32 or item.get("size") != len(key):
                raise _SnapshotRejection("file", "snapshot contains an invalid tombstone key")
            if (
                "tombstone_key_fingerprint" in snapshot
                and snapshot["tombstone_key_fingerprint"] != tombstone_key_fingerprint(key)
            ):
                raise _SnapshotRejection("file", "snapshot tombstone key does not match its fingerprint")
            return
    raise _SnapshotRejection("file", "snapshot contains graph tombstones but omits the tombstone key")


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


def _archived_purge_events(rows: Sequence[dict[str, object]]) -> list[PurgeEvent]:
    return [
        PurgeEvent(
            parse_purge_timestamp(row.get("created_at")),
            parse_purge_timestamp(row.get("withdrawn_at")),
            digest,
        )
        for row in rows if isinstance((digest := row.get("boundary_digest")), str)
    ]


def _archived_never_store_rules(rows: Sequence[dict[str, object]]) -> list[str]:
    return [
        str(row["value"]).casefold()
        for row in rows if row.get("kind") == "never_store" and row.get("value")
    ]


def _recover_legacy_purge_states(
    tables: Mapping[str, list[dict[str, object]]],
    turns: Mapping[int, dict[str, object]],
    covered: set[int],
    key: bytes | None,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    events = _archived_purge_events(tables["privacy_purge_events"])
    if not events:
        return (), ()

    rules = _archived_never_store_rules(tables["boundaries"])
    recorded: list[int] = []
    unresolved: list[int] = []
    for turn_id, turn in turns.items():
        text = str(turn.get("text") or "").strip()
        if turn_id in covered or not text or len(text) > MAX_QUOTE_CHARS:
            continue
        if any(rule in text.casefold() for rule in rules):
            recorded.append(turn_id)
            continue
        confirmed, unknown = applicable_purge_digests(events, parse_purge_timestamp(turn.get("ts")))
        if not confirmed and not unknown:
            continue
        if key is None:
            raise _SnapshotRejection("format", "Archive lacks the key needed to check old privacy rules.")
        state = purge_observation_state(text, key, confirmed, unknown)
        if state == PURGE_UNRESOLVED:
            unresolved.append(turn_id)
        elif state == "recorded":
            recorded.append(turn_id)
    return tuple(recorded), tuple(unresolved)


def _reconcile_archived_observations(
    tables: Mapping[str, list[dict[str, object]]],
    turns: Mapping[int, dict[str, object]],
    observations: Mapping[int, dict[str, object]],
    links: dict[int, int],
    recorded: set[int],
    unresolved: set[int],
    key: bytes | None,
) -> set[int]:
    events = _archived_purge_events(tables["privacy_purge_events"])
    if not events:
        return set()
    rules = _archived_never_store_rules(tables["boundaries"])

    def identity(row: Mapping[str, object]) -> tuple[str | None, str]:
        session = row.get("session_id")
        return session if isinstance(session, str) else None, str(row.get("text") or "").strip()

    def observation_state(row: Mapping[str, object], time_column: str) -> str | None:
        confirmed, unknown = applicable_purge_digests(events, parse_purge_timestamp(row.get(time_column)))
        if not confirmed and not unknown:
            return None
        if key is None:
            raise _SnapshotRejection("format", "Archive lacks the key needed to check old privacy rules.")
        _, text = identity(row)
        if len(text) > MAX_QUOTE_CHARS or any(rule in text.casefold() for rule in rules):
            return "recorded"
        return purge_observation_state(text, key, confirmed, unknown)

    by_identity: dict[tuple[str | None, str], list[int]] = {}
    for turn_id, turn in turns.items():
        by_identity.setdefault(identity(turn), []).append(turn_id)

    removed: set[int] = set()
    for observation_id, observation in observations.items():
        linked = links.get(observation_id)
        candidates = [linked] if linked is not None else by_identity.get(identity(observation), [])
        if not candidates and observation_state(observation, "created_at") is not None:
            removed.add(observation_id)
        for turn_id in candidates:
            state = observation_state(turns[turn_id], "ts")
            if state is None:
                continue
            removed.add(observation_id)
            if state == PURGE_UNRESOLVED:
                recorded.discard(turn_id)
                unresolved.add(turn_id)
            else:
                recorded.add(turn_id)
                unresolved.discard(turn_id)
    for observation_id in removed:
        links.pop(observation_id, None)
    return removed


def _reject_incomplete_observation_export(
    tables: Mapping[str, list[dict[str, object]]],
    turns: Mapping[int, dict[str, object]],
    observations: Mapping[int, dict[str, object]],
    recorded: set[int],
    links: Mapping[int, int],
    key: bytes | None,
) -> None:
    # Versions that track provenance could export with a stale seal and omit owed
    # observations. Legacy archives with no provenance retain their restore policy.
    events = _archived_purge_events(tables["privacy_purge_events"])
    rules = _archived_never_store_rules(tables["boundaries"])
    if not events and not rules:
        return

    def identity(row: Mapping[str, object]) -> tuple[object, str, object]:
        return row.get("session_id"), str(row.get("text") or "").strip(), row.get("language")

    unkeyed: Counter[tuple[object, str, object]] = Counter()
    keyed: dict[tuple[object, str, object], list[dict[str, object]]] = {}
    for observation_id, observation in observations.items():
        if observation_id in links or not isinstance(observation.get("session_id"), str):
            continue
        group = identity(observation)
        if observation.get("client_turn_id") is None:
            unkeyed[group] += 1
        else:
            keyed.setdefault(group, []).append(observation)
    covered = recorded.union(links.values())
    outstanding: dict[tuple[object, str, object], list[dict[str, object]]] = {}
    for turn_id, turn in turns.items():
        group = identity(turn)
        words = group[1]
        if (
            turn_id in covered or not words or len(words) > MAX_QUOTE_CHARS
            or any(rule in words.casefold() for rule in rules)
        ):
            continue
        candidates = keyed.get(group, [])
        for index, observation in enumerate(candidates):
            if UserModel.observation_matches_turn(observation, turn):
                candidates.pop(index)
                break
        else:
            outstanding.setdefault(group, []).append(turn)

    dated_events = [event for event in events if event.created_at is not None]
    for group, owed in outstanding.items():
        missing = len(owed) - unkeyed[group]
        if missing <= 0:
            continue
        if key is not None and len(key) == 32:
            words = group[1]
            matches: dict[frozenset[str], bool] = {}
            for turn in owed:
                recorded_at = parse_purge_timestamp(turn.get("ts"))
                if recorded_at is None:
                    continue
                confirmed, _ = applicable_purge_digests(dated_events, recorded_at)
                digests = frozenset(confirmed)
                if digests not in matches:
                    matches[digests] = matches_purge_digest(words, key, digests) == "exact"
                if matches[digests]:
                    missing -= 1
                    if missing == 0:
                        break
        if missing:
            raise _SnapshotRejection(
                "format", "Archive may be missing observations. Run the export again before restoring."
            )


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
        connection = sqlite3.connect(confined_sqlite_path(self.db_path), timeout=sqlite_timeout(30.0))
        connection.row_factory = sqlite3.Row
        try:
            connection.execute("PRAGMA foreign_keys=ON")
            yield connection
        finally:
            connection.close()

    def _repair_observation_seal(self) -> None:
        with self._connect() as connection:
            if not observation_seal_current(connection, self.data_dir):
                with observation_write(connection, self.data_dir):
                    pass

    @export_database_access()
    def export_snapshot(self) -> dict[str, object]:
        """Return complete inspectable personal rows and owner-owned source/audio files."""
        model = cast(UserModel | None, getattr(self, "model", None))
        if model is not None:
            try:
                self._repair_observation_seal()
                model.drain_pending_turn_observations(busy_timeout_ms=_EXPORT_BUSY_MS)
            except sqlite3.Error as error:
                if not sqlite_contention(error):
                    raise
        with _sovereignty_stage("export", "tables"):
            with self._connect() as connection:
                connection.execute("BEGIN")
                sealed = observation_seal_current(connection, self.data_dir)
                if not sealed and (model is not None or any(
                    row[1] == "observation_state" for row in connection.execute("PRAGMA table_info(turns)")
                )):
                    raise DataExportRetry()
                raw_turns: list[dict[str, object]] = []
                tables: dict[str, list[dict[str, object]]] = {}
                for table in TABLES:
                    if table == "observation_inbox" and not _table_exists(connection, table):
                        tables[table] = []
                        continue
                    rows = [_sqlite_row(row) for row in connection.execute(f"SELECT * FROM {table}")]
                    if table == "turns":
                        raw_turns = rows
                    internal = _INTERNAL_COLUMNS.get(table, frozenset())
                    tables[table] = [
                        {
                            key: _encode(value)
                            for key, value in row_dict.items()
                            if key not in internal
                        }
                        for row_dict in rows
                    ]
                # Preserve any accepted user text turns whose observation write
                # was still pending inside this exact snapshot (e.g. concurrent
                # writer lock during drain or a turn committed between drain and
                # BEGIN), without altering archive columns for older builds.
                source_links: dict[int, int] = (
                    {
                        int(row[0]): int(row[1])
                        for row in connection.execute(
                            "SELECT observation_id, turn_id FROM observation_sources"
                        )
                    }
                    if _table_exists(connection, "observation_sources")
                    else {}
                )
                if sealed:
                    tables["observation_inbox"].extend(
                        UserModel.synthesize_pending_turn_observations(
                            raw_turns, tables["observation_inbox"], tables["boundaries"], source_links,
                        )
                    )
                ambiguous_turns = (
                    [
                        int(row[0]) for row in connection.execute(
                            "SELECT turn_id FROM ambiguous_observation_turns ORDER BY turn_id"
                        )
                    ]
                    if _table_exists(connection, "ambiguous_observation_turns")
                    else []
                )
                ambiguous_rows = (
                    [
                        int(row[0]) for row in connection.execute(
                            "SELECT observation_id FROM ambiguous_observations ORDER BY observation_id"
                        )
                    ]
                    if _table_exists(connection, "ambiguous_observations")
                    else []
                )
                # Record which user turns already completed delivery or
                # suppression (including pending turns materialized/suppressed in
                # this snapshot). The list is always written.
                recorded_turn_ids = sorted(
                    {
                        tid
                        for turn in raw_turns
                        if turn.get("role") == "user"
                        and isinstance((tid := turn.get("id")), int)
                        and not isinstance(tid, bool)
                        and (
                            turn.get("observation_state") == "recorded"
                            or (sealed and turn.get("observation_state") == "pending")
                        )
                    }
                )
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
                key_root = owner_key_directory(self.data_dir, connection)
                files = self._export_files(tables, key_root)
                key_fingerprint = (
                    authoritative_tombstone_key_fingerprint(connection) if tables["tombstones"] else None
                )
                if sealed and not observation_seal_current(connection, self.data_dir):
                    raise DataExportRetry()
        snapshot: dict[str, object] = {
            "format": EXPORT_FORMAT,
            "version": READINGS_EXPORT_VERSION if EMOTION_READINGS in tables else EXPORT_VERSION,
            "knowledge_schema_version": SCHEMA_VERSION,
            "exported_at": _utc_now(),
            "tables": tables,
            "files": files,
        }
        if key_fingerprint is not None:
            snapshot["tombstone_key_fingerprint"] = key_fingerprint
        if preferences:
            snapshot["preferences"] = preferences
        snapshot["recorded_turn_ids"] = recorded_turn_ids
        unresolved_purges = sorted(
            tid for turn in raw_turns
            if turn.get("role") == "user" and turn.get("observation_state") == PURGE_UNRESOLVED
            and type(tid := turn.get("id")) is int
        )
        if sealed:
            snapshot["observation_seal_version"] = (
                _UNRESOLVED_PURGE_SEAL if unresolved_purges else _OBSERVATION_ARCHIVE_SEAL
            )
            if tables["privacy_purge_events"]:
                snapshot["observation_repair_version"] = OBSERVATION_SEAL_VERSION
        if unresolved_purges:
            snapshot["unresolved_purge_turn_ids"] = unresolved_purges
            snapshot["observation_warning"] = (
                "An older privacy rule has ambiguous whitespace or an unknown withdrawal time. "
                "The listed turns remain in the backup, and their observations are withheld from memory."
            )
        user_turns = {
            turn.get("id"): turn for turn in raw_turns if turn.get("role") == "user"
        }
        observations = {
            row.get("id"): row for row in tables["observation_inbox"]
        }
        snapshot["observation_source_turns"] = {
            str(observation): turn
            for observation, turn in sorted(source_links.items())
            if turn in user_turns and observation in observations
            and UserModel.observation_matches_turn(observations[observation], user_turns[turn])
        }
        if ambiguous_turns:
            snapshot["ambiguous_observation_turns"] = [
                tid for tid in ambiguous_turns if tid in user_turns
            ]
        if ambiguous_rows:
            snapshot["ambiguous_observations"] = [
                oid for oid in ambiguous_rows if oid in observations
                and observations[oid].get("client_turn_id") is None
            ]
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
            return tables, files, references, _archived_preferences(snapshot.get("preferences"))

    def prepare_restore(
        self, snapshot: Mapping[str, object], *, target_restore_token: str | None = None
    ) -> Callable[[], dict[str, int | str]]:
        """Validate an archive and return the operation that applies it."""
        validate_snapshot_tombstone_key(snapshot)
        tables, files, references, preferences = self._validate_snapshot(snapshot)
        user_turns = {
            cast(int, row["id"]): row
            for row in tables["turns"]
            if row.get("role") == "user" and type(row.get("id")) is int
        }
        observations = {
            cast(int, row["id"]): row
            for row in tables["observation_inbox"]
            if type(row.get("id")) is int
        }
        listed = "recorded_turn_ids" in snapshot
        recorded_turn_ids = _archive_ids(snapshot, "recorded_turn_ids", user_turns.keys())
        ambiguous_turn_ids = _archive_ids(snapshot, "ambiguous_observation_turns", user_turns.keys())
        ambiguous_observation_ids = _archive_ids(
            snapshot, "ambiguous_observations",
            {oid for oid, row in observations.items() if row.get("client_turn_id") is None},
        )
        raw_seal = snapshot.get("observation_seal_version")
        if "observation_seal_version" in snapshot and type(raw_seal) is not int:
            raise _SnapshotRejection(
                "format", "observation_seal_version must be an integer"
            )
        source_links: dict[int, int] = {}
        if "observation_source_turns" in snapshot:
            raw_links = snapshot["observation_source_turns"]
            if not isinstance(raw_links, dict):
                raise _SnapshotRejection(
                    "format", "observation_source_turns must map observations to turns"
                )
            linked_turns: set[int] = set()
            for raw_observation, raw_turn in cast(dict[object, object], raw_links).items():
                observation = (
                    int(raw_observation)
                    if isinstance(raw_observation, str)
                    and raw_observation.isdecimal()
                    and str(int(raw_observation)) == raw_observation
                    else None
                )
                if (
                    observation is None
                    or type(raw_turn) is not int
                    or observation not in observations
                    or raw_turn not in user_turns
                    or raw_turn in linked_turns
                    or not UserModel.observation_matches_turn(
                        observations[observation], user_turns[raw_turn],
                    )
                ):
                    raise _SnapshotRejection(
                        "format", "observation_source_turns must map observations to turns"
                    )
                source_links[observation] = raw_turn
                linked_turns.add(raw_turn)
        unresolved_purges = _archive_ids(snapshot, "unresolved_purge_turn_ids", user_turns.keys())
        if unresolved_purges and (
            raw_seal != _UNRESOLVED_PURGE_SEAL or not listed or not tables["privacy_purge_events"]
            or set(unresolved_purges).intersection(recorded_turn_ids)
            or set(unresolved_purges).intersection(source_links.values())
        ):
            raise _SnapshotRejection("format", "Invalid unresolved purge observations")
        observations_sealed = listed and (
            raw_seal == _OBSERVATION_ARCHIVE_SEAL
            or (raw_seal == _UNRESOLVED_PURGE_SEAL and bool(unresolved_purges))
        )
        key = files.get(TOMBSTONE_KEY_FILE)
        if not observations_sealed and listed and "observation_source_turns" in snapshot:
            _reject_incomplete_observation_export(
                tables, user_turns, observations, set(recorded_turn_ids), source_links, key,
            )
        recorded: set[int] = set(recorded_turn_ids) if observations_sealed else set()
        unresolved = set(unresolved_purges)
        repair_version = snapshot.get("observation_repair_version")
        needs_repair = (
            not observations_sealed or type(repair_version) is not int
            or repair_version != OBSERVATION_SEAL_VERSION
        )
        if needs_repair and listed and raw_seal == _OBSERVATION_ARCHIVE_SEAL:
            # Version 2 exports dropped withheld states they did not recognize.
            recovered, withheld = _recover_legacy_purge_states(
                tables, user_turns, recorded.union(source_links.values()), key,
            )
            recorded.update(recovered)
            unresolved.update(withheld)
        if needs_repair:
            removed = _reconcile_archived_observations(
                tables, user_turns, observations, source_links, recorded, unresolved, key,
            )
            if removed:
                tables["observation_inbox"] = [
                    row for row in tables["observation_inbox"] if row.get("id") not in removed
                ]
                ambiguous_observation_ids = tuple(
                    observation_id for observation_id in ambiguous_observation_ids if observation_id not in removed
                )
        return partial(
            self._apply_restore,
            tables,
            files,
            references,
            legacy=snapshot["version"] == 1,
            preferences=preferences,
            target_restore_token=target_restore_token,
            recorded_turn_ids=tuple(sorted(recorded)),
            unresolved_purge_turn_ids=tuple(sorted(unresolved)),
            observations_sealed=observations_sealed,
            source_links=source_links,
            ambiguous_turn_ids=ambiguous_turn_ids,
            ambiguous_observation_ids=ambiguous_observation_ids,
        )

    def restore_snapshot(
        self, snapshot: Mapping[str, object], *, target_restore_token: str | None = None
    ) -> dict[str, int | str]:
        """Validate the snapshot, then stage and activate its data."""
        return self.prepare_restore(snapshot, target_restore_token=target_restore_token)()

    def _apply_restore(
        self,
        tables: dict[str, list[dict[str, object]]],
        files: dict[str, bytes],
        references: list[tuple[str, dict[str, object]]],
        *,
        legacy: bool,
        preferences: Mapping[str, str | float] | None = None,
        target_restore_token: str | None = None,
        recorded_turn_ids: tuple[int, ...] = (),
        unresolved_purge_turn_ids: tuple[int, ...] = (),
        observations_sealed: bool = False,
        source_links: Mapping[int, int] | None = None,
        ambiguous_turn_ids: tuple[int, ...] = (),
        ambiguous_observation_ids: tuple[int, ...] = (),
    ) -> dict[str, int | str]:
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
        staging_root = self.data_dir / ".owner-keys" / token
        activation_started = False
        committed = False
        primary_error: BaseException | None = None
        try:
            with _sovereignty_stage("restore", "stage_files"):
                self._stage_restore_files(files, references, staging_root, staged)
            with self._connect() as connection, connection:
                connection.execute("PRAGMA synchronous=FULL")
                connection.execute("BEGIN IMMEDIATE")
                connection.execute("PRAGMA defer_foreign_keys=ON")
                observation_seal_current(connection, self.data_dir)
                with _sovereignty_stage("restore", "database_clear"):
                    had_reading_table = emotion_readings_exist(connection)
                    if had_reading_table:
                        connection.execute("PRAGMA secure_delete=ON")
                        connection.execute(f"DELETE FROM {EMOTION_READINGS}")
                    for table in reversed(TABLES):
                        connection.execute(f"DELETE FROM {table}")
                self._insert_snapshot_rows(connection, tables)
                observation_states = any(
                    str(col["name"]) == "observation_state"
                    for col in connection.execute("PRAGMA table_info(turns)")
                )
                if observation_states:
                    _record_turns(connection, recorded_turn_ids)
                    _record_turns(connection, unresolved_purge_turn_ids, state=PURGE_UNRESOLVED)
                    rules = [
                        str(row["value"]).casefold()
                        for row in connection.execute(
                            "SELECT value FROM boundaries WHERE kind = 'never_store'"
                        )
                        if row["value"]
                    ]
                    sealed = [
                        cast(int, row["id"])
                        for row in connection.execute(
                            "SELECT id, text FROM turns WHERE role = 'user' AND "
                            "(observation_state IS NULL OR observation_state = 'pending')"
                        ).fetchall()
                        if any(rule in str(row["text"] or "").casefold() for rule in rules)
                    ]
                    _record_turns(connection, sealed)
                    # Only a sealed archive's ID list tells a missed write from a
                    # completed suppression; otherwise, once a purge ran, each is done.
                    if not observations_sealed and privacy_history_exists(connection):
                        connection.execute(
                            "UPDATE turns SET observation_state = 'recorded' WHERE role = 'user' AND "
                            "(observation_state IS NULL OR observation_state = 'pending')"
                        )
                if ensure_observation_sources(connection):
                    links: list[tuple[int, int]] = (
                        sorted(source_links.items()) if source_links is not None else []
                    )
                    connection.execute("DELETE FROM observation_sources")
                    connection.executemany(
                        "INSERT INTO observation_sources (observation_id, turn_id) VALUES (?, ?)",
                        links,
                    )
                    connection.execute("DELETE FROM ambiguous_observation_turns")
                    connection.executemany(
                        "INSERT INTO ambiguous_observation_turns (turn_id) VALUES (?)",
                        [(turn_id,) for turn_id in ambiguous_turn_ids],
                    )
                    connection.execute("DELETE FROM ambiguous_observations")
                    connection.executemany(
                        "INSERT INTO ambiguous_observations (observation_id) VALUES (?)",
                        [(observation_id,) for observation_id in ambiguous_observation_ids],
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
                key = files.get(TOMBSTONE_KEY_FILE)
                if key is not None:
                    record_tombstone_key_identity(connection, key)
                if observation_states:
                    stamp_observation_seal(
                        connection, key_fingerprint=tombstone_key_fingerprint(key) if key is not None else "",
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
                needs_checkpoint = had_reading_table or EMOTION_READINGS in tables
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
            with _sovereignty_stage("restore", "refresh_keys"):
                self._refresh_keys()
            if operation is not None:
                complete_operation(operation)
            restored: dict[str, int | str] = {
                "rows_restored": sum(len(rows) for rows in tables.values()),
                "files_restored": len(staged),
            }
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
                        for path in staged:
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
            connection.execute("BEGIN IMMEDIATE")
            connection.execute("DROP TABLE IF EXISTS owner_restore_generation")
            connection.execute(f"DROP TABLE IF EXISTS {_PENDING_RESTORE}")
            connection.execute("DROP TABLE IF EXISTS tombstone_key_identity")
            if _table_exists(connection, "observation_sources"):
                connection.execute("DELETE FROM observation_sources")
            # The erased database is the original generation with no purge history.
            stamp_observation_seal(connection)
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


def _archive_ids(
    snapshot: Mapping[str, object], field: str, available: Collection[int]
) -> tuple[int, ...]:
    raw = snapshot.get(field, [])
    if not isinstance(raw, list) or any(
        type(item) is not int or item not in available for item in cast(list[object], raw)
    ):
        raise _SnapshotRejection("format", f"{field} must list valid archive row ids")
    return tuple(sorted(set(cast(list[int], raw))))


def _record_turns(
    connection: sqlite3.Connection, turn_ids: Sequence[int], *, state: str = "recorded",
) -> None:
    for start in range(0, len(turn_ids), _ID_CHUNK):
        chunk = turn_ids[start : start + _ID_CHUNK]
        connection.execute(
            f"UPDATE turns SET observation_state = ? WHERE id IN ({','.join('?' for _ in chunk)})",  # noqa: S608 - placeholders only
            (state, *chunk),
        )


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
    "DataExportRetry",
    "DataPartialErase",
    "DataOperationSuperseded",
    "DataPartialRestore",
    "DataSovereignty",
    "EXPORT_FORMAT",
    "EXPORT_VERSION",
    "MAX_RESTORE_BYTES",
]
