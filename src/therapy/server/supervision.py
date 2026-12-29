"""Generic external-supervision lifecycle seams for TheraPy servers.

When run standalone (the default OSS mode), every supervision hook is an inert
no-op and behavior is identical to an unsupervised single-process server.
When launched by an external process supervisor (passing `THERAPY_BOOT_ID` and
optional `THERAPY_STANDBY`, `THERAPY_EXTERNAL_INFERENCE`, `THERAPY_LOCK_FD`, or
`THERAPY_WORKER_BUDGET`), this module exposes typed, read-only-safe lifecycle
hooks:

- Read-only WAL compatibility checks across owner, member, catalog, and journal DBs
- Live residency & page-sequence high-water snapshots
- Exact multi-subsystem quiescence accounting
- Explicit `prepare_drain`, `activate`, `enter_drain`, `resume_active`,
  `boot_died`, `evict_account`, and worker-slot budget transitions
- Destructive-operation overlap fencing (`drain_in_progress` 409)
"""

from __future__ import annotations

import os
import sqlite3
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final, cast

from therapy.accounts.catalog import CATALOG_NAME
from therapy.accounts.scope import auth_required
from therapy.control_format import (
    SUPPORTED_CONTROL_FORMAT,
    ControlFormatError,
    check_compatibility,
    check_store_versions,
)
from therapy.database import database_path
from therapy.extensions import get_extensions
from therapy.inference.protocol import PROTOCOL_VERSION as INFERENCE_PROTOCOL_VERSION
from therapy.observability.config import interaction_journal_path
from therapy.observability.journal import JOURNAL_SCHEMA_VERSION

API_ENVELOPE_VERSION: Final[int] = 1

#: Required tables and inline columns verified before overlapping two boots.
_REQUIRED_MEMORY_TABLES: Final[frozenset[str]] = frozenset(
    {"sessions", "turns", "voice_intake"}
)
_REQUIRED_SESSION_COLUMNS: Final[frozenset[str]] = frozenset({"id", "lease_g"})
_REQUIRED_INTAKE_COLUMNS: Final[frozenset[str]] = frozenset(
    {"client_turn_id", "session_id", "session_ordinal", "state"}
)
_REQUIRED_JOURNAL_COLUMNS: Final[frozenset[str]] = frozenset(
    {"interaction_id", "status", "incarnation", "writer_boot_id"}
)
_REQUIRED_CATALOG_TABLES: Final[frozenset[str]] = frozenset(
    {"accounts", "sign_in_sessions"}
)


def _empty_str_obj_dict() -> dict[str, object]:
    return {}


def _empty_page_hw_dict() -> dict[tuple[str, str], int]:
    return {}


@dataclass(frozen=True, slots=True)
class CompatibilityManifest:
    """Declared storage and protocol contract for overlap admission."""

    control_format_version: int = SUPPORTED_CONTROL_FORMAT
    journal_schema_version: int = JOURNAL_SCHEMA_VERSION
    inference_protocol_version: int = INFERENCE_PROTOCOL_VERSION
    api_envelope_version: int = API_ENVELOPE_VERSION
    requires_journal_writer_boot_id: bool = True
    extensions: Mapping[str, object] = field(default_factory=_empty_str_obj_dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "control_format_version": self.control_format_version,
            "journal_schema_version": self.journal_schema_version,
            "inference_protocol_version": self.inference_protocol_version,
            "api_envelope_version": self.api_envelope_version,
            "requires_journal_writer_boot_id": self.requires_journal_writer_boot_id,
            "extensions": dict(self.extensions),
        }


@dataclass(frozen=True, slots=True)
class CompatibilityResult:
    """Outcome of a strictly read-only WAL compatibility probe."""

    compatible: bool
    reason: str | None = None
    details: dict[str, object] = field(default_factory=_empty_str_obj_dict)


@dataclass(frozen=True, slots=True)
class ResidencySnapshot:
    """Authoritative set of live work pinned to one boot while draining."""

    accounts: frozenset[str] = frozenset()
    peers: frozenset[str] = frozenset()
    pages: frozenset[tuple[str, str]] = frozenset()
    sessions: frozenset[tuple[str, str]] = frozenset()
    turns: frozenset[tuple[str, str, str]] = frozenset()
    page_high_water: Mapping[tuple[str, str], int] = field(
        default_factory=_empty_page_hw_dict
    )

    @property
    def empty(self) -> bool:
        return not (
            self.accounts or self.peers or self.pages or self.sessions or self.turns
        )

    def sessions_for_account(self, account_id: str) -> frozenset[str]:
        return frozenset(sid for acc, sid in self.sessions if acc == account_id)

    def to_dict(self) -> dict[str, object]:
        return {
            "accounts": sorted(self.accounts),
            "peers": sorted(self.peers),
            "pages": [[acc, cid] for acc, cid in sorted(self.pages)],
            "sessions": [[acc, sid] for acc, sid in sorted(self.sessions)],
            "turns": [[acc, sid, tid] for acc, sid, tid in sorted(self.turns)],
            "page_high_water": {
                f"{acc}:{cid}": seq
                for (acc, cid), seq in sorted(self.page_high_water.items())
            },
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> ResidencySnapshot:
        accounts = frozenset(
            x for x in _seq(raw.get("accounts")) if isinstance(x, str)
        )
        peers = frozenset(
            x for x in _seq(raw.get("peers")) if isinstance(x, str)
        )
        pages_set: set[tuple[str, str]] = set()
        for pair in _seq(raw.get("pages")):
            items = _seq(pair)
            if len(items) == 2:
                pages_set.add((str(items[0]), str(items[1])))
        sessions_set: set[tuple[str, str]] = set()
        for pair in _seq(raw.get("sessions")):
            items = _seq(pair)
            if len(items) == 2:
                sessions_set.add((str(items[0]), str(items[1])))
        turns_set: set[tuple[str, str, str]] = set()
        for entry in _seq(raw.get("turns")):
            items = _seq(entry)
            if len(items) == 3:
                turns_set.add((str(items[0]), str(items[1]), str(items[2])))
        high_water: dict[tuple[str, str], int] = {}
        raw_hw = raw.get("page_high_water")
        if isinstance(raw_hw, Mapping):
            typed_hw = cast(Mapping[object, object], raw_hw)
            for key, value in typed_hw.items():
                if (
                    isinstance(key, str)
                    and ":" in key
                    and isinstance(value, int)
                    and not isinstance(value, bool)
                ):
                    acc, cid = key.split(":", 1)
                    high_water[(acc, cid)] = value
        return cls(
            accounts=accounts,
            peers=peers,
            pages=frozenset(pages_set),
            sessions=frozenset(sessions_set),
            turns=frozenset(turns_set),
            page_high_water=high_water,
        )


@dataclass(frozen=True, slots=True)
class QuiescenceSnapshot:
    """Every active or between-slot work item that keeps a draining boot alive."""

    inflight_http: int = 0
    active_peers: int = 0
    active_workers: int = 0
    pending_recoveries: int = 0
    pending_closings: int = 0
    pending_finalizers: int = 0
    open_stream_turns: int = 0
    active_stt_watchers: int = 0
    pending_pushes: int = 0
    pending_destructive_ops: int = 0
    extensions_quiescent: bool = True

    @property
    def is_quiescent(self) -> bool:
        return (
            self.inflight_http == 0
            and self.active_peers == 0
            and self.pending_recoveries == 0
            and self.pending_closings == 0
            and self.pending_finalizers == 0
            and self.open_stream_turns == 0
            and self.active_stt_watchers == 0
            and self.pending_pushes == 0
            and self.pending_destructive_ops == 0
            and self.extensions_quiescent
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "inflight_http": self.inflight_http,
            "active_peers": self.active_peers,
            "active_workers": self.active_workers,
            "pending_recoveries": self.pending_recoveries,
            "pending_closings": self.pending_closings,
            "pending_finalizers": self.pending_finalizers,
            "open_stream_turns": self.open_stream_turns,
            "active_stt_watchers": self.active_stt_watchers,
            "pending_pushes": self.pending_pushes,
            "pending_destructive_ops": self.pending_destructive_ops,
            "extensions_quiescent": self.extensions_quiescent,
            "is_quiescent": self.is_quiescent,
        }


def _seq(value: object) -> tuple[object, ...]:
    if isinstance(value, (list, tuple, set, frozenset)):
        return tuple(cast(Iterable[object], value))
    return ()


def current_manifest() -> CompatibilityManifest:
    """Return this build's compatibility manifest, including loaded extensions."""
    ext_manifests: dict[str, object] = {}
    for index, ext in enumerate(get_extensions()):
        if ext.compatibility_manifest is not None:
            ext_manifests[f"ext_{index}"] = dict(ext.compatibility_manifest())
    return CompatibilityManifest(extensions=ext_manifests)


def manifests_compatible(
    left: Mapping[str, object],
    right: Mapping[str, object],
) -> CompatibilityResult:
    """Compare two manifests declared by overlapping boots."""
    keys = (
        "control_format_version",
        "journal_schema_version",
        "inference_protocol_version",
        "api_envelope_version",
        "requires_journal_writer_boot_id",
        "extensions",
    )
    mismatches: dict[str, object] = {}
    for key in keys:
        if left.get(key) != right.get(key):
            mismatches[key] = {"old": left.get(key), "new": right.get(key)}
    if mismatches:
        return CompatibilityResult(
            compatible=False,
            reason="migration_requires_cold_restart",
            details={"mismatches": mismatches},
        )
    return CompatibilityResult(compatible=True)


def _open_ro(path: Path, *, busy_timeout_ms: int = 2000) -> sqlite3.Connection:
    conn = sqlite3.connect(
        f"{path.resolve().as_uri()}?mode=ro",
        uri=True,
        isolation_level=None,
        timeout=busy_timeout_ms / 1000,
    )
    conn.execute(f"PRAGMA busy_timeout={busy_timeout_ms}")
    return conn


def _table_names(conn: sqlite3.Connection) -> set[str]:
    return {
        str(row[0])
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
    }


def _column_names(conn: sqlite3.Connection, table: str) -> set[str]:
    return {
        str(row[1])
        for row in conn.execute(f"PRAGMA table_info({table})").fetchall()
    }


def _check_memory_db_ro(db_path: Path) -> CompatibilityResult:
    if not db_path.exists():
        return CompatibilityResult(compatible=True)
    try:
        conn = _open_ro(db_path)
    except sqlite3.OperationalError as exc:
        return CompatibilityResult(
            compatible=False,
            reason="database_busy_or_unreadable",
            details={"path": str(db_path), "error": str(exc)},
        )
    try:
        tables = _table_names(conn)
        check_store_versions(conn, tables)
        missing_tables = sorted(_REQUIRED_MEMORY_TABLES - tables)
        if missing_tables:
            return CompatibilityResult(
                compatible=False,
                reason="migration_requires_cold_restart",
                details={"path": str(db_path), "missing_tables": missing_tables},
            )
        missing_session_cols = sorted(
            _REQUIRED_SESSION_COLUMNS - _column_names(conn, "sessions")
        )
        missing_intake_cols = sorted(
            _REQUIRED_INTAKE_COLUMNS - _column_names(conn, "voice_intake")
        )
        if missing_session_cols or missing_intake_cols:
            return CompatibilityResult(
                compatible=False,
                reason="migration_requires_cold_restart",
                details={
                    "path": str(db_path),
                    "missing_session_columns": missing_session_cols,
                    "missing_intake_columns": missing_intake_cols,
                },
            )
        return CompatibilityResult(compatible=True)
    except (ControlFormatError, sqlite3.Error) as exc:
        return CompatibilityResult(
            compatible=False,
            reason="migration_requires_cold_restart",
            details={"path": str(db_path), "error": str(exc)},
        )
    finally:
        conn.close()


def _check_journal_db_ro(journal_path: Path) -> CompatibilityResult:
    if not journal_path.exists():
        return CompatibilityResult(compatible=True)
    try:
        conn = _open_ro(journal_path)
    except sqlite3.OperationalError as exc:
        return CompatibilityResult(
            compatible=False,
            reason="database_busy_or_unreadable",
            details={"path": str(journal_path), "error": str(exc)},
        )
    try:
        tables = _table_names(conn)
        if "interactions" not in tables or "journal_metadata" not in tables:
            return CompatibilityResult(
                compatible=False,
                reason="migration_requires_cold_restart",
                details={"path": str(journal_path), "reason": "missing_journal_tables"},
            )
        cols = _column_names(conn, "interactions")
        missing = sorted(_REQUIRED_JOURNAL_COLUMNS - cols)
        if missing:
            return CompatibilityResult(
                compatible=False,
                reason="migration_requires_cold_restart",
                details={"path": str(journal_path), "missing_columns": missing},
            )
        row = conn.execute(
            "SELECT value FROM journal_metadata WHERE key='schema_version'"
        ).fetchone()
        if row is not None and int(row[0]) != JOURNAL_SCHEMA_VERSION:
            return CompatibilityResult(
                compatible=False,
                reason="migration_requires_cold_restart",
                details={
                    "path": str(journal_path),
                    "stored_version": int(row[0]),
                    "expected_version": JOURNAL_SCHEMA_VERSION,
                },
            )
        return CompatibilityResult(compatible=True)
    finally:
        conn.close()


def _check_catalog_db_ro(catalog_path: Path) -> CompatibilityResult:
    if not catalog_path.exists():
        return CompatibilityResult(compatible=True)
    try:
        conn = _open_ro(catalog_path)
    except sqlite3.OperationalError as exc:
        return CompatibilityResult(
            compatible=False,
            reason="database_busy_or_unreadable",
            details={"path": str(catalog_path), "error": str(exc)},
        )
    try:
        tables = _table_names(conn)
        missing = sorted(_REQUIRED_CATALOG_TABLES - tables)
        if missing:
            return CompatibilityResult(
                compatible=False,
                reason="migration_requires_cold_restart",
                details={"path": str(catalog_path), "missing_tables": missing},
            )
        return CompatibilityResult(compatible=True)
    finally:
        conn.close()


def check_read_only_compatibility(
    data_dir: Path,
    *,
    journal_path: Path | None = None,
    supported: int = SUPPORTED_CONTROL_FORMAT,
    extension_checks: tuple[Callable[[Path], None], ...] = (),
) -> CompatibilityResult:
    """Verify owner, member, catalog, and journal DBs strictly read-only.

    Never creates directories, never opens write transactions, and never runs DDL.
    """
    try:
        check_compatibility(data_dir, supported=supported)
        for check in extension_checks:
            check(data_dir)
    except Exception as exc:
        return CompatibilityResult(
            compatible=False,
            reason="migration_requires_cold_restart",
            details={"control_format_error": str(exc)},
        )

    owner_check = _check_memory_db_ro(database_path(data_dir))
    if not owner_check.compatible:
        return owner_check

    j_path = journal_path or interaction_journal_path(data_dir)
    journal_check = _check_journal_db_ro(j_path)
    if not journal_check.compatible:
        return journal_check

    accounts_dir = data_dir / "accounts"
    catalog_path = accounts_dir / CATALOG_NAME
    if auth_required() or catalog_path.exists():
        catalog_check = _check_catalog_db_ro(catalog_path)
        if not catalog_check.compatible:
            return catalog_check
    if accounts_dir.is_dir():
        for child in sorted(accounts_dir.iterdir()):
            if child.is_dir():
                member_check = _check_memory_db_ro(database_path(child))
                if not member_check.compatible:
                    return member_check
    return CompatibilityResult(compatible=True, details={"manifest": current_manifest().to_dict()})


def data_control_operation_active(data_dir: Path) -> bool:
    """Strictly read-only check of whether `data_control.active_operation` is held."""
    db_path = database_path(data_dir)
    if not db_path.exists():
        return False
    try:
        conn = _open_ro(db_path)
    except sqlite3.OperationalError:
        return True
    try:
        tables = _table_names(conn)
        if "data_control" not in tables:
            return False
        row = conn.execute(
            "SELECT active_operation FROM data_control WHERE id = 1"
        ).fetchone()
        return row is not None and row[0] is not None
    finally:
        conn.close()


def env_boot_id() -> str | None:
    raw = os.environ.get("THERAPY_BOOT_ID", "").strip()
    return raw or None


def env_standby() -> bool:
    return os.environ.get("THERAPY_STANDBY") == "1"


def env_external_inference() -> bool:
    return os.environ.get("THERAPY_EXTERNAL_INFERENCE") == "1"


def env_lock_fd() -> int | None:
    raw = os.environ.get("THERAPY_LOCK_FD", "").strip()
    if not raw:
        return None
    try:
        value = int(raw)
    except ValueError:
        return None
    return value if value >= 0 else None


def env_worker_budget() -> int | None:
    raw = os.environ.get("THERAPY_WORKER_BUDGET", "").strip()
    if not raw:
        return None
    try:
        value = int(raw)
    except ValueError:
        return None
    return value if value >= 1 else None


class SupervisionHooks:
    """Process-local coordination surface between `therapy.server.app` and an
    optional external supervisor."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.boot_id: str | None = env_boot_id()
        self.standby: bool = env_standby()
        self.draining: bool = False
        self.route_epoch: int = 0
        self.external_drain_active: bool = False
        self.external_residency: ResidencySnapshot = ResidencySnapshot()
        self.on_lock_adopted: Callable[[int, Path], None] | None = None
        self.on_foreground_change: Callable[[bool], None] | None = None
        self.on_slot_released: Callable[[int], None] | None = None
        self.on_residency_change: Callable[[ResidencySnapshot], None] | None = None
        self.register_route_sync: Callable[[ResidencySnapshot], Awaitable[bool]] | None = None
        self.external_evict_account: Callable[[str], Awaitable[None]] | None = None
        self.external_reenable_account: Callable[[str], None] | None = None
        self._inflight_http: int = 0

    def enter_http(self) -> None:
        self._inflight_http += 1

    def leave_http(self) -> None:
        self._inflight_http = max(0, self._inflight_http - 1)

    @property
    def inflight_http(self) -> int:
        return self._inflight_http

    def is_externally_resident_account(self, account_id: str) -> bool:
        return account_id in self.external_residency.accounts

    def is_externally_resident_session(self, account_id: str, session_id: str) -> bool:
        return (account_id, session_id) in self.external_residency.sessions

    def update_external_residency(self, snapshot: ResidencySnapshot) -> None:
        self.external_residency = snapshot
        self.external_drain_active = not snapshot.empty or self.external_drain_active


SUPERVISION = SupervisionHooks()
