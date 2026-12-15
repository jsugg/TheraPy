"""Privacy-safe property-graph self-model.

Nodes and edges share one evidence-gated lifecycle. Evidence is normalized and
auditable; model-supplied source authority is rejected; deletions create keyed
digests that survive endpoint recreation without retaining deleted prose.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
from contextlib import contextmanager, nullcontext, suppress
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal, NotRequired, Protocol, TypedDict, cast
from uuid import uuid4

from therapy.control_format import check_compatibility
from therapy.database import (
    open_database_path,
    owner_key_directory,
    sqlite_busy_timeout,
    sqlite_timeout,
)
from therapy.knowledge.schema import (
    CLAIM_STATUSES,
    EDGE_TYPES,
    LEGACY_EDGE_TYPE_MAP,
    LEGACY_NODE_TYPE_MAP,
    MAX_BOUNDARY_CHARS,
    MAX_QUOTE_CHARS,
    NODE_TYPES,
    TOMBSTONE_KEY_FILE,
    canonical_edge_type,
    canonical_node_type,
    edge_base_tombstone_signature,
    load_or_create_tombstone_key,
    migrate_database,
    normalize_statement,
    read_existing_tombstone_key,
    read_verified_tombstone_key,
    tombstone_digest,
)
from therapy.server.data_marker import confined_sqlite_path
from therapy.write_fence import FencedConnection

STATUSES = CLAIM_STATUSES
SOURCES: tuple[str, ...] = ("conversation", "user-stated", "ser")
GRADUATION_MIN_OCCURRENCES = 3
GRADUATION_MIN_SESSIONS = 2

_STATUS_WEIGHT = {
    "confirmed": 4.0,
    "proposed": 2.5,
    "observation": 1.0,
    "needs_revalidation": 0.5,
    "rejected": 0.0,
    "superseded": 0.0,
}
_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
_MAX_STATEMENT_CHARS = 4_000

type ClaimKind = Literal["node", "edge"]
type GraphMutationOperation = Literal[
    "add_node",
    "add_edge",
    "edit",
    "delete",
    "purge",
    "revalidate",
    "distill_apply",
]
type GraphMutationOutcome = Literal["success", "error", "timeout", "rejected"]
type SuppressionTableClass = Literal["node", "edge", "file", "turn"]
type DroppedEdgeReason = Literal["endpoint_unresolved", "self_loop"]


def _record_graph_mutation(
    operation: GraphMutationOperation, outcome: GraphMutationOutcome
) -> None:
    """Record a content-free graph mutation outcome."""
    from therapy.observability import telemetry

    telemetry.record_metric(
        "therapy_graph_mutations_total",
        1,
        {"operation": operation, "outcome": outcome},
    )


def _record_suppression(table_class: SuppressionTableClass, count: int = 1) -> None:
    """Record never-store suppression by bounded storage class only."""
    if count <= 0:
        return
    from therapy.observability import telemetry

    telemetry.record_metric(
        "therapy_never_store_suppressions_total",
        count,
        {"table_class": table_class},
    )


def _graph_error_outcome(error: BaseException) -> Literal["error", "timeout"]:
    """Classify timeouts without inspecting or exposing exception text."""
    if isinstance(error, TimeoutError):
        return "timeout"
    if isinstance(error, sqlite3.OperationalError) and getattr(
        error, "sqlite_errorcode", None
    ) in {sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED}:
        return "timeout"
    return "error"


class SessionLeaseRevokedError(RuntimeError):
    """A finalizer's lease was revoked by a start that committed since (C2 LD20)."""


@dataclass(frozen=True, slots=True)
class SessionLease:
    """What a finalizer writes under: a graph write names no session of its own."""

    session_id: str
    lease_g: int


class GraphQuote(TypedDict):
    """Verified source quotation attached to claim evidence."""

    text: str
    language: str
    session_id: NotRequired[str]
    turn_id: NotRequired[int]
    observed_at: NotRequired[str]


class ClaimEvidence(TypedDict):
    """Decoded provenance row."""

    id: str
    claim_kind: ClaimKind
    claim_id: int
    source_type: str
    source_session_id: str | None
    source_turn_id: int | None
    observed_at: str
    language: str | None
    quote_text: str | None
    source_state: str
    source_deleted_at: str | None
    source_marker: str | None
    extractor_version: str
    validation_event_id: int | None
    evidence_key: str


class GraphNode(TypedDict):
    """Owner-visible node plus derived evidence counters."""

    id: int
    type: str
    statement: str
    statement_key: str
    status: str
    source: str
    never_initiate: bool
    user_edited: bool
    first_seen: str
    last_seen: str
    n_occurrences: int
    n_sessions: int
    n_auditable_occurrences: int
    n_auditable_sessions: int
    revalidation_due_at: str | None
    superseded_by: int | None
    quotes: list[GraphQuote]
    sessions: list[str]


class GraphEdge(TypedDict):
    """Owner-visible edge claim plus derived evidence counters."""

    id: int
    src: int
    dst: int
    type: str
    statement: str
    statement_key: str
    status: str
    source: str
    user_edited: bool
    first_seen: str
    last_seen: str
    n_occurrences: int
    n_sessions: int
    n_auditable_occurrences: int
    n_auditable_sessions: int
    revalidation_due_at: str | None
    superseded_by: int | None
    quotes: list[GraphQuote]
    sessions: list[str]


class GraphWalk(TypedDict):
    """Topic-relevant graph slice plus initiation boundaries."""

    nodes: list[GraphNode]
    edges: list[GraphEdge]
    never_initiate: list[str]


class GraphContext(TypedDict):
    """Bounded continuity context rendered into dialogue policy."""

    identity: list[GraphNode]
    preferences: list[GraphNode]
    goals: list[GraphNode]
    threads: list[GraphNode]
    never_initiate: list[str]
    walk_nodes: list[GraphNode]
    walk_edges: list[GraphEdge]


class GraphContextProvider(Protocol):
    """Port for per-turn graph context assembly."""

    def assemble_context(self, topic: str = "", *, k: int = 8) -> GraphContext:
        """Build bounded context for current topic."""
        ...


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds")


def tokens(text: str) -> set[str]:
    return {token.casefold() for token in _TOKEN_RE.findall(text)}


def _parse_timestamp(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)


def _fact_kind_to_type(kind: str) -> str:
    mapping = {
        "identity": "identity_fact",
        "identity_fact": "identity_fact",
        "preference": "preference",
        "value": "value",
        "goal": "goal",
        "relationship": "person",
        "person": "person",
        "strength": "strength",
        "strategy": "strategy",
    }
    return mapping.get(kind, "pattern")


def _matching_size(
    adjacency: Mapping[int, Sequence[int]],
    turns: Iterable[int],
    *,
    skip_edge: tuple[int, int] | None = None,
) -> int:
    """Size of a maximum matching of these turns to their candidate rows."""
    owner: dict[int, int] = {}

    def augment(turn: int, seen: set[int]) -> bool:
        for row in adjacency[turn]:
            if row in seen or (turn, row) == skip_edge:
                continue
            seen.add(row)
            if row not in owner or augment(owner[row], seen):
                owner[row] = turn
                return True
        return False

    return sum(1 for turn in turns if augment(turn, set()))


def _components(
    adjacency: Mapping[int, Sequence[int]], turns: Sequence[int]
) -> list[list[int]]:
    """Group the turns that share a candidate row, directly or through others."""
    groups: list[tuple[set[int], list[int]]] = []
    for turn in turns:
        rows = set(adjacency[turn])
        merged_rows, merged_turns = set(rows), [turn]
        kept: list[tuple[set[int], list[int]]] = []
        for group_rows, group_turns in groups:
            if group_rows & rows:
                merged_rows |= group_rows
                merged_turns.extend(group_turns)
            else:
                kept.append((group_rows, group_turns))
        groups = [*kept, (merged_rows, merged_turns)]
    return [group_turns for _, group_turns in groups]


class UserModel:
    """SQLite property graph with evidence, lifecycle, and privacy invariants."""

    def __init__(self, data_dir: Path | None = None) -> None:
        """Open graph store and apply ordered migrations."""
        self.data_dir = data_dir or Path(os.environ.get("THERAPY_DATA_DIR", "./data"))
        check_compatibility(self.data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._db_path = open_database_path(self.data_dir)
        self.schema_backup_path = migrate_database(self._db_path)
        self._tombstone_key: bytes | None = None
        self._thread_local = threading.local()
        self.migrate_v1_facts()

    @contextmanager
    def _connect(self) -> Generator[sqlite3.Connection, None, None]:
        """Yield a per-thread SQLite connection, reused across calls.

        AC-1 P1-a: one connection per worker thread instead of one per read.
        `journal_mode=WAL` is declared once in `migrate_database`; the only
        connection-scoped pragmas left here are `foreign_keys`, `busy_timeout`,
        and `synchronous=NORMAL` (durable under WAL). A connection that raises is
        dropped so a corrupted or locked handle cannot poison later calls on the
        same thread.
        """
        connection = getattr(self._thread_local, "conn", None)
        if connection is None:
            connection = sqlite3.connect(
                confined_sqlite_path(self._db_path), timeout=sqlite_timeout(30.0), factory=FencedConnection
            )
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA foreign_keys=ON")
            connection.execute("PRAGMA synchronous=NORMAL")
            connection.execute("PRAGMA busy_timeout=30000")
            # Disable auto-checkpoint; maintenance truncates the WAL explicitly.
            connection.execute("PRAGMA wal_autocheckpoint=0")
            self._thread_local.conn = connection
        try:
            with sqlite_busy_timeout(connection):
                yield connection
        except Exception:
            # Drop a handle that may be locked or corrupted; the next call
            # reopens clean. Swallowing the error would leave a bad conn cached.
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
        """Flush every cached per-thread connection to the graph database.

        AC-1 P1-a: after a validated owner-data restore replaces `therapy.db`
        on disk, a handle cached on a live worker thread still points at the old
        inode. Drop it so the next call reopens the restored file.
        """
        self._invalidate_connection()

    def _require_tombstone_key(self, connection: sqlite3.Connection | None = None) -> bytes:
        self._tombstone_key = load_or_create_tombstone_key(self.data_dir, connection=connection)
        return self._tombstone_key

    def reload_tombstone_key(self) -> None:
        """Discard keyed deletion identity after a validated owner-data restore."""
        self._tombstone_key = None

    def digest(self, value: str) -> str:
        """`value` under this model's tombstone key, as a tombstone records it."""
        return tombstone_digest(self._require_tombstone_key(), value)

    def _node_signature(self, type_: str, statement: str) -> str:
        return f"node:{canonical_node_type(type_)}:{normalize_statement(statement)}"

    def _edge_signature(
        self,
        connection: sqlite3.Connection,
        src: int,
        dst: int,
        type_: str,
        statement: str,
    ) -> str:
        return ":".join(
            (
                self._edge_base_signature(connection, src, dst, type_),
                normalize_statement(statement),
            )
        )

    def _edge_base_signature(
        self,
        connection: sqlite3.Connection,
        src: int,
        dst: int,
        type_: str,
    ) -> str:
        endpoints = connection.execute(
            "SELECT id, type, statement FROM nodes WHERE id IN (?, ?)", (src, dst)
        ).fetchall()
        by_id = {int(row["id"]): row for row in endpoints}
        if src not in by_id or dst not in by_id:
            raise ValueError("Edge endpoints must both exist")
        src_row = by_id[src]
        dst_row = by_id[dst]
        return edge_base_tombstone_signature(
            type_,
            str(src_row["type"]),
            str(src_row["statement"]),
            str(dst_row["type"]),
            str(dst_row["statement"]),
        )

    def _is_tombstoned(
        self, connection: sqlite3.Connection, claim_kind: ClaimKind, signature: str
    ) -> bool:
        key = read_verified_tombstone_key(self.data_dir, connection)
        if key is None:
            return False
        row = connection.execute(
            "SELECT 1 FROM tombstones WHERE digest = ? AND claim_kind = ?",
            (tombstone_digest(key, signature), claim_kind),
        ).fetchone()
        return row is not None

    def _tombstone(
        self, connection: sqlite3.Connection, claim_kind: ClaimKind, signature: str
    ) -> None:
        from therapy.memory.store import record_tombstone_key_identity

        key = self._require_tombstone_key(connection)
        record_tombstone_key_identity(connection, key)
        connection.execute(
            """
            INSERT OR IGNORE INTO tombstones (digest, claim_kind, created_at)
            VALUES (?, ?, ?)
            """,
            (tombstone_digest(key, signature), claim_kind, _utc_now()),
        )

    # ------------------------------------------------------------------
    # Boundaries and privacy purge
    # ------------------------------------------------------------------

    def boundaries(self, kind: str | None = None) -> list[dict[str, object]]:
        """Return boundaries, optionally filtered by tier."""
        query = "SELECT id, kind, value, created_at FROM boundaries"
        params: tuple[str, ...] = ()
        if kind is not None:
            if kind not in {"never_store", "never_initiate"}:
                raise ValueError(f"Unknown boundary kind: {kind!r}")
            query += " WHERE kind = ?"
            params = (kind,)
        query += " ORDER BY kind, value"
        with self._connect() as connection:
            return [dict(row) for row in connection.execute(query, params)]

    def _never_store_patterns(self) -> list[str]:
        return [
            str(item["value"]).casefold() for item in self.boundaries("never_store")
        ]

    def never_store_topics(self) -> list[str]:
        """Return owner-configured storage exclusions."""
        return [str(item["value"]) for item in self.boundaries("never_store")]

    def is_never_store(self, text: str) -> bool:
        """Return whether text matches an owner `never_store` boundary."""
        lowered = text.casefold()
        return any(pattern in lowered for pattern in self._never_store_patterns())

    def never_initiate_topics(self) -> list[str]:
        """Return topics assistant must not raise unsolicited."""
        return [str(item["value"]) for item in self.boundaries("never_initiate")]

    def add_boundary(self, kind: str, value: str) -> dict[str, int]:
        """Add boundary and synchronously purge matching data for `never_store`."""
        if kind not in {"never_store", "never_initiate"}:
            raise ValueError(f"Unknown boundary kind: {kind!r}")
        value = value.strip()
        if not value or len(value) > MAX_BOUNDARY_CHARS:
            if kind == "never_store":
                _record_graph_mutation("purge", "rejected")
            raise ValueError(f"Boundary value must contain 1..{MAX_BOUNDARY_CHARS} characters")
        suppression_counts: dict[SuppressionTableClass, int] = {
            "node": 0,
            "edge": 0,
            "file": 0,
            "turn": 0,
        }
        from therapy.memory.store import (
            literal_purge_digest,
            observation_write,
            privacy_history_exists,
            record_tombstone_key_identity,
            stamp_observation_seal,
            tombstone_key_fingerprint,
        )

        try:
            with self._connect() as connection:
                sealed = kind == "never_store" and self._has_observation_state(connection)
                if (
                    sealed and privacy_history_exists(connection)
                    and read_existing_tombstone_key(self.data_dir, connection=connection) is None
                ):
                    # Commit missing-key repair before a later boundary failure can roll it back.
                    self._require_tombstone_key(connection)
                with connection, (
                    observation_write(connection, self.data_dir) if sealed else nullcontext()
                ):
                    if kind == "never_store" and not sealed:
                        connection.execute("BEGIN IMMEDIATE")
                    key = self._require_tombstone_key(connection) if kind == "never_store" else None
                    connection.execute(
                        """
                        INSERT INTO boundaries (kind, value, created_at)
                        VALUES (?, ?, ?)
                        ON CONFLICT(kind, value) DO NOTHING
                        """,
                        (kind, value, _utc_now()),
                    )
                    counts = {
                        "graph_claims_removed": 0,
                        "inbox_rows_removed": 0,
                        "summaries_removed": 0,
                        "research_documents_removed": 0,
                    }
                    if key is not None:
                        record_tombstone_key_identity(connection, key)
                        counts = self._purge_boundary(
                            connection, value, suppression_counts
                        )
                        connection.execute(
                            """
                            INSERT INTO privacy_purge_events (
                                boundary_digest, graph_claims_removed,
                                inbox_rows_removed, summaries_removed,
                                research_documents_removed, created_at
                            ) VALUES (?, ?, ?, ?, ?, ?)
                            """,
                            (
                                literal_purge_digest(key, value),
                                counts["graph_claims_removed"],
                                counts["inbox_rows_removed"],
                                counts["summaries_removed"],
                                counts["research_documents_removed"],
                                _utc_now(),
                            ),
                        )
                        if sealed:
                            stamp_observation_seal(
                                connection, key_fingerprint=tombstone_key_fingerprint(key),
                            )
        except Exception as error:
            if kind == "never_store":
                _record_graph_mutation("purge", _graph_error_outcome(error))
            raise
        if kind == "never_store":
            for table_class, count in suppression_counts.items():
                _record_suppression(table_class, count)
            _record_graph_mutation("purge", "success")
        return counts

    def _purge_boundary(
        self,
        connection: sqlite3.Connection,
        value: str,
        suppression_counts: dict[SuppressionTableClass, int],
    ) -> dict[str, int]:
        pattern = value.casefold()
        node_ids = {
            int(row["id"])
            for row in connection.execute("SELECT id, statement FROM nodes")
            if pattern in str(row["statement"]).casefold()
        }
        node_ids.update(
            int(row["node_id"])
            for row in connection.execute("SELECT node_id, alias FROM node_aliases")
            if pattern in str(row["alias"]).casefold()
        )
        edge_ids = {
            int(row["id"])
            for row in connection.execute("SELECT id, statement FROM edges")
            if pattern in str(row["statement"]).casefold()
        }
        for evidence in connection.execute(
            """
            SELECT claim_kind, claim_id, quote_text FROM claim_evidence
            WHERE quote_text IS NOT NULL
            """
        ):
            if pattern not in str(evidence["quote_text"]).casefold():
                continue
            if evidence["claim_kind"] == "node":
                node_ids.add(int(evidence["claim_id"]))
            else:
                edge_ids.add(int(evidence["claim_id"]))
        if node_ids:
            placeholders = ",".join("?" for _ in node_ids)
            edge_ids.update(
                int(row["id"])
                for row in connection.execute(
                    f"SELECT id FROM edges WHERE src IN ({placeholders}) "
                    f"OR dst IN ({placeholders})",
                    (*node_ids, *node_ids),
                )
            )
        for node_id in node_ids:
            row = connection.execute(
                "SELECT type, statement FROM nodes WHERE id = ?", (node_id,)
            ).fetchone()
            if row is not None:
                self._tombstone(
                    connection,
                    "node",
                    self._node_signature(str(row["type"]), str(row["statement"])),
                )
        for edge_id in edge_ids:
            row = connection.execute(
                "SELECT * FROM edges WHERE id = ?", (edge_id,)
            ).fetchone()
            if row is not None:
                src = int(row["src"])
                dst = int(row["dst"])
                type_ = str(row["type"])
                self._tombstone(
                    connection,
                    "edge",
                    self._edge_signature(
                        connection, src, dst, type_, str(row["statement"])
                    ),
                )
                self._tombstone(
                    connection,
                    "edge",
                    self._edge_base_signature(connection, src, dst, type_),
                )
        if node_ids:
            placeholders = ",".join("?" for _ in node_ids)
            connection.execute(
                f"DELETE FROM pending_insights WHERE claim_kind = 'node' "
                f"AND claim_id IN ({placeholders})",
                tuple(node_ids),
            )
            connection.execute(
                f"DELETE FROM claim_evidence WHERE claim_kind = 'node' "
                f"AND claim_id IN ({placeholders})",
                tuple(node_ids),
            )
            connection.execute(
                f"DELETE FROM lifecycle_events WHERE claim_kind = 'node' "
                f"AND claim_id IN ({placeholders})",
                tuple(node_ids),
            )
            connection.execute(
                f"DELETE FROM semantic_embeddings WHERE entity_kind = 'node' "
                f"AND entity_id IN ({placeholders})",
                tuple(str(node_id) for node_id in node_ids),
            )
            connection.execute(
                f"DELETE FROM nodes WHERE id IN ({placeholders})", tuple(node_ids)
            )
        if edge_ids:
            placeholders = ",".join("?" for _ in edge_ids)
            connection.execute(
                f"DELETE FROM pending_insights WHERE claim_kind = 'edge' "
                f"AND claim_id IN ({placeholders})",
                tuple(edge_ids),
            )
            connection.execute(
                f"DELETE FROM claim_evidence WHERE claim_kind = 'edge' "
                f"AND claim_id IN ({placeholders})",
                tuple(edge_ids),
            )
            connection.execute(
                f"DELETE FROM lifecycle_events WHERE claim_kind = 'edge' "
                f"AND claim_id IN ({placeholders})",
                tuple(edge_ids),
            )
            connection.execute(
                f"DELETE FROM edges WHERE id IN ({placeholders})", tuple(edge_ids)
            )
        inbox_ids = [
            int(row["id"])
            for row in connection.execute("SELECT id, text FROM observation_inbox")
            if pattern in str(row["text"]).casefold()
        ]
        if inbox_ids:
            placeholders = ",".join("?" for _ in inbox_ids)
            connection.execute(
                f"DELETE FROM observation_inbox WHERE id IN ({placeholders})",
                tuple(inbox_ids),
            )
        self._seal_matching_user_turns(connection, pattern)
        summaries_removed = 0
        if self._table_exists(connection, "sessions"):
            for row in connection.execute("SELECT id, summary, title FROM sessions"):
                content = f"{row['summary'] or ''}\n{row['title'] or ''}".casefold()
                if pattern in content:
                    connection.execute(
                        "UPDATE sessions SET summary = NULL, title = NULL WHERE id = ?",
                        (row["id"],),
                    )
                    summaries_removed += 1
        research_removed = self._purge_research(connection, pattern)
        suppression_counts.update(
            {
                "node": len(node_ids),
                "edge": len(edge_ids),
                "file": research_removed,
                "turn": len(inbox_ids) + summaries_removed,
            }
        )
        return {
            "graph_claims_removed": len(node_ids) + len(edge_ids),
            "inbox_rows_removed": len(inbox_ids),
            "summaries_removed": summaries_removed,
            "research_documents_removed": research_removed,
        }

    @staticmethod
    def _table_exists(connection: sqlite3.Connection, table: str) -> bool:
        return (
            connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
                (table,),
            ).fetchone()
            is not None
        )

    def _has_observation_state(self, connection: sqlite3.Connection) -> bool:
        return self._table_exists(connection, "turns") and any(
            str(col["name"]) == "observation_state"
            for col in connection.execute("PRAGMA table_info(turns)")
        )

    def _seal_matching_user_turns(
        self, connection: sqlite3.Connection, pattern: str
    ) -> int:
        """Make unobserved user turns covered by a never_store rule terminal."""
        if not pattern or not self._has_observation_state(connection):
            return 0
        turn_ids = [
            int(row["id"])
            for row in connection.execute(
                """
                SELECT id, text FROM turns
                WHERE role = 'user'
                  AND (observation_state IS NULL OR observation_state IN ('pending', 'purge_unresolved'))
                """
            )
            if pattern in str(row["text"] or "").casefold()
        ]
        if turn_ids:
            placeholders = ",".join("?" for _ in turn_ids)
            connection.execute(
                f"UPDATE turns SET observation_state = 'recorded' WHERE id IN ({placeholders})",
                tuple(turn_ids),
            )
        return len(turn_ids)

    def _purge_research(self, connection: sqlite3.Connection, pattern: str) -> int:
        if not self._table_exists(connection, "research_documents"):
            return 0
        columns = {
            str(row["name"])
            for row in connection.execute("PRAGMA table_info(research_documents)")
        }
        text_columns = [
            name
            for name in (
                "title",
                "source",
                "content",
                "extracted_text",
                "source_title",
                "source_ref",
                "filename",
                "extracted_markdown",
            )
            if name in columns
        ]
        if not text_columns:
            return 0
        matched: list[object] = []
        for row in connection.execute("SELECT * FROM research_documents"):
            block_match = False
            if self._table_exists(connection, "research_blocks"):
                block_match = any(
                    pattern in str(block["text"]).casefold()
                    for block in connection.execute(
                        "SELECT text FROM research_blocks WHERE doc_id = ?",
                        (row["id"],),
                    )
                )
            if block_match or any(
                pattern in str(row[name] or "").casefold() for name in text_columns
            ):
                matched.append(row["id"])
        if matched:
            if "artifact_path" in columns:
                artifact_root = (self.data_dir / "research" / "sources").resolve()
                for document_id in matched:
                    row = connection.execute(
                        "SELECT artifact_path FROM research_documents WHERE id = ?",
                        (document_id,),
                    ).fetchone()
                    if row is not None and row["artifact_path"]:
                        artifact = (self.data_dir / str(row["artifact_path"])).resolve()
                        if artifact.is_relative_to(artifact_root):
                            artifact.unlink(missing_ok=True)
            placeholders = ",".join("?" for _ in matched)
            connection.execute(
                f"DELETE FROM research_documents WHERE id IN ({placeholders})",
                tuple(matched),
            )
        return len(matched)

    def remove_boundary(self, kind: str, value: str) -> bool:
        """Remove one boundary."""
        from therapy.memory.store import literal_purge_digest

        with self._connect() as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            removed = connection.execute(
                "DELETE FROM boundaries WHERE kind = ? AND value = ?", (kind, value)
            ).rowcount > 0
            if removed and kind == "never_store":
                self._seal_matching_user_turns(connection, value.casefold())
                key = read_verified_tombstone_key(self.data_dir, connection)
                if key is None:
                    return True
                digests = {
                    literal_purge_digest(key, value),
                    tombstone_digest(key, f"boundary:{value}"),
                }
                # Several active rules can share a folded or whitespace-normalized digest.
                for row in connection.execute("SELECT value FROM boundaries WHERE kind = 'never_store'"):
                    active = str(row[0])
                    digests.discard(literal_purge_digest(key, active))
                    digests.discard(tombstone_digest(key, f"boundary:{active}"))
                withdrawn_at = _utc_now()
                connection.executemany(
                    "UPDATE privacy_purge_events SET withdrawn_at = ? "
                    "WHERE boundary_digest = ? AND withdrawn_at IS NULL",
                    [(withdrawn_at, digest) for digest in digests],
                )
        return removed

    # ------------------------------------------------------------------
    # Inbox and distillation runs
    # ------------------------------------------------------------------

    def add_observation(
        self,
        text: str,
        *,
        session_id: str | None = None,
        language: str | None = None,
        client_turn_id: str | None = None,
        require_stored_session: bool = False,
        expected_generation: str | None = None,
        adopt_unkeyed: bool = False,
        source_turn_id: int | None = None,
        require_pending_source_turn: bool = False,
        busy_timeout_ms: int | None = None,
    ) -> int | None:
        """Append or resolve a session-scoped observation unless blocked.

        A legacy source turn (NULL observation_state) settles against the rows of
        its words no turn is known to own, whatever `adopt_unkeyed` says.
        """
        del adopt_unkeyed
        text = text.strip()
        if not text or len(text) > MAX_QUOTE_CHARS:
            return None
        from therapy.memory.store import (
            PURGE_UNRESOLVED,
            ensure_observation_sources,
            observation_write,
        )

        def _mark_turn_recorded(
            connection: sqlite3.Connection, source: int | None, has_obs_state: bool
        ) -> None:
            if source is None or not has_obs_state:
                return
            connection.execute(
                "UPDATE turns SET observation_state = 'recorded' WHERE id = ?",
                (source,),
            )

        def _link(
            connection: sqlite3.Connection, observation: int, source: int | None, linked: bool
        ) -> None:
            if source is not None and linked and session_id is not None:
                connection.execute(
                    "INSERT OR IGNORE INTO observation_sources (observation_id, turn_id) "
                    "VALUES (?, ?)",
                    (observation, source),
                )

        with self._connect() as connection, sqlite_busy_timeout(connection, busy_timeout_ms):
            has_obs_state = self._has_observation_state(connection)
            with connection, (
                observation_write(connection, self.data_dir) if has_obs_state else nullcontext()
            ):
                if not has_obs_state:
                    connection.execute("BEGIN IMMEDIATE")
                if expected_generation is not None:
                    from therapy.database import owner_generation

                    if owner_generation(connection) != expected_generation:
                        return None
                if require_stored_session and session_id is not None:
                    session_row = connection.execute(
                        "SELECT 1 FROM sessions WHERE id = ?",
                        (session_id,),
                    ).fetchone()
                    if session_row is None:
                        return None
                linked = ensure_observation_sources(connection)
                source = source_turn_id
                legacy_source = False
                if source is None and client_turn_id is not None and has_obs_state:
                    owner_row = connection.execute(
                        "SELECT id FROM turns WHERE client_turn_id = ? AND role = 'user'",
                        (client_turn_id,),
                    ).fetchone()
                    if owner_row is not None:
                        source = int(owner_row["id"])
                if source is not None and has_obs_state:
                    turn_row = connection.execute(
                        "SELECT session_id, observation_state FROM turns WHERE id = ?",
                        (source,),
                    ).fetchone()
                    if turn_row is None:
                        return None
                    if (
                        session_id is not None
                        and str(turn_row["session_id"]) != session_id
                    ):
                        return None
                    obs_state = (
                        str(turn_row["observation_state"])
                        if turn_row["observation_state"] is not None
                        else None
                    )
                    if obs_state == PURGE_UNRESOLVED:
                        return None
                    if obs_state == "recorded":
                        if client_turn_id is not None:
                            done_obs = connection.execute(
                                "SELECT id FROM observation_inbox WHERE client_turn_id = ?",
                                (client_turn_id,),
                            ).fetchone()
                            if done_obs is not None:
                                return cast(int, done_obs["id"])
                        return None
                    if require_pending_source_turn and obs_state != "pending":
                        return None
                    legacy_source = obs_state is None
                if has_obs_state and (source is not None or session_id is not None):
                    self._drain_pending_turns_tx(
                        connection,
                        session_id=session_id if source is None else None,
                        before_turn_id=source,
                    )
                boundary_rows = connection.execute(
                    "SELECT value FROM boundaries WHERE kind = 'never_store'"
                ).fetchall()
                lowered = text.casefold()
                if any(str(r["value"]).casefold() in lowered for r in boundary_rows):
                    _record_suppression("turn")
                    _mark_turn_recorded(connection, source, has_obs_state)
                    return None
                if legacy_source and source is not None and session_id is not None and linked:
                    settled, resolved = self._settle_legacy_observation(
                        connection, source, session_id, text, language
                    )
                    if settled:
                        return resolved
                cursor = connection.execute(
                    """
                    INSERT INTO observation_inbox
                        (session_id, text, language, client_turn_id, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(client_turn_id) WHERE client_turn_id IS NOT NULL
                    DO NOTHING
                    RETURNING id
                    """,
                    (session_id, text, language, client_turn_id, _utc_now()),
                )
                inserted = cursor.fetchone()
                if inserted is not None:
                    _mark_turn_recorded(connection, source, has_obs_state)
                    _link(connection, cast(int, inserted["id"]), source, linked)
                    return cast(int, inserted["id"])
                if client_turn_id is None:
                    raise RuntimeError("SQLite did not return an observation id")
                existing = connection.execute(
                    "SELECT id FROM observation_inbox WHERE client_turn_id = ?",
                    (client_turn_id,),
                ).fetchone()
                if existing is None:
                    raise RuntimeError(
                        "SQLite did not resolve the existing observation id"
                    )
                _mark_turn_recorded(connection, source, has_obs_state)
                _link(connection, cast(int, existing["id"]), source, linked)
                return cast(int, existing["id"])

    def _settle_legacy_observation(
        self,
        connection: sqlite3.Connection,
        source: int,
        session_id: str,
        text: str,
        language: str | None,
    ) -> tuple[bool, int | None]:
        """Settle a legacy turn against same-words rows no turn is known to own.

        Older builds wrote these rows without naming their turn. A row is given an
        owner only when every maximum matching of turns to the rows written at or
        after them uses that pairing. Otherwise rows stay unowned and the count
        decides: a turn that some maximum matching leaves without a row inserts its
        own; one every maximum matching covers is recorded without a new row.
        Returns (True, id) when settled here, (False, None) when the caller inserts.
        """
        from therapy.memory.store import privacy_history_exists

        turns = [
            row
            for row in connection.execute(
                """
                SELECT id, ts, modality, client_turn_id, observation_state, text,
                    EXISTS (SELECT 1 FROM ambiguous_observation_turns WHERE turn_id = turns.id)
                    AS ambiguous
                FROM turns
                WHERE role = 'user' AND session_id = ? AND language IS ?
                ORDER BY id ASC
                """,
                (session_id, language),
            ).fetchall()
            if str(row["text"] or "").strip() == text
        ]
        rows = [
            row
            for row in connection.execute(
                """
                SELECT id, created_at, client_turn_id, text,
                    EXISTS (
                        SELECT 1 FROM ambiguous_observations WHERE observation_id = observation_inbox.id
                    ) AS ambiguous
                FROM observation_inbox
                WHERE session_id = ? AND language IS ?
                ORDER BY id ASC
                """,
                (session_id, language),
            ).fetchall()
            if str(row["text"] or "").strip() == text
        ]
        linked_rows: dict[int, int] = {
            int(link["observation_id"]): int(link["turn_id"])
            for link in connection.execute(
                """
                SELECT observation_sources.observation_id, observation_sources.turn_id
                FROM observation_sources
                JOIN turns ON turns.id = observation_sources.turn_id
                WHERE turns.session_id = ?
                """,
                (session_id,),
            )
        }
        linked_turns = {turn: row for row, turn in linked_rows.items()}

        def keyed_row(turn: sqlite3.Row) -> int | None:
            own = cast(str | None, turn["client_turn_id"])
            key = self._pending_turn_key(
                session_id, int(turn["id"]), str(turn["modality"]), own
            )
            names = [name for name in (key, own) if name is not None]
            if not names:
                return None
            found = connection.execute(
                f"SELECT id FROM observation_inbox WHERE client_turn_id IN ({','.join('?' for _ in names)})",  # noqa: S608 - placeholders only
                names,
            ).fetchone()
            return None if found is None else int(found["id"])

        own_turn = next((turn for turn in turns if int(turn["id"]) == source), None)
        own_key = (
            None
            if own_turn is None
            else self._pending_turn_key(
                session_id, source, str(own_turn["modality"]),
                cast(str | None, own_turn["client_turn_id"]),
            )
        )
        own_row = linked_turns.get(source)
        if own_row is not None and not any(
            int(row["id"]) == own_row
            and (row["client_turn_id"] is None or row["client_turn_id"] == own_key)
            for row in rows
        ):
            connection.execute("DELETE FROM observation_sources WHERE turn_id = ?", (source,))
            if own_key is not None:
                connection.execute(
                    "UPDATE observation_inbox SET client_turn_id = NULL "
                    "WHERE id = ? AND client_turn_id = ?",
                    (own_row, own_key),
                )
            del linked_rows[own_row]
            del linked_turns[source]
            own_row = None
        if own_row is None and own_turn is not None:
            own_row = keyed_row(own_turn)
        if own_row is not None:
            if own_key is not None and connection.execute(
                "SELECT 1 FROM observation_inbox WHERE client_turn_id = ?", (own_key,)
            ).fetchone() is None:
                connection.execute(
                    "UPDATE observation_inbox SET client_turn_id = ? "
                    "WHERE id = ? AND client_turn_id IS NULL",
                    (own_key, own_row),
                )
            connection.execute(
                "UPDATE turns SET observation_state = 'recorded' WHERE id = ?", (source,)
            )
            connection.execute(
                "INSERT OR IGNORE INTO observation_sources (observation_id, turn_id) VALUES (?, ?)",
                (own_row, source),
            )
            return True, own_row

        unowned = [
            row
            for row in rows
            if row["client_turn_id"] is None and int(row["id"]) not in linked_rows
        ]
        last_purge: str | None = None
        if privacy_history_exists(connection) and self._table_exists(
            connection, "privacy_purge_events"
        ):
            purge_row = connection.execute(
                "SELECT MAX(created_at) FROM privacy_purge_events"
            ).fetchone()
            last_purge = None if purge_row is None else cast(str | None, purge_row[0])
        open_turns: list[sqlite3.Row] = []
        settled_turns: list[sqlite3.Row] = []
        keyed_writes: dict[int, tuple[int, str]] = {}
        keyed_ids = {int(row["id"]) for row in rows if row["client_turn_id"] is not None}
        ambiguous_rows = [row for row in unowned if row["ambiguous"]]
        for turn in turns:
            turn_id = int(turn["id"])
            known_row = linked_turns.get(turn_id) or keyed_row(turn)
            if known_row is not None:
                if known_row in keyed_ids:
                    keyed_writes[turn_id] = known_row, str(turn["ts"])
                continue
            if turn["observation_state"] is None:
                open_turns.append(turn)
            elif turn["observation_state"] == "recorded" and (
                (turn["ambiguous"] and ambiguous_rows)
                or (turn["modality"] == "voice" and turn["client_turn_id"] is None)
            ) and (
                last_purge is None or str(turn["ts"]) >= last_purge
                or any(str(row["created_at"]) >= str(turn["ts"]) for row in unowned)
            ):
                settled_turns.append(turn)
        if not any(int(turn["id"]) == source for turn in open_turns):
            return False, None
        competing = sorted([*open_turns, *settled_turns], key=lambda turn: int(turn["id"]))
        competing_ids = {int(turn["id"]) for turn in competing}.union(keyed_writes)
        stamps = [str(turn["ts"]) for turn in turns if int(turn["id"]) in competing_ids]
        # A clock that moved back makes no turn's window trustworthy: any turn
        # may have written any of these rows.
        rolled_back = any(
            earlier > later for earlier, later in zip(stamps, stamps[1:], strict=False)
        ) or any(str(row["created_at"]) < min(stamps) for row in unowned)
        adjacency: dict[int, list[int]] = {
            int(turn["id"]): [
                int(row["id"])
                for row in (ambiguous_rows if turn["ambiguous"] else unowned)
                if rolled_back or str(row["created_at"]) >= str(turn["ts"])
            ]
            for turn in competing
        }
        keys = {
            int(turn["id"]): self._pending_turn_key(
                session_id,
                int(turn["id"]),
                str(turn["modality"]),
                cast(str | None, turn["client_turn_id"]),
            )
            for turn in open_turns
        }
        open_ids = [int(turn["id"]) for turn in open_turns]

        def record_ambiguous(turn_ids: Sequence[int]) -> None:
            values = [(turn_id,) for turn_id in turn_ids]
            connection.executemany(
                "INSERT OR IGNORE INTO ambiguous_observation_turns (turn_id) VALUES (?)",
                values,
            )
            connection.executemany(
                "UPDATE turns SET observation_state = 'recorded' WHERE id = ?",
                values,
            )

        size = _matching_size(adjacency, adjacency)
        assignable = {int(row["id"]) for row in unowned if not row["ambiguous"]}
        # An older retry could insert its keyed row even after writing an unkeyed
        # one. The later row proves delivery, but cannot prove who wrote the first.
        possibly_retried = {
            int(row["id"])
            for row in unowned
            if any(
                int(row["id"]) < keyed_id and (rolled_back or str(row["created_at"]) >= ts)
                for keyed_id, ts in keyed_writes.values()
            )
        }
        forced = [
            (turn_id, row_id)
            for turn_id in open_ids
            for row_id in adjacency[turn_id]
            if row_id in assignable and row_id not in possibly_retried
            and _matching_size(adjacency, adjacency, skip_edge=(turn_id, row_id)) < size
        ]
        taken = {row_id for _, row_id in forced}
        connection.executemany(
            "INSERT OR IGNORE INTO ambiguous_observations (observation_id) VALUES (?)",
            [(row_id,) for row_id in assignable - taken],
        )
        adopted: int | None = None
        for turn_id, row_id in forced:
            key = keys[turn_id]
            if key is not None:
                connection.execute(
                    "UPDATE observation_inbox SET client_turn_id = ? "
                    "WHERE id = ? AND client_turn_id IS NULL",
                    (key, row_id),
                )
            connection.execute(
                "INSERT OR IGNORE INTO observation_sources (observation_id, turn_id) VALUES (?, ?)",
                (row_id, turn_id),
            )
            connection.execute(
                "UPDATE turns SET observation_state = 'recorded' WHERE id = ?", (turn_id,),
            )
            if turn_id == source:
                adopted = row_id
        if adopted is not None:
            return True, adopted
        adopted_turns = {turn_id for turn_id, _ in forced}
        remaining = {
            turn_id: [row_id for row_id in rows_of if row_id not in taken]
            for turn_id, rows_of in adjacency.items()
            if turn_id not in adopted_turns
        }
        open_ids = [turn_id for turn_id in open_ids if turn_id in remaining]
        size = _matching_size(remaining, remaining)
        others = [turn_id for turn_id in remaining if turn_id != source]
        if _matching_size(remaining, others) == size:
            # Some maximum matching leaves this turn without a row: it inserts its
            # own. Turns whose whole component the rows still cover are done.
            for component in _components(remaining, others):
                if _matching_size(remaining, component) == len(component):
                    record_ambiguous([turn_id for turn_id in component if turn_id in open_ids])
            return False, None
        record_ambiguous(
            [
                turn_id
                for turn_id in open_ids
                if _matching_size(
                    remaining, [other for other in remaining if other != turn_id]
                )
                < size
            ]
        )
        return True, None

    @staticmethod
    def _pending_turn_key(
        session_id: str, turn_id: int, modality: str, client_turn_id: str | None
    ) -> str | None:
        """The key the turn's live writer uses; None for an unnamed voice turn."""
        if modality == "voice":
            return client_turn_id
        if (client_turn_id or "").startswith("webrtc-text:"):
            return client_turn_id
        return f"http-turn:{session_id}:{turn_id}"

    @staticmethod
    def observation_matches_turn(
        observation: Mapping[str, object], turn: Mapping[str, object]
    ) -> bool:
        """Whether an archived observation agrees with the turn it names."""
        sid, tid, own_key = turn.get("session_id"), turn.get("id"), turn.get("client_turn_id")
        if not isinstance(sid, str) or type(tid) is not int:
            return False
        key = observation.get("client_turn_id")
        return (
            observation.get("session_id") == sid
            and str(observation.get("text") or "").strip() == str(turn.get("text") or "").strip()
            and observation.get("language") == turn.get("language")
            and (
                key is None or key == UserModel._pending_turn_key(
                    sid, tid, str(turn.get("modality")), own_key if isinstance(own_key, str) else None,
                )
            )
        )

    def _drain_pending_turns_tx(
        self,
        connection: sqlite3.Connection,
        *,
        session_id: str | None = None,
        before_turn_id: int | None = None,
    ) -> int:
        """Record earlier pending turn observations in turn order inside the caller's write."""
        if before_turn_id is not None:
            rows = connection.execute(
                """
                SELECT id, session_id, text, language, modality, client_turn_id FROM turns
                WHERE role = 'user' AND observation_state = 'pending' AND id < ?
                ORDER BY id ASC
                """,
                (before_turn_id,),
            ).fetchall()
        elif session_id is not None:
            rows = connection.execute(
                """
                SELECT id, session_id, text, language, modality, client_turn_id FROM turns
                WHERE role = 'user' AND observation_state = 'pending' AND session_id = ?
                ORDER BY id ASC
                """,
                (session_id,),
            ).fetchall()
        else:
            rows = connection.execute(
                """
                SELECT id, session_id, text, language, modality, client_turn_id FROM turns
                WHERE role = 'user' AND observation_state = 'pending'
                ORDER BY id ASC
                """
            ).fetchall()
        if not rows:
            return 0
        from therapy.memory.store import ensure_observation_sources

        linked = ensure_observation_sources(connection)
        patterns = [
            str(row["value"]).casefold()
            for row in connection.execute(
                "SELECT value FROM boundaries WHERE kind = 'never_store'"
            )
            if row["value"]
        ]
        drained = 0
        for row in rows:
            turn_id = int(row["id"])
            sid = str(row["session_id"])
            own_key = cast(str | None, row["client_turn_id"])
            key = self._pending_turn_key(sid, turn_id, str(row["modality"]), own_key)
            cleaned = str(row["text"] or "").strip()
            lowered = cleaned.casefold()
            if any(pattern in lowered for pattern in patterns):
                _record_suppression("turn")
            elif (
                cleaned
                and len(cleaned) <= MAX_QUOTE_CHARS
                and connection.execute(
                    "SELECT 1 FROM sessions WHERE id = ?", (sid,)
                ).fetchone()
                is not None
                # An unnamed voice turn has no key to check; marking it recorded
                # in this transaction keeps it to one row.
                and (
                    key is None
                    or connection.execute(
                        "SELECT 1 FROM observation_inbox WHERE client_turn_id IN (?, ?)",
                        (key, own_key),
                    ).fetchone()
                    is None
                )
            ):
                inserted = connection.execute(
                    """
                    INSERT INTO observation_inbox
                        (session_id, text, language, client_turn_id, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(client_turn_id) WHERE client_turn_id IS NOT NULL
                    DO NOTHING
                    RETURNING id
                    """,
                    (sid, cleaned, row["language"], key, _utc_now()),
                ).fetchone()
                if inserted is not None and linked:
                    connection.execute(
                        "INSERT OR IGNORE INTO observation_sources (observation_id, turn_id) "
                        "VALUES (?, ?)",
                        (int(inserted["id"]), turn_id),
                    )
                drained += 1
            connection.execute(
                "UPDATE turns SET observation_state = 'recorded' WHERE id = ?",
                (turn_id,),
            )
        return drained

    def drain_pending_turn_observations(
        self,
        *,
        before_turn_id: int | None = None,
        expected_generation: str | None = None,
        busy_timeout_ms: int | None = None,
    ) -> int:
        """Deliver durable pending turn observations surviving crashes or retry exhaustion."""
        from therapy.database import owner_generation

        pending_rows: list[tuple[int, str, str, str | None, str, str | None]] = []
        effective_generation: str | None = expected_generation
        with self._connect() as connection, sqlite_busy_timeout(connection, busy_timeout_ms):
            connection.execute("BEGIN")
            try:
                if not self._has_observation_state(connection):
                    return 0
                read_generation = owner_generation(connection)
                if (
                    expected_generation is not None
                    and read_generation != expected_generation
                ):
                    return 0
                effective_generation = expected_generation or read_generation
                rows = connection.execute(
                    """
                    SELECT id, session_id, text, language, modality, client_turn_id FROM turns
                    WHERE role = 'user' AND observation_state = 'pending'
                      AND (? IS NULL OR id < ?)
                    ORDER BY id ASC
                    """,
                    (before_turn_id, before_turn_id),
                ).fetchall()
                for row in rows:
                    pending_rows.append(
                        (
                            int(row["id"]),
                            str(row["session_id"]),
                            str(row["text"] or ""),
                            str(row["language"]) if row["language"] is not None else None,
                            str(row["modality"]),
                            cast(str | None, row["client_turn_id"]),
                        )
                    )
            finally:
                if connection.in_transaction:
                    connection.rollback()
        # Each write first records every earlier pending turn in its own
        # transaction, so the inbox keeps turn order whichever writer runs first.
        drained = 0
        for tid, sid, text, lang, modality, own_key in pending_rows:
            self.add_observation(
                text,
                session_id=sid,
                language=lang,
                client_turn_id=self._pending_turn_key(sid, tid, modality, own_key),
                require_stored_session=True,
                expected_generation=effective_generation,
                source_turn_id=tid,
                require_pending_source_turn=True,
                busy_timeout_ms=busy_timeout_ms,
            )
            drained += 1
        return drained

    @staticmethod
    def synthesize_pending_turn_observations(
        raw_turns: Sequence[Mapping[str, object]],
        inbox_rows: Sequence[Mapping[str, object]],
        boundary_rows: Sequence[Mapping[str, object]],
        links: dict[int, int] | None = None,
    ) -> list[dict[str, object]]:
        """Materialize unresolved pending turn observations from one consistent snapshot.

        `links` receives each materialized observation id and the turn it came from.
        """
        existing_keys: set[str] = {
            str(row["client_turn_id"])
            for row in inbox_rows
            if row.get("client_turn_id") is not None
        }
        existing_ids: list[int] = [
            raw_id
            for row in inbox_rows
            if isinstance((raw_id := row.get("id")), int) and not isinstance(raw_id, bool)
        ]
        next_id = max(existing_ids, default=0) + 1
        suppressed_values = [
            str(row["value"]).casefold()
            for row in boundary_rows
            if row.get("kind") == "never_store" and row.get("value")
        ]
        pending_turns = sorted(
            (
                turn
                for turn in raw_turns
                if turn.get("role") == "user"
                and turn.get("observation_state") == "pending"
                and type(turn.get("id")) is int
            ),
            key=lambda turn: cast(int, turn.get("id")),
        )
        synthesized: list[dict[str, object]] = []
        for turn in pending_turns:
            tid = cast(int, turn.get("id"))
            sid = turn.get("session_id")
            if not isinstance(sid, str):
                continue
            raw_key = turn.get("client_turn_id")
            own_key = raw_key if isinstance(raw_key, str) else None
            key = UserModel._pending_turn_key(sid, tid, str(turn.get("modality")), own_key)
            if (key is not None and key in existing_keys) or (
                own_key is not None and own_key in existing_keys
            ):
                continue
            cleaned = str(turn.get("text") or "").strip()
            if not cleaned or len(cleaned) > MAX_QUOTE_CHARS:
                continue
            lowered = cleaned.casefold()
            if any(val in lowered for val in suppressed_values):
                continue
            if key is not None:
                existing_keys.add(key)
            synthesized.append(
                {
                    "id": next_id,
                    "session_id": sid,
                    "text": cleaned,
                    "language": turn.get("language"),
                    "client_turn_id": key,
                    "created_at": str(turn.get("ts") or _utc_now()),
                    "processed_at": None,
                    "distillation_run_id": None,
                }
            )
            if links is not None:
                links[next_id] = tid
            next_id += 1
        return synthesized

    def pending_observations(
        self,
        session_id: str | None = None,
        *,
        include_processed: bool = False,
    ) -> list[dict[str, object]]:
        """Return unconsumed observations, scoped to session when provided."""
        clauses: list[str] = []
        params: list[object] = []
        if session_id is not None:
            clauses.append("session_id = ?")
            params.append(session_id)
        if not include_processed:
            clauses.append("processed_at IS NULL")
        query = (
            "SELECT id, session_id, text, language, created_at, processed_at, "
            "distillation_run_id FROM observation_inbox"
        )
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY id"
        from therapy.memory.store import observation_seal_current, observation_write

        with self._connect() as connection:
            connection.execute("BEGIN")
            try:
                if not self._has_observation_state(connection) or observation_seal_current(
                    connection, self.data_dir,
                ):
                    return [dict(row) for row in connection.execute(query, tuple(params))]
            finally:
                connection.rollback()
            with observation_write(connection, self.data_dir):
                return [dict(row) for row in connection.execute(query, tuple(params))]

    def mark_observations_processed(
        self, ids: Sequence[int], *, run_id: str | None = None
    ) -> None:
        """Mark observations consumed; retained for audit until pruning."""
        if not ids:
            return
        placeholders = ",".join("?" for _ in ids)
        with self._connect() as connection:
            with connection:
                connection.execute(
                    f"UPDATE observation_inbox SET processed_at = ?, "
                    f"distillation_run_id = ? WHERE id IN ({placeholders})",
                    (_utc_now(), run_id, *ids),
                )

    def prune_processed_observations(self, *, older_than_days: int = 30) -> int:
        """Delete processed inbox audit rows after bounded retention."""
        if older_than_days < 1:
            raise ValueError("older_than_days must be >= 1")
        threshold = (datetime.now(UTC) - timedelta(days=older_than_days)).isoformat()
        with self._connect() as connection:
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                expired = connection.execute(
                    "SELECT id, session_id, text, language, client_turn_id "
                    "FROM observation_inbox "
                    "WHERE processed_at IS NOT NULL AND processed_at < ?",
                    (threshold,),
                ).fetchall()
                linked = (
                    {
                        int(row[0])
                        for row in connection.execute(
                            "SELECT observation_id FROM observation_sources"
                        )
                    }
                    if self._table_exists(connection, "observation_sources")
                    else set[int]()
                )
                def group(row: sqlite3.Row) -> tuple[str, str, str | None]:
                    return (
                        str(row["session_id"]), str(row["text"] or "").strip(),
                        cast(str | None, row["language"]),
                    )

                open_groups: set[tuple[str, str, str | None]] = set()
                if self._has_observation_state(connection):
                    open_groups = {
                        group(row)
                        for row in connection.execute(
                            "SELECT session_id, text, language FROM turns "
                            "WHERE role = 'user' AND observation_state IS NULL"
                        )
                    }
                # An unowned row stays while a legacy turn of its words may still
                # settle against it. An expiring keyed retry can also be evidence
                # that an earlier unowned row has more than one possible writer.
                doomed: list[int] = []
                retired_retries: dict[tuple[str, str, str | None], int] = {}
                for row in expired:
                    row_id = int(row["id"])
                    cohort = group(row)
                    if row["client_turn_id"] is not None and cohort in open_groups:
                        retired_retries[cohort] = max(row_id, retired_retries.get(cohort, 0))
                    if row["client_turn_id"] is not None or row_id in linked or cohort not in open_groups:
                        doomed.append(row_id)
                if retired_retries:
                    from therapy.memory.store import ensure_observation_sources

                    ensure_observation_sources(connection)
                    connection.executemany(
                        "INSERT OR IGNORE INTO ambiguous_observations (observation_id) VALUES (?)",
                        [
                            (row_id,)
                            for row in connection.execute(
                                "SELECT id, session_id, text, language FROM observation_inbox "
                                "WHERE client_turn_id IS NULL AND id < ?",
                                (max(retired_retries.values()),),
                            )
                            if (row_id := int(row["id"])) not in linked
                            and row_id < retired_retries.get(group(row), 0)
                        ],
                    )
                for start in range(0, len(doomed), 500):
                    chunk = doomed[start : start + 500]
                    connection.execute(
                        f"DELETE FROM observation_inbox WHERE id IN ({','.join('?' for _ in chunk)})",  # noqa: S608 - placeholders only
                        chunk,
                    )
        return len(doomed)

    # ------------------------------------------------------------------
    # Evidence and claim writes
    # ------------------------------------------------------------------

    def _validate_content(self, statement: str, quotes: Sequence[GraphQuote]) -> str:
        statement = statement.strip()
        if not statement or len(statement) > _MAX_STATEMENT_CHARS:
            raise ValueError("statement must contain 1..4000 characters")
        if self.is_never_store(statement):
            raise PermissionError("statement matches a never_store boundary")
        for quote in quotes:
            text = quote.get("text", "").strip()
            language = quote.get("language", "").strip()
            if not text or len(text) > MAX_QUOTE_CHARS or not language:
                raise ValueError("quotes require bounded text and language")
            if self.is_never_store(text):
                raise PermissionError("quote matches a never_store boundary")
        return statement

    def _insert_evidence(
        self,
        connection: sqlite3.Connection,
        *,
        claim_kind: ClaimKind,
        claim_id: int,
        source_type: str,
        session_id: str | None,
        quote: GraphQuote | None,
        extractor_version: str,
        evidence_key: str,
    ) -> bool:
        quote_text = quote["text"].strip() if quote is not None else None
        language = quote["language"].strip() if quote is not None else None
        turn_id = quote.get("turn_id") if quote is not None else None
        observed_at = (
            quote.get("observed_at", _utc_now()) if quote is not None else _utc_now()
        )
        cursor = connection.execute(
            """
            INSERT OR IGNORE INTO claim_evidence (
                id, claim_kind, claim_id, source_type, source_session_id,
                source_turn_id, observed_at, language, quote_text,
                source_state, extractor_version, evidence_key
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'active', ?, ?)
            """,
            (
                uuid4().hex,
                claim_kind,
                claim_id,
                source_type,
                session_id,
                turn_id,
                observed_at,
                language,
                quote_text,
                extractor_version,
                evidence_key,
            ),
        )
        return cursor.rowcount > 0

    def _refresh_counts(
        self, connection: sqlite3.Connection, claim_kind: ClaimKind, claim_id: int
    ) -> None:
        table = "nodes" if claim_kind == "node" else "edges"
        row = connection.execute(
            """
            SELECT count(*) AS total,
                   count(DISTINCT coalesce(source_session_id, source_marker)) AS sessions,
                   sum(CASE WHEN source_state = 'active' THEN 1 ELSE 0 END) AS auditable,
                   count(DISTINCT CASE WHEN source_state = 'active'
                                      THEN source_session_id END) AS auditable_sessions
            FROM claim_evidence
            WHERE claim_kind = ? AND claim_id = ?
            """,
            (claim_kind, claim_id),
        ).fetchone()
        connection.execute(
            f"""
            UPDATE {table}
            SET n_occurrences = ?, n_sessions = ?,
                n_auditable_occurrences = ?, n_auditable_sessions = ?
            WHERE id = ?
            """,
            (
                int(row["total"] or 0),
                int(row["sessions"] or 0),
                int(row["auditable"] or 0),
                int(row["auditable_sessions"] or 0),
                claim_id,
            ),
        )

    def _revalidation_due(self, type_: str, seen_at: str) -> str | None:
        days = {"thread": 14, "pattern": 56, "strategy": 90}.get(type_)
        if days is None:
            return None
        return (_parse_timestamp(seen_at) + timedelta(days=days)).isoformat()

    def upsert_node(
        self,
        type_: str,
        statement: str,
        *,
        source: str = "conversation",
        quotes: list[GraphQuote] | None = None,
        session_id: str | None = None,
        never_initiate: bool = False,
        extractor_version: str = "application-v1",
        evidence_key: str | None = None,
    ) -> int | None:
        """Insert/reinforce inferred claim; source authority stays application-owned."""
        try:
            if source == "user-stated":
                raise ValueError("Use add_user_statement for trusted direct knowledge")
            if source not in {"conversation", "ser"}:
                raise ValueError(f"Unknown source: {source!r}")
            node_id = self._upsert_node(
                type_,
                statement,
                source=source,
                quotes=quotes or [],
                session_id=session_id,
                never_initiate=never_initiate,
                extractor_version=extractor_version,
                evidence_key=evidence_key,
                direct=False,
            )
        except (PermissionError, ValueError):
            _record_graph_mutation("add_node", "rejected")
            raise
        except Exception as error:
            _record_graph_mutation("add_node", _graph_error_outcome(error))
            raise
        _record_graph_mutation(
            "add_node", "success" if node_id is not None else "rejected"
        )
        return node_id

    def add_user_statement(
        self,
        type_: str,
        statement: str,
        *,
        session_id: str | None = None,
        quote: GraphQuote | None = None,
        never_initiate: bool = False,
    ) -> int | None:
        """Store explicit owner statement as confirmed through trusted path."""
        try:
            node_id = self._upsert_node(
                type_,
                statement,
                source="user-stated",
                quotes=[quote] if quote is not None else [],
                session_id=session_id,
                never_initiate=never_initiate,
                extractor_version="direct-user-stated-v1",
                evidence_key=None,
                direct=True,
            )
        except (PermissionError, ValueError):
            _record_graph_mutation("add_node", "rejected")
            raise
        except Exception as error:
            _record_graph_mutation("add_node", _graph_error_outcome(error))
            raise
        _record_graph_mutation(
            "add_node", "success" if node_id is not None else "rejected"
        )
        return node_id

    def _upsert_node(
        self,
        type_: str,
        statement: str,
        *,
        source: str,
        quotes: list[GraphQuote],
        session_id: str | None,
        never_initiate: bool,
        extractor_version: str,
        evidence_key: str | None,
        direct: bool,
    ) -> int | None:
        node_type = canonical_node_type(type_)
        try:
            statement = self._validate_content(statement, quotes)
        except PermissionError:
            _record_suppression("node")
            return None
        with self._connect() as connection:
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                return self._upsert_node_tx(
                    connection,
                    node_type,
                    statement,
                    source=source,
                    quotes=quotes,
                    session_id=session_id,
                    never_initiate=never_initiate,
                    extractor_version=extractor_version,
                    evidence_key=evidence_key,
                    direct=direct,
                )

    def _upsert_node_tx(
        self,
        connection: sqlite3.Connection,
        node_type: str,
        statement: str,
        *,
        source: str,
        quotes: list[GraphQuote],
        session_id: str | None,
        never_initiate: bool,
        extractor_version: str,
        evidence_key: str | None,
        direct: bool,
    ) -> int | None:
        signature = self._node_signature(node_type, statement)
        if self._is_tombstoned(connection, "node", signature):
            return None
        now = _utc_now()
        row = connection.execute(
            "SELECT * FROM nodes WHERE type = ? AND statement_key = ?",
            (node_type, normalize_statement(statement)),
        ).fetchone()
        if row is None:
            status = "confirmed" if direct else "observation"
            cursor = connection.execute(
                """
                INSERT INTO nodes (
                    type, statement, statement_key, status, source,
                    never_initiate, user_edited, first_seen, last_seen,
                    revalidation_due_at
                ) VALUES (?, ?, ?, ?, ?, ?, 0, ?, ?, ?)
                """,
                (
                    node_type,
                    statement,
                    normalize_statement(statement),
                    status,
                    source,
                    int(never_initiate),
                    now,
                    now,
                    self._revalidation_due(node_type, now),
                ),
            )
            if cursor.lastrowid is None:
                raise RuntimeError("SQLite did not return a node id")
            node_id = int(cursor.lastrowid)
            self._record_event(
                connection,
                "node",
                node_id,
                None,
                status,
                "direct_user_statement" if direct else "observed",
                session_id=session_id,
            )
        else:
            node_id = int(row["id"])
            status = "confirmed" if direct else str(row["status"])
            source_value = "user-stated" if direct else str(row["source"])
            connection.execute(
                """
                UPDATE nodes SET last_seen = ?, never_initiate = ?,
                    status = ?, source = ?, revalidation_due_at = ?
                WHERE id = ?
                """,
                (
                    now,
                    int(never_initiate or bool(row["never_initiate"])),
                    status,
                    source_value,
                    self._revalidation_due(node_type, now),
                    node_id,
                ),
            )
            if direct and row["status"] != "confirmed":
                self._record_event(
                    connection,
                    "node",
                    node_id,
                    str(row["status"]),
                    "confirmed",
                    "direct_user_statement",
                    session_id=session_id,
                )
        connection.execute(
            """
            INSERT OR IGNORE INTO node_aliases (
                node_id, alias, alias_key, language, created_at
            ) VALUES (?, ?, ?, 'en', ?)
            """,
            (node_id, statement, normalize_statement(statement), now),
        )
        evidence_items: list[GraphQuote | None] = list(quotes) or [None]
        base_key = evidence_key or uuid4().hex
        for index, quote in enumerate(evidence_items):
            self._insert_evidence(
                connection,
                claim_kind="node",
                claim_id=node_id,
                source_type=source,
                session_id=session_id,
                quote=quote,
                extractor_version=extractor_version,
                evidence_key=f"{base_key}:{index}",
            )
        self._refresh_counts(connection, "node", node_id)
        return node_id

    def upsert_edge(
        self,
        src: int,
        dst: int,
        type_: str,
        *,
        statement: str,
        source: str = "conversation",
        quotes: list[GraphQuote] | None = None,
        session_id: str | None = None,
        extractor_version: str = "application-v1",
        evidence_key: str | None = None,
    ) -> int | None:
        """Insert/reinforce inferred edge; empty statements are forbidden."""
        try:
            if source == "user-stated":
                raise ValueError("Use add_user_edge for trusted direct knowledge")
            if source not in {"conversation", "ser"}:
                raise ValueError(f"Unknown source: {source!r}")
            edge_id = self._upsert_edge(
                src,
                dst,
                type_,
                statement,
                source=source,
                quotes=quotes or [],
                session_id=session_id,
                extractor_version=extractor_version,
                evidence_key=evidence_key,
                direct=False,
            )
        except (PermissionError, ValueError):
            _record_graph_mutation("add_edge", "rejected")
            raise
        except Exception as error:
            _record_graph_mutation("add_edge", _graph_error_outcome(error))
            raise
        _record_graph_mutation(
            "add_edge", "success" if edge_id is not None else "rejected"
        )
        return edge_id

    def add_user_edge(
        self,
        src: int,
        dst: int,
        type_: str,
        statement: str,
        *,
        session_id: str | None = None,
        quote: GraphQuote | None = None,
    ) -> int | None:
        """Store explicit owner relationship as confirmed through trusted path."""
        try:
            edge_id = self._upsert_edge(
                src,
                dst,
                type_,
                statement,
                source="user-stated",
                quotes=[quote] if quote is not None else [],
                session_id=session_id,
                extractor_version="direct-user-stated-v1",
                evidence_key=None,
                direct=True,
            )
        except (PermissionError, ValueError):
            _record_graph_mutation("add_edge", "rejected")
            raise
        except Exception as error:
            _record_graph_mutation("add_edge", _graph_error_outcome(error))
            raise
        _record_graph_mutation(
            "add_edge", "success" if edge_id is not None else "rejected"
        )
        return edge_id

    def _upsert_edge(
        self,
        src: int,
        dst: int,
        type_: str,
        statement: str,
        *,
        source: str,
        quotes: list[GraphQuote],
        session_id: str | None,
        extractor_version: str,
        evidence_key: str | None,
        direct: bool,
    ) -> int | None:
        edge_type = canonical_edge_type(type_)
        try:
            statement = self._validate_content(statement, quotes)
        except PermissionError:
            _record_suppression("edge")
            return None
        with self._connect() as connection:
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                return self._upsert_edge_tx(
                    connection,
                    src,
                    dst,
                    edge_type,
                    statement,
                    source=source,
                    quotes=quotes,
                    session_id=session_id,
                    extractor_version=extractor_version,
                    evidence_key=evidence_key,
                    direct=direct,
                )

    def _upsert_edge_tx(
        self,
        connection: sqlite3.Connection,
        src: int,
        dst: int,
        edge_type: str,
        statement: str,
        *,
        source: str,
        quotes: list[GraphQuote],
        session_id: str | None,
        extractor_version: str,
        evidence_key: str | None,
        direct: bool,
    ) -> int | None:
        signature = self._edge_signature(connection, src, dst, edge_type, statement)
        base_signature = self._edge_base_signature(connection, src, dst, edge_type)
        if self._is_tombstoned(connection, "edge", signature) or self._is_tombstoned(
            connection, "edge", base_signature
        ):
            return None
        now = _utc_now()
        row = connection.execute(
            """
            SELECT * FROM edges
            WHERE src = ? AND dst = ? AND type = ? AND statement_key = ?
            """,
            (src, dst, edge_type, normalize_statement(statement)),
        ).fetchone()
        if row is None:
            status = "confirmed" if direct else "observation"
            cursor = connection.execute(
                """
                INSERT INTO edges (
                    src, dst, type, statement, statement_key, status,
                    source, user_edited, first_seen, last_seen,
                    revalidation_due_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?)
                """,
                (
                    src,
                    dst,
                    edge_type,
                    statement,
                    normalize_statement(statement),
                    status,
                    source,
                    now,
                    now,
                    (datetime.now(UTC) + timedelta(days=56)).isoformat(),
                ),
            )
            if cursor.lastrowid is None:
                raise RuntimeError("SQLite did not return an edge id")
            edge_id = int(cursor.lastrowid)
            self._record_event(
                connection,
                "edge",
                edge_id,
                None,
                status,
                "direct_user_statement" if direct else "observed",
                session_id=session_id,
            )
        else:
            edge_id = int(row["id"])
            status = "confirmed" if direct else str(row["status"])
            source_value = "user-stated" if direct else str(row["source"])
            connection.execute(
                """
                UPDATE edges SET last_seen = ?, status = ?, source = ?,
                    revalidation_due_at = ? WHERE id = ?
                """,
                (
                    now,
                    status,
                    source_value,
                    (datetime.now(UTC) + timedelta(days=56)).isoformat(),
                    edge_id,
                ),
            )
            if direct and row["status"] != "confirmed":
                self._record_event(
                    connection,
                    "edge",
                    edge_id,
                    str(row["status"]),
                    "confirmed",
                    "direct_user_statement",
                    session_id=session_id,
                )
        evidence_items: list[GraphQuote | None] = list(quotes) or [None]
        base_key = evidence_key or uuid4().hex
        for index, quote in enumerate(evidence_items):
            self._insert_evidence(
                connection,
                claim_kind="edge",
                claim_id=edge_id,
                source_type=source,
                session_id=session_id,
                quote=quote,
                extractor_version=extractor_version,
                evidence_key=f"{base_key}:{index}",
            )
        self._refresh_counts(connection, "edge", edge_id)
        return edge_id

    def apply_distillation(
        self,
        *,
        session_id: str,
        extractor_version: str,
        candidates: Sequence[Mapping[str, object]],
        inbox_ids: Sequence[int],
        lease_g: int | None = None,
        on_dropped_edge: Callable[[DroppedEdgeReason], None] | None = None,
    ) -> tuple[str, list[int], list[int]]:
        """Apply one distillation transaction with a bounded mutation outcome.

        A finalizer passes the lease it started with: the transaction applies
        only while the session still carries it, and otherwise raises
        `SessionLeaseRevokedError` having written nothing (C2 LD20).

        Without `on_dropped_edge` an unresolvable or self-referencing edge
        rejects the whole batch. With it, such an edge is skipped and reported,
        unless every candidate is such an edge, which still rejects the batch.
        """
        try:
            result = self._apply_distillation(
                session_id=session_id,
                extractor_version=extractor_version,
                candidates=candidates,
                inbox_ids=inbox_ids,
                lease_g=lease_g,
                on_dropped_edge=on_dropped_edge,
            )
        except (KeyError, PermissionError, ValueError, SessionLeaseRevokedError):
            _record_graph_mutation("distill_apply", "rejected")
            raise
        except Exception as error:
            _record_graph_mutation("distill_apply", _graph_error_outcome(error))
            raise
        _record_graph_mutation("distill_apply", "success")
        return result

    def _apply_distillation(
        self,
        *,
        session_id: str,
        extractor_version: str,
        candidates: Sequence[Mapping[str, object]],
        inbox_ids: Sequence[int],
        lease_g: int | None,
        on_dropped_edge: Callable[[DroppedEdgeReason], None] | None,
    ) -> tuple[str, list[int], list[int]]:
        """Atomically apply validated candidates, evidence, and inbox consumption."""
        if not session_id:
            raise ValueError("session_id is required for distillation")
        if not extractor_version or len(extractor_version) > 200:
            raise ValueError("extractor_version must contain 1..200 characters")
        run_id = self._begin_distillation_run(session_id, extractor_version)
        with self._connect() as connection:
            existing = connection.execute(
                "SELECT state, result_json FROM distillation_runs WHERE id = ?",
                (run_id,),
            ).fetchone()
            if existing is not None and existing["state"] == "succeeded":
                result = json.loads(str(existing["result_json"] or "{}"))
                return (
                    run_id,
                    [int(item) for item in result.get("node_ids", [])],
                    [int(item) for item in result.get("edge_ids", [])],
                )
        try:
            with self._connect() as connection:
                with connection:
                    connection.execute("BEGIN IMMEDIATE")
                    self._require_lease(
                        connection,
                        None if lease_g is None else SessionLease(session_id, lease_g),
                    )
                    locked_run = connection.execute(
                        "SELECT state, result_json FROM distillation_runs WHERE id = ?",
                        (run_id,),
                    ).fetchone()
                    if locked_run is not None and locked_run["state"] == "succeeded":
                        locked_result = json.loads(
                            str(locked_run["result_json"] or "{}")
                        )
                        return (
                            run_id,
                            [int(item) for item in locked_result.get("node_ids", [])],
                            [int(item) for item in locked_result.get("edge_ids", [])],
                        )
                    node_ids: list[int] = []
                    edge_ids: list[int] = []
                    references: dict[str, int] = {}
                    for index, candidate in enumerate(candidates):
                        if candidate["kind"] != "node":
                            continue
                        quotes = cast(list[GraphQuote], candidate.get("quotes", []))
                        try:
                            statement = self._validate_content(
                                str(candidate["statement"]), quotes
                            )
                        except PermissionError:
                            _record_suppression("node")
                            continue
                        node_id = self._upsert_node_tx(
                            connection,
                            canonical_node_type(str(candidate["type"])),
                            statement,
                            source="conversation",
                            quotes=quotes,
                            session_id=session_id,
                            never_initiate=bool(candidate.get("never_initiate", False)),
                            extractor_version=extractor_version,
                            evidence_key=f"{run_id}:node:{index}",
                            direct=False,
                        )
                        if node_id is None:
                            continue
                        node_ids.append(node_id)
                        references[normalize_statement(statement)] = node_id
                        for alias in cast(
                            Sequence[Mapping[str, object]], candidate.get("aliases", [])
                        ):
                            alias_text = str(alias["text"]).strip()
                            if not alias_text or self.is_never_store(alias_text):
                                if alias_text:
                                    _record_suppression("node")
                                continue
                            connection.execute(
                                """
                                INSERT OR IGNORE INTO node_aliases (
                                    node_id, alias, alias_key, language, created_at
                                ) VALUES (?, ?, ?, ?, ?)
                                """,
                                (
                                    node_id,
                                    alias_text,
                                    normalize_statement(alias_text),
                                    str(alias.get("language", "und")),
                                    _utc_now(),
                                ),
                            )
                    endpoint_errors: list[ValueError] = []
                    for index, candidate in enumerate(candidates):
                        if candidate["kind"] != "edge":
                            continue
                        try:
                            src = self._resolve_node_reference(
                                connection, str(candidate["src"]), references
                            )
                            dst = self._resolve_node_reference(
                                connection, str(candidate["dst"]), references
                            )
                        except ValueError as error:
                            if on_dropped_edge is None:
                                raise
                            endpoint_errors.append(error)
                            on_dropped_edge("endpoint_unresolved")
                            continue
                        if src == dst:
                            error = ValueError("edge endpoints must be different")
                            if on_dropped_edge is None:
                                raise error
                            endpoint_errors.append(error)
                            on_dropped_edge("self_loop")
                            continue
                        quotes = cast(list[GraphQuote], candidate.get("quotes", []))
                        try:
                            edge_statement = self._validate_content(
                                str(candidate["statement"]), quotes
                            )
                        except PermissionError:
                            _record_suppression("edge")
                            continue
                        edge_id = self._upsert_edge_tx(
                            connection,
                            src,
                            dst,
                            canonical_edge_type(str(candidate["type"])),
                            edge_statement,
                            source="conversation",
                            quotes=quotes,
                            session_id=session_id,
                            extractor_version=extractor_version,
                            evidence_key=f"{run_id}:edge:{index}",
                            direct=False,
                        )
                        if edge_id is not None:
                            edge_ids.append(edge_id)
                    if endpoint_errors and len(endpoint_errors) == len(candidates):
                        raise endpoint_errors[0]
                    if inbox_ids:
                        placeholders = ",".join("?" for _ in inbox_ids)
                        matching = connection.execute(
                            f"""
                            SELECT count(*) AS count FROM observation_inbox
                            WHERE id IN ({placeholders}) AND session_id = ?
                              AND processed_at IS NULL
                            """,
                            (*inbox_ids, session_id),
                        ).fetchone()
                        if int(matching["count"]) != len(set(inbox_ids)):
                            raise ValueError(
                                "inbox rows must be unprocessed and belong to the session"
                            )
                        connection.execute(
                            f"""
                            UPDATE observation_inbox SET processed_at = ?,
                                distillation_run_id = ?
                            WHERE id IN ({placeholders})
                            """,
                            (_utc_now(), run_id, *inbox_ids),
                        )
                    result = json.dumps(
                        {"node_ids": node_ids, "edge_ids": edge_ids},
                        separators=(",", ":"),
                    )
                    connection.execute(
                        """
                        UPDATE distillation_runs SET state = 'succeeded',
                            finished_at = ?, error = NULL, result_json = ?
                        WHERE id = ?
                        """,
                        (_utc_now(), result, run_id),
                    )
            return run_id, node_ids, edge_ids
        except SessionLeaseRevokedError:
            # Not a failed run: the run is the new lease holder's to finish.
            raise
        except Exception as error:
            with self._connect() as connection:
                with connection:
                    connection.execute(
                        """
                        UPDATE distillation_runs SET state = 'failed',
                            finished_at = ?, error = ? WHERE id = ?
                        """,
                        (
                            _utc_now(),
                            f"{type(error).__name__}: {error}"[:1_000],
                            run_id,
                        ),
                    )
            raise

    def _begin_distillation_run(self, session_id: str, extractor_version: str) -> str:
        with self._connect() as connection:
            with connection:
                row = connection.execute(
                    """
                    SELECT id, state FROM distillation_runs
                    WHERE session_id = ? AND extractor_version = ?
                    """,
                    (session_id, extractor_version),
                ).fetchone()
                if row is not None:
                    run_id = str(row["id"])
                    if row["state"] == "succeeded":
                        return run_id
                    if row["state"] == "running":
                        return run_id
                    connection.execute(
                        """
                        UPDATE distillation_runs SET state = 'running',
                            attempt_count = attempt_count + 1, started_at = ?,
                            finished_at = NULL, error = NULL
                        WHERE id = ?
                        """,
                        (_utc_now(), run_id),
                    )
                    return run_id
                run_id = uuid4().hex
                connection.execute(
                    """
                    INSERT INTO distillation_runs (
                        id, session_id, extractor_version, state, started_at
                    ) VALUES (?, ?, ?, 'running', ?)
                    """,
                    (run_id, session_id, extractor_version, _utc_now()),
                )
                return run_id

    def start_distillation_run(self, session_id: str, extractor_version: str) -> str:
        """Start/retry idempotent run before invoking external extraction."""
        if not session_id or not extractor_version:
            raise ValueError("session_id and extractor_version are required")
        return self._begin_distillation_run(session_id, extractor_version)

    def distillation_run(self, run_id: str) -> dict[str, object] | None:
        """Return one run record for idempotent finalization."""
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM distillation_runs WHERE id = ?", (run_id,)
            ).fetchone()
        if row is None:
            return None
        result = dict(row)
        if result.get("result_json"):
            result["result"] = json.loads(str(result["result_json"]))
        return result

    def fail_distillation_run(self, run_id: str, error: BaseException) -> None:
        """Persist bounded actionable failure without consuming source inbox rows."""
        with self._connect() as connection:
            with connection:
                connection.execute(
                    """
                    UPDATE distillation_runs SET state = 'failed', finished_at = ?,
                        error = ? WHERE id = ? AND state != 'succeeded'
                    """,
                    (_utc_now(), f"{type(error).__name__}: {error}"[:1_000], run_id),
                )

    @staticmethod
    def _resolve_node_reference(
        connection: sqlite3.Connection,
        reference: str,
        batch: Mapping[str, int],
    ) -> int:
        key = normalize_statement(reference)
        if key in batch:
            return batch[key]
        matches = connection.execute(
            """
            SELECT DISTINCT node_id FROM node_aliases WHERE alias_key = ?
            UNION
            SELECT id FROM nodes WHERE statement_key = ?
            """,
            (key, key),
        ).fetchall()
        if len(matches) != 1:
            raise ValueError(
                f"edge endpoint reference is unresolved or ambiguous: {reference!r}"
            )
        return int(matches[0]["node_id"])

    # ------------------------------------------------------------------
    # Reads, edits, deletes
    # ------------------------------------------------------------------

    def evidence(self, claim_kind: ClaimKind, claim_id: int) -> list[ClaimEvidence]:
        """Return complete provenance for one claim."""
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT * FROM claim_evidence
                WHERE claim_kind = ? AND claim_id = ?
                ORDER BY observed_at, id
                """,
                (claim_kind, claim_id),
            ).fetchall()
        return [cast(ClaimEvidence, dict(row)) for row in rows]

    def _shape_node(self, row: sqlite3.Row) -> GraphNode:
        node = dict(row)
        evidence = self.evidence("node", int(row["id"]))
        node["quotes"] = [
            cast(
                GraphQuote,
                {
                    "text": item["quote_text"],
                    "language": item["language"] or "und",
                    **(
                        {"session_id": item["source_session_id"]}
                        if item["source_session_id"] is not None
                        else {}
                    ),
                    **(
                        {"turn_id": item["source_turn_id"]}
                        if item["source_turn_id"] is not None
                        else {}
                    ),
                    "observed_at": item["observed_at"],
                },
            )
            for item in evidence
            if item["quote_text"] is not None and item["source_state"] == "active"
        ]
        node["sessions"] = sorted(
            {
                item["source_session_id"]
                for item in evidence
                if item["source_session_id"] is not None
            }
        )
        node["never_initiate"] = bool(node["never_initiate"])
        node["user_edited"] = bool(node["user_edited"])
        return cast(GraphNode, node)

    def _shape_edge(self, row: sqlite3.Row) -> GraphEdge:
        edge = dict(row)
        evidence = self.evidence("edge", int(row["id"]))
        edge["quotes"] = [
            cast(
                GraphQuote,
                {
                    "text": item["quote_text"],
                    "language": item["language"] or "und",
                    **(
                        {"session_id": item["source_session_id"]}
                        if item["source_session_id"] is not None
                        else {}
                    ),
                    **(
                        {"turn_id": item["source_turn_id"]}
                        if item["source_turn_id"] is not None
                        else {}
                    ),
                    "observed_at": item["observed_at"],
                },
            )
            for item in evidence
            if item["quote_text"] is not None and item["source_state"] == "active"
        ]
        edge["sessions"] = sorted(
            {
                item["source_session_id"]
                for item in evidence
                if item["source_session_id"] is not None
            }
        )
        edge["user_edited"] = bool(edge["user_edited"])
        return cast(GraphEdge, edge)

    def get_node(self, node_id: int) -> GraphNode | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM nodes WHERE id = ?", (node_id,)
            ).fetchone()
        return self._shape_node(row) if row is not None else None

    def get_edge(self, edge_id: int) -> GraphEdge | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM edges WHERE id = ?", (edge_id,)
            ).fetchone()
        return self._shape_edge(row) if row is not None else None

    def nodes(
        self, *, type_: str | None = None, status: str | None = None
    ) -> list[GraphNode]:
        """Return graph nodes with canonical registry/status filters."""
        self.revalidate_stale()
        query = "SELECT * FROM nodes"
        clauses: list[str] = []
        params: list[object] = []
        if type_ is not None:
            clauses.append("type = ?")
            params.append(canonical_node_type(type_))
        if status is not None:
            mapped_status = "proposed" if status == "pattern" else status
            if mapped_status not in CLAIM_STATUSES:
                raise ValueError(f"Unknown claim status: {status!r}")
            clauses.append("status = ?")
            params.append(mapped_status)
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY id"
        with self._connect() as connection:
            rows = connection.execute(query, tuple(params)).fetchall()
        return [self._shape_node(row) for row in rows]

    def edges(
        self, *, type_: str | None = None, status: str | None = None
    ) -> list[GraphEdge]:
        """Return graph edges with canonical registry/status filters."""
        self.revalidate_stale()
        query = "SELECT * FROM edges"
        clauses: list[str] = []
        params: list[object] = []
        if type_ is not None:
            clauses.append("type = ?")
            params.append(canonical_edge_type(type_))
        if status is not None:
            mapped_status = "proposed" if status == "pattern" else status
            if mapped_status not in CLAIM_STATUSES:
                raise ValueError(f"Unknown claim status: {status!r}")
            clauses.append("status = ?")
            params.append(mapped_status)
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY id"
        with self._connect() as connection:
            rows = connection.execute(query, tuple(params)).fetchall()
        return [self._shape_edge(row) for row in rows]

    def edit_node(
        self,
        node_id: int,
        *,
        statement: str | None = None,
        never_initiate: bool | None = None,
    ) -> bool:
        """Apply an owner edit and record its bounded mutation outcome."""
        try:
            changed = self._edit_node(
                node_id,
                statement=statement,
                never_initiate=never_initiate,
            )
        except (PermissionError, ValueError, sqlite3.IntegrityError):
            _record_graph_mutation("edit", "rejected")
            raise
        except Exception as error:
            _record_graph_mutation("edit", _graph_error_outcome(error))
            raise
        _record_graph_mutation("edit", "success" if changed else "rejected")
        return changed

    def _edit_node(
        self,
        node_id: int,
        *,
        statement: str | None = None,
        never_initiate: bool | None = None,
    ) -> bool:
        """Apply authoritative owner edit, tombstoning prior identity."""
        with self._connect() as connection:
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                row = connection.execute(
                    "SELECT * FROM nodes WHERE id = ?", (node_id,)
                ).fetchone()
                if row is None:
                    return False
                new_statement = str(row["statement"])
                if statement is not None:
                    try:
                        new_statement = self._validate_content(statement, [])
                    except PermissionError:
                        _record_suppression("node")
                        return False
                    new_key = normalize_statement(new_statement)
                    conflict = connection.execute(
                        "SELECT id FROM nodes WHERE type = ? AND statement_key = ? AND id != ?",
                        (row["type"], new_key, node_id),
                    ).fetchone()
                    if conflict is not None:
                        raise sqlite3.IntegrityError(
                            "edited statement conflicts with existing node"
                        )
                    self._tombstone(
                        connection,
                        "node",
                        self._node_signature(str(row["type"]), str(row["statement"])),
                    )
                now = _utc_now()
                connection.execute(
                    """
                    UPDATE nodes SET statement = ?, statement_key = ?,
                        never_initiate = ?, user_edited = 1, status = 'confirmed',
                        source = 'user-stated', last_seen = ? WHERE id = ?
                    """,
                    (
                        new_statement,
                        normalize_statement(new_statement),
                        int(
                            bool(row["never_initiate"])
                            if never_initiate is None
                            else never_initiate
                        ),
                        now,
                        node_id,
                    ),
                )
                self._insert_evidence(
                    connection,
                    claim_kind="node",
                    claim_id=node_id,
                    source_type="user-stated",
                    session_id=None,
                    quote=None,
                    extractor_version="owner-edit-v1",
                    evidence_key=f"owner-edit:{now}",
                )
                self._refresh_counts(connection, "node", node_id)
                self._record_event(
                    connection,
                    "node",
                    node_id,
                    str(row["status"]),
                    "confirmed",
                    "owner_edit",
                )
        return True

    def edit_edge(self, edge_id: int, *, statement: str) -> bool:
        """Apply an owner edge edit and record its bounded mutation outcome."""
        try:
            changed = self._edit_edge(edge_id, statement=statement)
        except (PermissionError, ValueError, sqlite3.IntegrityError):
            _record_graph_mutation("edit", "rejected")
            raise
        except Exception as error:
            _record_graph_mutation("edit", _graph_error_outcome(error))
            raise
        _record_graph_mutation("edit", "success" if changed else "rejected")
        return changed

    def _edit_edge(self, edge_id: int, *, statement: str) -> bool:
        """Apply authoritative owner edit to an edge claim."""
        try:
            new_statement = self._validate_content(statement, [])
        except PermissionError:
            _record_suppression("edge")
            return False
        with self._connect() as connection:
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                row = connection.execute(
                    "SELECT * FROM edges WHERE id = ?", (edge_id,)
                ).fetchone()
                if row is None:
                    return False
                self._tombstone(
                    connection,
                    "edge",
                    self._edge_signature(
                        connection,
                        int(row["src"]),
                        int(row["dst"]),
                        str(row["type"]),
                        str(row["statement"]),
                    ),
                )
                now = _utc_now()
                connection.execute(
                    """
                    UPDATE edges SET statement = ?, statement_key = ?,
                        user_edited = 1, status = 'confirmed',
                        source = 'user-stated', last_seen = ? WHERE id = ?
                    """,
                    (new_statement, normalize_statement(new_statement), now, edge_id),
                )
                self._insert_evidence(
                    connection,
                    claim_kind="edge",
                    claim_id=edge_id,
                    source_type="user-stated",
                    session_id=None,
                    quote=None,
                    extractor_version="owner-edit-v1",
                    evidence_key=f"owner-edit:{now}",
                )
                self._refresh_counts(connection, "edge", edge_id)
                self._record_event(
                    connection,
                    "edge",
                    edge_id,
                    str(row["status"]),
                    "confirmed",
                    "owner_edit",
                )
        return True

    def delete_edge(self, edge_id: int) -> bool:
        """Delete an edge and record its bounded mutation outcome."""
        try:
            changed = self._delete_edge(edge_id)
        except Exception as error:
            _record_graph_mutation("delete", _graph_error_outcome(error))
            raise
        _record_graph_mutation("delete", "success" if changed else "rejected")
        return changed

    def _delete_edge(self, edge_id: int) -> bool:
        """Delete edge and write endpoint-stable keyed tombstone."""
        with self._connect() as connection:
            with connection:
                if connection.execute(
                    "SELECT 1 FROM edges WHERE id = ?", (edge_id,)
                ).fetchone() is None:
                    return False
                connection.execute("BEGIN IMMEDIATE")
                row = connection.execute(
                    "SELECT * FROM edges WHERE id = ?", (edge_id,)
                ).fetchone()
                if row is None:
                    return False
                self._tombstone(
                    connection,
                    "edge",
                    self._edge_signature(
                        connection,
                        int(row["src"]),
                        int(row["dst"]),
                        str(row["type"]),
                        str(row["statement"]),
                    ),
                )
                self._tombstone(
                    connection,
                    "edge",
                    self._edge_base_signature(
                        connection,
                        int(row["src"]),
                        int(row["dst"]),
                        str(row["type"]),
                    ),
                )
                connection.execute(
                    "DELETE FROM claim_evidence WHERE claim_kind = 'edge' AND claim_id = ?",
                    (edge_id,),
                )
                connection.execute(
                    "DELETE FROM pending_insights "
                    "WHERE claim_kind = 'edge' AND claim_id = ?",
                    (edge_id,),
                )
                connection.execute(
                    "DELETE FROM lifecycle_events "
                    "WHERE claim_kind = 'edge' AND claim_id = ?",
                    (edge_id,),
                )
                connection.execute("DELETE FROM edges WHERE id = ?", (edge_id,))
        return True

    def delete_node(self, node_id: int) -> bool:
        """Delete a node and record its bounded mutation outcome."""
        try:
            changed = self._delete_node(node_id)
        except Exception as error:
            _record_graph_mutation("delete", _graph_error_outcome(error))
            raise
        _record_graph_mutation("delete", "success" if changed else "rejected")
        return changed

    def _delete_node(self, node_id: int) -> bool:
        """Delete node/incident edges and write privacy-safe tombstones."""
        with self._connect() as connection:
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                row = connection.execute(
                    "SELECT * FROM nodes WHERE id = ?", (node_id,)
                ).fetchone()
                if row is None:
                    return False
                incident = connection.execute(
                    "SELECT * FROM edges WHERE src = ? OR dst = ?", (node_id, node_id)
                ).fetchall()
                for edge in incident:
                    self._tombstone(
                        connection,
                        "edge",
                        self._edge_signature(
                            connection,
                            int(edge["src"]),
                            int(edge["dst"]),
                            str(edge["type"]),
                            str(edge["statement"]),
                        ),
                    )
                    self._tombstone(
                        connection,
                        "edge",
                        self._edge_base_signature(
                            connection,
                            int(edge["src"]),
                            int(edge["dst"]),
                            str(edge["type"]),
                        ),
                    )
                    connection.execute(
                        "DELETE FROM claim_evidence "
                        "WHERE claim_kind = 'edge' AND claim_id = ?",
                        (edge["id"],),
                    )
                    connection.execute(
                        "DELETE FROM pending_insights "
                        "WHERE claim_kind = 'edge' AND claim_id = ?",
                        (edge["id"],),
                    )
                    connection.execute(
                        "DELETE FROM lifecycle_events "
                        "WHERE claim_kind = 'edge' AND claim_id = ?",
                        (edge["id"],),
                    )
                self._tombstone(
                    connection,
                    "node",
                    self._node_signature(str(row["type"]), str(row["statement"])),
                )
                connection.execute(
                    "DELETE FROM claim_evidence WHERE claim_kind = 'node' AND claim_id = ?",
                    (node_id,),
                )
                connection.execute(
                    "DELETE FROM pending_insights "
                    "WHERE claim_kind = 'node' AND claim_id = ?",
                    (node_id,),
                )
                connection.execute(
                    "DELETE FROM lifecycle_events "
                    "WHERE claim_kind = 'node' AND claim_id = ?",
                    (node_id,),
                )
                connection.execute(
                    "DELETE FROM semantic_embeddings "
                    "WHERE entity_kind = 'node' AND entity_id = ?",
                    (str(node_id),),
                )
                connection.execute("DELETE FROM nodes WHERE id = ?", (node_id,))
        return True

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def _record_event(
        self,
        connection: sqlite3.Connection,
        claim_kind: ClaimKind,
        claim_id: int,
        from_status: str | None,
        to_status: str,
        event_type: str,
        *,
        session_id: str | None = None,
        delivery_id: str | None = None,
        details: Mapping[str, object] | None = None,
    ) -> int:
        cursor = connection.execute(
            """
            INSERT INTO lifecycle_events (
                claim_kind, claim_id, from_status, to_status, event_type,
                session_id, delivery_id, details_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                claim_kind,
                claim_id,
                from_status,
                to_status,
                event_type,
                session_id,
                delivery_id,
                json.dumps(details or {}, ensure_ascii=False, sort_keys=True),
                _utc_now(),
            ),
        )
        if cursor.lastrowid is None:
            raise RuntimeError("SQLite did not return lifecycle event id")
        return int(cursor.lastrowid)

    @staticmethod
    def is_eligible(claim: Mapping[str, object]) -> bool:
        """Check mechanical floor using currently auditable evidence only."""
        occurrences = claim.get("n_auditable_occurrences", 0)
        sessions = claim.get("n_auditable_sessions", 0)
        if (
            isinstance(occurrences, bool)
            or not isinstance(occurrences, int)
            or isinstance(sessions, bool)
            or not isinstance(sessions, int)
        ):
            return False
        return (
            occurrences >= GRADUATION_MIN_OCCURRENCES
            and sessions >= GRADUATION_MIN_SESSIONS
        )

    @staticmethod
    def _require_lease(
        connection: sqlite3.Connection, lease: SessionLease | None
    ) -> None:
        """Refuse a finalizer's write once its lease is gone (C2 LD20).

        Called inside the write transaction, after `BEGIN IMMEDIATE`: a commit
        can then neither land between this check and the write nor be missed.
        None is a caller that is not a finalizer.
        """
        if lease is not None and (
            connection.execute(
                "SELECT 1 FROM sessions WHERE id = ? AND lease_g = ?",
                (lease.session_id, lease.lease_g),
            ).fetchone()
            is None
        ):
            raise SessionLeaseRevokedError("lease revoked")

    def _propose(
        self, claim_kind: ClaimKind, claim_id: int, lease: SessionLease | None
    ) -> bool:
        table = "nodes" if claim_kind == "node" else "edges"
        with self._connect() as connection:
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                self._require_lease(connection, lease)
                row = connection.execute(
                    f"SELECT * FROM {table} WHERE id = ?", (claim_id,)
                ).fetchone()
                if row is None or row["status"] not in {
                    "observation",
                    "rejected",
                    "needs_revalidation",
                }:
                    return False
                claim = dict(row)
                if not self.is_eligible(claim):
                    return False
                if row["status"] == "rejected":
                    event = connection.execute(
                        """
                        SELECT details_json FROM lifecycle_events
                        WHERE claim_kind = ? AND claim_id = ?
                          AND event_type = 'user_rejected'
                        ORDER BY id DESC LIMIT 1
                        """,
                        (claim_kind, claim_id),
                    ).fetchone()
                    if event is not None:
                        details = json.loads(str(event["details_json"]))
                        if int(details.get("evidence_count", -1)) == int(
                            row["n_auditable_occurrences"]
                        ):
                            return False
                connection.execute(
                    f"UPDATE {table} SET status = 'proposed' WHERE id = ?", (claim_id,)
                )
                self._record_event(
                    connection,
                    claim_kind,
                    claim_id,
                    str(row["status"]),
                    "proposed",
                    "longitudinal_judgment",
                    details={
                        "evidence_count": int(row["n_auditable_occurrences"]),
                        "session_count": int(row["n_auditable_sessions"]),
                    },
                )
        return True

    def judgment_needed(self, claim_kind: ClaimKind, claim_id: int) -> bool:
        """Return false when unchanged evidence already failed proposal judgment."""
        table = "nodes" if claim_kind == "node" else "edges"
        with self._connect() as connection:
            claim = connection.execute(
                f"SELECT n_auditable_occurrences FROM {table} WHERE id = ?",
                (claim_id,),
            ).fetchone()
            if claim is None:
                return False
            event = connection.execute(
                """
                SELECT details_json FROM lifecycle_events
                WHERE claim_kind = ? AND claim_id = ?
                  AND event_type = 'judgment_deferred'
                ORDER BY id DESC LIMIT 1
                """,
                (claim_kind, claim_id),
            ).fetchone()
        if event is None:
            return True
        details = json.loads(str(event["details_json"]))
        return int(details.get("evidence_count", -1)) != int(
            claim["n_auditable_occurrences"]
        )

    def defer_proposal(
        self,
        claim_kind: ClaimKind,
        claim_id: int,
        *,
        lease: SessionLease | None = None,
    ) -> bool:
        """Durably record negative longitudinal judgment for evidence snapshot."""
        table = "nodes" if claim_kind == "node" else "edges"
        with self._connect() as connection:
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                self._require_lease(connection, lease)
                row = connection.execute(
                    f"SELECT * FROM {table} WHERE id = ?", (claim_id,)
                ).fetchone()
                if row is None or row["status"] != "observation":
                    return False
                self._record_event(
                    connection,
                    claim_kind,
                    claim_id,
                    "observation",
                    "observation",
                    "judgment_deferred",
                    details={
                        "evidence_count": int(row["n_auditable_occurrences"]),
                        "session_count": int(row["n_auditable_sessions"]),
                    },
                )
        return True

    def propose(self, node_id: int, *, lease: SessionLease | None = None) -> bool:
        """Compatibility alias for evidence-gated node proposal."""
        return self._propose("node", node_id, lease)

    def propose_edge(self, edge_id: int, *, lease: SessionLease | None = None) -> bool:
        """Propose eligible edge after explicit longitudinal judgment."""
        return self._propose("edge", edge_id, lease)

    def _resolve(
        self,
        claim_kind: ClaimKind,
        claim_id: int,
        target: Literal["confirmed", "rejected"],
        *,
        session_id: str | None,
        delivery_id: str | None,
    ) -> bool:
        table = "nodes" if claim_kind == "node" else "edges"
        with self._connect() as connection:
            with connection:
                row = connection.execute(
                    f"SELECT * FROM {table} WHERE id = ?", (claim_id,)
                ).fetchone()
                if row is None or row["status"] != "proposed":
                    return False
                connection.execute(
                    f"UPDATE {table} SET status = ?, last_seen = ? WHERE id = ?",
                    (target, _utc_now(), claim_id),
                )
                event_id = self._record_event(
                    connection,
                    claim_kind,
                    claim_id,
                    "proposed",
                    target,
                    "user_confirmed" if target == "confirmed" else "user_rejected",
                    session_id=session_id,
                    delivery_id=delivery_id,
                    details={
                        "evidence_count": int(row["n_auditable_occurrences"]),
                        "session_count": int(row["n_auditable_sessions"]),
                    },
                )
                if target == "confirmed":
                    connection.execute(
                        """
                        INSERT INTO claim_evidence (
                            id, claim_kind, claim_id, source_type,
                            source_session_id, observed_at, source_state,
                            extractor_version, validation_event_id, evidence_key
                        ) VALUES (?, ?, ?, 'user-stated', ?, ?, 'active',
                                  'conversational-validation-v1', ?, ?)
                        """,
                        (
                            uuid4().hex,
                            claim_kind,
                            claim_id,
                            session_id,
                            _utc_now(),
                            event_id,
                            f"validation:{event_id}",
                        ),
                    )
                    self._refresh_counts(connection, claim_kind, claim_id)
        return True

    def confirm_node(
        self,
        node_id: int,
        *,
        session_id: str | None = None,
        delivery_id: str | None = None,
    ) -> bool:
        """Confirm only the proposed node explicitly raised to owner."""
        return self._resolve(
            "node", node_id, "confirmed", session_id=session_id, delivery_id=delivery_id
        )

    def reject_node(
        self,
        node_id: int,
        *,
        session_id: str | None = None,
        delivery_id: str | None = None,
    ) -> bool:
        """Durably reject proposed node at current evidence snapshot."""
        return self._resolve(
            "node", node_id, "rejected", session_id=session_id, delivery_id=delivery_id
        )

    def confirm_edge(
        self,
        edge_id: int,
        *,
        session_id: str | None = None,
        delivery_id: str | None = None,
    ) -> bool:
        """Confirm only the proposed edge explicitly raised to owner."""
        return self._resolve(
            "edge", edge_id, "confirmed", session_id=session_id, delivery_id=delivery_id
        )

    def reject_edge(
        self,
        edge_id: int,
        *,
        session_id: str | None = None,
        delivery_id: str | None = None,
    ) -> bool:
        """Durably reject proposed edge at current evidence snapshot."""
        return self._resolve(
            "edge", edge_id, "rejected", session_id=session_id, delivery_id=delivery_id
        )

    def pending_insights(self) -> list[GraphNode]:
        """Return node proposals awaiting owner response."""
        return self.nodes(status="proposed")

    def pending_edge_insights(self) -> list[GraphEdge]:
        """Return edge proposals awaiting owner response."""
        return self.edges(status="proposed")

    def lifecycle_events(
        self, claim_kind: ClaimKind | None = None, claim_id: int | None = None
    ) -> list[dict[str, object]]:
        """Return auditable claim transition history."""
        query = "SELECT * FROM lifecycle_events"
        clauses: list[str] = []
        params: list[object] = []
        if claim_kind is not None:
            clauses.append("claim_kind = ?")
            params.append(claim_kind)
        if claim_id is not None:
            clauses.append("claim_id = ?")
            params.append(claim_id)
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY id"
        with self._connect() as connection:
            rows = connection.execute(query, tuple(params)).fetchall()
        result: list[dict[str, object]] = []
        for row in rows:
            item = dict(row)
            item["details"] = json.loads(str(item.pop("details_json")))
            result.append(item)
        return result

    def revalidate_stale(self, now: datetime | None = None) -> int:
        """Revalidate stale claims and record only actual mutation work."""
        try:
            changed = self._revalidate_stale(now)
        except Exception as error:
            _record_graph_mutation("revalidate", _graph_error_outcome(error))
            raise
        if changed:
            _record_graph_mutation("revalidate", "success")
        return changed

    def _revalidate_stale(self, now: datetime | None = None) -> int:
        """Flag decayed thread/pattern/strategy and edge claims for review."""
        current = now or datetime.now(UTC)
        changed = 0
        with self._connect() as connection:
            with connection:
                for table, kind in (("nodes", "node"), ("edges", "edge")):
                    rows = connection.execute(
                        f"""
                        SELECT id, status FROM {table}
                        WHERE revalidation_due_at IS NOT NULL
                          AND revalidation_due_at <= ?
                          AND status IN ('observation','proposed','confirmed')
                        """,
                        (current.isoformat(),),
                    ).fetchall()
                    for row in rows:
                        connection.execute(
                            f"UPDATE {table} SET status = 'needs_revalidation' WHERE id = ?",
                            (row["id"],),
                        )
                        self._record_event(
                            connection,
                            cast(ClaimKind, kind),
                            int(row["id"]),
                            str(row["status"]),
                            "needs_revalidation",
                            "decay",
                        )
                        changed += 1
        return changed

    # ------------------------------------------------------------------
    # Session deletion and source availability
    # ------------------------------------------------------------------

    def delete_session_evidence(
        self, session_id: str, *, remove_derived: bool = False
    ) -> dict[str, int]:
        """Sanitize or remove knowledge provenance before transcript deletion."""
        now = _utc_now()
        affected: set[tuple[ClaimKind, int]] = set()
        with self._connect() as connection:
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                rows = connection.execute(
                    """
                    SELECT id, claim_kind, claim_id FROM claim_evidence
                    WHERE source_session_id = ?
                    """,
                    (session_id,),
                ).fetchall()
                for row in rows:
                    affected.add(
                        (cast(ClaimKind, row["claim_kind"]), int(row["claim_id"]))
                    )
                    if remove_derived:
                        connection.execute(
                            "DELETE FROM claim_evidence WHERE id = ?", (row["id"],)
                        )
                    else:
                        connection.execute(
                            """
                            UPDATE claim_evidence SET quote_text = NULL,
                                source_state = 'deleted', source_deleted_at = ?,
                                source_marker = ? WHERE id = ?
                            """,
                            (
                                now,
                                tombstone_digest(
                                    self._require_tombstone_key(connection), f"deleted-source:{session_id}:{row['id']}",
                                ),
                                row["id"],
                            ),
                        )
                removed_claims = 0
                revalidation = 0
                for kind, claim_id in affected:
                    table = "nodes" if kind == "node" else "edges"
                    self._refresh_counts(connection, kind, claim_id)
                    claim = connection.execute(
                        f"SELECT * FROM {table} WHERE id = ?", (claim_id,)
                    ).fetchone()
                    if claim is None:
                        continue
                    remaining = int(claim["n_occurrences"])
                    if remove_derived and remaining == 0:
                        connection.execute(
                            "DELETE FROM pending_insights "
                            "WHERE claim_kind = ? AND claim_id = ?",
                            (kind, claim_id),
                        )
                        connection.execute(
                            f"DELETE FROM {table} WHERE id = ?", (claim_id,)
                        )
                        removed_claims += 1
                        continue
                    if claim["status"] != "confirmed" and not self.is_eligible(
                        dict(claim)
                    ):
                        connection.execute(
                            f"UPDATE {table} SET status = 'needs_revalidation' WHERE id = ?",
                            (claim_id,),
                        )
                        self._record_event(
                            connection,
                            kind,
                            claim_id,
                            str(claim["status"]),
                            "needs_revalidation",
                            "source_deleted",
                            session_id=session_id,
                        )
                        revalidation += 1
                connection.execute(
                    "DELETE FROM observation_inbox WHERE session_id = ?", (session_id,)
                )
                connection.execute(
                    "DELETE FROM distillation_runs WHERE session_id = ?", (session_id,)
                )
                connection.execute(
                    "UPDATE lifecycle_events SET session_id = NULL WHERE session_id = ?",
                    (session_id,),
                )
                connection.execute(
                    "UPDATE insight_history SET session_id = NULL WHERE session_id = ?",
                    (session_id,),
                )
                connection.execute(
                    "UPDATE pending_insights SET delivery_session_id = NULL "
                    "WHERE delivery_session_id = ?",
                    (session_id,),
                )
                connection.execute(
                    "DELETE FROM semantic_embeddings "
                    "WHERE entity_kind = 'episode' AND entity_id = ?",
                    (session_id,),
                )
                connection.execute(
                    "DELETE FROM claim_evidence WHERE claim_kind = 'node' "
                    "AND NOT EXISTS (SELECT 1 FROM nodes WHERE nodes.id = claim_id)"
                )
                connection.execute(
                    "DELETE FROM claim_evidence WHERE claim_kind = 'edge' "
                    "AND NOT EXISTS (SELECT 1 FROM edges WHERE edges.id = claim_id)"
                )
                connection.execute(
                    "DELETE FROM lifecycle_events WHERE claim_kind = 'node' "
                    "AND NOT EXISTS (SELECT 1 FROM nodes WHERE nodes.id = claim_id)"
                )
                connection.execute(
                    "DELETE FROM lifecycle_events WHERE claim_kind = 'edge' "
                    "AND NOT EXISTS (SELECT 1 FROM edges WHERE edges.id = claim_id)"
                )
        return {
            "evidence_affected": len(rows),
            "claims_removed": removed_claims,
            "claims_needing_revalidation": revalidation,
        }

    # ------------------------------------------------------------------
    # Context
    # ------------------------------------------------------------------

    def _topic_explicitly_raises_boundary(self, topic: str) -> bool:
        lowered = topic.casefold()
        return any(
            value.casefold() in lowered for value in self.never_initiate_topics()
        )

    def graph_walk(
        self,
        topic: str,
        *,
        k: int = 8,
        now: datetime | None = None,
        allow_never_initiate: bool | None = None,
    ) -> GraphWalk:
        """Select relevant nodes then traverse confirmed outward edges under cap."""
        if not 1 <= k <= 50:
            raise ValueError("k must be between 1 and 50")
        self.revalidate_stale(now)
        topic_tokens = tokens(topic)
        allow_private = (
            self._topic_explicitly_raises_boundary(topic)
            if allow_never_initiate is None
            else allow_never_initiate
        )
        scored: list[tuple[float, GraphNode]] = []
        for node in self.nodes():
            if node["status"] in {"rejected", "superseded"}:
                continue
            boundary_match = any(
                value.casefold() in node["statement"].casefold()
                for value in self.never_initiate_topics()
            )
            if (node["never_initiate"] or boundary_match) and not allow_private:
                continue
            overlap = len(topic_tokens & tokens(node["statement"]))
            if overlap == 0:
                continue
            score = overlap * _STATUS_WEIGHT.get(node["status"], 0.0)
            scored.append((score, node))
        scored.sort(key=lambda item: (-item[0], item[1]["id"]))
        selected = [node for _, node in scored[:k]]
        selected_ids = {node["id"] for node in selected}
        candidate_edges = [
            edge
            for edge in self.edges(status="confirmed")
            if edge["src"] in selected_ids or edge["dst"] in selected_ids
        ]
        by_id = {node["id"]: node for node in self.nodes(status="confirmed")}
        for edge in candidate_edges:
            for endpoint in (edge["src"], edge["dst"]):
                if len(selected) >= k or endpoint in selected_ids:
                    continue
                node = by_id.get(endpoint)
                if node is not None and (allow_private or not node["never_initiate"]):
                    selected.append(node)
                    selected_ids.add(endpoint)
        edges = [
            edge
            for edge in candidate_edges
            if edge["src"] in selected_ids and edge["dst"] in selected_ids
        ][:k]
        return {
            "nodes": selected,
            "edges": edges,
            "never_initiate": self.never_initiate_topics(),
        }

    def assemble_context(
        self, topic: str = "", *, k: int = 8, now: datetime | None = None
    ) -> GraphContext:
        """Build bounded per-turn graph context with standing goals/threads."""
        allowed = {"confirmed", "proposed"}
        allow_private = self._topic_explicitly_raises_boundary(topic)
        private_patterns = [value.casefold() for value in self.never_initiate_topics()]

        def visible(node: GraphNode) -> bool:
            return allow_private or (
                not node["never_initiate"]
                and not any(
                    pattern in node["statement"].casefold()
                    for pattern in private_patterns
                )
            )

        identity = [
            node
            for node in self.nodes(type_="identity_fact")
            if node["status"] in allowed and visible(node)
        ][:4]
        preferences = [
            node
            for node in self.nodes(type_="preference")
            if node["status"] in allowed and visible(node)
        ][:4]
        goals = [
            node
            for node in self.nodes(type_="goal")
            if node["status"] in allowed and visible(node)
        ][:4]
        threads = [
            node
            for node in self.nodes(type_="thread")
            if node["status"] in allowed and visible(node)
        ][:4]
        walk = (
            self.graph_walk(topic, k=k, now=now)
            if topic.strip()
            else cast(
                GraphWalk,
                {
                    "nodes": [],
                    "edges": [],
                    "never_initiate": self.never_initiate_topics(),
                },
            )
        )
        return {
            "identity": identity,
            "preferences": preferences,
            "goals": goals,
            "threads": threads,
            "never_initiate": walk["never_initiate"],
            "walk_nodes": walk["nodes"],
            "walk_edges": walk["edges"],
        }

    # ------------------------------------------------------------------
    # Migration/export/delete
    # ------------------------------------------------------------------

    def migrate_v1_facts(self) -> int:
        """Import legacy flat facts once, then retire their table."""
        with self._connect() as connection:
            if not self._table_exists(connection, "facts"):
                return 0
            facts = connection.execute("SELECT * FROM facts ORDER BY id").fetchall()
        migrated = 0
        for fact in facts:
            statement = str(fact["statement"]).strip()
            if not statement or self.is_never_store(statement):
                continue
            count = max(int(fact["n_occurrences"]), 1)
            node_id: int | None = None
            for index in range(count):
                node_id = self.upsert_node(
                    _fact_kind_to_type(str(fact["kind"])),
                    statement,
                    extractor_version="flat-fact-migration-v1",
                    evidence_key=f"flat-fact:{fact['id']}:{index}",
                )
            if node_id is not None:
                with self._connect() as connection:
                    with connection:
                        connection.execute(
                            "UPDATE nodes SET first_seen = ?, last_seen = ? WHERE id = ?",
                            (fact["first_seen"], fact["last_seen"], node_id),
                        )
                migrated += 1
        with self._connect() as connection:
            with connection:
                connection.execute("DROP TABLE facts")
        return migrated

    def schema_version(self) -> int:
        """Return applied knowledge schema version."""
        with self._connect() as connection:
            row = connection.execute(
                "SELECT version FROM schema_migrations WHERE component = 'knowledge'"
            ).fetchone()
        return int(row["version"]) if row is not None else 0

    def export_all(self) -> dict[str, object]:
        """Export complete graph, provenance, inbox state, and deletion audit."""
        table_names = (
            "claim_evidence",
            "lifecycle_events",
            "observation_inbox",
            "distillation_runs",
            "privacy_purge_events",
            "tombstones",
            "pending_insights",
            "insight_history",
            "semantic_embeddings",
        )
        with self._connect() as connection:
            tables = {
                name: [dict(row) for row in connection.execute(f"SELECT * FROM {name}")]
                for name in table_names
            }
        return {
            "schema_version": self.schema_version(),
            "node_types": list(NODE_TYPES),
            "edge_types": list(EDGE_TYPES),
            "nodes": self.nodes(),
            "edges": self.edges(),
            "boundaries": self.boundaries(),
            **tables,
        }

    def delete_all(self) -> None:
        """Erase every graph/personal audit table and local tombstone key."""
        tables = (
            "insight_history",
            "pending_insights",
            "semantic_embeddings",
            "claim_evidence",
            "lifecycle_events",
            "observation_inbox",
            "distillation_runs",
            "privacy_purge_events",
            "edges",
            "nodes",
            "boundaries",
            "tombstones",
        )
        with self._connect() as connection:
            with connection:
                for table in tables:
                    connection.execute(f"DELETE FROM {table}")
                connection.execute("DROP TABLE IF EXISTS tombstone_key_identity")
        key_path = owner_key_directory(self.data_dir) / TOMBSTONE_KEY_FILE
        key_path.unlink(missing_ok=True)
        self.reload_tombstone_key()


def render_context(assembled: GraphContext) -> str | None:
    """Render role-separated graph context without making episodic claims truth."""
    sections = (
        ("Identity", assembled["identity"]),
        ("Preferences", assembled["preferences"]),
        ("Active goals", assembled["goals"]),
        ("Active threads", assembled["threads"]),
    )
    if not any(nodes for _, nodes in sections) and not any(
        (assembled["never_initiate"], assembled["walk_nodes"])
    ):
        return None
    parts = ["# Confirmed and evidence-gated knowledge about the user"]
    seen: set[int] = set()
    for heading, nodes in sections:
        if not nodes:
            continue
        parts.append(
            heading
            + ":\n"
            + "\n".join(f"- ({node['status']}) {node['statement']}" for node in nodes)
        )
        seen.update(node["id"] for node in nodes)
    walk_nodes = [node for node in assembled["walk_nodes"] if node["id"] not in seen]
    if walk_nodes:
        by_id = {node["id"]: node for node in assembled["walk_nodes"]}
        lines = [f"- ({node['status']}) {node['statement']}" for node in walk_nodes]
        for edge in assembled["walk_edges"]:
            src = by_id.get(edge["src"])
            dst = by_id.get(edge["dst"])
            if src is not None and dst is not None:
                lines.append(
                    f"- {src['statement']} — {edge['statement']} → {dst['statement']}"
                )
        parts.append("Relevant now:\n" + "\n".join(lines))
    if assembled["never_initiate"]:
        parts.append(
            "Never initiate protected topics unless the current user text explicitly "
            "raises one. Application filtering has already omitted their private values."
        )
    parts.append(
        "Precedence: current explicit user statement > owner edit/direct statement > "
        "confirmed graph > proposed claim > observation. Never diagnose from patterns."
    )
    return "\n\n".join(parts)


__all__ = [
    "EDGE_TYPES",
    "GRADUATION_MIN_OCCURRENCES",
    "GRADUATION_MIN_SESSIONS",
    "LEGACY_EDGE_TYPE_MAP",
    "LEGACY_NODE_TYPE_MAP",
    "NODE_TYPES",
    "STATUSES",
    "ClaimEvidence",
    "GraphContext",
    "GraphContextProvider",
    "GraphEdge",
    "GraphNode",
    "GraphQuote",
    "GraphWalk",
    "UserModel",
    "render_context",
]
