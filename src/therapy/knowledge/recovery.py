"""Offline, single-source recovery for reviewed legacy voice extractions.

No worker, provider, CLI or automatic approval is attached. The admitting
authority must independently verify original consent, retention, current owner
and route permissions, and review the extraction against this exact source.
Without that evidence it must return None. Never infer consent from a match.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Callable, Generator
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path

from therapy.database import (
    bump_owner_memory_revision,
    database_path,
    owner_memory_revision,
    sqlite_timeout,
)
from therapy.knowledge import distill
from therapy.knowledge.schema import normalize_statement
from therapy.knowledge.user_model import UserModel
from therapy.memory.store import observation_seal_current
from therapy.server.data_marker import confined_sqlite_path
from therapy.write_fence import FencedConnection


@dataclass(frozen=True)
class Source:
    inbox_id: int
    turn_id: int
    revision: tuple[str, int, int]
    fingerprint: str


@dataclass(frozen=True)
class Review:
    source: Source
    consent_reference: str
    route_reference: str
    expires_at: datetime
    extraction: str = field(repr=False)


@dataclass(frozen=True)
class Receipt:
    source: Source
    node_id: int | None
    fingerprint: str


# A shared reply can legitimately cover several inputs. Leave the group
# untouched until its complete membership and permissions can be reviewed.
_SOURCE = """
SELECT t.id, t.session_id, t.language, t.ts, t.text, t.client_turn_id,
       t.presentation_seq, i.created_at, s.lease_g, s.started_at, s.ended_at,
       a.id AS answer, a.ts AS answered_at, v.revision, d.id AS run_id,
       d.finished_at, d.result_json
FROM observation_inbox i
JOIN turns t ON t.session_id=i.session_id AND t.client_turn_id=i.client_turn_id
JOIN sessions s ON s.id=t.session_id
JOIN voice_intake v ON v.session_id=s.id AND v.client_turn_id=t.client_turn_id
JOIN turns a ON a.id=v.assistant_turn_id AND a.session_id=s.id
JOIN distillation_runs d ON d.session_id=s.id AND d.extractor_version=?
WHERE i.id=? AND i.processed_at IS NULL AND i.distillation_run_id IS NULL
AND i.text=t.text AND i.language=t.language AND length(trim(t.text)) BETWEEN 1 AND 8000
AND trim(t.language)!='' AND trim(t.client_turn_id)!=''
AND t.role='user' AND t.modality='voice' AND t.observation_state IS NULL
AND 1=(SELECT count(*) FROM turns WHERE client_turn_id=t.client_turn_id AND role='user')
AND v.state='completed' AND v.presentation_seq=t.presentation_seq
AND a.role='assistant' AND a.answers_turn_id=t.id AND t.covered_by_reply IS NULL
AND 1=(SELECT count(*) FROM voice_intake WHERE assistant_turn_id=a.id)
AND d.state='succeeded' AND julianday(d.finished_at)<julianday(t.ts)
AND julianday(s.started_at)<=julianday(t.ts) AND julianday(t.ts)<=julianday(a.ts)
AND julianday(t.ts)<=julianday(i.created_at) AND julianday(i.created_at)<=julianday(s.ended_at)
AND julianday(a.ts)<=julianday(s.ended_at)
AND NOT EXISTS (SELECT 1 FROM session_deletions WHERE id=s.id)
AND NOT EXISTS (SELECT 1 FROM session_artifact_state WHERE session_id=s.id
                AND artifact='distill' AND status IS NOT 'succeeded')
AND NOT EXISTS (SELECT 1 FROM observation_sources WHERE observation_id=i.id OR turn_id=t.id)
AND NOT EXISTS (SELECT 1 FROM ambiguous_observations WHERE observation_id=i.id)
AND NOT EXISTS (SELECT 1 FROM ambiguous_observation_turns WHERE turn_id=t.id)
AND NOT EXISTS (SELECT 1 FROM claim_evidence WHERE source_turn_id=t.id
                OR (source_session_id=s.id AND (source_turn_id IS NULL OR instr(t.text,quote_text)>0)))
AND NOT EXISTS (SELECT 1 FROM boundaries)
AND NOT EXISTS (SELECT 1 FROM tombstones)
AND NOT EXISTS (SELECT 1 FROM privacy_purge_events)
AND NOT EXISTS (SELECT 1 FROM sqlite_schema WHERE name IN ('owner_restore_generation','tombstone_key_identity'))
"""


def inventory(data_dir: Path) -> dict[str, int]:
    """Count unlinked items on one read snapshot. A SQL match grants no processing authority."""
    uri = confined_sqlite_path(database_path(data_dir)).absolute().as_uri() + "?mode=ro"
    counts: dict[str, int] = dict.fromkeys((
        "unlinked", "missing_source", "ambiguous", "missing_run", "failed", "running",
        "historical_success", "current_success", "sql_matches", "ordinary_linked",
    ), 0)
    with closing(sqlite3.connect(uri, uri=True, timeout=sqlite_timeout(2))) as db:
        db.execute("BEGIN")
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_schema WHERE type='table'")}
        linked = "EXISTS(SELECT 1 FROM observation_sources WHERE observation_id=i.id)"
        ambiguous = "EXISTS(SELECT 1 FROM ambiguous_observations WHERE observation_id=i.id)"
        sources = """(SELECT count(*) FROM turns t WHERE t.session_id=i.session_id AND t.role='user'
                       AND t.client_turn_id=i.client_turn_id AND t.text=i.text AND t.language=i.language)"""
        ready = {"turns", "sessions", "observation_sources", "ambiguous_observations",
                 "ambiguous_observation_turns", "voice_intake", "session_deletions", "session_artifact_state"} <= tables
        for table in ("boundaries", "tombstones", "privacy_purge_events"):
            if table not in tables:
                ready = False
            counts[table] = int(table in tables and bool(db.execute(f"SELECT 1 FROM {table} LIMIT 1").fetchone()))
        counts["restored"] = int(bool({"owner_restore_generation", "tombstone_key_identity"} & tables))
        counts["schema_incomplete"] = int(not ready)
        rows = db.execute(
            f"""SELECT i.id, {linked if 'observation_sources' in tables else 0},
                      {ambiguous if 'ambiguous_observations' in tables else 0},
                      {sources if 'turns' in tables else 0},
                      d.state, d.extractor_version
               FROM observation_inbox i LEFT JOIN distillation_runs d ON d.id=(
                   SELECT id FROM distillation_runs WHERE session_id=i.session_id
                   ORDER BY coalesce(finished_at, started_at) DESC, id DESC LIMIT 1)
               WHERE i.processed_at IS NULL AND i.distillation_run_id IS NULL"""
        )
        for item, linked, ambiguous, sources, state, version in rows:
            if linked:
                counts["ordinary_linked"] += 1
                continue
            counts["unlinked"] += 1
            if ambiguous or sources > 1:
                counts["ambiguous"] += 1
            elif not sources:
                counts["missing_source"] += 1
            if state == "succeeded":
                state = "current_success" if version == distill.EXTRACTOR_VERSION else "historical_success"
            counts[state or "missing_run"] += 1
            if ready and db.execute(_SOURCE, (distill.EXTRACTOR_VERSION, item)).fetchone():
                counts["sql_matches"] += 1
    return counts


def _fingerprint(*values: object) -> str:
    return sha256(repr(values).encode()).hexdigest()


def _source(db: sqlite3.Connection, model: UserModel, inbox_id: int) -> tuple[Source, sqlite3.Row] | None:
    row = db.execute(_SOURCE, (distill.EXTRACTOR_VERSION, inbox_id)).fetchone()
    if row is None or not observation_seal_current(db, model.data_dir):
        return None
    identity = _fingerprint(model.data_dir.resolve(), tuple(row))
    return Source(inbox_id, row["id"], owner_memory_revision(db), identity), row


@contextmanager
def _transaction(model: UserModel, *, write: bool) -> Generator[sqlite3.Connection, None, None]:
    # Never share the graph's cached connection with the authority rechecking
    # consent. Nested read-only checks must not commit an in-flight repair.
    path = confined_sqlite_path(database_path(model.data_dir)).absolute().as_uri()
    uri = path + ("?mode=rw" if write else "?mode=ro")
    with closing(sqlite3.connect(uri, uri=True, timeout=sqlite_timeout(2), factory=FencedConnection)) as db, db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
        yield db


def inspect(model: UserModel, inbox_id: int) -> Source | None:
    """Return a review identity only. A match grants no processing permission."""
    with _transaction(model, write=False) as db:
        result = _source(db, model, inbox_id)
        return result[0] if result else None


def _review(source: Source, admit: Callable[[Source], Review | None]) -> Review:
    decision = admit(source)
    if (
        decision is None or decision.source != source or not decision.consent_reference.strip()
        or not decision.route_reference.strip() or decision.expires_at.tzinfo is None
        or decision.expires_at <= datetime.now(UTC)
    ):
        raise PermissionError("No current review for this source")
    return decision


def _effects(db: sqlite3.Connection, source: Source, node: int | None) -> str:
    """Pin all effects before publication. Reversing a changed claim is unsafe."""
    rows = [
        tuple(tuple(row) for row in db.execute(sql, (node,)))
        for sql in (
            "SELECT * FROM nodes WHERE id=?",
            "SELECT * FROM claim_evidence WHERE claim_kind='node' AND claim_id=?",
            "SELECT * FROM node_aliases WHERE node_id=?",
            "SELECT * FROM lifecycle_events WHERE claim_kind='node' AND claim_id=?",
            "SELECT id FROM pending_insights WHERE claim_kind='node' AND claim_id=?",
            "SELECT id FROM edges WHERE ? IN (src,dst)",
            "SELECT id FROM nodes WHERE superseded_by=?",
        )
    ]
    processed = db.execute(
        "SELECT processed_at, distillation_run_id FROM observation_inbox WHERE id=?",
        (source.inbox_id,),
    ).fetchone()
    if not processed or not processed[0] or not processed[1]:
        raise PermissionError("Recovery no longer owns the source")
    return _fingerprint(source, rows, tuple(processed))


def apply(model: UserModel, source: Source, *, admit: Callable[[Source], Review | None]) -> Receipt | None:
    """Consume one already reviewed extraction, atomically with its source link.

    Older successful runs keep their original result, attempt count and time.
    A normal finalizer must never see a newly linked pending observation.
    """
    with _transaction(model, write=True) as db:
        result = _source(db, model, source.inbox_id)
        if result is None or result[0] != source:
            if db.execute(
                "SELECT 1 FROM observation_sources o JOIN observation_inbox i ON i.id=o.observation_id "
                "WHERE o.observation_id=? AND o.turn_id=? AND i.processed_at IS NOT NULL",
                (source.inbox_id, source.turn_id),
            ).fetchone():
                return None
            raise PermissionError("Source changed since review")
        _, row = result
        review = _review(source, admit)
        raw = distill.parse_candidates(review.extraction)
        verified = distill.verify_quotes(distill.validate_candidates(raw), [dict(row, role="user")], row["session_id"])
        node = None
        if verified:
            if len(verified) != 1 or verified[0]["kind"] != "node" or raw[0].get("aliases"):
                raise ValueError("Pilot requires one independently supported observation")
            candidate = verified[0]
            statement = model._validate_content(candidate["statement"], candidate["quotes"])  # pyright: ignore[reportPrivateUsage]
            key = normalize_statement(statement)
            if db.execute(
                "SELECT 1 FROM nodes WHERE statement_key=? UNION ALL SELECT 1 FROM node_aliases WHERE alias_key=?",
                (key, key),
            ).fetchone():
                raise PermissionError("Existing claim needs separate review")
            node = model._upsert_node_tx(  # pyright: ignore[reportPrivateUsage]
                db, candidate["type"], statement, source="conversation", quotes=candidate["quotes"],
                session_id=row["session_id"], never_initiate=True, extractor_version=distill.EXTRACTOR_VERSION,
                evidence_key=f"recovery:{source.inbox_id}", direct=False, appended=True,
            )
            if node is None:
                raise PermissionError("Observation rejected")
        db.execute("INSERT INTO observation_sources (observation_id, turn_id) VALUES (?,?)",
                   (source.inbox_id, source.turn_id))
        db.execute("UPDATE turns SET observation_state='recorded' WHERE id=?", (source.turn_id,))
        db.execute("UPDATE observation_inbox SET processed_at=?, distillation_run_id=? WHERE id=?",
                   (datetime.now(UTC).isoformat(), row["run_id"], source.inbox_id))
        bump_owner_memory_revision(db)
        receipt = Receipt(source, node, _effects(db, source, node))
        if _review(source, admit) != review:
            raise PermissionError("Review changed before publication")
        return receipt


def rollback(model: UserModel, receipt: Receipt) -> None:
    """Undo only the intact pilot, aborting the transaction on any conflict."""
    source, node = receipt.source, receipt.node_id
    with _transaction(model, write=True) as db:
        if _effects(db, source, node) != receipt.fingerprint:
            raise PermissionError("Recovery effects changed")
        if db.execute(
            "DELETE FROM observation_sources WHERE observation_id=? AND turn_id=?",
            (source.inbox_id, source.turn_id),
        ).rowcount != 1 or db.execute(
            "UPDATE turns SET observation_state=NULL WHERE id=? AND observation_state='recorded'",
            (source.turn_id,),
        ).rowcount != 1:
            raise PermissionError("Recovery link changed")
        db.execute("UPDATE observation_inbox SET processed_at=NULL, distillation_run_id=NULL WHERE id=?",
                   (source.inbox_id,))
        db.execute("DELETE FROM claim_evidence WHERE claim_kind='node' AND claim_id=?", (node,))
        db.execute("DELETE FROM lifecycle_events WHERE claim_kind='node' AND claim_id=?", (node,))
        if node is not None:
            db.execute("DELETE FROM semantic_embeddings WHERE entity_kind='node' AND entity_id=?", (str(node),))
            db.execute("DELETE FROM nodes WHERE id=?", (node,))
        result = _source(db, model, source.inbox_id)
        if result is None or result[0].fingerprint != source.fingerprint:
            raise PermissionError("Original source is no longer intact")
        bump_owner_memory_revision(db)
