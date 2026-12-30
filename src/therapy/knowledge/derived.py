"""Project one cleanup plan onto SQLite rows or an in-memory owner archive."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass, field
from typing import cast

type Row = dict[str, object]
type Tables = dict[str, list[Row]]
type Claim = tuple[str, int]

_COLUMNS = {
    "claim_evidence": "id, claim_kind, claim_id, rationale, source_state",
    "pending_insights": "id, claim_kind, claim_id, note_payload_json",
    "proactivity_jobs": "id, topic, payload_json, state",
    "proactivity_settings": "channel, topic, enabled",
    "in_app_messages": "id, job_id, insight_id, message, channel",
    "digests": "id, job_id, content, insight_ids_json",
}


def _decode(value: object) -> object:
    if isinstance(value, str) and value:
        try:
            return json.loads(value)
        except (ValueError, RecursionError):
            return value
    return None


def strings(value: object) -> Iterable[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, item in cast(Row, value).items():
            if key in {"segments", "quotes", "text", "opening_question", "rationale", "message", "grounding", "topic", "about"}:
                yield from strings(item)
    elif isinstance(value, list):
        for item in cast(list[object], value):
            yield from strings(item)


@dataclass
class Cleanup:
    changes: list[tuple[str, object, Row, Row]] = field(default_factory=list[tuple[str, object, Row, Row]])
    counts: dict[str, int] = field(default_factory=lambda: dict(explanations=0, copies=0, schedules=0))

    def change(self, table: str, row: Row, **values: object) -> None:
        old = {key: row.get(key) for key in values}
        if old == values:
            return
        key = row["channel" if table == "proactivity_settings" else "id"]
        self.changes.append((table, key, old, values))
        if table == "claim_evidence":
            self.counts["explanations"] += 1
        elif table == "proactivity_settings" and old.get("enabled"):
            self.counts["schedules"] += 1
        else:
            self.counts["copies"] += 1
        row.update(values)

    def apply(self, db: sqlite3.Connection) -> None:
        for table, key, _, values in self.changes:
            if table == "digests" and not values.get("content"):
                db.execute("DELETE FROM digests WHERE id=?", (key,))
                continue
            if table == "in_app_messages" and not values.get("message"):
                if db.execute("DELETE FROM in_app_messages WHERE id=? AND channel='digest'", (key,)).rowcount:
                    continue
            column = "channel" if table == "proactivity_settings" else "id"
            assignments = ", ".join(f"{name}=?" for name in values)
            db.execute(f"UPDATE {table} SET {assignments} WHERE {column}=?", (*values.values(), key))


def plan(
    source: sqlite3.Connection | Tables, patterns: Collection[str], *,
    removed: Collection[Claim] = (), affected: Collection[Claim] = (),
    deleted_ids: Collection[str] = (), inactive: bool = False,
) -> Cleanup:
    from therapy.knowledge.user_model import boundary_matches

    def rows(table: str) -> Iterable[Row]:
        if isinstance(source, sqlite3.Connection):
            for record in source.execute(f"SELECT {_COLUMNS[table]} FROM {table} ORDER BY 1"):
                yield dict(record)
        else:
            yield from source[table]

    def matches(value: object) -> bool:
        return any(boundary_matches(pattern, text) for text in strings(value) for pattern in patterns)

    def claim(row: Mapping[str, object]) -> Claim:
        return str(row["claim_kind"]), int(cast(int, row["claim_id"]))

    result = Cleanup()
    parents = set(affected) | set(removed)
    for row in rows("claim_evidence"):
        if row.get("rationale") and claim(row) not in removed and (
            (inactive and row.get("source_state") != "active") or matches(row["rationale"])
        ):
            parents.add(claim(row))
            result.change("claim_evidence", row, rationale=None)

    invalid: set[str] = set()
    for row in rows("pending_insights"):
        note = _decode(row.get("note_payload_json"))
        payload = cast(Row, note) if isinstance(note, dict) else {}
        related = payload.get("related_claim_id")
        cited = payload.get("evidence_ids")
        edge = payload.get("related_edge_id")
        if (claim(row) in parents or matches(payload if isinstance(note, dict) else note)
                or (isinstance(edge, int) and ("edge", edge) in parents)
                or (isinstance(related, int) and ("node", related) in parents)
                or (isinstance(cited, list) and any(str(i) in deleted_ids for i in cast(list[object], cited)))):
            invalid.add(str(row["id"]))
            if claim(row) not in removed:
                result.change("pending_insights", row, note_payload_json=None)

    for row in rows("proactivity_settings"):
        if matches(row.get("topic")):
            result.change("proactivity_settings", row, enabled=0, topic=None)

    jobs = {r["id"]: r for r in rows("proactivity_jobs")}
    revoked: set[object] = set()
    for key, job in jobs.items():
        if matches(job.get("topic")) or matches(_decode(job.get("payload_json"))):
            revoked.add(key)
    digests: dict[object, str] = {}
    for row in rows("digests"):
        raw_ids = _decode(row.get("insight_ids_json"))
        ids = [str(i) for i in cast(list[object], raw_ids)] if isinstance(raw_ids, list) else []
        body = str(row["content"])
        if not (matches(body) or invalid.intersection(ids) or row["job_id"] in revoked):
            continue
        lines = body.splitlines()
        keep = [i for i, line in enumerate(lines[1:]) if not matches(line)
                and (i >= len(ids) or ids[i] not in invalid)]
        filtered = [lines[i + 1] for i in keep]
        retained = [ids[i] for i in keep if i < len(ids)]
        content = ""
        if row["job_id"] not in revoked and any(line.startswith("• ") for line in filtered):
            content = "\n".join(["Reflection digest", *filtered]).rstrip()
        if not content:
            revoked.add(row["job_id"])
            retained = []
        digests[row["job_id"]] = content
        result.change("digests", row, content=content, insight_ids_json=json.dumps(retained))
    for row in rows("in_app_messages"):
        key = row["job_id"]
        if key in digests:
            result.change("in_app_messages", row, message=digests[key])
        elif key in revoked or row.get("insight_id") in invalid or matches(row.get("message")):
            revoked.add(key)
            result.change("in_app_messages", row, message="")
    for key, job in jobs.items():
        if key in revoked:
            changes: Row = {"payload_json": '{"revoked":true}'}
            if matches(job.get("topic")):
                changes["topic"] = None
            if job["state"] in ("pending", "retry"):
                changes["state"] = "suppressed"
            result.change("proactivity_jobs", job, **changes)
    if isinstance(source, dict):
        source["digests"] = [d for d in source["digests"] if d.get("content")]
        retained_jobs = {d["job_id"] for d in source["digests"]}
        source["in_app_messages"] = [
            m for m in source["in_app_messages"] if m.get("channel") != "digest" or m.get("job_id") in retained_jobs
        ]
    return result


def retire(db: sqlite3.Connection, job_id: str) -> None:
    """Keep receipts and dispositions without allowing a later unmute to revive this card."""
    db.execute("""UPDATE proactivity_jobs SET payload_json='{"revoked":true}' WHERE id=?""", (job_id,))
    db.execute("UPDATE in_app_messages SET message='' WHERE job_id=?", (job_id,))


def withdraw(
    db: sqlite3.Connection, *, claim: Claim | None = None, session: str | None = None,
    insight: str | None = None, topic: str | None = None,
) -> None:
    from therapy.knowledge.user_model import boundary_matches

    if insight:
        row = db.execute("SELECT claim_kind,claim_id FROM pending_insights WHERE id=?", (insight,)).fetchone()
        if row:
            claim = row[0], row[1]
    claims: set[Claim] = {claim} if claim else set()
    if topic:
        for kind, table, column in (("node", "nodes", "statement"), ("edge", "edges", "statement"),
                                    ("node", "node_aliases", "alias")):
            key = "node_id" if table == "node_aliases" else "id"
            for item, text in db.execute(f"SELECT {key}, {column} FROM {table}"):
                if topic.casefold() in text.casefold() or boundary_matches(topic, text):
                    claims.add((kind, item))
    endpoints: set[int] = set()
    if claim and claim[0] == "edge":
        edge_row = db.execute("SELECT src,dst FROM edges WHERE id=?", (claim[1],)).fetchone()
        if edge_row:
            endpoints.update(edge_row)
    sessions: set[str] = {session} if session else set()
    for affected in claims:
        sessions.update(r[0] for r in db.execute(
            "SELECT source_session_id FROM claim_evidence WHERE claim_kind=? AND claim_id=? "
            "AND source_session_id IS NOT NULL", affected,
        ))
    for row in db.execute(
        """SELECT j.id, j.payload_json, m.message, m.insight_id, p.claim_kind, p.claim_id, p.note_payload_json, j.topic
           FROM proactivity_jobs j JOIN in_app_messages m ON j.id=m.job_id
           LEFT JOIN pending_insights p ON p.id=m.insight_id
           WHERE j.channel='check_in'"""
    ).fetchall():
        raw = _decode(row[1])
        payload: Row = cast(Row, raw) if isinstance(raw, dict) else {}
        source = payload.get("source")
        binding: Row = cast(Row, source) if isinstance(source, dict) else {}
        if row[7] and not row[3] and not binding and not payload.get("grounding"):
            continue
        note = _decode(row[6])
        reflection: Row = cast(Row, note) if isinstance(note, dict) else {}
        secondary = reflection.get("related_claim_id")
        edge = reflection.get("related_edge_id")
        key = binding.get("id")
        if ((row[4], row[5]) in claims
                or (isinstance(secondary, int) and ("node", secondary) in claims)
                or (isinstance(edge, int) and ("edge", edge) in claims)
                or (binding.get("kind") == "memory" and isinstance(key, int) and (("node", key) in claims or key in endpoints))
                or (binding.get("kind") == "session" and key in sessions)
                or (topic and any(topic.casefold() in t.casefold() or boundary_matches(topic, t)
                                  for t in (row[2], *strings(reflection), *strings(payload.get("grounding")))))):
            retire(db, row[0])
