"""Which knowledge claims each delivered greeting and digest quotes.

A delete of a claim removes the outreach that quotes it by identity, so a kept
claim whose wording begins with a deleted one keeps its greeting. Rows
delivered before quotes were recorded match whole statements unique to the
deleted claims. A statement containing the bullet separator can be ambiguous
in a legacy digest.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Callable, Iterable, Sequence
from typing import Literal, NamedTuple

GREETING_PREFIX = "One observation is waiting for your take: "
DIGEST_HEADER = "Reflection digest"
BULLET = "\n• "
ELIGIBLE_STATES = ("queued", "delivered", "snoozed")

ClaimKind = Literal["node", "edge"]


class Quote(NamedTuple):
    pending_id: str
    kind: ClaimKind
    claim_id: int
    statement: str


def render_greeting(statement: str) -> str:
    return GREETING_PREFIX + statement


def render_digest(statements: Iterable[str]) -> str:
    return DIGEST_HEADER + "".join(BULLET + statement for statement in statements)


def ensure_table(connection: sqlite3.Connection) -> None:
    """Create the quote index once; outside the versioned schema, as it is derived."""
    if connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'outreach_quotes'"
    ).fetchone():
        return
    with connection:
        connection.execute("BEGIN IMMEDIATE")
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS outreach_quotes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                message_id TEXT REFERENCES in_app_messages(id) ON DELETE CASCADE,
                digest_id TEXT REFERENCES digests(id) ON DELETE CASCADE,
                position INTEGER NOT NULL,
                claim_kind TEXT NOT NULL CHECK(claim_kind IN ('node','edge')),
                claim_id INTEGER NOT NULL,
                statement TEXT NOT NULL,
                CHECK((message_id IS NULL) <> (digest_id IS NULL))
            )
            """
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS outreach_quotes_claim "
            "ON outreach_quotes(claim_kind, claim_id)"
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS outreach_quotes_message "
            "ON outreach_quotes(message_id)"
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS outreach_quotes_digest "
            "ON outreach_quotes(digest_id)"
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS in_app_messages_greeting_text "
            "ON in_app_messages(message) WHERE channel = 'greeting'"
        )


def still_due(connection: sqlite3.Connection, quotes: Sequence[Quote]) -> list[Quote]:
    """The quotes whose proposal and claim still exist, read under the write lock."""
    states = ",".join("?" for _ in ELIGIBLE_STATES)
    due: list[Quote] = []
    for quote in quotes:
        table = "nodes" if quote.kind == "node" else "edges"
        if (
            connection.execute(
                f"SELECT 1 FROM pending_insights WHERE id = ? AND claim_kind = ? "
                f"AND claim_id = ? AND statement_snapshot = ? AND state IN ({states})",
                (
                    quote.pending_id,
                    quote.kind,
                    quote.claim_id,
                    quote.statement,
                    *ELIGIBLE_STATES,
                ),
            ).fetchone()
            and connection.execute(
                f"SELECT 1 FROM {table} WHERE id = ?", (quote.claim_id,)
            ).fetchone()
        ):
            due.append(quote)
    return due


def record(
    connection: sqlite3.Connection,
    quotes: Sequence[Quote],
    *,
    message_id: str | None = None,
    digest_id: str | None = None,
) -> None:
    connection.executemany(
        """
        INSERT INTO outreach_quotes (
            message_id, digest_id, position, claim_kind, claim_id, statement
        ) VALUES (?, ?, ?, ?, ?, ?)
        """,
        [
            (
                message_id,
                digest_id,
                position,
                quote.kind,
                quote.claim_id,
                quote.statement,
            )
            for position, quote in enumerate(quotes)
        ],
    )


def scrub(
    connection: sqlite3.Connection,
    claims: Iterable[tuple[ClaimKind, int]],
    statements: Iterable[str],
    *,
    containing: Callable[[str], bool] | None = None,
) -> None:
    """Remove the outreach that quotes removed claims, inside the delete's transaction.

    `claims` match by identity; `statements` are the removed claims' wordings,
    matched as whole units against rows that carry no quotes; `containing`
    matches any text at all, for a purge by word.
    """
    if not connection.in_transaction:
        raise RuntimeError("scrub runs inside the delete's write transaction")
    removed = set(claims)
    texts = {text for text in statements if text.strip()}
    for kind, table in (("node", "nodes"), ("edge", "edges")):
        if not texts:
            break
        for claim_id, statement in connection.execute(
            f"""
            SELECT id, statement FROM {table}
            UNION ALL
            SELECT claim.id, pending.statement_snapshot
            FROM pending_insights AS pending
            JOIN {table} AS claim ON claim.id = pending.claim_id
            WHERE pending.claim_kind = ?
            """,
            (kind,),
        ):
            if (kind, claim_id) not in removed:
                texts.discard(statement)
                if not texts:
                    break
    touched: set[str] = set()
    for kind, claim_id in removed:
        for row in connection.execute(
            "SELECT message_id, digest_id FROM outreach_quotes "
            "WHERE claim_kind = ? AND claim_id = ?",
            (kind, claim_id),
        ).fetchall():
            if row[0] is not None:
                connection.execute(
                    "DELETE FROM in_app_messages WHERE id = ?", (row[0],)
                )
            else:
                touched.add(str(row[1]))
    for text in texts:
        connection.execute(
            """
            DELETE FROM in_app_messages
            WHERE channel = 'greeting' AND message = ?
              AND NOT EXISTS (
                  SELECT 1 FROM outreach_quotes WHERE message_id = in_app_messages.id
              )
            """,
            (render_greeting(text),),
        )
    if texts:
        for row in connection.execute(
            """
            SELECT id FROM digests
            WHERE NOT EXISTS (
                SELECT 1 FROM outreach_quotes WHERE digest_id = digests.id
            )
            """
        ).fetchall():
            touched.add(str(row[0]))
    if containing is not None:
        for row in connection.execute(
            "SELECT id, message FROM in_app_messages"
        ).fetchall():
            if containing(str(row[1])):
                connection.execute(
                    "DELETE FROM in_app_messages WHERE id = ?", (row[0],)
                )
        touched.update(
            str(row[0]) for row in connection.execute("SELECT id FROM digests")
        )
    for digest_id in touched:
        _drop_items(
            connection,
            digest_id,
            lambda kind, claim_id, text: (
                (kind, claim_id) in removed
                or (containing is not None and containing(text))
            ),
            lambda text: text in texts or (containing is not None and containing(text)),
        )


def _drop_items(
    connection: sqlite3.Connection,
    digest_id: str,
    quoted: Callable[[ClaimKind, int, str], bool],
    unquoted: Callable[[str], bool],
) -> None:
    digest = connection.execute(
        "SELECT job_id, content FROM digests WHERE id = ?", (digest_id,)
    ).fetchone()
    if digest is None:
        return
    rows = connection.execute(
        "SELECT id, claim_kind, claim_id, statement FROM outreach_quotes "
        "WHERE digest_id = ? ORDER BY position",
        (digest_id,),
    ).fetchall()
    if rows:
        dropped = [row[0] for row in rows if quoted(row[1], int(row[2]), str(row[3]))]
        if not dropped:
            return
        connection.executemany(
            "DELETE FROM outreach_quotes WHERE id = ?", [(item,) for item in dropped]
        )
        items = [str(row[3]) for row in rows if row[0] not in dropped]
    else:
        content = str(digest[1])
        parsed = content.split(BULLET)[1:]
        items = [item for item in parsed if not unquoted(item)]
        if items == parsed:
            return
    if items:
        connection.execute(
            "UPDATE digests SET content = ? WHERE id = ?",
            (render_digest(items), digest_id),
        )
    else:
        connection.execute("DELETE FROM digests WHERE id = ?", (digest_id,))
        connection.execute(
            "DELETE FROM in_app_messages WHERE job_id = ?", (str(digest[0]),)
        )
