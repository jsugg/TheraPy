"""Move a seeded claim to its raw-lease boundary after its durable work is written."""

import sqlite3
from contextlib import closing

from therapy.memory.store import MemoryStore, VoiceIntakeRecord


def expire_seeded_voice_claim(store: MemoryStore, claim: VoiceIntakeRecord) -> None:
    """Expire exactly this fixture's token; leave retirement to the production writer."""
    assert claim.claim_token is not None
    with closing(sqlite3.connect(store.db_path)) as connection, connection:
        changed = connection.execute(
            "UPDATE voice_intake SET claim_expires_at = 0 WHERE claim_token = ?",
            (claim.claim_token,),
        )
        assert changed.rowcount == 1
