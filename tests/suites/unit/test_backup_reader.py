"""Read-only export must work before any encryption tool is installed."""

import json
import sqlite3
from pathlib import Path

from scripts import backup_nightly as backup
from tests.suites.unit.test_backup_r79 import seed_jobs, tree_hashes
from therapy.data import DataSovereignty


def test_reader_export_preserves_every_source_byte_and_job(data_dir: Path) -> None:
    service = DataSovereignty(data_dir)
    seed_jobs(data_dir)
    with sqlite3.connect(service.db_path) as writer:
        writer.execute("PRAGMA wal_autocheckpoint=0")
        writer.execute(
            "UPDATE proactivity_jobs SET attempt_count=3 WHERE state='processing'"
        )
        writer.commit()
        before = tree_hashes(data_dir)
        payload = backup.reader_export(data_dir)
        assert tree_hashes(data_dir) == before
        exported = json.loads(payload)
        assert {
            row["id"]: row["state"] for row in exported["tables"]["proactivity_jobs"]
        } == {
            state: state
            for state in (
                "pending",
                "processing",
                "retry",
                "delivered",
                "suppressed",
                "failed",
            )
        }
        writer.execute(
            "UPDATE proactivity_jobs SET attempt_count=4 WHERE state='processing'"
        )
        writer.commit()
        assert writer.execute(
            "SELECT attempt_count FROM proactivity_jobs WHERE id='processing'"
        ).fetchone() == (4,)
    service.store.invalidate_connections()
    service.model.invalidate_connections()
