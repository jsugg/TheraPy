"""The stream_provenance column keeps enrollment and restore working on new and upgraded databases.

The owner's control plane pins a hash of voice_intake's columns, in order. A new database
and one upgraded from before the column must hash the same, and a restored archive that
carries the column must enroll.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable
from hashlib import sha256
from pathlib import Path
from typing import cast

import pytest

from tests.suites.unit.test_data_operations import BOOT
from tests.suites.unit.test_data_operations import ownership as ownership
from therapy import data_operations as operations
from therapy.data import DataSovereignty

RECORD = json.dumps({"version": 1, "marks": [{"kind": "reply_playing", "first_sample": 0, "end_sample": 160}]})
PINNED = operations._OWNER_IDENTITY_SCHEMAS["voice_intake"]  # pyright: ignore[reportPrivateUsage]


def _identity(db: Path) -> str:
    with sqlite3.connect(db) as reader:
        identity = cast(Callable[[sqlite3.Connection, str], object], vars(operations.DataOperations)["_identity_schema"])
        schema = identity(reader, "voice_intake")
    canonical = cast(Callable[[object], str], operations._canonical)  # pyright: ignore[reportPrivateUsage]
    return sha256(canonical(schema).encode()).hexdigest()


def _columns(db: Path) -> list[str]:
    with sqlite3.connect(db) as reader:
        return [str(row[1]) for row in reader.execute("PRAGMA table_info(voice_intake)")]


def _streamed(root: Path, *, upgraded: bool) -> DataSovereignty:
    data = DataSovereignty(root)
    if upgraded:
        data.store.invalidate_connections()
        with sqlite3.connect(data.db_path) as writer:
            writer.execute("ALTER TABLE voice_intake DROP COLUMN stream_provenance")
        data = DataSovereignty(root)
    session = data.store.create_session()
    intake = data.store.accept_voice_intake(session, "t-schema", b"\x01\x00" * 160, 16_000)
    assert data.store.record_stream_provenance(session, "t-schema", intake.sha256, RECORD)
    data.store.invalidate_connections()
    data.model.invalidate_connections()
    return data


def test_new_and_upgraded_databases_have_the_pinned_voice_intake_identity(tmp_path: Path) -> None:
    fresh = _streamed(tmp_path / "fresh", upgraded=False)
    upgraded = _streamed(tmp_path / "upgraded", upgraded=True)
    assert _columns(fresh.db_path) == _columns(upgraded.db_path)
    assert _columns(fresh.db_path)[-1] == "stream_provenance"
    assert _identity(fresh.db_path) == _identity(upgraded.db_path) == PINNED


def test_a_database_with_streamed_provenance_enrolls(tmp_path: Path, ownership: object) -> None:
    _streamed(tmp_path, upgraded=True)
    state = operations.DataOperations(tmp_path).initialize(ownership, boot_id=BOOT)  # type: ignore[arg-type]
    assert state.phase == "BOOT"


@pytest.mark.parametrize("upgraded", [False, True])
def test_a_restored_archive_with_provenance_enrolls(tmp_path: Path, ownership: object, upgraded: bool) -> None:
    source = _streamed(tmp_path / "source", upgraded=upgraded)
    snapshot = json.loads(source.export_json())
    restored = DataSovereignty(tmp_path)
    restored.restore_snapshot(snapshot)
    assert restored.store.voice_stream_provenance("t-schema") == RECORD
    restored.store.invalidate_connections()
    restored.model.invalidate_connections()
    assert _identity(restored.db_path) == PINNED
    state = operations.DataOperations(tmp_path).initialize(ownership, boot_id=BOOT)  # type: ignore[arg-type]
    assert state.phase == "BOOT"
