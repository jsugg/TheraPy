"""The observation_state column keeps enrollment and restore working on every turns layout.

The owner's control plane pins a hash of the turns table's columns, in order. A new
database, one upgraded from before the column, one the store has not opened since
then, and a restored archive must all enroll.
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

PINNED = operations._OWNER_IDENTITY_SCHEMAS["turns"]  # pyright: ignore[reportPrivateUsage]
EARLIER = operations._EARLIER_OWNER_IDENTITY_SCHEMAS["turns"]  # pyright: ignore[reportPrivateUsage]
WORDS = "My boat is named Wren."


def _identity(db: Path) -> str:
    with sqlite3.connect(db) as reader:
        identity = cast(Callable[[sqlite3.Connection, str], object], vars(operations.DataOperations)["_identity_schema"])
        schema = identity(reader, "turns")
    canonical = cast(Callable[[object], str], operations._canonical)  # pyright: ignore[reportPrivateUsage]
    return sha256(canonical(schema).encode()).hexdigest()


def _columns(db: Path) -> list[str]:
    with sqlite3.connect(db) as reader:
        return [str(row[1]) for row in reader.execute("PRAGMA table_info(turns)")]


def _close(data: DataSovereignty) -> None:
    data.store.invalidate_connections()
    data.model.invalidate_connections()


def _without_observation_state(data: DataSovereignty) -> None:
    _close(data)
    with sqlite3.connect(data.db_path) as writer:
        writer.execute("DROP TABLE IF EXISTS observation_sources")
        writer.execute("ALTER TABLE turns DROP COLUMN interrupted_reason")
        writer.execute("ALTER TABLE turns DROP COLUMN observation_state")


def _without_interrupted_reason(data: DataSovereignty) -> None:
    _close(data)
    with sqlite3.connect(data.db_path) as writer:
        writer.execute("ALTER TABLE turns DROP COLUMN interrupted_reason")


def _stored(root: Path, *, upgraded: bool) -> DataSovereignty:
    data = DataSovereignty(root)
    if upgraded:
        _without_observation_state(data)
        data = DataSovereignty(root)
    session = data.store.create_session()
    turn = data.store.add_turn(session, "user", "text", "en", WORDS, client_turn_id="t-schema")
    assert data.model.add_observation(
        WORDS, session_id=session, language="en",
        client_turn_id=f"http-turn:{session}:{turn}", source_turn_id=turn,
    ) is not None
    _close(data)
    return data


def test_new_and_upgraded_databases_have_the_pinned_turns_identity(tmp_path: Path) -> None:
    fresh = _stored(tmp_path / "fresh", upgraded=False)
    upgraded = _stored(tmp_path / "upgraded", upgraded=True)
    assert _columns(fresh.db_path) == _columns(upgraded.db_path)
    assert _columns(fresh.db_path)[-2:] == ["observation_state", "interrupted_reason"]
    assert _identity(fresh.db_path) == _identity(upgraded.db_path) == PINNED
    assert PINNED not in EARLIER


@pytest.mark.parametrize("upgraded", [False, True])
def test_new_and_upgraded_databases_enroll(tmp_path: Path, ownership: object, upgraded: bool) -> None:
    _stored(tmp_path, upgraded=upgraded)
    state = operations.DataOperations(tmp_path).initialize(ownership, boot_id=BOOT)  # type: ignore[arg-type]
    assert state.phase == "BOOT"


def test_a_database_the_store_has_not_opened_since_the_column_enrolls(tmp_path: Path, ownership: object) -> None:
    data = _stored(tmp_path, upgraded=False)
    _without_observation_state(data)
    assert _identity(data.db_path) in EARLIER
    state = operations.DataOperations(tmp_path).initialize(ownership, boot_id=BOOT)  # type: ignore[arg-type]
    assert state.phase == "BOOT"


def test_a_database_without_interrupted_reason_enrolls(tmp_path: Path, ownership: object) -> None:
    data = _stored(tmp_path, upgraded=False)
    _without_interrupted_reason(data)
    assert _identity(data.db_path) in EARLIER
    state = operations.DataOperations(tmp_path).initialize(ownership, boot_id=BOOT)  # type: ignore[arg-type]
    assert state.phase == "BOOT"


def test_a_database_upgraded_with_interrupted_reason_enrolls(tmp_path: Path, ownership: object) -> None:
    data = _stored(tmp_path, upgraded=False)
    _without_interrupted_reason(data)
    reopened = DataSovereignty(tmp_path)
    _close(reopened)
    assert _identity(reopened.db_path) == PINNED
    state = operations.DataOperations(tmp_path).initialize(ownership, boot_id=BOOT)  # type: ignore[arg-type]
    assert state.phase == "BOOT"


@pytest.mark.parametrize("upgraded", [False, True])
def test_a_restored_archive_enrolls(tmp_path: Path, ownership: object, upgraded: bool) -> None:
    source = _stored(tmp_path / "source", upgraded=upgraded)
    snapshot = json.loads(source.export_json())
    assert snapshot["observation_source_turns"]
    restored = DataSovereignty(tmp_path)
    restored.restore_snapshot(snapshot)
    _close(restored)
    assert _identity(restored.db_path) == PINNED
    with sqlite3.connect(restored.db_path) as reader:
        assert reader.execute("SELECT COUNT(*) FROM observation_sources").fetchone()[0] == 1
    state = operations.DataOperations(tmp_path).initialize(ownership, boot_id=BOOT)  # type: ignore[arg-type]
    assert state.phase == "BOOT"
