"""The account's conversation style: stored, exported, restored, erased, rolled back."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from uuid import uuid4

import pytest

from therapy.data import DataSovereignty
from therapy.data_operations import DataOperations
from therapy.knowledge.schema import SCHEMA_VERSION
from therapy.memory import MemoryStore
from therapy.voice.workers.boot_record import DataDirOwnership, ownership_lock

pytestmark = pytest.mark.integration


def _drop_preferences(db_path: Path) -> None:
    """The database as a build from before conversation styles left it."""
    with sqlite3.connect(db_path) as connection:
        connection.execute("DROP TABLE account_preferences")


def test_a_style_round_trips_and_a_fresh_account_reads_standard(data_dir: Path) -> None:
    store = MemoryStore(data_dir)
    assert store.get_conversation_style() == "standard"

    assert store.set_conversation_style("short_clear") == "short_clear"
    assert MemoryStore(data_dir).get_conversation_style() == "short_clear"

    store.set_conversation_style("to_the_point")
    assert store.get_conversation_style() == "to_the_point"
    with sqlite3.connect(store.db_path) as connection:
        rows = connection.execute("SELECT key, value FROM account_preferences").fetchall()
    assert rows == [("conversation_style", "to_the_point")]


def test_an_unknown_stored_value_reads_as_standard(data_dir: Path) -> None:
    store = MemoryStore(data_dir)
    with sqlite3.connect(store.db_path) as connection:
        connection.execute(
            "INSERT INTO account_preferences VALUES ('conversation_style', 'kids', 'x')"
        )
    assert store.get_conversation_style() == "standard"


def test_an_unknown_style_is_never_written(data_dir: Path) -> None:
    store = MemoryStore(data_dir)
    with pytest.raises(ValueError, match="unknown conversation style"):
        store.set_conversation_style("kids")  # type: ignore[arg-type]
    assert store.get_conversation_style() == "standard"


def test_erasing_everything_clears_the_style(data_dir: Path) -> None:
    service = DataSovereignty(data_dir)
    service.store.set_conversation_style("short_clear")

    service.delete_all()

    assert service.store.get_conversation_style() == "standard"
    with sqlite3.connect(service.store.db_path) as connection:
        assert connection.execute("SELECT count(*) FROM account_preferences").fetchone() == (0,)


def test_an_account_that_never_chose_exports_no_preferences(data_dir: Path) -> None:
    snapshot = DataSovereignty(data_dir).export_snapshot()
    assert "preferences" not in snapshot


def test_export_from_a_database_without_the_table(data_dir: Path) -> None:
    service = DataSovereignty(data_dir)
    _drop_preferences(service.db_path)
    snapshot = service.export_snapshot()
    assert "preferences" not in snapshot


def test_a_chosen_style_is_exported_and_restored(tmp_path: Path, data_dir: Path) -> None:
    service = DataSovereignty(data_dir)
    service.store.set_conversation_style("to_the_point")
    snapshot = json.loads(service.export_json())
    assert snapshot["preferences"] == {"conversation_style": "to_the_point"}
    assert snapshot["knowledge_schema_version"] == SCHEMA_VERSION == 10

    elsewhere = DataSovereignty(tmp_path / "elsewhere")
    elsewhere.restore_snapshot(snapshot)
    assert elsewhere.store.get_conversation_style() == "to_the_point"


def test_a_v7_archive_without_preferences_restores_as_standard(data_dir: Path) -> None:
    service = DataSovereignty(data_dir)
    snapshot = service.export_snapshot()
    assert "preferences" not in snapshot
    service.store.set_conversation_style("short_clear")

    service.restore_snapshot(snapshot)

    assert service.store.get_conversation_style() == "standard"


@pytest.mark.parametrize(
    "preferences",
    ["short_clear", None, [], {"conversation_style": "kids"}, {"conversation_style": 3}, {}],
)
def test_malformed_preferences_never_reject_the_archive(
    data_dir: Path, preferences: object
) -> None:
    service = DataSovereignty(data_dir)
    snapshot = service.export_snapshot()
    snapshot["preferences"] = preferences
    service.store.set_conversation_style("to_the_point")

    service.restore_snapshot(snapshot)

    assert service.store.get_conversation_style() == "standard"


def test_restore_into_a_database_that_never_had_the_table(
    tmp_path: Path, data_dir: Path
) -> None:
    source = DataSovereignty(data_dir)
    source.store.set_conversation_style("short_clear")
    snapshot = source.export_snapshot()

    stage = DataSovereignty(tmp_path / "stage")
    _drop_preferences(stage.db_path)
    stage.store.invalidate_connections()

    stage.restore_snapshot(snapshot)

    with sqlite3.connect(stage.db_path) as connection:
        assert connection.execute(
            "SELECT key, value FROM account_preferences"
        ).fetchall() == [("conversation_style", "short_clear")]


def test_a_database_from_before_styles_still_enrolls(data_dir: Path) -> None:
    """Rollback and upgrade both cross a database without the table. It must stay
    out of the owner-schema check, or a pre-styles database reads as damaged."""
    service = DataSovereignty(data_dir)
    _drop_preferences(service.db_path)
    service.store.invalidate_connections()
    service.model.invalidate_connections()
    owner = DataDirOwnership.take(ownership_lock(data_dir / "voice-workers.json"))
    assert owner is not None
    try:
        state = DataOperations(data_dir).initialize(owner, boot_id=str(uuid4()))
    finally:
        owner.release()
    assert state.phase == "BOOT"
