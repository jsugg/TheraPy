"""Name and birthday with the account's own data: export, restore, erase, older builds."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from therapy.data import DataSovereignty
from therapy.dialogue.profile import Profile
from therapy.knowledge.schema import SCHEMA_VERSION
from therapy.memory import MemoryStore

pytestmark = pytest.mark.integration

ANA = Profile("Ana", date(1990, 5, 17))


def _save(store: MemoryStore, profile: Profile = ANA) -> None:
    store.set_profile(name=profile.name, birthday=profile.birthday, celebrate=profile.celebrate)


def test_a_profile_survives_a_restart(data_dir: Path) -> None:
    assert MemoryStore(data_dir).get_profile() == Profile()
    _save(MemoryStore(data_dir))
    assert MemoryStore(data_dir).get_profile() == ANA


def test_saving_one_answer_keeps_the_others(data_dir: Path) -> None:
    store = MemoryStore(data_dir)
    _save(store)
    store.set_profile(celebrate=False)
    store.set_profile(name="Nita")
    assert store.get_profile() == Profile("Nita", date(1990, 5, 17), celebrate=False)


@pytest.mark.parametrize("celebrate", [True, False])
def test_a_profile_is_exported_and_restored(tmp_path: Path, data_dir: Path, celebrate: bool) -> None:
    service = DataSovereignty(data_dir)
    _save(service.store, Profile("Ana", date(1990, 5, 17), celebrate))
    snapshot = json.loads(service.export_json())
    assert snapshot["preferences"] == {
        "preferred_name": "Ana", "birthday": "1990-05-17",
        "birthday_celebration": "on" if celebrate else "off",
    }

    elsewhere = DataSovereignty(tmp_path / "elsewhere")
    elsewhere.restore_snapshot(snapshot)
    assert elsewhere.store.get_profile() == Profile("Ana", date(1990, 5, 17), celebrate)


@pytest.mark.parametrize("damaged", [
    {"preferred_name": 3, "birthday": "1990-05-17"},
    {"preferred_name": "Ana", "birthday": "yesterday"},
    {"preferred_name": "x" * 41, "birthday": None},
    {"preferred_name": "Ana", "birthday": "9999-01-01"},
])
def test_a_damaged_answer_never_rejects_the_archive(data_dir: Path, damaged: dict[str, object]) -> None:
    service = DataSovereignty(data_dir)
    snapshot = service.export_snapshot()
    snapshot["preferences"] = damaged
    service.restore_snapshot(snapshot)
    restored = service.store.get_profile()
    assert restored.name in {None, "Ana"}
    assert restored.birthday in {None, date(1990, 5, 17)}
    assert restored != ANA


def test_a_wish_already_said_is_still_said_after_a_restore(tmp_path: Path, data_dir: Path) -> None:
    service = DataSovereignty(data_dir)
    today = datetime.now(UTC).date()
    _save(service.store, Profile("Ana", today.replace(year=1992)))
    session = service.store.create_session()
    service.store.add_turn(session, "assistant", "text", "en", "Happy birthday, Ana!")
    snapshot = json.loads(service.export_json())
    assert snapshot["preferences"]["birthday_wished"] == today.isoformat()

    elsewhere = DataSovereignty(tmp_path / "elsewhere")
    elsewhere.restore_snapshot(snapshot)
    assert "already wished" in elsewhere.store.person_note(1)


def test_erasing_everything_forgets_the_person(data_dir: Path) -> None:
    service = DataSovereignty(data_dir)
    _save(service.store)
    service.delete_all()
    assert service.store.get_profile() == Profile()
    with sqlite3.connect(service.store.db_path) as connection:
        assert connection.execute("SELECT count(*) FROM account_preferences").fetchone() == (0,)


def test_the_schema_version_stays_so_an_older_build_still_starts(data_dir: Path) -> None:
    """An older build refuses a newer schema version and ignores unknown preferences."""
    store = MemoryStore(data_dir)
    with sqlite3.connect(store.db_path) as connection:
        before = connection.execute("SELECT name, sql FROM sqlite_master ORDER BY name").fetchall()
    _save(store)
    with sqlite3.connect(store.db_path) as connection:
        assert connection.execute("SELECT name, sql FROM sqlite_master ORDER BY name").fetchall() == before
    assert SCHEMA_VERSION == 10
    assert store.get_conversation_style() == "standard"
    assert store.get_accessibility_preferences() == ("normal", 1.0, "normal")
