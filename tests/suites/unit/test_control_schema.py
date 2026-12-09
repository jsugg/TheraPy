from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from tests.suites.unit.test_data_operations import BOOT
from tests.suites.unit.test_data_operations import (
    legacy_owner_layout as legacy_owner_layout,
)
from tests.suites.unit.test_data_operations import ownership as ownership
from therapy import data_operations as operations
from therapy.voice.workers.boot_record import DataDirOwnership

if TYPE_CHECKING:
    from therapy.data import DataSovereignty


@pytest.mark.parametrize("constraint", ["primary_key", "foreign_key", "not_null", "default", "check"])
def test_enrollment_checks_identity_constraints_not_only_column_names(tmp_path: Path, ownership: DataDirOwnership, legacy_owner_layout: tuple[DataSovereignty, str], constraint: str) -> None:
    service, _ = legacy_owner_layout
    with sqlite3.connect(service.store.db_path) as writer:
        sql = writer.execute("SELECT sql FROM sqlite_schema WHERE name='answer_display_outbox'").fetchone()[0]
        if constraint == "primary_key":
            sql = sql.replace("PRIMARY KEY", "", 1)
        elif constraint == "foreign_key":
            sql = re.sub(r"REFERENCES turns\(id\) ON DELETE CASCADE", "", sql, count=1)
        elif constraint == "not_null":
            sql = sql.replace("NOT NULL", "", 1)
        elif constraint == "default":
            sql = sql.replace("DEFAULT 'pending'", "", 1)
        else:
            sql = sql.replace("CHECK(state IN ('pending', 'delivered', 'deferred'))", "", 1)
        writer.execute("DROP TABLE answer_display_outbox")
        writer.execute(sql)
    with pytest.raises(operations.ControlDamaged):
        operations.DataOperations(tmp_path).initialize(ownership, boot_id=BOOT)
    assert not (tmp_path / ".data-control-format.json").exists()
    with sqlite3.connect(service.store.db_path) as reader:
        assert reader.execute("SELECT COUNT(*) FROM turns").fetchone()[0] == 1


def test_enrollment_checks_acceptance_uniqueness(tmp_path: Path, ownership: DataDirOwnership, legacy_owner_layout: tuple[DataSovereignty, str]) -> None:
    service, _ = legacy_owner_layout
    with sqlite3.connect(service.store.db_path) as writer:
        sql=writer.execute("SELECT sql FROM sqlite_schema WHERE name='voice_intake'").fetchone()[0]
        changed=sql.replace("UNIQUE(session_id, session_ordinal)", "CHECK(1)")
        assert changed != sql
        writer.execute("DROP TABLE voice_intake")
        writer.execute(changed)
    with pytest.raises(operations.ControlDamaged):
        operations.DataOperations(tmp_path).initialize(ownership,boot_id=BOOT)
    assert not (tmp_path / ".data-control-format.json").exists()



def test_supported_identity_schema_enrolls_with_rows_kept(tmp_path: Path, ownership: DataDirOwnership, legacy_owner_layout: tuple[DataSovereignty, str]) -> None:
    service, _ = legacy_owner_layout
    state=operations.DataOperations(tmp_path).initialize(ownership,boot_id=BOOT)
    assert state.phase == "BOOT"
    assert state.active_epoch == 0
    with sqlite3.connect(service.store.db_path) as reader:
        assert reader.execute("SELECT COUNT(*) FROM turns").fetchone()[0] == 1


@pytest.mark.parametrize("constraint", ["primary_key", "not_null", "check"])
def test_enrollment_checks_optional_restore_identity(tmp_path: Path, ownership: DataDirOwnership, legacy_owner_layout: tuple[DataSovereignty, str], constraint: str) -> None:
    service, _ = legacy_owner_layout
    sql="CREATE TABLE owner_restore_generation(id INTEGER PRIMARY KEY CHECK(id=1),token TEXT NOT NULL)"
    if constraint == "primary_key":
        sql=sql.replace("PRIMARY KEY", "")
    elif constraint == "not_null":
        sql=sql.replace("NOT NULL", "")
    else:
        sql=sql.replace("CHECK(id=1)", "")
    with sqlite3.connect(service.store.db_path) as writer:
        writer.execute(sql)
    with pytest.raises(operations.ControlDamaged):
        operations.DataOperations(tmp_path).initialize(ownership,boot_id=BOOT)
    assert not (tmp_path / ".data-control-format.json").exists()
