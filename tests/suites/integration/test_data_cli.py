"""Complete CLI/API owner-data export, restore, and erasure."""

from __future__ import annotations

import io
import json
import logging
import os
import shutil
import sqlite3
from collections.abc import Generator, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Literal, cast

import numpy as np
import pytest

from tests.utils.type_contracts import HttpTestClient, MetricCall
from therapy.data import DataSovereignty
from therapy.dialogue.outreach import ProactivityService
from therapy.knowledge.embeddings import EmbeddingMetadata
from therapy.knowledge.research import ResearchKB
from therapy.knowledge.user_model import UserModel
from therapy.memory import MemoryStore
from therapy.memory import __main__ as cli_module
from therapy.memory.__main__ import main
from therapy.write_fence import FencedConnection


class _CapturedSpan:
    """Minimal span double for finite migration-version assertions."""

    def __init__(self) -> None:
        self.attributes: dict[str, int | str] = {}

    def set_attribute(self, key: str, value: int | str) -> None:
        self.attributes[key] = value


@pytest.fixture
def broad_log() -> Iterator[io.StringIO]:
    """Capture fixed-schema broad events as their exported JSON form."""
    from therapy.observability.logging import BroadJsonFormatter

    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(
        BroadJsonFormatter(service_version="0.1.0", environment="test")
    )
    logger = logging.getLogger("therapy.broad")
    previous_handlers = logger.handlers
    previous_level = logger.level
    previous_propagate = logger.propagate
    logger.handlers = [handler]
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    try:
        yield stream
    finally:
        logger.handlers = previous_handlers
        logger.setLevel(previous_level)
        logger.propagate = previous_propagate


def _broad_events(stream: io.StringIO) -> list[dict[str, object]]:
    """Decode captured broad records."""
    from therapy.observability.interactions import require_json_object

    return [
        cast(
            dict[str, object],
            require_json_object(json.loads(line), "test.log.event"),
        )
        for line in stream.getvalue().splitlines()
        if line
    ]


class ExportEmbedder:
    @property
    def metadata(self) -> EmbeddingMetadata:
        return EmbeddingMetadata("export-test", "v1", 2)

    @staticmethod
    def _vector(_text: str) -> np.ndarray:
        return np.asarray([1.0, 0.0], dtype=np.float32)

    def embed_documents(self, texts: list[str]) -> list[np.ndarray]:
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> np.ndarray:
        return self._vector(text)


def _seed(data_dir: Path) -> tuple[str, int]:
    store = MemoryStore(data_dir)
    session_id = store.create_session()
    store.add_turn(
        session_id,
        "user",
        "voice",
        "en",
        "I journaled today.",
        audio=b"\x00\x00\x01\x00",
    )
    store.end_session(session_id, "The user journaled today.")
    store.ensure_recap(session_id, "You journaled.")
    model = UserModel(data_dir)
    node_id = model.add_user_statement("identity_fact", "The user journals.")
    assert node_id is not None
    model.add_boundary("never_initiate", "private topic")
    research = ResearchKB(data_dir, embedder=ExportEmbedder())
    research.ingest("Journaling paper", "Doe 2025", "Journaling supports planning.")

    def _discard_push(
        subscription: dict[str, object], payload: str, *, urgency: str = "normal", ttl: int = 0
    ) -> None:
        del subscription, payload, urgency

    outreach = ProactivityService(data_dir, model=model, push_sender=_discard_push)
    outreach.update_settings(
        "greeting",
        enabled=True,
        timezone="UTC",
        quiet_start="22:00",
        quiet_end="08:00",
        schedule_time="18:00",
        schedule_day=6,
        frequency="weekly",
        topic=None,
    )
    return session_id, node_id


def test_orphan_node_vectors_are_removed_on_open_and_legacy_restore(tmp_path: Path) -> None:
    source = DataSovereignty(tmp_path / "source")
    node = source.model.add_user_statement("identity_fact", "I grow basil.")
    assert node is not None
    with sqlite3.connect(source.db_path) as connection:
        connection.executemany(
            "INSERT INTO semantic_embeddings VALUES ('node', ?, 'test', 'v1', 1, 'hash', x'00000000', 'now')",
            [(str(node),), (str(node + 1),)],
        )
    legacy = source.export_snapshot()
    reopened = DataSovereignty(tmp_path / "source")
    target = DataSovereignty(tmp_path / "target")
    target.restore_snapshot(legacy)
    for service in (reopened, target):
        with sqlite3.connect(service.db_path) as connection:
            assert connection.execute("SELECT entity_id FROM semantic_embeddings").fetchall() == [(str(node),)]
        tables = cast(dict[str, list[dict[str, object]]], service.export_snapshot()["tables"])
        assert [row["entity_id"] for row in tables["semantic_embeddings"]] == [str(node)]


def test_cli_export_contains_all_tables_audio_corpus_and_private_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("THERAPY_DATA_DIR", str(tmp_path))
    session_id, _ = _seed(tmp_path)
    output = tmp_path / "owner-export.json"

    assert main(["export", "--output", str(output)]) == 0

    snapshot = json.loads(output.read_text(encoding="utf-8"))
    assert snapshot["format"] == "therapy-owner-data"
    assert snapshot["tables"]["sessions"][0]["id"] == session_id
    assert snapshot["tables"]["nodes"][0]["statement"] == "The user journals."
    assert (
        snapshot["tables"]["research_documents"][0]["source_title"]
        == "Journaling paper"
    )
    assert any(
        row["channel"] == "greeting" and row["enabled"] == 1
        for row in snapshot["tables"]["proactivity_settings"]
    )
    assert any(file["path"].endswith(".wav") for file in snapshot["files"])
    assert any(
        file["path"].startswith("research/sources/") for file in snapshot["files"]
    )
    assert os.stat(output).st_mode & 0o777 == 0o600


def test_cli_delete_requires_confirmation_and_then_erases_every_store(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("THERAPY_DATA_DIR", str(tmp_path))
    _seed(tmp_path)
    (tmp_path / "therapy.db.pre-phase4-test.bak").write_bytes(b"private backup")

    assert main(["delete"]) == 2
    assert MemoryStore(tmp_path).sessions()
    assert main(["delete", "--yes"]) == 0

    assert "owner data and corpus" in capsys.readouterr().err
    assert MemoryStore(tmp_path).sessions() == []
    assert UserModel(tmp_path).nodes() == []
    assert ResearchKB(tmp_path, embedder=ExportEmbedder()).documents() == []
    assert all(not item["enabled"] for item in ProactivityService(tmp_path).settings())
    assert not (tmp_path / "audio").exists()
    assert not list((tmp_path / "research" / "sources").glob("*"))
    assert not list(tmp_path.glob("therapy.db*.bak"))


def test_cli_delete_a_reader_holds_back_says_partial_and_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("THERAPY_DATA_DIR", str(tmp_path))
    _seed(tmp_path)
    reader = sqlite3.connect(DataSovereignty(tmp_path).db_path)
    try:
        reader.execute("BEGIN")
        reader.execute("SELECT count(*) FROM sqlite_master").fetchone()
        assert main(["delete", "--yes"]) == 1
    finally:
        reader.close()

    assert "erase is partial" in capsys.readouterr().err
    assert main(["delete", "--yes"]) == 0


def test_cli_restore_round_trip_recovers_rows_audio_keys_and_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("THERAPY_DATA_DIR", str(tmp_path))
    session_id, node_id = _seed(tmp_path)
    store = MemoryStore(tmp_path)
    covered = store.add_turn(session_id, "user", "text", "en", "First part.")
    primary = store.add_turn(session_id, "user", "text", "en", "Second part.")
    answer = store.commit_answer(
        session_id, primary, "text", "en", "One shared answer.", covered_turn_ids=(covered,),
    )
    vapid_public_key = ProactivityService(tmp_path).vapid.public_key()
    output = tmp_path / "snapshot.json"
    assert main(["export", "--output", str(output)]) == 0
    assert main(["delete", "--yes"]) == 0

    assert main(["restore", "--input", str(output)]) == 2
    assert main(["restore", "--input", str(output), "--yes"]) == 0

    store = MemoryStore(tmp_path)
    assert store.sessions()[0]["id"] == session_id
    restored_answer = store.commit_answer(session_id, covered, "text", "en", "A duplicate.")
    assert restored_answer.verdict == "lost"
    assert restored_answer.turn_id == answer.turn_id
    turn_id = store.session_turns(session_id)[0]["id"]
    assert isinstance(turn_id, int)
    assert store.turn_audio_path(session_id, turn_id)
    node = UserModel(tmp_path).get_node(node_id)
    assert node is not None
    assert node["statement"] == "The user journals."
    assert (
        ResearchKB(tmp_path, embedder=ExportEmbedder()).documents()[0]["source_ref"]
        == "Doe 2025"
    )
    assert ProactivityService(tmp_path).vapid.public_key() == vapid_public_key
    greeting = next(
        item
        for item in ProactivityService(tmp_path).settings()
        if item["channel"] == "greeting"
    )
    assert greeting["enabled"] is True


@pytest.mark.parametrize("marker_free", [True, False], ids=["marker-free", "explicit-flags"])
def test_restore_v1_preserves_the_reconnect_obligation(
    tmp_path: Path, marker_free: bool
) -> None:
    source = DataSovereignty(tmp_path / "source")
    session = source.store.create_session()
    earlier = source.store.add_turn(session, "user", "text", "en", "Earlier question.")
    source.store.add_turn(session, "assistant", "text", "en", "Unlinked response.")
    tail = source.store.add_turn(session, "user", "text", "en", "Unanswered tail.")
    other_session = source.store.create_session()
    source.store.add_turn(other_session, "assistant", "text", "en", "Another session.")
    if marker_free:
        with sqlite3.connect(source.db_path) as connection:
            connection.execute("ALTER TABLE turns DROP COLUMN reconnect_history_settled")

    snapshot = source.export_snapshot()
    snapshot["version"] = 1
    tables = cast(dict[str, object], snapshot["tables"])
    for table in ("answer_display_outbox", "voice_intake", "voice_reply_publication", "session_deletions"):
        del tables[table]
    target = DataSovereignty(tmp_path / "target")
    restored = target.restore_snapshot(snapshot)
    assert restored.get("archive_notice") == "Version 1 archives omit accepted recordings and their bindings."
    expected = tail if marker_free else earlier
    assert target.store.owed_reconnect_reply(session) == expected, (
        "v1 restore misclassified the earlier user obligation"
    )
    assert target.store.owed_reconnect_reply(session, turn_id=tail) == tail
    if marker_free:
        with sqlite3.connect(target.db_path) as connection:
            flag = connection.execute(
                "SELECT reconnect_history_settled FROM turns WHERE id = ?", (earlier,)
            ).fetchone()
            assert connection.execute(
                "SELECT id FROM turns WHERE answers_turn_id = ?", (earlier,)
            ).fetchone() is None
        assert flag == (1,)
    else:
        assert target.store.owed_reconnect_reply(session) == (
            source.store.owed_reconnect_reply(session)
        )


def test_restore_v1_preserves_deadline_note_link_to_later_user_row(tmp_path: Path) -> None:
    source = DataSovereignty(tmp_path / "source")
    session = source.store.create_session()
    note = source.store.add_turn(session, "assistant", "text", "en", "Couldn't be processed.")
    user = source.store.add_turn(session, "user", "voice", "en", "Recognized after the note.")
    with sqlite3.connect(source.db_path) as connection:
        connection.execute("UPDATE turns SET answers_turn_id = ? WHERE id = ?", (user, note))

    target = DataSovereignty(tmp_path / "target")
    snapshot = source.export_snapshot()
    snapshot["version"] = 1
    tables = cast(dict[str, object], snapshot["tables"])
    for table in ("answer_display_outbox", "voice_intake", "voice_reply_publication", "session_deletions"):
        del tables[table]
    target.restore_snapshot(snapshot)
    with sqlite3.connect(target.db_path) as connection:
        rows = connection.execute(
            "SELECT id, answers_turn_id FROM turns WHERE session_id = ? ORDER BY id",
            (session,),
        ).fetchall()
    assert rows == [(note, user), (user, None)]
    assert target.store.owed_reconnect_reply(session) is None


def test_invalid_restore_is_rejected_before_current_data_changes(
    tmp_path: Path,
) -> None:
    session_id, _ = _seed(tmp_path)
    service = DataSovereignty(tmp_path)
    snapshot = service.export_snapshot()
    tables_value = snapshot["tables"]
    assert isinstance(tables_value, dict)
    tables = cast(dict[str, object], tables_value)
    nodes_value = tables["nodes"]
    assert isinstance(nodes_value, list)
    nodes = cast(list[object], nodes_value)
    node_value = nodes[0]
    assert isinstance(node_value, dict)
    node = cast(dict[str, object], node_value)
    node["unknown_column"] = "bad"

    with pytest.raises(ValueError, match="invalid columns"):
        service.restore_snapshot(snapshot)

    assert MemoryStore(tmp_path).sessions()[0]["id"] == session_id


def test_restore_rejects_incompatible_knowledge_schema(tmp_path: Path) -> None:
    session_id, _ = _seed(tmp_path)
    service = DataSovereignty(tmp_path)
    snapshot = service.export_snapshot()
    snapshot["knowledge_schema_version"] = 999

    with pytest.raises(ValueError, match="knowledge schema version"):
        service.restore_snapshot(snapshot)

    assert MemoryStore(tmp_path).sessions()[0]["id"] == session_id


@pytest.mark.parametrize("category", ["format", "schema", "table", "file"])
def test_restore_rejection_categories_are_finite_and_private(
    category: Literal["format", "schema", "table", "file"],
    tmp_path: Path,
    metric_calls: list[MetricCall],
    broad_log: io.StringIO,
) -> None:
    service = DataSovereignty(tmp_path)
    snapshot = service.export_snapshot()
    canary = f"submitted-{category}-secret"
    if category == "format":
        snapshot["format"] = canary
    elif category == "schema":
        snapshot["knowledge_schema_version"] = 999_999
        canary = "999999"
    elif category == "table":
        snapshot["tables"] = {canary: []}
    else:
        snapshot["files"] = [{"path": f"../{canary}", "size": 0, "content_base64": ""}]

    with pytest.raises(ValueError, match="unsupported|snapshot"):
        service.restore_snapshot(snapshot)

    assert (
        "therapy_sovereignty_stages_total",
        1,
        {"operation": "restore", "stage": "validate", "outcome": "rejected"},
    ) in metric_calls
    event = next(
        item
        for item in _broad_events(broad_log)
        if item["event.name"] == "sovereignty.restore_rejected"
    )
    assert event["outcome"] == category
    assert event["outcome"] in {"format", "schema", "table", "file"}
    assert canary not in broad_log.getvalue()
    assert str(tmp_path) not in broad_log.getvalue()


def test_schema_migration_and_backup_emit_bounded_outcomes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    metric_calls: list[MetricCall],
) -> None:
    from therapy.knowledge import schema
    from therapy.observability import telemetry

    spans: list[tuple[str, _CapturedSpan]] = []

    @contextmanager
    def capture_span(
        name: str, *, component: str, operation: str
    ) -> Generator[_CapturedSpan, None, None]:
        assert component == "schema"
        assert operation in {"migrate", "backup"}
        span = _CapturedSpan()
        spans.append((name, span))
        yield span

    monkeypatch.setattr(telemetry, "broad_span", capture_span)

    fresh_database = tmp_path / "fresh.db"
    assert schema.migrate_database(fresh_database) is None

    migration_outcomes = {
        attrs["outcome"]
        for name, _, attrs in metric_calls
        if name == "therapy_schema_migrations_total"
    }
    duration_outcomes = {
        attrs["outcome"]
        for name, value, attrs in metric_calls
        if name == "therapy_schema_migration_seconds" and value >= 0
    }
    assert migration_outcomes == {"success"}
    assert duration_outcomes == {"success"}
    assert (
        "therapy_schema_version",
        schema.SCHEMA_VERSION,
        {"component": "knowledge"},
    ) in metric_calls
    version_attributes = [
        span.attributes
        for name, span in spans
        if name in {"schema.migrate", "schema.migrate.step"}
    ]
    assert version_attributes
    for attributes in version_attributes:
        assert set(attributes) == {"schema.from_version", "schema.to_version"}
        assert all(
            isinstance(value, int) and 0 <= value <= schema.SCHEMA_VERSION + 1
            for value in attributes.values()
        )
    assert (
        "therapy_backups_total",
        1,
        {"outcome": "skipped"},
    ) in metric_calls

    legacy_database = tmp_path / "legacy.db"
    with sqlite3.connect(legacy_database) as connection:
        connection.execute("CREATE TABLE nodes (id INTEGER PRIMARY KEY)")
        connection.execute(
            """
            CREATE TABLE schema_migrations (
                component TEXT PRIMARY KEY,
                version INTEGER NOT NULL,
                applied_at TEXT NOT NULL
            )
            """
        )
        backup = schema.backup_if_needed(legacy_database, connection)

    assert backup is not None
    assert backup.is_file()
    assert (
        "therapy_backups_total",
        1,
        {"outcome": "created"},
    ) in metric_calls
    for name, _, attrs in metric_calls:
        if name == "therapy_schema_migrations_total":
            assert attrs["outcome"] in {"success", "error", "rolled_back"}
        elif name == "therapy_schema_migration_seconds":
            assert attrs["outcome"] in {"success", "error"}
        elif name == "therapy_backups_total":
            assert attrs["outcome"] in {"created", "skipped", "error"}


def test_schema_migration_and_backup_failures_are_critical_and_private(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    metric_calls: list[MetricCall],
    broad_log: io.StringIO,
) -> None:
    from therapy.knowledge import schema

    migration_canary = "migration-secret-message"

    def fail_migration(_connection: sqlite3.Connection) -> None:
        raise RuntimeError(migration_canary)

    monkeypatch.setattr(
        schema, "MIGRATIONS", (schema.Migration(version=1, apply=fail_migration),)
    )
    with pytest.raises(RuntimeError, match=migration_canary):
        schema.migrate_database(tmp_path / "migration-failure.db")

    backup_database = tmp_path / "backup-failure.db"
    with sqlite3.connect(backup_database) as connection:
        connection.execute("CREATE TABLE nodes (id INTEGER PRIMARY KEY)")
    backup_canary = "backup-secret-message"

    def fail_backup(_source: sqlite3.Connection, _target: sqlite3.Connection) -> None:
        raise OSError(backup_canary)

    monkeypatch.setattr(FencedConnection, "backup", fail_backup)
    with pytest.raises(OSError, match=backup_canary):
        schema.migrate_database(backup_database)

    assert (
        "therapy_schema_migrations_total",
        1,
        {"outcome": "error"},
    ) in metric_calls
    assert (
        "therapy_schema_migrations_total",
        1,
        {"outcome": "rolled_back"},
    ) in metric_calls
    assert (
        "therapy_backups_total",
        1,
        {"outcome": "error"},
    ) in metric_calls
    events = _broad_events(broad_log)
    assert {
        (event["operation"], event["severity"], event["error.type"]) for event in events
    } >= {
        ("migrate", "CRITICAL", "RuntimeError"),
        ("backup", "CRITICAL", "OSError"),
    }
    exported = broad_log.getvalue()
    assert migration_canary not in exported
    assert backup_canary not in exported
    assert str(tmp_path) not in exported


def test_sovereignty_success_stages_are_complete_and_bounded(
    tmp_path: Path, metric_calls: list[MetricCall]
) -> None:
    from therapy import data as data_module
    from therapy.observability.metrics import INSTRUMENT_INDEX

    declared_stages = set(
        INSTRUMENT_INDEX["therapy_sovereignty_stages_total"].attributes["stage"]
    )
    assert declared_stages == set().union(*data_module.SOVEREIGNTY_STAGES.values())

    service = DataSovereignty(tmp_path)
    snapshot = json.loads(service.export_json())
    service.restore_snapshot(snapshot)
    service.delete_all()

    stage_attrs = [
        attrs
        for name, _, attrs in metric_calls
        if name == "therapy_sovereignty_stages_total"
    ]
    assert {
        attrs["stage"]
        for attrs in stage_attrs
        if attrs["operation"] == "export" and attrs["outcome"] == "success"
    } == {"tables", "files", "json"}
    assert {
        attrs["stage"]
        for attrs in stage_attrs
        if attrs["operation"] == "delete" and attrs["outcome"] == "success"
    } == data_module.DELETE_STAGES
    restored_tables = {
        attrs["stage"]
        for attrs in stage_attrs
        if attrs["operation"] == "restore"
        and attrs["stage"].startswith("table_")
        and attrs["outcome"] == "success"
    }
    assert restored_tables == {f"table_{table}" for table in data_module.TABLES}
    for attrs in stage_attrs:
        operation = attrs["operation"]
        if operation == "export":
            allowed_stages = data_module.EXPORT_STAGES
        elif operation == "restore":
            allowed_stages = data_module.RESTORE_STAGES
        else:
            assert operation == "delete"
            allowed_stages = data_module.DELETE_STAGES
        assert attrs["stage"] in allowed_stages
        assert attrs["outcome"] in {"success", "error", "timeout", "rejected"}
        assert str(tmp_path) not in json.dumps(attrs)


def test_invalid_snapshot_is_categorized_and_rollback_cleanup_preserves_primary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    metric_calls: list[MetricCall],
    broad_log: io.StringIO,
) -> None:
    from therapy import data as data_module

    service = DataSovereignty(tmp_path)
    session_id = service.store.create_session()
    snapshot = service.export_snapshot()
    tables_value = snapshot["tables"]
    assert isinstance(tables_value, dict)
    tables = cast(dict[str, object], tables_value)
    sessions_value = tables["sessions"]
    assert isinstance(sessions_value, list)
    sessions = cast(list[object], sessions_value)
    first_session = sessions[0]
    assert isinstance(first_session, dict)
    sessions.append(dict(cast(dict[object, object], first_session)))
    cleanup_canary = "cleanup-secret-message"
    original_rmtree = shutil.rmtree

    def fail_staged_cleanup(path: str | Path, ignore_errors: bool = False) -> None:
        if Path(path).name.startswith(".restore-"):
            raise OSError(cleanup_canary)
        original_rmtree(path, ignore_errors=ignore_errors)

    monkeypatch.setattr(data_module.shutil, "rmtree", fail_staged_cleanup)
    with pytest.raises(ValueError, match="database constraints"):
        service.restore_snapshot(snapshot)

    assert service.store.sessions()[0]["id"] == session_id
    rollback_outcomes = [
        attrs["outcome"]
        for name, _, attrs in metric_calls
        if name == "therapy_sovereignty_rollbacks_total"
    ]
    assert rollback_outcomes == ["attempted", "succeeded"]
    assert (
        "therapy_sovereignty_stages_total",
        1,
        {"operation": "restore", "stage": "table_sessions", "outcome": "rejected"},
    ) in metric_calls
    events = _broad_events(broad_log)
    rejection = next(
        event
        for event in events
        if event["event.name"] == "sovereignty.restore_rejected"
    )
    assert rejection["outcome"] == "table"
    exported = broad_log.getvalue()
    assert cleanup_canary not in exported
    assert str(tmp_path) not in exported
    assert session_id not in exported


def test_partial_delete_is_critical_and_has_bounded_error_outcome(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    metric_calls: list[MetricCall],
    broad_log: io.StringIO,
) -> None:
    service = DataSovereignty(tmp_path)
    canary = "delete-secret-message"

    def fail_research_delete() -> None:
        raise RuntimeError(canary)

    monkeypatch.setattr(service.research, "delete_all", fail_research_delete)
    with pytest.raises(RuntimeError, match=canary):
        service.delete_all()

    assert (
        "therapy_sovereignty_stages_total",
        1,
        {"operation": "delete", "stage": "proactivity", "outcome": "success"},
    ) in metric_calls
    assert (
        "therapy_sovereignty_stages_total",
        1,
        {"operation": "delete", "stage": "research", "outcome": "error"},
    ) in metric_calls
    event = next(
        item
        for item in _broad_events(broad_log)
        if item["event.name"] == "sovereignty.delete_partial"
    )
    assert event["severity"] == "CRITICAL"
    assert event["operation"] == "delete"
    assert event["outcome"] == "partial"
    assert event["error.type"] == "RuntimeError"
    exported = broad_log.getvalue()
    assert canary not in exported
    assert str(tmp_path) not in exported


def test_product_storage_inspection_is_bounded_and_failure_safe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    metric_calls: list[MetricCall],
) -> None:
    from therapy.knowledge.insight import InsightService
    from therapy.observability import capture

    model = UserModel(tmp_path)
    assert (
        model.add_observation(
            "private-backlog-canary", session_id="private-session-canary"
        )
        is not None
    )
    claim_id: int | None = None
    for index in range(3):
        claim_id = model.upsert_node(
            "pattern",
            "private-insight-canary",
            session_id=f"private-insight-session-{index}",
            evidence_key=f"private-evidence-{index}",
        )
    assert claim_id is not None
    assert model.propose(claim_id)
    assert InsightService(model).sync_proposals() == 1
    # AC-1 P1-a runs the graph database with `wal_autocheckpoint=0`, so committed
    # rows stay in the WAL until an explicit checkpoint folds them into
    # `therapy.db`. This mirrors the production maintenance job
    # (`MemoryStore().checkpoint` in the health monitor) that keeps the shared
    # db file durable; without it, the WAL-clobber probe below would orphan the
    # just-written rows instead of exercising inspection robustness. Measure the
    # db size *after* the checkpoint so the asserted `db` gauge reflects the
    # actual on-disk bytes once the WAL has been folded in.
    MemoryStore(tmp_path).checkpoint()
    db_size = (tmp_path / "therapy-v2.db").stat().st_size
    (tmp_path / "therapy-v2.db-wal").write_bytes(b"wal")
    (tmp_path / "audio" / "nested").mkdir(parents=True)
    (tmp_path / "audio" / "nested" / "turn.wav").write_bytes(b"audio")
    (tmp_path / "research").mkdir()
    (tmp_path / "research" / "source.bin").write_bytes(b"research")
    (tmp_path / "models" / "embeddings").mkdir(parents=True)
    (tmp_path / "models" / "embeddings" / "model.bin").write_bytes(b"model")
    (tmp_path / "therapy.db.pre-phase4-test.bak").write_bytes(b"backup")
    monkeypatch.setenv("THERAPY_DATA_DIR", str(tmp_path))
    metric_calls.clear()

    capture.inspect_product_storage()

    sizes = {
        attrs["kind"]: value
        for name, value, attrs in metric_calls
        if name == "therapy_data_bytes"
    }
    assert sizes == {
        "db": db_size,
        "wal": 3,
        "audio": 5,
        "research": 8,
        "model_cache": 5,
        "backups": 6,
    }
    assert any(name == "therapy_disk_free_bytes" for name, _, _ in metric_calls)
    assert any(name == "therapy_disk_free_inodes" for name, _, _ in metric_calls)
    assert (
        "therapy_observation_backlog",
        1,
        {},
    ) in metric_calls
    assert any(
        name == "therapy_observation_oldest_pending_unixtime"
        for name, _, _ in metric_calls
    )
    assert (
        "therapy_insight_backlog",
        1,
        {"state": "queued"},
    ) in metric_calls
    assert any(
        name == "therapy_graph_revalidation_backlog" for name, _, _ in metric_calls
    )
    assert (
        "therapy_storage_inspections_total",
        1,
        {"outcome": "success"},
    ) in metric_calls
    assert set(sizes) == {
        "db",
        "wal",
        "audio",
        "research",
        "model_cache",
        "backups",
    }

    metric_calls.clear()
    monkeypatch.setenv("THERAPY_DATA_DIR", str(tmp_path / "missing"))
    capture.inspect_product_storage()
    assert (
        "therapy_storage_inspections_total",
        1,
        {"outcome": "error"},
    ) in metric_calls
    for name, _, attrs in metric_calls:
        if name == "therapy_data_bytes":
            assert attrs["kind"] in sizes
        elif name == "therapy_storage_inspections_total":
            assert attrs["outcome"] in {"success", "error"}


def test_api_export_delete_and_restore_round_trip(
    data_dir: Path, client: HttpTestClient
) -> None:
    session_id, _ = _seed(data_dir)
    exported = client.get("/api/data/export")
    assert exported.status_code == 200
    assert "attachment" in exported.headers["content-disposition"]

    assert (
        client.request("DELETE", "/api/data", json={"confirmation": "no"}).status_code
        == 422
    )
    assert (
        client.request(
            "DELETE", "/api/data", json={"confirmation": "DELETE EVERYTHING"}
        ).status_code
        == 200
    )
    assert MemoryStore(data_dir).sessions() == []

    restored = client.post(
        "/api/data/restore",
        files={"file": ("snapshot.json", exported.content, "application/json")},
    )
    assert restored.status_code == 200
    assert MemoryStore(data_dir).sessions()[0]["id"] == session_id


def test_research_cli_ingest_preview_correct_reindex_list_and_delete(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("THERAPY_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(
        cli_module,
        "ResearchKB",
        lambda: ResearchKB(tmp_path, embedder=ExportEmbedder()),
    )
    source = tmp_path / "planning.md"
    source.write_text(
        "# Planning transitions\n\nA visible checklist reduces planning load.",
        encoding="utf-8",
    )

    assert (
        main(
            [
                "research-ingest",
                str(source),
                "--title",
                "Planning transitions",
                "--ref",
                "Owner guide",
            ]
        )
        == 0
    )
    document_id = json.loads(capsys.readouterr().out)["document_id"]

    assert main(["research-list"]) == 0
    listed = json.loads(capsys.readouterr().out)["documents"]
    assert listed[0]["id"] == document_id

    assert main(["research-show", str(document_id)]) == 0
    document = json.loads(capsys.readouterr().out)["document"]
    anchor = document["blocks"][0]["anchor"]
    assert anchor == "section-planning-transitions-block-1"

    corrected = "A visible checklist can reduce planning load."
    assert (
        main(["research-correct", str(document_id), anchor, "--text", corrected]) == 0
    )
    assert (
        json.loads(capsys.readouterr().out)["document"]["blocks"][0]["text"]
        == corrected
    )

    assert main(["research-reindex", str(document_id)]) == 0
    assert json.loads(capsys.readouterr().out)["chunks_indexed"] == 1
    assert main(["research-delete", str(document_id)]) == 2
    assert main(["research-delete", str(document_id), "--yes"]) == 0
    assert json.loads(capsys.readouterr().out)["deleted"] == document_id
    assert ResearchKB(tmp_path, embedder=ExportEmbedder()).documents() == []


def test_archive_restores_outbox_progress_without_live_publisher(tmp_path: Path) -> None:
    source = DataSovereignty(tmp_path / "source")
    session = source.store.create_session()
    expected: list[tuple[int, str, float, None, str]] = []
    for state in ("delivered", "deferred", "pending"):
        user = source.store.add_turn(session, "user", "text", "en", f"Question {state}")
        answer = source.store.commit_answer(session, user, "text", "en", f"Answer {state}")
        assert answer.turn_id is not None
        with sqlite3.connect(source.db_path) as connection:
            connection.execute(
                "INSERT OR REPLACE INTO answer_display_outbox "
                "(answer_id, session_id, deadline, token, state) VALUES (?, ?, ?, ?, ?)",
                (answer.turn_id, session, 123.0, "live-publisher", state),
            )
        expected.append((answer.turn_id, session, 123.0, None, state))

    target = DataSovereignty(tmp_path / "target")
    target.restore_snapshot(source.export_snapshot())
    with sqlite3.connect(target.db_path) as connection:
        restored = connection.execute(
            "SELECT answer_id, session_id, deadline, token, state "
            "FROM answer_display_outbox ORDER BY answer_id"
        ).fetchall()
    assert restored == expected


def test_archive_outbox_and_turns_share_one_read_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from therapy import data as data_module

    service = DataSovereignty(tmp_path / "source")
    session = service.store.create_session()
    user = service.store.add_turn(session, "user", "text", "en", "Question")
    original = data_module._sqlite_row  # pyright: ignore[reportPrivateUsage]
    committed = False

    def commit_during_export(row: sqlite3.Row) -> dict[str, object]:
        nonlocal committed
        if not committed:
            committed = True
            answer = service.store.commit_answer(session, user, "text", "en", "Answer")
            assert answer.turn_id is not None
            with sqlite3.connect(service.db_path) as connection:
                connection.execute(
                    "INSERT OR REPLACE INTO answer_display_outbox "
                    "(answer_id, session_id, deadline) VALUES (?, ?, ?)",
                    (answer.turn_id, session, 123.0),
                )
        return original(row)

    monkeypatch.setattr(data_module, "_sqlite_row", commit_during_export)
    tables = cast(dict[str, list[dict[str, object]]], service.export_snapshot()["tables"])
    assert committed
    assert [row["id"] for row in tables["turns"]] == [user]
    assert tables["answer_display_outbox"] == []


@pytest.mark.parametrize(
    ("stage", "adopted"),
    [
        ("validate", False), ("file_sync", False), ("stage_files", False),
        ("database_clear", False), ("table_turns", False), ("before_activate", False),
        ("activate", True), ("refresh_keys", True),
    ],
)
def test_restore_process_death_leaves_rows_with_their_media(
    tmp_path: Path, stage: str, adopted: bool,
) -> None:
    import subprocess
    import sys

    source_dir, target_dir = tmp_path / "source", tmp_path / "target"
    expected: list[tuple[str, int, bytes, str, str, bytes]] = []
    for directory, pcm in ((target_dir, b"\x0c\x00"), (source_dir, b"\x19\x00")):
        service = DataSovereignty(directory)
        session = service.store.create_session()
        turn = service.store.add_turn(session, "user", "voice", "en", "Words", audio=pcm * 200)
        wav = service.store.turn_audio_path(session, turn)
        assert wav is not None
        research = ResearchKB(directory, embedder=ExportEmbedder())
        research_text = f"Corpus content {directory.name}."
        research.ingest("Restore proof", directory.name, research_text)
        expected.append((
            session, turn, wav.read_bytes(),
            service.model.digest("restore-boundary"),
            service.proactivity.vapid.public_key(), research_text.encode(),
        ))
    archive = tmp_path / "archive.json"
    archive.write_bytes(DataSovereignty(source_dir).export_json())
    result = subprocess.run(
        [sys.executable, "-c", """
import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path

from therapy import data

service = data.DataSovereignty(Path(sys.argv[1]))
original = data._sovereignty_stage
if sys.argv[3] == "file_sync":
    write = data._write_restore_file
    def exit_after_file_sync(*args, **kwargs):
        write(*args, **kwargs)
        os._exit(77)
    data._write_restore_file = exit_after_file_sync

@contextmanager
def exit_after_stage(operation, stage):
    with original(operation, stage):
        if operation == "restore" and stage == "activate" and sys.argv[3] == "before_activate":
            os._exit(77)
        yield
    if operation == "restore" and stage == sys.argv[3]:
        os._exit(77)

data._sovereignty_stage = exit_after_stage
service.restore_snapshot(json.loads(Path(sys.argv[2]).read_bytes()))
""", str(target_dir), str(archive), stage],
        check=False,
        timeout=20,
    )
    assert result.returncode == 77, f"child did not reach {stage}"
    reopened = DataSovereignty(target_dir)
    session, turn, wav, digest, vapid, corpus = expected[adopted]
    assert [row["id"] for row in reopened.store.sessions()] == [session]
    assert reopened.model.digest("restore-boundary") == digest
    assert reopened.proactivity.vapid.public_key() == vapid
    with sqlite3.connect(reopened.db_path) as connection:
        [(artifact,)] = connection.execute("SELECT artifact_path FROM research_documents")
    assert isinstance(artifact, str)
    assert (target_dir / artifact).read_bytes() == corpus
    actual = reopened.store.turn_audio_path(session, turn)
    assert actual is not None, f"{stage} exposed a row before its WAV"
    assert actual.read_bytes() == wav


def test_restore_rejects_an_invalid_generation_key_before_adoption(tmp_path: Path) -> None:
    source = DataSovereignty(tmp_path / "source")
    source.store.create_session()
    source.model.add_boundary("never_store", "violin")
    target = DataSovereignty(tmp_path / "target")
    retained = target.store.create_session()
    snapshot = source.export_snapshot()
    files = cast(list[dict[str, object]], snapshot["files"])
    key = next(file for file in files if file["path"] == "tombstone.key")
    key.update(size=1, content_base64="AA==")

    with pytest.raises(ValueError, match="invalid tombstone key"):
        target.restore_snapshot(snapshot)
    assert [row["id"] for row in target.store.sessions()] == [retained]


@pytest.mark.parametrize("damage", ["missing", "invalid-wav"])
def test_restore_rejects_unusable_media_before_adoption(tmp_path: Path, damage: str) -> None:
    source = DataSovereignty(tmp_path / "source")
    session = source.store.create_session()
    source.store.add_turn(session, "user", "voice", "en", "Archived", audio=b"\x12\x00")
    target = DataSovereignty(tmp_path / "target")
    retained = target.store.create_session()
    snapshot = source.export_snapshot()
    files = cast(list[dict[str, object]], snapshot["files"])
    wav = next(file for file in files if str(file["path"]).endswith(".wav"))
    if damage == "missing":
        files.remove(wav)
    else:
        wav.update(size=1, content_base64="AA==")

    with pytest.raises(ValueError, match="omits referenced media|invalid WAV"):
        target.restore_snapshot(snapshot)
    assert [row["id"] for row in target.store.sessions()] == [retained]


def test_archive_preserves_intake_pcm_and_budget_but_retires_the_old_claim(tmp_path: Path) -> None:
    source = DataSovereignty(tmp_path / "source")
    session = source.store.create_session()
    pcm = b"\x19\x00" * 160
    source.store.accept_voice_intake(session, "recording", pcm, 16_000)
    claimed = source.store.claim_voice_intake("recording", claimant="old-worker")
    assert claimed is not None
    assert claimed.claim_token is not None

    target = DataSovereignty(tmp_path / "target")
    target.restore_snapshot(source.export_snapshot())
    pending = target.store.voice_intake("recording")
    assert pending is not None
    assert pending.state == "pending_transcription"
    assert pending.claim_token is None
    assert pending.pcm == pcm
    assert pending.attempts == claimed.attempts
    assert pending.session_ordinal == claimed.session_ordinal
    adopted = target.store.claim_voice_intake("recording", claimant="new-worker")
    assert adopted is not None
    assert adopted.claim_token != claimed.claim_token


def test_archive_preserves_shared_claimed_answer_membership(tmp_path: Path) -> None:
    source = DataSovereignty(tmp_path / "source")
    writer = source.store
    session = writer.create_session()
    pcm = b"\x22\x00" * 160
    typed = writer.add_turn(session, "user", "text", "en", "Typed question")
    writer.accept_voice_intake(session, "recording", pcm, 16_000)
    claim = writer.claim_voice_intake("recording", claimant="original")
    assert claim is not None
    token = claim.claim_token
    assert token is not None
    voice = writer.add_turn_once(
        session, "user", "voice", "en", "Spoken question", audio=pcm,
        client_turn_id="recording", voice_intake_claim=token,
    ).turn_id
    reply = writer.commit_answer(
        session, typed, "text", "en", "One shared reply", claims={"recording": token},
    )
    assert reply.turn_id is not None
    initial = writer.voice_intake("recording")
    assert initial is not None
    assert initial.assistant_turn_id == reply.turn_id

    target = DataSovereignty(tmp_path / "target")
    target.restore_snapshot(source.export_snapshot())
    restored = target.store.voice_intake("recording")
    assert restored is not None
    assert (restored.state, restored.assistant_turn_id, restored.claim_token) == (
        "completed", reply.turn_id, None,
    )
    assert target.store.owed_reconnect_reply(session, turn_id=typed) is None
    assert target.store.owed_reconnect_reply(session, turn_id=voice) is None
    duplicate = target.store.commit_answer(session, voice, "text", "en", "A duplicate")
    assert duplicate.verdict == "lost"
    assert duplicate.turn_id == reply.turn_id
    assert target.store.voice_reply_publications(session)[0].client_turn_ids == ("recording",)


@pytest.mark.parametrize("damage", ["canonical", "coverage", "failure", "conflicting"])
def test_restore_rejects_invalid_answer_ownership_edges(tmp_path: Path, damage: str) -> None:
    source = DataSovereignty(tmp_path / "source")
    first, second = source.store.create_session(), source.store.create_session()
    user = source.store.add_turn(second, "user", "text", "en", "Question")
    local = source.store.add_turn(second, "assistant", "text", "en", "Local answer")
    foreign = source.store.add_turn(first, "assistant", "text", "en", "Foreign answer")
    snapshot = source.export_snapshot()
    tables = cast(dict[str, list[dict[str, object]]], snapshot["tables"])
    by_id = {row["id"]: row for row in tables["turns"]}
    match damage:
        case "canonical":
            by_id[foreign]["answers_turn_id"] = user
        case "coverage":
            by_id[user]["covered_by_reply"] = foreign
        case "failure":
            by_id[user]["reconnect_failure_turn"] = foreign
        case _:
            by_id[user]["reconnect_history_settled"] = 1
            by_id[user]["covered_by_reply"] = local

    target = DataSovereignty(tmp_path / "target")
    retained = target.store.create_session()
    generation = target.store.transcript_generation()
    with pytest.raises(ValueError, match="invalid answer ownership"):
        target.restore_snapshot(snapshot)
    assert [row["id"] for row in target.store.sessions()] == [retained]
    assert target.store.transcript_generation() == generation


def test_export_keeps_the_audio_version_named_by_its_read_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import base64
    from collections.abc import Mapping

    service = DataSovereignty(tmp_path)
    other = MemoryStore(tmp_path)
    session = service.store.create_session()
    turn = service.store.add_turn(session, "assistant", "voice", "en", "Reply", audio=b"\x10\x00" * 80)
    path = service.store.turn_audio_path(session, turn)
    assert path is not None
    original_wav = path.read_bytes()
    original_read = service._export_files  # pyright: ignore[reportPrivateUsage]

    def replace_between_reads(
        tables: Mapping[str, list[dict[str, object]]], key_root: Path,
    ) -> list[dict[str, object]]:
        assert other.set_turn_audio(session, turn, b"\x20\x00" * 256)
        return original_read(tables, key_root)

    monkeypatch.setattr(service, "_export_files", replace_between_reads)
    snapshot = service.export_snapshot()
    files = cast(list[dict[str, object]], snapshot["files"])
    [audio] = [item for item in files if str(item["path"]).endswith(".wav")]
    assert base64.b64decode(str(audio["content_base64"])) == original_wav
    latest = service.store.turn_audio_path(session, turn)
    assert latest is not None
    assert latest != path


def test_restore_re_enforces_active_never_store_boundaries(tmp_path: Path) -> None:
    service = DataSovereignty(tmp_path)
    model = UserModel(tmp_path)
    ex_node = model.add_user_statement("person", "My ex called yesterday.")
    safe_node = model.add_user_statement("person", "Alex is a close friend.")
    assert ex_node is not None
    assert safe_node is not None
    sid = service.store.create_session()
    service.store.add_turn(sid, "user", "text", "en", "My ex called yesterday.")
    service.store.ensure_recap(sid, "You reflected on a call from your ex.")
    service.store.end_session(sid, "The user mentioned their ex calling.")

    # Export snapshot BEFORE the owner added never_store: "ex".
    snapshot = service.export_snapshot()

    # Owner adds never_store: "ex" after the export was taken.
    model.add_boundary("never_store", "ex")
    assert model.get_node(ex_node) is None

    # Restoring the older snapshot must keep never_store: "ex" active and purge
    # matching derived memories from the restored snapshot while keeping safe data.
    service.restore_snapshot(snapshot)
    restored_model = UserModel(tmp_path)
    assert "ex" in restored_model.never_store_topics()
    statements = [node["statement"] for node in restored_model.nodes()]
    assert "My ex called yesterday." not in statements
    assert "Alex is a close friend." in statements
    saved = service.store.session(sid)
    assert saved is not None
    assert saved["summary"] is None
    assert saved["recap"] is None


def test_restore_handles_legacy_one_char_rule_staging_race_raw_bytes_tombstones_and_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source_dir = tmp_path / "source"
    target_dir = tmp_path / "target"
    source = DataSovereignty(source_dir)
    source_model = UserModel(source_dir)
    marker = "UNIQUE_SALARY_CANARY_987654"
    source_model.add_user_statement("pattern", f"Discussed salary {marker}.")
    source_model.add_user_statement("person", "Alex is helpful.")
    research = ResearchKB(source_dir, embedder=ExportEmbedder())
    research.ingest("Salary guide", "Ref 2025", f"Negotiating salary {marker} safely.")
    snapshot = source.export_snapshot()

    # Target has an active legacy 1-char rule ("a") AND a post-snapshot deletion tombstone
    # plus a concurrent rule ("salary") added mid-staging!
    target = DataSovereignty(target_dir)
    target_model = UserModel(target_dir)
    # Match target's tombstone key to snapshot's so tombstone preservation is exercised.
    target.restore_snapshot(snapshot)
    target_model = UserModel(target_dir)
    purged_id = target_model.add_user_statement("pattern", "Later deleted note.")
    assert purged_id is not None
    assert target_model.delete_node(purged_id)
    with sqlite3.connect(target.db_path) as conn, conn:
        conn.execute(
            "INSERT OR IGNORE INTO boundaries (kind, value, created_at) "
            "VALUES ('never_store', 'a', '2026-01-01T00:00:00+00:00')"
        )
    target_model.invalidate_connections()

    orig_stage = target._stage_restore_files  # pyright: ignore[reportPrivateUsage]

    def add_rule_during_staging(*args: object, **kwargs: object) -> None:
        orig_stage(*args, **kwargs)  # type: ignore[arg-type]
        UserModel(target_dir).add_boundary("never_store", "salary")

    monkeypatch.setattr(target, "_stage_restore_files", add_rule_during_staging)
    result = target.restore_snapshot(snapshot)
    assert int(result.get("rows_filtered", 0)) >= 1
    assert int(result.get("files_filtered", 0)) == 1
    # Verify legacy rule AND concurrently staged rule both survived.
    final_model = UserModel(target_dir)
    assert {"a", "salary"} <= set(final_model.never_store_topics())
    assert [n["statement"] for n in final_model.nodes()] == ["Alex is helpful."]
    assert ResearchKB(target_dir, embedder=ExportEmbedder()).documents() == []
    # Pre-restore tombstone survived under the matching key: re-inserting the deleted claim is refused.
    assert final_model.upsert_node("pattern", "Later deleted note.", session_id="s-after") is None
    # Raw bytes in therapy-v2.db must NEVER have received the filtered canary!
    target.store.checkpoint()
    raw_db = target.db_path.read_bytes()
    assert marker.encode("utf-8") not in raw_db


def test_chosen_file_recovery_preserves_source_never_store_rules(tmp_path: Path) -> None:
    from tests.suites.unit.test_data_operation_root_publication import (
        chosen,
        database_path,
        elected,
        ops,
        unsuspend,
    )

    root = tmp_path / "active"
    archive = tmp_path / "before-rule.json"
    sovereignty = DataSovereignty(root)
    sovereignty.model.add_user_statement("person", "Private salary history")
    sovereignty.model.add_user_statement("person", "Alex is a friend.")
    from datetime import UTC, datetime

    outreach = sovereignty.proactivity
    outreach.update_settings("check_in", enabled=True, timezone="UTC", quiet_start="00:00", quiet_end="00:00",
                             schedule_time="12:00", schedule_day=1, frequency="daily", topic=None)
    sovereignty.model.upsert_node("goal", "Return to painting", session_id="art")
    now = datetime.now(UTC)
    job = outreach.enqueue("check_in", now, idempotency_key="before-mute")
    outreach.deliver(job, now=now)
    assert outreach.in_app_messages(job_id=job)[0]["context"] == "Return to painting"
    archive.write_bytes(sovereignty.export_json())
    outreach.suppress_topic("painting")

    # Owner adds never_store: "salary" AFTER exporting the chosen archive.
    sovereignty.model.add_boundary("never_store", "salary")
    sovereignty.store.invalidate_connections()
    sovereignty.model.invalidate_connections()

    state = unsuspend(root)
    operations = ops.DataOperations(root)
    with elected(root) as owner:
        operations.recover_owner(chosen(root, owner, archive, state), owner)

    with sqlite3.connect(database_path(root)) as db:
        assert db.execute("SELECT value FROM boundaries WHERE kind = 'never_store'").fetchall() == [
            ("salary",)
        ]
        assert db.execute("SELECT statement FROM nodes ORDER BY id").fetchall() == [
            ("Alex is a friend.",), ("Return to painting",)
        ]
        assert db.execute("SELECT topic FROM outreach_topic_suppressions").fetchall() == [("painting",)]
        assert db.execute("SELECT message FROM in_app_messages WHERE job_id=?", (job,)).fetchone() == ("",)
