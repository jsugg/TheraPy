"""A message's emotion readings are stored with it and share its deletion, export and restore."""

import json
import sqlite3
import threading
from collections.abc import Callable
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from typing import cast

import pytest
from httpx import Client as HttpTestClient
from httpx import Response

from tests.utils import disk_bytes
from tests.utils.fake_ser import LABEL_SET_ID, ser_record
from tests.utils.type_contracts import MetricCall
from therapy.data import EXPORT_VERSION, TABLES, DataSovereignty
from therapy.knowledge.user_model import UserModel
from therapy.memory import MemoryStore
from therapy.memory.store import (
    EMOTION_READING_COLUMNS,
    EMOTION_READING_IDENTITY,
    EMOTION_READINGS,
    EmotionRecording,
)
from therapy.perception.ser_adapter import SWITCH, EmotionReadings


@pytest.fixture(autouse=True)
def enable_ser_archives(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(SWITCH, "1")


def _tables(db_path: Path) -> set[str]:
    with sqlite3.connect(db_path) as connection:
        return {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }


def _voice_message(
    store: MemoryStore, session_id: str, words: str = "I had a long day."
) -> int:
    return store.add_turn(session_id, "user", "voice", "en", words)


def _in_another_thread(work: Callable[[], object]) -> object:
    result: list[object] = []
    thread = threading.Thread(target=lambda: result.append(work()))
    thread.start()
    thread.join(10)
    return result[0]


def test_without_a_reading_the_database_and_export_are_as_before(
    tmp_path: Path,
) -> None:
    service = DataSovereignty(tmp_path)
    session = service.store.create_session()
    turn = _voice_message(service.store, session)
    service.store.add_turn(session, "assistant", "text", "en", "Tell me more.")

    assert EMOTION_READINGS not in _tables(service.db_path)
    assert service.store.emotion_readings(turn) == []
    snapshot = service.export_snapshot()
    assert snapshot["version"] == EXPORT_VERSION
    assert set(snapshot["tables"]) == set(TABLES)  # type: ignore[arg-type]


def test_several_readings_per_message_are_kept_verbatim_with_their_identity(
    tmp_path: Path,
) -> None:
    store = MemoryStore(tmp_path)
    session = store.create_session()
    turn = _voice_message(store, session)
    first = ser_record("ok", top_label="sad", model_id="fast-1", model_sha256="ab" * 32)
    second = ser_record("silent", model_id="accurate-2", model_sha256="ef" * 32)

    assert store.add_emotion_reading(turn, first, max_threads=2) is not None
    assert store.add_emotion_reading(turn, second, max_threads=2) is not None

    readings = store.emotion_readings(turn)
    assert [reading["record"] for reading in readings] == [first, second]
    assert list(readings[0]["record"]) == list(first)  # type: ignore[arg-type]
    assert [
        (
            r["status"],
            r["ser_version"],
            r["model_id"],
            r["model_sha256"],
            r["label_set_id"],
            r["schema_version"],
        )
        for r in readings
    ] == [
        ("ok", "1.2.0", "fast-1", "ab" * 32, LABEL_SET_ID, "ser.utterance/v2"),
        ("silent", "1.2.0", "accurate-2", "ef" * 32, LABEL_SET_ID, "ser.utterance/v2"),
    ]
    assert all(
        reading["turn_id"] == turn and reading["created_at"] for reading in readings
    )


def test_a_reading_belongs_only_to_an_existing_user_message(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    session = store.create_session()
    reply = store.add_turn(session, "assistant", "text", "en", "Hello.")
    assert store.add_emotion_reading(reply, ser_record(), max_threads=2) is None
    assert store.add_emotion_reading(reply + 100, ser_record(), max_threads=2) is None
    assert store.emotion_readings(reply) == []


def test_a_reading_without_its_identity_is_refused(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    session = store.create_session()
    turn = _voice_message(store, session)
    record = ser_record()
    del record["model_sha256"]
    assert store.add_emotion_reading(turn, record, max_threads=2) is None
    assert store.emotion_readings(turn) == []


def test_deleting_a_session_deletes_its_readings_even_on_an_older_connection(
    tmp_path: Path,
) -> None:
    store = MemoryStore(tmp_path)
    kept_session = store.create_session()
    kept = _voice_message(store, kept_session)
    session = store.create_session()
    turn = _voice_message(store, session)
    store.session_turns(session)
    assert (
        _in_another_thread(
            lambda: store.add_emotion_reading(turn, ser_record(), max_threads=2)
        )
        is not None
    )
    assert (
        _in_another_thread(
            lambda: store.add_emotion_reading(kept, ser_record(), max_threads=2)
        )
        is not None
    )

    assert store.delete_session(session)

    with sqlite3.connect(store._db_path) as connection:  # pyright: ignore[reportPrivateUsage]
        rows = connection.execute(f"SELECT turn_id FROM {EMOTION_READINGS}").fetchall()
    assert rows == [(kept,)]


def test_a_reading_that_arrives_after_its_session_was_deleted_stays_deleted(
    tmp_path: Path,
) -> None:
    store = MemoryStore(tmp_path)
    session = store.create_session()
    turn = _voice_message(store, session)
    assert store.delete_session(session)
    assert store.add_emotion_reading(turn, ser_record(), max_threads=2) is None
    assert store.emotion_readings(turn) == []


def test_deleting_all_owner_data_deletes_every_reading(tmp_path: Path) -> None:
    service = DataSovereignty(tmp_path)
    session = service.store.create_session()
    turn = _voice_message(service.store, session)
    assert (
        _in_another_thread(
            lambda: service.store.add_emotion_reading(turn, ser_record(), max_threads=2)
        )
        is not None
    )

    service.delete_all()

    with sqlite3.connect(service.db_path) as connection:
        assert connection.execute(
            f"SELECT COUNT(*) FROM {EMOTION_READINGS}"
        ).fetchone() == (0,)


def test_export_carries_readings_and_restore_brings_them_back(tmp_path: Path) -> None:
    source = DataSovereignty(tmp_path / "source")
    session = source.store.create_session()
    turn = _voice_message(source.store, session)
    first, second = ser_record("ok"), ser_record("timeout", model_id="accurate-2")
    source.store.add_emotion_reading(turn, first, max_threads=2)
    source.store.add_emotion_reading(turn, second, max_threads=2)

    snapshot = json.loads(source.export_json())
    assert snapshot["version"] == 3
    exported = snapshot["tables"][EMOTION_READINGS]
    assert [json.loads(row["record"]) for row in exported] == [first, second]
    assert all(row["turn_id"] == turn for row in exported)

    target = DataSovereignty(tmp_path / "target")
    restored = target.restore_snapshot(snapshot)
    assert restored["rows_restored"] == sum(
        len(rows) for rows in snapshot["tables"].values()
    )
    assert [reading["record"] for reading in target.store.emotion_readings(turn)] == [
        first,
        second,
    ]


def test_restoring_an_archive_without_readings_removes_the_current_ones(
    tmp_path: Path,
) -> None:
    service = DataSovereignty(tmp_path)
    session = service.store.create_session()
    turn = _voice_message(service.store, session)
    archive = service.export_snapshot()
    assert archive["version"] == EXPORT_VERSION
    service.store.add_emotion_reading(turn, ser_record(), max_threads=2)

    service.restore_snapshot(archive)

    assert service.store.emotion_readings(turn) == []


def test_a_restored_reading_must_belong_to_a_restored_message(tmp_path: Path) -> None:
    source = DataSovereignty(tmp_path / "source")
    session = source.store.create_session()
    turn = _voice_message(source.store, session)
    source.store.add_emotion_reading(turn, ser_record(), max_threads=2)
    snapshot = json.loads(source.export_json())
    snapshot["tables"][EMOTION_READINGS][0]["turn_id"] = turn + 1000

    target = DataSovereignty(tmp_path / "target")
    with pytest.raises(ValueError, match="reading"):
        target.restore_snapshot(snapshot)
    assert target.store.sessions() == []


def test_a_restored_reading_with_an_unknown_column_is_refused(tmp_path: Path) -> None:
    source = DataSovereignty(tmp_path / "source")
    session = source.store.create_session()
    turn = _voice_message(source.store, session)
    source.store.add_emotion_reading(turn, ser_record(), max_threads=2)
    snapshot = json.loads(source.export_json())
    snapshot["tables"][EMOTION_READINGS][0]["mood"] = "sad"

    target = DataSovereignty(tmp_path / "target")
    with pytest.raises(ValueError, match="invalid columns"):
        target.restore_snapshot(snapshot)


def test_each_reading_keeps_the_thread_setting_it_was_made_with(tmp_path: Path) -> None:
    source = DataSovereignty(tmp_path / "source")
    session = source.store.create_session()
    turn = _voice_message(source.store, session)
    source.store.add_emotion_reading(turn, ser_record(), max_threads=2)
    source.store.add_emotion_reading(turn, ser_record(), max_threads=4)

    assert [r["max_threads"] for r in source.store.emotion_readings(turn)] == [2, 4]
    snapshot = json.loads(source.export_json())
    exported = snapshot["tables"][EMOTION_READINGS]
    assert [row["max_threads"] for row in exported] == [2, 4]

    target = DataSovereignty(tmp_path / "target")
    target.restore_snapshot(snapshot)
    assert [r["max_threads"] for r in target.store.emotion_readings(turn)] == [2, 4]


def test_a_reading_without_a_thread_setting_is_refused(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    turn = _voice_message(store, store.create_session())
    assert store.add_emotion_reading(turn, ser_record(), max_threads=0) is None
    assert store.emotion_readings(turn) == []


_EARLIER_TABLE = f"""
CREATE TABLE {EMOTION_READINGS} (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    turn_id INTEGER NOT NULL REFERENCES turns(id) ON DELETE CASCADE,
    created_at TEXT NOT NULL,
    status TEXT NOT NULL,
    schema_version TEXT NOT NULL,
    ser_version TEXT NOT NULL,
    model_id TEXT NOT NULL,
    model_sha256 TEXT NOT NULL,
    label_set_id TEXT NOT NULL,
    record TEXT NOT NULL
);
CREATE INDEX idx_{EMOTION_READINGS}_turn ON {EMOTION_READINGS}(turn_id);
"""


def _with_the_earlier_table(data_dir: Path) -> tuple[int, dict[str, object]]:
    """A database as the slice's first build left it: readings without a thread setting."""
    store = MemoryStore(data_dir)
    turn = _voice_message(store, store.create_session())
    record = ser_record("ok", top_label="sad")
    with sqlite3.connect(store._db_path) as connection:  # pyright: ignore[reportPrivateUsage]
        connection.executescript(_EARLIER_TABLE)
        connection.execute(
            f"INSERT INTO {EMOTION_READINGS} (turn_id, created_at, status, schema_version,"
            " ser_version, model_id, model_sha256, label_set_id, record)"
            " VALUES (?, '2026-11-28T12:00:00Z', ?, ?, ?, ?, ?, ?, ?)",
            (
                turn,
                *(record[name] for name in EMOTION_READING_IDENTITY),
                json.dumps(record),
            ),
        )
    return turn, record


def _columns(db_path: Path) -> list[str]:
    with sqlite3.connect(db_path) as connection:
        return [
            row[1]
            for row in connection.execute(f"PRAGMA table_info({EMOTION_READINGS})")
        ]


def test_opening_a_database_without_readings_does_not_create_the_table(
    tmp_path: Path,
) -> None:
    store = MemoryStore(tmp_path)
    _voice_message(store, store.create_session())
    reopened = MemoryStore(tmp_path)
    assert EMOTION_READINGS not in _tables(reopened._db_path)  # pyright: ignore[reportPrivateUsage]


def test_the_earlier_table_is_brought_up_to_date_when_the_database_opens(
    tmp_path: Path,
) -> None:
    turn, record = _with_the_earlier_table(tmp_path)

    store = MemoryStore(tmp_path)

    assert _columns(store._db_path) == list(EMOTION_READING_COLUMNS)  # pyright: ignore[reportPrivateUsage]
    [kept] = store.emotion_readings(turn)
    assert kept["record"] == record
    assert kept["created_at"] == "2026-11-28T12:00:00Z"
    assert kept["max_threads"] == 2
    assert store.add_emotion_reading(turn, ser_record(), max_threads=4) is not None
    assert [r["max_threads"] for r in store.emotion_readings(turn)] == [2, 4]
    with sqlite3.connect(store._db_path) as connection:  # pyright: ignore[reportPrivateUsage]
        indexes = {
            row[1]
            for row in connection.execute(f"PRAGMA index_list({EMOTION_READINGS})")
        }
        assert f"idx_{EMOTION_READINGS}_turn" in indexes
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(
                f"INSERT INTO {EMOTION_READINGS} (turn_id, created_at, status, schema_version,"
                " ser_version, model_id, model_sha256, label_set_id, max_threads, record)"
                " VALUES (?, 'now', 'ok', '1', '1', 'm', 'h', 'l', 0, '{}')",
                (turn,),
            )


def test_an_upgraded_earlier_table_follows_its_message_through_export_restore_and_delete(
    tmp_path: Path,
) -> None:
    turn, record = _with_the_earlier_table(tmp_path / "source")
    source = DataSovereignty(tmp_path / "source")
    snapshot = json.loads(source.export_json())
    assert [row["max_threads"] for row in snapshot["tables"][EMOTION_READINGS]] == [2]

    target = DataSovereignty(tmp_path / "target")
    target.restore_snapshot(snapshot)
    assert [r["record"] for r in target.store.emotion_readings(turn)] == [record]

    source.store.delete_all()
    assert source.store.emotion_readings(turn) == []


def test_opening_a_database_with_the_current_table_leaves_its_readings_alone(
    tmp_path: Path,
) -> None:
    store = MemoryStore(tmp_path)
    turn = _voice_message(store, store.create_session())
    store.add_emotion_reading(turn, ser_record(), max_threads=3)
    before = store.emotion_readings(turn)

    reopened = MemoryStore(tmp_path)

    assert reopened.emotion_readings(turn) == before
    assert _columns(reopened._db_path) == list(EMOTION_READING_COLUMNS)  # pyright: ignore[reportPrivateUsage]


def test_two_stores_opening_the_earlier_table_at_once_upgrade_it_once(
    tmp_path: Path,
) -> None:
    turn, record = _with_the_earlier_table(tmp_path)
    barrier = threading.Barrier(2)
    errors: list[BaseException] = []

    def open_store() -> None:
        barrier.wait()
        try:
            MemoryStore(tmp_path)
        except BaseException as error:  # noqa: BLE001
            errors.append(error)

    threads = [threading.Thread(target=open_store) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30)

    assert errors == []
    readings = MemoryStore(tmp_path).emotion_readings(turn)
    assert [(r["record"], r["max_threads"]) for r in readings] == [(record, 2)]


class _Held:
    """An analyser that answers only when released, like a slow SER."""

    max_threads = 2

    def __init__(self) -> None:
        self.started = threading.Event()
        self.release = threading.Event()

    def analyze(self, pcm16: bytes, sample_rate_hz: int, *, language: str | None = None) -> dict[str, object]:
        self.started.set()
        assert self.release.wait(5)
        return ser_record("ok", top_label="sad")

    def close(self) -> None:
        self.release.set()


def _late_reading(
    service: DataSovereignty, turn: int, client_turn_id: str, meanwhile: Callable[[], object]
) -> None:
    """A reading still running at the reply boundary, stored after `meanwhile`."""
    store = service.store
    analyser = _Held()
    readings = EmotionReadings(
        analyser,
        lambda anchor, record: store.add_emotion_reading(anchor, record, max_threads=2),
    )
    try:
        readings.start(client_turn_id, b"\x00\x10" * 16_000)
        assert analyser.started.wait(2)
        assert readings.at_boundary(client_turn_id, store.emotion_anchor(turn, client_turn_id)).status == "not_ready"
        meanwhile()
        analyser.release.set()
        assert readings.wait_idle(5)
    finally:
        readings.close()


def _all_readings(db_path: Path) -> list[tuple[object, ...]]:
    with sqlite3.connect(db_path) as connection:
        if EMOTION_READINGS not in _tables(db_path):
            return []
        return connection.execute(f"SELECT turn_id FROM {EMOTION_READINGS}").fetchall()


def test_a_late_reading_is_stored_with_the_message_it_was_made_for(tmp_path: Path) -> None:
    service = DataSovereignty(tmp_path)
    session = service.store.create_session()
    turn = service.store.add_turn(session, "user", "voice", "en", "Hi.", client_turn_id="c-1")
    _late_reading(service, turn, "c-1", lambda: None)
    assert _all_readings(service.db_path) == [(turn,)]


def test_a_late_reading_is_dropped_when_a_restore_reused_its_message_id(
    tmp_path: Path,
) -> None:
    service = DataSovereignty(tmp_path)
    session = service.store.create_session()
    turn = service.store.add_turn(session, "user", "voice", "en", "Hi.", client_turn_id="c-1")
    snapshot = service.export_snapshot()
    turns = snapshot["tables"]["turns"]  # type: ignore[index]
    turns[0]["text"] = "a different restored message"

    _late_reading(service, turn, "c-1", lambda: service.restore_snapshot(snapshot))

    assert _all_readings(service.db_path) == []
    assert EMOTION_READINGS not in _tables(service.db_path)


def test_a_late_reading_is_dropped_when_its_message_was_deleted_meanwhile(
    tmp_path: Path,
) -> None:
    service = DataSovereignty(tmp_path)
    store = service.store
    session = store.create_session()
    turn = store.add_turn(session, "user", "voice", "en", "Hi.", client_turn_id="c-1")
    reused: list[int] = []

    def delete_and_reuse() -> None:
        assert store.delete_session(session)
        other = store.create_session()
        reused.append(store.add_turn(other, "user", "voice", "en", "Someone else.", client_turn_id="c-1"))

    _late_reading(service, turn, "c-1", delete_and_reuse)

    # Turn ids are AUTOINCREMENT: the later message has its own id.
    assert reused != [turn]
    assert _all_readings(service.db_path) == []


def test_a_late_reading_is_dropped_after_erase_all_meanwhile(
    tmp_path: Path,
) -> None:
    service = DataSovereignty(tmp_path)
    session = service.store.create_session()
    turn = service.store.add_turn(session, "user", "voice", "en", "Hi.", client_turn_id="c-1")
    reused: list[int] = []

    def erase_and_reuse() -> None:
        service.delete_all()
        other = service.store.create_session()
        reused.append(
            service.store.add_turn(other, "user", "voice", "en", "New.", client_turn_id="c-1")
        )

    _late_reading(service, turn, "c-1", erase_and_reuse)

    # Turn ids are AUTOINCREMENT: the later message has its own id.
    assert reused != [turn]
    assert _all_readings(service.db_path) == []


def test_a_reading_is_not_bound_to_a_message_of_another_recording(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    session = store.create_session()
    turn = store.add_turn(session, "user", "voice", "en", "Hi.", client_turn_id="c-1")
    assert store.emotion_anchor(turn, "c-1") is not None
    assert store.emotion_anchor(turn, "c-2") is None


def _readings_follow(db_path: Path, turn: int, words: str) -> None:
    """A message's readings are where its words are: gone with them, kept with them."""
    with sqlite3.connect(db_path) as connection:
        row = connection.execute("SELECT text FROM turns WHERE id = ?", (turn,)).fetchone()
    kept = [r for r in _all_readings(db_path) if r == (turn,)]
    if row is None or row[0] != words:
        assert kept == []
    else:
        assert kept == [(turn,)]


def test_never_store_does_to_a_messages_readings_what_it_does_to_the_message(
    tmp_path: Path,
) -> None:
    service = DataSovereignty(tmp_path)
    session = service.store.create_session()
    words = "My divorce papers came today."
    turn = service.store.add_turn(session, "user", "voice", "en", words)
    assert service.store.add_emotion_reading(turn, ser_record("ok"), max_threads=2)

    UserModel(tmp_path).add_boundary("never_store", "divorce")

    _readings_follow(service.db_path, turn, words)


def test_a_reading_that_arrives_after_never_store_follows_its_message(
    tmp_path: Path,
) -> None:
    service = DataSovereignty(tmp_path)
    session = service.store.create_session()
    words = "My divorce papers came today."
    turn = service.store.add_turn(
        session, "user", "voice", "en", words, client_turn_id="c-1"
    )

    _late_reading(
        service,
        turn,
        "c-1",
        lambda: UserModel(tmp_path).add_boundary("never_store", "divorce"),
    )

    _readings_follow(service.db_path, turn, words)


@pytest.mark.parametrize("erase", ["session", "everything"])
def test_once_its_readings_are_gone_the_export_is_as_before(
    tmp_path: Path, erase: str
) -> None:
    service = DataSovereignty(tmp_path)
    session = service.store.create_session()
    turn = _voice_message(service.store, session)
    assert service.store.add_emotion_reading(turn, ser_record(), max_threads=2) is not None

    if erase == "session":
        assert service.store.delete_session(session)
    else:
        service.delete_all()

    assert EMOTION_READINGS in _tables(service.db_path)
    snapshot = service.export_snapshot()
    assert snapshot["version"] == EXPORT_VERSION
    assert set(snapshot["tables"]) == set(TABLES)  # type: ignore[arg-type]
    assert DataSovereignty(tmp_path / "older").restore_snapshot(snapshot)


def _post_archive(client: HttpTestClient, snapshot: dict[str, object]) -> Response:
    return client.post(
        "/api/data/restore",
        files={"file": ("snapshot.json", json.dumps(snapshot), "application/json")},
    )


@pytest.mark.parametrize("enabled", [False, True])
def test_http_refuses_v3_before_staging_when_off_or_parent_is_blank(
    client: HttpTestClient, data_dir: Path, tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch, enabled: bool,
) -> None:
    source = DataSovereignty(tmp_path / "source")
    turn = _voice_message(source.store, source.store.create_session())
    assert source.store.add_emotion_reading(turn, ser_record(), max_threads=2)
    snapshot = json.loads(source.export_json())
    if enabled:
        monkeypatch.setenv(SWITCH, "1")
        snapshot["tables"]["turns"][0]["text"] = " \t\n"
    else:
        monkeypatch.delenv(SWITCH, raising=False)
        assert source.export_snapshot()["version"] == 3
    store = MemoryStore(data_dir)
    session = store.create_session()

    def unexpected_stage(*args: object) -> None:
        raise AssertionError("invalid archive reached staging")

    monkeypatch.setattr(DataSovereignty, "_stage_restore_files", unexpected_stage)
    assert _post_archive(client, snapshot).status_code == 422
    assert [row["id"] for row in store.sessions()] == [session]


def test_opening_a_current_table_removes_readings_of_already_redacted_words(
    tmp_path: Path,
) -> None:
    service = DataSovereignty(tmp_path)
    session = service.store.create_session()
    removed = _voice_message(service.store, session)
    kept = _voice_message(service.store, session)
    for turn in (removed, kept):
        assert service.store.add_emotion_reading(turn, ser_record(), max_threads=2)
    with sqlite3.connect(service.db_path) as connection:
        connection.execute("DROP TRIGGER turns_emotion_redact")
        connection.execute("UPDATE turns SET text = ? WHERE id = ?", (" \t\n", removed))
    reopened = MemoryStore(tmp_path)
    assert reopened.emotion_readings(removed) == []
    assert len(reopened.emotion_readings(kept)) == 1


@pytest.mark.parametrize("operation", ["session", "restore", "owner"])
def test_destructive_http_requires_a_truncated_wal(
    client: HttpTestClient, data_dir: Path, operation: str,
) -> None:
    store = MemoryStore(data_dir)
    session = store.create_session()
    turn = _voice_message(store, session)
    service = DataSovereignty(data_dir)
    v2 = service.export_snapshot()
    marker = b"ser-erasure-marker-356fd52a"
    assert store.add_emotion_reading(turn, ser_record(model_id=marker.decode()), max_threads=2)

    def remove() -> Response:
        if operation == "session":
            return client.delete(f"/api/sessions/{session}")
        if operation == "restore":
            return _post_archive(client, v2)
        return client.request("DELETE", "/api/data", json={"confirmation": "DELETE EVERYTHING"})

    wal = service.db_path.with_name(service.db_path.name + "-wal")
    anchor = store.emotion_anchor(turn)
    assert anchor is not None
    with closing(sqlite3.connect(service.db_path)) as reader:
        reader.execute("BEGIN")
        reader.execute(f"SELECT * FROM {EMOTION_READINGS}").fetchall()
        assert marker in disk_bytes.read_bytes(wal)
        response = remove()
        assert response.status_code == 503
        assert store.emotion_readings(turn) == []
        assert marker in disk_bytes.read_bytes(wal)
    assert remove().status_code == 200
    assert marker not in disk_bytes.read_bytes(service.db_path)
    assert not wal.exists() or marker not in disk_bytes.read_bytes(wal)
    assert store.add_emotion_reading(anchor, ser_record(), max_threads=2) is None
    assert store.emotion_readings(turn) == []


def _claim_recording(store: MemoryStore, session: str, pcm: bytes) -> EmotionRecording:
    (intake,) = store.claim_pending_voice_intakes(
        session, claimant="test", capture_generation=True,
    )
    recording = intake.emotion_recording()
    assert recording is not None
    assert recording.audio_from(pcm, 16_000) == pcm
    return recording


@pytest.mark.parametrize("wrong", ["digest", "rate", "client", "restore"])
def test_commit_returns_no_anchor_for_replacement_recording(tmp_path: Path, wrong: str) -> None:
    service = DataSovereignty(tmp_path)
    store = service.store
    session = store.create_session()
    pcm = b"\x00\x10" * 16_000
    intake = store.accept_voice_intake(session, "c-1", pcm, 16_000, capture_generation=True)
    assert intake.generation == "original"
    archive = service.export_snapshot()
    original = _claim_recording(store, session, pcm)
    current = original
    if wrong == "digest":
        original = replace(original, sha256="0" * 64)
    elif wrong == "rate":
        original = replace(original, sample_rate=8000)
    elif wrong == "client":
        original = replace(original, client_turn_id="other")
    else:
        service.restore_snapshot(archive)
        current = _claim_recording(store, session, pcm)
        assert current.generation != original.generation
        original = replace(original, claim=current.claim)
    turn = store.add_turn_once(
        session, "user", "voice", "en", "Replacement words.",
        client_turn_id=current.client_turn_id, voice_intake_claim=current.claim,
        audio=pcm, emotion_recording=original,
    )
    assert turn.inserted
    assert turn.emotion_anchor is None
    assert store.emotion_readings(turn.turn_id) == []


def test_http_round_trips_v3_and_replaces_it_with_v2(
    client: HttpTestClient, data_dir: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = DataSovereignty(data_dir)
    session = source.store.create_session()
    turn = _voice_message(source.store, session)
    v2 = source.export_snapshot()
    record = ser_record()
    assert source.store.add_emotion_reading(turn, record, max_threads=2)
    monkeypatch.delenv(SWITCH)
    exported = client.get("/api/data/export")
    assert exported.status_code == 200
    v3 = exported.json()
    assert v3["version"] == 3
    assert _post_archive(client, v2).status_code == 200
    assert client.get("/api/data/export").json()["version"] == 2
    monkeypatch.setenv(SWITCH, "1")
    assert _post_archive(client, v3).status_code == 200
    (reading,) = source.store.emotion_readings(turn)
    assert reading["record"] == record


def test_opening_the_earlier_table_discards_a_reading_of_redacted_words(
    tmp_path: Path,
) -> None:
    turn, _ = _with_the_earlier_table(tmp_path)
    with closing(sqlite3.connect(tmp_path / "therapy-v2.db")) as connection, connection:
        connection.execute("DROP TRIGGER IF EXISTS turns_emotion_redact")
        connection.execute("UPDATE turns SET text = '[redacted]' WHERE id = ?", (turn,))
    assert MemoryStore(tmp_path).emotion_readings(turn) == []


def _pinned_reader(service: DataSovereignty) -> sqlite3.Connection:
    reader = sqlite3.connect(service.db_path)
    reader.execute("BEGIN")
    reader.execute(f"SELECT * FROM {EMOTION_READINGS}").fetchall()
    return reader


def _turn_ids(store: MemoryStore, session: str) -> set[int]:
    return {cast(int, row["id"]) for row in store.session_turns(session)}


def test_finishing_a_partial_restore_keeps_what_was_written_since(
    client: HttpTestClient, data_dir: Path,
) -> None:
    store = MemoryStore(data_dir)
    session = store.create_session()
    turn = _voice_message(store, session)
    service = DataSovereignty(data_dir)
    archive = service.export_snapshot()
    assert store.add_emotion_reading(turn, ser_record(), max_threads=2)
    with closing(_pinned_reader(service)):
        partial = _post_archive(client, archive)
    assert partial.status_code == 503
    body = partial.json()
    newer = store.add_turn(session, "user", "text", "en", "Written after the restore.")

    def retry() -> Response:
        if "retry" in body:
            return client.post(body["retry"])
        return _post_archive(client, archive)

    finished = retry()
    assert finished.status_code == 200
    assert newer in _turn_ids(store, session)
    assert finished.json() == {"restored": body["restored"]}

    assert _post_archive(client, archive).status_code == 200
    assert newer not in _turn_ids(store, session)
    assert retry().status_code == 409


def test_a_partial_delete_retried_after_a_restore_leaves_the_restored_conversation(
    client: HttpTestClient, data_dir: Path,
) -> None:
    store = MemoryStore(data_dir)
    session = store.create_session()
    turn = _voice_message(store, session)
    service = DataSovereignty(data_dir)
    backup = service.export_snapshot()
    assert store.add_emotion_reading(turn, ser_record(), max_threads=2)
    with closing(_pinned_reader(service)):
        deleted = client.delete(f"/api/sessions/{session}")
    assert deleted.status_code == 503
    retry = deleted.json().get("retry", f"/api/sessions/{session}")
    assert _post_archive(client, backup).status_code == 200
    assert store.has_session(session)
    newer = store.add_turn(session, "user", "text", "en", "Written after the restore.")

    retried = client.delete(retry)
    assert store.has_session(session)
    assert newer in _turn_ids(store, session)
    assert retried.status_code == 409


def test_a_partial_delete_retry_finishes_only_its_erase(
    client: HttpTestClient, data_dir: Path,
) -> None:
    store = MemoryStore(data_dir)
    session = store.create_session()
    kept = store.create_session()
    turn = _voice_message(store, session)
    service = DataSovereignty(data_dir)
    marker = b"ser-erasure-marker-4f1d0c7e"
    assert store.add_emotion_reading(turn, ser_record(model_id=marker.decode()), max_threads=2)
    with closing(_pinned_reader(service)):
        deleted = client.delete(f"/api/sessions/{session}")
    assert deleted.status_code == 503

    retry = deleted.json().get("retry", f"/api/sessions/{session}")
    assert client.delete(retry).status_code == 200
    assert marker not in disk_bytes.read_bytes(service.db_path)
    assert store.has_session(kept)
    assert store.session_delete_pending(session) is None


def test_a_partial_v1_restore_keeps_its_archive_notice(
    client: HttpTestClient, data_dir: Path, tmp_path_factory: pytest.TempPathFactory,
) -> None:
    source = DataSovereignty(tmp_path_factory.mktemp("source"))
    source.store.add_turn(source.store.create_session(), "user", "text", "en", "Earlier words.")
    archive = source.export_snapshot()
    archive["version"] = 1
    tables = cast(dict[str, object], archive["tables"])
    for table in ("answer_display_outbox", "voice_intake", "voice_reply_publication", "session_deletions"):
        del tables[table]
    store = MemoryStore(data_dir)
    turn = _voice_message(store, store.create_session())
    assert store.add_emotion_reading(turn, ser_record(), max_threads=2)
    notice = "Version 1 archives omit accepted recordings and their bindings."
    with closing(_pinned_reader(DataSovereignty(data_dir))):
        partial = _post_archive(client, archive)
    assert partial.status_code == 503
    assert partial.json()["restored"]["archive_notice"] == notice
    finished = client.post(partial.json()["retry"])
    assert finished.status_code == 200
    assert finished.json()["restored"]["archive_notice"] == notice


def test_an_old_delete_retry_never_finishes_a_newer_delete(
    client: HttpTestClient, data_dir: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = MemoryStore(data_dir)
    session = store.create_session()
    turn = _voice_message(store, session)
    service = DataSovereignty(data_dir)
    assert store.add_emotion_reading(turn, ser_record(), max_threads=2)
    backup = service.export_snapshot()
    with closing(_pinned_reader(service)):
        deleted = client.delete(f"/api/sessions/{session}")
    assert deleted.status_code == 503
    old_retry = deleted.json()["retry"]
    newer: list[str] = []
    read_pending = MemoryStore.session_delete_pending

    def newer_delete_after_first_read(self: MemoryStore, session_id: str) -> str | None:
        pending = read_pending(self, session_id)
        if not newer:
            DataSovereignty(data_dir).restore_snapshot(backup)
            MemoryStore(data_dir).delete_session(session, track_physical_erase=True)
            token = read_pending(self, session_id)
            assert token is not None
            assert token != pending
            newer.append(token)
        return pending

    monkeypatch.setattr(MemoryStore, "session_delete_pending", newer_delete_after_first_read)
    assert client.delete(old_retry).status_code == 409
    monkeypatch.undo()
    assert store.session_delete_pending(session) == newer[0]
    assert client.delete(f"/api/sessions/{session}?finish={newer[0]}").status_code == 200
    assert store.session_delete_pending(session) is None


def test_an_owner_erase_during_a_restore_finish_supersedes_it(
    client: HttpTestClient, data_dir: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = MemoryStore(data_dir)
    turn = _voice_message(store, store.create_session())
    service = DataSovereignty(data_dir)
    archive = service.export_snapshot()
    assert store.add_emotion_reading(turn, ser_record(), max_threads=2)
    with closing(_pinned_reader(service)):
        partial = _post_archive(client, archive)
    assert partial.status_code == 503
    checkpoint = DataSovereignty._checkpoint_wal  # pyright: ignore[reportPrivateUsage]
    erased: list[bool] = []

    def erase_first(self: DataSovereignty) -> None:
        if not erased:
            erased.append(True)
            DataSovereignty(data_dir).delete_all()
        checkpoint(self)

    monkeypatch.setattr(DataSovereignty, "_checkpoint_wal", erase_first)
    assert client.post(partial.json()["retry"]).status_code == 409
    assert erased == [True]


def test_a_remove_derived_delete_retry_reports_its_own_policy(
    client: HttpTestClient, data_dir: Path,
) -> None:
    store = MemoryStore(data_dir)
    session = store.create_session()
    turn = _voice_message(store, session)
    service = DataSovereignty(data_dir)
    assert store.add_emotion_reading(turn, ser_record(), max_threads=2)
    with closing(_pinned_reader(service)):
        deleted = client.delete(f"/api/sessions/{session}?mode=remove_derived")
    assert deleted.status_code == 503
    finished = client.delete(deleted.json()["retry"])
    assert finished.status_code == 200
    assert finished.json()["mode"] == "remove_derived"
    assert finished.json()["learned_knowledge_survives"] is False


@pytest.mark.parametrize("retry", ["finish", "plain"])
def test_a_delete_pending_before_the_mode_was_recorded_still_finishes(
    client: HttpTestClient, data_dir: Path, retry: str,
) -> None:
    store = MemoryStore(data_dir)
    session = store.create_session()
    turn = _voice_message(store, session)
    assert store.add_emotion_reading(turn, ser_record(), max_threads=2)
    assert store.delete_session(session)
    with closing(sqlite3.connect(DataSovereignty(data_dir).db_path)) as connection, connection:
        connection.execute(
            "CREATE TABLE pending_ser_session_delete (session_id TEXT PRIMARY KEY, token TEXT NOT NULL)"
        )
        connection.execute(
            "INSERT INTO pending_ser_session_delete VALUES (?, ?)", (session, "legacy-token"),
        )
    url = f"/api/sessions/{session}" + ("?finish=legacy-token" if retry == "finish" else "")

    finished = client.delete(url)
    assert finished.status_code == 200
    assert finished.json()["mode"] is None
    assert finished.json()["learned_knowledge_survives"] is None
    assert store.session_delete_pending(session) is None


def test_a_plain_retry_of_a_remove_derived_delete_reports_its_policy(
    client: HttpTestClient, data_dir: Path,
) -> None:
    store = MemoryStore(data_dir)
    session = store.create_session()
    turn = _voice_message(store, session)
    service = DataSovereignty(data_dir)
    assert store.add_emotion_reading(turn, ser_record(), max_threads=2)
    with closing(_pinned_reader(service)):
        deleted = client.delete(f"/api/sessions/{session}?mode=remove_derived")
    assert deleted.status_code == 503
    finished = client.delete(f"/api/sessions/{session}")
    assert finished.status_code == 200
    assert finished.json()["mode"] == "remove_derived"
    assert finished.json()["learned_knowledge_survives"] is False


def test_an_owner_erase_after_the_restore_finish_check_supersedes_it(
    client: HttpTestClient, data_dir: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from therapy import data as data_mod

    store = MemoryStore(data_dir)
    turn = _voice_message(store, store.create_session())
    service = DataSovereignty(data_dir)
    archive = service.export_snapshot()
    assert store.add_emotion_reading(turn, ser_record(), max_threads=2)
    with closing(_pinned_reader(service)):
        partial = _post_archive(client, archive)
    assert partial.status_code == 503
    table_exists = data_mod._table_exists  # pyright: ignore[reportPrivateUsage]
    erased: list[bool] = []

    def erase_after_the_check(connection: sqlite3.Connection, name: str) -> bool:
        exists = table_exists(connection, name)
        if not erased and name == "pending_restore_checkpoint":
            erased.append(True)
            with closing(sqlite3.connect(service.db_path, timeout=5)) as eraser, eraser:
                eraser.execute("DROP TABLE IF EXISTS owner_restore_generation")
                eraser.execute("DROP TABLE IF EXISTS pending_restore_checkpoint")
        return exists

    monkeypatch.setattr(data_mod, "_table_exists", erase_after_the_check)
    assert client.post(partial.json()["retry"]).status_code == 409
    assert erased == [True]


def test_overlapping_retries_of_deletes_pending_before_the_mode_column_both_finish(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from therapy.memory import store as store_mod

    store = MemoryStore(data_dir)
    sessions = [store.create_session() for _ in range(2)]
    for session in sessions:
        assert store.add_emotion_reading(_voice_message(store, session), ser_record(), max_threads=2)
        assert store.delete_session(session)
    with closing(sqlite3.connect(DataSovereignty(data_dir).db_path)) as connection, connection:
        connection.execute(
            "CREATE TABLE pending_ser_session_delete (session_id TEXT PRIMARY KEY, token TEXT NOT NULL)"
        )
        for session in sessions:
            connection.execute(
                "INSERT INTO pending_ser_session_delete VALUES (?, ?)", (session, f"legacy-{session}"),
            )
    both_checked = threading.Barrier(2, timeout=1)

    def checked_together(connection: sqlite3.Connection) -> None:
        columns = {
            row["name"]
            for row in connection.execute("PRAGMA table_info(pending_ser_session_delete)")
        }
        try:
            both_checked.wait()
        except threading.BrokenBarrierError:
            pass
        if "mode" not in columns:
            connection.execute("ALTER TABLE pending_ser_session_delete ADD COLUMN mode TEXT")

    monkeypatch.setattr(store_mod, "_record_pending_delete_modes", checked_together)
    outcomes: dict[str, object] = {}

    def finish(session: str) -> None:
        try:
            outcomes[session] = MemoryStore(data_dir).complete_session_delete(
                session, f"legacy-{session}"
            )
        except sqlite3.Error as exc:
            outcomes[session] = exc

    threads = [threading.Thread(target=finish, args=(session,)) for session in sessions]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30)
    assert outcomes == {session: (True, None) for session in sessions}
    assert all(store.session_delete_pending(session) is None for session in sessions)


def test_automatic_delivery_retry_keeps_one_reading_and_historical_reanalysis_appends(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    session = store.create_session()
    pcm = b"\0\x10" * 16_000
    store.accept_voice_intake(session, "retry", pcm, 16_000)
    recording = _claim_recording(store, session, pcm)
    written = store.add_turn_once(
        session, "user", "voice", "en", "The same voice message.",
        client_turn_id="retry", voice_intake_claim=recording.claim,
        audio=pcm, emotion_recording=recording,
    )
    anchor = written.emotion_anchor
    assert anchor is not None
    first = store.add_emotion_reading(anchor, ser_record(), max_threads=2)
    assert first is not None
    assert store.add_emotion_reading(anchor, ser_record(), max_threads=2) == first
    assert len(store.emotion_readings(written.turn_id)) == 1
    assert store.add_emotion_reading(written.turn_id, ser_record(), max_threads=2) != first
    assert len(store.emotion_readings(written.turn_id)) == 2


def test_repeated_automatic_delivery_does_not_analyse_or_count_the_turn_again(
    tmp_path: Path, metric_calls: list[MetricCall],
) -> None:
    from tests.utils.fake_ser import FakeAnalyser
    from therapy.voice.fence import DEFAULT_ACCOUNT_ID

    store = MemoryStore(tmp_path)
    session = store.create_session()
    pcm = b"\0\x10" * 16_000
    store.accept_voice_intake(session, "retry", pcm, 16_000)
    recording = _claim_recording(store, session, pcm)
    analyser = FakeAnalyser()
    readings = EmotionReadings(analyser, lambda anchor, record: store.add_emotion_reading(anchor, record, max_threads=2))
    try:
        written = store.add_turn_once(
            session, "user", "voice", "en", "The same voice message.",
            client_turn_id="retry", voice_intake_claim=recording.claim,
            audio=pcm, emotion_recording=recording,
        )
        for _ in range(2):
            readings.start(recording, pcm, account_id=DEFAULT_ACCOUNT_ID, language="en")
            assert readings.wait_idle(5)
            readings.at_boundary(recording, written.emotion_anchor)
        assert readings.wait_idle(5)
        assert len(analyser.calls) == 1
        assert sum(v for n, v, _ in metric_calls if n == "therapy_ser_turns_total") == 1
    finally:
        readings.close()
