from __future__ import annotations

import importlib
import json
import sqlite3
from pathlib import Path
from typing import Any, NoReturn

import pytest

from tests.utils import disk_bytes


class LauncherReached(RuntimeError):
    pass


def image(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}


@pytest.fixture
def marked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("THERAPY_DATA_DIR", str(tmp_path))
    (tmp_path / ".data-control-format.json").write_text(json.dumps({"format_version": 1}))
    return tmp_path


def test_legacy_layout_still_starts(tmp_path: Path) -> None:
    from therapy.memory import MemoryStore
    store = MemoryStore(tmp_path)
    session = store.create_session()
    store.invalidate_connections()
    reopened = MemoryStore(tmp_path)
    assert session in {row["id"] for row in reopened.sessions()}
    with sqlite3.connect(reopened.db_path) as reader:
        assert not reader.execute("SELECT 1 FROM sqlite_schema WHERE name='data_control'").fetchone()
    assert not (tmp_path / ".data-control-format.json").exists()
    reopened.invalidate_connections()


@pytest.mark.parametrize("opener", [
    "database", "memory", "data", "model", "research", "migration", "tombstone", "catalog", "journal", "vapid",
])
def test_newer_control_format_is_refused_before_any_store_write(marked: Path, opener: str) -> None:
    from therapy.accounts.catalog import Catalog
    from therapy.data import DataSovereignty
    from therapy.database import open_database_path
    from therapy.dialogue.outreach import VapidKeys
    from therapy.knowledge.research import ResearchKB
    from therapy.knowledge.schema import load_or_create_tombstone_key, migrate_database
    from therapy.knowledge.user_model import UserModel
    from therapy.memory import MemoryStore
    from therapy.observability.journal import JournalStore

    calls = {
        "database": lambda: open_database_path(marked),
        "memory": lambda: MemoryStore(marked),
        "data": lambda: DataSovereignty(marked),
        "model": lambda: UserModel(marked),
        "research": lambda: ResearchKB(marked),
        "migration": lambda: migrate_database(marked / "therapy-v2.db"),
        "tombstone": lambda: load_or_create_tombstone_key(marked),
        "catalog": lambda: Catalog(marked),
        "journal": lambda: JournalStore(marked / "journal" / "journal.sqlite3"),
        "vapid": lambda: VapidKeys(marked).ensure(),
    }
    before = image(marked)
    error = None
    try:
        result: Any = calls[opener]()
        if hasattr(result, "invalidate_connections"):
            result.invalidate_connections()
        elif hasattr(result, "close"):
            result.close()
    except RuntimeError as exc:
        error = exc
    assert image(marked) == before, f"{opener} wrote before rejecting a newer control format"
    assert error is not None, f"{opener} accepted unsupported control format 1"
    assert "control format" in str(error).lower()


@pytest.mark.parametrize("launcher", ["server", "workers", "inference", "memory", "accounts", "lifespan", "watchdog"])
def test_launch_guard_precedes_bootstrap(marked: Path, monkeypatch: pytest.MonkeyPatch, launcher: str) -> None:
    reached: list[bool] = []
    def boundary(*args: Any, **kwargs: Any) -> NoReturn:
        reached.append(True)
        raise LauncherReached("unguarded bootstrap")
    if launcher == "lifespan":
        import asyncio

        from therapy.server import app as app_mod
        monkeypatch.setattr(app_mod.stall_fault, "install", boundary)
        async def enter() -> None:
            async with app_mod._serving(app_mod.app):  # pyright: ignore[reportPrivateUsage]
                boundary()
        def call() -> object:
            return asyncio.run(enter())
    elif launcher == "watchdog":
        from scripts.watchdog import Watchdog
        watchdog = Watchdog(["old-executable"], "http://synthetic.invalid", 1, 1, 1, 1)
        monkeypatch.setattr(watchdog, "_child_env", boundary)
        call = watchdog.start_child
    else:
        name = "voice.workers" if launcher == "workers" else launcher
        module = importlib.import_module(f"therapy.{name}.__main__")
        if launcher == "server":
            monkeypatch.setattr(module, "announce_e2e_startup", boundary)
        elif launcher == "workers":
            monkeypatch.setattr(module, "build_parser", boundary)
        elif launcher == "memory":
            monkeypatch.setattr(module, "_parser", boundary)
        else:
            monkeypatch.setattr(module.argparse, "ArgumentParser", boundary)
        call = module.main
    before = image(marked)
    with pytest.raises(RuntimeError, match="control format"):
        call()
    assert reached == []
    assert image(marked) == before


@pytest.mark.parametrize("migrated", [False, True])
def test_rollback_launcher_refuses_unguarded_executable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, migrated: bool) -> None:
    import subprocess

    from therapy.control_format import ControlFormatError, launch_rollback
    started: list[object] = []
    def fake_call(command: object) -> int:
        return started.append(command) or 23
    monkeypatch.setattr(subprocess, "call", fake_call)
    if migrated:
        (tmp_path / ".data-control-format.json").write_text('{"format_version":1}')
        with pytest.raises(ControlFormatError, match="control format"):
            launch_rollback(tmp_path, ["old-executable"], executable_format=None)
        assert not started
    else:
        assert launch_rollback(tmp_path, ["old-executable"], executable_format=None) == 23
        assert started == [["old-executable"]]


@pytest.mark.parametrize("payload", [b"", b"{}", b'{"format_version":true}', b"x" * 4097])
def test_damaged_marker_is_not_legacy(tmp_path: Path, payload: bytes) -> None:
    from therapy.control_format import ControlFormatError, check_compatibility
    (tmp_path / ".data-control-format.json").write_bytes(payload)
    before = image(tmp_path)
    with pytest.raises(ControlFormatError):
        check_compatibility(tmp_path)
    assert image(tmp_path) == before


def test_database_marker_guards_lost_sidecar_publication(tmp_path: Path) -> None:
    from therapy.memory import MemoryStore
    store = MemoryStore(tmp_path)
    store.invalidate_connections()
    with sqlite3.connect(store.db_path) as writer:
        writer.execute("CREATE TABLE IF NOT EXISTS schema_migrations(component TEXT PRIMARY KEY, version INTEGER, applied_at TEXT)")
        writer.execute("INSERT INTO schema_migrations(component, version, applied_at) VALUES ('data_control', 1, '2026-11-30')")
    writer.execute("PRAGMA journal_mode=DELETE")
    writer.close()
    before = image(tmp_path)
    with pytest.raises(RuntimeError, match="control format"):
        MemoryStore(tmp_path)
    assert image(tmp_path) == before


def test_conflicting_format_markers_fail_closed(tmp_path: Path) -> None:
    from therapy.control_format import ControlFormatError, check_compatibility
    with sqlite3.connect(tmp_path / "therapy-v2.db") as writer:
        writer.execute("CREATE TABLE schema_migrations(component TEXT PRIMARY KEY, version INTEGER, applied_at TEXT)")
        writer.execute("INSERT INTO schema_migrations VALUES ('data_control', 1, '2026-11-30')")
    (tmp_path / ".data-control-format.json").write_text('{"format_version":2}')
    with pytest.raises(ControlFormatError, match="control format"):
        check_compatibility(tmp_path, supported=2)



def test_database_marker_committed_in_wal_is_seen(tmp_path: Path) -> None:
    from therapy.control_format import ControlFormatError, check_compatibility
    writer = sqlite3.connect(tmp_path / "therapy-v2.db")
    try:
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("CREATE TABLE schema_migrations(component TEXT PRIMARY KEY, version INTEGER, applied_at TEXT)")
        writer.execute("INSERT INTO schema_migrations VALUES ('data_control', 1, '2026-11-30')")
        writer.commit()
        main_bytes = disk_bytes.read_bytes(tmp_path / "therapy-v2.db")
        wal_bytes = disk_bytes.read_bytes(tmp_path / "therapy-v2.db-wal")
        with pytest.raises(ControlFormatError, match="control format"):
            check_compatibility(tmp_path)
        assert disk_bytes.read_bytes(tmp_path / "therapy-v2.db") == main_bytes
        assert disk_bytes.read_bytes(tmp_path / "therapy-v2.db-wal") == wal_bytes
        assert writer.execute("SELECT version FROM schema_migrations WHERE component='data_control'").fetchone() == (1,)
    finally:
        writer.close()


def test_direct_journal_open_checks_its_own_root(marked: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from therapy.observability.journal import JournalStore
    monkeypatch.delenv("THERAPY_DATA_DIR")
    before = image(marked)
    with pytest.raises(RuntimeError, match="control format"):
        JournalStore(marked / "interaction-journal.sqlite3")
    assert image(marked) == before


@pytest.mark.parametrize("entry", ["lifespan", "watchdog"])
def test_outer_startup_refuses_before_any_observer_or_lock(marked: Path, monkeypatch: pytest.MonkeyPatch, entry: str) -> None:
    observed: list[bool] = []
    def observer(*args: Any, **kwargs: Any) -> NoReturn:
        observed.append(True)
        raise LauncherReached()
    before = image(marked)
    if entry == "lifespan":
        import asyncio

        from therapy.server import app as app_mod
        monkeypatch.setattr(app_mod.OfferSnapshotReader, "start", observer)
        async def run() -> None:
            async with app_mod.lifespan(app_mod.app):
                observer()
        def call() -> object:
            return asyncio.run(run())
    else:
        from scripts.watchdog import Watchdog
        watch = Watchdog(["old-executable"], "http://synthetic.invalid", 1, 1, 1, 1)
        monkeypatch.setattr(watch, "_install_signal_handlers", observer)
        call = watch.run_forever
    from therapy.control_format import ControlFormatError
    with pytest.raises(ControlFormatError):
        call()
    assert observed == []
    assert image(marked) == before


def test_legacy_format_check_waits_for_transient_writer(tmp_path: Path) -> None:
    import threading

    from therapy.control_format import check_compatibility
    db = tmp_path / "therapy-v2.db"
    with sqlite3.connect(db) as writer:
        writer.execute("CREATE TABLE ordinary(value)")
    locked, release = threading.Event(), threading.Event()
    def hold() -> None:
        with sqlite3.connect(db) as writer:
            writer.execute("BEGIN EXCLUSIVE")
            locked.set()
            release.wait(1)
            writer.rollback()
    thread = threading.Thread(target=hold)
    thread.start()
    assert locked.wait(1)
    timer = threading.Timer(0.2, release.set)
    timer.start()
    try:
        assert check_compatibility(tmp_path) == 0
    finally:
        release.set()
        thread.join()
        timer.join()


def test_closed_legacy_wal_check_creates_no_auxiliary_files(tmp_path: Path) -> None:
    from therapy.control_format import check_compatibility
    with sqlite3.connect(tmp_path / "therapy-v2.db") as writer:
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("CREATE TABLE ordinary(value)")
    writer.close()
    before = image(tmp_path)
    assert check_compatibility(tmp_path) == 0
    assert image(tmp_path) == before


@pytest.mark.parametrize("code", [sqlite3.SQLITE_BUSY,sqlite3.SQLITE_LOCKED])
def test_exhausted_legacy_lock_budget_is_temporary_unavailability_not_damage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: int) -> None:
    from therapy.control_format import ControlFormatBusy, check_compatibility
    with sqlite3.connect(tmp_path/"therapy-v2.db") as writer:
        writer.execute("CREATE TABLE ordinary(value)")
    writer.close()
    before = image(tmp_path)
    observed: list[object] = []
    def unavailable(*args: Any, **kwargs: Any) -> NoReturn:
        observed.append(kwargs["timeout"])
        failure = sqlite3.OperationalError("synthetic transient lock")
        failure.sqlite_errorcode = code
        raise failure
    monkeypatch.setattr(sqlite3,"connect",unavailable)
    with pytest.raises(ControlFormatBusy):
        check_compatibility(tmp_path)
    assert observed == [30.0]
    assert image(tmp_path) == before


@pytest.mark.parametrize("member", [False, True])
@pytest.mark.parametrize("component", ["memory", "knowledge"])
def test_future_store_versions_fence_overlap_and_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, component: str, member: bool
) -> None:
    from therapy.control_format import ControlFormatError, launch_rollback
    from therapy.memory import MemoryStore
    from therapy.server.supervision import check_read_only_compatibility

    store = MemoryStore(tmp_path / "accounts" / "member" if member else tmp_path)
    store.create_session()
    store.invalidate_connections()
    def unexpected(_command: object) -> NoReturn:
        pytest.fail("launched incompatible rollback")

    monkeypatch.setattr("subprocess.call", unexpected)
    with sqlite3.connect(store.db_path) as db:
        db.execute("PRAGMA journal_mode=WAL")
        if component == "memory":
            db.execute("PRAGMA user_version=2")
        else:
            db.execute("CREATE TABLE IF NOT EXISTS schema_migrations(component TEXT PRIMARY KEY, version INTEGER, applied_at TEXT)")
            db.execute("INSERT OR REPLACE INTO schema_migrations VALUES ('knowledge', 999, 'today')")
        db.commit()
        assert not check_read_only_compatibility(tmp_path).compatible
        with pytest.raises(ControlFormatError, match=component):
            launch_rollback(tmp_path, ["rollback"], executable_format=None)


def test_rollback_checks_extension_storage_before_launch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from therapy.control_format import ControlFormatError, launch_rollback

    def refuse(root: Path) -> None:
        assert root == tmp_path
        raise ControlFormatError("unsupported extension columns")

    def unexpected(_command: object) -> NoReturn:
        pytest.fail("launched incompatible rollback")

    monkeypatch.setattr("subprocess.call", unexpected)
    with pytest.raises(ControlFormatError, match="extension columns"):
        launch_rollback(tmp_path, ["rollback"], executable_format=None, extension_checks=(refuse,))


@pytest.mark.parametrize("member", [False, True])
@pytest.mark.parametrize("legacy", [False, True])
def test_rollback_never_assumes_launcher_support_for_a_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, member: bool, legacy: bool
) -> None:
    from therapy.control_format import ControlFormatError, launch_rollback
    from therapy.memory import MemoryStore

    directory = tmp_path / "accounts" / "guest" if member else tmp_path
    store = MemoryStore(directory)
    store.create_session()
    store.invalidate_connections()
    db = sqlite3.connect(store.db_path)
    with db:
        db.execute("CREATE TABLE IF NOT EXISTS schema_migrations(component TEXT PRIMARY KEY, version INTEGER, applied_at TEXT)")
        db.execute("INSERT OR REPLACE INTO schema_migrations VALUES ('knowledge', 10, 'today')")
    db.close()
    if legacy:
        store.db_path.rename(directory / "therapy.db")
    called: list[object] = []

    def launch(command: object) -> int:
        called.append(command)
        return 0

    monkeypatch.setattr("subprocess.call", launch)
    with pytest.raises(ControlFormatError):
        launch_rollback(tmp_path, ["unknown-target"], executable_format=0)
    for memory, knowledge, reason in (
        (1, 9, "knowledge"), (0, 10, "memory"), (True, 10, "memory"),
        (1, None, "knowledge"), (-1, 10, "memory"),
    ):
        with pytest.raises(ControlFormatError, match=reason):
            launch_rollback(
                tmp_path, ["old-target"], executable_format=0,
                target_memory_version=memory, target_knowledge_version=knowledge,
            )
    assert called == []
    assert launch_rollback(
        tmp_path, ["compatible"], executable_format=0,
        target_memory_version=1, target_knowledge_version=10,
    ) == 0
    assert called == [["compatible"]]


def test_legacy_only_future_schema_is_not_admitted(tmp_path: Path) -> None:
    from therapy.control_format import ControlFormatError, check_compatibility
    from therapy.server.supervision import check_read_only_compatibility

    with sqlite3.connect(tmp_path / "therapy.db") as db:
        db.execute("PRAGMA user_version=999")
    db.close()
    assert not check_read_only_compatibility(tmp_path).compatible
    with pytest.raises(ControlFormatError, match="memory"):
        check_compatibility(tmp_path)


@pytest.mark.parametrize("read_only", [False, True])
def test_closed_wal_rollback_preflight_never_creates_sidecars(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, read_only: bool
) -> None:
    from therapy.control_format import launch_rollback
    from therapy.memory import MemoryStore
    from therapy.observability.journal import JournalStore
    from therapy.server.supervision import check_read_only_compatibility

    store = MemoryStore(tmp_path)
    store.create_session()
    store.invalidate_connections()
    journal = tmp_path / "interaction-journal.sqlite3"
    monkeypatch.setenv("THERAPY_INTERACTION_JOURNAL", str(journal))
    JournalStore(journal).close()
    for path in (store.db_path, journal):
        db = sqlite3.connect(path)
        assert db.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
        db.close()
        assert not Path(str(path) + "-wal").exists()
    before = image(tmp_path)
    if read_only:
        tmp_path.chmod(0o500)
    try:
        assert check_read_only_compatibility(tmp_path).compatible
        assert image(tmp_path) == before
        assert launch_rollback(
            tmp_path, ["true"], executable_format=0,
            target_memory_version=1, target_knowledge_version=10,
        ) == 0
        assert image(tmp_path) == before
    finally:
        tmp_path.chmod(0o700)
