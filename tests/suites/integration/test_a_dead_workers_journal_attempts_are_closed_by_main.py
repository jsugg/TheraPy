"""A dead worker's journal attempts are main's to close, and only those (G2, §6.7).

Workers write the shared journal directly and only main recovers it, at startup, when
every attempt is a previous process's. At T14 the others are still running, so each
attempt says who wrote it. Each test names the mutation that reds it.
"""

from __future__ import annotations

import asyncio
import sqlite3
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path

import pytest

from tests.suites.integration.test_interaction_journal import (
    _record,  # pyright: ignore[reportPrivateUsage]
)
from therapy.observability import capture
from therapy.observability.capture import (
    CaptureService,
    capture_store,
    start_capture,
)
from therapy.observability.config import ObservabilityConfig
from therapy.observability.journal import JournalStore
from therapy.observability.model import CaptureMode
from therapy.server import app as app_mod

pytestmark = [pytest.mark.integration]

_DEAD, _ALIVE = "d" * 32, "a" * 32


def _status(journal: JournalStore, interaction_id: str) -> str:
    loaded = journal.load(interaction_id)
    assert loaded is not None
    return loaded["interaction"]["status"]


@pytest.fixture
def journal_path(tmp_path: Path) -> Path:
    return tmp_path / "journal.sqlite3"


@pytest.fixture
def written(journal_path: Path) -> Iterator[tuple[JournalStore, str, str, str]]:
    """One attempt each by a worker that will die, one that lives, and main."""
    dead = JournalStore(journal_path, incarnation=_DEAD)
    alive = JournalStore(journal_path, incarnation=_ALIVE)
    main = JournalStore(journal_path)
    ids: list[str] = []
    for number, store in enumerate((dead, alive, main)):
        record = _record(f"itx-t14-{number}")
        store.start_attempt(record)
        ids.append(record.interaction_id)
    try:
        yield main, ids[0], ids[1], ids[2]
    finally:
        for store in (dead, alive, main):
            store.close()


def test_closing_a_dead_workers_attempts_leaves_every_other_process_s_running(
    written: tuple[JournalStore, str, str, str],
) -> None:
    """Mutation: `recover()` at T14 -> a live worker's reply reads incomplete -> RED."""
    main, dead_id, alive_id, main_id = written

    assert main.close_attempts_of(_DEAD) == 1

    assert _status(main, dead_id) == "incomplete"
    assert (_status(main, alive_id), _status(main, main_id)) == ("started", "started")
    loaded = main.load(dead_id)
    assert loaded is not None
    assert "worker_died" in str(loaded["interaction"]["terminal_json"])


def test_startup_recovery_still_closes_all_of_them(
    written: tuple[JournalStore, str, str, str],
) -> None:
    """Mutation: `recover` reads the new column -> main's own stay open -> RED."""
    main, dead_id, alive_id, main_id = written

    assert main.recover() == 3

    statuses = [_status(main, one) for one in (dead_id, alive_id, main_id)]
    assert statuses == ["incomplete"] * 3


def test_a_journal_from_before_workers_gains_the_column_and_keeps_its_rows(
    journal_path: Path,
) -> None:
    """Mutation: no `table_info` guard -> the insert fails on an existing journal -> RED."""
    JournalStore(journal_path).close()
    with closing(sqlite3.connect(journal_path)) as database:
        database.execute("ALTER TABLE interactions DROP COLUMN incarnation")
        database.commit()

    reopened = JournalStore(journal_path, incarnation=_DEAD)
    try:
        record = _record()
        reopened.start_attempt(record)
        assert reopened.close_attempts_of(_DEAD) == 1
    finally:
        reopened.close()


def test_main_closes_them_through_the_journal_its_capture_opened(
    written: tuple[JournalStore, str, str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mutation: capture keeps no journal for T14 to reach -> the attempt stays open -> RED."""
    main, dead_id, _alive_id, _main_id = written
    service = CaptureService(None, mode=CaptureMode.RUNTIME, journal=main)
    monkeypatch.setattr(capture, "_service", service)

    closed = app_mod._close_a_dead_workers_attempts(_DEAD)  # pyright: ignore[reportPrivateUsage]

    assert closed == 1
    assert _status(main, dead_id) == "incomplete"


def test_mains_capture_hands_t14_the_journal_it_opened(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Mutation: `start_capture` keeps it from the service -> T14 finds none -> RED."""
    monkeypatch.setenv("THERAPY_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("THERAPY_INTERACTION_BACKEND", "journal")

    async def run() -> bool:
        runtime = await start_capture(ObservabilityConfig.from_env())
        try:
            return capture_store() is runtime.store is not None
        finally:
            await runtime.close()

    assert asyncio.run(run())


def test_a_server_with_no_journal_has_no_attempts_to_close(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(capture, "_service", None)

    assert app_mod._close_a_dead_workers_attempts(_DEAD) == 0  # pyright: ignore[reportPrivateUsage]
