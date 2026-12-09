"""Nothing of an account outlives its erase in the interaction journal.

The journal is one per deployment; each row records the account whose words
it holds (none for the owner), and erasing an account's data purges exactly
its rows, down to the bytes on disk.
"""

from __future__ import annotations

import asyncio
import sqlite3
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from tests.utils import disk_bytes
from therapy.accounts.catalog import catalog_for
from therapy.accounts.scope import acting_for
from therapy.data import DataSovereignty
from therapy.observability.capture import (
    CaptureService,
    CaptureUnavailable,
    set_capture_service,
)
from therapy.observability.interactions import InteractionRequest, Message
from therapy.observability.journal import (
    AsyncJournalWriter,
    JournalPartialErase,
    JournalStore,
)
from therapy.observability.model import CaptureMode, InteractionOperation, Provider

pytestmark = pytest.mark.integration

OWNER_WORDS = "owner-said-pelican-7731"
MEMBER_WORDS = "member-said-walrus-4410"


@pytest.fixture
def member(data_dir: Path) -> tuple[str, Path]:
    catalog = catalog_for(data_dir)
    token, _ = catalog.create_invitation(ttl_seconds=3600)
    account = catalog.sign_in_with_provider(
        "https://issuer.test", "member", None, invitation=token
    )
    root = catalog.account_root(account)
    assert root is not None
    return account, root


@pytest.fixture
def journal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[JournalStore]:
    monkeypatch.setenv("THERAPY_AUTH", "required")
    store = JournalStore(tmp_path / "journal" / "interaction-journal.sqlite3")
    yield store
    set_capture_service(None)
    store.close()


def _capture(
    journal: JournalStore, words: str, account: tuple[str, Path] | None
) -> str:
    """Journal one model call the way the product does, as `account` or the owner."""

    async def scenario() -> str:
        own = JournalStore(journal.path)
        writer = AsyncJournalWriter(own, queue_size=8, group_commit_ms=0)
        await writer.start()
        service = CaptureService(writer, mode=CaptureMode.RUNTIME, journal=own)
        try:
            request = InteractionRequest(
                system_instructions="sys",
                messages=(Message(role="user", content=words),),
            )
            handle = await service.start_attempt(
                operation=InteractionOperation.REPLY,
                provider=Provider.ANTHROPIC,
                requested_model="m",
                request=request,
                provider_request={"messages": [words]},
            )
            return handle.record.interaction_id
        finally:
            await writer.close()
            own.close()

    if account is None:
        return asyncio.run(scenario())
    with acting_for(*account):
        return asyncio.run(scenario())


def _on_disk(journal: JournalStore) -> bytes:
    return b"".join(
        disk_bytes.files_under(
            *journal.path.parent.glob(f"{journal.path.name}*")
        ).values()
    )


def test_each_journal_row_records_whose_words_it_holds(
    journal: JournalStore, member: tuple[str, Path]
) -> None:
    owner_row = _capture(journal, OWNER_WORDS, None)
    member_row = _capture(journal, MEMBER_WORDS, member)

    assert journal.account_of(owner_row) is None
    assert journal.account_of(member_row) == member[0]


def test_erasing_an_invited_accounts_data_purges_its_journal_rows_to_the_bytes(
    journal: JournalStore, member: tuple[str, Path]
) -> None:
    owner_row = _capture(journal, OWNER_WORDS, None)
    member_row = _capture(journal, MEMBER_WORDS, member)
    set_capture_service(CaptureService(None, mode=CaptureMode.RUNTIME, journal=journal))

    with acting_for(*member):
        DataSovereignty(member[1]).delete_all()

    assert journal.load(member_row) is None
    assert journal.load(owner_row) is not None
    on_disk = _on_disk(journal)
    assert MEMBER_WORDS.encode() not in on_disk
    assert OWNER_WORDS.encode() in on_disk


def test_the_owners_delete_everything_purges_only_his_journal_rows(
    data_dir: Path, journal: JournalStore, member: tuple[str, Path]
) -> None:
    owner_row = _capture(journal, OWNER_WORDS, None)
    member_row = _capture(journal, MEMBER_WORDS, member)
    set_capture_service(CaptureService(None, mode=CaptureMode.RUNTIME, journal=journal))

    DataSovereignty(data_dir).delete_all()

    assert journal.load(owner_row) is None
    assert journal.load(member_row) is not None
    assert OWNER_WORDS.encode() not in _on_disk(journal)


def test_the_erase_names_the_account_by_its_root_not_by_who_asks(
    journal: JournalStore, member: tuple[str, Path]
) -> None:
    owner_row = _capture(journal, OWNER_WORDS, None)
    member_row = _capture(journal, MEMBER_WORDS, member)
    set_capture_service(CaptureService(None, mode=CaptureMode.RUNTIME, journal=journal))

    DataSovereignty(member[1]).delete_all()  # an operator, outside any request

    assert journal.load(member_row) is None
    assert journal.load(owner_row) is not None


def test_an_erase_without_a_running_journal_opens_the_configured_one(
    data_dir: Path, member: tuple[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    path = data_dir / "interaction-journal.sqlite3"
    monkeypatch.setenv("THERAPY_AUTH", "required")
    monkeypatch.setenv("THERAPY_INTERACTION_JOURNAL", str(path))
    journal = JournalStore(path)
    member_row = _capture(journal, MEMBER_WORDS, member)
    journal.close()

    DataSovereignty(member[1]).delete_all()

    reopened = JournalStore(path)
    try:
        assert reopened.load(member_row) is None
    finally:
        reopened.close()


def test_rows_of_a_journal_from_before_accounts_are_the_owners(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("THERAPY_AUTH", "required")
    path = tmp_path / "interaction-journal.sqlite3"
    journal = JournalStore(path)
    row = _capture(journal, OWNER_WORDS, None)
    journal.close()
    with sqlite3.connect(path) as connection:
        connection.execute("DROP INDEX interactions_account")
        connection.execute("ALTER TABLE interactions DROP COLUMN account_id")

    upgraded = JournalStore(path)
    try:
        assert upgraded.account_of(row) is None
        assert upgraded.purge_account(None) == 1
    finally:
        upgraded.close()


def _schema(path: Path) -> list[tuple[str, str]]:
    with sqlite3.connect(path) as connection:
        return sorted(
            connection.execute(
                "SELECT name, COALESCE(sql, '') FROM sqlite_master"
            ).fetchall()
        )


def test_with_accounts_off_opening_a_journal_leaves_its_schema_as_before(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("THERAPY_AUTH", raising=False)
    path = tmp_path / "interaction-journal.sqlite3"
    JournalStore(path).close()
    before = _schema(path)

    reopened = JournalStore(path)
    reopened.close()

    assert _schema(path) == before
    assert "account_id" not in str(before)
    assert "interactions_account" not in str(before)


def test_with_accounts_off_the_owners_delete_everything_leaves_the_journal_alone(
    data_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("THERAPY_AUTH", raising=False)
    journal = JournalStore(tmp_path / "journal" / "interaction-journal.sqlite3")
    try:
        owner_row = _capture(journal, OWNER_WORDS, None)
        set_capture_service(
            CaptureService(None, mode=CaptureMode.RUNTIME, journal=journal)
        )

        DataSovereignty(data_dir).delete_all()

        assert journal.load(owner_row) is not None
        assert OWNER_WORDS.encode() in _on_disk(journal)
    finally:
        set_capture_service(None)
        journal.close()


def test_an_erase_with_a_reader_holding_the_journal_reports_partial_not_success(
    journal: JournalStore, member: tuple[str, Path]
) -> None:
    _capture(journal, MEMBER_WORDS, member)
    quick = JournalStore(journal.path, busy_timeout_ms=200)
    reader = sqlite3.connect(journal.path)
    try:
        reader.execute("BEGIN")
        reader.execute("SELECT count(*) FROM interactions").fetchone()

        with pytest.raises(JournalPartialErase):
            quick.purge_account(member[0])

        reader.rollback()
        quick.purge_account(member[0])
        assert MEMBER_WORDS.encode() not in disk_bytes.read_bytes(journal.path)
        wal = journal.path.with_name(journal.path.name + "-wal")
        assert not wal.exists() or MEMBER_WORDS.encode() not in disk_bytes.read_bytes(wal)
    finally:
        reader.close()
        quick.close()


def test_an_erase_leaves_no_earlier_copy_of_the_words_in_free_pages(
    journal: JournalStore, member: tuple[str, Path]
) -> None:
    row = _capture(journal, MEMBER_WORDS * 400, member)
    with sqlite3.connect(journal.path) as earlier_edit:
        earlier_edit.execute("PRAGMA secure_delete=OFF")
        earlier_edit.execute(
            "UPDATE interactions SET canonical_request_json='{}' WHERE interaction_id=?",
            (row,),
        )
    assert MEMBER_WORDS.encode() in _on_disk(journal)

    journal.purge_account(member[0])

    assert MEMBER_WORDS.encode() not in _on_disk(journal)


def test_an_erase_of_a_guest_root_whose_catalog_is_gone_is_refused(
    data_dir: Path, journal: JournalStore, member: tuple[str, Path]
) -> None:
    owner_row = _capture(journal, OWNER_WORDS, None)
    member_row = _capture(journal, MEMBER_WORDS, member)
    set_capture_service(CaptureService(None, mode=CaptureMode.RUNTIME, journal=journal))
    for path in (data_dir / "accounts").glob("catalog.db*"):
        path.unlink()

    with pytest.raises(ValueError, match="catalog"):
        DataSovereignty(member[1]).delete_all()

    assert journal.load(owner_row) is not None
    assert journal.load(member_row) is not None


def test_an_erase_of_an_account_shaped_root_the_catalog_does_not_know_is_refused(
    data_dir: Path, journal: JournalStore, member: tuple[str, Path]
) -> None:
    owner_row = _capture(journal, OWNER_WORDS, None)
    set_capture_service(CaptureService(None, mode=CaptureMode.RUNTIME, journal=journal))
    stranger = data_dir / "accounts" / "acct_unknown"
    stranger.mkdir()

    with pytest.raises(ValueError, match="catalog"):
        DataSovereignty(stranger).delete_all()

    assert journal.load(owner_row) is not None


LATE_WORDS = "member-said-heron-5902"


def test_words_captured_for_an_account_after_its_erase_do_not_land(
    journal: JournalStore, member: tuple[str, Path]
) -> None:
    _capture(journal, MEMBER_WORDS, member)
    set_capture_service(CaptureService(None, mode=CaptureMode.RUNTIME, journal=journal))
    with acting_for(*member):
        DataSovereignty(member[1]).delete_all()

    with pytest.raises(CaptureUnavailable):
        _capture(journal, LATE_WORDS, member)

    rows = sqlite3.connect(journal.path).execute(
        "SELECT count(*) FROM interactions WHERE account_id = ?", (member[0],)
    )
    assert rows.fetchone() == (0,)
    assert LATE_WORDS.encode() not in _on_disk(journal)


def test_an_erase_of_an_invited_account_ends_its_sign_ins_first(
    data_dir: Path,
    journal: JournalStore,
    member: tuple[str, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from therapy.server import app as app_mod

    catalog = catalog_for(data_dir)
    token = catalog.issue_session(member[0], method="google")
    set_capture_service(CaptureService(None, mode=CaptureMode.RUNTIME, journal=journal))
    seen_during: list[object] = []
    erase = DataSovereignty.delete_all

    def watched(self: DataSovereignty) -> object:
        seen_during.append(catalog.resolve_session(token))
        seen_during.append(
            member[0] in [account for account, _ in catalog.member_accounts()]
        )
        return erase(self)

    monkeypatch.setattr(DataSovereignty, "delete_all", watched)

    assert catalog.suspend_account(member[0])
    assert app_mod.erase_marked_member(member[0]) is True

    assert seen_during == [None, False]
    assert catalog.resolve_session(token) is None


class _MeetsAfterLooking:
    """A connection whose ``PRAGMA table_info`` waits for the other store's."""

    def __init__(self, connection: sqlite3.Connection, meet: threading.Barrier) -> None:
        self._connection = connection
        self._meet = meet

    def execute(self, sql: str, *args: Any) -> sqlite3.Cursor:
        cursor = self._connection.execute(sql, *args)
        if sql.startswith("PRAGMA table_info"):
            try:
                self._meet.wait()
            except threading.BrokenBarrierError:
                pass
        return cursor

    def __getattr__(self, name: str) -> object:
        return getattr(self._connection, name)


def test_two_stores_adding_the_account_column_at_once_add_it_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("THERAPY_AUTH", raising=False)
    path = tmp_path / "interaction-journal.sqlite3"
    stores = [JournalStore(path, busy_timeout_ms=5000) for _ in range(2)]
    monkeypatch.setenv("THERAPY_AUTH", "required")
    meet = threading.Barrier(2, timeout=1)
    for store in stores:
        store._conn = _MeetsAfterLooking(store._conn, meet)  # pyright: ignore[reportPrivateUsage, reportAttributeAccessIssue]
    failures: list[BaseException] = []

    def purge(store: JournalStore) -> None:
        try:
            store.purge_account(None)
        except BaseException as exc:
            failures.append(exc)

    try:
        both = [threading.Thread(target=purge, args=(store,)) for store in stores]
        for thread in both:
            thread.start()
        for thread in both:
            thread.join(timeout=30)
    finally:
        for store in stores:
            store.close()

    assert failures == []
    assert [name for name, _ in _schema(path) if name == "interactions_account"] == [
        "interactions_account"
    ]
