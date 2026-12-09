"""An erase the process died in is finished at the next start (ruling Q).

The member asked for it, and a member is never left locked out with their words
on disk. Each case kills a process of its own (SIGKILL) at one point of the
erase, then starts the app again on the same data directory.
"""

from __future__ import annotations

import asyncio
import os
import signal
import sqlite3
import subprocess
import sys
import time
from collections.abc import Generator
from contextlib import closing, contextmanager
from pathlib import Path
from typing import cast

import pytest
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient

from tests.suites.integration.test_accounts_api import (
    ISSUER,
    Accounts,
    _accounts,  # pyright: ignore[reportPrivateUsage]
    browser_with,
)
from tests.suites.integration.test_accounts_journal import (
    _capture,  # pyright: ignore[reportPrivateUsage]
)
from tests.utils.accounts_mode import accounts_required
from tests.utils.type_contracts import HttpTestClient
from therapy import data as data_mod
from therapy.accounts import erase_recovery
from therapy.accounts.catalog import (
    CATALOG_NAME,
    AccountDisabled,
    Catalog,
    NotInvited,
    catalog_for,
)
from therapy.accounts.middleware import SESSION_COOKIE
from therapy.observability import journal as journal_mod
from therapy.observability.journal import JournalStore
from therapy.server import app as app_mod

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("clean_app_singletons")]

_MARK = "erase-recovery-marker-okapi-7310"
_DELETE = {"confirmation": "DELETE EVERYTHING"}
_STAGES = (
    "proactivity",
    "research",
    "model",
    "sessions_audio",
    "journal",
    "private_files_backups",
    "vacuum",
    "wal_checkpoint",
)


@contextmanager
def _app(monkeypatch: pytest.MonkeyPatch) -> Generator[TestClient]:
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setenv("THERAPY_ENVIRONMENT", "test")
    monkeypatch.setattr(app_mod, "_start_the_worker_pool", lambda: None)
    monkeypatch.setattr(app_mod, "_prewarm_test_voice", lambda: asyncio.sleep(0))

    with TestClient(app_mod.app) as client:
        yield client


@contextmanager
def _owns_data_directory() -> Generator[None]:
    app_mod._own_the_data_dir()  # pyright: ignore[reportPrivateUsage]
    try:
        yield
    finally:
        app_mod._let_go_of_the_data_dir()  # pyright: ignore[reportPrivateUsage]


def _die() -> None:
    os.kill(os.getpid(), signal.SIGKILL)


def erase_and_die(point: str, data_dir: Path, owner_disables: bool) -> None:
    with pytest.MonkeyPatch.context() as monkeypatch, accounts_required(monkeypatch):
        client = TestClient(app_mod.app)
        accounts = _accounts(data_dir, client)
        member = (_member(data_dir), accounts.member_root)
        assert (
            accounts.member.post(
                "/api/graph/boundaries", json={"kind": "never_initiate", "value": _MARK}
            ).status_code
            == 200
        )
        journal = JournalStore(data_dir / "interaction-journal.sqlite3")
        try:
            _capture(journal, _MARK, member)
        finally:
            journal.close()
        catalog = catalog_for(data_dir)
        if point in _STAGES:
            staged = data_mod._sovereignty_stage  # pyright: ignore[reportPrivateUsage]

            @contextmanager
            def dies_there(
                operation: data_mod.SovereigntyOperation, stage: str
            ) -> Generator[object]:
                if operation == "delete" and stage == point:
                    if owner_disables:
                        catalog.disable_account(member[0])
                    _die()
                with staged(operation, stage) as span:
                    yield span

            monkeypatch.setattr(data_mod, "_sovereignty_stage", dies_there)
        elif point == "after_the_data":

            def dies_forgetting(root: Path) -> None:
                del root
                _die()

            monkeypatch.setattr(app_mod, "forget_root", dies_forgetting)
        else:
            assert point == "after_the_root"

            def dies_removing(self: Catalog, account: str) -> None:
                del self, account
                _die()

            monkeypatch.setattr(Catalog, "forget_account", dies_removing)
        assert catalog.suspend_account(member[0])
        app_mod.erase_marked_member(member[0])
    raise AssertionError("the erase returned before the named point")


def _member(data_dir: Path) -> str:
    [member] = [row.id for row in catalog_for(data_dir).accounts() if not row.owner]
    return member


def _owner(data_dir: Path) -> str:
    [owner] = [row.id for row in catalog_for(data_dir).accounts() if row.owner]
    return owner


def _killed_at(point: str, data_dir: Path, *, owner_disables: bool = False) -> str:
    env = {**os.environ, "THERAPY_DATA_DIR": str(data_dir)}
    env.pop("THERAPY_AUTH", None)
    run = subprocess.run(  # noqa: S603
        [
            sys.executable,
            "-c",
            "import sys; from pathlib import Path; "
            "from tests.suites.integration.test_accounts_erase_recovery import erase_and_die; "
            "erase_and_die(sys.argv[1], Path(sys.argv[2]), sys.argv[3] == 'True')",
            point,
            str(data_dir),
            str(owner_disables),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert run.returncode == -signal.SIGKILL, run.stdout[-3000:] + run.stderr[-3000:]
    member = _member(data_dir)
    return member


def _erase_mark(data_dir: Path, account: str) -> bool | None:
    """Whether the account is off for an erase; ``None`` once it is gone."""
    connection = sqlite3.connect(data_dir / "accounts" / CATALOG_NAME)
    try:
        row = connection.execute(
            "SELECT erase_pending_at IS NOT NULL FROM accounts WHERE id = ?",
            (account,),
        ).fetchone()
    finally:
        connection.close()
    return None if row is None else bool(row[0])


def _recovered(data_dir: Path, account: str) -> None:
    deadline = time.monotonic() + 20
    while _erase_mark(data_dir, account) and time.monotonic() < deadline:
        time.sleep(0.1)
    assert not _erase_mark(data_dir, account)


def _marker_files(data_dir: Path) -> str:
    """Files holding the marker, as another process reads them."""
    return subprocess.run(  # noqa: S603
        ["grep", "-rlaF", _MARK, str(data_dir)],  # noqa: S607
        capture_output=True,
        text=True,
        check=False,
    ).stdout


def _assert_gone(data_dir: Path, account: str) -> None:
    assert _erase_mark(data_dir, account) is None
    assert not (data_dir / "accounts" / account).exists()
    with pytest.raises(NotInvited):
        catalog_for(data_dir).sign_in_with_provider(
            ISSUER, "member", None, invitation=None
        )
    assert _marker_files(data_dir) == ""


def _assert_interrupted(data_dir: Path, member: str, accounts: Accounts) -> None:
    assert _erase_mark(data_dir, member) is True
    assert accounts.member.get("/api/auth/me").status_code == 401
    with pytest.raises(AccountDisabled):
        catalog_for(data_dir).sign_in_with_provider(
            ISSUER, "member", None, invitation=None
        )
    listed = accounts.owner.get("/api/auth/accounts")
    assert listed.status_code == 200
    [row] = [row for row in listed.json()["accounts"] if row["id"] == member]
    assert row["disabled"] is True
    assert row["erase"] == "interrupted"


@pytest.mark.parametrize("point", [*_STAGES, "after_the_data", "after_the_root"])
def test_an_erase_killed_part_way_is_finished_at_the_next_start(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch, point: str
) -> None:
    member = _killed_at(point, data_dir)

    assert _erase_mark(data_dir, member) is True
    with accounts_required(monkeypatch), _app(monkeypatch):
        _recovered(data_dir, member)

        _assert_gone(data_dir, member)


def test_startup_finishes_an_erase_even_if_the_owner_disabled_the_member_before_the_crash(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    member = _killed_at("journal", data_dir, owner_disables=True)

    with accounts_required(monkeypatch), _app(monkeypatch):
        _recovered(data_dir, member)

        _assert_gone(data_dir, member)


def test_an_erase_the_next_start_cannot_finish_can_be_retried_by_the_owner(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    member = _killed_at("journal", data_dir)
    monkeypatch.setattr(data_mod, "_ERASE_CHECKPOINT_TRIES", 2)
    monkeypatch.setattr(data_mod, "_ERASE_CHECKPOINT_WAIT_MS", 50)
    monkeypatch.setattr(journal_mod, "_ERASE_CHECKPOINT_TRIES", 2)
    reader = sqlite3.connect(data_dir / "interaction-journal.sqlite3")
    reader.execute("BEGIN")
    reader.execute("SELECT count(*) FROM interactions").fetchone()

    with accounts_required(monkeypatch), _owns_data_directory():
        asyncio.run(app_mod._finish_interrupted_erases())  # pyright: ignore[reportPrivateUsage]
        catalog = catalog_for(data_dir)
        owner = browser_with(
            catalog.issue_session(_owner(data_dir), method="test"),
            TestClient(app_mod.app),
        )
        [listed] = [
            row
            for row in owner.get("/api/auth/accounts").json()["accounts"]
            if row["id"] == member
        ]
        assert listed["disabled"] is True
        assert listed["erase"] == "interrupted"
        assert _erase_mark(data_dir, member) is True
        with pytest.raises(AccountDisabled):
            catalog.sign_in_with_provider(ISSUER, "member", None, invitation=None)
        reader.rollback()
        reader.close()

        retried = owner.request("DELETE", f"/api/auth/accounts/{member}", json=_DELETE)

        assert retried.status_code == 200, retried.text
        _assert_gone(data_dir, member)


def test_another_accounts_live_call_does_not_prevent_erase_recovery(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    member = _killed_at("journal", data_dir)

    monkeypatch.setattr(app_mod, "_voice_is_in_use", lambda: True)
    monkeypatch.setattr(app_mod, "_ERASE_RECOVERY_DEADLINE_S", 8.0)
    with accounts_required(monkeypatch), _owns_data_directory():
        asyncio.run(app_mod._finish_interrupted_erases())  # pyright: ignore[reportPrivateUsage]

    _assert_gone(data_dir, member)


def test_a_stalled_startup_erase_has_a_deadline_and_does_not_freeze_other_accounts(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    member = _killed_at("journal", data_dir)
    monkeypatch.setattr(app_mod, "_ERASE_RECOVERY_DEADLINE_S", 2.0)
    journal_path = data_dir / "interaction-journal.sqlite3"

    async def recover_while_the_owner_uses_the_app() -> tuple[int, int, float]:
        start = time.monotonic()
        recovering = asyncio.create_task(
            app_mod._finish_interrupted_erases()  # pyright: ignore[reportPrivateUsage]
        )
        await asyncio.sleep(0.25)
        token = catalog_for(data_dir).issue_session(_owner(data_dir), method="test")
        async with AsyncClient(
            transport=ASGITransport(app=app_mod.app),
            base_url="https://testserver",
            headers={"cookie": f"{SESSION_COOKIE}={token}"},
        ) as owner:
            response = await owner.post(
                "/api/sessions/missing/voice-retry",
                json={"turn_id": "missing", "revision": 1},
            )
            concurrent_removal = await owner.request(
                "DELETE", f"/api/auth/accounts/{member}", json=_DELETE
            )
        await recovering
        return (
            response.status_code,
            concurrent_removal.status_code,
            time.monotonic() - start,
        )

    with (
        accounts_required(monkeypatch),
        _owns_data_directory(),
        closing(sqlite3.connect(journal_path)) as writer,
    ):
        writer.execute("BEGIN IMMEDIATE")
        status, removal, elapsed = asyncio.run(recover_while_the_owner_uses_the_app())

    [row] = [row for row in catalog_for(data_dir).accounts() if row.id == member]
    assert (status, removal, elapsed < 4, row.disabled, row.erase_interrupted) == (
        404,
        409,
        True,
        True,
        True,
    )


def test_a_failed_recovery_result_remains_visible_and_is_retryable(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording = Catalog.forget_account
    attempts: list[bool] = []

    def fails_once(self: Catalog, account_id: str) -> None:
        [row] = [row for row in self.accounts() if row.id == account_id]
        attempts.append(row.erase_interrupted)
        if len(attempts) == 1:
            raise sqlite3.OperationalError("database is locked")
        recording(self, account_id)

    async def erase(account_id: str, *args: object) -> bool:
        return await asyncio.to_thread(app_mod.erase_marked_member, account_id)

    monkeypatch.setattr(Catalog, "forget_account", fails_once)
    monkeypatch.setattr(erase_recovery, "recover_erase", erase)
    with accounts_required(monkeypatch), _owns_data_directory():
        accounts = _accounts(data_dir, TestClient(app_mod.app))
        member = _member(data_dir)
        assert catalog_for(data_dir).suspend_account(member)
        asyncio.run(app_mod._finish_interrupted_erases())  # pyright: ignore[reportPrivateUsage]
        assert attempts == [True]
        _assert_interrupted(data_dir, member, accounts)
        retried = accounts.owner.request(
            "DELETE", f"/api/auth/accounts/{member}", json=_DELETE
        )
        assert retried.status_code == 200, retried.text
        assert attempts == [True, True]
        _assert_gone(data_dir, member)


def test_recovery_waits_for_an_ownership_lock_and_reports_it_to_the_owner(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from therapy.voice.workers.boot_record import ownership_lock

    member = _killed_at("journal", data_dir)
    lock = ownership_lock(data_dir / "voice-workers.json")
    lock.mkdir()
    calls: list[tuple[int, ...]] = []
    actual = erase_recovery.recover_erase

    async def observe(account: str, timeout: float, fds: tuple[int, ...]) -> bool:
        calls.append(fds)
        return await actual(account, timeout, fds)

    monkeypatch.setattr(erase_recovery, "recover_erase", observe)
    with accounts_required(monkeypatch), _app(monkeypatch) as client:
        catalog = catalog_for(data_dir)
        owner = browser_with(
            catalog.issue_session(_owner(data_dir), method="test"), client
        )
        deadline = time.monotonic() + 3
        status: dict[str, object] = {}
        while time.monotonic() < deadline:
            status = owner.get("/api/auth/accounts").json()
            if status.get("erase_recovery") == "waiting_for_ownership" or calls:
                break
            time.sleep(0.05)
        assert calls == []
        assert status["erase_recovery"] == "waiting_for_ownership"
        rows = cast(list[dict[str, object]], status["accounts"])
        [row] = [row for row in rows if row["id"] == member]
        assert row["erase"] == "interrupted"
        lock.rmdir()
        _recovered(data_dir, member)
        _assert_gone(data_dir, member)
        assert len(calls) == 1
        assert calls[0]


def test_recovery_starts_the_next_member_while_a_foreground_removal_is_pending(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = _killed_at("journal", data_dir)
    catalog = catalog_for(data_dir)
    invite, _ = catalog.create_invitation(ttl_seconds=60)
    second = catalog.sign_in_with_provider(ISSUER, "second", None, invitation=invite)
    assert catalog.suspend_account(second)
    started: list[str] = []

    async def observe(account: str, timeout: float, fds: tuple[int, ...]) -> bool:
        del timeout, fds
        started.append(account)
        catalog.forget_account(account)
        return True

    async def exercise() -> None:
        running = asyncio.get_running_loop().create_future()
        operations = app_mod._member_erase_operations  # pyright: ignore[reportPrivateUsage]
        operations[first] = running
        task = asyncio.create_task(app_mod._finish_interrupted_erases())  # pyright: ignore[reportPrivateUsage]
        try:
            deadline = time.monotonic() + 1
            while not started and time.monotonic() < deadline:
                await asyncio.sleep(0.02)
            assert started == [second]
        finally:
            operations.pop(first)
            running.set_result(None)
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    monkeypatch.setattr(erase_recovery, "recover_erase", observe)
    with accounts_required(monkeypatch), _owns_data_directory():
        asyncio.run(exercise())


def test_a_foreground_removal_has_the_same_deadline_as_recovery(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(app_mod, "_ERASE_RECOVERY_DEADLINE_S", 2.0)
    with accounts_required(monkeypatch), _app(monkeypatch) as client:
        accounts = _accounts(data_dir, client)
        member = _member(data_dir)
        journal = JournalStore(data_dir / "interaction-journal.sqlite3")
        journal.close()
        with closing(
            sqlite3.connect(data_dir / "interaction-journal.sqlite3")
        ) as writer:
            writer.execute("BEGIN IMMEDIATE")
            start = time.monotonic()
            result = accounts.owner.request(
                "DELETE", f"/api/auth/accounts/{member}", json=_DELETE
            )
            elapsed = time.monotonic() - start
        assert result.status_code == 503, result.text
        assert result.json()["erase"] == "partial"
        assert elapsed < 4
        _assert_interrupted(data_dir, member, accounts)


def test_a_failed_automatic_retry_keeps_the_member_suspended_and_visible(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    journal_path = data_dir / "interaction-journal.sqlite3"

    async def reached_journal(account: str, *args: object) -> bool:
        journal = JournalStore(journal_path)
        try:
            journal.purge_account(account)
        finally:
            journal.close()
        return False

    monkeypatch.setattr(erase_recovery, "recover_erase", reached_journal)
    with accounts_required(monkeypatch), _owns_data_directory():
        accounts = _accounts(data_dir, TestClient(app_mod.app))
        member = _member(data_dir)
        assert catalog_for(data_dir).suspend_account(member)
        asyncio.run(app_mod._finish_interrupted_erases())  # pyright: ignore[reportPrivateUsage]
        _assert_interrupted(data_dir, member, accounts)


def test_a_failed_manual_retry_keeps_the_member_suspended_and_visible(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def unfinished(*args: object) -> bool:
        return False

    monkeypatch.setattr(erase_recovery, "recover_erase", unfinished)
    with accounts_required(monkeypatch), _owns_data_directory():
        accounts = _accounts(data_dir, TestClient(app_mod.app))
        member = _member(data_dir)
        catalog = catalog_for(data_dir)
        assert catalog.suspend_account(member)
        catalog.mark_erase_interrupted(member)
        response = accounts.owner.request(
            "DELETE", f"/api/auth/accounts/{member}", json=_DELETE
        )
        assert response.status_code == 503
        assert response.json()["erase"] == "partial"
        _assert_interrupted(data_dir, member, accounts)


def test_an_owners_removal_lookup_error_has_a_reason(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unavailable(self: Catalog, account: str) -> Path | None:
        raise sqlite3.OperationalError("database is locked")

    with accounts_required(monkeypatch):
        client = TestClient(app_mod.app, raise_server_exceptions=False)
        accounts = _accounts(data_dir, client)
        account_id = _member(data_dir)
        token = catalog_for(data_dir).issue_session(_owner(data_dir), method="test")
        owner = cast(
            HttpTestClient,
            TestClient(
                app_mod.app,
                base_url="https://testserver",
                raise_server_exceptions=False,
                headers={"cookie": f"{SESSION_COOKIE}={token}"},
            ),
        )
        monkeypatch.setattr(Catalog, "account_root", unavailable)
        result = owner.request(
            "DELETE", f"/api/auth/accounts/{account_id}", json=_DELETE
        )
        assert result.status_code == 503, result.text
        assert "look up" in result.json()["detail"]
        assert accounts.member.get("/api/auth/me").status_code == 200
