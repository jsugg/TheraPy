"""Download, restore and delete my data, per account, behind a recent sign-in or unlock.

Each account reaches only its own data root. These routes hand over or destroy
everything, so they need a sign-in or an unlock from the last ten minutes, not
only a long-lived sign-in. Both roles can wipe their data and keep their account.
Guests can also remove their own account completely.
"""

from __future__ import annotations

import asyncio
import json
import os
import sqlite3
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from httpx import Response

from tests.suites.integration import test_accounts_api, test_accounts_unlock
from tests.suites.integration.test_accounts_api import (
    ISSUER,
    OWNER_MARK,
    Accounts,
    browser_with,
    seed_owner,
)
from tests.suites.integration.test_accounts_journal import (
    MEMBER_WORDS,
    _capture,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.integration.test_accounts_unlock import Clock
from tests.utils.disk_bytes import files_under
from tests.utils.type_contracts import HttpTestClient
from therapy import data as data_mod
from therapy.accounts import erase_recovery
from therapy.accounts.catalog import AccountDisabled, NotInvited, catalog_for
from therapy.accounts.middleware import SESSION_COOKIE
from therapy.database import DATABASE_NAME
from therapy.knowledge.user_model import UserModel
from therapy.memory import MemoryStore
from therapy.observability import journal as journal_mod
from therapy.observability.capture import CaptureService, set_capture_service
from therapy.observability.journal import JournalStore
from therapy.observability.model import CaptureMode

pytestmark = pytest.mark.integration

accounts = test_accounts_api.accounts
clock = test_accounts_unlock.clock

_DELETE = {"confirmation": "DELETE EVERYTHING"}
_DELETE_ACCOUNT = {"confirmation": "DELETE MY ACCOUNT"}
_ACCOUNT_PATH = "/api/auth/account"


@pytest.fixture
def client(data_dir: Path, clean_app_singletons: None) -> Iterator[TestClient]:
    from therapy.server import app as app_mod

    app_mod._own_the_data_dir()  # pyright: ignore[reportPrivateUsage]
    try:
        yield TestClient(app_mod.app)
    finally:
        app_mod._let_go_of_the_data_dir()  # pyright: ignore[reportPrivateUsage]


@pytest.fixture(autouse=True)
def erase_child_in_process(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let the data-stage fault injections reach the code run by the child."""
    from therapy.server import app as app_mod

    async def run(
        account_id: str, timeout: float, ownership_fds: tuple[int, ...]
    ) -> bool:
        del timeout, ownership_fds
        return await asyncio.to_thread(app_mod.erase_marked_member, account_id)

    monkeypatch.setattr(erase_recovery, "recover_erase", run)


def _boundary(browser: HttpTestClient, value: str) -> None:
    response = browser.post(
        "/api/graph/boundaries", json={"kind": "never_initiate", "value": value}
    )
    assert response.status_code == 200, response.text


def _member_id(data_dir: Path) -> str:
    [member] = [row.id for row in catalog_for(data_dir).accounts() if not row.owner]
    return member


def _owner_id(data_dir: Path) -> str:
    [owner] = [row.id for row in catalog_for(data_dir).accounts() if row.owner]
    return owner


def test_a_member_downloads_their_own_data_and_nothing_of_the_owners(
    data_dir: Path, accounts: Accounts
) -> None:
    seed_owner(data_dir)
    _boundary(accounts.member, "member topic")

    mine = accounts.member.get("/api/data/export")
    owners = accounts.owner.get("/api/data/export")

    assert mine.status_code == 200, mine.text
    assert "member topic" in mine.text
    assert OWNER_MARK not in mine.text
    assert owners.status_code == 200, owners.text
    assert OWNER_MARK in owners.text
    assert "member topic" not in owners.text


def test_a_member_restores_their_snapshot_into_their_own_root(
    accounts: Accounts,
) -> None:
    member = accounts.member
    _boundary(member, "kept topic")
    snapshot = member.get("/api/data/export").content
    _boundary(member, "dropped topic")

    restored = member.post(
        "/api/data/restore",
        files={"file": ("therapy-export.json", snapshot, "application/json")},
    )

    assert restored.status_code == 200, restored.text
    boundaries = member.get("/api/graph/boundaries").text
    assert "kept topic" in boundaries
    assert "dropped topic" not in boundaries
    assert "kept topic" not in accounts.owner.get("/api/graph/boundaries").text


@pytest.mark.parametrize(
    ("method", "path", "body"),
    [
        ("GET", "/api/data/export", None),
        ("POST", "/api/data/restore", None),
        ("DELETE", "/api/data", _DELETE),
        ("DELETE", _ACCOUNT_PATH, _DELETE_ACCOUNT),
    ],
)
def test_my_data_needs_a_sign_in_or_unlock_from_the_last_ten_minutes(
    data_dir: Path,
    accounts: Accounts,
    clock: Clock,
    method: str,
    path: str,
    body: dict[str, str] | None,
) -> None:
    clock.now += 601

    for browser in (accounts.member, accounts.owner):
        response = browser.request(method, path, json=body)
        assert response.status_code == 403, (method, path, response.text)
        assert response.json() == {"detail": "unlock_required"}
        assert browser.get("/api/auth/me").json()["recently_unlocked"] is False
    assert accounts.member.get("/api/sessions").status_code == 200

    fresh = browser_with(
        catalog_for(data_dir).issue_session(_member_id(data_dir), method="test"),
        accounts.member,
    )
    assert fresh.get("/api/data/export").status_code == 200


def test_an_unlock_with_the_pin_makes_my_data_reachable_again(
    accounts: Accounts, clock: Clock
) -> None:
    member = accounts.member
    assert member.put("/api/auth/pin", json={"pin": "2468"}).status_code == 200
    for _ in range(4):
        clock.now += 200
        used = member.post("/api/auth/presence", json={"visible": True, "active": True})
        assert used.json()["locked"] is False
        assert member.get("/api/sessions").status_code == 200

    assert member.get("/api/data/export").status_code == 403
    assert member.post("/api/auth/unlock/pin", json={"pin": "2468"}).status_code == 200
    assert member.get("/api/auth/me").json()["recently_unlocked"] is True
    assert member.get("/api/data/export").status_code == 200


def _assert_member_gone(data_dir: Path, accounts: Accounts) -> None:
    catalog = catalog_for(data_dir)
    assert not accounts.member_root.exists()
    assert [row.owner for row in catalog.accounts()] == [True]
    assert catalog.member_accounts() == []
    assert accounts.member.get("/api/sessions").status_code == 401
    with pytest.raises(NotInvited):
        catalog.sign_in_with_provider(ISSUER, "member", None, invitation=None)
    assert "owner topic" in accounts.owner.get("/api/graph/boundaries").text


def test_a_member_who_deletes_their_account_leaves_nothing_behind(
    data_dir: Path, accounts: Accounts
) -> None:
    _boundary(accounts.member, "member topic")
    _boundary(accounts.owner, "owner topic")

    response = accounts.member.request("DELETE", _ACCOUNT_PATH, json=_DELETE_ACCOUNT)

    assert response.status_code == 200, response.text
    assert response.json() == {"deleted": True}
    assert response.headers["set-cookie"].startswith(f'{SESSION_COOKIE}="";')
    _assert_member_gone(data_dir, accounts)


def test_guest_data_wipe_keeps_the_session_and_erases_only_the_callers_data(
    data_dir: Path, accounts: Accounts, held: Callable[[Path], sqlite3.Connection]
) -> None:
    catalog = catalog_for(data_dir)
    member = _member_id(data_dir)
    invite, _ = catalog.create_invitation(ttl_seconds=3600)
    sibling = catalog.sign_in_with_provider(ISSUER, "sibling", None, invitation=invite)
    sibling_root = catalog.account_root(sibling)
    assert sibling_root is not None
    sibling_browser = browser_with(
        catalog.issue_session(sibling, method="test"), accounts.member
    )

    def seed(
        browser: HttpTestClient, root: Path, words: str, account: str | None
    ) -> tuple[str, str]:
        store = MemoryStore(root)
        session = store.create_session()
        turn = store.add_turn(session, "user", "voice", "en", words, audio=b"\x00\x00\x01\x00")
        assert turn is not None
        audio = f"/api/sessions/{session}/turns/{turn}/audio"
        assert browser.get(audio).content.startswith(b"RIFF")
        assert browser.put(
            "/api/preferences/conversation-style", json={"style": "short_clear"}
        ).status_code == 200
        _boundary(browser, words)
        assert UserModel(root).add_user_statement("identity_fact", words) is not None
        assert words in browser.get("/api/graph").text
        row = _capture(_journal(), words, (account, root) if account else None)
        return audio, row

    owner_audio, owner_row = seed(accounts.owner, data_dir, OWNER_MARK, None)
    guest_audio, guest_row = seed(accounts.member, accounts.member_root, MEMBER_WORDS, member)
    sibling_words = "sibling-said-raven-4712"
    sibling_audio, sibling_row = seed(sibling_browser, sibling_root, sibling_words, sibling)
    before = accounts.member.get("/api/auth/me").json()
    catalog_before = catalog.accounts()

    response = accounts.member.request("DELETE", "/api/data", json=_DELETE)

    assert response.status_code == 200, response.text
    still_signed_in = accounts.member.get("/api/auth/me")
    assert still_signed_in.status_code == 200, still_signed_in.text
    assert still_signed_in.json() == before
    assert response.json() == {"deleted": True}
    assert "set-cookie" not in response.headers
    assert accounts.member.get("/api/sessions").json()["sessions"] == []
    assert accounts.member.get(guest_audio).status_code == 404
    assert not (accounts.member_root / "audio").exists()
    with sqlite3.connect(accounts.member_root / DATABASE_NAME) as connection:
        assert connection.execute("SELECT count(*) FROM turns").fetchone() == (0,)
    assert accounts.member.get("/api/preferences").json()["conversation_style"] == "standard"
    assert accounts.member.get("/api/graph").json()["nodes"] == []
    assert MEMBER_WORDS not in accounts.member.get("/api/graph/boundaries").text
    assert _journal().load(guest_row) is None
    assert MEMBER_WORDS.encode() not in _bytes_under(
        accounts.member_root, _journal_path().parent
    )
    assert catalog.accounts() == catalog_before
    for browser, audio, row, words in (
        (accounts.owner, owner_audio, owner_row, OWNER_MARK),
        (sibling_browser, sibling_audio, sibling_row, sibling_words),
    ):
        assert browser.get("/api/auth/me").status_code == 200
        assert browser.get(audio).content.startswith(b"RIFF")
        assert browser.get("/api/preferences").json()["conversation_style"] == "short_clear"
        assert words in browser.get("/api/graph").text
        assert words in browser.get("/api/graph/boundaries").text
        assert _journal().load(row) is not None
    _boundary(accounts.member, "new topic")
    session = MemoryStore(accounts.member_root).create_session()
    assert accounts.member.get(f"/api/sessions/{session}").status_code == 200


def test_guest_data_wipe_can_be_retried_after_a_partial_journal_erase(
    data_dir: Path, accounts: Accounts, held: Callable[[Path], sqlite3.Connection]
) -> None:
    member = (_member_id(data_dir), accounts.member_root)
    row = _capture(_journal(), MEMBER_WORDS, member)
    reader = held(_journal_path())

    partial = accounts.member.request("DELETE", "/api/data", json=_DELETE)

    assert partial.status_code == 503, partial.text
    assert partial.json() == _PARTIAL
    assert accounts.member.get("/api/auth/me").status_code == 200
    reader.rollback()
    retry = accounts.member.request("DELETE", "/api/data", json=_DELETE)
    assert retry.status_code == 200, retry.text
    assert _journal().load(row) is None
    assert MEMBER_WORDS.encode() not in _bytes_under(_journal_path().parent)


def test_the_owner_cannot_delete_their_account(accounts: Accounts) -> None:
    response = accounts.owner.request("DELETE", _ACCOUNT_PATH, json=_DELETE_ACCOUNT)

    assert response.status_code == 409, response.text
    assert response.json() == {"detail": "The owner's account cannot be removed"}
    assert accounts.owner.get("/api/auth/me").status_code == 200


def test_account_deletion_requires_its_own_confirmation(accounts: Accounts) -> None:
    response = accounts.member.request("DELETE", _ACCOUNT_PATH, json=_DELETE)

    assert response.status_code == 422, response.text
    assert accounts.member.get("/api/auth/me").status_code == 200


def test_account_deletion_refuses_cross_origin_requests(accounts: Accounts) -> None:
    response = accounts.member.request(
        "DELETE", _ACCOUNT_PATH, json=_DELETE_ACCOUNT, headers={"Sec-Fetch-Site": "cross-site"}
    )

    assert response.status_code == 403, response.text
    assert accounts.member.get("/api/auth/me").status_code == 200


def test_the_owner_removes_a_member_completely(
    data_dir: Path, accounts: Accounts
) -> None:
    _boundary(accounts.member, "member topic")
    _boundary(accounts.owner, "owner topic")
    member = _member_id(data_dir)

    response = accounts.owner.request(
        "DELETE", f"/api/auth/accounts/{member}", json=_DELETE
    )

    assert response.status_code == 200, response.text
    assert response.json() == {"removed": member}
    _assert_member_gone(data_dir, accounts)


def test_removing_a_member_needs_a_sign_in_or_unlock_from_the_last_ten_minutes(
    data_dir: Path, accounts: Accounts, clock: Clock
) -> None:
    member = _member_id(data_dir)
    clock.now += 601

    stale = accounts.owner.request(
        "DELETE", f"/api/auth/accounts/{member}", json=_DELETE
    )

    assert stale.status_code == 403, stale.text
    assert stale.json() == {"detail": "unlock_required"}
    assert accounts.member.get("/api/sessions").status_code == 200
    fresh = browser_with(
        catalog_for(data_dir).issue_session(_owner_id(data_dir), method="test"),
        accounts.owner,
    )
    removed = fresh.request("DELETE", f"/api/auth/accounts/{member}", json=_DELETE)
    assert removed.status_code == 200, removed.text


def test_a_switched_off_member_can_still_be_removed(
    data_dir: Path, accounts: Accounts
) -> None:
    _boundary(accounts.owner, "owner topic")
    member = _member_id(data_dir)
    assert (
        accounts.owner.post(f"/api/auth/accounts/{member}/disable").status_code == 200
    )

    response = accounts.owner.request(
        "DELETE", f"/api/auth/accounts/{member}", json=_DELETE
    )

    assert response.status_code == 200, response.text
    _assert_member_gone(data_dir, accounts)


def test_the_owner_cannot_remove_his_own_account_or_an_unknown_one(
    data_dir: Path, accounts: Accounts
) -> None:
    owner = accounts.owner

    mine = owner.request(
        "DELETE", f"/api/auth/accounts/{_owner_id(data_dir)}", json=_DELETE
    )
    unknown = owner.request("DELETE", "/api/auth/accounts/acct_unknown", json=_DELETE)

    assert mine.status_code == 409, mine.text
    assert unknown.status_code == 404, unknown.text
    assert owner.get("/api/sessions").status_code == 200


def test_the_owners_delete_everything_keeps_his_account_and_the_members_data(
    data_dir: Path, accounts: Accounts
) -> None:
    seed_owner(data_dir)
    _boundary(accounts.member, "member topic")

    response = accounts.owner.request("DELETE", "/api/data", json=_DELETE)

    assert response.status_code == 200, response.text
    assert response.json() == {"deleted": True}
    assert "set-cookie" not in response.headers
    assert accounts.owner.get("/api/sessions").json()["sessions"] == []
    assert accounts.owner.get("/api/auth/me").status_code == 200
    assert "member topic" in accounts.member.get("/api/graph/boundaries").text


def test_while_accounts_are_off_no_account_can_be_removed(
    client: HttpTestClient,
) -> None:
    response = client.request("DELETE", "/api/auth/accounts/x", json=_DELETE)

    assert response.status_code == 405


def _archive(browser: HttpTestClient) -> dict[str, object]:
    response = browser.get("/api/data/export")
    assert response.status_code == 200, response.text
    return response.json()


def _restore(browser: HttpTestClient, archive: dict[str, object]) -> Response:
    return browser.post(
        "/api/data/restore",
        files={
            "file": ("therapy-export.json", json.dumps(archive), "application/json")
        },
    )


def _held_data(browser: HttpTestClient) -> dict[str, object]:
    archive = _archive(browser)
    archive.pop("exported_at")
    return archive


def _second_member(data_dir: Path, client: HttpTestClient) -> HttpTestClient:
    catalog = catalog_for(data_dir)
    invite, _ = catalog.create_invitation(ttl_seconds=3600)
    account = catalog.sign_in_with_provider(ISSUER, "second", None, invitation=invite)
    return browser_with(catalog.issue_session(account, method="test"), client)


_FOREIGN = "This archive belongs to another account; nothing was restored."


def test_an_export_names_the_account_it_came_from(
    data_dir: Path, accounts: Accounts
) -> None:
    assert _archive(accounts.member)["account"] == _member_id(data_dir)
    assert _archive(accounts.owner)["account"] == "owner"


@pytest.mark.parametrize(
    "pair", ["owner_to_member", "member_to_owner", "member_to_member"]
)
def test_a_restore_refuses_another_accounts_archive_and_writes_nothing(
    pair: str, data_dir: Path, client: HttpTestClient, accounts: Accounts
) -> None:
    seed_owner(data_dir)
    _boundary(accounts.member, "member topic")
    second = _second_member(data_dir, client)
    _boundary(second, "second topic")
    source, target = {
        "owner_to_member": (accounts.owner, accounts.member),
        "member_to_owner": (accounts.member, accounts.owner),
        "member_to_member": (accounts.member, second),
    }[pair]
    before = _held_data(target)

    refused = _restore(target, _archive(source))

    assert refused.status_code == 422, refused.text
    assert refused.json() == {"detail": _FOREIGN}
    assert _held_data(target) == before


def test_an_unstamped_archive_restores_into_the_owners_account_only(
    data_dir: Path, accounts: Accounts
) -> None:
    seed_owner(data_dir)
    _boundary(accounts.member, "member topic")
    unstamped = _archive(accounts.owner)
    del unstamped["account"]
    _boundary(accounts.owner, "dropped topic")
    member_before = _held_data(accounts.member)

    refused = _restore(accounts.member, unstamped)
    restored = _restore(accounts.owner, unstamped)

    assert refused.status_code == 422, refused.text
    assert refused.json() == {"detail": _FOREIGN}
    assert _held_data(accounts.member) == member_before
    assert restored.status_code == 200, restored.text
    assert "dropped topic" not in accounts.owner.get("/api/graph/boundaries").text


def test_while_accounts_are_off_an_export_names_no_account(
    client: HttpTestClient,
) -> None:
    response = client.get("/api/data/export")

    assert response.status_code == 200, response.text
    assert "account" not in response.json()


@pytest.mark.parametrize("stamp", ["acct_0123456789abcdef", None, "owner", 7])
def test_while_accounts_are_off_a_restore_ignores_the_stamp(
    stamp: object, client: HttpTestClient
) -> None:
    _boundary(client, "kept topic")
    archive = _archive(client)
    archive["account"] = stamp
    _boundary(client, "dropped topic")

    response = _restore(client, archive)

    assert response.status_code == 200, response.text
    boundaries = client.get("/api/graph/boundaries").text
    assert "kept topic" in boundaries
    assert "dropped topic" not in boundaries


_PARTIAL = {
    "detail": "The erase is partial: some erased words may still be on disk. Try again.",
    "erase": "partial",
}


@pytest.fixture
def held(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[Callable[[Path], sqlite3.Connection]]:
    """Open a reader on a database and hold a read transaction on it."""
    monkeypatch.setattr(data_mod, "_ERASE_CHECKPOINT_TRIES", 2)
    monkeypatch.setattr(data_mod, "_ERASE_CHECKPOINT_WAIT_MS", 50)
    monkeypatch.setattr(journal_mod, "_ERASE_CHECKPOINT_TRIES", 2)
    journal = JournalStore(
        tmp_path / "journal" / "interaction-journal.sqlite3", busy_timeout_ms=50
    )
    set_capture_service(CaptureService(None, mode=CaptureMode.RUNTIME, journal=journal))
    readers: list[sqlite3.Connection] = []

    def hold(path: Path) -> sqlite3.Connection:
        reader = sqlite3.connect(path)
        reader.execute("BEGIN")
        reader.execute("SELECT count(*) FROM sqlite_master").fetchone()
        readers.append(reader)
        return reader

    yield hold
    for reader in readers:
        reader.close()
    set_capture_service(None)
    journal.close()


def _journal() -> JournalStore:
    from therapy.observability.capture import capture_store

    store = capture_store()
    assert store is not None
    return store


def _journal_path() -> Path:
    return _journal().path


def _bytes_under(*roots: Path) -> bytes:
    return b"".join(files_under(*roots).values())


@pytest.mark.parametrize("where", ["journal", "database"])
def test_a_members_erase_a_reader_holds_back_is_partial_and_the_owner_can_finish_it(
    data_dir: Path,
    accounts: Accounts,
    held: Callable[[Path], sqlite3.Connection],
    where: str,
) -> None:
    _boundary(accounts.member, MEMBER_WORDS)
    _boundary(accounts.owner, "owner topic")
    _capture(_journal(), OWNER_MARK, None)
    member = (_member_id(data_dir), accounts.member_root)
    _capture(_journal(), MEMBER_WORDS, member)
    journal_dir = _journal_path().parent
    reader = held(
        _journal_path() if where == "journal" else accounts.member_root / DATABASE_NAME
    )

    response = accounts.member.request("DELETE", _ACCOUNT_PATH, json=_DELETE_ACCOUNT)

    assert response.status_code == 503, response.text
    assert response.json() == _PARTIAL
    assert "set-cookie" not in response.headers
    assert accounts.member.get("/api/auth/me").status_code == 401
    assert MEMBER_WORDS.encode() in _bytes_under(accounts.member_root, journal_dir)

    reader.rollback()
    again = accounts.owner.request(
        "DELETE", f"/api/auth/accounts/{member[0]}", json=_DELETE
    )

    assert again.status_code == 200, again.text
    assert again.json() == {"removed": member[0]}
    _assert_member_gone(data_dir, accounts)
    on_disk = _bytes_under(journal_dir)
    assert MEMBER_WORDS.encode() not in on_disk
    assert OWNER_MARK.encode() in on_disk


def test_a_removal_a_reader_holds_back_is_partial_and_can_be_asked_for_again(
    data_dir: Path,
    accounts: Accounts,
    held: Callable[[Path], sqlite3.Connection],
) -> None:
    _boundary(accounts.owner, "owner topic")
    member = (_member_id(data_dir), accounts.member_root)
    _capture(_journal(), MEMBER_WORDS, member)
    reader = held(_journal_path())
    path = f"/api/auth/accounts/{member[0]}"

    response = accounts.owner.request("DELETE", path, json=_DELETE)

    assert response.status_code == 503, response.text
    assert response.json() == _PARTIAL
    assert MEMBER_WORDS.encode() in _bytes_under(_journal_path().parent)

    reader.rollback()
    again = accounts.owner.request("DELETE", path, json=_DELETE)

    assert again.status_code == 200, again.text
    assert again.json() == {"removed": member[0]}
    _assert_member_gone(data_dir, accounts)
    assert MEMBER_WORDS.encode() not in _bytes_under(_journal_path().parent)


def test_the_owners_erase_a_journal_reader_holds_back_is_partial(
    data_dir: Path,
    accounts: Accounts,
    held: Callable[[Path], sqlite3.Connection],
) -> None:
    _capture(_journal(), OWNER_MARK, None)
    reader = held(_journal_path())

    response = accounts.owner.request("DELETE", "/api/data", json=_DELETE)

    assert response.status_code == 503, response.text
    assert response.json() == _PARTIAL
    reader.rollback()
    again = accounts.owner.request("DELETE", "/api/data", json=_DELETE)
    assert again.status_code == 200, again.text
    assert OWNER_MARK.encode() not in _bytes_under(_journal_path().parent)


def _signs_in(data_dir: Path) -> bool:
    try:
        catalog_for(data_dir).sign_in_with_provider(
            ISSUER, "member", None, invitation=None
        )
    except AccountDisabled:
        return False
    return True


def _is_off(data_dir: Path, account: str) -> bool:
    [row] = [row for row in catalog_for(data_dir).accounts() if row.id == account]
    return row.disabled


def test_a_member_switched_off_during_a_partial_erase_stays_off(
    data_dir: Path,
    accounts: Accounts,
    held: Callable[[Path], sqlite3.Connection],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    member = (_member_id(data_dir), accounts.member_root)
    _capture(_journal(), MEMBER_WORDS, member)
    purge = data_mod.DataSovereignty._purge_journal  # pyright: ignore[reportPrivateUsage]
    switched: list[int] = []

    def owner_switches_off_meanwhile(self: data_mod.DataSovereignty) -> None:
        if not switched:
            off = accounts.owner.post(f"/api/auth/accounts/{member[0]}/disable")
            switched.append(off.status_code)
        purge(self)

    monkeypatch.setattr(
        data_mod.DataSovereignty, "_purge_journal", owner_switches_off_meanwhile
    )
    reader = held(_journal_path())

    response = accounts.member.request("DELETE", _ACCOUNT_PATH, json=_DELETE_ACCOUNT)

    assert switched == [200]
    assert response.status_code == 503, response.text
    assert response.json() == _PARTIAL
    assert _is_off(data_dir, member[0])
    assert not _signs_in(data_dir)
    assert accounts.member.get("/api/auth/me").status_code == 401
    reader.rollback()


def test_a_member_switched_off_before_a_partial_removal_stays_off(
    data_dir: Path,
    accounts: Accounts,
    held: Callable[[Path], sqlite3.Connection],
) -> None:
    member = (_member_id(data_dir), accounts.member_root)
    _capture(_journal(), MEMBER_WORDS, member)
    path = f"/api/auth/accounts/{member[0]}"
    assert accounts.owner.post(f"{path}/disable").status_code == 200
    reader = held(_journal_path())

    response = accounts.owner.request("DELETE", path, json=_DELETE)

    assert response.status_code == 503, response.text
    assert response.json() == _PARTIAL
    assert _is_off(data_dir, member[0])
    assert not _signs_in(data_dir)
    reader.rollback()


def test_while_a_members_erase_runs_none_of_their_sign_ins_is_honoured(
    data_dir: Path, accounts: Accounts, monkeypatch: pytest.MonkeyPatch
) -> None:
    member = _member_id(data_dir)
    purge = data_mod.DataSovereignty._purge_journal  # pyright: ignore[reportPrivateUsage]
    during: list[object] = []

    def look_while_erasing(self: data_mod.DataSovereignty) -> None:
        during.append(accounts.member.get("/api/auth/me").status_code)
        during.append(_signs_in(data_dir))
        during.append(_is_off(data_dir, member))
        purge(self)

    monkeypatch.setattr(data_mod.DataSovereignty, "_purge_journal", look_while_erasing)

    response = accounts.member.request("DELETE", _ACCOUNT_PATH, json=_DELETE_ACCOUNT)

    assert response.status_code == 200, response.text
    assert during == [401, False, True]


@pytest.mark.parametrize("stage", ["_vacuum", "_delete_private_files_and_backups"])
def test_a_members_erase_that_fails_on_disk_can_be_retried_by_the_owner(
    data_dir: Path,
    accounts: Accounts,
    monkeypatch: pytest.MonkeyPatch,
    stage: str,
) -> None:
    _boundary(accounts.member, "member topic")
    _boundary(accounts.owner, "owner topic")
    original = getattr(data_mod.DataSovereignty, stage)
    failed: list[bool] = []

    def fails_once(self: data_mod.DataSovereignty) -> None:
        if not failed:
            failed.append(True)
            raise OSError(5, "Input/output error")
        original(self)

    monkeypatch.setattr(data_mod.DataSovereignty, stage, fails_once)

    response = accounts.member.request("DELETE", _ACCOUNT_PATH, json=_DELETE_ACCOUNT)

    assert response.status_code == 503, response.text
    assert response.json() == _PARTIAL
    assert "set-cookie" not in response.headers
    assert accounts.member.get("/api/auth/me").status_code == 401

    member = _member_id(data_dir)
    again = accounts.owner.request(
        "DELETE", f"/api/auth/accounts/{member}", json=_DELETE
    )

    assert again.status_code == 200, again.text
    assert again.json() == {"removed": member}
    _assert_member_gone(data_dir, accounts)


def test_a_partial_removal_lifts_no_suspension_it_did_not_make(
    data_dir: Path,
    accounts: Accounts,
    held: Callable[[Path], sqlite3.Connection],
) -> None:
    member = (_member_id(data_dir), accounts.member_root)
    _capture(_journal(), MEMBER_WORDS, member)
    assert catalog_for(data_dir).suspend_account(member[0])
    reader = held(_journal_path())

    response = accounts.owner.request(
        "DELETE", f"/api/auth/accounts/{member[0]}", json=_DELETE
    )

    assert response.status_code == 503, response.text
    assert response.json() == _PARTIAL
    assert _is_off(data_dir, member[0])
    assert not _signs_in(data_dir)
    reader.rollback()


def _fails_once(
    monkeypatch: pytest.MonkeyPatch, owner: object, name: str, error: Exception
) -> None:
    original = getattr(owner, name)
    failed: list[bool] = []

    def fails_once(*args: object, **kwargs: object) -> object:
        if not failed:
            failed.append(True)
            raise error
        return original(*args, **kwargs)

    monkeypatch.setattr(owner, name, fails_once)


@pytest.mark.parametrize(
    ("where", "error"),
    [
        ("journal", sqlite3.OperationalError("database is locked")),
        ("model", sqlite3.OperationalError("database is locked")),
        ("research", RuntimeError("anything at all")),
        ("forget_account", sqlite3.OperationalError("database is locked")),
        ("account_root", sqlite3.OperationalError("database is locked")),
        ("suspend_account", sqlite3.OperationalError("database is locked")),
    ],
    ids=[
        "journal-locked",
        "database-locked",
        "any-error",
        "catalog-locked",
        "lookup-locked",
        "suspension-locked",
    ],
)
def test_any_failure_in_a_members_erase_is_partial_and_can_be_asked_for_again(
    data_dir: Path,
    accounts: Accounts,
    held: Callable[[Path], sqlite3.Connection],
    monkeypatch: pytest.MonkeyPatch,
    where: str,
    error: Exception,
) -> None:
    from therapy.accounts.catalog import Catalog

    member = (_member_id(data_dir), accounts.member_root)
    _boundary(accounts.member, MEMBER_WORDS)
    _boundary(accounts.owner, "owner topic")
    _capture(_journal(), MEMBER_WORDS, member)
    owners = {
        "journal": (data_mod.DataSovereignty, "_purge_journal"),
        "model": (data_mod.UserModel, "delete_all"),
        "research": (data_mod.ResearchKB, "delete_all"),
        "forget_account": (Catalog, "forget_account"),
        "account_root": (Catalog, "account_root"),
        "suspend_account": (Catalog, "suspend_account"),
    }
    _fails_once(monkeypatch, *owners[where], error)

    response = accounts.member.request("DELETE", _ACCOUNT_PATH, json=_DELETE_ACCOUNT)

    assert response.status_code == 503, response.text
    assert response.json() == _PARTIAL
    assert "set-cookie" not in response.headers
    if where in {"account_root", "suspend_account"}:
        assert accounts.member.get("/api/auth/me").status_code == 200
        assert _signs_in(data_dir)
        again = accounts.member.request("DELETE", _ACCOUNT_PATH, json=_DELETE_ACCOUNT)
        assert again.status_code == 200, again.text
        assert again.json() == {"deleted": True}
    else:
        assert accounts.member.get("/api/auth/me").status_code == 401
        assert not _signs_in(data_dir)
        again = accounts.owner.request(
            "DELETE", f"/api/auth/accounts/{member[0]}", json=_DELETE
        )
        assert again.status_code == 200, again.text
        assert again.json() == {"removed": member[0]}
    _assert_member_gone(data_dir, accounts)
    assert MEMBER_WORDS.encode() not in _bytes_under(_journal_path().parent)


def test_a_members_erase_that_cannot_remove_the_root_is_partial(
    data_dir: Path, accounts: Accounts, monkeypatch: pytest.MonkeyPatch
) -> None:
    _boundary(accounts.owner, "owner topic")
    original = os.rmdir
    failed = False

    def fail_once(path: str | bytes | Path, *, dir_fd: int | None = None) -> None:
        nonlocal failed
        if os.fspath(path) == str(accounts.member_root) and not failed:
            failed = True
            raise PermissionError(13, "Permission denied")
        original(path, dir_fd=dir_fd)

    monkeypatch.setattr(os, "rmdir", fail_once)

    response = accounts.member.request("DELETE", _ACCOUNT_PATH, json=_DELETE_ACCOUNT)

    assert response.status_code == 503, response.text
    assert response.json() == _PARTIAL
    assert accounts.member_root.is_dir()
    assert accounts.member.get("/api/auth/me").status_code == 401
    member = _member_id(data_dir)
    again = accounts.owner.request(
        "DELETE", f"/api/auth/accounts/{member}", json=_DELETE
    )
    assert again.status_code == 200, again.text
    _assert_member_gone(data_dir, accounts)
