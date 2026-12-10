import sqlite3
import threading
from contextlib import closing
from pathlib import Path

import pytest

from therapy.accounts.catalog import (
    ABSOLUTE_SESSION_SECONDS,
    IDLE_SESSION_SECONDS,
    RECENT_UNLOCK_SECONDS,
    AccountDisabled,
    Catalog,
    ErasePending,
    InvitationUnusable,
    LegacyRootTaken,
    NotInvited,
    deployment_root,
    member_accounts,
    root_account,
)
from therapy.accounts.unlock import PasswordHash

ISSUER = "https://issuer.test"


class Clock:
    def __init__(self) -> None:
        self.now = 1_800_000_000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def catalog(tmp_path: Path, clock: Clock) -> Catalog:
    return Catalog(tmp_path, now=clock)


def test_an_invitation_creates_an_account_with_a_root_of_its_own(
    catalog: Catalog, tmp_path: Path
) -> None:
    token, _ = catalog.create_invitation(ttl_seconds=3600)

    account = catalog.sign_in_with_provider(
        ISSUER, "guest", "g@example.com", invitation=token
    )

    root = catalog.account_root(account)
    assert root is not None
    assert root.parent == tmp_path / "accounts"
    assert root.is_dir()
    assert not account.startswith("acct_default")
    assert catalog.owner_account() is None


def test_an_invitation_is_single_use(catalog: Catalog) -> None:
    token, _ = catalog.create_invitation(ttl_seconds=3600)
    catalog.sign_in_with_provider(ISSUER, "first", None, invitation=token)

    assert catalog.inspect_invitation(token) == "used"
    with pytest.raises(InvitationUnusable):
        catalog.sign_in_with_provider(ISSUER, "second", None, invitation=token)


def test_an_expired_invitation_is_refused(catalog: Catalog, clock: Clock) -> None:
    token, _ = catalog.create_invitation(ttl_seconds=60)
    clock.now += 61

    assert catalog.inspect_invitation(token) == "expired"
    with pytest.raises(InvitationUnusable):
        catalog.sign_in_with_provider(ISSUER, "late", None, invitation=token)


def test_a_revoked_invitation_is_refused(catalog: Catalog) -> None:
    token, invitation = catalog.create_invitation(ttl_seconds=3600)

    assert catalog.revoke_invitation(invitation.id)

    assert catalog.inspect_invitation(token) == "revoked"
    assert [row.state for row in catalog.invitations()] == ["revoked"]
    with pytest.raises(InvitationUnusable):
        catalog.sign_in_with_provider(ISSUER, "x", None, invitation=token)


def test_an_unknown_token_is_unknown(catalog: Catalog) -> None:
    assert catalog.inspect_invitation("nope") == "unknown"


def test_an_unknown_identity_without_an_invitation_is_not_signed_in(
    catalog: Catalog,
) -> None:
    with pytest.raises(NotInvited):
        catalog.sign_in_with_provider(
            ISSUER, "stranger", "s@example.com", invitation=None
        )


def test_a_known_identity_signs_in_to_its_account_and_leaves_an_invitation_unused(
    catalog: Catalog,
) -> None:
    first, _ = catalog.create_invitation(ttl_seconds=3600)
    account = catalog.sign_in_with_provider(ISSUER, "guest", None, invitation=first)
    second, _ = catalog.create_invitation(ttl_seconds=3600)

    assert (
        catalog.sign_in_with_provider(ISSUER, "guest", None, invitation=second)
        == account
    )
    assert (
        catalog.sign_in_with_provider(ISSUER, "guest", None, invitation=None) == account
    )
    assert catalog.inspect_invitation(second) == "pending"


def test_the_same_subject_at_another_issuer_is_another_identity(
    catalog: Catalog,
) -> None:
    token, _ = catalog.create_invitation(ttl_seconds=3600)
    catalog.sign_in_with_provider(ISSUER, "same", "a@example.com", invitation=token)

    with pytest.raises(NotInvited):
        catalog.sign_in_with_provider(
            "https://other.test", "same", "a@example.com", invitation=None
        )


def test_the_owner_invitation_binds_the_legacy_root_once(catalog: Catalog) -> None:
    token, _ = catalog.create_invitation(ttl_seconds=3600, owner=True)

    owner = catalog.sign_in_with_provider(ISSUER, "owner-subject", None, invitation=token)

    assert catalog.owner_account() == owner
    assert catalog.account_root(owner) is None
    with pytest.raises(LegacyRootTaken):
        catalog.create_invitation(ttl_seconds=3600, owner=True)


def test_a_second_pending_owner_invitation_cannot_take_a_bound_legacy_root(
    catalog: Catalog,
) -> None:
    first, _ = catalog.create_invitation(ttl_seconds=3600, owner=True)
    second, _ = catalog.create_invitation(ttl_seconds=3600, owner=True)
    catalog.sign_in_with_provider(ISSUER, "owner-subject", None, invitation=first)

    with pytest.raises(InvitationUnusable) as refused:
        catalog.sign_in_with_provider(ISSUER, "intruder", None, invitation=second)
    assert refused.value.state == "revoked"


def test_a_session_token_is_stored_only_as_its_hash(
    catalog: Catalog, tmp_path: Path
) -> None:
    token, _ = catalog.create_invitation(ttl_seconds=3600)
    account = catalog.sign_in_with_provider(ISSUER, "guest", None, invitation=token)

    session_token = catalog.issue_session(account, method="google")

    raw = (tmp_path / "accounts" / "catalog.db").read_bytes()
    assert session_token.encode() not in raw
    with closing(sqlite3.connect(tmp_path / "accounts" / "catalog.db")) as connection:
        dumped = "\n".join(connection.iterdump())
    assert session_token not in dumped
    signed_in = catalog.resolve_session(session_token)
    assert signed_in is not None
    assert signed_in.account_id == account
    assert not signed_in.is_owner


def test_a_session_ends_after_its_idle_limit(catalog: Catalog, clock: Clock) -> None:
    token, _ = catalog.create_invitation(ttl_seconds=3600)
    account = catalog.sign_in_with_provider(ISSUER, "guest", None, invitation=token)
    session_token = catalog.issue_session(account, method="google")

    clock.now += IDLE_SESSION_SECONDS - 10
    assert catalog.resolve_session(session_token) is not None
    clock.now += IDLE_SESSION_SECONDS - 10
    assert catalog.resolve_session(session_token) is not None
    clock.now += IDLE_SESSION_SECONDS + 1
    assert catalog.resolve_session(session_token) is None


def test_a_used_session_still_ends_at_its_absolute_limit(
    catalog: Catalog, clock: Clock
) -> None:
    token, _ = catalog.create_invitation(ttl_seconds=3600)
    account = catalog.sign_in_with_provider(ISSUER, "guest", None, invitation=token)
    session_token = catalog.issue_session(account, method="google")

    for _ in range(ABSOLUTE_SESSION_SECONDS // (IDLE_SESSION_SECONDS // 2)):
        clock.now += IDLE_SESSION_SECONDS // 2
        catalog.resolve_session(session_token)
    clock.now += IDLE_SESSION_SECONDS // 2

    assert catalog.resolve_session(session_token) is None


def test_a_revoked_session_is_refused(catalog: Catalog) -> None:
    token, _ = catalog.create_invitation(ttl_seconds=3600)
    account = catalog.sign_in_with_provider(ISSUER, "guest", None, invitation=token)
    session_token = catalog.issue_session(account, method="google")

    catalog.revoke_session(session_token)

    assert catalog.resolve_session(session_token) is None


def test_a_sign_in_transaction_is_taken_once_by_its_own_browser(
    catalog: Catalog, clock: Clock
) -> None:
    state = catalog.begin_transaction(
        provider="google",
        browser="browser-a",
        nonce="n",
        verifier="v",
        invitation=None,
        return_to="/",
    )

    assert catalog.take_transaction(state, browser="browser-b") is None
    taken = catalog.take_transaction(state, browser="browser-a")
    assert taken is not None
    assert (taken.nonce, taken.verifier, taken.return_to) == ("n", "v", "/")
    assert catalog.take_transaction(state, browser="browser-a") is None

    late = catalog.begin_transaction(
        provider="google",
        browser="b",
        nonce="n",
        verifier="v",
        invitation=None,
        return_to="/",
    )
    clock.now += 601
    assert catalog.take_transaction(late, browser="b") is None


def test_member_accounts_are_the_invited_accounts_with_their_roots(
    catalog: Catalog, tmp_path: Path
) -> None:
    owner_token, _ = catalog.create_invitation(ttl_seconds=3600, owner=True)
    catalog.sign_in_with_provider(ISSUER, "owner", None, invitation=owner_token)
    token, _ = catalog.create_invitation(ttl_seconds=3600)
    member = catalog.sign_in_with_provider(ISSUER, "guest", None, invitation=token)

    assert catalog.member_accounts() == [(member, tmp_path / "accounts" / member)]


def test_a_deployment_without_a_catalog_has_no_members_and_gets_no_catalog(
    tmp_path: Path,
) -> None:
    assert member_accounts(tmp_path) == []
    assert not (tmp_path / "accounts").exists()


def test_a_member_root_belongs_to_its_deployment_root(
    catalog: Catalog, tmp_path: Path
) -> None:
    token, _ = catalog.create_invitation(ttl_seconds=3600)
    member = catalog.sign_in_with_provider(ISSUER, "guest", None, invitation=token)

    assert deployment_root(tmp_path / "accounts" / member) == tmp_path
    assert deployment_root(tmp_path) == tmp_path
    unrelated = tmp_path / "elsewhere" / "accounts" / "x"
    assert deployment_root(unrelated) == unrelated


def _member(catalog: Catalog, subject: str = "member") -> str:
    token, _ = catalog.create_invitation(ttl_seconds=60)
    return catalog.sign_in_with_provider(ISSUER, subject, None, invitation=token)


def test_disabling_an_account_ends_all_its_sessions_and_keeps_it_out(
    catalog: Catalog,
) -> None:
    member = _member(catalog)
    other = _member(catalog, "other")
    sessions = [catalog.issue_session(member, method="test") for _ in range(2)]
    others = catalog.issue_session(other, method="test")

    assert catalog.disable_account(member) is True

    assert [catalog.resolve_session(token) for token in sessions] == [None, None]
    assert catalog.resolve_session(others) is not None
    with pytest.raises(AccountDisabled):
        catalog.sign_in_with_provider(ISSUER, "member", None, invitation=None)
    assert [account_id for account_id, _ in catalog.member_accounts()] == [other]
    [listed] = [row for row in catalog.accounts() if row.id == member]
    assert listed.disabled is True


def test_a_session_issued_before_a_disable_is_refused_even_if_it_survived(
    catalog: Catalog, tmp_path: Path
) -> None:
    member = _member(catalog)
    token = catalog.issue_session(member, method="test")
    with closing(sqlite3.connect(catalog.path)) as connection, connection:
        connection.execute(
            "UPDATE accounts SET disabled_at = 1 WHERE id = ?", (member,)
        )

    assert catalog.resolve_session(token) is None


def test_the_owners_account_cannot_be_disabled(catalog: Catalog) -> None:
    token, _ = catalog.create_invitation(ttl_seconds=60, owner=True)
    owner = catalog.sign_in_with_provider(ISSUER, "owner", None, invitation=token)

    with pytest.raises(ValueError, match="owner"):
        catalog.disable_account(owner)
    with pytest.raises(KeyError):
        catalog.disable_account("acct_unknown")


def test_enabling_a_disabled_account_lets_it_sign_in_again(
    catalog: Catalog,
) -> None:
    member = _member(catalog)
    assert catalog.disable_account(member)

    assert catalog.enable_account(member) is True

    assert (
        catalog.sign_in_with_provider(ISSUER, "member", None, invitation=None) == member
    )
    assert member in [account_id for account_id, _ in catalog.member_accounts()]
    [listed] = [row for row in catalog.accounts() if row.id == member]
    assert listed.disabled is False
    assert catalog.enable_account(member) is False


def test_an_account_with_a_pending_erase_cannot_be_enabled(catalog: Catalog) -> None:
    member = _member(catalog)
    assert catalog.suspend_account(member)

    with pytest.raises(ErasePending):
        catalog.enable_account(member)
    with pytest.raises(AccountDisabled):
        catalog.sign_in_with_provider(ISSUER, "member", None, invitation=None)
    with pytest.raises(KeyError):
        catalog.enable_account("acct_unknown")


def test_binding_the_owner_voids_his_other_unused_owner_links(
    catalog: Catalog,
) -> None:
    first, _ = catalog.create_invitation(ttl_seconds=60, owner=True)
    leftover, _ = catalog.create_invitation(ttl_seconds=60, owner=True)
    guest, _ = catalog.create_invitation(ttl_seconds=60)

    catalog.sign_in_with_provider(ISSUER, "owner", None, invitation=first)

    assert catalog.inspect_invitation(leftover) == "revoked"
    assert catalog.inspect_invitation(guest) == "pending"


def test_forgetting_an_account_leaves_no_row_of_it(catalog: Catalog) -> None:
    member = _member(catalog)
    other = _member(catalog, "other")
    signed_in = catalog.resolve_session(catalog.issue_session(member, method="test"))
    assert signed_in is not None
    catalog.set_pin(signed_in.session_id, "2468")
    with closing(sqlite3.connect(catalog.path)) as connection, connection:
        connection.execute(
            "INSERT INTO unlock_credentials (id, account_id, public_key, algorithm,"
            " sign_count, created_at) VALUES (x'01', ?, x'02', -7, 0, 0)",
            (member,),
        )

    catalog.forget_account(member)

    with closing(sqlite3.connect(catalog.path)) as connection:
        for table, column in (
            ("accounts", "id"),
            ("sign_in_methods", "account_id"),
            ("sign_in_sessions", "account_id"),
            ("unlock_pins", "account_id"),
            ("unlock_credentials", "account_id"),
            ("invitations", "used_by"),
        ):
            assert connection.execute(
                f"SELECT count(*) FROM {table} WHERE {column} = ?",  # noqa: S608
                (member,),
            ).fetchone() == (0,), table
    with pytest.raises(NotInvited):
        catalog.sign_in_with_provider(ISSUER, "member", None, invitation=None)
    assert [row.id for row in catalog.accounts()] == [other]


def test_the_owners_account_cannot_be_forgotten(catalog: Catalog) -> None:
    token, _ = catalog.create_invitation(ttl_seconds=60, owner=True)
    owner = catalog.sign_in_with_provider(ISSUER, "owner", None, invitation=token)

    with pytest.raises(ValueError, match="owner"):
        catalog.forget_account(owner)
    with pytest.raises(KeyError):
        catalog.forget_account("acct_unknown")


def test_a_sign_in_or_an_unlock_is_recent_for_ten_minutes(
    catalog: Catalog, clock: Clock
) -> None:
    token = catalog.issue_session(_member(catalog), method="test")

    def recent() -> bool:
        signed_in = catalog.resolve_session(token)
        assert signed_in is not None
        return signed_in.recently_unlocked

    assert recent() is True
    clock.now += RECENT_UNLOCK_SECONDS - 1
    assert recent() is True
    clock.now += 1
    assert recent() is False

    signed_in = catalog.resolve_session(token)
    assert signed_in is not None
    with pytest.raises(PermissionError):
        catalog.set_pin(signed_in.session_id, "2468")
    catalog.set_pin(
        _session_id(
            catalog, catalog.issue_session(signed_in.account_id, method="test")
        ),
        "2468",
    )
    assert recent() is False
    assert catalog.unlock_with_pin(signed_in.session_id, "2468").state == "unlocked"
    assert recent() is True


def _passkey_session(catalog: Catalog, member: str, credential: bytes) -> str:
    token = catalog.issue_session(member, method="test")
    signed_in = catalog.resolve_session(token)
    assert signed_in is not None
    catalog.add_passkey(signed_in.session_id, credential, b"key", -7, 3)
    catalog.lock(signed_in.session_id)
    return token


def _session_id(catalog: Catalog, token: str) -> str:
    signed_in = catalog.resolve_session(token)
    assert signed_in is not None
    return signed_in.session_id


def test_a_passkey_count_older_than_the_stored_one_does_not_unlock_or_lower_it(
    catalog: Catalog,
) -> None:
    member = _member(catalog)
    token = _passkey_session(catalog, member, b"cred")
    other = _session_id(catalog, catalog.issue_session(member, method="test"))
    catalog.lock(other)
    first = _session_id(catalog, token)

    catalog.unlock_with_passkey(first, b"cred", 7)
    with pytest.raises(PermissionError):
        catalog.unlock_with_passkey(other, b"cred", 5)

    stored = catalog.passkey(member, b"cred")
    assert stored is not None
    assert stored.sign_count == 7
    with closing(sqlite3.connect(catalog.path)) as connection:
        (unlocked_at,) = connection.execute(
            "SELECT unlocked_at FROM sign_in_sessions WHERE id = ?", (other,)
        ).fetchone()
    assert unlocked_at is None


def test_a_passkey_does_not_unlock_a_sign_in_that_ended_meanwhile(
    catalog: Catalog,
) -> None:
    member = _member(catalog)
    token = _passkey_session(catalog, member, b"cred")
    session_id = _session_id(catalog, token)
    catalog.revoke_session(token)

    with pytest.raises(PermissionError):
        catalog.unlock_with_passkey(session_id, b"cred", 4)

    stored = catalog.passkey(member, b"cred")
    assert stored is not None
    assert stored.sign_count == 3


def test_a_new_catalog_opened_at_once_from_several_places_opens_everywhere(
    tmp_path: Path,
) -> None:
    failures: list[BaseException] = []
    for attempt in range(40):
        root = tmp_path / str(attempt)
        start = threading.Barrier(4)

        def open_it(root: Path = root, start: threading.Barrier = start) -> None:
            start.wait()
            try:
                Catalog(root)
            except BaseException as error:
                failures.append(error)

        threads = [threading.Thread(target=open_it) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

    assert failures == []


def _protected_sign_in(catalog: Catalog) -> str:
    token, _ = catalog.create_invitation(ttl_seconds=3600)
    account = catalog.sign_in_with_provider(ISSUER, "speaker", None, invitation=token)
    signed_in = catalog.resolve_session(catalog.issue_session(account, method="google"))
    assert signed_in is not None
    catalog.set_pin(signed_in.session_id, "2468")
    return signed_in.session_id


def test_use_of_a_call_keeps_its_unlocked_sign_in_unlocked(
    catalog: Catalog, clock: Clock
) -> None:
    session = _protected_sign_in(catalog)
    clock.now += 250
    assert catalog.note_use(session) is True
    clock.now += 250
    assert catalog.session_locked(session) is False


def test_use_of_a_call_never_unlocks_its_sign_in(
    catalog: Catalog, clock: Clock
) -> None:
    session = _protected_sign_in(catalog)
    clock.now += 301
    assert catalog.note_use(session) is False
    assert catalog.session_locked(session) is True
    catalog.lock(session)
    assert catalog.note_use(session) is False
    assert catalog.session_locked(session) is True
    assert catalog.note_use("no-such-sign-in") is False


def test_a_pin_or_passkey_changes_only_within_ten_minutes_of_an_unlock(
    catalog: Catalog, clock: Clock
) -> None:
    session = _session_id(
        catalog, catalog.issue_session(_member(catalog), method="test")
    )
    catalog.set_pin(session, "2468")
    for _ in range(3):
        clock.now += 200
        assert catalog.note_use(session) is True
    assert catalog.session_locked(session) is False

    with pytest.raises(PermissionError):
        catalog.set_pin(session, "1357")
    with pytest.raises(PermissionError):
        catalog.add_passkey(session, b"credential", b"key", -7, 0)

    assert catalog.unlock_with_pin(session, "2468").state == "unlocked"
    catalog.set_pin(session, "1357")
    catalog.add_passkey(session, b"credential", b"key", -7, 0)


def test_a_member_root_is_known_however_its_path_is_spelled(
    catalog: Catalog, tmp_path: Path
) -> None:
    token, _ = catalog.create_invitation(ttl_seconds=3600)
    account = catalog.sign_in_with_provider(ISSUER, "guest", None, invitation=token)
    root = catalog.account_root(account)
    assert root is not None
    (root / "sessions").mkdir(exist_ok=True)
    link = tmp_path / "link"
    link.symlink_to(root, target_is_directory=True)

    assert root_account(root) == account
    assert root_account(root / "sessions" / "..") == account
    assert root_account(link) == account
    assert root_account(tmp_path) is None


def test_a_deployment_is_known_however_a_member_root_is_spelled(
    catalog: Catalog, tmp_path: Path
) -> None:
    token, _ = catalog.create_invitation(ttl_seconds=3600)
    account = catalog.sign_in_with_provider(ISSUER, "guest", None, invitation=token)
    root = catalog.account_root(account)
    assert root is not None
    (root / "sessions").mkdir(exist_ok=True)
    link = tmp_path.parent / f"{tmp_path.name}-link"
    link.symlink_to(root, target_is_directory=True)

    deployment = tmp_path.resolve()
    assert deployment_root(root) == deployment
    assert deployment_root(root / "sessions" / "..") == deployment
    assert deployment_root(link) == deployment


@pytest.mark.parametrize("owner_switch", ["before", "during"])
def test_an_interrupted_erase_preserves_an_owner_disable(
    catalog: Catalog, owner_switch: str
) -> None:
    token, _ = catalog.create_invitation(ttl_seconds=3600)
    account = catalog.sign_in_with_provider(ISSUER, "guest", None, invitation=token)
    if owner_switch == "before":
        assert catalog.disable_account(account)
        assert catalog.suspend_account(account)
    else:
        assert catalog.suspend_account(account)
        assert catalog.disable_account(account)

    assert catalog.interrupted_erases() == [account]
    catalog.mark_erase_interrupted(account)

    assert catalog.interrupted_erases() == [account]
    [row] = [row for row in catalog.accounts() if row.id == account]
    assert row.disabled
    with pytest.raises(AccountDisabled):
        catalog.sign_in_with_provider(ISSUER, "guest", None, invitation=None)


def test_starting_an_erase_suspends_the_account(catalog: Catalog) -> None:
    token, _ = catalog.create_invitation(ttl_seconds=3600)
    account = catalog.sign_in_with_provider(ISSUER, "guest", None, invitation=token)
    assert catalog.suspend_account(account)
    with pytest.raises(AccountDisabled):
        catalog.sign_in_with_provider(ISSUER, "guest", None, invitation=None)


def test_an_interrupted_erase_stays_pending_and_is_listed(
    catalog: Catalog,
) -> None:
    token, _ = catalog.create_invitation(ttl_seconds=3600)
    account = catalog.sign_in_with_provider(ISSUER, "guest", None, invitation=token)
    assert catalog.suspend_account(account)
    assert catalog.interrupted_erases() == [account]

    catalog.mark_erase_interrupted(account)

    assert catalog.interrupted_erases() == [account]
    [row] = [row for row in catalog.accounts() if row.id == account]
    assert row.disabled
    assert row.erase_interrupted
    with pytest.raises(AccountDisabled):
        catalog.sign_in_with_provider(ISSUER, "guest", None, invitation=None)
    assert not catalog.suspend_account(account)
    [row] = [row for row in catalog.accounts() if row.id == account]
    assert row.erase_interrupted


def test_upgrading_the_catalog_keeps_an_existing_erase_mark(tmp_path: Path) -> None:
    directory = tmp_path / "accounts"
    directory.mkdir()
    with closing(sqlite3.connect(directory / "catalog.db")) as old_catalog:
        old_catalog.executescript(
            """
            CREATE TABLE accounts (
                id TEXT PRIMARY KEY, created_at REAL NOT NULL, disabled_at REAL,
                erase_suspended_at REAL, erase_interrupted_at REAL
            );
            INSERT INTO accounts VALUES ('acct_old', 1, 2, 2, NULL);
            """
        )

    catalog = Catalog(tmp_path)

    assert catalog.interrupted_erases() == ["acct_old"]
    catalog.mark_erase_interrupted("acct_old")
    [account] = catalog.accounts()
    assert account.erase_interrupted
    assert account.disabled


@pytest.mark.parametrize("owner_disabled", [False, True])
def test_upgrading_an_interruption_notice_restores_the_pending_erase(
    tmp_path: Path, owner_disabled: bool
) -> None:
    old = Catalog(tmp_path)
    member = _member(old)
    unaffected = _member(old, "unaffected")
    token = old.issue_session(member, method="test")
    if owner_disabled:
        assert old.disable_account(member)
    with closing(sqlite3.connect(old.path)) as connection, connection:
        connection.execute(
            "UPDATE accounts SET erase_interrupted_at = 1 WHERE id = ?", (member,)
        )

    catalog = Catalog(tmp_path)

    assert catalog.interrupted_erases() == [member]
    assert catalog.resolve_session(token) is None
    with pytest.raises(AccountDisabled):
        catalog.sign_in_with_provider(ISSUER, "member", None, invitation=None)
    [row] = [row for row in catalog.accounts() if row.id == member]
    assert row.erase_interrupted
    assert [account for account, _ in catalog.member_accounts()] == [unaffected]
    with closing(sqlite3.connect(old.path)) as connection:
        assert connection.execute(
            "SELECT erase_suspended_at FROM accounts WHERE id = ?", (member,)
        ).fetchone() == (None if owner_disabled else 1.0,)


def test_a_failed_manual_retry_keeps_the_owners_interruption_notice(
    catalog: Catalog,
) -> None:
    account = _member(catalog)
    assert catalog.suspend_account(account)
    catalog.mark_erase_interrupted(account)

    assert not catalog.suspend_account(account)
    catalog.mark_erase_interrupted(account)

    [row] = catalog.accounts()
    assert row.erase_interrupted
    assert row.disabled


def test_an_interrupted_erase_never_switches_on_what_the_owner_switched_off(
    catalog: Catalog,
) -> None:
    token, _ = catalog.create_invitation(ttl_seconds=3600)
    account = catalog.sign_in_with_provider(ISSUER, "guest", None, invitation=token)
    assert catalog.suspend_account(account)
    assert catalog.disable_account(account)

    assert catalog.interrupted_erases() == [account]
    catalog.mark_erase_interrupted(account)

    assert catalog.interrupted_erases() == [account]
    [row] = [row for row in catalog.accounts() if row.id == account]
    assert row.disabled
    assert row.erase_interrupted
    with pytest.raises(AccountDisabled):
        catalog.sign_in_with_provider(ISSUER, "guest", None, invitation=None)


_PASSWORD = PasswordHash(b"salt", b"digest", 2, 1, 1)


def _password_member(catalog: Catalog, email: str = "alice@example.com") -> str:
    token, _ = catalog.create_invitation(ttl_seconds=3600)
    return catalog.register_with_password(email, _PASSWORD, invitation=token)


def _methods(catalog: Catalog) -> list[tuple[str, str, str | None]]:
    with closing(sqlite3.connect(catalog.path)) as connection:
        return connection.execute(
            "SELECT account_id, provider_subject, email FROM sign_in_methods"
        ).fetchall()


def test_google_with_a_password_accounts_verified_email_signs_in_to_that_account(
    catalog: Catalog,
) -> None:
    account = _password_member(catalog)

    signed_in = catalog.sign_in_with_provider(
        ISSUER, "g-alice", "alice@example.com", invitation=None
    )

    assert signed_in == account
    assert _methods(catalog) == [(account, "g-alice", "alice@example.com")]
    assert (
        catalog.sign_in_with_provider(ISSUER, "g-alice", None, invitation=None)
        == account
    )


def test_google_matches_a_password_accounts_email_whatever_its_case(
    catalog: Catalog,
) -> None:
    account = _password_member(catalog, "Alice@Example.com")

    assert (
        catalog.sign_in_with_provider(
            ISSUER, "g-alice", " ALICE@example.COM ", invitation=None
        )
        == account
    )


def test_google_without_a_verified_email_never_links_a_password_account(
    catalog: Catalog,
) -> None:
    _password_member(catalog)

    with pytest.raises(NotInvited):
        catalog.sign_in_with_provider(ISSUER, "g-alice", None, invitation=None)
    with pytest.raises(NotInvited):
        catalog.sign_in_with_provider(ISSUER, "g-alice", "  ", invitation=None)
    assert _methods(catalog) == []


def test_google_never_links_a_disabled_password_account(catalog: Catalog) -> None:
    account = _password_member(catalog)
    catalog.disable_account(account)

    with pytest.raises(AccountDisabled):
        catalog.sign_in_with_provider(
            ISSUER, "g-alice", "alice@example.com", invitation=None
        )
    assert _methods(catalog) == []


def test_google_never_links_a_password_account_being_erased(
    catalog: Catalog,
) -> None:
    account = _password_member(catalog)
    assert catalog.suspend_account(account)

    with pytest.raises(ErasePending):
        catalog.sign_in_with_provider(
            ISSUER, "g-alice", "alice@example.com", invitation=None
        )
    assert _methods(catalog) == []


def test_google_never_adds_a_second_google_identity_to_an_account(
    catalog: Catalog,
) -> None:
    account = _password_member(catalog)
    catalog.sign_in_with_provider(
        ISSUER, "g-alice", "alice@example.com", invitation=None
    )

    with pytest.raises(NotInvited):
        catalog.sign_in_with_provider(
            ISSUER, "g-other", "alice@example.com", invitation=None
        )
    assert _methods(catalog) == [(account, "g-alice", "alice@example.com")]


def test_linking_a_password_account_leaves_the_invitation_unused(
    catalog: Catalog,
) -> None:
    account = _password_member(catalog)
    token, _ = catalog.create_invitation(ttl_seconds=3600)

    assert (
        catalog.sign_in_with_provider(
            ISSUER, "g-alice", "alice@example.com", invitation=token
        )
        == account
    )
    assert catalog.inspect_invitation(token) == "pending"


def test_a_verified_email_without_a_password_account_still_needs_an_invitation(
    catalog: Catalog,
) -> None:
    _password_member(catalog)

    with pytest.raises(NotInvited):
        catalog.sign_in_with_provider(
            ISSUER, "g-bob", "bob@example.com", invitation=None
        )
    assert _methods(catalog) == []
