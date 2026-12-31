"""Accounts, sign-in methods, sign-in sessions and invitations.

The catalog is deployment-owned and lives beside the owner's data, outside
everything the owner's export, restore and erase touch. Each account other
than the owner's gets a data root of its own under ``accounts/``; the owner's
account is bound, once, to the existing data directory (the legacy root).
"""

from __future__ import annotations

import hashlib
import math
import os
import re
import secrets
import sqlite3
import time
from collections.abc import Callable, Generator, Sequence
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

from therapy.accounts.unlock import PasswordHash, hash_pin, pin_matches
from therapy.control_format import check_compatibility
from therapy.extensions import SessionTransition, get_extensions

CATALOG_DIRECTORY: Final = "accounts"
CATALOG_NAME: Final = "catalog.db"
IDLE_SESSION_SECONDS: Final = 30 * 24 * 3600
RECENT_UNLOCK_SECONDS: Final = 600
"""How long a sign-in or unlock counts as recent for downloading or erasing data."""
ABSOLUTE_SESSION_SECONDS: Final = 365 * 24 * 3600
TRANSACTION_SECONDS: Final = 600
_LAST_SEEN_WRITE_SECONDS: Final = 300
DEFAULT_LOCK_AFTER_SECONDS: Final = 300
PIN_TRIES: Final = 5
PIN_WAIT_SECONDS: Final = 900
CHALLENGE_SECONDS: Final = 120
PASSWORD_RESET_SECONDS: Final = 30 * 60
_RESET_KEPT_SECONDS: Final = 24 * 3600
_TAB_KEPT_SECONDS: Final = 24 * 3600
_PIN: Final = re.compile(r"[0-9]{4,12}")

InvitationState = Literal["pending", "used", "expired", "revoked", "unknown"]
ResetState = Literal["valid", "expired", "used", "invalid"]

_SCHEMA: Final = """
CREATE TABLE IF NOT EXISTS accounts (
    id TEXT PRIMARY KEY,
    created_at REAL NOT NULL,
    disabled_at REAL,
    erase_suspended_at REAL,
    erase_pending_at REAL,
    erase_interrupted_at REAL
);
CREATE TABLE IF NOT EXISTS legacy_root (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    account_id TEXT NOT NULL UNIQUE REFERENCES accounts(id),
    bound_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS sign_in_methods (
    id INTEGER PRIMARY KEY,
    account_id TEXT NOT NULL REFERENCES accounts(id),
    provider_issuer TEXT NOT NULL,
    provider_subject TEXT NOT NULL,
    email TEXT,
    created_at REAL NOT NULL,
    last_used_at REAL NOT NULL,
    UNIQUE (provider_issuer, provider_subject)
);
CREATE TABLE IF NOT EXISTS sign_in_sessions (
    id TEXT PRIMARY KEY,
    account_id TEXT NOT NULL REFERENCES accounts(id),
    token_hash TEXT NOT NULL UNIQUE,
    method TEXT NOT NULL,
    created_at REAL NOT NULL,
    last_seen_at REAL NOT NULL,
    authenticated_at REAL NOT NULL,
    absolute_expires_at REAL NOT NULL,
    revoked_at REAL
);
CREATE TABLE IF NOT EXISTS sign_in_transactions (
    state_hash TEXT PRIMARY KEY,
    browser_hash TEXT NOT NULL,
    provider TEXT NOT NULL,
    nonce TEXT NOT NULL,
    verifier TEXT NOT NULL,
    invitation TEXT,
    return_to TEXT NOT NULL,
    expires_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS unlock_pins (
    account_id TEXT PRIMARY KEY REFERENCES accounts(id),
    salt BLOB NOT NULL,
    hash BLOB NOT NULL,
    set_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS unlock_credentials (
    id BLOB PRIMARY KEY,
    account_id TEXT NOT NULL REFERENCES accounts(id),
    public_key BLOB NOT NULL,
    algorithm INTEGER NOT NULL,
    sign_count INTEGER NOT NULL,
    created_at REAL NOT NULL,
    last_used_at REAL
);
CREATE TABLE IF NOT EXISTS sign_in_tabs (
    session_id TEXT NOT NULL,
    tab TEXT NOT NULL,
    away_at REAL,
    seen_at REAL NOT NULL,
    last_seq INTEGER,
    PRIMARY KEY (session_id, tab)
);
CREATE TABLE IF NOT EXISTS password_credentials (
    account_id TEXT PRIMARY KEY REFERENCES accounts(id),
    email TEXT NOT NULL UNIQUE,
    salt BLOB NOT NULL,
    hash BLOB NOT NULL,
    scrypt_n INTEGER NOT NULL,
    scrypt_r INTEGER NOT NULL,
    scrypt_p INTEGER NOT NULL,
    created_at REAL NOT NULL,
    last_used_at REAL
);
CREATE TABLE IF NOT EXISTS invitations (
    id TEXT PRIMARY KEY,
    token_hash TEXT NOT NULL UNIQUE,
    owner INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    expires_at REAL NOT NULL,
    used_at REAL,
    used_by TEXT,
    revoked_at REAL
);
CREATE TABLE IF NOT EXISTS password_resets (
    id TEXT PRIMARY KEY,
    account_id TEXT NOT NULL REFERENCES accounts(id),
    token_hash TEXT NOT NULL UNIQUE,
    created_at REAL NOT NULL,
    expires_at REAL NOT NULL,
    used_at REAL,
    revoked_at REAL
);
"""

# Added to `sign_in_sessions` after it first shipped, so they arrive by migration.
_SESSION_LOCK_COLUMNS: Final = {
    "unlocked_at": "REAL",
    "active_at": "REAL",
    "away_at": "REAL",
    "pin_failures": "INTEGER NOT NULL DEFAULT 0",
    "pin_wait_until": "REAL",
    "challenge": "TEXT",
    "challenge_purpose": "TEXT",
    "challenge_expires_at": "REAL",
}


def lock_after_seconds() -> float:
    """How long the app may go unused, or stay in the background, before it locks."""
    raw = os.getenv("THERAPY_APP_LOCK_AFTER_SECONDS", "")
    try:
        value = float(raw)
    except ValueError:
        return DEFAULT_LOCK_AFTER_SECONDS
    return value if value > 0 else DEFAULT_LOCK_AFTER_SECONDS


class NotInvited(Exception):
    """An identity the catalog does not know arrived without an invitation."""


class InvitationUnusable(Exception):
    """The invitation is unknown, used, expired or revoked."""

    def __init__(self, state: InvitationState) -> None:
        super().__init__(state)
        self.state: InvitationState = state


class AccountDisabled(Exception):
    """The owner switched this account off."""


class ErasePending(Exception):
    """The account is being erased, so it stays off."""


class LegacyRootTaken(Exception):
    """The owner's existing data is already bound to an account."""


class EmailTaken(Exception):
    """An account already signs in with this email address."""


class PinMissing(Exception):
    """Without a PIN, a device that drops its fingerprint or face can only sign in again."""


class ResetUnusable(Exception):
    """The password-reset link is unknown, used, expired or superseded."""

    def __init__(self, state: ResetState) -> None:
        super().__init__(state)
        self.state: ResetState = state


@dataclass(frozen=True, slots=True)
class PasswordAccount:
    account_id: str
    password: PasswordHash
    disabled: bool


@dataclass(frozen=True, slots=True)
class SignedIn:
    """The account a request acts for."""

    account_id: str
    session_id: str
    data_dir: Path | None
    """The account's data root; ``None`` is the legacy root (``THERAPY_DATA_DIR``)."""
    is_owner: bool
    locked: bool = False
    """The account has an app lock and this sign-in must unlock it before use."""
    unlocked_at: float | None = None
    recently_unlocked: bool = False
    """Signed in or unlocked within ``RECENT_UNLOCK_SECONDS``."""


@dataclass(frozen=True, slots=True)
class PinOutcome:
    state: Literal["unlocked", "wrong", "wait", "no_pin", "signed_out"]
    retry_after: int = 0


@dataclass(frozen=True, slots=True)
class StoredPasskey:
    public_key: bytes
    algorithm: int
    sign_count: int


@dataclass(frozen=True, slots=True)
class _SessionLock:
    account_id: str
    protected: bool
    unlocked_at: float | None
    active_at: float | None
    away_at: float | None
    pin_failures: int
    pin_wait_until: float | None


@dataclass(frozen=True, slots=True)
class Account:
    id: str
    owner: bool
    created_at: float
    disabled: bool
    emails: tuple[str, ...]
    erase_interrupted: bool = False
    erase_pending: bool = False


@dataclass(frozen=True, slots=True)
class Invitation:
    id: str
    owner: bool
    created_at: float
    expires_at: float
    state: InvitationState


@dataclass(frozen=True, slots=True)
class Transaction:
    provider: str
    nonce: str
    verifier: str
    invitation: str | None
    return_to: str


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def new_account_id() -> str:
    return f"acct_{secrets.token_hex(16)}"


def default_data_dir() -> Path:
    return Path(os.getenv("THERAPY_DATA_DIR", "./data"))


class Catalog:
    """The account catalog of one deployment data directory."""

    def __init__(
        self,
        data_dir: Path,
        *,
        now: Callable[[], float] = time.time,
        lock_after_seconds: float | None = None,
    ) -> None:
        check_compatibility(data_dir)
        self.directory = data_dir / CATALOG_DIRECTORY
        self.path = self.directory / CATALOG_NAME
        self._now = now
        self._lock_after = lock_after_seconds
        self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        with self._connect() as connection:
            _enter_wal(connection)
            connection.executescript(_SCHEMA)
        # Two processes or threads may open the catalog at once; one migrates.
        with self._write() as connection:
            columns = {
                row[1] for row in connection.execute("PRAGMA table_info(accounts)")
            }
            if "disabled_at" not in columns:
                connection.execute("ALTER TABLE accounts ADD COLUMN disabled_at REAL")
            if "erase_suspended_at" not in columns:
                connection.execute(
                    "ALTER TABLE accounts ADD COLUMN erase_suspended_at REAL"
                )
            if "erase_pending_at" not in columns:
                connection.execute(
                    "ALTER TABLE accounts ADD COLUMN erase_pending_at REAL"
                )
                connection.execute(
                    "UPDATE accounts SET erase_pending_at = erase_suspended_at"
                    " WHERE erase_suspended_at IS NOT NULL"
                )
            if "erase_interrupted_at" not in columns:
                connection.execute(
                    "ALTER TABLE accounts ADD COLUMN erase_interrupted_at REAL"
                )
            # Earlier versions released a member after an interrupted erase.
            connection.execute(
                "UPDATE accounts SET erase_pending_at = erase_interrupted_at,"
                " erase_suspended_at = CASE WHEN disabled_at IS NULL"
                " THEN erase_interrupted_at END,"
                " disabled_at = COALESCE(disabled_at, erase_interrupted_at)"
                " WHERE erase_pending_at IS NULL AND erase_interrupted_at IS NOT NULL"
                " AND id NOT IN (SELECT account_id FROM legacy_root)"
            )
            columns = {
                row[1]
                for row in connection.execute("PRAGMA table_info(sign_in_sessions)")
            }
            for column, kind in _SESSION_LOCK_COLUMNS.items():
                if column not in columns:
                    connection.execute(
                        f"ALTER TABLE sign_in_sessions ADD COLUMN {column} {kind}"
                    )
            tab_columns = {
                row[1] for row in connection.execute("PRAGMA table_info(sign_in_tabs)")
            }
            if "last_seq" not in tab_columns:
                connection.execute("ALTER TABLE sign_in_tabs ADD COLUMN last_seq INTEGER")
            if "unlocked_at" not in columns:
                connection.execute(
                    "UPDATE sign_in_sessions SET unlocked_at = authenticated_at"
                )

    @contextmanager
    def _connect(self) -> Generator[sqlite3.Connection]:
        with closing(
            sqlite3.connect(self.path, timeout=10, isolation_level=None)
        ) as connection:
            connection.execute("PRAGMA foreign_keys = ON")
            yield connection

    @contextmanager
    def _write(self) -> Generator[sqlite3.Connection]:
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                yield connection
            except BaseException:
                connection.execute("ROLLBACK")
                raise
            connection.execute("COMMIT")

    def owner_account(self) -> str | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT account_id FROM legacy_root WHERE id = 1"
            ).fetchone()
        return None if row is None else str(row[0])

    def account_root(self, account_id: str) -> Path | None:
        """The account's data root, or ``None`` for the legacy root."""
        with self._connect() as connection:
            known = connection.execute(
                "SELECT 1 FROM accounts WHERE id = ?", (account_id,)
            )
            if known.fetchone() is None:
                raise KeyError(account_id)
            bound = connection.execute(
                "SELECT 1 FROM legacy_root WHERE account_id = ?", (account_id,)
            ).fetchone()
        return None if bound is not None else self.directory / account_id

    def active_account_root(self, account_id: str) -> Path | None:
        """``account_root`` for an account neither disabled nor marked for erase."""
        with self._connect() as connection:
            active = connection.execute(
                "SELECT 1 FROM accounts WHERE id = ?"
                " AND disabled_at IS NULL AND erase_pending_at IS NULL",
                (account_id,),
            ).fetchone()
        if active is None:
            raise KeyError(account_id)
        return self.account_root(account_id)

    def member_accounts(self) -> list[tuple[str, Path]]:
        """Every invited account and its data root; the owner's is the legacy root."""
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT id FROM accounts WHERE disabled_at IS NULL AND id NOT IN"
                " (SELECT account_id FROM legacy_root) ORDER BY created_at, id"
            ).fetchall()
        return [(str(row[0]), self.directory / str(row[0])) for row in rows]

    def accounts(self) -> list[Account]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT a.id, l.account_id IS NOT NULL, a.created_at, a.disabled_at,"
                " group_concat(m.email, ' '), a.erase_interrupted_at, a.erase_pending_at"
                " FROM accounts a LEFT JOIN legacy_root l ON l.account_id = a.id"
                " LEFT JOIN (SELECT account_id, email FROM sign_in_methods"
                " UNION ALL SELECT account_id, email FROM password_credentials) m"
                " ON m.account_id = a.id"
                " GROUP BY a.id ORDER BY a.created_at, a.id"
            ).fetchall()
        return [
            Account(
                id=str(row[0]),
                owner=bool(row[1]),
                created_at=float(row[2]),
                disabled=row[3] is not None,
                emails=tuple(str(row[4]).split()) if row[4] else (),
                erase_interrupted=row[5] is not None,
                erase_pending=row[6] is not None,
            )
            for row in rows
        ]

    def disable_account(self, account_id: str) -> bool:
        """Switch an invited account off and end every session it has.

        Its data stays; nothing runs for it and nobody signs in to it again.
        Returns ``False`` when it was already off.
        """
        with self._write() as connection:
            row = connection.execute(
                "SELECT a.disabled_at, l.account_id IS NOT NULL, a.erase_suspended_at"
                " FROM accounts a"
                " LEFT JOIN legacy_root l ON l.account_id = a.id WHERE a.id = ?",
                (account_id,),
            ).fetchone()
            if row is None:
                raise KeyError(account_id)
            if row[1]:
                raise ValueError("the owner's account cannot be disabled")
            if row[2] is not None:
                # The owner's switch takes over the suspension. The erase is
                # still pending and must survive a crash.
                connection.execute(
                    "UPDATE accounts SET erase_suspended_at = NULL WHERE id = ?",
                    (account_id,),
                )
            connection.execute(
                "DELETE FROM sign_in_tabs WHERE session_id IN"
                " (SELECT id FROM sign_in_sessions WHERE account_id = ?)",
                (account_id,),
            )
            connection.execute(
                "DELETE FROM sign_in_sessions WHERE account_id = ?", (account_id,)
            )
            if row[0] is not None and row[2] is None:
                return False
            connection.execute(
                "UPDATE accounts SET disabled_at = ? WHERE id = ?",
                (self._now(), account_id),
            )
        return True

    def enable_account(self, account_id: str) -> bool:
        """Switch an invited account the owner disabled back on.

        Returns ``False`` when it was already on. An account with an erase
        pending stays off.
        """
        with self._write() as connection:
            row = connection.execute(
                "SELECT disabled_at, erase_pending_at FROM accounts WHERE id = ?",
                (account_id,),
            ).fetchone()
            if row is None:
                raise KeyError(account_id)
            if row[1] is not None:
                raise ErasePending
            if row[0] is None:
                return False
            connection.execute(
                "UPDATE accounts SET disabled_at = NULL WHERE id = ?", (account_id,)
            )
        return True

    def suspend_account(self, account_id: str) -> bool:
        """Mark an invited account's erase and suspend its sign-ins while it runs.

        Returns whether this erase made the mark. An owner disable stays in effect
        if the erase later fails.
        """
        with self._write() as connection:
            row = connection.execute(
                "SELECT a.erase_pending_at, l.account_id IS NOT NULL FROM accounts a"
                " LEFT JOIN legacy_root l ON l.account_id = a.id WHERE a.id = ?",
                (account_id,),
            ).fetchone()
            if row is None:
                raise KeyError(account_id)
            if row[1]:
                raise ValueError("the owner's account cannot be disabled")
            if row[0] is not None:
                return False
            now = self._now()
            connection.execute(
                "UPDATE accounts SET"
                " erase_suspended_at = CASE WHEN disabled_at IS NULL THEN ? END,"
                " disabled_at = COALESCE(disabled_at, ?), erase_pending_at = ?"
                " WHERE id = ?",
                (now, now, now, account_id),
            )
        return True

    def interrupted_erases(self) -> list[str]:
        """Accounts with an erase mark, including those the owner disabled."""
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT id FROM accounts WHERE erase_pending_at IS NOT NULL"
                " ORDER BY created_at, id"
            ).fetchall()
        return [str(row[0]) for row in rows]

    def mark_erase_interrupted(self, account_id: str) -> bool:
        """Commit the owner's notice while keeping the pending erase and suspension."""
        with self._write() as connection:
            return bool(
                connection.execute(
                    "UPDATE accounts SET erase_interrupted_at ="
                    " COALESCE(erase_interrupted_at, ?)"
                    " WHERE id = ? AND erase_pending_at IS NOT NULL",
                    (self._now(), account_id),
                ).rowcount
            )

    def forget_account(self, account_id: str) -> None:
        """Remove every record of an invited account; its invitation stays, unlinked."""
        with self._write() as connection:
            row = connection.execute(
                "SELECT l.account_id IS NOT NULL FROM accounts a"
                " LEFT JOIN legacy_root l ON l.account_id = a.id WHERE a.id = ?",
                (account_id,),
            ).fetchone()
            if row is None:
                raise KeyError(account_id)
            if row[0]:
                raise ValueError("the owner's account cannot be removed")
            for table in (
                "password_resets",
                "unlock_credentials",
                "unlock_pins",
                "password_credentials",
                "sign_in_sessions",
                "sign_in_methods",
            ):
                connection.execute(
                    f"DELETE FROM {table} WHERE account_id = ?",  # noqa: S608
                    (account_id,),
                )
            connection.execute(
                "UPDATE invitations SET used_by = NULL WHERE used_by = ?",
                (account_id,),
            )
            connection.execute("DELETE FROM accounts WHERE id = ?", (account_id,))
        self.notify_account_removed(account_id)

    @staticmethod
    def notify_account_removed(account_id: str) -> None:
        event = SessionTransition(installation_id=None, account_id=account_id)
        for extension in get_extensions():
            if extension.on_account_removed is not None:
                extension.on_account_removed(event)

    def create_invitation(
        self, *, ttl_seconds: float, owner: bool = False
    ) -> tuple[str, Invitation]:
        """Mint a single-use invitation; its secret token is returned only here."""
        token = secrets.token_urlsafe(32)
        now = self._now()
        invitation = Invitation(
            id=secrets.token_hex(8),
            owner=owner,
            created_at=now,
            expires_at=now + ttl_seconds,
            state="pending",
        )
        with self._write() as connection:
            if owner and _legacy_bound(connection):
                raise LegacyRootTaken
            connection.execute(
                "INSERT INTO invitations (id, token_hash, owner, created_at, expires_at)"
                " VALUES (?, ?, ?, ?, ?)",
                (invitation.id, _digest(token), int(owner), now, invitation.expires_at),
            )
        return token, invitation

    def inspect_invitation(self, token: str) -> InvitationState:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT expires_at, used_at, revoked_at FROM invitations WHERE token_hash = ?",
                (_digest(token),),
            ).fetchone()
        return self._state(row)

    def invitations(self) -> list[Invitation]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT id, owner, created_at, expires_at, used_at, revoked_at FROM invitations"
                " ORDER BY created_at"
            ).fetchall()
        return [
            Invitation(
                id=str(row[0]),
                owner=bool(row[1]),
                created_at=float(row[2]),
                expires_at=float(row[3]),
                state=self._state(row[3:]),
            )
            for row in rows
        ]

    def revoke_invitation(self, invitation_id: str) -> bool:
        with self._write() as connection:
            cursor = connection.execute(
                "UPDATE invitations SET revoked_at = ?"
                " WHERE id = ? AND used_at IS NULL AND revoked_at IS NULL",
                (self._now(), invitation_id),
            )
        return cursor.rowcount == 1

    def _state(self, row: Sequence[Any] | None) -> InvitationState:
        if row is None:
            return "unknown"
        expires_at, used_at, revoked_at = row
        if revoked_at is not None:
            return "revoked"
        if used_at is not None:
            return "used"
        if self._now() >= float(expires_at):
            return "expired"
        return "pending"

    def sign_in_with_provider(
        self, issuer: str, subject: str, email: str | None, *, invitation: str | None
    ) -> str:
        """Return the account of a verified provider identity.

        A known ``issuer + subject`` signs in to its account and leaves any
        invitation unused. An unknown one whose ``email``, which the provider
        must have verified, is a password account's address joins that account
        if it has no provider identity yet, and also leaves any invitation
        unused. Otherwise it needs a pending invitation, which creates its
        account.
        """
        now = self._now()
        with self._write() as connection:
            known = connection.execute(
                "SELECT m.account_id, a.disabled_at FROM sign_in_methods m"
                " JOIN accounts a ON a.id = m.account_id"
                " WHERE m.provider_issuer = ? AND m.provider_subject = ?",
                (issuer, subject),
            ).fetchone()
            if known is not None and known[1] is not None:
                raise AccountDisabled
            if known is not None:
                connection.execute(
                    "UPDATE sign_in_methods SET last_used_at = ?"
                    " WHERE provider_issuer = ? AND provider_subject = ?",
                    (now, issuer, subject),
                )
                return str(known[0])
            linked = self._link_password_account(
                connection, issuer, subject, email, now
            )
            if linked is not None:
                return linked
            invitation_id, owner = self._pending_invitation(connection, invitation)
            account_id = new_account_id()
            connection.execute(
                "INSERT INTO accounts (id, created_at) VALUES (?, ?)", (account_id, now)
            )
            connection.execute(
                "INSERT INTO sign_in_methods"
                " (account_id, provider_issuer, provider_subject, email, created_at, last_used_at)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (account_id, issuer, subject, email, now, now),
            )
            self._admit(connection, account_id, invitation_id, owner=owner, now=now)
        return account_id

    def _link_password_account(
        self,
        connection: sqlite3.Connection,
        issuer: str,
        subject: str,
        email: str | None,
        now: float,
    ) -> str | None:
        address = (email or "").strip().lower()
        if not address:
            return None
        row = connection.execute(
            "SELECT p.account_id, a.disabled_at, a.erase_pending_at"
            " FROM password_credentials p JOIN accounts a ON a.id = p.account_id"
            " WHERE lower(p.email) = ?"
            " AND NOT EXISTS (SELECT 1 FROM sign_in_methods m"
            " WHERE m.account_id = p.account_id)",
            (address,),
        ).fetchone()
        if row is None:
            return None
        if row[2] is not None:
            raise ErasePending
        if row[1] is not None:
            raise AccountDisabled
        account_id = str(row[0])
        connection.execute(
            "INSERT INTO sign_in_methods"
            " (account_id, provider_issuer, provider_subject, email, created_at, last_used_at)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (account_id, issuer, subject, email, now, now),
        )
        return account_id

    def _pending_invitation(
        self, connection: sqlite3.Connection, invitation: str | None
    ) -> tuple[str, bool]:
        """The id of a usable invitation, and whether it is the owner's claim."""
        if invitation is None:
            raise NotInvited
        row = connection.execute(
            "SELECT id, owner, expires_at, used_at, revoked_at FROM invitations"
            " WHERE token_hash = ?",
            (_digest(invitation),),
        ).fetchone()
        state = self._state(None if row is None else row[2:])
        if row is None or state != "pending":
            raise InvitationUnusable(state)
        owner = bool(row[1])
        if owner and _legacy_bound(connection):
            raise LegacyRootTaken
        return str(row[0]), owner

    def _admit(
        self,
        connection: sqlite3.Connection,
        account_id: str,
        invitation_id: str,
        *,
        owner: bool,
        now: float,
    ) -> None:
        """Use the invitation up and give the new account its data root."""
        if owner:
            connection.execute(
                "INSERT INTO legacy_root (id, account_id, bound_at) VALUES (1, ?, ?)",
                (account_id, now),
            )
            connection.execute(
                "UPDATE invitations SET revoked_at = ?"
                " WHERE owner = 1 AND id != ? AND used_at IS NULL AND revoked_at IS NULL",
                (now, invitation_id),
            )
        connection.execute(
            "UPDATE invitations SET used_at = ?, used_by = ? WHERE id = ?",
            (now, account_id, invitation_id),
        )
        if not owner:
            (self.directory / account_id).mkdir(mode=0o700)

    def register_with_password(
        self, email: str, password: PasswordHash, *, invitation: str | None
    ) -> str:
        """Create an account that signs in with ``email`` and a password.

        Admission is Google's: a pending invitation, used up here. The
        invitation is checked before the address, so only someone holding one
        learns that an address is taken, and the invitation stays unused.
        """
        email = email.strip().lower()
        now = self._now()
        with self._write() as connection:
            invitation_id, owner = self._pending_invitation(connection, invitation)
            taken = connection.execute(
                "SELECT 1 FROM password_credentials WHERE email = ?"
                " UNION ALL SELECT 1 FROM sign_in_methods WHERE lower(email) = ?",
                (email, email),
            ).fetchone()
            if taken is not None:
                raise EmailTaken
            account_id = new_account_id()
            connection.execute(
                "INSERT INTO accounts (id, created_at) VALUES (?, ?)", (account_id, now)
            )
            connection.execute(
                "INSERT INTO password_credentials (account_id, email, salt, hash,"
                " scrypt_n, scrypt_r, scrypt_p, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    account_id,
                    email,
                    password.salt,
                    password.digest,
                    password.n,
                    password.r,
                    password.p,
                    now,
                ),
            )
            self._admit(connection, account_id, invitation_id, owner=owner, now=now)
        return account_id

    def password_account(self, email: str) -> PasswordAccount | None:
        email = email.strip().lower()
        with self._connect() as connection:
            row = connection.execute(
                "SELECT p.account_id, p.salt, p.hash, p.scrypt_n, p.scrypt_r,"
                " p.scrypt_p, a.disabled_at FROM password_credentials p"
                " JOIN accounts a ON a.id = p.account_id WHERE p.email = ?",
                (email,),
            ).fetchone()
        if row is None:
            return None
        return PasswordAccount(
            account_id=str(row[0]),
            password=PasswordHash(
                bytes(row[1]), bytes(row[2]), int(row[3]), int(row[4]), int(row[5])
            ),
            disabled=row[6] is not None,
        )

    def note_password_use(self, account_id: str) -> None:
        with self._write() as connection:
            connection.execute(
                "UPDATE password_credentials SET last_used_at = ? WHERE account_id = ?",
                (self._now(), account_id),
            )

    def create_password_reset(self, email: str) -> str | None:
        """Mint a reset link's token for an active account with a password.

        Returns ``None`` for any other address. Earlier unused links of the
        account stop working; the secret token is returned only here.
        """
        email = email.strip().lower()
        token = secrets.token_urlsafe(32)
        now = self._now()
        with self._write() as connection:
            connection.execute(
                "DELETE FROM password_resets WHERE expires_at <= ?",
                (now - _RESET_KEPT_SECONDS,),
            )
            row = connection.execute(
                "SELECT p.account_id FROM password_credentials p"
                " JOIN accounts a ON a.id = p.account_id"
                " WHERE p.email = ? AND a.disabled_at IS NULL",
                (email,),
            ).fetchone()
            if row is None:
                return None
            account_id = str(row[0])
            connection.execute(
                "UPDATE password_resets SET revoked_at = ?"
                " WHERE account_id = ? AND used_at IS NULL AND revoked_at IS NULL",
                (now, account_id),
            )
            connection.execute(
                "INSERT INTO password_resets"
                " (id, account_id, token_hash, created_at, expires_at)"
                " VALUES (?, ?, ?, ?, ?)",
                (
                    secrets.token_hex(8),
                    account_id,
                    _digest(token),
                    now,
                    now + PASSWORD_RESET_SECONDS,
                ),
            )
        return token

    def inspect_password_reset(self, token: str) -> ResetState:
        with self._connect() as connection:
            return self._reset_state(_password_reset(connection, token))[0]

    def complete_password_reset(
        self, token: str, password: PasswordHash
    ) -> tuple[str, str]:
        """Use up a reset link: set the new password and end every sign-in.

        Returns the account and its address; raises ``ResetUnusable`` when
        the link cannot be used.
        """
        now = self._now()
        with self._write() as connection:
            row = _password_reset(connection, token)
            state, account_id, email = self._reset_state(row)
            if state != "valid":
                raise ResetUnusable(state)
            connection.execute(
                "UPDATE password_credentials SET salt = ?, hash = ?, scrypt_n = ?,"
                " scrypt_r = ?, scrypt_p = ? WHERE account_id = ?",
                (
                    password.salt,
                    password.digest,
                    password.n,
                    password.r,
                    password.p,
                    account_id,
                ),
            )
            connection.execute(
                "UPDATE password_resets SET used_at = ? WHERE token_hash = ?",
                (now, _digest(token)),
            )
            connection.execute(
                "UPDATE sign_in_sessions SET revoked_at = ?"
                " WHERE account_id = ? AND revoked_at IS NULL",
                (now, account_id),
            )
        return account_id, email

    def _reset_state(self, row: Sequence[Any] | None) -> tuple[ResetState, str, str]:
        if row is None:
            return "invalid", "", ""
        account_id, email, expires_at, used_at, revoked_at, disabled_at = row
        if email is None or disabled_at is not None:
            return "invalid", "", ""
        if used_at is not None:
            return "used", "", ""
        # A newer link replaced it: to its holder, as good as expired.
        if revoked_at is not None or self._now() >= float(expires_at):
            return "expired", "", ""
        return "valid", str(account_id), str(email)

    def begin_transaction(
        self,
        *,
        provider: str,
        browser: str,
        nonce: str,
        verifier: str,
        invitation: str | None,
        return_to: str,
    ) -> str:
        """Record a sign-in in progress and return its ``state`` value."""
        state = secrets.token_urlsafe(32)
        now = self._now()
        with self._write() as connection:
            connection.execute(
                "DELETE FROM sign_in_transactions WHERE expires_at <= ?", (now,)
            )
            connection.execute(
                "INSERT INTO sign_in_transactions"
                " (state_hash, browser_hash, provider, nonce, verifier, invitation, return_to,"
                " expires_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    _digest(state),
                    _digest(browser),
                    provider,
                    nonce,
                    verifier,
                    invitation,
                    return_to,
                    now + TRANSACTION_SECONDS,
                ),
            )
        return state

    def take_transaction(self, state: str, *, browser: str) -> Transaction | None:
        """Consume a sign-in transaction started by this same browser."""
        with self._write() as connection:
            row = connection.execute(
                "SELECT provider, nonce, verifier, invitation, return_to, expires_at"
                " FROM sign_in_transactions WHERE state_hash = ? AND browser_hash = ?",
                (_digest(state), _digest(browser)),
            ).fetchone()
            if row is None:
                return None
            connection.execute(
                "DELETE FROM sign_in_transactions WHERE state_hash = ?",
                (_digest(state),),
            )
        if self._now() >= float(row[5]):
            return None
        return Transaction(
            provider=str(row[0]),
            nonce=str(row[1]),
            verifier=str(row[2]),
            invitation=None if row[3] is None else str(row[3]),
            return_to=str(row[4]),
        )

    def issue_session(self, account_id: str, *, method: str) -> str:
        """Start a sign-in session; its token is returned only here."""
        token = secrets.token_urlsafe(32)
        now = self._now()
        with self._write() as connection:
            connection.execute(
                "INSERT INTO sign_in_sessions"
                " (id, account_id, token_hash, method, created_at, last_seen_at,"
                " authenticated_at, absolute_expires_at, unlocked_at, active_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    secrets.token_hex(8),
                    account_id,
                    _digest(token),
                    method,
                    now,
                    now,
                    now,
                    now + ABSOLUTE_SESSION_SECONDS,
                    now,
                    now,
                ),
            )
        return token

    def resolve_session(self, token: str) -> SignedIn | None:
        return self._resolve_session(token, touch=True)

    def resolve_session_read_only(self, token: str) -> SignedIn | None:
        """Resolve validity and effective lock state without settling either clock."""
        return self._resolve_session(token, touch=False)

    def _resolve_session(self, token: str, *, touch: bool) -> SignedIn | None:
        now = self._now()
        token_hash = _digest(token)
        with self._connect() as connection:
            if not touch:
                connection.execute("BEGIN")
            row = connection.execute(
                "SELECT s.id, s.account_id, s.last_seen_at, s.absolute_expires_at, s.revoked_at,"
                " l.account_id IS NOT NULL, a.disabled_at"
                " FROM sign_in_sessions s JOIN accounts a ON a.id = s.account_id"
                " LEFT JOIN legacy_root l ON l.account_id = s.account_id"
                " WHERE s.token_hash = ?",
                (token_hash,),
            ).fetchone()
            if row is None:
                return None
            session_id, account_id, last_seen, absolute, revoked, is_owner, disabled = (
                row
            )
            if (
                revoked is not None
                or disabled is not None
                or now >= float(absolute)
                or now >= float(last_seen) + IDLE_SESSION_SECONDS
            ):
                return None
            if touch and now - float(last_seen) >= _LAST_SEEN_WRITE_SECONDS:
                connection.execute(
                    "UPDATE sign_in_sessions SET last_seen_at = ? WHERE token_hash = ?",
                    (now, token_hash),
                )
            lock = _session_lock(connection, str(session_id))
            if lock is None:
                return None
            locked = (
                self._settle_lock(connection, str(session_id), lock, now)
                if touch else lock.protected and self._lapsed(lock, now)
            )
        return SignedIn(
            account_id=str(account_id),
            session_id=str(session_id),
            data_dir=None if is_owner else self.directory / str(account_id),
            is_owner=bool(is_owner),
            locked=locked,
            unlocked_at=None if locked else lock.unlocked_at,
            recently_unlocked=not locked
            and lock.unlocked_at is not None
            and now - lock.unlocked_at < RECENT_UNLOCK_SECONDS,
        )

    def _lapsed(self, lock: _SessionLock, now: float) -> bool:
        limit = self._lock_after or lock_after_seconds()
        return (
            lock.unlocked_at is None
            or lock.active_at is None
            or now - lock.active_at >= limit
            or (lock.away_at is not None and now - lock.away_at >= limit)
        )

    def _settle_lock(
        self,
        connection: sqlite3.Connection,
        session_id: str,
        lock: _SessionLock,
        now: float,
    ) -> bool:
        """Lock a protected sign-in that lapsed, or note that it is in use."""
        if lock.protected and self._lapsed(lock, now):
            if lock.unlocked_at is not None:
                connection.execute(
                    "UPDATE sign_in_sessions SET unlocked_at = NULL WHERE id = ?",
                    (session_id,),
                )
            return True
        if lock.active_at is None:
            connection.execute(
                "UPDATE sign_in_sessions SET active_at = ? WHERE id = ?",
                (now, session_id),
            )
        return False

    def session_locked(self, session_id: str) -> bool:
        """Whether a sign-in takes no new work: ended, its account disabled, or locked.

        Reads only; asking is not use and keeps nothing unlocked.
        """
        now = self._now()
        with self._connect() as connection:
            row = connection.execute(
                "SELECT s.last_seen_at, s.absolute_expires_at, a.disabled_at"
                " FROM sign_in_sessions s JOIN accounts a ON a.id = s.account_id"
                " WHERE s.id = ? AND s.revoked_at IS NULL",
                (session_id,),
            ).fetchone()
            lock = _session_lock(connection, session_id)
        if row is None or lock is None:
            return True
        last_seen, absolute, disabled = row
        if (
            disabled is not None
            or now >= float(absolute)
            or now >= float(last_seen) + IDLE_SESSION_SECONDS
        ):
            return True
        return lock.protected and self._lapsed(lock, now)

    def note_use(self, session_id: str) -> bool:
        """A call of this sign-in was used; ``False`` if it is locked, which use never undoes."""
        if self.session_locked(session_id):
            return False
        now = self._now()
        with self._write() as connection:
            lock = _session_lock(connection, session_id)
            if lock is None or self._settle_lock(connection, session_id, lock, now):
                return False
            connection.execute(
                "UPDATE sign_in_sessions SET active_at = ? WHERE id = ?",
                (now, session_id),
            )
        return True

    def presence(
        self,
        session_id: str,
        *,
        visible: bool,
        tab: str = "",
        active: bool = False,
        seq: int | None = None,
    ) -> bool:
        """Record one tab going to the background or coming back; ``False`` if locked.

        Only use holds the lock off: a tap or key the page reports, or coming
        back to a tab within the limit. Requests and a page merely in view do
        not, and one tab in view does not clear another tab's time away.
        When a client sends a monotonic per-tab ``seq``, an older delayed event
        (such as a keepalive hide flushed after foreground return) is ignored.
        """
        now = self._now()
        with self._write() as connection:
            lock = _session_lock(connection, session_id)
            if lock is None:
                raise KeyError(session_id)
            if self._settle_lock(connection, session_id, lock, now):
                return False
            row = connection.execute(
                "SELECT away_at, last_seq FROM sign_in_tabs WHERE session_id = ? AND tab = ?",
                (session_id, tab),
            ).fetchone()
            away_at = None if row is None else row[0]
            last_seq = None if row is None else row[1]
            if seq is not None and last_seq is not None and seq < last_seq:
                return True
            if (visible or active) and away_at is not None and lock.protected:
                away_since = max(away_at, lock.unlocked_at or away_at)
                limit = self._lock_after or lock_after_seconds()
                if now - away_since >= limit:
                    # A returning foreground tab locks the sign-in (even if another tab is open),
                    # while a late background heartbeat from an expired hidden tab is rejected
                    # locally without locking another tab that is still actively sustaining the sign-in.
                    other_live_tab = False
                    if not visible:
                        unlocked_at = lock.unlocked_at or 0.0
                        other_live_tab = (
                            connection.execute(
                                "SELECT 1 FROM sign_in_tabs"
                                " WHERE session_id = ? AND tab != ?"
                                "   AND (away_at IS NULL OR MAX(away_at, ?) > ?)"
                                " LIMIT 1",
                                (session_id, tab, unlocked_at, now - limit),
                            ).fetchone()
                            is not None
                        )
                    if not other_live_tab:
                        connection.execute(
                            "UPDATE sign_in_sessions SET unlocked_at = NULL WHERE id = ?",
                            (session_id,),
                        )
                    return False
            next_seq = seq if seq is not None else last_seq
            next_away_at = None if visible else (now if active else (away_at or now))
            connection.execute(
                "INSERT INTO sign_in_tabs (session_id, tab, away_at, seen_at, last_seq)"
                " VALUES (?, ?, ?, ?, ?) ON CONFLICT (session_id, tab) DO UPDATE SET"
                " away_at = excluded.away_at, seen_at = excluded.seen_at,"
                " last_seq = excluded.last_seq",
                (session_id, tab, next_away_at, now, next_seq),
            )
            connection.execute(
                "DELETE FROM sign_in_tabs WHERE session_id = ? AND seen_at < ?",
                (session_id, now - _TAB_KEPT_SECONDS),
            )
            connection.execute(
                "UPDATE sign_in_sessions SET away_at = CASE WHEN EXISTS"
                " (SELECT 1 FROM sign_in_tabs WHERE session_id = ? AND away_at IS NULL)"
                " THEN NULL ELSE (SELECT max(away_at) FROM sign_in_tabs"
                " WHERE session_id = ?) END WHERE id = ?",
                (session_id, session_id, session_id),
            )
            if active or (visible and away_at is not None):
                connection.execute(
                    "UPDATE sign_in_sessions SET active_at = ? WHERE id = ?",
                    (now, session_id),
                )
        return True

    def lock(self, session_id: str) -> None:
        with self._write() as connection:
            connection.execute(
                "UPDATE sign_in_sessions SET unlocked_at = NULL WHERE id = ?",
                (session_id,),
            )

    def _unlocked_for_change(
        self, connection: sqlite3.Connection, session_id: str, now: float
    ) -> str:
        lock = _session_lock(connection, session_id)
        if lock is None:
            raise KeyError(session_id)
        if self._settle_lock(connection, session_id, lock, now):
            raise PermissionError("locked")
        if lock.unlocked_at is None or now - lock.unlocked_at >= RECENT_UNLOCK_SECONDS:
            raise PermissionError("unlock_required")
        connection.execute(
            "UPDATE sign_in_sessions SET active_at = ? WHERE id = ?",
            (now, session_id),
        )
        return lock.account_id

    def set_pin(self, session_id: str, pin: str) -> None:
        """Set the account's PIN from an unlocked sign-in."""
        if not _PIN.fullmatch(pin):
            raise ValueError("a PIN is 4 to 12 digits")
        salt, digest = hash_pin(pin)
        now = self._now()
        with self._write() as connection:
            account_id = self._unlocked_for_change(connection, session_id, now)
            connection.execute(
                "INSERT OR REPLACE INTO unlock_pins (account_id, salt, hash, set_at)"
                " VALUES (?, ?, ?, ?)",
                (account_id, salt, digest, now),
            )

    def unlock_with_pin(self, session_id: str, pin: str) -> PinOutcome:
        """Five wrong PINs wait fifteen minutes; five more end the sign-in."""
        now = self._now()
        with self._write() as connection:
            lock = _session_lock(connection, session_id)
            if lock is None:
                return PinOutcome("signed_out")
            stored = connection.execute(
                "SELECT salt, hash FROM unlock_pins WHERE account_id = ?",
                (lock.account_id,),
            ).fetchone()
            if stored is None:
                return PinOutcome("no_pin")
            if lock.pin_wait_until is not None and now < lock.pin_wait_until:
                return PinOutcome("wait", math.ceil(lock.pin_wait_until - now))
            if pin_matches(pin, bytes(stored[0]), bytes(stored[1])):
                self._mark_unlocked(connection, session_id, now)
                return PinOutcome("unlocked")
            failures = lock.pin_failures + 1
            if failures >= 2 * PIN_TRIES:
                connection.execute(
                    "UPDATE sign_in_sessions SET revoked_at = ? WHERE id = ?",
                    (now, session_id),
                )
                return PinOutcome("signed_out")
            connection.execute(
                "UPDATE sign_in_sessions SET pin_failures = ?, pin_wait_until = ?"
                " WHERE id = ?",
                (
                    failures,
                    now + PIN_WAIT_SECONDS if failures % PIN_TRIES == 0 else None,
                    session_id,
                ),
            )
        return PinOutcome("wrong")

    def _mark_unlocked(
        self, connection: sqlite3.Connection, session_id: str, now: float
    ) -> None:
        connection.execute(
            "UPDATE sign_in_sessions SET unlocked_at = ?, active_at = ?, away_at = NULL,"
            " pin_failures = 0, pin_wait_until = NULL WHERE id = ?",
            (now, now, session_id),
        )
        connection.execute(
            "UPDATE sign_in_tabs SET away_at = ? WHERE session_id = ? AND away_at IS NOT NULL",
            (now, session_id),
        )

    def new_challenge(self, session_id: str, purpose: str) -> str:
        challenge = secrets.token_urlsafe(32)
        with self._write() as connection:
            connection.execute(
                "UPDATE sign_in_sessions SET challenge = ?, challenge_purpose = ?,"
                " challenge_expires_at = ? WHERE id = ?",
                (challenge, purpose, self._now() + CHALLENGE_SECONDS, session_id),
            )
        return challenge

    def take_challenge(self, session_id: str, purpose: str) -> str | None:
        """The sign-in's outstanding challenge for ``purpose``, usable once."""
        with self._write() as connection:
            row = connection.execute(
                "SELECT challenge, challenge_purpose, challenge_expires_at"
                " FROM sign_in_sessions WHERE id = ?",
                (session_id,),
            ).fetchone()
            connection.execute(
                "UPDATE sign_in_sessions SET challenge = NULL, challenge_purpose = NULL,"
                " challenge_expires_at = NULL WHERE id = ?",
                (session_id,),
            )
        if row is None or row[0] is None or row[1] != purpose:
            return None
        if self._now() >= float(row[2]):
            return None
        return str(row[0])

    def add_passkey(
        self,
        session_id: str,
        credential_id: bytes,
        public_key: bytes,
        algorithm: int,
        sign_count: int,
    ) -> None:
        """Keep a fingerprint or face credential registered from an unlocked sign-in."""
        now = self._now()
        with self._write() as connection:
            account_id = self._unlocked_for_change(connection, session_id, now)
            try:
                connection.execute(
                    "INSERT INTO unlock_credentials"
                    " (id, account_id, public_key, algorithm, sign_count, created_at)"
                    " VALUES (?, ?, ?, ?, ?, ?)",
                    (credential_id, account_id, public_key, algorithm, sign_count, now),
                )
            except sqlite3.IntegrityError:
                raise ValueError("credential already registered") from None

    def passkey(self, account_id: str, credential_id: bytes) -> StoredPasskey | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT public_key, algorithm, sign_count FROM unlock_credentials"
                " WHERE id = ? AND account_id = ?",
                (credential_id, account_id),
            ).fetchone()
        if row is None:
            return None
        return StoredPasskey(bytes(row[0]), int(row[1]), int(row[2]))

    def passkey_ids(self, account_id: str) -> list[bytes]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT id FROM unlock_credentials WHERE account_id = ? ORDER BY created_at",
                (account_id,),
            ).fetchall()
        return [bytes(row[0]) for row in rows]

    def remove_passkey(self, session_id: str, credential_id: bytes) -> bool:
        """Forget one device's credential from an unlocked sign-in; ``False`` if there is none."""
        now = self._now()
        with self._write() as connection:
            account_id = self._unlocked_for_change(connection, session_id, now)
            removed = connection.execute(
                "DELETE FROM unlock_credentials WHERE id = ? AND account_id = ?",
                (credential_id, account_id),
            )
            if removed.rowcount == 0:
                return False
            pin = connection.execute(
                "SELECT 1 FROM unlock_pins WHERE account_id = ?", (account_id,)
            ).fetchone()
            if pin is None:
                raise PinMissing
        return True

    def unlock_with_passkey(
        self, session_id: str, credential_id: bytes, sign_count: int
    ) -> None:
        """Unlock once the credential's count moves forward from what is stored now."""
        now = self._now()
        with self._write() as connection:
            advanced = connection.execute(
                "UPDATE unlock_credentials SET sign_count = ?, last_used_at = ?"
                " WHERE id = ? AND account_id = (SELECT s.account_id"
                " FROM sign_in_sessions s JOIN accounts a ON a.id = s.account_id"
                " WHERE s.id = ? AND s.revoked_at IS NULL AND a.disabled_at IS NULL)"
                " AND (sign_count < ? OR (sign_count = 0 AND ? = 0))",
                (sign_count, now, credential_id, session_id, sign_count, sign_count),
            )
            if advanced.rowcount != 1:
                raise PermissionError("signed out, or the count went back")
            self._mark_unlocked(connection, session_id, now)

    def unlock_methods(self, account_id: str) -> tuple[bool, int]:
        """Whether the account has a PIN, and how many fingerprint or face credentials."""
        with self._connect() as connection:
            pin = connection.execute(
                "SELECT 1 FROM unlock_pins WHERE account_id = ?", (account_id,)
            ).fetchone()
            (credentials,) = connection.execute(
                "SELECT count(*) FROM unlock_credentials WHERE account_id = ?",
                (account_id,),
            ).fetchone()
        return pin is not None, int(credentials)

    def revoke_session(self, token: str) -> None:
        with self._write() as connection:
            connection.execute(
                "UPDATE sign_in_sessions SET revoked_at = ?"
                " WHERE token_hash = ? AND revoked_at IS NULL",
                (self._now(), _digest(token)),
            )


def _session_lock(
    connection: sqlite3.Connection, session_id: str
) -> _SessionLock | None:
    row = connection.execute(
        "SELECT s.account_id, s.unlocked_at, s.active_at, s.away_at, s.pin_failures,"
        " s.pin_wait_until,"
        " EXISTS (SELECT 1 FROM unlock_pins p WHERE p.account_id = s.account_id)"
        " OR EXISTS (SELECT 1 FROM unlock_credentials c WHERE c.account_id = s.account_id)"
        " FROM sign_in_sessions s WHERE s.id = ? AND s.revoked_at IS NULL",
        (session_id,),
    ).fetchone()
    if row is None:
        return None
    return _SessionLock(
        account_id=str(row[0]),
        unlocked_at=row[1],
        active_at=row[2],
        away_at=row[3],
        pin_failures=int(row[4]),
        pin_wait_until=row[5],
        protected=bool(row[6]),
    )


def _password_reset(connection: sqlite3.Connection, token: str) -> Any:
    return connection.execute(
        "SELECT r.account_id, p.email, r.expires_at, r.used_at, r.revoked_at,"
        " a.disabled_at FROM password_resets r JOIN accounts a ON a.id = r.account_id"
        " LEFT JOIN password_credentials p ON p.account_id = r.account_id"
        " WHERE r.token_hash = ?",
        (_digest(token),),
    ).fetchone()


def _legacy_bound(connection: sqlite3.Connection) -> bool:
    return (
        connection.execute("SELECT 1 FROM legacy_root WHERE id = 1").fetchone()
        is not None
    )


def _enter_wal(connection: sqlite3.Connection) -> None:
    """Switch to WAL; SQLite refuses at once, without waiting, when two openers race."""
    deadline = time.monotonic() + 10
    while True:
        try:
            connection.execute("PRAGMA journal_mode = WAL")
            return
        except sqlite3.OperationalError as error:
            if "locked" not in str(error) or time.monotonic() >= deadline:
                raise
            time.sleep(0.01)


_catalogs: dict[Path, Catalog] = {}


def member_accounts(data_dir: Path | None = None) -> list[tuple[str, Path]]:
    """The invited accounts of a deployment, without creating its catalog."""
    root = data_dir or default_data_dir()
    if not (root / CATALOG_DIRECTORY / CATALOG_NAME).exists():
        return []
    return catalog_for(root).member_accounts()


def deployment_root(data_root: Path) -> Path:
    """The deployment data directory an account's data root belongs to.

    What is not personal (model weights) is kept once per deployment rather
    than once per account.
    """
    data_root = data_root.resolve()
    catalog = data_root.parent
    if catalog.name == CATALOG_DIRECTORY and (catalog / CATALOG_NAME).exists():
        return catalog.parent
    return data_root


def root_account(data_root: Path) -> str | None:
    """The invited account whose data root this is; ``None`` for the owner's.

    A root shaped like an account's is never taken for the owner's: without a
    catalog that knows it as that account's, it is refused.
    """
    data_root = data_root.resolve()
    catalog = data_root.parent
    if catalog.name != CATALOG_DIRECTORY or not data_root.name.startswith("acct_"):
        return None
    if not (catalog / CATALOG_NAME).exists():
        raise ValueError(f"no catalog knows the account root {data_root}")
    try:
        known = catalog_for(catalog.parent).account_root(data_root.name)
    except KeyError:
        raise ValueError(
            f"the catalog does not know the account root {data_root}"
        ) from None
    if known is None or known.resolve() != data_root.resolve():
        raise ValueError(f"the catalog does not know the account root {data_root}")
    return data_root.name


def catalog_for(data_dir: Path | None = None) -> Catalog:
    """The catalog of ``data_dir`` (default ``THERAPY_DATA_DIR``), opened once per root."""
    root = (data_dir or default_data_dir()).resolve()
    catalog = _catalogs.get(root)
    if catalog is None:
        catalog = _catalogs.setdefault(root, Catalog(root))
    return catalog
