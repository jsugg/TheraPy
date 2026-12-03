"""Dormant authenticated deletion-request recorder, independent of backup keys."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import sqlite3
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import cast
from uuid import UUID, uuid4


class BackupRefused(RuntimeError):
    pass


@dataclass(frozen=True)
class BackupBinding:
    installation_id: str
    operation_id: str
    kind: str
    scope: str
    incarnation: str
    epoch: int
    mode: str
    policy_version: int

    def __post_init__(self) -> None:
        for value in (
            self.installation_id,
            self.operation_id,
            self.scope,
            self.incarnation,
        ):
            if str(UUID(value)) != value:
                raise ValueError("Noncanonical backup request identity")
        if self.kind not in {
            "delete_conversation",
            "delete_memory",
            "delete_link",
            "erase_all",
            "targeted_purge",
        }:
            raise ValueError("Unsupported backup request kind")
        if self.mode not in {
            "keep_knowledge",
            "remove_knowledge",
            "all",
            "matching",
            "memory",
            "link",
        }:
            raise ValueError("Unsupported backup request mode")
        if (
            type(self.epoch) is not int
            or self.epoch < 0
            or type(self.policy_version) is not int
            or self.policy_version < 1
        ):
            raise ValueError("Invalid backup policy or epoch")

    @property
    def encoded(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))

    @property
    def digest(self) -> str:
        return hashlib.sha256(self.encoded.encode()).hexdigest()

    def authenticate(self, server_id: str, auth_key: bytes) -> str:
        return _sign(auth_key, "request", server_id, self.digest)


@dataclass(frozen=True)
class BackupReceipt:
    server_id: str
    installation_id: str
    operation_id: str
    binding_digest: str
    receipt_id: str
    signature: str


def _sign(key: bytes, *fields: str) -> str:
    return hmac.new(
        key, json.dumps(fields, separators=(",", ":")).encode(), hashlib.sha256
    ).hexdigest()


def verify_receipt(
    receipt: BackupReceipt, binding: BackupBinding, *, server_id: str, auth_key: bytes
) -> bool:
    try:
        if str(UUID(receipt.receipt_id)) != receipt.receipt_id:
            return False
        if (
            not isinstance(cast(object, receipt.signature), str)
            or len(receipt.signature) != 64
            or any(
                character not in "0123456789abcdef" for character in receipt.signature
            )
        ):
            return False
    except (ValueError, TypeError, AttributeError):
        return False
    if (
        receipt.server_id,
        receipt.installation_id,
        receipt.operation_id,
        receipt.binding_digest,
    ) != (server_id, binding.installation_id, binding.operation_id, binding.digest):
        return False
    signature = _sign(
        auth_key,
        "receipt",
        server_id,
        binding.installation_id,
        binding.operation_id,
        binding.digest,
        receipt.receipt_id,
    )
    return hmac.compare_digest(receipt.signature, signature)


class BackupRecorder:
    def __init__(self, path: Path, *, server_id: str, auth_key: bytes) -> None:
        if str(UUID(server_id)) != server_id or not auth_key:
            raise ValueError(
                "Backup recorder requires an identity and authentication key"
            )
        self.path = path.resolve()
        self.server_id = server_id
        self._auth_key = auth_key

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, isolation_level=None, timeout=0.1)
        try:
            connection.execute("PRAGMA synchronous=FULL")
            connection.execute("BEGIN IMMEDIATE")
            existing = {
                row[0]
                for row in connection.execute(
                    "SELECT name FROM sqlite_schema WHERE type='table'"
                )
            }
            if not existing:
                connection.execute(
                    "CREATE TABLE backup_server(id INTEGER PRIMARY KEY CHECK(id=1), server_id TEXT NOT NULL)"
                )
                connection.execute(
                    "CREATE TABLE backup_requests(installation_id TEXT NOT NULL, operation_id TEXT NOT NULL, binding_json TEXT NOT NULL, binding_digest TEXT NOT NULL, receipt_id TEXT NOT NULL, PRIMARY KEY(installation_id,operation_id))"
                )
                connection.execute(
                    "INSERT INTO backup_server VALUES (1,?)", (self.server_id,)
                )
            elif not {"backup_server", "backup_requests"}.issubset(existing):
                raise BackupRefused("damaged_recorder_schema")
            server = connection.execute(
                "SELECT server_id FROM backup_server WHERE id=1"
            ).fetchone()
            if server is None or server[0] != self.server_id:
                raise BackupRefused("wrong_or_missing_server")
            connection.commit()
            return connection
        except BaseException:
            connection.close()
            raise

    def _authenticate(self, binding: BackupBinding, authentication: str) -> None:
        if not hmac.compare_digest(
            binding.authenticate(self.server_id, self._auth_key), authentication
        ):
            raise BackupRefused("authentication")

    def _receipt(self, binding: BackupBinding, receipt_id: str) -> BackupReceipt:
        return BackupReceipt(
            self.server_id,
            binding.installation_id,
            binding.operation_id,
            binding.digest,
            receipt_id,
            _sign(
                self._auth_key,
                "receipt",
                self.server_id,
                binding.installation_id,
                binding.operation_id,
                binding.digest,
                receipt_id,
            ),
        )

    def _stored(
        self, connection: sqlite3.Connection, binding: BackupBinding
    ) -> str | None:
        server = connection.execute(
            "SELECT server_id FROM backup_server WHERE id=1"
        ).fetchone()
        if server is None or server[0] != self.server_id:
            raise BackupRefused("wrong_server")
        row = connection.execute(
            "SELECT binding_json,binding_digest,receipt_id FROM backup_requests WHERE installation_id=? AND operation_id=?",
            (binding.installation_id, binding.operation_id),
        ).fetchone()
        if row is None:
            return None
        if row[:2] != (binding.encoded, binding.digest):
            raise BackupRefused("binding_mismatch")
        return row[2]

    def _durable(self) -> None:
        for path, flags in (
            (self.path, os.O_RDONLY),
            (self.path.parent, os.O_RDONLY | os.O_DIRECTORY),
        ):
            descriptor = os.open(path, flags | os.O_CLOEXEC | os.O_NOFOLLOW)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)

    def record(self, binding: BackupBinding, authentication: str) -> BackupReceipt:
        self._authenticate(binding, authentication)
        connection = None
        try:
            connection = self._connect()
            connection.execute("BEGIN IMMEDIATE")
            receipt_id = self._stored(connection, binding)
            if receipt_id is None:
                receipt_id = str(uuid4())
                connection.execute(
                    "INSERT OR IGNORE INTO backup_server VALUES (1,?)",
                    (self.server_id,),
                )
                connection.execute(
                    "INSERT INTO backup_requests VALUES (?,?,?,?,?)",
                    (
                        binding.installation_id,
                        binding.operation_id,
                        binding.encoded,
                        binding.digest,
                        receipt_id,
                    ),
                )
            connection.commit()
            self._durable()
            return self._receipt(binding, receipt_id)
        except (OSError, sqlite3.Error) as exc:
            raise BackupRefused("durability_unavailable") from exc
        finally:
            if connection is not None:
                connection.close()

    def lookup(
        self, binding: BackupBinding, authentication: str
    ) -> BackupReceipt | None:
        self._authenticate(binding, authentication)
        connection = None
        try:
            connection = self._connect()
            connection.execute("BEGIN")
            receipt_id = self._stored(connection, binding)
            if receipt_id is None:
                return None
            self._durable()
            return self._receipt(binding, receipt_id)
        except (OSError, sqlite3.Error) as exc:
            raise BackupRefused("durability_unavailable") from exc
        finally:
            if connection is not None:
                connection.close()
