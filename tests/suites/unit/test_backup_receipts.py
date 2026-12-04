from __future__ import annotations

import os
import sqlite3
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

import pytest

from therapy.backup_receipts import (
    BackupBinding,
    BackupRecorder,
    BackupRefused,
    verify_receipt,
)

KEY = b"synthetic-recorder-auth-key"
SERVER = str(uuid4())


def binding() -> BackupBinding:
    return BackupBinding(
        str(uuid4()),
        str(uuid4()),
        "delete_conversation",
        str(uuid4()),
        str(uuid4()),
        0,
        "remove_knowledge",
        1,
    )


def recorder(tmp_path: Path) -> BackupRecorder:
    return BackupRecorder(tmp_path / "recorder.sqlite3", server_id=SERVER, auth_key=KEY)


def test_backup_receipt_idempotent_fsync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    remote = recorder(tmp_path)
    request = binding()
    fsync = os.fsync
    synced: list[os.stat_result] = []

    def sync(fd: int) -> None:
        fsync(fd)
        synced.append(os.fstat(fd))

    monkeypatch.setattr(os, "fsync", sync)
    first = remote.record(request, request.authenticate(SERVER, KEY))
    assert verify_receipt(first, request, server_id=SERVER, auth_key=KEY)
    with sqlite3.connect(remote.path) as reader:
        assert reader.execute("SELECT COUNT(*) FROM backup_requests").fetchone()[0] == 1
        assert (
            reader.execute("SELECT binding_digest FROM backup_requests").fetchone()[0]
            == request.digest
        )
    assert len(synced) == 2
    assert os.path.samestat(synced[0], remote.path.stat())
    assert os.path.samestat(synced[1], remote.path.parent.stat())
    duplicate = recorder(tmp_path).record(request, request.authenticate(SERVER, KEY))
    assert duplicate == first
    assert (
        recorder(tmp_path).lookup(request, request.authenticate(SERVER, KEY)) == first
    )
    with sqlite3.connect(remote.path) as reader:
        assert reader.execute("SELECT COUNT(*) FROM backup_requests").fetchone()[0] == 1


@pytest.mark.parametrize(
    "cut", ["before_commit", "after_commit", "database_fsync", "parent_fsync"]
)
def test_receiver_crash_has_no_early_ack_and_resends_same_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cut: str
) -> None:
    remote = recorder(tmp_path)
    request = binding()
    connect = remote._connect  # pyright: ignore[reportPrivateUsage]
    fsync = os.fsync
    reached: list[str] = []

    class Connection:
        def __init__(self, connection: sqlite3.Connection) -> None:
            self.connection = connection

        def execute(
            self, sql: str, parameters: tuple[object, ...] = ()
        ) -> sqlite3.Cursor:
            return self.connection.execute(sql, parameters)

        def close(self) -> None:
            self.connection.close()

        def commit(self) -> None:
            reached.append("commit")
            if cut == "before_commit":
                raise OSError("synthetic receiver death")
            self.connection.commit()
            if cut == "after_commit":
                raise OSError("synthetic lost durable ACK")

    def sync(fd: int) -> None:
        is_parent = os.path.samestat(os.fstat(fd), remote.path.parent.stat())
        fsync(fd)
        if cut == ("parent_fsync" if is_parent else "database_fsync"):
            reached.append("fsync")
            raise OSError("synthetic failed durability acknowledgement")

    with monkeypatch.context() as patch:
        patch.setattr(remote, "_connect", lambda: Connection(connect()))
        patch.setattr(os, "fsync", sync)
        with pytest.raises(BackupRefused):
            remote.record(request, request.authenticate(SERVER, KEY))
    assert reached
    with sqlite3.connect(remote.path) as reader:
        count = reader.execute("SELECT COUNT(*) FROM backup_requests").fetchone()[0]
    assert count == (0 if cut == "before_commit" else 1)
    receipt = recorder(tmp_path).record(request, request.authenticate(SERVER, KEY))
    assert (
        recorder(tmp_path).lookup(request, request.authenticate(SERVER, KEY)) == receipt
    )
    assert verify_receipt(receipt, request, server_id=SERVER, auth_key=KEY)


@pytest.mark.parametrize("fault", ["binding", "auth", "server", "no_room"])
def test_recorder_refuses_mismatch_auth_server_and_no_room(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    remote = recorder(tmp_path)
    request = binding()
    original = request
    first = remote.record(request, request.authenticate(SERVER, KEY))
    if fault == "binding":
        request = replace(request, incarnation=str(uuid4()))
    elif fault == "server":
        remote = BackupRecorder(remote.path, server_id=str(uuid4()), auth_key=KEY)
    elif fault == "no_room":

        def full(fd: int) -> None:
            raise OSError(28, "synthetic no space")

        monkeypatch.setattr(os, "fsync", full)
    auth = "invalid" if fault == "auth" else request.authenticate(remote.server_id, KEY)
    with pytest.raises(BackupRefused):
        remote.record(request, auth)
    assert verify_receipt(first, original, server_id=SERVER, auth_key=KEY)
    with sqlite3.connect(remote.path) as reader:
        assert reader.execute("SELECT COUNT(*) FROM backup_requests").fetchone()[0] == 1
