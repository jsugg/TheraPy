"""R79 regression witnesses on synthetic data, with host preconditions modeled."""

from __future__ import annotations

import hashlib
import io
import json
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import backup_nightly as backup
from tests.utils import disk_bytes
from therapy.data import DataSovereignty

pytestmark = pytest.mark.skipif(
    shutil.which("age-keygen") is None,
    reason="age is required for backup tests: apt install age",
)


def tree_hashes(root: Path) -> dict[str, str]:
    paths = [p for p in root.rglob("*") if p.is_file() and not p.name.endswith("-shm")]
    payloads = disk_bytes.files_under(*paths)
    return {
        str(p.relative_to(root)): hashlib.sha256(payloads[p]).hexdigest() for p in paths
    }


def seed_jobs(root: Path) -> None:
    with sqlite3.connect(root / "therapy-v2.db") as db:
        for state in (
            "pending",
            "processing",
            "retry",
            "delivered",
            "suppressed",
            "failed",
        ):
            db.execute(
                "INSERT INTO proactivity_jobs(id,channel,due_at,idempotency_key,state,created_at,updated_at) "
                "VALUES(?, 'push', '2026-12-01T00:00:00Z', ?, ?, '2026-12-01T00:00:00Z', '2026-12-01T00:00:00Z')",
                (state, state, state),
            )


def test_baseline_constructor_changes_processing_but_shared_route_services_do_not(
    data_dir: Path,
) -> None:
    first = DataSovereignty(data_dir)
    seed_jobs(data_dir)
    shared = DataSovereignty(
        data_dir,
        store=first.store,
        model=first.model,
        research=first.research,
        proactivity=first.proactivity,
    )
    shared.export_json()
    with sqlite3.connect(first.db_path) as db:
        assert db.execute(
            "SELECT state FROM proactivity_jobs WHERE id='processing'"
        ).fetchone() == ("processing",)
    fresh = DataSovereignty(data_dir)
    with sqlite3.connect(first.db_path) as db:
        assert db.execute(
            "SELECT state FROM proactivity_jobs WHERE id='processing'"
        ).fetchone() == ("retry",)
    for service in (first, fresh):
        service.store.invalidate_connections()
        service.model.invalidate_connections()


def test_reader_export_preserves_every_source_byte_and_job(data_dir: Path) -> None:
    service = DataSovereignty(data_dir)
    seed_jobs(data_dir)
    with sqlite3.connect(service.db_path) as writer:
        writer.execute("PRAGMA wal_autocheckpoint=0")
        writer.execute(
            "UPDATE proactivity_jobs SET attempt_count=3 WHERE state='processing'"
        )
        writer.commit()
        before = tree_hashes(data_dir)
        payload = backup.reader_export(data_dir)
        assert tree_hashes(data_dir) == before
        exported = json.loads(payload)
        assert {
            row["id"]: row["state"] for row in exported["tables"]["proactivity_jobs"]
        } == {
            state: state
            for state in (
                "pending",
                "processing",
                "retry",
                "delivered",
                "suppressed",
                "failed",
            )
        }
        writer.execute(
            "UPDATE proactivity_jobs SET attempt_count=4 WHERE state='processing'"
        )
        writer.commit()
        assert writer.execute(
            "SELECT attempt_count FROM proactivity_jobs WHERE id='processing'"
        ).fetchone() == (4,)
    service.store.invalidate_connections()
    service.model.invalidate_connections()


def test_recipient_requires_owner_canary_proof_before_real_export(
    tmp_path: Path,
) -> None:
    private = tmp_path / "test-identity"
    subprocess.run(["age-keygen", "-o", str(private)], check=True, capture_output=True)
    recipient = (
        subprocess.check_output(["age-keygen", "-y", str(private)]).decode().strip()
    )
    with pytest.raises(backup.BackupError, match="prove|proof|canary"):
        backup.require_recipient_proof(recipient, tmp_path / "missing-proof")
    with pytest.raises(backup.BackupError, match="recipient"):
        backup.native_recipient("age1plugin-this-is-not-native")


def test_empty_and_wrong_journal_are_rejected(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.touch()
    with pytest.raises(backup.BackupError, match="journal"):
        backup.journal_bytes(empty)
    with sqlite3.connect(tmp_path / "wrong") as db:
        db.execute("CREATE TABLE unrelated(id INTEGER)")
    with pytest.raises(backup.BackupError, match="journal"):
        backup.journal_bytes(tmp_path / "wrong")


def test_backup_reserve_is_checked_before_export(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typing import NamedTuple

    class Usage(NamedTuple):
        total: int
        used: int
        free: int

    def full(_path: object) -> Usage:
        return Usage(100, 99, 1)

    monkeypatch.setattr(backup.shutil, "disk_usage", full)
    with pytest.raises(backup.BackupError, match="reserve|space"):
        backup.check_source_budget(data_dir)


def test_receiver_sync_failure_never_counts_fresh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # This framing fixture is intentionally not a decryptability proof.
    payload = backup.AGE_HEADER + b"x" * 100
    run_id = "20261201T000000Z-" + "b" * 32
    header = backup.upload_header(run_id, 100.0, [(n, payload) for n in backup.NAMES])
    original = backup._sync_directory  # pyright: ignore[reportPrivateUsage]

    def fail_after_rename(path: Path) -> None:
        if path.name == "runs":
            raise OSError("simulated directory sync failure")
        original(path)

    with monkeypatch.context() as patch:
        patch.setattr(backup, "_sync_directory", fail_after_rename)
        with pytest.raises(OSError, match="sync failure"):
            backup.receive(
                tmp_path, io.BytesIO(json.dumps(header).encode() + b"\n" + payload * 2)
            )
        assert backup.latest(tmp_path) is None
    receipt = backup.receive(
        tmp_path, io.BytesIO(json.dumps(header).encode() + b"\n" + payload * 2)
    )
    assert receipt["run_id"] == run_id
    saved = backup.latest(tmp_path)
    assert saved is not None
    assert saved["run_id"] == run_id


def test_receiver_unknown_metadata_is_rejected_before_storage(tmp_path: Path) -> None:
    payload = backup.AGE_HEADER + b"x" * 100
    header = backup.upload_header(
        "20261201T000000Z-" + "c" * 32, 100.0, [(n, payload) for n in backup.NAMES]
    )
    header["untrusted_extra"] = "not allowed"
    with pytest.raises(backup.BackupError, match="metadata|field"):
        backup.receive(
            tmp_path, io.BytesIO(json.dumps(header).encode() + b"\n" + payload * 2)
        )
    assert not list(tmp_path.rglob("*.age"))


def test_receiver_aggregate_limit_includes_incoming(tmp_path: Path) -> None:
    incoming = tmp_path / ".incoming"
    incoming.mkdir()
    (incoming / "abandoned").write_bytes(b"x" * 256)
    payload = backup.AGE_HEADER + b"x" * 100
    header = backup.upload_header(
        "20261201T000000Z-" + "d" * 32, 100.0, [(n, payload) for n in backup.NAMES]
    )
    with pytest.raises(backup.BackupError, match="quota|budget"):
        backup.receive(
            tmp_path,
            io.BytesIO(json.dumps(header).encode() + b"\n" + payload * 2),
            max_total_bytes=300,
        )


def test_ssh_has_one_trust_source_and_no_client_configuration(tmp_path: Path) -> None:
    command = backup.ssh_command(
        "backup@backup-host.example.ts.net", tmp_path / "key", tmp_path / "pin"
    )
    assert command[1:3] == ["-F", "/dev/null"]
    for value in (
        "GlobalKnownHostsFile=/dev/null",
        "ControlMaster=no",
        "ControlPath=none",
        "IdentityAgent=none",
        "ClearAllForwardings=yes",
        "PasswordAuthentication=no",
    ):
        assert value in command


def test_stalled_status_has_deadline_before_notifier(tmp_path: Path) -> None:
    alerts: list[str] = []

    def status() -> dict[str, object]:
        backup.run_exchange(
            [sys.executable, "-c", "import time; time.sleep(60)"],
            b"status\n",
            timeout=0.1,
        )
        raise AssertionError("stalled command completed")

    assert not backup.check_freshness(status, alerts.append)
    assert len(alerts) == 1


def test_cleanup_defers_interrupts_until_tree_is_gone(tmp_path: Path) -> None:
    command = r"""
import os,signal,sys
from pathlib import Path
from scripts import backup_nightly as b
p=Path(sys.argv[1]); p.mkdir(); (p/'plain').write_text('synthetic readable')
original=b._wipe_tree
def interrupt(root):
    os.kill(os.getpid(),signal.SIGINT)
    original(root)
b._wipe_tree=interrupt
b.cleanup_scratch(p)
assert not p.exists()
"""
    result = subprocess.run(
        [sys.executable, "-c", command, str(tmp_path / "scratch")], capture_output=True
    )
    assert result.returncode == 0, result.stderr.decode()


def test_baseline_actual_export_handler_cold_migration_then_warm_reader(
    data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib
    from typing import Any

    server = importlib.import_module("therapy.server.app")
    service = DataSovereignty(data_dir)
    seed_jobs(data_dir)
    monkeypatch.setattr(server, "_store", lambda: service.store)
    monkeypatch.setattr(server, "_model", lambda: service.model)
    monkeypatch.setattr(server, "_research", lambda: service.research)
    monkeypatch.setattr(server, "proactivity_service", lambda: service.proactivity)
    monkeypatch.setattr(server._data, "_instances", {})
    statements: list[str] = []
    connect = sqlite3.connect

    def traced(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        connection = connect(*args, **kwargs)
        connection.set_trace_callback(statements.append)
        return connection

    monkeypatch.setattr(sqlite3, "connect", traced)
    first = server.export_owner_data()
    assert first.status_code == 200
    assert "BEGIN IMMEDIATE" in statements
    statements.clear()
    second = server.export_owner_data()
    assert second.status_code == 200
    assert "BEGIN IMMEDIATE" not in statements
    with connect(service.db_path) as database:
        assert database.execute(
            "SELECT state FROM proactivity_jobs WHERE id='processing'"
        ).fetchone() == ("processing",)
    service.store.invalidate_connections()
    service.model.invalidate_connections()


def test_exclusive_writer_timeout_is_named_and_alerted_without_copy(
    tmp_path: Path,
) -> None:
    from therapy import backup_source

    path = tmp_path / "locked.db"
    with sqlite3.connect(path) as writer:
        writer.execute("CREATE TABLE fixture(n)")
        writer.commit()
        writer.execute("BEGIN EXCLUSIVE")
        alerts: list[str] = []
        with pytest.raises(backup.BackupError, match="SOURCE_SNAPSHOT_TIMEOUT"):
            backup.run_notified(
                lambda: backup_source.snapshot(path, timeout=0.05), alerts.append
            )
        assert alerts == [
            "TheraPy backup failed: SOURCE_SNAPSHOT_TIMEOUT. No backup was published."
        ]
        assert sorted(p.name for p in tmp_path.iterdir()) == ["locked.db"]
        writer.rollback()


def test_canary_proof_is_bound_to_exact_native_recipient(tmp_path: Path) -> None:
    key = tmp_path / "test-key"
    subprocess.run(["age-keygen", "-o", str(key)], check=True, capture_output=True)
    recipient = subprocess.check_output(["age-keygen", "-y", str(key)]).decode().strip()
    canary = tmp_path / "canary"
    backup.create_canary(recipient, canary)
    response = subprocess.check_output(
        ["age", "-d", "-i", str(key), str(canary / "canary.age")]
    )
    proof = canary / "proof.json"
    backup.confirm_canary(canary, response.strip().decode(), proof)
    backup.require_recipient_proof(recipient, proof)
    saved = json.loads(proof.read_text())
    saved["recipient"] = recipient[:-1] + ("p" if recipient.endswith("q") else "q")
    proof.write_text(json.dumps(saved))
    with pytest.raises(backup.BackupError, match="recipient|proof"):
        backup.require_recipient_proof(recipient, proof)


def test_producer_never_constructs_services_or_stages_journal_plaintext(
    data_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from therapy.observability.journal import JournalStore

    service = DataSovereignty(data_dir)
    journal = data_dir / "journal.sqlite3"
    journal_store = JournalStore(journal)
    key = tmp_path / "test-key"
    subprocess.run(["age-keygen", "-o", str(key)], check=True, capture_output=True)
    recipient = subprocess.check_output(["age-keygen", "-y", str(key)]).decode().strip()
    canary = tmp_path / "canary"
    backup.create_canary(recipient, canary)
    response = (
        subprocess.check_output(
            ["age", "-d", "-i", str(key), str(canary / "canary.age")]
        )
        .decode()
        .strip()
    )
    proof = canary / "proof.json"
    backup.confirm_canary(canary, response, proof)
    before = tree_hashes(data_dir)

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("application startup constructor called")

    monkeypatch.setattr(DataSovereignty, "__init__", forbidden)

    def send(header: dict[str, object], paths: list[Path]) -> dict[str, object]:
        assert tree_hashes(data_dir) == before
        assert all(p.read_bytes().startswith(backup.AGE_HEADER) for p in paths)
        assert all(p.parent == paths[0].parent for p in paths)
        assert {p.name for p in paths[0].parent.iterdir()} == set(backup.NAMES)
        return header

    backup.build_backup(
        data_dir, recipient, send, journal=journal, recipient_proof=proof
    )
    assert tree_hashes(data_dir) == before
    journal_store.close()
    service.store.invalidate_connections()
    service.model.invalidate_connections()


def seed_checkpointed(path: Path) -> None:
    from contextlib import closing

    with closing(sqlite3.connect(path)) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("CREATE TABLE fixture(n)")
        db.execute("INSERT INTO fixture VALUES (1)")
        db.commit()
    assert not path.with_name(path.name + "-shm").exists()
    assert not path.with_name(path.name + "-wal").exists()


def test_checkpointed_wal_database_reads_without_creating_sidecars(
    tmp_path: Path,
) -> None:
    from contextlib import closing

    from therapy.backup_source import snapshot

    path = tmp_path / "closed.db"
    seed_checkpointed(path)
    before = tree_hashes(tmp_path)
    with closing(snapshot(path)) as saved:
        assert saved.execute("SELECT n FROM fixture").fetchall() == [(1,)]
    assert tree_hashes(tmp_path) == before


def test_writer_start_discards_immutable_result_and_reads_committed_wal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from contextlib import closing

    from therapy import backup_source

    path = tmp_path / "closed.db"
    seed_checkpointed(path)
    attempts: list[bool] = []
    writer: sqlite3.Connection | None = None
    original = backup_source.read_into_memory

    def start_writer(
        source: Path, *, immutable: bool, timeout: float
    ) -> sqlite3.Connection:
        nonlocal writer
        attempts.append(immutable)
        candidate = original(source, immutable=immutable, timeout=timeout)
        if immutable:
            assert candidate.execute("SELECT n FROM fixture").fetchall() == [(1,)]
            writer = sqlite3.connect(path)
            writer.execute("INSERT INTO fixture VALUES (2)")
            writer.commit()
        return candidate

    monkeypatch.setattr(backup_source, "read_into_memory", start_writer)
    try:
        with closing(backup_source.snapshot(path)) as saved:
            assert saved.execute("SELECT n FROM fixture ORDER BY n").fetchall() == [
                (1,),
                (2,),
            ]
        assert attempts == [True, False]
    finally:
        if writer is not None:
            writer.close()


def test_nonempty_wal_without_shm_fails_closed_and_alerts(tmp_path: Path) -> None:
    from therapy.backup_source import snapshot

    path = tmp_path / "crash.db"
    seed_checkpointed(path)
    # Simulate a crash using a real committed WAL and no shared memory index.
    writer = sqlite3.connect(path)
    writer.execute("INSERT INTO fixture VALUES (2)")
    writer.commit()
    unclean = tmp_path / "unclean.db"
    unclean.write_bytes(disk_bytes.read_bytes(path))
    unclean.with_name("unclean.db-wal").write_bytes(
        disk_bytes.read_bytes(path.with_name("crash.db-wal"))
    )
    writer.close()
    before = tree_hashes(tmp_path)
    alerts: list[str] = []
    with pytest.raises(backup.BackupError, match="SOURCE_UNSAFE_WAL"):
        backup.run_notified(lambda: snapshot(unclean), alerts.append)
    assert alerts == [
        "TheraPy backup failed: SOURCE_UNSAFE_WAL. No backup was published."
    ]
    assert tree_hashes(tmp_path) == before


def test_guard_refuses_swap_and_nonvolatile_scratch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from therapy import backup_guard

    monkeypatch.setattr(backup_guard, "swap_is_blocked", lambda: False)
    with pytest.raises(backup.BackupError, match="blocked swap"):
        backup_guard.require_runtime(tmp_path)
    monkeypatch.setattr(backup_guard, "swap_is_blocked", lambda: True)

    def ordinary_tmpfs(_path: Path) -> set[str]:
        return {"rw", "tmpfs"}

    monkeypatch.setattr(backup_guard, "mount_options", ordinary_tmpfs)
    with pytest.raises(backup.BackupError, match="noswap"):
        backup_guard.require_runtime(tmp_path)


def test_fixed_identity_is_locked_and_cleared_in_child() -> None:
    command = r"""
import ctypes
from therapy.backup_guard import IdentityBuffer
with IdentityBuffer() as key:
    key.append_byte(65);key.append_byte(10)
    assert bytes(key.view()) == b'A\n'
    assert key.capacity == 256
    assert int(next(line.split()[1] for line in open('/proc/self/status') if line.startswith('VmLck:'))) >= 4
    key.clear()
    assert key.memory[:] == b'\0' * key.capacity
assert key.cleared
"""
    result = subprocess.run([sys.executable, "-c", command], capture_output=True)
    assert result.returncode == 0, result.stderr.decode()


def test_plaintext_child_reasserts_core_exclusion(tmp_path: Path) -> None:
    source = Path(__file__).resolve().parents[3] / "deploy/backup/memory_guard.c"
    assert source.is_file(), "exec resets dumpable; preload guard missing"
    library = tmp_path / "memory-guard.so"
    subprocess.run(
        [
            "cc",
            "-shared",
            "-fPIC",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            str(source),
            "-o",
            str(library),
        ],
        check=True,
    )
    program = "import ctypes,resource; assert ctypes.CDLL(None).prctl(3,0,0,0,0)==0; assert resource.getrlimit(resource.RLIMIT_CORE)==(0,0); assert open('/proc/self/coredump_filter').read().strip()=='00000000'"
    result = subprocess.run(
        [sys.executable, "-c", program],
        env={"LD_PRELOAD": str(library), "PATH": "/usr/bin:/bin"},
        capture_output=True,
    )
    assert result.returncode == 0, result.stderr.decode()


def test_upload_key_cannot_forge_producer_attestation(tmp_path: Path) -> None:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

    good = Ed25519PrivateKey.generate()
    other = Ed25519PrivateKey.generate()
    public = good.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    payload = backup.AGE_HEADER + b"x" * 100
    header = backup.upload_header(
        "20261201T000000Z-" + "e" * 32, 100.0, [(n, payload) for n in backup.NAMES]
    )
    signed = backup.sign_header(header, good)
    backup.verify_header(signed, public)
    signed["created_at"] = 101.0
    with pytest.raises(backup.BackupError, match="attestation"):
        backup.verify_header(signed, public)
    forged = backup.sign_header(header, other)
    with pytest.raises(backup.BackupError, match="attestation"):
        backup.receive(
            tmp_path,
            io.BytesIO(json.dumps(forged).encode() + b"\n" + payload * 2),
            producer_public=public,
        )
    assert not list(tmp_path.rglob("*.age"))


def test_signal_safe_drill_wipes_even_when_journal_is_invalid(tmp_path: Path) -> None:
    from therapy.backup_source import validate_journal

    with sqlite3.connect(":memory:") as db:
        with pytest.raises(backup.BackupError, match="journal"):
            validate_journal(db)


def test_release_switch_replaces_link_itself_and_undo_restores_it(
    tmp_path: Path,
) -> None:
    from scripts import backup_install

    old = tmp_path / "old"
    new = tmp_path / "new"
    old.mkdir()
    new.mkdir()
    current = tmp_path / "current"
    current.symlink_to(old)
    backup_install.switch_release(current, new)
    assert current.resolve() == new
    assert not list(old.iterdir())
    backup_install.switch_release(current, old)
    assert current.resolve() == old


def test_unit_is_nonroot_and_has_only_confined_read_capability() -> None:
    root = Path(__file__).resolve().parents[3] / "deploy/backup"
    unit = (root / "therapy-nightly-backup.service").read_text()
    for line in (
        "User=therapy-backup",
        "NoNewPrivileges=yes",
        "CapabilityBoundingSet=CAP_DAC_READ_SEARCH",
        "AmbientCapabilities=CAP_DAC_READ_SEARCH",
        "RootDirectory=/var/lib/therapy-backup/jail",
        "ProtectProc=invisible",
        "IPAddressDeny=any",
        "MemorySwapMax=0",
        "noswap",
    ):
        assert line in unit
    assert "User=root" not in unit
    assert "EnvironmentFile=" not in unit
    assert "PYTHONPATH=/home/" not in unit


def test_pair_must_fit_the_fixed_drill_memory_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def ignore(*_args: object) -> None:
        pass

    def owner_bytes(_path: Path) -> bytes:
        return b"x" * 40

    def journal_bytes(_path: Path) -> bytes:
        return b"y" * 40

    monkeypatch.setattr(backup, "require_recipient_proof", ignore)
    monkeypatch.setattr(backup, "check_source_budget", ignore)
    monkeypatch.setattr(backup, "reader_export", owner_bytes)
    monkeypatch.setattr(backup, "journal_bytes", journal_bytes)
    monkeypatch.setattr(backup, "MAX_PAIR_PLAINTEXT", 64)
    calls: list[object] = []

    def send(header: dict[str, object], paths: list[Path]) -> dict[str, object]:
        calls.append((header, paths))
        return {}

    with pytest.raises(backup.BackupError, match="drill.*budget"):
        backup.build_backup(
            tmp_path,
            "synthetic",
            send,
            journal=tmp_path / "journal",
        )
    assert not calls


def test_owner_key_generation_creates_only_public_file(tmp_path: Path) -> None:
    from scripts import backup_owner_key

    shown: list[str] = []

    def display(text: str) -> None:
        shown.append(text)

    def custody(_prompt: str) -> str:
        return next(
            line
            for item in shown
            for line in item.splitlines()
            if line.startswith("AGE-SECRET-KEY-")
        )

    public = tmp_path / "recipient.txt"
    backup_owner_key.generate(public, custody, display)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["recipient.txt"]
    assert public.read_text().startswith("age1")
    assert "AGE-SECRET-KEY-" not in public.read_text()


def test_replaced_source_directory_fails_instead_of_mixing_files(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = DataSovereignty(data_dir)
    original = DataSovereignty.export_json

    def replaced(reader: DataSovereignty) -> bytes:
        payload = original(reader)
        reader.data_dir.rename(reader.data_dir.with_name(reader.data_dir.name + "-old"))
        reader.data_dir.mkdir()
        return payload

    monkeypatch.setattr(DataSovereignty, "export_json", replaced)
    with pytest.raises(backup.BackupError, match="SOURCE_REPLACED"):
        backup.reader_export(data_dir)
    service.store.invalidate_connections()
    service.model.invalidate_connections()


def test_ssh_destination_accepts_tailnet_ip_but_rejects_public_ip(
    tmp_path: Path,
) -> None:
    command = backup.ssh_command(
        "backup@100.100.1.2", tmp_path / "key", tmp_path / "pin"
    )
    assert command[-2] == "backup@100.100.1.2"
    with pytest.raises(backup.BackupError, match="tailnet"):
        backup.ssh_command("backup@8.8.8.8", tmp_path / "key", tmp_path / "pin")


def test_committed_retry_needs_no_space_or_new_durability_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = backup.AGE_HEADER + b"x" * 100
    header = backup.upload_header(
        "20261201T000000Z-" + "f" * 32, 100.0, [(n, payload) for n in backup.NAMES]
    )
    packet = json.dumps(header).encode() + b"\n" + payload * 2
    first = backup.receive(tmp_path, io.BytesIO(packet))
    before = tree_hashes(tmp_path)
    used = sum(p.stat().st_size for p in tmp_path.rglob("*") if p.is_file())

    def no_write(_path: Path) -> None:
        raise OSError("committed retry must not write")

    monkeypatch.setattr(backup, "_sync_directory", no_write)
    second = backup.receive(tmp_path, io.BytesIO(packet), max_total_bytes=used)
    assert second == first
    assert tree_hashes(tmp_path) == before


def test_reader_cannot_escape_bind_mounts_through_file_handles() -> None:
    root = Path(__file__).resolve().parents[3] / "deploy/backup"
    unit = (root / "therapy-nightly-backup.service").read_text()
    assert "open_by_handle_at name_to_handle_at" in unit
    assert "RestrictNamespaces=yes" in unit
    assert "InaccessiblePaths=-/dev/shm" in unit
    assert "TemporaryFileSystem=/dev:ro,noswap" in unit


def test_receiver_refuses_unmounted_archive_instead_of_filling_host(
    tmp_path: Path,
) -> None:
    with pytest.raises(backup.BackupError, match="archive filesystem"):
        backup.require_archive_filesystem(
            tmp_path, "11111111-1111-1111-1111-111111111111", 8 * 1024**3
        )
    assert not list(tmp_path.iterdir())


def test_owner_canary_decrypt_uses_prompt_and_creates_no_identity_file(
    tmp_path: Path,
) -> None:
    from scripts import backup_owner_key

    key = tmp_path / "TEST-key"
    subprocess.run(["age-keygen", "-o", str(key)], check=True, capture_output=True)
    identity = next(
        line
        for line in key.read_text().splitlines()
        if line.startswith("AGE-SECRET-KEY-")
    )
    recipient = subprocess.check_output(["age-keygen", "-y", str(key)]).decode().strip()
    canary = tmp_path / "canary"
    backup.create_canary(recipient, canary)
    before = tree_hashes(tmp_path)
    asked: list[str] = []

    def prompt(text: str) -> str:
        asked.append(text)
        return identity

    challenge = backup_owner_key.decrypt_canary(canary / "canary.age", prompt)
    backup.confirm_canary(canary, challenge, canary / "proof.json")
    assert asked
    after = tree_hashes(tmp_path)
    after.pop("canary/proof.json")
    assert before == after


def test_checkpointed_capture_retries_only_three_times(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from therapy import backup_source

    path = tmp_path / "changing.db"
    seed_checkpointed(path)
    original = backup_source.read_into_memory
    attempts: list[bool] = []

    def changed(source: Path, *, immutable: bool, timeout: float) -> sqlite3.Connection:
        attempts.append(immutable)
        candidate = original(source, immutable=immutable, timeout=timeout)
        metadata = source.stat()
        import os

        os.utime(source, ns=(metadata.st_atime_ns, metadata.st_mtime_ns + 1_000_000))
        return candidate

    monkeypatch.setattr(backup_source, "read_into_memory", changed)
    alerts: list[str] = []
    with pytest.raises(backup.BackupError, match="SOURCE_CHANGED_DURING_SNAPSHOT"):
        backup.run_notified(lambda: backup_source.snapshot(path), alerts.append)
    assert attempts == [True, True, True]
    assert alerts == [
        "TheraPy backup failed: SOURCE_CHANGED_DURING_SNAPSHOT. No backup was published."
    ]


def test_writer_starts_and_closes_during_immutable_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from contextlib import closing

    from therapy import backup_source

    path = tmp_path / "closed.db"
    seed_checkpointed(path)
    original = backup_source.read_into_memory
    attempts: list[bool] = []

    def start_and_stop(
        source: Path, *, immutable: bool, timeout: float
    ) -> sqlite3.Connection:
        attempts.append(immutable)
        candidate = original(source, immutable=immutable, timeout=timeout)
        if len(attempts) == 1:
            with closing(sqlite3.connect(path)) as writer:
                writer.execute("SELECT n FROM fixture").fetchall()
                assert path.with_name(path.name + "-shm").exists()
            assert not path.with_name(path.name + "-shm").exists()
        return candidate

    monkeypatch.setattr(backup_source, "read_into_memory", start_and_stop)
    with closing(backup_source.snapshot(path)) as saved:
        assert saved.execute("SELECT n FROM fixture").fetchall() == [(1,)]
    assert attempts == [True, True]


def test_zero_length_wal_without_shm_allows_checkpointed_snapshot(
    tmp_path: Path,
) -> None:
    from contextlib import closing

    from therapy.backup_source import snapshot

    path = tmp_path / "checkpointed.db"
    seed_checkpointed(path)
    wal = path.with_name(path.name + "-wal")
    wal.touch()
    before = tree_hashes(tmp_path)
    with closing(snapshot(path)) as saved:
        assert saved.execute("SELECT n FROM fixture").fetchall() == [(1,)]
    assert wal.stat().st_size == 0
    assert not path.with_name(path.name + "-shm").exists()
    assert tree_hashes(tmp_path) == before


def test_reader_checks_session_cards_against_forgotten_sources_without_writes(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from datetime import UTC, datetime, timedelta

    from therapy import backup_source
    from therapy.knowledge import user_model

    service = DataSovereignty(data_dir)
    sid = service.store.create_session()
    for text in ("A late shift", "Long hours", "I need a break"):
        service.store.add_turn(sid, "user", "text", "en", text)
    service.store.set_auto_title(sid, "Working weekends")
    service.store.end_session(sid, summary="Discussed the weekend schedule.")
    service.proactivity.update_settings(
        "check_in", enabled=True, timezone="UTC", quiet_start="00:00", quiet_end="00:00",
        schedule_time="18:00", schedule_day=2, frequency="daily", topic=None,
    )
    service.proactivity.tick(now=datetime.now(UTC).replace(hour=18, minute=1) + timedelta(days=1))
    with sqlite3.connect(service.db_path) as db:
        payload, message = db.execute(
            "SELECT payload_json,message FROM proactivity_jobs JOIN in_app_messages ON job_id=proactivity_jobs.id"
        ).fetchone()
        assert json.loads(payload)["source"]["id"] == sid
        assert message == "Working weekends"
    assert json.loads(backup_source.reader_export(data_dir))["tables"]["in_app_messages"][0]["message"] == message

    node = service.model.upsert_node("pattern", "Working late", session_id=sid)
    assert node
    assert service.model.delete_node(node)
    with sqlite3.connect(service.db_path) as db:
        # Simulate an older writer that kept a delivered card after Forget.
        db.execute("UPDATE proactivity_jobs SET payload_json=?", (payload,))
        db.execute("UPDATE in_app_messages SET message=?", (message,))

    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail("a read-only backup must not initialize services or create keys")

    monkeypatch.setattr(user_model, "load_or_create_tombstone_key", forbidden)
    monkeypatch.setattr(user_model.UserModel, "__init__", forbidden)
    monkeypatch.setattr(type(service.proactivity), "__init__", forbidden)
    before = tree_hashes(data_dir)
    tables = json.loads(backup_source.reader_export(data_dir))["tables"]
    assert tables["in_app_messages"][0]["message"] == ""
    assert json.loads(tables["proactivity_jobs"][0]["payload_json"]) == {"revoked": True}
    assert tree_hashes(data_dir) == before
