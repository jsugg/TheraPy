"""Synthetic owner exports and authenticated, append-only backup publication."""

from __future__ import annotations

import base64
import hashlib
import importlib
import io
import json
import shutil
import sqlite3
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import cast

import pytest

from tests.utils import disk_bytes
from therapy.data import DataSovereignty

pytestmark = pytest.mark.skipif(
    shutil.which("age") is None or shutil.which("age-keygen") is None,
    reason="age is required for backup tests: apt install age",
)


def tool() -> ModuleType:
    path = Path(__file__).resolve().parents[3] / "scripts/backup_nightly.py"
    assert path.is_file(), "nightly backup command is missing"
    return importlib.import_module("scripts.backup_nightly")


@pytest.fixture
def keys(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[str, bytes]:
    identity = tmp_path / "test-identity"
    subprocess.run(["age-keygen", "-o", str(identity)], check=True, capture_output=True)
    public = (
        subprocess.check_output(["age-keygen", "-y", str(identity)]).decode().strip()
    )
    backup = tool()
    canary = tmp_path / "canary"
    backup.create_canary(public, canary)
    response = (
        subprocess.check_output(
            ["age", "-d", "-i", str(identity), str(canary / "canary.age")]
        )
        .decode()
        .strip()
    )
    proof = canary / "proof.json"
    backup.confirm_canary(canary, response, proof)
    original = backup.build_backup

    def proven(
        root: Path, recipient: str, transport: object, **kwargs: object
    ) -> object:
        kwargs.setdefault("recipient_proof", proof)
        kwargs.setdefault("journal", root / "interaction-journal.sqlite3")
        return original(root, recipient, transport, **kwargs)

    monkeypatch.setattr(backup, "build_backup", proven)
    return public, identity.read_bytes()


@pytest.fixture
def owner(data_dir: Path) -> Iterator[DataSovereignty]:
    service = DataSovereignty(data_dir)
    session = service.store.create_session()
    service.store.add_turn(
        session,
        "user",
        "voice",
        "en",
        "SYNTHETIC-BACKUP-CANARY-8127",
        audio=b"\x01\x02\x03\x04" * 80,
    )
    from therapy.observability.journal import JournalStore

    journal_store = JournalStore(data_dir / "interaction-journal.sqlite3")
    with sqlite3.connect(journal_store.path) as db:
        db.execute(
            "INSERT INTO journal_metadata(key,value) VALUES ('test-canary','SYNTHETIC-JOURNAL-CANARY-5412')"
        )
    yield service
    journal_store.close()
    service.store.invalidate_connections()
    service.model.invalidate_connections()


def packet(header: dict[str, object], paths: list[Path]) -> bytes:
    return json.dumps(header).encode() + b"\n" + b"".join(p.read_bytes() for p in paths)


def test_export_round_trip_uses_the_app_export_and_separates_journal(
    owner: DataSovereignty,
    keys: tuple[str, bytes],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backup = tool()
    destination = tmp_path / "destination"
    calls: list[Path] = []
    original = DataSovereignty.export_json

    def export(service: DataSovereignty) -> bytes:
        calls.append(service.data_dir)
        return original(service)

    monkeypatch.setattr(DataSovereignty, "export_json", export)

    def send(header: dict[str, object], paths: list[Path]) -> dict[str, object]:
        assert all(not p.is_relative_to(owner.data_dir) for p in paths)
        assert all(p.read_bytes().startswith(backup.AGE_HEADER) for p in paths)
        return backup.receive(destination, io.BytesIO(packet(header, paths)))

    receipt = backup.build_backup(owner.data_dir, keys[0], send)
    assert calls == [owner.data_dir]
    run = destination / "runs" / receipt["run_id"]
    assert {p.name for p in run.iterdir()} == {
        "owner.json.age",
        "journal.sqlite3.age",
        "receipt.json",
        "COMMITTED",
    }
    archive = backup.decrypt_bytes(run / "owner.json.age", bytearray(keys[1]))
    snapshot = json.loads(archive)
    assert "diagnostics" not in snapshot["tables"]
    restored = DataSovereignty(tmp_path / "restored")
    try:
        restored.restore_snapshot(snapshot)
        result = restored.export_snapshot()
        expected_turns = snapshot["tables"]["turns"]
        actual_tables = cast(dict[str, list[dict[str, object]]], result["tables"])
        actual_turns = actual_tables["turns"]
        saved_files = {
            f["path"]: base64.b64decode(f["content_base64"]) for f in snapshot["files"]
        }
        actual_files = {
            cast(str, f["path"]): base64.b64decode(cast(str, f["content_base64"]))
            for f in cast(list[dict[str, object]], result["files"])
        }
        assert len(actual_files) == len(saved_files)
        for expected, actual in zip(expected_turns, actual_turns, strict=True):
            assert (
                saved_files[expected["audio_path"]]
                == actual_files[cast(str, actual["audio_path"])]
            )
            assert {k: v for k, v in actual.items() if k != "audio_path"} == {
                k: v for k, v in expected.items() if k != "audio_path"
            }
        assert {k: v for k, v in actual_tables.items() if k != "turns"} == {
            k: v for k, v in snapshot["tables"].items() if k != "turns"
        }
    finally:
        restored.store.invalidate_connections()
        restored.model.invalidate_connections()
    journal = backup.decrypt_bytes(run / "journal.sqlite3.age", bytearray(keys[1]))
    with sqlite3.connect(":memory:") as db:
        db.deserialize(journal)
        assert db.execute(
            "SELECT value FROM journal_metadata WHERE key='test-canary'"
        ).fetchone() == ("SYNTHETIC-JOURNAL-CANARY-5412",)
    for path in destination.rglob("*"):
        if path.is_file():
            payload = path.read_bytes()
            assert b"SYNTHETIC-BACKUP-CANARY-8127" not in payload
            assert b"SYNTHETIC-JOURNAL-CANARY-5412" not in payload
    assert not list(owner.data_dir.glob(".nightly-*"))


def test_failed_upload_never_publishes_a_partial_pair(
    owner: DataSovereignty,
    keys: tuple[str, bytes],
    tmp_path: Path,
) -> None:
    backup = tool()
    destination = tmp_path / "destination"

    def interrupted(header: dict[str, object], paths: list[Path]) -> dict[str, object]:
        return backup.receive(destination, io.BytesIO(packet(header, paths)[:-20]))

    with pytest.raises(backup.BackupError, match="truncated"):
        backup.build_backup(owner.data_dir, keys[0], interrupted)
    assert backup.latest(destination) is None
    assert not list(destination.rglob("*.age"))
    assert not list(owner.data_dir.glob(".nightly-*"))


def test_two_runs_preserve_every_prior_backup(
    owner: DataSovereignty,
    keys: tuple[str, bytes],
    tmp_path: Path,
) -> None:
    backup = tool()
    destination = tmp_path / "destination"

    def send(header: dict[str, object], paths: list[Path]) -> dict[str, object]:
        return backup.receive(destination, io.BytesIO(packet(header, paths)))

    first = backup.build_backup(owner.data_dir, keys[0], send)
    before = {str(p): p.read_bytes() for p in destination.rglob("*") if p.is_file()}
    second = backup.build_backup(owner.data_dir, keys[0], send)
    assert first["run_id"] != second["run_id"]
    assert len(list((destination / "runs").iterdir())) == 2
    assert all(Path(p).read_bytes() == payload for p, payload in before.items())
    assert backup.latest(destination)["run_id"] == second["run_id"]


def test_receiver_refuses_plaintext_before_writing_it(tmp_path: Path) -> None:
    backup = tool()
    header = backup.upload_header(
        "20261201T000000Z-" + "a" * 32,
        100.0,
        [
            ("owner.json.age", b"plaintext secret" * 10),
            ("journal.sqlite3.age", b"plaintext journal" * 10),
        ],
    )
    source = io.BytesIO(
        json.dumps(header).encode()
        + b"\n"
        + b"plaintext secret" * 10
        + b"plaintext journal" * 10
    )
    with pytest.raises(backup.BackupError, match="encrypted"):
        backup.receive(tmp_path / "destination", source)
    assert {p.name for p in (tmp_path / "destination").rglob("*") if p.is_file()} == {
        ".receiver.lock"
    }
    assert (tmp_path / "destination/.receiver.lock").stat().st_size == 0


def test_receiver_checks_the_checksum_before_completion(
    owner: DataSovereignty,
    keys: tuple[str, bytes],
    tmp_path: Path,
) -> None:
    backup = tool()

    def corrupt(header: dict[str, object], paths: list[Path]) -> dict[str, object]:
        data = bytearray(packet(header, paths))
        data[-1] ^= 1
        return backup.receive(tmp_path / "destination", io.BytesIO(data))

    with pytest.raises(backup.BackupError, match="checksum"):
        backup.build_backup(owner.data_dir, keys[0], corrupt)
    assert backup.latest(tmp_path / "destination") is None


def test_freshness_alerts_on_stale_missing_or_unreachable_backups() -> None:
    backup = tool()
    alerts: list[str] = []
    assert backup.check_freshness(
        lambda: {"created_at": 200.0}, alerts.append, now=300.0
    )
    assert not alerts
    assert not backup.check_freshness(
        lambda: {"created_at": 200.0}, alerts.append, now=86601.0
    )
    assert not backup.check_freshness(lambda: None, alerts.append, now=86601.0)

    def offline() -> None:
        raise OSError("offline")

    assert not backup.check_freshness(offline, alerts.append, now=86601.0)
    assert len(alerts) == 3
    assert all("backup" in message.lower() for message in alerts)


def isolated_drill(run: Path, private: bytes) -> dict[str, object]:
    program = r"""
import json,os,sys
from pathlib import Path
from scripts import backup_nightly as b
# Portable preconditions are modeled only in this disposable interpreter.
b.swap_enabled=lambda:False
b.require_runtime=lambda _:None
os.environ['THERAPY_BACKUP_RUNTIME']='/dev/shm'
b.protect_memory()
key=bytearray(sys.stdin.buffer.read());scratch=[];asked=[]
def prompt():asked.append(True);return key
try:
    result=b.drill(Path(sys.argv[1]),prompt,observe_scratch=lambda p:scratch.append(str(p)))
except b.BackupError as error:result={'error':str(error)}
result.update(scratch=scratch,asked=asked,key_cleared=key==bytearray(len(key)))
assert all(not Path(p).exists() for p in scratch)
print(json.dumps(result))
"""
    result = subprocess.run(
        [sys.executable, "-c", program, str(run)], input=private, capture_output=True
    )
    assert result.returncode == 0, result.stderr.decode()
    return cast(dict[str, object], json.loads(result.stdout))


def test_drill_restores_only_in_tmpfs_and_wipes_scratch_and_identity(
    owner: DataSovereignty, keys: tuple[str, bytes], tmp_path: Path
) -> None:
    backup = tool()
    destination = tmp_path / "destination"

    def send(header: dict[str, object], paths: list[Path]) -> dict[str, object]:
        return backup.receive(destination, io.BytesIO(packet(header, paths)))

    receipt = backup.build_backup(owner.data_dir, keys[0], send)
    before = owner.export_snapshot()
    result = isolated_drill(destination / "runs" / receipt["run_id"], keys[1])
    assert result["ok"] is True
    assert result["key_cleared"] is True
    assert result["scratch"]
    assert all(
        str(p).startswith("/dev/shm/") for p in cast(list[str], result["scratch"])
    )
    after = owner.export_snapshot()
    assert after["tables"] == before["tables"]
    assert after["files"] == before["files"]


def test_drill_refuses_swap_before_asking_for_a_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backup = tool()
    asked: list[bool] = []
    monkeypatch.setattr(backup, "swap_enabled", lambda: True)
    monkeypatch.setattr(backup, "swap_is_blocked", lambda: False)
    with pytest.raises(backup.BackupError, match="swap"):
        backup.drill(tmp_path, lambda: asked.append(True))
    assert not asked


def test_drill_wipes_key_after_authentication_failure(
    owner: DataSovereignty,
    keys: tuple[str, bytes],
    tmp_path: Path,
) -> None:
    backup = tool()
    destination = tmp_path / "destination"

    def send(header: dict[str, object], paths: list[Path]) -> dict[str, object]:
        return backup.receive(destination, io.BytesIO(packet(header, paths)))

    receipt = backup.build_backup(owner.data_dir, keys[0], send)
    run = destination / "runs" / receipt["run_id"]
    cipher = run / "owner.json.age"
    payload = bytearray(cipher.read_bytes())
    payload[-1] ^= 1
    cipher.write_bytes(payload)
    metadata = run / "receipt.json"
    saved = json.loads(metadata.read_bytes())
    saved["files"][0]["sha256"] = hashlib.sha256(payload).hexdigest()
    metadata.write_text(json.dumps(saved))
    result = isolated_drill(run, keys[1])
    assert "error" in result
    assert result["key_cleared"] is True
    assert all(not Path(p).exists() for p in cast(list[str], result["scratch"]))


def test_drill_checks_the_receipt_before_requesting_identity(
    owner: DataSovereignty,
    keys: tuple[str, bytes],
    tmp_path: Path,
) -> None:
    backup = tool()
    destination = tmp_path / "destination"

    def send(header: dict[str, object], paths: list[Path]) -> dict[str, object]:
        return backup.receive(destination, io.BytesIO(packet(header, paths)))

    receipt = backup.build_backup(owner.data_dir, keys[0], send)
    run = destination / "runs" / receipt["run_id"]
    metadata = run / "receipt.json"
    saved = json.loads(metadata.read_bytes())
    saved["files"][0]["sha256"] = "0" * 64
    metadata.write_text(json.dumps(saved))
    result = isolated_drill(run, keys[1])
    assert "checksum" in str(result["error"])
    assert not result["asked"]


def test_real_client_pipe_sends_only_ciphertext_to_restricted_receiver(
    owner: DataSovereignty,
    keys: tuple[str, bytes],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backup = tool()
    import os

    destination = tmp_path / "destination"
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    ssh = fake_bin / "ssh"
    ssh.write_text(
        f"#!{sys.executable}\n"
        "import json,sys\nfrom pathlib import Path\n"
        f"sys.path.insert(0, {str(Path(__file__).resolve().parents[3])!r})\n"
        "from scripts.backup_nightly import receive\n"
        "assert 'StrictHostKeyChecking=yes' in sys.argv\n"
        "assert 'IdentitiesOnly=yes' in sys.argv\n"
        f"assert 'UserKnownHostsFile={str(tmp_path / 'hosts')}' in sys.argv\n"
        f"print(json.dumps(receive(Path({str(destination)!r}),sys.stdin.buffer)))\n"
    )
    ssh.chmod(0o700)
    monkeypatch.setenv("PATH", str(fake_bin) + os.pathsep + os.environ["PATH"])
    (tmp_path / "upload-key").touch()
    transport = backup.ssh_transport(
        "backup@backup-host.example.ts.net",
        tmp_path / "upload-key",
        known_hosts=tmp_path / "hosts",
    )
    receipt = backup.build_backup(owner.data_dir, keys[0], transport)
    assert transport({"action": "status"}, [])["latest"]["run_id"] == receipt["run_id"]


def test_journal_snapshot_includes_committed_wal_pages(
    owner: DataSovereignty,
    keys: tuple[str, bytes],
    tmp_path: Path,
) -> None:
    backup = tool()
    destination = tmp_path / "destination"

    def send(header: dict[str, object], paths: list[Path]) -> dict[str, object]:
        return backup.receive(destination, io.BytesIO(packet(header, paths)))

    with sqlite3.connect(owner.data_dir / "interaction-journal.sqlite3") as writer:
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("PRAGMA wal_autocheckpoint=0")
        writer.execute(
            "INSERT INTO journal_metadata(key,value) VALUES ('wal-canary','committed only in WAL')"
        )
        writer.commit()
        assert (owner.data_dir / "interaction-journal.sqlite3-wal").stat().st_size > 0
        receipt = backup.build_backup(owner.data_dir, keys[0], send)
    run = destination / "runs" / receipt["run_id"]
    payload = backup.decrypt_bytes(run / "journal.sqlite3.age", bytearray(keys[1]))
    with sqlite3.connect(":memory:") as restored:
        restored.deserialize(payload)
        assert restored.execute(
            "SELECT count(*) FROM journal_metadata WHERE key IN ('test-canary','wal-canary')"
        ).fetchone() == (2,)


def test_invalid_freshness_timestamp_still_notifies_the_owner() -> None:
    backup = tool()
    alerts: list[str] = []
    assert not backup.check_freshness(
        lambda: {"created_at": None}, alerts.append, now=100.0
    )
    assert len(alerts) == 1


def test_cli_termination_wipes_its_private_scratch(
    owner: DataSovereignty,
    keys: tuple[str, bytes],
    tmp_path: Path,
) -> None:
    backup = tool()
    destination = tmp_path / "destination"

    def send(header: dict[str, object], paths: list[Path]) -> dict[str, object]:
        return backup.receive(destination, io.BytesIO(packet(header, paths)))

    receipt = backup.build_backup(owner.data_dir, keys[0], send)
    run = destination / "runs" / receipt["run_id"]
    program = """
import signal,sys
from scripts import backup_nightly as backup
original = backup.drill
backup.swap_enabled=lambda:False
backup.require_runtime=lambda _:None
import os
os.environ["THERAPY_BACKUP_RUNTIME"]="/dev/shm"
backup.protect_memory()
def prompt():
    print('READY', flush=True)
    signal.pause()
    raise AssertionError('prompt resumed')
def wrapped(run):
    return original(run, prompt, observe_scratch=lambda p: print('SCRATCH '+str(p), flush=True))
backup.drill = wrapped
sys.argv = ['backup_nightly.py','drill','--run',sys.argv[1]]
raise SystemExit(backup.main())
"""
    process = subprocess.Popen(
        [sys.executable, "-c", program, str(run)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    scratch: Path | None = None
    try:
        assert process.stdout is not None
        line = process.stdout.readline().strip()
        assert line.startswith("SCRATCH "), line
        scratch = Path(line.removeprefix("SCRATCH "))
        assert process.stdout.readline().strip() == "READY"
        process.terminate()
        process.communicate(timeout=15)
        assert not scratch.exists()
        assert process.returncode == 130
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        if scratch is not None and scratch.exists():
            shutil.rmtree(scratch)


@pytest.mark.parametrize("journal_payload", [None, b""], ids=["missing", "empty"])
def test_drill_rejects_missing_or_empty_journal(
    owner: DataSovereignty,
    keys: tuple[str, bytes],
    tmp_path: Path,
    journal_payload: bytes | None,
) -> None:
    backup = tool()
    destination = tmp_path / "destination"

    def send(header: dict[str, object], paths: list[Path]) -> dict[str, object]:
        return backup.receive(destination, io.BytesIO(packet(header, paths)))

    receipt = backup.build_backup(owner.data_dir, keys[0], send)
    run = destination / "runs" / receipt["run_id"]
    journal = run / "journal.sqlite3.age"
    if journal_payload is None:
        journal.unlink()
    else:
        ciphertext = subprocess.check_output(
            ["age", "-r", keys[0]], input=journal_payload
        )
        journal.write_bytes(ciphertext)
        metadata = run / "receipt.json"
        saved = json.loads(metadata.read_bytes())
        saved["files"][1].update(
            size=len(ciphertext), sha256=hashlib.sha256(ciphertext).hexdigest()
        )
        metadata.write_text(json.dumps(saved))
    result = isolated_drill(run, keys[1])
    assert "journal" in str(result["error"])
    if journal_payload is None:
        assert not result["asked"]
    else:
        assert result["key_cleared"] is True


def test_incompatible_journal_blocks_producer_and_real_drill(
    owner: DataSovereignty, keys: tuple[str, bytes], tmp_path: Path
) -> None:
    backup = tool()
    destination = tmp_path / "destination"

    def send(header: dict[str, object], paths: list[Path]) -> dict[str, object]:
        return backup.receive(destination, io.BytesIO(packet(header, paths)))

    receipt = backup.build_backup(owner.data_dir, keys[0], send)
    run = destination / "runs" / receipt["run_id"]
    journal = owner.data_dir / "interaction-journal.sqlite3"
    portable = tmp_path / "damaged-journal"
    with sqlite3.connect(journal) as db, sqlite3.connect(portable) as copy:
        db.execute(
            "ALTER TABLE interaction_events RENAME COLUMN payload_json TO hidden_payload"
        )
        db.backup(copy)

    damaged = subprocess.check_output(
        ["age", "-r", keys[0]], input=disk_bytes.read_bytes(portable)
    )
    (run / "journal.sqlite3.age").write_bytes(damaged)
    metadata = run / "receipt.json"
    saved = json.loads(metadata.read_bytes())
    saved["files"][1].update(
        size=len(damaged), sha256=hashlib.sha256(damaged).hexdigest()
    )
    metadata.write_text(json.dumps(saved))
    result = isolated_drill(run, keys[1])
    alerts: list[str] = []

    def forbidden(_header: dict[str, object], _paths: list[Path]) -> dict[str, object]:
        pytest.fail("an incompatible journal reached transport")

    with pytest.raises(backup.BackupError, match="JOURNAL_SCHEMA_INVALID"):
        backup.run_notified(
            lambda: backup.build_backup(owner.data_dir, keys[0], forbidden),
            alerts.append,
        )
    assert any("JOURNAL_SCHEMA_INVALID" in alert for alert in alerts)
    assert "JOURNAL_SCHEMA_INVALID" in str(result.get("error"))
    assert result["key_cleared"] is True


@pytest.mark.parametrize(
    ("case", "reason"),
    [
        ("extra-nullable", "JOURNAL_SCHEMA_INVALID"),
        ("extra-nullable-interactions", "JOURNAL_SCHEMA_INVALID"),
        ("extra-not-null", "JOURNAL_SCHEMA_INVALID"),
        ("wrong-type", "JOURNAL_SCHEMA_INVALID"),
        ("same-affinity-type", "JOURNAL_SCHEMA_INVALID"),
        ("wrong-nullability", "JOURNAL_SCHEMA_INVALID"),
        ("broken-index", "JOURNAL_INTEGRITY_FAILED"),
        ("zero-byte", "JOURNAL_EMPTY"),
        ("initialized-empty", None),
        ("with-accounts", None),
    ],
)
def test_journal_declared_schema_and_named_failures(
    owner: DataSovereignty,
    keys: tuple[str, bytes],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
    reason: str | None,
) -> None:
    from contextlib import closing
    from unittest.mock import Mock

    from therapy.observability.journal import JournalStore

    backup = tool()
    destination = tmp_path / "destination"

    def send(header: dict[str, object], paths: list[Path]) -> dict[str, object]:
        return backup.receive(destination, io.BytesIO(packet(header, paths)))

    receipt = backup.build_backup(owner.data_dir, keys[0], send)
    run = destination / "runs" / receipt["run_id"]
    fixture = tmp_path / "journal-fixture.sqlite3"
    if case == "zero-byte":
        fixture.touch()
    else:
        JournalStore(fixture).close()
        with closing(sqlite3.connect(fixture)) as db:
            db.execute("PRAGMA journal_mode=DELETE")
            if case not in {"initialized-empty", "with-accounts"}:
                db.execute("""INSERT INTO interactions
                    (interaction_id, schema_version, payload_encoding, trace_id, span_id,
                     operation, provider, status, started_at, canonical_request_json,
                     provider_request_json, checksum, next_sequence, created_at, updated_at)
                    VALUES('i', 1, 'json-v1', 't', 's', 'test', 'provider-value', 'status-value',
                           '2026-12-01', '{}', '{}', 'dummy', 12, '2026-12-01', '2026-12-01')""")
                db.executemany(
                    "INSERT INTO interaction_events VALUES('i', ?, 'test', '2026-12-01', '{}', 'dummy')",
                    [(n,) for n in range(12)],
                )
                db.commit()
            if case == "extra-nullable":
                db.execute("ALTER TABLE interaction_events ADD COLUMN unexpected TEXT")
            elif case == "extra-nullable-interactions":
                db.execute("ALTER TABLE interactions ADD COLUMN unexpected TEXT")
            elif case == "with-accounts":
                db.execute("ALTER TABLE interactions ADD COLUMN account_id TEXT NULL")
                db.execute("CREATE TABLE erased_accounts (account_id TEXT PRIMARY KEY)")
            elif case in {
                "extra-not-null",
                "wrong-type",
                "same-affinity-type",
                "wrong-nullability",
                "broken-index",
            }:
                table, old, new = {
                    "extra-not-null": (
                        "interaction_events",
                        "checksum TEXT NOT NULL,",
                        "checksum TEXT NOT NULL, unexpected TEXT NOT NULL,",
                    ),
                    "wrong-type": (
                        "interaction_events",
                        "sequence INTEGER NOT NULL",
                        "sequence TEXT NOT NULL",
                    ),
                    "same-affinity-type": (
                        "interaction_events",
                        "sequence INTEGER NOT NULL",
                        "sequence INT NOT NULL",
                    ),
                    "wrong-nullability": (
                        "interaction_events",
                        "payload_json TEXT NOT NULL",
                        "payload_json TEXT",
                    ),
                    "broken-index": (
                        "idx_interactions_status",
                        "status, updated_at",
                        "provider, updated_at",
                    ),
                }[case]
                db.execute("PRAGMA writable_schema=ON")
                db.execute(
                    "UPDATE sqlite_schema SET sql=replace(sql, ?, ?) WHERE name=?",
                    (old, new, table),
                )
            db.commit()

    journal = subprocess.check_output(
        ["age", "-r", keys[0]], input=fixture.read_bytes()
    )
    (run / "journal.sqlite3.age").write_bytes(journal)
    metadata = run / "receipt.json"
    saved = json.loads(metadata.read_bytes())
    saved["files"][1].update(
        size=len(journal), sha256=hashlib.sha256(journal).hexdigest()
    )
    metadata.write_text(json.dumps(saved))
    result = isolated_drill(run, keys[1])
    alerts: list[str] = []
    encrypted = Mock(wraps=backup._encrypt)
    monkeypatch.setattr(backup, "_encrypt", encrypted)
    transport = Mock(wraps=send)

    def produce() -> object:
        return backup.build_backup(owner.data_dir, keys[0], transport, journal=fixture)

    if reason is None:
        assert result["ok"] is True
        assert backup.run_notified(produce, alerts.append)
        assert encrypted.call_count == 2
        assert transport.call_count == 1
        assert alerts == []
    else:
        assert reason in str(result.get("error"))
        with pytest.raises(backup.BackupError, match=reason):
            backup.run_notified(produce, alerts.append)
        encrypted.assert_not_called()
        transport.assert_not_called()
        assert len(alerts) == 1
        assert reason in alerts[0]
    assert result["key_cleared"] is True
