"""Logical owner-data backup, separate journal, restricted receiver and private drill."""

from __future__ import annotations

import argparse
import base64
import fcntl
import hashlib
import ipaddress
import json
import math
import os
import re
import selectors
import shutil
import signal
import socket
import sqlite3
import subprocess
import sys
import tempfile
import termios
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import closing, nullcontext
from datetime import UTC, datetime
from pathlib import Path
from typing import BinaryIO, NotRequired, TypedDict, cast
from uuid import uuid4

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

from therapy.backup_guard import (
    IdentityBuffer,
    protect_memory,
    require_runtime,
    swap_is_blocked,
)
from therapy.backup_source import (
    JOURNAL_FAILURES,
    SourceError,
    require_nonempty_journal,
    validate_journal,
)
from therapy.backup_source import (
    check_source_budget as check_source_budget,
)
from therapy.backup_source import (
    journal_bytes as journal_bytes,
)
from therapy.backup_source import (
    reader_export as reader_export,
)

NAMES = ("owner.json.age", "journal.sqlite3.age")
AGE_HEADER = b"age-encryption.org/v1\n"
MAX_FILE_BYTES = 2 * 1024**3
MAX_PAIR_PLAINTEXT = 64 * 1024**2


BackupError = SourceError


class Artifact(TypedDict):
    name: str
    size: int
    sha256: str


class Receipt(TypedDict):
    run_id: str
    created_at: float
    files: list[Artifact]
    received_at: float
    producer_signature: NotRequired[str]


type Transport = Callable[[dict[str, object], list[Path]], dict[str, object]]


def _digest(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _sync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def upload_header(
    run_id: str,
    created_at: float,
    payloads: Sequence[tuple[str, bytes | Path]],
) -> dict[str, object]:
    files: list[Artifact] = []
    for name, payload in payloads:
        files.append(
            {
                "name": name,
                "size": payload.stat().st_size
                if isinstance(payload, Path)
                else len(payload),
                "sha256": _digest(payload)
                if isinstance(payload, Path)
                else hashlib.sha256(payload).hexdigest(),
            }
        )
    return {
        "action": "upload",
        "run_id": run_id,
        "created_at": created_at,
        "files": files,
    }


def sign_header(header: dict[str, object], key: Ed25519PrivateKey) -> dict[str, object]:
    return {**header, "producer_signature": key.sign(_signed_bytes(header)).hex()}


def _signed_bytes(header: dict[str, object]) -> bytes:
    payload = {key: header[key] for key in ("run_id", "created_at", "files")}
    return json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def verify_header(header: dict[str, object], public: bytes) -> None:
    try:
        signature = header["producer_signature"]
        if not isinstance(signature, str):
            raise ValueError("signature must be text")
        Ed25519PublicKey.from_public_bytes(public).verify(
            bytes.fromhex(signature), _signed_bytes(header)
        )
    except (InvalidSignature, KeyError, ValueError, TypeError) as error:
        raise BackupError("invalid producer attestation") from error


def _manifest(header: dict[str, object]) -> Receipt:
    fields = (
        {"action", "run_id", "created_at", "files"}
        if "action" in header
        else {"run_id", "created_at", "files", "received_at"}
    )
    if "producer_signature" in header:
        fields.add("producer_signature")
    if set(header) != fields:
        raise BackupError("unknown backup metadata field")
    run_id, created, files = (
        header.get("run_id"),
        header.get("created_at"),
        header.get("files"),
    )
    if not isinstance(run_id, str) or not re.fullmatch(
        r"\d{8}T\d{6}Z-[a-f0-9]{32}", run_id
    ):
        raise BackupError("invalid backup identity")
    if type(created) not in (int, float) or not math.isfinite(cast(float, created)):
        raise BackupError("invalid backup timestamp")
    if cast(float, created) <= 0 or cast(float, created) > time.time() + 300:
        raise BackupError("invalid backup timestamp")
    if not isinstance(files, list) or len(cast(list[object], files)) != len(NAMES):
        raise BackupError("backup needs owner and journal artifacts")
    for expected, raw in zip(NAMES, cast(list[object], files), strict=True):
        if not isinstance(raw, dict):
            raise BackupError("invalid backup artifact")
        item = cast(dict[str, object], raw)
        if set(item) != {"name", "size", "sha256"}:
            raise BackupError("unknown artifact metadata field")
        size, digest = item.get("size"), item.get("sha256")
        if item.get("name") != expected or type(size) is not int:
            raise BackupError("invalid backup artifact")
        if not len(AGE_HEADER) <= size <= MAX_FILE_BYTES:
            raise BackupError("invalid encrypted artifact size")
        if not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest):
            raise BackupError("invalid backup checksum")
    receipt: Receipt = {
        "run_id": run_id,
        "created_at": float(cast(float, created)),
        "files": cast(list[Artifact], files),
        "received_at": float(cast(float, header.get("received_at", time.time()))),
    }

    if "producer_signature" in header:
        receipt["producer_signature"] = cast(str, header["producer_signature"])
    return receipt


def latest(root: Path, *, producer_public: bytes | None = None) -> Receipt | None:
    runs = root / "runs"
    if not runs.exists():
        return None
    candidates: list[tuple[Receipt, Path]] = []
    for run in runs.iterdir():
        if run.is_symlink() or not run.is_dir():
            raise BackupError("unexpected backup entry")
        if not (run / "COMMITTED").is_file():
            continue
        receipt = _manifest(json.loads((run / "receipt.json").read_bytes()))
        if producer_public is not None:
            verify_header(dict(receipt), producer_public)
        if receipt["run_id"] != run.name:
            raise BackupError("backup receipt identity mismatch")
        candidates.append((receipt, run))
    if not candidates:
        return None
    receipt, run = max(candidates, key=lambda pair: pair[0]["created_at"])
    if not _has_commit_marker(run, receipt):
        raise BackupError("verified backup completion marker is invalid")
    _verify_artifacts(run, receipt)
    return receipt


def _verify_artifacts(run: Path, receipt: Receipt) -> None:
    for item in receipt["files"]:
        path = run / item["name"]
        if not path.is_file():
            raise BackupError(f"missing backup artifact: {item['name']}")
        if (
            path.is_symlink()
            or path.stat().st_size != item["size"]
            or _digest(path) != item["sha256"]
        ):
            raise BackupError("completed backup checksum mismatch")


def _consume_pair(source: BinaryIO, receipt: Receipt, stage: Path | None) -> None:
    for item in receipt["files"]:
        remaining = item["size"]
        prefix = source.read(min(len(AGE_HEADER), remaining))
        if prefix != AGE_HEADER:
            raise BackupError("artifact is not age encrypted")
        digest = hashlib.sha256(prefix)
        target = (
            (stage / item["name"]).open("xb")
            if stage is not None
            else nullcontext(None)
        )
        with target as output:
            if output is not None:
                output.write(prefix)
            remaining -= len(prefix)
            while remaining:
                chunk = source.read(min(128 * 1024, remaining))
                if not chunk:
                    raise BackupError("truncated ciphertext upload")
                if output is not None:
                    output.write(chunk)
                digest.update(chunk)
                remaining -= len(chunk)
            if output is not None:
                output.flush()
                os.fsync(output.fileno())
        if digest.hexdigest() != item["sha256"]:
            raise BackupError("ciphertext checksum mismatch")
    if source.read(1):
        raise BackupError("unexpected bytes after backup pair")


def _commit_record(receipt: Receipt) -> bytes:
    return (
        json.dumps(
            {"run_id": receipt["run_id"], "files": receipt["files"]},
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n"
    ).encode("ascii")


def _has_commit_marker(run: Path, receipt: Receipt) -> bool:
    marker = run / "COMMITTED"
    if marker.is_symlink() or not marker.is_file():
        return False
    expected = _commit_record(receipt)
    with marker.open("rb") as saved:
        return saved.read(len(expected) + 1) == expected


def _commit_pair(root: Path, final: Path, receipt: Receipt) -> None:
    marker = final / "COMMITTED"
    pending = final / ".COMMITTED.pending"
    _verify_artifacts(final, receipt)
    pending.unlink(missing_ok=True)
    try:
        _sync_directory(final)
        _sync_directory(final.parent)
        _sync_directory(root)
        with pending.open("xb") as commit:
            commit.write(_commit_record(receipt))
            commit.flush()
            os.fsync(commit.fileno())
        os.replace(pending, marker)
        _sync_directory(final)
    except BaseException:
        marker.unlink(missing_ok=True)
        pending.unlink(missing_ok=True)
        raise


def require_archive_filesystem(root: Path, expected_uuid: str, max_bytes: int) -> None:
    try:
        details = json.loads(
            subprocess.check_output(
                [
                    "findmnt",
                    "--json",
                    "--mountpoint",
                    str(root),
                    "-o",
                    "TARGET,UUID,SIZE",
                    "--bytes",
                ],
                timeout=5,
            )
        )
        filesystems = details["filesystems"]
        if len(filesystems) != 1:
            raise ValueError("one archive mount required")
        filesystem = filesystems[0]
        if (
            Path(filesystem["target"]).resolve() != root.resolve()
            or filesystem["uuid"] != expected_uuid
            or not 0 < int(filesystem["size"]) <= max_bytes
        ):
            raise ValueError("archive mount identity or capacity mismatch")
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        subprocess.SubprocessError,
    ) as error:
        raise BackupError(
            "required capped archive filesystem is absent or wrong"
        ) from error


def receive(
    root: Path,
    source: BinaryIO,
    *,
    max_total_bytes: int = 7 * 1024**3,
    producer_public: bytes | None = None,
) -> dict[str, object]:
    if root.is_symlink():
        raise BackupError("backup root must not be a symlink")
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    descriptor = os.open(
        root / ".receiver.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600
    )
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise BackupError("one receiver session is already active") from error
        return _receive_locked(
            root,
            source,
            max_total_bytes=max_total_bytes,
            producer_public=producer_public,
        )
    finally:
        os.close(descriptor)


def _receive_locked(
    root: Path, source: BinaryIO, *, max_total_bytes: int, producer_public: bytes | None
) -> dict[str, object]:
    line = source.readline(8193)
    if not line.endswith(b"\n") or len(line) > 8192:
        raise BackupError("invalid backup request")
    header: object = json.loads(line)
    if not isinstance(header, dict):
        raise BackupError("invalid backup request")
    request = cast(dict[str, object], header)
    if request.get("action") == "status":
        if set(request) != {"action"}:
            raise BackupError("unknown status metadata field")
        return {"latest": latest(root, producer_public=producer_public)}
    if request.get("action") != "upload":
        raise BackupError("unsupported backup request")
    if producer_public is not None:
        verify_header(request, producer_public)
    receipt = _manifest(request)
    if root.is_symlink():
        raise BackupError("backup root must not be a symlink")
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    for name in ("runs", ".incoming"):
        path = root / name
        if path.is_symlink():
            raise BackupError("backup directory must not be a symlink")
        path.mkdir(mode=0o700, exist_ok=True)
    final = root / "runs" / receipt["run_id"]
    existing = None
    if final.exists():
        existing = _manifest(json.loads((final / "receipt.json").read_bytes()))
        if any(
            existing[field] != receipt[field]
            for field in ("run_id", "created_at", "files")
        ):
            raise BackupError("backup already exists; refusing overwrite")
        _verify_artifacts(final, existing)
        _consume_pair(source, existing, None)
        if not _has_commit_marker(final, existing):
            _commit_pair(root, final, existing)
        return dict(existing)
    used = 0
    for path in root.rglob("*"):
        if path.is_symlink():
            raise BackupError("unexpected backup symlink")
        if path.is_file():
            used += path.stat().st_size
    needed = sum(item["size"] for item in receipt["files"]) + 16384
    if (
        used + needed > max_total_bytes
        or shutil.disk_usage(root).free < needed + 64 * 1024**2
    ):
        raise BackupError("destination quota budget or free-space reserve exceeded")
    with tempfile.TemporaryDirectory(
        prefix="upload-", dir=root / ".incoming"
    ) as temporary:
        stage = Path(temporary)
        _consume_pair(source, receipt, stage)
        with (stage / "receipt.json").open("x") as output:
            json.dump(receipt, output, sort_keys=True)
            output.flush()
            os.fsync(output.fileno())
        _sync_directory(stage)
        os.rename(stage, final)
        _commit_pair(root, final, receipt)
    return dict(receipt)


def _encrypt(payload: bytes | Path, recipient: str, output: Path) -> None:
    command = ["age", "-r", recipient, "-o", str(output)]
    if isinstance(payload, Path):
        command.append(str(payload))
        result = subprocess.run(
            command, capture_output=True, timeout=600, env=child_environment()
        )
    else:
        result = subprocess.run(
            command,
            input=payload,
            capture_output=True,
            timeout=600,
            env=child_environment(),
        )
    if result.returncode:
        raise BackupError("age encryption failed")
    with output.open("rb") as encrypted:
        os.fsync(encrypted.fileno())


def native_recipient(recipient: str) -> str:
    if not re.fullmatch(r"age1[qpzry9x8gf2tvdw0s3jn54khce6mua7l]{58}", recipient):
        raise BackupError("one canonical native X25519 age recipient is required")
    result = subprocess.run(
        ["age", "-r", recipient], input=b"", capture_output=True, timeout=5
    )
    if result.returncode:
        raise BackupError("invalid native age recipient")
    return recipient


def create_canary(recipient: str, directory: Path) -> None:
    recipient = native_recipient(recipient)
    directory.mkdir(mode=0o700, parents=True, exist_ok=False)
    challenge = os.urandom(32).hex()
    _encrypt(challenge.encode() + b"\n", recipient, directory / "canary.age")
    (directory / "challenge.json").write_text(
        json.dumps(
            {
                "recipient": recipient,
                "challenge_sha256": hashlib.sha256(challenge.encode()).hexdigest(),
            }
        )
    )


def confirm_canary(directory: Path, response: str, proof: Path) -> None:
    challenge = json.loads((directory / "challenge.json").read_text())
    if (
        not re.fullmatch(r"[a-f0-9]{64}", response)
        or hashlib.sha256(response.encode()).hexdigest()
        != challenge["challenge_sha256"]
    ):
        raise BackupError("canary proof did not match")
    native_recipient(challenge["recipient"])
    with proof.open("x") as output:
        json.dump(
            {
                "recipient": challenge["recipient"],
                "canary_sha256": _digest(directory / "canary.age"),
                "confirmed_at": time.time(),
            },
            output,
        )


def require_recipient_proof(recipient: str, proof: Path | None) -> None:
    native_recipient(recipient)
    try:
        raw: object = json.loads(proof.read_text()) if proof is not None else {}
        if not isinstance(raw, dict):
            raise BackupError("invalid recipient proof")
        saved = cast(dict[str, object], raw)
    except (OSError, ValueError) as error:
        raise BackupError(
            "owner canary proof is required before real export"
        ) from error
    if (
        saved.get("recipient") != recipient
        or not isinstance(saved.get("canary_sha256"), str)
        or not re.fullmatch(r"[a-f0-9]{64}", cast(str, saved.get("canary_sha256", "")))
        or not isinstance(saved.get("confirmed_at"), (int, float))
    ):
        raise BackupError("owner canary proof for this exact recipient is required")


def build_backup(
    data_dir: Path,
    recipient: str,
    transport: Transport,
    *,
    journal: Path | None = None,
    recipient_proof: Path | None = None,
    signing_key: Ed25519PrivateKey | None = None,
) -> dict[str, object]:
    require_recipient_proof(recipient, recipient_proof)
    if journal is None or journal.resolve() == (data_dir / "therapy-v2.db").resolve():
        raise BackupError("verified separate diagnostics journal path is required")
    check_source_budget(data_dir)
    started = time.time()
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ-") + uuid4().hex
    generation = (data_dir.stat().st_dev, data_dir.stat().st_ino)
    owner = reader_export(data_dir)
    diagnostics = journal_bytes(journal)
    if (data_dir.stat().st_dev, data_dir.stat().st_ino) != generation:
        raise BackupError("SOURCE_REPLACED during pair capture")
    if len(owner) + len(diagnostics) > MAX_PAIR_PLAINTEXT:
        raise BackupError("owner plus journal exceeds the fixed drill memory budget")
    # Persistent staging contains ciphertext only, including interrupted runs.
    with tempfile.TemporaryDirectory(prefix="therapy-ciphertext-") as temporary:
        stage = Path(temporary)
        _encrypt(owner, recipient, stage / NAMES[0])
        del owner
        _encrypt(diagnostics, recipient, stage / NAMES[1])
        del diagnostics
        paths = [stage / name for name in NAMES]
        header = upload_header(run_id, started, list(zip(NAMES, paths, strict=True)))
        if signing_key is not None:
            header = sign_header(header, signing_key)
        receipt = transport(header, paths)
        if any(
            receipt.get(field) != header[field]
            for field in ("run_id", "created_at", "files")
        ):
            raise BackupError("destination verification receipt mismatch")
        return receipt


def ssh_command(destination: str, identity: Path, known_hosts: Path) -> list[str]:
    user, separator, host = destination.partition("@")
    if not separator or not re.fullmatch(r"[a-zA-Z0-9_.-]+", user):
        raise BackupError("use an explicit tailnet SSH destination")
    if not re.fullmatch(r"[a-zA-Z0-9-]+\.[a-zA-Z0-9-]+\.ts\.net", host):
        try:
            address = ipaddress.ip_address(host)
        except ValueError as error:
            raise BackupError("use an explicit tailnet SSH destination") from error
        allowed = (
            ipaddress.ip_network("100.64.0.0/10")
            if address.version == 4
            else ipaddress.ip_network("fd7a:115c:a1e0::/48")
        )
        if address not in allowed:
            raise BackupError("use an explicit tailnet SSH destination")
    options = [
        "IdentitiesOnly=yes",
        "BatchMode=yes",
        "StrictHostKeyChecking=yes",
        "UserKnownHostsFile=" + str(known_hosts),
        "GlobalKnownHostsFile=/dev/null",
        "VerifyHostKeyDNS=no",
        "KnownHostsCommand=none",
        "ControlMaster=no",
        "ControlPath=none",
        "ControlPersist=no",
        "IdentityAgent=none",
        "IdentityFile=none",
        "CertificateFile=none",
        "PasswordAuthentication=no",
        "KbdInteractiveAuthentication=no",
        "ClearAllForwardings=yes",
        "ForwardAgent=no",
        "ForwardX11=no",
        "PermitLocalCommand=no",
        "ProxyCommand=none",
        "ProxyJump=none",
        "ConnectTimeout=5",
        "ServerAliveInterval=5",
        "ServerAliveCountMax=2",
    ]
    command = ["ssh", "-F", "/dev/null", "-i", str(identity), "-T"]
    for option in options:
        command.extend(["-o", option])
    return command + [destination, "therapy-backup"]


def run_exchange(
    command: list[str], payload: bytes | Iterator[bytes], *, timeout: float
) -> bytes:
    chunks = iter([payload]) if isinstance(payload, bytes) else payload
    deadline = time.monotonic() + timeout
    output = bytearray()
    errors = bytearray()
    with subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE
    ) as process:
        assert (
            process.stdin is not None
            and process.stdout is not None
            and process.stderr is not None
        )
        with selectors.DefaultSelector() as selector:
            for stream, event in (
                (process.stdin, selectors.EVENT_WRITE),
                (process.stdout, selectors.EVENT_READ),
                (process.stderr, selectors.EVENT_READ),
            ):
                os.set_blocking(stream.fileno(), False)
                selector.register(stream, event)
            pending = memoryview(b"")
            try:
                while selector.get_map():
                    left = deadline - time.monotonic()
                    if left <= 0:
                        raise subprocess.TimeoutExpired(command, timeout)
                    for key, event in selector.select(left):
                        stream = key.fileobj
                        fd = key.fd
                        if event & selectors.EVENT_WRITE:
                            if not pending:
                                try:
                                    pending = memoryview(next(chunks))
                                except StopIteration:
                                    selector.unregister(stream)
                                    process.stdin.close()
                                    continue
                            try:
                                count = os.write(fd, pending[:65536])
                                pending = pending[count:]
                            except BrokenPipeError:
                                selector.unregister(stream)
                                process.stdin.close()
                        else:
                            data = os.read(fd, 65536)
                            if not data:
                                selector.unregister(stream)
                                continue
                            target = output if fd == process.stdout.fileno() else errors
                            target.extend(data)
                            if len(target) > 65536:
                                raise BackupError(
                                    "destination response exceeds metadata limit"
                                )
                process.wait(timeout=max(0.001, deadline - time.monotonic()))
                if process.returncode:
                    if (
                        process.returncode == 255
                        and Path(command[0]).name == "ssh"
                        and re.search(
                            rb"(?m)^[^\s:]+@[^\s]+: Permission denied \(publickey(?:,[a-z-]+)*\)\.\r?$",
                            errors,
                        )
                    ):
                        raise BackupError(
                            "SSH_IDENTITY_REFUSED: server rejected the configured SSH key"
                        )
                    raise BackupError("backup SSH exchange failed")
                return bytes(output)
            except BaseException:
                process.kill()
                process.wait()
                raise


def require_ssh_identity(identity: Path) -> None:
    if not identity.is_file() or not os.access(identity, os.R_OK, effective_ids=True):
        raise BackupError(
            "SSH_IDENTITY_UNAVAILABLE: configured SSH identity is missing or unreadable"
        )


def ssh_transport(
    destination: str, identity: Path, *, known_hosts: Path | None = None
) -> Transport:
    if known_hosts is None:
        raise BackupError("an exclusive host pin is required")
    require_ssh_identity(identity)
    command = ssh_command(destination, identity, known_hosts)

    def send(header: dict[str, object], paths: list[Path]) -> dict[str, object]:
        require_ssh_identity(identity)

        def chunks() -> Iterator[bytes]:
            yield json.dumps(header).encode() + b"\n"
            for path in paths:
                with path.open("rb") as encrypted:
                    while block := encrypted.read(65536):
                        yield block

        limit = 15.0 if header.get("action") == "status" else 600.0
        output = run_exchange(command, chunks(), timeout=limit)
        result: object = json.loads(output)
        if not isinstance(result, dict):
            raise BackupError("invalid destination response")
        return cast(dict[str, object], result)

    return send


def run_notified(
    operation: Callable[[], object], notify: Callable[[str], object]
) -> object:
    try:
        return operation()
    except BackupError as error:
        code = str(error).split(":", 1)[0]
        if code in {
            "SOURCE_SNAPSHOT_TIMEOUT",
            "SOURCE_UNSAFE_WAL",
            "SOURCE_CHANGED_DURING_SNAPSHOT",
            *JOURNAL_FAILURES,
        }:
            notify(f"TheraPy backup failed: {code}. No backup was published.")
        else:
            notify(
                "TheraPy backup failed: BACKUP_FAILED. No successful receipt was recorded."
            )
        raise


def check_freshness(
    status: Callable[[], dict[str, object] | None],
    notify: Callable[[str], object],
    *,
    now: float | None = None,
) -> bool:
    now = time.time() if now is None else now
    message = (
        "TheraPy backup could not be checked. Check the backup host and nightly job."
    )
    try:
        receipt = status()
        if receipt is None:
            message = "TheraPy has no verified nightly backup."
        else:
            created = float(cast(float, receipt["created_at"]))
            if math.isfinite(created) and 0 <= now - created <= 86400:
                return True
            message = "TheraPy's newest verified backup is older than a day, or its clock is invalid."
    except BackupError as error:
        reason = str(error).split(":", 1)[0]
        if reason in {"SSH_IDENTITY_UNAVAILABLE", "SSH_IDENTITY_REFUSED"}:
            message = f"TheraPy backup could not be checked: {reason}."
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        subprocess.SubprocessError,
    ):
        pass
    notify(message)
    return False


def swap_enabled() -> bool:
    return len(Path("/proc/swaps").read_text().splitlines()) != 1


def _wipe_tree(root: Path) -> None:
    zeros = b"\0" * (128 * 1024)
    for path in root.rglob("*"):
        if path.is_file() and not path.is_symlink():
            with path.open("r+b", buffering=0) as output:
                remaining = path.stat().st_size
                while remaining:
                    size = min(len(zeros), remaining)
                    output.write(zeros[:size])
                    remaining -= size
    shutil.rmtree(root)


def cleanup_scratch(root: Path) -> None:
    previous = {
        number: signal.getsignal(number) for number in (signal.SIGINT, signal.SIGTERM)
    }
    try:
        for number in previous:
            signal.signal(number, lambda _number, _frame: None)
        _wipe_tree(root)
        if root.exists():
            raise BackupError("private scratch cleanup did not complete")
    finally:
        for number, handler in previous.items():
            signal.signal(number, handler)


def read_identity() -> IdentityBuffer:
    descriptor = os.open("/dev/tty", os.O_RDWR | os.O_NOCTTY)
    old = termios.tcgetattr(descriptor)
    hidden = list(old)
    hidden[3] &= ~termios.ECHO
    key = IdentityBuffer()
    try:
        termios.tcsetattr(descriptor, termios.TCSAFLUSH, hidden)
        os.write(descriptor, b"Private age identity, one line, hidden: ")
        while key.length < key.capacity:
            view = memoryview(key.memory)[key.length : key.length + 1]
            try:
                count = os.readv(descriptor, [view])
            finally:
                view.release()
            if not count:
                break
            value = key.memory[key.length]
            key.length += 1
            if value in (10, 13):
                key.memory[key.length - 1] = 10
                return key
        raise BackupError("identity input is missing or too long")
    except BaseException:
        key.close()
        raise
    finally:
        termios.tcsetattr(descriptor, termios.TCSAFLUSH, old)
        os.write(descriptor, b"\n")
        os.close(descriptor)


def clear_identity(key: IdentityBuffer | bytearray) -> None:
    if isinstance(key, IdentityBuffer):
        key.close()
    else:
        key[:] = b"\0" * len(key)


def child_environment() -> dict[str, str]:
    names = ("LD_PRELOAD", "TMPDIR", "TMP", "TEMP", "SQLITE_TMPDIR", "XDG_CACHE_HOME")
    return {
        "PATH": "/usr/bin:/bin",
        "LANG": "C.UTF-8",
        **{name: os.environ[name] for name in names if name in os.environ},
    }


def decrypt_bytes(ciphertext: Path, identity: IdentityBuffer | bytearray) -> bytes:
    read_fd, write_fd = os.pipe()
    try:
        if isinstance(identity, IdentityBuffer):
            view = identity.view()
            try:
                os.write(write_fd, view)
            finally:
                view.release()
        else:
            os.write(write_fd, identity)
        os.close(write_fd)
        write_fd = -1
        result = subprocess.run(
            ["age", "-d", "-i", f"/proc/self/fd/{read_fd}", str(ciphertext)],
            pass_fds=(read_fd,),
            env=child_environment(),
            capture_output=True,
            timeout=600,
        )
        if result.returncode:
            raise BackupError("backup decryption/authentication failed")
        return result.stdout
    finally:
        os.close(read_fd)
        if write_fd >= 0:
            os.close(write_fd)


def _restore_view(snapshot: dict[str, object]) -> dict[str, object]:
    tables = cast(dict[str, list[dict[str, object]]], snapshot["tables"])
    files = cast(list[dict[str, object]], snapshot["files"])
    payloads = {
        cast(str, item["path"]): hashlib.sha256(
            base64.b64decode(cast(str, item["content_base64"]))
        ).hexdigest()
        for item in files
    }
    for table, column in (
        ("turns", "audio_path"),
        ("research_documents", "artifact_path"),
    ):
        for row in tables[table]:
            relative = row.get(column)
            if relative is not None:
                row[column] = payloads[cast(str, relative)]
    for row in tables["voice_intake"]:
        if row.get("state") == "transcribing":
            row["state"] = "pending_transcription"
            row["recovery_phase"] = "placement"
    return {
        "tables": tables,
        "files": sorted(
            (
                cast(str, item["path"]).split("/")[0],
                item["size"],
                payloads[cast(str, item["path"])],
            )
            for item in files
        ),
    }


def drill(
    run: Path,
    prompt: Callable[[], IdentityBuffer | bytearray] = read_identity,
    *,
    observe_scratch: Callable[[Path], object] | None = None,
) -> dict[str, object]:
    if swap_enabled() and not swap_is_blocked():
        raise BackupError("restore drill requires blocked swap")
    runtime = Path(os.environ.get("THERAPY_BACKUP_RUNTIME", "/run/therapy-backup"))
    require_runtime(runtime)
    receipt = _manifest(json.loads((run / "receipt.json").read_bytes()))
    _verify_artifacts(run, receipt)
    required = 6 * sum((run / name).stat().st_size for name in NAMES) + 1_500_000_000
    available = next(
        int(line.split()[1]) * 1024
        for line in Path("/proc/meminfo").read_text().splitlines()
        if line.startswith("MemAvailable:")
    )
    if (
        available < required
        or shutil.disk_usage(runtime).free < required - 1_500_000_000
    ):
        raise BackupError("not enough memory for a safe isolated restore drill")
    scratch = Path(tempfile.mkdtemp(prefix="therapy-restore-drill-", dir=runtime))
    key: IdentityBuffer | bytearray = bytearray()
    try:
        if observe_scratch is not None:
            observe_scratch(scratch)
        key = prompt()
        saved: object = json.loads(decrypt_bytes(run / NAMES[0], key))
        if not isinstance(saved, dict):
            raise BackupError("invalid owner archive")
        journal = scratch / "journal.sqlite3"
        require_nonempty_journal(
            journal.write_bytes(decrypt_bytes(run / NAMES[1], key))
        )
        with closing(sqlite3.connect(journal)) as connection:
            validate_journal(connection)
        from therapy.data import DataSovereignty

        service = DataSovereignty(scratch / "restored")
        archive = cast(dict[str, object], saved)
        try:
            service.restore_snapshot(archive)
            restored = service.export_snapshot()
            if _restore_view(archive) != _restore_view(restored):
                raise BackupError("restored owner rows or file bytes differ")
        finally:
            service.store.invalidate_connections()
            service.model.invalidate_connections()
        return {
            "ok": True,
            "tables": len(cast(dict[str, object], restored["tables"])),
            "files": len(cast(list[object], restored["files"])),
        }
    finally:
        clear_identity(key)
        cleanup_scratch(scratch)


def notify_owner(message: str) -> None:
    subprocess.run(
        ["jnet", "notify", "--title", "TheraPy backup", "--priority", "high", message],
        check=True,
        timeout=30,
    )


def connect_drill(path: Path, *, unrecorded_terminal: bool) -> dict[str, object]:
    if not unrecorded_terminal or not sys.stdin.isatty():
        raise BackupError("owner must use a confirmed unrecorded interactive terminal")
    if not swap_is_blocked():
        raise BackupError("owner terminal connector requires blocked swap")
    protect_memory()
    with socket.socket(socket.AF_UNIX) as connection:
        connection.settimeout(600)
        connection.connect(str(path))
        with read_identity() as key:
            view = key.view()
            try:
                connection.sendall(view)
            finally:
                view.release()
        connection.shutdown(socket.SHUT_WR)
        result = bytearray()
        while block := connection.recv(4096):
            result.extend(block)
            if len(result) > 16384:
                raise BackupError("invalid drill verdict")
    saved: object = json.loads(result)
    if isinstance(saved, dict):
        failure = cast(dict[str, object], saved).get("failure")
        if isinstance(failure, str) and failure in JOURNAL_FAILURES:
            raise BackupError(f"{failure}: {JOURNAL_FAILURES[failure]}")
    if (
        not isinstance(saved, dict)
        or cast(dict[str, object], saved).get("ok") is not True
    ):
        raise BackupError("restore drill failed")
    return cast(dict[str, object], saved)


def main() -> int:
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    producer = commands.add_parser("backup")
    producer.add_argument("--data-dir", type=Path, required=True)
    producer.add_argument("--journal", type=Path, required=True)
    producer.add_argument("--recipient-file", type=Path, required=True)
    producer.add_argument("--recipient-proof", type=Path, required=True)
    producer.add_argument("--signing-key", type=Path, required=True)
    for name in ("backup", "check"):
        command = producer if name == "backup" else commands.add_parser(name)
        command.add_argument("--destination", required=True)
        command.add_argument("--ssh-key", type=Path, required=True)
        command.add_argument("--known-hosts", type=Path, required=True)
        if name == "check":
            command.add_argument("--producer-public", type=Path, required=True)
    receiver = commands.add_parser("receive")
    receiver.add_argument("--root", type=Path, required=True)
    receiver.add_argument("--producer-public", type=Path, required=True)
    receiver.add_argument("--max-total-bytes", type=int, default=7 * 1024**3)
    receiver.add_argument("--filesystem-uuid", required=True)
    receiver.add_argument("--filesystem-max-bytes", type=int, default=8 * 1024**3)
    for name in ("drill", "drill-worker"):
        commands.add_parser(name).add_argument("--run", type=Path, required=True)
    connector = commands.add_parser("drill-connect")
    connector.add_argument(
        "--socket", type=Path, default=Path("/run/therapy-backup-drill.socket")
    )
    connector.add_argument("--unrecorded-terminal", action="store_true")
    canary = commands.add_parser("canary")
    canary.add_argument("--recipient-file", type=Path, required=True)
    canary.add_argument("--directory", type=Path, required=True)
    confirm = commands.add_parser("confirm-canary")
    confirm.add_argument("--directory", type=Path, required=True)
    confirm.add_argument("--proof", type=Path, required=True)
    args = parser.parse_args()

    def interrupted(_signum: int, _frame: object) -> None:
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupted)
    try:
        if args.command == "backup":
            require_runtime(
                Path(os.environ.get("THERAPY_BACKUP_RUNTIME", "/run/therapy-backup"))
            )

            def produce() -> object:
                recipient = args.recipient_file.read_text().strip()
                return build_backup(
                    args.data_dir,
                    recipient,
                    ssh_transport(
                        args.destination, args.ssh_key, known_hosts=args.known_hosts
                    ),
                    journal=args.journal,
                    recipient_proof=args.recipient_proof,
                    signing_key=Ed25519PrivateKey.from_private_bytes(
                        args.signing_key.read_bytes()
                    ),
                )

            result = run_notified(
                produce, lambda message: print(message, file=sys.stderr)
            )
        elif args.command == "receive":
            signal.alarm(600)
            require_archive_filesystem(
                args.root, args.filesystem_uuid, args.filesystem_max_bytes
            )
            result = receive(
                args.root,
                sys.stdin.buffer,
                producer_public=args.producer_public.read_bytes(),
                max_total_bytes=args.max_total_bytes,
            )
        elif args.command == "check":

            def status() -> dict[str, object] | None:
                transport = ssh_transport(
                    args.destination, args.ssh_key, known_hosts=args.known_hosts
                )
                receipt = cast(
                    dict[str, object] | None,
                    transport({"action": "status"}, []).get("latest"),
                )
                if receipt is not None:
                    verify_header(receipt, args.producer_public.read_bytes())
                return receipt

            return 0 if check_freshness(status, notify_owner) else 1
        elif args.command == "canary":
            create_canary(args.recipient_file.read_text().strip(), args.directory)
            result = {"canary_created": True}
        elif args.command == "confirm-canary":
            confirm_canary(args.directory, sys.stdin.readline(128).strip(), args.proof)
            result = {"recipient_proven": True}
        elif args.command == "drill-connect":
            result = connect_drill(
                args.socket, unrecorded_terminal=args.unrecorded_terminal
            )
        elif args.command == "drill-worker":

            def read_socket_identity() -> IdentityBuffer:
                key = IdentityBuffer()
                try:
                    while key.length < key.capacity:
                        view = memoryview(key.memory)[key.length :]
                        try:
                            count = os.readv(0, [view])
                        finally:
                            view.release()
                        if count == 0:
                            return key
                        key.length += count
                    raise BackupError("identity input is too long")
                except BaseException:
                    key.close()
                    raise

            result = drill(args.run, read_socket_identity)
        else:
            result = drill(args.run)
        print(json.dumps(result, sort_keys=True))
        return 0
    except KeyboardInterrupt:
        print("Backup operation interrupted; no success recorded.", file=sys.stderr)
        return 130
    except BackupError as error:
        reason = str(error).split(":", 1)[0]
        if reason in JOURNAL_FAILURES:
            print(f"{reason}: {JOURNAL_FAILURES[reason]}.", file=sys.stderr)
            if args.command == "drill-worker":
                print(json.dumps({"ok": False, "failure": reason}))
        else:
            print(
                "TheraPy backup operation failed; no success recorded.", file=sys.stderr
            )
        return 1
    except (
        OSError,
        ValueError,
        sqlite3.Error,
        subprocess.SubprocessError,
    ):
        print("TheraPy backup operation failed; no success recorded.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
