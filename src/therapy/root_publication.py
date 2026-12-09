"""Directory publication and preserved-root evidence for elected recovery."""

from __future__ import annotations

import ctypes
import fcntl
import json
import os
import shutil
import stat
from collections.abc import Generator, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, TypeGuard, cast
from uuid import uuid4

INCOMING = ".root-publication.json"
# Sealing exchanges the pending manifest into this marker as its completion receipt.
CANDIDATE = ".publication-candidate"
EVIDENCE = ".recovery-evidence"
OUTGOING = "publication.json"
MANIFEST = "manifest.json"
BACKUP = "before-settlement.sqlite3"
BACKUP_RECORD = "before-settlement.json"
DB_NAME = "therapy-v2.db"
LEGACY_NAME = "therapy.db"
FORMAT_NAME = ".data-control-format.json"
SIDECARS = ("", "-wal", "-shm", "-journal")
RUNTIME_NAMES = (DB_NAME, *(DB_NAME + suffix for suffix in SIDECARS if suffix),
                 *(LEGACY_NAME + suffix for suffix in SIDECARS), FORMAT_NAME)
LOCK_NAMES = (".data-operation.lock", "voice-workers.json.lock")
AUXILIARY = frozenset(RUNTIME_NAMES) - {DB_NAME, LEGACY_NAME}
_building: ContextVar[Path | None] = ContextVar("building_root_candidate", default=None)
DIRECTORY_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC


class PublicationConflict(RuntimeError):
    pass


@contextmanager
def lock_directory(root: Path, *, exclusive: bool) -> Generator[int]:
    descriptor = os.open(root, DIRECTORY_FLAGS)
    try:
        lock = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
        fcntl.flock(descriptor, lock | fcntl.LOCK_NB)
        if identity(descriptor) != identity(root):
            raise PublicationConflict("The data directory changed during lock acquisition")
        yield descriptor
    finally:
        os.close(descriptor)


@contextmanager
def private_candidate(stage: Path) -> Generator[None]:
    marker = stage / CANDIDATE
    with marker.open("xb") as claim:
        os.fsync(claim.fileno())
    sync(stage)
    sync(stage.parent)
    token = _building.set(stage)
    try:
        yield
    finally:
        _building.reset(token)


def evidence(root: Path, *, create: bool = False) -> Path:
    directory = root / EVIDENCE
    if create:
        directory.mkdir(mode=0o700, exist_ok=True)
    if os.path.lexists(directory) and not stat.S_ISDIR(directory.lstat().st_mode):
        raise PublicationConflict("The recovery evidence directory is invalid")
    return directory


def identity(path: Path | int) -> tuple[int, int]:
    found = os.fstat(path) if isinstance(path, int) else path.stat(follow_symlinks=False)
    return found.st_dev, found.st_ino


def digest(path: Path) -> str:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    with os.fdopen(fd, "rb") as source:
        if not stat.S_ISREG(os.fstat(source.fileno()).st_mode):
            raise PublicationConflict("Recovery evidence must be a regular file")
        return file_digest(source, "sha256").hexdigest()


def sync(root: Path) -> None:
    descriptor = os.open(root, DIRECTORY_FLAGS)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def sync_tree(root: Path) -> None:
    for path in root.iterdir():
        if path.is_symlink():
            raise PublicationConflict("A candidate root contains a symbolic link")
        if path.is_dir():
            sync_tree(path)
        else:
            with path.open("rb") as source:
                os.fsync(source.fileno())
    sync(root)


def write_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    with temporary.open("x", encoding="utf-8") as output:
        os.fchmod(output.fileno(), 0o600)
        json.dump(value, output, sort_keys=True)
        output.flush()
        os.fsync(output.fileno())
    os.replace(temporary, path)
    sync(path.parent)


def read_json(path: Path, *, allow_empty: bool = False) -> dict[str, Any] | None:
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    except FileNotFoundError:
        return None
    with os.fdopen(descriptor, encoding="utf-8") as source:
        try:
            details = os.fstat(source.fileno())
            if not stat.S_ISREG(details.st_mode):
                raise ValueError
            if allow_empty and details.st_size == 0:
                return None
            value = json.load(source)
            if type(value) is not dict:
                raise ValueError
            return cast(dict[str, Any], value)
        except ValueError as exc:
            raise PublicationConflict("Invalid root publication record") from exc


def exchange(parent_fd: int, active: str, sibling: str) -> None:
    rename = getattr(ctypes.CDLL(None, use_errno=True), "renameat2", None)
    if rename is None:
        raise NotImplementedError("Atomic directory exchange is unavailable")
    if rename(parent_fd, os.fsencode(active), parent_fd, os.fsencode(sibling), 2):
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))


def same_mount(root_fd: int, parent_fd: int) -> bool:
    def mount_id(fd: int) -> str:
        with Path(f"/proc/self/fdinfo/{fd}").open(encoding="ascii") as fields:
            for line in fields:
                if line.startswith("mnt_id:"):
                    return line.split()[1]
        raise PublicationConflict("Cannot verify the directory mount")
    return mount_id(root_fd) == mount_id(parent_fd)


def preflight(parent_fd: int) -> None:
    # The open descriptor pins the parent through the probe and the real exchange.
    parent = Path(f"/proc/self/fd/{parent_fd}")
    with TemporaryDirectory(prefix=".exchange-test-", dir=parent) as left, TemporaryDirectory(
        prefix=".exchange-test-", dir=parent,
    ) as right:
        first, second = Path(left), Path(right)
        before = identity(first), identity(second)
        exchange(parent_fd, first.name, second.name)
        if (identity(second), identity(first)) != before:
            raise PublicationConflict("Atomic directory exchange did not preserve both inodes")


def _inode_list(value: object) -> bool:
    if type(value) is not list:
        return False
    items = cast(list[object], value)
    return len(items) == 2 and all(type(item) is int and item >= 0 for item in items)


def _is_record(value: object) -> TypeGuard[dict[str, Any]]:
    return type(value) is dict


@dataclass(frozen=True)
class RootPair:
    active_name: str
    preserved_name: str
    parent_id: list[int]
    old_id: list[int]
    new_id: list[int]
    old_locks: list[list[int]]
    new_locks: list[list[int]]
    request: str
    installation: str
    epoch: int
    incomplete: list[dict[str, Any]]
    parent_path: str | None = None

    @classmethod
    def read(cls, path: Path) -> RootPair | None:
        value = read_json(path)
        if value is None:
            return None
        try:
            pair = cls(**value)
            names = pair.active_name, pair.preserved_name
            if any(type(name) is not str or name in {"", ".", ".."} or Path(name).name != name for name in names):
                raise ValueError
            if names[0] == names[1] or not names[1].startswith(f".{names[0]}.recovery-"):
                raise ValueError
            if not all(_inode_list(item) for item in (pair.parent_id, pair.old_id, pair.new_id)):
                raise ValueError
            if pair.old_id == pair.new_id:
                raise ValueError
            for locks in (pair.old_locks, pair.new_locks):
                if type(locks) is not list or len(locks) != len(LOCK_NAMES) or not all(map(_inode_list, locks)):
                    raise ValueError
            if (type(pair.request) is not str or type(pair.installation) is not str
                    or type(pair.epoch) is not int or pair.epoch < 0 or type(pair.incomplete) is not list):
                raise ValueError
            if pair.parent_path is not None and (
                type(pair.parent_path) is not str or "\0" in pair.parent_path
                or not Path(pair.parent_path).is_absolute()
            ):
                raise ValueError
            return pair
        except (TypeError, ValueError) as exc:
            raise PublicationConflict("Invalid root publication identities") from exc

    def write(self, path: Path) -> None:
        write_json(path, asdict(self))

    def old_path(self, parent: Path) -> Path:
        return parent / self.preserved_name

    def verify(self, current: Path) -> Path:
        old = self.old_path(current.parent)
        if (list(identity(current.parent)) != self.parent_id
                or list(identity(current)) != self.new_id or list(identity(old)) != self.old_id
                or self.read(evidence(old) / OUTGOING) != self):
            raise PublicationConflict("The published root pair cannot be verified")
        return old


def _is_proven_unexchanged(root: Path, outgoing: RootPair) -> bool:
    if sealed(root) or root.name != outgoing.active_name:
        return False
    sibling = outgoing.old_path(root.parent)
    try:
        if not os.path.lexists(sibling / CANDIDATE) or RootPair.read(sibling / INCOMING) != outgoing:
            return False
        parent = root.parent
        if list(identity(parent)) != outgoing.parent_id:
            if outgoing.parent_path is None:
                return False
            # Copied records cannot establish which directories the exchange left at the source.
            parent = Path(outgoing.parent_path)
        return (
            list(identity(parent)) == outgoing.parent_id
            and list(identity(parent / outgoing.active_name)) == outgoing.old_id
            and list(identity(outgoing.old_path(parent))) == outgoing.new_id
        )
    except (OSError, PublicationConflict):
        return False


def incoming(root: Path) -> RootPair | None:
    outgoing = RootPair.read(evidence(root) / OUTGOING)
    if outgoing is not None and not _is_proven_unexchanged(root, outgoing):
        raise PublicationConflict("The preserved root is evidence only")
    pair = RootPair.read(root / INCOMING)
    pending = os.path.lexists(root / CANDIDATE)
    if pending and _building.get() != root:
        if pair is None or root.name != pair.active_name:
            raise PublicationConflict("The unpublished candidate cannot be opened")
    return pair


def require_admission(root: Path) -> None:
    pair = incoming(root)
    if pair is not None and os.path.lexists(root / CANDIDATE):
        raise PublicationConflict("The preserved root's seal must be completed first")


def seal_completed(root: Path, pair: RootPair) -> bool:
    value = read_json(root / CANDIDATE, allow_empty=True)
    return value == asdict(pair) or (
        value is not None and value.get("sealed") is False and value.get("publication") == asdict(pair)
    )


def finalize(root: Path) -> None:
    marker = root / CANDIDATE
    try:
        marker.unlink()
    except FileNotFoundError:
        return
    sync(root)


def clear_unexchanged(root: Path) -> None:
    directory = evidence(root)
    outgoing = RootPair.read(directory / OUTGOING)
    if outgoing is None or not _is_proven_unexchanged(root, outgoing):
        return
    changed = False
    for name in (OUTGOING, MANIFEST):
        try:
            (directory / name).unlink()
            changed = True
        except FileNotFoundError:
            pass
    if changed:
        sync(directory)


def publications(root: Path) -> Iterator[RootPair]:
    seen: set[tuple[int, int]] = set()
    pair = incoming(root)
    while pair is not None:
        old = pair.verify(root)
        key = identity(old)
        if key in seen or not sealed(old):
            raise PublicationConflict("The publication chain is incomplete")
        seen.add(key)
        yield pair
        root = old
        pair = RootPair.read(root / INCOMING)


def _sealed_name(name: str) -> str:
    if name.startswith(DB_NAME):
        return "root.sqlite3" + name[len(DB_NAME):]
    if name.startswith(LEGACY_NAME):
        return "legacy.sqlite3" + name[len(LEGACY_NAME):]
    return "format-marker.json"


def capture_auxiliary(root: Path, candidate: Path) -> None:
    candidate.mkdir(mode=0o700)
    for name in sorted(AUXILIARY):
        if os.path.lexists(root / name):
            _copy_evidence_file(root / name, candidate / name)


def _copy_evidence_file(source: Path, destination: Path) -> None:
    fd = os.open(source, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    with os.fdopen(fd, "rb") as data:
        if not stat.S_ISREG(os.fstat(data.fileno()).st_mode):
            raise PublicationConflict("Recovery evidence must be a regular file")
        descriptor = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC, 0o600)
        with os.fdopen(descriptor, "wb") as target:
            shutil.copyfileobj(data, target)
            target.flush()
            os.fsync(target.fileno())


def save_backup(root: Path, backup: Path, auxiliary: Path) -> None:
    directory = evidence(root, create=True)
    snapshot = directory / ("before-" + uuid4().hex)
    _copy_evidence_file(backup, auxiliary / BACKUP)
    files = {path.name: digest(path) for path in auxiliary.iterdir()}
    sync(auxiliary)
    os.replace(auxiliary, snapshot)
    sync(directory)
    temporary = directory / (snapshot.name + ".sqlite3.tmp")
    os.link(snapshot / BACKUP, temporary)
    os.replace(temporary, directory / BACKUP)
    write_json(directory / BACKUP_RECORD, {"directory": snapshot.name, "files": files})
    sync(root)


def prepare_seal(root: Path) -> None:
    directory = evidence(root, create=True)
    saved = directory / BACKUP
    before = digest(saved) if saved.exists() else None
    snapshot = read_json(directory / BACKUP_RECORD)
    files = {
        name: {"sealed": _sealed_name(name), "sha256": digest(root / name)}
        for name in RUNTIME_NAMES if os.path.lexists(root / name)
    }
    write_json(directory / MANIFEST, {
        "sealed": False, "files": files, "before_settlement_sha256": before,
        "before_settlement": snapshot,
    })
    sync(root)


def _manifest(root: Path) -> dict[str, Any]:
    value = read_json(evidence(root) / MANIFEST)
    if value is None or type(value.get("sealed")) is not bool or type(value.get("files")) is not dict:
        raise PublicationConflict("The preserved root's seal is missing or invalid")
    return value


def sealed(root: Path) -> bool:
    return _manifest(root)["sealed"]


def seal(root: Path) -> None:
    directory = evidence(root)
    value = _manifest(root)
    files = value["files"]
    if not set(files) <= set(RUNTIME_NAMES):
        raise PublicationConflict("The preserved root's seal names invalid files")
    backup = value.get("before_settlement_sha256")
    snapshot = value.get("before_settlement")
    if backup is not None:
        if not _is_record(snapshot) or digest(directory / BACKUP) != backup:
            raise PublicationConflict("The preserved SQLite backup changed")
        name, prior = snapshot.get("directory"), snapshot.get("files")
        if (type(name) is not str or not name.startswith("before-") or Path(name).name != name
                or not _is_record(prior) or not set(prior) <= AUXILIARY | {BACKUP}
                or prior.get(BACKUP) != backup or not stat.S_ISDIR((directory / name).lstat().st_mode)):
            raise PublicationConflict("The pre-settlement evidence record is invalid")
        for payload, expected in prior.items():
            if digest(directory / name / payload) != expected:
                raise PublicationConflict("A pre-settlement evidence file changed")
    for name in RUNTIME_NAMES:
        source = root / name
        item = files.get(name)
        if item is None:
            if os.path.lexists(source):
                raise PublicationConflict("The preserved root has an unrecorded runtime file")
            continue
        if not _is_record(item) or item.get("sealed") != _sealed_name(name):
            raise PublicationConflict("The preserved root's seal names an invalid destination")
        destination = directory / item["sealed"]
        if os.path.lexists(source):
            if value["sealed"] or os.path.lexists(destination) or digest(source) != item.get("sha256"):
                raise PublicationConflict("A preserved runtime file changed before sealing")
            os.replace(source, destination)
        if digest(destination) != item.get("sha256"):
            raise PublicationConflict("A preserved runtime file changed during sealing")
    if not value["sealed"]:
        sync(root)
        sync(directory)
        pair = RootPair.read(directory / OUTGOING)
        if pair is None:
            raise PublicationConflict("The preserved root's publication record is missing")
        current = root.parent / pair.active_name
        if pair.verify(current) != root:
            raise PublicationConflict("The preserved root's publication path changed")
        value["publication"] = asdict(pair)
        write_json(directory / MANIFEST, value)
        write_json(current / CANDIDATE, {**value, "sealed": True})
        parent_fd = os.open(root.parent, DIRECTORY_FLAGS)
        try:
            pair.verify(current)
            # Both entries change in one rename, so an archived sealed manifest leaves a live receipt.
            exchange(parent_fd, f"{root.name}/{EVIDENCE}/{MANIFEST}", f"{current.name}/{CANDIDATE}")
            sync(directory)
            sync(current)
        finally:
            os.close(parent_fd)


def copy_payload(source: Path, destination: Path) -> None:
    excluded = set(RUNTIME_NAMES) | set(LOCK_NAMES) | {INCOMING, EVIDENCE, CANDIDATE}
    for path in source.iterdir():
        if path.name in excluded:
            continue
        target = destination / path.name
        if path.is_symlink():
            raise PublicationConflict("The enrollment source contains a symbolic link")
        if path.is_dir():
            shutil.copytree(path, target, symlinks=True)
        elif path.is_file():
            shutil.copy2(path, target)
        else:
            raise PublicationConflict("The enrollment source contains a special file")
