"""Bind the operator's volume attestation to the data filesystem."""

from __future__ import annotations

import logging
import os
import re
import stat
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from uuid import uuid4

MARKER_NAME = ".encrypted-volume"
EXPORTS_DIR = "exports"
_SETTING = "THERAPY_REQUIRE_DATA_MARKER"
_CRYPT_UUID_PREFIXES = (
    "CRYPT-LUKS1-", "CRYPT-LUKS2-", "CRYPT-PLAIN-", "CRYPT-LOOPAES-",
    "CRYPT-TCRYPT-", "CRYPT-BITLK-", "CRYPT-FVAULT2-",
)


class DataVolumeRefused(RuntimeError):
    pass


def data_marker_required() -> bool:
    setting = os.environ.get(_SETTING, "")
    if setting in ("", "0"):
        return False
    if setting != "1":
        raise DataVolumeRefused(
            f"{_SETTING} must be 1, 0 or unset, not {setting!r}; refusing to start"
        )
    return True


def _mount_type(root: Path, device: str) -> str:
    with Path("/proc/self/mountinfo").open(encoding="utf-8", errors="surrogateescape") as mounts:
        candidates: list[tuple[int, str]] = []
        for line in mounts:
            fields, filesystem = line.split(" - ", 1)
            info = fields.split()
            mountpoint = Path(re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), info[4]))
            if info[2] == device and root.is_relative_to(mountpoint):
                candidates.append((len(mountpoint.parts), filesystem.split()[0]))
    if not candidates:
        raise DataVolumeRefused(f"Cannot identify the filesystem mounted at {root}")
    return max(candidates)[1]


type CryptStatus = Literal["yes", "no", "partial", "unavailable"]


def _dm_crypt(device: Path, ancestors: set[Path]) -> CryptStatus:
    try:
        device = device.resolve(strict=True)
        if device in ancestors:
            return "unavailable"
        uuid = device / "dm" / "uuid"
        if uuid.is_file() and uuid.read_text().startswith(_CRYPT_UUID_PREFIXES):
            return "yes"
        try:
            slaves = list((device / "slaves").iterdir())
        except FileNotFoundError:
            slaves = []
        ancestors = ancestors | {device}
        if (device / "partition").is_file():
            return _dm_crypt(device.parent, ancestors)
    except OSError:
        return "unavailable"
    if not slaves:
        return "no"
    outcomes = {_dm_crypt(slave, ancestors) for slave in slaves}
    if "unavailable" in outcomes:
        return "unavailable"
    if "partial" in outcomes or {"yes", "no"} <= outcomes:
        return "partial"
    return "yes" if outcomes == {"yes"} else "no"


def live_storage_paths(root: Path) -> tuple[Path, ...]:
    from therapy.database import DATABASE_NAME, LEGACY_DATABASE_NAME
    from therapy.observability.config import interaction_journal_path

    databases = (
        root / DATABASE_NAME,
        root / LEGACY_DATABASE_NAME,
        interaction_journal_path(root),
    )
    sidecars = tuple(
        path.with_name(path.name + suffix)
        for database in databases
        for path in (database, database.resolve())
        for suffix in ("-wal", "-shm", "-journal")
    )
    return (
        *databases,
        *sidecars,
        root / MARKER_NAME,
        root / ".owner-keys",
        root / "audio",
        root / "research",
        root / "tombstone.key",
        root / "vapid-private.pem",
    )


def refuse_live_export_path(root: Path, output: Path) -> None:
    destination = output.resolve()
    absolute_output = Path(os.path.abspath(output))
    for live in live_storage_paths(root):
        if (
            destination.is_relative_to(live.resolve())
            or absolute_output.is_relative_to(Path(os.path.abspath(live)))
        ):
            raise DataVolumeRefused(f"Export output {output} overlaps live storage {live}")
        try:
            aliases_live_storage = destination.samefile(live)
        except (FileNotFoundError, NotADirectoryError):
            continue
        if aliases_live_storage:
            raise DataVolumeRefused(f"Export output {output} aliases live storage {live}")


@dataclass(frozen=True)
class MarkedVolume:
    root: Path
    device: int
    inode: int

    def confine(self, path: Path) -> Path:
        try:
            resolved = path.resolve()
        except (OSError, RuntimeError) as exc:
            raise DataVolumeRefused(f"Cannot resolve data path {path}: {exc}") from exc
        if not resolved.is_relative_to(self.root):
            raise DataVolumeRefused(f"{path} is outside the data directory {self.root}")
        existing = resolved
        try:
            while True:
                try:
                    metadata = existing.stat()
                    break
                except FileNotFoundError:
                    if existing == self.root:
                        raise
                    existing = existing.parent
        except OSError as exc:
            raise DataVolumeRefused(f"Cannot inspect data path {path}: {exc}") from exc
        if metadata.st_dev != self.device:
            raise DataVolumeRefused(f"{path} is on a different filesystem from {self.root}")
        return resolved

    def sqlite_path(self, path: Path) -> Path:
        resolved = self.confine(path)
        # SQLite can canonicalize the database filename before deriving sidecars.
        for database in {path, resolved}:
            for suffix in ("-wal", "-shm", "-journal"):
                self.confine(database.with_name(database.name + suffix))
        return resolved

    def report_backing_device(self) -> None:
        if sys.platform != "linux":
            return
        from therapy.observability.logging import emit_event

        try:
            device = f"{os.major(self.device)}:{os.minor(self.device)}"
            status = _dm_crypt(Path("/sys/dev/block") / device, set())
        except Exception:
            status = "unavailable"
        emit_event(
            "storage.data_volume_dm_crypt",
            severity=logging.INFO if status == "yes" else logging.WARNING,
            component="storage",
            operation="attest",
            outcome=status,
        )

    def export_parent(self, output: Path) -> Path:
        resolved = self.confine(output)
        parent = self.confine(output.parent)
        exports = self.root / EXPORTS_DIR
        if (
            not parent.is_relative_to(exports)
            or not resolved.is_relative_to(exports)
            or exports.is_symlink()
        ):
            raise DataVolumeRefused(f"Guarded --output must be inside {exports}/")
        return parent

    def write_export(self, output: Path, payload: bytes) -> None:
        parent = self.export_parent(output)
        if not hasattr(os, "O_NOFOLLOW") or not hasattr(os, "O_DIRECTORY"):
            raise DataVolumeRefused("Guarded export requires directory-relative, no-follow opens")
        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        directory = os.open(self.root.anchor, flags)
        try:
            for part in self.root.parts[1:]:
                child = os.open(part, flags, dir_fd=directory)
                os.close(directory)
                directory = child
            metadata = os.fstat(directory)
            if (metadata.st_dev, metadata.st_ino) != (self.device, self.inode):
                raise DataVolumeRefused(f"Data directory {self.root} changed during export")
            for part in parent.relative_to(self.root).parts:
                try:
                    os.mkdir(part, mode=0o700, dir_fd=directory)
                except FileExistsError:
                    pass
                child = os.open(part, flags, dir_fd=directory)
                os.close(directory)
                directory = child
                if os.fstat(directory).st_dev != self.device:
                    raise DataVolumeRefused(f"{parent} is on a different filesystem from {self.root}")

            temporary = f".export-{uuid4().hex}.tmp"
            descriptor = os.open(
                temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                0o600, dir_fd=directory,
            )
            try:
                with os.fdopen(descriptor, "wb") as handle:
                    handle.write(payload)
                os.replace(temporary, output.name, src_dir_fd=directory, dst_dir_fd=directory)
            except BaseException:
                os.unlink(temporary, dir_fd=directory)
                raise
        except OSError as exc:
            raise DataVolumeRefused(f"Cannot write guarded export {output}: {exc}") from exc
        finally:
            os.close(directory)


def require_data_marker(data_dir: Path) -> MarkedVolume | None:
    if not data_marker_required():
        return None
    try:
        root = data_dir.resolve()
        metadata = root.stat()
        if not stat.S_ISDIR(metadata.st_mode):
            raise DataVolumeRefused(f"Data directory {root} is not a directory")
    except FileNotFoundError as exc:
        raise DataVolumeRefused(
            f"Data directory {data_dir} is absent and marker {MARKER_NAME} is missing. "
            "Verify the volume is mounted."
        ) from exc
    except OSError as exc:
        raise DataVolumeRefused(f"Cannot access data directory {data_dir}: {exc}") from exc

    marker = root / MARKER_NAME
    try:
        attestation = marker.lstat()
    except FileNotFoundError as exc:
        raise DataVolumeRefused(
            f"{_SETTING}=1 and data volume marker {marker} is missing. Verify the mount, then provision the marker."
        ) from exc
    except OSError as exc:
        raise DataVolumeRefused(f"Cannot access data volume marker {marker}: {exc}") from exc
    if not stat.S_ISREG(attestation.st_mode) or attestation.st_dev != metadata.st_dev:
        raise DataVolumeRefused(f"Marker {marker} must be a regular file on the data filesystem")
    if sys.platform == "linux":
        device = f"{os.major(metadata.st_dev)}:{os.minor(metadata.st_dev)}"
        try:
            filesystem = _mount_type(root, device)
            read_only = bool(os.statvfs(root).f_flag & os.ST_RDONLY)
        except OSError as exc:
            raise DataVolumeRefused(f"Cannot inspect data filesystem at {root}: {exc}") from exc
        if filesystem in {"tmpfs", "ramfs"}:
            raise DataVolumeRefused(f"Data directory {root} is on {filesystem}")
        if read_only:
            raise DataVolumeRefused(f"Data directory {root} is on a read-only filesystem")
    return MarkedVolume(root, metadata.st_dev, metadata.st_ino)


def confined_data_path(path: Path) -> Path:
    volume = require_data_marker(Path(os.environ.get("THERAPY_DATA_DIR", "data")))
    return path if volume is None else volume.confine(path)


def confined_sqlite_path(path: Path) -> Path:
    volume = require_data_marker(Path(os.environ.get("THERAPY_DATA_DIR", "data")))
    return path if volume is None else volume.sqlite_path(path)
