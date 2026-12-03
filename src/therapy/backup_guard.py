"""Fail closed before plaintext enters a private, non-swappable worker."""

from __future__ import annotations

import ctypes
import mmap
import os
import resource
import subprocess
from pathlib import Path
from types import TracebackType

from therapy.backup_source import SourceError


def swap_is_blocked() -> bool:
    if len(Path("/proc/swaps").read_text().splitlines()) == 1:
        return True
    try:
        cgroup = next(
            line[3:]
            for line in Path("/proc/self/cgroup").read_text().splitlines()
            if line.startswith("0::")
        )
        current = Path("/sys/fs/cgroup") / cgroup.lstrip("/")
        return (current / "memory.swap.max").read_text().strip() == "0"
    except (OSError, StopIteration):
        return False


def mount_options(path: Path) -> set[str]:
    result = (
        subprocess.check_output(
            ["findmnt", "-n", "-o", "FSTYPE,OPTIONS", "--target", str(path)], timeout=5
        )
        .decode()
        .strip()
    )
    return set(result.replace(" ", ",").split(","))


def protect_memory() -> None:
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    libc = ctypes.CDLL(None, use_errno=True)
    if Path("/proc/self/coredump_filter").read_text().strip() != "00000000":
        Path("/proc/self/coredump_filter").write_text("0")
    if libc.prctl(4, 0, 0, 0, 0) != 0:
        raise SourceError("cannot disable plaintext process dumps")


def require_runtime(path: Path) -> None:
    if not swap_is_blocked():
        raise SourceError("plaintext worker requires blocked swap")
    options = mount_options(path)
    if not {"tmpfs", "noswap"} <= options:
        raise SourceError("plaintext runtime requires private tmpfs with noswap")
    if not path.is_dir() or path.is_symlink() or path.stat().st_mode & 0o077:
        raise SourceError("plaintext runtime must be a private directory")
    preload = Path(os.environ.get("LD_PRELOAD", "/missing-plaintext-guard"))
    if (
        not preload.is_absolute()
        or not preload.is_file()
        or any(
            p.stat().st_uid != 0 or p.stat().st_mode & 0o022
            for p in (preload, *preload.parents)
        )
    ):
        raise SourceError(
            "plaintext child guard must be an administrator-owned absolute library"
        )
    protect_memory()
    for key in (
        "TMPDIR",
        "TMP",
        "TEMP",
        "SQLITE_TMPDIR",
        "XDG_CACHE_HOME",
        "THERAPY_EMBEDDINGS_CACHE_DIR",
    ):
        os.environ[key] = str(path)
    tempfile_reset(path)


def tempfile_reset(path: Path) -> None:
    import tempfile

    tempfile.tempdir = str(path)


class IdentityBuffer:
    capacity = 256

    def __init__(self) -> None:
        self.memory = mmap.mmap(
            -1, self.capacity, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS
        )
        self._address = ctypes.addressof(ctypes.c_char.from_buffer(self.memory))
        self._libc = ctypes.CDLL(None, use_errno=True)
        if self._libc.mlock(ctypes.c_void_p(self._address), self.capacity) != 0:
            self.memory.close()
            raise SourceError("cannot lock identity buffer")
        self.memory.madvise(mmap.MADV_DONTDUMP)
        self.length = 0
        self.cleared = False

    def append_byte(self, value: int) -> None:
        if self.length >= self.capacity:
            raise SourceError("identity input is too long")
        self.memory[self.length] = value
        self.length += 1

    def view(self) -> memoryview:
        return memoryview(self.memory)[: self.length]

    def clear(self) -> None:
        ctypes.memset(self._address, 0, self.capacity)
        self.length = 0
        self.cleared = True

    def close(self) -> None:
        self.clear()
        self._libc.munlock(ctypes.c_void_p(self._address), self.capacity)
        self.memory.close()

    def __enter__(self) -> IdentityBuffer:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()
