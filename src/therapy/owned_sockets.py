"""Pinned socket directories for explicitly selected dormant runtimes."""

from __future__ import annotations

import os
import stat
from pathlib import Path
from typing import Self
from uuid import uuid4


class OwnedSocket:
    def __init__(self, descriptor: int, name: str) -> None:
        self.descriptor = descriptor
        self.name = name
        self.identity: tuple[int, int] | None = None
        if Path(name).name != name or name in {'', '.', '..'} or not stat.S_ISDIR(os.fstat(descriptor).st_mode):
            self.close()
            raise ValueError('Invalid owned socket directory or name')
        os.set_inheritable(descriptor, False)

    @classmethod
    def open(cls, directory: Path, name: str, *, device: int, inode: int) -> OwnedSocket:
        descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
        current = os.fstat(descriptor)
        if (current.st_dev, current.st_ino) != (device, inode):
            os.close(descriptor)
            raise OSError('Owned socket directory changed')
        return cls(descriptor, name)

    @property
    def bind_path(self) -> Path:
        return Path(f'/proc/self/fd/{self.descriptor}') / self.name

    def require_absent(self) -> None:
        try:
            os.stat(self.name, dir_fd=self.descriptor, follow_symlinks=False)
        except FileNotFoundError:
            return
        raise FileExistsError('Owned socket bind name is already occupied')

    def capture(self) -> None:
        current = os.stat(self.name, dir_fd=self.descriptor, follow_symlinks=False)
        self.identity = current.st_dev, current.st_ino

    def cleanup(self) -> None:
        if self.identity is None:
            return
        try:
            current = os.stat(self.name, dir_fd=self.descriptor, follow_symlinks=False)
        except FileNotFoundError:
            os.fsync(self.descriptor)
            return
        if (current.st_dev, current.st_ino) != self.identity:
            raise OSError('Owned socket entry changed')
        os.unlink(self.name, dir_fd=self.descriptor)
        os.fsync(self.descriptor)

    def close(self) -> None:
        descriptor, self.descriptor = self.descriptor, -1
        if descriptor >= 0:
            os.close(descriptor)

    def __del__(self) -> None:
        self.close()


class OwnedSocketPath(Path):
    def __new__(cls, *pathsegments: str | os.PathLike[str], binding: OwnedSocket | None = None) -> Self:
        return super().__new__(cls, *pathsegments)

    def __init__(self, *pathsegments: str | os.PathLike[str], binding: OwnedSocket | None = None) -> None:
        super().__init__(*pathsegments)
        self.binding = binding

    @property
    def owned_binding(self) -> OwnedSocket:
        if self.binding is None:
            raise AttributeError("Derived paths have no owned socket binding")
        return self.binding

    def with_segments(self, *pathsegments: str | os.PathLike[str]) -> Self:
        return type(self)(*pathsegments)

    def fresh(self) -> OwnedSocketPath:
        name = 'i-' + uuid4().hex + '.sock'
        return OwnedSocketPath(self.parent / name, binding=OwnedSocket(os.dup(self.owned_binding.descriptor), name))
