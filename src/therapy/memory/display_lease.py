"""Process liveness for answer publication leases sharing one data directory."""

import fcntl
import os
import threading
import uuid
from pathlib import Path

_lock = threading.Lock()
_publishers: dict[Path, tuple[int, str, int]] = {}


def publisher_identity(data_dir: Path) -> str:
    directory = data_dir.resolve() / ".answer-publishers"
    pid = os.getpid()
    with _lock:
        for root, (owner_pid, identity, descriptor) in list(_publishers.items()):
            if owner_pid != pid or not (root / identity).exists():
                os.close(descriptor)
                del _publishers[root]
        if directory in _publishers:
            return _publishers[directory][1]
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        identity = uuid.uuid4().hex
        descriptor = os.open(directory / identity, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BaseException:
            os.close(descriptor)
            (directory / identity).unlink(missing_ok=True)
            raise
        _publishers[directory] = (pid, identity, descriptor)
        return identity


def publisher_alive(data_dir: Path, identity: str) -> bool:
    if len(identity) != 32 or any(letter not in "0123456789abcdef" for letter in identity):
        return False
    marker = data_dir / ".answer-publishers" / identity
    try:
        descriptor = os.open(marker, os.O_RDONLY)
    except FileNotFoundError:
        return False
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        marker.unlink(missing_ok=True)
        return False
    finally:
        os.close(descriptor)
