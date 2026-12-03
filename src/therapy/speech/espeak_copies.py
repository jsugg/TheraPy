"""Whose the phonemizer's private copies of the espeak library are, and who removes them.

`phonemizer` loads a copy of `libespeak-ng` for every espeak wrapper it builds
(`EspeakAPI`: `tempfile.mkdtemp()`, copy, `dlopen`), one per language phonemized,
and removes it from a finalizer that runs at interpreter shutdown. This app's
processes rarely end that way: a service judged wedged and a worker both leave
through `os._exit`, and a replaced or killed one is signalled. Each then left its
copies in the temp directory for good (~650 KB apiece; about five thousand in
eight days of test runs, 3.2 GB).

So each process keeps those copies in a directory of its own, under an advisory
lock it holds for as long as it lives. The kernel drops the lock however the
process ends, and the next process to phonemize removes every directory whose
lock nobody holds. An orderly exit removes its own, after phonemizer's finalizers
have removed the copies inside it. A forked child shares none of this: it claims
a directory of its own and leaves its parent's alone.

The copies land there because `mkdtemp()` is called without a directory:
`tempfile.tempdir` names this process's for the one call that builds a language's
wrapper, under a lock, and is put back. Nothing of `phonemizer` is patched.
"""

from __future__ import annotations

import contextlib
import fcntl
import logging
import os
import shutil
import stat
import tempfile
import threading
import time
import uuid
import weakref
from pathlib import Path
from typing import Final, Protocol

logger = logging.getLogger(__name__)

#: Under the temp directory: one `<name>.lock` and one `<name>/` per live process.
ROOT_NAME: Final = "therapy-espeak"


class Phonemizer(Protocol):
    """The tokenizer operation that builds an espeak wrapper on first use."""

    def phonemize(self, text: str, language: str) -> str: ...


_steering = threading.Lock()
#: Languages whose wrapper this process has built: later calls copy nothing.
_built: set[str] = set()
_own: Path | None = None
#: Held open for the life of the process: the lock is the claim.
_claim_fd: int | None = None
#: The process that made the claim: a fork inherits the names, not the ownership.
_owner_pid: int | None = None
_retry_after = 0.0
_retry_pid: int | None = None


class _Claim:
    """What the orderly exit's cleanup hangs on (`weakref.finalize` needs an object)."""


_claims: list[_Claim] = []


def phonemize(tokenizer: Phonemizer, text: str, language: str) -> str:
    """Phonemize `text`, keeping any library copy made for `language` in this
    process's own directory, where a later process can tell it is abandoned."""
    if language in _built:
        return tokenizer.phonemize(text, language)
    with _steering:
        own = _own_directory()
        if own is None:
            return tokenizer.phonemize(text, language)
        default = tempfile.gettempdir()
        tempfile.tempdir = str(own)
        try:
            phonemes = tokenizer.phonemize(text, language)
        finally:
            tempfile.tempdir = default
        _built.add(language)
        return phonemes


def _own_directory() -> Path | None:
    """This process's directory, claimed on first use; None when it cannot be made
    (speech goes on, and the copies land where they always did)."""
    global _own, _claim_fd, _owner_pid, _retry_after, _retry_pid
    pid = os.getpid()
    if _retry_pid == pid and time.monotonic() < _retry_after:
        return None
    try:
        if _own is not None and _owner_pid == pid:
            _validate_root(_own.parent)
            return _own
        root = Path(tempfile.gettempdir()) / ROOT_NAME
        root.mkdir(mode=0o700, exist_ok=True)
        _validate_root(root)
        sweep(root)
        _claim_fd, _own = _claim(root)
    except OSError:
        _retry_pid = pid
        _retry_after = time.monotonic() + 60.0
        logger.warning("espeak copies stay in the temp directory", exc_info=True)
        return None
    _owner_pid = pid
    # phonemizer removes each copy from a `weakref.finalize`, and at exit those
    # run newest first: made here, before the first wrapper this directory will
    # hold, this one runs after every one of theirs, whatever else was registered
    # with `atexit` and when.
    claim = _Claim()
    _claims.append(claim)
    weakref.finalize(claim, _leave, _claim_fd, _own, _owner_pid)
    return _own


def _validate_root(root: Path) -> None:
    uid = os.geteuid()
    metadata = root.lstat()
    if (
        not stat.S_ISDIR(metadata.st_mode)
        or metadata.st_uid != uid
        or metadata.st_mode & 0o077
    ):
        raise PermissionError("espeak temp root is not a private owned directory")
    for parent in root.parents:
        metadata = parent.lstat()
        if (
            not stat.S_ISDIR(metadata.st_mode)
            or metadata.st_uid not in {0, uid}
            or (metadata.st_mode & 0o022 and not metadata.st_mode & stat.S_ISVTX)
        ):
            raise PermissionError("espeak temp root has a replaceable ancestor")


def sweep(root: Path) -> list[Path]:
    """Remove every directory under `root` whose owner is gone; those removed."""
    removed: list[Path] = []
    for lock_path in sorted(root.glob("*.lock")):
        try:
            fd = os.open(lock_path, os.O_RDWR)
        except FileNotFoundError:
            continue
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue  # its owner lives
            abandoned = root / lock_path.stem
            shutil.rmtree(abandoned, ignore_errors=True)
            # Unlinked while held: a process that opened it meanwhile sees a file
            # that is no longer at its path, and claims another name.
            with contextlib.suppress(FileNotFoundError):
                lock_path.unlink()
            removed.append(abandoned)
        finally:
            os.close(fd)
    return removed


def _claim(root: Path) -> tuple[int, Path]:
    """A fresh directory under `root` with its lock held; the lock's descriptor."""
    while True:
        name = uuid.uuid4().hex
        lock_path = root / f"{name}.lock"
        fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            claimed = os.fstat(fd).st_ino == os.stat(lock_path).st_ino
        except FileNotFoundError:
            claimed = False  # a sweep took the name between the open and the lock
        except OSError:
            os.close(fd)
            raise
        if claimed:
            directory = root / name
            try:
                directory.mkdir(mode=0o700)
            except OSError:
                # Not ours yet: give the name back whole, descriptor included.
                with contextlib.suppress(OSError):
                    lock_path.unlink()
                os.close(fd)
                raise
            return fd, directory
        os.close(fd)


def _leave(fd: int, own: Path, owner_pid: int) -> None:
    """An orderly exit takes its directory with it, lock last; a fork's exit, which
    inherits this call, takes nothing of its parent's."""
    if os.getpid() != owner_pid:
        return
    try:
        _validate_root(own.parent)
    except OSError:
        pass
    else:
        shutil.rmtree(own, ignore_errors=True)
        with contextlib.suppress(OSError):
            own.with_name(f"{own.name}.lock").unlink()
    finally:
        with contextlib.suppress(OSError):
            os.close(fd)
