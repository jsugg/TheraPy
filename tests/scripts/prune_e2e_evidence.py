"""List old, uncited e2e evidence under `.e2e-tmp/`; delete it with `--apply`.

An entry (a directory or loose file directly under `.e2e-tmp`) is reclaimable
only when all of these hold:

- nothing at or under it changed for `--days` days (default 7);
- its name appears in no `*.md` under `.local/voice-messaging/`, the campaign
  notes that cite evidence by path;
- no `*-latest` pointer file names it, and no symlink directly inside a kept
  entry points at it (`repeat_e2e.sh` links each run's server dir that way);
- it is not one of the harness's own roots, which hold every run's files.

The default is a dry run. A missing or unreadable citation corpus refuses
outright, since every old entry would then look uncited. Stdlib-only: the
shard runner imports it as a script for its start-of-run dry run.
"""

from __future__ import annotations

import argparse
import errno
import fcntl
import math
import os
import re
import shutil
import stat
import sys
import time
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

REPO: Final = Path(__file__).resolve().parents[2]
E2E_TMP = REPO / ".e2e-tmp"
CITATION_DIR = REPO / ".local" / "voice-messaging"
DEFAULT_DAYS: Final = 7.0
POINTER_SUFFIX: Final = "-latest"
#: Fixed paths the harness writes every run into; their children are the runs.
HARNESS_ROOTS: Final = frozenset(
    {
        "browser-console",
        "e2e-source",
        "gate-void",
        "lane-counts",
        "loaded-arm",
        "loaded-arm.lock",
        "sent-audio",
        "shard-memory",
        "void-stimulus",
    }
)
#: Every `.e2e-tmp` name is made of these, so a name occurs in the notes only
#: inside one maximal run of them; matching runs keeps citation a substring test.
_NAME_RUN: Final = re.compile(r"[A-Za-z0-9._-]+")
_DAY: Final = 86_400.0


@dataclass(frozen=True)
class Entry:
    """One reclaimable entry: what it is, what it holds, and how long it has been idle."""

    name: str
    path: Path
    is_dir: bool
    size_bytes: int
    age_days: float


@dataclass(frozen=True)
class Plan:
    """What a prune would delete, why everything else stays, and the age cutoff."""

    root: Path
    citation_dir: Path
    root_device: int | None
    root_inode: int | None
    days: float
    cutoff: float
    reclaimable: tuple[Entry, ...]
    kept: Mapping[str, int]

    @property
    def total_bytes(self) -> int:
        return sum(entry.size_bytes for entry in self.reclaimable)


def human_size(size_bytes: int) -> str:
    for unit, scale in (("GiB", 1 << 30), ("MiB", 1 << 20), ("KiB", 1 << 10)):
        if size_bytes >= scale:
            return f"{size_bytes / scale:.2f} {unit}"
    return f"{size_bytes} B"


def _citation_test(citation_dir: Path) -> Callable[[str], bool]:
    """Whether a name appears in any `*.md` under `citation_dir`; fails closed."""
    if not citation_dir.is_dir():
        raise FileNotFoundError(f"citation corpus {citation_dir} not found")
    corpus = "\n".join(
        path.read_text(encoding="utf-8", errors="replace")
        for path in sorted(citation_dir.rglob("*.md"))
        if path.is_file()
    )
    runs = frozenset(_NAME_RUN.findall(corpus))
    joined = "\n".join(runs)

    def cited(name: str) -> bool:
        if _NAME_RUN.fullmatch(name) is None:
            return name in corpus
        return name in runs or name in joined

    return cited


def _pointer_target(pointer: Path) -> str | None:
    """The entry a `*-latest` pointer (a path in a file, or a symlink) names."""
    if pointer.is_symlink():
        raw = os.readlink(pointer)
    elif pointer.is_file():
        lines = pointer.read_text(encoding="utf-8", errors="replace").splitlines()
        raw = lines[0] if lines else ""
    else:
        return None
    return Path(raw.strip().rstrip("/")).name or None


def _linked_entries(entry: Path, roots: Collection[Path]) -> set[str]:
    """Entries the symlinks directly inside the `entry` directory point at."""
    if entry.is_symlink() or not entry.is_dir():
        return set()
    linked: set[str] = set()
    with os.scandir(entry) as children:
        for child in children:
            if not child.is_symlink():
                continue
            target = Path(os.path.normpath(entry / os.readlink(child.path)))
            for root in roots:
                if target.is_relative_to(root) and target != root:
                    linked.add(target.relative_to(root).parts[0])
    return linked


def _allocated(status: os.stat_result) -> int:
    return status.st_blocks * 512


def _measure(path: Path, cutoff: float) -> tuple[float, int] | None:
    """(newest mtime, bytes held) of `path` and all under it; None if any is recent.

    Never follows a symlink, and raises on anything it cannot read, so an
    entry it could not fully see is never judged old.
    """
    status = path.lstat()
    newest, size = status.st_mtime, _allocated(status)
    if newest >= cutoff:
        return None
    if not stat.S_ISDIR(status.st_mode):
        return newest, size

    def unreadable(error: OSError) -> None:
        raise error

    for directory, dirnames, filenames in os.walk(path, onerror=unreadable):
        for name in (*dirnames, *filenames):
            child = os.lstat(os.path.join(directory, name))
            if child.st_mtime >= cutoff:
                return None
            newest = max(newest, child.st_mtime)
            size += _allocated(child)
    return newest, size


def _protected(
    root: Path, names: Iterable[str], cited: Callable[[str], bool]
) -> dict[str, str]:
    """Each entry that stays whatever its age, with the reason it stays."""
    present = list(names)
    reasons: dict[str, str] = {}
    for name in present:
        if name.endswith(POINTER_SUFFIX):
            reasons[name] = "latest pointer"
        elif name in HARNESS_ROOTS:
            reasons[name] = "harness root"
        elif cited(name):
            reasons[name] = "cited"
    for name in present:
        if name.endswith(POINTER_SUFFIX):
            target = _pointer_target(root / name)
            if target in present and target not in reasons:
                reasons[target] = "pointed to"
    link_roots = {root, root.resolve()}
    pending = list(reasons)
    while pending:
        for target in _linked_entries(root / pending.pop(), link_roots):
            if target in present and target not in reasons:
                reasons[target] = "pointed to"
                pending.append(target)
    return reasons


def _open_root(root: Path) -> tuple[int, int, int]:
    """Open the real scratch directory without following a replacement symlink."""
    before = os.lstat(root)
    if not stat.S_ISDIR(before.st_mode):
        raise NotADirectoryError(errno.ENOTDIR, "scratch root must be a directory", root)
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    descriptor = os.open(root, flags)
    opened = os.fstat(descriptor)
    if (before.st_dev, before.st_ino) != (opened.st_dev, opened.st_ino):
        os.close(descriptor)
        raise OSError(errno.ESTALE, "scratch root changed while opening", root)
    return descriptor, opened.st_dev, opened.st_ino


def _fd_root(descriptor: int) -> Path:
    """A path anchored to an already-open directory, immune to pathname swaps."""
    return Path("/proc/self/fd") / str(descriptor)


def _lock_entry(path: Path) -> list[int] | None:
    """Hold nonblocking exclusive locks on each directory and regular file.

    `None` means a producer owns at least one lock. Returned descriptors keep
    the entry quiescent until the caller finishes inspecting or deleting it.
    """
    directories: list[Path] = []
    files: list[Path] = []
    if path.is_symlink():
        return []
    if path.is_dir():
        directories.append(path)
        def unreadable(error: OSError) -> None:
            raise error

        for directory, dirnames, filenames in os.walk(
            path, onerror=unreadable, followlinks=False
        ):
            dirnames[:] = [
                name
                for name in dirnames
                if not Path(directory, name).is_symlink()
            ]
            directories.extend(Path(directory, name) for name in dirnames)
            files.extend(Path(directory, name) for name in filenames)
    elif path.is_file():
        files.append(path)

    descriptors: list[int] = []
    try:
        candidates = [(directory, True) for directory in directories]
        candidates.extend((file_path, False) for file_path in files)
        for lock_path, is_directory in candidates:
            before = os.lstat(lock_path)
            if is_directory and not stat.S_ISDIR(before.st_mode):
                continue
            if not is_directory and not stat.S_ISREG(before.st_mode):
                continue
            flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
            if is_directory:
                flags |= os.O_DIRECTORY
            descriptor = os.open(lock_path, flags)
            try:
                opened = os.fstat(descriptor)
                if (before.st_dev, before.st_ino) != (opened.st_dev, opened.st_ino):
                    raise OSError(errno.ESTALE, "scratch entry changed while opening", lock_path)
                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                os.close(descriptor)
                _release_locks(descriptors)
                return None
            except BaseException:
                os.close(descriptor)
                raise
            descriptors.append(descriptor)
        return descriptors
    except BaseException:
        _release_locks(descriptors)
        raise


def _release_locks(descriptors: Iterable[int]) -> None:
    for descriptor in descriptors:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
        finally:
            os.close(descriptor)


def plan(
    e2e_tmp: Path | None = None,
    citation_dir: Path | None = None,
    *,
    days: float = DEFAULT_DAYS,
    now: float | None = None,
) -> Plan:
    """Which `.e2e-tmp` entries a prune would delete; reads, never writes."""
    root = E2E_TMP if e2e_tmp is None else e2e_tmp
    citations = CITATION_DIR if citation_dir is None else citation_dir
    cited = _citation_test(citations)
    moment = time.time() if now is None else now
    cutoff = moment - days * _DAY
    try:
        root_fd, root_device, root_inode = _open_root(root)
    except FileNotFoundError:
        root_fd = -1
        root_device = None
        root_inode = None
        names = []
    if root_fd >= 0:
        try:
            with os.scandir(root_fd) as entries:
                names = sorted(entry.name for entry in entries)
            stable_root = _fd_root(root_fd)
            reasons = _protected(stable_root, names, cited)
            reclaimable: list[Entry] = []
            for name in names:
                if name in reasons:
                    continue
                path = stable_root / name
                try:
                    lock_descriptors = _lock_entry(path)
                    if lock_descriptors is None:
                        reasons[name] = "active lock"
                        continue
                    try:
                        measured = _measure(path, cutoff)
                    finally:
                        _release_locks(lock_descriptors)
                except OSError:
                    reasons[name] = "unreadable"
                    continue
                if measured is None:
                    reasons[name] = "recent"
                    continue
                newest, size = measured
                reclaimable.append(
                    Entry(
                        name=name,
                        path=root / name,
                        is_dir=path.is_dir() and not path.is_symlink(),
                        size_bytes=size,
                        age_days=(moment - newest) / _DAY,
                    )
                )
        finally:
            os.close(root_fd)
    else:
        reasons = {}
        reclaimable = []
    kept: dict[str, int] = {}
    for reason in reasons.values():
        kept[reason] = kept.get(reason, 0) + 1
    return Plan(
        root=root,
        citation_dir=citations,
        root_device=root_device,
        root_inode=root_inode,
        days=days,
        cutoff=cutoff,
        reclaimable=tuple(reclaimable),
        kept=kept,
    )


@dataclass(frozen=True)
class Deletion:
    """What a prune deleted, what changed under it since it was listed, what failed."""

    deleted: tuple[Entry, ...]
    changed: tuple[Entry, ...]
    failed: tuple[tuple[Entry, OSError], ...]

    @property
    def freed_bytes(self) -> int:
        return sum(entry.size_bytes for entry in self.deleted)


def delete(evidence: Plan) -> Deletion:
    """Delete old entries under a held root descriptor, rechecking each one."""
    deleted: list[Entry] = []
    changed: list[Entry] = []
    failed: list[tuple[Entry, OSError]] = []
    if not evidence.reclaimable:
        return Deletion((), (), ())
    try:
        root_fd, device, inode = _open_root(evidence.root)
    except OSError as exc:
        return Deletion((), (), tuple((entry, exc) for entry in evidence.reclaimable))
    if (device, inode) != (evidence.root_device, evidence.root_inode):
        os.close(root_fd)
        exc = OSError(errno.ESTALE, "scratch root changed since planning", evidence.root)
        return Deletion((), (), tuple((entry, exc) for entry in evidence.reclaimable))
    root = _fd_root(root_fd)
    try:
        cited = _citation_test(evidence.citation_dir)
        for entry in evidence.reclaimable:
            try:
                with os.scandir(root_fd) as children:
                    names = {child.name for child in children}
                if entry.name not in names or entry.name in _protected(root, names, cited):
                    changed.append(entry)
                    continue
                path = root / entry.name
                lock_descriptors = _lock_entry(path)
                if lock_descriptors is None:
                    changed.append(entry)
                    continue
                try:
                    if _measure(path, evidence.cutoff) is None:
                        changed.append(entry)
                        continue
                    if entry.is_dir:
                        shutil.rmtree(entry.name, dir_fd=root_fd)
                    else:
                        os.unlink(entry.name, dir_fd=root_fd)
                finally:
                    _release_locks(lock_descriptors)
            except OSError as exc:
                failed.append((entry, exc))
                continue
            deleted.append(entry)
    finally:
        os.close(root_fd)
    return Deletion(tuple(deleted), tuple(changed), tuple(failed))


def _days(raw: str) -> float:
    days = float(raw)
    if not math.isfinite(days) or days < 0:
        raise argparse.ArgumentTypeError("--days must be a non-negative number")
    return days


def main(argv: Sequence[str] | None = None) -> int:
    """List what a prune would delete; with `--apply`, delete it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days", type=_days, default=DEFAULT_DAYS)
    parser.add_argument("--apply", action="store_true", help="delete, not just list")
    args = parser.parse_args(argv)
    days = float(args.days)
    try:
        evidence = plan(days=days)
    except OSError as exc:
        print(f"prune_e2e_evidence: {exc}; nothing deleted", file=sys.stderr)
        return 2
    kept = ", ".join(
        f"{count} {reason}" for reason, count in sorted(evidence.kept.items())
    )
    if not args.apply:
        for entry in evidence.reclaimable:
            suffix = "/" if entry.is_dir else ""
            print(
                f"would delete  {human_size(entry.size_bytes):>10}  "
                f"{entry.name}{suffix}  ({entry.age_days:.0f} days idle)"
            )
        print(f"kept: {kept or 'nothing'}")
        print(
            f"DRY RUN: {len(evidence.reclaimable)} entries, "
            f"{human_size(evidence.total_bytes)} reclaimable in {evidence.root} "
            f"(idle over {days:g} days, uncited, not pointed to); --apply deletes them"
        )
        return 0
    deletion = delete(evidence)
    for entry in deletion.deleted:
        print(f"deleted  {human_size(entry.size_bytes):>10}  {entry.name}")
    for entry in deletion.changed:
        print(f"kept     {entry.name} (changed since it was listed)")
    for entry, error in deletion.failed:
        print(f"not deleted: {entry.name}: {error}", file=sys.stderr)
    print(f"kept: {kept or 'nothing'}")
    print(
        f"APPLIED: {len(deletion.deleted)} entries, "
        f"{human_size(deletion.freed_bytes)} deleted"
    )
    return 1 if deletion.failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
