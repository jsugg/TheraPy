"""Find survivors by server marker, process ancestry or snapshot mappings.

One-off diagnostic instrumentation for the queued-clock G-14 control. The
controller admits no evidence, and releases no lock, until this says its own
server's processes are gone; the restored run uses it to show that no process
of the mutant run survives. It signals nothing and reaps nothing.

"None found" is worth only what the scan could see, so a report says how it saw:

- A positive witness. The controller starts the scan with a one-time token in
  its own environment, and the scan must find itself by that token through the
  same `/proc/<pid>/environ` read it uses for the marker.
- Nothing skipped. Unreadable environments, tasks and maps prevent admission.
- A stable population. One listing cannot see a child forked after it by a
  parent that exits before its own read. Every pid's start time is taken before
  the reads and again after them: a process that went, came or changed hands in
  between makes the scan incomplete, and an incomplete scan is no answer. The
  controller rescans until two complete ones in a row agree.

Stdlib only: the container runs this file from the bind-mounted tree
(`python -I /app/tests/utils/queued_clock_process_census.py <marker> <token> <snapshot>`)
and prints one JSON object.
"""

from __future__ import annotations

import errno
import json
import os
import sys
from collections import defaultdict, deque
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

SCHEMA = 3
MARKER_KEY = "THERAPY_E2E_SERVER_ID"
PROBE_KEY = "QUEUED_CLOCK_CENSUS_PROBE"


_GONE = (FileNotFoundError, ProcessLookupError)


class _Process(NamedTuple):
    start_ticks: int
    ppid: int
    leader_exited: bool
    fully_exited: bool


def _read_error(pid: int, error: BaseException) -> dict[str, object]:
    return {
        "pid": pid,
        "errno": getattr(error, "errno", None),
        "error": type(error).__name__,
    }


def _stat(entry: Path) -> _Process:
    raw = (entry / "stat").read_text(encoding="utf-8", errors="replace")
    # Fields 3 onward; comm can contain spaces and closing parentheses.
    fields = raw.rpartition(")")[2].split()
    exited = fields[0] in {"Z", "X"}
    return _Process(
        int(fields[19]), int(fields[1]), exited, exited and int(fields[17]) == 1
    )


def _identities(
    proc: Path,
) -> tuple[dict[int, _Process], set[int], list[dict[str, object]]]:
    """Keep a record even of PIDs lost between listing and reading stat."""
    found: dict[int, _Process] = {}
    lost: set[int] = set()
    errors: list[dict[str, object]] = []
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        try:
            found[pid] = _stat(entry)
        except _GONE:
            lost.add(pid)
        except (OSError, ValueError, IndexError) as error:
            errors.append(_read_error(pid, error))
    return found, lost, errors


def _address_space(entry: Path) -> tuple[Path, bytes]:
    environ = (entry / "environ").read_bytes()
    if environ:
        return entry, environ
    # The leader can exit while its other threads still share a live mm.
    for task in (entry / "task").iterdir():
        if task != entry / "task" / entry.name and not _stat(task).leader_exited:
            environ = (task / "environ").read_bytes()
            return task, environ
    return entry, environ


def _maps_snapshot(entry: Path, snapshot: str) -> bool:
    prefix = os.fsencode(snapshot.rstrip("/") + "/")
    with (entry / "maps").open("rb") as maps:
        for line in maps:
            fields = line.split(maxsplit=5)
            if len(fields) == 6 and fields[5].startswith(prefix):
                return True
    return False


def _lineage(before: Mapping[int, _Process], seeds: set[int]) -> set[int]:
    children: dict[int, list[int]] = defaultdict(list)
    for pid, identity in before.items():
        children[identity.ppid].append(pid)
    found = set(seeds)
    pending = deque(seeds)
    while pending:
        for child in children[pending.popleft()]:
            if child not in found:
                found.add(child)
                pending.append(child)
    return found


def _argv(entry: Path) -> list[str]:
    try:
        return [
            item.decode("utf-8", errors="replace")
            for item in (entry / "cmdline").read_bytes().split(b"\0")
            if item
        ]
    except OSError:
        # Loss of optional diagnostics never erases a positive match.
        return []


def scan(
    marker: str,
    token: str,
    proc: Path = Path("/proc"),
    own_pid: int | None = None,
    *,
    snapshot: str | None = None,
) -> dict[str, object]:
    """Every live process tied to this marker's lineage or snapshot."""
    wanted = f"{MARKER_KEY}={marker}".encode()
    probe = f"{PROBE_KEY}={token}".encode()
    own = os.getpid() if own_pid is None else own_pid
    scanned = denied = 0
    probe_seen = False
    before, lost_before, errors = _identities(proc)
    missing: dict[int, OSError] = {}
    empty: set[int] = set()
    seeds: set[int] = set()
    for pid, identity in before.items():
        if identity.fully_exited:
            continue
        entry = proc / str(pid)
        try:
            address_space, raw = _address_space(entry)
            environ = raw.split(b"\0")
            if wanted in environ:
                seeds.add(pid)
            if snapshot is not None and _maps_snapshot(address_space, snapshot):
                seeds.add(pid)
            if not raw:
                empty.add(pid)
        except PermissionError:
            denied += 1
            continue
        except _GONE as error:
            missing[pid] = error
            continue
        except (OSError, ValueError, IndexError) as error:
            errors.append(_read_error(pid, error))
            continue
        scanned += 1
        if pid == own and probe in environ:
            probe_seen = True
    lineage = _lineage(before, seeds)
    processes = [
        {
            "pid": pid,
            "start_ticks": before[pid].start_ticks,
            "argv": _argv(proc / str(pid)),
        }
        for pid in sorted(lineage)
        if not before[pid].fully_exited
    ]
    after, lost_after, more = _identities(proc)
    vanished = sorted((before.keys() - after.keys()) | lost_before | lost_after)
    appeared = sorted(after.keys() - before.keys())
    changed = sorted(
        pid for pid in before.keys() & after.keys() if before[pid] != after[pid]
    )
    # A failed read is explained only by absence, not by a reused or unread PID.
    unread = [
        _read_error(pid, error)
        for pid, error in missing.items()
        if pid in after or pid in lost_after
    ]
    errors.extend(
        _read_error(
            pid, OSError(errno.ENODATA, "live process has an empty environment")
        )
        for pid in sorted(empty - lineage)
    )
    return {
        "schema": SCHEMA,
        "marker": marker,
        "token": token,
        "snapshot": snapshot,
        "probe_seen": probe_seen,
        "scanned": scanned,
        "denied": denied,
        "errors": errors + more + unread,
        "vanished": vanished,
        "appeared": appeared,
        "changed": changed,
        "complete": not (vanished or appeared or changed or unread),
        "processes": processes,
    }


def main(argv: Sequence[str]) -> int:
    if len(argv) != 3 or not all(argv) or not argv[2].startswith("/e2e-tmp/"):
        print(
            "usage: queued_clock_process_census.py <marker> <token> <snapshot>",
            file=sys.stderr,
        )
        return 2
    print(json.dumps(scan(argv[0], argv[1], snapshot=argv[2]), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
