"""Find an e2e server's processes inside the container, and name the role of each.

Every process an isolated e2e server starts carries its `THERAPY_E2E_SERVER_ID`
marker: the launcher, the server, the inference service, each conversation
worker and whatever they spawn. Evidence read from the one `therapy.server` pid
sees main only, while the CPU pin and the memory belong to the whole tree
(`.local/voice-messaging/harness-impact-workers.md` M2, mitigation 5), so this
module groups the marked processes by role.

Stdlib only, because the container runs this file from the bind-mounted tree
(`python -I /app/tests/utils/marker_processes.py <command> ...`) and prints one
JSON object; the host imports the same functions to aggregate and test them.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, cast

PROC: Final = Path("/proc")
CGROUP: Final = Path("/sys/fs/cgroup")
SCHEMA_VERSION: Final = 1
MARKER_KEY: Final = "THERAPY_E2E_SERVER_ID"
#: The bytes this process loaded, which every sample it writes names.
_SELF_SHA256: Final = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
_DATA_DIR_KEY: Final = b"THERAPY_DATA_DIR="
_CGROUP_FILES: Final = {
    "memory_current": "memory.current",
    "memory_peak": "memory.peak",
    "memory_max": "memory.max",
    "swap_current": "memory.swap.current",
    "swap_peak": "memory.swap.peak",
    "swap_max": "memory.swap.max",
}


@dataclass(frozen=True, slots=True)
class MarkedProcess:
    """One process carrying a server's marker, as `/proc` showed it."""

    pid: int
    ppid: int
    argv: tuple[str, ...]
    environ: tuple[bytes, ...]
    #: Ticks after boot the process began: with the pid, which process this is.
    starttime: int


@dataclass(frozen=True, slots=True)
class CpuSample:
    """One marked process's cumulative CPU and runqueue time at a sample."""

    role: str
    starttime: int
    cpu_ticks: int
    runqueue_wait_ns: int
    cpus: str


def primary_role(argv: Sequence[str]) -> str | None:
    """The role a process has by its own command line, or None for a helper."""
    if not argv:
        return None
    program = Path(argv[0]).name
    if program == "uv":
        return "launcher"
    if not program.startswith("python"):
        return None
    module = list(argv[1:3])
    if module == ["-m", "therapy.server"]:
        return "server"
    if module == ["-m", "therapy.inference"]:
        return "inference"
    if module == ["-m", "therapy.voice.workers"]:
        arguments = list(argv[3:])
        if "--index" in arguments:
            position = arguments.index("--index") + 1
            if position < len(arguments) and arguments[position].isdigit():
                return f"worker-{arguments[position]}"
        return "worker"
    if len(argv) > 1 and Path(argv[1]).name == "watchdog.py":
        return "supervisor"
    return None


def assign_roles(processes: Iterable[MarkedProcess]) -> dict[int, str]:
    """Each marked pid's role; a helper is `<role>.child` of its nearest named ancestor.

    Helpers are the recall model's spawn child, resource trackers and the stall
    dumpers: attributed to the process that started them, so a worker's own
    embedding child counts against that worker.
    """
    by_pid = {process.pid: process for process in processes}
    roles: dict[int, str] = {}
    for process in by_pid.values():
        own = primary_role(process.argv)
        if own is not None:
            roles[process.pid] = own
            continue
        owner: str | None = None
        seen = {process.pid}
        parent = by_pid.get(process.ppid)
        while parent is not None and parent.pid not in seen:
            owner = primary_role(parent.argv)
            if owner is not None:
                break
            seen.add(parent.pid)
            parent = by_pid.get(parent.ppid)
        roles[process.pid] = "other" if owner is None else f"{owner}.child"
    return roles


def _pid_dirs(proc: Path) -> list[Path]:
    try:
        entries = [entry for entry in proc.iterdir() if entry.name.isdigit()]
    except OSError:
        return []
    return sorted(entries, key=lambda entry: int(entry.name))


def _stat_fields(entry: Path) -> list[str]:
    """`/proc/<pid>/stat` after the command name, which may itself hold spaces."""
    return (entry / "stat").read_text(encoding="utf-8").rsplit(")", 1)[1].split()


def marked_processes(server_id: str, proc: Path = PROC) -> list[MarkedProcess]:
    """Every live process whose environment carries exactly this server's marker."""
    marker = f"{MARKER_KEY}={server_id}".encode()
    found: list[MarkedProcess] = []
    for entry in _pid_dirs(proc):
        try:
            environ = tuple((entry / "environ").read_bytes().split(b"\0"))
            if marker not in environ:
                continue
            argv = tuple(
                item.decode("utf-8", errors="replace")
                for item in (entry / "cmdline").read_bytes().split(b"\0")
                if item
            )
            stat = _stat_fields(entry)
            ppid, starttime = int(stat[1]), int(stat[19])
        except (OSError, ValueError, IndexError):
            continue
        found.append(MarkedProcess(int(entry.name), ppid, argv, environ, starttime))
    return found


def _status(entry: Path) -> dict[str, str]:
    status: dict[str, str] = {}
    for line in (entry / "status").read_text(encoding="utf-8").splitlines():
        key, separator, value = line.partition(":")
        if separator:
            status[key] = value.strip()
    return status


def _cpu_reading(entry: Path, starttime: int) -> tuple[int, int, str]:
    """The counters of the process born at `starttime`; ValueError if another is there.

    The start time is read before and after the counters, so a pid reused
    between the reads cannot lend its counters to the process listed.
    """
    stat = _stat_fields(entry)
    ticks = int(stat[11]) + int(stat[12])
    runqueue_wait_ns = int((entry / "schedstat").read_text(encoding="utf-8").split()[1])
    cpus = _status(entry).get("Cpus_allowed_list", "")
    if int(stat[19]) != starttime or int(_stat_fields(entry)[19]) != starttime:
        raise ValueError(f"process {entry.name} was replaced while it was read")
    return ticks, runqueue_wait_ns, cpus


def resource_sample(
    server_id: str, *, proc: Path = PROC, cgroup: Path = CGROUP
) -> dict[str, object]:
    """The loaded-arm sample: the server's own fields, plus every marked process.

    The top-level fields are the single-server contract `loaded_arm.py`
    validates; `processes` adds one CPU sample per marked pid with its role.
    """
    processes = marked_processes(server_id, proc)
    servers = [
        process for process in processes if primary_role(process.argv) == "server"
    ]
    if len(servers) != 1:
        raise SystemExit(
            f"expected exactly one Python therapy.server for {server_id!r}; "
            f"found {[str(process.pid) for process in servers]}"
        )
    roles = assign_roles(processes)
    server = servers[0]
    samples: list[dict[str, object]] = []
    for process in processes:
        try:
            ticks, runqueue_wait_ns, cpus = _cpu_reading(
                proc / str(process.pid), process.starttime
            )
        except (OSError, ValueError, IndexError):
            if process is server:
                raise
            continue
        samples.append(
            {
                "pid": process.pid,
                "starttime": process.starttime,
                "role": roles[process.pid],
                "cpu_ticks": ticks,
                "runqueue_wait_ns": runqueue_wait_ns,
                "cpus": cpus,
            }
        )
    reading = next(sample for sample in samples if sample["pid"] == server.pid)
    memory_max = (cgroup / "memory.max").read_text(encoding="utf-8").strip()
    return {
        "schema_version": SCHEMA_VERSION,
        "server_id": server_id,
        "observed_server_cpus": reading["cpus"] or None,
        "container_effective_cpus": (cgroup / "cpuset.cpus.effective")
        .read_text(encoding="utf-8")
        .strip(),
        "memory_max_bytes": None if memory_max == "max" else int(memory_max),
        "pid": server.pid,
        "starttime": server.starttime,
        "process_cpu_ticks": reading["cpu_ticks"],
        "process_runqueue_wait_ns": reading["runqueue_wait_ns"],
        "clock_ticks_per_second": int(os.sysconf("SC_CLK_TCK")),
        "processes": samples,
        # The bytes that took this sample, wherever the container mounted them.
        "inspector_sha256": _SELF_SHA256,
        # The container's clock, which `watch` samples share.
        "monotonic": time.monotonic(),
    }


#: How long `watch` outlives the last marked process when nobody stops it.
WATCH_ORPHAN_S: Final = 30.0


def watch(
    server_id: str,
    out: Path,
    stop: Path,
    *,
    proc: Path = PROC,
    interval: float = 0.1,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> None:
    """Append a CPU sample of each `therapy.server` under `server_id` until `stop` exists.

    A supervisor replaces its main process under the same marker, so the arm's
    two `resource` samples can miss an incarnation; this sees each one alive.
    A sample names its process by pid and start time; which incarnation that
    is, the process records itself (`e2e_source_witness.py`).
    It ends on its own once no marked process has been left for `WATCH_ORPHAN_S`.
    """
    gone_since: float | None = None
    with out.open("a", encoding="utf-8") as sink:
        while not stop.exists():
            processes = marked_processes(server_id, proc)
            now = clock()
            if processes:
                gone_since = None
            elif gone_since is None:
                gone_since = now
            elif now - gone_since >= WATCH_ORPHAN_S:
                return
            for process in processes:
                if primary_role(process.argv) != "server":
                    continue
                try:
                    ticks, runqueue_wait_ns, cpus = _cpu_reading(
                        proc / str(process.pid), process.starttime
                    )
                except (OSError, ValueError, IndexError):
                    continue
                sample = {
                    "inspector_sha256": _SELF_SHA256,
                    "monotonic": now,
                    "pid": process.pid,
                    "starttime": process.starttime,
                    "cpu_ticks": ticks,
                    "runqueue_wait_ns": runqueue_wait_ns,
                    "cpus": cpus,
                }
                sink.write(json.dumps(sample, sort_keys=True) + "\n")
            sink.flush()
            sleep(interval)


def _cpu_samples(raw: object) -> dict[int, CpuSample]:
    """Validate one `processes` list from `resource_sample`; raises ValueError."""
    if not isinstance(raw, list):
        raise ValueError("a marked-process sample must be a list")
    samples: dict[int, CpuSample] = {}
    for raw_item in cast("list[object]", raw):
        if not isinstance(raw_item, dict):
            raise ValueError("a marked-process record must be an object")
        item = cast("dict[str, object]", raw_item)
        pid = _count(item, "pid")
        role, cpus = item.get("role"), item.get("cpus")
        if not isinstance(role, str) or not role or not isinstance(cpus, str):
            raise ValueError(
                f"a marked-process record has no role or CPU set: {item!r}"
            )
        samples[pid] = CpuSample(
            role,
            _count(item, "starttime"),
            _count(item, "cpu_ticks"),
            _count(item, "runqueue_wait_ns"),
            cpus,
        )
    return samples


def _count(item: Mapping[str, object], name: str) -> int:
    value = item.get(name)
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"a marked-process record's {name} is not a count: {item!r}")
    return value


def role_deltas(start: object, end: object) -> dict[str, dict[str, object]]:
    """Per role, CPU and runqueue time over the pids alive at both samples.

    A process replaced in between (a respawned worker, even under its old pid)
    is listed in `pids_start` and `pids_end` but adds no time: its counters
    restarted with it, so a sum across the replacement would read as time that
    never passed. Raises
    ValueError when either sample is malformed.
    """
    before = _cpu_samples(start)
    after = _cpu_samples(end)
    roles = sorted({sample.role for sample in (*before.values(), *after.values())})
    result: dict[str, dict[str, object]] = {}
    for role in roles:
        pids_start = sorted(
            pid for pid, sample in before.items() if sample.role == role
        )
        pids_end = sorted(pid for pid, sample in after.items() if sample.role == role)
        kept = [
            pid
            for pid in pids_start
            if pid in after
            and after[pid].role == role
            and after[pid].starttime == before[pid].starttime
        ]
        ticks_start = sum(before[pid].cpu_ticks for pid in kept)
        ticks_end = sum(after[pid].cpu_ticks for pid in kept)
        wait_start = sum(before[pid].runqueue_wait_ns for pid in kept)
        wait_end = sum(after[pid].runqueue_wait_ns for pid in kept)
        result[role] = {
            "pids_start": pids_start,
            "pids_end": pids_end,
            "observed_cpus": sorted(
                {before[pid].cpus for pid in pids_start}
                | {after[pid].cpus for pid in pids_end}
            ),
            "process_cpu_ticks_start": ticks_start,
            "process_cpu_ticks_end": ticks_end,
            "process_cpu_ticks_delta": ticks_end - ticks_start,
            "process_runqueue_wait_ns_start": wait_start,
            "process_runqueue_wait_ns_end": wait_end,
            "process_runqueue_wait_ns_delta": wait_end - wait_start,
        }
    return result


def _pss_swap(entry: Path) -> tuple[int, int] | None:
    """Pss and SwapPss of one process in bytes, or None when unreadable."""
    try:
        text = (entry / "smaps_rollup").read_text(encoding="utf-8")
    except OSError:
        return None
    values: dict[str, int] = {}
    for line in text.splitlines():
        key, _, rest = line.partition(":")
        fields = rest.split()
        if key in ("Pss", "SwapPss") and fields and fields[0].isdigit():
            values[key] = int(fields[0]) * 1024
    return values.get("Pss", 0), values.get("SwapPss", 0)


def summarize_memory(
    measured: Mapping[int, tuple[int, int]], roles: Mapping[int, str]
) -> dict[str, dict[str, object]]:
    """Pss and SwapPss summed per role over the processes that could be read."""
    totals: dict[str, tuple[list[int], int, int]] = {}
    for pid in sorted(measured):
        pss, swap = measured[pid]
        pids, role_pss, role_swap = totals.get(roles[pid], ([], 0, 0))
        totals[roles[pid]] = ([*pids, pid], role_pss + pss, role_swap + swap)
    return {
        role: {"pids": pids, "pss_bytes": pss, "swap_pss_bytes": swap}
        for role, (pids, pss, swap) in sorted(totals.items())
    }


def cgroup_memory(cgroup: Path = CGROUP) -> dict[str, int | None]:
    """The container's memory counters; None where the kernel has no such file or no limit."""
    values: dict[str, int | None] = {}
    for key, name in _CGROUP_FILES.items():
        try:
            text = (cgroup / name).read_text(encoding="utf-8").strip()
        except OSError:
            values[key] = None
            continue
        values[key] = int(text) if text.isdigit() else None
    return values


def memory_sample(
    server_id: str, *, proc: Path = PROC, cgroup: Path = CGROUP
) -> dict[str, object]:
    """This server's memory by role, the container's total, and its cgroup counters."""
    processes = marked_processes(server_id, proc)
    roles = assign_roles(processes)
    measured: dict[int, tuple[int, int]] = {}
    unreadable: list[int] = []
    for process in processes:
        reading = _pss_swap(proc / str(process.pid))
        if reading is None:
            unreadable.append(process.pid)
        else:
            measured[process.pid] = reading
    container_total = 0
    for entry in _pid_dirs(proc):
        reading = _pss_swap(entry)
        if reading is not None:
            container_total += sum(reading)
    data_dir = next(
        (
            item.removeprefix(_DATA_DIR_KEY).decode("utf-8", errors="replace")
            for process in processes
            for item in process.environ
            if item.startswith(_DATA_DIR_KEY)
        ),
        None,
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "server_id": server_id,
        "data_dir": data_dir,
        "roles": summarize_memory(measured, roles),
        "unreadable_pids": unreadable,
        "marker_pss_swap_bytes": sum(sum(reading) for reading in measured.values()),
        "container_pss_swap_bytes": container_total,
        "cgroup": cgroup_memory(cgroup),
    }


def source_sample(
    server_id: str, imports_dir: Path, proc: Path = PROC
) -> dict[str, object]:
    """The server's live processes by role, and every import record its processes left.

    The records are `e2e_source_witness.py`'s, one file a process; a process
    already gone still has its file, so both lists are needed to judge a run.
    """
    processes = marked_processes(server_id, proc)
    roles = assign_roles(processes)
    live: list[dict[str, object]] = []
    for process in processes:
        try:
            starttime: int | None = int(_stat_fields(proc / str(process.pid))[19])
        except (OSError, ValueError, IndexError):
            starttime = None
        live.append(
            {"pid": process.pid, "starttime": starttime, "role": roles[process.pid]}
        )
    records: list[object] = []
    try:
        files = sorted(imports_dir.glob("*.json"))
    except OSError:
        files = []
    for file in files:
        try:
            records.append(json.loads(file.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            records.append({"pid": file.stem, "starttime": None, "origin": None})
    return {
        "schema_version": SCHEMA_VERSION,
        "server_id": server_id,
        "processes": live,
        "records": records,
    }


def main(argv: Sequence[str]) -> int:
    """`resource|memory <server-id>`, `sources <server-id> <dir>` or `cgroup`: one JSON object.

    `watch <server-id> <out> <stop>` appends samples to `out` instead, until `stop` exists.
    """
    if argv[:1] == ["cgroup"] and len(argv) == 1:
        payload: dict[str, object] = {
            "schema_version": SCHEMA_VERSION,
            **cgroup_memory(),
        }
    elif len(argv) == 2 and argv[0] == "resource":
        payload = resource_sample(argv[1])
    elif len(argv) == 2 and argv[0] == "memory":
        payload = memory_sample(argv[1])
    elif len(argv) == 3 and argv[0] == "sources":
        payload = source_sample(argv[1], Path(argv[2]))
    elif len(argv) == 4 and argv[0] == "watch":
        watch(argv[1], Path(argv[2]), Path(argv[3]))
        return 0
    else:
        print(
            "usage: marker_processes.py resource|memory <server-id> "
            "| sources <server-id> <imports-dir> | watch <server-id> <out> <stop> "
            "| cgroup",
            file=sys.stderr,
        )
        return 2
    print(json.dumps(payload, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
