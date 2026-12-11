"""Per-role reading of an e2e server's marked processes, over a fake `/proc`."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import cast

import pytest

from tests.utils import marker_processes
from tests.utils.marker_processes import (
    memory_sample,
    resource_sample,
    role_deltas,
)

_SERVER_ID = "real-voice-abc"
_PYTHON = "/app/.venv/bin/python"
_SPAWN = [
    _PYTHON,
    "-c",
    "from multiprocessing.spawn import spawn_main",
    "--multiprocessing-fork",
]


def _process(
    proc: Path,
    pid: int,
    *,
    ppid: int,
    argv: list[str],
    server_id: str | None = _SERVER_ID,
    ticks: tuple[int, int] = (0, 0),
    runqueue_ns: int = 0,
    cpus: str = "0-1",
    memory_kb: tuple[int, int] = (0, 0),
) -> None:
    entry = proc / str(pid)
    entry.mkdir()
    environ = [b"PATH=/usr/bin", b"THERAPY_DATA_DIR=/e2e-tmp/real-voice-abc"]
    if server_id is not None:
        environ.append(f"THERAPY_E2E_SERVER_ID={server_id}".encode())
    (entry / "environ").write_bytes(b"\0".join(environ) + b"\0")
    (entry / "cmdline").write_bytes(b"\0".join(arg.encode() for arg in argv) + b"\0")
    _write_stat(entry, comm=Path(argv[0]).name, ppid=ppid, ticks=ticks)
    (entry / "schedstat").write_text(f"99 {runqueue_ns} 3\n", encoding="utf-8")
    (entry / "status").write_text(
        f"Name:\tpython\nCpus_allowed_list:\t{cpus}\n", encoding="utf-8"
    )
    pss, swap = memory_kb
    (entry / "smaps_rollup").write_text(
        f"Rss:  1 kB\nPss:   {pss} kB\nSwapPss:   {swap} kB\n", encoding="utf-8"
    )


def _write_stat(
    entry: Path,
    *,
    comm: str,
    ppid: int,
    ticks: tuple[int, int],
    starttime: int | None = None,
) -> None:
    # A command name with a space and a paren, as the kernel allows.
    utime, stime = ticks
    born = int(entry.name) * 100 if starttime is None else starttime
    (entry / "stat").write_text(
        f"{entry.name} ({comm} (x)) S {ppid} 0 0 0 -1 0 0 0 0 0 {utime} {stime} 0 0"
        f" 20 0 1 0 {born}\n",
        encoding="utf-8",
    )


@pytest.fixture
def stack(tmp_path: Path) -> tuple[Path, Path]:
    """One two-worker production stack, one recall child per process, one stranger."""
    proc = tmp_path / "proc"
    cgroup = tmp_path / "cgroup"
    proc.mkdir()
    cgroup.mkdir()
    for name, value in {
        "memory.max": "5368709120",
        "cpuset.cpus.effective": "0-15",
        "memory.current": "2000000000",
        "memory.peak": "4000000000",
        "memory.swap.current": "100",
        "memory.swap.max": "max",
    }.items():
        (cgroup / name).write_text(f"{value}\n", encoding="utf-8")
    _process(proc, 10, ppid=1, argv=["uv", "run", "python", "-m", "therapy.server"])
    server = [_PYTHON, "-m", "therapy.server"]
    _process(
        proc,
        11,
        ppid=10,
        argv=server,
        ticks=(30, 10),
        runqueue_ns=500,
        memory_kb=(200, 30),
    )
    _process(proc, 12, ppid=11, argv=_SPAWN, ticks=(5, 0), memory_kb=(600, 0))
    _process(
        proc,
        13,
        ppid=11,
        argv=[_PYTHON, "-m", "therapy.inference", "--socket", "/tmp/i"],
        ticks=(70, 0),
        runqueue_ns=900,
        memory_kb=(80, 800),
    )
    for pid, index in ((14, "1"), (16, "2")):
        _process(
            proc,
            pid,
            ppid=11,
            argv=[
                _PYTHON,
                "-m",
                "therapy.voice.workers",
                "--index",
                index,
                "--socket",
                "/tmp/w",
            ],
            ticks=(20, 0),
            runqueue_ns=100,
            memory_kb=(220, 7),
        )
    _process(proc, 15, ppid=14, argv=_SPAWN, ticks=(9, 0), memory_kb=(610, 0))
    _process(
        proc,
        20,
        ppid=1,
        argv=server,
        server_id="real-voice-other",
        ticks=(1000, 0),
        memory_kb=(999, 0),
    )
    return proc, cgroup


def _roles(sample: dict[str, object]) -> dict[int, str]:
    processes = cast(list[dict[str, object]], sample["processes"])
    return {cast(int, item["pid"]): cast(str, item["role"]) for item in processes}


def test_every_marked_process_is_sampled_under_its_role(
    stack: tuple[Path, Path],
) -> None:
    """M2: the pin reaches inference, workers and their children, so the sample does.

    Mutation: sample the `therapy.server` pid only, as before -> RED.
    """
    proc, cgroup = stack

    sample = resource_sample(_SERVER_ID, proc=proc, cgroup=cgroup)

    assert _roles(sample) == {
        10: "launcher",
        11: "server",
        12: "server.child",
        13: "inference",
        14: "worker-1",
        15: "worker-1.child",
        16: "worker-2",
    }
    # The single-server contract `loaded_arm.py` validates is unchanged.
    assert sample["pid"] == 11
    assert sample["starttime"] == 1100
    assert (
        sample["inspector_sha256"]
        == hashlib.sha256(Path(marker_processes.__file__).read_bytes()).hexdigest()
    )
    assert {
        cast(int, item["pid"]): item["starttime"]
        for item in cast(list[dict[str, object]], sample["processes"])
    }[13] == 1300
    assert sample["process_cpu_ticks"] == 40
    assert sample["process_runqueue_wait_ns"] == 500
    assert sample["observed_server_cpus"] == "0-1"
    assert sample["container_effective_cpus"] == "0-15"
    assert sample["memory_max_bytes"] == 5_368_709_120


def test_a_second_server_under_one_marker_is_refused(stack: tuple[Path, Path]) -> None:
    proc, cgroup = stack
    _process(proc, 30, ppid=10, argv=[_PYTHON, "-m", "therapy.server"])

    with pytest.raises(SystemExit, match="exactly one Python therapy.server"):
        resource_sample(_SERVER_ID, proc=proc, cgroup=cgroup)


def test_role_deltas_count_only_time_a_kept_pid_spent(stack: tuple[Path, Path]) -> None:
    """A respawned worker is listed, not summed: its counters restarted with its pid.

    Mutation: sum every pid of the role at each sample -> worker-2 reads the 5
    ticks between its old pid's 20 and its new pid's 25, never spent -> RED.
    """
    proc, cgroup = stack
    start = resource_sample(_SERVER_ID, proc=proc, cgroup=cgroup)
    for pid, ppid, before in ((11, 10, (30, 10)), (13, 11, (70, 0)), (14, 11, (20, 0))):
        later = (before[0] + 7, before[1])
        _write_stat(proc / str(pid), comm="python", ppid=ppid, ticks=later)
    (proc / "13" / "schedstat").write_text("99 2900 3\n", encoding="utf-8")
    for child in (proc / "16").iterdir():
        child.unlink()
    (proc / "16").rmdir()
    _process(
        proc,
        17,
        ppid=11,
        argv=[
            _PYTHON,
            "-m",
            "therapy.voice.workers",
            "--index",
            "2",
            "--socket",
            "/tmp/w",
        ],
        ticks=(25, 0),
    )
    end = resource_sample(_SERVER_ID, proc=proc, cgroup=cgroup)

    roles = role_deltas(start["processes"], end["processes"])

    assert roles["server"]["pids_start"] == roles["server"]["pids_end"] == [11]
    assert roles["server"]["process_cpu_ticks_delta"] == 7
    assert roles["inference"]["process_cpu_ticks_delta"] == 7
    assert roles["inference"]["process_runqueue_wait_ns_delta"] == 2000
    assert roles["worker-1"]["process_cpu_ticks_delta"] == 7
    assert roles["worker-2"]["pids_start"] == [16]
    assert roles["worker-2"]["pids_end"] == [17]
    assert roles["worker-2"]["process_cpu_ticks_delta"] == 0
    assert all(role["observed_cpus"] == ["0-1"] for role in roles.values())


def _remove(entry: Path) -> None:
    for child in entry.iterdir():
        child.unlink()
    entry.rmdir()


def test_the_watcher_samples_every_server_incarnation_until_told_to_stop(
    stack: tuple[Path, Path], tmp_path: Path
) -> None:
    """A supervised main replaced between the arm's two samples is still seen.

    Each sample names its process by pid and start time, so a sample can be
    joined to the incarnation that recorded itself and to no other.

    Mutation: sample only the first server pid seen -> pid 31 is missing -> RED.
    """
    proc, _ = stack
    out, stop = tmp_path / "resource-watch.jsonl", tmp_path / "resource-watch.stop"
    clock = iter(float(tick) for tick in range(1, 100))
    polls: list[float] = []

    def pause(seconds: float) -> None:
        polls.append(seconds)
        if len(polls) == 2:
            _remove(proc / "11")
            _process(
                proc,
                31,
                ppid=10,
                argv=[_PYTHON, "-m", "therapy.server"],
                ticks=(3, 1),
                runqueue_ns=70,
                cpus="2-3",
            )
        elif len(polls) == 3:
            stop.touch()

    marker_processes.watch(_SERVER_ID, out, stop, proc=proc, clock=lambda: next(clock), sleep=pause)

    samples = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [
        (sample["pid"], sample["starttime"], sample["cpus"]) for sample in samples
    ] == [
        (11, 1100, "0-1"),
        (11, 1100, "0-1"),
        (31, 3100, "2-3"),
    ]
    assert samples[-1]["cpu_ticks"] == 4
    assert samples[-1]["runqueue_wait_ns"] == 70
    # Mutation: leave the rows unattributed -> a second inspector's rows pass as the first's -> RED.
    inspector = hashlib.sha256(Path(marker_processes.__file__).read_bytes()).hexdigest()
    assert {sample["inspector_sha256"] for sample in samples} == {inspector}
    monotonic = [sample["monotonic"] for sample in samples]
    assert monotonic == sorted(monotonic)


def test_the_watcher_ends_on_its_own_once_the_server_is_gone(
    stack: tuple[Path, Path], tmp_path: Path
) -> None:
    """A harness that died without asking it to stop must not leave it running."""
    proc, _ = stack
    clock = iter(float(tick) for tick in range(0, 1000, 10))

    def pause(seconds: float) -> None:
        for entry in list(proc.iterdir()):
            if entry.name != "20":
                _remove(entry)

    marker_processes.watch(
        _SERVER_ID,
        tmp_path / "resource-watch.jsonl",
        tmp_path / "never",
        proc=proc,
        clock=lambda: next(clock),
        sleep=pause,
    )


def test_role_deltas_count_no_time_across_a_reused_pid(stack: tuple[Path, Path]) -> None:
    """A pid the kernel handed to a new process is a new process, not a kept one.

    Mutation: keep a pid by number alone -> worker-1 is credited the new
    process's counters as time the old one spent -> RED.
    """
    proc, cgroup = stack
    start = resource_sample(_SERVER_ID, proc=proc, cgroup=cgroup)
    _write_stat(proc / "14", comm="python", ppid=11, ticks=(90, 0), starttime=9_999)

    roles = role_deltas(start["processes"], resource_sample(_SERVER_ID, proc=proc, cgroup=cgroup)["processes"])

    assert roles["worker-1"]["pids_start"] == roles["worker-1"]["pids_end"] == [14]
    assert roles["worker-1"]["process_cpu_ticks_delta"] == 0


def _replaced_between_reads(
    monkeypatch: pytest.MonkeyPatch, proc: Path, pid: int
) -> None:
    """The next read of `pid`'s counters finds a new process under it once it began."""
    read = marker_processes._stat_fields  # pyright: ignore[reportPrivateUsage]
    pending = [True]

    def stat_fields(entry: Path) -> list[str]:
        fields = read(entry)
        if entry == proc / str(pid) and pending:
            pending.clear()
            _write_stat(entry, comm="python", ppid=10, ticks=(0, 0), starttime=7_777)
        return fields

    monkeypatch.setattr(marker_processes, "_stat_fields", stat_fields)


def test_a_watch_sample_whose_process_changed_mid_read_is_dropped(
    stack: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Counters and birth are read under one identity, or the sample is not written.

    Mutation: read the start time apart from the counters -> the old process's
    counters are tagged with the new one's birth -> RED.
    """
    proc, _ = stack
    out, stop = tmp_path / "resource-watch.jsonl", tmp_path / "resource-watch.stop"
    _replaced_between_reads(monkeypatch, proc, 11)

    def pause(seconds: float) -> None:
        stop.touch()

    marker_processes.watch(_SERVER_ID, out, stop, proc=proc, sleep=pause)

    assert out.read_text(encoding="utf-8") == ""


def test_an_endpoint_sample_whose_server_changed_mid_read_is_refused(
    stack: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    proc, cgroup = stack
    _replaced_between_reads(monkeypatch, proc, 13)
    sample = resource_sample(_SERVER_ID, proc=proc, cgroup=cgroup)
    assert 13 not in _roles(sample)

    _replaced_between_reads(monkeypatch, proc, 11)
    with pytest.raises(ValueError, match="replaced while it was read"):
        resource_sample(_SERVER_ID, proc=proc, cgroup=cgroup)


def test_role_deltas_refuse_a_malformed_sample() -> None:
    with pytest.raises(ValueError, match="not a count"):
        role_deltas([{"pid": 1, "role": "server", "cpus": "0", "cpu_ticks": -1}], [])


def test_memory_is_summed_per_role_and_for_the_whole_container(
    stack: tuple[Path, Path],
) -> None:
    """H8: the stack's own Pss+SwapPss by role, and everything the container held."""
    proc, cgroup = stack

    sample = memory_sample(_SERVER_ID, proc=proc, cgroup=cgroup)

    roles = cast(dict[str, dict[str, object]], sample["roles"])
    assert roles["worker-1.child"] == {
        "pids": [15],
        "pss_bytes": 610 * 1024,
        "swap_pss_bytes": 0,
    }
    assert roles["inference"]["swap_pss_bytes"] == 800 * 1024
    marked_kb = 200 + 30 + 600 + 80 + 800 + 2 * (220 + 7) + 610
    assert sample["marker_pss_swap_bytes"] == marked_kb * 1024
    assert sample["container_pss_swap_bytes"] == (marked_kb + 999) * 1024
    assert sample["data_dir"] == "/e2e-tmp/real-voice-abc"
    cgroup_values = cast(dict[str, object], sample["cgroup"])
    assert cgroup_values["memory_peak"] == 4_000_000_000
    assert cgroup_values["swap_max"] is None
    assert cgroup_values["swap_peak"] is None
