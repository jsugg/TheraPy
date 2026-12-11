"""What an isolated e2e server leaves behind: its evidence always, its bulk only on a red."""

from __future__ import annotations

import hashlib
import json
import signal
import sqlite3
import subprocess
from collections.abc import Iterator, Mapping, Sequence
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from typing import Literal, TextIO, cast

import pytest

from tests.scripts import e2e_process_state
from tests.utils import (
    container_files,
    disk_bytes,
    e2e_source,
    isolated_server,
    reap_e2e_server,
)

_When = Literal["setup", "call", "teardown"]
_Outcome = Literal["passed", "failed", "skipped"]
_HEAVY = (
    "therapy.db",
    "therapy.db-wal",
    "therapy.db-shm",
    "interaction-journal.sqlite3",
    "audio/turn-1/1.wav",
    "held-turn-dumps/held-1.wav",
)
_EVIDENCE = (
    "ac1-capture-boundary-cold-1.json",
    "resource-arm-server.json",
    "real-voice-1-c1.pyspy.log",
    "native-capture-artifacts-1/run-1-browser/capture-observation.json.gz",
)


class _Server:
    def poll(self) -> int | None:
        return None

    def terminate(self) -> None:
        return None

    def wait(self, timeout: float | None = None) -> int:
        return 0

    def kill(self) -> None:
        return None


def _spawn(
    args: Sequence[str],
    *,
    cwd: object,
    stdout: TextIO,
    stderr: object,
    env: Mapping[str, str] | None = None,
) -> _Server:
    return _Server()


def _reap_report(
    gone: bool = True, *, expired: bool = False, reaper: str = "reaper-sha"
) -> SimpleNamespace:
    """What `e2e_process_state.reap_marker` says of one reap."""
    return SimpleNamespace(
        gone=gone, supervisor_grace_expired=expired, reaper_sha256=reaper
    )


def _reaps(marker: str) -> SimpleNamespace:
    return _reap_report()


def _staged(helper: Path) -> str:
    """Where a container helper runs once staged under the scratch root, named by its bytes."""
    digest = hashlib.sha256(helper.read_bytes()).hexdigest()
    return f"/e2e-tmp/helpers/{helper.stem}-{digest}.py"


_STOP = isolated_server._stop_container_server  # pyright: ignore[reportPrivateUsage]


def _install_fakes(monkeypatch: pytest.MonkeyPatch, *, reaped: bool | None = True) -> None:
    """Stand in for docker; the reap reports whether the marker set is empty."""

    def in_container(path: Path) -> str:
        return f"/container/{path.name}"

    def ready(base_url: str, process: _Server, **kwargs: object) -> None:
        return None

    def stop(marker: str, server_log: TextIO | None = None) -> bool:
        assert reaped is not None
        return reaped

    monkeypatch.setattr(isolated_server, "_free_port", lambda: 8_100)
    monkeypatch.setattr(isolated_server, "_in_container", in_container)
    monkeypatch.setattr(isolated_server, "_server_cpu_prefix", lambda: list[str]())
    monkeypatch.setattr(isolated_server.subprocess, "Popen", _spawn)

    def check_image(marker: str) -> None:
        return None

    monkeypatch.setattr(isolated_server, "_check_image_environment", check_image)
    monkeypatch.setattr(isolated_server, "_await_health", ready)
    if reaped is not None:
        monkeypatch.setattr(isolated_server, "_stop_container_server", stop)
        monkeypatch.setattr(isolated_server, "reap_marker", _reaps, raising=False)
    for name in (
        "THERAPY_DUMP_HELD_TURNS",
        "THERAPY_E2E_RESOURCE_ARM",
        "THERAPY_E2E_SERVER_CPUS",
        "THERAPY_E2E_MIN_RUNQUEUE_WAIT_NS",
        "THERAPY_E2E_KEEP_ARTIFACTS",
    ):
        monkeypatch.delenv(name, raising=False)


def _run_dir(tmp_path: Path) -> Path:
    """A server data dir holding the bulk a run leaves and the evidence it cites."""
    data_dir = tmp_path / "real-voice-abc"
    for name in (*_HEAVY, *_EVIDENCE):
        path = data_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x" * 4096)
    return data_dir


def _wal_database(data_dir: Path, scratch: Path) -> Path:
    """Leave `therapy.db` as a killed server does: committed rows still in its WAL."""
    scratch.mkdir()
    source = scratch / "therapy.db"
    with closing(sqlite3.connect(source)) as live:
        live.execute("PRAGMA journal_mode=WAL")
        live.execute("PRAGMA wal_autocheckpoint=0")
        live.execute("CREATE TABLE turns (id INTEGER PRIMARY KEY, text TEXT)")
        live.executemany(
            "INSERT INTO turns (text) VALUES (?)", [("x" * 500,) for _ in range(200)]
        )
        live.commit()
        # Copied while the writer still holds it: the WAL is never folded back.
        for suffix in ("", "-wal", "-shm"):
            (data_dir / f"therapy.db{suffix}").write_bytes(
                disk_bytes.read_bytes(Path(f"{source}{suffix}"))
            )
    return data_dir / "therapy.db"


def _report(when: _When, outcome: _Outcome) -> pytest.TestReport:
    return pytest.TestReport("t.py::test", ("t.py", 0, "test"), {}, outcome, None, when)


def _serve_one_test(data_dir: Path, outcome: _Outcome) -> list[str]:
    """Start a server, credit one test of `outcome` to it, tear it down as pytest does."""
    reports_before = len(isolated_server.artifact_reports())
    server = isolated_server._serve_isolated(
        data_dir, test_mode=False, log_path=data_dir / "server.log"
    )
    used = [next(server), object()]
    isolated_server.note_test_report(used, _report("setup", "passed"))
    isolated_server.note_test_report(used, _report("call", outcome))
    # Resumed, not closed: how pytest tears a yield fixture down.
    assert next(server, None) is None
    return isolated_server.artifact_reports()[reports_before:]


def test_a_server_whose_tests_all_passed_drops_its_bulk_and_keeps_its_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RED at HEAD: every run's databases and audio stayed, 2-19 MB a server.

    Mutation: never trim -> RED.
    """
    _install_fakes(monkeypatch)
    data_dir = _run_dir(tmp_path)

    (line,) = _serve_one_test(data_dir, "passed")

    assert [name for name in _HEAVY if (data_dir / name).exists()] == []
    assert not (data_dir / "audio").exists(), "emptied directories go too"
    assert [name for name in _EVIDENCE if not (data_dir / name).is_file()] == []
    assert (data_dir / "server.log").is_file()
    assert line.startswith(f"E2E artifacts: trimmed {data_dir} freed=")
    assert "freed=0.00MB" not in line
    assert "trimmed" in (data_dir / "server.log").read_text(encoding="utf-8")


@pytest.mark.parametrize("outcome", ["failed", "skipped"])
def test_a_server_any_test_of_which_did_not_pass_keeps_everything(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, outcome: _Outcome
) -> None:
    _install_fakes(monkeypatch)
    data_dir = _run_dir(tmp_path)

    (line,) = _serve_one_test(data_dir, outcome)

    assert [
        name for name in (*_HEAVY, *_EVIDENCE) if not (data_dir / name).is_file()
    ] == []
    assert line.startswith(f"E2E artifacts: kept {data_dir} freed=")
    # A store that is not SQLite is never opened: SQLite would drop its WAL.
    assert "therapy.db: unreadable or not SQLite, left as is" in line


def test_a_kept_server_dir_has_its_wal_folded_once_the_server_is_gone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RED at HEAD: a killed server's WAL is never checkpointed and holds the run's writes.

    No test is credited here, so the dir is kept, as for a red. Mutation: skip
    the checkpoint -> RED.
    """
    _install_fakes(monkeypatch)
    data_dir = _run_dir(tmp_path)
    database = _wal_database(data_dir, tmp_path / "live")
    wal = data_dir / "therapy.db-wal"
    assert wal.stat().st_size > 100_000
    server: Iterator[str] = isolated_server._serve_isolated(
        data_dir, test_mode=False, log_path=data_dir / "server.log"
    )
    next(server)
    assert next(server, None) is None

    assert not wal.exists() or wal.stat().st_size == 0
    with closing(sqlite3.connect(database)) as folded:
        assert folded.execute("SELECT count(*) FROM turns").fetchone() == (200,)
    line = isolated_server.artifact_reports()[-1]
    assert line.startswith(f"E2E artifacts: kept {data_dir} freed=")
    before, after = line.split(" sqlite=", 1)[1].split()[0].split("->")
    assert float(after.removesuffix("MB")) < float(before.removesuffix("MB"))


def test_the_opt_out_leaves_a_passed_server_dir_exactly_as_it_was(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`THERAPY_E2E_KEEP_ARTIFACTS=1` is for RCA: nothing trimmed, nothing folded."""
    _install_fakes(monkeypatch)
    monkeypatch.setenv(isolated_server.KEEP_ARTIFACTS_ENV, "1")
    data_dir = _run_dir(tmp_path)
    _wal_database(data_dir, tmp_path / "live")
    wal_before = (data_dir / "therapy.db-wal").stat().st_size

    (line,) = _serve_one_test(data_dir, "passed")

    assert (data_dir / "therapy.db-wal").stat().st_size == wal_before
    assert [
        name for name in (*_HEAVY, *_EVIDENCE) if not (data_dir / name).is_file()
    ] == []
    assert line.startswith(f"E2E artifacts: kept {data_dir} freed=0.00MB")
    assert isolated_server.KEEP_ARTIFACTS_ENV in line


def test_nothing_is_touched_until_the_reap_confirms_the_server_is_gone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_fakes(monkeypatch, reaped=False)
    data_dir = _run_dir(tmp_path)
    _wal_database(data_dir, tmp_path / "live")
    wal_before = (data_dir / "therapy.db-wal").stat().st_size

    before = len(isolated_server.artifact_reports())
    with pytest.raises(RuntimeError, match=f"not confirmed gone.*{data_dir.name}"):
        _serve_one_test(data_dir, "passed")
    (line,) = isolated_server.artifact_reports()[before:]

    assert (data_dir / "therapy.db-wal").stat().st_size == wal_before
    assert [name for name in _HEAVY if not (data_dir / name).is_file()] == []
    assert "not confirmed gone" in line


def _owned_by_the_containers_root(
    monkeypatch: pytest.MonkeyPatch, scratch: Path, closed: Mapping[Path, int]
) -> list[tuple[str, ...]]:
    """Stand in for a scratch root that keeps the container's ownership.

    Each path in `closed` carries the mode the test gave it until the container
    is asked for the handover, then the mode it has as the host user's own.
    """
    asked: list[tuple[str, ...]] = []

    def exec_(*command: str, stdin: bytes = b"") -> subprocess.CompletedProcess[bytes]:
        asked.append(command)
        for path, mode in closed.items():
            path.chmod(mode)
        return subprocess.CompletedProcess(command, 0, b"", b"")

    monkeypatch.setattr(container_files, "SCRATCH_ROOT", scratch)
    monkeypatch.setattr(container_files, "_exec", exec_)
    monkeypatch.setattr(container_files, "_host_owner", lambda: (4242, 4243))
    return asked


def test_a_kept_dir_the_containers_root_owns_is_handed_over_before_its_wal_is_folded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RED at 7c2aadf: `not folded: therapy.db: attempt to write a readonly database`.

    A root-owned 0644 store is read-only to the host user; 0444 stands in for
    it. Mutation: settle without the handover -> RED, the same message.
    """
    _install_fakes(monkeypatch)
    data_dir = _run_dir(tmp_path)
    _wal_database(data_dir, tmp_path / "live")
    store = [data_dir / f"therapy.db{suffix}" for suffix in ("", "-wal", "-shm")]
    for path in store:
        path.chmod(0o444)
    asked = _owned_by_the_containers_root(
        monkeypatch, tmp_path, dict.fromkeys(store, 0o644)
    )
    before = len(isolated_server.artifact_reports())
    server: Iterator[str] = isolated_server._serve_isolated(
        data_dir, test_mode=False, log_path=data_dir / "server.log"
    )
    next(server)
    assert next(server, None) is None
    (line,) = isolated_server.artifact_reports()[before:]

    assert "not folded" not in line
    wal = data_dir / "therapy.db-wal"
    assert not wal.exists() or wal.stat().st_size == 0
    assert asked == [("chown", "-R", "-h", "4242:4243", f"/e2e-tmp/{data_dir.name}")]


def test_a_passed_server_whose_dirs_the_containers_root_owns_still_drops_its_bulk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RED at 7c2aadf: a 0700 root dir is closed to the host, so its audio stayed.

    0000 stands in for it. Mutation: settle without the handover -> RED.
    """
    _install_fakes(monkeypatch)
    data_dir = _run_dir(tmp_path)
    audio = data_dir / "audio" / "turn-1"
    audio.chmod(0o000)
    asked = _owned_by_the_containers_root(monkeypatch, tmp_path, {audio: 0o700})

    try:
        (line,) = _serve_one_test(data_dir, "passed")
    finally:
        if (data_dir / "audio").exists():
            audio.chmod(0o700)

    assert [name for name in _HEAVY if (data_dir / name).exists()] == []
    assert line.startswith(f"E2E artifacts: trimmed {data_dir} freed=")
    assert asked == [("chown", "-R", "-h", "4242:4243", f"/e2e-tmp/{data_dir.name}")]


def test_a_dir_whose_server_is_not_confirmed_gone_is_not_handed_over(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_fakes(monkeypatch, reaped=False)
    data_dir = _run_dir(tmp_path)
    asked = _owned_by_the_containers_root(monkeypatch, tmp_path, {})

    with pytest.raises(RuntimeError, match=f"not confirmed gone.*{data_dir.name}"):
        _serve_one_test(data_dir, "passed")

    assert asked == []


def test_a_server_no_report_credits_is_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Teardown with no passing test on record (an interrupted session) trims nothing."""
    _install_fakes(monkeypatch)
    data_dir = _run_dir(tmp_path)
    before = len(isolated_server.artifact_reports())
    server: Iterator[str] = isolated_server._serve_isolated(
        data_dir, log_path=data_dir / "server.log"
    )
    next(server)
    assert next(server, None) is None

    (line,) = isolated_server.artifact_reports()[before:]
    assert line.startswith(f"E2E artifacts: kept {data_dir}")
    assert [name for name in _HEAVY if not (data_dir / name).is_file()] == []


@pytest.mark.parametrize(
    ("status", "confirmed"), [(0, True), (3, False), (None, False)]
)
def test_the_reap_says_whether_it_left_the_marker_set_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: int | None, confirmed: bool
) -> None:
    """Exit 0 means no marked process is left; anything else, or a timeout, does not."""
    monkeypatch.setattr(e2e_process_state, "_SCRATCH", tmp_path)
    reaper = _staged(Path(reap_e2e_server.__file__))

    def no_witness(marker: str, server_log: TextIO | None) -> None:
        return None

    def run(args: Sequence[str], **_: object) -> subprocess.CompletedProcess[bytes]:
        if status is None:
            raise subprocess.TimeoutExpired(list(args), 30)
        assert args[-2:] == [reaper, "real-voice-abc"]
        return subprocess.CompletedProcess(list(args), status, b"", b"")

    monkeypatch.setattr(isolated_server, "_record_memory_witness", no_witness)
    monkeypatch.setattr(isolated_server.subprocess, "run", run)

    assert isolated_server._stop_container_server("real-voice-abc") is confirmed  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize("statuses", [(0,), (3, 0), (3, 3), (None, 0)])
def test_teardown_retries_the_exact_marker_before_releasing_registration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, statuses: tuple[int | None, ...]
) -> None:
    state = tmp_path / "process-state"
    (state / "servers").mkdir(parents=True)
    monkeypatch.setenv("THERAPY_E2E_PROCESS_STATE", str(state))
    data_dir = _run_dir(tmp_path)
    registration = state / "servers" / data_dir.name
    monkeypatch.setattr(e2e_process_state, "_SCRATCH", tmp_path / "scratch")
    reaper = _staged(Path(reap_e2e_server.__file__))

    def no_witness(marker: str, server_log: TextIO | None) -> None:
        return None

    pending = iter(statuses)
    timeouts: list[float] = []

    def run(
        args: Sequence[str], *, timeout: float, **_: object
    ) -> subprocess.CompletedProcess[bytes]:
        assert list(args[-2:]) == [reaper, data_dir.name]
        assert registration.read_text() == str(data_dir)
        timeouts.append(timeout)
        status = next(pending)
        if status is None:
            raise subprocess.TimeoutExpired(args, timeout)
        return subprocess.CompletedProcess(args, status, b"", b"")

    _install_fakes(monkeypatch, reaped=None)
    monkeypatch.setattr(isolated_server, "_record_memory_witness", no_witness)
    monkeypatch.setattr(isolated_server.subprocess, "run", run)
    if statuses[-1] == 0:
        _serve_one_test(data_dir, "passed")
    else:
        with pytest.raises(RuntimeError, match=f"not confirmed gone.*{data_dir.name}"):
            _serve_one_test(data_dir, "passed")

    assert timeouts == [30] * len(statuses)
    assert registration.exists() is (statuses[-1] != 0)


def test_loaded_arm_taskset_probe_uses_the_image_preflight_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("THERAPY_E2E_SERVER_CPUS", "0-1")
    captured: list[object] = []

    def run(args: Sequence[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        assert list(args) == ["docker", "compose", "exec", "-T", "therapy", "which", "taskset"]
        captured.append(kwargs.get("timeout"))
        return subprocess.CompletedProcess(args, 0, "/usr/bin/taskset\n", "")

    monkeypatch.setattr(isolated_server.subprocess, "run", run)
    assert isolated_server._server_cpu_prefix() == ["taskset", "-c", "0-1"]  # pyright: ignore[reportPrivateUsage]
    assert captured == [isolated_server._BOOT_NO_PROGRESS_S]  # pyright: ignore[reportPrivateUsage]


def test_container_reaper_signals_only_the_exact_marker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    envs = (
        b"THERAPY_E2E_SERVER_ID=owned",
        b"THERAPY_E2E_SERVER_ID=owned-other",
        b"OTHER=THERAPY_E2E_SERVER_ID=owned",
        b"THERAPY_DATA_DIR=/e2e-tmp/owned",
    )
    for pid, environ in enumerate(envs, start=1):
        proc = tmp_path / str(pid)
        proc.mkdir()
        (proc / "environ").write_bytes(environ + b"\0")
        (proc / "cmdline").write_bytes(b"python\0-m\0therapy.server\0")

    sent: list[tuple[int, signal.Signals]] = []

    def send(fd: int, signum: signal.Signals) -> None:
        pid = fd - 100
        sent.append((pid, signum))
        (tmp_path / str(pid) / "environ").unlink()

    def open_pidfd(pid: int) -> int:
        return 100 + pid

    def close_fd(_fd: int) -> None:
        pass

    monkeypatch.setattr(reap_e2e_server, "_PROC", tmp_path)
    monkeypatch.setattr(reap_e2e_server.os, "pidfd_open", open_pidfd, raising=False)
    monkeypatch.setattr(reap_e2e_server.os, "close", close_fd)
    monkeypatch.setattr(reap_e2e_server.signal, "pidfd_send_signal", send, raising=False)

    assert reap_e2e_server.reap("owned") == 0
    assert sent == [(1, signal.SIGTERM)]


def test_the_container_runs_the_reaper_and_inspector_bytes_of_this_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The container's own bind mount may hold another tree; the staged copy is this one's.

    Mutation: run `/app/tests/utils/reap_e2e_server.py` -> the live checkout's reaper -> RED.
    Mutation: stage under a fixed name -> a stale copy of other bytes is reused -> RED.
    """
    monkeypatch.setattr(e2e_process_state, "_SCRATCH", tmp_path)
    reaper = Path(reap_e2e_server.__file__)
    inspector = Path(isolated_server.__file__).with_name("marker_processes.py")
    stale = tmp_path / "helpers" / "reap_e2e_server.py"
    stale.parent.mkdir()
    stale.write_text("raise SystemExit(0)\n", encoding="utf-8")
    ran: list[list[str]] = []
    digest = hashlib.sha256(reaper.read_bytes()).hexdigest()
    report = {"reaper_sha256": digest, "supervisor_grace_expired": True}

    def run(args: Sequence[str], **_: object) -> subprocess.CompletedProcess[bytes]:
        ran.append(list(args))
        output = b"noise\n" + json.dumps(report).encode() + b"\n"
        return subprocess.CompletedProcess(args, 0, output, b"")

    monkeypatch.setattr(e2e_process_state.subprocess, "run", run)

    reaped = e2e_process_state.reap_marker("supervised-fault-abc")

    staged = _staged(reaper)
    assert ran[0][-2:] == [staged, "supervised-fault-abc"]
    copy = tmp_path / staged.removeprefix("/e2e-tmp/")
    assert copy.read_bytes() == reaper.read_bytes()
    assert (reaped.gone, reaped.supervisor_grace_expired, reaped.reaper_sha256) == (
        True,
        True,
        digest,
    )
    assert isolated_server._marker_processes() == [  # pyright: ignore[reportPrivateUsage]
        "/app/.venv/bin/python",
        "-I",
        _staged(inspector),
    ]


@pytest.mark.parametrize(
    "stdout", [b"", b"not json\n", b'{"supervisor_grace_expired": false}\n'], ids=str
)
def test_a_reap_that_does_not_report_itself_leaves_its_grace_unknown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stdout: bytes
) -> None:
    """Mutation: default an unreadable report to a clean grace -> RED."""
    monkeypatch.setattr(e2e_process_state, "_SCRATCH", tmp_path)

    def run(args: Sequence[str], **_: object) -> subprocess.CompletedProcess[bytes]:
        return subprocess.CompletedProcess(args, 0, stdout, b"")

    monkeypatch.setattr(e2e_process_state.subprocess, "run", run)

    reaped = e2e_process_state.reap_marker("supervised-fault-abc")

    assert (reaped.gone, reaped.supervisor_grace_expired, reaped.reaper_sha256) == (
        True,
        None,
        None,
    )


@pytest.mark.parametrize("supervised", [False, True], ids=["bare", "supervised"])
def test_a_resource_arm_server_is_recorded_as_this_runs_before_it_launches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, supervised: bool
) -> None:
    """The loaded arm judges and cleans only what its own launch record lists.

    Mutation: append the launch after `Popen` -> the server's spawn sees no
    record -> RED. Mutation: start no watcher for a supervised server -> RED.
    Mutation: put the watcher's marker after the service, where it is the command -> RED.
    """
    _install_fakes(monkeypatch)
    record = tmp_path / "launches.jsonl"
    monkeypatch.setenv("THERAPY_E2E_RESOURCE_ARM", "quiet")
    monkeypatch.setenv(isolated_server.RUN_ID_ENV, "run-7")
    monkeypatch.setenv(isolated_server.LAUNCH_RECORD_ENV, str(record))
    data_dir = tmp_path / "supervised-fault-abc"
    data_dir.mkdir()
    monkeypatch.setattr(e2e_process_state, "_SCRATCH", tmp_path / "scratch")
    spawned: list[tuple[list[str], str]] = []

    def spawn(args: Sequence[str], **kwargs: object) -> _Server:
        spawned.append((list(args), record.read_text(encoding="utf-8")))
        return _Server()

    def stop_here(**kwargs: object) -> dict[str, object]:
        raise RuntimeError("stop after launch")

    monkeypatch.setattr(isolated_server.subprocess, "Popen", spawn)
    monkeypatch.setattr(
        isolated_server, "_read_resource_arm_server_evidence", stop_here
    )
    server = isolated_server._serve_isolated(data_dir, supervised=supervised)

    with pytest.raises(RuntimeError, match="stop after launch"):
        next(server)

    launch = {
        "data_dir": str(data_dir.resolve()),
        "run_id": "run-7",
        "server_id": data_dir.name,
        "supervised": supervised,
    }
    assert [json.loads(line) for line in record.read_text().splitlines()] == [launch]
    server_spawn = spawned[-1]
    assert json.loads(server_spawn[1]) == launch
    watchers = [args for args, _ in spawned if "watch" in args]
    if supervised:
        assert len(spawned) == 2
        assert watchers == [
            [
                "docker",
                "compose",
                "exec",
                "-T",
                "-e",
                f"THERAPY_E2E_SERVER_ID={data_dir.name}.watch",
                "therapy",
                *isolated_server._marker_processes(),  # pyright: ignore[reportPrivateUsage]
                "watch",
                data_dir.name,
                f"/container/{isolated_server.RESOURCE_WATCH_FILE}",
                f"/container/{isolated_server.RESOURCE_WATCH_STOP_FILE}",
            ]
        ]
        assert (data_dir / isolated_server.RESOURCE_WATCH_STOP_FILE).exists()
    else:
        assert len(spawned) == 1
        assert watchers == []


class _NamedTree:
    """A selected source tree, as far as a launch and its teardown touch it."""

    def inputs_fault(self) -> None:
        return None

    def install_witness(self, data_dir: Path) -> None:
        return None

    def server_env(self, in_container: object, data_dir: Path) -> dict[str, str]:
        return {}


def _supervised_teardown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    fails: str | None = None,
    watcher_gone: bool = True,
) -> tuple[Path, list[str], Iterator[str]]:
    """A supervised resource-arm server whose setup fails after launch, and what got reaped."""
    _install_fakes(monkeypatch)
    monkeypatch.setattr(e2e_process_state, "_SCRATCH", tmp_path / "scratch")
    monkeypatch.setenv("THERAPY_E2E_RESOURCE_ARM", "quiet")
    monkeypatch.setenv(isolated_server.RUN_ID_ENV, "run-7")
    monkeypatch.setenv(isolated_server.LAUNCH_RECORD_ENV, str(tmp_path / "launches.jsonl"))
    data_dir = tmp_path / "supervised-fault-abc"
    data_dir.mkdir()
    reaped: list[str] = []

    def stop(marker: str, server_log: TextIO | None = None) -> bool:
        reaped.append(marker)
        return True

    def reap(marker: str) -> SimpleNamespace:
        reaped.append(marker)
        if fails == "watch-reap":
            raise OSError("docker exec failed")
        return _reap_report(watcher_gone)

    def poll() -> int | None:
        raise OSError("poll failed")

    def wait(timeout: float | None = None) -> int:
        raise OSError("wait failed")

    def spawn(argv: Sequence[str], **kwargs: object) -> _Server:
        server = _Server()
        if fails == "poll" and "watch" not in argv:
            server.poll = poll
        if fails == "watcher-wait" and "watch" in argv:
            server.wait = wait
        return server

    def started(**_: object) -> dict[str, object]:
        if fails == "stop-file":
            (data_dir / isolated_server.RESOURCE_WATCH_STOP_FILE).symlink_to(
                tmp_path / "gone" / "stop"
            )
        raise RuntimeError("stop after launch")

    def faults(*_: object, require_server: bool) -> list[str]:
        if fails == "source-inspection" and not require_server:
            raise OSError("inspection failed")
        return []

    monkeypatch.setattr(isolated_server, "_stop_container_server", stop)
    monkeypatch.setattr(isolated_server, "reap_marker", reap, raising=False)
    monkeypatch.setattr(isolated_server.subprocess, "Popen", spawn)
    monkeypatch.setattr(isolated_server, "_read_resource_arm_server_evidence", started)
    def select(root: Path) -> _NamedTree:
        return _NamedTree()

    monkeypatch.setattr(isolated_server.e2e_source, "select", select)
    monkeypatch.setattr(isolated_server, "_source_faults", faults)
    return data_dir, reaped, isolated_server._serve_isolated(data_dir, supervised=True)


@pytest.mark.parametrize(
    "fails", ["stop-file", "source-inspection", "poll", "watcher-wait", "watch-reap"]
)
def test_teardown_reaps_the_server_and_its_watcher_when_a_step_before_the_reap_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fails: str
) -> None:
    """Mutation: reap only once the watcher stopped and the sources were read -> RED.

    Mutation: reap inside the step that asks the local client how it exited -> RED.
    Mutation: reap the server only once the watcher's reap returned -> RED.
    """
    data_dir, reaped, server = _supervised_teardown(tmp_path, monkeypatch, fails=fails)

    with pytest.raises((RuntimeError, OSError)):
        next(server)

    assert reaped == [f"{data_dir.name}.watch", data_dir.name]


def test_a_watcher_not_confirmed_gone_fails_teardown_after_the_server_is_reaped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mutation: take the watcher's exit on trust -> a live watcher passes teardown -> RED."""
    data_dir, reaped, server = _supervised_teardown(
        tmp_path, monkeypatch, watcher_gone=False
    )

    with pytest.raises(RuntimeError, match="resource watcher not confirmed gone"):
        next(server)

    assert reaped[-1] == data_dir.name


def test_a_server_that_cannot_be_started_still_has_its_watcher_reaped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mutation: start the server outside the watcher's cleanup -> the watcher outlives it -> RED."""
    data_dir, reaped, server = _supervised_teardown(tmp_path, monkeypatch)
    launches = [0]

    def spawn(argv: Sequence[str], **kwargs: object) -> _Server:
        launches[0] += 1
        if launches[0] == 2:
            raise OSError("docker is gone")
        return _Server()

    monkeypatch.setattr(isolated_server.subprocess, "Popen", spawn)

    with pytest.raises(OSError, match="docker is gone"):
        next(server)

    assert reaped == [f"{data_dir.name}.watch"]


@pytest.mark.parametrize("expired", [False, True], ids=["clean", "grace-expired"])
def test_teardown_records_each_reap_and_the_reaper_that_ran_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, expired: bool
) -> None:
    """Mutation: record only whether the marker is gone -> a lapsed grace goes unseen -> RED."""
    data_dir, reaped, server = _supervised_teardown(tmp_path, monkeypatch)
    monkeypatch.setattr(isolated_server, "_stop_container_server", _STOP)

    def no_witness(marker: str, server_log: TextIO | None) -> None:
        return None

    def reap(marker: str) -> SimpleNamespace:
        reaped.append(marker)
        return _reap_report(
            expired=expired and "." not in marker, reaper=f"sha-{len(reaped)}"
        )

    monkeypatch.setattr(isolated_server, "_record_memory_witness", no_witness)
    monkeypatch.setattr(isolated_server, "reap_marker", reap, raising=False)

    with pytest.raises(RuntimeError, match="stop after launch"):
        next(server)

    assert reaped == [f"{data_dir.name}.watch", data_dir.name]
    assert json.loads((data_dir / "teardown.json").read_text(encoding="utf-8")) == {
        "reaped": True,
        "supervisor_grace_expired": expired,
        "reaper_sha256": ["sha-1", "sha-2"],
    }


def test_a_reap_that_timed_out_stays_unknown_after_a_clean_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The timed-out reap may have drained the server past its grace with other bytes;
    the retry finds nothing left and cannot vouch for what the first one did.

    Mutation: keep only the reports that returned -> the retry certifies the reap -> RED.
    """
    data_dir, reaped, server = _supervised_teardown(tmp_path, monkeypatch)
    monkeypatch.setattr(isolated_server, "_stop_container_server", _STOP)

    def no_witness(marker: str, server_log: TextIO | None) -> None:
        return None

    def reap(marker: str) -> SimpleNamespace:
        reaped.append(marker)
        if reaped.count(marker) == 1 and "." not in marker:
            raise subprocess.TimeoutExpired(["docker"], 30)
        return _reap_report()

    monkeypatch.setattr(isolated_server, "_record_memory_witness", no_witness)
    monkeypatch.setattr(isolated_server, "reap_marker", reap, raising=False)

    with pytest.raises(RuntimeError, match="stop after launch"):
        next(server)

    assert reaped == [f"{data_dir.name}.watch", data_dir.name, data_dir.name]
    assert json.loads((data_dir / "teardown.json").read_text(encoding="utf-8")) == {
        "reaped": True,
        "supervisor_grace_expired": None,
        "reaper_sha256": [None, "reaper-sha"],
    }


def test_a_memory_witness_that_raises_does_not_skip_the_reap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mutation: take the witness outside the reap's protection -> the server outlives it -> RED."""
    monkeypatch.setattr(e2e_process_state, "_SCRATCH", tmp_path)
    reaped: list[str] = []

    def witness(marker: str, server_log: TextIO | None) -> None:
        raise RuntimeError("witness broke")

    def reap(marker: str) -> SimpleNamespace:
        reaped.append(marker)
        return _reap_report()

    monkeypatch.setattr(isolated_server, "_record_memory_witness", witness)
    monkeypatch.setattr(isolated_server, "reap_marker", reap, raising=False)

    assert _STOP("real-voice-abc") is True
    assert reaped == ["real-voice-abc"]


def test_a_resource_arm_without_a_run_id_refuses_to_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_fakes(monkeypatch)
    monkeypatch.setenv("THERAPY_E2E_RESOURCE_ARM", "quiet")
    monkeypatch.delenv(isolated_server.RUN_ID_ENV, raising=False)
    monkeypatch.setenv(isolated_server.LAUNCH_RECORD_ENV, str(tmp_path / "launches"))
    data_dir = tmp_path / "real-voice-abc"
    data_dir.mkdir()

    def spawn(args: Sequence[str], **kwargs: object) -> _Server:
        pytest.fail("no server may launch unowned")

    monkeypatch.setattr(isolated_server.subprocess, "Popen", spawn)

    with pytest.raises(AssertionError, match="run id"):
        next(isolated_server._serve_isolated(data_dir))


def _resource_reading(
    pid: int, ticks: int, wait: int, at: float, *, starttime: int | None = None
) -> dict[str, object]:
    born = pid * 10 if starttime is None else starttime
    return {
        "schema_version": 1,
        "server_id": "supervised-fault-abc",
        "observed_server_cpus": "2-3",
        "container_effective_cpus": "0-15",
        "memory_max_bytes": None,
        "pid": pid,
        "starttime": born,
        "process_cpu_ticks": ticks,
        "process_runqueue_wait_ns": wait,
        "clock_ticks_per_second": 100,
        "inspector_sha256": "inspector-sha",
        "processes": [
            {
                "pid": pid,
                "starttime": born,
                "role": "server",
                "cpu_ticks": ticks,
                "runqueue_wait_ns": wait,
                "cpus": "2-3",
            }
        ],
        "monotonic": at,
        "sample_monotonic": 1_000.0 + at,
    }


def _finish(
    data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    supervised: bool,
    started: dict[str, object] | None = None,
    finished: dict[str, object] | None = None,
    minimum_runqueue_wait_ns: int = 500,
    witnessed: bool = False,
) -> dict[str, object]:
    """Finish one loaded arm whose main process 41 was replaced by 42 in flight."""
    start = started or _resource_reading(41, ticks=10, wait=1_000, at=5.0)
    end = finished or _resource_reading(42, ticks=3, wait=50, at=40.0)

    def read(**_: object) -> dict[str, object]:
        return end

    monkeypatch.setattr(isolated_server, "_read_resource_arm_server_evidence", read)
    isolated_server._finish_resource_arm_server_evidence(  # pyright: ignore[reportPrivateUsage]
        data_dir,
        server_id=data_dir.name,
        arm_kind="loaded",
        requested_cpus="2-3",
        minimum_runqueue_wait_ns=minimum_runqueue_wait_ns,
        started=start,
        run_id="run-7",
        supervised=supervised,
        witnessed=witnessed,
    )
    return json.loads((data_dir / "resource-arm-server.json").read_text())


def _watch(data_dir: Path, *samples: tuple[float, int, int, int, int]) -> None:
    """Write the watcher's samples: (monotonic, pid, starttime, cpu ticks, runqueue wait)."""
    (data_dir / isolated_server.RESOURCE_WATCH_FILE).write_text(
        "".join(
            json.dumps(
                {
                    "monotonic": at,
                    "pid": pid,
                    "starttime": starttime,
                    "cpu_ticks": ticks,
                    "runqueue_wait_ns": wait,
                    "cpus": "2-3",
                }
            )
            + "\n"
            for at, pid, starttime, ticks, wait in samples
        ),
        encoding="utf-8",
    )


def test_a_supervised_main_replaced_in_flight_keeps_its_window_from_the_watch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first incarnation's window ends at its last watched sample, on the container clock.

    Mutation: keep refusing any pid change -> no evidence for a supervised fault -> RED.
    """
    data_dir = tmp_path / "supervised-fault-abc"
    data_dir.mkdir()
    _watch(data_dir, (6.0, 41, 410, 12, 1_200), (25.0, 41, 410, 60, 9_000), (39.0, 42, 420, 3, 50))

    evidence = _finish(data_dir, monkeypatch, supervised=True)

    assert evidence["pid"] == 41
    assert (evidence["starttime"], evidence["end_pid"], evidence["end_starttime"]) == (
        410,
        42,
        420,
    )
    assert evidence["process_cpu_ticks_end"] == 60
    assert evidence["process_cpu_ticks_delta"] == 50
    assert evidence["process_runqueue_wait_ns_delta"] == 8_000
    assert evidence["observation_seconds"] == 20.0
    assert evidence["in_flight_confirmed"] is True
    assert evidence["run_id"] == "run-7"
    assert evidence["supervised"] is True
    assert "monotonic" not in evidence


def test_a_replaced_main_owes_the_threshold_over_its_window_too(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The harness waited the first incarnation ready, so the test ran on it under load.

    Mutation: exempt a replaced main from the threshold -> no assertion -> RED.
    """
    data_dir = tmp_path / "supervised-fault-abc"
    data_dir.mkdir()
    _watch(data_dir, (6.0, 41, 410, 12, 1_200))

    with pytest.raises(AssertionError, match="in-flight runqueue pressure"):
        _finish(data_dir, monkeypatch, supervised=True)

    evidence = json.loads((data_dir / "resource-arm-server.json").read_text())
    assert evidence["in_flight_confirmed"] is False


def test_a_replaced_mains_window_ends_on_its_own_birth_not_on_its_pid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R8's case: A (41, 100) is replaced by B, which reuses pid 41 (41, 200), then by C (42, 300).

    Mutation: look the window's end up by pid alone -> B's closing sample ends
    A's window, and the 2,100,000 ns B accrued pass as A's -> no assertion -> RED.
    """
    data_dir = tmp_path / "supervised-fault-abc"
    data_dir.mkdir()
    _watch(
        data_dir,
        (6.0, 41, 100, 11, 200_000),
        (20.0, 41, 200, 60, 2_200_000),
        (39.0, 42, 300, 3, 50),
    )

    with pytest.raises(AssertionError, match="in-flight runqueue pressure"):
        _finish(
            data_dir,
            monkeypatch,
            supervised=True,
            started=_resource_reading(41, ticks=10, wait=100_000, at=5.0, starttime=100),
            finished=_resource_reading(42, ticks=3, wait=50, at=40.0, starttime=300),
            minimum_runqueue_wait_ns=1_000_000,
        )

    evidence = json.loads((data_dir / "resource-arm-server.json").read_text())
    assert evidence["process_cpu_ticks_end"] == 11
    assert evidence["process_runqueue_wait_ns_end"] == 200_000


def test_a_main_replaced_under_its_own_pid_is_still_a_replacement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mutation: detect a replacement by pid -> the new process's counters end A's window -> RED."""
    data_dir = tmp_path / "supervised-fault-abc"
    data_dir.mkdir()
    _watch(data_dir, (6.0, 41, 100, 12, 1_200), (25.0, 41, 100, 60, 9_000), (39.0, 41, 200, 3, 50))

    evidence = _finish(
        data_dir,
        monkeypatch,
        supervised=True,
        started=_resource_reading(41, ticks=10, wait=1_000, at=5.0, starttime=100),
        finished=_resource_reading(41, ticks=90, wait=50, at=40.0, starttime=200),
    )

    assert evidence["process_cpu_ticks_end"] == 60
    assert (evidence["end_pid"], evidence["end_starttime"]) == (41, 200)


def test_the_record_names_the_helper_witness_and_inspector_bytes_that_ran(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Provenance is the files this process loaded and the container ran, not the checkout's.

    Mutation: hash the repository's paths -> an override's bytes go unrecorded -> RED.
    Mutation: name only the finishing inspector -> the starting one goes unrecorded -> RED.
    Mutation: hash the harness's witness, not the copy the server imported -> RED.
    """
    data_dir = tmp_path / "supervised-fault-abc"
    data_dir.mkdir()
    _watch(data_dir, (6.0, 41, 410, 12, 1_200), (25.0, 41, 410, 60, 9_000))
    finished = _resource_reading(41, ticks=90, wait=9_500, at=40.0)
    finished["inspector_sha256"] = "the inspector the container ran"

    def sha256(path: str | Path) -> str:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()

    installed = data_dir / e2e_source.WITNESS / "sitecustomize.py"
    installed.parent.mkdir()
    installed.write_text("# the copy the server imported\n", encoding="utf-8")

    witnessed = _finish(
        data_dir, monkeypatch, supervised=True, finished=finished, witnessed=True
    )
    assert witnessed["loaded_sha256"] == {
        "isolated_server": sha256(isolated_server.__file__),
        "e2e_source_witness": sha256(installed),
        "marker_processes": "the inspector the container ran",
        "marker_processes_start": "inspector-sha",
    }
    assert "inspector_sha256" not in witnessed
    unwitnessed = _finish(data_dir, monkeypatch, supervised=True, finished=finished)
    assert cast(dict[str, object], unwitnessed["loaded_sha256"])["e2e_source_witness"] is None


def test_a_bare_server_replaced_in_flight_is_still_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "real-voice-abc"
    data_dir.mkdir()

    with pytest.raises(AssertionError, match="changed in flight"):
        _finish(data_dir, monkeypatch, supervised=False)
    with pytest.raises(AssertionError, match="changed in flight"):
        _finish(
            data_dir,
            monkeypatch,
            supervised=False,
            finished=_resource_reading(41, ticks=90, wait=9_500, at=40.0, starttime=999),
        )

    assert not (data_dir / "resource-arm-server.json").exists()
