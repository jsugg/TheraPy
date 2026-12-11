"""Run isolated, health-checked E2E servers inside the app container.
Host-side launch, readiness, resource evidence, and teardown helpers live here
so fixtures and unit tests share one module without importing a pytest conftest.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import shutil
import socket
import sqlite3
import subprocess
import sys
import time
from collections.abc import Buffer, Generator, Iterable, Iterator, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass, field
from http.client import HTTPException, HTTPResponse
from pathlib import Path
from typing import BinaryIO, NoReturn, Protocol, TextIO, cast

from tests.fixtures.resource_arm import settings as resource_arm_settings
from tests.scripts.e2e_gate_profile import GATE_RUNTIME_ENV
from tests.scripts.e2e_process_state import (
    PHASE_DEADLINE_S,
    Reaped,
    publish_deadline,
    reap_marker,
    register_server,
    stage_helper,
)
from tests.utils import container_files, e2e_source
from tests.utils.gate_void import VOID_SOURCE_MARKER, declare_void
from tests.utils.marker_processes import role_deltas
from tests.utils.proc_evidence import parse_cpu_list, validate_server_evidence
from therapy.observability.loop_heartbeat import MAX_WORKER_LOOPS
from therapy.server import E2E_WITNESS_HEADER

__all__ = [
    "GATE_RUNTIME_ENV",
    "KEEP_ARTIFACTS_ENV",
    "MEMORY_WITNESS_NAME",
    "_SCRATCH_ROOT",
    "_StartupLog",
    "_ProbeReply",
    "_manifest_hashes",
    "_probe_http",
    "_serve_isolated",
    "artifact_reports",
    "memory_witnesses",
    "note_test_report",
    "read_container_memory",
]

#: The published port range compose reserves for isolated E2E servers.
#:
#: An ephemeral port would be free on the host and unreachable from it: the
#: server runs in the container and only a published port crosses that
#: boundary. The range is fixed in `compose.yaml`, so it is fixed here too, and
#: the two must be changed together.
_SERVER_PORTS = range(8100, 8121)

#: Scratch root shared with the container, which mounts it at `/e2e-tmp`.
#:
#: Not `tmp_path_factory`: pytest's temp dirs live outside the repo and the
#: container cannot see them, and these directories are read from *both* sides
#: — the server writes `server.log` and the journal, the tests read them.
_SCRATCH_ROOT = Path(__file__).resolve().parents[2] / ".e2e-tmp"
_SCRATCH_MOUNT = "/e2e-tmp"
_CONTAINER_EMBEDDINGS_CACHE = "/root/.cache/therapy/embeddings"

#: The owned launcher: logging/OTel bootstrap BEFORE the app imports; uvicorn
#: host/port come from env.
_SERVER_COMMAND = ("uv", "run", "--no-sync", "python", "-m", "therapy.server")

# The original 120 s startup allowance now bounds a single unobserved phase.
_BOOT_NO_PROGRESS_S = 120.0
# Poll phase/probe results at the existing half-second observation cadence.
_BOOT_POLL_S = 0.5
# Retain the existing socket timeout for one /health probe.
_HEALTH_PROBE_S = 3.0
# Allow one listener/port-forward poll interval plus one complete HTTP probe.
_HTTP_HANDOFF_S = _BOOT_POLL_S + _HEALTH_PROBE_S
_BOOT_PHASES = (
    "docker exec",
    "bootstrap",
    "app imports",
    "lifespan",
    "listener bind",
    "HTTP listening",
)
# One buffered I/O block per log turn; milestone records fit in a single block.
_LOG_BLOCK = io.DEFAULT_BUFFER_SIZE
# Reserve one KiB of probe wire data per maximum worker slot, including headers.
_PROBE_WIRE_BYTES = MAX_WORKER_LOOPS * 1024

# Reuse the former 300 s warm wait only for phases with no product-owned deadline.
_WARM_UNOBSERVED_S = 300.0
# Retain the existing socket timeout for one /ready response.
_READY_PROBE_S = 5.0
# Each phase can take one poll interval and one full /ready probe to observe.
_WARM_OBSERVATION_S = _BOOT_POLL_S + _READY_PROBE_S
_WARM_FIELDS = ("models", "workers", "voice", "inference")

#: The image's own `CMD` (`Dockerfile`): the PID-1 supervisor, which starts the
#: server with its shipped default command.
_SUPERVISOR_COMMAND = ("uv", "run", "--frozen", "python", "scripts/watchdog.py")

#: The marked-process inspector, run by the container's interpreter from this
#: checkout's bytes staged under the scratch root, not from whichever tree the
#: container mounted at `/app/tests`.
_INSPECTOR = Path(__file__).with_name("marker_processes.py")


def _marker_processes() -> list[str]:
    return ["/app/.venv/bin/python", "-I", stage_helper(_INSPECTOR)]


#: Handed down by `tests/scripts/loaded_arm.py` to every server one iteration
#: starts: the iteration's identity, and the file each launch is appended to.
#: The arm judges and cleans only the servers that record lists.
RUN_ID_ENV = "THERAPY_E2E_RUN_ID"
LAUNCH_RECORD_ENV = "THERAPY_E2E_LAUNCH_RECORD"
#: A supervised resource-arm server's in-container watcher: its samples of each
#: main-process incarnation, and the file that tells it to stop.
RESOURCE_WATCH_FILE = "resource-watch.jsonl"
RESOURCE_WATCH_STOP_FILE = "resource-watch.stop"

#: Written into each server's data dir at teardown: what its processes held (H8).
MEMORY_WITNESS_NAME = "memory-witness.json"
#: A resource-arm server's teardown: whether its reaps confirmed it gone, whether
#: a supervisor outlived its grace, and which reaper bytes ran.
TEARDOWN_FILE = "teardown.json"
#: Each reap of a server's markers this teardown ran, by the server's marker.
_teardown_reaps: dict[str, list[Reaped]] = {}

#: Ports handed out in this process, so two live servers never collide.
_taken_ports: set[int] = set()

#: Every memory witness this process recorded, for its shard's record.
_memory_witnesses: list[dict[str, object]] = []

#: Set to "1" to leave every server's data dir exactly as it was left (RCA).
KEEP_ARTIFACTS_ENV = "THERAPY_E2E_KEEP_ARTIFACTS"
#: What a server whose every test passed drops: its stores and its audio. All
#: else stays, unknown files included: `server.log`, capture reports and
#: probes, py-spy and stall output, the memory witness, which the notes cite.
_BULK_SUFFIXES = (
    ".db",
    ".db-wal",
    ".db-shm",
    ".db-journal",
    ".sqlite3",
    ".sqlite3-wal",
    ".sqlite3-shm",
    ".sqlite3-journal",
    ".wav",
    ".webm",
    ".ogg",
    ".opus",
)


@dataclass
class _ServerUses:
    """The tests credited to one live server, from their phase reports."""

    started: int = 0
    passed: int = 0
    failed: bool = False

    @property
    def all_passed(self) -> bool:
        return not self.failed and 0 < self.started == self.passed


class _PhaseReport(Protocol):
    """The part of a `pytest.TestReport` that says how one phase of a test went."""

    @property
    def when(self) -> str | None: ...

    @property
    def passed(self) -> bool: ...

    @property
    def failed(self) -> bool: ...


#: Live servers by base URL: a test's fixture values name the servers it used.
_server_uses: dict[str, _ServerUses] = {}
#: One `E2E artifacts:` line per server this process tore down.
_artifact_reports: list[str] = []


def note_test_report(fixture_values: Iterable[object], report: _PhaseReport) -> None:
    """Credit one test phase to every live server among the test's fixture values.

    Called from the e2e conftest's `pytest_runtest_makereport` with
    `item.funcargs`, which holds the base URL of every server in the test's
    fixture closure. A server serves many tests when session-scoped, so it is
    trimmed only if each one it started also passed; an xfail counts as a red.
    """
    uses = {
        id(use): use
        for value in fixture_values
        if isinstance(value, str) and (use := _server_uses.get(value)) is not None
    }
    red = report.failed or hasattr(report, "wasxfail")
    for use in uses.values():
        if red:
            use.failed = True
        elif report.passed and report.when == "setup":
            use.started += 1
        elif report.passed and report.when == "call":
            use.passed += 1


def artifact_reports() -> list[str]:
    """The `E2E artifacts:` line of every server this process has torn down."""
    return list(_artifact_reports)


def _free_port() -> int:
    """Take a port from the published range that no server is answering on.

    Binding to probe — what the ephemeral version did — cannot work here.
    Publishing a range makes Docker listen on *every* port in it immediately, so
    all twenty-one are unbindable from the host whether or not a server is
    behind them. The question worth asking is therefore not "can I bind this?"
    but "is a server already there?", which `/health` answers directly: a live
    one replies 200, and an empty published port refuses the connection once
    Docker finds nothing to forward to.

    Exhausting the range is a harness error worth naming. Silently falling back
    to an ephemeral port would start a server the browser could never load.
    """
    for port in _SERVER_PORTS:
        if port in _taken_ports:
            continue
        try:
            reply = _probe_http(f"http://127.0.0.1:{port}", "/health", 1, body=False)
            if reply.status == 200:
                continue
        except (OSError, HTTPException, ValueError):
            pass
        _taken_ports.add(port)
        return port
    raise RuntimeError(
        f"no free port in the published E2E range {_SERVER_PORTS.start}-"
        f"{_SERVER_PORTS.stop - 1}; widen it in compose.yaml and _SERVER_PORTS"
    )


def _in_container(host_path: Path) -> str:
    """Where the container sees a path that the host knows by another name."""
    return f"{_SCRATCH_MOUNT}/{host_path.relative_to(_SCRATCH_ROOT)}"


def _container_launch(
    env: Mapping[str, str], command: Sequence[str]
) -> tuple[list[str], dict[str, str]]:
    """The `docker compose exec` argv, and the host env it runs in, for `env` exactly.

    `exec` starts from the container's environment, which the shard runner sets
    to `GATE_RUNTIME_ENV` for `:8000`. A gate key `env` does not set is passed
    bare, which Docker reads as "unset". Compose first fills a bare key from its
    own environment, so those keys are dropped from that; it also reads the
    project `.env`, which is the shipped profile's source, never the gate's.
    """
    unset = sorted(GATE_RUNTIME_ENV.keys() - env.keys())
    argv = [
        "docker",
        "compose",
        "exec",
        "-T",
        *(flag for key, value in env.items() for flag in ("-e", f"{key}={value}")),
        *(flag for key in unset for flag in ("-e", key)),
        "therapy",
        *command,
    ]
    host_env = {key: value for key, value in os.environ.items() if key not in unset}
    return argv, host_env


def _manifest_hashes(root: Path) -> list[str]:
    """Hash regular host files in a killable process, never in the waiter."""
    script = """
import hashlib, os, stat, sys
from pathlib import Path

for name in ('pyproject.toml', 'uv.lock'):
    path = Path(sys.argv[1]) / name
    if not stat.S_ISREG(path.lstat().st_mode):
        sys.exit(f'not a regular manifest: {name}')
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW), 'rb') as file:
        if not stat.S_ISREG(os.fstat(file.fileno()).st_mode):
            sys.exit(f'not a regular manifest: {name}')
        print(f"{hashlib.file_digest(file, 'sha256').hexdigest()}  {name}")
"""
    try:
        result = subprocess.run(
            [sys.executable, "-I", "-c", script, str(root)],
            capture_output=True,
            text=True,
            check=False,
            timeout=_BOOT_NO_PROGRESS_S,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            "host manifest hashing exceeded the image verification budget"
        ) from exc
    if result.returncode != 0:
        raise RuntimeError(f"could not hash host manifests: {result.stderr.strip()}")
    hashes = result.stdout.splitlines()
    if len(hashes) != 2:
        raise RuntimeError("host manifest hashing did not report both manifests")
    return hashes


def _check_image_environment(marker: str) -> None:
    """Require host, mounted and baked manifests to agree before a bare launch."""
    expected = _manifest_hashes(_SCRATCH_ROOT.parent)
    identity = f"{marker}-image-check"
    verifier = (
        "cat /usr/local/share/therapy-image-manifests.sha256; "
        "sha256sum pyproject.toml uv.lock; "
        "exec uv sync --locked --check --offline --no-python-downloads"
    )
    try:
        result = subprocess.run(
            [
                "docker",
                "compose",
                "exec",
                "-T",
                "-e",
                f"THERAPY_E2E_SERVER_ID={identity}",
                "therapy",
                "timeout",
                "--signal=KILL",
                f"{_BOOT_NO_PROGRESS_S:g}",
                "sh",
                "-ec",
                verifier,
            ],
            cwd=_SCRATCH_ROOT.parent,
            capture_output=True,
            text=True,
            check=False,
            timeout=_BOOT_NO_PROGRESS_S,
        )
    except subprocess.TimeoutExpired as exc:
        _stop_container_server(identity)
        raise RuntimeError(
            f"no progress in phase image verification for {_BOOT_NO_PROGRESS_S:g} s"
        ) from exc
    if (
        result.returncode != 0
        or result.stdout.splitlines()[: len(expected) * 2] != expected * 2
    ):
        detail = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(
            f"Isolated server image is stale or could not be verified (exit {result.returncode}). "
            f"Check pyproject.toml/uv.lock and rebuild the image: {detail}"
        )


def _inherited_gate_keys(argv: Sequence[str], host_env: Mapping[str, str]) -> list[str]:
    """Gate-profile keys the exec would leave to the container, or fill from the host."""
    named: dict[str, bool] = {}
    for index, flag in enumerate(argv[: argv.index("therapy")]):
        if flag == "-e":
            key, separator, _ = argv[index + 1].partition("=")
            named[key] = bool(separator)
    return sorted(
        key
        for key in GATE_RUNTIME_ENV
        if key not in named or (not named[key] and key in host_env)
    )


def _server_cpu_prefix() -> list[str]:
    """Pin an isolated server when the resource experiment requests it."""
    cpus = os.environ.get("THERAPY_E2E_SERVER_CPUS", "").strip()
    if not cpus:
        return []
    probe = subprocess.run(
        ["docker", "compose", "exec", "-T", "therapy", "which", "taskset"],
        cwd=_SCRATCH_ROOT.parent,
        check=False,
        capture_output=True,
        text=True,
        timeout=_BOOT_NO_PROGRESS_S,
    )
    assert probe.returncode == 0, (
        "THERAPY_E2E_SERVER_CPUS asks for a pinned server but taskset is not on "
        "PATH in the app container, so the arm would run unpinned and be "
        "recorded as pinned"
    )
    return ["taskset", "-c", cpus]


def _parse_cpu_list(value: str) -> set[int]:
    """Parse a taskset CPU-list value into the CPUs it names."""
    return parse_cpu_list(value)


def _inspect_marked(
    *arguments: str, timeout: float
) -> subprocess.CompletedProcess[str]:
    """Run `marker_processes.py` in the container; `arguments` name its command."""
    return subprocess.run(
        [
            "docker",
            "compose",
            "exec",
            "-T",
            "therapy",
            *_marker_processes(),
            *arguments,
        ],
        cwd=_SCRATCH_ROOT.parent,
        check=False,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def _read_resource_arm_server_evidence(
    *, server_id: str, arm_kind: str, requested_cpus: str | None
) -> dict[str, object]:
    """Read one resource arm's process, affinity, and cgroup facts.

    The server's own fields keep their single-pid contract; `processes` adds a
    CPU sample of every marked process (`marker_processes.resource_sample`), so
    the evidence can say what the pin did to inference and the workers too.
    """
    result = _inspect_marked("resource", server_id, timeout=30)
    assert result.returncode == 0, (
        "could not identify the unique loaded-arm server or read its cgroup evidence: "
        f"stdout={result.stdout!r}, stderr={result.stderr!r}"
    )
    try:
        raw_evidence: object = json.loads(result.stdout)
    except json.JSONDecodeError as error:
        raise AssertionError(
            f"loaded-arm server evidence was not JSON: {result.stdout!r}"
        ) from error
    return validate_server_evidence(
        raw_evidence,
        server_id=server_id,
        arm_kind=arm_kind,
        requested_cpus=requested_cpus,
    )


def _finish_resource_arm_server_evidence(
    data_dir: Path,
    *,
    server_id: str,
    arm_kind: str,
    requested_cpus: str | None,
    minimum_runqueue_wait_ns: int | None,
    started: dict[str, object],
    run_id: str,
    supervised: bool,
    witnessed: bool,
) -> None:
    """Persist proof of the server resources observed during one arm.

    A supervised main process may be replaced in flight; the window then ends at
    the first incarnation's last watched sample, and the arm judges every
    incarnation from the watch itself. A process is its (pid, start time): a
    pid the kernel reused is a replacement too.
    """
    finished = _read_resource_arm_server_evidence(
        server_id=server_id,
        arm_kind=arm_kind,
        requested_cpus=requested_cpus,
    )
    ended = finished
    observation_seconds = cast("float", finished["sample_monotonic"]) - cast(
        "float", started["sample_monotonic"]
    )
    first = (started["pid"], started["starttime"])
    if (finished["pid"], finished["starttime"]) != first:
        assert supervised, "the loaded-arm server changed in flight"
        last = _last_watched(data_dir / RESOURCE_WATCH_FILE, first)
        assert last is not None, "the replaced loaded-arm server was never watched"
        ended = {
            "process_cpu_ticks": last["cpu_ticks"],
            "process_runqueue_wait_ns": last["runqueue_wait_ns"],
        }
        observation_seconds = cast("float", last["monotonic"]) - cast(
            "float", started["monotonic"]
        )
    assert finished["observed_server_cpus"] == started["observed_server_cpus"]
    assert finished["container_effective_cpus"] == started["container_effective_cpus"]
    assert finished["memory_max_bytes"] == started["memory_max_bytes"]
    assert finished["clock_ticks_per_second"] == started["clock_ticks_per_second"]
    cpu_ticks = cast("int", ended["process_cpu_ticks"]) - cast(
        "int", started["process_cpu_ticks"]
    )
    runqueue_wait_ns = cast("int", ended["process_runqueue_wait_ns"]) - cast(
        "int", started["process_runqueue_wait_ns"]
    )
    assert cpu_ticks > 0, "the resource-arm server did no observable CPU work"
    assert runqueue_wait_ns >= 0, "the server's runqueue clock moved backwards"
    assert observation_seconds > 0, (
        "the resource-arm observation window did not advance"
    )
    clock_ticks = cast("int", started["clock_ticks_per_second"])
    process_cpu_seconds = cpu_ticks / clock_ticks
    observed_cpus = cast("str", finished["observed_server_cpus"])
    cpu_capacity = len(_parse_cpu_list(observed_cpus))
    in_flight_confirmed = (
        arm_kind == "loaded"
        and minimum_runqueue_wait_ns is not None
        and runqueue_wait_ns >= minimum_runqueue_wait_ns
    )
    try:
        roles = role_deltas(started["processes"], finished["processes"])
    except ValueError as error:
        raise AssertionError(
            f"marked-process evidence was malformed: {error}"
        ) from error
    evidence: dict[str, object] = {
        key: value
        for key, value in finished.items()
        if key
        not in {
            "sample_monotonic",
            "monotonic",
            "process_cpu_ticks",
            "process_runqueue_wait_ns",
            "processes",
            "pid",
            "starttime",
            "inspector_sha256",
        }
    }
    evidence |= {
        "pid": started["pid"],
        "starttime": started["starttime"],
        "end_pid": finished["pid"],
        "end_starttime": finished["starttime"],
        # The bytes that ran, not the checkout's: the arm compares the two.
        "loaded_sha256": {
            "isolated_server": _file_sha256(__file__),
            # The copy the server's processes imported, not the harness's.
            "e2e_source_witness": (
                _file_sha256(str(data_dir / e2e_source.WITNESS / "sitecustomize.py"))
                if witnessed
                else None
            ),
            "marker_processes": finished["inspector_sha256"],
            "marker_processes_start": started["inspector_sha256"],
        },
        "arm_kind": arm_kind,
        "requested_server_cpus": requested_cpus,
        "process_cpu_ticks_start": started["process_cpu_ticks"],
        "process_cpu_ticks_end": ended["process_cpu_ticks"],
        "process_cpu_ticks_delta": cpu_ticks,
        "process_cpu_seconds": round(process_cpu_seconds, 6),
        "process_runqueue_wait_ns_start": started["process_runqueue_wait_ns"],
        "process_runqueue_wait_ns_end": ended["process_runqueue_wait_ns"],
        "process_runqueue_wait_ns_delta": runqueue_wait_ns,
        "minimum_runqueue_wait_ns": minimum_runqueue_wait_ns,
        "observation_seconds": round(observation_seconds, 6),
        "mean_pinned_cpu_capacity_fraction": round(
            process_cpu_seconds / (observation_seconds * cpu_capacity), 6
        ),
        "in_flight_confirmed": in_flight_confirmed,
        # Per role over every marked pid (M2): the pin is inherited, so after C2
        # the starved loop is a worker's, not main's. The witness above stays
        # main's until the arm is re-calibrated against these.
        "roles": roles,
        "run_id": run_id,
        "supervised": supervised,
    }
    evidence_path = data_dir / "resource-arm-server.json"
    temporary_path = evidence_path.with_suffix(".json.tmp")
    temporary_path.write_text(
        json.dumps(evidence, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(evidence_path)
    # A replaced first incarnation got ready before the test used it, so its
    # window owes the threshold too; the arm judges every later one from the watch.
    if arm_kind == "loaded":
        assert in_flight_confirmed, (
            "the pinned server did not accumulate the predeclared in-flight "
            "runqueue pressure: "
            f"observed={runqueue_wait_ns}, required={minimum_runqueue_wait_ns}"
        )


def _file_sha256(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _last_watched(
    watch_path: Path, identity: tuple[object, object]
) -> dict[str, object] | None:
    """The watcher's last sample of the process (pid, start time), or None if it never saw it."""
    last: dict[str, object] | None = None
    try:
        lines = watch_path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return None
    for line in lines:
        try:
            sample = json.loads(line)
        except json.JSONDecodeError:
            continue  # the watcher may be mid-line
        if not isinstance(sample, dict):
            continue
        sample = cast("dict[str, object]", sample)
        if (sample.get("pid"), sample.get("starttime")) == identity:
            last = sample
    return last


def _record_launch(data_dir: Path, *, supervised: bool) -> str:
    """Append this server to the resource arm's launch record; return the run id."""
    run_id = os.environ.get(RUN_ID_ENV)
    record = os.environ.get(LAUNCH_RECORD_ENV)
    unowned = "or it cannot tell them from another run's"
    assert run_id, f"a resource arm must hand its servers a run id ({RUN_ID_ENV}), {unowned}"
    assert record, (
        f"a resource arm's run id needs a launch record ({LAUNCH_RECORD_ENV}), {unowned}"
    )
    launch = {
        "run_id": run_id,
        "server_id": data_dir.name,
        "data_dir": str(data_dir.resolve()),
        "supervised": supervised,
    }
    with Path(record).open("a", encoding="utf-8") as launches:
        launches.write(json.dumps(launch, sort_keys=True) + "\n")
    return run_id


def _start_resource_watch(
    data_dir: Path, marker: str, log: TextIO
) -> subprocess.Popen[bytes]:
    """Sample every main-process incarnation of a supervised server from inside the container."""
    (data_dir / RESOURCE_WATCH_STOP_FILE).unlink(missing_ok=True)
    return subprocess.Popen(
        [
            "docker",
            "compose",
            "exec",
            "-T",
            # Its own marker: no exact match on the server's can count or reap it.
            "-e",
            f"THERAPY_E2E_SERVER_ID={marker}.watch",
            "therapy",
            *_marker_processes(),
            "watch",
            marker,
            _in_container(data_dir / RESOURCE_WATCH_FILE),
            _in_container(data_dir / RESOURCE_WATCH_STOP_FILE),
        ],
        cwd=_SCRATCH_ROOT.parent,
        stdout=subprocess.DEVNULL,
        stderr=log,
    )


def _reaped(marker: str) -> bool:
    """Reap one marker in the container and keep its report for the server's teardown record.

    A reap that raised may have drained the server unseen; its unknown stays
    in the record whatever a retry reports.
    """
    reaps = _teardown_reaps.setdefault(marker.removesuffix(".watch"), [])
    try:
        report = reap_marker(marker)
    except BaseException:
        reaps.append(Reaped(False, None, None))
        raise
    reaps.append(report)
    return report.gone


def _ask_watch_to_stop(data_dir: Path, watcher: subprocess.Popen[bytes]) -> None:
    """Tell the watcher to stop and wait for its local client; the container is not asked."""
    try:
        (data_dir / RESOURCE_WATCH_STOP_FILE).touch()
    finally:
        try:
            watcher.wait(timeout=10)
        except subprocess.TimeoutExpired:
            watcher.kill()


def _watch_gone(marker: str) -> bool:
    return any(_reaped(f"{marker}.watch") for _ in range(2))


def _stop_resource_watch(
    data_dir: Path, watcher: subprocess.Popen[bytes], marker: str
) -> None:
    """Stop the watcher and confirm it gone inside the container, or raise."""
    try:
        _ask_watch_to_stop(data_dir, watcher)
    finally:
        if not _watch_gone(marker):
            raise RuntimeError(f"resource watcher not confirmed gone: {marker}.watch")


def _write_teardown(data_dir: Path, marker: str, *, gone: bool) -> None:
    reaps = _teardown_reaps.pop(marker, [])
    record = {
        "reaped": gone,
        "supervisor_grace_expired": True
        if any(r.supervisor_grace_expired for r in reaps)
        else None
        if any(r.supervisor_grace_expired is None for r in reaps)
        else False,
        # A reaper that did not report its bytes stays a null the arm refuses.
        "reaper_sha256": sorted({r.reaper_sha256 for r in reaps}, key=str),
    }
    path = data_dir / TEARDOWN_FILE
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(record, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _serve_isolated(
    data_dir: Path,
    *,
    test_mode: bool = True,
    wait_for_voice_gateway: bool = False,
    wait_for_warm_models: bool = False,
    log_path: Path | None = None,
    held_turn_dump_dir: Path | None = None,
    disable_held_turn_dump: bool = False,
    supervised: bool = False,
    observe_guest_stalls: bool = False,
    extra_env: Mapping[str, str] | None = None,
    worker_startup_hook: Path | None = None,
) -> Generator[str]:
    """Run one health-checked test server over an isolated data directory.

    ``wait_for_warm_models`` waits past health for the models to be read off
    disk. The owner's server runs for days and is warm long before they speak to
    it; a lane that starts one and talks to it three seconds later is measuring
    a model loader, and the difference is not small — a sentence spoken into
    that window took sixteen seconds to come back instead of one, which failed
    this lane for something the owner would never meet.

    ``wait_for_voice_gateway`` waits for a narrower and earlier thing: the voice
    runtime existing at all, so that an offer posted immediately is answered
    rather than refused. It is separate from the models wait because that one
    reads ``checks["models"]``, which is "disabled" in test mode and returns on
    the first response — it cannot delay anything here. On a test-mode server it
    then waits for the conversation workers as well, which test mode runs from
    C2 S6 and nothing else here waits on. Neither is on by default:
    a lane that wants the cold window measures it deliberately, and the fixture
    that does gets it by not asking for either.

    ``supervised`` starts the shipped supervisor instead of the bare server:
    ``scripts/watchdog.py`` exactly as the image's ``CMD`` runs it, with its
    own default child command, probing this server's port. The supervisor and
    everything it starts inherit the marker, so teardown reaps the whole tree.
    ``extra_env`` adds variables the lane needs on top of the fixed set.
    """
    if disable_held_turn_dump and held_turn_dump_dir is not None:
        raise ValueError("disable_held_turn_dump conflicts with held_turn_dump_dir")
    if not supervised:
        _check_image_environment(data_dir.name)
    source = e2e_source.select(_SCRATCH_ROOT)
    if source is not None:
        outside_src = source.inputs_fault()
        if outside_src is not None:
            _write_source_evidence(data_dir, source, None, [outside_src])
            _declare_mis_sourced(source, data_dir.name, [outside_src])
        source.install_witness(data_dir)
    port = _free_port()
    env = {
        # The container's own env (THERAPY_LLM=ollama, OLLAMA_BASE_URL, …) is
        # inherited by `docker compose exec` already, so only the overrides are
        # named here — and naming only the overrides is what keeps the host's
        # unrelated environment out of the server entirely. The gate profile's
        # keys are the exception: `_container_launch` unsets any not named here.
        "THERAPY_DATA_DIR": _in_container(data_dir),
        # Immutable weights belong to Compose's model-cache volume; `.e2e-tmp`
        # is reserved for host-readable per-run evidence.
        "THERAPY_EMBEDDINGS_CACHE_DIR": _CONTAINER_EMBEDDINGS_CACHE,
        # The browser is a host process now, so it can only reach the relay
        # through coturn's published 3478. The compose service name `turn`
        # resolves inside the container and nowhere else: handed that, the
        # browser would dial a host nothing answers, gather no relay candidate,
        # and hang on "connecting…" forever. The relay matters because the
        # server's own candidates are container-internal and unreachable from
        # the host, which is the same bind the phone is in over Tailscale.
        "THERAPY_TURN_HOST": "127.0.0.1",
        "THERAPY_RESUME_WINDOW_SECS": "900",
        "THERAPY_TEST_MODE": "1",
        "THERAPY_ENVIRONMENT": "test",
        "THERAPY_CLIENT_TELEMETRY": "1",
        # Structured-event gates pair attempts by span even if Compose env drifts.
        "THERAPY_OTEL_ENABLED": "1",
        # The E2E server owns an isolated journal. A shared Phoenix dependency
        # adds no browser-path evidence and makes the suite nondeterministic.
        "THERAPY_INTERACTION_BACKEND": "journal",
        # Below the smallest segment budget this lane asserts, not at the
        # shipped 1000ms floor. Four of the connect segments are gated at 500ms
        # HARD, so at the default the one thing that would explain a breach —
        # which frame held the loop — is the one thing not recorded, and its
        # absence has been mistaken for a quiet loop. 25ms polling is the
        # resolution of the reported duration; the extra wake-ups are a test
        # server's to pay.
        "THERAPY_STALL_THRESHOLD_MS": "100",
        "THERAPY_STALL_POLL_MS": "25",
    }
    if supervised:
        env["WATCHDOG_URL"] = f"http://127.0.0.1:{port}/health"
        if observe_guest_stalls:
            from therapy.observability.stall_evidence import (
                STALL_EVIDENCE_FILE,
                STALL_EVIDENCE_PATH_ENV,
            )

            env[STALL_EVIDENCE_PATH_ENV] = _in_container(data_dir / STALL_EVIDENCE_FILE)
    if extra_env is not None:
        env |= dict(extra_env)
    if source is not None:
        env |= source.server_env(_in_container, data_dir)
    if worker_startup_hook is not None:
        startup = data_dir / "worker-startup"
        startup.mkdir(exist_ok=True)
        shutil.copyfile(worker_startup_hook, startup / worker_startup_hook.name)
        witness = ""
        if source is not None:
            witness_file = _in_container(data_dir / e2e_source.WITNESS / "sitecustomize.py")
            witness = f"from runpy import run_path\nrun_path({witness_file!r})\n"
        module = worker_startup_hook.stem
        (startup / "sitecustomize.py").write_text(
            witness + f"import {module}\n{module}.install()\n", encoding="utf-8"
        )
        env["PYTHONPATH"] = ":".join(
            path for path in (_in_container(startup), env.get("PYTHONPATH")) if path
        )
    if not test_mode:
        # Removed rather than set to "0", because the flag is read for presence
        # in places, and a lane that means to run the real pipeline must not
        # depend on which reading it happens to meet. The gate profile sets it
        # on the container, so `_container_launch` unsets what this leaves out.
        env.pop("THERAPY_TEST_MODE", None)
        assert "THERAPY_TEST_MODE" not in env, (
            "the real-pipeline server would still have started with stand-ins"
        )
    # A name only this server's processes carry, so teardown can find them from
    # outside. The scratch directory is already unique per server, so it doubles
    # as the tag rather than inventing a second identifier.
    marker = data_dir.name
    progress_path = data_dir / "startup.progress"
    # Explicit fixture ownership wins; the host env remains a diagnostic opt-in.
    dump_dir = held_turn_dump_dir
    if disable_held_turn_dump:
        env["THERAPY_DUMP_HELD_TURNS"] = ""
    elif dump_dir is None and (
        configured_dump_dir := os.environ.get("THERAPY_DUMP_HELD_TURNS")
    ):
        dump_dir = Path(configured_dump_dir).resolve()
    if dump_dir is not None:
        env["THERAPY_DUMP_HELD_TURNS"] = _in_container(dump_dir)
    env |= {
        "THERAPY_E2E_SERVER_ID": marker,
        "PYTHONUNBUFFERED": "1",
        # A server that dies inside a native extension leaves nothing behind:
        # the interpreter never regains control, so no handler runs and no
        # traceback is written, and the log simply stops mid-run. That is
        # indistinguishable from a healthy server that had nothing more to say,
        # and one of the two is a fault. This makes the crash print where it
        # happened, which is the difference between the two.
        "PYTHONFAULTHANDLER": "1",
        # Not 127.0.0.1: loopback inside the container is a different loopback
        # from the browser's, and only a port bound on all interfaces reaches
        # the host through the compose port publication.
        "THERAPY_HOST": "0.0.0.0",  # noqa: S104 - reached only via the published port
        "THERAPY_PORT": str(port),
    }
    if (wait_for_warm_models and not test_mode) or (
        test_mode and wait_for_voice_gateway
    ):
        env["THERAPY_E2E_WARM_PROGRESS"] = "1"
    env["THERAPY_E2E_PROGRESS_PATH"] = _in_container(progress_path)
    server_log_path = log_path or data_dir / "server.log"
    server_cpu_prefix = _server_cpu_prefix()
    arm_settings = resource_arm_settings(server_cpu_prefix=server_cpu_prefix)
    resource_arm = arm_settings.arm_kind
    minimum_runqueue_wait_ns = arm_settings.minimum_runqueue_wait_ns
    resource_arm_started: dict[str, object] | None = None
    run_id: str | None = None
    watcher: subprocess.Popen[bytes] | None = None
    argv, host_env = _container_launch(
        env,
        [*server_cpu_prefix, *(_SUPERVISOR_COMMAND if supervised else _SERVER_COMMAND)],
    )
    inherited = _inherited_gate_keys(argv, host_env)
    assert not inherited, (
        f"the server would start on the gate profile's {inherited}, which it does "
        "not set itself"
    )
    progress_path.write_bytes(b"")
    _teardown_reaps.pop(marker, None)
    attempt = _StartupAttempt(marker)
    with server_log_path.open("w", encoding="utf-8", buffering=1) as server_log:
        registration = register_server(data_dir)
        if resource_arm is not None:
            run_id = _record_launch(data_dir, supervised=supervised)
            if supervised:
                watcher = _start_resource_watch(data_dir, marker, server_log)
        try:
            proc = subprocess.Popen(
                argv,
                cwd=_SCRATCH_ROOT.parent,
                env=host_env,
                stdout=server_log,
                stderr=subprocess.STDOUT,
            )
        except BaseException:
            if watcher is not None:
                _stop_resource_watch(data_dir, watcher, marker)
            raise
        base_url = f"http://127.0.0.1:{port}"
        served = False
        try:
            _await_health(
                base_url,
                proc,
                progress_path=progress_path,
                attempt=attempt,
            )
            if wait_for_voice_gateway:
                _await_voice_gateway(base_url, proc, attempt=attempt)
                if test_mode:
                    _await_warm_models(
                        base_url,
                        proc,
                        progress_path=progress_path,
                        attempt=attempt,
                        worker_record=data_dir / "voice-workers.json",
                        test_mode=True,
                    )
            if wait_for_warm_models and not test_mode:
                _await_warm_models(
                    base_url,
                    proc,
                    progress_path=progress_path,
                    attempt=attempt,
                    worker_record=data_dir / "voice-workers.json",
                )
            if resource_arm is not None:
                resource_arm_started = _read_resource_arm_server_evidence(
                    server_id=marker,
                    arm_kind=resource_arm,
                    requested_cpus=(
                        server_cpu_prefix[-1] if server_cpu_prefix else None
                    ),
                )
            if source is not None:
                mis_sourced = _source_faults(
                    source, marker, data_dir, server_log, require_server=True
                )
                if mis_sourced:
                    _declare_mis_sourced(source, marker, mis_sourced)
            publish_deadline(PHASE_DEADLINE_S, f"{marker} (remaining setup)")
            _server_uses[base_url] = _ServerUses()
            served = True
            yield base_url
        finally:
            mis_sourced: list[str] = []
            # Reaping is the outermost step: nothing before it, from the
            # evidence to the local clients and the log, can skip it.
            try:
                try:
                    if resource_arm_started is not None:
                        _finish_resource_arm_server_evidence(
                            data_dir,
                            server_id=marker,
                            arm_kind=cast("str", resource_arm),
                            requested_cpus=(
                                server_cpu_prefix[-1] if server_cpu_prefix else None
                            ),
                            minimum_runqueue_wait_ns=minimum_runqueue_wait_ns,
                            started=resource_arm_started,
                            run_id=cast("str", run_id),
                            supervised=supervised,
                            witnessed=source is not None,
                        )
                finally:
                    try:
                        if watcher is not None:
                            _ask_watch_to_stop(data_dir, watcher)
                    finally:
                        # Asked before anything is stopped, because after that the
                        # answer is always "it is gone" and says nothing. A server that
                        # had already exited on its own left the test running against
                        # nothing, and every assertion made after that moment was
                        # measuring an absence the test did not cause. Recorded into the
                        # server's own log so the status sits directly beneath the
                        # output that stopped.
                        exited_on_its_own = proc.poll()
                        if exited_on_its_own is not None:
                            _harness_note(
                                server_log,
                                "the server exited before teardown, "
                                f"status={exited_on_its_own}",
                            )
                        # Read while the processes are alive; those gone left their records.
                        if source is not None:
                            mis_sourced = _source_faults(
                                source, marker, data_dir, server_log, require_server=False
                            )
            finally:
                in_flight = sys.exc_info()[0] is not None
                watch_gone = True
                try:
                    if watcher is not None:
                        watch_gone = _watch_gone(marker)
                finally:
                    reaped = _stop_container_server(marker, server_log=server_log)
                    if reaped and registration is not None:
                        registration.unlink(missing_ok=True)
                    proc.terminate()
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                    if resource_arm is not None:
                        _write_teardown(data_dir, marker, gone=reaped and watch_gone)
                    # Clean only when pytest resumed the fixture with nothing in
                    # flight: a readiness or evidence error, or a close, keeps all.
                    _settle_artifacts(
                        data_dir,
                        uses=_server_uses.pop(base_url, None),
                        clean=served and not in_flight and not mis_sourced,
                        reaped=reaped,
                        server_log=server_log,
                    )
                    if not reaped:
                        raise RuntimeError(
                            f"Isolated server not confirmed gone: {marker}"
                        )
                    if not watch_gone:
                        raise RuntimeError(
                            f"resource watcher not confirmed gone: {marker}.watch"
                        )
            if source is not None and mis_sourced and not in_flight:
                raise RuntimeError(_mis_sourced(source, marker, mis_sourced))


def _mis_sourced(
    source: e2e_source.Selection, marker: str, found: Sequence[str]
) -> str:
    return (
        f"MIS-SOURCED, not a result: {marker} was to run {source.key} "
        f"({e2e_source.SOURCE_ENV}={source.tree}) and did not: {'; '.join(found)}"
    )


def _declare_mis_sourced(
    source: e2e_source.Selection, marker: str, found: Sequence[str]
) -> NoReturn:
    declare_void(
        "source",
        f"{marker} did not run the selected source {source.key}",
        {"tree": str(source.tree), "faults": list(found)},
        pending={},
        explains={},
        record_dir=_SCRATCH_ROOT / "gate-void",
        message=f"{VOID_SOURCE_MARKER} {_mis_sourced(source, marker, found)}",
    )


def _write_source_evidence(
    data_dir: Path,
    source: e2e_source.Selection,
    inspected: Mapping[str, object] | None,
    found: Sequence[str],
) -> None:
    """Leave `source-tree.json` in the server's data dir: what was selected and seen."""
    evidence = {
        "tree": str(source.tree),
        "commit": source.commit,
        "dirty": list(source.dirty),
        "copy": _in_container(source.root / "src"),
        "tests_differ_from_harness": (
            None if source.tests_differ is None else list(source.tests_differ)
        ),
        "runtime_inputs": {
            "compared": list(e2e_source.RUNTIME_INPUTS),
            "differ_from_harness": (
                None if source.inputs_differ is None else list(source.inputs_differ)
            ),
        },
        "inspected": inspected,
        "faults": list(found),
    }
    path = data_dir / "source-tree.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(evidence, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _source_faults(
    source: e2e_source.Selection,
    marker: str,
    data_dir: Path,
    server_log: TextIO,
    *,
    require_server: bool,
) -> list[str]:
    """Why this server cannot be said to have run `source`; none when every process did.

    Writes what it saw to `source-tree.json` in the server's data dir. A server
    that cannot be inspected is a fault, never a pass.
    """
    inspected: dict[str, object] | None = _inspected_object(
        "sources", marker, _in_container(data_dir / e2e_source.IMPORTS)
    )
    found = (
        ["its processes could not be inspected"]
        if inspected is None
        else e2e_source.faults(
            _in_container(source.root / "src"), inspected, require_server=require_server
        )
    )
    _write_source_evidence(data_dir, source, inspected, found)
    live = 0 if inspected is None else len(cast("list[object]", inspected["processes"]))
    _harness_note(
        server_log,
        f"source {source.key} from {source.tree}: {live} live processes, "
        + (f"MIS-SOURCED: {'; '.join(found)}" if found else "all on it"),
    )
    return found


def _megabytes(size_bytes: int) -> str:
    return f"{size_bytes / 1e6:.2f}MB"


def _trim_bulk(data_dir: Path) -> int:
    """Delete the stores and audio under `data_dir`, and the dirs that leaves empty."""
    freed = 0
    emptied: set[Path] = set()
    for directory, _, filenames in os.walk(data_dir, topdown=False):
        here = Path(directory)
        for name in filenames:
            path = here / name
            if not name.endswith(_BULK_SUFFIXES) or path.is_symlink():
                continue
            try:
                size = path.stat().st_size
                path.unlink()
            except OSError:
                continue
            freed += size
            emptied.add(here)
        if here in emptied and here != data_dir and not any(here.iterdir()):
            here.rmdir()
            emptied.add(here.parent)
    return freed


_SQLITE_HEADER = b"SQLite format 3\x00"


def _sqlite_bytes(database: Path) -> int:
    return sum(
        path.stat().st_size
        for path in (database, Path(f"{database}-wal"), Path(f"{database}-shm"))
        if path.exists()
    )


def _fold_wals(data_dir: Path) -> tuple[int, int, list[str]]:
    """Checkpoint every store under `data_dir` that a killed server left a WAL for.

    `TRUNCATE` folds the WAL into the database and empties it; closing the last
    connection then removes the WAL and its index. Content is unchanged. Call
    only once the reap confirmed no marked process can still hold a store.
    """
    before = after = 0
    failures: list[str] = []
    for directory, _, filenames in os.walk(data_dir):
        for name in sorted(filenames):
            if not name.endswith((".db", ".sqlite3")) or f"{name}-wal" not in filenames:
                continue
            database = Path(directory, name)
            before += _sqlite_bytes(database)
            try:
                with database.open("rb") as header:
                    is_sqlite = header.read(16) == _SQLITE_HEADER
            except OSError:
                is_sqlite = False
            if not is_sqlite:
                # Opening anything else still makes SQLite drop the WAL on close.
                failures.append(f"{name}: unreadable or not SQLite, left as is")
                after += _sqlite_bytes(database)
                continue
            try:
                with closing(
                    sqlite3.connect(
                        f"{database.resolve().as_uri()}?mode=rw", uri=True, timeout=1.0
                    )
                ) as store:
                    store.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
            except sqlite3.Error as exc:
                failures.append(f"{name}: {exc}")
            after += _sqlite_bytes(database)
    return before, after, failures


def _settle_artifacts(
    data_dir: Path,
    *,
    uses: _ServerUses | None,
    clean: bool,
    reaped: bool,
    server_log: TextIO,
) -> None:
    """Trim a server whose every test passed; fold a kept one's WALs. Say which.

    Keep on failure: anything short of a clean teardown after passing tests
    keeps the whole dir. Nothing is touched before the reap confirmed every
    marked process gone, or at all with `THERAPY_E2E_KEEP_ARTIFACTS=1`. Once it
    has, a dir the container's root still owns is first made the host user's.
    """
    note = ""
    freed = 0
    try:
        if reaped:
            container_files.adopt(data_dir)
        if os.environ.get(KEEP_ARTIFACTS_ENV) == "1":
            verdict, note = "kept", f"({KEEP_ARTIFACTS_ENV}=1: untouched)"
        elif not reaped:
            verdict, note = "kept", "(server not confirmed gone: untouched)"
        elif clean and uses is not None and uses.all_passed:
            verdict, freed = "trimmed", _trim_bulk(data_dir)
        else:
            before, after, failures = _fold_wals(data_dir)
            verdict, freed = "kept", max(before - after, 0)
            note = f"sqlite={_megabytes(before)}->{_megabytes(after)}"
            if failures:
                note += f" (not folded: {'; '.join(failures)})"
    except OSError as exc:
        verdict, note = "kept", f"(settling failed: {exc})"
    line = f"E2E artifacts: {verdict} {data_dir} freed={_megabytes(freed)}"
    line = f"{line} {note}" if note else line
    _artifact_reports.append(line)
    _harness_note(server_log, line)


def _stop_container_server(marker: str, server_log: TextIO | None = None) -> bool:
    """Kill the server this fixture started, inside the container.

    Terminating the `docker compose exec` process only ends the local client;
    the server on the other side keeps running, holding its port and its loaded
    models. Nothing collects it, so every test leaks one for the container's
    lifetime -- twelve of them were found alive after a ten-iteration gate, and
    the contention showed up as negotiation budgets blowing past 500ms and run
    times swinging from 34s to 235s.

    The launcher and the Python process it starts both inherit the marker, so
    matching on the environment kills the pair without having to know either
    pid. The container reaper reads `/proc` and signals through pidfds.

    The leader goes first (`reap_marker`): a server stops its own children, in
    order, and a child killed underneath it is one its supervisor replaces.
    What the tree holds in memory is recorded just before (H8). True only when
    the reap confirmed no marked process is left.
    """
    try:
        _record_memory_witness(marker, server_log)
    except Exception as error:  # noqa: BLE001 - a diagnostic never costs the reap
        _harness_note(server_log, f"memory witness failed ({type(error).__name__})")
    # Allow one retry, for at most twice the existing reaper subprocess timeout.
    for _ in range(2):
        try:
            if _reaped(marker):
                return True
        except (OSError, subprocess.TimeoutExpired) as error:
            _harness_note(server_log, f"container reap failed ({error})")
    return False


def _harness_note(server_log: TextIO | None, note: str) -> None:
    if server_log is not None:
        try:
            server_log.write(f"HARNESS: {note}\n")
            server_log.flush()
        except (OSError, ValueError):
            # A log that cannot take the note costs the note, not the teardown.
            return


def _record_memory_witness(marker: str, server_log: TextIO | None) -> None:
    """Record Pss+SwapPss of this server's processes, by role, into its data dir.

    Taken at teardown, while every marked process is still alive, alongside the
    container's own total and cgroup counters (spec C2 §8 H8). Diagnostic and
    bounded like the reap after it: a witness that cannot be taken is noted in
    the server's log and costs nothing else.
    """
    try:
        result = _inspect_marked("memory", marker, timeout=15)
    except (OSError, subprocess.TimeoutExpired) as error:
        _harness_note(
            server_log, f"memory witness unavailable ({type(error).__name__})"
        )
        return
    try:
        decoded: object = json.loads(result.stdout) if result.returncode == 0 else None
    except json.JSONDecodeError:
        decoded = None
    if not isinstance(decoded, dict):
        _harness_note(
            server_log, f"memory witness unavailable (exit {result.returncode})"
        )
        return
    witness = cast("dict[str, object]", decoded)
    _memory_witnesses.append(witness)
    data_dir = witness.get("data_dir")
    mount = f"{_SCRATCH_MOUNT}/"
    if not isinstance(data_dir, str) or not data_dir.startswith(mount):
        return
    host_dir = _SCRATCH_ROOT / data_dir.removeprefix(mount)
    if not host_dir.is_dir():
        return
    path = host_dir / MEMORY_WITNESS_NAME
    temporary = path.with_suffix(".json.tmp")
    try:
        temporary.write_text(
            json.dumps(witness, sort_keys=True) + "\n", encoding="utf-8"
        )
        temporary.replace(path)
    except OSError as error:
        _harness_note(
            server_log, f"memory witness not written ({type(error).__name__})"
        )


def memory_witnesses() -> list[dict[str, object]]:
    """The memory witnesses this process has recorded, oldest first."""
    return list(_memory_witnesses)


def read_container_memory() -> dict[str, object] | None:
    """The container's cgroup memory counters now, or None when unreadable."""
    return _inspected_object("cgroup")


def read_marked_memory(server_id: str) -> dict[str, object] | None:
    """One server's memory now, as its teardown witness takes it; None if unreadable.

    `marker_processes.memory_sample`: Pss+SwapPss by role, the container's total
    over every process in it, and the cgroup counters (spec C2 §8 H8).
    """
    return _inspected_object("memory", server_id)


def _inspected_object(*arguments: str) -> dict[str, object] | None:
    """`marker_processes.py`'s one JSON object, or None when it could not answer."""
    try:
        result = _inspect_marked(*arguments, timeout=15)
    except (OSError, subprocess.TimeoutExpired):
        return None
    try:
        decoded: object = json.loads(result.stdout) if result.returncode == 0 else None
    except json.JSONDecodeError:
        return None
    return cast("dict[str, object]", decoded) if isinstance(decoded, dict) else None


def _server_exited_early(proc: subprocess.Popen[bytes]) -> RuntimeError:
    """Name why the server is gone, distinguishing a dead machine from a red.

    Every E2E server is a `docker compose exec` child, so a daemon that stops
    answering takes all of them with it at once and the exit code says only
    `1` or `255`. Measured 2026-08-29, an OrbStack kernel panic mid-lane
    surfaced as ordinary test failures against a product that was never asked a
    question. Probing the daemon here costs one subprocess on a path that has
    already failed, and buys the one distinction the verdict turns on.
    """
    if not _docker_daemon_is_up():
        return RuntimeError(
            f"VOID, not a failure: the Docker daemon stopped answering, so this "
            f"`docker compose exec` server died with it (code {proc.returncode}). "
            f"Draw no conclusion about the product from this run."
        )
    return RuntimeError(f"e2e server exited early (code {proc.returncode})")


def _docker_daemon_is_up(timeout: float = 10.0) -> bool:
    """Whether the Docker daemon answers at all right now."""
    try:
        probe = subprocess.run(
            ["docker", "info", "--format", "{{.ServerVersion}}"],
            capture_output=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return probe.returncode == 0


class _StartupLog:
    """Read one bounded batch of complete records, retaining fragments once."""

    def __init__(self, log: BinaryIO) -> None:
        self.log = log
        self.partial = b""
        self.discarding = False

    def read(self) -> Iterator[str]:
        chunks = self.log.read(_LOG_BLOCK).split(b"\n")
        for chunk in chunks[:-1]:
            if not self.discarding and len(self.partial) + len(chunk) <= _LOG_BLOCK:
                yield (self.partial + chunk).decode("utf-8", errors="replace")
            self.partial = b""
            self.discarding = False
        if not self.discarding:
            if len(self.partial) + len(chunks[-1]) <= _LOG_BLOCK:
                self.partial += chunks[-1]
            else:
                self.partial = b""
                self.discarding = True


@dataclass
class _StartupAttempt:
    """Bind HTTP to the first launch and translate producer timestamps once."""

    marker: str
    identity: str | None = None
    offset: float | None = None
    serving_pid: int | None = None

    def _decode(self, witness: str) -> tuple[str, float]:
        marker, identity, raw_stamp = witness.split()
        stamp = float(raw_stamp)
        if marker != self.marker or not math.isfinite(stamp) or stamp < 0:
            raise ValueError("HTTP or progress witness is not from this fixture")
        if self.identity is not None and self.identity != identity:
            raise RuntimeError(
                f"server startup attempt {self.identity} was replaced by {identity}"
            )
        return identity, stamp

    def milestones(self, log: _StartupLog) -> Iterator[tuple[str, float]]:
        for line in log.read():
            marker, identity, stamp, phase = line.split(maxsplit=3)
            identity, producer_time = self._decode(f"{marker} {identity} {stamp}")
            now = time.monotonic()
            if self.offset is None:
                # Observation gives an upper bound on the first event's host time.
                self.offset = now - producer_time
                self.identity = identity
            yield phase, min(now, self.offset + producer_time)

    def confirm(self, witness: str | None) -> None:
        if self.identity is None or witness is None:
            raise ValueError("probe has no matching startup witness")
        startup, pid_text = witness.rsplit(maxsplit=1)
        _, producer_time = self._decode(startup)
        pid = int(pid_text)
        if pid <= 0:
            raise ValueError("probe has an invalid serving PID")
        if self.serving_pid is not None and self.serving_pid != pid:
            raise RuntimeError(
                f"server startup process {self.serving_pid} was replaced by {pid}"
            )
        self.serving_pid = pid
        # The HTTP sample can only tighten the first observation's clock bound.
        measured_offset = time.monotonic() - producer_time
        self.offset = (
            min(self.offset, measured_offset)
            if self.offset is not None
            else measured_offset
        )


def _remaining_http_time(deadline: float) -> float:
    left = deadline - time.monotonic()
    if left <= 0:
        raise TimeoutError("HTTP probe deadline expired")
    return left


class _ProbeInput(io.RawIOBase):
    """Present one capped stream to the stdlib HTTP parser."""

    def __init__(self, sock: socket.socket, deadline: float) -> None:
        super().__init__()
        self.sock = sock
        self.deadline = deadline
        self.remaining = _PROBE_WIRE_BYTES

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: Buffer, /) -> int:
        data = memoryview(buffer)
        self.sock.settimeout(_remaining_http_time(self.deadline))
        received = self.sock.recv_into(data, min(len(data), self.remaining + 1))
        _remaining_http_time(self.deadline)
        self.remaining -= received
        if self.remaining < 0:
            raise ValueError("HTTP probe exceeded its wire size limit")
        return received


@dataclass(frozen=True)
class _ProbeReply:
    status: int
    body: bytes
    witness: str | None


def _probe_http(base_url: str, path: str, timeout: float, *, body: bool) -> _ProbeReply:
    """Probe the fixture's loopback port with one deadline through the body."""
    port = int(base_url.removeprefix("http://127.0.0.1:"))
    deadline = time.monotonic() + timeout
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(_remaining_http_time(deadline))
        sock.connect(("127.0.0.1", port))
        sock.settimeout(_remaining_http_time(deadline))
        sock.sendall(
            f"GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n".encode()
        )
        with closing(HTTPResponse(sock)) as response:
            response.fp.close()
            response.fp = io.BufferedReader(_ProbeInput(sock, deadline))
            response.begin()
            length = response.length
            payload = response.read(_PROBE_WIRE_BYTES + 1) if body else b""
            if body and length is not None and len(payload) != length:
                raise ValueError("HTTP probe returned an incomplete body")
            _remaining_http_time(deadline)
            return _ProbeReply(
                response.status, payload, response.getheader(E2E_WITNESS_HEADER)
            )


def _await_health(
    base_url: str,
    proc: subprocess.Popen[bytes],
    *,
    progress_path: Path,
    attempt: _StartupAttempt,
) -> None:
    """Probe at once; a response from this attempt proves that it is listening."""
    publish_deadline(
        (len(_BOOT_PHASES) - 1) * _BOOT_NO_PROGRESS_S + _HTTP_HANDOFF_S,
        f"{attempt.marker} (server boot)",
    )
    phase = 0
    deadline = time.monotonic() + _BOOT_NO_PROGRESS_S
    last_probe = "not attempted"
    with progress_path.open("rb") as log:
        startup = _StartupLog(log)
        while True:
            for name, at in attempt.milestones(startup):
                if name in _BOOT_PHASES[:-1] and at <= deadline:
                    observed = _BOOT_PHASES.index(name)
                    if observed > phase:
                        phase = observed
                        deadline = at + _BOOT_NO_PROGRESS_S
            name = _BOOT_PHASES[phase]
            if proc.poll() is not None:
                raise RuntimeError(
                    f"{_server_exited_early(proc)} at {base_url} "
                    f"(last phase {name}; last /health probe: {last_probe})"
                )
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                if name != "HTTP listening":
                    raise RuntimeError(
                        f"e2e server at {base_url}: no progress in phase {name} "
                        f"for {_BOOT_NO_PROGRESS_S:g} s (last /health probe: {last_probe})"
                    )
                raise RuntimeError(
                    f"e2e server at {base_url}: HTTP handoff exceeded {_HTTP_HANDOFF_S:g} s "
                    f"(last /health probe: {last_probe})"
                )
            try:
                reply = _probe_http(
                    base_url, "/health", min(remaining, _HEALTH_PROBE_S), body=False
                )
                attempt.confirm(reply.witness)
            except (OSError, HTTPException, ValueError) as exc:
                last_probe = f"{type(exc).__name__}: {exc}"
            else:
                last_probe = f"HTTP {reply.status}"
                if proc.poll() is not None:
                    continue
                now = time.monotonic()
                if now < deadline:
                    if reply.status == 200:
                        return
                    if name != "HTTP listening":
                        phase = len(_BOOT_PHASES) - 1
                        deadline = now + _HTTP_HANDOFF_S
            _startup_pause(deadline)


def _startup_pause(deadline: float) -> None:
    remaining = deadline - time.monotonic()
    if remaining > 0:
        time.sleep(min(_BOOT_POLL_S, remaining))


def _await_voice_gateway(
    base_url: str,
    proc: subprocess.Popen[bytes],
    *,
    attempt: _StartupAttempt,
) -> None:
    """Wait for offers to be answerable, independently of model readiness."""
    publish_deadline(_BOOT_NO_PROGRESS_S, f"{attempt.marker} (voice gateway)")
    deadline = time.monotonic() + _BOOT_NO_PROGRESS_S
    state = "unknown"
    while (remaining := deadline - time.monotonic()) > 0:
        if proc.poll() is not None:
            raise _server_exited_early(proc)
        try:
            state = _ready_checks(
                base_url, min(remaining, _READY_PROBE_S), attempt
            ).get("voice", "unknown")
        except (OSError, HTTPException, ValueError) as exc:
            state = f"{type(exc).__name__}: {exc}"
        if state == "ready" and time.monotonic() < deadline:
            return
        _startup_pause(deadline)
    raise RuntimeError(f"e2e server voice gateway never came up (last seen: {state})")


@dataclass
class _WarmTrack:
    """One ordered warm-up branch with its own no-progress clock."""

    phases: tuple[tuple[str, float], ...]
    last_progress: float
    index: int = 0
    inference_pid: str | None = None
    completed_models: set[str] = field(default_factory=set[str])

    @property
    def phase(self) -> str:
        return self.phases[self.index][0]

    @property
    def deadline(self) -> float:
        return (
            math.inf
            if self.index == len(self.phases) - 1
            else self.last_progress + self.phases[self.index][1] + _WARM_OBSERVATION_S
        )

    @property
    def total(self) -> float:
        return sum(seconds + _WARM_OBSERVATION_S for _, seconds in self.phases[:-1])

    def advance(self, name: str, now: float) -> None:
        if now > self.deadline:
            return
        for index in range(self.index + 1, len(self.phases)):
            if self.phases[index][0] == name:
                self.index = index
                self.last_progress = now
                return

    def inference_progress(
        self,
        pid: str,
        model: str,
        at: float,
    ) -> None:
        """Use the stamped completion, never the log reader's current time."""
        if (
            self.phase == "inference warm-up"
            and self.inference_pid in (None, pid)
            and model not in self.completed_models
            and at <= self.deadline
        ):
            self.inference_pid = pid
            self.completed_models.add(model)
            self.last_progress = max(self.last_progress, at)


def _log_payload(line: str) -> dict[str, object]:
    try:
        value: object = json.loads(line)
    except ValueError:
        return {}
    return cast("dict[str, object]", value) if isinstance(value, dict) else {}


@dataclass(frozen=True)
class _WarmSettings:
    reply: float
    stt: float
    worker: float
    count: int

    @classmethod
    def parse(cls, message: str) -> _WarmSettings:
        try:
            reply, stt, worker, count = message.split()
            settings = cls(float(reply), float(stt), float(worker), int(count))
        except ValueError as exc:
            raise RuntimeError("invalid isolated server warm budgets") from exc
        if not (
            all(
                math.isfinite(s) and s > 0
                for s in (settings.reply, settings.stt, settings.worker)
            )
            and 1 <= settings.count <= MAX_WORKER_LOOPS
        ):
            raise RuntimeError(
                "isolated server warm budgets and worker count are out of bounds"
            )
        return settings

    def tracks(self, at: float, *, test_mode: bool) -> tuple[_WarmTrack, _WarmTrack]:
        local = (
            ()
            if test_mode
            else (
                ("voice gateway", _WARM_UNOBSERVED_S),
                ("local prewarm setup", _WARM_UNOBSERVED_S),
                ("reply setup", _WARM_UNOBSERVED_S),
                ("reply I/O", self.reply),
                ("STT prewarm", self.stt),
                ("memory prewarm", _WARM_UNOBSERVED_S),
                ("heap freeze", _WARM_UNOBSERVED_S),
            )
        )
        inference = () if test_mode else (("inference warm-up", _WARM_UNOBSERVED_S),)
        return (
            _WarmTrack((*local, ("local models settled", 0.0)), at),
            _WarmTrack(
                (
                    *inference,
                    ("worker cleanup/spawn", _WARM_UNOBSERVED_S),
                    ("worker slots settled", 0.0),
                ),
                at,
            ),
        )


@dataclass(frozen=True)
class _SlotStart:
    pid: int
    starttime: int | None
    deadline: float


@dataclass
class _WorkerStarts:
    """Observe the product's atomic boot record without extending any slot clock."""

    path: Path
    settings: _WarmSettings
    boot_id: str | None = None
    started: dict[int, _SlotStart] = field(default_factory=dict[int, _SlotStart])
    ready: dict[tuple[int, int], float] = field(
        default_factory=dict[tuple[int, int], float]
    )
    admission_deadline: float | None = None

    def observe_line(self, phase: str, now: float) -> None:
        if phase.startswith("worker pool "):
            boot = phase.removeprefix("worker pool ")
            if self.boot_id is not None and self.boot_id != boot:
                raise RuntimeError("the worker pool was replaced during startup")
            self.boot_id = boot
        elif phase.startswith("slot ready "):
            slot, pid = map(int, phase.removeprefix("slot ready ").split())
            self.ready.setdefault((slot, pid), now)

    def observe_spawns(self, now: float) -> None:
        if self.boot_id is None:
            return
        try:
            payload = container_files.read_bytes(self.path, _PROBE_WIRE_BYTES + 1)
        except FileNotFoundError:
            return
        if len(payload) > _PROBE_WIRE_BYTES:
            raise RuntimeError("worker startup record exceeded its size limit")
        record_body = _log_payload(payload.decode("utf-8"))
        if record_body.get("boot_id") != self.boot_id:
            return
        workers = record_body.get("workers")
        if not isinstance(workers, list):
            raise RuntimeError("invalid worker startup record")
        for entry in cast(list[object], workers):
            if not isinstance(entry, dict):
                raise RuntimeError("invalid worker startup slot")
            worker = cast(dict[str, object], entry)
            slot, pid, start = (
                worker.get("index"),
                worker.get("pid"),
                worker.get("starttime"),
            )
            if not (
                type(slot) is int
                and 1 <= slot <= self.settings.count
                and type(pid) is int
                and pid > 0
                and (start is None or type(start) is int)
            ):
                raise RuntimeError("invalid worker startup identity")
            if previous := self.started.get(slot):
                if (pid, start) != (previous.pid, previous.starttime):
                    raise RuntimeError(
                        f"worker slot {slot} was replaced during startup"
                    )
            else:
                self.started[slot] = _SlotStart(
                    pid, start, now + self.settings.worker + _WARM_OBSERVATION_S
                )

    def deadlines(self) -> Iterator[tuple[float, str]]:
        finished = 0
        for slot, start in self.started.items():
            ready = self.ready.get((slot, start.pid))
            if ready is None or ready > start.deadline:
                yield start.deadline, f"worker slot {slot} (pid {start.pid})"
            else:
                finished += 1
        if finished == self.settings.count:
            # On-time worker proof earns one fresh HTTP observation, not a new slot budget.
            if self.admission_deadline is None:
                self.admission_deadline = time.monotonic() + _WARM_OBSERVATION_S
            yield self.admission_deadline, "worker admission"


def _ready_checks(
    base_url: str, timeout: float, attempt: _StartupAttempt
) -> dict[str, str]:
    """Read and validate the four warm-up states without accepting malformed data."""
    reply = _probe_http(base_url, "/ready", timeout, body=True)
    attempt.confirm(reply.witness)
    if reply.status != 200:
        raise ValueError(f"/ready returned HTTP {reply.status}")
    decoded = _log_payload(reply.body.decode("utf-8"))
    checks = decoded.get("checks")
    if not isinstance(checks, dict):
        raise ValueError("expected /ready checks")
    checked = cast("dict[str, object]", checks)
    states: dict[str, str] = {}
    for name in _WARM_FIELDS:
        if name in checked:
            value = checked[name]
            if not isinstance(value, str):
                raise ValueError(f"invalid /ready field {name}: expected a string")
            states[name] = value
    return states


def _read_warm_settings(
    startup: _StartupLog,
    proc: subprocess.Popen[bytes],
    started: float,
    attempt: _StartupAttempt,
) -> tuple[_WarmSettings, Iterator[tuple[str, float]]]:
    """Read the launcher's effective settings, without draining a moving EOF."""
    publish_deadline(_BOOT_NO_PROGRESS_S, f"{attempt.marker} (warm settings)")
    prefix = "warm budgets "
    deadline = started + _BOOT_NO_PROGRESS_S
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise _server_exited_early(proc)
        records = attempt.milestones(startup)
        for line, _ in records:
            if line.startswith(prefix):
                return _WarmSettings.parse(line[len(prefix) :]), records
        _startup_pause(deadline)
    raise RuntimeError(
        "isolated server reached health without reporting its warm budgets"
    )


def _await_warm_models(
    base_url: str,
    proc: subprocess.Popen[bytes],
    *,
    progress_path: Path,
    attempt: _StartupAttempt,
    worker_record: Path,
    test_mode: bool = False,
) -> None:
    """Observe independent local and child clocks under one immutable cap."""
    started = time.monotonic()
    with progress_path.open("rb") as log:
        startup = _StartupLog(log)
        settings, records = _read_warm_settings(startup, proc, started, attempt)
        local, child = settings.tracks(started, test_mode=test_mode)
        slots = _WorkerStarts(worker_record, settings)
        _await_warm_tracks(
            base_url,
            proc,
            startup,
            records,
            local,
            child,
            slots,
            test_mode,
            attempt,
        )


def _await_warm_tracks(
    base_url: str,
    proc: subprocess.Popen[bytes],
    startup: _StartupLog,
    records: Iterator[tuple[str, float]],
    local: _WarmTrack,
    child: _WarmTrack,
    slots: _WorkerStarts,
    test_mode: bool,
    attempt: _StartupAttempt,
) -> None:
    started = local.last_progress
    # Inference and pool preparation precede the parallel slots; local warm-up overlaps.
    hard_deadline = started + max(
        local.total,
        child.total + slots.settings.worker + _WARM_OBSERVATION_S,
    )
    if not math.isfinite(hard_deadline):
        raise RuntimeError("isolated server warm budgets overflowed the total deadline")
    publish_deadline(hard_deadline - started, f"{attempt.marker} (model warm-up)")
    phase_prefix = "warm phase "
    checks: dict[str, str] = {}
    probe = "not attempted"
    terminal_deadline: float | None = None
    while True:
        for line, at in records:
            if line.startswith(phase_prefix):
                phase = line[len(phase_prefix) :]
                local.advance(phase, at)
                slots.observe_line(phase, at)
                if slots.boot_id is not None:
                    child.advance("worker cleanup/spawn", at)
                if phase.startswith("inference model "):
                    pid, model = phase.removeprefix("inference model ").split()
                    child.inference_progress(pid, model, at)
        slots.observe_spawns(time.monotonic())
        records = attempt.milestones(startup)
        summary = (
            f"local={local.phase}, child={child.phase}; checks={checks}; /ready={probe}"
        )
        if proc.poll() is not None:
            raise RuntimeError(
                f"{_server_exited_early(proc)} during warm-up ({summary})"
            )
        expirations = [
            (hard_deadline, "total warm-up budget exhausted"),
            (local.deadline, f"no progress in phase {local.phase}"),
        ]
        if child.phase != "worker slots settled":
            if len(slots.started) < slots.settings.count:
                expirations.append(
                    (child.deadline, f"no progress in phase {child.phase}")
                )
            expirations.extend(
                (at, f"no progress in phase {name}") for at, name in slots.deadlines()
            )
        elif local.phase == "local models settled":
            if terminal_deadline is None:
                terminal_deadline = time.monotonic() + _WARM_OBSERVATION_S
            expirations.append(
                (
                    terminal_deadline,
                    "no terminal /ready observation",
                )
            )
        deadline, reason = min(expirations)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RuntimeError(f"e2e server at {base_url}: {reason} ({summary})")
        try:
            observed = _ready_checks(base_url, min(remaining, _READY_PROBE_S), attempt)
        except (OSError, HTTPException, ValueError) as exc:
            probe = f"{type(exc).__name__}: {exc}"
        else:
            now = time.monotonic()
            if proc.poll() is not None:
                continue
            if now < deadline:
                checks = observed
                probe = "answered"
                if checks.get("voice") == "ready":
                    local.advance("local prewarm setup", now)
                if checks.get("inference") == "ready":
                    child.advance("worker cleanup/spawn", now)
                workers = checks.get("workers")
                if workers == "ready":
                    child.advance("worker slots settled", now)
                if test_mode:
                    if workers == "ready":
                        return
                else:
                    models = checks.get("models")
                    if models in ("unavailable", "disabled") or (
                        models == "ready" and workers in (None, "ready")
                    ):
                        return
        _startup_pause(deadline)
