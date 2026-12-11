"""Run browser E2E tests in fresh, bounded container epochs."""

from __future__ import annotations

import argparse
import ctypes
import errno
import json
import math
import os
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Callable, Collection, Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from types import FrameType
from typing import BinaryIO, Literal, NoReturn, cast

# Siblings, imported the way `run_canonical_gate.py` does: this file runs as a
# script under `make e2e` and as `tests.scripts.run_e2e_shards` under pytest.
if __package__:
    from . import (
        compose_test_env,
        e2e_disk_guard,
        e2e_gate_profile,
        e2e_process_state,
        prune_e2e_evidence,
    )
else:
    import compose_test_env
    import e2e_disk_guard
    import e2e_gate_profile
    import e2e_process_state
    import prune_e2e_evidence

GATE_RUNTIME_ENV = e2e_gate_profile.GATE_RUNTIME_ENV

# What `tests/utils/gate_void_plugin.py` puts on a certified void's testcase, and
# pytest's exit for a session whose only failures are certified voids (spec
# ruling 2026-11-08 (3)). Spelled here because this file runs as a script,
# outside the `tests` package; `test_e2e_shards.py` pins them to `gate_void`.
GATE_VOID_PROPERTY = "gate_void"
PYTEST_VOID_EXIT = 98
PYTEST_DEADLINE_EXIT = 124
# Give pytest its existing fixture teardown budget after the active phase's hard bound.
_PYTEST_EXIT_GRACE_S = e2e_process_state.PHASE_DEADLINE_S
#: Files of forced-void controls: never in the lane, run only when named (`--node`),
#: or every gate would meet a void it forced.
CONTROL_FILES = frozenset(
    {"tests/suites/e2e/test_a_declared_void_reaches_the_shard_runner.py"}
)
#: The collection report `tests/utils/production_lanes.py` prints when this
#: variable is set, spelled here for the same reason as the marker above.
KIND_REPORT_ENV = "THERAPY_E2E_REPORT_PRODUCTION_KINDS"
KIND_REPORT_HEADER = "E2E_PRODUCTION_SERVERS"
KIND_REPORT_LINE = "E2E_PRODUCTION_SERVER"
#: Production server kinds per collected node, as `_collect` last read them.
_collected_production_kinds: dict[str, frozenset[str]] = {}
#: The shard's memory record, written by the shard's own pytest at session end
#: (`--e2e-shard-record`, see `tests/suites/e2e/conftest.py`) beside its JUnit.
SHARD_RECORD_NAME = "shard-memory.json"
#: One JSON line per measured shard, one file per runner invocation.
_SHARD_MEMORY_DIR = Path(__file__).resolve().parents[2] / ".e2e-tmp" / "shard-memory"
# Linux may timestamp writes with CLOCK_REALTIME_COARSE (clock ID 5).
_LINUX_FILE_CLOCK = 5

#: Pytest runs on the host, not in the app container.
#:
#: The browser is the reason. In the container its renderer dies on roughly 6%
#: of launches — 8 crashes in 101 runs against 0 in 101 on the host — and at
#: that rate a lane this size never completes clean. The server it drives is
#: still the containerised one, reached over the ports compose publishes, so
#: what is under test is unchanged.
_PYTEST_PREFIX = [
    sys.executable,
    "-m",
    "pytest",
    "--browser",
    "firefox",
]
#: One expression, never a second `-m`: pytest keeps the last value for a
#: repeated option rather than conjoining, so a second flag silently drops this.
_MARKER_EXPRESSION = "e2e and not t2"
#: Restart the app AND the relay between epochs. App alone leaves coturn (the
#: `turn` service) alive for the whole run; a multi-shard gate accumulates
#: per-epoch WebRTC/ICE churn onto one long-lived relay, and at ~15 epochs the
#: reload-time re-gather dials enough parallel relay candidates (x4 interfaces
#: incl TURN-over-TCP) that the browser trips a client-side socket budget
#: (coturn answers `code=508 Cannot create socket`) and a parser-blocking reload
#: never reaches `domcontentloaded`. Measured 2026-08-21 (gate 3 shard 15/20):
#: coturn was healthy (count 35/N/A pool 41), so the exhaustion is on the
#: browser side of the same relay — restarting the relay per epoch is the
#: harness-side reset that matches how the app is already restarted each shard.
_RESTART_COMMAND = ["docker", "compose", "restart", "therapy"]
#: coturn can die on SIGTERM (exit 139), and under OrbStack a container that dies
#: inside `restart` leaves its endpoint registered, so every later start of it
#: fails. The relay is therefore recreated each epoch, after that name is cleared.
_RELAY_SERVICE = "turn"
_HEALTH_URL = "http://127.0.0.1:8000/health"
_COMPOSE_FILE = Path(__file__).resolve().parents[2] / "compose.yaml"
#: `GATE_RUNTIME_ENV` (`e2e_gate_profile.py`) is what `:8000` runs while the
#: lane owns the container; this puts the shipped profile back when it exits:
#: `compose.yaml` alone, and never a build, which a full disk cannot afford.
_RESTORE_COMMAND = (
    "docker",
    "compose",
    "-f",
    str(_COMPOSE_FILE),
    "up",
    "-d",
    "--no-build",
    "therapy",
)
_PROCESS_GROUP_GRACE_SECONDS = 1.0
_PROCESS_GROUP_POLL_SECONDS = 0.05
_PROCESS_CENSUS_TIMEOUT_SECONDS = 0.5
#: Darwin's supported 64-bit ABIs use a 104-byte ``siginfo_t``.
_DARWIN_SIGINFO_BUFFER_BYTES = 128


class _ShardTermination(Exception):
    """SIGTERM received while the runner owns the runtime or a live shard session."""

    def __init__(self, signum: int) -> None:
        super().__init__(signum)
        self.signum = signum


class _PytestDeadline(Exception):
    """The parent's deadline expired while pytest was still running."""


def parse_collected_node_ids(output: str) -> list[str]:
    """Extract pytest node ids from quiet collection output."""
    return [
        line.strip()
        for line in output.splitlines()
        if line.startswith("tests/") and "::" in line
    ]


def parse_production_kinds(
    output: str, node_ids: Collection[str]
) -> dict[str, frozenset[str]]:
    """Read which production server kinds each collected node starts.

    Fails closed: a collection that printed no report, or one about a different
    set of items, raises ValueError rather than yield a plan that would put two
    production stacks in one process without saying so.
    """
    lines = output.splitlines()
    header = f"{KIND_REPORT_HEADER} items="
    counts = [line.removeprefix(header) for line in lines if line.startswith(header)]
    if counts != [str(len(node_ids))]:
        raise ValueError(
            "E2E collection did not report production server kinds for every node"
        )
    known = frozenset(node_ids)
    kinds: dict[str, frozenset[str]] = {}
    for line in lines:
        if not line.startswith(f"{KIND_REPORT_LINE} "):
            continue
        _, raw_kinds, node_id = line.split(" ", 2)
        if node_id not in known:
            raise ValueError(f"production server kind reported for {node_id!r}")
        kinds[node_id] = frozenset(raw_kinds.split(","))
    return kinds


def shard_items[T](items: Sequence[T], size: int) -> list[list[T]]:
    """Split items into ordered, non-empty groups of at most ``size``."""
    if size < 1:
        raise ValueError("shard size must be positive")
    return [list(items[index : index + size]) for index in range(0, len(items), size)]


#: Chromium capability tests each launch their own browser through a dedicated
#: fixture. This was one node per process for as long as those launches happened
#: inside the container, where the renderer died often enough that a batch of any
#: size was a coin flip. On the host it does not: 34 launches in a single process
#: completed with no renderer fault at all, which is what this bound is drawn
#: from — comfortably under what has been observed to hold, rather than at it.
#:
#: The bound is not only about crashes. Shards are the unit of server restart, so
#: a larger one also means more tests sharing a server, and batching is not free:
#: at least one node in this lane passes alone and fails in company. Raising this
#: buys wall-clock at the cost of isolation, and the two want opposite things.
#:
#: The voice nodes are the bound that bites. Five distinct `real_voice_server`
#: nodes (AC-3, AC-4, AC-8, unheard-reply, audio-fixture-restart) each passed
#: ALONE and failed when a 12-test epoch put several real WebRTC pipelines back
#: to back on one session-scoped server — measured 2026-08-20/21 across five
#: gates (recognize 6s alone -> 33s in epoch; detach-answer 22s alone -> 41s + a
#: full 60s ceiling; a reload DCL 30s; a server silence-refusal). Running at 6
#: halves the real-voice pipelines per epoch (~3-4), which is the actual variable
#: behind every one of those reds; coturn-per-epoch alone did not stop them.
_CHROMIUM_SHARD_SIZE = 6


def _lane(node_id: str) -> str:
    """Which browser lane a collected node belongs to.

    Decided by the node's own parameterisation, never by name — a name-based
    rule would put the `[firefox]` variant of a Chromium-listed test into both
    lanes, running it twice and quietly voiding the "every node exactly once"
    guarantee this runner exists to provide.
    """
    return "firefox" if "[firefox]" in node_id else "chromium"


def _build_lane_shards(
    node_ids: Sequence[str],
    size: int,
    isolated_node_ids: frozenset[str],
    production_kind: Mapping[str, str],
) -> list[list[str]]:
    """Build bounded shards for one browser lane.

    A shard is also cut wherever the server kind changes, test mode included:
    servers are session-scoped, so every kind a shard touches is alive until it
    ends, and two stacks do not fit in one container (spec C2 §8 H1).
    """
    shards: list[list[str]] = []
    ordinary: list[str] = []
    ordinary_kind: str | None = None
    for node_id in node_ids:
        if node_id in isolated_node_ids:
            if ordinary:
                shards.append(ordinary)
                ordinary, ordinary_kind = [], None
            shards.append([node_id])
            continue
        kind = production_kind.get(node_id)
        if ordinary and kind != ordinary_kind:
            shards.append(ordinary)
            ordinary = []
        ordinary.append(node_id)
        ordinary_kind = kind
        if len(ordinary) == size:
            shards.append(ordinary)
            ordinary, ordinary_kind = [], None
    if ordinary:
        shards.append(ordinary)
    return shards


def build_shards(
    node_ids: Sequence[str],
    firefox_size: int,
    isolated_node_ids: Collection[str] = (),
    *,
    production_kinds: Mapping[str, Collection[str]] | None = None,
) -> list[list[str]]:
    """Group nodes into bounded, browser-specific shards.

    Every collected node lands in exactly one shard, and no shard mixes lanes.
    Chromium runs before Firefox; each lane retains its collection order.
    Isolated nodes always occupy their own shard in their own lane. No shard
    holds two production server kinds, and a node that needs two is refused.
    """
    if firefox_size < 1:
        raise ValueError("Firefox shard size must be positive")
    canonical_node_ids = list(node_ids)
    if len(canonical_node_ids) != len(set(canonical_node_ids)):
        raise ValueError("E2E collection returned duplicate node ids")
    isolated = frozenset(isolated_node_ids)
    unknown_isolated_nodes = isolated.difference(canonical_node_ids)
    if unknown_isolated_nodes:
        raise ValueError("isolated E2E collection returned unknown node ids")
    production_kind: dict[str, str] = {}
    for node_id, kinds in (production_kinds or {}).items():
        if len(kinds) > 1:
            raise ValueError(
                f"{node_id} starts two production servers ({', '.join(sorted(kinds))});"
                " no shard can hold it within one stack"
            )
        production_kind.update((node_id, kind) for kind in kinds)
    chromium = [node for node in canonical_node_ids if _lane(node) == "chromium"]
    firefox = [node for node in canonical_node_ids if _lane(node) == "firefox"]
    return _build_lane_shards(
        chromium, _CHROMIUM_SHARD_SIZE, isolated, production_kind
    ) + _build_lane_shards(firefox, firefox_size, isolated, production_kind)


def _shard_header(index: int, total: int, shard: Sequence[str]) -> str:
    """`E2E shard N/M: K tests`, naming the production kind when the shard has one."""
    kinds = sorted(
        {
            kind
            for node_id in shard
            for kind in _collected_production_kinds.get(node_id, ())
        }
    )
    suffix = f" [{', '.join(kinds)}]" if kinds else ""
    return f"E2E shard {index}/{total}: {len(shard)} tests{suffix}"


def _collect(marker_expression: str = _MARKER_EXPRESSION) -> list[str]:
    """Collect canonical node ids matching ``marker_expression``."""
    with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
        status = _run_pytest_process(
            [*_PYTEST_PREFIX, "-m", marker_expression, "--collect-only", "-q", "tests/suites/e2e"],
            {**os.environ, KIND_REPORT_ENV: "1"},
            stdout=stdout,
            stderr=stderr,
        )
        stdout.seek(0)
        collected = stdout.read().decode(errors="replace")
        if status != 0:
            print(collected, end="")
            stderr.seek(0)
            print(stderr.read().decode(errors="replace"), end="")
    if status == PYTEST_DEADLINE_EXIT:
        raise _PytestDeadline("collection")
    if status != 0:
        raise RuntimeError("E2E test collection failed")
    node_ids = parse_collected_node_ids(collected)
    if not node_ids:
        raise RuntimeError("E2E collection returned no tests")
    _collected_production_kinds.update(parse_production_kinds(collected, node_ids))
    return node_ids


def _isolated_marker_expression() -> str:
    """Select isolated nodes from the canonical E2E collection."""
    return f"({_MARKER_EXPRESSION}) and browser_process_isolated"


def _is_isolated_shard(shard: Sequence[str], isolated_node_ids: frozenset[str]) -> bool:
    """Whether ``shard`` is the singleton created for an isolated node."""
    return len(shard) == 1 and shard[0] in isolated_node_ids


def build_shard_command(
    node_ids: Sequence[str], *, isolated: bool, junit_path: Path | None = None
) -> tuple[list[str], dict[str, str] | None]:
    """Build one pytest invocation and its isolated-shard environment."""
    environment: dict[str, str] | None = None
    if isolated:
        environment = os.environ.copy()
        debug = environment.get("DEBUG")
        if debug is None or not debug:
            environment["DEBUG"] = "pw:browser"
        elif all(channel.strip() != "pw:browser" for channel in debug.split(",")):
            environment["DEBUG"] = f"{debug},pw:browser"
    command = [
        *_PYTEST_PREFIX,
        "-m",
        _MARKER_EXPRESSION,
        "-q",
        "--durations=0",
        # A passing node's stdout carries the gate's evidence (spec r13: the computed
        # ceiling in the run output); `-q` alone discards it, and the junit record is
        # deleted with its shard, so it is printed into the run's own output. One `-r`
        # value: a later one replaces pyproject's `-ra` and its FAILED/SKIPPED summary.
        "-raP",
    ]
    if junit_path is not None:
        command.append(f"--junitxml={junit_path}")
        command.append(f"--e2e-shard-record={junit_path.with_name(SHARD_RECORD_NAME)}")
    command.extend(node_ids)
    return command, environment


def _signal_process_group(process_group_id: int, sent_signal: int) -> bool:
    """Signal the owned process group, reporting whether it still exists."""
    try:
        os.killpg(process_group_id, sent_signal)
    except ProcessLookupError:
        return False
    except OSError as exc:
        print(
            f"E2E runner warning: could not signal process group "
            f"{process_group_id}: {exc}",
            flush=True,
        )
        return False
    return True


def process_group_has_live_descendants(
    process_group_id: int, leader_pid: int
) -> bool | None:
    """Report live descendants, or ``None`` when the census is inconclusive."""
    # A loaded host can push `ps` past its census budget; a timeout is an
    # inconclusive instrument, so retry it briefly before reporting None.
    result: subprocess.CompletedProcess[str] | None = None
    for _ in range(3):
        try:
            result = subprocess.run(
                ["ps", "-axo", "pid=,pgid=,stat="],
                check=False,
                capture_output=True,
                text=True,
                timeout=_PROCESS_CENSUS_TIMEOUT_SECONDS,
            )
        except subprocess.TimeoutExpired:
            continue
        except OSError:
            return None
        break
    if result is None or result.returncode != 0:
        return None

    leader_is_zombie = False
    for line in result.stdout.splitlines():
        fields = line.split(maxsplit=2)
        if len(fields) != 3:
            return None
        try:
            process_id = int(fields[0])
            member_group_id = int(fields[1])
        except ValueError:
            return None
        if member_group_id != process_group_id:
            continue
        state = fields[2]
        if process_id == leader_pid:
            leader_is_zombie = state.startswith("Z")
        elif not state.startswith("Z"):
            return True
    return False if leader_is_zombie else None


def reap_process_group(
    process_group_id: int, *, leader_pid: int, ownership_anchored: bool, overdue: bool = False
) -> None:
    """Boundedly terminate live descendants while the leader remains waitable."""
    if (
        not ownership_anchored
        or process_group_id <= 0
        or process_group_id == os.getpgrp()
    ):
        return
    descendants = process_group_has_live_descendants(process_group_id, leader_pid)
    diagnostic_failed = overdue or descendants is None
    if descendants is False:
        return
    if descendants is None and not overdue:
        print(
            f"E2E runner warning: process group {process_group_id} census failed",
            flush=True,
        )
    if not _signal_process_group(process_group_id, signal.SIGTERM):
        return
    deadline = time.monotonic() + _PROCESS_GROUP_GRACE_SECONDS
    while time.monotonic() < deadline:
        descendants = process_group_has_live_descendants(process_group_id, leader_pid)
        if descendants is False:
            return
        if descendants is None and not diagnostic_failed:
            diagnostic_failed = True
            print(
                f"E2E runner warning: process group {process_group_id} census failed",
                flush=True,
            )
        time.sleep(_PROCESS_GROUP_POLL_SECONDS)
    _signal_process_group(process_group_id, signal.SIGKILL)


def _darwin_waitid(process_id: int, *, nonblocking: bool = False) -> bool:
    """Call Darwin's waitid, which CPython does not expose on this platform."""
    waitid = cast(
        Callable[[int, int, ctypes.c_void_p, int], int],
        ctypes.CDLL(None, use_errno=True).waitid,
    )
    siginfo = ctypes.create_string_buffer(_DARWIN_SIGINFO_BUFFER_BYTES)
    info_pointer = ctypes.cast(siginfo, ctypes.c_void_p)
    options = os.WEXITED | os.WNOWAIT | (os.WNOHANG if nonblocking else 0)
    while waitid(os.P_PID, process_id, info_pointer, options) != 0:
        error_number = ctypes.get_errno()
        if error_number != errno.EINTR:
            raise OSError(error_number, os.strerror(error_number))
    # POSIX clears si_signo (the first int on Darwin) when WNOHANG finds no exit.
    return not nonblocking or any(siginfo.raw[: ctypes.sizeof(ctypes.c_int)])


def wait_for_process_exit_without_reaping(process_id: int, state: Path | None = None) -> None:
    """Wait for a child exit while retaining its PID and process-group identity."""
    if state is None:
        if sys.platform == "darwin":
            _darwin_waitid(process_id)
        else:
            os.waitid(os.P_PID, process_id, os.WEXITED | os.WNOWAIT)
        return
    deadline = time.monotonic() + e2e_process_state.PHASE_DEADLINE_S
    phase = "pytest startup/collection"
    path = state / "deadline"
    while True:
        if sys.platform == "darwin":
            exited = _darwin_waitid(process_id, nonblocking=True)
        else:
            exited = os.waitid(
                os.P_PID, process_id, os.WEXITED | os.WNOWAIT | os.WNOHANG
            ) is not None
        if exited:
            return
        try:
            stamp, observed_phase = path.read_text(encoding="utf-8").split("\n", 1)
        except FileNotFoundError:
            pass
        else:
            observed_deadline = float(stamp)
            if math.isfinite(observed_deadline):
                deadline, phase = observed_deadline, observed_phase
        remaining = deadline + _PYTEST_EXIT_GRACE_S - time.monotonic()
        if remaining <= 0:
            raise _PytestDeadline(phase)
        time.sleep(min(remaining, _PROCESS_GROUP_POLL_SECONDS))


def _reap_detached_descendants(leader: int) -> None:
    """Stop owned Playwright descendants that escaped the fresh process group."""
    try:
        ps = subprocess.run(
            ["ps", "-axo", "pid=,ppid=,pgid="],
            capture_output=True, text=True, check=True,
            timeout=_PROCESS_CENSUS_TIMEOUT_SECONDS,
        )
        children: dict[int, list[tuple[int, int]]] = {}
        for line in ps.stdout.splitlines():
            pid, parent, group = (int(value) for value in line.split())
            children.setdefault(parent, []).append((pid, group))
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        print(f"E2E runner warning: detached descendant census failed: {exc}", flush=True)
        return
    found = [(leader, leader)]
    for pid, _ in found:
        found.extend(children.get(pid, ()))
    # A detached browser owns its group, including helpers reparented outside the tree.
    detached_groups = {pid for pid, group in found[1:] if pid == group}
    for group in detached_groups:
        _signal_process_group(group, signal.SIGKILL)
    for pid, group in reversed(found):
        if group == leader or group in detached_groups:
            continue
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except OSError as exc:
            print(f"E2E runner warning: could not stop descendant {pid}: {exc}", flush=True)


def _raise_shard_termination(signum: int, _frame: FrameType | None) -> None:
    """Route SIGTERM through owned process-group cleanup."""
    request_shard_termination(signum)


def request_shard_termination(signum: int) -> NoReturn:
    """Stop the runner after its owned shard has been cleaned up."""
    raise _ShardTermination(signum)


def _reap_process_leader(process: subprocess.Popen[bytes]) -> int:
    """Bound the final reap, retrying once after an owned-group SIGKILL."""
    try:
        return process.wait(timeout=_PROCESS_GROUP_GRACE_SECONDS)
    except subprocess.TimeoutExpired:
        _signal_process_group(process.pid, signal.SIGKILL)
        return process.wait(timeout=_PROCESS_GROUP_GRACE_SECONDS)


def _block_termination_signals(
    termination_signals: set[signal.Signals],
    pending_exception: BaseException | None,
) -> tuple[set[signal.Signals], BaseException | None]:
    """Block cancellation signals, retaining the first delivered interruption."""
    while True:
        try:
            previous_mask = cast(
                set[signal.Signals],
                signal.pthread_sigmask(signal.SIG_BLOCK, termination_signals),
            )
        except (KeyboardInterrupt, _ShardTermination) as exc:
            if pending_exception is None:
                pending_exception = exc
        else:
            return previous_mask, pending_exception


def _restore_child_signal_mask(previous_mask: set[signal.Signals]) -> None:
    """Restore the parent's preexisting signal mask before child exec."""
    signal.pthread_sigmask(signal.SIG_SETMASK, previous_mask)


def run_shard_process(
    node_ids: Sequence[str], *, isolated: bool, junit_path: Path | None = None
) -> int:
    """Run one shard in its own session and preserve pytest's exit status."""
    command, environment = build_shard_command(
        node_ids, isolated=isolated, junit_path=junit_path
    )
    return _run_pytest_process(command, environment)


def _run_pytest_process(
    command: Sequence[str],
    environment: Mapping[str, str] | None = None,
    *,
    stdout: BinaryIO | None = None,
    stderr: BinaryIO | None = None,
) -> int:
    with tempfile.TemporaryDirectory(prefix="therapy-e2e-process-") as directory:
        state = Path(directory)
        (state / "servers").mkdir()
        env = {
            **(os.environ if environment is None else environment),
            e2e_process_state.STATE_ENV: directory,
        }
        return _run_owned_pytest(
            command, compose_test_env.test_compose_environment(environment=env),
            state, stdout=stdout, stderr=stderr,
        )


def _run_owned_pytest(
    command: Sequence[str],
    environment: Mapping[str, str],
    state: Path,
    *,
    stdout: BinaryIO | None,
    stderr: BinaryIO | None,
) -> int:
    termination_signals = {signal.Signals.SIGINT, signal.Signals.SIGTERM}
    previous_mask = cast(
        set[signal.Signals],
        signal.pthread_sigmask(signal.SIG_BLOCK, termination_signals),
    )
    previous_sigterm = signal.signal(signal.SIGTERM, _raise_shard_termination)
    try:
        process = subprocess.Popen(
            command,
            env=environment,
            stdout=stdout,
            stderr=stderr,
            start_new_session=True,
            # Safe here: the runner has no live worker threads when it starts pytest.
            preexec_fn=partial(_restore_child_signal_mask, previous_mask),
        )
    except BaseException:
        signal.signal(signal.SIGTERM, previous_sigterm)
        signal.pthread_sigmask(signal.SIG_SETMASK, previous_mask)
        raise

    pending_exception: BaseException | None = None
    wait_error: BaseException | None = None
    waitid_succeeded = False
    try:
        signal.pthread_sigmask(signal.SIG_SETMASK, previous_mask)
        wait_for_process_exit_without_reaping(process.pid, state)
        waitid_succeeded = True
    except BaseException as exc:
        wait_error = exc
        pending_exception = exc

    cleanup_mask, pending_exception = _block_termination_signals(
        termination_signals, pending_exception
    )
    # Cancellation cannot reap the leader; its fresh session still anchors ownership.
    ownership_anchored = waitid_succeeded or isinstance(
        wait_error, (KeyboardInterrupt, _ShardTermination, _PytestDeadline)
    )
    timed_out = isinstance(wait_error, _PytestDeadline)
    return_code: int | None = None
    if not ownership_anchored:
        try:
            return_code = process.wait(timeout=_PROCESS_GROUP_GRACE_SECONDS)
        except subprocess.TimeoutExpired:
            ownership_anchored = True
        except BaseException as safe_check_error:
            print(
                f"E2E runner warning: shard leader state check failed: "
                f"{safe_check_error}",
                flush=True,
            )
        else:
            print(
                "E2E runner warning: shard leader was reaped after waitid failed; "
                "descendant cleanup is inconclusive",
                flush=True,
            )

    cleanup_error: BaseException | None = None
    if ownership_anchored:
        try:
            if timed_out:
                _reap_detached_descendants(process.pid)
            reap_process_group(
                process.pid,
                leader_pid=process.pid,
                ownership_anchored=True,
                overdue=timed_out,
            )
        except BaseException as exc:
            cleanup_error = exc
        try:
            return_code = _reap_process_leader(process)
        except BaseException as exc:
            if cleanup_error is None:
                cleanup_error = exc
    try:
        if timed_out:
            print(
                f"E2E runner: RED: pytest did not exit within {_PYTEST_EXIT_GRACE_S:g} s "
                f"after its own deadline; last phase: {wait_error}",
                flush=True,
            )
        if timed_out or isinstance(pending_exception, (KeyboardInterrupt, _ShardTermination)):
            _reap_registered_servers(state)
    finally:
        try:
            signal.signal(signal.SIGTERM, previous_sigterm)
        finally:
            signal.pthread_sigmask(signal.SIG_SETMASK, cleanup_mask)

    if timed_out:
        if cleanup_error is not None:
            print(f"E2E runner warning: pytest cleanup failed: {cleanup_error}", flush=True)
        return PYTEST_DEADLINE_EXIT
    if pending_exception is not None:
        raise pending_exception from cleanup_error
    if cleanup_error is not None:
        raise cleanup_error
    if return_code is None:
        raise RuntimeError("shard leader was not reaped")
    return return_code


def _reap_registered_servers(state: Path) -> None:
    """Stop only servers still registered by this pytest invocation."""
    for registration in sorted((state / "servers").iterdir()):
        try:
            reaped = e2e_process_state.reap_server(registration.name)
            data_dir = registration.read_text(encoding="utf-8")
            print(f"E2E artifacts: kept {data_dir} freed=0.00MB", flush=True)
            if not reaped:
                print(f"E2E runner warning: could not confirm teardown of {registration.name}", flush=True)
        except (OSError, subprocess.TimeoutExpired) as exc:
            print(f"E2E runner warning: could not reap {registration.name}: {exc}", flush=True)


# A shard that fails because the machine under it disappeared is VOID, not red.
# Measured 2026-08-29: the OrbStack VM kernel-panicked mid-shard, and because
# every E2E server is a `docker compose exec` child they all died at once. The
# lane reported `4 failed, 1 passed, 1 error` — three of those failures took
# 0.03-0.04s each on ERR_CONNECTION_REFUSED against a dead port, and a fourth
# fixture on a *different* server reported `exited early (code 1)`. Read as
# ordinary reds, that is six pieces of evidence about a product that was never
# asked a question. A distinct status is what keeps the two apart.
VOID_INFRASTRUCTURE_STATUS = 97
# Server timestamps and browser receipts are compared across the VM, so a gap
# between their clocks decides timing asserts on its own: measured 2026-11-06, a
# 4.45 s skew read as an AC-8b product red (`delta_ms` -2983). The carriers allow
# 0.5 s for this (`_CLOCK_SKEW_TOLERANCE_S`).
CLOCK_SKEW_CEILING_S = 0.5
_READ_CONTAINER_CLOCK = (
    "docker",
    "compose",
    "exec",
    "-T",
    "therapy",
    "python3",
    "-c",
    "import time; print(time.time())",
)
# A shard's only failures were certified voids of the re-run class (a stimulus
# that never reached the app, a precondition that never formed): re-run the lane.
VOID_STIMULUS_STATUS = 98
# The host volume fell below the evidence floor, before or between shards.
VOID_DISK_STATUS = e2e_disk_guard.VOID_DISK_STATUS
# A shard ran past the H8 memory budget (spec §8, gating from C2 S1): swap and
# reclaim were under it, so neither its passes nor its failures are evidence.
VOID_MEMORY_STATUS = 95
#: What each void class asks of the lane: re-run it, or repair its setup first.
VOID_CLASS_STATUS: Mapping[str, int] = {
    "rerun": VOID_STIMULUS_STATUS,
    "setup": VOID_MEMORY_STATUS,
}


def _junit_node_id(test_case: ET.Element, shard: Sequence[str]) -> str:
    """Recover the collected node id for one JUnit testcase."""
    name = test_case.get("name", "<unknown>")
    candidates = [node_id for node_id in shard if node_id.endswith(f"::{name}")]
    if len(candidates) == 1:
        return candidates[0]
    class_name = test_case.get("classname", "")
    for node_id in candidates:
        parts = node_id.split("::")
        module = parts[0].removesuffix(".py").replace("/", ".")
        expected_class = ".".join((module, *parts[1:-1]))
        if expected_class == class_name:
            return node_id
    module_path = class_name.replace(".", "/")
    if module_path:
        return f"{module_path}.py::{name}"
    return name


@dataclass(frozen=True)
class DeclaredVoid:
    """One node's certified void, as its shard reported it."""

    node: str
    kind: str
    void_class: str


def _void_signal(test_case: ET.Element) -> dict[str, object] | None:
    """The plugin's `gate_void` property on one testcase, decoded."""
    for element in test_case.iter():
        if element.tag.rsplit("}", 1)[-1] != "property":
            continue
        if element.get("name") != GATE_VOID_PROPERTY:
            continue
        try:
            decoded: object = json.loads(element.get("value", ""))
        except ValueError:
            return None
        return cast("dict[str, object]", decoded) if isinstance(decoded, dict) else None
    return None


def _record_of(signal: Mapping[str, object], started_at_ns: int) -> dict[str, object]:
    """The record a signal names, if this shard wrote it; empty otherwise."""
    record = signal.get("record")
    if not isinstance(record, str):
        return {}
    path = Path(record)
    try:
        if path.stat().st_mtime_ns < started_at_ns:
            return {}
        decoded: object = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return cast("dict[str, object]", decoded) if isinstance(decoded, dict) else {}


def _certified_voids(
    junit_path: Path, shard: Sequence[str], started_at_ns: int
) -> list[DeclaredVoid] | None:
    """Every failed node's certified void, or None when any failure is not one.

    A void is the plugin's certified signal on the failed testcase, naming a
    record written during this shard for the same node and kind. Message text
    never counts: a void the worker refused (N1-N5) carries no signal, so it
    stays the red it is, whatever its message says.
    """
    try:
        root = ET.parse(junit_path).getroot()
    except (ET.ParseError, OSError):
        return None
    voids: list[DeclaredVoid] = []
    for test_case in (
        element
        for element in root.iter()
        if element.tag.rsplit("}", 1)[-1] == "testcase"
    ):
        if not any(
            child.tag.rsplit("}", 1)[-1] in {"failure", "error"} for child in test_case
        ):
            continue
        node_id = _junit_node_id(test_case, shard)
        signal = _void_signal(test_case)
        if signal is None:
            return None
        kind, void_class = signal.get("kind"), signal.get("class")
        record = _record_of(signal, started_at_ns)
        if (
            signal.get("node") != node_id
            or not isinstance(kind, str)
            or not isinstance(void_class, str)
            or void_class not in VOID_CLASS_STATUS
            or record.get("node") != node_id
            or record.get("kind") != kind
        ):
            return None
        voids.append(DeclaredVoid(node_id, kind, void_class))
    return voids or None


def _void_status(voids: Collection[DeclaredVoid]) -> int:
    """A setup void asks for repair before any re-run, so it outranks one."""
    if any(void.void_class == "setup" for void in voids):
        return VOID_CLASS_STATUS["setup"]
    return VOID_CLASS_STATUS["rerun"]


def _report_voids(index: int, total: int, voids: Sequence[DeclaredVoid]) -> None:
    stimulus = [void.node for void in voids if void.kind == "stimulus"]
    if stimulus:
        # Kept verbatim: `run_canonical_gate.py` reads a stimulus void by it.
        print(
            f"E2E shard {index}/{total}: VOID, not failed — the stimulus did not "
            "reach the app (source-delivery witness): " + ", ".join(stimulus),
            flush=True,
        )
    kinds = ", ".join(sorted({void.kind for void in voids}))
    print(
        f"E2E shard {index}/{total}: VOID, not failed — declared {kinds}: "
        + ", ".join(void.node for void in voids),
        flush=True,
    )


def container_clock_skew_s(
    host_clock: Callable[[], float] = time.time, timeout: float = 10.0
) -> float | None:
    """How far outside the host's clock the container's reads; None if unreadable.

    Read only. The exec takes real time, so the container's read counts as skew
    only past the host reads either side of it.
    """
    try:
        environment = compose_test_env.test_compose_environment()
        before = host_clock()
        read = subprocess.run(
            [*_READ_CONTAINER_CLOCK],
            env=environment,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        container = float(read.stdout) if read.returncode == 0 else None
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None
    after = host_clock()
    if container is None:
        return None
    return max(before - container, container - after, 0.0)


def _clock_preflight_refusal() -> str | None:
    """Why this lane must not run, on the clocks it compares across a VM."""
    skew_s = container_clock_skew_s()
    if skew_s is None:
        return "the container's clock could not be read"
    if skew_s > CLOCK_SKEW_CEILING_S:
        return (
            f"the container's clock is {skew_s:.2f} s off the host's "
            f"(ceiling {CLOCK_SKEW_CEILING_S:g} s)"
        )
    return None


def check_clock() -> int:
    """Zero, or the void status for a run under these clocks; touches nothing."""
    refusal = _clock_preflight_refusal()
    if refusal is None:
        return 0
    print(f"E2E runner: VOID_INFRASTRUCTURE: {refusal}", flush=True)
    return VOID_INFRASTRUCTURE_STATUS


def docker_daemon_is_up(timeout: float = 10.0) -> bool:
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


@dataclass(frozen=True)
class ShardMemory:
    """What one shard's record says about memory, and the H8 verdict on it."""

    verdict: Literal["VALID", "VOID", "UNMEASURED"]
    peak_bytes: int | None
    limit_bytes: int | None
    swap_bytes: int | None
    pss_swap_max_bytes: int | None
    production_kinds: tuple[str, ...]


def _count(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _mapping(value: object) -> dict[str, object]:
    return cast("dict[str, object]", value) if isinstance(value, dict) else {}


def _items(value: object) -> list[object]:
    return cast("list[object]", value) if isinstance(value, list) else []


#: H8: the most summed Pss+SwapPss one server's container may reach (spec §8).
PSS_SWAP_CEILING_BYTES = 4_600_000_000


def classify_shard_memory(record: object) -> ShardMemory:
    """Judge one shard record against H8: VOID past either bound.

    A peak at the cap means the kernel was already reclaiming and swapping
    under the shard, so its timings say nothing about the product; summed
    Pss+SwapPss past the ceiling means the stack itself outgrew its budget.
    With neither a peak nor a ceiling breach there is no verdict, and with no
    cap there is nothing to reach.
    """
    raw = _mapping(record)
    cgroup = _mapping(raw.get("cgroup"))
    peak = _count(cgroup.get("memory_peak"))
    limit = _count(cgroup.get("memory_max"))
    totals = [
        total
        for server in _items(raw.get("servers"))
        if (total := _count(_mapping(server).get("container_pss_swap_bytes")))
        is not None
    ]
    kinds = _items(raw.get("production_kinds_started"))
    pss_swap = max(totals, default=None)
    verdict: Literal["VALID", "VOID", "UNMEASURED"]
    if pss_swap is not None and pss_swap > PSS_SWAP_CEILING_BYTES:
        verdict = "VOID"
    elif peak is None:
        verdict = "UNMEASURED"
    elif limit is not None and peak >= limit:
        verdict = "VOID"
    else:
        verdict = "VALID"
    return ShardMemory(
        verdict=verdict,
        peak_bytes=peak,
        limit_bytes=limit,
        swap_bytes=_count(cgroup.get("swap_current")),
        pss_swap_max_bytes=pss_swap,
        production_kinds=tuple(
            dict.fromkeys(kind for kind in kinds if isinstance(kind, str))
        ),
    )


def _gigabytes(value: int | None) -> str:
    return "?" if value is None else f"{value / 1e9:.2f}GB"


def _report_shard_memory(
    index: int, total: int, shard: Sequence[str], record_path: Path, ledger: Path
) -> ShardMemory | None:
    """Print and append one shard's memory verdict; None when it left no record.

    A VOID here voids the run (`VOID_MEMORY_STATUS`), from C2 S1 on.
    """
    try:
        record: object = json.loads(record_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    memory = classify_shard_memory(record)
    breach = " H1 BREACH" if len(memory.production_kinds) > 1 else ""
    print(
        f"E2E shard {index}/{total}: memory peak={_gigabytes(memory.peak_bytes)} "
        f"max={_gigabytes(memory.limit_bytes)} swap={_gigabytes(memory.swap_bytes)} "
        f"pss+swap={_gigabytes(memory.pss_swap_max_bytes)} "
        f"kinds={','.join(memory.production_kinds) or '-'} -> {memory.verdict}"
        f"{breach}",
        flush=True,
    )
    try:
        ledger.parent.mkdir(parents=True, exist_ok=True)
        with ledger.open("a", encoding="utf-8") as lines:
            lines.write(
                json.dumps(
                    {
                        "shard": index,
                        "shards": total,
                        "node_ids": list(shard),
                        "verdict": memory.verdict,
                        "record": record,
                    },
                    sort_keys=True,
                )
                + "\n"
            )
    except OSError as exc:
        print(f"E2E runner warning: shard memory ledger not written: {exc}", flush=True)
    return memory


def _report_memory_summary(measured: Sequence[ShardMemory], total: int) -> None:
    """One line per run, once any shard was measured: how many, and the worst peak."""
    if not measured:
        return
    voids = sum(memory.verdict == "VOID" for memory in measured)
    worst = max((memory.peak_bytes or 0 for memory in measured), default=0)
    print(
        f"E2E memory: {len(measured)}/{total} shards measured, worst peak "
        f"{_gigabytes(worst)}, {voids} VOID",
        flush=True,
    )


def gate_runtime_overlay() -> str:
    """The compose overlay that puts `:8000` on `GATE_RUNTIME_ENV` (JSON is YAML)."""
    return json.dumps(
        {"services": {"therapy": {"environment": dict(GATE_RUNTIME_ENV)}}}
    )


@dataclass
class _RuntimeClaim:
    """Whether this lane may have moved `:8000` off the shipped profile."""

    displaced: bool = False


#: Bound only while `main` runs a lane, so nothing outside one can claim a restore.
_runtime_claim: _RuntimeClaim | None = None


def restore_shipped_runtime() -> int:
    """Recreate `:8000` from `compose.yaml` alone: the shipped profile, no build."""
    print(
        "E2E runner: restoring the shipped :8000 (docker compose up -d --no-build therapy)",
        flush=True,
    )
    try:
        status = subprocess.run(list(_RESTORE_COMMAND), check=False).returncode
    except OSError as exc:
        print(f"E2E runner error: could not restore :8000: {exc}", flush=True)
        return 2
    if status != 0:
        print(
            f"E2E runner error: :8000 is still on the gate profile (exit {status}); "
            "run `docker compose up -d --no-build therapy`",
            flush=True,
        )
    return status


@contextmanager
def _owning_the_runtime() -> Generator[None]:
    """Route SIGTERM through cleanup; put `:8000` back however the lane ends."""
    global _runtime_claim
    claim = _runtime_claim = _RuntimeClaim()
    previous_sigterm = signal.signal(signal.SIGTERM, _raise_shard_termination)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous_sigterm)
        _runtime_claim = None
        if claim.displaced:
            restore_shipped_runtime()


def _converge_gate_runtime() -> int:
    """Put `:8000` on the gate profile; compose recreates it only when it is not yet.

    `restart` keeps a container's configuration, so the profile has to be set
    by `up`; once it is, `up` leaves the container alone and the epoch reset is
    the restart that follows, exactly as before.
    """
    if _runtime_claim is not None:
        # Before `up`: a recreate that fails halfway has still moved `:8000`.
        _runtime_claim.displaced = True
    with tempfile.TemporaryDirectory(prefix="therapy-e2e-gate-") as overlay_dir:
        overlay = Path(overlay_dir) / "compose.gate.yaml"
        overlay.write_text(gate_runtime_overlay(), encoding="utf-8")
        converged = subprocess.run(
            [
                "docker",
                "compose",
                "-f",
                str(_COMPOSE_FILE),
                "-f",
                str(overlay),
                "up",
                "-d",
                "--no-build",
                "--no-deps",
                "therapy",
            ],
            check=False,
        )
    return converged.returncode


def _docker_lines(command: list[str]) -> list[str]:
    listed = subprocess.run(command, check=False, capture_output=True, text=True)
    return (listed.stdout or "").split() if listed.returncode == 0 else []


def _recreate_relay() -> int:
    """A fresh relay container, never one restarted over a stale endpoint."""
    names = _docker_lines(
        ["docker", "compose", "ps", "-a", "--format", "{{.Name}}", _RELAY_SERVICE]
    )
    attached = {
        name: _docker_lines(
            [
                "docker",
                "inspect",
                "--format",
                "{{range $net, $_ := .NetworkSettings.Networks}}{{$net}} {{end}}",
                name,
            ]
        )
        for name in names
    }
    removed = subprocess.run(
        ["docker", "compose", "rm", "--stop", "--force", _RELAY_SERVICE], check=False
    )
    if removed.returncode != 0:
        return removed.returncode
    for name, networks in attached.items():
        for network in networks:
            # Nothing to clear is the usual case; only a stale endpoint answers.
            subprocess.run(
                ["docker", "network", "disconnect", "--force", network, name],
                check=False,
                capture_output=True,
            )
    recreated = subprocess.run(
        ["docker", "compose", "up", "-d", "--no-build", "--no-deps", _RELAY_SERVICE],
        check=False,
    )
    return recreated.returncode


def _restart_runtime(timeout: float = 60.0) -> int:
    converged = _converge_gate_runtime()
    if converged != 0:
        return converged
    restarted = subprocess.run(_RESTART_COMMAND, check=False)
    if restarted.returncode != 0:
        return restarted.returncode
    relay = _recreate_relay()
    if relay != 0:
        return relay
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(_HEALTH_URL, timeout=2) as response:
                if response.status == 200:
                    return 0
        except (OSError, urllib.error.URLError):
            time.sleep(0.25)
    print(f"E2E runner error: {_HEALTH_URL} did not become healthy")
    return 2


def _plan(size: int) -> tuple[list[list[str]], frozenset[str]]:
    """Collect the lane and cut it into shards, without touching the runtime."""
    node_ids = _collect()
    isolated_node_ids = frozenset(_collect(_isolated_marker_expression()))
    shards = build_shards(
        node_ids,
        size,
        isolated_node_ids,
        production_kinds=_collected_production_kinds,
    )
    return shards, isolated_node_ids


def _selected(
    shards: Sequence[Sequence[str]], only: Collection[str]
) -> list[list[str]]:
    """The planned shards narrowed to the lane, or to the nodes named in `only`.

    Narrowing keeps each shard's cut, so a named node still runs beside no other
    production kind (H1). A named control runs; an unnamed one never does.
    """
    collected = {node_id for shard in shards for node_id in shard}
    missing = sorted(set(only) - collected)
    if missing:
        raise ValueError(f"--node names nodes not collected for the lane: {missing}")

    def runs(node_id: str) -> bool:
        if only:
            return node_id in only
        return node_id.split("::", 1)[0] not in CONTROL_FILES

    narrowed = [[node_id for node_id in shard if runs(node_id)] for shard in shards]
    return [shard for shard in narrowed if shard]


def print_plan(size: int) -> int:
    """Print the shards `run` would execute, with each one's production kind."""
    planned, _ = _plan(size)
    shards = _selected(planned, ())
    for index, shard in enumerate(shards, start=1):
        print(_shard_header(index, len(shards), shard))
        for node_id in shard:
            print(f"  {node_id}")
    return 0


def run(size: int, keep_going: bool = False, only: Collection[str] = ()) -> int:
    """Run every E2E node once, restarting the runtime between bounded shards.

    Stops at the first failing shard by default: the lane is a gate, and the
    remaining shards cost twenty minutes to confirm an answer already known.

    `keep_going` trades that for the whole failure set, which is what diagnosis
    needs -- many failures downstream of one cause are one problem, and the
    first shard to trip does not reveal that. The runtime is still restarted
    after a failing shard, so one cannot leak state into the next.

    Below the host disk floor it does not start, and it stops before the next
    shard once a shard's evidence takes the volume there. Nor does it start, or
    go on to the next shard, on clocks too far apart for the lane's timing asserts
    to mean anything.
    """
    shortfall = e2e_disk_guard.shortfall()
    if shortfall is not None:
        print(f"E2E runner: VOID_SETUP, nothing started: {shortfall}", flush=True)
        return VOID_DISK_STATUS
    restart_status = _restart_runtime()
    if restart_status != 0:
        return restart_status
    refusal = _clock_preflight_refusal()
    if refusal is not None:
        print(f"E2E runner: VOID_INFRASTRUCTURE, nothing run: {refusal}", flush=True)
        return VOID_INFRASTRUCTURE_STATUS
    planned, isolated_node_ids = _plan(size)
    shards = _selected(planned, only)
    worst_status = 0
    # Re-run voids met while keeping going; any red found anywhere outranks them.
    void_status = 0
    failed_shards: list[tuple[int, list[str]]] = []
    memory_ledger = (
        _SHARD_MEMORY_DIR / f"{time.strftime('%Y%m%dT%H%M%S')}-{os.getpid()}.jsonl"
    )
    measured: list[ShardMemory] = []
    for index, shard in enumerate(shards, start=1):
        print(_shard_header(index, len(shards), shard), flush=True)
        for node_id in shard:
            print(f"  {node_id}", flush=True)
        # `--durations=0` times every node, not just the slowest few. Failing
        # runs of this lane have measured ~2x the wall clock of passing runs of
        # the *same* node on the *same* source, across three unrelated nodes --
        # so the slow runs and the failing runs look like the same runs. Naming
        # which node and which phase absorbs that time needs the whole series,
        # and a truncated top-N hides exactly the nodes that still passed while
        # running slowly. It is reporting only: no node is selected,
        # deselected or judged differently, so the gate is unchanged and bare
        # `make e2e` stays its sole definition.
        with tempfile.TemporaryDirectory(prefix="therapy-e2e-shard-") as temp_dir:
            junit_path = Path(temp_dir) / "pytest.xml"
            shard_started_at_ns = (
                time.clock_gettime_ns(_LINUX_FILE_CLOCK)
                if sys.platform == "linux"
                else time.time_ns()
            )
            result_return_code = run_shard_process(
                shard,
                isolated=_is_isolated_shard(shard, isolated_node_ids),
                junit_path=junit_path,
            )
            if result_return_code == PYTEST_DEADLINE_EXIT:
                print(f"E2E shard {index}/{len(shards)}: FAILED (pytest deadline)", flush=True)
                return PYTEST_DEADLINE_EXIT
            voids = (
                _certified_voids(junit_path, shard, shard_started_at_ns)
                if result_return_code == PYTEST_VOID_EXIT
                else None
            )
            memory = _report_shard_memory(
                index,
                len(shards),
                shard,
                junit_path.with_name(SHARD_RECORD_NAME),
                memory_ledger,
            )
        if memory is not None:
            measured.append(memory)
            if memory.verdict == "VOID":
                print(
                    f"E2E shard {index}/{len(shards)}: VOID, not judged — it ran "
                    "past the H8 memory budget (pss+swap over "
                    f"{_gigabytes(PSS_SWAP_CEILING_BYTES)} or its peak at the "
                    "cap), so swap was under every timing in it. Re-run the "
                    "lane whole once the stack fits.",
                    flush=True,
                )
                _report_memory_summary(measured, len(shards))
                _report_failed_shards(failed_shards, len(shards))
                # A red already found stands; only this shard and the rest are void.
                return worst_status or VOID_MEMORY_STATUS
        if voids is not None:
            _report_voids(index, len(shards), voids)
            status = _void_status(voids)
            # A setup void stops the lane for repair; a re-run void stops it too
            # unless the whole failure set was asked for.
            if not keep_going or status == VOID_CLASS_STATUS["setup"]:
                _report_failed_shards(failed_shards, len(shards))
                # A red already found stands; only this shard and the rest are void.
                return worst_status or status
            void_status = status
        elif result_return_code != 0:
            if result_return_code == PYTEST_VOID_EXIT:
                print(
                    f"E2E shard {index}/{len(shards)}: FAILED (exit "
                    f"{PYTEST_VOID_EXIT}, but not every failure is a certified void "
                    "with its record) — read as red",
                    flush=True,
                )
                result_return_code = 1
            if not docker_daemon_is_up():
                print(
                    f"E2E shard {index}/{len(shards)}: VOID, not failed — the "
                    "Docker daemon stopped answering, so every server in this "
                    "shard died with it. Nothing here is evidence about the "
                    "product. Bring the daemon back and re-run the lane whole.",
                    flush=True,
                )
                _report_failed_shards(failed_shards, len(shards))
                return worst_status or VOID_INFRASTRUCTURE_STATUS
            if not keep_going:
                return result_return_code
            worst_status = max(worst_status, result_return_code)
            failed_shards.append((index, shard))
            print(
                f"E2E shard {index}/{len(shards)}: FAILED "
                f"(exit {result_return_code}) — continuing",
                flush=True,
            )
        if index < len(shards):
            shortfall = e2e_disk_guard.shortfall()
            if shortfall is not None:
                print(
                    f"E2E shard {index}/{len(shards)}: VOID — stopping before shard "
                    f"{index + 1}: {shortfall}",
                    flush=True,
                )
                _report_memory_summary(measured, len(shards))
                _report_failed_shards(failed_shards, len(shards))
                # A red already found stands; only the unrun rest is void.
                return worst_status or VOID_DISK_STATUS
            restart_status = _restart_runtime()
            if restart_status != 0:
                return restart_status
            refusal = _clock_preflight_refusal()
            if refusal is not None:
                print(
                    f"E2E shard {index}/{len(shards)}: VOID — stopping before shard "
                    f"{index + 1}: {refusal}",
                    flush=True,
                )
                _report_memory_summary(measured, len(shards))
                _report_failed_shards(failed_shards, len(shards))
                # A red already found stands; only the unrun rest is void.
                return worst_status or VOID_INFRASTRUCTURE_STATUS
    _report_memory_summary(measured, len(shards))
    _report_failed_shards(failed_shards, len(shards))
    return worst_status or void_status


def _report_failed_shards(
    failed_shards: Sequence[tuple[int, Sequence[str]]], total: int
) -> None:
    """Name the failing shards once at the end, for `--keep-going` runs.

    Per-shard verdicts scroll away long before fifty-odd shards finish. This
    points at the ones worth scrolling back to; it does not replace reading them.
    """
    if not failed_shards:
        return
    print(f"\nE2E: {len(failed_shards)} of {total} shards failed", flush=True)
    for index, shard in failed_shards:
        print(f"  shard {index}/{total}:", flush=True)
        for node_id in shard:
            print(f"    {node_id}", flush=True)


def _retain_evidence() -> None:
    """Before the lane: list old uncited evidence, and prune it on a crowded disk.

    Crowded is within 10 GiB of the floor `run` refuses below, so the prune
    can make the room the lane needs. Either way nothing idle under 7 days, cited
    in the notes or pointed to by a `*-latest` file is touched.
    """
    try:
        evidence = prune_e2e_evidence.plan()
        crowded = e2e_disk_guard.crowded()
    except (OSError, ValueError) as exc:
        print(f"E2E evidence: retention not assessed: {exc}", flush=True)
        return
    if not crowded:
        print(
            f"E2E evidence: {len(evidence.reclaimable)} .e2e-tmp entries, "
            f"{prune_e2e_evidence.human_size(evidence.total_bytes)} reclaimable "
            f"(idle over {evidence.days:g} days, uncited; dry run, `uv run --locked "
            "python tests/scripts/prune_e2e_evidence.py --apply` deletes them)",
            flush=True,
        )
        return
    deletion = prune_e2e_evidence.delete(evidence)
    print(
        f"E2E evidence: pruned {len(deletion.deleted)} .e2e-tmp entries, "
        f"{prune_e2e_evidence.human_size(deletion.freed_bytes)} freed, the disk "
        f"being within 10 GiB of its floor ({len(deletion.failed)} failed, "
        f"{len(deletion.changed)} changed since listed)",
        flush=True,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run a targeted pytest command or the canonical browser shards."""
    argv = tuple(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ("--pytest",):
        try:
            return _run_pytest_process([sys.executable, "-m", "pytest", *argv[1:]])
        except _ShardTermination as exc:
            return 128 + exc.signum
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=6, help="Firefox tests per process")
    parser.add_argument(
        "--keep-going",
        action="store_true",
        help="Run every shard even after one fails, for a complete failure set",
    )
    parser.add_argument(
        "--node",
        action="append",
        default=[],
        metavar="NODE_ID",
        help=(
            "Run only this collected node, in its own shard cut (repeatable); "
            "the only way a void control runs"
        ),
    )
    parser.add_argument(
        "--plan",
        action="store_true",
        help="Print the shard plan and exit; the runtime is not touched",
    )
    parser.add_argument(
        "--check-clock",
        action="store_true",
        help="Read host and container clocks and exit; the runtime is not touched",
    )
    args = parser.parse_args(argv)
    try:
        if args.check_clock:
            return check_clock()
        if args.plan:
            return print_plan(args.size)
        print(
            "E2E runner: :8000 runs the gate profile (test mode, one worker, its own "
            "data dir) from the first restart on; the runner puts the shipped "
            "profile back when it exits.",
            flush=True,
        )
        _retain_evidence()
        with _owning_the_runtime():
            if args.node:
                return run(args.size, keep_going=args.keep_going, only=args.node)
            return run(args.size, keep_going=args.keep_going)
    except _ShardTermination as exc:
        return 128 + exc.signum
    except _PytestDeadline:
        return PYTEST_DEADLINE_EXIT
    except (RuntimeError, ValueError) as exc:
        print(f"E2E runner error: {exc}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
