"""Each conversation worker's loop is watched, and provably dumpable, from outside.

Step C1 of the per-conversation process design, supervised half. The PID-1
supervisor (`scripts/watchdog.py`, the image's `CMD`) runs one stall-dump
monitor per configured worker role (`worker-1`, `worker-2`), beside the
server's and the inference service's. Each worker publishes its own heartbeat
under its role and declares the supervisor's dumper as its tracer; the monitor
learns the worker's pid from that record and proves the grant with a canary
dump (`event_loop.stall_dump.ready`).

**Topology (real e2e).** `supervised_fault_server`: the shipped supervisor over
the production-mode real-pipeline server, which starts the real inference
service and then its `THERAPY_VOICE_WORKERS` workers (2: the lane does not set
it). No browser: nothing is routed to a worker yet, and the claims are about
the processes alone.

**Observation window (G-17).** From the first byte of the supervised server's
log to a successful canary for every worker role, bounded by `_CANARY_WAIT_S`
after readiness. Then hold each warm worker's GIL and require a dump from an
attempt launched during its hold, with the holding frame on the GIL holder's stack.

**Pass.** `/ready` reads `workers: ready`; for each slot exactly one
`worker.warm`, successful, naming its index, pid and incarnation; for each
worker role a successful canary for exactly that pid; the worker pids distinct
from each other and from the inference service's canaried pid.

**Reddening values, printed before any assertion:** the readiness line; per
slot, its warm records (outcome, pid, incarnation); per worker role, its canary
outcomes and pids; the inference canary pids.

**G-14 mutation.** Blind one worker's heartbeat: in
`src/therapy/voice/workers/__main__.py`, replace the `open_supervisor_channel(...)`
call with `None`. No worker channel is published, so no canary names a worker
pid (and each worker role reports `NoFirstBeat` a grace after the inference
loop's first beat): RED. RED at c48814b too: no workers, no worker roles.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Final
from urllib.request import urlopen

import pytest

from tests.suites.e2e.inference_fault import records
from tests.utils.gate_marker import GateMarker
from tests.utils.worker_stall_evidence import qualifies_worker_dump
from therapy.voice.workers.stall_fault import (
    HOLD_EVENT,
    HOLD_FRAME,
    HOLD_SECONDS,
    TRIGGER_PREFIX,
)

pytestmark = pytest.mark.e2e

_CANARY_EVENT: Final = "event_loop.stall_dump.ready"
_WARM_EVENT: Final = "worker.warm"
#: `THERAPY_VOICE_WORKERS`' default; the lane's servers do not set it.
_WORKERS: Final = 2
#: The supervisor polls every 0.25 s and the canary is one py-spy run; a
#: worker's grant is proven within seconds of its first beat.
_CANARY_WAIT_S: Final = 30.0


def _ready_checks(server: str) -> dict[str, Any]:
    with urlopen(f"{server}/ready", timeout=10) as response:
        body: dict[str, Any] = json.loads(response.read())
    return dict(body.get("checks", {}))


def _canaries(window: list[dict[str, Any]], role: str) -> list[dict[str, Any]]:
    return [
        record
        for record in window
        if record.get("event.name") == _CANARY_EVENT and record.get("role") == role
    ]


def _every_worker_canaried(window: list[dict[str, Any]]) -> bool:
    return all(
        any(
            record.get("outcome") == "success"
            for record in _canaries(window, f"worker-{index}")
        )
        for index in range(1, _WORKERS + 1)
    )


def test_each_conversation_worker_loop_is_watched_from_outside_the_process(
    supervised_fault_server: str,
    supervised_fault_server_log_path: Path,
) -> None:
    server = supervised_fault_server
    log_path = supervised_fault_server_log_path
    assert log_path.exists(), f"the supervised server's log is not at {log_path}"

    checks = _ready_checks(server)
    deadline = time.monotonic() + _CANARY_WAIT_S
    window = records(log_path)
    while time.monotonic() < deadline and not _every_worker_canaried(window):
        time.sleep(0.25)
        window = records(log_path)

    warm = [record for record in window if record.get("event.name") == _WARM_EVENT]
    by_slot = {
        index: [record for record in warm if record.get("index") == index]
        for index in range(1, _WORKERS + 1)
    }
    canaried = {
        index: [
            (record.get("outcome"), record.get("pid"))
            for record in _canaries(window, f"worker-{index}")
        ]
        for index in range(1, _WORKERS + 1)
    }
    inference_pids = sorted(
        {
            record.get("pid")
            for record in _canaries(window, "inference")
            if record.get("outcome") == "success"
        },
        key=str,
    )
    deciding = {
        "workers_readiness": checks.get("workers"),
        "warm": {
            index: [
                (record.get("outcome"), record.get("pid"), record.get("incarnation"))
                for record in records_of_slot
            ]
            for index, records_of_slot in by_slot.items()
        },
        "canaries": canaried,
        "inference_canary_pids": inference_pids,
    }
    print(
        "WORKER_WATCH " + json.dumps(deciding, sort_keys=True, default=str), flush=True
    )
    gate = GateMarker(
        "AC-15",
        "each-conversation-worker-loop-watched-from-outside",
        start="the first byte of the supervised server's log",
        end="every worker role has a canary dump",
        server=server,
    )
    gate.measured.update(deciding)

    workers_ready = checks.get("workers") == "ready"
    gate.record({"workers_readiness_ready": workers_ready})
    assert workers_ready, "the workers were not warm when asked"
    worker_pids: list[int] = []
    for index in range(1, _WORKERS + 1):
        slot_records = by_slot[index]
        one_warm = len(slot_records) == 1
        gate.record({f"slot_{index}_one_warm_up": one_warm})
        assert one_warm, (
            f"slot {index} logged {len(slot_records)} warm-ups, not exactly one"
        )
        only = slot_records[0]
        warm_ok = only.get("outcome") == "success"
        gate.record({f"slot_{index}_warm_succeeded": warm_ok})
        assert warm_ok, f"slot {index} failed its warm-up"
        pid = only.get("pid")
        pid_ok = isinstance(pid, int)
        gate.record({f"slot_{index}_named_pid": pid_ok})
        assert pid_ok, f"slot {index}'s warm-up named no pid"
        incarnation_ok = isinstance(only.get("incarnation"), str)
        gate.record({f"slot_{index}_named_incarnation": incarnation_ok})
        assert incarnation_ok, f"slot {index}'s warm-up named no incarnation"
        canaried_ok = ("success", pid) in canaried[index]
        gate.record({f"slot_{index}_dumper_grant_proven": canaried_ok})
        assert canaried_ok, (
            f"worker-{index}'s dumper grant was never proven for the pid it warmed in"
        )
        canary_pid_exact = {canary_pid for _, canary_pid in canaried[index]} == {pid}
        gate.record({f"slot_{index}_canary_watched_warm_pid": canary_pid_exact})
        assert canary_pid_exact, (
            f"worker-{index}'s monitor watched a pid other than the warm worker's"
        )
        worker_pids.append(pid)
    distinct_workers = len(set(worker_pids)) == _WORKERS
    gate.record({"worker_pids_distinct": distinct_workers})
    assert distinct_workers, "two slots were one process"
    inference_canaried = bool(inference_pids)
    gate.record({"inference_loop_canaried": inference_canaried})
    assert inference_canaried, (
        "the inference loop was never canaried: the lane is blind"
    )
    disjoint_from_inference = not (set(worker_pids) & set(inference_pids))
    gate.record({"workers_distinct_from_inference": disjoint_from_inference})
    assert disjoint_from_inference, "a worker is the inference process"
    gate.emit()

    for index, worker_pid in enumerate(worker_pids, start=1):
        role = f"worker-{index}"
        offset = log_path.stat().st_size
        trigger = log_path.with_name(f"{TRIGGER_PREFIX}{worker_pid}")
        try:
            trigger.touch(exist_ok=False)
            deadline = time.monotonic() + HOLD_SECONDS + 15
            held: list[dict[str, Any]] = []
            dumps: list[dict[str, Any]] = []
            qualified = False
            while time.monotonic() < deadline:
                window = records(log_path, offset)
                held = [
                    record
                    for record in window
                    if record.get("event.name") == HOLD_EVENT
                    and record.get("index") == index
                    and record.get("pid") == worker_pid
                    and record.get("stalled_in") == HOLD_FRAME
                ]
                dumps = [
                    record
                    for record in window
                    if record.get("event.name") == "event_loop.stall_dump"
                    and record.get("role") == role
                    and record.get("pid") == worker_pid
                ]
                if [record.get("outcome") for record in held] == ["started", "ended"]:
                    started, ended = (record.get("monotonic_ns") for record in held)
                    if (
                        isinstance(started, int)
                        and isinstance(ended, int)
                        and ended - started >= int(HOLD_SECONDS * 1e9)
                    ):
                        qualified = any(
                            qualifies_worker_dump(
                                dump,
                                role=role,
                                pid=worker_pid,
                                start_ns=started,
                                end_ns=ended,
                            )
                            for dump in dumps
                        )
                        if qualified:
                            break
                time.sleep(0.1)
        finally:
            trigger.unlink(missing_ok=True)

        stall_gate = GateMarker(
            "AC-15",
            "conversation-worker-native-hold-dumped-from-outside",
            start="worker logs entering the GIL-held native sleep",
            end="worker logs leaving the hold, plus the dump completion timeout",
            role=role,
            pid=worker_pid,
        )
        stall_gate.measured.update(hold=held, dumps=len(dumps))
        stall_gate.record({"matched_worker_dump_with_held_stack": qualified})
        assert qualified, (
            f"no aligned supervisor dump for {role} PID {worker_pid} held in "
            f"{HOLD_FRAME}: hold={held!r}, dumps={json.dumps(dumps)[:4000]}"
        )
        stall_gate.emit()
