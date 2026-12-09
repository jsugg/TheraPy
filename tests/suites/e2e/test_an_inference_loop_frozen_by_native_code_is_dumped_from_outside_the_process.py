"""An inference loop frozen by native code holding the GIL is dumped from outside.

AC-15 blind spot 2, second loop. Speech is recognised and spoken in a process of
its own (the inference service), with an event loop of its own that serves every
turn. The PID-1 supervisor already dumped a frozen *server* loop from outside;
until per-process supervision, nothing watched this one, so a native hold there
was invisible until a client's 120 s deadline ran out. The supervisor now runs a
second monitor for the `inference` role, which learns the pid it watches from
that process's own heartbeat record.

**Topology (real e2e).** As in
`test_a_loop_frozen_by_native_code_is_dumped_from_outside_the_process.py`: the
image's `CMD` — `scripts/watchdog.py` — supervises the real-pipeline server,
which starts the real inference service, and a real browser conversation is
connected while that service's loop is frozen.

**Fault.** The test-only route `/api/testing/inference-stall-fault`, present only
under `THERAPY_E2E_STALL_FAULT=1`, sends the service a `stall_fault` frame, and
the service holds the GIL on its loop thread from a named frame
(`therapy.inference.stall_fault`): `sleeping` blocks in `usleep` through
`ctypes.PyDLL`, `on_cpu` computes in a C builtin, both for 3 s — past the 1 s
dump threshold, far inside the 15 s liveness budget, so the held process is the
one dumped and is not replaced. Each hold logs `inference.stall_fault`
witnesses on `CLOCK_MONOTONIC` at its start and end.

**Observation window (G-17).** From the hold-start witness to the hold-end
witness + the shipped dump timeout (10 s), on `CLOCK_MONOTONIC`.

**Pass.** An `event_loop.stall_dump` with `role: "inference"` that succeeded for
the held service's pid and names the attempt whose frames it carries; that
attempt LAUNCHED during the hold, at least the 1 s threshold into a stall the
supervisor dates from a beat no later than the hold start, and COMPLETED after
its launch and after the request, within the window, every timestamp present;
the last GIL holder's stack names the holding function. Plus a successful
canary (`event_loop.stall_dump.ready`, `role: "inference"`) for the same pid,
logged before the conversation was started. The launch-time bound is the
carrier's, for the carrier's reason.

**Reddening values (G-8), printed before any assertion:** no inference dump in
the window; none launched during the hold; the GIL holder's stack lacking the
hook frame; a missing or out-of-order timestamp; the role or pid wrong; the
canary absent or failed. RED before per-process supervision: no inference
heartbeat, so no dump at all.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, cast

import pytest
from playwright.sync_api import expect

from tests.suites.e2e.inference_fault import hold_the_inference_loop, records
from tests.utils.gate_marker import print_gate_assertion

if TYPE_CHECKING:
    from playwright.sync_api import Page

pytestmark = pytest.mark.e2e

#: The contract under test, spelled here rather than imported from what it judges.
_DUMP_EVENT: Final = "event_loop.stall_dump"
_CANARY_EVENT: Final = "event_loop.stall_dump.ready"
_HOLD_EVENT: Final = "inference.stall_fault"
_ROLE: Final = "inference"

#: The shipped dump threshold (`THERAPY_STALL_DUMP_AFTER_S`).
_THRESHOLD_NS: Final = 1_000_000_000

#: The shipped `THERAPY_STALL_DUMP_TIMEOUT_S`, the supervisor's limit on one
#: dump; on top, the host's wait for the line to cross the bind mount.
_ALLOWANCE_NS: Final = 10_000_000_000
_READ_SLACK_S: Final = 3.0

_CONNECT_CEILING_MS: Final = 60_000


@dataclass(frozen=True, slots=True)
class _Arm:
    """What to hold, for how long, and the frame the dump must show it in."""

    kind: str
    seconds: float
    function: str


_ARMS: Final = {
    "sleeping": _Arm("sleeping", 3.0, "inference_held_in_c_sleeping"),
    "on_cpu": _Arm("on_cpu", 3.0, "inference_held_in_c_on_cpu"),
}


def _supplying_attempt(dump: dict[str, Any]) -> dict[str, Any] | None:
    index = dump.get("frames_attempt")
    attempts = cast("list[dict[str, Any]]", dump.get("attempts") or [])
    if not isinstance(index, int) or not 0 <= index < len(attempts):
        return None
    return attempts[index]


def _holder_frames(dump: dict[str, Any]) -> list[str]:
    """The last GIL holder's stack: a native hold keeps the GIL throughout."""
    threads = cast("list[dict[str, Any]]", dump.get("threads") or [])
    return [
        str(frame)
        for thread in threads
        if thread.get("last_gil_holder") is True
        for frame in thread.get("frames", [])
    ]


def _names(frames: list[str], function: str) -> bool:
    return any(frame.startswith(f"{function} (") for frame in frames)


def _positive(value: object) -> int:
    return value if isinstance(value, int) and value > 0 else 0


def _launched_during_hold(dump: dict[str, Any], start_ns: int, end_ns: int) -> bool:
    attempt = _supplying_attempt(dump)
    launched = 0 if attempt is None else _positive(attempt.get("launched_monotonic_ns"))
    return start_ns <= launched < end_ns


def _qualifies(
    dump: dict[str, Any], *, arm: _Arm, pid: int, start_ns: int, end_ns: int
) -> bool:
    attempt = _supplying_attempt(dump)
    if attempt is None:
        return False
    requested = _positive(dump.get("requested_monotonic_ns"))
    launched = _positive(attempt.get("launched_monotonic_ns"))
    completed = _positive(attempt.get("completed_monotonic_ns"))
    stall_started = _positive(dump.get("stall_started_monotonic_ns"))
    return (
        dump.get("outcome") == "success"
        and attempt.get("outcome") == "success"
        and dump.get("role") == _ROLE
        and dump.get("pid") == pid
        and requested > 0
        and stall_started > 0
        and requested <= launched <= completed
        and start_ns <= launched < end_ns
        and completed <= end_ns + _ALLOWANCE_NS
        and stall_started <= start_ns
        and launched - stall_started >= _THRESHOLD_NS
        and _names(_holder_frames(dump), arm.function)
    )


def _of_this_pid(record: dict[str, Any], pid: int) -> bool:
    return record.get("role") == _ROLE and record.get("pid") == pid


def _settled(
    window: list[dict[str, Any]], arm: _Arm, pid: int, start_ns: int, end_ns: int
) -> bool:
    ended = any(
        record.get("event.name") == _HOLD_EVENT and record.get("outcome") == "ended"
        for record in window
    )
    return ended and any(
        record.get("event.name") == _DUMP_EVENT
        and _qualifies(record, arm=arm, pid=pid, start_ns=start_ns, end_ns=end_ns)
        for record in window
    )


def _attempts(dump: dict[str, Any]) -> list[tuple[object, object]]:
    attempts = cast("list[dict[str, Any]]", dump.get("attempts") or [])
    return [(attempt.get("mode"), attempt.get("outcome")) for attempt in attempts]


# One marker per binding assert, printed ahead of it: no `finally` to print from.
_print_gate_assertion = partial(
    print_gate_assertion,
    "AC-15",
    "an-inference-loop-frozen-by-native-code-is-dumped-from-outside",
    start="the hold-start witness, on CLOCK_MONOTONIC",
    end="the hold-end witness + the shipped dump timeout (10 s)",
)


@pytest.mark.parametrize("arm_name", list(_ARMS))
def test_an_inference_loop_frozen_by_native_code_is_dumped_from_outside_the_process(
    arm_name: str,
    speaking_page: Page,
    supervised_fault_server: str,
    supervised_fault_server_log_path: Path,
) -> None:
    arm = _ARMS[arm_name]
    page = speaking_page
    server = supervised_fault_server
    log_path = supervised_fault_server_log_path
    assert log_path.exists(), f"the supervised server's log is not at {log_path}"

    page.goto(f"{server}/")
    history = page.locator("#history")
    if history.is_visible():
        history.click()
    # Everything before this offset happened before the conversation started;
    # the canary must be in it.
    before_press = log_path.stat().st_size
    page.locator("#session-new").click()
    expect(page.locator("#status")).to_have_text(
        "listening", timeout=_CONNECT_CEILING_MS
    )

    window_start = log_path.stat().st_size
    status, held = hold_the_inference_loop(server, arm.kind, arm.seconds)
    assert status == 200, f"the inference fault route answered {status}: {held}"
    pid = int(held["pid"])
    start_ns = int(held["hold_start_monotonic_ns"])
    end_ns = int(held["hold_end_monotonic_ns"])

    # Wait on the log, not the clock: the witnesses arrive over the service's
    # stdout, not with the HTTP answer.
    deadline = time.monotonic() + _ALLOWANCE_NS / 1e9 + _READ_SLACK_S
    window = records(log_path, window_start)
    while time.monotonic() < deadline and not _settled(
        window, arm, pid, start_ns, end_ns
    ):
        time.sleep(0.1)
        window = records(log_path, window_start)

    witnesses = [record for record in window if record.get("event.name") == _HOLD_EVENT]
    dumps = [
        record
        for record in window
        if record.get("event.name") == _DUMP_EVENT and _of_this_pid(record, pid)
    ]
    during_hold = [
        dump for dump in dumps if _launched_during_hold(dump, start_ns, end_ns)
    ]
    naming_the_hook = [
        dump for dump in during_hold if _names(_holder_frames(dump), arm.function)
    ]
    qualifying = [
        dump
        for dump in dumps
        if _qualifies(dump, arm=arm, pid=pid, start_ns=start_ns, end_ns=end_ns)
    ]
    canaries = [
        record
        for record in records(log_path, 0, before_press)
        if record.get("event.name") == _CANARY_EVENT and _of_this_pid(record, pid)
    ]
    other_roles = sorted(
        {
            f"{record.get('role')}:{record.get('pid')}"
            for record in window
            if record.get("event.name") == _DUMP_EVENT
        }
    )

    print(f"[ac15-inference] arm={arm_name} pid={pid} function={arm.function}")
    print(
        f"[ac15-inference] hold_ms={(end_ns - start_ns) / 1e6:.3f} witnesses={len(witnesses)}"
    )
    print(
        f"[ac15-inference] dumps={len(dumps)} during_hold={len(during_hold)} "
        f"naming_hook={len(naming_the_hook)} qualifying={len(qualifying)} "
        f"dumped_role_pids={other_roles}"
    )
    for dump in dumps:
        attempt = _supplying_attempt(dump) or {}
        launched = _positive(attempt.get("launched_monotonic_ns"))
        completed = _positive(attempt.get("completed_monotonic_ns"))
        print(
            f"[ac15-inference] dump reason={dump.get('reason')} mode={dump.get('mode')} "
            f"outcome={dump.get('outcome')} error={dump.get('error.type')} "
            f"frames_attempt={dump.get('frames_attempt')} attempts={_attempts(dump)} "
            f"launched_at_ms={(launched - start_ns) / 1e6:.3f} "
            f"completed_after_end_ms={(completed - end_ns) / 1e6:.3f} "
            f"stalled_for_ms={dump.get('stalled_for_ms')} "
            f"holder_stack={_holder_frames(dump)[:4]}"
        )
    print(f"[ac15-inference] canaries_before_press={json.dumps(canaries)[:1000]}")

    # The fault really happened, at the length asked for, on the service's loop.
    assert held["function"] == arm.function
    # asyncio runs the service's loop on its main thread, whose OS id is the pid.
    assert held["os_thread_id"] == pid, "the hold ran off the service's loop thread"
    assert end_ns - start_ns >= int(arm.seconds * 1e9), (
        f"the {arm_name} hold lasted {(end_ns - start_ns) / 1e6:.3f} ms, short of "
        f"{arm.seconds} s, so it is not the fault this test needs"
    )
    assert [record.get("outcome") for record in witnesses] == ["started", "ended"], (
        f"the service's hold witnesses are missing from the log: {witnesses}"
    )
    assert [record.get("monotonic_ns") for record in witnesses] == [start_ns, end_ns]

    gate_measured: dict[str, object] = {
        "hold_ms": (end_ns - start_ns) / 1e6,
        "dumps": len(dumps),
        "during_hold": len(during_hold),
        "naming_the_hook": len(naming_the_hook),
        "qualifying": len(qualifying),
        "canaries_before_press": len(canaries),
    }
    gate_witness: dict[str, object] = {
        "arm": arm_name,
        "server": server,
        "pid": pid,
        "hold_start_monotonic_ns": start_ns,
        "hold_end_monotonic_ns": end_ns,
    }
    _print_gate_assertion(
        {"supervisor_dumped_the_hold": bool(dumps)},
        measured=gate_measured,
        witness=gate_witness,
    )
    assert dumps, (
        f"the supervisor logged no {_DUMP_EVENT!r} with role {_ROLE!r} for pid {pid} "
        f"during a {arm.seconds} s hold in {arm.function!r}: nothing outside the "
        f"inference process looked at its frozen loop (dumped: {other_roles})"
    )
    _print_gate_assertion(
        {"a_dump_launched_during_the_hold": bool(during_hold)},
        measured=gate_measured,
        witness=gate_witness,
    )
    assert during_hold, (
        "no inference dump's frames came from an attempt launched while the loop "
        f"was held: {[(_attempts(d), d.get('frames_attempt')) for d in dumps]}"
    )
    _print_gate_assertion(
        {"a_dump_names_the_holding_function": bool(naming_the_hook)},
        measured=gate_measured,
        witness=gate_witness,
    )
    assert naming_the_hook, (
        f"no inference dump launched during the hold names {arm.function!r} on the "
        f"GIL holder's stack: {[_holder_frames(d)[:8] for d in during_hold]}"
    )
    _print_gate_assertion(
        {"a_dump_meets_the_contract": bool(qualifying)},
        measured=gate_measured,
        witness=gate_witness,
    )
    assert qualifying, (
        "a dump named the hook but missed the contract (role, pid, outcome, stall "
        "dating, threshold, or launch/completion order and window): "
        f"{json.dumps(naming_the_hook)[:3000]}"
    )
    _print_gate_assertion(
        {"canary_logged_before_the_press": bool(canaries)},
        measured=gate_measured,
        witness=gate_witness,
    )
    assert canaries, (
        f"no inference canary ({_CANARY_EVENT!r}) for pid {pid} before the press; "
        "on a Yama scope >= 1 host a dumper the service never declared is only "
        "ever seen this way"
    )
    _print_gate_assertion(
        {"canary_dump_succeeded": canaries[-1].get("outcome") == "success"},
        measured=gate_measured,
        witness=gate_witness,
    )
    assert canaries[-1].get("outcome") == "success", (
        f"the canary dump of inference pid {pid} failed: {canaries[-1]}"
    )
