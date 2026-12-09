"""A loop frozen by native code holding the GIL is dumped from outside the process.

AC-15 blind spot 2. Every in-process stall watcher is a Python thread and needs
the GIL to look, so native code that holds the GIL while it freezes the loop
blinds all of them for exactly the stall they exist to explain: a real 6 s hold
was reported at the right length and the wrong place (`selectors.select`), and
its all-thread dump ran after the hold had ended (V:"2026-11-01: AC-15 blind
spot 2, RCA"). The owner's ruling puts the observer outside: the PID-1
supervisor watches a loop heartbeat and dumps every thread with `py-spy` when
it goes stale, GIL holder marked, native frames on a long hold.

**Topology (real e2e).** The image's own `CMD` — `scripts/watchdog.py` — runs in
the container and supervises the real-pipeline server, and a real browser
conversation is connected while the loop is frozen.

**Fault.** The test-only route `therapy.server.stall_fault`, present only under
`THERAPY_E2E_STALL_FAULT=1`, freezes the loop from a named frame on the loop
thread: `sleeping` blocks in `usleep` through `ctypes.PyDLL` and `on_cpu`
computes in a C builtin, both with the GIL held, for 3 s; `python` runs
pure-Python bytecode for 3 s, the case in which py-spy's non-pausing read races
the running thread and the dump must fall back to a pausing one; `native` is
the `on_cpu` hold kept up for at least 16 s: the supervisor requests its pausing
`--native` dump once a stall reaches 3 s, and that dump has taken up to 8.6 s
under gate load, so the hold outlasts 3 s + 1.5 x 8.6 s. Each hold logs
`CLOCK_MONOTONIC` witnesses at start and end, so "no dump" can never be read as
"no hold".

**Observation window (G-17).** From the hold-start witness to the hold-end
witness + the shipped dump timeout (10 s), on `CLOCK_MONOTONIC` — the one clock
the server's witnesses and the supervisor's dump records share. A dump may be
requested inside the hold and still be reading symbols after it: the timeout
is how long the supervisor itself lets a dump run.

**Pass.** An `event_loop.stall_dump` that succeeded for this server's pid and
names the attempt whose frames it carries. That attempt must have been
LAUNCHED during the hold (after any wait for the dumper), at least the 1 s
threshold into a stall the supervisor dates from a beat no later than the hold
start; it must have COMPLETED, after its launch and after the request, within
the window, with every timestamp present. Its stack of interest must name the
hook's holding function — the last GIL holder's for the native-code arms, the
loop thread's for `python` (bytecode hands the GIL round every switch interval,
so at any instant the holder may be another thread). The `native` arm requires
that attempt to be a successful `--native` one. Plus a successful canary
(`event_loop.stall_dump.ready`) for the same pid, logged before the
conversation was started.

**Launch-time bound.** The supervisor can only date a stall from the last beat,
which precedes the hold start by up to a beat interval plus any loop latency
ahead of the handler, so "launched no earlier than hold start + 1 s" would red
on poll phase alone; the bound used is the equivalent one the supervisor can
meet — launched during the hold, at least 1 s into a stall that began no later
than the hold.

**Reddening values (G-8), printed before any assertion:** no dump in the
window; no attempt launched during the hold; the judged stack lacking the hook
frame; a missing or out-of-order timestamp; for `native`, no successful native
attempt; the canary absent or failed.

**G-14.** Blind the dumper — wrong pid, heartbeat off, py-spy missing — and this
must red; each mutation is run by hand against this node, not kept in the suite.
"""

from __future__ import annotations

import json
import time
import urllib.request
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, cast

import pytest
from playwright.sync_api import expect

from tests.utils.gate_marker import print_gate_assertion
from therapy.server.stall_fault import HOLD_EVENT, STALL_FAULT_PATH

if TYPE_CHECKING:
    from playwright.sync_api import Page

pytestmark = pytest.mark.e2e

#: The event names are the contract under test, so they are spelled here
#: rather than imported from the implementation they judge.
_DUMP_EVENT: Final = "event_loop.stall_dump"
_CANARY_EVENT: Final = "event_loop.stall_dump.ready"

#: The shipped dump threshold (`THERAPY_STALL_DUMP_AFTER_S` default), which the
#: supervised server runs with untouched.
_THRESHOLD_NS: Final = 1_000_000_000

#: How long after the hold ends a dump may still complete: the shipped
#: `THERAPY_STALL_DUMP_TIMEOUT_S`, the supervisor's own limit on one dump. On
#: top, how long the host waits for the line to cross the bind mount; the
#: verdict itself is judged on the container's clock, never on this wait.
_ALLOWANCE_NS: Final = 10_000_000_000
_READ_SLACK_S: Final = 3.0

_CONNECT_CEILING_MS: Final = 60_000


@dataclass(frozen=True, slots=True)
class _Arm:
    """What to hold, for how long, and what the dump must show of it."""

    fault: str
    seconds: float
    function: str
    #: The stack the hook frame must be on: "gil_holder" or "loop_thread".
    judged: str
    #: The dump mode the frame-supplying attempt must have used, if any.
    mode: str | None = None


_ARMS: Final = {
    "sleeping": _Arm("sleeping", 3.0, "held_in_c_sleeping", "gil_holder"),
    "on_cpu": _Arm("on_cpu", 3.0, "held_in_c_on_cpu", "gil_holder"),
    "python": _Arm("python", 3.0, "held_in_python", "loop_thread"),
    # 16 s >= 3 s (native requested) + 1.5 x 8.6 s (native measured under gate
    # load); held up to 2x that by the on-CPU hook, still below the supervisor's
    # shipped hang restart, which needs ~60 s of failed probes.
    "native": _Arm("on_cpu", 16.0, "held_in_c_on_cpu", "gil_holder", mode="native"),
}


def _records(path: Path, start: int = 0, end: int | None = None) -> list[dict[str, Any]]:
    """Every JSON record of the log in `[start, end)` bytes.

    The harness writes the server's stderr into the same file as its stdout, so
    a record can follow unterminated stderr text on its line — the in-process
    watcher's own 5 s dump writes its header and its newline separately. The
    record itself is written whole, so it is read from its first brace.
    """
    with path.open("rb") as handle:
        handle.seek(start)
        raw = handle.read() if end is None else handle.read(end - start)
    parsed: list[dict[str, Any]] = []
    for line in raw.decode("utf-8", errors="replace").splitlines():
        brace = line.find("{")
        if brace < 0:
            continue
        try:
            value: object = json.loads(line[brace:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            parsed.append(cast("dict[str, Any]", value))
    return parsed


def _hold_the_loop(server: str, arm: _Arm) -> dict[str, Any]:
    """Freeze the server's loop; return the hook's witnesses once it is released."""
    request = urllib.request.Request(
        f"{server}{STALL_FAULT_PATH}",
        data=json.dumps({"arm": arm.fault, "seconds": arm.seconds}).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        assert response.status == 200, f"the fault route answered {response.status}"
        return cast("dict[str, Any]", json.loads(response.read()))


def _supplying_attempt(dump: dict[str, Any]) -> dict[str, Any] | None:
    """The attempt whose frames the dump carries, as the dump names it."""
    index = dump.get("frames_attempt")
    attempts = cast("list[dict[str, Any]]", dump.get("attempts") or [])
    if not isinstance(index, int) or not 0 <= index < len(attempts):
        return None
    return attempts[index]


def _frames_of(dump: dict[str, Any], arm: _Arm, pid: int) -> list[str]:
    """The stack this arm is judged on: the GIL holder's, or the loop thread's.

    uvicorn runs the loop on the main thread, whose OS thread id is the pid.
    """
    threads = cast("list[dict[str, Any]]", dump.get("threads") or [])
    if arm.judged == "loop_thread":
        chosen = [thread for thread in threads if thread.get("os_thread_id") == pid]
    else:
        chosen = [thread for thread in threads if thread.get("last_gil_holder") is True]
    return [str(frame) for thread in chosen for frame in thread.get("frames", [])]


def _names(frames: list[str], function: str) -> bool:
    return any(frame.startswith(f"{function} (") for frame in frames)


def _positive(value: object) -> int:
    """A timestamp the dump must carry: an int above zero, else 0."""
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
        and (arm.mode is None or attempt.get("mode") == arm.mode)
        and dump.get("pid") == pid
        and requested > 0
        and stall_started > 0
        and requested <= launched <= completed
        and start_ns <= launched < end_ns
        and completed <= end_ns + _ALLOWANCE_NS
        and stall_started <= start_ns
        and launched - stall_started >= _THRESHOLD_NS
        and _names(_frames_of(dump, arm, pid), arm.function)
    )


def _settled(
    window: list[dict[str, Any]], arm: _Arm, pid: int, start_ns: int, end_ns: int
) -> bool:
    """Both hold witnesses and a qualifying dump are in the log."""
    ended = any(
        record.get("event.name") == HOLD_EVENT and record.get("outcome") == "ended"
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
    "a-server-loop-frozen-by-native-code-is-dumped-from-outside",
    start="the hold-start witness, on CLOCK_MONOTONIC",
    end="the hold-end witness + the shipped dump timeout (10 s)",
)


@pytest.mark.parametrize("arm_name", list(_ARMS))
def test_a_loop_frozen_by_native_code_is_dumped_from_outside_the_process(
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
    held = _hold_the_loop(server, arm)
    pid = int(held["pid"])
    start_ns = int(held["hold_start_monotonic_ns"])
    end_ns = int(held["hold_end_monotonic_ns"])

    # Wait on the log, not the clock: stop once it holds both hold witnesses and
    # a qualifying dump, or once the window plus the read slack has certainly
    # passed. The witnesses arrive over the server's stdout stream, not with the
    # HTTP answer, so the answer can outrun the "ended" line.
    deadline = time.monotonic() + _ALLOWANCE_NS / 1e9 + _READ_SLACK_S
    window = _records(log_path, window_start)
    while time.monotonic() < deadline and not _settled(window, arm, pid, start_ns, end_ns):
        time.sleep(0.1)
        window = _records(log_path, window_start)

    witnesses = [record for record in window if record.get("event.name") == HOLD_EVENT]
    dumps = [record for record in window if record.get("event.name") == _DUMP_EVENT]
    during_hold = [dump for dump in dumps if _launched_during_hold(dump, start_ns, end_ns)]
    naming_the_hook = [
        dump for dump in during_hold if _names(_frames_of(dump, arm, pid), arm.function)
    ]
    qualifying = [
        dump
        for dump in dumps
        if _qualifies(dump, arm=arm, pid=pid, start_ns=start_ns, end_ns=end_ns)
    ]
    canaries = [
        record
        for record in _records(log_path, 0, before_press)
        if record.get("event.name") == _CANARY_EVENT and record.get("pid") == pid
    ]

    print(f"[ac15] arm={arm_name} pid={pid} function={arm.function} mode={arm.mode}")
    print(f"[ac15] hold_ms={(end_ns - start_ns) / 1e6:.3f} witnesses={len(witnesses)}")
    print(
        f"[ac15] dumps={len(dumps)} during_hold={len(during_hold)} "
        f"naming_hook={len(naming_the_hook)} qualifying={len(qualifying)}"
    )
    for dump in dumps:
        attempt = _supplying_attempt(dump) or {}
        launched = _positive(attempt.get("launched_monotonic_ns"))
        completed = _positive(attempt.get("completed_monotonic_ns"))
        print(
            f"[ac15] dump reason={dump.get('reason')} mode={dump.get('mode')} "
            f"outcome={dump.get('outcome')} error={dump.get('error.type')} "
            f"frames_attempt={dump.get('frames_attempt')} attempts={_attempts(dump)} "
            f"launched_at_ms={(launched - start_ns) / 1e6:.3f} "
            f"completed_after_end_ms={(completed - end_ns) / 1e6:.3f} "
            f"stalled_for_ms={dump.get('stalled_for_ms')} "
            f"judged_stack={_frames_of(dump, arm, pid)[:4]}"
        )
    print(f"[ac15] canaries_before_press={json.dumps(canaries)[:1000]}")

    # The fault really happened, at the length asked for, on the loop thread.
    assert held["function"] == arm.function
    assert end_ns - start_ns >= int(arm.seconds * 1e9), (
        f"the {arm_name} hold lasted {(end_ns - start_ns) / 1e6:.3f} ms, short of "
        f"{arm.seconds} s, so it is not the fault this test needs"
    )
    assert [record.get("outcome") for record in witnesses] == ["started", "ended"], (
        f"the hook's hold witnesses are missing from the log: {witnesses}"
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
        f"the supervisor logged no {_DUMP_EVENT!r} for a {arm.seconds} s hold in "
        f"{arm.function!r}: nothing outside the process looked at the frozen loop, "
        "so the only reports of it are in-process watchers that the held GIL blinds"
    )
    _print_gate_assertion(
        {"a_dump_launched_during_the_hold": bool(during_hold)},
        measured=gate_measured,
        witness=gate_witness,
    )
    assert during_hold, (
        "no stall dump's frames came from an attempt launched while the loop was "
        f"held: {[(_attempts(d), d.get('frames_attempt')) for d in dumps]}"
    )
    _print_gate_assertion(
        {"a_dump_names_the_holding_function": bool(naming_the_hook)},
        measured=gate_measured,
        witness=gate_witness,
    )
    assert naming_the_hook, (
        f"no dump launched during the hold names {arm.function!r} on the "
        f"stack it is judged on: {[_frames_of(d, arm, pid)[:8] for d in during_hold]}"
    )
    _print_gate_assertion(
        {"a_dump_meets_the_contract": bool(qualifying)},
        measured=gate_measured,
        witness=gate_witness,
    )
    assert qualifying, (
        "a dump named the hook but missed the contract (pid, outcome, mode, "
        "stall dating, threshold, or launch/completion order and window): "
        f"{json.dumps(naming_the_hook)[:3000]}"
    )
    _print_gate_assertion(
        {"canary_logged_before_the_press": bool(canaries)},
        measured=gate_measured,
        witness=gate_witness,
    )
    assert canaries, (
        f"no canary ({_CANARY_EVENT!r}) for pid {pid} before the first press; "
        "on a Yama scope >= 1 host a dumper that cannot read the server is only "
        "ever seen this way"
    )
    _print_gate_assertion(
        {"canary_dump_succeeded": canaries[-1].get("outcome") == "success"},
        measured=gate_measured,
        witness=gate_witness,
    )
    assert canaries[-1].get("outcome") == "success", (
        f"the canary dump of pid {pid} failed: {canaries[-1]}"
    )
