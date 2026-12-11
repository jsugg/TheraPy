"""An inference loop that stops answering is replaced, and the next turn is served.

Every turn's speech is recognised and spoken by the inference service, a process
the server starts. Before per-process supervision a native hold of its loop was
noticed by nobody until the client's 120 s request deadline ran out, and nothing
replaced the process then either. The server's `InferenceSupervisor` now asks the
warm service `hello` on a cadence; after the configured misses in a row it kills
the service's process group and starts a replacement, and readiness says the
speech models are unavailable from the first miss until the replacement is warm.

**Topology (real e2e).** The image's `CMD` — `scripts/watchdog.py` — supervises
the real-pipeline server, which starts the real inference service; a real
browser speaks a real recording for the turn that follows.

**Fault.** The test-only route `/api/testing/inference-stall-fault`
(`THERAPY_E2E_STALL_FAULT=1` only) has the service hold the GIL on its loop
thread in `usleep` for 40 s — past the shipped liveness budget: three missed
`hello`s of 5 s each, the first asked up to one 2 s interval into the hold. The
service logs an `inference.stall_fault` witness when the hold starts; it never
logs the end, because it is killed first, and the route reports the lost
service as `502 inference_lost`.

**Observation windows (G-17).** Liveness: from the log offset taken before the
hold to readiness reporting `inference: ready` again, `/ready` sampled every
0.1 s throughout. Turn: from the log offset taken before the page connects
again to the server's record that the reply was archived.

**Pass.** The hold was cut short (502 `inference_lost`, a start witness and no
end witness); one `inference.unresponsive` with `outcome: killed` after the
start witness, at the shipped three misses, at least their 15 s since the last
answer; readiness went `unresponsive`, then `restarting`, then `ready`; the next
`hello` names a new pid; the supervisor's inference monitor proved its dumper
against that pid (a successful canary with `role: "inference"`); and the next
turn's recognition and synthesis were both served successfully by a process
instance other than the held one and the one serving the voice, with nothing
served by the held one.

**Reddening values (G-8), printed before any assertion:** the route's status and
body; the witnesses; every `inference.unresponsive`; the readiness sequence;
both pids; the canaries; every `inference.request` of the turn with its
instance. RED before liveness: the hold completes (200) and nothing is replaced.
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import pytest
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
from playwright.sync_api import expect

from tests.suites.e2e.carrier_guards import reply_observation_ms
from tests.suites.e2e.inference_fault import (
    hold_the_inference_loop,
    inference_hello,
    readiness,
    records,
)
from tests.utils.gate_marker import GateMarker

if TYPE_CHECKING:
    from playwright.sync_api import Page

pytestmark = pytest.mark.e2e

#: The contract under test, spelled here rather than imported from what it judges.
_HOLD_EVENT: Final = "inference.stall_fault"
_UNRESPONSIVE_EVENT: Final = "inference.unresponsive"
_CANARY_EVENT: Final = "event_loop.stall_dump.ready"
_REQUEST_EVENT: Final = "inference.request"

#: The shipped liveness: `hello` every 2 s, 5 s to answer, three misses.
_SHIPPED_MISSES: Final = 3
_SHIPPED_DEADLINE_MS: Final = 5_000
#: Past the budget (2 s + 3 x 5 s) with room to spare, inside the route's cap.
_HOLD_S: Final = 40.0
#: The replacement reads every speech model in again.
_RECOVERY_CEILING_S: Final = 180.0
_CANARY_CEILING_S: Final = 30.0

_CONNECT_CEILING_MS: Final = 60_000
_SPEAKING_MS: Final = 6_500
_ANSWER_BUDGET_MS: Final = reply_observation_ms()


def _changes(values: list[str]) -> list[str]:
    return [
        value
        for index, value in enumerate(values)
        if values[index - 1 : index] != [value]
    ]


def _in_order(sequence: list[str], expected: list[str]) -> bool:
    """Whether `expected` occurs in `sequence` in order, gaps allowed."""
    remaining = iter(sequence)
    return all(any(item == wanted for item in remaining) for wanted in expected)


class _ReadinessSampler(threading.Thread):
    """`/ready`'s `inference` line, every change of it, until stopped."""

    def __init__(self, server: str) -> None:
        super().__init__(name="inference-readiness-sampler", daemon=True)
        self._server = server
        self._stopped = threading.Event()
        self.seen: list[str] = []

    def run(self) -> None:
        while not self._stopped.is_set():
            try:
                state = str(readiness(self._server).get("inference"))
            except OSError:
                state = "unreachable"
            if not self.seen or self.seen[-1] != state:
                self.seen.append(state)
            self._stopped.wait(0.1)

    def stop(self) -> None:
        self._stopped.set()
        self.join(timeout=15)


def _log_offset(path: Path) -> int:
    with path.open("rb") as log:
        log.seek(0, os.SEEK_END)
        return log.tell()


def _say_the_sentence(page: Page) -> None:
    box = page.locator("#mic").bounding_box()
    assert box is not None, "the microphone button was not on screen to press"
    page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    page.mouse.down()
    page.wait_for_timeout(_SPEAKING_MS)
    page.mouse.up()


def _await(predicate: Callable[[], bool], ceiling_s: float) -> bool:
    deadline = time.monotonic() + ceiling_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.25)
    return bool(predicate())


def test_an_inference_loop_that_stops_answering_is_replaced_before_the_next_turn(
    speaking_page: Page,
    supervised_fault_server: str,
    supervised_fault_server_log_path: Path,
) -> None:
    page = speaking_page
    server = supervised_fault_server
    log_path = supervised_fault_server_log_path
    assert log_path.exists(), f"the supervised server's log is not at {log_path}"
    page.goto(f"{server}/")
    history = page.locator("#history")
    if history.is_visible():
        history.click()

    before = inference_hello(server)
    held_pid = int(before["pid"])
    assert before["warm"] is True, f"the service was not warm to begin with: {before}"
    assert readiness(server).get("inference") == "ready"

    liveness_start = _log_offset(log_path)
    sampler = _ReadinessSampler(server)
    sampler.start()
    try:
        status, body = hold_the_inference_loop(server, "sleeping", _HOLD_S)
        recovered = _await(
            lambda: (
                bool(sampler.seen)
                and sampler.seen[-1] == "ready"
                and "restarting" in sampler.seen
            ),
            _RECOVERY_CEILING_S,
        )
    finally:
        sampler.stop()
    after = inference_hello(server)
    new_pid = int(after["pid"])

    def canaries() -> list[dict[str, Any]]:
        return [
            record
            for record in records(log_path, liveness_start)
            if record.get("event.name") == _CANARY_EVENT
            and record.get("role") == "inference"
            and record.get("pid") == new_pid
        ]

    _await(lambda: bool(canaries()), _CANARY_CEILING_S)
    window = records(log_path, liveness_start)
    witnesses = [record for record in window if record.get("event.name") == _HOLD_EVENT]
    started = [record for record in witnesses if record.get("outcome") == "started"]
    unresponsive = [
        (index, record)
        for index, record in enumerate(window)
        if record.get("event.name") == _UNRESPONSIVE_EVENT
    ]
    started_at = next(
        (
            index
            for index, record in enumerate(window)
            if record.get("event.name") == _HOLD_EVENT
            and record.get("outcome") == "started"
        ),
        len(window),
    )
    killed = [
        record
        for index, record in unresponsive
        if record.get("outcome") == "killed" and index > started_at
    ]
    held_instance = started[0].get("service.instance.id") if started else None

    turn_start = _log_offset(log_path)
    page.locator("#session-new").click()
    expect(page.locator("#status")).to_have_text(
        "listening", timeout=_CONNECT_CEILING_MS
    )
    already = page.locator(".msg.assistant").count()
    _say_the_sentence(page)
    try:
        page.wait_for_function(
            "(already) => document.querySelectorAll('.msg.assistant').length > already",
            arg=already,
            timeout=_ANSWER_BUDGET_MS,
        )
    except PlaywrightTimeoutError:
        raise AssertionError(
            "I spoke after the replacement and was never answered; a lane failure "
            "or a replacement that cannot serve, but not a pass"
        ) from None
    archived = _await(
        lambda: any(
            record.get("event.name") == "voice.reply_archived"
            for record in records(log_path, turn_start)
        ),
        _ANSWER_BUDGET_MS / 1000,
    )
    turn = records(log_path, turn_start)
    serving = {
        record.get("service.instance.id")
        for record in turn
        if record.get("event.name") == "voice.offer"
    }
    served = [
        {
            "operation": record.get("operation"),
            "instance": record.get("service.instance.id"),
            "outcome": record.get("outcome"),
        }
        for record in turn
        if record.get("event.name") == _REQUEST_EVENT
    ]

    print(f"[liveness] route status={status} body={json.dumps(body)[:500]}")
    print(
        f"[liveness] witnesses={[(w.get('outcome'), w.get('monotonic_ns')) for w in witnesses]}"
    )
    print(
        "[liveness] unresponsive="
        f"{[(r.get('outcome'), r.get('count'), r.get('duration_ms')) for _, r in unresponsive]}"
    )
    print(f"[liveness] readiness={sampler.seen} recovered={recovered}")
    print(f"[liveness] held_pid={held_pid} new_pid={new_pid} after={after}")
    print(f"[liveness] canaries={json.dumps(canaries())[:1000]}")
    print(
        f"[liveness] held_instance={held_instance} serving={sorted(map(str, serving))} "
        f"archived={archived} served={served}"
    )

    gate = GateMarker(
        "AC-15",
        "unresponsive-inference-loop-replaced-before-next-turn",
        start="inference stall fault requested",
        end="next turn reply archived on replacement process",
        server=server,
        held_pid=held_pid,
        new_pid=new_pid,
    )
    gate.measured.update(
        hold_status=status,
        recovered=recovered,
        archived=archived,
    )
    gate.record({"hold_cut_short_with_502": status == 502})
    assert status == 502, (
        f"the {_HOLD_S} s hold was answered ({status}) instead of being cut short by "
        "a replacement: the frozen service was never replaced"
    )
    reason_lost = body.get("detail") == {"reason": "inference_lost"}
    gate.record({"hold_body_reason_inference_lost": reason_lost})
    assert reason_lost, body
    one_start_witness = len(started) == 1
    gate.record({"hold_start_witnessed": one_start_witness})
    assert one_start_witness, f"the hold's start witness is missing: {witnesses}"
    not_run_to_end = not [w for w in witnesses if w.get("outcome") == "ended"]
    gate.record({"hold_not_run_to_end": not_run_to_end})
    assert not_run_to_end, (
        "the hold ran to its end, so the service was not killed during it"
    )
    one_killed = len(killed) == 1
    gate.record({"unresponsive_killed_logged": one_killed})
    assert one_killed, (
        f"expected one {_UNRESPONSIVE_EVENT!r} 'killed' after the hold started: "
        f"{[r for _, r in unresponsive]}"
    )
    miss_count_ok = killed[0].get("count") == _SHIPPED_MISSES
    gate.record({"killed_miss_count_matches_shipped": miss_count_ok})
    assert miss_count_ok, (
        f"kill report: {killed[0]!r}, expected {_SHIPPED_MISSES} misses"
    )
    duration_ok = (
        float(killed[0].get("duration_ms") or 0)
        >= _SHIPPED_MISSES * _SHIPPED_DEADLINE_MS
    )
    gate.record({"killed_duration_at_least_budget": duration_ok})
    assert duration_ok, (
        f"kill report: {killed[0]!r}, expected >= {_SHIPPED_MISSES * _SHIPPED_DEADLINE_MS} ms"
    )
    gate.record({"readiness_recovered": recovered})
    assert recovered, f"readiness never came back to ready: {sampler.seen}"
    transition_ok = _in_order(
        _changes(sampler.seen), ["unresponsive", "restarting", "ready"]
    )
    gate.record({"readiness_transition_order": transition_ok})
    assert transition_ok, (
        f"readiness did not go unresponsive -> restarting -> ready: {sampler.seen}"
    )
    pid_changed = new_pid != held_pid
    gate.record({"replacement_pid_distinct": pid_changed})
    assert pid_changed, "the next hello came from the held process"
    replacement_warm = after["warm"] is True
    gate.record({"replacement_warm": replacement_warm})
    assert replacement_warm, after
    proven = canaries()
    gate.record({"replacement_canaried": bool(proven)})
    assert proven, f"the supervisor's inference monitor never ran a canary on {new_pid}"
    canary_succeeded = proven[-1].get("outcome") == "success"
    gate.record({"replacement_canary_succeeded": canary_succeeded})
    assert canary_succeeded, (
        f"the supervisor's inference monitor could not read pid {new_pid}: {proven[-1]}"
    )
    gate.record({"held_instance_recorded": held_instance is not None})
    assert held_instance is not None
    gate.record({"next_turn_reply_archived": archived})
    assert archived, (
        "the reply was never archived, so its synthesis is not in the window"
    )
    elsewhere = {
        str(entry["operation"])
        for entry in served
        if entry["instance"] not in serving
        and entry["instance"] != held_instance
        and entry["outcome"] == "success"
    }
    served_by_replacement = {"transcribe", "synthesize"} <= elsewhere
    gate.record({"next_turn_served_by_replacement": served_by_replacement})
    assert served_by_replacement, (
        "the next turn was not both recognised and spoken by the replacement: "
        f"served {served}"
    )
    none_by_killed = not [
        entry for entry in served if entry["instance"] == held_instance
    ]
    gate.record({"killed_process_served_nothing": none_by_killed})
    assert none_by_killed, "the killed process served part of the next turn"
    gate.emit()
