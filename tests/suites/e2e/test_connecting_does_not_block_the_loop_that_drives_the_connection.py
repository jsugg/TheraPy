"""Answering the first offer must not block the loop the connection runs on.

The app negotiates WebRTC over `POST /api/offer`, and aiortc drives ICE for that
same connection on the server's event loop. Anything that blocks that loop
therefore does not merely delay the answer — it stops the connection being
negotiated while the browser is waiting for it, and the browser gives up at its
own ten-second budget (`OFFER_BUDGET_MS`, `app.js`) with
"Connection failed. Check your network and try again."

The seam this test watches is the launch of the Pipecat pipeline. The launch
happens only once a negotiated peer is promoted — that is, only once ICE reports
`connected` — and it runs on the very loop the connection was just negotiated
on, inside `runtime._default_pipeline_runner`. The pipeline module used to be
imported synchronously there, on the loop, and a cold server imports that same
module concurrently from its startup warm-up — the runner then waited on the
interpreter's per-module import lock **on the event loop** until the warm-up
finished. The warm-up has been measured between 3.6 s and 17.2 s on one machine,
against a ten-second budget, which is why the resulting failure came and went
with load and read as flakiness.

The cost is not the subject here and neither is the budget. **Blocking the loop
that launched the pipeline is wrong whatever it costs**, so this test asserts on
the stall itself rather than on a duration, and cannot be satisfied by making
the pipeline start faster. The fix the gate guards is that the import behind the
launch goes to a worker thread (`asyncio.to_thread(_load_run_bot)`), so the
launch seam no longer holds the loop.

**Why the real-pipeline server (G-8).** The earlier gate ran against test-mode
servers, whose ICE never reaches `connected` server-side, so
`_default_pipeline_runner` never ran inside the observation window and the gate
was green by construction — indistinguishable from "no stall" and "no stall
because the seam never executed". Only the real-pipeline lane
(`real_voice_server` + a real-speaking browser) provably promotes a peer and
launches the runner, so it is the only server on which the seam this gate guards
actually runs.

**Launch liveness witness (G-8).** A test that never saw the runner execute
would see no stall and pass. So the window must contain the server's own record
of having launched the pipeline — `voice.pipeline_launched`, emitted by the
runner itself the moment it begins — and the stall watcher must be shown to be
running at all. Both are counted and printed before anything is asserted:
launched, stalls, and the stalls blamed on the launch path. Without the witness,
"no stall in the window" is indistinguishable from "no window" and from "no
launch".

**Watcher liveness witness (G-8, C2 S7i).** Since S7 the pipeline launches in a
conversation worker, and each worker runs its own stall watcher. "No stall" from
a process whose watcher is not running is blindness, so the process that logged
the launch (its `service.instance.id`) must also log `server.loop_liveness` — the
watcher's own heartbeat, every 20 beats — at or after its launch, inside the
window. Asserted before the subject, like the launch witness. Reddens when that
process logs no liveness by the window's end (mutation: the worker's watcher off).

**Observation window (G-17).** It opens at the byte offset of `server.log`
captured immediately before the page is told to connect, and closes when the
app reports it is listening, the server has logged a real pipeline launch, and
the launching process has logged its watcher's liveness after it (bounded
`_LIVENESS_LAG_MS` past the launch witness). The log is read from that offset
forward, never from the start of the file, so no record from startup — which
legitimately blocks, in its own thread — can enter it.

**What reddens this (G-8).** The deciding value is printed before it is
asserted on: `connectStalls`, every `event_loop.stalled` record in the window
blamed on the launch path (`runtime._default_pipeline_runner`), with the
operation it named and how long it held the loop.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import pytest
from playwright.sync_api import expect

from tests.utils.gate_marker import print_gate_assertion

if TYPE_CHECKING:
    from playwright.sync_api import Page

pytestmark = pytest.mark.e2e

#: How long the app is given to reach a settled, listening state. The same
#: ceiling the other journey tests use; this test is not about how long the
#: connection takes, only about what the server did to its loop while it ran.
_CONNECT_CEILING_MS = 60_000

#: The event the stall watcher writes, and the field naming what held the loop.
_STALL_EVENT = "event_loop.stalled"
_STALL_BLAME = "stalled_in"

#: The connection path this is about, matched as a prefix so the assertion
#: survives the line number in `stalled_in` moving.
_CONNECTION_PATH = "runtime._default_pipeline_runner"

#: The launch witness the runner emits the moment it begins, only reachable
#: after a negotiated peer is promoted. Used as the proof that the window held
#: a real pipeline launch, never as the subject.
_LAUNCHED = "voice.pipeline_launched"

#: Extra budget, after the app is listening, for the launched witness to land.
#: The launch is a promote seam that follows ICE-connected; it has never been
#: observed outside a comfortable margin of `listening`, but bounded rather
#: than assumed, so a pathological ordering cannot hang the gate.
_LAUNCH_LAG_MS = 20_000

#: The stall watcher's heartbeat, carrying the watched loop's process identity.
_LIVENESS = "server.loop_liveness"
_PROCESS = "service.instance.id"

#: Extra budget, after the launch witness, for the launching process's watcher
#: to report liveness. It does so every 20 beats: 0.25 s at the lane's 25 ms
#: poll (`isolated_server`), so this is twenty periods.
_LIVENESS_LAG_MS = 5_000


def _json_lines(text: str) -> list[dict[str, Any]]:
    """Every well-formed JSON object in `text`, one per line, others dropped."""
    parsed: list[dict[str, Any]] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped.startswith("{"):
            continue
        try:
            value = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            parsed.append(cast("dict[str, Any]", value))
    return parsed


def _read_from(path: Path, offset: int) -> str:
    """Read the log from `offset` forward, so the window cannot be widened."""
    with path.open("rb") as handle:
        handle.seek(offset)
        return handle.read().decode("utf-8", errors="replace")


def _wait_until(
    path: Path,
    window_start: int,
    holds: Callable[[list[dict[str, Any]]], bool],
    timeout_s: float,
) -> bool:
    """True once `holds` is true of the window's records, False at `timeout_s`."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if holds(_json_lines(_read_from(path, window_start))):
            return True
        time.sleep(0.25)
    return False


def _launched(window: list[dict[str, Any]]) -> bool:
    return any(line.get("event.name") == _LAUNCHED for line in window)


def _unwatched_launchers(window: list[dict[str, Any]]) -> list[object]:
    """Processes that logged a launch and no watcher liveness at or after it."""
    unwatched: list[object] = []
    for index, line in enumerate(window):
        if line.get("event.name") != _LAUNCHED:
            continue
        process = line.get(_PROCESS)
        if not any(
            later.get("event.name") == _LIVENESS and later.get(_PROCESS) == process
            for later in window[index:]
        ):
            unwatched.append(process)
    return unwatched


def _launch_is_watched(window: list[dict[str, Any]]) -> bool:
    return _launched(window) and not _unwatched_launchers(window)


# One marker per binding assert, printed ahead of it: no `finally` to print from.
_print_gate_assertion = partial(
    print_gate_assertion,
    "AC-13",
    "launching-the-pipeline-does-not-stall-the-loop-it-was-negotiated-on",
    start="server.log offset just before the page is told to connect",
    end=(
        "app reports listening, the server logged a pipeline launch, and the "
        "launching process logged its watcher's liveness after it"
    ),
)


def test_the_first_connection_does_not_block_the_loop_it_is_negotiated_on(
    speaking_page: Page,
    real_voice_server: str,
    real_voice_server_log_path: Path,
) -> None:
    page = speaking_page
    log_path = real_voice_server_log_path
    assert log_path.exists(), (
        f"the server's log is not at {log_path}, so nothing below is reading "
        "the instrument under test"
    )

    page.goto(f"{real_voice_server}/")
    history = page.locator("#history")
    if history.is_visible():
        history.click()

    # Prime the server via a separate tab, so the measured connection on `page`
    # starts against a clean server state.  Using two #session-new clicks on the
    # same page is fragile: the first click launches the pipeline, the second
    # must tear it down and start anew, but server-side the old peer connection
    # can still hold the relay path open and the second offer lands on a session
    # in flight — the measured window then logs zero events because no promote
    # seam ever fires.
    prime_page = page.context.new_page()
    prime_page.goto(f"{real_voice_server}/")
    prime_history = prime_page.locator("#history")
    if prime_history.is_visible():
        prime_history.click()
    prime_page.locator("#session-new").click()
    deadline_prime = time.monotonic() + 90.0
    while time.monotonic() < deadline_prime:
        if any(
            line.get("event.name") == _LAUNCHED
            for line in _json_lines(_read_from(log_path, 0))
        ):
            break
        time.sleep(0.25)
    print(f"[loop] primedWithLaunch={_LAUNCHED}")
    del deadline_prime
    prime_page.close()

    # An explicit default persona distinguishes this offer from priming in the
    # AC-13 mutation. Both connections still run the same persona.
    page.evaluate(
        """() => {
          const send = window.fetch.bind(window);
          window.fetch = (input, options) => send(
            typeof input === "string" && input.startsWith("/api/offer?new_session=1&")
              ? input + "&persona=luna" : input, options
          );
        }"""
    )

    # The window opens here: everything the startup and the priming connect did
    # to their own threads is behind this offset, and only what the measured
    # connection does is ahead of it.
    window_start = log_path.stat().st_size
    print(f"[loop] windowStart={window_start}")

    page.locator("#session-new").click()
    expect(page.locator("#status")).to_have_text(
        "listening", timeout=_CONNECT_CEILING_MS
    )

    # Close the window only once the promoted launch seam has run, so the
    # window provably contains the code under test. The app being "listening"
    # alone is a negotiate-time signal and would leave the window blind to the
    # launch that follows.
    launched_in_window = _wait_until(
        log_path, window_start, _launched, _LAUNCH_LAG_MS / 1000
    )
    # And only once the process that launched it has shown its watcher alive
    # past the launch, so "no stall" below is read from a watcher that ran.
    if launched_in_window:
        _wait_until(log_path, window_start, _launch_is_watched, _LIVENESS_LAG_MS / 1000)

    window = _json_lines(_read_from(log_path, window_start))
    stalls = [line for line in window if line.get("event.name") == _STALL_EVENT]
    connect_stalls = [
        line
        for line in stalls
        if str(line.get(_STALL_BLAME, "")).startswith(_CONNECTION_PATH)
    ]

    launchers = [
        line.get(_PROCESS) for line in window if line.get("event.name") == _LAUNCHED
    ]
    unwatched = _unwatched_launchers(window)
    liveness_by_process = {
        str(process): sum(
            1
            for line in window
            if line.get("event.name") == _LIVENESS and line.get(_PROCESS) == process
        )
        for process in launchers
    }
    print(f"[loop] windowLines={len(window)} launched={launched_in_window}")
    print(f"[loop] launchers={launchers} livenessInWindow={liveness_by_process}")
    print(f"[loop] stalls={len(stalls)} connectStalls={len(connect_stalls)}")
    print("[loop] stallSource=seam-scoped watchdog (heartbeat-fd/select)")
    for line in connect_stalls:
        print(
            f"[loop] blocked {line.get('duration_ms')}ms in "
            f"{line.get(_STALL_BLAME)!r}"
        )

    gate_measured: dict[str, object] = {
        "window_lines": len(window),
        "launchers": launchers,
        "liveness_in_window": liveness_by_process,
        "unwatched_launchers": unwatched,
        "stalls": len(stalls),
        "connect_stalls": [
            {
                "duration_ms": line.get("duration_ms"),
                _STALL_BLAME: line.get(_STALL_BLAME),
            }
            for line in connect_stalls
        ],
    }
    gate_witness: dict[str, object] = {
        "server": real_voice_server,
        "window_start": window_start,
        "launch_trace_ids": [
            line.get("trace_id")
            for line in window
            if line.get("event.name") == _LAUNCHED
        ],
    }
    # Liveness: the window really covers a pipeline launch on the negotiation
    # path. Asserted before the subject, because a window in which the runner
    # never executed makes "no stall" vacuous.
    _print_gate_assertion(
        {"pipeline_launched_in_window": launched_in_window},
        measured=gate_measured,
        witness=gate_witness,
    )
    assert launched_in_window, (
        f"the app was listening but the server logged no {_LAUNCHED!r} inside "
        "the window, so no promoted peer launched the pipeline this run — "
        "'no stall' would be vacuous. Window held "
        f"{len(window)} lines: {json.dumps(window, sort_keys=True)[:2000]}"
    )

    # Liveness of the instrument: the launching process's own watcher was
    # running past the launch. A process with its watcher off logs no stall
    # whatever its loop does, so its "no stall" would be blind (C2 S7i).
    _print_gate_assertion(
        {"launching_process_watcher_live_in_window": not unwatched},
        measured=gate_measured,
        witness=gate_witness,
    )
    assert not unwatched, (
        f"the process(es) {unwatched!r} launched the pipeline in the window but "
        f"logged no {_LIVENESS!r} at or after the launch within "
        f"{_LIVENESS_LAG_MS} ms, so no stall watcher was watching the loop the "
        "launch ran on — 'no stall' would be blind. Liveness records per "
        f"launching process in the window: {liveness_by_process!r}"
    )

    _print_gate_assertion(
        {"no_stall_blamed_on_the_launch_path": not connect_stalls},
        measured=gate_measured,
        witness=gate_witness,
    )
    assert not connect_stalls, (
        "launching the pipeline blocked the event loop that had just "
        "negotiated that very connection. aiortc drives ICE on this loop, so "
        "for as long as it is held the peer hears nothing — and the browser "
        "abandons the offer at its own ten-second budget and tells the owner "
        "to check their network. The blame field names the launch path itself "
        "(`_default_pipeline_runner`), which used to import the Pipecat "
        "pipeline module synchronously on the loop and wait there for the "
        "per-module import lock that startup's own warm-up thread was holding. "
        "Blocking here is wrong however long it lasts. Recorded: "
        f"{json.dumps(connect_stalls, sort_keys=True)[:2000]}"
    )
