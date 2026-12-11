"""A server error must be reported with the place it failed and the path it was on.

AC-15 is about instruments, not about features: every diagnostic instrument is
verified against a synthetic instance of the failure it targets, and an
instrument that stops one step short of that failure is the finding. Three such
blind spots are already recorded in the spec. This is the fourth, and it is the
one that blocked a live investigation rather than a hypothetical one.

A voice run left a bare error bubble on screen reading "Connection failed. Check
your network and try again.", and the browser console carried
`[resumable session probe failed] SyntaxError: Unexpected token 'I', "Internal
S"...` — the app had asked `GET /api/resumable`, and the server had answered a
plain-text `Internal Server Error` instead of JSON. That is a server-side
exception on a read-only endpoint, and the structured log is the only place it
could have been explained.

It was not explained. `RootPolicyFilter` classifies a third-party record, copies
the exception's class name onto `record.error_type`, and then sets
`record.exc_info = None` — so `BroadJsonFormatter` never reaches the branch that
would render a stack, because that branch is guarded by the `exc_info` the
filter has just discarded (and by `owned_failure`, which a third-party record is
never given). Nothing anywhere in the fixed field set names the request either.
What survives is one line saying that a `DatabaseError` happened somewhere, on
something. Which line raised it, and which endpoint was being served, are both
computed on the way to the log and thrown away.

So the log records that a failure occurred and destroys the two facts that would
let anyone act on it. That is the AC-15 pattern exactly: an instrument built by
someone reasoning about the failure mode, stopping one step short of it.

This test provokes a real instance of that same failure — the database file
under a running server is replaced with bytes that are not a database, which is
real filesystem state and not a stand-in for anything — asks the shipped page to
make the same `GET /api/resumable` the app makes on load, and then reads the
server's own structured log.

**Observation window (G-17).** It opens at the byte offset of `server.log`
captured immediately before the database is corrupted, and closes when the page
has received its response and at most `LOG_DRAIN_S` further seconds of polling
have passed. Neither assertion below may see a line written outside it: the log
is read from that offset forward, never from the start of the file.

**How the candidate lines are chosen (G-8).** By `severity`, which is not a
property either assertion tests. Selecting them by "has a stack" and then
asserting that they have one would be a predicate tested against a set chosen by
that predicate.

**Liveness witness (G-8).** Before the window opens, the log must already
contain at least one well-formed JSON line. Without it, a report of "no stack
anywhere" is indistinguishable from reading the wrong file, or from a server
whose logging never started — and the reader could not tell which.

**What reddens this (G-8).** The two deciding values are printed by the test
before it asserts on them: `stackFrames` and `pathField`. `stackFrames=0` means
the log cannot say where the failure was; `pathField=None` means it cannot say
what was being served. Either one is red.
"""

from __future__ import annotations

import json
import time
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import pytest

from tests.utils import container_files
from tests.utils.gate_marker import print_gate_assertion

if TYPE_CHECKING:
    from playwright.sync_api import Page

pytestmark = pytest.mark.e2e

#: How long the server's log may take to carry a line that the request already
#: proved was written. The response is the synchronisation point — the failure
#: has happened by the time the page holds a status — so this covers only the
#: handler's own flush, and a line that has not landed within it is absent.
LOG_DRAIN_S = 10.0

#: How often to re-read the log while draining. Not a sleep used as
#: synchronisation: the loop exits on the observable state (a line at ERROR in
#: the window), and this only bounds how hard it spins while waiting for it.
LOG_POLL_S = 0.1

#: The endpoint the app probes on load, and the one observed answering a plain
#: `Internal Server Error`. `app.js` fetches it same-origin, which is why the
#: page issues the request here rather than the test process.
PROBED_PATH = "/api/resumable"

#: Severities that mean the server is reporting a failure of its own. This is
#: the selection predicate, deliberately disjoint from what is asserted.
FAILURE_SEVERITIES = frozenset({"ERROR", "CRITICAL"})

#: Bytes that are definitely not a SQLite database. The header SQLite checks is
#: the first sixteen, so anything that is not `SQLite format 3\0` will do; this
#: says out loud what it is for the benefit of whoever finds the file.
NOT_A_DATABASE = b"this file is deliberately not a database\n" * 64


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


def _corrupt_the_database(data_dir: Path) -> Path:
    """Replace the running server's database with bytes that are not one.

    The write-ahead log and its shared-memory index are removed rather than
    left behind, because SQLite can serve a readable page out of a stale WAL
    and the point here is that the next read raises.
    """
    database = data_dir / "therapy-v2.db"
    assert database.exists(), (
        f"the server never created its database at {database}, so corrupting it "
        "would prove nothing about how a failure to read it is reported"
    )
    for companion in ("therapy-v2.db-wal", "therapy-v2.db-shm"):
        (data_dir / companion).unlink(missing_ok=True)
    container_files.write_bytes(database, NOT_A_DATABASE)
    return database


# One marker per binding assert, printed ahead of it: no `finally` to print from.
_print_gate_assertion = partial(
    print_gate_assertion,
    "AC-15",
    "a-server-error-is-logged-with-its-stack-and-its-route",
    start="server.log offset just before the database is corrupted",
    end="the probe's response + at most LOG_DRAIN_S of log polling",
)


@pytest.mark.browser_process_isolated
def test_a_server_error_is_logged_with_its_stack_and_its_request_path(
    full_user_journey_server: str,
    full_user_journey_page: Page,
    full_user_journey_data_dir: Path,
) -> None:
    log_path = full_user_journey_data_dir / "server.log"
    assert log_path.exists(), (
        f"the server's log is not at {log_path}, so nothing below is reading "
        "the instrument under test"
    )

    # Liveness witness: the capture is working before the window opens, so an
    # empty result later is the instrument's silence and not the reader's.
    before = _json_lines(log_path.read_text(encoding="utf-8", errors="replace"))
    assert before, (
        "the server log carries no structured line at all before the failure is "
        "provoked, so this test cannot tell a log that omits the stack from a "
        "log it is not reading — "
        f"{log_path} holds {log_path.stat().st_size} bytes"
    )
    print(f"[ac15] livenessWitness={len(before)} structured lines before the window")

    window_start = log_path.stat().st_size
    corrupted = _corrupt_the_database(full_user_journey_data_dir)
    print(f"[ac15] windowStart={window_start} corrupted={corrupted}")

    full_user_journey_page.goto(full_user_journey_server, wait_until="domcontentloaded")
    probe = full_user_journey_page.evaluate(
        """async (path) => {
            const response = await fetch(path, { cache: "no-store" });
            return { status: response.status, body: (await response.text()).slice(0, 200) };
        }""",
        PROBED_PATH,
    )
    status = int(cast("int", cast("dict[str, Any]", probe)["status"]))
    print(
        f"[ac15] probeStatus={status} probeBody={cast('dict[str, Any]', probe)['body']!r}"
    )

    # The provocation is a precondition, not the finding. If the request
    # succeeded, no failure was reported and the assertions below would pass or
    # fail on nothing at all.
    assert status == 500, (
        f"{PROBED_PATH} answered {status}, so the server never met the failure "
        "this test exists to watch it report — the synthetic instance did not "
        f"happen: {cast('dict[str, Any]', probe)['body']!r}"
    )

    deadline = time.monotonic() + LOG_DRAIN_S
    failures: list[dict[str, Any]] = []
    while True:
        window = _json_lines(_read_from(log_path, window_start))
        failures = [
            line for line in window if str(line.get("severity")) in FAILURE_SEVERITIES
        ]
        if failures or time.monotonic() >= deadline:
            break
        time.sleep(LOG_POLL_S)

    print(f"[ac15] windowLines={len(window)} failureLines={len(failures)}")
    for line in failures:
        print(f"[ac15] failure={json.dumps(line, sort_keys=True)}")

    gate_witness: dict[str, object] = {
        "server": full_user_journey_server,
        "window_start": window_start,
        "probe_status": status,
        "failure_trace_ids": [line.get("trace_id") for line in failures],
    }
    _print_gate_assertion(
        {"server_logged_the_failure": bool(failures)},
        measured={"window_lines": len(window), "failure_lines": len(failures)},
        witness=gate_witness,
    )
    assert failures, (
        "the server answered 500 and its structured log reported nothing at "
        f"ERROR or above within {LOG_DRAIN_S:g}s — the request failed and the "
        f"instrument said nothing at all. Window held {len(window)} lines: "
        f"{json.dumps(window, sort_keys=True)[:2000]}"
    )

    # The two deciding values, emitted before they are asserted on.
    stack_frames = max(
        len(cast("list[object]", line.get("stack") or [])) for line in failures
    )
    # Scope the path to the owned `http.request.unhandled` event AC-15 builds. A
    # sibling instrument (`api.request`, AC-12's request span) also records
    # `http.route` for the same endpoint, so scanning the whole window would
    # report the path incidentally and defeat the spec-required path-only mutation.
    path_field = next(
        (
            str(line["http.route"])
            for line in failures
            if line.get("event.name") == "http.request.unhandled"
            and PROBED_PATH in str(line.get("http.route", ""))
        ),
        None,
    )
    print(f"[ac15] stackFrames={stack_frames} pathField={path_field!r}")

    gate_measured: dict[str, object] = {
        "stack_frames": stack_frames,
        "path_field": path_field,
    }
    _print_gate_assertion(
        {"failure_carries_a_stack": stack_frames > 0},
        measured=gate_measured,
        witness=gate_witness,
    )
    assert stack_frames > 0, (
        "the server reported a failure without saying where it happened: the "
        "record carries the exception's class and no stack, because "
        "`RootPolicyFilter` discards `exc_info` before `BroadJsonFormatter` "
        "reaches the branch that would render one. A reader is left knowing "
        "that a request raised, with no line to look at. Reported: "
        f"{json.dumps(failures, sort_keys=True)[:2000]}"
    )
    _print_gate_assertion(
        {"failure_names_the_route": path_field is not None},
        measured=gate_measured,
        witness=gate_witness,
    )
    assert path_field is not None, (
        f"the server reported a failure without naming the request it was "
        f"serving, so {PROBED_PATH} raising is indistinguishable in the log "
        "from any other endpoint raising — the fixed field set has no place to "
        "put the route, and the record is discarded before anything could. "
        f"Reported: {json.dumps(failures, sort_keys=True)[:2000]}"
    )
