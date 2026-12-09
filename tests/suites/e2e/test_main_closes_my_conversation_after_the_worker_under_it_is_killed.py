"""Main closes my conversation after the worker under it is killed (C2 T14 fallback).

C2 S7i, R26/R27. A worker's death leaves its conversation's closing to main: past the
grace, with no worker to run it, main finalizes the session on its own event loop
(`voice.session_closing outcome=started_here`, `FinalizesHere.start`) and logs
`voice.session_closed`. R27 moves that fallback off main's loop if, inside that
window, main stalls >= 100 ms or a concurrent offer's AC-12 segment exceeds 500 ms.
R27a removed the per-call TLS context build that tripped it. This carrier gates that
main closes the session and RECORDS both numbers (`[t14]`); R27's trigger is read
from them (R27b).

Why main's stall is recorded, not gated (R27b): gated at < 100 ms in R27a's round,
it passed at the unfixed base with `max_stall_ms=0.0`; the mutation restoring a TLS
context per client passed once with no record and went RED once only on an
environmental stall (`runners.run:118 on_cpu=1.067 ... syscalls=futex:1`, a worker
stalled 125 ms at the same instant, no LLM call near it). The stall watcher's 100 ms
floor sits above a ~50 ms TLS build, so the gate missed the regression and caught
host-wide noise. The cause is guarded by the deterministic
`tests/suites/integration/test_an_llm_call_builds_no_tls_context_on_the_loop.py`.

Real Chrome and real models on `lifecycle_fault_server` (H5), two workers: the
SIGKILL needs a stack of its own, as the shared `real_voice_server` would respawn the
killed worker beside later tests, and H1 keeps this one apart. P1 says U and is
answered; its worker is killed. P1 is silenced first rather than closed (a closing
page announces owner-left with no page id, and P1 would otherwise reconnect into S on
its own), so nothing resumes S. A second page, loaded after the kill and not yet
connected, starts a new conversation the moment main starts the fallback: the
concurrent offer whose AC-12 segments are printed.

**Preconditions, else VOID.** Both workers quiescent (H7). Main's loop watcher alive
past the window: a `server.loop_liveness` from main after `voice.session_closed`
(the positive witness for both loop measurements).

**Observation windows (G-17).**
- `main_started_the_closing`: from the SIGKILL to S's `voice.session_closing
  outcome=started_here`, <= 60 s (5 s grace, the store read, slack). Reddens on no
  such record (no closing owed, or one run elsewhere).
- `session_closed`: from that record to S's `voice.session_closed`, <= 480 s (a real
  summary, distillation, recap and title by the capped local model, each behind the
  owner's live conversation; one pass measured past 300 s). Reddens on none.
- `store_reads_closed`: S's row read through the app after that record. Reddens on
  `ended_at` null.

**Recorded, not gated** (the window is `[started_here, session_closed]`, by each
record's own `timestamp`; main's records by its `service.instance.id`):
- `max_stall_ms` / `total_stall_ms` / `stall_suppressed_count`: main's
  `event_loop.stalled` records whose span `[timestamp - duration_ms, timestamp]`
  overlaps the window. LOWER BOUNDS: within 30 s the watcher's rate limiter
  suppresses a stall below 2x the last one it passed (the next record carries
  `suppressed_count`), and it records nothing under its 100 ms floor.
- `liveness_max_gap_ms` / `liveness_excess_ms`: the gaps between main's consecutive
  `server.loop_liveness` records (not rate-limited) that overlap the window, the
  latter summed past the nominal gap (the median gap before the window).
- `concurrent_dc_open_to_listening_ms`: the second page's AC-12 segment.

**RED (G-14).** Mutation: `SessionClosings.worker_died` asks nothing (a T14 owes no
closing) -> no `started_here` -> `main_started_the_closing` RED.
"""

from __future__ import annotations

import json
import statistics
import time
import urllib.request
from collections.abc import Callable
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any, Final, cast

import pytest
from playwright.sync_api import Page, expect

from tests.suites.e2e.carrier_guards import reply_observation_s
from tests.suites.e2e.inference_fault import records
from tests.suites.e2e.lifecycle_carriers import (
    OfferLog,
    await_quiescence,
    peer_id,
    say_one_turn,
    silence_page,
    void_carrier,
    wait_for_stored_answers,
    wait_until_accepted,
)
from tests.suites.e2e.test_my_answer_survives_the_worker_under_my_conversation_being_killed import (
    _kill,  # pyright: ignore[reportPrivateUsage]
    _warm_record,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.e2e.test_my_reconnection_stalls_while_my_message_is_being_understood import (
    _control_events,  # pyright: ignore[reportPrivateUsage]
    _first_send_duration,  # pyright: ignore[reportPrivateUsage]
    _instrument,  # pyright: ignore[reportPrivateUsage]
    _print_segments,  # pyright: ignore[reportPrivateUsage]
    _wait_for_segments,  # pyright: ignore[reportPrivateUsage]
    _wait_for_server_event,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.e2e.voice_helpers import (
    current_session_id,
    open_empty_conversation,
    process_identities,
)
from tests.utils.deadline import declared_wait
from tests.utils.gate_marker import print_gate_assertion
from tests.utils.page_waits import BROWSER_COMMAND_TIMEOUT_S
from tests.utils.server_events import JsonRecord, ServerEventCursor

pytestmark = [pytest.mark.e2e, pytest.mark.lifecycle_carrier]

_WORKERS: Final = 2
#: A real decode and the capped model's answer, on a shared box.
_ANSWERED_WITHIN_S: Final = reply_observation_s()
#: The 5 s reconnect grace, main's store read off the loop, and slack.
_CLOSING_STARTS_WITHIN_S: Final = 60.0
#: Summary, distillation (extract, graduate), recap and title: one capped local
#: model call each at least, every one behind the owner's live conversation
#: (`generate_session_artifacts`). Measured past 300 s; the most the lane's hang
#: ceiling leaves (`e2e_test_deadline`, `lifecycle_carrier`).
_CLOSED_WITHIN_S: Final = 480.0
#: A server event's way into the log.
_EVENT_WITHIN_S: Final = 30.0
_AC: Final = "C2-T14-fallback"
_CLAIM: Final = "main-closes-a-conversation-whose-worker-was-killed"
_CREATE_LABEL: Final = "t14-fallback-concurrent-create"
_TIMESTAMP_FORMAT: Final = "%Y-%m-%dT%H:%M:%S.%fZ"

_closing_gate = partial(
    print_gate_assertion,
    _AC,
    _CLAIM,
    start="SIGKILL of the worker hosting S",
    end="S's voice.session_closing outcome=started_here (<= 60 s)",
)
_closed_gate = partial(
    print_gate_assertion,
    _AC,
    _CLAIM,
    start="S's voice.session_closing outcome=started_here",
    end="S's voice.session_closed (<= 480 s), then S's row read through the app",
)


def _intake_completed(server: str, session: str, turn: str) -> bool:
    """Whether U's intake reads `completed` within the answer's bound: its reply's
    words and voice both stored."""
    with declared_wait(_ANSWERED_WITHIN_S + 10.0, "U's intake completed"):
        deadline = time.monotonic() + _ANSWERED_WITHIN_S
        while time.monotonic() < deadline:
            with urllib.request.urlopen(  # noqa: S310
                f"{server}/api/sessions/{session}", timeout=10.0
            ) as response:
                payload = cast("dict[str, object]", json.loads(response.read()))
            intakes = cast("list[dict[str, object]]", payload.get("voice_intakes") or [])
            if any(
                row.get("turn_id") == turn and row.get("status") == "completed"
                for row in intakes
            ):
                return True
            time.sleep(0.5)
        return False


def _at(record: JsonRecord) -> datetime:
    """A record's own wall-clock stamp (`BroadJsonFormatter`), in UTC."""
    return datetime.strptime(cast(str, record["timestamp"]), _TIMESTAMP_FORMAT).replace(
        tzinfo=UTC
    )


def _ms(later: datetime, earlier: datetime) -> float:
    return (later - earlier).total_seconds() * 1000


def _wait_or_none(
    cursor: ServerEventCursor, timeout: float, **fields: object
) -> JsonRecord | None:
    """The first matching record, or None when none came within `timeout`."""
    try:
        return cursor.wait_for_fields(fields, timeout=timeout).record
    except TimeoutError:
        return None


def _prepare_a_second_device(page: Page, server: str) -> OfferLog:
    """Load the app on another device, instrumented, without connecting it."""
    offers = OfferLog.watch(page)
    _instrument(page)
    page.goto(f"{server}/")
    history = page.locator("#history")
    if history.is_visible():
        history.click()
    expect(page.locator("#session-new")).to_be_visible()
    return offers


def _start_a_new_conversation(page: Page) -> None:
    page.evaluate(
        """label => {
          const measurement = {
            label,
            operation: 'conversation_create',
            create: performance.now(),
            trigger_state: 'fired',
          };
          window.__measurements.push(measurement);
          window.__activeMeasurement = measurement;
          document.querySelector('#session-new').click();
        }""",
        _CREATE_LABEL,
    )


def _main_stalls(
    window: list[dict[str, Any]], main: str, start: datetime, end: datetime
) -> list[dict[str, object]]:
    """Main's stall records whose span overlaps `[start, end]`."""
    overlapping: list[dict[str, object]] = []
    for record in window:
        if (
            record.get("event.name") != "event_loop.stalled"
            or record.get("service.instance.id") != main
        ):
            continue
        duration = record.get("duration_ms")
        if not isinstance(duration, int | float):
            continue
        ended = _at(record)
        began_ms = _ms(ended, start) - float(duration)
        if ended >= start and began_ms <= _ms(end, start):
            overlapping.append(
                {
                    "timestamp": record["timestamp"],
                    "duration_ms": float(duration),
                    "stalled_in": record.get("stalled_in"),
                    "suppressed_count": record.get("suppressed_count"),
                    "phase_ms": record.get("phase_ms"),
                }
            )
    return overlapping


def _main_liveness_gaps(
    window: list[dict[str, Any]], main: str, start: datetime, end: datetime
) -> tuple[list[float], list[float]]:
    """Gaps between main's liveness records: before `start`, and overlapping the window."""
    stamps = sorted(
        _at(record)
        for record in window
        if record.get("event.name") == "server.loop_liveness"
        and record.get("service.instance.id") == main
    )
    before: list[float] = []
    inside: list[float] = []
    for earlier, later in zip(stamps, stamps[1:], strict=False):
        if later < start:
            before.append(_ms(later, earlier))
        elif earlier <= end:
            inside.append(_ms(later, earlier))
    return before, inside


def test_main_closes_my_conversation_after_the_worker_under_it_is_killed(
    lifecycle_fault_pages: Callable[[], Page],
    lifecycle_fault_server: str,
    lifecycle_fault_server_log_path: Path,
) -> None:
    server, log = lifecycle_fault_server, lifecycle_fault_server_log_path
    await_quiescence(server, workers=_WORKERS)

    page = lifecycle_fault_pages()
    open_empty_conversation(page, server)
    session = current_session_id(page)
    peer = peer_id(page)

    start_offset = log.stat().st_size
    with ServerEventCursor(log) as cursor:
        turn = say_one_turn(page)
        wait_until_accepted(page, turn)
        assert wait_for_stored_answers(
            server, session, 1, within_s=_ANSWERED_WITHIN_S
        ), f"U {turn!r} was not answered within {_ANSWERED_WITHIN_S:g}s"
        # Its voice too: with nothing owed, the closing is main's alone (C3 Part 5).
        assert _intake_completed(server, session, turn), (
            f"U {turn!r}'s answer was never stored whole, voice included"
        )
        # Promoted while the page connected, before the cursor opened.
        (promoted,) = [
            record
            for record in records(log)
            if record.get("event.name") == "voice.peer_promotion"
            and record.get("operation") == "promoted"
            and record.get("pc_id") == peer
        ]
        host = promoted.get("service.instance.id")
        processes = process_identities(log)
        assert host in processes.workers, f"S is not hosted in a worker: {host!r}"
        victim = _warm_record(log, host)

        # Nothing may resume S: its page is silenced, not closed, before the kill.
        refused = silence_page(page)
        _kill(cast(int, victim["pid"]))
        second = lifecycle_fault_pages()
        offers = _prepare_a_second_device(second, server)

        started_here = _wait_or_none(
            cursor,
            _CLOSING_STARTS_WITHIN_S,
            **{
                "event.name": "voice.session_closing",
                "outcome": "started_here",
                "session_id": session,
            },
        )
        witness: dict[str, object] = {
            "server": server,
            "session": session,
            "turn": turn,
            "peer": peer,
            "victim": {k: victim.get(k) for k in ("index", "incarnation", "pid")},
            "refused_p1_requests": refused,
        }

        def closing_outcomes() -> list[object]:
            return [
                event.record.get("outcome")
                for event in cursor.snapshot()
                if event.record.get("event.name") == "voice.session_closing"
                and event.record.get("session_id") == session
            ]

        _closing_gate(
            {"main_started_the_closing": started_here is not None},
            measured={"started_here": started_here, "outcomes": closing_outcomes()},
            witness=witness,
        )
        assert started_here is not None, (
            f"main never started S's closing within {_CLOSING_STARTS_WITHIN_S:g}s "
            f"of the kill: {closing_outcomes()!r}, {witness!r}"
        )
        # The concurrent offer, the moment main starts finalizing S; the page
        # measures it, and it is read once S's closing is judged.
        _start_a_new_conversation(second)
        with declared_wait(_CLOSED_WITHIN_S + BROWSER_COMMAND_TIMEOUT_S, "S closed"):
            closed = _wait_or_none(
                cursor,
                _CLOSED_WITHIN_S,
                **{"event.name": "voice.session_closed", "session_id": session},
            )
        _closed_gate(
            {"session_closed": closed is not None},
            measured={"closed": closed, "outcomes": closing_outcomes()},
            witness=witness,
        )
        assert closed is not None, (
            f"S was not closed within {_CLOSED_WITHIN_S:g}s of started_here: "
            f"{closing_outcomes()!r}, {witness!r}"
        )
        response = second.context.request.get(f"{server}/api/sessions/{session}")
        assert response.ok, f"S's row could not be read: {response.status}"
        detail = cast("dict[str, object]", response.json())
        row = cast("dict[str, object]", detail.get("session") or {})
        ended_at = row.get("ended_at")
        _closed_gate(
            {"store_reads_closed": ended_at is not None},
            measured={"ended_at": ended_at},
            witness=witness,
        )
        assert ended_at is not None, f"S's row is still open: {row!r}"

        segments = _wait_for_segments(second, _CREATE_LABEL, "conversation_create")
        _wait_for_server_event(
            cursor,
            event_name="voice.control_plane",
            pc_id=segments.pc_id,
            operation="first_data_channel_send",
        )
        # Main's watcher alive past the window: the positive witness of both measures.
        main, closed_at = processes.main, _at(closed)
        after: JsonRecord | None
        try:
            after = cursor.wait_for(
                lambda record: (
                    record.get("event.name") == "server.loop_liveness"
                    and record.get("service.instance.id") == main
                    and _at(record) > closed_at
                ),
                timeout=_EVENT_WITHIN_S,
            ).record
        except TimeoutError:
            after = None
        # Declared after the `try`: inside `except` the void would carry the
        # TimeoutError as its context, and N2 would read it as a red.
        if after is None:
            void_carrier(
                "main's loop watcher logged nothing past the window",
                {"closed": closed["timestamp"], "main": main},
                pending={},
                explains={},
            )
        snapshot = cursor.snapshot()

    begin, end = _at(started_here), _at(closed)
    window = records(log, start_offset)
    stalls = _main_stalls(window, main, begin, end)
    before, inside = _main_liveness_gaps(window, main, begin, end)
    if not before or not inside:
        void_carrier(
            "main's loop liveness did not span the window",
            {"gaps_before": len(before), "gaps_inside": len(inside)},
            pending={},
            explains={},
        )
    nominal_ms = statistics.median(before)
    server_first_send_ms = _first_send_duration(
        _control_events(snapshot, segments.pc_id)
    )
    _print_segments(segments, server_first_send_ms=server_first_send_ms)
    second_sent = next(
        event.record
        for event in snapshot
        if event.record.get("event.name") == "voice.control_plane"
        and event.record.get("operation") == "first_data_channel_send"
        and event.record.get("pc_id") == segments.pc_id
    )
    replacement = [
        record.get("timestamp")
        for record in window
        if record.get("event.name") == "worker.warm"
        and record.get("index") == victim.get("index")
        and record.get("incarnation") != victim.get("incarnation")
    ]
    durations = [cast(float, stall["duration_ms"]) for stall in stalls]
    excess = [gap - nominal_ms for gap in inside if gap > nominal_ms]
    t14: dict[str, object] = {
        "max_stall_ms": max(durations, default=0.0),
        "total_stall_ms": round(sum(durations), 3),
        "stall_suppressed_count": sum(
            cast(int, stall["suppressed_count"] or 0) for stall in stalls
        ),
        "concurrent_dc_open_to_listening_ms": segments.dc_open_to_listening_ms,
        "stall_records": len(stalls),
        "liveness_max_gap_ms": max(inside),
        "liveness_excess_ms": round(sum(excess), 3),
        "liveness_nominal_gap_ms": nominal_ms,
        "window_ms": _ms(end, begin),
        "concurrent_inside_window": _at(second_sent) <= end,
    }
    print(
        "[t14] " + " ".join(f"{key}={value}" for key, value in t14.items()), flush=True
    )
    detail: dict[str, object] = {
        "window": {
            "started_here": started_here["timestamp"],
            "closed": closed["timestamp"],
        },
        "stalls": stalls,
        "liveness_gaps_inside_ms": inside,
        "concurrent": {
            "pc_id": segments.pc_id,
            "offer_statuses": offers.statuses,
            "first_send_at": second_sent["timestamp"],
            "server_first_send_ms": server_first_send_ms,
        },
        "replacement_warm_at": replacement,
        "first_main_liveness_after_closed": after["timestamp"],
    }
    print("[t14-detail] " + json.dumps(detail | witness, default=str), flush=True)
