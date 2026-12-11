"""A third device takes over while two of my answers are still finishing.

C2 carrier 3 (S7i, R27). Two workers. A (page P_A) says U_A and leaves, so A departs
owing U_A (T8), and `hold_departure_completion` (keyed by A's session) keeps that
departure from finishing once its answer has landed: A's worker holds a departure
and no lane (§2: departures hold no slot). B (page P_B, a new conversation) lands in
the other worker — the one with fewer departures — and says U_B. While U_B's answer
is in flight, P_C opens a NEW conversation (`#session-new`, so §4 rule 2 cannot
apply): A's worker is the only free lane (rule 3), so C lands beside A's departure,
not beside B. C's commit retires B (`preempted`, `replaced_by_pc_id=C`); P_B goes
silently (`silence_page`: neither its re-offer nor its page-less owner-left, which
main would apply to C under LD2 until S9, reaches the server), A is released, and
both answers finish and are pushed.

Real Chrome, real push and real models on `lifecycle_fault_server` (H5).

**Preconditions, else VOID.** Both workers quiescent (H7). U_B unanswered when C is
created, so two answers really are finishing. No seam let go at its deadline. H8 at
the three-conversation peak (C live, A held departing, B departing with U_B in
flight): summed Pss+SwapPss over the container ≤ 4.6e9 and `memory.peak` <
`memory.max`, sampled as the runner samples it (`marker_processes.py memory`) and
judged by the runner's own rule (`classify_shard_memory`); printed as `[h8]`.
H8's budget is defined for the runner's lane, where `:8000` runs the test-mode
gate profile (H2, `e2e_gate_profile.py`). A lane where `:8000` does not (a
single-node `make e2e ARGS=…` leaves it on the shipped profile, a whole second
production stack) is outside that definition: the sample is printed with
`h2=false` and not gated, as the runner records a shard it cannot judge as
UNMEASURED. H2 is read from `:8000`'s own `/ready` against `GATE_RUNTIME_ENV`;
an unreadable `/ready`, or an unreadable sample in the H2 lane, is VOID.

**Observation windows (G-17).**
- *Placement*: from the `server.log` offset before U_A to C's promotion.
  - `c_lands_beside_a_not_b`: `worker(C) == worker(A) != worker(B)`; A's worker is
    the process holding A's departure (`test_seam ... outcome=held`), B's and C's
    the processes that promoted them. Reddens on any other placement (mutation).
- *C's connect*: from P_C's `#session-new` to its first data-channel send.
  - `c_first_offer_answered_200`: P_C's first `/api/offer` answered 200. Reddens on
    any other status or none.
  - `c_segments_within_ac12_gates`: every AC-12 segment of C's connect inside
    `_loaded_segment_gates`. Reddens on any segment over its gate or unobserved.
- *Answers*: from the offset before U_A to both departures' `voice.departure
  complete` observed after release, and to each one's
  `voice.answer_push` (≤ 30 s past it: main logs the push once the FCM send has
  returned, `PushLedger._send`, which can follow the departure's end).
  D4 replaces the old fixed departure answer ages with progress-aware bounds.
  Each answer observation uses the placement, decode, reply, synthesis and
  commit allowances. It is a local wait, not an independent 240 s send SLA.
  Neither the AC-12 segment limits nor the push checks change.
  - `a_answered_once` / `b_answered_once`: one stored answer each. Reddens on 0 or 2.
  - `a_pushed_once_successfully` / `b_pushed_once_successfully`: exactly one
    `voice.answer_push` for that turn, `outcome=success`, reaching ≥ 1 device.
    Reddens on none, two, or any other outcome.

**RED (G-14, R27).** Green at HEAD: what it was written to catch went in S7e-S7f.
Mutation: DEPARTING holds a lane (`dispatch_state._HOLDS_LANE`) → no free lane for
C, rule 4 picks B's worker (fewest departures) → `c_lands_beside_a_not_b` RED.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, cast
from urllib.parse import urlsplit

import pytest
from playwright.sync_api import Page, expect

from tests.scripts.e2e_gate_profile import GATE_RUNTIME_ENV
from tests.scripts.run_e2e_shards import classify_shard_memory
from tests.suites.e2e.carrier_guards import reply_observation_s
from tests.suites.e2e.inference_fault import records
from tests.suites.e2e.lifecycle_carriers import (
    CleanupReleases,
    OfferLog,
    await_quiescence,
    drive_seam,
    peer_id,
    read_ready,
    say_one_turn,
    silence_page,
    stored_answers,
    void_carrier,
    wait_for_stored_answers,
    wait_until_accepted,
)
from tests.suites.e2e.test_an_answer_that_lands_while_the_app_is_hidden_reaches_the_owner_as_a_push import (
    _subscribe_to_real_push,  # pyright: ignore[reportPrivateUsage]
    server_accepted_subscription,
)
from tests.suites.e2e.test_my_reconnection_stalls_while_my_message_is_being_understood import (
    _control_events,  # pyright: ignore[reportPrivateUsage]
    _first_send_duration,  # pyright: ignore[reportPrivateUsage]
    _instrument,  # pyright: ignore[reportPrivateUsage]
    _loaded_segment_gates,  # pyright: ignore[reportPrivateUsage]
    _print_segments,  # pyright: ignore[reportPrivateUsage]
    _wait_for_segments,  # pyright: ignore[reportPrivateUsage]
    _wait_for_server_event,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.e2e.voice_helpers import current_session_id, open_empty_conversation
from tests.utils.deadline import declared_wait, fail_after
from tests.utils.gate_marker import print_gate_assertion
from tests.utils.isolated_server import read_marked_memory
from tests.utils.page_visibility import hide_page
from tests.utils.page_waits import BROWSER_COMMAND_TIMEOUT_S
from tests.utils.server_events import JsonRecord, ServerEventCursor
from therapy.voice.lifecycle_seams import (
    THIRD_DEVICE_CAPTURE_S,
    third_device_departure_hold_s,
)

if TYPE_CHECKING:
    from tests.suites.e2e.test_my_reconnection_stalls_while_my_message_is_being_understood import (
        _Segments,  # pyright: ignore[reportPrivateUsage]
    )

pytestmark = [pytest.mark.e2e, pytest.mark.lifecycle_carrier]

_WORKERS: Final = 2
#: Observe placement through decode, bounded reply and synthesis, and archive.
_ANSWERED_WITHIN_S: Final = reply_observation_s(voice=True)
#: H6 counts from arm, including A's spoken answer and B's and C's control steps.
_HOLD_DEADLINE_S: Final = third_device_departure_hold_s()
#: A commit's retire and a server event's way into the log.
_EVENT_WITHIN_S: Final = 30.0
#: AC-8b's whole reply-to-push budget; the send is logged once FCM answered.
_PUSHED_WITHIN_S: Final = 30.0
_AC: Final = "C2-carrier-3"
_CLAIM: Final = "a-third-device-takes-over-while-two-answers-finish"
_CREATE_LABEL: Final = "third-device-conversation-create"
#: The container's own server (H2), beside the isolated one under test.
_SHIPPED_PORT: Final = 8000

# One marker per gated assert, printed ahead of it, per window.
_placement_gate = partial(
    print_gate_assertion,
    _AC,
    _CLAIM,
    start="server.log offset just before U_A",
    end="C's voice.peer_promotion promoted",
)
_connect_gate = partial(
    print_gate_assertion,
    _AC,
    _CLAIM,
    start="P_C clicks #session-new",
    end="C's first data-channel send",
)
_answers_gate = partial(
    print_gate_assertion,
    _AC,
    _CLAIM,
    start="server.log offset just before U_A",
    end=(
        f"voice.departure complete for A and B (derived {_ANSWERED_WITHIN_S:g} s per observation) after release, "
        "and each one's voice.answer_push (<= 30 s past it)"
    ),
)


def _named(window: list[dict[str, Any]], **fields: object) -> list[dict[str, Any]]:
    return [
        record
        for record in window
        if all(record.get(key) == value for key, value in fields.items())
    ]


def _event(cursor: ServerEventCursor, timeout: float, **fields: object) -> JsonRecord:
    return cursor.wait_for_fields(fields, timeout=timeout).record


def _promoted(cursor: ServerEventCursor, pc_id: str) -> JsonRecord:
    return _event(
        cursor,
        _EVENT_WITHIN_S,
        **{
            "event.name": "voice.peer_promotion",
            "operation": "promoted",
            "pc_id": pc_id,
        },
    )


def _create_a_new_conversation(page: Page, server: str) -> _Segments:
    """Open the app on a third device and start a new conversation, measured."""
    _instrument(page)
    page.goto(f"{server}/")
    history = page.locator("#history")
    if history.is_visible():
        history.click()
    expect(page.locator("#session-new")).to_be_visible()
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
    return _wait_for_segments(page, _CREATE_LABEL, "conversation_create")


def _runs_the_gate_profile(server: str) -> bool:
    """Whether `:8000` runs H2's gate profile (`GATE_RUNTIME_ENV`), by its `/ready`.

    Fails closed: a `/ready` that cannot be read leaves the H8 gate undecidable,
    and that is VOID, never an ungated pass.
    """
    address = urlsplit(server)
    shipped_url = f"{address.scheme}://{address.hostname}:{_SHIPPED_PORT}"
    shipped = read_ready(shipped_url)
    if shipped is None:
        void_carrier(
            "H2 undecidable: :8000 /ready did not answer",
            {"url": shipped_url},
            pending={},
            explains={},
        )
    checks = shipped.get("checks")
    models = (
        cast("dict[str, object]", checks).get("models")
        if isinstance(checks, dict)
        else None
    )
    hosts = shipped.get("hosts", [])
    test_mode = GATE_RUNTIME_ENV.get("THERAPY_TEST_MODE") == "1"
    workers = int(GATE_RUNTIME_ENV.get("THERAPY_VOICE_WORKERS", "1"))
    return (
        (models == "disabled") == test_mode
        and isinstance(hosts, list)
        and len(cast("list[object]", hosts)) <= workers
    )


def _h8(sample: dict[str, object] | None) -> tuple[str, dict[str, object]]:
    """The runner's H8 verdict on one in-carrier sample, and what it read."""
    if sample is None:
        return "UNMEASURED", {}
    cgroup = sample.get("cgroup")
    memory = classify_shard_memory({"cgroup": cgroup, "servers": [sample]})
    read: dict[str, object] = {
        "pss_swap_bytes": memory.pss_swap_max_bytes,
        "memory_peak": memory.peak_bytes,
        "memory_max": memory.limit_bytes,
        "swap_bytes": memory.swap_bytes,
        "marker_pss_swap_bytes": sample.get("marker_pss_swap_bytes"),
        "roles": sample.get("roles"),
    }
    return memory.verdict, read


def _one_push_success(pushes: list[dict[str, Any]]) -> bool:
    if len(pushes) != 1:
        return False
    count = pushes[0].get("count")
    return (
        pushes[0].get("outcome") == "success" and isinstance(count, int) and count >= 1
    )


def test_a_third_device_takes_over_while_two_answers_finish(
    lifecycle_fault_pages: Callable[[], Page],
    lifecycle_fault_server: str,
    lifecycle_fault_server_log_path: Path,
    lifecycle_fault_server_data_dir: Path,
) -> None:
    server, log = lifecycle_fault_server, lifecycle_fault_server_log_path
    cleanup = CleanupReleases(server)
    await_quiescence(server, workers=_WORKERS)

    page_a = lifecycle_fault_pages()
    endpoint = _subscribe_to_real_push(page_a, server, log)
    assert server_accepted_subscription(log), (
        f"this server never took the subscription the pushes are meant to reach: "
        f"{endpoint!r}"
    )
    page_a.goto("about:blank")
    open_empty_conversation(page_a, server)
    session_a = current_session_id(page_a)
    peer_a = peer_id(page_a)

    start_offset = log.stat().st_size
    refused_b: list[str] = []
    with ServerEventCursor(log) as cursor:
        turn_a = say_one_turn(page_a)
        wait_until_accepted(page_a, turn_a)
        armed = drive_seam(
            server,
            "hold_departure_completion",
            "arm",
            session_id=session_a,
            deadline_s=_HOLD_DEADLINE_S,
        )
        try:
            # 1. A leaves; its departure answers U_A, then is held. P_A stays
            # hidden: a return would offer S_A again and take the session back.
            hide_page(page_a)
            with declared_wait(_ANSWERED_WITHIN_S + BROWSER_COMMAND_TIMEOUT_S, "A's departure held"):
                held = _event(
                    cursor,
                    _ANSWERED_WITHIN_S,
                    **{
                        "event.name": "test_seam",
                        "operation": "hold_departure_completion",
                        "outcome": "held",
                        "session_id": session_a,
                    },
                )
            # 2. B, a new conversation on a second device, speaks.
            page_b = lifecycle_fault_pages()
            open_empty_conversation(page_b, server)
            session_b = current_session_id(page_b)
            peer_b = peer_id(page_b)
            host_b = _promoted(cursor, peer_b).get("service.instance.id")
            with fail_after(THIRD_DEVICE_CAPTURE_S, "B's held recording fixture to finish"):
                turn_b = say_one_turn(page_b)
            wait_until_accepted(page_b, turn_b)
            # Retired by C's commit, B's page would offer S_B again and take the
            # account back from C, and closing it would announce owner-left with no
            # page id, which main applies to C (LD2, pre-S9): it is silenced, and
            # left open until teardown.
            refused_b = silence_page(page_b)
            # 3. C, a new conversation on a third device, while U_B is in flight.
            page_c = lifecycle_fault_pages()
            offers_c = OfferLog.watch(page_c)
            b_answers_at_create = stored_answers(server, session_b)
            segments = _create_a_new_conversation(page_c, server)
            peer_c = segments.pc_id
            host_c = _promoted(cursor, peer_c).get("service.instance.id")
            # 4. C's commit retired B; A is let go.
            retired_b = _event(
                cursor,
                _EVENT_WITHIN_S,
                **{
                    "event.name": "voice.retirement",
                    "pc_id": peer_b,
                    "cause": "preempted",
                    "replaced_by_pc_id": peer_c,
                },
            )
            _wait_for_server_event(
                cursor,
                event_name="voice.control_plane",
                pc_id=peer_c,
                operation="first_data_channel_send",
            )
            server_first_send_ms = _first_send_duration(
                _control_events(cursor.snapshot(), peer_c)
            )
            # H8 at the peak: C live, A held departing, B departing with U_B.
            peak_sample = read_marked_memory(lifecycle_fault_server_data_dir.name)
            h2 = _runs_the_gate_profile(server)
        finally:
            released = cleanup.release(
                "hold_departure_completion", session_id=session_a
            )

        verdict, h8 = _h8(peak_sample)
        print(
            f"[h8] pss_swap_bytes={h8.get('pss_swap_bytes')} "
            f"memory_peak={h8.get('memory_peak')} memory_max={h8.get('memory_max')}",
            flush=True,
        )
        h8_record = h8 | {"verdict": verdict, "h2": h2, "gated": h2}
        print("[h8-detail] " + json.dumps(h8_record), flush=True)
        if h2 and verdict != "VALID":
            void_carrier(
                "H8 not held at the three-conversation peak",
                h8_record,
                pending={},
                explains={},
                kind="memory",
            )
        if b_answers_at_create:
            void_carrier(
                "U_B was already answered when C was created",
                {"b_answers_at_create": b_answers_at_create},
                pending={},
                explains={},
            )

        host_a = held.get("service.instance.id")
        placement: dict[str, object] = {
            "worker_a": host_a,
            "worker_b": host_b,
            "worker_c": host_c,
            "held_pc_id": held.get("pc_id"),
            "retired_b": {k: retired_b.get(k) for k in ("cause", "outcome")},
        }
        witness: dict[str, object] = {
            "server": server,
            "sessions": {"a": session_a, "b": session_b, "c": segments.session_id},
            "peers": {"a": peer_a, "b": peer_b, "c": peer_c},
            "turns": {"a": turn_a, "b": turn_b},
            "arm": armed,
            "release": released,
            "refused_b_offers": refused_b,
        }
        print("[carrier3] " + json.dumps(placement | witness, default=str), flush=True)
        beside_a = host_c == host_a and host_a != host_b
        _placement_gate(
            {"c_lands_beside_a_not_b": beside_a}, measured=placement, witness=witness
        )
        assert beside_a, (
            "the third device's conversation did not land in the worker holding "
            f"only A's departure, apart from B: {placement!r}"
        )

        _print_segments(segments, server_first_send_ms=server_first_send_ms)
        gates = _loaded_segment_gates(
            segments, window_kind="STT", server_first_send_ms=server_first_send_ms
        )
        failures = [gate["failure"] for gate in gates if gate["failure"] is not None]
        connect: dict[str, object] = {
            "c_offer_statuses": offers_c.statuses,
            "c_segments_ms": {gate["segment"]: gate["measured_ms"] for gate in gates},
            "c_segment_failures": failures,
        }
        first_offer_ok = offers_c.statuses[:1] == [200]
        _connect_gate(
            {"c_first_offer_answered_200": first_offer_ok},
            measured=connect,
            witness=witness,
        )
        assert first_offer_ok, f"C's first offer was not answered 200: {connect!r}"
        _connect_gate(
            {"c_segments_within_ac12_gates": not failures},
            measured=connect,
            witness=witness,
        )
        assert not failures, f"C's connect exceeded AC-12 segment gates: {connect!r}"

        a_answered = wait_for_stored_answers(
            server, session_a, 1, within_s=_ANSWERED_WITHIN_S
        )
        b_answered = wait_for_stored_answers(
            server, session_b, 1, within_s=_ANSWERED_WITHIN_S
        )
        for session, turn in ((session_a, turn_a), (session_b, turn_b)):
            with declared_wait(_ANSWERED_WITHIN_S + BROWSER_COMMAND_TIMEOUT_S, f"{session}'s departure complete"):
                _event(
                    cursor,
                    _ANSWERED_WITHIN_S,
                    **{
                        "event.name": "voice.departure",
                        "operation": "complete",
                        "session_id": session,
                    },
                )
            try:
                _event(
                    cursor,
                    _PUSHED_WITHIN_S,
                    **{
                        "event.name": "voice.answer_push",
                        "session_id": session,
                        "turn_id": turn,
                    },
                )
            except TimeoutError:
                pass  # no push at all is a red, judged below with the rest
        window = records(log, start_offset)
        timeouts = _named(
            window, **{"event.name": "test_seam", "outcome": "released_by_timeout"}
        )
        if timeouts:
            void_carrier(
                "a seam let go at its deadline",
                {"released": timeouts},
                pending={},
                explains={},
            )
        pushes_a = _named(
            window,
            **{
                "event.name": "voice.answer_push",
                "session_id": session_a,
                "turn_id": turn_a,
            },
        )
        pushes_b = _named(
            window,
            **{
                "event.name": "voice.answer_push",
                "session_id": session_b,
                "turn_id": turn_b,
            },
        )
        answers: dict[str, object] = {
            "a_answers": stored_answers(server, session_a) if a_answered else 0,
            "b_answers": stored_answers(server, session_b) if b_answered else 0,
            "a_pushes": [
                {k: p.get(k) for k in ("outcome", "count", "operation")}
                for p in pushes_a
            ],
            "b_pushes": [
                {k: p.get(k) for k in ("outcome", "count", "operation")}
                for p in pushes_b
            ],
        }
        print("[carrier3] " + json.dumps(answers, default=str), flush=True)
        for name, conjunct in (
            ("a_answered_once", answers["a_answers"] == 1),
            ("b_answered_once", answers["b_answers"] == 1),
            ("a_pushed_once_successfully", _one_push_success(pushes_a)),
            ("b_pushed_once_successfully", _one_push_success(pushes_b)),
        ):
            _answers_gate({name: conjunct}, measured=answers, witness=witness)
            assert conjunct, f"{name} does not hold: {answers!r}"
    cleanup.judge()
