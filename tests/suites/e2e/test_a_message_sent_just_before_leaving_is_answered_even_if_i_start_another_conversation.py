"""A released turn finishes in its original conversation after an immediate switch.

Carrier 1 of C2 S7f, on a real subscription so the push it asserts is a real one.

**Observation windows (G-17).** Identity: from the log's first byte, for main's and
the workers' instance ids, to A's `voice.departure complete` and B's first send,
which name the processes that hosted them. Push: from the cursor opening before
A's press to that same `voice.departure complete`. The one push record counted
is its own positive witness.

**Recorded, not gated (C2 S7i, R27).** B's build->commit round trip
(`voice.peer_promotion operation=commit_round_trip`, by B's `pc_id`), read from the
cursor at the run's end and printed as `[i8]` beside B's gated `dc_open->listening`.

RED at HEAD before S7f: identity. A's peer ran in main (`_default_pipeline_runner`).
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Page

from tests.suites.e2e.carrier_guards import reply_observation_ms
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
from tests.suites.e2e.voice_helpers import (
    SPOKEN_PHRASES,
    capture_turn_ids,
    current_session_id,
    open_empty_conversation,
    play_spoken_fixture,
    press_held_utterance,
    process_identities,
    received,
    release_held_utterance,
    session_turns_or_unmaterialized,
)
from tests.utils.gate_marker import print_gate_assertion
from tests.utils.page_visibility import hide_page, show_page
from tests.utils.page_waits import wait_for_async_predicate
from tests.utils.server_events import ServerEvent, ServerEventCursor

pytestmark = pytest.mark.e2e

_DEPARTING_ANSWER_BUDGET_MS = reply_observation_ms(voice=True)


def _session_payload(page: Page, session_id: str) -> Mapping[str, object]:
    """Return the session payload retained by the browser-side completion probe."""
    value = page.evaluate("() => window.__departureSessionPayload")
    assert isinstance(value, dict), (
        f"conversation {session_id!r} produced no session payload: {value!r}"
    )
    return cast("Mapping[str, object]", value)


def _server_session(page: Page, server: str, session_id: str) -> Mapping[str, object]:
    """Read one session through an independent browser request context."""
    response = page.context.request.get(f"{server}/api/sessions/{session_id}")
    assert response.ok, f"conversation {session_id!r} query failed: {response.status}"
    payload = response.json()
    assert isinstance(payload, dict), f"invalid session payload: {payload!r}"
    return cast("Mapping[str, object]", payload)


def _assistant_count(payload: Mapping[str, object]) -> int:
    """Count stored assistant turns after validating the query payload."""
    turns = payload.get("turns")
    assert isinstance(turns, list), f"session query returned no turns: {payload!r}"
    return sum(
        1
        for turn in cast("list[object]", turns)
        if isinstance(turn, dict)
        and cast("Mapping[str, object]", turn).get("role") == "assistant"
    )


def _count(record: Mapping[str, object]) -> int:
    """Devices a push reached, from a record that may carry none."""
    count = record.get("count")
    return count if isinstance(count, int) else 0


def _commit_round_trips(events: tuple[ServerEvent, ...], pc_id: str) -> list[float]:
    """Main's `built`->`committed` for one peer, as many times as it was logged."""
    return [
        float(duration)
        for event in events
        if event.record.get("event.name") == "voice.peer_promotion"
        and event.record.get("operation") == "commit_round_trip"
        and event.record.get("pc_id") == pc_id
        and isinstance(duration := event.record.get("duration_ms"), int | float)
    ]


def test_a_message_sent_just_before_leaving_is_answered_even_if_i_start_another_conversation(
    voice_page: Page,
    real_voice_server: str,
    real_voice_server_log_path: Path,
) -> None:
    """B connects promptly while A persists the released user turn and answer."""
    page = voice_page
    _subscribe_to_real_push(page, real_voice_server, real_voice_server_log_path)
    assert server_accepted_subscription(real_voice_server_log_path), (
        "this server never took the subscription the push is meant to reach"
    )
    # A real load next, not a same-document hash change.
    page.goto("about:blank")
    _instrument(page)
    open_empty_conversation(page, real_voice_server)
    session_a = current_session_id(page)

    before = capture_turn_ids(page)
    press_held_utterance(page)
    opened = capture_turn_ids(page) - before
    assert len(opened) == 1, f"one press opened {len(opened)} turns: {opened!r}"
    turn_id = opened.pop()

    visibility_session = None
    with ServerEventCursor(real_voice_server_log_path) as cursor:
        try:
            play_spoken_fixture(page)
        finally:
            release_held_utterance(page)
        # Asserts here sit between waits, so each conjunct is recorded just before
        # its assert and the marker prints from the finally: a red run still emits it.
        gate_conjuncts: dict[str, bool] = {}
        gate_measured: dict[str, object] = {}
        gate_witness: dict[str, object] = {"turn_id": turn_id, "session_a": session_a}
        b_dc_open_to_listening_ms: float | None = None
        try:
            # Deliberately no ACK, transcript, or model wait between release and hide.
            assert not any(
                message.get("type") == "transcript"
                and message.get("role") == "assistant"
                for message in received(page)
            ), "conversation A answered before the required departure"
            visibility_session, _mechanism = hide_page(page)
            show_page(page, visibility_session)
            visibility_session = None

            label = "departure-conversation-create"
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
                label,
            )
            segments = _wait_for_segments(page, label, "conversation_create")
            # A's stored answers only grow, so none at B's connect means none when
            # B's offer was posted — read without holding B's measured request.
            connected = session_turns_or_unmaterialized(
                page, real_voice_server, session_a
            )
            gate_witness["b_pc_id"] = segments.pc_id
            b_dc_open_to_listening_ms = segments.dc_open_to_listening_ms
            gate_measured["a_answers_when_b_connected"] = _assistant_count(connected)
            gate_conjuncts["a_unanswered_when_b_connected"] = (
                _assistant_count(connected) == 0
            )
            assert _assistant_count(connected) == 0, (
                "conversation A was already archived when B's offer was posted "
                "or B connected"
            )
            _wait_for_server_event(
                cursor,
                event_name="voice.control_plane",
                pc_id=segments.pc_id,
                operation="first_data_channel_send",
            )
            observed_control_events = _control_events(cursor.snapshot(), segments.pc_id)
            server_first_send_ms = _first_send_duration(observed_control_events)
            _print_segments(
                segments,
                server_first_send_ms=server_first_send_ms,
            )
            segment_failures = [
                gate["failure"]
                for gate in _loaded_segment_gates(
                    segments,
                    window_kind="STT",
                    server_first_send_ms=server_first_send_ms,
                )
                if gate["failure"] is not None
            ]
            gate_measured["b_segments_ms"] = {
                "create_to_offer_post": segments.create_to_offer_post_ms,
                "offer_post_to_offer_answer": segments.offer_post_to_offer_answer_ms,
                "negotiate_to_ice_connected": segments.negotiate_to_ice_connected_ms,
                "ice_connected_to_dc_open": segments.ice_connected_to_dc_open_ms,
                "dc_open_to_listening": segments.dc_open_to_listening_ms,
                "server_connected_to_first_send": server_first_send_ms,
            }
            gate_measured["b_segment_failures"] = segment_failures
            gate_conjuncts["b_segments_within_ac12_gates"] = segment_failures == []
            assert segment_failures == [], (
                f"conversation B exceeded AC-12 segment gates: {segment_failures!r}"
            )
            session_b = current_session_id(page)
            gate_witness["session_b"] = session_b
            gate_conjuncts["b_is_another_conversation"] = session_b != session_a
            assert session_b != session_a

            wait_for_async_predicate(
                page,
                """async ([server, sessionId, phrases]) => {
                  const response = await fetch(`${server}/api/sessions/${sessionId}`);
                  if (!response.ok) return false;
                  const payload = await response.json();
                  window.__departureSessionPayload = payload;
                  const turns = Array.isArray(payload.turns) ? payload.turns : [];
                  const users = turns.filter((turn) => turn?.role === 'user');
                  const assistants = turns.filter(
                    (turn) => turn?.role === 'assistant'
                  );
                  const heard = users.some((turn) => phrases.some(
                    (phrase) => String(turn?.text || '').toLowerCase().includes(phrase)
                  ));
                  return heard && assistants.length === 1;
                }""",
                [real_voice_server, session_a, list(SPOKEN_PHRASES)],
                timeout=_DEPARTING_ANSWER_BUDGET_MS,
            )
            payload = _session_payload(page, session_a)
            raw_turns = payload.get("turns")
            gate_conjuncts["a_returned_a_turn_list"] = isinstance(raw_turns, list)
            assert isinstance(raw_turns, list), (
                f"conversation A returned no turn list: {payload!r}"
            )
            turns = [
                cast("Mapping[str, object]", turn)
                for turn in cast("list[object]", raw_turns)
                if isinstance(turn, dict)
            ]
            users = [turn for turn in turns if turn.get("role") == "user"]
            assistants = [turn for turn in turns if turn.get("role") == "assistant"]
            gate_measured["a_user_turns"] = len(users)
            gate_measured["a_answers"] = len(assistants)
            gate_conjuncts["a_stored_one_user_turn"] = len(users) == 1
            assert len(users) == 1, (
                f"conversation A stored {len(users)} user turns: {turns!r}"
            )
            gate_conjuncts["a_stored_one_answer"] = len(assistants) == 1
            assert len(assistants) == 1, (
                f"conversation A stored {len(assistants)} answers: {turns!r}"
            )
            reply_starts = [
                event
                for event in cursor.snapshot()
                if event.record.get("event.name") == "llm.attempt_started"
                and event.record.get("operation") == "reply"
                and event.record.get("turn_id") == turn_id
            ]
            gate_measured["a_model_attempts"] = len(reply_starts)
            gate_conjuncts["a_turn_owned_one_model_attempt"] = len(reply_starts) == 1
            assert len(reply_starts) == 1, (
                f"turn {turn_id!r} owned {len(reply_starts)} model attempts"
            )

            cursor.wait_for_fields(
                {
                    "event.name": "voice.answer_push",
                    "operation": "disconnect",
                    "session_id": session_a,
                    "turn_id": turn_id,
                },
                timeout=30.0,
            )
            cursor.wait_for_fields(
                {
                    "event.name": "voice.departure",
                    "operation": "complete",
                    "outcome": "completed",
                    "session_id": session_a,
                },
                timeout=30.0,
            )
            endpoint_witness = _server_session(page, real_voice_server, session_a)
            gate_conjuncts["a_endpoint_shows_one_answer"] = (
                _assistant_count(endpoint_witness) == 1
            )
            assert _assistant_count(endpoint_witness) == 1
            push_attempts = [
                event
                for event in cursor.snapshot()
                if event.record.get("event.name") == "voice.answer_push"
                and event.record.get("operation") == "disconnect"
                and event.record.get("session_id") == session_a
                and event.record.get("turn_id") == turn_id
            ]
            gate_measured["a_departure_pushes"] = len(push_attempts)
            gate_conjuncts["a_attempted_one_departure_push"] = len(push_attempts) == 1
            assert len(push_attempts) == 1, (
                "conversation A did not attempt exactly one departure push: "
                f"{[event.record for event in push_attempts]!r}"
            )
            push = push_attempts[0].record
            gate_measured["a_push"] = {
                key: push.get(key) for key in ("outcome", "count", "service.instance.id")
            }
            pushed = push.get("outcome") == "success" and _count(push) >= 1
            gate_conjuncts["a_push_reached_a_device"] = pushed
            assert pushed, f"the one push attempt reached nobody: {push!r}"

            processes = process_identities(real_voice_server_log_path)
            a_departed = cursor.wait_for_fields(
                {
                    "event.name": "voice.departure",
                    "operation": "complete",
                    "session_id": session_a,
                },
                timeout=30.0,
            ).record
            b_sent = cursor.wait_for_fields(
                {
                    "event.name": "voice.control_plane",
                    "operation": "first_data_channel_send",
                    "pc_id": segments.pc_id,
                },
                timeout=30.0,
            ).record
            a_host = a_departed.get("service.instance.id")
            b_host = b_sent.get("service.instance.id")
            gate_measured["processes"] = {
                "main": processes.main,
                "workers": sorted(processes.workers),
                "a_host": a_host,
                "a_pc_id": a_departed.get("pc_id"),
                "b_host": b_host,
            }
            gate_conjuncts["main_sent_the_push"] = (
                push.get("service.instance.id") == processes.main
            )
            assert push.get("service.instance.id") == processes.main, (
                f"the push did not come from main: {gate_measured['processes']!r}, "
                f"{push!r}"
            )
            in_workers = (
                a_host in processes.workers
                and b_host in processes.workers
                and a_host != b_host
            )
            gate_conjuncts["a_and_b_in_distinct_workers"] = in_workers
            assert in_workers, (
                "A and B did not run in two workers, neither of them main: "
                f"{gate_measured['processes']!r}"
            )
        finally:
            b_pc_id = gate_witness.get("b_pc_id")
            if isinstance(b_pc_id, str):
                round_trips = _commit_round_trips(cursor.snapshot(), b_pc_id)
                gate_measured["b_commit_round_trip_ms"] = round_trips
                print(
                    f"[i8] pc_id={b_pc_id} commit_round_trip_ms={round_trips}"
                    "(recorded) "
                    f"dc_open_to_listening_ms={b_dc_open_to_listening_ms}(gated)",
                    flush=True,
                )
            # No conjunct means the run failed before B's connect was read: a HOLE.
            if gate_conjuncts:
                print_gate_assertion(
                    "AC-12-departure",
                    "b-connects-promptly-while-a-persists-the-released-turn",
                    gate_conjuncts,
                    start="A's user turn is released",
                    end="A persists the released user turn and answer",
                    measured=gate_measured,
                    witness=gate_witness,
                    default=None,
                )
            if visibility_session is not None:
                show_page(page, visibility_session)
