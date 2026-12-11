"""Real utterances are each answered once at their server reply boundary.

The test starts from a blank conversation, so an assistant bubble before the
first press is necessarily unsolicited. The separated-turn carrier waits for a
completed reply before the next send and still requires two replies. The close-
turn carrier lets the server drain both turns at one or two reply boundaries,
then requires one durable audio reply per boundary and one drain per client
turn.

Only the microphone driver is deterministic. Capture, WebRTC transport, STT,
the model, transcript delivery, and the shipped UI all remain real.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Page

from tests.suites.e2e.voice_helpers import (
    SPOKEN_PHRASES,
    UTTERANCE_COUNT,
    audio_turn_ids,
    current_session_id,
    open_empty_conversation,
    received,
    say_one_utterance,
    ui_observation,
    voice_gestures,
    voice_transcripts,
    wait_for,
)
from tests.utils.reply_boundaries import _wait_for_reply_window
from tests.utils.server_events import ServerEventCursor

pytestmark = pytest.mark.e2e

_CLOSE_UTTERANCE_GAP_MS = 350
_INFERENCE_CEILING_MS = 120_000


def _emit_gate(
    *,
    claim: str,
    passed: bool,
    measured: Mapping[str, object],
    reddening_values: Mapping[str, object],
    **context: object,
) -> None:
    """Emit one machine-readable AC-7 assertion."""
    print(
        "GATE_ASSERTION "
        + json.dumps(
            {
                "ac": "AC-7",
                "claim": claim,
                "evaluated": True,
                "passed": passed,
                "measured": dict(measured),
                "reddening_values": dict(reddening_values),
                **context,
            },
            sort_keys=True,
        ),
        flush=True,
    )


def _current_session_wire_window(page: Page) -> tuple[str, list[Mapping[str, object]]]:
    """Return the current session id and frames observed since its session frame."""
    wait_for(
        page,
        """() => {
          let current = null;
          try {
            current = (0, eval)(
              "typeof openSessionId === 'string' ? openSessionId : null"
            );
          } catch {}
          return Boolean(current) && (window.__voiceReceived || []).some(
            (message) => message?.type === "session"
              && message.session_id === current
          );
        }""",
        None,
        "the wire observer did not record the current session frame",
    )
    session_id = current_session_id(page)
    messages = received(page)
    session_indexes = [
        index
        for index, message in enumerate(messages)
        if message.get("type") == "session"
        and message.get("session_id") == session_id
    ]
    assert session_indexes, (
        f"the wire observer had no frame for current session {session_id!r}: "
        f"{messages!r}"
    )
    return session_id, messages[session_indexes[-1] :]


def _assert_live_empty_pre_utterance_window(page: Page) -> tuple[str, int]:
    """Prove both observers live before asserting no unsolicited reply."""
    session_id, wire_window = _current_session_wire_window(page)
    session_witnesses = [
        message
        for message in wire_window
        if message.get("type") == "session"
        and message.get("session_id") == session_id
    ]
    wire_replies = [
        message
        for message in wire_window
        if message.get("type") == "transcript"
        and message.get("role") == "assistant"
    ]
    ui = ui_observation(page)
    heartbeat_count = ui.get("heartbeatRecords")
    mutation_count = ui.get("mutationRecords")
    assistant_additions = ui.get("assistantAdditions")
    assert isinstance(heartbeat_count, int), (
        f"the UI observer heartbeat count was not an integer: {ui!r}"
    )
    assert isinstance(mutation_count, int), (
        f"the UI observer mutation count was not an integer: {ui!r}"
    )
    assert isinstance(assistant_additions, list), (
        f"the UI observer assistant collection was not a list: {ui!r}"
    )
    observed_assistants = cast("list[object]", assistant_additions)
    print(
        "GATE_ASSERTION "
        + json.dumps(
            {
                "ac": "AC-7",
                "claim": "no_unsolicited_pre_utterance_reply",
                "evaluated": True,
                "observation_window": "current session frame to first utterance",
                "wire_frame_count": len(wire_window),
                "wire_reply_count": len(wire_replies),
                "wire_witness": session_witnesses[-1] if session_witnesses else None,
                "ui_mutation_count": mutation_count,
                "ui_heartbeat_count": heartbeat_count,
                "ui_reply_count": len(observed_assistants),
                "reddening_values": {
                    "wire_reply_count": 1,
                    "ui_reply_count": 1,
                    "wire_witness_count": 0,
                    "ui_heartbeat_count": 0,
                },
            },
            sort_keys=True,
        ),
        flush=True,
    )
    assert len(session_witnesses) > 0, (
        "the current-session wire collection was blind before the zero-reply "
        f"assertion: session={session_id!r}, observed={wire_window!r}"
    )
    assert heartbeat_count > 0, (
        "the UI observer recorded no heartbeat before the zero-reply assertion: "
        f"{ui!r}"
    )
    assert len(wire_replies) == 0, (
        "the assistant sent an unsolicited transcript in the live pre-utterance "
        f"window: {wire_replies!r}"
    )
    assert len(observed_assistants) == 0, (
        "the live DOM observer recorded an unsolicited assistant reply before "
        f"the first utterance: {observed_assistants!r}"
    )
    return session_id, len(received(page))


def _wait_for_turn_to_settle(
    page: Page,
    *,
    utterance_number: int,
    received_before: int,
    previous_turn_ids: set[str],
) -> str:
    """Wait for one accepted transcript/reply cycle and return its new turn id."""
    wait_for(
        page,
        """(previousIds) => {
          const sent = window.__voiceSent || [];
          const ids = new Set(
            sent.filter(
              (message) => message && message.type === "audio_turn" && message.turn_id
            ).map((message) => message.turn_id)
          );
          return [...ids].some((turnId) => !previousIds.includes(turnId));
        }""",
        sorted(previous_turn_ids),
        f"utterance {utterance_number} never opened a correlated audio turn",
    )
    new_turn_ids = audio_turn_ids(page) - previous_turn_ids
    assert len(new_turn_ids) == 1, (
        f"utterance {utterance_number} opened {len(new_turn_ids)} turns: "
        f"{sorted(new_turn_ids)}"
    )
    turn_id = new_turn_ids.pop()

    wait_for(
        page,
        """(turnId) => (window.__voiceReceived || []).some(
          (message) => message
            && message.type === "audio_turn_ack"
            && message.turn_id === turnId
            && message.status === "accepted"
        )""",
        turn_id,
        f"utterance {utterance_number} ({turn_id}) was never accepted",
    )
    wait_for(
        page,
        """([expected, phrases]) => {
          const users = (window.__voiceReceived || []).filter(
            (message) => message
              && message.type === "transcript"
              && message.role === "user"
          );
          return users.length >= expected
            && phrases.some(
              (phrase) => String(users[expected - 1].text || "")
                .toLowerCase()
                .includes(phrase)
            );
        }""",
        [utterance_number, list(SPOKEN_PHRASES)],
        f"utterance {utterance_number} ({turn_id}) was not transcribed as spoken",
    )
    wait_for(
        page,
        """(startingAt) => {
          const messages = window.__voiceReceived || [];
          const reply = messages
            .map((message, index) => ({message, index}))
            .find(({message, index}) => index >= startingAt
              && message
              && message.type === "transcript"
              && message.role === "assistant"
            );
          if (!reply) return false;
          return messages.slice(reply.index + 1).some(
            (message) => message
              && message.type === "presence"
              && message.state === "listening"
          );
        }""",
        received_before,
        f"utterance {utterance_number} ({turn_id}) never reached a settled reply",
    )
    return turn_id


def test_utterances_separated_by_completed_replies_each_receive_their_own_reply(
    webrtc_page: Page, real_voice_server: str
) -> None:
    """No reply is unsolicited, duplicated, or missing across two real turns."""
    page = webrtc_page
    open_empty_conversation(page, real_voice_server)
    _assert_live_empty_pre_utterance_window(page)

    assert voice_transcripts(page, "assistant") == [], (
        "the assistant replied before the owner sent any utterance"
    )
    assert page.locator(".msg.assistant").count() == 0, (
        "the app rendered an unsolicited assistant reply in a blank conversation"
    )

    turn_ids: set[str] = set()
    for utterance_number in range(1, UTTERANCE_COUNT + 1):
        replies_before = len(voice_transcripts(page, "assistant"))
        received_before = len(received(page))

        say_one_utterance(page)
        turn_id = _wait_for_turn_to_settle(
            page,
            utterance_number=utterance_number,
            received_before=received_before,
            previous_turn_ids=turn_ids,
        )
        turn_ids.add(turn_id)

        replies = voice_transcripts(page, "assistant")
        visible_replies = page.locator(".msg.assistant").all_text_contents()
        assert len(replies) == replies_before + 1, (
            f"utterance {utterance_number} ({turn_id}) changed the wire reply "
            f"count from {replies_before} to {len(replies)}: {replies!r}"
        )
        assert len(visible_replies) == utterance_number, (
            f"after utterance {utterance_number} ({turn_id}), the app rendered "
            f"{len(visible_replies)} replies: {visible_replies!r}"
        )

    user_transcripts = voice_transcripts(page, "user")
    assistant_transcripts = voice_transcripts(page, "assistant")
    assert len(turn_ids) == UTTERANCE_COUNT, (
        f"{UTTERANCE_COUNT} utterances used {len(turn_ids)} turn ids: {turn_ids!r}"
    )
    assert len(user_transcripts) == UTTERANCE_COUNT, (
        f"{UTTERANCE_COUNT} utterances produced {len(user_transcripts)} "
        f"user transcripts: {user_transcripts!r}"
    )
    assert len(assistant_transcripts) == UTTERANCE_COUNT, (
        f"{UTTERANCE_COUNT} utterances produced {len(assistant_transcripts)} "
        f"assistant replies: {assistant_transcripts!r}"
    )
    print(
        "GATE_ASSERTION "
        + json.dumps(
            {
                "ac": "AC-7",
                "claim": "separated_turn_reply_cardinality",
                "evaluated": True,
                "observation_window": (
                    "first utterance through the second reply followed by listening"
                ),
                "sent_turn_ids": sorted(turn_ids),
                "assistant_reply_count": len(assistant_transcripts),
                "expected_reply_count": UTTERANCE_COUNT,
                "passed": len(assistant_transcripts) == UTTERANCE_COUNT,
                "reddening_values": {"assistant_reply_count": [0, 1, 3]},
            },
            sort_keys=True,
        ),
        flush=True,
    )


def test_close_utterances_are_each_answered_exactly_once(
    webrtc_page: Page,
    real_voice_server: str,
    real_voice_server_log_path: Path,
) -> None:
    """Each close turn belongs to exactly one reply boundary."""
    page = webrtc_page
    open_empty_conversation(page, real_voice_server)
    session_id, received_before = _assert_live_empty_pre_utterance_window(page)

    with ServerEventCursor(real_voice_server_log_path) as server_events:
        say_one_utterance(page)
        first_release_at = time.monotonic()
        inference_deadline = first_release_at + _INFERENCE_CEILING_MS / 1_000
        page.wait_for_timeout(_CLOSE_UTTERANCE_GAP_MS)
        say_one_utterance(page)

        gestures = voice_gestures(page)
        starts = [gesture for gesture in gestures if gesture.get("type") == "start"]
        releases = [
            gesture
            for gesture in gestures
            if gesture.get("type") == "end"
            and gesture.get("cancelled") is False
        ]
        assert len(starts) == 2, (
            f"the close-utterance window observed {len(starts)} presses: {gestures!r}"
        )
        assert len(releases) == 2, (
            f"the close-utterance window observed {len(releases)} releases: {gestures!r}"
        )
        second_press = starts[1].get("at")
        first_release = releases[0].get("at")
        assert isinstance(second_press, int | float), (
            f"the second press had no renderer timestamp: {starts[1]!r}"
        )
        assert isinstance(first_release, int | float), (
            f"the first release had no renderer timestamp: {releases[0]!r}"
        )
        inter_send_gap_ms = float(second_press) - float(first_release)
        assert inter_send_gap_ms >= 0, (
            "the second utterance began before the first was released: "
            f"gap={inter_send_gap_ms:.1f}ms, gestures={gestures!r}"
        )
        assert inter_send_gap_ms < 2_000, (
            "the two completed utterances were not sent less than two seconds apart: "
            f"gap={inter_send_gap_ms:.1f}ms, gestures={gestures!r}"
        )

        turn_ids = audio_turn_ids(page)
        assert len(turn_ids) == 2, (
            f"two close utterances opened {len(turn_ids)} client turns: {turn_ids!r}"
        )
        ordered_turn_ids = sorted(turn_ids)
        reply_window = _wait_for_reply_window(
            server_events,
            turn_ids,
            deadline=inference_deadline,
        )

    boundary_count = len(reply_window.boundaries)
    client_wait_failure: str | None = None
    remaining_ms = max(1, round((inference_deadline - time.monotonic()) * 1_000))
    try:
        wait_for(
            page,
            """([startingAt, expectedReplies]) => {
              const messages = (window.__voiceReceived || []).slice(startingAt);
              const replies = messages
                .map((message, index) => ({message, index}))
                .filter(({message}) => message?.type === "transcript"
                  && message.role === "assistant");
              const users = document.querySelectorAll(
                ".msg.user:not([data-voice-pending])"
                  + ":not([data-voice-unheard]):not([data-voice-unsent])"
              );
              const withAudio = replies.every(({message, index}) =>
                message.has_audio === true || messages.slice(index + 1).some(
                  (candidate) => candidate?.type === "transcript_audio"
                    && candidate.role === "assistant"
                    && candidate.id === message.id
                )
              );
              return replies.length >= expectedReplies
                && users.length >= 2
                && withAudio;
            }""",
            [received_before, boundary_count],
            "the bounded reply window did not reach client audio and user UI completion",
            timeout_ms=remaining_ms,
        )
    except AssertionError as exc:
        client_wait_failure = str(exc)

    window_messages = received(page)[received_before:]
    assistant_replies = [
        message
        for message in window_messages
        if message.get("type") == "transcript"
        and message.get("role") == "assistant"
    ]
    attachments = [
        message
        for message in window_messages
        if message.get("type") == "transcript_audio"
        and message.get("role") == "assistant"
    ]
    assistant_reply_positions = [
        (index, message)
        for index, message in enumerate(window_messages)
        if message.get("type") == "transcript"
        and message.get("role") == "assistant"
    ]
    reply_audio = [
        message.get("has_audio") is True
        or any(
            candidate.get("type") == "transcript_audio"
            and candidate.get("role") == "assistant"
            and candidate.get("id") == message.get("id")
            for candidate in window_messages[index + 1 :]
        )
        for index, message in assistant_reply_positions
    ]
    user_transcripts = [
        message
        for message in window_messages
        if message.get("type") == "transcript" and message.get("role") == "user"
    ]
    visible_users = cast(
        "list[dict[str, str | None]]",
        page.locator(
            ".msg.user:not([data-voice-pending])"
            ":not([data-voice-unheard]):not([data-voice-unsent])"
        ).evaluate_all(
            """nodes => nodes.map(node => ({
              turnId: node.dataset.turnId || null,
              text: (node.dataset.transcript || node.textContent || '').trim(),
            }))"""
        ),
    )
    stored_user_ids = [message.get("id") for message in user_transcripts]
    visible_user_ids = [message.get("turnId") for message in visible_users]

    drained = [
        event
        for event in reply_window.events
        if event.record.get("event.name") == "voice.turn_drained"
        and event.record.get("turn_id") in turn_ids
    ]
    drain_counts = Counter(str(event.record.get("turn_id")) for event in drained)
    drain_passed = all(drain_counts[turn_id] == 1 for turn_id in turn_ids)
    boundary_passed = (
        not reply_window.timed_out
        and not reply_window.pending_drains
        and boundary_count in {1, 2}
        and all(
            len(boundary.terminals) == 1 and len(boundary.archives) == 1
            for boundary in reply_window.boundaries
        )
    )
    client_reply_passed = (
        boundary_count in {1, 2}
        and len(assistant_replies) == boundary_count
        and len(reply_audio) == boundary_count
        and all(reply_audio)
    )
    users_passed = (
        len(user_transcripts) == 2
        and all(isinstance(identifier, int) for identifier in stored_user_ids)
        and len(set(stored_user_ids)) == 2
        and all(
            message.get("session_id") == session_id for message in user_transcripts
        )
        and len(visible_users) == 2
        and set(visible_user_ids) == {str(identifier) for identifier in stored_user_ids}
        and all(message.get("text") for message in visible_users)
    )

    observation_window = (
        "first real release through all client-turn drains and every boundary archive"
    )
    common_context: dict[str, object] = {
        "session_id": session_id,
        "observation_window": observation_window,
        "inference_ceiling_ms": _INFERENCE_CEILING_MS,
        "inter_send_gap_ms": round(inter_send_gap_ms, 1),
        "sent_turn_ids": ordered_turn_ids,
    }
    _emit_gate(
        claim="each_close_client_turn_drained_exactly_once",
        passed=drain_passed,
        measured={
            "per_turn_drain_count": dict(drain_counts),
            "pending_drain_count": len(reply_window.pending_drains),
            "window_timed_out": reply_window.timed_out,
        },
        reddening_values={"per_turn_drain_count": [0, 2]},
        **common_context,
    )
    _emit_gate(
        claim="each_close_turn_boundary_has_one_terminal_and_one_archive",
        passed=boundary_passed,
        measured={
            "boundary_count": boundary_count,
            "boundaries": [
                {
                    "turn_ids": [
                        event.record.get("turn_id") for event in boundary.drains
                    ],
                    "start_ordinal": boundary.started.ordinal,
                    "terminal_count": len(boundary.terminals),
                    "archive_count": len(boundary.archives),
                }
                for boundary in reply_window.boundaries
            ],
            "window_timed_out": reply_window.timed_out,
        },
        reddening_values={
            "boundary_count": [0, 3],
            "per_boundary_terminal_count": [0, 2],
            "per_boundary_archive_count": [0, 2],
        },
        **common_context,
    )
    _emit_gate(
        claim="client_receives_one_audio_reply_per_close_turn_boundary",
        passed=client_reply_passed,
        measured={
            "boundary_count": boundary_count,
            "assistant_transcript_count": len(assistant_replies),
            "assistant_reply_has_audio": reply_audio,
            "transcript_audio_attachment_count": len(attachments),
            "client_wait_failure": client_wait_failure,
        },
        reddening_values={
            "assistant_transcript_count": [0, 3],
            "assistant_reply_has_audio": False,
        },
        counted_message_type="transcript",
        **common_context,
    )
    _emit_gate(
        claim="close_user_turns_remain_two_stored_visible_messages",
        passed=users_passed,
        measured={
            "stored_user_count": len(user_transcripts),
            "stored_user_ids": stored_user_ids,
            "visible_user_count": len(visible_users),
            "visible_user_ids": visible_user_ids,
        },
        reddening_values={
            "stored_user_count": [0, 1, 3],
            "visible_user_count": [0, 1, 3],
            "unique_stored_user_ids": [0, 1],
        },
        positive_witness_for="AC-3",
        **common_context,
    )

    assert drain_passed, (
        "each close client turn must be drained exactly once: "
        f"expected={ordered_turn_ids!r}, counts={dict(drain_counts)!r}, "
        f"timed_out={reply_window.timed_out}"
    )
    assert boundary_passed, (
        "each close-turn boundary must have exactly one reply terminal and one "
        f"archived reply: boundaries={reply_window.boundaries!r}, "
        f"pending={reply_window.pending_drains!r}"
    )
    assert client_reply_passed, (
        "the client must receive one audio-bearing transcript per reply boundary: "
        f"boundaries={boundary_count}, replies={assistant_replies!r}, "
        f"audio={reply_audio!r}, wait_failure={client_wait_failure!r}"
    )
    assert users_passed, (
        "the two close utterances must remain separate stored and visible user "
        f"messages: stored={user_transcripts!r}, visible={visible_users!r}"
    )
