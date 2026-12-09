"""Prove AC-3 when a reconnect interrupts the owner's real held gesture.

The shipped app runs in a real browser with real audio input, backend, and
transport. The owner presses the microphone with a real pointer, keeps holding
while the current peer is closed, speaks through the replacement connection,
and releases only after another complete spoken pass. This is AC-3's
"reconnect mid-utterance" case, including any cancellation caused by disabling
the microphone during recovery.

The observation window runs from the press through the companion's answer to
this message. Within it, the gesture must stay live and produce one complete
audio envelope, one durable user message in the original conversation, and one
assistant reply.
"""

from __future__ import annotations

import json
from typing import cast

import pytest
from playwright.sync_api import Page

from tests.suites.e2e.test_my_reconnection_stalls_while_my_message_is_being_understood import (
    CONNECT_CEILING_MS,
    INFERENCE_CEILING_MS,
    TRAILING_SILENCE_SAMPLES,
    _cancel_mic,  # pyright: ignore[reportPrivateUsage]
    _delivery_snapshot,  # pyright: ignore[reportPrivateUsage]
    _every_user_turn,  # pyright: ignore[reportPrivateUsage]
    _instrument,  # pyright: ignore[reportPrivateUsage]
    _message_cursor,  # pyright: ignore[reportPrivateUsage]
    _object_records,  # pyright: ignore[reportPrivateUsage]
    _open_new_conversation,  # pyright: ignore[reportPrivateUsage]
    _press_mic,  # pyright: ignore[reportPrivateUsage]
    _release_mic,  # pyright: ignore[reportPrivateUsage]
    _wait_for_delivery,  # pyright: ignore[reportPrivateUsage]
)

pytestmark = pytest.mark.e2e


def _required_int(record: dict[str, object], field: str, snapshot: object) -> int:
    """Return one externally observed integer field."""
    value = record.get(field)
    assert isinstance(value, int), f"{field!r} was not an integer: {snapshot!r}"
    assert not isinstance(value, bool), (
        f"{field!r} was a boolean, not an integer: {snapshot!r}"
    )
    return value


def test_a_message_i_am_still_speaking_survives_a_reconnect(
    loop_aligned_speaking_page: Page,
    real_voice_server: str,
) -> None:
    """One held real-pointer message survives a reconnect exactly once.

    The observation window is from the press through the companion's answer to
    this message, so a delayed duplicate cannot escape the exact-count checks.
    """
    page = loop_aligned_speaking_page
    _instrument(page)
    _open_new_conversation(page, real_voice_server)

    initial = _delivery_snapshot(page)
    old_peer = _required_int(initial, "currentPeer", initial)
    session_id = initial.get("openSessionId")
    assert isinstance(session_id, str), (
        f"the new conversation had no string identity: {initial!r}"
    )
    assert session_id, f"the new conversation identity was empty: {initial!r}"
    initial_received = _object_records(initial.get("received"), "initial wire messages")
    old_session_frames = [
        message
        for message in initial_received
        if message.get("peer") == old_peer
        and message.get("type") == "session"
        and message.get("session_id") == session_id
    ]
    assert old_session_frames, (
        f"the original peer carried no session frame for the conversation: {initial!r}"
    )
    assert old_session_frames[-1].get("resumed") is False, (
        f"the new conversation unexpectedly resumed existing state: {initial!r}"
    )
    user_turns_before = {str(turn.get("key")) for turn in _every_user_turn(page)}

    # Calibrate against one whole fixture pass, then abandon only that calibration.
    calibration_cursor = _press_mic(page, pointer_id=102)
    _wait_for_delivery(
        page,
        """() => window.__micLoop.speechTransitions >= 1
          && window.__micLoop.quietTransitions >= 1
          && window.__micLoop.state === 'quiet'""",
        None,
        "the native microphone stream never reached its trailing silence",
        timeout_ms=INFERENCE_CEILING_MS,
    )
    _cancel_mic(page, pointer_id=102, voice_cursor=calibration_cursor)
    raw_press_baseline: object = page.evaluate(
        """() => ({
          speech: window.__micLoop.speechTransitions,
          quiet: window.__micLoop.quietTransitions,
          samples: window.__micLoop.pcmSamples,
          loop: window.__fakeMicLoopSamples,
        })"""
    )
    press_snapshot = _delivery_snapshot(page)
    assert isinstance(raw_press_baseline, dict), (
        f"the microphone press baseline was not an object: {press_snapshot!r}"
    )
    press_baseline = cast("dict[str, object]", raw_press_baseline)
    press_speech = _required_int(press_baseline, "speech", press_snapshot)
    _required_int(press_baseline, "quiet", press_snapshot)
    pcm_samples_at_press = _required_int(press_baseline, "samples", press_snapshot)
    loop_samples = _required_int(press_baseline, "loop", press_snapshot)
    assert loop_samples > 0, (
        f"the fake microphone loop length was not positive: {press_snapshot!r}"
    )

    reconnect_cursor = _message_cursor(page)
    voice_cursor = _press_mic(page, pointer_id=2)
    _wait_for_delivery(
        page,
        """counts => {
          const capture = window.__pressCaptures.at(-1);
          return window.__micLoop.speechTransitions > counts.speech
            && capture?.pcm_samples > 0
            && window.__micLoop.pcmSamples - counts.samples
              >= capture.pcm_samples;
        }""",
        {"speech": press_speech, "samples": pcm_samples_at_press},
        "the held gesture captured no spoken PCM before the reconnect",
        timeout_ms=INFERENCE_CEILING_MS,
    )
    raw_flap_baseline: object = page.evaluate(
        """args => {
          const baseline = {
            speech: window.__micLoop.speechTransitions,
            quiet: window.__micLoop.quietTransitions,
            samples: window.__micLoop.pcmSamples,
            loop: window.__fakeMicLoopSamples,
          };
          window.__beginReconnect('mid-utterance', false, args.cursor);
          return baseline;
        }""",
        {"cursor": reconnect_cursor},
    )
    flap_snapshot = _delivery_snapshot(page)
    assert isinstance(raw_flap_baseline, dict), (
        f"the microphone reconnect baseline was not an object: {flap_snapshot!r}"
    )
    flap_baseline = cast("dict[str, object]", raw_flap_baseline)
    flap_speech = _required_int(flap_baseline, "speech", flap_snapshot)
    flap_quiet = _required_int(flap_baseline, "quiet", flap_snapshot)
    pcm_samples_at_flap = _required_int(flap_baseline, "samples", flap_snapshot)
    flap_loop_samples = _required_int(flap_baseline, "loop", flap_snapshot)
    assert flap_loop_samples == loop_samples, (
        f"the fixture loop length changed during the held gesture: {flap_snapshot!r}"
    )
    assert pcm_samples_at_flap > pcm_samples_at_press, (
        f"the reconnect happened before the held gesture captured PCM: {flap_snapshot!r}"
    )

    _wait_for_delivery(
        page,
        """args => {
          const snapshot = window.__voiceDeliverySnapshot();
          const newPeer = snapshot.currentPeer;
          const sameSession = newPeer !== args.oldPeer
            && snapshot.received.some(
              (message) => message.peer === newPeer
                && message.type === 'session'
                && message.session_id === args.sessionId
            );
          return sameSession
            && window.__micLoop.speechTransitions > args.speech
            && window.__micLoop.quietTransitions > args.quiet
            && window.__micLoop.state === 'quiet'
            && window.__micLoop.quietSamples >= args.tail
            && window.__micLoop.pcmSamples - args.samples >= args.loop;
        }""",
        {
            "oldPeer": old_peer,
            "sessionId": session_id,
            "speech": flap_speech,
            "quiet": flap_quiet,
            "tail": TRAILING_SILENCE_SAMPLES,
            "samples": pcm_samples_at_flap,
            "loop": flap_loop_samples,
        },
        "the replacement peer never resumed the same session while a further "
        "spoken pass remained held",
        timeout_ms=CONNECT_CEILING_MS,
    )
    reconnected = _delivery_snapshot(page)
    new_peer = _required_int(reconnected, "currentPeer", reconnected)
    assert new_peer != old_peer, (
        f"the reconnect did not replace peer {old_peer}: {reconnected!r}"
    )

    _release_mic(page, pointer_id=2, voice_cursor=voice_cursor)
    _wait_for_delivery(
        page,
        """peer => {
          const sent = window.__voiceDeliverySnapshot().sent.filter(
            (message) => message.peer === peer && message.type === 'audio_turn'
          );
          const turnIds = [...new Set(sent
            .filter((message) => message.phase === 'chunk'
              && Number.isInteger(message.pcm_bytes)
              && message.pcm_bytes > 0)
            .map((message) => message.turn_id))];
          if (turnIds.length !== 1) return false;
          const phases = sent
            .filter((message) => message.turn_id === turnIds[0])
            .map((message) => message.phase);
          return phases.includes('begin')
            && phases.includes('chunk')
            && phases.includes('end');
        }""",
        new_peer,
        "the released gesture never sent a complete envelope on the replacement peer",
        timeout_ms=INFERENCE_CEILING_MS,
    )
    envelope_snapshot = _delivery_snapshot(page)
    all_sent = _object_records(envelope_snapshot.get("sent"), "sent audio messages")
    pcm_turn_ids = {
        str(message.get("turn_id"))
        for message in all_sent
        if message.get("type") == "audio_turn"
        and message.get("phase") == "chunk"
        and isinstance(message.get("pcm_bytes"), int)
        and not isinstance(message.get("pcm_bytes"), bool)
        and cast("int", message["pcm_bytes"]) > 0
    }
    assert len(pcm_turn_ids) == 1, (
        "one held gesture did not carry PCM under exactly one turn id: "
        f"{envelope_snapshot!r}"
    )
    turn_id = pcm_turn_ids.pop()
    assert turn_id, f"the held gesture's PCM had an empty id: {envelope_snapshot!r}"
    assert turn_id != "None", (
        f"the held gesture's PCM had no turn identity: {envelope_snapshot!r}"
    )

    _wait_for_delivery(
        page,
        """args => {
          const received = window.__voiceDeliverySnapshot().received;
          return received.some(
            (message) => message.peer === args.peer
              && message.type === 'audio_turn_ack'
              && message.turn_id === args.turnId
              && message.status === 'accepted'
          ) && received.some(
            (message) => (
              message.peer === args.peer
                && message.type === 'transcript'
                && message.role === 'user'
            ) || (
              message.peer === args.peer
                && message.type === 'session'
                && Array.isArray(message.turns)
                && message.turns.some((turn) => turn.role === 'user')
            )
          );
        }""",
        {"peer": new_peer, "turnId": turn_id},
        "the replacement peer never accepted the held turn as a user message",
        timeout_ms=INFERENCE_CEILING_MS,
    )
    _wait_for_delivery(
        page,
        """peer => window.__voiceDeliverySnapshot().received.some(
          (message) => message.peer === peer
            && message.type === 'transcript'
            && message.role === 'assistant'
            && String(message.text || '').trim() !== ''
        )""",
        new_peer,
        "the companion never answered the message held across the reconnect",
        timeout_ms=INFERENCE_CEILING_MS,
    )

    terminal = _delivery_snapshot(page)
    terminal_sent = _object_records(terminal.get("sent"), "terminal sent messages")
    terminal_received = _object_records(
        terminal.get("received"), "terminal received messages"
    )
    raw_voice = terminal.get("voice")
    assert isinstance(raw_voice, list), (
        f"the voice event log was not a list: {terminal!r}"
    )
    gesture_voice = cast("list[object]", raw_voice)[voice_cursor:]
    gesture_ends: list[list[object]] = []
    for raw_event in gesture_voice:
        if not isinstance(raw_event, list):
            continue
        event = cast("list[object]", raw_event)
        if event and event[0] == "end":
            gesture_ends.append(event)
    non_cancelled_ends = [
        event for event in gesture_ends if len(event) > 1 and event[1] is False
    ]
    gesture_sent = [
        message
        for message in terminal_sent
        if message.get("type") == "audio_turn" and message.get("turn_id") == turn_id
    ]
    gesture_pcm_ids = {
        str(message.get("turn_id"))
        for message in terminal_sent
        if message.get("type") == "audio_turn"
        and message.get("phase") == "chunk"
        and isinstance(message.get("pcm_bytes"), int)
        and not isinstance(message.get("pcm_bytes"), bool)
        and cast("int", message["pcm_bytes"]) > 0
    }
    new_peer_envelope = [
        message for message in gesture_sent if message.get("peer") == new_peer
    ]
    new_peer_phases = [message.get("phase") for message in new_peer_envelope]
    positive_chunks = [
        message
        for message in new_peer_envelope
        if message.get("phase") == "chunk"
        and isinstance(message.get("pcm_bytes"), int)
        and not isinstance(message.get("pcm_bytes"), bool)
        and cast("int", message["pcm_bytes"]) > 0
    ]
    sent_pcm_samples = sum(
        cast("int", message["pcm_bytes"]) // 2
        for message in gesture_sent
        if message.get("phase") == "chunk"
        and isinstance(message.get("pcm_bytes"), int)
        and not isinstance(message.get("pcm_bytes"), bool)
    )
    captured_before_flap = pcm_samples_at_flap - pcm_samples_at_press
    accepted = [
        message
        for message in terminal_received
        if message.get("type") == "audio_turn_ack"
        and message.get("turn_id") == turn_id
        and message.get("status") == "accepted"
    ]
    added_user_turns = [
        turn
        for turn in _every_user_turn(page)
        if str(turn.get("key")) not in user_turns_before
    ]
    # Identity, not a count: an earlier test's late turn may land on this shared
    # server meanwhile, while any copy of this gesture carries the id it was sent with.
    added_for_this_gesture = [
        turn for turn in added_user_turns if turn.get("client_turn_id") == turn_id
    ]
    added_here = [
        turn for turn in added_user_turns if turn.get("session_id") == session_id
    ]
    assistant_replies = [
        message
        for message in terminal_received
        if message.get("peer") == new_peer
        and message.get("type") == "transcript"
        and message.get("role") == "assistant"
        and str(message.get("text") or "").strip()
    ]
    conjuncts = {
        "one_gesture_end": len(gesture_ends) == 1,
        "gesture_not_cancelled": len(non_cancelled_ends) == 1,
        "one_pcm_turn_id": gesture_pcm_ids == {turn_id},
        "replacement_peer_begin_once": new_peer_phases.count("begin") == 1,
        "replacement_peer_carries_pcm": bool(positive_chunks),
        "replacement_peer_end_once": new_peer_phases.count("end") == 1,
        "pre_reconnect_pcm_retained": sent_pcm_samples >= captured_before_flap,
        "one_accepted_ack": len(accepted) == 1,
        "ack_on_replacement_peer": bool(accepted)
        and accepted[0].get("peer") == new_peer,
        "one_stored_turn_under_gesture_id": len(added_for_this_gesture) == 1,
        "stored_in_original_conversation": bool(added_for_this_gesture)
        and added_for_this_gesture[0].get("session_id") == session_id,
        "one_new_turn_in_conversation": len(added_here) == 1,
        "one_reply_on_replacement_peer": len(assistant_replies) == 1,
        "original_conversation_kept": terminal.get("openSessionId") == session_id,
        "no_probe_errors": not terminal.get("parseErrors")
        and not terminal.get("operationErrors"),
    }
    print(
        "GATE_ASSERTION "
        + json.dumps(
            {
                "ac": "AC-3-mid-utterance",
                "claim": "a-held-message-survives-a-reconnect-whole-and-once",
                "conjuncts": conjuncts,
                "evaluated": True,
                "passed": all(conjuncts.values()),
                "measured": {
                    "captured_before_flap": captured_before_flap,
                    "sent_pcm_samples": sent_pcm_samples,
                    "accepted_count": len(accepted),
                    "added_for_this_gesture_count": len(added_for_this_gesture),
                    "added_here_count": len(added_here),
                    "reply_count": len(assistant_replies),
                },
                "window": {
                    "start": "press",
                    "end": "the companion's answer to this message",
                },
                "witness": {
                    "turn_id": turn_id,
                    "old_peer": old_peer,
                    "new_peer": new_peer,
                    "session_id": session_id,
                },
            },
            sort_keys=True,
            separators=(",", ":"),
        ),
        flush=True,
    )
    assert len(gesture_ends) == 1, (
        f"the reconnect duplicated or ended no held gesture: {terminal!r}"
    )
    assert len(non_cancelled_ends) == 1, (
        f"the reconnect cancelled the owner's held gesture: {terminal!r}"
    )
    assert gesture_pcm_ids == {turn_id}, (
        f"PCM from one held gesture used more than one turn id: {terminal!r}"
    )
    assert new_peer_phases.count("begin") == 1, (
        f"the replacement peer lacked exactly one begin frame: {terminal!r}"
    )
    assert positive_chunks, (
        f"the replacement peer envelope carried no PCM: {terminal!r}"
    )
    assert new_peer_phases.count("end") == 1, (
        f"the replacement peer lacked exactly one end frame: {terminal!r}"
    )
    assert sent_pcm_samples >= captured_before_flap, (
        "the replacement envelope discarded PCM captured before the reconnect: "
        f"captured_before_flap={captured_before_flap}, "
        f"sent_samples={sent_pcm_samples}, snapshot={terminal!r}"
    )
    assert len(accepted) == 1, (
        f"the held turn did not receive exactly one accepted ACK: {terminal!r}"
    )
    assert accepted[0].get("peer") == new_peer, (
        f"the accepted ACK arrived on the wrong peer: {terminal!r}"
    )
    assert len(added_for_this_gesture) == 1, (
        "one held gesture did not store exactly one user turn under its id: "
        f"added={added_user_turns!r}, snapshot={terminal!r}"
    )
    assert added_for_this_gesture[0].get("session_id") == session_id, (
        "the held gesture landed in the wrong conversation: "
        f"added={added_for_this_gesture!r}, snapshot={terminal!r}"
    )
    assert len(added_here) == 1, (
        "the conversation under test did not gain exactly one user turn: "
        f"added={added_here!r}, snapshot={terminal!r}"
    )
    assert len(assistant_replies) == 1, (
        "the held gesture did not receive exactly one companion reply on the "
        f"replacement peer: {terminal!r}"
    )
    assert terminal.get("openSessionId") == session_id, (
        f"the app left the original conversation during delivery: {terminal!r}"
    )
    assert not terminal.get("parseErrors"), (
        f"the reconnect probe could not parse a message: {terminal!r}"
    )
    assert not terminal.get("operationErrors"), (
        f"the reconnect probe observed an operation error: {terminal!r}"
    )
