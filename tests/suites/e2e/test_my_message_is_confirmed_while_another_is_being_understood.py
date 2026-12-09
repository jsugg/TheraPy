"""My second message is confirmed while my first is still being understood.

Owner-visible failure: the server holds the confirmation of a stored message
until the recogniser finishes the previous one, so the second message keeps
saying "sending" and, past the client's 10 s deadline, is sent again. Carries
AC-10 durable acceptance: acceptance must not depend on Whisper speed (spec
decision 2026-10-11).
"""

from __future__ import annotations

import wave
from datetime import datetime
from functools import partial
from math import ceil, isfinite
from pathlib import Path

import pytest
from playwright.sync_api import Page

from tests.suites.e2e.inference_fault import records
from tests.suites.e2e.voice_helpers import (
    SPOKEN_WAV,
    TURN_CEILING_MS,
    audio_turn_ids,
    open_empty_conversation,
    play_spoken_fixture,
    press_held_utterance,
    release_held_utterance,
    say_one_utterance,
    sent,
    voice_gestures,
    wait_for,
)
from tests.utils.gate_marker import print_gate_assertion
from tests.utils.gate_void import declare_void
from tests.utils.server_events import ServerEvent, ServerEventCursor

pytestmark = pytest.mark.e2e

# The fewest plays of message 1, and the most its playback may take (~109 s).
_LONG_FIXTURE_PLAYS = 8
_MAX_FIXTURE_PLAYS = 32
_OVERLAP_MARGIN_S = 1.0
# Decode time grows less than linearly from one play, so size for twice the need.
_DECODE_HEADROOM = 2.0
_SAMPLE_RATE = 16_000
_SERVER_EVENT_TIMEOUT_S = TURN_CEILING_MS / 1_000


def _fixture_seconds() -> float:
    with wave.open(str(SPOKEN_WAV)) as fixture:
        return fixture.getnframes() / fixture.getframerate()


def _fixture_plays_for_decode(decode_s_per_play: float, message_2_s: float) -> int:
    """Plays of message 1 whose decode outlasts message 2 plus the margin."""
    needed_s = _DECODE_HEADROOM * (message_2_s + _OVERLAP_MARGIN_S)
    plays = ceil(needed_s / decode_s_per_play)
    return min(_MAX_FIXTURE_PLAYS, max(_LONG_FIXTURE_PLAYS, plays))


def _fastest_decode_s_per_audio_s(log_path: Path) -> float | None:
    """The fastest decode this server has logged, in seconds per second of audio."""
    ratios = [
        float(record["duration_ms"]) / 1_000 / (int(record["count"]) / _SAMPLE_RATE)
        for record in records(log_path)
        if record.get("event.name") == "voice.recording_heard_out"
        and record.get("outcome") == "success"
        and isinstance(record.get("count"), int)
        and record["count"] > 0
        and isinstance(record.get("duration_ms"), int | float)
        and record["duration_ms"] > 0
    ]
    return min(ratios, default=None)


def _require_decode_overlap(
    decode_started_at: float,
    recording_heard_out_at: float,
    admission_sent_at: float,
    admission_duration_ms: float,
) -> float:
    """Declare VOID unless message 2 reached admission inside message 1's decode."""
    admission_started_at = admission_sent_at - admission_duration_ms / 1_000
    overlap_before_heard_out_ms = (
        recording_heard_out_at - admission_started_at
    ) * 1_000
    if admission_started_at < decode_started_at or overlap_before_heard_out_ms < 1_000:
        # The scenario never formed: message 2's arrival is the stimulus (spec
        # ruling 2026-11-08 (2)). The binding conjunct is already known; arriving
        # after message 1 was heard out is the only defect that explains it false.
        sent_before_heard_out = admission_sent_at < recording_heard_out_at
        declare_void(
            "precondition",
            "message 2 did not reach admission during message 1's in-flight decode",
            {
                "decode_started": round(decode_started_at, 6),
                "admission_started": round(admission_started_at, 6),
                "recording_heard_out": round(recording_heard_out_at, 6),
                "overlap_before_heard_out_ms": round(overlap_before_heard_out_ms, 1),
                "admission_duration_ms": round(admission_duration_ms, 1),
            },
            pending={
                "admission_sent_before_message_1_heard_out": sent_before_heard_out
            },
            explains=(
                {
                    "admission_sent_before_message_1_heard_out": (
                        "message 2 reached admission only after message 1 was heard "
                        "out, so it could not be confirmed during that decode"
                    )
                }
                if admission_started_at >= recording_heard_out_at
                else {}
            ),
        )
    return overlap_before_heard_out_ms


def _ordered_audio_turn_ids(page: Page) -> list[str]:
    """Return distinct client turn ids in first-send order."""
    return list(
        dict.fromkeys(
            str(message["turn_id"])
            for message in sent(page)
            if message.get("type") == "audio_turn" and message.get("turn_id")
        )
    )


def _wait_for_completed_turn_count(page: Page, expected: int) -> None:
    """Wait until the shipped client has sent `end` for `expected` turns."""
    wait_for(
        page,
        """(expected) => new Set(
          (window.__voiceSent || [])
            .filter((message) => message?.type === "audio_turn"
              && message.phase === "end" && message.turn_id)
            .map((message) => message.turn_id)
        ).size >= expected""",
        expected,
        f"the client did not finish {expected} distinct audio turns",
    )


def _wait_for_server_event(
    cursor: ServerEventCursor,
    *,
    event_name: str,
    turn_id: str,
    outcome: str | None = None,
) -> ServerEvent:
    """Wait for one structured event correlated to a client turn."""
    expected: dict[str, object] = {
        "event.name": event_name,
        "turn_id": turn_id,
    }
    if outcome is not None:
        expected["outcome"] = outcome
    return cursor.wait_for_fields(expected, timeout=_SERVER_EVENT_TIMEOUT_S)


def _event_epoch(event: ServerEvent) -> float:
    """Parse one aware structured-log timestamp into Unix seconds."""
    stamped = event.record.get("timestamp")
    assert isinstance(stamped, str), f"missing server timestamp: {event!r}"
    moment = datetime.fromisoformat(stamped.replace("Z", "+00:00"))
    assert moment.tzinfo is not None, f"naive server timestamp: {stamped!r}"
    return moment.timestamp()


# One marker per binding assert, printed ahead of it: no `finally` to print from.
_print_gate_assertion = partial(
    print_gate_assertion,
    "AC-10",
    "message-2-is-accepted-while-message-1-is-being-understood",
    start="message 2's end reaches the server",
    end="message 1's voice.recording_heard_out",
)


def test_my_message_is_confirmed_while_another_is_being_understood(
    webrtc_page: Page,
    real_voice_server: str,
    real_voice_server_log_path: Path,
) -> None:
    """Observe from message 2's end reaching the server to message 1's recording_heard_out.

    The test reddens when the admission answer is held until the in-flight decode
    returns.
    """
    page = webrtc_page
    open_empty_conversation(page, real_voice_server)
    fixture_s = _fixture_seconds()

    with ServerEventCursor(real_voice_server_log_path) as server_events:
        decode_ratio = _fastest_decode_s_per_audio_s(real_voice_server_log_path)
        if decode_ratio is None:
            # Nothing decoded on this server yet: measure it on one utterance.
            say_one_utterance(page)
            _wait_for_completed_turn_count(page, 1)
            (calibration_turn,) = _ordered_audio_turn_ids(page)
            _wait_for_server_event(
                server_events,
                event_name="voice.recording_heard_out",
                turn_id=calibration_turn,
                outcome="success",
            )
            _wait_for_server_event(
                server_events,
                event_name="voice.reply_archived",
                turn_id=calibration_turn,
                outcome="archived",
            )
            decode_ratio = _fastest_decode_s_per_audio_s(real_voice_server_log_path)
            assert decode_ratio is not None, "the calibration decode was not logged"
        earlier_turn_ids = _ordered_audio_turn_ids(page)
        earlier_gestures = len(voice_gestures(page))
        long_fixture_plays = _fixture_plays_for_decode(
            decode_ratio * fixture_s, fixture_s
        )
        print(
            f"[decode-overlap] decode_s_per_audio_s={decode_ratio:.4f} "
            f"long_fixture_plays={long_fixture_plays}"
        )

        press_held_utterance(page)
        try:
            for _ in range(long_fixture_plays):
                play_spoken_fixture(page)
        finally:
            release_held_utterance(page)
        _wait_for_completed_turn_count(page, len(earlier_turn_ids) + 1)

        ordered_turn_ids = _ordered_audio_turn_ids(page)[len(earlier_turn_ids) :]
        assert len(ordered_turn_ids) == 1, (
            "the long message did not produce exactly one client turn before "
            f"decode: {ordered_turn_ids!r}"
        )
        first_turn_id = ordered_turn_ids[0]
        decode_started = _wait_for_server_event(
            server_events,
            event_name="voice.decode_started",
            turn_id=first_turn_id,
        )

        say_one_utterance(page)
        _wait_for_completed_turn_count(page, len(earlier_turn_ids) + 2)
        ordered_turn_ids = _ordered_audio_turn_ids(page)[len(earlier_turn_ids) :]
        observed_turn_ids = audio_turn_ids(page) - set(earlier_turn_ids)
        assert len(observed_turn_ids) == 2, (
            "two messages did not produce two client turns in send order: "
            f"ordered={ordered_turn_ids!r}, distinct={sorted(observed_turn_ids)!r}"
        )
        assert len(ordered_turn_ids) == 2, (
            "the client turn ids were not observable in first-send order: "
            f"ordered={ordered_turn_ids!r}, distinct={sorted(observed_turn_ids)!r}"
        )
        second_turn_id = ordered_turn_ids[1]

        admission_sent = _wait_for_server_event(
            server_events,
            event_name="voice.turn_admission_sent",
            turn_id=second_turn_id,
            outcome="accepted",
        )
        recording_heard_out = _wait_for_server_event(
            server_events,
            event_name="voice.recording_heard_out",
            turn_id=first_turn_id,
        )

    gestures = voice_gestures(page)[earlier_gestures:]
    starts = [gesture for gesture in gestures if gesture.get("type") == "start"]
    releases = [
        gesture
        for gesture in gestures
        if gesture.get("type") == "end" and gesture.get("cancelled") is False
    ]
    assert len(starts) == 2, f"the scenario did not press twice: {gestures!r}"
    assert len(releases) == 2, f"the scenario did not release twice: {gestures!r}"

    duration_ms = admission_sent.record.get("duration_ms")
    assert not isinstance(duration_ms, bool), (
        f"message 2 admission duration was boolean: {admission_sent.record!r}"
    )
    assert isinstance(duration_ms, int | float), (
        f"message 2 admission had no numeric duration: {admission_sent.record!r}"
    )
    admission_duration_ms = float(duration_ms)
    assert isfinite(admission_duration_ms), (
        f"message 2 admission duration was not finite: {admission_duration_ms!r}"
    )
    assert admission_duration_ms >= 0, (
        f"message 2 admission duration was invalid: {admission_duration_ms!r}"
    )

    decode_started_at = _event_epoch(decode_started)
    recording_heard_out_at = _event_epoch(recording_heard_out)
    admission_sent_at = _event_epoch(admission_sent)
    overlap_before_heard_out_ms = _require_decode_overlap(
        decode_started_at,
        recording_heard_out_at,
        admission_sent_at,
        admission_duration_ms,
    )

    decode_span_ms = (recording_heard_out_at - decode_started_at) * 1_000
    _print_gate_assertion(
        {
            "admission_sent_before_message_1_heard_out": (
                admission_sent_at < recording_heard_out_at
            )
        },
        measured={
            "admission_sent": admission_sent.record.get("timestamp"),
            "message_1_recording_heard_out": recording_heard_out.record.get(
                "timestamp"
            ),
            "admission_duration_ms": admission_duration_ms,
            "message_1_decode_span_ms": decode_span_ms,
            "overlap_before_heard_out_ms": overlap_before_heard_out_ms,
        },
        witness={
            "first_turn_id": first_turn_id,
            "second_turn_id": second_turn_id,
            "decode_span_id": decode_started.record.get("span_id"),
        },
    )
    assert admission_sent_at < recording_heard_out_at, (
        "message 2's durable acceptance was held behind message 1's recogniser: "
        f"admission_sent={admission_sent.record.get('timestamp')!r}, "
        "message_1_recording_heard_out="
        f"{recording_heard_out.record.get('timestamp')!r}, "
        f"admission_duration_ms={admission_duration_ms:.1f}, "
        f"message_1_decode_span_ms={decode_span_ms:.1f}"
    )
