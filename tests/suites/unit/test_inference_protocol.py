"""Boundary tests for the local inference wire format."""

from __future__ import annotations

import asyncio
import json
import struct

import pytest

from therapy.inference.protocol import (
    MAX_HEADER_BYTES,
    MAX_ID_CHARS,
    MAX_LANGUAGE_CHARS,
    MAX_PAYLOAD_BYTES,
    MAX_SYNTHESIS_TEXT_CHARS,
    MAX_VOICE_CHARS,
    ProtocolError,
    encode_frame,
    read_frame,
)

#: Any account a request may name; the server's default is one of them.
_ACCOUNT = "default"


def _read(encoded: bytes):
    async def receive():
        reader = asyncio.StreamReader()
        reader.feed_data(encoded)
        reader.feed_eof()
        return await read_frame(reader)

    return asyncio.run(receive())


def test_binary_frame_round_trips() -> None:
    payload = b"\x00\x80\xff\x7f"
    frame = _read(
        encode_frame(
            {
                "type": "transcribe",
                "id": "turn-1",
                "account_id": _ACCOUNT,
                "priority": "live_stt",
                "no_speech": 0.6,
                "sample_rate": 16_000,
                "deadline_s": 3.0,
            },
            payload,
        )
    )

    assert frame.header["payload_bytes"] == len(payload)
    assert frame.payload == payload


@pytest.mark.parametrize(
    ("encoded", "kind"),
    [
        (struct.pack(">I", MAX_HEADER_BYTES + 1), "header_too_large"),
        (struct.pack(">I", 1) + b"{", "malformed_header"),
        (
            struct.pack(">I", 2) + b"[]",
            "invalid_header",
        ),
    ],
)
def test_malformed_or_oversized_headers_are_rejected(encoded: bytes, kind: str) -> None:
    with pytest.raises(ProtocolError, match=kind):
        _read(encoded)


def test_declared_oversized_payload_is_rejected_before_it_is_read() -> None:
    header = json.dumps(
        {"type": "cancel", "id": "turn-1", "payload_bytes": MAX_PAYLOAD_BYTES + 1}
    ).encode()
    encoded = struct.pack(">I", len(header)) + header

    with pytest.raises(ProtocolError, match="payload_too_large"):
        _read(encoded)


@pytest.mark.parametrize(
    ("header", "payload"),
    [
        ({"type": "transcribe", "id": "x"}, b"\x00\x00"),
        (
            {
                "type": "transcribe",
                "id": "x",
                "account_id": _ACCOUNT,
                "priority": "urgent",
                "no_speech": 0.6,
                "sample_rate": 16_000,
                "deadline_s": 1.0,
            },
            b"\x00\x00",
        ),
        (
            {
                "type": "transcribe",
                "id": "x",
                "account_id": _ACCOUNT,
                "priority": "live_stt",
                "no_speech": 0.6,
                "sample_rate": 8_000,
                "deadline_s": 1.0,
            },
            b"\x00\x00",
        ),
        ({"type": "cancel", "id": 4}, b""),
        (
            {
                "type": "transcript",
                "id": "x",
                "text": "hello",
                "language": "en",
                "language_probability": 0.9,
                "segments": 1,
                "implausible": 0,
                "rejected": False,
            },
            b"unexpected",
        ),
    ],
)
def test_message_schema_is_validated(header: dict[str, object], payload: bytes) -> None:
    with pytest.raises(ProtocolError, match="invalid_message"):
        encode_frame(header, payload)


def test_complete_transcript_is_accepted() -> None:
    frame = _read(
        encode_frame(
            {
                "type": "transcript",
                "id": "turn-1",
                "text": "hello",
                "language": "en",
                "language_probability": 0.9,
                "segments": 1,
                "implausible": 0,
                "rejected": False,
                "rejected_by": [],
                "peak_no_speech_prob": 0.0,
                "lowest_avg_logprob": 0.0,
                "peak_compression_ratio": 0.0,
                "no_speech_threshold": 0.6,
            }
        )
    )

    assert frame.header["type"] == "transcript"


def test_synthesis_audio_and_completion_frames_round_trip() -> None:
    request = _read(
        encode_frame(
            {
                "type": "synthesize",
                "id": "reply-1",
                "account_id": _ACCOUNT,
                "priority": "live_tts",
                "text": "Hello there.",
                "language": "en-us",
                "voice": "af_heart",
                "deadline_s": 30.0,
            }
        )
    )
    audio = _read(
        encode_frame(
            {
                "type": "audio",
                "id": "reply-1",
                "seq": 0,
                "sample_rate": 24_000,
            },
            b"\x00\x00\x00\x00",
        )
    )
    done = _read(encode_frame({"type": "done", "id": "reply-1"}))

    assert request.header["type"] == "synthesize"
    assert audio.header["seq"] == 0
    assert audio.payload == b"\x00\x00\x00\x00"
    assert done.header["type"] == "done"


@pytest.mark.parametrize(
    ("header", "payload"),
    [
        (
            {
                "type": "synthesize",
                "id": "reply-1",
                "account_id": _ACCOUNT,
                "priority": "live_stt",
                "text": "hello",
                "language": "en-us",
                "voice": "af_heart",
                "deadline_s": 30.0,
            },
            b"",
        ),
        (
            {
                "type": "audio",
                "id": "reply-1",
                "seq": -1,
                "sample_rate": 24_000,
            },
            b"\x00\x00\x00\x00",
        ),
        (
            {
                "type": "audio",
                "id": "reply-1",
                "seq": 0,
                "sample_rate": 24_000,
            },
            b"not-float32",
        ),
        ({"type": "done", "id": "reply-1", "extra": True}, b""),
    ],
)
def test_synthesis_message_schema_is_validated(
    header: dict[str, object], payload: bytes
) -> None:
    with pytest.raises(ProtocolError, match="invalid_message"):
        encode_frame(header, payload)


def test_oversized_synthesis_text_is_rejected() -> None:
    with pytest.raises(ProtocolError, match="invalid_message"):
        encode_frame(
            {
                "type": "synthesize",
                "id": "reply-1",
                "account_id": _ACCOUNT,
                "priority": "live_tts",
                "text": "x" * (MAX_SYNTHESIS_TEXT_CHARS + 1),
                "language": "en-us",
                "voice": "af_heart",
                "deadline_s": 30.0,
            }
        )


def _synthesize(**overrides: object) -> dict[str, object]:
    return {
        "type": "synthesize",
        "id": "reply-1",
        "account_id": _ACCOUNT,
        "priority": "live_tts",
        "text": "Hello there.",
        "language": "en-us",
        "voice": "af_heart",
        "deadline_s": 30.0,
        **overrides,
    }


_HELLO_ANSWER: dict[str, object] = {
    "type": "hello",
    "warm": True,
    "pid": 7,
    "models": {"stt": "ready", "tts": "ready", "recall": "ready"},
}


@pytest.mark.parametrize(
    "header",
    [
        {"type": "hello"},
        {"type": "hello", "id": "hello-1"},
        _HELLO_ANSWER,
        {**_HELLO_ANSWER, "id": "hello-1"},
    ],
    ids=["bare-question", "named-question", "bare-answer", "named-answer"],
)
def test_a_hello_may_name_itself_and_its_answer_may_echo_the_name(
    header: dict[str, object],
) -> None:
    assert _read(encode_frame(header)).header == {**header, "payload_bytes": 0}


@pytest.mark.parametrize(
    "header",
    [
        {"type": "hello", "id": ""},
        {"type": "hello", "id": 7},
        {**_HELLO_ANSWER, "id": "x" * 129},
        {"type": "hello", "id": "hello-1", "warm": True},
    ],
    ids=["empty-id", "numeric-id", "oversized-id", "half-an-answer"],
)
def test_a_hello_with_a_malformed_name_is_refused(header: dict[str, object]) -> None:
    with pytest.raises(ProtocolError, match="invalid_message"):
        encode_frame(header)


def test_synthesis_text_at_the_limit_is_accepted() -> None:
    text = "x" * MAX_SYNTHESIS_TEXT_CHARS

    frame = _read(encode_frame(_synthesize(text=text)))

    assert frame.header["text"] == text


def test_oversized_synthesis_text_is_rejected_on_receipt() -> None:
    """A peer that skips encode-side validation is still refused at the boundary."""
    header = json.dumps(
        {**_synthesize(text="x" * (MAX_SYNTHESIS_TEXT_CHARS + 1)), "payload_bytes": 0}
    ).encode("utf-8")

    with pytest.raises(ProtocolError, match="invalid_message"):
        _read(struct.pack(">I", len(header)) + header)


@pytest.mark.parametrize(
    ("header", "payload"),
    [
        (_synthesize(), b"\x00\x00"),
        (_synthesize(text=""), b""),
        (_synthesize(language="x" * (MAX_LANGUAGE_CHARS + 1)), b""),
        (_synthesize(voice="x" * (MAX_VOICE_CHARS + 1)), b""),
        (_synthesize(voice=""), b""),
        (_synthesize(deadline_s=0.0), b""),
        ({k: v for k, v in _synthesize().items() if k != "voice"}, b""),
        (
            {"type": "audio", "id": "reply-1", "seq": 0, "sample_rate": 24_000},
            b"",
        ),
        (
            {"type": "hello", "warm": True, "pid": 7, "models": {"stt": "ready"}},
            b"",
        ),
    ],
    ids=[
        "synthesize-with-payload",
        "empty-text",
        "oversized-language",
        "oversized-voice",
        "empty-voice",
        "no-deadline",
        "missing-voice",
        "audio-without-samples",
        "hello-without-tts",
    ],
)
def test_synthesis_boundary_rejects_out_of_contract_messages(
    header: dict[str, object], payload: bytes
) -> None:
    with pytest.raises(ProtocolError, match="invalid_message"):
        encode_frame(header, payload)


def _transcribe(**overrides: object) -> dict[str, object]:
    return {
        "type": "transcribe",
        "id": "turn-1",
        "account_id": _ACCOUNT,
        "priority": "live_stt",
        "no_speech": 0.6,
        "sample_rate": 16_000,
        "deadline_s": 3.0,
        **overrides,
    }


def _without(header: dict[str, object], field: str) -> dict[str, object]:
    return {key: value for key, value in header.items() if key != field}


#: A request's binary payload, by type: recognition carries int16 samples.
_PAYLOAD = {"transcribe": b"\x00\x00", "synthesize": b""}


@pytest.mark.parametrize(
    "header",
    [
        _transcribe(),
        _transcribe(session_id="3f6c2b0e9a1d4c7f8e5b6a7d9c0e1f2a"),
        _synthesize(),
        _synthesize(session_id="3f6c2b0e9a1d4c7f8e5b6a7d9c0e1f2a"),
        _synthesize(session_id=None),
    ],
    ids=[
        "transcribe-account-only",
        "transcribe-with-session",
        "synthesize-account-only",
        "synthesize-with-session",
        "synthesize-session-not-yet-known",
    ],
)
def test_a_request_names_whose_conversation_it_serves(
    header: dict[str, object],
) -> None:
    """Every request names its account, and its session once there is one.

    The shared service keys what it holds per conversation, and later per
    account (owner ruling 2026-11-04, "multi-user").
    """
    frame = _read(encode_frame(header, _PAYLOAD[str(header["type"])]))

    assert frame.header["account_id"] == _ACCOUNT
    assert frame.header.get("session_id") == header.get("session_id")


@pytest.mark.parametrize(
    "header",
    [
        _without(_transcribe(), "account_id"),
        _without(_synthesize(), "account_id"),
        _transcribe(account_id=""),
        _synthesize(account_id="x" * (MAX_ID_CHARS + 1)),
        _transcribe(account_id=7),
        _synthesize(session_id=""),
        _transcribe(session_id="x" * (MAX_ID_CHARS + 1)),
        _synthesize(session_id=7),
    ],
    ids=[
        "transcribe-without-account",
        "synthesize-without-account",
        "empty-account",
        "oversized-account",
        "numeric-account",
        "empty-session",
        "oversized-session",
        "numeric-session",
    ],
)
def test_a_request_that_does_not_say_whose_it_is_is_refused(
    header: dict[str, object],
) -> None:
    with pytest.raises(ProtocolError, match="invalid_message"):
        encode_frame(header, _PAYLOAD[str(header["type"])])


def _state(**overrides: object) -> dict[str, object]:
    return {
        "type": "state",
        "id": "reply-1",
        "state": "queued",
        "unit": 0,
        "reason": None,
        **overrides,
    }


def test_a_synthesis_request_may_ask_for_its_state() -> None:
    """`report_state` is optional: the service reports only to a caller that asks."""
    asked = _read(encode_frame(_synthesize(report_state=True)))
    silent = _read(encode_frame(_synthesize()))

    assert asked.header["report_state"] is True
    assert "report_state" not in silent.header


@pytest.mark.parametrize(
    "header",
    [
        _state(),
        _state(state="running", unit=3),
        _state(state="held", reason="live_speech"),
    ],
    ids=["queued", "running", "held-by-live-speech"],
)
def test_job_state_frames_round_trip(header: dict[str, object]) -> None:
    frame = _read(encode_frame(header))

    assert {key: frame.header[key] for key in header} == header


@pytest.mark.parametrize(
    ("header", "payload"),
    [
        (_synthesize(report_state="yes"), b""),
        (_transcribe(report_state=True), b"\x00\x00"),
        (_state(state="paused"), b""),
        (_state(unit=-1), b""),
        (_state(unit=True), b""),
        (_state(state="held"), b""),
        (_state(state="held", reason="tired"), b""),
        (_state(state="held", unit=2, reason="live_recall"), b""),
        (_state(reason="live_speech"), b""),
        (_without(_state(), "reason"), b""),
        (_state(), b"\x00"),
        ({"type": "progress", "id": "reply-1"}, b""),
    ],
    ids=[
        "non-boolean-report-state",
        "transcribe-asks-for-state",
        "unknown-state",
        "negative-unit",
        "boolean-unit",
        "held-without-reason",
        "held-for-an-unknown-reason",
        "held-by-live-recall",
        "queued-with-a-reason",
        "state-without-reason",
        "state-with-payload",
        "unknown-message-type",
    ],
)
def test_job_state_boundary_rejects_out_of_contract_messages(
    header: dict[str, object], payload: bytes
) -> None:
    with pytest.raises(ProtocolError, match="invalid_message"):
        encode_frame(header, payload)


# --- when a request is due, and the frame that expedites one (SW2 R3, D2) ---

#: The longest age or runway a request may state: a day, in milliseconds.
#: Spelled here rather than imported from what it judges.
_MAX_SCHEDULE_MS = 86_400_000


def _expedite(**overrides: object) -> dict[str, object]:
    return {"type": "expedite", "id": "reply-1", "shown_ms_ago": 1_500.0, **overrides}


@pytest.mark.parametrize(
    ("header", "payload"),
    [
        (_transcribe(ended_ms_ago=850.5), b"\x00\x00"),
        (_transcribe(ended_ms_ago=0), b"\x00\x00"),
        (_transcribe(ended_ms_ago=_MAX_SCHEDULE_MS), b"\x00\x00"),
        (_synthesize(due_in_ms=0), b""),
        (_synthesize(due_in_ms=2_400.0, shown_ms_ago=20_100.0), b""),
        (_synthesize(shown_ms_ago=0, report_state=True), b""),
        (_expedite(), b""),
        (_expedite(shown_ms_ago=0), b""),
    ],
    ids=[
        "decode-ended-a-while-ago",
        "decode-ended-just-now",
        "decode-ended-a-day-ago",
        "reply-due-now",
        "reply-due-after-its-runway-and-shown",
        "reply-shown-just-now",
        "expedite",
        "expedite-shown-just-now",
    ],
)
def test_due_time_fields_and_the_expedite_frame_round_trip(
    header: dict[str, object], payload: bytes
) -> None:
    frame = _read(encode_frame(header, payload))

    assert {key: frame.header[key] for key in header} == header


@pytest.mark.parametrize(
    ("header", "payload"),
    [
        (_transcribe(ended_ms_ago=-1), b"\x00\x00"),
        (_transcribe(ended_ms_ago=True), b"\x00\x00"),
        (_transcribe(ended_ms_ago="5"), b"\x00\x00"),
        (_transcribe(ended_ms_ago=_MAX_SCHEDULE_MS + 1), b"\x00\x00"),
        (_transcribe(ended_ms_ago=None), b"\x00\x00"),
        (_transcribe(due_in_ms=0), b"\x00\x00"),
        (_transcribe(shown_ms_ago=0), b"\x00\x00"),
        (_synthesize(ended_ms_ago=0), b""),
        (_synthesize(due_in_ms=-0.5), b""),
        (_synthesize(due_in_ms=float("inf")), b""),
        (_synthesize(shown_ms_ago=_MAX_SCHEDULE_MS + 1), b""),
        (_synthesize(shown_ms_ago=False), b""),
        (_expedite(shown_ms_ago=-1), b""),
        (_without(_expedite(), "shown_ms_ago"), b""),
        (_without(_expedite(), "id"), b""),
        (_expedite(id=""), b""),
        (_expedite(due_in_ms=0), b""),
        (_expedite(), b"\x00"),
    ],
    ids=[
        "negative-ended",
        "boolean-ended",
        "string-ended",
        "ended-past-a-day",
        "null-ended",
        "decode-with-a-runway",
        "decode-shown",
        "reply-with-an-end-of-speech",
        "negative-runway",
        "infinite-runway",
        "shown-past-a-day",
        "boolean-shown",
        "expedite-negative-shown",
        "expedite-without-shown",
        "expedite-without-id",
        "expedite-empty-id",
        "expedite-extra-field",
        "expedite-with-payload",
    ],
)
def test_due_time_boundary_rejects_out_of_contract_messages(
    header: dict[str, object], payload: bytes
) -> None:
    with pytest.raises(ProtocolError, match="invalid_message"):
        encode_frame(header, payload)
