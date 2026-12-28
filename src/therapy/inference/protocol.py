"""Length-bounded JSON and binary framing for local speech inference."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import struct
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Final, Literal, TypeGuard, cast

from therapy.speech.tts import VOICE_SPEEDS

PROTOCOL_VERSION: Final = 1
MAX_HEADER_BYTES: Final = 64 * 1024
MAX_PAYLOAD_BYTES: Final = 32 * 1024 * 1024
MAX_ID_CHARS: Final = 128
#: A turn id as the server accepts one (`stream_wire`), so naming a turn never fails a decode.
MAX_TURN_ID_CHARS: Final = 256
MAX_TEXT_CHARS: Final = 2 * 1024 * 1024
MAX_SYNTHESIS_TEXT_CHARS: Final = 8_000
MAX_LANGUAGE_CHARS: Final = 32
MAX_VOICE_CHARS: Final = 128
#: Texts in one recall request, and their UTF-8 JSON array's bytes.
MAX_RECALL_ITEMS: Final = 256
MAX_RECALL_PAYLOAD_BYTES: Final = 4 * 1024 * 1024
MAX_RECALL_DIMENSION: Final = 4096
#: The longest synthetic hold the e2e lane may ask for (`stall_fault`, of the
#: loop; `synthesis_stall`, of one reply batch).
MAX_STALL_FAULT_S: Final = 60.0
#: The longest age or runway a request may state, in milliseconds (a day): when
#: its speech ended, how long its words have shown, how long until it is due.
MAX_SCHEDULE_MS: Final = 86_400_000
#: How a service that judged one of its native calls hung ends: its supervisor
#: reads this status as "replace it" (`inference.replaced{reason: wedged}`).
WEDGED_EXIT_STATUS: Final = os.EX_SOFTWARE
DECODE_ADMISSION_EXPIRED: Final = "admission_deadline"
_MAX_FUNCTION_CHARS: Final = 64

type Priority = Literal[
    "live_stt", "live_tts", "live_recall", "departing", "background"
]
type RecallKind = Literal["query", "documents"]
RECALL_KINDS: Final[tuple[RecallKind, ...]] = ("query", "documents")
type StallFaultKind = Literal["sleeping", "on_cpu"]
STALL_FAULT_KINDS: Final[tuple[StallFaultKind, ...]] = ("sleeping", "on_cpu")
#: What the service says of a request that asked (`report_state`): waiting in
#: its lane, held there by a scheduling rule, or executing one unit of it.
type JobState = Literal["queued", "held", "running"]
JOB_STATES: Final[tuple[JobState, ...]] = ("queued", "held", "running")
#: Why a held request waits: a newer live decode of its own conversation is
#: pending (`live_speech`), the one rule that holds a reply out of its turn.
type HoldReason = Literal["live_speech"]
HOLD_REASONS: Final[tuple[HoldReason, ...]] = ("live_speech",)


class ProtocolError(ValueError):
    """A frame failed its size, encoding, or message contract."""

    def __init__(self, kind: str, detail: str) -> None:
        self.kind = kind
        super().__init__(f"{kind}: {detail}")


@dataclass(frozen=True, slots=True)
class Frame:
    """One validated wire frame."""

    header: dict[str, object]
    payload: bytes


#: Checks one frame's header and payload against a message contract; raises
#: `ProtocolError`. The framing and its bounds are shared, the contracts are not.
type MessageValidator = Callable[[Mapping[str, object], bytes], None]


def _fail(detail: str) -> ProtocolError:
    return ProtocolError("invalid_message", detail)


def _is_number(value: object) -> TypeGuard[int | float]:
    return (
        not isinstance(value, bool)
        and isinstance(value, int | float)
        and math.isfinite(float(value))
    )


def _require_id(header: Mapping[str, object]) -> None:
    request_id = header.get("id")
    if not isinstance(request_id, str) or not 0 < len(request_id) <= MAX_ID_CHARS:
        raise _fail("id must be a non-empty bounded string")


def _require_owner(header: Mapping[str, object]) -> None:
    """Whose conversation a request serves: an account always, a session if known."""
    account = header["account_id"]
    if not isinstance(account, str) or not 0 < len(account) <= MAX_ID_CHARS:
        raise _fail("account_id must be a non-empty bounded string")
    session = header.get("session_id")
    if session is not None and (
        not isinstance(session, str) or not 0 < len(session) <= MAX_ID_CHARS
    ):
        raise _fail("session_id must be null or a non-empty bounded string")


def _require_exact_keys(
    header: Mapping[str, object],
    required: set[str],
    optional: frozenset[str] = frozenset(),
) -> None:
    keys = set(header)
    missing = required - keys
    extra = keys - required - optional - {"payload_bytes"}
    if missing or extra:
        raise _fail("message fields do not match the contract")


def _require_schedule_ms(header: Mapping[str, object], field: str) -> None:
    """An optional age or runway in milliseconds: absent, or within a day."""
    if field not in header:
        return
    value = header[field]
    if not _is_number(value) or not 0.0 <= float(value) <= MAX_SCHEDULE_MS:
        raise _fail(f"{field} must be milliseconds between zero and a day")


def _validate_transcribe(header: Mapping[str, object], payload: bytes) -> None:
    _require_exact_keys(
        header,
        {
            "type",
            "id",
            "account_id",
            "priority",
            "no_speech",
            "sample_rate",
            "deadline_s",
        },
        frozenset({
            "session_id", "language", "ended_ms_ago", "report_decode_progress",
            "turn_id", "turn_piece", "sha256", "route_stamp",
        }),
    )
    _require_id(header)
    _require_owner(header)
    _require_schedule_ms(header, "ended_ms_ago")
    _require_turn_piece(header, payload)
    _validate_route_stamp(header)
    if "report_decode_progress" in header and not isinstance(
        header["report_decode_progress"], bool
    ):
        raise _fail("report_decode_progress must be a boolean")
    language = header.get("language")
    if language is not None and (
        not isinstance(language, str) or not 0 < len(language) <= MAX_LANGUAGE_CHARS
    ):
        raise _fail("language must be null or a bounded string")
    if header["priority"] not in ("live_stt", "departing", "background"):
        raise _fail("priority is not supported")
    no_speech = header["no_speech"]
    if not _is_number(no_speech) or not 0.0 <= float(no_speech) <= 1.0:
        raise _fail("no_speech must be between zero and one")
    if header["sample_rate"] != 16_000 or isinstance(header["sample_rate"], bool):
        raise _fail("sample_rate must be 16000")
    deadline = header["deadline_s"]
    if not _is_number(deadline) or not 0.0 < float(deadline) <= 300.0:
        raise _fail("deadline_s must be positive and bounded")
    if not payload or len(payload) % 2:
        raise _fail("transcribe payload must contain int16 samples")


def _require_turn_id(header: Mapping[str, object]) -> None:
    turn_id = header["turn_id"]
    if not isinstance(turn_id, str) or not 0 < len(turn_id) <= MAX_TURN_ID_CHARS:
        raise _fail("turn_id must be a non-empty bounded string")


def _require_turn_piece(header: Mapping[str, object], payload: bytes) -> None:
    """A live turn's piece names its turn, its samples on the turn's timeline and their digest."""
    if "turn_id" in header:
        _require_turn_id(header)
    if "turn_piece" not in header and "sha256" not in header:
        return
    piece = header.get("turn_piece")
    digest = header.get("sha256")
    if (
        "turn_id" not in header
        or not isinstance(piece, list)
        or len(cast(list[object], piece)) != 2
        or not all(isinstance(x, int) and not isinstance(x, bool) for x in cast(list[object], piece))
    ):
        raise _fail("turn_piece must name a turn and a [first, end) sample span")
    first, end = cast(list[int], piece)
    if not 0 <= first < end or end - first != len(payload) // 2:
        raise _fail("turn_piece must span exactly the payload's samples")
    if not isinstance(digest, str) or len(digest) != 64 or digest != hashlib.sha256(payload).hexdigest():
        raise _fail("sha256 must be the payload's digest")


def _validate_synthesize(header: Mapping[str, object], payload: bytes) -> None:
    _require_exact_keys(
        header,
        {
            "type",
            "id",
            "account_id",
            "priority",
            "text",
            "language",
            "voice",
            "deadline_s",
        },
        frozenset({"session_id", "report_state", "due_in_ms", "shown_ms_ago", "speed"}),
    )
    _require_id(header)
    _require_owner(header)
    _require_schedule_ms(header, "due_in_ms")
    _require_schedule_ms(header, "shown_ms_ago")
    if payload:
        raise _fail("synthesize does not carry a binary payload")
    if not isinstance(header.get("report_state", False), bool):
        raise _fail("report_state must be boolean")
    if header["priority"] not in ("live_tts", "departing", "background"):
        raise _fail("priority is not supported")
    speed = header.get("speed", 1.0)
    if not _is_number(speed) or speed not in VOICE_SPEEDS:
        raise _fail("speed is not supported")
    text = header["text"]
    if not isinstance(text, str) or not 0 < len(text) <= MAX_SYNTHESIS_TEXT_CHARS:
        raise _fail("text must be a non-empty bounded string")
    language = header["language"]
    if not isinstance(language, str) or not 0 < len(language) <= MAX_LANGUAGE_CHARS:
        raise _fail("language must be a non-empty bounded string")
    voice = header["voice"]
    if not isinstance(voice, str) or not 0 < len(voice) <= MAX_VOICE_CHARS:
        raise _fail("voice must be a non-empty bounded string")
    deadline = header["deadline_s"]
    if not _is_number(deadline) or not 0.0 < float(deadline) <= 300.0:
        raise _fail("deadline_s must be positive and bounded")


def recall_texts(payload: bytes) -> list[str]:
    """The texts a recall request carries: a UTF-8 JSON array of strings.

    In the payload rather than the header, because a documents batch outgrows
    the header's bound long before it reaches the payload's.
    """
    try:
        decoded: object = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise _fail("embed payload must be a UTF-8 JSON array") from exc
    if not isinstance(decoded, list):
        raise _fail("embed payload must be a JSON array of strings")
    texts = cast(list[object], decoded)
    if not all(isinstance(text, str) for text in texts):
        raise _fail("embed payload must be a JSON array of strings")
    return cast(list[str], texts)


def _validate_embed(header: Mapping[str, object], payload: bytes) -> None:
    _require_exact_keys(
        header,
        {"type", "id", "account_id", "priority", "kind", "count", "deadline_s"},
        frozenset({"session_id"}),
    )
    _require_id(header)
    _require_owner(header)
    if header["priority"] not in ("live_recall", "departing", "background"):
        raise _fail("priority is not supported")
    kind = header["kind"]
    if kind not in RECALL_KINDS:
        raise _fail("kind is not supported")
    count = _require_natural(header, "count")
    if not 0 < count <= MAX_RECALL_ITEMS or (kind == "query" and count != 1):
        raise _fail("count is outside the contract")
    deadline = header["deadline_s"]
    if not _is_number(deadline) or not 0.0 < float(deadline) <= 300.0:
        raise _fail("deadline_s must be positive and bounded")
    if not payload or len(payload) > MAX_RECALL_PAYLOAD_BYTES:
        raise _fail("embed payload must carry bounded texts")
    texts = recall_texts(payload)
    if len(texts) != count:
        raise _fail("count does not match the texts carried")
    if kind == "query" and not texts[0].strip():
        raise _fail("a query must not be blank")


def _validate_embedding(header: Mapping[str, object], payload: bytes) -> None:
    """A recall answer: `count` rows of `dimension` little-endian float32s."""
    _require_exact_keys(header, {"type", "id", "count", "dimension"})
    _require_id(header)
    count = _require_natural(header, "count")
    dimension = _require_natural(header, "dimension")
    if not 0 < count <= MAX_RECALL_ITEMS or not 0 < dimension <= MAX_RECALL_DIMENSION:
        raise _fail("count and dimension must be positive and bounded")
    if len(payload) != count * dimension * 4:
        raise _fail("embedding payload must hold count x dimension float32 values")


def _validate_audio(header: Mapping[str, object], payload: bytes) -> None:
    _require_exact_keys(header, {"type", "id", "seq", "sample_rate"})
    _require_id(header)
    sequence = header["seq"]
    if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence < 0:
        raise _fail("seq must be a non-negative integer")
    sample_rate = header["sample_rate"]
    if (
        isinstance(sample_rate, bool)
        or not isinstance(sample_rate, int)
        or not 0 < sample_rate <= 384_000
    ):
        raise _fail("sample_rate must be a positive bounded integer")
    if not payload or len(payload) % 4:
        raise _fail("audio payload must contain float32 samples")


_DECODE_FIELDS: Final = {
    "text",
    "language",
    "language_probability",
    "segments",
    "implausible",
    "rejected",
    "rejected_by",
    "peak_no_speech_prob",
    "lowest_avg_logprob",
    "peak_compression_ratio",
    "no_speech_threshold",
}


def _validate_transcript(header: Mapping[str, object], payload: bytes) -> None:
    _require_exact_keys(header, {"type", "id", *_DECODE_FIELDS}, frozenset({"quality", "recognizer"}))
    _require_id(header)
    if payload:
        raise _fail("transcript does not carry a binary payload")
    text = header["text"]
    if not isinstance(text, str) or len(text) > MAX_TEXT_CHARS:
        raise _fail("text must be a bounded string")
    language = header["language"]
    if language is not None and (
        not isinstance(language, str) or not 0 < len(language) <= MAX_LANGUAGE_CHARS
    ):
        raise _fail("language must be null or a bounded string")
    probability = header["language_probability"]
    if not _is_number(probability) or not 0.0 <= float(probability) <= 1.0:
        raise _fail("language_probability must be between zero and one")
    for field in ("segments", "implausible"):
        value = header[field]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise _fail(f"{field} must be a non-negative integer")
    if not isinstance(header["rejected"], bool):
        raise _fail("rejected must be boolean")
    rejected_by = header["rejected_by"]
    if not isinstance(rejected_by, list) or not all(
        isinstance(item, str) and 0 < len(item) <= 64
        for item in cast(list[object], rejected_by)
    ):
        raise _fail("rejected_by must contain bounded strings")
    for field in (
        "peak_no_speech_prob",
        "lowest_avg_logprob",
        "peak_compression_ratio",
        "no_speech_threshold",
    ):
        if not _is_number(header[field]):
            raise _fail(f"{field} must be finite")
    _require_transcript_quality(header)
    recognizer = header.get("recognizer")
    if recognizer is not None and (not isinstance(recognizer, str) or not 0 < len(recognizer) <= 64):
        raise _fail("recognizer must be a bounded string")


def _require_transcript_quality(header: Mapping[str, object]) -> None:
    if header.get("quality", "unknown") not in ("high", "mixed", "low", "empty", "unknown"):
        raise _fail("quality must be high, mixed, low, empty or unknown")


def _require_transcript_language(header: Mapping[str, object]) -> None:
    language = header["language"]
    if language is not None and (
        not isinstance(language, str) or not 0 < len(language) <= MAX_LANGUAGE_CHARS
    ):
        raise _fail("language must be null or a bounded string")


def _validate_route_stamp(header: Mapping[str, object]) -> None:
    if "route_stamp" in header:
        stamp = header["route_stamp"]
        if not isinstance(stamp, str) or len(stamp) > 512 or (stamp and (not stamp.isascii() or not stamp.isprintable())):
            raise _fail("route_stamp must be a bounded string")


def _require_optional_language_probability(header: Mapping[str, object]) -> None:
    if "language_probability" not in header:
        return
    probability = header["language_probability"]
    if probability is not None and (
        not _is_number(probability) or not 0.0 <= float(probability) <= 1.0
    ):
        raise _fail("language_probability must be null or between zero and one")


def _require_sha256(digest: object) -> None:
    if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise _fail("sha256 must be a hex digest")


def _require_attempt_id(header: Mapping[str, object]) -> None:
    attempt_id = header["attempt_id"]
    if not isinstance(attempt_id, str) or not 0 < len(attempt_id) <= MAX_ID_CHARS:
        raise _fail("attempt_id must be a non-empty bounded string")


def _validate_remember_transcript(header: Mapping[str, object], payload: bytes) -> None:
    """A live turn's Scribe transcript, under the digest of exactly the audio Scribe heard."""
    _require_exact_keys(
        header,
        {"type", "account_id", "turn_id", "sha256", "samples", "first_loud", "text", "language"},
        frozenset({"session_id", "quality", "language_probability", "route_stamp", "attempt_id"}),
    )
    _require_owner(header)
    _require_turn_id(header)
    if payload:
        raise _fail("remember_transcript does not carry a binary payload")
    _require_sha256(header["sha256"])
    if "attempt_id" in header:
        _require_attempt_id(header)
    samples = header["samples"]
    if isinstance(samples, bool) or not isinstance(samples, int) or samples <= 0:
        raise _fail("samples must be a positive integer")
    first_loud = header["first_loud"]
    if isinstance(first_loud, bool) or not isinstance(first_loud, int) or not 0 <= first_loud < samples:
        raise _fail("first_loud must be a sample of the audio heard")
    text = header["text"]
    if not isinstance(text, str) or len(text) > MAX_TEXT_CHARS:
        raise _fail("text must be a bounded string")
    _require_transcript_language(header)
    _require_transcript_quality(header)
    _require_optional_language_probability(header)
    _validate_route_stamp(header)


def _validate_recall_transcript(header: Mapping[str, object], payload: bytes) -> None:
    _require_exact_keys(
        header, {"type", "id", "account_id", "turn_id"}, frozenset({"session_id", "route_stamp", "wait_s"}),
    )
    _require_id(header)
    _require_owner(header)
    _require_turn_id(header)
    _validate_route_stamp(header)
    wait = header.get("wait_s", 0.0)
    if isinstance(wait, bool) or not (isinstance(wait, int) or _is_number(wait)) or wait < 0:
        raise _fail("wait_s must be a non-negative number")
    if not payload or len(payload) % 2:
        raise _fail("recall_transcript payload must contain int16 samples")


def _validate_transcript_control(header: Mapping[str, object], payload: bytes) -> None:
    required = {"type", "account_id", "turn_id"}
    kind = header["type"]
    if kind == "expect_transcript":
        _require_exact_keys(header, required | {"id", "attempt_id"}, frozenset({"session_id", "route_stamp"}))
        _validate_route_stamp(header)
    elif kind == "abandon_transcript":
        _require_exact_keys(header, required | {"attempt_id"}, frozenset({"session_id", "id"}))
    else:
        _require_exact_keys(header, required, frozenset({"session_id", "id", "sha256"}))
        if "sha256" in header:
            _require_sha256(header["sha256"])
    if "id" in header:
        _require_id(header)
    if "attempt_id" in header:
        _require_attempt_id(header)
    _require_owner(header)
    _require_turn_id(header)
    if payload:
        raise _fail("transcript control does not carry a binary payload")


def _validate_recalled_transcript(header: Mapping[str, object], payload: bytes) -> None:
    _require_exact_keys(header, {"type", "id", "text", "language"}, frozenset({"quality", "language_probability"}))
    _require_id(header)
    if payload:
        raise _fail("recalled_transcript does not carry a binary payload")
    text = header["text"]
    if text is not None and (not isinstance(text, str) or len(text) > MAX_TEXT_CHARS):
        raise _fail("text must be null or a bounded string")
    _require_transcript_language(header)
    _require_transcript_quality(header)
    _require_optional_language_probability(header)


def _validate_hello(header: Mapping[str, object], payload: bytes) -> None:
    if payload:
        raise _fail("hello does not carry a binary payload")
    # A question may name itself; its answer then carries the same name, so an
    # answer that arrives after its question was given up on is nobody else's.
    if "id" in header:
        _require_id(header)
    if set(header) <= {"type", "id", "payload_bytes"}:
        return
    _require_exact_keys(
        header,
        {"type", "warm", "pid", "models"},
        frozenset({"id", "protocol_version"}),
    )
    if "protocol_version" in header:
        pv = header["protocol_version"]
        if isinstance(pv, bool) or not isinstance(pv, int) or pv <= 0:
            raise _fail("protocol_version must be a positive integer")
    if not isinstance(header["warm"], bool):
        raise _fail("warm must be boolean")
    pid = header["pid"]
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        raise _fail("pid must be a positive integer")
    models = header["models"]
    if not isinstance(models, dict):
        raise _fail("models must be an object")
    model_values = cast(dict[object, object], models)
    if set(model_values) != {"stt", "tts", "recall"}:
        raise _fail("models fields do not match the contract")
    for model in ("stt", "tts", "recall"):
        if model_values.get(model) not in ("ready", "loading", "failed"):
            raise _fail(f"models.{model} is invalid")


def _require_natural(header: Mapping[str, object], field: str) -> int:
    value = header[field]
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise _fail(f"{field} must be a non-negative integer")
    return value


def _validate_stall_fault(header: Mapping[str, object], payload: bytes) -> None:
    """The e2e lane's request to hold the service's loop; refused unless enabled."""
    _require_exact_keys(header, {"type", "id", "kind", "seconds"})
    _require_id(header)
    if payload:
        raise _fail("stall_fault does not carry a binary payload")
    if header["kind"] not in STALL_FAULT_KINDS:
        raise _fail("kind is not supported")
    seconds = header["seconds"]
    if not _is_number(seconds) or not 0.0 < float(seconds) <= MAX_STALL_FAULT_S:
        raise _fail("seconds must be positive and bounded")


def _validate_stall_fault_held(header: Mapping[str, object], payload: bytes) -> None:
    """The hold's witnesses, sent once the loop is released."""
    _require_exact_keys(
        header,
        {
            "type",
            "id",
            "kind",
            "function",
            "pid",
            "os_thread_id",
            "hold_start_monotonic_ns",
            "hold_end_monotonic_ns",
            "calls",
        },
    )
    _require_id(header)
    if payload:
        raise _fail("stall_fault_held does not carry a binary payload")
    if header["kind"] not in STALL_FAULT_KINDS:
        raise _fail("kind is not supported")
    function = header["function"]
    if not isinstance(function, str) or not 0 < len(function) <= _MAX_FUNCTION_CHARS:
        raise _fail("function must be a non-empty bounded string")
    if _require_natural(header, "pid") == 0:
        raise _fail("pid must be a positive integer")
    _require_natural(header, "os_thread_id")
    started = _require_natural(header, "hold_start_monotonic_ns")
    if _require_natural(header, "hold_end_monotonic_ns") < started:
        raise _fail("a hold cannot end before it starts")
    _require_natural(header, "calls")


def _validate_synthesis_stall(header: Mapping[str, object], payload: bytes) -> None:
    """The e2e lane's request to hold one conversation's next live reply batch.

    `seconds` is how long after its cancel the held batch returns; with
    `queued_behind_s`, also no sooner than that long after another conversation's
    request queued behind it.
    """
    _require_exact_keys(
        header, {"type", "id", "session_id", "seconds"}, frozenset({"queued_behind_s"})
    )
    _require_id(header)
    if payload:
        raise _fail("synthesis_stall does not carry a binary payload")
    session_id = header["session_id"]
    if not isinstance(session_id, str) or not 0 < len(session_id) <= MAX_ID_CHARS:
        raise _fail("session_id must be a non-empty bounded string")
    for field in ("seconds", "queued_behind_s"):
        if field not in header:
            continue
        seconds = header[field]
        if not _is_number(seconds) or not 0.0 < float(seconds) <= MAX_STALL_FAULT_S:
            raise _fail(f"{field} must be positive and bounded")


def _validate_state(header: Mapping[str, object], payload: bytes) -> None:
    """A request's job state, sent on each change to a caller that asked for it."""
    _require_exact_keys(header, {"type", "id", "state", "unit", "reason"})
    _require_id(header)
    if payload:
        raise _fail("state does not carry a binary payload")
    state = header["state"]
    if state not in JOB_STATES:
        raise _fail("state is not supported")
    _require_natural(header, "unit")
    reason = header["reason"]
    if state == "held":
        if reason not in HOLD_REASONS:
            raise _fail("a held request must name the rule holding it")
    elif reason is not None:
        raise _fail("only a held request carries a reason")


def _validate_expedite(header: Mapping[str, object], payload: bytes) -> None:
    """A request's words went on screen while its synthesis still waits."""
    _require_exact_keys(header, {"type", "id", "shown_ms_ago"})
    _require_id(header)
    if payload:
        raise _fail("expedite does not carry a binary payload")
    _require_schedule_ms(header, "shown_ms_ago")


def validate_message(header: Mapping[str, object], payload: bytes) -> None:
    """Validate a complete message after frame sizes have been checked."""
    message_type = header.get("type")
    if not isinstance(message_type, str):
        raise _fail("type must be a string")
    if message_type == "hello":
        _validate_hello(header, payload)
        return
    if message_type == "transcribe":
        _validate_transcribe(header, payload)
        return
    if message_type == "synthesize":
        _validate_synthesize(header, payload)
        return
    if message_type == "audio":
        _validate_audio(header, payload)
        return
    if message_type == "state":
        _validate_state(header, payload)
        return
    if message_type == "embed":
        _validate_embed(header, payload)
        return
    if message_type == "embedding":
        _validate_embedding(header, payload)
        return
    if message_type == "done":
        _require_exact_keys(header, {"type", "id"})
        _require_id(header)
        if payload:
            raise _fail("done does not carry a binary payload")
        return
    if message_type == "transcript":
        _validate_transcript(header, payload)
        return
    if message_type == "expedite":
        _validate_expedite(header, payload)
        return
    if message_type == "forget_turn":
        _require_exact_keys(header, {"type", "account_id", "turn_id"}, frozenset({"session_id"}))
        _require_owner(header)
        _require_turn_id(header)
        if payload:
            raise _fail("forget_turn does not carry a binary payload")
        return
    if message_type == "remember_transcript":
        _validate_remember_transcript(header, payload)
        return
    if message_type in {"expect_transcript", "abandon_transcript", "clear_pending_transcript"}:
        _validate_transcript_control(header, payload)
        return
    if message_type == "expect_transcript_ack":
        _require_exact_keys(header, {"type", "id", "accepted"})
        _require_id(header)
        if not isinstance(header["accepted"], bool) or payload:
            raise _fail("expect_transcript_ack message is invalid")
        return
    if message_type == "recall_transcript":
        _validate_recall_transcript(header, payload)
        return
    if message_type == "recalled_transcript":
        _validate_recalled_transcript(header, payload)
        return
    if message_type == "cancel":
        _require_exact_keys(header, {"type", "id"})
        _require_id(header)
        if payload:
            raise _fail("cancel does not carry a binary payload")
        return
    if message_type == "cancelled":
        _require_exact_keys(header, {"type", "id", "released"})
        _require_id(header)
        if not isinstance(header["released"], bool) or payload:
            raise _fail("cancelled message is invalid")
        return
    if message_type == "stall_fault":
        _validate_stall_fault(header, payload)
        return
    if message_type == "stall_fault_held":
        _validate_stall_fault_held(header, payload)
        return
    if message_type == "synthesis_stall":
        _validate_synthesis_stall(header, payload)
        return
    if message_type == "synthesis_stall_armed":
        _require_exact_keys(header, {"type", "id"})
        _require_id(header)
        if payload:
            raise _fail("synthesis_stall_armed does not carry a binary payload")
        return
    if message_type == "error":
        _require_exact_keys(header, {"type", "id", "kind"})
        _require_id(header)
        kind = header["kind"]
        if not isinstance(kind, str) or not 0 < len(kind) <= 64 or payload:
            raise _fail("error kind is invalid")
        return
    raise _fail("type is not supported")


def encode_frame(
    header: Mapping[str, object],
    payload: bytes = b"",
    *,
    validator: MessageValidator = validate_message,
) -> bytes:
    """Encode and validate one complete frame."""
    if len(payload) > MAX_PAYLOAD_BYTES:
        raise ProtocolError("payload_too_large", "payload exceeds the limit")
    framed_header = dict(header)
    declared = framed_header.get("payload_bytes")
    if declared is not None and declared != len(payload):
        raise ProtocolError("invalid_header", "payload length does not match")
    framed_header["payload_bytes"] = len(payload)
    validator(framed_header, payload)
    try:
        encoded_header = json.dumps(
            framed_header, ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ProtocolError("invalid_header", "header is not JSON") from exc
    if not encoded_header or len(encoded_header) > MAX_HEADER_BYTES:
        raise ProtocolError("header_too_large", "header exceeds the limit")
    return struct.pack(">I", len(encoded_header)) + encoded_header + payload


def _header_length(prefix: bytes) -> int:
    header_length = struct.unpack(">I", prefix)[0]
    if not 0 < header_length <= MAX_HEADER_BYTES:
        raise ProtocolError("header_too_large", "header length is outside the limit")
    return header_length


def _decode_header(encoded_header: bytes) -> dict[str, object]:
    try:
        decoded = json.loads(encoded_header.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ProtocolError("malformed_header", "header is not UTF-8 JSON") from exc
    if not isinstance(decoded, dict):
        raise ProtocolError("invalid_header", "header must be a string-keyed object")
    raw_header = cast(dict[object, object], decoded)
    if not all(isinstance(key, str) for key in raw_header):
        raise ProtocolError("invalid_header", "header must be a string-keyed object")
    return cast(dict[str, object], raw_header)


def _payload_length(header: Mapping[str, object]) -> int:
    payload_length = header.get("payload_bytes", 0)
    if isinstance(payload_length, bool) or not isinstance(payload_length, int):
        raise ProtocolError("invalid_header", "payload_bytes must be an integer")
    if not 0 <= payload_length <= MAX_PAYLOAD_BYTES:
        raise ProtocolError("payload_too_large", "payload exceeds the limit")
    return payload_length


async def read_frame(
    reader: asyncio.StreamReader,
    *,
    validator: MessageValidator = validate_message,
    max_payload_bytes: int | Callable[[Mapping[str, object]], int] = MAX_PAYLOAD_BYTES,
) -> Frame:
    """Read one complete validated frame from a stream."""
    try:
        prefix = await reader.readexactly(4)
    except asyncio.IncompleteReadError as exc:
        raise ProtocolError("truncated_frame", "missing header length") from exc
    try:
        encoded_header = await reader.readexactly(_header_length(prefix))
    except asyncio.IncompleteReadError as exc:
        raise ProtocolError("truncated_frame", "header is incomplete") from exc
    header = _decode_header(encoded_header)
    length = _payload_length(header)
    limit = max_payload_bytes(header) if callable(max_payload_bytes) else max_payload_bytes
    if length > limit:
        raise ProtocolError("payload_too_large", "payload exceeds the service limit")
    try:
        payload = await reader.readexactly(length)
    except asyncio.IncompleteReadError as exc:
        raise ProtocolError("truncated_frame", "payload is incomplete") from exc
    validator(header, payload)
    return Frame(header=header, payload=payload)


def read_frame_blocking(
    read_exactly: Callable[[int], bytes],
    *,
    validator: MessageValidator = validate_message,
) -> Frame:
    """`read_frame` for a blocking socket, from a thread rather than a loop.

    `read_exactly(n)` returns exactly ``n`` bytes or raises; a peer that closes
    mid-frame is its `ProtocolError("truncated_frame", ...)` to raise.
    """
    header = _decode_header(read_exactly(_header_length(read_exactly(4))))
    payload = read_exactly(_payload_length(header))
    validator(header, payload)
    return Frame(header=header, payload=payload)


async def write_frame(
    writer: asyncio.StreamWriter,
    header: Mapping[str, object],
    payload: bytes = b"",
    *,
    validator: MessageValidator = validate_message,
) -> None:
    """Validate and write one frame, applying stream backpressure."""
    writer.write(encode_frame(header, payload, validator=validator))
    await writer.drain()
