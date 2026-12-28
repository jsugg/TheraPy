"""Voice stream v2 wire codec and receiver model; the contract is docs/voice-stream-v2.md.

The JavaScript twin is capture-v62/stream-wire.js. Both must produce and accept exactly
the golden vectors in tests/fixtures/voice_stream_v2/, so a change here is a change there.
"""

from __future__ import annotations

import bisect
import hashlib
import json
import re
import struct
from collections.abc import AsyncIterator, Callable, Mapping
from dataclasses import dataclass, field
from typing import Literal, Protocol, cast

type JsonValue = (
    None | bool | int | float | str | list[JsonValue] | dict[str, JsonValue]
)
type Message = dict[str, JsonValue]

WIRE_VERSION = 1
CAPABILITY = "voice_stream_v2"
META_CAPABILITY = "voice_stream_v2_meta"
PAUSE_CHECK_CAPABILITY = "voice_stream_v2_pause_check"
RATE = 16_000
MAX_PAUSE_CHECK_SAMPLES = 8 * RATE
HEADER_BYTES = 8
MAX_FRAME_SAMPLES = RATE // 10
MAX_TEXT_BYTES = 8_192
MAX_TURN_SAMPLES = RATE * 600
U32_MAX = 2**32 - 1
EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()
RECOVERABLE_REFUSALS = frozenset({"gap", "overlap", "incomplete", "unknown_turn"})
CLIENT_MARK_KINDS = ("gap", "reply_playing", "cancelled")
CAPTURE_MODES = ("manual", "hands_free")
MAX_JSON_DEPTH = 8
MAX_SAFE_INTEGER = 2**53 - 1
MAX_MARKS_PER_TURN = 16_384
MARK_BYTES = 32
STALE_TURNS_PER_SOCKET = 256
MAX_CAPTURES_PER_TURN = 16
MAX_OPEN_TURNS_PER_SOCKET = 4
MAX_OPEN_TURNS_PER_SESSION = 8
MAX_SPOOLED_BYTES = 64 * 1024 * 1024
CLOSE_PROTOCOL_ERROR = 4400
CLOSE_UNSUPPORTED_VERSION = 4426

_HEADER = struct.Struct("<BBHI")
_TURN_ID = re.compile(r"[\x20-\x7e]{1,256}")
_SESSION_ID = re.compile(r"[0-9a-f]{32}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_CAPABILITY = re.compile(r"[\x20-\x7e]{1,64}")
_LABEL = re.compile(r"[\x20-\x7e]{1,128}")
_WORD = re.compile(r"[a-z_]{1,64}")
_CLIENT_EPOCH_ID = re.compile(r"[A-Za-z0-9:_-]{1,128}")
_EXTRA_KEY = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,63}")
_FORBIDDEN_CAPTURE_KEYS = frozenset({"deviceId", "groupId"})
_OUTCOME_STATUSES = frozenset({"unheard", "failed", "audio_failed"})


class WireError(ValueError):
    """A frame the contract refuses; `code` and `field` match the JS codec's."""

    def __init__(self, code: str, field: str | None = None) -> None:
        super().__init__(code if field is None else f"{code}: {field}")
        self.code = code
        self.field = field


@dataclass(frozen=True)
class BinaryFrame:
    slot: int
    first_sample: int
    pcm: bytes  # PCM16LE mono 16 kHz


def encode_binary(frame: BinaryFrame) -> bytes:
    _check_pcm(frame.first_sample, frame.pcm)
    if not 0 <= frame.slot <= 255:
        raise WireError("slot")
    return _HEADER.pack(WIRE_VERSION, frame.slot, 0, frame.first_sample) + frame.pcm


def decode_binary(data: bytes) -> BinaryFrame:
    if len(data) < HEADER_BYTES:
        raise WireError("header")
    version, slot, reserved, first_sample = _HEADER.unpack_from(data)
    if version != WIRE_VERSION:
        raise WireError("version")
    if reserved != 0:
        raise WireError("reserved")
    pcm = bytes(data[HEADER_BYTES:])
    _check_pcm(first_sample, pcm)
    return BinaryFrame(slot, first_sample, pcm)


def _check_pcm(first_sample: int, pcm: bytes) -> None:
    if len(pcm) % 2:
        raise WireError("pcm_odd")
    samples = len(pcm) // 2
    if samples == 0:
        raise WireError("pcm_empty")
    if samples > MAX_FRAME_SAMPLES:
        raise WireError("pcm_too_long")
    if not 0 <= first_sample or first_sample + samples > U32_MAX:
        raise WireError("offset_range")


def decode_text(text: str) -> Message | None:
    """The validated message in canonical form, or None for a type this version does not know."""
    if len(text.encode("utf-8", "surrogatepass")) > MAX_TEXT_BYTES:
        raise WireError("too_large")
    _check_depth(text)
    try:
        value = json.loads(text, parse_constant=_refuse_constant, parse_int=_parse_int)
    except ValueError as exc:
        raise WireError("json") from exc
    return _normalize(value)


def encode_text(message: Mapping[str, JsonValue]) -> str:
    if _value_depth(dict(message)) > MAX_JSON_DEPTH:
        raise WireError("depth")
    normalized = _normalize(dict(message))
    if normalized is None:
        raise WireError("type")
    text = json.dumps(normalized, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    if len(text.encode("utf-8", "surrogatepass")) > MAX_TEXT_BYTES:
        raise WireError("too_large")
    return text


def _check_depth(text: str) -> None:
    """Refuse nesting deeper than MAX_JSON_DEPTH before anything parses or walks it."""
    depth = 0
    in_string = escaped = False
    for char in text:
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
        elif char == '"':
            in_string = True
        elif char in "[{":
            depth += 1
            if depth > MAX_JSON_DEPTH:
                raise WireError("depth")
        elif char in "]}":
            depth -= 1


def _value_depth(value: object) -> int:
    deepest = 0
    stack: list[tuple[object, int]] = [(value, 1)]
    while stack:
        item, depth = stack.pop()
        if isinstance(item, dict):
            children = list(cast(dict[str, object], item).values())
        elif isinstance(item, list):
            children = list(cast(list[object], item))
        else:
            continue
        deepest = max(deepest, depth)
        if deepest > MAX_JSON_DEPTH:
            break
        stack.extend((child, depth + 1) for child in children)
    return deepest


def _parse_int(digits: str) -> int | float:
    # Read long integers as JavaScript does, so an out-of-range one is a field error in
    # both codecs instead of Python's 4300-digit ValueError.
    return int(digits) if len(digits) <= 17 else float(digits)


def _refuse_constant(_: str) -> JsonValue:
    raise ValueError("non-finite number")


def _normalize(value: object) -> Message | None:
    if not isinstance(value, dict):
        raise WireError("not_object")
    source = cast(dict[str, object], value)
    kind = source.get("type")
    if not isinstance(kind, str):
        raise WireError("type")
    shape = _SHAPES.get(kind)
    return None if shape is None else {"type": kind, **shape(_Reader(source, ""))}


class _Reader:
    def __init__(self, source: Mapping[str, object], path: str) -> None:
        self.source = source
        self.path = path

    def field(self, key: str) -> str:
        return f"{self.path}{key}"

    def has(self, key: str) -> bool:
        return key in self.source

    def get(self, key: str) -> object:
        if key not in self.source:
            raise WireError("field", self.field(key))
        return self.source[key]

    def matching(self, key: str, pattern: re.Pattern[str]) -> str:
        value = self.get(key)
        if not isinstance(value, str) or pattern.fullmatch(value) is None:
            raise WireError("field", self.field(key))
        return value

    def integer(self, key: str, low: int = 0, high: int = U32_MAX) -> int:
        value = _integer(self.get(key))
        if value is None or not low <= value <= high:
            raise WireError("field", self.field(key))
        return value

    def boolean(self, key: str) -> bool:
        value = self.get(key)
        if not isinstance(value, bool):
            raise WireError("field", self.field(key))
        return value

    def nullable(self, key: str, read: Callable[[str], JsonValue]) -> JsonValue:
        return None if self.get(key) is None else read(key)

    def child(self, key: str) -> _Reader:
        value = self.get(key)
        if not isinstance(value, dict):
            raise WireError("field", self.field(key))
        return _Reader(cast(dict[str, object], value), f"{self.field(key)}.")

    def extras(self, known: tuple[str, ...]) -> Message:
        return _extra_object(self.source, self.path, known)


def _extra_object(source: Mapping[str, object], path: str, known: tuple[str, ...] = ()) -> Message:
    keys = [key for key in source if key not in known]
    for key in sorted(keys):
        if _EXTRA_KEY.fullmatch(key) is None or key in _FORBIDDEN_CAPTURE_KEYS:
            raise WireError("field", f"{path}{key}")
    return {key: _extra_value(source[key], f"{path}{key}") for key in keys}


def _extra_value(value: object, path: str) -> JsonValue:
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int | float):
        number = _integer(value)
        if number is not None and abs(number) <= MAX_SAFE_INTEGER:
            return number
    elif isinstance(value, str):
        if not any("\ud800" <= char <= "\udfff" for char in value):
            return value
    elif isinstance(value, list):
        return [_extra_value(item, f"{path}.{index}") for index, item in enumerate(cast(list[object], value))]
    elif isinstance(value, dict):
        return _extra_object(cast(dict[str, object], value), f"{path}.")
    raise WireError("field", path)


def _integer(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return None


def _hello(r: _Reader) -> Message:
    version = r.integer("version", 1)
    capabilities = r.get("capabilities")
    if not isinstance(capabilities, list):
        raise WireError("field", "capabilities")
    names: list[JsonValue] = []
    for item in cast(list[object], capabilities):
        if not isinstance(item, str) or _CAPABILITY.fullmatch(item) is None:
            raise WireError("field", "capabilities")
        names.append(item)
    return {"version": version, "capabilities": names}


_SETTINGS_FLAGS = ("echoCancellation", "noiseSuppression", "autoGainControl")
_SETTINGS_COUNTS = ("sampleRate", "channelCount")
_CAPTURE_KEYS = ("kind", "settings", "browser", "resampler", "build")


def _capture(r: _Reader) -> Message:
    kind = r.get("kind")
    if not isinstance(kind, str) or kind not in ("mstp", "worklet"):
        raise WireError("field", r.field("kind"))
    s = r.child("settings")
    settings: Message = {}
    for key in _SETTINGS_FLAGS:
        settings[key] = s.nullable(key, s.boolean)
    for key in _SETTINGS_COUNTS:
        settings[key] = s.nullable(key, s.integer)
    settings.update(s.extras(_SETTINGS_FLAGS + _SETTINGS_COUNTS))
    b = r.child("browser")
    browser: Message = {
        "family": b.matching("family", _LABEL),
        "version": b.matching("version", _LABEL),
        **b.extras(("family", "version")),
    }
    z = r.child("resampler")
    resampler: Message = {
        "id": z.matching("id", _LABEL),
        "version": z.matching("version", _LABEL),
        **z.extras(("id", "version")),
    }
    return {
        "kind": kind,
        "settings": settings,
        "browser": browser,
        "resampler": resampler,
        "build": r.matching("build", _LABEL),
        **r.extras(_CAPTURE_KEYS),
    }


def _turn_begin(r: _Reader) -> Message:
    turn_id = r.matching("turn_id", _TURN_ID)
    session_id = r.matching("session_id", _SESSION_ID)
    slot = r.integer("slot", 0, 255)
    if r.integer("rate") != RATE:
        raise WireError("field", "rate")
    message: Message = {
        "turn_id": turn_id,
        "session_id": session_id,
        "slot": slot,
        "rate": RATE,
        "live": r.boolean("live"),
        "capture": _capture(r.child("capture")),
    }

    if r.has("client_session_epoch_id") or r.has("onset_mono_ms"):
        message["client_session_epoch_id"] = r.matching("client_session_epoch_id", _CLIENT_EPOCH_ID)
        onset = r.get("onset_mono_ms")
        if type(onset) not in (int, float) or not 0 <= cast(float, onset) <= MAX_SAFE_INTEGER:
            raise WireError("field", r.field("onset_mono_ms"))
        message["onset_mono_ms"] = cast(float, onset)
    if r.has("capture_mode"):
        mode = r.get("capture_mode")
        if not isinstance(mode, str) or mode not in CAPTURE_MODES:
            raise WireError("field", "capture_mode")
        message["capture_mode"] = mode
    if r.has("account_id"):
        message["account_id"] = r.matching("account_id", _LABEL)
    if r.has("owner_generation"):
        message["owner_generation"] = r.matching("owner_generation", _LABEL)
    if r.has("existing"):
        message["existing"] = r.boolean("existing")
    return message


def _turn_end(r: _Reader) -> Message:
    turn_id = r.matching("turn_id", _TURN_ID)
    first_sample = r.integer("first_sample")
    end_sample = r.integer("end_sample", first_sample)
    return {
        "turn_id": turn_id,
        "first_sample": first_sample,
        "end_sample": end_sample,
        "sha256": r.matching("sha256", _SHA256),
    }


def _turn_resume(r: _Reader) -> Message:
    return {
        "turn_id": r.matching("turn_id", _TURN_ID),
        "session_id": r.matching("session_id", _SESSION_ID),
        "slot": r.integer("slot", 0, 255),
    }


def _turn_pause_check(r: _Reader) -> Message:
    turn_id = r.matching("turn_id", _TURN_ID)
    check_id = r.integer("check_id", 1)
    first_sample = r.integer("first_sample")
    return {
        "turn_id": turn_id,
        "check_id": check_id,
        "first_sample": first_sample,
        "end_sample": r.integer("end_sample", first_sample + 1, min(U32_MAX, first_sample + MAX_PAUSE_CHECK_SAMPLES)),
    }


def _turn_pause_result(r: _Reader) -> Message:
    turn_id = r.matching("turn_id", _TURN_ID)
    check_id = r.integer("check_id", 1)
    status = r.get("status")
    if not isinstance(status, str) or status not in ("ok", "incomplete", "unavailable"):
        raise WireError("field", "status")
    message: Message = {"turn_id": turn_id, "check_id": check_id, "status": status}
    if status == "ok":
        decision = r.get("decision")
        if not isinstance(decision, str) or decision not in ("commit", "extend"):
            raise WireError("field", "decision")
        probability = r.get("probability")
        if type(probability) not in (int, float) or not 0 <= cast(float, probability) <= 1:
            raise WireError("field", "probability")
        number = cast(float, probability)
        message.update(decision=decision, probability=int(number) if number in (0, 1) else number)
    else:
        for key in ("decision", "probability"):
            if r.has(key):
                raise WireError("field", key)
    return message


def _turn_progress(r: _Reader) -> Message:
    message: Message = {
        "turn_id": r.matching("turn_id", _TURN_ID),
        "acked_samples": r.integer("acked_samples"),
    }
    if r.has("refused"):
        message["refused"] = r.matching("refused", _WORD)
    return message


def _audio_turn_ack(r: _Reader) -> Message:
    message: Message = {
        "turn_id": r.matching("turn_id", _TURN_ID),
        "status": r.matching("status", _WORD),
    }
    if r.has("reason"):
        message["reason"] = r.matching("reason", _WORD)
    if r.has("quiet"):
        message["quiet"] = r.boolean("quiet")
    if r.has("session_id"):
        message["session_id"] = r.matching("session_id", _SESSION_ID)
    if r.has("acceptance"):
        message["acceptance"] = r.matching("acceptance", _WORD)
    return message


def _audio_turn_outcome(r: _Reader) -> Message:
    message: Message = {
        "turn_id": r.matching("turn_id", _TURN_ID),
        "session_id": r.matching("session_id", _SESSION_ID),
    }
    status = r.get("status")
    if not isinstance(status, str) or status not in _OUTCOME_STATUSES:
        raise WireError("field", "status")
    message["status"] = status
    message["revision"] = r.integer("revision")
    if r.has("retryable"):
        message["retryable"] = r.boolean("retryable")
    if r.has("quiet"):
        message["quiet"] = r.boolean("quiet")
    return message


def _turn_mark(r: _Reader) -> Message:
    turn_id = r.matching("turn_id", _TURN_ID)
    kind = r.get("kind")
    if not isinstance(kind, str) or kind not in CLIENT_MARK_KINDS:
        raise WireError("field", "kind")
    first_sample = r.integer("first_sample")
    return {
        "turn_id": turn_id,
        "kind": kind,
        "first_sample": first_sample,
        "end_sample": r.integer("end_sample", first_sample + 1),
    }


def _turn_capture(r: _Reader) -> Message:
    message: Message = {
        "turn_id": r.matching("turn_id", _TURN_ID),
        "first_sample": r.integer("first_sample"),
    }
    if r.has("cause"):
        message["cause"] = r.matching("cause", _WORD)
    message["capture"] = _capture(r.child("capture"))
    return message


_SHAPES: dict[str, Callable[[_Reader], Message]] = {
    "hello": _hello,
    "turn_begin": _turn_begin,
    "turn_mark": _turn_mark,
    "turn_capture": _turn_capture,
    "turn_end": _turn_end,
    "turn_resume": _turn_resume,
    "turn_pause_check": _turn_pause_check,
    "turn_pause_result": _turn_pause_result,
    "turn_progress": _turn_progress,
    "audio_turn_ack": _audio_turn_ack,
    "audio_turn_outcome": _audio_turn_outcome,
}


@dataclass(frozen=True)
class PcmFrame:
    first_sample: int  # timeline offset, from the turn's first captured sample
    pcm: bytes  # PCM16LE mono 16 kHz, 100 ms except before a boundary


@dataclass(frozen=True)
class SpanMark:
    kind: Literal["gap", "reply_playing", "cancelled", "trimmed"]
    first_sample: int
    end_sample: int


@dataclass(frozen=True)
class CaptureChange:
    first_sample: int  # the capture applies from this sample on
    capture: Message
    cause: str | None = None


@dataclass(frozen=True)
class TurnEnded:
    status: Literal["accepted", "rejected", "retryable", "abandoned"]
    reason: str | None
    first_sample: int | None
    end_sample: int | None
    samples: int  # samples stored: the span minus its gap and cancelled ranges
    sha256: str | None


type StreamEvent = PcmFrame | SpanMark | CaptureChange | TurnEnded


class TurnAudioStream(Protocol):
    """One turn's live audio as server ingest receives it (docs/voice-stream-v2.md)."""

    turn_id: str
    rate: int

    def __aiter__(self) -> AsyncIterator[PcmFrame]: ...

    def events(self) -> AsyncIterator[StreamEvent]: ...

    async def final_span(self) -> tuple[int, int] | None: ...


type Result = Literal["appended", "recorded", "duplicate", "gap", "overlap", "refused", "dropped"]


@dataclass(frozen=True)
class SpoolEnd:
    outcome: Literal["accepted", "incomplete", "rejected", "retryable"]
    reason: str | None = None
    pcm: bytes = b""
    marks: tuple[SpanMark, ...] = ()
    captures: tuple[CaptureChange, ...] = field(default=())

    @property
    def samples(self) -> int:
        return len(self.pcm) // 2


def _free(_: int) -> bool:
    return True


class TurnSpool:
    """One turn's timeline `[0, acked_samples)` and the final-span rules.

    Pure: no I/O, no clock. Present samples are held as contiguous segments; gap and
    cancelled ranges are only intervals, so memory follows the audio actually received.
    `charge(n)` is asked before the spool holds n more bytes (False refuses the turn
    `capacity`) and told `charge(-n)` when it lets them go.
    """

    def __init__(
        self,
        capture: Message | None = None,
        max_samples: int = MAX_TURN_SAMPLES,
        frame_samples: int = MAX_FRAME_SAMPLES,
        max_marks: int = MAX_MARKS_PER_TURN,
        max_captures: int = MAX_CAPTURES_PER_TURN,
        charge: Callable[[int], bool] = _free,
    ) -> None:
        self._segments: list[tuple[int, bytearray]] = []
        self._acked = 0
        self._bytes = 0
        self._charge = charge
        self._max_samples = max_samples
        self._frame_samples = frame_samples
        self._max_marks = max_marks
        self._max_captures = max_captures
        self._marks: list[SpanMark] = []
        self._mark_set: set[SpanMark] = set()
        self._gaps: list[tuple[int, int]] = []
        self._captures: list[CaptureChange] = []
        self._short_tail = False
        self.refused: str | None = None
        self.closed = False
        self._result: SpoolEnd | None = None
        if capture is not None and self._hold(_record_bytes(capture)):
            self._captures.append(CaptureChange(0, capture))

    @property
    def acked_samples(self) -> int:
        return self._acked

    @property
    def spooled_bytes(self) -> int:
        return self._bytes

    def refuse(self, reason: str) -> None:
        """Refuse the turn for good: its end is answered rejected/`reason`, its audio dropped."""
        if self.refused is None and not self.closed:
            self.refused = reason
            self._release_all()

    def append(self, first_sample: int, pcm: bytes) -> Result:
        if self.closed or self.refused is not None:
            return "refused"
        samples = len(pcm) // 2
        end = first_sample + samples
        if first_sample == self._acked:
            if self._short_tail:
                self.refuse("frame_size")
                return "refused"
            if end > self._max_samples:
                self.refuse("too_long")
                return "refused"
            if not self._hold(len(pcm)):
                return "refused"
            last = self._segments[-1] if self._segments else None
            if last is not None and last[0] + len(last[1]) // 2 == first_sample:
                last[1].extend(pcm)
            else:
                self._segments.append((first_sample, bytearray(pcm)))
            self._acked = end
            self._short_tail = samples < self._frame_samples
            return "appended"
        if first_sample > self._acked:
            return "gap"
        if end <= self._acked and self._read(first_sample, end) == pcm:
            return "duplicate"
        return "overlap"

    def mark(self, kind: str, first_sample: int, end_sample: int) -> Result:
        if self.closed or self.refused is not None:
            return "refused"
        mark = SpanMark(cast(Literal["gap", "reply_playing", "cancelled"], kind), first_sample, end_sample)
        if mark in self._mark_set or (kind == "gap" and self._within_gap(first_sample, end_sample)):
            return "duplicate"
        if end_sample > self._max_samples:
            self.refuse("too_long")
            return "refused"
        if kind == "reply_playing":
            if end_sample > self._acked:
                return "gap"
        else:
            if first_sample > self._acked:
                return "gap"
            if kind == "gap" and first_sample != self._acked:
                return "overlap"
        last = self._marks[-1] if self._marks else None
        if kind == "gap" and last is not None and last.kind == "gap" and last.end_sample == first_sample:
            self._marks[-1] = SpanMark("gap", last.first_sample, end_sample)
            self._gaps[-1] = (last.first_sample, end_sample)
        else:
            if len(self._marks) >= self._max_marks:
                self.refuse("too_many_records")
                return "refused"
            if not self._hold(MARK_BYTES):
                return "refused"
            self._marks.append(mark)
            if kind == "gap":
                self._gaps.append((first_sample, end_sample))
            else:
                self._mark_set.add(mark)
        if kind == "cancelled":
            self._erase(first_sample, end_sample)
        if kind != "reply_playing":
            if end_sample >= self._acked:
                self._acked = end_sample
                self._short_tail = False
        return "recorded"

    def capture(self, first_sample: int, capture: Message, cause: str | None = None) -> Result:
        if self.closed or self.refused is not None:
            return "refused"
        change = CaptureChange(first_sample, capture, cause)
        if change in self._captures:
            return "duplicate"
        if first_sample != self._acked:
            return "gap" if first_sample > self._acked else "overlap"
        if len(self._captures) >= self._max_captures:
            self.refuse("too_many_records")
            return "refused"
        if not self._hold(_record_bytes(capture)):
            return "refused"
        self._captures.append(change)
        self._short_tail = False
        return "recorded"

    def slice_pcm(self, first_sample: int, end_sample: int) -> bytes | None:
        """Read present samples without changing the turn or its frontier."""
        if self.closed or self.refused is not None or not 0 <= first_sample < end_sample <= self._acked:
            return None
        present = self._present(first_sample, end_sample)
        return present if len(present) <= MAX_PAUSE_CHECK_SAMPLES * 2 else b""

    def end(self, first_sample: int, end_sample: int, sha256: str) -> SpoolEnd:
        """The turn's terminal result; after it, the same result again and nothing else changes."""
        if self._result is not None:
            return self._result
        if self.refused is not None:
            result = SpoolEnd("rejected", self.refused)
        elif end_sample > self._acked:
            if first_sample != end_sample:
                return SpoolEnd("incomplete", "incomplete")
            result = SpoolEnd("rejected", "empty")
        else:
            pcm = self._present(first_sample, end_sample)
            if not pcm:
                result = SpoolEnd("rejected", "empty")
            elif hashlib.sha256(pcm).hexdigest() != sha256:
                result = SpoolEnd("retryable", "digest_mismatch")
            else:
                trimmed = [SpanMark("trimmed", 0, first_sample)] if first_sample else []
                if self._acked > end_sample:
                    trimmed.append(SpanMark("trimmed", end_sample, self._acked))
                clipped = [
                    SpanMark(m.kind, max(m.first_sample, first_sample), min(m.end_sample, end_sample))
                    for m in self._marks
                    if m.first_sample < end_sample and first_sample < m.end_sample
                ]
                marks = sorted([*clipped, *trimmed], key=lambda m: m.first_sample)
                result = SpoolEnd("accepted", None, pcm, tuple(marks), tuple(self._captures))
        self.closed = True
        self._result = result
        self._release_all()
        return result

    def _within_gap(self, first_sample: int, end_sample: int) -> bool:
        index = bisect.bisect_right(self._gaps, (first_sample, U32_MAX + 1)) - 1
        return index >= 0 and self._gaps[index][1] >= end_sample

    def _hold(self, size: int) -> bool:
        if not self._charge(size):
            self.refuse("capacity")
            return False
        self._bytes += size
        return True

    def _release_all(self) -> None:
        for _, pcm in self._segments:
            pcm[:] = bytes(len(pcm))
        self._segments = []
        self._charge(-self._bytes)
        self._bytes = 0

    def _read(self, first_sample: int, end_sample: int) -> bytes | None:
        for start, pcm in self._segments:
            if start <= first_sample and end_sample <= start + len(pcm) // 2:
                return bytes(pcm[2 * (first_sample - start) : 2 * (end_sample - start)])
        return None

    def _erase(self, first_sample: int, end_sample: int) -> None:
        kept: list[tuple[int, bytearray]] = []
        erased = 0
        for start, pcm in self._segments:
            stop = start + len(pcm) // 2
            if stop <= first_sample or start >= end_sample:
                kept.append((start, pcm))
                continue
            if start < first_sample:
                kept.append((start, pcm[: 2 * (first_sample - start)]))
            if end_sample < stop:
                kept.append((end_sample, pcm[2 * (end_sample - start) :]))
            erased += 2 * (min(stop, end_sample) - max(start, first_sample))
            pcm[:] = bytes(len(pcm))
        self._segments = kept
        if erased:
            self._charge(-erased)
            self._bytes -= erased

    def _present(self, first_sample: int, end_sample: int) -> bytes:
        out = bytearray()
        for start, pcm in self._segments:
            low, high = max(start, first_sample), min(start + len(pcm) // 2, end_sample)
            if low < high:
                out += pcm[2 * (low - start) : 2 * (high - start)]
        return bytes(out)


def _record_bytes(capture: Message) -> int:
    return len(json.dumps(capture, separators=(",", ":"), ensure_ascii=False).encode())


type TurnKey = tuple[str, str]  # (session_id, turn_id)


class TurnTable:
    """Open turns keyed by (session, turn), their socket slot bindings, and the caps.

    Pure: sockets are opaque keys. Ingest calls `close` after a turn's terminal ack,
    `drop_socket` when a socket goes, `idle` when a bound turn goes silent, and `abandon`
    when an unbound spool times out or a POST takes a turn over. A protocol violation
    raises WireError; the socket is then closed with 4400.
    """

    def __init__(
        self,
        per_socket: int = MAX_OPEN_TURNS_PER_SOCKET,
        per_session: int = MAX_OPEN_TURNS_PER_SESSION,
        max_bytes: int = MAX_SPOOLED_BYTES,
        spool: Callable[[Message | None, Callable[[int], bool]], TurnSpool] = (
            lambda capture, charge: TurnSpool(capture, charge=charge)
        ),
    ) -> None:
        self._per_socket = per_socket
        self._per_session = per_session
        self._max_bytes = max_bytes
        self._bytes = 0
        self._new_spool = spool
        self.spools: dict[TurnKey, TurnSpool] = {}
        self._binding: dict[TurnKey, tuple[object, int]] = {}
        self._slots: dict[tuple[object, int], TurnKey] = {}
        # Where turns used to be bound, per socket, until that socket goes. A slot list is
        # at most 256 long by construction; the turn ids keep the newest STALE_TURNS_PER_SOCKET.
        self._stale_slots: dict[tuple[object, int], TurnKey] = {}
        self._stale_turns: dict[object, dict[str, TurnKey]] = {}

    def begin(
        self, socket: object, session_id: str, turn_id: str, slot: int, capture: Message | None
    ) -> Literal["opened", "rebound", "busy", "refused"]:
        """"refused" means the spool refused itself at birth (its capture passes the byte cap)."""
        key = (session_id, turn_id)
        self._check_slot(socket, slot, key)
        if key in self.spools:
            return "rebound" if self._rebind(key, socket, slot) else "busy"
        spool = self._new_spool(capture, self._charge)
        in_session = sum(1 for k, v in self.spools.items() if k[0] == session_id and v.refused is None)
        busy = self._socket_full(socket, key) or in_session >= self._per_session
        if busy:
            spool.refuse("busy")
        self.spools[key] = spool
        self._bind(key, socket, slot)
        if busy:
            return "busy"
        return "refused" if spool.refused is not None else "opened"

    def resume(
        self, socket: object, session_id: str, turn_id: str, slot: int
    ) -> tuple[Literal["rebound", "busy", "unknown"], TurnSpool | None]:
        key = (session_id, turn_id)
        self._check_slot(socket, slot, key)
        if key not in self.spools:
            return "unknown", None
        if not self._rebind(key, socket, slot):
            return "busy", None
        return "rebound", self.spools[key]

    def frame(
        self, socket: object, slot: int, first_sample: int, pcm: bytes
    ) -> tuple[TurnKey | None, Result]:
        key = self._slots.get((socket, slot))
        if key is None:
            if (socket, slot) in self._stale_slots:
                return None, "dropped"
            raise WireError("slot_unbound")
        return key, self.spools[key].append(first_sample, pcm)

    def lookup(self, socket: object, turn_id: str) -> TurnKey | None:
        """The turn a text frame naming `turn_id` refers to on this socket."""
        for key, (bound, _) in self._binding.items():
            if bound is socket and key[1] == turn_id:
                return key
        return None

    def superseded(self, socket: object, turn_id: str) -> bool:
        """Whether `turn_id` was rebound from this socket to another: its late frames are dropped."""
        return turn_id in self._stale_turns.get(socket, {})

    def bound(self, key: TurnKey) -> object | None:
        """The socket the turn is bound to, or None."""
        binding = self._binding.get(key)
        return None if binding is None else binding[0]

    def close(self, key: TurnKey) -> None:
        """After the turn's terminal ack: forget it."""
        spool = self.spools.pop(key, None)
        if spool is not None:
            spool.refuse("closed")
        self._unbind(key)

    def idle(self, key: TurnKey) -> bool:
        """A bound turn went silent: refuse it `idle` in place, keeping its slot for the end.

        False when there is nothing to refuse: the turn is gone, ended or already refused.
        """
        spool = self.spools.get(key)
        if spool is None or spool.closed or spool.refused is not None:
            return False
        spool.refuse("idle")
        return True

    def abandon(self, key: TurnKey) -> None:
        """Discard a turn without an end (unbound timeout, or a POST took it over).

        If a socket still holds it, that socket's late frames and text for it are dropped.
        """
        binding = self._binding.get(key)
        self.close(key)
        if binding is not None:
            self._stale_slots[binding] = key
            self._remember_turn(binding[0], key)

    def mark_slot_stale(self, socket: object, slot: int, key: TurnKey) -> None:
        """Record a refused begin's slot as stale without opening or binding a spool."""
        self._check_slot(socket, slot, key)
        self._stale_slots[(socket, slot)] = key
        self._remember_turn(socket, key)

    def drop_socket(self, socket: object) -> None:
        for key in [k for k, (s, _) in self._binding.items() if s is socket]:
            self._unbind(key)
            if self.spools[key].refused is not None:
                del self.spools[key]
        self._stale_slots = {k: v for k, v in self._stale_slots.items() if k[0] is not socket}
        self._stale_turns.pop(socket, None)

    @property
    def spooled_bytes(self) -> int:
        return self._bytes

    def _charge(self, size: int) -> bool:
        if size > 0 and self._bytes + size > self._max_bytes:
            return False
        self._bytes += size
        return True

    def _socket_full(self, socket: object, key: TurnKey) -> bool:
        held = sum(
            1 for k, (s, _) in self._binding.items()
            if s is socket and k != key and self.spools[k].refused is None
        )
        return held >= self._per_socket

    def _rebind(self, key: TurnKey, socket: object, slot: int) -> bool:
        if self._socket_full(socket, key):
            return False
        self._bind(key, socket, slot)
        return True

    def _check_slot(self, socket: object, slot: int, key: TurnKey) -> None:
        holder = self._slots.get((socket, slot))
        if holder is not None and holder != key:
            raise WireError("slot_busy")
        for other, (bound, _) in self._binding.items():
            if bound is socket and other[1] == key[1] and other != key:
                raise WireError("turn_on_socket")

    def _bind(self, key: TurnKey, socket: object, slot: int) -> None:
        old = self._binding.get(key)
        self._unbind(key)
        if old is not None and old != (socket, slot):
            self._stale_slots[old] = key
            if old[0] is not socket:
                self._remember_turn(old[0], key)
        self._stale_slots.pop((socket, slot), None)
        self._stale_turns.get(socket, {}).pop(key[1], None)
        self._binding[key] = (socket, slot)
        self._slots[(socket, slot)] = key

    def _remember_turn(self, socket: object, key: TurnKey) -> None:
        turns = self._stale_turns.setdefault(socket, {})
        turns.pop(key[1], None)
        turns[key[1]] = key
        while len(turns) > STALE_TURNS_PER_SOCKET:
            del turns[next(iter(turns))]

    def _unbind(self, key: TurnKey) -> None:
        old = self._binding.pop(key, None)
        if old is not None:
            self._slots.pop(old, None)
