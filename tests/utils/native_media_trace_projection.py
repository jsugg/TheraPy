"""Project raw native media traces into a bounded privacy-safe JSON schema.

The projector is a pure byte transformation. It performs no persistence,
logging, SUT interaction, PCM comparison, timing association, or causal/nesting
inference. Raw identifiers exist only while one call is executing.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field, fields
from typing import Final, cast

type JsonValue = (
    None | bool | int | float | str | list["JsonValue"] | dict[str, "JsonValue"]
)
type Event = dict[str, object]

_POLICY: Final = "native-media-trace-projection-v1"
_CAT: Final = "disabled-by-default-mediastream"
_MARKER_CAT: Final = "blink.user_timing"
_PREFIX: Final = "WebAudioMediaStreamAudioSink"
_SAFE_INTEGER: Final = 2**53

_ON_DATA: Final = "WebAudioMediaStreamAudioSink::OnData"
_ON_DATA_LOCK: Final = "WebAudioMediaStreamAudioSink::OnData under lock"
_PROVIDE: Final = "WebAudioMediaStreamAudioSink::ProvideInput"
_PROVIDE_LOCK: Final = "WebAudioMediaStreamAudioSink::ProvideInput under lock"
_PROVIDE_2: Final = "WebAudioMediaStreamAudioSink::ProvideInput 2"
_UNDERRUN: Final = "WebAudioMediaStreamAudioSink::ProvideInput underrun"
_COUNTER: Final = "WebAudioMediaStreamAudioSink fifo space"
_FIFO_FULL: Final = "WebAudioMediaStreamAudioSink::OnData FIFO full"
_KNOWN: Final = {
    _ON_DATA,
    _ON_DATA_LOCK,
    _PROVIDE,
    _PROVIDE_LOCK,
    _PROVIDE_2,
    _UNDERRUN,
    _COUNTER,
}
_NATIVE_NAMES: Final = _KNOWN | {_FIFO_FULL}

_DEFAULT_LIMITS: Final = {
    "max_input_bytes": 64 * 1024 * 1024,
    "max_output_bytes": 16 * 1024 * 1024,
    "max_events": 200_000,
    "max_aliases": 4096,
    "max_omission_details": 4096,
    "max_id2_depth": 4,
    "max_id2_nodes": 64,
    "max_key_length": 128,
    "max_canonical_id2_bytes": 512,
}

_COMPLETE_KEYS: Final = {
    "pid",
    "tid",
    "ts",
    "tts",
    "ph",
    "cat",
    "name",
    "dur",
    "tdur",
    "args",
}
_INSTANT_KEYS: Final = {"pid", "tid", "ts", "tts", "ph", "cat", "name", "s", "args"}
_COUNTER_KEYS: Final = {"pid", "tid", "ts", "tts", "ph", "cat", "name", "id2", "args"}
#: Allowed, not required: Chrome 149 omits thread time from an occasional event.
_THREAD_TIME: Final = frozenset({"tts", "tdur"})


class _DuplicateKey(ValueError):
    """Signal a duplicate key without retaining the key value."""


def _detail_list() -> list[dict[str, object]]:
    return []


def _aggregate_map() -> dict[str, dict[str, int]]:
    return {}


def _sink_map() -> dict[tuple[int, str], str]:
    return {}


def _counter_map() -> dict[tuple[int, bytes], str]:
    return {}


@dataclass(frozen=True, slots=True)
class ProjectionLimits:
    """Tightenable resource limits for one projection.

    Raises:
        ValueError: A limit is nonpositive, not an integer, or exceeds its
            registered maximum.
    """

    max_input_bytes: int = _DEFAULT_LIMITS["max_input_bytes"]
    max_output_bytes: int = _DEFAULT_LIMITS["max_output_bytes"]
    max_events: int = _DEFAULT_LIMITS["max_events"]
    max_aliases: int = _DEFAULT_LIMITS["max_aliases"]
    max_omission_details: int = _DEFAULT_LIMITS["max_omission_details"]
    max_id2_depth: int = _DEFAULT_LIMITS["max_id2_depth"]
    max_id2_nodes: int = _DEFAULT_LIMITS["max_id2_nodes"]
    max_key_length: int = _DEFAULT_LIMITS["max_key_length"]
    max_canonical_id2_bytes: int = _DEFAULT_LIMITS["max_canonical_id2_bytes"]

    def __post_init__(self) -> None:
        for item in fields(self):
            value = getattr(self, item.name)
            maximum = _DEFAULT_LIMITS[item.name]
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value <= 0
                or value > maximum
            ):
                raise ValueError(
                    f"{item.name} must be a positive integer no greater than {maximum}"
                )


@dataclass(frozen=True, slots=True)
class ProjectionMetadata:
    """Immutable safe accounting for one projection."""

    policy_version: str
    limits: ProjectionLimits
    input_sha256: str
    output_sha256: str | None
    input_bytes: int
    output_bytes: int
    input_count: int
    valid_count: int
    marker_count: int
    schema_hole_count: int
    omitted_count: int
    sink_alias_count: int
    counter_alias_count: int
    root_extra_count: int
    marker_args_omitted_count: int
    failure_category: str | None
    failure_message: str | None


@dataclass(frozen=True, slots=True)
class ProjectionResult:
    """Privacy-safe bytes and immutable accounting metadata."""

    safe_json: bytes | None = field(repr=False)
    metadata: ProjectionMetadata


@dataclass(slots=True)
class _Counts:
    input_count: int = 0
    valid: int = 0
    markers: int = 0
    holes: int = 0
    omitted: int = 0
    marker_args_omitted: int = 0


@dataclass(slots=True)
class _Omissions:
    max_details: int
    details: list[dict[str, object]] = field(default_factory=_detail_list)
    aggregates: dict[str, dict[str, int]] = field(default_factory=_aggregate_map)

    def add(self, ordinal: int, reason: str) -> None:
        """Record bounded detail plus complete safe aggregate accounting."""
        aggregate = self.aggregates.get(reason)
        if aggregate is None:
            aggregate = {"count": 0, "first_ordinal": ordinal, "last_ordinal": ordinal}
            self.aggregates[reason] = aggregate
        aggregate["count"] += 1
        aggregate["last_ordinal"] = ordinal
        if len(self.details) < self.max_details:
            self.details.append({"ordinal": ordinal, "reason": reason})


class _AliasLimit(Exception):
    """Signal an alias resource limit without retaining an identifier."""


@dataclass(slots=True)
class _Aliases:
    maximum: int
    sinks: dict[tuple[int, str], str] = field(default_factory=_sink_map)
    counters: dict[tuple[int, bytes], str] = field(default_factory=_counter_map)

    def sink(self, pid: int, raw: str) -> str:
        """Return an encounter-order PID-scoped sink alias."""
        key = (pid, raw)
        alias = self.sinks.get(key)
        if alias is not None:
            return alias
        self._reserve()
        alias = f"sink-{len(self.sinks) + 1}"
        self.sinks[key] = alias
        return alias

    def counter(self, pid: int, canonical: bytes) -> str:
        """Return an encounter-order PID-scoped opaque counter alias."""
        key = (pid, canonical)
        alias = self.counters.get(key)
        if alias is not None:
            return alias
        self._reserve()
        alias = f"counter-{len(self.counters) + 1}"
        self.counters[key] = alias
        return alias

    def _reserve(self) -> None:
        if len(self.sinks) + len(self.counters) >= self.maximum:
            raise _AliasLimit


def project_native_media_trace(
    raw_json: bytes,
    *,
    marker_names: tuple[str, ...],
    limits: ProjectionLimits | None = None,
) -> ProjectionResult:
    """Project raw trace JSON into deterministic bounded privacy-safe bytes.

    Args:
        raw_json: Strict UTF-8 Chromium trace JSON bytes.
        marker_names: Exact unique caller-owned marker names. An empty tuple
            deliberately selects no markers.
        limits: Optional limits that may only tighten registered maxima.

    Returns:
        A frozen result. ``safe_json`` is ``None`` for framing or resource
        failures; metadata contains only fixed safe codes and aggregate facts.

    Raises:
        ValueError: Marker configuration is invalid or limits are invalid.

    Example:
        ``result = project_native_media_trace(raw, marker_names=("start", "end"))``
    """
    selected_limits = limits or ProjectionLimits()
    _validate_marker_names(marker_names)
    input_digest = hashlib.sha256(raw_json).hexdigest()
    if len(raw_json) > selected_limits.max_input_bytes:
        return _unavailable("input_limit", raw_json, selected_limits, input_digest)

    parsed, failure = _parse(raw_json)
    if failure is not None:
        return _unavailable(failure, raw_json, selected_limits, input_digest)
    if not isinstance(parsed, dict):
        return _unavailable("invalid_root", raw_json, selected_limits, input_digest)
    root = cast("dict[str, object]", parsed)
    raw_events = root.get("traceEvents")
    if not isinstance(raw_events, list):
        return _unavailable(
            "invalid_trace_events", raw_json, selected_limits, input_digest
        )
    events = cast("list[object]", raw_events)
    if len(events) > selected_limits.max_events:
        return _unavailable("event_limit", raw_json, selected_limits, input_digest)

    counts = _Counts(input_count=len(events))
    omissions = _Omissions(selected_limits.max_omission_details)
    aliases = _Aliases(selected_limits.max_aliases)
    records: list[dict[str, object]] = []
    markers = set(marker_names)
    try:
        for ordinal, raw_event in enumerate(events):
            event = _event(raw_event)
            if event is None:
                counts.omitted += 1
                omissions.add(ordinal, "malformed_event")
                continue
            name = event.get("name")
            if isinstance(name, str) and name in markers:
                record = _project_marker(event, ordinal, counts)
                records.append(record)
                if record["status"] == "marker":
                    counts.markers += 1
                else:
                    counts.holes += 1
                continue
            if name == _FIFO_FULL:
                records.append(_hole(event, ordinal, "unobserved_schema", name))
                counts.holes += 1
                continue
            if isinstance(name, str) and name in _KNOWN:
                record = _project_known(event, ordinal, name, aliases, selected_limits)
                records.append(record)
                if record["status"] == "valid":
                    counts.valid += 1
                else:
                    counts.holes += 1
                continue
            counts.omitted += 1
            omissions.add(ordinal, "unknown_event")
    except _AliasLimit:
        return _unavailable(
            "alias_limit",
            raw_json,
            selected_limits,
            input_digest,
            input_count=len(events),
        )

    payload: dict[str, object] = {
        "schema": _POLICY,
        "records": records,
        "omissions": {
            "details": omissions.details,
            "aggregates": omissions.aggregates,
        },
    }
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    if len(encoded) > selected_limits.max_output_bytes:
        return _unavailable(
            "output_limit",
            raw_json,
            selected_limits,
            input_digest,
            input_count=len(events),
        )
    metadata = ProjectionMetadata(
        policy_version=_POLICY,
        limits=selected_limits,
        input_sha256=input_digest,
        output_sha256=hashlib.sha256(encoded).hexdigest(),
        input_bytes=len(raw_json),
        output_bytes=len(encoded),
        input_count=counts.input_count,
        valid_count=counts.valid,
        marker_count=counts.markers,
        schema_hole_count=counts.holes,
        omitted_count=counts.omitted,
        sink_alias_count=len(aliases.sinks),
        counter_alias_count=len(aliases.counters),
        root_extra_count=max(0, len(root) - 1),
        marker_args_omitted_count=counts.marker_args_omitted,
        failure_category=None,
        failure_message=None,
    )
    return ProjectionResult(safe_json=encoded, metadata=metadata)


def _validate_marker_names(marker_names: object) -> None:
    """Validate exact caller-owned marker configuration."""
    raw_names = marker_names
    items = (
        cast("tuple[object, ...]", raw_names) if isinstance(raw_names, tuple) else ()
    )
    valid = isinstance(raw_names, tuple) and len(items) <= 32
    string_items = all(isinstance(name, str) for name in items)
    valid = valid and string_items
    if string_items:
        valid = valid and len(set(cast("tuple[str, ...]", items))) == len(items)
    for name in items:
        valid = valid and (
            isinstance(name, str)
            and 1 <= len(name) <= 128
            and name.isascii()
            and name not in _NATIVE_NAMES
            and not name.startswith(_PREFIX)
        )
    if not valid:
        raise ValueError("marker_names contains an invalid marker")


def _parse(raw_json: bytes) -> tuple[object | None, str | None]:
    """Strictly decode JSON, rejecting duplicate keys and nonfinite constants."""
    try:
        text = raw_json.decode("utf-8")
    except UnicodeDecodeError:
        return None, "invalid_utf8"

    def pairs(items: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, value in items:
            if key in result:
                raise _DuplicateKey
            result[key] = value
        return result

    def constant(_value: str) -> object:
        raise ValueError

    try:
        parsed: object = json.loads(
            text,
            object_pairs_hook=pairs,
            parse_constant=constant,
        )
    except _DuplicateKey:
        return None, "duplicate_key"
    except (json.JSONDecodeError, ValueError, RecursionError):
        return None, "invalid_json"
    return parsed, None


def _event(value: object) -> Event | None:
    """Return a string-keyed event mapping."""
    if not isinstance(value, dict):
        return None
    raw = cast("dict[object, object]", value)
    if not all(isinstance(key, str) for key in raw):
        return None
    return cast("Event", raw)


def _project_marker(event: Event, ordinal: int, counts: _Counts) -> dict[str, object]:
    """Project an exact caller-owned marker or a safe marker schema hole."""
    name = cast("str", event["name"])
    allowed = {"pid", "tid", "ts", "tts", "ph", "cat", "name", "args", "s"}
    reason = _top_reason(event, allowed, {"pid", "tid", "ts", "ph", "cat", "name"})
    if reason is None and event.get("cat") != _MARKER_CAT:
        reason = "invalid_category"
    phase = event.get("ph")
    if reason is None and phase not in {"R", "I", "i"}:
        reason = "invalid_phase"
    if reason is None and phase in {"I", "i"} and event.get("s") not in {"g", "p", "t"}:
        reason = "invalid_scope"
    if reason is None and phase == "R" and "s" in event:
        reason = "unexpected_key"
    if "args" in event:
        counts.marker_args_omitted += 1
        if reason is None and not isinstance(event.get("args"), dict):
            reason = "invalid_type"
    if reason is not None:
        return _hole(event, ordinal, reason, name)
    record = _safe_structural(event, ordinal, "marker", name)
    if phase in {"I", "i"}:
        record["scope"] = event["s"]
    return record


def _project_known(
    event: Event,
    ordinal: int,
    name: str,
    aliases: _Aliases,
    limits: ProjectionLimits,
) -> dict[str, object]:
    """Project one exact known native schema or a safe schema hole."""
    if name == _COUNTER:
        reason = _top_reason(event, _COUNTER_KEYS, _COUNTER_KEYS - _THREAD_TIME)
        if reason is None and event.get("cat") != _CAT:
            reason = "invalid_category"
        if reason is None and event.get("ph") != "C":
            reason = "invalid_phase"
        args = _args(event)
        if reason is None:
            reason = _args_reason(args, {"value"}, {"value"})
        if reason is None and not _nonnegative_int(
            cast("dict[str, object]", args)["value"]
        ):
            reason = "invalid_argument"
        canonical: bytes | None = None
        if reason is None:
            canonical = _canonical_id2(event.get("id2"), limits)
            if canonical is None:
                reason = "identifier_bound"
        if reason is not None:
            return _hole(event, ordinal, reason, name)
        pid = cast("int", event["pid"])
        record = _safe_structural(event, ordinal, "valid", name)
        record["args"] = {"value": cast("dict[str, object]", args)["value"]}
        record["counter"] = aliases.counter(pid, cast("bytes", canonical))
        return record

    if name == _UNDERRUN:
        reason = _top_reason(event, _INSTANT_KEYS, _INSTANT_KEYS - _THREAD_TIME)
        if reason is None and event.get("cat") != _CAT:
            reason = "invalid_category"
        if reason is None and event.get("ph") not in {"I", "i"}:
            reason = "invalid_phase"
        if reason is None and event.get("s") not in {"g", "p", "t"}:
            reason = "invalid_scope"
        args = _args(event)
        if reason is None:
            reason = _args_reason(args, {"frames missing"}, {"frames missing"})
        if reason is None and not _nonnegative_int(
            cast("dict[str, object]", args)["frames missing"]
        ):
            reason = "invalid_argument"
        if reason is not None:
            return _hole(event, ordinal, reason, name)
        record = _safe_structural(event, ordinal, "valid", name)
        record["scope"] = event["s"]
        record["args"] = {
            "frames missing": cast("dict[str, object]", args)["frames missing"]
        }
        return record

    reason = _top_reason(event, _COMPLETE_KEYS, _COMPLETE_KEYS - _THREAD_TIME)
    if reason is None and event.get("cat") != _CAT:
        reason = "invalid_category"
    if reason is None and event.get("ph") != "X":
        reason = "invalid_phase"
    args = _args(event)
    expected, required = _complete_args(name)
    if reason is None:
        reason = _args_reason(args, expected, required)
    if reason is None:
        reason = _validate_complete_args(name, cast("dict[str, object]", args))
    if reason is not None:
        return _hole(event, ordinal, reason, name)
    safe_args = _safe_complete_args(name, cast("dict[str, object]", args))
    record = _safe_structural(event, ordinal, "valid", name)
    record["args"] = safe_args
    if name in {_ON_DATA, _PROVIDE}:
        pid = cast("int", event["pid"])
        pointer = cast("str", cast("dict[str, object]", args)["this"])
        record["sink"] = aliases.sink(pid, pointer)
    return record


def _top_reason(event: Event, allowed: set[str], required: set[str]) -> str | None:
    """Validate exact top-level shape and safe structural field types."""
    if event.keys() - allowed:
        return "unexpected_key"
    if required - event.keys():
        return "missing_required"
    if not _safe_int(event.get("pid")) or not _safe_int(event.get("tid")):
        return "invalid_type"
    for key in ("ts", "tts"):
        if key in event and not _safe_number(event.get(key)):
            return "invalid_type"
    for key in ("dur", "tdur"):
        if (key in required or key in event) and not _safe_number(event.get(key)):
            return "invalid_type"
    if not isinstance(event.get("name"), str):
        return "invalid_type"
    if not isinstance(event.get("cat"), str) or not isinstance(event.get("ph"), str):
        return "invalid_type"
    return None


def _args(event: Event) -> dict[str, object] | None:
    value = event.get("args")
    if not isinstance(value, dict):
        return None
    raw = cast("dict[object, object]", value)
    if not all(isinstance(key, str) for key in raw):
        return None
    return cast("dict[str, object]", raw)


def _args_reason(
    args: dict[str, object] | None, allowed: set[str], required: set[str]
) -> str | None:
    if args is None:
        return "invalid_type"
    if args.keys() - allowed:
        return "unexpected_argument"
    if required - args.keys():
        return "missing_required"
    return None


def _complete_args(name: str) -> tuple[set[str], set[str]]:
    if name in {_ON_DATA, _PROVIDE}:
        return {"this", "frames"}, {"this", "frames"}
    if name == _PROVIDE_LOCK:
        return {"delay (frames)"}, {"delay (frames)"}
    if name == _PROVIDE_2:
        return {"delay (frames)", "layover_delay (ms)"}, {
            "delay (frames)",
            "layover_delay (ms)",
        }
    return set(), set()


def _validate_complete_args(name: str, args: dict[str, object]) -> str | None:
    if name in {_ON_DATA, _PROVIDE}:
        pointer = args["this"]
        if not isinstance(pointer, str) or len(pointer) > 128:
            return "invalid_argument"
        if not _nonnegative_int(args["frames"]):
            return "invalid_argument"
    elif name == _PROVIDE_LOCK:
        if not _nonnegative_int(args["delay (frames)"]):
            return "invalid_argument"
    elif name == _PROVIDE_2:
        if not _nonnegative_int(args["delay (frames)"]):
            return "invalid_argument"
        if not _safe_number(args["layover_delay (ms)"]):
            return "invalid_argument"
    return None


def _safe_complete_args(name: str, args: dict[str, object]) -> dict[str, object]:
    if name in {_ON_DATA, _PROVIDE}:
        return {"frames": args["frames"]}
    if name == _PROVIDE_LOCK:
        return {"delay (frames)": args["delay (frames)"]}
    if name == _PROVIDE_2:
        return {
            "delay (frames)": args["delay (frames)"],
            "layover_delay (ms)": args["layover_delay (ms)"],
        }
    return {}


def _hole(event: Event, ordinal: int, reason: str, name: object) -> dict[str, object]:
    """Retain only independently safe structural fields for a known hole."""
    record = _safe_structural(
        event,
        ordinal,
        "schema_hole",
        name if isinstance(name, str) else "known_event",
    )
    record["reason"] = reason
    return record


def _safe_structural(
    event: Event, ordinal: int, status: str, name: str
) -> dict[str, object]:
    record: dict[str, object] = {"ordinal": ordinal, "status": status, "name": name}
    if event.get("cat") in {_CAT, _MARKER_CAT}:
        record["category"] = event["cat"]
    if event.get("ph") in {"X", "C", "I", "i", "R"}:
        record["phase"] = event["ph"]
    for key in ("pid", "tid"):
        if _safe_int(event.get(key)):
            record[key] = event[key]
    for key in ("ts", "tts", "dur", "tdur"):
        if _safe_number(event.get(key)):
            record[key] = event[key]
    if event.get("s") in {"g", "p", "t"}:
        record["scope"] = event["s"]
    return record


def _safe_int(value: object) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, int)
        and 0 <= value <= _SAFE_INTEGER
    )


def _safe_number(value: object) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return 0 <= value <= _SAFE_INTEGER
    if isinstance(value, float):
        return math.isfinite(value) and 0 <= value <= _SAFE_INTEGER
    return False


def _nonnegative_int(value: object) -> bool:
    return _safe_int(value)


def _canonical_id2(value: object, limits: ProjectionLimits) -> bytes | None:
    """Return bounded canonical opaque JSON without interpreting its layout."""
    if not isinstance(value, dict):
        return None
    nodes = 0

    def visit(item: object, depth: int) -> bool:
        nonlocal nodes
        nodes += 1
        if nodes > limits.max_id2_nodes or depth > limits.max_id2_depth:
            return False
        if item is None or isinstance(item, bool):
            return True
        if isinstance(item, int):
            return True
        if isinstance(item, float):
            return math.isfinite(item)
        if isinstance(item, str):
            return len(item) <= limits.max_key_length
        if isinstance(item, list):
            return all(visit(child, depth + 1) for child in cast("list[object]", item))
        if isinstance(item, dict):
            raw = cast("dict[object, object]", item)
            if not all(
                isinstance(key, str) and len(key) <= limits.max_key_length
                for key in raw
            ):
                return False
            return all(visit(child, depth + 1) for child in raw.values())
        return False

    if not visit(cast("object", value), 1):
        return None
    canonical = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return canonical if len(canonical) <= limits.max_canonical_id2_bytes else None


def _unavailable(
    category: str,
    raw_json: bytes,
    limits: ProjectionLimits,
    input_digest: str,
    *,
    input_count: int = 0,
) -> ProjectionResult:
    metadata = ProjectionMetadata(
        policy_version=_POLICY,
        limits=limits,
        input_sha256=input_digest,
        output_sha256=None,
        input_bytes=len(raw_json),
        output_bytes=0,
        input_count=input_count,
        valid_count=0,
        marker_count=0,
        schema_hole_count=0,
        omitted_count=0,
        sink_alias_count=0,
        counter_alias_count=0,
        root_extra_count=0,
        marker_args_omitted_count=0,
        failure_category=category,
        failure_message=category,
    )
    return ProjectionResult(safe_json=None, metadata=metadata)
