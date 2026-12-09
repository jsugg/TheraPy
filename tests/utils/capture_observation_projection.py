"""Pure privacy projection for retained browser capture structure."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import zlib
from collections.abc import Iterator
from dataclasses import dataclass, field
from io import BytesIO
from typing import Final, Protocol, cast

from tests.utils.ac1_release import RELEASE_BOUNDARIES, SCENARIO_ERRORS

_POLICY: Final = "capture-observation-structure-v1"
_INPUT_SCHEMA: Final = "capture-observation-artifact-v1"
_DEFAULTS: Final = {
    "max_compressed_bytes": 8 * 1024 * 1024,
    "max_decoded_bytes": 8 * 1024 * 1024,
    "max_output_bytes": 512 * 1024,
    "max_events": 2_048,
    "max_runs": 32,
    "max_items": 20_000,
    "max_aliases": 4_096,
    "max_depth": 32,
    "max_text_length": 256,
}
_COMPONENTS: Final = {
    "source_audio": "sourceAudio",
    "capture_boundary": "captureBoundary",
    "source_state": "sourceState",
    "app_state": "appState",
}
_CONTEXT_STATES: Final = {"suspended", "running", "closed", "interrupted"}
_PROCESSORS: Final = {"mic-capture", "native-source-monitor"}
_COMMANDS: Final = {"start", "stop"}
_TRACK_KINDS: Final = {"audio", "video"}
_TRACK_STATES: Final = {"live", "ended"}
_CONNECTION_STATES: Final = {"pending", "resolved", "rejected"}
_RELEASE_BOUNDARIES: Final = set(RELEASE_BOUNDARIES)
_SCENARIO_ERRORS: Final = set(SCENARIO_ERRORS)
_ARMS: Final = {"direct", "cold", "pre_attached"}
_START_REPORT_KEYS: Final = {
    "droppedAtStart",
    "firstRecord",
    "startAt",
    "sourceFirstTimestampsUs",
}
_FIRST_RECORD_KEYS: Final = {"timestampUs", "mappedEndUs"}
#: The worker's `SourceTimeline` keeps only its source's first two frame timestamps.
_MAX_SOURCE_FIRST_TIMESTAMPS: Final = 2
_EVENT_KINDS: Final = {
    "observation-open",
    "source-created",
    "worklet-created",
    "node-connect",
    "worklet-command",
    "mic-pointerdown-dispatched",
    "track-enabled-set",
    "worklet-pcm",
    "source-drain-pointerup",
    "mic-pointerup-dispatched",
    "worklet-done",
}


class _LimitsLike(Protocol):
    max_compressed_bytes: int
    max_decoded_bytes: int
    max_output_bytes: int
    max_events: int
    max_runs: int
    max_items: int
    max_aliases: int
    max_depth: int
    max_text_length: int


@dataclass(frozen=True, slots=True)
class CaptureProjectionLimits:
    """Tighten-only resource ceilings for one in-memory projection."""

    max_compressed_bytes: int = _DEFAULTS["max_compressed_bytes"]
    max_decoded_bytes: int = _DEFAULTS["max_decoded_bytes"]
    max_output_bytes: int = _DEFAULTS["max_output_bytes"]
    max_events: int = _DEFAULTS["max_events"]
    max_runs: int = _DEFAULTS["max_runs"]
    max_items: int = _DEFAULTS["max_items"]
    max_aliases: int = _DEFAULTS["max_aliases"]
    max_depth: int = _DEFAULTS["max_depth"]
    max_text_length: int = _DEFAULTS["max_text_length"]

    def __post_init__(self) -> None:
        for name, maximum in _DEFAULTS.items():
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or not 0 < value <= maximum
            ):
                raise ValueError(f"{name} must be a positive tighten-only integer")


@dataclass(frozen=True, slots=True)
class CaptureProjectionMetadata:
    """Immutable bounded accounting for one projection attempt."""

    policy_version: str
    limits: CaptureProjectionLimits
    compressed_sha256: str | None
    compressed_bytes: int
    decoded_bytes: int
    output_sha256: str | None
    output_bytes: int
    event_count: int
    run_count: int
    context_alias_count: int
    node_alias_count: int
    source_alias_count: int
    track_alias_count: int
    run_alias_count: int
    omitted_field_count: int
    unknown_enum_count: int
    failure_category: str | None
    failure_message: str | None


@dataclass(frozen=True, slots=True)
class CaptureProjectionResult:
    """Safe JSON and accounting; projected bytes are deliberately repr-private."""

    safe_json: bytes | None = field(repr=False)
    metadata: CaptureProjectionMetadata


class _DuplicateKey(ValueError):
    pass


class _Nonfinite(ValueError):
    pass


class _ProjectionFailure(ValueError):
    def __init__(self, category: str) -> None:
        super().__init__(category)
        self.category = category


def _alias_map() -> dict[str, str]:
    return {}


@dataclass(slots=True)
class _Counts:
    omitted: int = 0
    unknown_enums: int = 0
    events: int = 0
    runs: int = 0


@dataclass(slots=True)
class _Aliases:
    maximum: int
    text_maximum: int
    contexts: dict[str, str] = field(default_factory=_alias_map)
    nodes: dict[str, str] = field(default_factory=_alias_map)
    sources: dict[str, str] = field(default_factory=_alias_map)
    tracks: dict[str, str] = field(default_factory=_alias_map)
    runs: dict[str, str] = field(default_factory=_alias_map)

    def get(self, category: str, value: object) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str):
            raise _ProjectionFailure("invalid_schema")
        if len(value) > self.text_maximum:
            raise _ProjectionFailure("text_limit")
        mapping = cast("dict[str, str]", getattr(self, category))
        found = mapping.get(value)
        if found is not None:
            return found
        if self.total() >= self.maximum:
            raise _ProjectionFailure("alias_limit")
        prefix = {
            "contexts": "ctx",
            "nodes": "node",
            "sources": "source",
            "tracks": "track",
            "runs": "run",
        }[category]
        alias = f"{prefix}-{len(mapping) + 1}"
        mapping[value] = alias
        return alias

    def total(self) -> int:
        return sum(
            len(mapping)
            for mapping in (
                self.contexts,
                self.nodes,
                self.sources,
                self.tracks,
                self.runs,
            )
        )


def project_capture_observation(
    compressed: bytes,
    *,
    expected_sha256: str,
    limits: _LimitsLike | None = None,
) -> CaptureProjectionResult:
    """Project retained browser observations into deterministic structural JSON.

    Args:
        compressed: Deterministic gzip browser-observation envelope bytes.
        expected_sha256: Lowercase SHA-256 of the entire compressed input.
        limits: Optional tighten-only resource limits.

    Returns:
        Frozen safe JSON and bounded metadata. Input failures return unavailable
        results with fixed categories; caller configuration errors raise.

    Raises:
        ValueError: Input is not bytes, or the expected digest or limits are invalid.

    Example:
        ``result = project_capture_observation(data, expected_sha256=digest)``
    """
    selected = _limits(limits)
    input_bytes, input_digest = _validate_inputs(compressed, expected_sha256)
    if len(input_bytes) > selected.max_compressed_bytes:
        return _unavailable("compressed_limit", selected, None, len(input_bytes), 0)
    digest = hashlib.sha256(input_bytes).hexdigest()
    if digest != input_digest:
        return _unavailable("hash_mismatch", selected, digest, len(input_bytes), 0)

    try:
        with gzip.GzipFile(fileobj=BytesIO(input_bytes), mode="rb") as stream:
            decoded = stream.read(selected.max_decoded_bytes + 1)
    except (OSError, EOFError, gzip.BadGzipFile, zlib.error):
        return _unavailable("invalid_gzip", selected, digest, len(input_bytes), 0)
    if len(decoded) > selected.max_decoded_bytes:
        return _unavailable(
            "decoded_limit", selected, digest, len(input_bytes), len(decoded)
        )
    try:
        text = decoded.decode("utf-8")
    except UnicodeDecodeError:
        return _unavailable(
            "invalid_utf8", selected, digest, len(input_bytes), len(decoded)
        )
    if _json_depth(text, selected.max_depth) is None:
        return _unavailable(
            "depth_limit", selected, digest, len(input_bytes), len(decoded)
        )
    try:
        parsed: object = json.loads(
            text,
            object_pairs_hook=_pairs,
            parse_constant=_nonfinite,
        )
    except _DuplicateKey:
        return _unavailable(
            "duplicate_key", selected, digest, len(input_bytes), len(decoded)
        )
    except _Nonfinite:
        return _unavailable(
            "nonfinite", selected, digest, len(input_bytes), len(decoded)
        )
    except (json.JSONDecodeError, RecursionError, ValueError):
        return _unavailable(
            "invalid_json", selected, digest, len(input_bytes), len(decoded)
        )
    if not isinstance(parsed, dict):
        return _unavailable(
            "invalid_root", selected, digest, len(input_bytes), len(decoded)
        )
    raw_root = cast("dict[object, object]", parsed)
    root = _mapping(raw_root)
    if root.get("schema") != _INPUT_SCHEMA:
        return _unavailable(
            "invalid_schema", selected, digest, len(input_bytes), len(decoded)
        )
    if _item_count(root, selected.max_items) is None:
        return _unavailable(
            "item_limit", selected, digest, len(input_bytes), len(decoded)
        )

    counts = _Counts()
    aliases = _Aliases(selected.max_aliases, selected.max_text_length)
    try:
        output = _project_root(root, selected, counts, aliases)
        encoded = json.dumps(
            output, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
    except _ProjectionFailure as error:
        return _unavailable(
            error.category,
            selected,
            digest,
            len(input_bytes),
            len(decoded),
            counts=counts,
            aliases=aliases,
        )
    if len(encoded) > selected.max_output_bytes:
        return _unavailable(
            "output_limit",
            selected,
            digest,
            len(input_bytes),
            len(decoded),
            counts=counts,
            aliases=aliases,
        )
    metadata = _metadata(
        selected,
        digest,
        len(input_bytes),
        len(decoded),
        counts,
        aliases,
        output_sha256=hashlib.sha256(encoded).hexdigest(),
        output_bytes=len(encoded),
        failure=None,
    )
    return CaptureProjectionResult(safe_json=encoded, metadata=metadata)


def _validate_inputs(compressed: object, expected_sha256: object) -> tuple[bytes, str]:
    """Validate runtime caller types while preserving the public typed contract."""
    if (
        not isinstance(expected_sha256, str)
        or len(expected_sha256) != 64
        or any(character not in "0123456789abcdef" for character in expected_sha256)
    ):
        raise ValueError("expected_sha256 must be 64 lowercase hex characters")
    if not isinstance(compressed, bytes):
        raise ValueError("compressed must be bytes")
    return compressed, expected_sha256


def _limits(limits: _LimitsLike | None) -> CaptureProjectionLimits:
    if limits is None:
        return CaptureProjectionLimits()
    if isinstance(limits, CaptureProjectionLimits):
        return limits
    return CaptureProjectionLimits(
        max_compressed_bytes=limits.max_compressed_bytes,
        max_decoded_bytes=limits.max_decoded_bytes,
        max_output_bytes=limits.max_output_bytes,
        max_events=limits.max_events,
        max_runs=limits.max_runs,
        max_items=limits.max_items,
        max_aliases=limits.max_aliases,
        max_depth=limits.max_depth,
        max_text_length=limits.max_text_length,
    )


def _pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise _DuplicateKey
        result[key] = value
    return result


def _nonfinite(_value: str) -> object:
    raise _Nonfinite


def _json_depth(text: str, maximum: int) -> int | None:
    depth = 0
    highest = 0
    quoted = False
    escaped = False
    for character in text:
        if quoted:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == '"':
                quoted = False
            continue
        if character == '"':
            quoted = True
        elif character in "[{":
            depth += 1
            highest = max(highest, depth)
            if highest > maximum:
                return None
        elif character in "]}":
            depth -= 1
            if depth < 0:
                return 0
    return highest


def _item_count(root: dict[str, object], maximum: int) -> int | None:
    count = 1
    stack: list[Iterator[object]] = [iter(root.values())]
    while stack:
        try:
            value = next(stack[-1])
        except StopIteration:
            stack.pop()
            continue
        if isinstance(value, dict):
            raw = cast("dict[object, object]", value)
            count += 1
            if count > maximum:
                return None
            stack.append(iter(raw.values()))
        elif isinstance(value, list):
            raw_list = cast("list[object]", value)
            count += 1
            if count > maximum:
                return None
            stack.append(iter(raw_list))
    return count


def _project_root(
    root: dict[str, object],
    limits: CaptureProjectionLimits,
    counts: _Counts,
    aliases: _Aliases,
) -> dict[str, object]:
    components = _mapping(root.get("components"))
    if set(components) != set(_COMPONENTS):
        raise _ProjectionFailure("invalid_schema")
    summaries: dict[str, object] = {}
    values: dict[str, object | None] = {}
    for raw_name, safe_name in _COMPONENTS.items():
        raw_component = components[raw_name]
        component = _mapping(raw_component)
        if set(component) != {
            "status",
            "reason",
            "omittedUnsafeFields",
            "value",
        }:
            raise _ProjectionFailure("invalid_schema")
        status = component.get("status")
        if not isinstance(status, str) or status not in {"available", "unavailable"}:
            raise _ProjectionFailure("invalid_schema")
        reason_value = component.get("reason")
        value = component.get("value")
        if status == "available":
            if reason_value is not None or value is None:
                raise _ProjectionFailure("invalid_schema")
            if raw_name in {"capture_boundary", "source_state"} and not isinstance(
                value, dict
            ):
                raise _ProjectionFailure("invalid_schema")
            reason = None
        else:
            if (
                not isinstance(reason_value, str)
                or reason_value not in {"missing", "invalid_schema", "component_limit"}
                or value is not None
            ):
                raise _ProjectionFailure("invalid_schema")
            reason = reason_value
        omitted = _integer(component.get("omittedUnsafeFields"), nullable=False)
        assert omitted is not None
        summaries[safe_name] = {
            "status": status,
            "reason": reason,
            "omittedUnsafeFields": omitted,
        }
        counts.omitted += omitted
        values[raw_name] = value if status == "available" else None
    # These components are deliberately represented only by status accounting.
    if values["source_audio"] is not None:
        counts.omitted += 1
    if values["app_state"] is not None:
        counts.omitted += 1
    boundary = _project_boundary(values["capture_boundary"], limits, counts, aliases)
    source = _project_source(values["source_state"], limits, counts)
    for key in root:
        if key not in {"schema", "failure_stages", "components"}:
            counts.omitted += 1
    return {
        "schema": _POLICY,
        "clockDomain": "browser-performance-now",
        "nativeClockAlignment": "unavailable",
        "components": summaries,
        "captureBoundary": boundary,
        "sourceState": source,
        "omissions": {
            "omittedFieldCount": counts.omitted,
            "unknownEnumCount": counts.unknown_enums,
        },
    }


def _project_boundary(
    value: object | None,
    limits: CaptureProjectionLimits,
    counts: _Counts,
    aliases: _Aliases,
) -> object | None:
    if value is None:
        return None
    boundary = _mapping(value)
    events = _list(boundary.get("events"))
    runs = _list(boundary.get("runs"))
    if len(events) > limits.max_events:
        raise _ProjectionFailure("event_limit")
    if len(runs) > limits.max_runs:
        raise _ProjectionFailure("run_limit")
    contexts = _project_contexts(boundary.get("contexts"), limits, counts, aliases)
    nodes = _project_nodes(boundary.get("nodes"), limits, counts, aliases)
    sources = _project_sources(boundary.get("sources"), counts, aliases)
    tracks = _project_tracks(boundary.get("tracks"), limits, counts, aliases)
    projected_runs = _project_runs(runs, counts, aliases)
    projected_events = [
        projected
        for raw in events
        if (projected := _project_event(raw, limits, counts, aliases)) is not None
    ]
    counts.events = len(projected_events)
    counts.runs = len(projected_runs)
    if boundary.get("errors") is not None:
        counts.omitted += 1
    known = {
        "observationOpenedAt",
        "pointerReleaseOrdinal",
        "events",
        "errors",
        "overflow",
        "contexts",
        "nodes",
        "sources",
        "tracks",
        "runs",
    }
    counts.omitted += sum(key not in known for key in boundary)
    return {
        "observationOpenedAt": _integer(
            boundary.get("observationOpenedAt"), nullable=True
        ),
        "pointerReleaseOrdinal": _integer(
            boundary.get("pointerReleaseOrdinal"), nullable=True
        ),
        "overflow": _counts(
            boundary.get("overflow"),
            {
                "events",
                "runs",
                "pcmMessages",
                "pcmSamples",
                "errors",
                "errorObservationFailures",
            },
            counts,
        ),
        "events": projected_events,
        "contexts": contexts,
        "nodes": nodes,
        "sources": sources,
        "tracks": tracks,
        "runs": projected_runs,
    }


def _project_contexts(
    value: object,
    limits: CaptureProjectionLimits,
    counts: _Counts,
    aliases: _Aliases,
) -> list[dict[str, object]]:
    result: list[dict[str, object]] = []
    for raw in _list(value):
        item = _mapping(raw)
        result.append(
            {
                "context": aliases.get("contexts", item.get("id")),
                "sampleRate": _integer(item.get("sampleRate"), nullable=False),
                "initialState": _enum(
                    item.get("initialState"), _CONTEXT_STATES, limits, counts
                ),
                "createdAt": _integer(item.get("createdAt"), nullable=False),
                "finalState": _nullable_enum(
                    item.get("finalState"), _CONTEXT_STATES, limits, counts
                ),
                "finalCurrentTime": _number(
                    item.get("finalCurrentTime"), nullable=True
                ),
            }
        )
    return result


def _project_nodes(
    value: object,
    limits: CaptureProjectionLimits,
    counts: _Counts,
    aliases: _Aliases,
) -> list[dict[str, object]]:
    result: list[dict[str, object]] = []
    for raw in _list(value):
        item = _mapping(raw)
        commands: list[dict[str, object]] = []
        for raw_command in _list(item.get("commands")):
            command = _mapping(raw_command)
            commands.append(
                {
                    "ordinal": _integer(command.get("ordinal"), nullable=False),
                    "command": _enum(command.get("command"), _COMMANDS, limits, counts),
                }
            )
        result.append(
            {
                "node": aliases.get("nodes", item.get("id")),
                "processor": _enum(item.get("processor"), _PROCESSORS, limits, counts),
                "context": aliases.get("contexts", item.get("contextId")),
                "commands": commands,
                "activeRun": aliases.get("runs", item.get("activeRunId")),
            }
        )
    return result


def _project_sources(
    value: object, counts: _Counts, aliases: _Aliases
) -> list[dict[str, object]]:
    result: list[dict[str, object]] = []
    for raw in _list(value):
        item = _mapping(raw)
        connects: list[dict[str, object]] = []
        for raw_connect in _list(item.get("connects")):
            connect = _mapping(raw_connect)
            connects.append(
                {
                    "ordinal": _integer(connect.get("ordinal"), nullable=False),
                    "targetNode": aliases.get("nodes", connect.get("targetNodeId")),
                }
            )
        result.append(
            {
                "source": aliases.get("sources", item.get("id")),
                "context": aliases.get("contexts", item.get("contextId")),
                "tracks": [
                    aliases.get("tracks", track)
                    for track in _list(item.get("trackIds"))
                ],
                "connects": connects,
            }
        )
    return result


def _project_tracks(
    value: object,
    limits: CaptureProjectionLimits,
    counts: _Counts,
    aliases: _Aliases,
) -> list[dict[str, object]]:
    result: list[dict[str, object]] = []
    for raw in _list(value):
        item = _mapping(raw)
        transitions: list[dict[str, object]] = []
        for raw_transition in _list(item.get("transitions")):
            transition = _mapping(raw_transition)
            transitions.append(
                {
                    "ordinal": _integer(transition.get("ordinal"), nullable=False),
                    "before": _boolean(transition.get("before"), nullable=False),
                    "requested": _boolean(transition.get("requested"), nullable=False),
                    "after": _boolean(transition.get("after"), nullable=False),
                }
            )
        result.append(
            {
                "track": aliases.get("tracks", item.get("id")),
                "kind": _enum(item.get("kind"), _TRACK_KINDS, limits, counts),
                "readyState": _enum(
                    item.get("readyState"), _TRACK_STATES, limits, counts
                ),
                "initialEnabled": _boolean(item.get("initialEnabled"), nullable=False),
                "transitions": transitions,
                "finalEnabled": _boolean(item.get("finalEnabled"), nullable=True),
                "finalReadyState": _nullable_enum(
                    item.get("finalReadyState"), _TRACK_STATES, limits, counts
                ),
            }
        )
    return result


def _project_runs(
    runs: list[object], counts: _Counts, aliases: _Aliases
) -> list[dict[str, object]]:
    result: list[dict[str, object]] = []
    for raw in runs:
        item = _mapping(raw)
        if "pcm" in item:
            counts.omitted += 1
        if "chunks" in item:
            counts.omitted += 1
        result.append(
            {
                "run": aliases.get("runs", item.get("id")),
                "node": aliases.get("nodes", item.get("nodeId")),
                "context": aliases.get("contexts", item.get("contextId")),
                "sources": [
                    aliases.get("sources", source)
                    for source in _list(item.get("sourceIds"))
                ],
                "sourcesAtStart": [
                    aliases.get("sources", source)
                    for source in _list(item.get("sourceIdsAtStart"))
                ],
                "tracks": [
                    aliases.get("tracks", track)
                    for track in _list(item.get("trackIds"))
                ],
                "startOrdinal": _integer(item.get("startOrdinal"), nullable=False),
                "stopOrdinal": _integer(item.get("stopOrdinal"), nullable=True),
                "doneOrdinal": _integer(item.get("doneOrdinal"), nullable=True),
                "done": _boolean(item.get("done"), nullable=False),
                "supersededAt": _integer(item.get("supersededAt"), nullable=True),
                "pcmMessages": _integer(item.get("pcmMessages"), nullable=False),
                "samples": _integer(item.get("samples"), nullable=False),
                "lastPcmOrdinal": _integer(item.get("lastPcmOrdinal"), nullable=True),
                "startReport": _project_start_report(item.get("startReport"), counts),
            }
        )
    return result


def _project_start_report(value: object, counts: _Counts) -> dict[str, object] | None:
    if value is None:
        return None
    report = _mapping(value)
    counts.omitted += sum(key not in _START_REPORT_KEYS for key in report)
    first_value = report.get("firstRecord")
    first: dict[str, object] | None = None
    if first_value is not None:
        raw_first = _mapping(first_value)
        counts.omitted += sum(key not in _FIRST_RECORD_KEYS for key in raw_first)
        first = {
            "timestampUs": _integer(raw_first.get("timestampUs"), nullable=False),
            "mappedEndUs": _number(raw_first.get("mappedEndUs"), nullable=False),
        }
    timestamps_value = report.get("sourceFirstTimestampsUs")
    timestamps: list[int | None] | None = None
    if timestamps_value is not None:
        raw_timestamps = _list(timestamps_value)
        if len(raw_timestamps) > _MAX_SOURCE_FIRST_TIMESTAMPS:
            raise _ProjectionFailure("invalid_schema")
        timestamps = [_integer(item, nullable=False) for item in raw_timestamps]
    return {
        "droppedAtStart": _integer(report.get("droppedAtStart"), nullable=True),
        "firstRecord": first,
        "startAt": _number(report.get("startAt"), nullable=True),
        "sourceFirstTimestampsUs": timestamps,
    }


def _project_event(
    value: object,
    limits: CaptureProjectionLimits,
    counts: _Counts,
    aliases: _Aliases,
) -> dict[str, object] | None:
    event = _mapping(value)
    kind = event.get("kind")
    if not isinstance(kind, str):
        raise _ProjectionFailure("invalid_schema")
    if kind not in _EVENT_KINDS:
        counts.omitted += 1
        return None
    result: dict[str, object] = {
        "ordinal": _integer(event.get("ordinal"), nullable=False),
        "kind": kind,
        "performanceNow": _number(event.get("performanceNow"), nullable=False),
        "context": aliases.get("contexts", event.get("contextId")),
        "contextState": _nullable_enum(
            event.get("contextState"), _CONTEXT_STATES, limits, counts
        ),
        "contextCurrentTime": _number(event.get("contextCurrentTime"), nullable=True),
    }
    if kind == "observation-open":
        result["arm"] = _enum(event.get("arm"), _ARMS, limits, counts)
    elif kind == "source-created":
        result["source"] = aliases.get("sources", event.get("sourceId"))
        result["tracks"] = [
            aliases.get("tracks", item) for item in _list(event.get("trackIds"))
        ]
        construction_ms = _number(event.get("constructionMs"), nullable=True)
        if construction_ms is not None and construction_ms < 0:
            raise _ProjectionFailure("invalid_schema")
        result["constructionMs"] = construction_ms
    elif kind == "worklet-created":
        result["node"] = aliases.get("nodes", event.get("nodeId"))
        result["processor"] = _enum(event.get("processor"), _PROCESSORS, limits, counts)
    elif kind == "node-connect":
        result["source"] = aliases.get("sources", event.get("sourceId"))
        result["sourceNode"] = aliases.get("nodes", event.get("sourceNodeId"))
        result["targetNode"] = aliases.get("nodes", event.get("targetNodeId"))
    elif kind == "worklet-command":
        result["node"] = aliases.get("nodes", event.get("nodeId"))
        result["command"] = _enum(event.get("command"), _COMMANDS, limits, counts)
    elif kind == "mic-pointerdown-dispatched":
        result["pointerId"] = _integer(event.get("pointerId"), nullable=False)
        result["micTarget"] = _fixed_text(event.get("micTarget"), "mic", limits, counts)
    elif kind == "track-enabled-set":
        result["track"] = aliases.get("tracks", event.get("trackId"))
        for key in ("before", "requested", "after"):
            result[key] = _boolean(event.get(key), nullable=False)
    elif kind == "worklet-pcm":
        result["node"] = aliases.get("nodes", event.get("nodeId"))
        result["run"] = aliases.get("runs", event.get("runId"))
        result["samples"] = _integer(event.get("samples"), nullable=False)
    elif kind == "source-drain-pointerup":
        result["sourceTarget"] = _fixed_text(
            event.get("sourceTarget"), "BUTTON", limits, counts
        )
        result["micTarget"] = _fixed_text(event.get("micTarget"), "mic", limits, counts)
        result["pointerId"] = _integer(event.get("pointerId"), nullable=False)
    elif kind == "mic-pointerup-dispatched":
        result["pointerId"] = _integer(event.get("pointerId"), nullable=False)
        result["linkedFromOrdinal"] = _integer(
            event.get("linkedFromOrdinal"), nullable=False
        )
    elif kind == "worklet-done":
        result["node"] = aliases.get("nodes", event.get("nodeId"))
        result["run"] = aliases.get("runs", event.get("runId"))
    return result


def _project_source(
    value: object | None, limits: CaptureProjectionLimits, counts: _Counts
) -> object | None:
    if value is None:
        return None
    source = _mapping(value)
    preparation = _mapping(source.get("preparation"))
    scenario = _mapping(source.get("scenario"))
    monitor = _mapping(source.get("monitor"))
    capture = _mapping(source.get("capture"))
    overflow = _mapping(source.get("overflow"))
    if preparation.get("result") is not None:
        counts.omitted += 1
    if preparation.get("error") is not None:
        counts.omitted += 1
    connection_value = source.get("connection")
    connection: object | None
    if connection_value is None:
        connection = None
    else:
        raw_connection = _mapping(connection_value)
        if raw_connection.get("error") is not None:
            counts.omitted += 1
        if raw_connection.get("failure") is not None:
            counts.omitted += 1
        connection = {
            "state": _enum(
                raw_connection.get("state"), _CONNECTION_STATES, limits, counts
            ),
            "errorCode": None,
        }
    observer = _mapping(source.get("rtcObserver"))
    peers = _list(observer.get("peers"))
    channels = _list(observer.get("channels"))
    relay_count = 0
    for raw_peer in peers:
        peer = _mapping(raw_peer)
        if peer.get("iceTransportPolicy") == "relay":
            relay_count += 1
        counts.omitted += sum(key != "iceTransportPolicy" for key in peer)
    open_count = 0
    for raw_channel in channels:
        channel = _mapping(raw_channel)
        if channel.get("opened") is True:
            open_count += 1
        counts.omitted += sum(key not in {"ordered", "opened"} for key in channel)
    harness = _mapping(source.get("rtcHarness"))
    scenario_error = scenario.get("error")
    return {
        "preparation": {
            "done": _boolean(preparation.get("done"), nullable=False),
            "errorCode": None
            if preparation.get("error") is None
            else "source_prepare_failed",
        },
        "scenario": {
            "started": _boolean(scenario.get("started"), nullable=False),
            "sourceAStarted": _boolean(scenario.get("sourceAStarted"), nullable=False),
            "sourceBScheduled": _boolean(
                scenario.get("sourceBScheduled"), nullable=False
            ),
            "sourceBEnded": _boolean(scenario.get("sourceBEnded"), nullable=False),
            "pointerReleased": _boolean(
                scenario.get("pointerReleased"), nullable=False
            ),
            "releaseBoundary": _nullable_enum(
                scenario.get("releaseBoundary"), _RELEASE_BOUNDARIES, limits, counts
            ),
            "monitorSamplesAtRelease": _integer(
                scenario.get("monitorSamplesAtRelease"), nullable=True
            ),
            "errorCode": _nullable_enum(
                scenario_error, _SCENARIO_ERRORS, limits, counts
            ),
        },
        "monitor": {
            "chunkCount": _integer(monitor.get("chunks"), nullable=False),
            "sampleCount": _integer(monitor.get("samples"), nullable=False),
            "anchorAt": _integer(monitor.get("anchorAt"), nullable=True),
            "fullMatchAt": _integer(monitor.get("fullMatchAt"), nullable=True),
            "fullMatchCompletedAt": _integer(
                monitor.get("fullMatchCompletedAt"), nullable=True
            ),
            "tailQuietSamples": _integer(
                monitor.get("tailQuietSamples"), nullable=False
            ),
            "drainComplete": _boolean(monitor.get("drainComplete"), nullable=False),
            "gapSamples": _integer(monitor.get("gapSamples"), nullable=False),
            "silenceWitnessed": _boolean(
                monitor.get("silenceWitnessed"), nullable=False
            ),
            "preStartQuietSamples": _integer(
                monitor.get("preStartQuietSamples"), nullable=False
            ),
            "inserts": [
                _monitor_insert(item) for item in _list(monitor.get("inserts"))
            ],
        },
        "capture": {
            "mediaRequestCount": _integer(capture.get("mediaRequests"), nullable=False),
            "mediaResolvedCount": _integer(
                capture.get("mediaResolved"), nullable=False
            ),
            "liveAudioTrackCount": _integer(
                capture.get("liveAudioTracks"), nullable=False
            ),
            "trackReadyState": _nullable_enum(
                capture.get("trackReadyState"), _TRACK_STATES, limits, counts
            ),
            "trackEnabled": _boolean(capture.get("trackEnabled"), nullable=True),
            "contextStates": [
                _nullable_enum(item, _CONTEXT_STATES, limits, counts)
                for item in _list(capture.get("contextStates"))
            ],
        },
        "overflow": _counts(
            overflow,
            {"monitorMessages", "monitorSamples", "errors", "peers", "channels"},
            counts,
        ),
        "sourceReleasePointerUps": _integer(
            source.get("sourceReleasePointerUps"), nullable=False
        ),
        "sourceStartFrame": _integer(source.get("sourceStartFrame"), nullable=True),
        "connection": connection,
        "rtc": {
            "peerCount": len(peers),
            "channelCount": len(channels),
            "relayPolicyCount": relay_count,
            "openChannelCount": open_count,
            "harnessPeerCount": _integer(harness.get("peerCount"), nullable=True),
            "harnessChannelCount": _integer(harness.get("channelCount"), nullable=True),
        },
    }


def _mapping(value: object) -> dict[str, object]:
    if not isinstance(value, dict):
        raise _ProjectionFailure("invalid_schema")
    raw = cast("dict[object, object]", value)
    if not all(isinstance(key, str) for key in raw):
        raise _ProjectionFailure("invalid_schema")
    return cast("dict[str, object]", raw)


def _monitor_insert(value: object) -> dict[str, int]:
    insert = _mapping(value)
    buffers = _integer(insert.get("buffers"), nullable=False)
    at = _integer(insert.get("at"), nullable=False)
    assert buffers is not None
    assert at is not None
    if buffers not in (1, 2):
        raise _ProjectionFailure("invalid_schema")
    return {"buffers": buffers, "at": at}


def _list(value: object) -> list[object]:
    if not isinstance(value, list):
        raise _ProjectionFailure("invalid_schema")
    return cast("list[object]", value)


def _integer(value: object, *, nullable: bool) -> int | None:
    if value is None and nullable:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise _ProjectionFailure("invalid_schema")
    return value


def _number(value: object, *, nullable: bool) -> int | float | None:
    if value is None and nullable:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _ProjectionFailure("invalid_schema")
    try:
        finite = math.isfinite(value)
    except OverflowError as error:
        raise _ProjectionFailure("invalid_schema") from error
    if not finite:
        raise _ProjectionFailure("invalid_schema")
    return value


def _boolean(value: object, *, nullable: bool) -> bool | None:
    if value is None and nullable:
        return None
    if not isinstance(value, bool):
        raise _ProjectionFailure("invalid_schema")
    return value


def _enum(
    value: object,
    allowed: set[str],
    limits: CaptureProjectionLimits,
    counts: _Counts,
) -> str:
    if not isinstance(value, str):
        raise _ProjectionFailure("invalid_schema")
    if len(value) > limits.max_text_length:
        raise _ProjectionFailure("text_limit")
    if value in allowed:
        return value
    counts.unknown_enums += 1
    return "unknown"


def _nullable_enum(
    value: object,
    allowed: set[str],
    limits: CaptureProjectionLimits,
    counts: _Counts,
) -> str | None:
    if value is None:
        return None
    return _enum(value, allowed, limits, counts)


def _fixed_text(
    value: object,
    expected: str,
    limits: CaptureProjectionLimits,
    counts: _Counts,
) -> str:
    return (
        expected if _enum(value, {expected}, limits, counts) == expected else "unknown"
    )


def _counts(value: object, allowed: set[str], counts: _Counts) -> dict[str, int]:
    mapping = _mapping(value)
    result: dict[str, int] = {}
    for key, raw in mapping.items():
        if key not in allowed:
            counts.omitted += 1
            continue
        counted = _integer(raw, nullable=False)
        assert counted is not None
        result["errorCount" if key == "errors" else key] = counted
    return result


def _unavailable(
    category: str,
    limits: CaptureProjectionLimits,
    digest: str | None,
    compressed_bytes: int,
    decoded_bytes: int,
    *,
    counts: _Counts | None = None,
    aliases: _Aliases | None = None,
) -> CaptureProjectionResult:
    actual_counts = counts or _Counts()
    actual_aliases = aliases or _Aliases(limits.max_aliases, limits.max_text_length)
    return CaptureProjectionResult(
        safe_json=None,
        metadata=_metadata(
            limits,
            digest,
            compressed_bytes,
            decoded_bytes,
            actual_counts,
            actual_aliases,
            output_sha256=None,
            output_bytes=0,
            failure=category,
        ),
    )


def _metadata(
    limits: CaptureProjectionLimits,
    digest: str | None,
    compressed_bytes: int,
    decoded_bytes: int,
    counts: _Counts,
    aliases: _Aliases,
    *,
    output_sha256: str | None,
    output_bytes: int,
    failure: str | None,
) -> CaptureProjectionMetadata:
    return CaptureProjectionMetadata(
        policy_version=_POLICY,
        limits=limits,
        compressed_sha256=digest,
        compressed_bytes=compressed_bytes,
        decoded_bytes=decoded_bytes,
        output_sha256=output_sha256,
        output_bytes=output_bytes,
        event_count=counts.events,
        run_count=counts.runs,
        context_alias_count=len(aliases.contexts),
        node_alias_count=len(aliases.nodes),
        source_alias_count=len(aliases.sources),
        track_alias_count=len(aliases.tracks),
        run_alias_count=len(aliases.runs),
        omitted_field_count=counts.omitted,
        unknown_enum_count=counts.unknown_enums,
        failure_category=failure,
        failure_message=failure,
    )
