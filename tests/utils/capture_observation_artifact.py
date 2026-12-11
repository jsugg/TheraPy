"""Validate and retain bounded browser capture observations without analysis."""

from __future__ import annotations

import base64
import binascii
import gzip
import json
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final, Literal, Protocol, cast

from tests.utils.ac1_release import (
    RELEASE_BOUNDARIES,
    SCENARIO_ERRORS,
    TOLERANT_MATCH_BOUNDARY,
)

# Purpose-specific sibling reuse keeps the vetted FD publisher as the sole writer.
from tests.utils.native_trace_artifact import (
    _publish as _PUBLISH,  # pyright: ignore[reportPrivateUsage]
)
from tests.utils.native_trace_artifact import (
    _require_posix_primitives,  # pyright: ignore[reportPrivateUsage]
    _validate_run_id,  # pyright: ignore[reportPrivateUsage]
)

_SCHEMA: Final = "capture-observation-artifact-v1"
_ARTIFACT_NAME: Final = "capture-observation.json.gz"
_DEFAULT_MAX_BYTES: Final = 8 * 1024 * 1024
_MAX_ITEMS: Final = 20_000
_MAX_TEXT: Final = 4_096
_MAX_PCM_TEXT: Final = 4 * 1024 * 1024
_MAX_CAPTURE_EVENTS: Final = 2_048
_MAX_CAPTURE_RUNS: Final = 32
_MAX_RUN_PCM_SAMPLES: Final = 256_000
_MAX_RUN_PCM_TEXT: Final = 4 * ((2 * _MAX_RUN_PCM_SAMPLES + 2) // 3)
_SAFE_INTEGER: Final = 2**53
#: The worker's `SourceTimeline` keeps only its source's first two frame timestamps.
_MAX_SOURCE_FIRST_TIMESTAMPS: Final = 2
_FAILURE_STAGES: Final = frozenset(
    {"prepare", "session", "gesture", "completion", "native_trace"}
)
_COMPONENT_NAMES: Final = (
    "source_audio",
    "capture_boundary",
    "source_state",
    "app_state",
)
_SAFE_ERROR_TYPES: Final = frozenset(
    {
        "AbortError",
        "DataError",
        "DOMException",
        "EncodingError",
        "Error",
        "InvalidAccessError",
        "InvalidCharacterError",
        "InvalidModificationError",
        "InvalidStateError",
        "NetworkError",
        "NotAllowedError",
        "NotFoundError",
        "NotReadableError",
        "NotSupportedError",
        "OperationError",
        "QuotaExceededError",
        "RangeError",
        "ReferenceError",
        "SecurityError",
        "SyntaxError",
        "TimeoutError",
        "TypeError",
        "UnknownError",
    }
)


class _Published(Protocol):
    run_directory: Path
    artifact_path: Path
    artifact_sha256: str
    compressed_bytes: int
    uncompressed_bytes: int


@dataclass(frozen=True, slots=True)
class CaptureObservationComponentStatus:
    """Availability and omission accounting for one browser component."""

    name: str
    available: bool
    reason: str | None
    omitted_unsafe_fields: int


@dataclass(frozen=True, slots=True)
class PersistedCaptureObservation:
    """Immutable receipt for one independently published browser artifact."""

    run_directory: Path = field(repr=False)
    artifact_path: Path = field(repr=False)
    artifact_sha256: str
    compressed_bytes: int
    uncompressed_bytes: int
    component_statuses: tuple[CaptureObservationComponentStatus, ...] = field(
        repr=False
    )


class _InvalidComponent(ValueError):
    """A component does not match its producer's fixed schema."""


class _ComponentLimit(ValueError):
    """A component crossed a registered memory or shape ceiling."""


@dataclass(frozen=True, slots=True)
class _ValidatedComponent:
    value: object
    omitted: int = 0


def persist_capture_observation(
    *,
    source_audio: object | None,
    capture_boundary: object | None,
    source_state: object | None,
    app_state: object | None,
    failure_stages: tuple[str, ...],
    artifact_root: Path,
    run_id: str,
    max_bytes: int = _DEFAULT_MAX_BYTES,
) -> PersistedCaptureObservation:
    """Validate and atomically retain four independent browser observations.

    Args:
        source_audio: Exact seven-field upstream source export, or ``None``.
        capture_boundary: Neutral app capture/graph snapshot, or ``None``.
        source_state: Neutral source/RTC compatibility snapshot, or ``None``.
        app_state: Independent shipped-app state snapshot, or ``None``.
        failure_stages: Ordered fixed driver stages that failed before retention.
        artifact_root: Existing trusted current-user-owned artifact directory.
        run_id: Exclusive bounded ASCII run-directory name.
        max_bytes: Tighten-only UTF-8 envelope ceiling, at most eight MiB.

    Returns:
        Frozen path, digest, size, and per-component availability accounting.

    Raises:
        ValueError: Configuration is invalid or the envelope exceeds ``max_bytes``.
        FileExistsError: The exclusive run directory already exists.
        NotImplementedError: Required private publication primitives are absent.
        OSError: Durable publication fails; the original error remains primary.

    Example:
        ``saved = persist_capture_observation(source_audio=source,``
        ``capture_boundary=app, source_state=state, app_state=app_state,``
        ``failure_stages=(), artifact_root=root, run_id="browser-1")``
    """
    _validate_configuration(
        failure_stages=failure_stages,
        run_id=run_id,
        max_bytes=max_bytes,
    )
    _require_posix_primitives()
    inputs = (
        ("source_audio", source_audio, _validate_source_audio),
        ("capture_boundary", capture_boundary, _validate_capture_boundary),
        ("source_state", source_state, _validate_source_state),
        ("app_state", app_state, _validate_app_state),
    )
    components: dict[str, object] = {}
    statuses: list[CaptureObservationComponentStatus] = []
    for name, value, validator in inputs:
        component, status = _component(name, value, validator)
        components[name] = component
        statuses.append(status)

    envelope: dict[str, object] = {
        "schema": _SCHEMA,
        "failure_stages": list(failure_stages),
        "components": components,
    }
    encoded = json.dumps(
        envelope,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    if len(encoded) > max_bytes:
        raise ValueError("capture observation exceeds max_bytes")
    compressed = gzip.compress(encoded, compresslevel=6, mtime=0)
    published = cast(
        "_Published",
        _PUBLISH(
            compressed,
            uncompressed_bytes=len(encoded),
            artifact_root=artifact_root,
            run_id=run_id,
            artifact_name=_ARTIFACT_NAME,
        ),
    )
    return PersistedCaptureObservation(
        run_directory=published.run_directory,
        artifact_path=published.artifact_path,
        artifact_sha256=published.artifact_sha256,
        compressed_bytes=published.compressed_bytes,
        uncompressed_bytes=published.uncompressed_bytes,
        component_statuses=tuple(statuses),
    )


def _validate_configuration(
    *, failure_stages: object, run_id: object, max_bytes: object
) -> None:
    if not isinstance(failure_stages, tuple):
        raise ValueError("failure_stages must contain only fixed stage names")
    stages = cast("tuple[object, ...]", failure_stages)
    if len(stages) > len(_FAILURE_STAGES) or not all(
        isinstance(stage, str) and stage in _FAILURE_STAGES for stage in stages
    ):
        raise ValueError("failure_stages must contain only fixed stage names")
    typed_stages = cast("tuple[str, ...]", stages)
    if len(set(typed_stages)) != len(typed_stages):
        raise ValueError("failure_stages must contain only fixed stage names")
    if (
        isinstance(max_bytes, bool)
        or not isinstance(max_bytes, int)
        or not 0 < max_bytes <= _DEFAULT_MAX_BYTES
    ):
        raise ValueError("max_bytes must be a positive tighten-only integer")
    _validate_run_id(run_id)


def _component(
    name: str,
    value: object | None,
    validator: Callable[[object], _ValidatedComponent],
) -> tuple[dict[str, object], CaptureObservationComponentStatus]:
    if value is None:
        return _unavailable(name, "missing")
    try:
        validated = validator(value)
    except _ComponentLimit:
        return _unavailable(name, "component_limit")
    except (TypeError, ValueError, OverflowError):
        return _unavailable(name, "invalid_schema")
    return (
        {
            "status": "available",
            "reason": None,
            "omittedUnsafeFields": validated.omitted,
            "value": validated.value,
        },
        CaptureObservationComponentStatus(
            name=name,
            available=True,
            reason=None,
            omitted_unsafe_fields=validated.omitted,
        ),
    )


def _unavailable(
    name: str, reason: Literal["missing", "invalid_schema", "component_limit"]
) -> tuple[dict[str, object], CaptureObservationComponentStatus]:
    return (
        {
            "status": "unavailable",
            "reason": reason,
            "omittedUnsafeFields": 0,
            "value": None,
        },
        CaptureObservationComponentStatus(
            name=name,
            available=False,
            reason=reason,
            omitted_unsafe_fields=0,
        ),
    )


def _mapping(
    value: object, keys: frozenset[str], optional: frozenset[str] = frozenset()
) -> dict[str, object]:
    if not isinstance(value, dict):
        raise _InvalidComponent
    raw = cast("dict[object, object]", value)
    if not all(isinstance(key, str) for key in raw):
        raise _InvalidComponent
    typed = cast("dict[str, object]", raw)
    if not keys <= frozenset(typed) <= keys | optional:
        raise _InvalidComponent
    return typed


def _sequence(value: object, *, maximum: int = _MAX_ITEMS) -> list[object]:
    if not isinstance(value, list):
        raise _InvalidComponent
    raw = cast("list[object]", value)
    if len(raw) > maximum:
        raise _ComponentLimit
    return raw


def _text(value: object, *, maximum: int = _MAX_TEXT) -> str:
    if not isinstance(value, str):
        raise _InvalidComponent
    if len(value) > maximum:
        raise _ComponentLimit
    try:
        encoded = value.encode("utf-8")
    except UnicodeEncodeError as error:
        raise _InvalidComponent from error
    if len(encoded) > maximum:
        raise _ComponentLimit
    return value


def _nullable_text(value: object) -> str | None:
    return None if value is None else _text(value)


def _bool(value: object) -> bool:
    if not isinstance(value, bool):
        raise _InvalidComponent
    return value


def _count(value: object) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not 0 <= value <= _SAFE_INTEGER
    ):
        raise _InvalidComponent
    return value


def _nullable_count(value: object) -> int | None:
    return None if value is None else _count(value)


def _number(value: object) -> int | float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _InvalidComponent
    try:
        finite = math.isfinite(value)
    except OverflowError as error:
        raise _InvalidComponent from error
    if not finite:
        raise _InvalidComponent
    return value


def _nullable_number(value: object) -> int | float | None:
    return None if value is None else _number(value)


def _int16(value: object, samples: object, *, maximum: int = _MAX_PCM_TEXT) -> str:
    encoded = _text(value, maximum=maximum)
    count = _count(samples)
    try:
        decoded = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as error:
        raise _InvalidComponent from error
    if len(decoded) % 2 != 0 or len(decoded) // 2 != count:
        raise _InvalidComponent
    return encoded


def _validate_source_audio(value: object) -> _ValidatedComponent:
    keys = frozenset(
        {"a", "b", "expected", "aSamples", "bSamples", "gapSamples", "expectedSamples"}
    )
    source = _mapping(value, keys)
    _int16(source["a"], source["aSamples"])
    _int16(source["b"], source["bSamples"])
    _int16(source["expected"], source["expectedSamples"])
    _count(source["gapSamples"])
    return _ValidatedComponent(source)


def _validate_capture_boundary(value: object) -> _ValidatedComponent:
    boundary = _mapping(
        value,
        frozenset(
            {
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
        ),
        optional=frozenset({"workerInputs"}),
    )
    if "workerInputs" in boundary:
        inputs = _mapping(
            boundary["workerInputs"],
            frozenset(
                {
                    "native-block",
                    "input-barrier",
                    "frame-mapping",
                    "discard-counter",
                    "level-accepted",
                    "pcm-accepted",
                    "checkpoint-ack",
                }
            ),
        )
        for count in inputs.values():
            _count(count)
    _nullable_count(boundary["observationOpenedAt"])
    _nullable_count(boundary["pointerReleaseOrdinal"])
    events: list[object] = []
    omitted = 0
    for event in _sequence(boundary["events"], maximum=_MAX_CAPTURE_EVENTS):
        safe_event, event_omitted = _safe_event(event)
        events.append(safe_event)
        omitted += event_omitted
    errors, error_omitted = _safe_errors(boundary["errors"])
    omitted += error_omitted
    _validate_overflow(boundary["overflow"])
    for context in _sequence(boundary["contexts"]):
        _validate_context(context)
    for node in _sequence(boundary["nodes"]):
        _validate_node(node)
    for source in _sequence(boundary["sources"]):
        _validate_source(source)
    for track in _sequence(boundary["tracks"]):
        _validate_track(track)
    runs: list[object] = []
    runs_changed = False
    for run in _sequence(boundary["runs"], maximum=_MAX_CAPTURE_RUNS):
        normalized = _validate_run(run)
        runs.append(normalized)
        runs_changed |= normalized is not run
    if (
        events == boundary["events"]
        and errors == boundary["errors"]
        and not runs_changed
    ):
        return _ValidatedComponent(boundary)
    curated = dict(boundary)
    curated["events"] = events
    curated["errors"] = errors
    curated["runs"] = runs
    return _ValidatedComponent(curated, omitted)


_EVENT_DETAILS: Final[dict[str, frozenset[str]]] = {
    "observation-open": frozenset({"arm"}),
    "source-created": frozenset({"sourceId", "trackIds", "constructionMs"}),
    "worklet-created": frozenset({"nodeId", "processor"}),
    "node-connect": frozenset({"sourceId", "sourceNodeId", "targetNodeId"}),
    "worklet-command": frozenset({"nodeId", "command"}),
    "worklet-pcm": frozenset({"nodeId", "runId", "samples"}),
    "worklet-done": frozenset({"nodeId", "runId"}),
    "track-enabled-set": frozenset({"trackId", "before", "requested", "after"}),
    "source-drain-pointerup": frozenset({"sourceTarget", "micTarget", "pointerId"}),
    "mic-pointerdown-dispatched": frozenset({"pointerId", "micTarget"}),
    "mic-pointerup-dispatched": frozenset({"pointerId", "linkedFromOrdinal"}),
}
_EVENT_BASE: Final = frozenset(
    {
        "ordinal",
        "kind",
        "performanceNow",
        "contextId",
        "contextState",
        "contextCurrentTime",
    }
)


def _validate_event(value: object) -> None:
    if not isinstance(value, dict):
        raise _InvalidComponent
    raw = cast("dict[object, object]", value)
    kind = raw.get("kind")
    if not isinstance(kind, str) or kind not in _EVENT_DETAILS:
        raise _InvalidComponent
    event = _mapping(raw, _EVENT_BASE | _EVENT_DETAILS[kind])
    _count(event["ordinal"])
    _text(event["kind"])
    _number(event["performanceNow"])
    _nullable_text(event["contextId"])
    _nullable_text(event["contextState"])
    _nullable_number(event["contextCurrentTime"])
    for key in _EVENT_DETAILS[kind]:
        detail = event[key]
        if key in {"pointerId", "linkedFromOrdinal", "samples"}:
            _count(detail)
        elif key == "constructionMs":
            construction_ms = _nullable_number(detail)
            if construction_ms is not None and construction_ms < 0:
                raise _InvalidComponent
        elif key == "trackIds":
            for item in _sequence(detail):
                _text(item)
        elif key in {"before", "requested", "after"}:
            _bool(detail)
        else:
            _nullable_text(detail)


def _safe_event(value: object) -> tuple[object, int]:
    if not isinstance(value, dict):
        raise _InvalidComponent
    raw = cast("dict[object, object]", value)
    if raw.get("kind") in {
        "window-error",
        "unhandled-rejection",
        "capture-warning",
    }:
        return _safe_error(raw), 3
    _validate_event(raw)
    return raw, 0


def _safe_errors(value: object) -> tuple[list[object], int]:
    safe: list[object] = []
    omitted = 0
    for item in _sequence(value, maximum=64):
        safe.append(_safe_error(item))
        omitted += 3
    return safe, omitted


def _safe_error(value: object) -> dict[str, object]:
    keys = _EVENT_BASE | frozenset({"message", "stack", "filename", "line", "column"})
    error = _mapping(value, keys)
    _count(error["ordinal"])
    kind = _text(error["kind"])
    if kind not in {"window-error", "unhandled-rejection", "capture-warning"}:
        raise _InvalidComponent
    _number(error["performanceNow"])
    _nullable_text(error["contextId"])
    _nullable_text(error["contextState"])
    _nullable_number(error["contextCurrentTime"])
    line = _nullable_count(error["line"])
    column = _nullable_count(error["column"])
    return {
        "ordinal": error["ordinal"],
        "kind": kind,
        "performanceNow": error["performanceNow"],
        "contextId": error["contextId"],
        "contextState": error["contextState"],
        "contextCurrentTime": error["contextCurrentTime"],
        "code": "browser_error",
        "line": line,
        "column": column,
    }


def _validate_overflow(value: object) -> None:
    overflow = _mapping(
        value,
        frozenset(
            {
                "events",
                "runs",
                "pcmMessages",
                "pcmSamples",
                "errors",
                "errorObservationFailures",
            }
        ),
    )
    for item in overflow.values():
        _count(item)


def _validate_context(value: object) -> None:
    context = _mapping(
        value,
        frozenset(
            {
                "id",
                "sampleRate",
                "initialState",
                "createdAt",
                "finalState",
                "finalCurrentTime",
            }
        ),
    )
    _text(context["id"])
    _count(context["sampleRate"])
    _text(context["initialState"])
    _count(context["createdAt"])
    _nullable_text(context["finalState"])
    _nullable_number(context["finalCurrentTime"])


def _validate_node(value: object) -> None:
    node = _mapping(
        value,
        frozenset({"id", "processor", "contextId", "commands", "activeRunId"}),
    )
    _text(node["id"])
    _nullable_text(node["processor"])
    _nullable_text(node["contextId"])
    _nullable_text(node["activeRunId"])
    for item in _sequence(node["commands"]):
        command = _mapping(item, frozenset({"ordinal", "command"}))
        _count(command["ordinal"])
        _text(command["command"])


def _validate_source(value: object) -> None:
    source = _mapping(value, frozenset({"id", "contextId", "trackIds", "connects"}))
    _text(source["id"])
    _text(source["contextId"])
    for item in _sequence(source["trackIds"]):
        _text(item)
    for item in _sequence(source["connects"]):
        connect = _mapping(item, frozenset({"ordinal", "targetNodeId"}))
        _count(connect["ordinal"])
        _nullable_text(connect["targetNodeId"])


def _validate_track(value: object) -> None:
    track = _mapping(
        value,
        frozenset(
            {
                "id",
                "kind",
                "readyState",
                "initialEnabled",
                "transitions",
                "finalEnabled",
                "finalReadyState",
            }
        ),
    )
    _text(track["id"])
    _text(track["kind"])
    _text(track["readyState"])
    _bool(track["initialEnabled"])
    if track["finalEnabled"] is not None:
        _bool(track["finalEnabled"])
    _nullable_text(track["finalReadyState"])
    for item in _sequence(track["transitions"]):
        transition = _mapping(
            item, frozenset({"ordinal", "before", "requested", "after"})
        )
        _count(transition["ordinal"])
        for key in ("before", "requested", "after"):
            _bool(transition[key])


def _validate_run(value: object) -> dict[str, object]:
    required = {
        "id",
        "nodeId",
        "contextId",
        "sourceIds",
        "sourceIdsAtStart",
        "trackIds",
        "startOrdinal",
        "stopOrdinal",
        "doneOrdinal",
        "done",
        "supersededAt",
        "pcmMessages",
        "samples",
        "pcm",
    }
    if not isinstance(value, dict):
        raise _InvalidComponent
    raw = cast("dict[object, object]", value)
    if "chunks" in raw:
        if raw["chunks"] is not None:
            raise _InvalidComponent
        raw = {key: item for key, item in raw.items() if key != "chunks"}
    run = _mapping(
        raw, frozenset(required), frozenset({"lastPcmOrdinal", "startReport"})
    )
    for key in ("id", "nodeId", "contextId"):
        _text(run[key])
    for key in ("sourceIds", "sourceIdsAtStart", "trackIds"):
        for item in _sequence(run[key]):
            _text(item)
    _count(run["startOrdinal"])
    for key in ("stopOrdinal", "doneOrdinal", "supersededAt"):
        _nullable_count(run[key])
    _bool(run["done"])
    _count(run["pcmMessages"])
    samples = _count(run["samples"])
    if samples > _MAX_RUN_PCM_SAMPLES:
        raise _ComponentLimit
    _int16(run["pcm"], samples, maximum=_MAX_RUN_PCM_TEXT)
    if "lastPcmOrdinal" in run:
        _nullable_count(run["lastPcmOrdinal"])
    if "startReport" in run:
        _validate_start_report(run["startReport"])
    return run


def _validate_start_report(value: object) -> None:
    """What a run's start boundary judged, as the probe copies the worker's report."""
    report = _mapping(
        value,
        frozenset(
            {"droppedAtStart", "firstRecord", "startAt", "sourceFirstTimestampsUs"}
        ),
    )
    _nullable_count(report["droppedAtStart"])
    if report["firstRecord"] is not None:
        first = _mapping(
            report["firstRecord"], frozenset({"timestampUs", "mappedEndUs"})
        )
        _count(first["timestampUs"])
        _number(first["mappedEndUs"])
    _nullable_number(report["startAt"])
    if report["sourceFirstTimestampsUs"] is not None:
        timestamps = _sequence(report["sourceFirstTimestampsUs"])
        # A producer-shape bound, not a resource ceiling: more is a different shape.
        if len(timestamps) > _MAX_SOURCE_FIRST_TIMESTAMPS:
            raise _InvalidComponent
        for timestamp in timestamps:
            _count(timestamp)


def _validate_source_state(value: object) -> _ValidatedComponent:
    state = _mapping(
        value,
        frozenset(
            {
                "preparation",
                "scenario",
                "monitor",
                "capture",
                "overflow",
                "sourceReleasePointerUps",
                "connection",
                "rtcObserver",
                "rtcHarness",
            }
        ),
        frozenset({"sourceStartFrame"}),
    )
    if "sourceStartFrame" in state:
        _nullable_count(state["sourceStartFrame"])
    preparation, preparation_omitted = _safe_preparation(state["preparation"])
    _validate_scenario(state["scenario"])
    _validate_monitor(state["monitor"])
    _validate_release_basis(
        cast("dict[str, object]", state["scenario"]),
        cast("dict[str, object]", state["monitor"]),
    )
    _validate_source_capture(state["capture"])
    _validate_source_overflow(state["overflow"])
    _count(state["sourceReleasePointerUps"])
    connection, connection_omitted = _safe_connection(state["connection"])
    _validate_rtc_observer(state["rtcObserver"])
    _validate_rtc_harness(state["rtcHarness"])
    omitted = preparation_omitted + connection_omitted
    if preparation == state["preparation"] and connection == state["connection"]:
        return _ValidatedComponent(state)
    curated = dict(state)
    curated["preparation"] = preparation
    curated["connection"] = connection
    return _ValidatedComponent(curated, omitted)


def _safe_preparation(value: object) -> tuple[object, int]:
    preparation = _mapping(value, frozenset({"done", "error", "result"}))
    _bool(preparation["done"])
    error = preparation["error"]
    omitted = 0
    safe_error: object = None
    if error is not None:
        safe = _mapping(error, frozenset({"code", "error_type"}))
        if _text(safe["code"]) != "source_prepare_failed":
            raise _InvalidComponent
        error_type, omitted_type = _safe_error_type(safe["error_type"])
        omitted += omitted_type
        safe_error = {"code": "source_prepare_failed", "error_type": error_type}
    result = preparation["result"]
    if result is not None:
        prepared = _mapping(
            result,
            frozenset(
                {
                    "sourceRate",
                    "monitorRate",
                    "aSamples",
                    "bSamples",
                    "gapSamples",
                    "expectedSamples",
                }
            ),
        )
        for item in prepared.values():
            _count(item)
    if safe_error == error:
        return preparation, omitted
    curated = dict(preparation)
    curated["error"] = safe_error
    return curated, omitted


def _validate_scenario(value: object) -> None:
    scenario = _mapping(
        value,
        frozenset(
            {
                "started",
                "sourceAStarted",
                "sourceBScheduled",
                "sourceBEnded",
                "releaseBoundary",
                "monitorSamplesAtRelease",
                "pointerReleased",
                "error",
            }
        ),
    )
    for key in (
        "started",
        "sourceAStarted",
        "sourceBScheduled",
        "sourceBEnded",
        "pointerReleased",
    ):
        _bool(scenario[key])
    _nullable_member(scenario["error"], SCENARIO_ERRORS)
    _nullable_member(scenario["releaseBoundary"], RELEASE_BOUNDARIES)
    _nullable_count(scenario["monitorSamplesAtRelease"])


def _nullable_member(value: object, allowed: frozenset[str]) -> None:
    if value is not None and (not isinstance(value, str) or value not in allowed):
        raise _InvalidComponent


def _validate_release_basis(
    scenario: dict[str, object], monitor: dict[str, object]
) -> None:
    # A tolerant release exists only without the exact anchor and with a completion.
    if scenario["releaseBoundary"] == TOLERANT_MATCH_BOUNDARY and (
        monitor["anchorAt"] is not None or monitor.get("fullMatchCompletedAt") is None
    ):
        raise _InvalidComponent


def _validate_monitor(value: object) -> None:
    monitor = _mapping(
        value,
        frozenset(
            {
                "chunks",
                "samples",
                "anchorAt",
                "fullMatchAt",
                "tailQuietSamples",
                "drainComplete",
                "gapSamples",
                "silenceWitnessed",
                "preStartQuietSamples",
                "inserts",
            }
        ),
        frozenset({"fullMatchCompletedAt"}),
    )
    for key in (
        "chunks",
        "samples",
        "tailQuietSamples",
        "gapSamples",
        "preStartQuietSamples",
    ):
        _count(monitor[key])
    _nullable_count(monitor["fullMatchAt"])
    _nullable_count(monitor.get("fullMatchCompletedAt"))
    _nullable_count(monitor["anchorAt"])
    _bool(monitor["drainComplete"])
    _bool(monitor["silenceWitnessed"])
    for raw in _sequence(monitor["inserts"]):
        insert = _mapping(raw, frozenset({"buffers", "at"}))
        # Only one or two whole sink buffers are reportable (spec Decisions 2026-10-27).
        if _count(insert["buffers"]) not in (1, 2):
            raise _InvalidComponent
        _count(insert["at"])


def _validate_source_capture(value: object) -> None:
    capture = _mapping(
        value,
        frozenset(
            {
                "mediaRequests",
                "mediaResolved",
                "liveAudioTracks",
                "trackReadyState",
                "trackEnabled",
                "contextStates",
            }
        ),
    )
    for key in ("mediaRequests", "mediaResolved", "liveAudioTracks"):
        _count(capture[key])
    _nullable_text(capture["trackReadyState"])
    if capture["trackEnabled"] is not None:
        _bool(capture["trackEnabled"])
    for state in _sequence(capture["contextStates"], maximum=2):
        _nullable_text(state)


def _validate_source_overflow(value: object) -> None:
    overflow = _mapping(
        value,
        frozenset({"monitorMessages", "monitorSamples", "errors", "peers", "channels"}),
    )
    for item in overflow.values():
        _count(item)


def _safe_connection(value: object) -> tuple[object, int]:
    if value is None:
        return None, 0
    connection = _mapping(value, frozenset({"state", "error", "failure"}))
    state = _text(connection["state"])
    if state not in {"pending", "resolved", "rejected"}:
        raise _InvalidComponent
    if connection["failure"] is None and connection["error"] is None:
        return connection, 0
    failure = _mapping(
        connection["failure"], frozenset({"name", "message", "stack", "stage", "cause"})
    )
    error_type, error_type_omitted = _safe_error_type(failure["name"])
    cause_type: str | None = None
    omitted = 4 + error_type_omitted
    if failure["cause"] is not None:
        cause = _mapping(failure["cause"], frozenset({"name", "message", "stack"}))
        cause_type, cause_type_omitted = _safe_error_type(cause["name"])
        omitted += 2 + cause_type_omitted
    return {
        "state": state,
        "error": None,
        "failure": {
            "code": "connection_failure",
            "error_type": error_type,
            "cause_error_type": cause_type,
        },
    }, omitted


def _safe_error_type(value: object) -> tuple[str, int]:
    if value is None:
        return "unsupported_error_type", 1
    if not isinstance(value, str):
        raise _InvalidComponent
    if value in _SAFE_ERROR_TYPES:
        return value, 0
    return "unsupported_error_type", 1


def _validate_rtc_observer(value: object) -> None:
    observer = _mapping(value, frozenset({"peers", "channels"}))
    for item in _sequence(observer["peers"], maximum=64):
        peer = _mapping(item, frozenset({"iceTransportPolicy"}))
        if _text(peer["iceTransportPolicy"]) != "relay":
            raise _InvalidComponent
    for item in _sequence(observer["channels"], maximum=64):
        channel = _mapping(item, frozenset({"ordered", "opened"}))
        _bool(channel["ordered"])
        _bool(channel["opened"])


def _validate_rtc_harness(value: object) -> None:
    harness = _mapping(value, frozenset({"peerCount", "channelCount"}))
    _nullable_count(harness["peerCount"])
    _nullable_count(harness["channelCount"])


def _validate_app_state(value: object) -> _ValidatedComponent:
    app = _mapping(
        value,
        frozenset(
            {
                "status",
                "captureActive",
                "captureRequested",
                "captureArmRequested",
                "captureUnavailable",
                "captureStreamMode",
                "captureContextState",
                "captureNodePresent",
                "captureSourcePresent",
                "capturedSamples",
                "peerState",
                "channelState",
            }
        ),
    )
    status = _text(app["status"])
    for key in (
        "captureActive",
        "captureRequested",
        "captureArmRequested",
        "captureUnavailable",
        "captureNodePresent",
        "captureSourcePresent",
    ):
        _bool(app[key])
    for key in (
        "captureStreamMode",
        "captureContextState",
        "peerState",
        "channelState",
    ):
        _nullable_text(app[key])
    _count(app["capturedSamples"])
    if status.startswith("error:"):
        curated = dict(app)
        curated["status"] = "error"
        return _ValidatedComponent(curated, 1)
    return _ValidatedComponent(app)
