"""Strict contracts for privacy-projecting native media trace JSON."""

from __future__ import annotations

import ast
import hashlib
import importlib
import importlib.util
import json
from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Final, Protocol, cast

import pytest

_MODULE: Final = "tests.utils.native_media_trace_projection"
_CAT: Final = "disabled-by-default-mediastream"
_ON_DATA: Final = "WebAudioMediaStreamAudioSink::OnData"
_ON_DATA_LOCK: Final = "WebAudioMediaStreamAudioSink::OnData under lock"
_PROVIDE: Final = "WebAudioMediaStreamAudioSink::ProvideInput"
_PROVIDE_LOCK: Final = "WebAudioMediaStreamAudioSink::ProvideInput under lock"
_PROVIDE_2: Final = "WebAudioMediaStreamAudioSink::ProvideInput 2"
_UNDERRUN: Final = "WebAudioMediaStreamAudioSink::ProvideInput underrun"
_COUNTER: Final = "WebAudioMediaStreamAudioSink fifo space"
_FIFO_FULL: Final = "WebAudioMediaStreamAudioSink::OnData FIFO full"
_MARKERS: Final = ("controlled-start", "controlled-end")
_SAFE_INTEGER: Final = 2**53


class _Limits(Protocol):
    max_input_bytes: int
    max_output_bytes: int
    max_events: int
    max_aliases: int
    max_omission_details: int
    max_id2_depth: int
    max_id2_nodes: int
    max_key_length: int
    max_canonical_id2_bytes: int


class _LimitsFactory(Protocol):
    def __call__(self, **kwargs: object) -> _Limits: ...


class _Metadata(Protocol):
    policy_version: str
    limits: _Limits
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


class _Result(Protocol):
    safe_json: bytes | None
    metadata: _Metadata


class _Project(Protocol):
    def __call__(
        self,
        raw_json: bytes,
        *,
        marker_names: tuple[str, ...],
        limits: _Limits | None = None,
    ) -> _Result: ...


class _ProjectorModule(Protocol):
    ProjectionLimits: _LimitsFactory
    project_native_media_trace: _Project


def _projector() -> _ProjectorModule:
    """Import lazily so feature absence is a test failure, not collection error."""
    spec = importlib.util.find_spec(_MODULE)
    assert spec is not None, f"missing {_MODULE}"
    return cast("_ProjectorModule", importlib.import_module(_MODULE))


def _raw(events: list[dict[str, object]], **root_extra: object) -> bytes:
    """Encode one deterministic strict test trace."""
    return json.dumps(
        {"traceEvents": events, **root_extra},
        allow_nan=False,
        separators=(",", ":"),
    ).encode()


def _complete(
    name: str,
    args: dict[str, object],
    *,
    pid: int = 7,
    tid: int = 11,
    ts: int = 100,
) -> dict[str, object]:
    """Build a source-supported complete fixture matching observed keys and types."""
    return {
        "pid": pid,
        "tid": tid,
        "ts": ts,
        "tts": ts + 1,
        "ph": "X",
        "cat": _CAT,
        "name": name,
        "dur": 4,
        "tdur": 3,
        "args": args,
    }


def _counter(
    id2: dict[str, object], *, pid: int = 7, ts: int = 130
) -> dict[str, object]:
    """Build a source-supported counter fixture matching observed keys and types."""
    return {
        "pid": pid,
        "tid": 12,
        "ts": ts,
        "tts": ts + 1,
        "ph": "C",
        "cat": _CAT,
        "name": _COUNTER,
        "id2": id2,
        "args": {"value": 32},
    }


def _underrun(*, phase: str = "I", ts: int = 140) -> dict[str, object]:
    """Build a source-supported instant fixture matching observed keys and types."""
    return {
        "pid": 7,
        "tid": 13,
        "ts": ts,
        "tts": ts + 1,
        "ph": phase,
        "cat": _CAT,
        "name": _UNDERRUN,
        "s": "t",
        "args": {"frames missing": 128},
    }


def _marker(name: str, *, phase: str = "R", ts: int) -> dict[str, object]:
    """Build one exact caller-owned marker with deliberately private args."""
    return {
        "pid": 7,
        "tid": 11,
        "ts": ts,
        "tts": ts + 1,
        "ph": phase,
        "cat": "blink.user_timing",
        "name": name,
        "args": {"private-marker-arg": "PRIVATE_MARKER_VALUE"},
    }


def _seven_observed() -> list[dict[str, object]]:
    """Return source-supported fixtures matching the observed key/type inventory."""
    return [
        _complete(_ON_DATA, {"this": "PRIVATE_SINK_A", "frames": 160}, ts=101),
        _complete(_ON_DATA_LOCK, {}, ts=102),
        _complete(_PROVIDE, {"this": "PRIVATE_SINK_A", "frames": 128}, ts=103),
        _complete(_PROVIDE_LOCK, {"delay (frames)": 64}, ts=104),
        _complete(
            _PROVIDE_2,
            {"delay (frames)": 32, "layover_delay (ms)": 2.5},
            ts=105,
        ),
        _underrun(ts=106),
        _counter({"opaque": "PRIVATE_COUNTER_ID"}, ts=107),
    ]


def _project(
    events: list[dict[str, object]],
    *,
    limits: _Limits | None = None,
    markers: tuple[str, ...] = _MARKERS,
    **root_extra: object,
) -> _Result:
    """Project one encoded fixture through the public API."""
    module = _projector()
    return module.project_native_media_trace(
        _raw(events, **root_extra), marker_names=markers, limits=limits
    )


def _safe(result: _Result) -> dict[str, object]:
    """Decode a successful safe projection with string-key validation."""
    assert result.safe_json is not None, result.metadata
    value: object = json.loads(result.safe_json)
    assert isinstance(value, dict)
    mapping = cast("dict[object, object]", value)
    assert all(isinstance(key, str) for key in mapping)
    return cast("dict[str, object]", mapping)


def _records(projected: dict[str, object]) -> list[dict[str, object]]:
    """Return validated safe records."""
    value = projected["records"]
    assert isinstance(value, list)
    raw_records = cast("list[object]", value)
    assert all(isinstance(record, dict) for record in raw_records)
    assert all(
        all(isinstance(key, str) for key in cast("dict[object, object]", record))
        for record in raw_records
    )
    return cast("list[dict[str, object]]", raw_records)


def test_golden_projection_preserves_only_seven_known_schemas_and_markers() -> None:
    """The golden output is deterministic, reconciled, and contains no private input."""
    events = [
        _marker(_MARKERS[0], ts=90),
        *_seven_observed(),
        _marker(_MARKERS[1], ts=120),
    ]
    raw = _raw(events, PRIVATE_ROOT_EXTRA="PRIVATE_ROOT_VALUE")
    module = _projector()
    first = module.project_native_media_trace(raw, marker_names=_MARKERS)
    second = module.project_native_media_trace(raw, marker_names=_MARKERS)

    assert first.safe_json == second.safe_json
    projected = _safe(first)
    records = _records(projected)
    assert set(projected) == {"schema", "records", "omissions"}
    assert projected["schema"] == "native-media-trace-projection-v1"
    assert [record["status"] for record in records] == [
        "marker",
        *("valid" for _ in range(7)),
        "marker",
    ]
    on_data = records[1]
    assert records[0] == {
        "ordinal": 0,
        "status": "marker",
        "name": _MARKERS[0],
        "category": "blink.user_timing",
        "phase": "R",
        "pid": 7,
        "tid": 11,
        "ts": 90,
        "tts": 91,
    }
    assert on_data == {
        "ordinal": 1,
        "status": "valid",
        "name": _ON_DATA,
        "category": _CAT,
        "phase": "X",
        "pid": 7,
        "tid": 11,
        "ts": 101,
        "tts": 102,
        "dur": 4,
        "tdur": 3,
        "args": {"frames": 160},
        "sink": "sink-1",
    }
    assert records[2] == {
        "ordinal": 2,
        "status": "valid",
        "name": _ON_DATA_LOCK,
        "category": _CAT,
        "phase": "X",
        "pid": 7,
        "tid": 11,
        "ts": 102,
        "tts": 103,
        "dur": 4,
        "tdur": 3,
        "args": {},
    }
    assert records[3] == {
        "ordinal": 3,
        "status": "valid",
        "name": _PROVIDE,
        "category": _CAT,
        "phase": "X",
        "pid": 7,
        "tid": 11,
        "ts": 103,
        "tts": 104,
        "dur": 4,
        "tdur": 3,
        "args": {"frames": 128},
        "sink": "sink-1",
    }
    assert records[4] == {
        "ordinal": 4,
        "status": "valid",
        "name": _PROVIDE_LOCK,
        "category": _CAT,
        "phase": "X",
        "pid": 7,
        "tid": 11,
        "ts": 104,
        "tts": 105,
        "dur": 4,
        "tdur": 3,
        "args": {"delay (frames)": 64},
    }
    assert records[5] == {
        "ordinal": 5,
        "status": "valid",
        "name": _PROVIDE_2,
        "category": _CAT,
        "phase": "X",
        "pid": 7,
        "tid": 11,
        "ts": 105,
        "tts": 106,
        "dur": 4,
        "tdur": 3,
        "args": {"delay (frames)": 32, "layover_delay (ms)": 2.5},
    }
    assert records[6] == {
        "ordinal": 6,
        "status": "valid",
        "name": _UNDERRUN,
        "category": _CAT,
        "phase": "I",
        "pid": 7,
        "tid": 13,
        "ts": 106,
        "tts": 107,
        "scope": "t",
        "args": {"frames missing": 128},
    }
    assert records[7] == {
        "ordinal": 7,
        "status": "valid",
        "name": _COUNTER,
        "category": _CAT,
        "phase": "C",
        "pid": 7,
        "tid": 12,
        "ts": 107,
        "tts": 108,
        "args": {"value": 32},
        "counter": "counter-1",
    }
    assert records[8] == {
        "ordinal": 8,
        "status": "marker",
        "name": _MARKERS[1],
        "category": "blink.user_timing",
        "phase": "R",
        "pid": 7,
        "tid": 11,
        "ts": 120,
        "tts": 121,
    }
    assert projected["omissions"] == {"details": [], "aggregates": {}}
    encoded = first.safe_json or b""
    for private in (
        b"PRIVATE_SINK_A",
        b"PRIVATE_COUNTER_ID",
        b"PRIVATE_MARKER_VALUE",
        b"PRIVATE_ROOT_EXTRA",
        b"PRIVATE_ROOT_VALUE",
    ):
        assert private in raw
        assert private not in encoded
    for forbidden_key in (b'"id2"', b'"this"', b'"alias_map"'):
        assert forbidden_key not in encoded
    assert b'"input_sha256"' not in encoded
    assert b'"output_sha256"' not in encoded
    assert b"sha256" not in encoded
    metadata = first.metadata
    assert metadata.policy_version == "native-media-trace-projection-v1"
    assert metadata.failure_category is None
    assert metadata.input_count == 9
    assert metadata.valid_count == 7
    assert metadata.marker_count == 2
    assert metadata.schema_hole_count == 0
    assert metadata.omitted_count == 0
    assert metadata.root_extra_count == 1
    assert metadata.marker_args_omitted_count == 2
    assert metadata.sink_alias_count == 1
    assert metadata.counter_alias_count == 1
    assert metadata.input_count == (
        metadata.valid_count
        + metadata.marker_count
        + metadata.schema_hole_count
        + metadata.omitted_count
    )
    assert metadata.input_sha256 == hashlib.sha256(raw).hexdigest()
    assert metadata.output_sha256 == hashlib.sha256(encoded).hexdigest()
    assert metadata.input_bytes == len(raw)
    assert metadata.output_bytes == len(encoded)


def test_sink_and_counter_aliases_use_separate_pid_scoped_namespaces() -> None:
    """Aliases repeat by exact identity, separate by PID, and canonicalize opaque id2."""
    events = [
        _complete(_ON_DATA, {"this": "not-a-hex-pointer", "frames": 160}, pid=7, ts=1),
        _complete(_PROVIDE, {"this": "not-a-hex-pointer", "frames": 128}, pid=7, ts=2),
        _complete(_ON_DATA, {"this": "not-a-hex-pointer", "frames": 160}, pid=8, ts=3),
        _counter({"b": [2], "a": {"x": 1}}, pid=7, ts=4),
        _counter({"a": {"x": 1}, "b": [2]}, pid=7, ts=5),
        _counter({"a": {"x": 1}, "b": [2]}, pid=8, ts=6),
    ]
    result = _project(events)
    records = _records(_safe(result))

    assert [record.get("sink") for record in records[:3]] == [
        "sink-1",
        "sink-1",
        "sink-2",
    ]
    assert [(record["pid"], record["tid"]) for record in records[:3]] == [
        (7, 11),
        (7, 11),
        (8, 11),
    ]
    assert [record.get("counter") for record in records[3:]] == [
        "counter-1",
        "counter-1",
        "counter-2",
    ]
    assert [(record["pid"], record["tid"]) for record in records[3:]] == [
        (7, 12),
        (7, 12),
        (8, 12),
    ]
    assert result.metadata.sink_alias_count == 2
    assert result.metadata.counter_alias_count == 2
    encoded = result.safe_json or b""
    assert b"not-a-hex-pointer" not in encoded
    assert b'"id2"' not in encoded
    assert b'"alias_map"' not in encoded


def test_known_deviations_become_holes_and_unknown_records_are_omitted() -> None:
    """Known bad schemas retain safe fields; unknown input retains only fixed omission facts."""
    sentinel = "PRIVATE_UNKNOWN_NAME"
    unknown = {**_complete(_ON_DATA_LOCK, {}), "name": sentinel}
    unknown["PRIVATE_UNKNOWN_KEY"] = "PRIVATE_UNKNOWN_VALUE"
    unknown["args"] = {"PRIVATE_ARG_KEY": "PRIVATE_ARG_VALUE"}
    cases = [
        {**_complete(_ON_DATA, {"this": "p", "frames": 160}), "extra": sentinel},
        _complete(_ON_DATA, {"this": 7, "frames": 160}),
        {**_complete(_ON_DATA_LOCK, {}), "cat": "wrong"},
        {**_complete(_ON_DATA_LOCK, {}), "ph": "I"},
        {**_complete(_PROVIDE_LOCK, {"delay (frames)": 1}), "dur": "bad"},
        _complete(
            _PROVIDE_2,
            {"delay (frames)": 1, "layover_delay (ms)": 1, "extra": 1},
        ),
        {key: value for key, value in _counter({"opaque": 1}).items() if key != "id2"},
        {key: value for key, value in _underrun().items() if key != "s"},
        unknown,
    ]
    result = _project(cases)
    projected = _safe(result)
    records = _records(projected)

    assert [record["status"] for record in records] == ["schema_hole"] * 8
    assert [record["reason"] for record in records] == [
        "unexpected_key",
        "invalid_argument",
        "invalid_category",
        "invalid_phase",
        "invalid_type",
        "unexpected_argument",
        "missing_required",
        "missing_required",
    ]
    safe_hole_keys = {
        "ordinal",
        "status",
        "name",
        "reason",
        "category",
        "phase",
        "pid",
        "tid",
        "ts",
        "tts",
        "dur",
        "tdur",
        "scope",
    }
    assert all(record.keys() <= safe_hole_keys for record in records)
    assert all("args" not in record for record in records)
    assert all("sink" not in record and "counter" not in record for record in records)
    omissions = cast("dict[str, object]", projected["omissions"])
    details = cast("list[dict[str, object]]", omissions["details"])
    assert details == [{"ordinal": 8, "reason": "unknown_event"}]
    assert sentinel.encode() not in (result.safe_json or b"")
    for private in (
        b"PRIVATE_UNKNOWN_KEY",
        b"PRIVATE_UNKNOWN_VALUE",
        b"PRIVATE_ARG_KEY",
        b"PRIVATE_ARG_VALUE",
    ):
        assert private not in (result.safe_json or b"")
    assert result.metadata.schema_hole_count == 8
    assert result.metadata.omitted_count == 1


def test_fifo_full_is_always_unobserved_hole_and_underrun_gets_no_sink() -> None:
    """Unobserved FIFO-full args are omitted and underrun gains no invented identity."""
    fifo: dict[str, object] = {
        "pid": 7,
        "tid": 11,
        "ts": 1,
        "tts": 2,
        "ph": "I",
        "cat": _CAT,
        "name": _FIFO_FULL,
        "s": "t",
        "args": {"PRIVATE_FIFO": 99},
    }
    result = _project([fifo, _underrun(phase="i", ts=2)])
    records = _records(_safe(result))

    assert records[0]["status"] == "schema_hole"
    assert records[0]["reason"] == "unobserved_schema"
    assert "args" not in records[0]
    assert records[1]["status"] == "valid"
    assert records[1]["scope"] == "t"
    assert "sink" not in records[1]
    assert "counter" not in records[1]
    assert b"PRIVATE_FIFO" not in (result.safe_json or b"")


def test_marker_policy_is_exact_unique_bounded_and_phase_compatible() -> None:
    """Markers match exact caller names only and accept only controlled R/I/i phases."""
    module = _projector()
    for phase, scope in (("R", None), ("I", "g"), ("i", "p")):
        marker = _marker(_MARKERS[0], phase=phase, ts=1)
        if scope is not None:
            marker["s"] = scope
        result = module.project_native_media_trace(
            _raw([marker]),
            marker_names=_MARKERS,
        )
        assert result.metadata.marker_count == 1
        assert result.metadata.marker_args_omitted_count == 1
        record = _records(_safe(result))[0]
        if scope is None:
            assert "scope" not in record
        else:
            assert record["scope"] == scope
        assert "args" not in record
    invalid_marker_names = (
        ("same", "same"),
        ("",),
        ("x" * 129,),
        tuple(f"marker-{index}" for index in range(33)),
        ("non-ascii-é",),
        (_ON_DATA,),
        ("WebAudioMediaStreamAudioSink::prefix-collision",),
    )
    for markers in invalid_marker_names:
        with pytest.raises(ValueError, match="marker"):
            module.project_native_media_trace(
                _raw([_marker("same-prefix-extra", ts=1)]), marker_names=markers
            )
    no_markers = module.project_native_media_trace(
        _raw([_marker(_MARKERS[0], ts=1)]), marker_names=()
    )
    assert no_markers.metadata.marker_count == 0
    assert no_markers.metadata.omitted_count == 1
    exact = module.project_native_media_trace(
        _raw([_marker("controlled-start-extra", ts=1)]), marker_names=_MARKERS
    )
    assert exact.metadata.marker_count == 0
    assert exact.metadata.omitted_count == 1
    for bad_marker in (
        _marker(_MARKERS[0], phase="X", ts=1),
        {**_marker(_MARKERS[0], ts=1), "cat": "wrong"},
        {**_marker(_MARKERS[0], phase="I", ts=1), "s": "x"},
        {**_marker(_MARKERS[0], ts=1), "PRIVATE_MARKER_TOP": "PRIVATE_TOP"},
    ):
        result = module.project_native_media_trace(
            _raw([bad_marker]), marker_names=_MARKERS
        )
        assert result.metadata.marker_count == 0
        assert result.metadata.schema_hole_count == 1
        assert b"PRIVATE_MARKER_TOP" not in (result.safe_json or b"")
        assert b"PRIVATE_TOP" not in (result.safe_json or b"")


@pytest.mark.parametrize(
    ("raw", "failure"),
    [
        (b"\xff", "invalid_utf8"),
        (b"{", "invalid_json"),
        (b'{"traceEvents":[],"traceEvents":[]}', "duplicate_key"),
        (b'{"traceEvents":[{"args":{"x":1,"x":2}}]}', "duplicate_key"),
        (b'{"traceEvents":[{"id2":{"x":1,"x":2}}]}', "duplicate_key"),
        (b'{"traceEvents":[],"bad":NaN}', "invalid_json"),
        (b'{"traceEvents":[],"bad":Infinity}', "invalid_json"),
        (b"[]", "invalid_root"),
        (b'{"traceEvents":{}}', "invalid_trace_events"),
    ],
)
def test_malformed_framing_is_unavailable_with_fixed_metadata(
    raw: bytes, failure: str
) -> None:
    """Strict parsing rejects malformed framing without partial safe bytes."""
    result = _projector().project_native_media_trace(raw, marker_names=_MARKERS)
    assert result.safe_json is None
    assert result.metadata.failure_category == failure
    assert result.metadata.failure_message == failure
    assert result.metadata.output_sha256 is None


def test_excessively_nested_json_returns_fixed_unavailable_metadata() -> None:
    """Decoder recursion exhaustion is contained without retaining raw bytes."""
    raw = b'{"traceEvents":[' + b"[" * 10_000 + b"0" + b"]" * 10_000 + b"]}"
    result = _projector().project_native_media_trace(raw, marker_names=_MARKERS)

    assert result.safe_json is None
    assert result.metadata.failure_category == "invalid_json"
    assert result.metadata.failure_message == "invalid_json"
    assert result.metadata.output_sha256 is None


def test_numeric_type_and_range_deviations_are_schema_holes() -> None:
    """Structural and argument numerics reject booleans, negatives, and unsafe values."""
    counter_value_float = _counter({"opaque": 1})
    counter_value_float["args"] = {"value": 1.5}
    cases = [
        {**_complete(_ON_DATA_LOCK, {}), "pid": True},
        {**_complete(_ON_DATA_LOCK, {}), "tid": _SAFE_INTEGER + 1},
        {**_complete(_ON_DATA_LOCK, {}), "ts": -1},
        {**_complete(_ON_DATA_LOCK, {}), "tts": "1"},
        {**_complete(_ON_DATA_LOCK, {}), "dur": -1},
        _complete(_ON_DATA, {"this": "p", "frames": -1}),
        _complete(_PROVIDE_LOCK, {"delay (frames)": 1.5}),
        counter_value_float,
        {**_underrun(), "s": "x"},
    ]
    result = _project(cases)
    records = _records(_safe(result))
    assert len(records) == len(cases)
    assert all(record["status"] == "schema_hole" for record in records)
    assert result.metadata.schema_hole_count == len(cases)


def test_source_supported_phase_compatibility_and_float_layover_are_preserved() -> None:
    """Supported unobserved phase variants stay narrow and finite float layover is safe."""
    valid_float = _complete(
        _PROVIDE_2,
        {"delay (frames)": 0, "layover_delay (ms)": 1.25},
    )
    bad_complete = {**_complete(_ON_DATA_LOCK, {}), "ph": "I"}
    bad_counter = {**_counter({"opaque": 1}), "ph": "X"}
    result = _project([valid_float, _underrun(phase="i"), bad_complete, bad_counter])
    records = _records(_safe(result))
    assert records[0]["status"] == "valid"
    assert cast("dict[str, object]", records[0]["args"])["layover_delay (ms)"] == 1.25
    assert records[1]["status"] == "valid"
    assert records[2]["status"] == "schema_hole"
    assert records[3]["status"] == "schema_hole"


def test_thread_time_is_optional_but_typed_when_present() -> None:
    """Chrome 149 omits thread time from an occasional event; that alone is no hole."""
    timeless = [
        {key: value for key, value in event.items() if key not in {"tts", "tdur"}}
        for event in (
            _complete(_PROVIDE_2, {"delay (frames)": 0, "layover_delay (ms)": 0}),
            _counter({"opaque": 1}),
            _underrun(),
        )
    ]
    bad_tdur = {**_complete(_ON_DATA_LOCK, {}), "tdur": "1"}
    result = _project([*timeless, bad_tdur])
    records = _records(_safe(result))
    assert [record["status"] for record in records] == [
        "valid",
        "valid",
        "valid",
        "schema_hole",
    ]
    assert all("tts" not in record and "tdur" not in record for record in records[:3])
    assert records[3]["reason"] == "invalid_type"
    assert result.metadata.valid_count == 3


def test_opaque_id2_bounds_produce_holes_without_raw_layout() -> None:
    """Opaque identifiers exceeding depth, node, key, or canonical caps become holes."""
    module = _projector()
    cases: list[tuple[dict[str, object], _Limits]] = [
        ({"a": {"b": {"c": {"d": {"e": 1}}}}}, module.ProjectionLimits()),
        ({"a": list(range(65))}, module.ProjectionLimits()),
        ({"k" * 129: 1}, module.ProjectionLimits()),
        ({"a": "v" * 129}, module.ProjectionLimits()),
        ({"a": "v" * 128}, module.ProjectionLimits(max_canonical_id2_bytes=16)),
    ]
    for id2, limits in cases:
        result = _project([_counter(id2)], limits=limits)
        record = _records(_safe(result))[0]
        assert record["status"] == "schema_hole"
        assert record["reason"] == "identifier_bound"
        encoded = result.safe_json or b""
        assert b'"id2"' not in encoded
        assert b'"opaque"' not in encoded


def test_limits_are_frozen_defaults_and_may_only_tighten() -> None:
    """Projection limits expose fixed maxima and reject widening or invalid values."""
    module = _projector()
    limits = module.ProjectionLimits()
    defaults = {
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
    assert {name: getattr(limits, name) for name in defaults} == defaults
    with pytest.raises(FrozenInstanceError):
        limits.max_events = 1
    for name, maximum in defaults.items():
        with pytest.raises(ValueError, match=name):
            module.ProjectionLimits(**{name: maximum + 1})
    with pytest.raises(ValueError, match="max_aliases"):
        module.ProjectionLimits(max_aliases=0)


@pytest.mark.parametrize("bound", ["input", "events", "aliases", "output"])
def test_runtime_limits_fail_closed_without_partial_output(bound: str) -> None:
    """Input, event, alias, and encoded-output growth return unavailable bytes."""
    module = _projector()
    events = [_complete(_ON_DATA_LOCK, {}, ts=index + 1) for index in range(3)]
    if bound == "input":
        limits = module.ProjectionLimits(max_input_bytes=8)
        failure = "input_limit"
    elif bound == "events":
        limits = module.ProjectionLimits(max_events=2)
        failure = "event_limit"
    elif bound == "aliases":
        events = [
            _complete(_ON_DATA, {"this": f"private-{index}", "frames": 1}, ts=index + 1)
            for index in range(3)
        ]
        limits = module.ProjectionLimits(max_aliases=2)
        failure = "alias_limit"
    else:
        limits = module.ProjectionLimits(max_output_bytes=32)
        failure = "output_limit"
    result = _project(events, limits=limits)
    assert result.safe_json is None
    assert result.metadata.failure_category == failure
    assert result.metadata.failure_message == failure
    assert result.metadata.output_sha256 is None
    assert "private-" not in repr(result.metadata)


def test_omission_details_are_bounded_while_aggregates_reconcile_all_input() -> None:
    """Detail truncation retains reason count and first/last ordinals without names."""
    module = _projector()
    private_names = [f"PRIVATE_UNKNOWN_{index}" for index in range(5)]
    events = [{**_complete(_ON_DATA_LOCK, {}), "name": name} for name in private_names]
    result = _project(
        events,
        limits=module.ProjectionLimits(max_omission_details=2),
    )
    projected = _safe(result)
    omissions = cast("dict[str, object]", projected["omissions"])
    details = cast("list[dict[str, object]]", omissions["details"])
    aggregates = cast("dict[str, dict[str, object]]", omissions["aggregates"])
    assert details == [
        {"ordinal": 0, "reason": "unknown_event"},
        {"ordinal": 1, "reason": "unknown_event"},
    ]
    assert aggregates["unknown_event"] == {
        "count": 5,
        "first_ordinal": 0,
        "last_ordinal": 4,
    }
    encoded = result.safe_json or b""
    assert all(name.encode() not in encoded for name in private_names)
    assert result.metadata.input_count == result.metadata.omitted_count == 5


def test_result_metadata_and_safe_bytes_are_immutable_and_repr_private() -> None:
    """Frozen results hide safe bytes and expose no persistence or raw alias mapping."""
    result = _project([_complete(_ON_DATA, {"this": "PRIVATE", "frames": 1})])
    assert result.safe_json is not None
    assert (result.safe_json or b"").decode() not in repr(result)
    with pytest.raises(FrozenInstanceError):
        result.safe_json = b"replacement"
    with pytest.raises(FrozenInstanceError):
        result.metadata.failure_category = "replacement"
    assert "PRIVATE" not in repr(result.metadata)


def test_projector_surface_has_no_persistence_logging_or_sut_dependency() -> None:
    """Privacy projection stays a pure dependency-neutral byte transformation."""
    spec = importlib.util.find_spec(_MODULE)
    assert spec is not None, f"missing {_MODULE}"
    assert spec.origin is not None
    tree = ast.parse(Path(spec.origin).read_text(encoding="utf-8"))
    imported_roots = {
        alias.name.split(".", 1)[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    } | {
        node.module.split(".", 1)[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module is not None
    }
    assert not imported_roots & {
        "httpx",
        "logging",
        "os",
        "pathlib",
        "requests",
        "socket",
        "subprocess",
        "therapy",
    }
    imported_modules = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    } | {
        node.module
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module is not None
    }
    assert not any(
        module == "tests.suites" or module.startswith("tests.suites.")
        for module in imported_modules
    )
    callable_names = {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    assert not callable_names & {"save", "write", "persist", "log"}
