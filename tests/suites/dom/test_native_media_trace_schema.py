"""Standalone schema inventory for Chromium's synthetic media-stream sink trace."""

from __future__ import annotations

import importlib
import json
import math
from collections import Counter
from collections.abc import Callable
from typing import Final, Protocol, cast
from uuid import uuid4

from playwright.sync_api import Page

from tests.utils.deadline import fail_after

_OUTER_DEADLINE_SECONDS: Final = 20.0
_CLEANUP_DEADLINE_SECONDS: Final = 5.0
_COLLECTOR_MODULE: Final = "tests.utils.native_trace"
_ON_DATA: Final = "WebAudioMediaStreamAudioSink::OnData"
_PROVIDE_INPUT: Final = "WebAudioMediaStreamAudioSink::ProvideInput"
_PREFIX: Final = "WebAudioMediaStreamAudioSink"
_EVENT_NAMES: Final = (
    _ON_DATA,
    "WebAudioMediaStreamAudioSink::OnData under lock",
    "WebAudioMediaStreamAudioSink::OnData FIFO full",
    _PROVIDE_INPUT,
    "WebAudioMediaStreamAudioSink::ProvideInput under lock",
    "WebAudioMediaStreamAudioSink::ProvideInput 2",
    "WebAudioMediaStreamAudioSink::ProvideInput underrun",
    "WebAudioMediaStreamAudioSink fifo space",
)
_RANGE_KEYS: Final = {
    "frames",
    "delay (frames)",
    "layover_delay (ms)",
    "frames missing",
}
_IDENTIFIER_KEYS: Final = {"this", "pointer", "id", "id2", "pid", "tid"}
_MAX_KEYS: Final = 64
_MAX_FIELD_LENGTH: Final = 128
_MAX_DISTINCT_IDENTIFIERS: Final = 256
_SINK_SOURCE_SHA256: Final = (
    "3f86c65becc0925b45e92167c4c3cb77aa740e2bb9e10810a17f22585ffe8614"
)
_CATEGORY_SOURCE_SHA256: Final = (
    "c002b0d2efe68f9de45ae6805203f395b306165461383a7c813971c0486b1189"
)

type Event = dict[str, object]


class _Cdp(Protocol):
    """Typed public CDP commands used before collector ownership begins."""

    def send(
        self, method: str, params: dict[str, object] | None = None
    ) -> dict[str, object]: ...


class _Metadata(Protocol):
    categories: tuple[str, ...]
    completion_count: int
    chunks_read: int
    decoded_bytes: int
    eof_received: bool
    schema: str | None
    data_loss_occurred: bool | None
    failure_category: str | None
    cleanup_errors: tuple[str, ...]


class _Result(Protocol):
    raw_json: bytes | None
    metadata: _Metadata


class _Collector(Protocol):
    def start(self) -> None: ...

    def finish(self) -> _Result: ...


class _CollectorFactory(Protocol):
    def __call__(self, page: object, session: object) -> _Collector: ...


class _CollectorModule(Protocol):
    NativeTraceCollector: _CollectorFactory


def _collector_module() -> _CollectorModule:
    """Import the verified supporting collector without host namespace noise."""
    return cast("_CollectorModule", importlib.import_module(_COLLECTOR_MODULE))


def _mapping(value: object, label: str) -> dict[str, object]:
    """Validate a string-keyed mapping without exposing its contents on failure."""
    if not isinstance(value, dict):
        raise AssertionError(f"{label} is not an object")
    raw = cast("dict[object, object]", value)
    if not all(isinstance(key, str) for key in raw):
        raise AssertionError(f"{label} has a non-string key")
    return cast("dict[str, object]", raw)


def _events(raw_json: bytes) -> list[Event]:
    """Decode the collector's already-validated trace framing."""
    payload: object = json.loads(raw_json)
    root = _mapping(payload, "trace root")
    raw_events = root.get("traceEvents")
    if not isinstance(raw_events, list):
        raise AssertionError("traceEvents is not a list")
    events: list[Event] = []
    for index, raw_event in enumerate(cast("list[object]", raw_events)):
        events.append(_mapping(raw_event, f"trace event {index}"))
    return events


def _type_name(value: object) -> str:
    """Return a bounded JSON-oriented type name without retaining a value."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "float"
    if isinstance(value, str):
        return "str"
    if isinstance(value, list):
        return "list"
    if isinstance(value, dict):
        return "object"
    return "other"


def _finite_number(value: object) -> float | None:
    """Return a finite number, excluding booleans."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) else None


def _marker_window(
    events: list[Event], start_marker: str, end_marker: str
) -> tuple[list[Event], int]:
    """Return the ordered same-process controlled-marker window and its PID type."""
    starts = [event for event in events if event.get("name") == start_marker]
    ends = [event for event in events if event.get("name") == end_marker]
    if len(starts) != 1 or len(ends) != 1:
        raise AssertionError("controlled markers are not unique")
    start = starts[0]
    end = ends[0]
    start_pid = start.get("pid")
    end_pid = end.get("pid")
    start_ts = _finite_number(start.get("ts"))
    end_ts = _finite_number(end.get("ts"))
    start_cat = start.get("cat")
    end_cat = end.get("cat")
    marker_categories_valid = (
        isinstance(start_cat, str)
        and "blink.user_timing" in start_cat.split(",")
        and isinstance(end_cat, str)
        and "blink.user_timing" in end_cat.split(",")
    )
    if (
        start_ts is None
        or end_ts is None
        or start_ts >= end_ts
        or isinstance(start_pid, bool)
        or not isinstance(start_pid, int)
        or isinstance(end_pid, bool)
        or not isinstance(end_pid, int)
        or start_pid != end_pid
        or not marker_categories_valid
    ):
        raise AssertionError("controlled markers lack ordered same-process timestamps")
    window = [
        event
        for event in events
        if event.get("pid") == start_pid
        and (timestamp := _finite_number(event.get("ts"))) is not None
        and start_ts <= timestamp <= end_ts
    ]
    return window, start_pid


def _schema_inventory(events: list[Event]) -> dict[str, object]:
    """Group bounded inventories by the eight source-pinned exact names."""
    counts = Counter(
        name
        for event in events
        if isinstance((name := event.get("name")), str) and name in _EVENT_NAMES
    )
    nonmatching = sum(event.get("name") not in _EVENT_NAMES for event in events)
    unknown_prefix = sum(
        isinstance(name := event.get("name"), str)
        and name.startswith(_PREFIX)
        and name not in _EVENT_NAMES
        for event in events
    )
    return {
        "exact_events": {
            name: {
                "count": counts[name],
                **_event_inventory(
                    [event for event in events if event.get("name") == name]
                ),
            }
            for name in _EVENT_NAMES
        },
        "omissions": {
            "nonmatching_events": nonmatching,
            "unknown_prefix_events": unknown_prefix,
        },
    }


def _event_inventory(events: list[Event]) -> dict[str, object]:
    """Inventory keys and safe values for one exact native event name."""
    top_types: dict[str, set[str]] = {}
    arg_types: dict[str, set[str]] = {}
    ranges: dict[str, tuple[float, float]] = {}
    identifiers: dict[str, tuple[set[str], list[object]]] = {}
    omissions = {
        "free_text_values": 0,
        "unexpected_complex_values": 0,
        "overlong_or_excess_keys": 0,
        "excess_identifier_values": 0,
    }

    def note_identifier(scope: str, value: object) -> None:
        types, distinct = identifiers.setdefault(scope, (set(), []))
        types.add(_type_name(value))
        if not any(value == existing for existing in distinct):
            if len(distinct) < _MAX_DISTINCT_IDENTIFIERS:
                distinct.append(value)
            else:
                omissions["excess_identifier_values"] += 1

    for event in events:
        for key, value in event.items():
            if len(key) > _MAX_FIELD_LENGTH or (
                key not in top_types and len(top_types) >= _MAX_KEYS
            ):
                omissions["overlong_or_excess_keys"] += 1
                continue
            top_types.setdefault(key, set()).add(_type_name(value))
            if key.lower() in _IDENTIFIER_KEYS:
                note_identifier(f"top.{key}", value)
            elif isinstance(value, str) and key != "name":
                omissions["free_text_values"] += 1
            elif isinstance(value, (dict, list)) and key != "args":
                omissions["unexpected_complex_values"] += 1
        raw_args = event.get("args")
        if not isinstance(raw_args, dict):
            continue
        args = _mapping(cast("object", raw_args), "trace args")
        for key, value in args.items():
            if len(key) > _MAX_FIELD_LENGTH or (
                key not in arg_types and len(arg_types) >= _MAX_KEYS
            ):
                omissions["overlong_or_excess_keys"] += 1
                continue
            arg_types.setdefault(key, set()).add(_type_name(value))
            if key.lower() in _IDENTIFIER_KEYS:
                note_identifier(f"args.{key}", value)
            elif key in _RANGE_KEYS:
                number = _finite_number(value)
                if number is not None:
                    minimum, maximum = ranges.get(key, (number, number))
                    ranges[key] = (min(minimum, number), max(maximum, number))
            elif isinstance(value, str):
                omissions["free_text_values"] += 1
            elif isinstance(value, (dict, list)):
                omissions["unexpected_complex_values"] += 1

    return {
        "top_level_key_types": {
            key: sorted(types) for key, types in sorted(top_types.items())
        },
        "argument_key_types": {
            key: sorted(types) for key, types in sorted(arg_types.items())
        },
        "numeric_ranges": {
            key: {"min": values[0], "max": values[1]}
            for key, values in sorted(ranges.items())
        },
        "identifier_inventory": {
            key: {"types": sorted(types), "distinct_count": len(distinct)}
            for key, (types, distinct) in sorted(identifiers.items())
        },
        "omissions": omissions,
    }


def test_synthetic_media_stream_sink_exports_a_privacy_safe_schema_inventory(
    load_ui: Callable[..., Page],
) -> None:
    """Inventory native sink schema from a live synthetic graph, without the app."""
    page = load_ui()
    native_trace = _collector_module()
    assert _finite_number(128) == 128.0
    assert _finite_number(2**100000) is None
    start_marker = f"native-media-schema-start-{uuid4().hex}"
    end_marker = f"native-media-schema-end-{uuid4().hex}"
    cleanup: dict[str, object] | None = None
    primary: BaseException | None = None
    collector: _Collector | None = None
    trace_finished = False
    graph_state: dict[str, object] | None = None
    analyser_peak: float | None = None
    final_output: dict[str, object] | None = None
    try:
        with fail_after(_OUTER_DEADLINE_SECONDS, "synthetic native media schema"):
            session = page.context.new_cdp_session(page)
            version = _mapping(
                cast("_Cdp", session).send("Browser.getVersion"), "version"
            )
            product = version.get("product")
            revision = version.get("revision")
            protocol_version = version.get("protocolVersion")
            assert isinstance(product, str)
            assert 0 < len(product) <= 128
            assert isinstance(revision, str)
            assert len(revision) <= 128
            assert isinstance(protocol_version, str)
            assert len(protocol_version) <= 32
            product_parts = product.split("/", 1)
            major_text = (
                product_parts[1].split(".", 1)[0] if len(product_parts) == 2 else ""
            )
            if not major_text.isdigit() or int(major_text) != 149:
                raise AssertionError("schema inventory requires Chromium major 149")
            collector = native_trace.NativeTraceCollector(page, session)
            collector.start()
            page.evaluate("name => performance.mark(name)", start_marker)
            graph_raw: object = page.evaluate(
                """async () => {
                  const graph = {};
                  window.__nativeSchemaGraph = graph;
                  graph.producerContext = new AudioContext({ sampleRate: 16000 });
                  graph.consumerContext = new AudioContext({ sampleRate: 16000 });
                  graph.constant = new ConstantSourceNode(
                    graph.producerContext,
                    { offset: 0.125 },
                  );
                  graph.mediaDestination =
                    graph.producerContext.createMediaStreamDestination();
                  graph.track = graph.mediaDestination.stream.getAudioTracks()[0];
                  graph.mediaSource = graph.consumerContext.createMediaStreamSource(
                    graph.mediaDestination.stream,
                  );
                  graph.analyser = graph.consumerContext.createAnalyser();
                  graph.analyser.fftSize = 2048;
                  graph.zeroGain = new GainNode(graph.consumerContext, { gain: 0 });
                  graph.constant.connect(graph.mediaDestination);
                  graph.mediaSource.connect(graph.analyser);
                  graph.analyser.connect(graph.zeroGain);
                  graph.zeroGain.connect(graph.consumerContext.destination);
                  await Promise.all([
                    graph.producerContext.resume(), graph.consumerContext.resume(),
                  ]);
                  graph.constant.start();
                  const samples = new Float32Array(graph.analyser.fftSize);
                  window.__nativeSchemaAnalyserPeak = () => {
                    graph.analyser.getFloatTimeDomainData(samples);
                    let peak = 0;
                    for (const sample of samples) peak = Math.max(peak, Math.abs(sample));
                    return peak;
                  };
                  return {
                    producerRate: graph.producerContext.sampleRate,
                    consumerRate: graph.consumerContext.sampleRate,
                    producerState: graph.producerContext.state,
                    consumerState: graph.consumerContext.state,
                    trackCount: graph.mediaDestination.stream.getAudioTracks().length,
                    trackReadyState: graph.track?.readyState ?? null,
                    trackEnabled: graph.track?.enabled ?? null,
                  };
                }"""
            )
            graph = _mapping(graph_raw, "graph state")
            graph_state = graph
            assert graph["producerRate"] == 16000
            assert graph["consumerRate"] == 16000
            assert graph["producerState"] == "running"
            assert graph["consumerState"] == "running"
            assert graph["trackCount"] == 1
            assert graph["trackReadyState"] == "live"
            assert graph["trackEnabled"] is True
            page.wait_for_function(
                "() => window.__nativeSchemaAnalyserPeak() > 0.05",
                timeout=5000,
                polling=20,
            )
            peak: object = page.evaluate("() => window.__nativeSchemaAnalyserPeak()")
            assert isinstance(peak, (int, float))
            assert peak > 0.05
            analyser_peak = float(peak)
            page.evaluate("name => performance.mark(name)", end_marker)
            result = collector.finish()
            trace_finished = True
            assert result.raw_json is not None, result.metadata
            assert result.metadata.failure_category is None
            assert result.metadata.completion_count == 1
            assert result.metadata.chunks_read > 0
            assert result.metadata.decoded_bytes == len(result.raw_json)
            assert result.metadata.eof_received is True
            assert result.metadata.schema == "traceEvents"
            assert result.metadata.data_loss_occurred is False
            assert result.metadata.cleanup_errors == ()
            events = _events(result.raw_json)
            window, _pid = _marker_window(events, start_marker, end_marker)
            on_data_count = sum(event.get("name") == _ON_DATA for event in window)
            provide_count = sum(event.get("name") == _PROVIDE_INPUT for event in window)
            assert on_data_count > 0
            assert provide_count > 0
            inventory = _schema_inventory(window)
            final_output = {
                "schema": "native-media-schema-inventory-v1",
                "browser": {
                    "product": product,
                    "revision": revision,
                    "protocol_version": protocol_version,
                    "source_sha256": {
                        "webaudio_sink": _SINK_SOURCE_SHA256,
                        "category_filter": _CATEGORY_SOURCE_SHA256,
                    },
                },
                "markers": {"start": 1, "end": 1, "ordered_same_pid": True},
                "collector": {
                    "categories": list(result.metadata.categories),
                    "completion_count": result.metadata.completion_count,
                    "chunks_read": result.metadata.chunks_read,
                    "decoded_bytes": result.metadata.decoded_bytes,
                    "eof_received": result.metadata.eof_received,
                    "schema": result.metadata.schema,
                    "data_loss_occurred": result.metadata.data_loss_occurred,
                    "cleanup_errors": len(result.metadata.cleanup_errors),
                },
                **inventory,
            }
    except BaseException as error:
        primary = error
        raise
    finally:
        try:
            with fail_after(
                _CLEANUP_DEADLINE_SECONDS, "synthetic native media cleanup"
            ):
                collector_cleanup_error: BaseException | None = None
                if collector is not None and not trace_finished:
                    try:
                        collector.finish()
                    except BaseException as error:
                        collector_cleanup_error = error
                cleanup_raw: object = page.evaluate(
                    """async () => {
                      const graph = window.__nativeSchemaGraph;
                      if (!graph) return { stopped: 0, disconnected: 0, tracks: 0, closed: 0, errors: 0 };
                      const result = { stopped: 0, disconnected: 0, tracks: 0, closed: 0, errors: 0 };
                      try { if (graph.constant) { graph.constant.stop(); result.stopped += 1; } } catch (_error) { result.errors += 1; }
                      for (const node of [graph.constant, graph.mediaDestination,
                        graph.mediaSource, graph.analyser, graph.zeroGain].filter(Boolean)) {
                        try { node.disconnect(); result.disconnected += 1; } catch (_error) { result.errors += 1; }
                      }
                      try { if (graph.track) { graph.track.stop(); result.tracks += 1; } } catch (_error) { result.errors += 1; }
                      for (const context of [graph.producerContext, graph.consumerContext].filter(Boolean)) {
                        try { await context.close(); result.closed += 1; } catch (_error) { result.errors += 1; }
                      }
                      result.trackReadyState = graph.track?.readyState ?? null;
                      result.contextStates = [
                        graph.producerContext?.state ?? null,
                        graph.consumerContext?.state ?? null,
                      ];
                      return result;
                    }"""
                )
                cleanup = _mapping(cleanup_raw, "graph cleanup")
                if collector_cleanup_error is not None:
                    raise collector_cleanup_error
        except BaseException as cleanup_error:
            if primary is not None:
                primary.add_note(
                    f"bounded cleanup failed: {type(cleanup_error).__name__}"
                )
            else:
                raise
        if primary is not None and cleanup is not None and cleanup.get("errors") != 0:
            primary.add_note("graph cleanup reported a bounded failure")

    assert cleanup is not None
    assert cleanup["stopped"] == 1
    assert cleanup["disconnected"] == 5
    assert cleanup["tracks"] == 1
    assert cleanup["closed"] == 2
    assert cleanup["errors"] == 0
    assert cleanup["trackReadyState"] == "ended"
    assert cleanup["contextStates"] == ["closed", "closed"]
    assert final_output is not None
    assert graph_state is not None
    assert analyser_peak is not None
    final_output["graph"] = {
        "producer_rate": graph_state["producerRate"],
        "consumer_rate": graph_state["consumerRate"],
        "producer_state": graph_state["producerState"],
        "consumer_state": graph_state["consumerState"],
        "track_count": graph_state["trackCount"],
        "track_ready_state": graph_state["trackReadyState"],
        "track_enabled": graph_state["trackEnabled"],
        "analyser_peak": analyser_peak,
        "admission_threshold": 0.05,
    }
    final_output["cleanup"] = {
        "stopped": cleanup["stopped"],
        "disconnected": cleanup["disconnected"],
        "tracks": cleanup["tracks"],
        "closed": cleanup["closed"],
        "errors": cleanup["errors"],
        "track_ready_state": cleanup["trackReadyState"],
        "context_states": cleanup["contextStates"],
    }
    encoded_inventory = json.dumps(final_output, sort_keys=True, separators=(",", ":"))
    assert len(encoded_inventory.encode("utf-8")) <= 65_536
    print(f"SCHEMA_INVENTORY {encoded_inventory}")
