"""Live blank-page collector-to-projector compatibility observation."""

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

_BODY_SECONDS: Final = 20.0
_CLEANUP_SECONDS: Final = 5.0
_OUTPUT_CAP: Final = 1_048_576
_COLLECTOR_MODULE: Final = "tests.utils.native_trace"
_PROJECTOR_MODULE: Final = "tests.utils.native_media_trace_projection"
_ON_DATA: Final = "WebAudioMediaStreamAudioSink::OnData"
_PROVIDE: Final = "WebAudioMediaStreamAudioSink::ProvideInput"
_COUNTER: Final = "WebAudioMediaStreamAudioSink fifo space"
_FIFO_FULL: Final = "WebAudioMediaStreamAudioSink::OnData FIFO full"
_KNOWN: Final = (
    _ON_DATA,
    "WebAudioMediaStreamAudioSink::OnData under lock",
    _PROVIDE,
    "WebAudioMediaStreamAudioSink::ProvideInput under lock",
    "WebAudioMediaStreamAudioSink::ProvideInput 2",
    "WebAudioMediaStreamAudioSink::ProvideInput underrun",
    _COUNTER,
)
_SLICES: Final = frozenset(_KNOWN) - {_COUNTER, "WebAudioMediaStreamAudioSink::ProvideInput underrun"}

type Record = dict[str, object]


class _CollectorMetadata(Protocol):
    categories: tuple[str, ...]
    completion_count: int
    data_loss_occurred: bool | None
    chunks_read: int
    decoded_bytes: int
    eof_received: bool
    schema: str | None
    failure_category: str | None
    cleanup_errors: tuple[str, ...]


class _CollectorResult(Protocol):
    raw_json: bytes | None
    metadata: _CollectorMetadata


class _Collector(Protocol):
    def start(self) -> None: ...

    def finish(self) -> _CollectorResult: ...


class _CollectorFactory(Protocol):
    def __call__(self, page: object, session: object) -> _Collector: ...


class _CollectorModule(Protocol):
    NativeTraceCollector: _CollectorFactory


class _Limits(Protocol):
    max_output_bytes: int


class _LimitsFactory(Protocol):
    def __call__(self, **kwargs: object) -> _Limits: ...


class _ProjectionMetadata(Protocol):
    policy_version: str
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


class _ProjectionResult(Protocol):
    safe_json: bytes | None
    metadata: _ProjectionMetadata


class _Project(Protocol):
    def __call__(
        self,
        raw_json: bytes,
        *,
        marker_names: tuple[str, ...],
        limits: _Limits | None = None,
    ) -> _ProjectionResult: ...


class _ProjectorModule(Protocol):
    ProjectionLimits: _LimitsFactory
    project_native_media_trace: _Project


class _Cdp(Protocol):
    def send(
        self, method: str, params: dict[str, object] | None = None
    ) -> dict[str, object]: ...


def _mapping(value: object, label: str) -> dict[str, object]:
    """Validate a string-keyed object without exposing contents on failure."""
    if not isinstance(value, dict):
        raise AssertionError(f"{label} is not an object")
    raw = cast("dict[object, object]", value)
    if not all(isinstance(key, str) for key in raw):
        raise AssertionError(f"{label} has non-string keys")
    return cast("dict[str, object]", raw)


def _events(raw_json: bytes) -> list[Record]:
    root = _mapping(json.loads(raw_json), "trace root")
    raw_events = root.get("traceEvents")
    if not isinstance(raw_events, list):
        raise AssertionError("traceEvents is not a list")
    return [
        _mapping(event, "trace event") for event in cast("list[object]", raw_events)
    ]


def _safe_projection(raw_json: bytes) -> tuple[dict[str, object], list[Record]]:
    root = _mapping(json.loads(raw_json), "safe projection")
    raw_records = root.get("records")
    if not isinstance(raw_records, list):
        raise AssertionError("safe records is not a list")
    records = [
        _mapping(record, "safe record") for record in cast("list[object]", raw_records)
    ]
    return root, records


def _safe_metadata(metadata: _ProjectionMetadata) -> dict[str, object]:
    return {
        "policy_version": metadata.policy_version,
        "input_sha256": metadata.input_sha256,
        "output_sha256": metadata.output_sha256,
        "input_bytes": metadata.input_bytes,
        "output_bytes": metadata.output_bytes,
        "input_count": metadata.input_count,
        "valid_count": metadata.valid_count,
        "marker_count": metadata.marker_count,
        "schema_hole_count": metadata.schema_hole_count,
        "omitted_count": metadata.omitted_count,
        "sink_alias_count": metadata.sink_alias_count,
        "counter_alias_count": metadata.counter_alias_count,
        "root_extra_count": metadata.root_extra_count,
        "marker_args_omitted_count": metadata.marker_args_omitted_count,
        "failure_category": metadata.failure_category,
        "failure_message": metadata.failure_message,
    }


def _is_expected_hole(event: Record) -> bool:
    """Whether the projection rightly keeps no more than the outline of a known event.

    A starved consumer fills the sink's FIFO, which has no projected schema. And Chrome exports a
    slice that began and ended on the same clock tick as an instant.
    """
    name = event.get("name")
    return name == _FIFO_FULL or name in _SLICES and event.get("ph") == "I"


def _privacy_and_counts(
    raw_events: list[Record], safe_records: list[Record], safe_bytes: bytes
) -> tuple[dict[str, bool], dict[str, bool], dict[str, int], dict[str, int]]:
    """Collapse raw identity comparisons into fixed booleans and known-name counts."""
    safe_by_ordinal = {
        ordinal: record
        for record in safe_records
        if isinstance((ordinal := record.get("ordinal")), int)
        and not isinstance(ordinal, bool)
    }
    raw_counts = Counter(
        name
        for event in raw_events
        if isinstance((name := event.get("name")), str) and name in _KNOWN and not _is_expected_hole(event)
    )
    projected_counts = Counter(
        name
        for record in safe_records
        if record.get("status") == "valid"
        and isinstance((name := record.get("name")), str)
        and name in _KNOWN
    )
    sink_aliases: dict[tuple[int, str], set[str]] = {}
    sink_occurrences: Counter[tuple[int, str]] = Counter()
    counter_aliases: dict[tuple[int, bytes], set[str]] = {}
    counter_occurrences: Counter[tuple[int, bytes]] = Counter()
    private_values: list[bytes] = []
    raw_sink_identifiers_observed = False
    raw_counter_identifiers_observed = False
    pointer_pids: dict[str, set[int]] = {}

    def note_id2_string_leaves(value: object) -> None:
        stack: list[tuple[object, int]] = [(value, 1)]
        visited = 0
        while stack and visited < 64:
            current, depth = stack.pop()
            visited += 1
            if isinstance(current, str):
                private_values.append(current.encode())
            elif depth < 4 and isinstance(current, list):
                stack.extend(
                    (item, depth + 1) for item in cast("list[object]", current)
                )
            elif depth < 4 and isinstance(current, dict):
                raw = cast("dict[object, object]", current)
                stack.extend((item, depth + 1) for item in raw.values())

    for ordinal, event in enumerate(raw_events):
        name = event.get("name")
        args = event.get("args")
        pid = event.get("pid")
        projected = safe_by_ordinal.get(ordinal)
        if (
            not isinstance(args, dict)
            or not isinstance(pid, int)
            or isinstance(pid, bool)
        ):
            continue
        safe_args = cast("dict[object, object]", args)
        if name in {_ON_DATA, _PROVIDE}:
            pointer = safe_args.get("this")
            alias = projected.get("sink") if projected is not None else None
            if isinstance(pointer, str):
                raw_sink_identifiers_observed = True
                pointer_pids.setdefault(pointer, set()).add(pid)
                private_values.append(pointer.encode())
            if isinstance(pointer, str) and isinstance(alias, str):
                key = (pid, pointer)
                sink_aliases.setdefault(key, set()).add(alias)
                sink_occurrences[key] += 1
        elif name == _COUNTER:
            id2 = event.get("id2")
            alias = projected.get("counter") if projected is not None else None
            canonical: bytes | None = None
            if isinstance(id2, dict):
                canonical = json.dumps(
                    id2, ensure_ascii=False, sort_keys=True, separators=(",", ":")
                ).encode()
                raw_counter_identifiers_observed = True
                private_values.append(canonical)
                note_id2_string_leaves(cast("object", id2))
            if canonical is not None and isinstance(alias, str):
                key = (pid, canonical)
                counter_aliases.setdefault(key, set()).add(alias)
                counter_occurrences[key] += 1
    sink_values = [next(iter(values)) for values in sink_aliases.values() if values]
    counter_values = [
        next(iter(values)) for values in counter_aliases.values() if values
    ]
    cross_pid_sets = [pids for pids in pointer_pids.values() if len(pids) > 1]
    privacy = {
        "raw_sink_identifiers_observed": raw_sink_identifiers_observed,
        "raw_counter_identifiers_observed": raw_counter_identifiers_observed,
        "raw_identifiers_absent": all(
            value not in safe_bytes for value in private_values
        ),
    }
    grouping = {
        "projected_sink_aliases_observed": bool(sink_aliases),
        "projected_counter_aliases_observed": bool(counter_aliases),
        "sink_alias_consistent": all(
            len(values) == 1 for values in sink_aliases.values()
        ),
        "sink_alias_distinct": len(set(sink_values)) == len(sink_values),
        "sink_repeat_observed": any(count > 1 for count in sink_occurrences.values()),
        "counter_alias_consistent": all(
            len(values) == 1 for values in counter_aliases.values()
        ),
        "counter_alias_distinct": len(set(counter_values)) == len(counter_values),
        "counter_repeat_observed": any(
            count > 1 for count in counter_occurrences.values()
        ),
        "cross_pid_separated_or_absent": not cross_pid_sets
        or len(set(sink_values)) == len(sink_values),
    }
    return (
        privacy,
        grouping,
        {name: raw_counts[name] for name in _KNOWN},
        {name: projected_counts[name] for name in _KNOWN},
    )


def test_live_native_trace_projects_without_privacy_or_schema_loss(
    load_ui: Callable[..., Page],
) -> None:
    """Collect and project one fresh synthetic native trace entirely in memory."""
    page = load_ui()
    collector_module = cast(
        "_CollectorModule", importlib.import_module(_COLLECTOR_MODULE)
    )
    projector_module = cast(
        "_ProjectorModule", importlib.import_module(_PROJECTOR_MODULE)
    )
    start_marker = f"projection-integration-start-{uuid4().hex}"
    end_marker = f"projection-integration-end-{uuid4().hex}"
    collector: _Collector | None = None
    trace_finished = False
    primary: BaseException | None = None
    cleanup: dict[str, object] | None = None
    prepared_output: dict[str, object] | None = None
    compatibility: dict[str, object] | None = None
    try:
        with fail_after(_BODY_SECONDS, "live collector-to-projector integration"):
            session = page.context.new_cdp_session(page)
            version = _mapping(
                cast("_Cdp", session).send("Browser.getVersion"), "version"
            )
            product = version.get("product")
            revision = version.get("revision")
            protocol = version.get("protocolVersion")
            if not all(
                isinstance(value, str) for value in (product, revision, protocol)
            ):
                raise AssertionError("browser identity fields are unavailable")
            product_text = cast("str", product)
            revision_text = cast("str", revision)
            protocol_text = cast("str", protocol)
            if not (
                0 < len(product_text) <= 128
                and len(revision_text) <= 128
                and len(protocol_text) <= 32
            ):
                raise AssertionError("browser identity fields exceed safe bounds")
            parts = product_text.split("/", 1)
            major = parts[1].split(".", 1)[0] if len(parts) == 2 else ""
            if major != "149":
                raise AssertionError("integration requires Chromium major 149")
            collector = collector_module.NativeTraceCollector(page, session)
            collector.start()
            page.evaluate("name => performance.mark(name)", start_marker)
            graph_raw: object = page.evaluate(
                """async () => {
                  const g = {};
                  window.__projectionGraph = g;
                  g.producer = new AudioContext({ sampleRate: 16000 });
                  g.consumer = new AudioContext({ sampleRate: 16000 });
                  g.constant = new ConstantSourceNode(g.producer, { offset: 0.125 });
                  g.destination = g.producer.createMediaStreamDestination();
                  g.track = g.destination.stream.getAudioTracks()[0];
                  g.source = g.consumer.createMediaStreamSource(g.destination.stream);
                  g.analyser = g.consumer.createAnalyser();
                  g.analyser.fftSize = 2048;
                  g.gain = new GainNode(g.consumer, { gain: 0 });
                  g.constant.connect(g.destination);
                  g.source.connect(g.analyser);
                  g.analyser.connect(g.gain);
                  g.gain.connect(g.consumer.destination);
                  await Promise.all([g.producer.resume(), g.consumer.resume()]);
                  g.constant.start();
                  const samples = new Float32Array(g.analyser.fftSize);
                  window.__projectionPeak = () => {
                    g.analyser.getFloatTimeDomainData(samples);
                    let peak = 0;
                    for (const sample of samples) peak = Math.max(peak, Math.abs(sample));
                    return peak;
                  };
                  return {
                    producerRate: g.producer.sampleRate,
                    consumerRate: g.consumer.sampleRate,
                    producerState: g.producer.state,
                    consumerState: g.consumer.state,
                    trackCount: g.destination.stream.getAudioTracks().length,
                    trackState: g.track?.readyState ?? null,
                    trackEnabled: g.track?.enabled ?? null,
                  };
                }"""
            )
            graph = _mapping(graph_raw, "graph")
            graph_admitted = (
                graph.get("producerRate") == 16000
                and graph.get("consumerRate") == 16000
                and graph.get("producerState") == "running"
                and graph.get("consumerState") == "running"
                and graph.get("trackCount") == 1
                and graph.get("trackState") == "live"
                and graph.get("trackEnabled") is True
            )
            page.wait_for_function(
                "() => window.__projectionPeak() > 0.05",
                timeout=5000,
                polling=20,
            )
            peak_raw: object = page.evaluate("() => window.__projectionPeak()")
            peak = (
                float(peak_raw)
                if isinstance(peak_raw, (int, float))
                and not isinstance(peak_raw, bool)
                and math.isfinite(peak_raw)
                else 0.0
            )
            page.evaluate("name => performance.mark(name)", end_marker)
            trace_result = collector.finish()
            trace_finished = True
            raw_bytes = trace_result.raw_json
            if raw_bytes is None:
                raise AssertionError("collector_raw_unavailable")
            collector_admitted = (
                trace_result.metadata.failure_category is None
                and trace_result.metadata.completion_count == 1
                and trace_result.metadata.data_loss_occurred is False
                and trace_result.metadata.chunks_read > 0
                and trace_result.metadata.decoded_bytes == len(raw_bytes)
                and trace_result.metadata.eof_received is True
                and trace_result.metadata.schema == "traceEvents"
                and trace_result.metadata.cleanup_errors == ()
            )
            limits = projector_module.ProjectionLimits(max_output_bytes=_OUTPUT_CAP)
            projection = projector_module.project_native_media_trace(
                raw_bytes,
                marker_names=(start_marker, end_marker),
                limits=limits,
            )
            safe_bytes = projection.safe_json
            if safe_bytes is None:
                raise AssertionError("projection_unavailable")
            projected, safe_records = _safe_projection(safe_bytes)
            raw_events = _events(raw_bytes)
            privacy, grouping, raw_counts, projected_counts = _privacy_and_counts(
                raw_events, safe_records, safe_bytes
            )
            metadata = projection.metadata
            privacy_gate = all(privacy.values())
            output_bounded = len(safe_bytes) <= _OUTPUT_CAP
            prepared_output = {
                "safe_projection": projected,
                "safe_metadata": _safe_metadata(metadata),
                "browser": {
                    "product": product,
                    "revision": revision,
                    "protocol_version": protocol,
                    "major": 149,
                },
                "graph": {
                    **graph,
                    "analyserPeak": peak,
                    "admissionThreshold": 0.05,
                },
                "native_known_name_counts": raw_counts,
                "projected_known_name_counts": projected_counts,
                "privacy": privacy,
                "grouping": grouping,
            }
            start_records = [
                record
                for record in safe_records
                if record.get("status") == "marker"
                and record.get("name") == start_marker
            ]
            end_records = [
                record
                for record in safe_records
                if record.get("status") == "marker" and record.get("name") == end_marker
            ]
            marker_window_ok = False
            positives_in_window = False
            if len(start_records) == 1 and len(end_records) == 1:
                first = start_records[0]
                second = end_records[0]
                same_pid = first.get("pid") == second.get("pid")
                first_ts = first.get("ts")
                second_ts = second.get("ts")
                marker_window_ok = (
                    same_pid
                    and isinstance(first_ts, (int, float))
                    and isinstance(second_ts, (int, float))
                    and not isinstance(first_ts, bool)
                    and not isinstance(second_ts, bool)
                    and first_ts < second_ts
                )
                window_names = {
                    record.get("name")
                    for record in safe_records
                    if record.get("status") == "valid"
                    and record.get("pid") == first.get("pid")
                    and isinstance(record.get("ts"), (int, float))
                    and cast("float", first_ts)
                    <= cast("float", record.get("ts"))
                    <= cast("float", second_ts)
                }
                positives_in_window = {_ON_DATA, _PROVIDE} <= window_names
            compatibility = {
                "collector_admitted": collector_admitted,
                "graph_admitted": graph_admitted and peak > 0.05,
                "privacy_gate": privacy_gate,
                "output_bounded": output_bounded,
                "grouping_compatible": all(grouping.values()),
                "known_counts_match": raw_counts == projected_counts
                and metadata.valid_count == sum(raw_counts.values())
                and metadata.valid_count == sum(projected_counts.values()),
                "metadata_reconciles": metadata.input_count
                == metadata.valid_count
                + metadata.marker_count
                + metadata.schema_hole_count
                + metadata.omitted_count,
                "no_other_schema_holes": metadata.schema_hole_count
                == sum(map(_is_expected_hole, raw_events)),
                "two_markers": metadata.marker_count == 2,
                "marker_window": marker_window_ok,
                "positive_native_window": positives_in_window,
            }
            prepared_output["projected_window"] = {
                "marker_count_two": compatibility["two_markers"],
                "same_pid_ordered": compatibility["marker_window"],
                "positive_ondata_and_provideinput": compatibility[
                    "positive_native_window"
                ],
            }
            del raw_events, raw_bytes, trace_result
    except BaseException as error:
        primary = error
        raise
    finally:
        try:
            with fail_after(_CLEANUP_SECONDS, "live projection graph cleanup"):
                collector_error: BaseException | None = None
                if collector is not None and not trace_finished:
                    try:
                        collector.finish()
                    except BaseException as error:
                        collector_error = error
                cleanup_raw: object = page.evaluate(
                    """async () => {
                      const g = window.__projectionGraph;
                      if (!g) return { stopped: 0, disconnected: 0, tracks: 0, closed: 0, errors: 0 };
                      const r = { stopped: 0, disconnected: 0, tracks: 0, closed: 0, errors: 0 };
                      try { if (g.constant) { g.constant.stop(); r.stopped += 1; } } catch (_error) { r.errors += 1; }
                      for (const node of [g.constant, g.destination, g.source, g.analyser, g.gain].filter(Boolean)) {
                        try { node.disconnect(); r.disconnected += 1; } catch (_error) { r.errors += 1; }
                      }
                      try { if (g.track) { g.track.stop(); r.tracks += 1; } } catch (_error) { r.errors += 1; }
                      for (const context of [g.producer, g.consumer].filter(Boolean)) {
                        try { await context.close(); r.closed += 1; } catch (_error) { r.errors += 1; }
                      }
                      r.trackState = g.track?.readyState ?? null;
                      r.contextStates = [g.producer?.state ?? null, g.consumer?.state ?? null];
                      return r;
                    }"""
                )
                cleanup = _mapping(cleanup_raw, "cleanup")
                if collector_error is not None:
                    raise collector_error
        except BaseException as cleanup_error:
            if primary is not None:
                primary.add_note(
                    f"bounded cleanup failed: {type(cleanup_error).__name__}"
                )
            else:
                raise
        if primary is not None and cleanup is not None and cleanup.get("errors") != 0:
            primary.add_note("bounded cleanup reported errors")

    assert cleanup is not None
    cleanup_gate = cleanup == {
        "stopped": 1,
        "disconnected": 5,
        "tracks": 1,
        "closed": 2,
        "errors": 0,
        "trackState": "ended",
        "contextStates": ["closed", "closed"],
    }
    assert prepared_output is not None
    assert compatibility is not None
    assert cleanup_gate, "cleanup_gate_failed"
    assert compatibility["collector_admitted"], "collector_admission_failed"
    assert compatibility["graph_admitted"], "graph_admission_failed"
    assert compatibility["privacy_gate"], "privacy_gate_failed"
    assert compatibility["output_bounded"], "projection_output_bound_failed"
    collector = None
    prepared_output["cleanup"] = cleanup
    encoded_output = json.dumps(prepared_output, sort_keys=True, separators=(",", ":"))
    assert len(encoded_output.encode()) <= _OUTPUT_CAP, "printed_output_bound_failed"
    print(f"PROJECTION_INTEGRATION {encoded_output}")

    assert compatibility["two_markers"], "projected_marker_count_failed"
    assert compatibility["marker_window"], "projected_marker_window_failed"
    assert compatibility["known_counts_match"], "known_event_count_mismatch"
    assert compatibility["grouping_compatible"], "identity_grouping_mismatch"
    assert compatibility["metadata_reconciles"], "projection_reconciliation_failed"
    assert compatibility["no_other_schema_holes"], "projected_schema_hole"
    assert compatibility["positive_native_window"], "native_window_positive_missing"
