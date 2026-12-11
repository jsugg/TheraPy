"""Contracts for a privacy-safe browser capture structural projection."""

from __future__ import annotations

import ast
import copy
import gzip
import hashlib
import importlib
import importlib.util
import json
import zlib
from collections.abc import Iterator
from dataclasses import FrozenInstanceError
from pathlib import Path
from types import ModuleType
from typing import Final, NoReturn, Protocol, cast

import pytest

_MODULE: Final = "tests.utils.capture_observation_projection"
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
_PRIVATE = "PRIVATE_CAPTURE_PROJECTION_SENTINEL"
_PROHIBITED_FIELD_WITNESSES = (
    "source-audio-value",
    "app-state-value",
    "boundary-errors",
    "unknown-boundary-field",
    "run-pcm",
    "run-chunks",
    "preparation-result",
    "connection-error",
    "connection-failure",
    "rtc-peer-private-field",
    "rtc-channel-label",
)


class _Limits(Protocol):
    max_compressed_bytes: int
    max_decoded_bytes: int
    max_output_bytes: int
    max_events: int
    max_runs: int
    max_items: int
    max_aliases: int
    max_depth: int
    max_text_length: int


class _LimitsFactory(Protocol):
    def __call__(self, **kwargs: object) -> _Limits: ...


class _Metadata(Protocol):
    policy_version: str
    limits: _Limits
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


class _Result(Protocol):
    safe_json: bytes | None
    metadata: _Metadata


class _Project(Protocol):
    def __call__(
        self,
        compressed: bytes,
        *,
        expected_sha256: str,
        limits: _Limits | None = None,
    ) -> _Result: ...


class _ItemCounter(Protocol):
    def __call__(self, root: dict[str, object], maximum: int) -> int | None: ...


class _RuntimeProject(Protocol):
    def __call__(self, compressed: object, *, expected_sha256: str) -> _Result: ...


class _Module(Protocol):
    CaptureProjectionLimits: _LimitsFactory
    project_capture_observation: _Project


def _module() -> tuple[ModuleType, _Module]:
    """Import lazily so API absence is a test failure, not collection failure."""
    spec = importlib.util.find_spec(_MODULE)
    assert spec is not None, f"missing {_MODULE}"
    raw = importlib.import_module(_MODULE)
    return raw, cast("_Module", raw)


def _item_counter() -> _ItemCounter:
    raw_module, _ = _module()
    raw: object = getattr(raw_module, "_item_count", None)
    assert callable(raw), "missing private helper _item_count"
    return cast("_ItemCounter", raw)


def _available(value: object) -> dict[str, object]:
    return {
        "status": "available",
        "reason": None,
        "omittedUnsafeFields": 0,
        "value": value,
    }


def _complete_boundary() -> dict[str, object]:
    return {
        "observationOpenedAt": 1,
        "pointerReleaseOrdinal": 9,
        "events": [
            {
                "ordinal": 1,
                "kind": "observation-open",
                "performanceNow": 1.0,
                "contextId": None,
                "contextState": None,
                "contextCurrentTime": None,
                "arm": "direct",
            },
            {
                "ordinal": 2,
                "kind": "source-created",
                "performanceNow": 2.0,
                "contextId": "PRIVATE_CONTEXT",
                "contextState": "running",
                "contextCurrentTime": 0.2,
                "sourceId": "PRIVATE_SOURCE",
                "trackIds": ["PRIVATE_TRACK"],
                "constructionMs": 61.2,
            },
            {
                "ordinal": 3,
                "kind": "worklet-created",
                "performanceNow": 3.0,
                "contextId": "PRIVATE_CONTEXT",
                "contextState": "running",
                "contextCurrentTime": 0.3,
                "nodeId": "PRIVATE_NODE",
                "processor": "mic-capture",
            },
            {
                "ordinal": 4,
                "kind": "node-connect",
                "performanceNow": 4.0,
                "contextId": "PRIVATE_CONTEXT",
                "contextState": "running",
                "contextCurrentTime": 0.4,
                "sourceId": "PRIVATE_SOURCE",
                "sourceNodeId": None,
                "targetNodeId": "PRIVATE_NODE",
            },
            {
                "ordinal": 5,
                "kind": "worklet-command",
                "performanceNow": 5.0,
                "contextId": "PRIVATE_CONTEXT",
                "contextState": "running",
                "contextCurrentTime": 0.5,
                "nodeId": "PRIVATE_NODE",
                "command": "start",
            },
            {
                "ordinal": 6,
                "kind": "mic-pointerdown-dispatched",
                "performanceNow": 6.0,
                "contextId": None,
                "contextState": None,
                "contextCurrentTime": None,
                "pointerId": 71,
                "micTarget": "mic",
            },
            {
                "ordinal": 7,
                "kind": "track-enabled-set",
                "performanceNow": 7.0,
                "contextId": None,
                "contextState": None,
                "contextCurrentTime": None,
                "trackId": "PRIVATE_TRACK",
                "before": False,
                "requested": True,
                "after": True,
            },
            {
                "ordinal": 8,
                "kind": "worklet-pcm",
                "performanceNow": 8.0,
                "contextId": "PRIVATE_CONTEXT",
                "contextState": "running",
                "contextCurrentTime": 0.8,
                "nodeId": "PRIVATE_NODE",
                "runId": "PRIVATE_RUN",
                "samples": 128,
            },
            {
                "ordinal": 9,
                "kind": "source-drain-pointerup",
                "performanceNow": 9.0,
                "contextId": None,
                "contextState": None,
                "contextCurrentTime": None,
                "sourceTarget": "BUTTON",
                "micTarget": "mic",
                "pointerId": 71,
            },
            {
                "ordinal": 10,
                "kind": "mic-pointerup-dispatched",
                "performanceNow": 10.0,
                "contextId": None,
                "contextState": None,
                "contextCurrentTime": None,
                "pointerId": 71,
                "linkedFromOrdinal": 9,
            },
            {
                "ordinal": 11,
                "kind": "worklet-command",
                "performanceNow": 11.0,
                "contextId": "PRIVATE_CONTEXT",
                "contextState": "running",
                "contextCurrentTime": 1.1,
                "nodeId": "PRIVATE_NODE",
                "command": "stop",
            },
            {
                "ordinal": 12,
                "kind": "worklet-done",
                "performanceNow": 12.0,
                "contextId": "PRIVATE_CONTEXT",
                "contextState": "running",
                "contextCurrentTime": 1.2,
                "nodeId": "PRIVATE_NODE",
                "runId": "PRIVATE_RUN",
            },
        ],
        "errors": [
            {
                "kind": "window-error",
                "message": _PRIVATE,
                "stack": _PRIVATE,
            }
        ],
        "overflow": {
            "events": 0,
            "runs": 0,
            "pcmMessages": 0,
            "pcmSamples": 0,
            "errors": 0,
            "errorObservationFailures": 0,
        },
        "contexts": [
            {
                "id": "PRIVATE_CONTEXT",
                "sampleRate": 16_000,
                "initialState": "running",
                "createdAt": 2,
                "finalState": "running",
                "finalCurrentTime": 0.9,
            }
        ],
        "nodes": [
            {
                "id": "PRIVATE_NODE",
                "processor": "mic-capture",
                "contextId": "PRIVATE_CONTEXT",
                "commands": [
                    {"ordinal": 5, "command": "start"},
                    {"ordinal": 11, "command": "stop"},
                ],
                "activeRunId": None,
            }
        ],
        "sources": [
            {
                "id": "PRIVATE_SOURCE",
                "contextId": "PRIVATE_CONTEXT",
                "trackIds": ["PRIVATE_TRACK"],
                "connects": [{"ordinal": 4, "targetNodeId": "PRIVATE_NODE"}],
            }
        ],
        "tracks": [
            {
                "id": "PRIVATE_TRACK",
                "kind": "audio",
                "readyState": "live",
                "initialEnabled": True,
                "transitions": [
                    {
                        "ordinal": 7,
                        "before": False,
                        "requested": True,
                        "after": True,
                    }
                ],
                "finalEnabled": True,
                "finalReadyState": "live",
            }
        ],
        "runs": [
            {
                "id": "PRIVATE_RUN",
                "nodeId": "PRIVATE_NODE",
                "contextId": "PRIVATE_CONTEXT",
                "sourceIds": ["PRIVATE_SOURCE"],
                "sourceIdsAtStart": ["PRIVATE_SOURCE"],
                "trackIds": ["PRIVATE_TRACK"],
                "startOrdinal": 5,
                "stopOrdinal": 11,
                "doneOrdinal": 12,
                "done": True,
                "supersededAt": None,
                "pcmMessages": 3,
                "samples": 384,
                "lastPcmOrdinal": 8,
                "pcm": _PRIVATE,
                "chunks": _PRIVATE,
            }
        ],
        "unknownBoundary": _PRIVATE,
    }


def _source_state() -> dict[str, object]:
    return {
        "preparation": {
            "done": True,
            "error": None,
            "result": {
                "sourceRate": 16_000,
                "aSamples": 999,
                "private": _PRIVATE,
            },
        },
        "scenario": {
            "started": True,
            "sourceAStarted": True,
            "sourceBScheduled": True,
            "sourceBEnded": True,
            "releaseBoundary": "monitor_count_drain",
            "monitorSamplesAtRelease": 512,
            "pointerReleased": True,
            "error": None,
        },
        "monitor": {
            "chunks": 4,
            "samples": 512,
            "anchorAt": 9,
            "fullMatchAt": 10,
            "tailQuietSamples": 4_096,
            "drainComplete": True,
            "gapSamples": 1_600,
            "silenceWitnessed": True,
            "preStartQuietSamples": 1_664,
            "inserts": [{"buffers": 2, "at": 7}],
        },
        "capture": {
            "mediaRequests": 1,
            "mediaResolved": 1,
            "liveAudioTracks": 1,
            "trackReadyState": "live",
            "trackEnabled": True,
            "contextStates": ["running", "closed"],
        },
        "overflow": {
            "monitorMessages": 0,
            "monitorSamples": 0,
            "errors": 0,
            "peers": 0,
            "channels": 0,
        },
        "sourceReleasePointerUps": 1,
        "connection": {"state": "resolved", "error": _PRIVATE, "failure": _PRIVATE},
        "rtcObserver": {
            "peers": [{"iceTransportPolicy": "relay", "private": _PRIVATE}],
            "channels": [{"ordered": True, "opened": True, "label": _PRIVATE}],
        },
        "rtcHarness": {"peerCount": 1, "channelCount": 1},
    }


def _artifact(*, boundary: object | None = None, source: object | None = None) -> bytes:
    payload: dict[str, object] = {
        "schema": "capture-observation-artifact-v1",
        "failure_stages": [],
        "components": {
            "source_audio": _available(
                {"a": _PRIVATE, "b": _PRIVATE, "expected": _PRIVATE}
            ),
            "capture_boundary": _available(
                _complete_boundary() if boundary is None else boundary
            ),
            "source_state": _available(_source_state() if source is None else source),
            "app_state": _available({"status": _PRIVATE}),
        },
    }
    encoded = json.dumps(payload, allow_nan=False, separators=(",", ":")).encode()
    return gzip.compress(encoded, mtime=0)


def _artifact_root() -> dict[str, object]:
    raw: object = json.loads(gzip.decompress(_artifact()))
    assert isinstance(raw, dict)
    mapping = cast("dict[object, object]", raw)
    assert all(isinstance(key, str) for key in mapping)
    return cast("dict[str, object]", mapping)


def _compress_root(root: dict[str, object]) -> bytes:
    encoded = json.dumps(root, allow_nan=False, separators=(",", ":")).encode()
    return gzip.compress(encoded, mtime=0)


def _limits(**overrides: int) -> _Limits:
    _, module = _module()
    values = dict(_DEFAULTS)
    values.update(overrides)
    return module.CaptureProjectionLimits(**values)


def _project(
    compressed: bytes, *, limits: _Limits | None = None, digest: str | None = None
) -> _Result:
    _, module = _module()
    return module.project_capture_observation(
        compressed,
        expected_sha256=digest or hashlib.sha256(compressed).hexdigest(),
        limits=limits,
    )


def _safe(result: _Result) -> dict[str, object]:
    assert result.safe_json is not None
    raw: object = json.loads(result.safe_json)
    assert isinstance(raw, dict)
    mapping = cast("dict[object, object]", raw)
    assert all(isinstance(key, str) for key in mapping)
    return cast("dict[str, object]", mapping)


def test_complete_projection_has_exact_safe_structure_and_relationship_aliases() -> (
    None
):
    """Complete graph/control evidence is preserved without raw IDs or content."""
    compressed = _artifact()
    before = bytes(compressed)
    result = _project(compressed)
    safe = _safe(result)

    assert compressed == before
    assert set(safe) == {
        "schema",
        "clockDomain",
        "nativeClockAlignment",
        "components",
        "captureBoundary",
        "sourceState",
        "omissions",
    }
    assert safe["schema"] == "capture-observation-structure-v1"
    assert safe["clockDomain"] == "browser-performance-now"
    assert safe["nativeClockAlignment"] == "unavailable"
    components = cast("dict[str, dict[str, object]]", safe["components"])
    assert set(components) == {
        "sourceAudio",
        "captureBoundary",
        "sourceState",
        "appState",
    }
    assert all(component["status"] == "available" for component in components.values())
    assert all("value" not in component for component in components.values())
    boundary = cast("dict[str, object]", safe["captureBoundary"])
    assert boundary["observationOpenedAt"] == 1
    assert boundary["pointerReleaseOrdinal"] == 9
    assert boundary["overflow"] == {
        "events": 0,
        "runs": 0,
        "pcmMessages": 0,
        "pcmSamples": 0,
        "errorCount": 0,
        "errorObservationFailures": 0,
    }
    assert boundary["contexts"] == [
        {
            "context": "ctx-1",
            "sampleRate": 16_000,
            "initialState": "running",
            "createdAt": 2,
            "finalState": "running",
            "finalCurrentTime": 0.9,
        }
    ]
    assert boundary["nodes"] == [
        {
            "node": "node-1",
            "processor": "mic-capture",
            "context": "ctx-1",
            "commands": [
                {"ordinal": 5, "command": "start"},
                {"ordinal": 11, "command": "stop"},
            ],
            "activeRun": None,
        }
    ]
    assert boundary["sources"] == [
        {
            "source": "source-1",
            "context": "ctx-1",
            "tracks": ["track-1"],
            "connects": [{"ordinal": 4, "targetNode": "node-1"}],
        }
    ]
    assert boundary["tracks"] == [
        {
            "track": "track-1",
            "kind": "audio",
            "readyState": "live",
            "initialEnabled": True,
            "transitions": [
                {
                    "ordinal": 7,
                    "before": False,
                    "requested": True,
                    "after": True,
                }
            ],
            "finalEnabled": True,
            "finalReadyState": "live",
        }
    ]
    assert boundary["runs"] == [
        {
            "run": "run-1",
            "node": "node-1",
            "context": "ctx-1",
            "sources": ["source-1"],
            "sourcesAtStart": ["source-1"],
            "tracks": ["track-1"],
            "startOrdinal": 5,
            "stopOrdinal": 11,
            "doneOrdinal": 12,
            "done": True,
            "supersededAt": None,
            "pcmMessages": 3,
            "samples": 384,
            "lastPcmOrdinal": 8,
            "startReport": None,
        }
    ]
    events = cast("list[dict[str, object]]", boundary["events"])
    assert events == [
        {
            "ordinal": 1,
            "kind": "observation-open",
            "performanceNow": 1.0,
            "context": None,
            "contextState": None,
            "contextCurrentTime": None,
            "arm": "direct",
        },
        {
            "ordinal": 2,
            "kind": "source-created",
            "performanceNow": 2.0,
            "context": "ctx-1",
            "contextState": "running",
            "contextCurrentTime": 0.2,
            "source": "source-1",
            "tracks": ["track-1"],
            "constructionMs": 61.2,
        },
        {
            "ordinal": 3,
            "kind": "worklet-created",
            "performanceNow": 3.0,
            "context": "ctx-1",
            "contextState": "running",
            "contextCurrentTime": 0.3,
            "node": "node-1",
            "processor": "mic-capture",
        },
        {
            "ordinal": 4,
            "kind": "node-connect",
            "performanceNow": 4.0,
            "context": "ctx-1",
            "contextState": "running",
            "contextCurrentTime": 0.4,
            "source": "source-1",
            "sourceNode": None,
            "targetNode": "node-1",
        },
        {
            "ordinal": 5,
            "kind": "worklet-command",
            "performanceNow": 5.0,
            "context": "ctx-1",
            "contextState": "running",
            "contextCurrentTime": 0.5,
            "node": "node-1",
            "command": "start",
        },
        {
            "ordinal": 6,
            "kind": "mic-pointerdown-dispatched",
            "performanceNow": 6.0,
            "context": None,
            "contextState": None,
            "contextCurrentTime": None,
            "pointerId": 71,
            "micTarget": "mic",
        },
        {
            "ordinal": 7,
            "kind": "track-enabled-set",
            "performanceNow": 7.0,
            "context": None,
            "contextState": None,
            "contextCurrentTime": None,
            "track": "track-1",
            "before": False,
            "requested": True,
            "after": True,
        },
        {
            "ordinal": 8,
            "kind": "worklet-pcm",
            "performanceNow": 8.0,
            "context": "ctx-1",
            "contextState": "running",
            "contextCurrentTime": 0.8,
            "node": "node-1",
            "run": "run-1",
            "samples": 128,
        },
        {
            "ordinal": 9,
            "kind": "source-drain-pointerup",
            "performanceNow": 9.0,
            "context": None,
            "contextState": None,
            "contextCurrentTime": None,
            "sourceTarget": "BUTTON",
            "micTarget": "mic",
            "pointerId": 71,
        },
        {
            "ordinal": 10,
            "kind": "mic-pointerup-dispatched",
            "performanceNow": 10.0,
            "context": None,
            "contextState": None,
            "contextCurrentTime": None,
            "pointerId": 71,
            "linkedFromOrdinal": 9,
        },
        {
            "ordinal": 11,
            "kind": "worklet-command",
            "performanceNow": 11.0,
            "context": "ctx-1",
            "contextState": "running",
            "contextCurrentTime": 1.1,
            "node": "node-1",
            "command": "stop",
        },
        {
            "ordinal": 12,
            "kind": "worklet-done",
            "performanceNow": 12.0,
            "context": "ctx-1",
            "contextState": "running",
            "contextCurrentTime": 1.2,
            "node": "node-1",
            "run": "run-1",
        },
    ]
    source = cast("dict[str, object]", safe["sourceState"])
    assert source["preparation"] == {"done": True, "errorCode": None}
    assert cast("dict[str, object]", source["connection"])["state"] == "resolved"
    assert source["scenario"] == {
        "started": True,
        "sourceAStarted": True,
        "sourceBScheduled": True,
        "sourceBEnded": True,
        "pointerReleased": True,
        "releaseBoundary": "monitor_count_drain",
        "monitorSamplesAtRelease": 512,
        "errorCode": None,
    }
    assert source["rtc"] == {
        "peerCount": 1,
        "channelCount": 1,
        "relayPolicyCount": 1,
        "openChannelCount": 1,
        "harnessPeerCount": 1,
        "harnessChannelCount": 1,
    }
    assert source["monitor"] == {
        "chunkCount": 4,
        "sampleCount": 512,
        "anchorAt": 9,
        "fullMatchAt": 10,
        "fullMatchCompletedAt": None,
        "tailQuietSamples": 4_096,
        "drainComplete": True,
        "gapSamples": 1_600,
        "silenceWitnessed": True,
        "preStartQuietSamples": 1_664,
        "inserts": [{"buffers": 2, "at": 7}],
    }
    assert source["capture"] == {
        "mediaRequestCount": 1,
        "mediaResolvedCount": 1,
        "liveAudioTrackCount": 1,
        "trackReadyState": "live",
        "trackEnabled": True,
        "contextStates": ["running", "closed"],
    }
    assert source["overflow"] == {
        "monitorMessages": 0,
        "monitorSamples": 0,
        "errorCount": 0,
        "peers": 0,
        "channels": 0,
    }
    assert source["sourceReleasePointerUps"] == 1
    assert source["sourceStartFrame"] is None
    assert result.metadata.event_count == 12
    assert result.metadata.run_count == 1
    assert result.metadata.context_alias_count == 1
    assert result.metadata.node_alias_count == 1
    assert result.metadata.source_alias_count == 1
    assert result.metadata.track_alias_count == 1
    assert result.metadata.run_alias_count == 1
    assert result.metadata.compressed_sha256 == hashlib.sha256(compressed).hexdigest()
    assert safe["omissions"] == {
        "omittedFieldCount": result.metadata.omitted_field_count,
        "unknownEnumCount": result.metadata.unknown_enum_count,
    }
    # Whole prohibited components, browser errors, encoded run payloads,
    # preparation audio lengths, unsafe connection fields, and RTC extras.
    assert result.metadata.omitted_field_count >= len(_PROHIBITED_FIELD_WITNESSES)


def test_partial_projection_preserves_nulls_empty_relations_and_producer_order() -> (
    None
):
    """Incomplete browser observations remain structural evidence rather than failure."""
    boundary = _complete_boundary()
    boundary["pointerReleaseOrdinal"] = None
    boundary["events"] = cast("list[object]", boundary["events"])[::-1]
    boundary["sources"] = []
    runs = cast("list[dict[str, object]]", boundary["runs"])
    runs[0].update(stopOrdinal=None, doneOrdinal=None, done=False, lastPcmOrdinal=None)
    source = _source_state()
    source["preparation"] = {"done": False, "error": None, "result": None}
    source["connection"] = None

    safe = _safe(_project(_artifact(boundary=boundary, source=source)))
    projected = cast("dict[str, object]", safe["captureBoundary"])
    projected_runs = cast("list[dict[str, object]]", projected["runs"])
    projected_events = cast("list[dict[str, object]]", projected["events"])

    assert projected["pointerReleaseOrdinal"] is None
    assert projected["sources"] == []
    assert projected_runs[0]["stopOrdinal"] is None
    assert projected_runs[0]["doneOrdinal"] is None
    assert projected_runs[0]["done"] is False
    assert [event["ordinal"] for event in projected_events] == [
        12,
        11,
        10,
        9,
        8,
        7,
        6,
        5,
        4,
        3,
        2,
        1,
    ]
    projected_source = cast("dict[str, object]", safe["sourceState"])
    assert projected_source["preparation"] == {"done": False, "errorCode": None}
    assert projected_source["connection"] is None


# `run.startReport` as the AC-1 probe copies it from the worker's `done` message
# (`runReport` in mic-capture-worker.js), and as the worklet path leaves it.
_WORKER_START_REPORT: Final[dict[str, object]] = {
    "droppedAtStart": 3,
    "firstRecord": {"timestampUs": 1_712_000_250, "mappedEndUs": 4_525_118.75},
    "startAt": 4_520.125,
    "sourceFirstTimestampsUs": [1_712_000_250, 1_712_010_250],
}
_WORKLET_START_REPORT: Final[dict[str, object]] = {
    "droppedAtStart": None,
    "firstRecord": None,
    "startAt": None,
    "sourceFirstTimestampsUs": None,
}


def _probe_fields_artifact(report: object, *, frame: object) -> bytes:
    boundary = _complete_boundary()
    cast("list[dict[str, object]]", boundary["runs"])[0]["startReport"] = report
    source = _source_state()
    source["sourceStartFrame"] = frame
    return _artifact(boundary=boundary, source=source)


@pytest.mark.parametrize(
    ("report", "frame"),
    [(_WORKER_START_REPORT, 4_800), (_WORKLET_START_REPORT, None)],
)
def test_projection_carries_the_probes_start_report_and_source_start_frame(
    report: dict[str, object], frame: int | None
) -> None:
    """Start-boundary timing and the source's first frame are structural facts."""
    safe = _safe(_project(_probe_fields_artifact(copy.deepcopy(report), frame=frame)))
    boundary = cast("dict[str, object]", safe["captureBoundary"])
    runs = cast("list[dict[str, object]]", boundary["runs"])
    source = cast("dict[str, object]", safe["sourceState"])

    assert runs[0]["startReport"] == report
    assert source["sourceStartFrame"] == frame


def _release_artifact(
    scenario_changes: dict[str, object], monitor_changes: dict[str, object]
) -> bytes:
    source = _source_state()
    cast("dict[str, object]", source["scenario"]).update(scenario_changes)
    cast("dict[str, object]", source["monitor"]).update(monitor_changes)
    return _artifact(source=source)


def test_projection_carries_a_tolerant_release_and_its_completion_index() -> None:
    """The tolerant boundary and the full match's completion are structural facts."""
    safe = _safe(
        _project(
            _release_artifact(
                {"releaseBoundary": "monitor_count_drain_tolerant"},
                {"anchorAt": None, "fullMatchCompletedAt": 4_200},
            )
        )
    )
    source = cast("dict[str, object]", safe["sourceState"])
    scenario = cast("dict[str, object]", source["scenario"])
    monitor = cast("dict[str, object]", source["monitor"])

    assert scenario["releaseBoundary"] == "monitor_count_drain_tolerant"
    assert monitor["anchorAt"] is None
    assert monitor["fullMatchCompletedAt"] == 4_200


def test_projection_names_an_unmatched_monitor_failure() -> None:
    """`monitor_unmatched` is a registered error code, never an unknown enum."""
    result = _project(
        _release_artifact(
            {
                "releaseBoundary": None,
                "monitorSamplesAtRelease": None,
                "pointerReleased": False,
                "error": "monitor_unmatched",
            },
            {"anchorAt": None, "fullMatchAt": None},
        )
    )
    scenario = cast(
        "dict[str, object]",
        cast("dict[str, object]", _safe(result)["sourceState"])["scenario"],
    )

    assert scenario["errorCode"] == "monitor_unmatched"
    assert scenario["releaseBoundary"] is None
    assert result.metadata.unknown_enum_count == 0


@pytest.mark.parametrize("completed", [-1, True, 4_200.5, "4200"])
def test_a_mistyped_completion_index_fails_the_projection_closed(
    completed: object,
) -> None:
    """The completion index gets the projector's own count typing."""
    result = _project(_release_artifact({}, {"fullMatchCompletedAt": completed}))

    assert result.safe_json is None
    assert result.metadata.failure_category == "invalid_schema"


def _mistyped_start_report(**changes: object) -> dict[str, object]:
    report = copy.deepcopy(_WORKER_START_REPORT)
    report.update(changes)
    return report


@pytest.mark.parametrize(
    ("report", "frame"),
    [
        (_mistyped_start_report(droppedAtStart=-1), 4_800),
        (_mistyped_start_report(droppedAtStart=True), 4_800),
        (_mistyped_start_report(firstRecord={"timestampUs": 1}), 4_800),
        (
            _mistyped_start_report(firstRecord={"timestampUs": 1.5, "mappedEndUs": 2}),
            4_800,
        ),
        (_mistyped_start_report(firstRecord=[1, 2.5]), 4_800),
        (_mistyped_start_report(startAt="4520"), 4_800),
        (_mistyped_start_report(sourceFirstTimestampsUs=[1, 2, 3]), 4_800),
        (_mistyped_start_report(sourceFirstTimestampsUs=[-1]), 4_800),
        (_mistyped_start_report(sourceFirstTimestampsUs={"first": 1}), 4_800),
        ([], 4_800),
        (_WORKER_START_REPORT, -1),
        (_WORKER_START_REPORT, 1.5),
        (_WORKER_START_REPORT, "4800"),
    ],
)
def test_a_mistyped_probe_field_fails_the_projection_closed(
    report: object, frame: object
) -> None:
    """The new facts get the projector's own typing, not a pass-through."""
    result = _project(_probe_fields_artifact(copy.deepcopy(report), frame=frame))

    assert result.safe_json is None
    assert result.metadata.failure_category == "invalid_schema"


@pytest.mark.parametrize("construction_ms", [-0.1, "1.5", True])
def test_a_mistyped_source_construction_duration_fails_the_projection_closed(
    construction_ms: object,
) -> None:
    boundary = _complete_boundary()
    events = cast("list[dict[str, object]]", boundary["events"])
    events[1]["constructionMs"] = construction_ms

    result = _project(_artifact(boundary=boundary))

    assert result.safe_json is None
    assert result.metadata.failure_category == "invalid_schema"


def test_an_unknown_start_report_key_is_omitted_and_counted() -> None:
    """Unregistered report fields follow the projector's omission accounting."""
    baseline = _project(_probe_fields_artifact(dict(_WORKER_START_REPORT), frame=4_800))
    report = copy.deepcopy(_WORKER_START_REPORT)
    report["tailBy"] = _PRIVATE
    first = cast("dict[str, object]", report["firstRecord"])
    first["durationUs"] = _PRIVATE
    result = _project(_probe_fields_artifact(report, frame=4_800))
    boundary = cast("dict[str, object]", _safe(result)["captureBoundary"])
    runs = cast("list[dict[str, object]]", boundary["runs"])

    assert runs[0]["startReport"] == _WORKER_START_REPORT
    assert (
        result.metadata.omitted_field_count == baseline.metadata.omitted_field_count + 2
    )
    assert _PRIVATE.encode() not in cast("bytes", result.safe_json)


def test_projection_omits_every_content_error_private_id_and_unknown_canary() -> None:
    """Prohibited regions and arbitrary strings never enter safe bytes or repr."""
    result = _project(_artifact())
    safe = _safe(result)
    encoded = cast("bytes", result.safe_json)

    assert _PRIVATE.encode() not in encoded
    for prohibited in (
        b"source_audio",
        b"app_state",
        b"errors",
        b'"pcm":',
        b'"chunks":',
        b"PRIVATE_CONTEXT",
        b"PRIVATE_NODE",
        b"PRIVATE_SOURCE",
        b"PRIVATE_TRACK",
        b"PRIVATE_RUN",
        b"aSamples",
        b"sourceRate",
    ):
        assert prohibited not in encoded
    assert _PRIVATE not in repr(result)
    assert safe["nativeClockAlignment"] == "unavailable"


def test_unknown_enums_are_fixed_unknown_with_explicit_accounting() -> None:
    """Unknown state/command strings cannot escape through structural output."""
    boundary = _complete_boundary()
    contexts = cast("list[dict[str, object]]", boundary["contexts"])
    contexts[0]["initialState"] = "PRIVATE_ENUM_CONTEXT_INITIAL"
    contexts[0]["finalState"] = "PRIVATE_ENUM_CONTEXT_FINAL"
    nodes = cast("list[dict[str, object]]", boundary["nodes"])
    nodes[0]["processor"] = "PRIVATE_ENUM_PROCESSOR"
    commands = cast("list[dict[str, object]]", nodes[0]["commands"])
    commands[0]["command"] = "PRIVATE_ENUM_COMMAND_START"
    commands[1]["command"] = "PRIVATE_ENUM_COMMAND_STOP"
    tracks = cast("list[dict[str, object]]", boundary["tracks"])
    tracks[0]["kind"] = "PRIVATE_ENUM_TRACK_KIND"
    tracks[0]["readyState"] = "PRIVATE_ENUM_TRACK_READY"
    tracks[0]["finalReadyState"] = "PRIVATE_ENUM_TRACK_FINAL"
    events = cast("list[dict[str, object]]", boundary["events"])
    events[2]["processor"] = "PRIVATE_ENUM_EVENT_PROCESSOR"
    events[4]["command"] = "PRIVATE_ENUM_EVENT_COMMAND_START"
    events[10]["command"] = "PRIVATE_ENUM_EVENT_COMMAND_STOP"
    source_state = _source_state()
    capture = cast("dict[str, object]", source_state["capture"])
    capture["trackReadyState"] = "PRIVATE_ENUM_CAPTURE_TRACK"
    capture["contextStates"] = [
        "PRIVATE_ENUM_CAPTURE_CONTEXT_ONE",
        "PRIVATE_ENUM_CAPTURE_CONTEXT_TWO",
    ]
    connection = cast("dict[str, object]", source_state["connection"])
    connection["state"] = "PRIVATE_ENUM_CONNECTION"

    result = _project(_artifact(boundary=boundary, source=source_state))
    safe = _safe(result)
    encoded = cast("bytes", result.safe_json)
    projected = cast("dict[str, object]", safe["captureBoundary"])
    projected_contexts = cast("list[dict[str, object]]", projected["contexts"])
    projected_nodes = cast("list[dict[str, object]]", projected["nodes"])
    projected_tracks = cast("list[dict[str, object]]", projected["tracks"])
    projected_events = cast("list[dict[str, object]]", projected["events"])
    projected_source = cast("dict[str, object]", safe["sourceState"])
    projected_capture = cast("dict[str, object]", projected_source["capture"])
    projected_connection = cast("dict[str, object]", projected_source["connection"])

    assert projected_contexts[0]["initialState"] == "unknown"
    assert projected_contexts[0]["finalState"] == "unknown"
    assert projected_nodes[0]["processor"] == "unknown"
    assert [
        command["command"]
        for command in cast("list[dict[str, object]]", projected_nodes[0]["commands"])
    ] == ["unknown", "unknown"]
    assert projected_tracks[0]["kind"] == "unknown"
    assert projected_tracks[0]["readyState"] == "unknown"
    assert projected_tracks[0]["finalReadyState"] == "unknown"
    assert projected_events[2]["processor"] == "unknown"
    assert projected_events[4]["command"] == "unknown"
    assert projected_events[10]["command"] == "unknown"
    assert projected_capture["trackReadyState"] == "unknown"
    assert projected_capture["contextStates"] == ["unknown", "unknown"]
    assert projected_connection["state"] == "unknown"
    assert result.metadata.unknown_enum_count == 15
    assert b"PRIVATE_ENUM" not in encoded


def test_private_preparation_error_is_fixed_and_counted_as_omitted() -> None:
    baseline = _project(_artifact())
    source = _source_state()
    preparation = cast("dict[str, object]", source["preparation"])
    preparation["error"] = _PRIVATE
    result = _project(_artifact(source=source))
    safe = _safe(result)
    projected_source = cast("dict[str, object]", safe["sourceState"])
    projected_preparation = cast("dict[str, object]", projected_source["preparation"])
    assert projected_preparation["errorCode"] == "source_prepare_failed"
    assert (
        result.metadata.omitted_field_count == baseline.metadata.omitted_field_count + 1
    )
    assert result.safe_json is not None
    assert _PRIVATE.encode() not in result.safe_json
    assert _PRIVATE not in repr(result)


def test_compressed_hash_mismatch_is_fixed_unavailable() -> None:
    compressed = _artifact()
    result = _project(compressed, digest="0" * 64)

    assert result.safe_json is None
    assert result.metadata.failure_category == "hash_mismatch"
    assert result.metadata.failure_message == "hash_mismatch"
    assert result.metadata.compressed_sha256 == hashlib.sha256(compressed).hexdigest()


@pytest.mark.parametrize(
    ("compressed", "failure"),
    [
        (b"not-gzip", "invalid_gzip"),
        (gzip.compress(b"\xff", mtime=0), "invalid_utf8"),
        (gzip.compress(b"{", mtime=0), "invalid_json"),
        (gzip.compress(b'{"schema":"x","schema":"y"}', mtime=0), "duplicate_key"),
        (gzip.compress(b'{"value":NaN}', mtime=0), "nonfinite"),
        (gzip.compress(b"[]", mtime=0), "invalid_root"),
        (gzip.compress(b'{"schema":"wrong"}', mtime=0), "invalid_schema"),
    ],
)
def test_strict_framing_failures_are_fixed_unavailable(
    compressed: bytes, failure: str
) -> None:
    result = _project(compressed)
    assert result.safe_json is None
    assert result.metadata.failure_category == failure
    assert result.metadata.failure_message == failure


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("max_compressed_bytes", 0),
        ("max_decoded_bytes", -1),
        ("max_output_bytes", True),
        ("max_events", _DEFAULTS["max_events"] + 1),
        ("max_runs", 0),
        ("max_items", _DEFAULTS["max_items"] + 1),
        ("max_aliases", True),
        ("max_depth", 0),
        ("max_text_length", _DEFAULTS["max_text_length"] + 1),
    ],
)
def test_invalid_limits_raise_before_projection(field: str, value: object) -> None:
    _, module = _module()
    kwargs: dict[str, object] = dict(_DEFAULTS)
    kwargs[field] = value
    with pytest.raises(ValueError, match=field):
        module.CaptureProjectionLimits(**kwargs)


def test_invalid_expected_digest_is_caller_configuration_error() -> None:
    _, module = _module()
    with pytest.raises(ValueError, match="expected_sha256"):
        module.project_capture_observation(_artifact(), expected_sha256="private")


def test_extreme_nesting_returns_fixed_depth_limit_without_recursion_error() -> None:
    """Ten thousand controlled levels fail closed without private excerpts."""
    decoded = b'{"nested":' * 10_000 + b"null" + b"}" * 10_000
    compressed = gzip.compress(decoded, mtime=0)
    assert len(decoded) <= _DEFAULTS["max_decoded_bytes"]
    assert len(compressed) <= _DEFAULTS["max_compressed_bytes"]

    result = _project(compressed)

    assert result.safe_json is None
    assert result.metadata.failure_category == "depth_limit"
    assert result.metadata.failure_message == "depth_limit"
    assert _PRIVATE not in repr(result)


def _over_limit_case(name: str) -> tuple[bytes, _Limits, str]:
    if name == "compressed":
        compressed = _artifact()
        return (
            compressed,
            _limits(max_compressed_bytes=len(compressed) - 1),
            "compressed_limit",
        )
    if name == "decoded":
        compressed = _artifact()
        decoded_size = len(gzip.decompress(compressed))
        return (
            compressed,
            _limits(max_decoded_bytes=decoded_size - 1),
            "decoded_limit",
        )
    if name == "events":
        boundary = _complete_boundary()
        event = cast("list[object]", boundary["events"])[0]
        boundary["events"] = [event] * (_DEFAULTS["max_events"] + 1)
        return (
            _artifact(boundary=boundary),
            _limits(),
            "event_limit",
        )
    if name == "runs":
        boundary = _complete_boundary()
        run = cast("list[object]", boundary["runs"])[0]
        boundary["runs"] = [run] * (_DEFAULTS["max_runs"] + 1)
        return _artifact(boundary=boundary), _limits(), "run_limit"
    if name == "items":
        boundary = _complete_boundary()
        context = cast("list[object]", boundary["contexts"])[0]
        boundary["contexts"] = [context] * (_DEFAULTS["max_items"] + 1)
        return _artifact(boundary=boundary), _limits(), "item_limit"
    if name == "aliases":
        boundary = _complete_boundary()
        context = cast("list[dict[str, object]]", boundary["contexts"])[0]
        boundary["contexts"] = [
            {**context, "id": f"PRIVATE_CONTEXT_{index}"}
            for index in range(_DEFAULTS["max_aliases"] + 1)
        ]
        return _artifact(boundary=boundary), _limits(), "alias_limit"
    if name == "depth":
        boundary = _complete_boundary()
        nested: object = None
        for _index in range(_DEFAULTS["max_depth"] + 1):
            nested = {"nested": nested}
        boundary["unknownBoundary"] = nested
        return _artifact(boundary=boundary), _limits(), "depth_limit"
    if name == "text":
        boundary = _complete_boundary()
        contexts = cast("list[dict[str, object]]", boundary["contexts"])
        contexts[0]["initialState"] = "x" * (_DEFAULTS["max_text_length"] + 1)
        return _artifact(boundary=boundary), _limits(), "text_limit"
    raise AssertionError(f"unknown limit case {name}")


@pytest.mark.parametrize(
    "name",
    [
        "compressed",
        "decoded",
        "events",
        "runs",
        "items",
        "aliases",
        "depth",
        "text",
        "output",
    ],
)
def test_each_resource_limit_is_fixed_unavailable(name: str) -> None:
    if name == "output":
        compressed = _artifact()
        baseline = _project(compressed)
        assert baseline.safe_json is not None
        limits = _limits(max_output_bytes=baseline.metadata.output_bytes - 1)
        failure = "output_limit"
    else:
        compressed, limits, failure = _over_limit_case(name)
    result = _project(compressed, limits=limits)

    assert result.safe_json is None
    assert result.metadata.failure_category == failure
    assert result.metadata.failure_message == failure


def test_decoded_limit_uses_bounded_gzip_read_before_json(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _module()
    compressed = gzip.compress(b'{"padding":"' + b"x" * 2_000 + b'"}', mtime=0)
    reads: list[int | None] = []
    json_calls: list[int] = []

    class ObservedGzip(gzip.GzipFile):
        def read(self, size: int | None = -1) -> bytes:
            reads.append(size)
            return super().read(size)

    def forbidden_json(value: object, **_kwargs: object) -> object:
        size = len(value) if isinstance(value, (str, bytes, bytearray)) else -1
        json_calls.append(size)
        raise AssertionError("decoded overflow reached JSON parsing")

    monkeypatch.setattr(gzip, "GzipFile", ObservedGzip)
    monkeypatch.setattr(json, "loads", forbidden_json)
    result = _project(compressed, limits=_limits(max_decoded_bytes=100))

    assert result.safe_json is None
    assert result.metadata.failure_category == "decoded_limit"
    assert reads == [101]
    assert json_calls == []


@pytest.mark.parametrize("kind", [[], {"private": _PRIVATE}])
def test_unhashable_event_kind_is_fixed_invalid_schema_without_private_repr(
    kind: object,
) -> None:
    boundary = _complete_boundary()
    events = cast("list[dict[str, object]]", boundary["events"])
    events[0]["kind"] = kind
    result = _project(_artifact(boundary=boundary))

    assert result.safe_json is None
    assert result.metadata.failure_category == "invalid_schema"
    assert result.metadata.failure_message == "invalid_schema"
    assert _PRIVATE not in repr(result)


@pytest.mark.parametrize("compressed", [[], {"private": _PRIVATE}])
def test_nonbytes_compressed_is_a_fixed_caller_error(compressed: object) -> None:
    raw_module, _ = _module()
    raw: object = getattr(raw_module, "project_capture_observation", None)
    assert callable(raw)
    project = cast("_RuntimeProject", raw)
    with pytest.raises(ValueError, match="^compressed must be bytes$") as raised:
        project(compressed, expected_sha256="0" * 64)
    assert _PRIVATE not in str(raised.value)


def test_zlib_error_is_fixed_invalid_gzip_without_exception_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _module()
    compressed = _artifact()
    reads: list[int | None] = []
    json_calls: list[object] = []

    class ExplodingGzip(gzip.GzipFile):
        def read(self, size: int | None = -1) -> bytes:
            reads.append(size)
            raise zlib.error(_PRIVATE)

    def forbidden_json(value: object, **_kwargs: object) -> object:
        json_calls.append(value)
        raise AssertionError("zlib failure reached JSON parsing")

    monkeypatch.setattr(gzip, "GzipFile", ExplodingGzip)
    monkeypatch.setattr(json, "loads", forbidden_json)
    result = _project(compressed)

    assert result.safe_json is None
    assert result.metadata.failure_category == "invalid_gzip"
    assert result.metadata.failure_message == "invalid_gzip"
    assert reads == [_DEFAULTS["max_decoded_bytes"] + 1]
    assert json_calls == []
    assert _PRIVATE not in repr(result)


def test_compressed_limit_precedes_whole_input_hash(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _, module = _module()
    compressed = b"xx"
    expected = hashlib.sha256(compressed).hexdigest()
    limits = _limits(max_compressed_bytes=1)
    hash_calls: list[int] = []

    def forbidden_hash(value: object = b"") -> NoReturn:
        hash_calls.append(len(value) if isinstance(value, bytes) else -1)
        raise AssertionError("compressed over-limit input was hashed")

    monkeypatch.setattr(hashlib, "sha256", forbidden_hash)
    print("CAPTURE_PROJECTION_COMPRESSED_LIMIT observedBytes=2 thresholdBytes=1")
    result = module.project_capture_observation(
        compressed, expected_sha256=expected, limits=limits
    )

    assert result.safe_json is None
    assert result.metadata.failure_category == "compressed_limit"
    assert result.metadata.failure_message == "compressed_limit"
    assert result.metadata.compressed_sha256 is None
    assert hash_calls == []
    assert "observedBytes=2 thresholdBytes=1" in capsys.readouterr().out


class _GuardedList(list[object]):
    def __init__(self, values: list[object]) -> None:
        super().__init__(values)
        self.consumed = 0

    def __iter__(self) -> Iterator[object]:
        for value in super().__iter__():
            self.consumed += 1
            yield value


def test_item_counter_counts_containers_and_stops_after_cap_plus_one(
    capsys: pytest.CaptureFixture[str],
) -> None:
    counter = _item_counter()
    guarded = _GuardedList([{}, {}, {}, {}, {}])
    over: dict[str, object] = {"items": guarded}

    assert counter({"items": [{}, []]}, 10) == 4
    assert counter({"items": [1, "leaf", None]}, 10) == 2
    result = counter(over, 2)
    print(
        "CAPTURE_PROJECTION_ITEM_LIMIT "
        f"thresholdContainers=2 consumedChildren={guarded.consumed}"
    )
    assert result is None
    assert guarded.consumed <= 3
    assert "thresholdContainers=2" in capsys.readouterr().out


@pytest.mark.parametrize(
    "case",
    [
        "missing_source_audio",
        "missing_capture_boundary",
        "missing_source_state",
        "missing_app_state",
        "unknown_status",
        "available_none",
        "unavailable_nonnull",
        "invalid_reason",
        "available_reason",
        "unavailable_no_reason",
    ],
)
def test_component_wrappers_fail_closed_with_fixed_invalid_schema(case: str) -> None:
    root = _artifact_root()
    raw_components = root["components"]
    assert isinstance(raw_components, dict)
    components = cast("dict[str, object]", raw_components)
    if case.startswith("missing_"):
        components.pop(case.removeprefix("missing_"))
    else:
        raw_capture = components["capture_boundary"]
        assert isinstance(raw_capture, dict)
        capture = cast("dict[str, object]", raw_capture)
        if case == "unknown_status":
            capture["status"] = _PRIVATE
        elif case == "available_none":
            capture["value"] = None
        elif case == "unavailable_nonnull":
            capture.update(
                status="unavailable", reason="missing", value={"private": _PRIVATE}
            )
        elif case == "available_reason":
            capture["reason"] = "missing"
        elif case == "unavailable_no_reason":
            capture.update(status="unavailable", reason=None, value=None)
        else:
            capture.update(status="unavailable", reason=_PRIVATE, value=None)
    compressed = _compress_root(root)

    result = _project(compressed)

    assert result.safe_json is None
    assert result.metadata.failure_category == "invalid_schema"
    assert result.metadata.failure_message == "invalid_schema"
    assert _PRIVATE not in repr(result)


def test_valid_unavailable_component_retains_status_and_none_structure() -> None:
    root = _artifact_root()
    raw_components = root["components"]
    assert isinstance(raw_components, dict)
    components = cast("dict[str, object]", raw_components)
    components["capture_boundary"] = {
        "status": "unavailable",
        "reason": "missing",
        "omittedUnsafeFields": 0,
        "value": None,
    }

    safe = _safe(_project(_compress_root(root)))
    summaries = cast("dict[str, dict[str, object]]", safe["components"])

    assert summaries["captureBoundary"] == {
        "status": "unavailable",
        "reason": "missing",
        "omittedUnsafeFields": 0,
    }
    assert safe["captureBoundary"] is None
    assert safe["sourceState"] is not None


def test_result_and_limits_are_frozen_typed_and_raw_bytes_are_repr_private() -> None:
    compressed = _artifact()
    limits = _limits()
    result = _project(compressed, limits=limits)

    assert result.metadata.limits is limits
    assert repr(result).find(_PRIVATE) == -1
    assert "safe_json=" not in repr(result)
    with pytest.raises(FrozenInstanceError):
        result.safe_json = None
    with pytest.raises(FrozenInstanceError):
        limits.max_events = 1


def test_projector_source_has_no_io_binding_native_or_content_algorithms() -> None:
    raw_module, _ = _module()
    path = Path(cast("str", raw_module.__file__))
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    imports = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    } | {
        node.module
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module is not None
    }
    calls = {
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    symbols = (
        {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
        | {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
        | {
            alias.name
            for node in ast.walk(tree)
            if isinstance(node, (ast.Import, ast.ImportFrom))
            for alias in node.names
        }
    )

    assert not {
        "audioop",
        "numpy",
        "scipy",
        "wave",
        "base64",
        "binascii",
        "logging",
        "os",
        "pathlib",
        "socket",
        "subprocess",
        "requests",
        "httpx",
        "playwright",
        "tests.suites.dom",
        "tests.suites.e2e",
        "tests.utils.capture_observation_artifact",
    }.intersection(imports)
    assert "open" not in calls
    assert "print" not in calls
    assert not {"_pcm_location", "_mismatch"}.intersection(symbols)
    for prohibited in (
        "AC1_PROBE",
        "native_media_trace",
        "source_audio ==",
        "app_state ==",
    ):
        assert prohibited not in source
