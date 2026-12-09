"""Contracts for durable, purpose-specific browser capture observations."""

from __future__ import annotations

import ast
import base64
import copy
import gzip
import hashlib
import importlib
import importlib.util
import json
import stat
from collections.abc import Callable
from dataclasses import FrozenInstanceError
from pathlib import Path
from types import ModuleType
from typing import Protocol, cast

import pytest

_DEFAULT_MAX_BYTES = 8 * 1024 * 1024
_COMPONENT_NAMES = (
    "source_audio",
    "capture_boundary",
    "source_state",
    "app_state",
)
_FAILURE_STAGES = ("prepare", "session", "gesture", "completion", "native_trace")


class _ComponentStatus(Protocol):
    name: str
    available: bool
    reason: str | None
    omitted_unsafe_fields: int


class _Receipt(Protocol):
    run_directory: Path
    artifact_path: Path
    artifact_sha256: str
    compressed_bytes: int
    uncompressed_bytes: int
    component_statuses: tuple[_ComponentStatus, ...]


class _Persist(Protocol):
    def __call__(
        self,
        *,
        source_audio: object | None,
        capture_boundary: object | None,
        source_state: object | None,
        app_state: object | None,
        failure_stages: tuple[str, ...],
        artifact_root: Path,
        run_id: str,
        max_bytes: int = _DEFAULT_MAX_BYTES,
    ) -> _Receipt: ...


class _ArtifactModule(Protocol):
    persist_capture_observation: _Persist


def _module() -> tuple[ModuleType, _ArtifactModule]:
    """Load the feature lazily so every missing-feature node still collects."""
    spec = importlib.util.find_spec("tests.utils.capture_observation_artifact")
    assert spec is not None, "missing tests.utils.capture_observation_artifact"
    raw = importlib.import_module("tests.utils.capture_observation_artifact")
    return raw, cast("_ArtifactModule", raw)


def _pcm(values: bytes) -> str:
    """Encode one independently asserted little-endian Int16 byte sequence."""
    return base64.b64encode(values).decode("ascii")


def _source_audio() -> dict[str, object]:
    return {
        "a": _pcm(b"\x01\x00\x02\x00"),
        "b": _pcm(b"\x03\x00"),
        "expected": _pcm(b"\x09\x00\x08\x00\x07\x00"),
        "aSamples": 2,
        "bSamples": 1,
        "gapSamples": 1_600,
        "expectedSamples": 3,
    }


def _capture_boundary() -> dict[str, object]:
    return {
        "observationOpenedAt": 1,
        "pointerReleaseOrdinal": 6,
        "events": [
            {
                "ordinal": 1,
                "kind": "observation-open",
                "performanceNow": 1.25,
                "contextId": None,
                "contextState": None,
                "contextCurrentTime": None,
                "arm": "diagnostic",
            }
        ],
        "errors": [],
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
                "id": "context-1",
                "sampleRate": 16_000,
                "initialState": "running",
                "createdAt": 2,
                "finalState": "running",
                "finalCurrentTime": 0.5,
            }
        ],
        "nodes": [
            {
                "id": "node-1",
                "processor": "mic-capture",
                "contextId": "context-1",
                "commands": [
                    {"ordinal": 3, "command": "start"},
                    {"ordinal": 7, "command": "stop"},
                ],
                "activeRunId": None,
            }
        ],
        "sources": [
            {
                "id": "source-1",
                "contextId": "context-1",
                "trackIds": ["track-1"],
                "connects": [{"ordinal": 2, "targetNodeId": "node-1"}],
            }
        ],
        "tracks": [
            {
                "id": "track-1",
                "kind": "audio",
                "readyState": "live",
                "initialEnabled": True,
                "transitions": [],
                "finalEnabled": True,
                "finalReadyState": "live",
            }
        ],
        "runs": [
            {
                "id": "run-1",
                "nodeId": "node-1",
                "contextId": "context-1",
                "sourceIds": ["source-1"],
                "sourceIdsAtStart": ["source-1"],
                "trackIds": ["track-1"],
                "startOrdinal": 3,
                "stopOrdinal": 7,
                "doneOrdinal": 8,
                "done": True,
                "supersededAt": None,
                "pcmMessages": 1,
                "samples": 2,
                "lastPcmOrdinal": 5,
                "pcm": _pcm(b"\x11\x00\x12\x00"),
            }
        ],
    }


def _source_state() -> dict[str, object]:
    return {
        "preparation": {
            "done": True,
            "error": None,
            "result": {
                "sourceRate": 16_000,
                "monitorRate": 16_000,
                "aSamples": 2,
                "bSamples": 1,
                "gapSamples": 1_600,
                "expectedSamples": 3,
            },
        },
        "scenario": {
            "started": True,
            "sourceAStarted": True,
            "sourceBScheduled": True,
            "sourceBEnded": True,
            "releaseBoundary": "monitor_count_drain",
            "monitorSamplesAtRelease": 8_192,
            "pointerReleased": True,
            "error": None,
        },
        "monitor": {
            "chunks": 12,
            "samples": 8_192,
            "anchorAt": 4,
            "fullMatchAt": 3,
            "tailQuietSamples": 4_096,
            "drainComplete": True,
            "gapSamples": 1_600,
            "silenceWitnessed": True,
            "preStartQuietSamples": 1_664,
            "inserts": [{"buffers": 2, "at": 1}],
        },
        "capture": {
            "mediaRequests": 1,
            "mediaResolved": 1,
            "liveAudioTracks": 1,
            "trackReadyState": "live",
            "trackEnabled": True,
            "contextStates": ["running", "running"],
        },
        "overflow": {
            "monitorMessages": 0,
            "monitorSamples": 0,
            "errors": 0,
            "peers": 0,
            "channels": 0,
        },
        "sourceReleasePointerUps": 1,
        "connection": {"state": "resolved", "error": None, "failure": None},
        "rtcObserver": {
            "peers": [{"iceTransportPolicy": "relay"}],
            "channels": [{"ordered": True, "opened": True}],
        },
        "rtcHarness": {"peerCount": 1, "channelCount": 1},
    }


def _app_state() -> dict[str, object]:
    return {
        "status": "listening",
        "captureActive": False,
        "captureRequested": False,
        "captureArmRequested": False,
        "captureUnavailable": False,
        "captureStreamMode": "microphone",
        "captureContextState": "running",
        "captureNodePresent": True,
        "captureSourcePresent": True,
        "capturedSamples": 2,
        "peerState": "connected",
        "channelState": "open",
    }


def _partial_capture_boundary(*, include_run: bool) -> dict[str, object]:
    """Return real pre-release shapes emitted by the neutral observer."""
    partial = _capture_boundary()
    partial["pointerReleaseOrdinal"] = None
    partial["events"] = [
        {
            "ordinal": 1,
            "kind": "observation-open",
            "performanceNow": 0.9,
            "contextId": None,
            "contextState": None,
            "contextCurrentTime": None,
            "arm": "diagnostic",
        },
        {
            "ordinal": 2,
            "kind": "source-created",
            "performanceNow": 1.0,
            "contextId": "context-1",
            "contextState": "running",
            "contextCurrentTime": 0.1,
            "sourceId": "source-1",
            "trackIds": ["track-1"],
            "constructionMs": 61.2,
        },
        {
            "ordinal": 3,
            "kind": "worklet-created",
            "performanceNow": 1.1,
            "contextId": "context-1",
            "contextState": "running",
            "contextCurrentTime": 0.2,
            "nodeId": "node-1",
            "processor": "mic-capture",
        },
        {
            "ordinal": 4,
            "kind": "node-connect",
            "performanceNow": 1.2,
            "contextId": "context-1",
            "contextState": "running",
            "contextCurrentTime": 0.3,
            "sourceId": "source-1",
            "sourceNodeId": None,
            "targetNodeId": "node-1",
        },
        {
            "ordinal": 5,
            "kind": "mic-pointerdown-dispatched",
            "performanceNow": 1.4,
            "contextId": None,
            "contextState": None,
            "contextCurrentTime": None,
            "pointerId": 71,
            "micTarget": "mic",
        },
    ]
    nodes = cast("list[dict[str, object]]", partial["nodes"])
    nodes[0]["commands"] = []
    nodes[0]["activeRunId"] = None
    sources = cast("list[dict[str, object]]", partial["sources"])
    sources[0]["connects"] = [{"ordinal": 4, "targetNodeId": "node-1"}]
    contexts = cast("list[dict[str, object]]", partial["contexts"])
    contexts[0]["finalState"] = None
    contexts[0]["finalCurrentTime"] = None
    tracks = cast("list[dict[str, object]]", partial["tracks"])
    tracks[0]["finalEnabled"] = None
    tracks[0]["finalReadyState"] = None
    partial["runs"] = []
    if include_run:
        events = cast("list[dict[str, object]]", partial["events"])
        events.append(
            {
                "ordinal": 6,
                "kind": "worklet-command",
                "performanceNow": 1.5,
                "contextId": "context-1",
                "contextState": "running",
                "contextCurrentTime": 0.5,
                "nodeId": "node-1",
                "command": "start",
            }
        )
        nodes[0]["commands"] = [{"ordinal": 6, "command": "start"}]
        nodes[0]["activeRunId"] = "run-1"
        partial["runs"] = [
            {
                "id": "run-1",
                "nodeId": "node-1",
                "contextId": "context-1",
                "sourceIds": ["source-1"],
                "sourceIdsAtStart": ["source-1"],
                "trackIds": ["track-1"],
                "startOrdinal": 6,
                "stopOrdinal": None,
                "doneOrdinal": None,
                "done": False,
                "supersededAt": None,
                "pcmMessages": 0,
                "samples": 0,
                "pcm": "",
            }
        ]
    return partial


def _partial_source_state() -> dict[str, object]:
    """Return the source compatibility snapshot before preparation completes."""
    state = _source_state()
    state["preparation"] = {"done": False, "error": None, "result": None}
    state["scenario"] = {
        "started": False,
        "sourceAStarted": False,
        "sourceBScheduled": False,
        "sourceBEnded": False,
        "releaseBoundary": None,
        "monitorSamplesAtRelease": None,
        "pointerReleased": False,
        "error": None,
    }
    state["monitor"] = {
        "chunks": 0,
        "samples": 0,
        "anchorAt": None,
        "fullMatchAt": None,
        "tailQuietSamples": 0,
        "drainComplete": False,
        "gapSamples": 1_600,
        "silenceWitnessed": False,
        "preStartQuietSamples": 0,
        "inserts": [],
    }
    state["capture"] = {
        "mediaRequests": 0,
        "mediaResolved": 0,
        "liveAudioTracks": 0,
        "trackReadyState": None,
        "trackEnabled": None,
        "contextStates": [None, None],
    }
    state["sourceReleasePointerUps"] = 0
    state["connection"] = None
    state["rtcObserver"] = {"peers": [], "channels": []}
    state["rtcHarness"] = {"peerCount": None, "channelCount": None}
    return state


def _partial_app_state() -> dict[str, object]:
    """Return nullable app fields produced before stream/session construction."""
    state = _app_state()
    state.update(
        captureActive=False,
        captureRequested=True,
        captureArmRequested=True,
        captureUnavailable=False,
        captureStreamMode=None,
        captureContextState=None,
        captureNodePresent=False,
        captureSourcePresent=False,
        capturedSamples=0,
        peerState=None,
        channelState=None,
    )
    return state


def _persist(
    root: Path,
    run_id: str,
    *,
    source_audio: object | None = None,
    capture_boundary: object | None = None,
    source_state: object | None = None,
    app_state: object | None = None,
    failure_stages: tuple[str, ...] = (),
    max_bytes: int = _DEFAULT_MAX_BYTES,
) -> _Receipt:
    _, module = _module()
    return module.persist_capture_observation(
        source_audio=_source_audio() if source_audio is None else source_audio,
        capture_boundary=(
            _capture_boundary() if capture_boundary is None else capture_boundary
        ),
        source_state=_source_state() if source_state is None else source_state,
        app_state=_app_state() if app_state is None else app_state,
        failure_stages=failure_stages,
        artifact_root=root,
        run_id=run_id,
        max_bytes=max_bytes,
    )


def _envelope(receipt: _Receipt) -> dict[str, object]:
    raw: object = json.loads(gzip.decompress(receipt.artifact_path.read_bytes()))
    assert isinstance(raw, dict)
    raw_mapping = cast("dict[object, object]", raw)
    assert all(isinstance(key, str) for key in raw_mapping)
    return cast("dict[str, object]", raw_mapping)


def _components(envelope: dict[str, object]) -> dict[str, dict[str, object]]:
    raw = envelope.get("components")
    assert isinstance(raw, dict)
    raw_mapping = cast("dict[object, object]", raw)
    assert all(isinstance(key, str) for key in raw_mapping)
    assert all(isinstance(value, dict) for value in raw_mapping.values())
    for value in raw_mapping.values():
        assert isinstance(value, dict)
        component = cast("dict[object, object]", value)
        assert all(isinstance(key, str) for key in component)
    return cast("dict[str, dict[str, object]]", raw_mapping)


def _stored_value(envelope: dict[str, object], name: str) -> object:
    component = _components(envelope)[name]
    assert component["status"] == "available"
    assert component["reason"] is None
    return component["value"]


def test_public_surface_is_typed_frozen_and_raw_paths_are_repr_hidden(
    tmp_path: Path,
) -> None:
    """The receipt exposes accounting, never browser payloads through repr."""
    raw_module, _ = _module()
    receipt = _persist(tmp_path, "receipt")

    assert receipt.run_directory == tmp_path / "receipt"
    assert receipt.artifact_path == (
        receipt.run_directory / "capture-observation.json.gz"
    )
    assert (
        tuple(status.name for status in receipt.component_statuses) == _COMPONENT_NAMES
    )
    assert all(status.available for status in receipt.component_statuses)
    assert all(status.reason is None for status in receipt.component_statuses)
    assert all(
        status.omitted_unsafe_fields == 0 for status in receipt.component_statuses
    )
    assert "source_audio" not in repr(receipt)
    assert str(tmp_path) not in repr(receipt)
    assert "artifact_path=" not in repr(receipt)
    assert "run_directory=" not in repr(receipt)
    assert "persist_capture_observation" in raw_module.__dict__
    with pytest.raises(FrozenInstanceError):
        receipt.artifact_sha256 = "changed"


def test_four_valid_components_round_trip_independently_without_comparison(
    tmp_path: Path,
) -> None:
    """Each producer's raw value survives under its own purpose-specific key."""
    source_audio = _source_audio()
    capture_boundary = _capture_boundary()
    source_state = _source_state()
    app_state = _app_state()
    _, module = _module()
    receipt = module.persist_capture_observation(
        source_audio=source_audio,
        capture_boundary=capture_boundary,
        source_state=source_state,
        app_state=app_state,
        failure_stages=("completion",),
        artifact_root=tmp_path,
        run_id="independent",
    )
    envelope = _envelope(receipt)

    assert envelope["schema"] == "capture-observation-artifact-v1"
    assert envelope["failure_stages"] == ["completion"]
    assert set(_components(envelope)) == set(_COMPONENT_NAMES)
    assert _stored_value(envelope, "source_audio") == source_audio
    assert _stored_value(envelope, "capture_boundary") == capture_boundary
    assert _stored_value(envelope, "source_state") == source_state
    assert _stored_value(envelope, "app_state") == app_state


@pytest.mark.parametrize("include_run", [False, True])
def test_valid_partial_observations_remain_available_and_round_trip(
    tmp_path: Path, include_run: bool
) -> None:
    """Unfinished producer state is evidence, not component unavailability."""
    capture_boundary = _partial_capture_boundary(include_run=include_run)
    source_state = _partial_source_state()
    app_state = _partial_app_state()
    _, module = _module()
    receipt = module.persist_capture_observation(
        source_audio=_source_audio(),
        capture_boundary=capture_boundary,
        source_state=source_state,
        app_state=app_state,
        failure_stages=("prepare",),
        artifact_root=tmp_path,
        run_id=f"partial-{include_run}",
    )
    envelope = _envelope(receipt)
    statuses = {status.name: status for status in receipt.component_statuses}

    assert statuses["capture_boundary"].available is True
    assert statuses["source_state"].available is True
    assert statuses["app_state"].available is True
    assert _stored_value(envelope, "capture_boundary") == capture_boundary
    assert _stored_value(envelope, "source_state") == source_state
    assert _stored_value(envelope, "app_state") == app_state


@pytest.mark.parametrize("construction_ms", [-0.1, float("nan"), float("inf"), True])
def test_source_creation_duration_must_be_finite_and_nonnegative(
    tmp_path: Path, construction_ms: object
) -> None:
    boundary = _partial_capture_boundary(include_run=False)
    events = cast("list[dict[str, object]]", boundary["events"])
    events[1]["constructionMs"] = construction_ms

    receipt = _persist(tmp_path, "bad-construction-ms", capture_boundary=boundary)
    component = _components(_envelope(receipt))["capture_boundary"]

    assert component["status"] == "unavailable"
    assert component["reason"] == "invalid_schema"


@pytest.mark.parametrize(
    "case", ["completed_with_last", "completed_without_last", "active_partial"]
)
def test_playwright_undefined_run_chunks_is_accepted_and_canonicalized(
    tmp_path: Path, case: str
) -> None:
    """Playwright's ``undefined`` run field becomes None and is omitted safely."""
    boundary = (
        _partial_capture_boundary(include_run=True)
        if case == "active_partial"
        else _capture_boundary()
    )
    runs = cast("list[dict[str, object]]", boundary["runs"])
    original = runs[0]
    if case == "completed_without_last":
        original.pop("lastPcmOrdinal")
    original["chunks"] = None
    before = copy.deepcopy(boundary)
    receipt = _persist(
        tmp_path,
        f"undefined-chunks-{case}",
        capture_boundary=boundary,
    )
    envelope = _envelope(receipt)
    statuses = {status.name: status for status in receipt.component_statuses}
    assert statuses["capture_boundary"].available is True
    raw_stored = _stored_value(envelope, "capture_boundary")
    assert isinstance(raw_stored, dict)
    stored_boundary = cast("dict[object, object]", raw_stored)
    raw_runs = stored_boundary["runs"]
    assert isinstance(raw_runs, list)
    stored_runs = cast("list[object]", raw_runs)
    assert len(stored_runs) == 1
    raw_run = stored_runs[0]
    assert isinstance(raw_run, dict)
    stored = cast("dict[object, object]", raw_run)

    assert boundary == before
    expected_runs = cast("list[dict[str, object]]", before["runs"])
    expected = dict(expected_runs[0])
    expected.pop("chunks")
    assert stored == expected
    assert original["chunks"] is None
    assert "chunks" not in stored
    for name in (
        "pcm",
        "samples",
        "pcmMessages",
        "sourceIds",
        "sourceIdsAtStart",
        "trackIds",
        "startOrdinal",
        "stopOrdinal",
        "doneOrdinal",
        "done",
    ):
        assert stored[name] == original[name]
    if "lastPcmOrdinal" in original:
        assert stored["lastPcmOrdinal"] == original["lastPcmOrdinal"]
    else:
        assert "lastPcmOrdinal" not in stored
    assert statuses["capture_boundary"].omitted_unsafe_fields == 0
    for name in ("source_audio", "source_state", "app_state"):
        assert statuses[name].available is True


@pytest.mark.parametrize(
    "chunks",
    [
        ["PRIVATE_CHUNKS_LIST_SENTINEL"],
        {"private": "PRIVATE_CHUNKS_DICT_SENTINEL"},
        "PRIVATE_CHUNKS_STRING_SENTINEL",
    ],
)
def test_nonnull_run_chunks_is_component_local_invalid_schema_without_leakage(
    tmp_path: Path, chunks: object
) -> None:
    """Only the Playwright None placeholder is admissible; raw chunks fail closed."""
    boundary = _capture_boundary()
    runs = cast("list[dict[str, object]]", boundary["runs"])
    runs[0]["chunks"] = chunks
    receipt = _persist(tmp_path, "private-nonnull-chunks", capture_boundary=boundary)
    envelope = _envelope(receipt)
    components = _components(envelope)
    encoded = json.dumps(envelope, sort_keys=True)

    assert components["capture_boundary"]["status"] == "unavailable"
    assert components["capture_boundary"]["reason"] == "invalid_schema"
    assert components["capture_boundary"]["value"] is None
    assert "PRIVATE_CHUNKS" not in encoded
    assert "PRIVATE_CHUNKS" not in repr(receipt)
    for name in ("source_audio", "source_state", "app_state"):
        assert components[name]["status"] == "available"


@pytest.mark.parametrize(
    "inserts",
    [
        [{"buffers": 3, "at": 1}],
        [{"buffers": 0, "at": 1}],
        [{"buffers": 1}],
        [{"buffers": 1, "at": 1, "zeros": 160}],
        {"buffers": 1, "at": 1},
    ],
)
def test_a_monitor_insert_outside_the_ruled_two_buffers_is_invalid_schema(
    tmp_path: Path, inserts: object
) -> None:
    """Only one or two whole buffers with a position are reportable (2026-10-27)."""
    state = _source_state()
    cast("dict[str, object]", state["monitor"])["inserts"] = inserts
    receipt = _persist(tmp_path, "monitor-insert-bound", source_state=state)
    components = _components(_envelope(receipt))

    assert components["source_state"]["status"] == "unavailable"
    assert components["source_state"]["reason"] == "invalid_schema"
    for name in ("source_audio", "capture_boundary", "app_state"):
        assert components[name]["status"] == "available"


def _release_state(
    scenario_changes: dict[str, object], monitor_changes: dict[str, object]
) -> dict[str, object]:
    state = _source_state()
    cast("dict[str, object]", state["scenario"]).update(scenario_changes)
    cast("dict[str, object]", state["monitor"]).update(monitor_changes)
    return state


_TOLERANT_RELEASE: dict[str, object] = {
    "releaseBoundary": "monitor_count_drain_tolerant"
}
_UNMATCHED: dict[str, object] = {
    "releaseBoundary": None,
    "monitorSamplesAtRelease": None,
    "pointerReleased": False,
    "error": "monitor_unmatched",
}


@pytest.mark.parametrize(
    ("scenario_changes", "monitor_changes"),
    [
        (_TOLERANT_RELEASE, {"anchorAt": None, "fullMatchCompletedAt": 8_000}),
        ({}, {"fullMatchCompletedAt": 3_904}),
        (_UNMATCHED, {"anchorAt": None, "fullMatchAt": None}),
    ],
    ids=["tolerant_release", "exact_release_with_completion", "monitor_unmatched"],
)
def test_the_probes_release_paths_and_named_monitor_failure_are_admitted(
    tmp_path: Path,
    scenario_changes: dict[str, object],
    monitor_changes: dict[str, object],
) -> None:
    """Both release boundaries and the fast-fail name round-trip unchanged."""
    state = _release_state(scenario_changes, monitor_changes)
    receipt = _persist(tmp_path, "release-paths", source_state=state)
    envelope = _envelope(receipt)
    statuses = {status.name: status for status in receipt.component_statuses}

    assert statuses["source_state"].available is True
    assert _stored_value(envelope, "source_state") == state


@pytest.mark.parametrize(
    ("scenario_changes", "monitor_changes"),
    [
        (_TOLERANT_RELEASE, {"anchorAt": 4, "fullMatchCompletedAt": 8_000}),
        (_TOLERANT_RELEASE, {"anchorAt": None}),
        (_TOLERANT_RELEASE, {"anchorAt": None, "fullMatchCompletedAt": None}),
        ({"releaseBoundary": "diagnostic_deadline"}, {}),
        ({"releaseBoundary": ["monitor_count_drain"]}, {}),
        ({"error": "monitor_lost"}, {}),
        ({"error": {"code": "monitor_unmatched"}}, {}),
        ({}, {"fullMatchCompletedAt": -1}),
        ({}, {"fullMatchCompletedAt": True}),
        ({}, {"fullMatchCompletedAt": "8000"}),
    ],
    ids=[
        "tolerant_with_exact_anchor",
        "tolerant_without_completion_key",
        "tolerant_with_null_completion",
        "unregistered_boundary",
        "unhashable_boundary",
        "unregistered_error",
        "unhashable_error",
        "negative_completion",
        "boolean_completion",
        "text_completion",
    ],
)
def test_a_release_outside_the_probes_rule_is_invalid_schema(
    tmp_path: Path,
    scenario_changes: dict[str, object],
    monitor_changes: dict[str, object],
) -> None:
    """A tolerant release needs no exact anchor and a completion index; types are strict."""
    state = _release_state(scenario_changes, monitor_changes)
    receipt = _persist(tmp_path, "release-rule", source_state=state)
    components = _components(_envelope(receipt))

    assert components["source_state"]["status"] == "unavailable"
    assert components["source_state"]["reason"] == "invalid_schema"
    for name in ("source_audio", "capture_boundary", "app_state"):
        assert components[name]["status"] == "available"


# `run.startReport` as `CAPTURE_BOUNDARY_PROBE` copies it from the worker's
# `done` message (`runReport` in mic-capture-worker.js): the track-processor
# worker after a judged frame, the same worker before any frame, and the
# worklet path, whose `done` carries none of the four keys.
_PROBE_START_REPORTS: dict[str, dict[str, object]] = {
    "worker_judged": {
        "droppedAtStart": 3,
        "firstRecord": {"timestampUs": 1_712_000_250, "mappedEndUs": 4_525_118.75},
        "startAt": 4_520.125,
        "sourceFirstTimestampsUs": [1_712_000_250, 1_712_010_250],
    },
    "worker_before_first_frame": {
        "droppedAtStart": 0,
        "firstRecord": None,
        "startAt": 4_520.125,
        "sourceFirstTimestampsUs": [],
    },
    "worklet": {
        "droppedAtStart": None,
        "firstRecord": None,
        "startAt": None,
        "sourceFirstTimestampsUs": None,
    },
}


@pytest.mark.parametrize(
    ("report_shape", "source_start_frame"),
    [
        ("worker_judged", 4_800),
        ("worker_before_first_frame", 0),
        ("worklet", None),
    ],
)
def test_the_probes_start_report_and_source_start_frame_are_admitted(
    tmp_path: Path, report_shape: str, source_start_frame: int | None
) -> None:
    """The AC-1 probe's diagnostic fields are evidence, not a schema violation."""
    boundary = _capture_boundary()
    runs = cast("list[dict[str, object]]", boundary["runs"])
    runs[0]["startReport"] = copy.deepcopy(_PROBE_START_REPORTS[report_shape])
    state = _source_state()
    state["sourceStartFrame"] = source_start_frame
    receipt = _persist(
        tmp_path,
        f"start-report-{report_shape}",
        capture_boundary=boundary,
        source_state=state,
    )
    envelope = _envelope(receipt)
    statuses = {status.name: status for status in receipt.component_statuses}

    assert statuses["capture_boundary"].available is True
    assert statuses["source_state"].available is True
    assert _stored_value(envelope, "capture_boundary") == boundary
    assert _stored_value(envelope, "source_state") == state


def _with_start_report(**changes: object) -> dict[str, object]:
    report = copy.deepcopy(_PROBE_START_REPORTS["worker_judged"])
    report.update(changes)
    return report


_MALFORMED_START_REPORTS: list[object] = [
    None,
    [],
    _with_start_report(tailBy="data"),
    {
        key: value
        for key, value in _PROBE_START_REPORTS["worker_judged"].items()
        if key != "startAt"
    },
    _with_start_report(droppedAtStart=-1),
    _with_start_report(droppedAtStart=1.5),
    _with_start_report(droppedAtStart=True),
    _with_start_report(firstRecord={"timestampUs": 1}),
    _with_start_report(
        firstRecord={"timestampUs": 1, "mappedEndUs": 2.5, "durationUs": 10_000}
    ),
    _with_start_report(firstRecord={"timestampUs": 1.5, "mappedEndUs": 2.5}),
    _with_start_report(firstRecord={"timestampUs": -1, "mappedEndUs": 2.5}),
    _with_start_report(firstRecord={"timestampUs": 1, "mappedEndUs": float("nan")}),
    _with_start_report(firstRecord={"timestampUs": 1, "mappedEndUs": None}),
    _with_start_report(firstRecord=[1, 2.5]),
    _with_start_report(startAt=float("inf")),
    _with_start_report(startAt="4520"),
    _with_start_report(sourceFirstTimestampsUs=[1, 2, 3]),
    _with_start_report(sourceFirstTimestampsUs=[-1]),
    _with_start_report(sourceFirstTimestampsUs=[1.5]),
    _with_start_report(sourceFirstTimestampsUs=[None]),
    _with_start_report(sourceFirstTimestampsUs=1),
]


@pytest.mark.parametrize("report", _MALFORMED_START_REPORTS)
def test_a_start_report_outside_the_probe_shape_is_invalid_schema(
    tmp_path: Path, report: object
) -> None:
    """Exact keys, strict types, and the two-frame bound fail closed per run."""
    boundary = _capture_boundary()
    cast("list[dict[str, object]]", boundary["runs"])[0]["startReport"] = report
    receipt = _persist(tmp_path, "bad-start-report", capture_boundary=boundary)
    components = _components(_envelope(receipt))

    assert components["capture_boundary"]["status"] == "unavailable"
    assert components["capture_boundary"]["reason"] == "invalid_schema"
    for name in ("source_audio", "source_state", "app_state"):
        assert components[name]["status"] == "available"


@pytest.mark.parametrize("frame", [-1, 1.5, True, "4800", float("nan")])
def test_a_source_start_frame_that_is_not_a_nullable_count_is_invalid_schema(
    tmp_path: Path, frame: object
) -> None:
    """The stimulus's first source frame is a count of frames or unknown."""
    state = _source_state()
    state["sourceStartFrame"] = frame
    receipt = _persist(tmp_path, "bad-source-start-frame", source_state=state)
    components = _components(_envelope(receipt))

    assert components["source_state"]["status"] == "unavailable"
    assert components["source_state"]["reason"] == "invalid_schema"
    for name in ("source_audio", "capture_boundary", "app_state"):
        assert components[name]["status"] == "available"


@pytest.mark.parametrize("component", ["capture_boundary", "source_state"])
def test_an_unregistered_extra_key_still_reds_beside_the_probe_fields(
    tmp_path: Path, component: str
) -> None:
    """Admitting the two probe fields admits nothing else."""
    boundary = _capture_boundary()
    run = cast("list[dict[str, object]]", boundary["runs"])[0]
    run["startReport"] = copy.deepcopy(_PROBE_START_REPORTS["worker_judged"])
    state = _source_state()
    state["sourceStartFrame"] = 4_800
    if component == "capture_boundary":
        run["endReport"] = None
    else:
        state["sourceEndFrame"] = None
    receipt = _persist(
        tmp_path,
        f"extra-key-{component}",
        capture_boundary=boundary,
        source_state=state,
    )
    components = _components(_envelope(receipt))

    assert components[component]["status"] == "unavailable"
    assert components[component]["reason"] == "invalid_schema"


@pytest.mark.parametrize("missing", _COMPONENT_NAMES)
def test_missing_component_does_not_suppress_other_raw_components(
    tmp_path: Path, missing: str
) -> None:
    """A missing observer is recorded locally while the other three persist."""
    values: dict[str, object | None] = {
        "source_audio": _source_audio(),
        "capture_boundary": _capture_boundary(),
        "source_state": _source_state(),
        "app_state": _app_state(),
    }
    values[missing] = None
    _, module = _module()
    receipt = module.persist_capture_observation(
        source_audio=values["source_audio"],
        capture_boundary=values["capture_boundary"],
        source_state=values["source_state"],
        app_state=values["app_state"],
        failure_stages=("completion",),
        artifact_root=tmp_path,
        run_id=f"missing-{missing}",
    )
    components = _components(_envelope(receipt))

    assert components[missing] == {
        "status": "unavailable",
        "reason": "missing",
        "omittedUnsafeFields": 0,
        "value": None,
    }
    for name, expected in values.items():
        if name != missing:
            assert components[name]["value"] == expected
            assert components[name]["status"] == "available"


def test_all_components_can_be_explicitly_unavailable(tmp_path: Path) -> None:
    """An observation failure produces no fabricated empty browser evidence."""
    _, module = _module()
    receipt = module.persist_capture_observation(
        source_audio=None,
        capture_boundary=None,
        source_state=None,
        app_state=None,
        failure_stages=("prepare", "native_trace"),
        artifact_root=tmp_path,
        run_id="all-unavailable",
    )
    components = _components(_envelope(receipt))

    assert all(item["status"] == "unavailable" for item in components.values())
    assert all(item["reason"] == "missing" for item in components.values())
    assert all(item["value"] is None for item in components.values())
    assert all(not status.available for status in receipt.component_statuses)


_SOURCE_MUTATIONS: list[
    tuple[Callable[[dict[str, object]], dict[str, object]], str]
] = [
    (lambda value: value | {"a": "%%%"}, "invalid_schema"),
    (lambda value: value | {"a": _pcm(b"\x00")}, "invalid_schema"),
    (lambda value: value | {"aSamples": 3}, "invalid_schema"),
    (lambda value: value | {"gapSamples": -1}, "invalid_schema"),
    (lambda value: value | {"expectedSamples": True}, "invalid_schema"),
    (lambda value: value | {"private": "not allowed"}, "invalid_schema"),
    (lambda _value: {"traceEvents": []}, "invalid_schema"),
]


@pytest.mark.parametrize(
    ("mutate", "reason"),
    _SOURCE_MUTATIONS,
)
def test_invalid_source_audio_is_local_unavailable_without_raw_fallback(
    tmp_path: Path,
    mutate: Callable[[dict[str, object]], dict[str, object]],
    reason: str,
) -> None:
    """Base64, Int16, count, key, and native-trace confusion fail closed."""
    bad = mutate(_source_audio())
    receipt = _persist(tmp_path, "bad-source", source_audio=bad)
    envelope = _envelope(receipt)
    component = _components(envelope)["source_audio"]

    assert component["status"] == "unavailable"
    assert component["reason"] == reason
    assert component["value"] is None
    assert json.dumps(bad, sort_keys=True) not in json.dumps(envelope, sort_keys=True)
    assert _stored_value(envelope, "capture_boundary") == _capture_boundary()


_BOUNDARY_MUTATIONS: list[dict[str, object]] = [
    {"observationOpenedAt": float("nan")},
    {"pointerReleaseOrdinal": float("inf")},
    {"events": [[[[[["too deep"]]]]]]},
    {"events": [{}] * 20_001},
    {"events": [{"kind": "x" * 4_097}]},
    {"runs": [{"pcm": _pcm(b"\x00"), "samples": 1}]},
    {"traceEvents": []},
]


@pytest.mark.parametrize(
    "mutation",
    _BOUNDARY_MUTATIONS,
)
def test_malformed_capture_boundary_is_local_unavailable(
    tmp_path: Path, mutation: dict[str, object]
) -> None:
    """Nonfinite, deep, large, malformed PCM, and raw-native shapes are rejected."""
    bad = _capture_boundary()
    bad.update(mutation)
    receipt = _persist(tmp_path, "bad-boundary", capture_boundary=bad)
    envelope = _envelope(receipt)
    component = _components(envelope)["capture_boundary"]

    assert component["status"] == "unavailable"
    assert component["reason"] in {"invalid_schema", "component_limit"}
    assert component["value"] is None
    assert _stored_value(envelope, "source_audio") == _source_audio()


@pytest.mark.parametrize(
    "component_name", ["app_state", "source_state", "capture_boundary"]
)
def test_lone_surrogate_makes_only_its_component_unavailable(
    tmp_path: Path, component_name: str
) -> None:
    """Invalid UTF-8 is contained before whole-envelope encoding."""
    values: dict[str, dict[str, object]] = {
        "source_audio": _source_audio(),
        "capture_boundary": _capture_boundary(),
        "source_state": _source_state(),
        "app_state": _app_state(),
    }
    if component_name == "app_state":
        values[component_name]["status"] = "\ud800"
    elif component_name == "source_state":
        capture = cast("dict[str, object]", values[component_name]["capture"])
        capture["trackReadyState"] = "\ud800"
    else:
        events = cast("list[dict[str, object]]", values[component_name]["events"])
        events[0]["arm"] = "\ud800"
    _, module = _module()
    receipt = module.persist_capture_observation(
        source_audio=values["source_audio"],
        capture_boundary=values["capture_boundary"],
        source_state=values["source_state"],
        app_state=values["app_state"],
        failure_stages=(),
        artifact_root=tmp_path,
        run_id=f"surrogate-{component_name}",
    )
    components = _components(_envelope(receipt))

    assert receipt.artifact_path.is_file()
    assert components[component_name]["status"] == "unavailable"
    assert components[component_name]["reason"] == "invalid_schema"
    for name in _COMPONENT_NAMES:
        if name != component_name:
            assert components[name]["status"] == "available"
            assert components[name]["value"] == values[name]


@pytest.mark.parametrize("limit_name", ["runs", "events"])
def test_capture_producer_collection_limits_are_component_local(
    tmp_path: Path, limit_name: str
) -> None:
    """The formatter enforces the observer's 32-run and 2048-event capacities."""
    boundary = _capture_boundary()
    if limit_name == "runs":
        row = cast("list[dict[str, object]]", boundary["runs"])[0]
        runs: list[dict[str, object]] = []
        commands: list[dict[str, object]] = []
        for index in range(33):
            start = 100 + index * 4
            current = copy.deepcopy(row)
            current.update(
                id=f"run-{index + 1}",
                startOrdinal=start,
                stopOrdinal=start + 2,
                doneOrdinal=start + 3,
                lastPcmOrdinal=start + 1,
            )
            runs.append(current)
            commands.extend(
                [
                    {"ordinal": start, "command": "start"},
                    {"ordinal": start + 2, "command": "stop"},
                ]
            )
        boundary["runs"] = runs
        nodes = cast("list[dict[str, object]]", boundary["nodes"])
        nodes[0]["commands"] = commands
        observed = len(cast("list[object]", boundary["runs"]))
        threshold = 32
    else:
        row = cast("list[dict[str, object]]", boundary["events"])[0]
        events: list[dict[str, object]] = []
        for index in range(2_049):
            current = copy.deepcopy(row)
            current["ordinal"] = index + 1
            current["performanceNow"] = float(index + 1)
            events.append(current)
        boundary["events"] = events
        observed = len(cast("list[object]", boundary["events"]))
        threshold = 2_048
    receipt = _persist(
        tmp_path,
        f"producer-limit-{limit_name}",
        capture_boundary=boundary,
    )
    envelope = _envelope(receipt)
    components = _components(envelope)

    print(
        "CAPTURE_OBSERVATION_LIMIT "
        + json.dumps(
            {"limit": limit_name, "observed": observed, "threshold": threshold},
            sort_keys=True,
        ),
        flush=True,
    )
    assert observed == threshold + 1
    assert components["capture_boundary"]["status"] == "unavailable"
    assert components["capture_boundary"]["reason"] == "component_limit"
    assert _stored_value(envelope, "source_audio") == _source_audio()
    assert _stored_value(envelope, "source_state") == _source_state()
    assert _stored_value(envelope, "app_state") == _app_state()


def test_oversized_run_pcm_is_rejected_before_its_base64_decode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The 256000-sample producer cap precedes work proportional to rejected PCM."""
    _, module = _module()
    boundary = _capture_boundary()
    runs = cast("list[dict[str, object]]", boundary["runs"])
    subject = _pcm(b"\x55\x00" * 256_001)
    runs[0]["pcm"] = subject
    runs[0]["samples"] = 256_001
    real_decoder = base64.b64decode
    decoded = {"total": 0, "subject": 0}

    def observed_decode(value: str, *, validate: bool = False) -> bytes:
        decoded["total"] += 1
        if value == subject:
            decoded["subject"] += 1
        return real_decoder(value, validate=validate)

    monkeypatch.setattr(base64, "b64decode", observed_decode)
    receipt = module.persist_capture_observation(
        source_audio=_source_audio(),
        capture_boundary=boundary,
        source_state=_source_state(),
        app_state=_app_state(),
        failure_stages=(),
        artifact_root=tmp_path,
        run_id="oversized-run-pcm",
    )
    envelope = _envelope(receipt)
    component = _components(envelope)["capture_boundary"]

    print(
        "CAPTURE_OBSERVATION_PCM_LIMIT "
        + json.dumps(
            {
                "observedSamples": 256_001,
                "thresholdSamples": 256_000,
                "sourceDecodes": decoded["total"] - decoded["subject"],
                "subjectDecodes": decoded["subject"],
            },
            sort_keys=True,
        ),
        flush=True,
    )
    assert component["status"] == "unavailable"
    assert component["reason"] == "component_limit"
    assert decoded["subject"] == 0
    assert decoded["total"] == 3
    assert _stored_value(envelope, "source_audio") == _source_audio()
    assert _stored_value(envelope, "source_state") == _source_state()
    assert _stored_value(envelope, "app_state") == _app_state()


def test_private_browser_types_and_error_status_are_normalized_not_dropped(
    tmp_path: Path,
) -> None:
    """Private type/status text is omitted while valid state remains available."""
    private = "PRIVATE_TYPE_SENTINEL"
    state = _source_state()
    state["preparation"] = {
        "done": True,
        "error": {"code": "source_prepare_failed", "error_type": private},
        "result": None,
    }
    state["connection"] = {
        "state": "rejected",
        "error": private,
        "failure": {
            "name": private,
            "message": private,
            "stack": private,
            "stage": private,
            "cause": {"name": private, "message": private, "stack": private},
        },
    }
    app = _app_state()
    app["status"] = f"error: {private}"
    _, module = _module()
    receipt = module.persist_capture_observation(
        source_audio=_source_audio(),
        capture_boundary=_capture_boundary(),
        source_state=state,
        app_state=app,
        failure_stages=("completion",),
        artifact_root=tmp_path,
        run_id="private-types",
    )
    encoded = gzip.decompress(receipt.artifact_path.read_bytes())
    envelope = _envelope(receipt)
    stored_state = cast("dict[str, object]", _stored_value(envelope, "source_state"))
    stored_app = cast("dict[str, object]", _stored_value(envelope, "app_state"))
    preparation = cast("dict[str, object]", stored_state["preparation"])
    preparation_error = cast("dict[str, object]", preparation["error"])
    connection = cast("dict[str, object]", stored_state["connection"])
    failure = cast("dict[str, object]", connection["failure"])
    statuses = {status.name: status for status in receipt.component_statuses}

    assert private.encode() not in encoded
    assert preparation_error["error_type"] == "unsupported_error_type"
    assert failure["error_type"] == "unsupported_error_type"
    assert failure["cause_error_type"] == "unsupported_error_type"
    assert stored_app["status"] == "error"
    assert statuses["source_state"].available is True
    assert statuses["source_state"].omitted_unsafe_fields >= 3
    assert statuses["app_state"].available is True
    assert statuses["app_state"].omitted_unsafe_fields >= 1
    assert _stored_value(envelope, "source_audio") == _source_audio()
    assert _stored_value(envelope, "capture_boundary") == _capture_boundary()


def test_browser_failure_text_is_omitted_but_safe_type_facts_and_pcm_remain(
    tmp_path: Path,
) -> None:
    """Private messages/stacks are removed without discarding valid run PCM."""
    private = "PRIVATE_BROWSER_FAILURE_SENTINEL"
    boundary = _capture_boundary()
    boundary["errors"] = [
        {
            "ordinal": 9,
            "kind": "window-error",
            "performanceNow": 2.5,
            "contextId": None,
            "contextState": None,
            "contextCurrentTime": None,
            "message": private,
            "stack": private,
            "filename": private,
            "line": 4,
            "column": 2,
        }
    ]
    state = _source_state()
    state["connection"] = {
        "state": "rejected",
        "error": private,
        "failure": {
            "name": "TypeError",
            "message": private,
            "stack": private,
            "stage": private,
            "cause": {"name": "Error", "message": private, "stack": private},
        },
    }
    receipt = _persist(
        tmp_path,
        "safe-failures",
        capture_boundary=boundary,
        source_state=state,
        failure_stages=("completion",),
    )
    raw = gzip.decompress(receipt.artifact_path.read_bytes())
    envelope = _envelope(receipt)

    assert private.encode() not in raw
    stored_boundary = cast(
        "dict[str, object]", _stored_value(envelope, "capture_boundary")
    )
    assert stored_boundary["runs"] == boundary["runs"]
    statuses = {status.name: status for status in receipt.component_statuses}
    assert statuses["capture_boundary"].omitted_unsafe_fields == 3
    assert statuses["source_state"].omitted_unsafe_fields >= 4
    assert b"TypeError" in raw
    assert b"browser_error" in raw


def test_failure_stages_are_fixed_allowlisted_values(tmp_path: Path) -> None:
    """Caller exception text cannot enter the stage-only failure list."""
    _, module = _module()
    for index, stage in enumerate(
        ("waiter", "persistence", "cleanup", "PRIVATE_STAGE", "", "a" * 129)
    ):
        with pytest.raises(ValueError, match="failure_stages"):
            module.persist_capture_observation(
                source_audio=_source_audio(),
                capture_boundary=_capture_boundary(),
                source_state=_source_state(),
                app_state=_app_state(),
                failure_stages=(stage,),
                artifact_root=tmp_path,
                run_id=f"bad-stage-{index}",
            )
    assert list(tmp_path.iterdir()) == []


def test_failure_stage_whitelist_is_exact_and_preserves_order(tmp_path: Path) -> None:
    """Only the five preregistered driver boundaries enter the artifact."""
    receipt = _persist(tmp_path, "all-stages", failure_stages=_FAILURE_STAGES)

    assert _envelope(receipt)["failure_stages"] == list(_FAILURE_STAGES)


@pytest.mark.parametrize(
    ("component_name", "bad_value"),
    [
        ("source_state", {"preparation": {"done": "yes"}}),
        ("app_state", {"status": 7, "captureActive": False}),
    ],
)
def test_invalid_state_component_is_local_unavailable(
    tmp_path: Path, component_name: str, bad_value: dict[str, object]
) -> None:
    """Source compatibility and shipped app snapshots validate independently."""
    values: dict[str, object] = {
        "source_audio": _source_audio(),
        "capture_boundary": _capture_boundary(),
        "source_state": _source_state(),
        "app_state": _app_state(),
    }
    values[component_name] = bad_value
    _, module = _module()
    receipt = module.persist_capture_observation(
        source_audio=values["source_audio"],
        capture_boundary=values["capture_boundary"],
        source_state=values["source_state"],
        app_state=values["app_state"],
        failure_stages=(),
        artifact_root=tmp_path,
        run_id=f"bad-{component_name}",
    )
    components = _components(_envelope(receipt))

    assert components[component_name]["status"] == "unavailable"
    assert components[component_name]["reason"] == "invalid_schema"
    assert components[component_name]["value"] is None
    for name in _COMPONENT_NAMES:
        if name != component_name:
            assert components[name]["status"] == "available"


def test_forbidden_privacy_surface_never_enters_browser_artifact(
    tmp_path: Path,
) -> None:
    """Purpose-specific schemas reject transcript, analysis, SDP, and native trace."""
    _, module = _module()
    for component_name, forbidden_key in (
        ("source_audio", "transcript"),
        ("capture_boundary", "analysis"),
        ("source_state", "sdp"),
        ("app_state", "traceEvents"),
    ):
        private = f"PRIVATE_FORBIDDEN_VALUE_{component_name}"
        values: dict[str, dict[str, object]] = {
            "source_audio": _source_audio(),
            "capture_boundary": _capture_boundary(),
            "source_state": _source_state(),
            "app_state": _app_state(),
        }
        values[component_name][forbidden_key] = private
        receipt = module.persist_capture_observation(
            source_audio=values["source_audio"],
            capture_boundary=values["capture_boundary"],
            source_state=values["source_state"],
            app_state=values["app_state"],
            failure_stages=(),
            artifact_root=tmp_path,
            run_id=f"forbidden-{component_name}",
        )
        encoded = gzip.decompress(receipt.artifact_path.read_bytes())
        component = _components(_envelope(receipt))[component_name]

        assert component["status"] == "unavailable"
        assert component["reason"] == "invalid_schema"
        assert component["value"] is None
        assert forbidden_key.encode() not in encoded
        assert private.encode() not in encoded


def test_max_bytes_is_positive_integer_and_tighten_only(tmp_path: Path) -> None:
    """The public byte ceiling cannot disable or enlarge the registered bound."""
    _, module = _module()
    for index, max_bytes in enumerate((0, -1, True, _DEFAULT_MAX_BYTES + 1)):
        with pytest.raises(ValueError, match="max_bytes"):
            module.persist_capture_observation(
                source_audio=_source_audio(),
                capture_boundary=_capture_boundary(),
                source_state=_source_state(),
                app_state=_app_state(),
                failure_stages=(),
                artifact_root=tmp_path,
                run_id=f"bad-limit-{index}",
                max_bytes=cast("int", max_bytes),
            )
    assert list(tmp_path.iterdir()) == []


def test_envelope_limit_fails_before_publication(tmp_path: Path) -> None:
    """A valid envelope exceeding a tightened ceiling is never partially stored."""
    _, module = _module()
    with pytest.raises(ValueError, match="capture observation exceeds max_bytes"):
        module.persist_capture_observation(
            source_audio=_source_audio(),
            capture_boundary=_capture_boundary(),
            source_state=_source_state(),
            app_state=_app_state(),
            failure_stages=(),
            artifact_root=tmp_path,
            run_id="too-small",
            max_bytes=64,
        )
    assert list(tmp_path.iterdir()) == []


def test_run_id_uses_the_private_publisher_path_contract(tmp_path: Path) -> None:
    """Callers cannot choose an arbitrary filename or escape the artifact root."""
    _, module = _module()
    for run_id in ("", "../escape", "has/slash", "x" * 65):
        with pytest.raises(ValueError, match="run_id"):
            module.persist_capture_observation(
                source_audio=_source_audio(),
                capture_boundary=_capture_boundary(),
                source_state=_source_state(),
                app_state=_app_state(),
                failure_stages=(),
                artifact_root=tmp_path,
                run_id=run_id,
            )
    assert list(tmp_path.iterdir()) == []


def test_gzip_is_deterministic_and_receipt_sizes_and_hash_match(tmp_path: Path) -> None:
    """Equivalent observations publish byte-identical deterministic envelopes."""
    first = _persist(tmp_path, "deterministic-a")
    second = _persist(tmp_path, "deterministic-b")
    first_bytes = first.artifact_path.read_bytes()
    second_bytes = second.artifact_path.read_bytes()

    assert first_bytes == second_bytes
    assert first.artifact_sha256 == hashlib.sha256(first_bytes).hexdigest()
    assert second.artifact_sha256 == first.artifact_sha256
    assert first.compressed_bytes == len(first_bytes)
    assert first.uncompressed_bytes == len(gzip.decompress(first_bytes))


def test_publication_is_private_exclusive_and_does_not_overwrite(
    tmp_path: Path,
) -> None:
    """One browser artifact owns a private run directory and fixed filename."""
    first = _persist(tmp_path, "exclusive")
    original = first.artifact_path.read_bytes()

    assert stat.S_IMODE(first.run_directory.stat().st_mode) == 0o700
    assert stat.S_IMODE(first.artifact_path.stat().st_mode) == 0o600
    with pytest.raises(FileExistsError):
        _persist(tmp_path, "exclusive", app_state={"status": "replacement"})
    assert first.artifact_path.read_bytes() == original
    assert list(first.run_directory.iterdir()) == [first.artifact_path]


def test_helper_reuses_native_fixed_name_publisher_without_filesystem_clone() -> None:
    """Browser retention shares only the verified publication mechanism."""
    raw_module, _ = _module()
    source_path = Path(cast("str", raw_module.__file__))
    source = source_path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    imports = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    }
    imported_from_native = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        and node.module == "tests.utils.native_trace_artifact"
        for alias in node.names
    }
    called_names = {
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    called_attributes = {
        node.func.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    }
    imported_modules = imports | {
        node.module
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module is not None
    }
    suite_dependencies = {
        node.module
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        and node.module is not None
        and node.module.startswith("tests.suites")
    }

    assert "_publish" in imported_from_native
    assert not {"os", "tempfile"}.intersection(imported_modules)
    assert not suite_dependencies
    forbidden_filesystem_calls = {
        "chmod",
        "fchmod",
        "fsync",
        "link",
        "lstat",
        "mkdir",
        "open",
        "rename",
        "replace",
        "rmdir",
        "stat",
        "unlink",
        "write",
        "write_bytes",
        "write_text",
    }
    assert forbidden_filesystem_calls.isdisjoint(called_names)
    assert forbidden_filesystem_calls.isdisjoint(called_attributes)
    assert "print" not in called_names
    assert "native-media-trace.safe.json.gz" not in source
    assert "capture-observation.json.gz" in source


def test_publication_primary_failure_propagates_without_raw_or_path_leak(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first publisher failure stays primary and no browser value is returned."""
    raw_module, module = _module()
    private = "PRIVATE_PUBLICATION_SENTINEL"
    primary = OSError("fixed publication failure")
    primary.add_note("artifact cleanup failed")

    def fail_publish(*_args: object, **_kwargs: object) -> object:
        raise primary

    monkeypatch.setattr(raw_module, "_PUBLISH", fail_publish)
    source = _source_audio()
    source["a"] = _pcm(private.encode("utf-8") + b"\x00")
    source["aSamples"] = len(base64.b64decode(source["a"])) // 2
    with pytest.raises(OSError, match="fixed publication failure") as raised:
        module.persist_capture_observation(
            source_audio=source,
            capture_boundary=_capture_boundary(),
            source_state=_source_state(),
            app_state=_app_state(),
            failure_stages=("native_trace",),
            artifact_root=tmp_path,
            run_id="publication-failure",
        )

    assert raised.value is primary
    assert raised.value.__notes__ == ["artifact cleanup failed"]
    assert private not in str(raised.value)
    assert str(tmp_path) not in str(raised.value)
    assert list(tmp_path.iterdir()) == []


def test_source_and_app_pcm_are_never_written_under_native_trace_schema(
    tmp_path: Path,
) -> None:
    """Browser bytes use a distinct schema, directory, and fixed artifact name."""
    receipt = _persist(tmp_path, "browser-observation")
    envelope = _envelope(receipt)

    assert envelope["schema"] == "capture-observation-artifact-v1"
    assert receipt.artifact_path.name == "capture-observation.json.gz"
    assert receipt.artifact_path.name != "native-media-trace.safe.json.gz"
    assert "safe_projection" not in envelope
    assert "projection_metadata" not in envelope
    assert "traceEvents" not in envelope
