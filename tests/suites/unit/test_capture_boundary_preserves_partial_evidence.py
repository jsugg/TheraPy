"""Contracts for retaining incomplete AC-1 diagnostic evidence."""

from __future__ import annotations

import ast
import base64
import hashlib
import json
import re
import shutil
import struct
from collections.abc import Iterator
from pathlib import Path
from typing import cast
from uuid import uuid4

import pytest

from tests.suites.dom import test_exact_capture_source_boundary as boundary_module

pytestmark = pytest.mark.unit


def _encoded(*samples: int) -> str:
    pcm = struct.pack(f"<{len(samples)}h", *samples)
    return base64.b64encode(pcm).decode("ascii")


def _sha256_pcm(encoded: str) -> str:
    return hashlib.sha256(base64.b64decode(encoded, validate=True)).hexdigest()


def _exact_audio() -> dict[str, object]:
    source_a = _encoded(11, 12)
    source_b = _encoded(21, 22)
    expected = _encoded(11, 12, 0, 21, 22)
    return {
        "expected": expected,
        "a": source_a,
        "b": source_b,
        "runs": [],
    }


def _incomplete_boundary() -> dict[str, object]:
    return {
        "observationOpenedAt": 4,
        "pointerReleaseOrdinal": None,
        "events": [{"ordinal": 4, "kind": "observation-open"}],
        "contexts": [{"id": "context-1", "finalState": "running"}],
        "nodes": [{"id": "node-1", "commands": [{"ordinal": 7, "command": "start"}]}],
        "sources": [{"id": "source-1", "connects": [{"targetNodeId": "node-1"}]}],
        "tracks": [{"id": "track-1", "transitions": []}],
        "runs": [
            {
                "id": "run-1",
                "nodeId": "node-1",
                "contextId": "context-1",
                "sourceIds": ["source-1"],
                "trackIds": ["track-1"],
                "startOrdinal": 7,
                "stopOrdinal": None,
                "doneOrdinal": None,
                "done": False,
                "pcmMessages": 1,
                "samples": 2,
                "pcm": _encoded(11, 12),
            }
        ],
        "overflow": {"events": 0, "runs": 0, "pcmMessages": 0, "pcmSamples": 0},
    }


def _source_failure() -> dict[str, object]:
    return {
        "preparation": {"done": True, "error": None},
        "monitor": {"fullMatchAt": 8, "drainComplete": False},
        "scenario": {"pointerReleased": False, "sourceBEnded": True},
        "overflow": {"workletRuns": 0},
        "wait_failure": {
            "error_type": "TimeoutError",
            "message": "completion unavailable",
            "expression": "() => window.__ac1CaptureBoundaryComplete()",
        },
    }


def _completed_boundary() -> dict[str, object]:
    boundary = _incomplete_boundary()
    boundary["pointerReleaseOrdinal"] = 10
    run = cast("dict[str, object]", cast("list[object]", boundary["runs"])[0])
    run.update(
        {
            "stopOrdinal": 11,
            "doneOrdinal": 12,
            "done": True,
            "pcmMessages": 2,
            "samples": 5,
            "pcm": _exact_audio()["expected"],
        }
    )
    return boundary


@pytest.fixture
def artifact_root(monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    path = Path(".e2e-tmp") / f"observer-contract-{uuid4().hex}"
    monkeypatch.setattr(boundary_module, "_ARTIFACT_ROOT", path)
    try:
        yield path
    finally:
        if path.exists():
            shutil.rmtree(path)


def _payload(path: Path) -> dict[str, object]:
    raw: object = json.loads(path.read_text())
    assert isinstance(raw, dict)
    mapping = cast("dict[object, object]", raw)
    assert all(isinstance(key, str) for key in mapping)
    return cast("dict[str, object]", mapping)


def _assert_unavailable(analysis: dict[str, object]) -> None:
    assert analysis["analysis_outcome"] == "unavailable"
    assert analysis["full_location"] is None
    assert analysis["a_location"] is None
    assert analysis["b_location"] is None
    assert analysis["selected_samples"] is None
    assert analysis["selected_sha256"] is None


def test_incomplete_run_is_persisted_without_manufacturing_empty_pcm(
    artifact_root: Path,
) -> None:
    boundary = _incomplete_boundary()
    exact = _exact_audio()
    source = _source_failure()

    path, analysis = boundary_module.persist_capture_boundary_evidence(
        "cold", boundary, exact, source
    )

    payload = _payload(path)
    assert path.parent == artifact_root
    assert payload["boundary"] == boundary
    assert payload["exact_audio"] == exact
    assert payload["source"] == source
    _assert_unavailable(analysis)


@pytest.mark.parametrize("missing_component", ["boundary", "exact_audio"])
def test_explicitly_unavailable_snapshot_is_preserved_verbatim(
    artifact_root: Path, missing_component: str
) -> None:
    unavailable: dict[str, object] = {
        "unavailable": {
            "error_type": "Error",
            "message": "snapshot unavailable",
        }
    }
    boundary = (
        unavailable if missing_component == "boundary" else _incomplete_boundary()
    )
    exact = unavailable if missing_component == "exact_audio" else _exact_audio()
    source = _source_failure()

    path, analysis = boundary_module.persist_capture_boundary_evidence(
        "cold", boundary, exact, source
    )

    payload = _payload(path)
    assert payload[missing_component] == unavailable
    _assert_unavailable(analysis)


def test_completed_exact_run_is_evaluated_and_artifact_digest_matches(
    artifact_root: Path,
) -> None:
    exact = _exact_audio()
    expected = cast("str", exact["expected"])
    boundary = _completed_boundary()
    source = _source_failure()

    path, analysis = boundary_module.persist_capture_boundary_evidence(
        "pre_attached", boundary, exact, source
    )

    payload = _payload(path)
    assert payload["boundary"] == boundary
    assert payload["exact_audio"] == exact
    assert payload["source"] == source
    assert analysis["analysis_outcome"] == "evaluated"
    assert analysis["full_location"] == 0
    assert analysis["a_location"] == 0
    assert analysis["b_location"] == 3
    assert analysis["selected_samples"] == 5
    assert analysis["selected_sha256"] == _sha256_pcm(expected)
    assert analysis["expected_sha256"] == _sha256_pcm(expected)
    stored_analysis = _payload(path)["analysis"]
    assert isinstance(stored_analysis, dict)
    returned_analysis = {
        key: value for key, value in analysis.items() if key != "artifact_sha256"
    }
    assert stored_analysis == returned_analysis
    assert analysis["artifact_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()


def test_raw_artifact_precedes_run_selection(
    artifact_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    boundary = _completed_boundary()
    exact = _exact_audio()
    source = _source_failure()
    inspected_before_failure = False

    def fail_selection(_boundary: dict[str, object]) -> object:
        nonlocal inspected_before_failure
        artifacts = list(artifact_root.glob("ac1-capture-boundary-cold-*.json"))
        assert len(artifacts) == 1
        payload = _payload(artifacts[0])
        assert payload["boundary"] == boundary
        assert payload["exact_audio"] == exact
        assert payload["source"] == source
        analysis = cast("dict[str, object]", payload["analysis"])
        assert analysis["analysis_outcome"] == "pending"
        assert analysis["full_location"] is None
        assert analysis["selected_samples"] is None
        assert analysis["selected_sha256"] is None
        inspected_before_failure = True
        raise RuntimeError("selection sentinel")

    monkeypatch.setattr(boundary_module, "_select_run", fail_selection)
    with pytest.raises(RuntimeError, match="selection sentinel"):
        boundary_module.persist_capture_boundary_evidence(
            "cold", boundary, exact, source
        )

    assert inspected_before_failure
    artifacts = list(artifact_root.glob("ac1-capture-boundary-cold-*.json"))
    assert len(artifacts) == 1
    payload = _payload(artifacts[0])
    assert payload["boundary"] == boundary
    assert payload["exact_audio"] == exact
    assert payload["source"] == source
    analysis = cast("dict[str, object]", payload["analysis"])
    assert analysis["analysis_outcome"] in {"pending", "unavailable"}
    assert analysis["full_location"] is None
    assert analysis["selected_samples"] is None
    assert analysis["selected_sha256"] is None


def test_both_capture_diagnostic_arms_track_their_own_start_promise() -> None:
    tree = ast.parse(Path(boundary_module.__file__).read_text())
    arms = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_arm"
    ]
    assert len(arms) == 1
    scripts: list[str] = []
    for node in ast.walk(arms[0]):
        if isinstance(node, ast.Constant):
            value: object = node.value
            if isinstance(value, str) and "startConversation(" in value:
                scripts.append(value)
    assert len(scripts) == 2, scripts
    for script in scripts:
        assert re.search(
            r"window\.__ac1TrackBoundaryConnection\(\s*startConversation\(", script
        ), script
        assert ".then(" not in script, script


def test_capture_diagnostic_collector_uses_the_live_source_snapshot() -> None:
    tree = ast.parse(Path(boundary_module.__file__).read_text())
    collectors = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_collect_evidence"
    ]
    assert len(collectors) == 1
    values: list[str] = []
    for node in ast.walk(collectors[0]):
        if isinstance(node, ast.Constant):
            value: object = node.value
            if isinstance(value, str):
                values.append(value)
    assert "() => window.__ac1CaptureBoundarySourceSnapshot()" in values, values
