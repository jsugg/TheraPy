"""Composition contracts for the nonbinding native capture diagnostic driver."""

from __future__ import annotations

import ast
import importlib
import importlib.util
from dataclasses import FrozenInstanceError, dataclass, field, fields, is_dataclass
from pathlib import Path
from types import ModuleType
from typing import Protocol, cast

import pytest

_SOURCE_PROBE_SENTINEL = """/* SOURCE_RTC_PROBE_COMPLETE_SENTINEL */
window.__nativeCapturePrepare = async () => ({done: true});
window.__nativeCaptureStart = () => {};
window.__nativeCaptureSourceAudio = () => ({});
window.__nativeCaptureSnapshot = () => ({});
window.__nativeCaptureCleanup = async () => ({});
"""
_BOUNDARY_PROBE_SENTINEL = """/* CAPTURE_BOUNDARY_PROBE_COMPLETE_SENTINEL */
window.__ac1CaptureBoundaryOpen = () => {};
window.__ac1TrackBoundaryConnection = (promise) => promise;
window.__ac1CaptureBoundaryPointerDown = () => {};
window.__ac1CaptureBoundaryComplete = () => true;
window.__ac1CaptureBoundarySnapshot = () => ({});
window.__ac1CaptureBoundarySourceSnapshot = () => ({});
"""
_BEGIN_MARKER = "native-capture-diagnostic:case:begin"
_END_MARKER = "native-capture-diagnostic:case:end"


class _DriverReceipt(Protocol):
    browser_artifact: object | None
    native_artifact: object | None


class _PageContext(Protocol):
    def new_cdp_session(self, page: object) -> object: ...


class _Page(Protocol):
    @property
    def context(self) -> _PageContext: ...

    def add_init_script(self, script: str) -> None: ...

    def goto(self, url: str) -> object | None: ...

    def evaluate(self, expression: str, arg: object | None = None) -> object: ...

    def wait_for_function(
        self,
        expression: str,
        *,
        arg: object | None = None,
        timeout: float | None = None,
        polling: float | str | None = None,
    ) -> object: ...


class _RunDiagnostic(Protocol):
    def __call__(
        self,
        page: _Page,
        *,
        base_url: str,
        clips: tuple[str, str],
        artifact_root: Path,
        run_id: str,
        timeout_ms: float,
    ) -> _DriverReceipt: ...


class _DriverModule(Protocol):
    run_native_capture_diagnostic: _RunDiagnostic


def _module() -> tuple[ModuleType, _DriverModule]:
    """Load lazily so every missing-feature node collects before failing."""
    spec = importlib.util.find_spec("tests.utils.native_capture_diagnostic")
    assert spec is not None, "missing tests.utils.native_capture_diagnostic"
    raw = importlib.import_module("tests.utils.native_capture_diagnostic")
    return raw, cast("_DriverModule", raw)


@dataclass(frozen=True, slots=True)
class _ArtifactReceipt:
    kind: str
    artifact_path: Path = field(repr=False)


@dataclass(frozen=True, slots=True)
class _TraceResult:
    token: str = field(repr=False)


class _FakeCdpSession:
    """Identity-only public CDP session passed to the collector."""


class _FakeContext:
    def __init__(
        self,
        calls: list[str],
        failures: dict[str, BaseException],
    ) -> None:
        self._calls = calls
        self._failures = failures
        self.session = _FakeCdpSession()

    def new_cdp_session(self, page: object) -> _FakeCdpSession:
        self._calls.append("cdp_session")
        _raise(self._failures, "cdp_session")
        assert isinstance(page, _FakePage)
        return self.session


class _FakePage:
    """Only the public synchronous Page methods used by the future driver."""

    def __init__(
        self,
        calls: list[str],
        failures: dict[str, BaseException],
        snapshots: dict[str, object],
    ) -> None:
        self.calls = calls
        self.failures = failures
        self.snapshots = snapshots
        self.context = _FakeContext(calls, failures)
        self.init_script: str | None = None
        self.gone_to: str | None = None
        self.wait_expression: str | None = None
        self.wait_timeout: float | None = None
        self.gesture_expression: str | None = None
        self.app_state_expression: str | None = None
        self.end_marker_expression: str | None = None
        self.browser_artifact_path: Path | None = None
        self.native_artifact_path: Path | None = None
        self.cleanup_witnesses: list[tuple[str, bool, bool]] = []

    def add_init_script(self, script: str) -> None:
        self.calls.append("init_script")
        self.init_script = script
        _raise(self.failures, "init_script")

    def goto(self, url: str) -> None:
        self.calls.append("goto")
        self.gone_to = url
        _raise(self.failures, "goto")

    def evaluate(self, expression: str, arg: object | None = None) -> object:
        if "__nativeCapturePrepare" in expression:
            self.calls.append("prepare")
            assert arg == ["clip-a", "clip-b"] or arg == ("clip-a", "clip-b")
            _raise(self.failures, "prepare")
            return {"done": True, "error": None, "result": {"sourceRate": 16_000}}
        if "__ac1CaptureBoundaryOpen" in expression:
            self.calls.append("session_gesture")
            self.gesture_expression = expression
            _raise(self.failures, "session_gesture")
            return None
        if "__nativeCaptureSourceAudio" in expression:
            return self._snapshot("source_audio")
        if "__ac1CaptureBoundarySourceSnapshot" in expression:
            return self._snapshot("source_state")
        if "__ac1CaptureBoundarySnapshot" in expression:
            return self._snapshot("capture_boundary")
        if "capturedChunks.reduce" in expression:
            self.app_state_expression = expression
            return self._snapshot("app_state")
        if "disconnectVoice" in expression:
            self.calls.append("disconnect")
            self._witness_publications("disconnect")
            _raise(self.failures, "disconnect")
            return None
        if "__nativeCaptureCleanup" in expression:
            self.calls.append("source_cleanup")
            self._witness_publications("source_cleanup")
            _raise(self.failures, "source_cleanup")
            return {"errors": 0}
        if "performance.mark" in expression:
            self.calls.append("end_marker")
            self.end_marker_expression = expression
            _raise(self.failures, "end_marker")
            return None
        raise AssertionError(f"unexpected evaluate expression: {expression}")

    def wait_for_function(
        self,
        expression: str,
        *,
        arg: object | None = None,
        timeout: float | None = None,
        polling: float | str | None = None,
    ) -> object:
        self.calls.append("completion_wait")
        self.wait_expression = expression
        self.wait_timeout = timeout
        assert arg is None
        assert polling is None or isinstance(polling, (float, str))
        _raise(self.failures, "completion_wait")
        return object()

    def _snapshot(self, name: str) -> object:
        self.calls.append(f"snapshot:{name}")
        _raise(self.failures, f"snapshot:{name}")
        if self.gone_to is None:
            raise RuntimeError("probe unavailable before navigation")
        return self.snapshots[name]

    def _witness_publications(self, stage: str) -> None:
        browser_exists = (
            self.browser_artifact_path is not None
            and self.browser_artifact_path.is_file()
        )
        native_exists = (
            self.native_artifact_path is not None
            and self.native_artifact_path.is_file()
        )
        self.cleanup_witnesses.append((stage, browser_exists, native_exists))


class _FakeCollector:
    def __init__(
        self,
        calls: list[str],
        failures: dict[str, BaseException],
        result: _TraceResult,
    ) -> None:
        self.calls = calls
        self.failures = failures
        self.result = result

    def start(self) -> None:
        self.calls.append("collector_start")
        _raise(self.failures, "collector_start")

    def finish(self) -> _TraceResult:
        self.calls.append("collector_finish")
        _raise(self.failures, "collector_finish")
        return self.result


@dataclass(slots=True)
class _Rig:
    module: _DriverModule
    raw_module: ModuleType
    page: _FakePage
    calls: list[str]
    failures: dict[str, BaseException]
    trace_result: _TraceResult
    browser_inputs: list[dict[str, object]]
    native_inputs: list[dict[str, object]]
    browser_receipt: _ArtifactReceipt
    native_receipt: _ArtifactReceipt
    root: Path


def _raise(failures: dict[str, BaseException], stage: str) -> None:
    failure = failures.get(stage)
    if failure is not None:
        raise failure


def _snapshots() -> dict[str, object]:
    return {
        "source_audio": {
            "a": "SOURCE_SECRET_A",
            "b": "SOURCE_SECRET_B",
            "expected": "SOURCE_SECRET_EXPECTED",
            "aSamples": 1,
            "bSamples": 1,
            "gapSamples": 1_600,
            "expectedSamples": 3,
        },
        "capture_boundary": {
            "runs": [{"pcm": "APP_CAPTURE_SECRET", "samples": 1}],
            "events": [],
        },
        "source_state": {"connection": {"state": "resolved"}, "rtcObserver": {}},
        "app_state": {
            "status": "listening",
            "captureActive": False,
            "captureRequested": False,
            "captureArmRequested": False,
            "captureUnavailable": False,
            "captureStreamMode": "idle",
            "captureContextState": "running",
            "captureNodePresent": True,
            "captureSourcePresent": True,
            "capturedSamples": 1,
            "peerState": "connected",
            "channelState": "open",
        },
    }


def _rig(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _Rig:
    raw_module, module = _module()
    calls: list[str] = []
    failures: dict[str, BaseException] = {}
    trace_result = _TraceResult("RAW_NATIVE_SECRET")
    page = _FakePage(calls, failures, _snapshots())
    browser_inputs: list[dict[str, object]] = []
    native_inputs: list[dict[str, object]] = []
    browser_receipt = _ArtifactReceipt(
        "browser", tmp_path / "case-browser" / "capture-observation.json.gz"
    )
    native_receipt = _ArtifactReceipt(
        "native", tmp_path / "case-native" / "native-media-trace.safe.json.gz"
    )
    page.browser_artifact_path = browser_receipt.artifact_path
    page.native_artifact_path = native_receipt.artifact_path

    def collector_factory(
        page_arg: object, session_arg: object, *, config: object | None = None
    ) -> _FakeCollector:
        calls.append("collector_init")
        assert page_arg is page
        assert session_arg is page.context.session
        assert config is None
        return _FakeCollector(calls, failures, trace_result)

    def persist_browser(
        *,
        source_audio: object | None,
        capture_boundary: object | None,
        source_state: object | None,
        app_state: object | None,
        failure_stages: tuple[str, ...],
        artifact_root: Path,
        run_id: str,
        max_bytes: int = 8 * 1024 * 1024,
    ) -> _ArtifactReceipt:
        calls.append("browser_publish")
        browser_inputs.append(
            {
                "source_audio": source_audio,
                "capture_boundary": capture_boundary,
                "source_state": source_state,
                "app_state": app_state,
                "failure_stages": failure_stages,
                "artifact_root": artifact_root,
                "run_id": run_id,
                "max_bytes": max_bytes,
            }
        )
        _raise(failures, "browser_publish")
        browser_receipt.artifact_path.parent.mkdir(parents=True, exist_ok=False)
        browser_receipt.artifact_path.write_bytes(b"safe-browser-artifact")
        return browser_receipt

    def persist_native(
        result: object,
        *,
        marker_names: tuple[str, ...],
        artifact_root: Path,
        run_id: str,
        limits: object | None = None,
    ) -> _ArtifactReceipt:
        calls.append("native_publish")
        native_inputs.append(
            {
                "result": result,
                "marker_names": marker_names,
                "artifact_root": artifact_root,
                "run_id": run_id,
                "limits": limits,
            }
        )
        _raise(failures, "native_publish")
        native_receipt.artifact_path.parent.mkdir(parents=True, exist_ok=False)
        native_receipt.artifact_path.write_bytes(b"safe-native-artifact")
        return native_receipt

    monkeypatch.setattr(raw_module, "NativeTraceCollector", collector_factory)
    monkeypatch.setattr(raw_module, "persist_capture_observation", persist_browser)
    monkeypatch.setattr(raw_module, "persist_native_media_trace", persist_native)
    monkeypatch.setattr(raw_module, "SOURCE_RTC_PROBE", _SOURCE_PROBE_SENTINEL)
    monkeypatch.setattr(raw_module, "CAPTURE_BOUNDARY_PROBE", _BOUNDARY_PROBE_SENTINEL)
    return _Rig(
        module=module,
        raw_module=raw_module,
        page=page,
        calls=calls,
        failures=failures,
        trace_result=trace_result,
        browser_inputs=browser_inputs,
        native_inputs=native_inputs,
        browser_receipt=browser_receipt,
        native_receipt=native_receipt,
        root=tmp_path,
    )


def _run(rig: _Rig) -> _DriverReceipt:
    return rig.module.run_native_capture_diagnostic(
        rig.page,
        base_url="http://127.0.0.1:8765",
        clips=("clip-a", "clip-b"),
        artifact_root=rig.root,
        run_id="case",
        timeout_ms=8_000,
    )


def _index(calls: list[str], name: str) -> int:
    return calls.index(name)


_RAW_COMPONENT_REFERENCES = frozenset(
    {
        "source_audio",
        "capture_boundary",
        "source_state",
        "app_state",
        "a",
        "b",
        "expected",
        "pcm",
        "runs",
        "samples",
    }
)


def _references_raw_component(node: ast.AST) -> bool:
    """Recognize obvious local raw-component names and nested string keys."""
    return any(
        (isinstance(child, ast.Name) and child.id in _RAW_COMPONENT_REFERENCES)
        or (
            isinstance(child, ast.Constant)
            and isinstance(child.value, str)
            and child.value in _RAW_COMPONENT_REFERENCES
        )
        for child in ast.walk(node)
    )


def test_normal_path_orders_trace_browser_and_cleanup_boundaries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tracing starts before navigation and both artifacts precede cleanup."""
    rig = _rig(tmp_path, monkeypatch)
    receipt = _run(rig)

    assert rig.calls == [
        "init_script",
        "cdp_session",
        "collector_init",
        "collector_start",
        "goto",
        "prepare",
        "session_gesture",
        "completion_wait",
        "snapshot:source_audio",
        "snapshot:capture_boundary",
        "snapshot:source_state",
        "snapshot:app_state",
        "browser_publish",
        "end_marker",
        "collector_finish",
        "native_publish",
        "disconnect",
        "source_cleanup",
    ]
    assert receipt.browser_artifact is rig.browser_receipt
    assert receipt.native_artifact is rig.native_receipt
    assert is_dataclass(receipt)
    assert not isinstance(receipt, type)
    assert tuple(item.name for item in fields(receipt)) == (
        "browser_artifact",
        "native_artifact",
    )
    with pytest.raises(FrozenInstanceError):
        receipt.browser_artifact = None
    assert rig.page.gone_to == "http://127.0.0.1:8765/"
    assert rig.page.wait_timeout == 8_000
    assert rig.page.cleanup_witnesses == [
        ("disconnect", True, True),
        ("source_cleanup", True, True),
    ]
    assert rig.browser_inputs[0]["failure_stages"] == ()


def test_single_init_script_marks_before_source_then_boundary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first document mark precedes both neutral scripts in one init body."""
    rig = _rig(tmp_path, monkeypatch)
    _run(rig)
    script = rig.page.init_script

    assert isinstance(script, str)
    marker = script.index(f'performance.mark("{_BEGIN_MARKER}")')
    source = script.index(_SOURCE_PROBE_SENTINEL)
    boundary = script.index(_BOUNDARY_PROBE_SENTINEL)
    assert marker < source < boundary
    assert rig.calls.count("init_script") == 1
    assert script.count(_SOURCE_PROBE_SENTINEL) == 1
    assert script.count(_BOUNDARY_PROBE_SENTINEL) == 1
    assert "AC1_PROBE" not in script
    assert "__ac1ExactAudio" not in script


def test_gesture_is_immediate_and_completion_wait_requires_liveness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One task opens, connects, presses, and starts without graph-ready delay."""
    rig = _rig(tmp_path, monkeypatch)
    _run(rig)
    gesture_call = rig.calls[_index(rig.calls, "session_gesture")]
    expression = rig.page.gesture_expression

    assert gesture_call == "session_gesture"
    assert isinstance(expression, str)
    assert "__ac1CaptureBoundaryOpen" in expression
    assert "__ac1TrackBoundaryConnection" in expression
    assert "startConversation({ newSession: true })" in expression
    assert "__ac1CaptureBoundaryPointerDown" in expression
    assert "__nativeCaptureStart" in expression
    assert expression.index("__ac1CaptureBoundaryOpen") < expression.index(
        "__ac1TrackBoundaryConnection"
    )
    assert expression.index("__ac1TrackBoundaryConnection") < expression.index(
        "startConversation"
    )
    assert expression.index("startConversation") < expression.index(
        "__ac1CaptureBoundaryPointerDown"
    )
    assert expression.index("__ac1CaptureBoundaryPointerDown") < expression.index(
        "__nativeCaptureStart"
    )
    assert "captureSource !== null" not in expression
    assert "await" not in expression
    assert "setTimeout" not in expression
    assert "waitFor" not in expression
    assert rig.page.wait_expression is not None
    assert "__ac1CaptureBoundaryComplete()" in rig.page.wait_expression
    assert '__ac1BoundaryConnection?.state === "resolved"' in rig.page.wait_expression
    assert "__ac1Probe.peers.length > 0" in rig.page.wait_expression
    assert "__ac1Probe.channels.length > 0" in rig.page.wait_expression
    assert "|| true" not in rig.page.wait_expression


def test_browser_publication_receives_four_separate_snapshots_and_twelve_app_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Raw source/app evidence stays separate and the lexical app shape is exact."""
    rig = _rig(tmp_path, monkeypatch)
    receipt = _run(rig)
    recorded = rig.browser_inputs[0]

    assert recorded["source_audio"] is rig.page.snapshots["source_audio"]
    assert recorded["capture_boundary"] is rig.page.snapshots["capture_boundary"]
    assert recorded["source_state"] is rig.page.snapshots["source_state"]
    assert recorded["app_state"] is rig.page.snapshots["app_state"]
    app_state = cast("dict[str, object]", recorded["app_state"])
    assert set(app_state) == {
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
    assert rig.page.app_state_expression is not None
    for name in app_state:
        assert name in rig.page.app_state_expression
    assert recorded["run_id"] == "case-browser"
    assert receipt.browser_artifact is rig.browser_receipt
    assert "SOURCE_SECRET" not in repr(receipt)
    assert "APP_CAPTURE_SECRET" not in repr(receipt)


def test_native_publisher_receives_actual_collector_result_and_distinct_run_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Native retention receives the collector object, never manufactured bytes."""
    rig = _rig(tmp_path, monkeypatch)
    receipt = _run(rig)
    recorded = rig.native_inputs[0]

    assert recorded["result"] is rig.trace_result
    assert recorded["run_id"] == "case-native"
    markers = cast("tuple[str, ...]", recorded["marker_names"])
    assert len(markers) == 2
    assert markers[0].endswith(":begin")
    assert markers[1].endswith(":end")
    assert markers == (_BEGIN_MARKER, _END_MARKER)
    assert rig.page.init_script is not None
    assert f'performance.mark("{markers[0]}")' in rig.page.init_script
    assert rig.page.end_marker_expression is not None
    assert f'performance.mark("{markers[1]}")' in rig.page.end_marker_expression
    assert receipt.native_artifact is rig.native_receipt
    assert "RAW_NATIVE_SECRET" not in repr(receipt)


@pytest.mark.parametrize(
    ("component", "call_name"),
    [
        ("source_audio", "snapshot:source_audio"),
        ("capture_boundary", "snapshot:capture_boundary"),
        ("source_state", "snapshot:source_state"),
        ("app_state", "snapshot:app_state"),
    ],
)
def test_one_snapshot_exception_is_primary_after_other_evidence_is_published(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    component: str,
    call_name: str,
) -> None:
    """A failed reader is primary while its peers and both artifacts survive."""
    rig = _rig(tmp_path, monkeypatch)
    primary = RuntimeError("PRIVATE_SNAPSHOT_SENTINEL")
    rig.failures[call_name] = primary

    with pytest.raises(RuntimeError) as raised:
        _run(rig)

    recorded = rig.browser_inputs[0]

    assert raised.value is primary
    assert recorded[component] is None
    for name in ("source_audio", "capture_boundary", "source_state", "app_state"):
        if name != component:
            assert recorded[name] is rig.page.snapshots[name]
    assert recorded["failure_stages"] == ("completion",)
    assert rig.browser_receipt.artifact_path.is_file()
    assert rig.native_receipt.artifact_path.is_file()
    assert rig.page.cleanup_witnesses == [
        ("disconnect", True, True),
        ("source_cleanup", True, True),
    ]


def test_snapshot_returned_none_is_unavailable_without_operational_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An explicit absent value differs from a reader that raised."""
    rig = _rig(tmp_path, monkeypatch)
    rig.page.snapshots["source_audio"] = None
    receipt = _run(rig)

    assert rig.browser_inputs[0]["source_audio"] is None
    assert rig.browser_inputs[0]["failure_stages"] == ()
    assert receipt.browser_artifact is rig.browser_receipt
    assert receipt.native_artifact is rig.native_receipt


def test_completion_failure_is_original_after_both_publications_and_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A missing linked completion remains primary after preserving all evidence."""
    rig = _rig(tmp_path, monkeypatch)
    primary = TimeoutError("PRIVATE_COMPLETION_SENTINEL")
    rig.failures["completion_wait"] = primary

    with pytest.raises(TimeoutError) as raised:
        _run(rig)

    assert raised.value is primary
    assert rig.browser_inputs[0]["failure_stages"] == ("completion",)
    assert _index(rig.calls, "browser_publish") < _index(rig.calls, "disconnect")
    assert _index(rig.calls, "native_publish") < _index(rig.calls, "source_cleanup")
    assert rig.browser_receipt.artifact_path.is_file()
    assert rig.native_receipt.artifact_path.is_file()
    assert rig.page.cleanup_witnesses == [
        ("disconnect", True, True),
        ("source_cleanup", True, True),
    ]


def test_gesture_failure_is_original_and_recorded_before_preservation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A shipped-session/gesture failure skips waiting but preserves both sides."""
    rig = _rig(tmp_path, monkeypatch)
    primary = RuntimeError("PRIVATE_GESTURE_SENTINEL")
    rig.failures["session_gesture"] = primary

    with pytest.raises(RuntimeError) as raised:
        _run(rig)

    assert raised.value is primary
    assert "completion_wait" not in rig.calls
    assert rig.browser_inputs[0]["failure_stages"] == ("gesture",)
    assert rig.browser_receipt.artifact_path.is_file()
    assert rig.native_receipt.artifact_path.is_file()
    assert rig.page.cleanup_witnesses == [
        ("disconnect", True, True),
        ("source_cleanup", True, True),
    ]


def test_browser_publication_failure_does_not_suppress_native_retention(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Native finish/publication and both cleanups run after browser I/O fails."""
    rig = _rig(tmp_path, monkeypatch)
    primary = OSError("PRIVATE_BROWSER_PUBLICATION_SENTINEL")
    rig.failures["browser_publish"] = primary

    with pytest.raises(OSError, match="PRIVATE_BROWSER_PUBLICATION_SENTINEL") as raised:
        _run(rig)

    assert raised.value is primary
    assert "collector_finish" in rig.calls
    assert "native_publish" in rig.calls
    assert "disconnect" in rig.calls
    assert "source_cleanup" in rig.calls
    assert rig.native_receipt.artifact_path.is_file()
    assert rig.page.cleanup_witnesses == [
        ("disconnect", False, True),
        ("source_cleanup", False, True),
    ]


@pytest.mark.parametrize("stage", ["collector_finish", "native_publish"])
def test_native_failure_preserves_browser_artifact_and_runs_both_cleanups(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    """A native-side failure cannot remove already published browser evidence."""
    rig = _rig(tmp_path, monkeypatch)
    primary = RuntimeError(f"PRIVATE_{stage}_SENTINEL")
    rig.failures[stage] = primary

    with pytest.raises(RuntimeError) as raised:
        _run(rig)

    assert raised.value is primary
    assert rig.browser_receipt.artifact_path.is_file()
    assert "disconnect" in rig.calls
    assert "source_cleanup" in rig.calls
    if stage == "collector_finish":
        assert "native_publish" not in rig.calls
    assert rig.page.cleanup_witnesses == [
        ("disconnect", True, False),
        ("source_cleanup", True, False),
    ]


@pytest.mark.parametrize(
    ("primary_stage", "secondary_stage"),
    [("disconnect", "source_cleanup"), ("source_cleanup", None)],
)
def test_cleanup_failures_are_independent_and_first_failure_wins(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    primary_stage: str,
    secondary_stage: str | None,
) -> None:
    """Both cleanups run; the first operational failure keeps its identity."""
    rig = _rig(tmp_path, monkeypatch)
    primary = RuntimeError("PRIVATE_FIRST_CLEANUP_SENTINEL")
    rig.failures[primary_stage] = primary
    if secondary_stage is not None:
        rig.failures[secondary_stage] = OSError("PRIVATE_SECOND_CLEANUP_SENTINEL")

    with pytest.raises(RuntimeError) as raised:
        _run(rig)

    assert raised.value is primary
    assert "disconnect" in rig.calls
    assert "source_cleanup" in rig.calls
    assert all(
        browser and native for _stage, browser, native in rig.page.cleanup_witnesses
    )
    notes = getattr(primary, "__notes__", [])
    assert all("PRIVATE" not in note for note in notes)
    if secondary_stage is not None:
        assert notes
        assert any("cleanup" in note for note in notes)


def test_secondary_failures_add_fixed_notes_without_replacing_original(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Completion identity survives browser I/O, native I/O, and cleanup failures."""
    rig = _rig(tmp_path, monkeypatch)
    primary = TimeoutError("PRIVATE_PRIMARY_SENTINEL")
    rig.failures.update(
        completion_wait=primary,
        browser_publish=OSError("PRIVATE_BROWSER_SENTINEL"),
        native_publish=RuntimeError("PRIVATE_NATIVE_SENTINEL"),
        disconnect=RuntimeError("PRIVATE_DISCONNECT_SENTINEL"),
        source_cleanup=RuntimeError("PRIVATE_SOURCE_CLEANUP_SENTINEL"),
    )

    with pytest.raises(TimeoutError) as raised:
        _run(rig)

    assert raised.value is primary
    notes = getattr(primary, "__notes__", [])
    assert len(notes) == 4
    assert all("PRIVATE" not in note for note in notes)
    assert any("browser persistence" in note for note in notes)
    assert any("native persistence" in note for note in notes)
    assert any("disconnect" in note for note in notes)
    assert any("source cleanup" in note for note in notes)
    assert rig.page.cleanup_witnesses == [
        ("disconnect", False, False),
        ("source_cleanup", False, False),
    ]


def test_collector_start_failure_finishes_attempt_and_never_fabricates_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An attempted collector is finished, but only its actual result is retained."""
    rig = _rig(tmp_path, monkeypatch)
    primary = RuntimeError("PRIVATE_COLLECTOR_START_SENTINEL")
    rig.failures["collector_start"] = primary

    with pytest.raises(RuntimeError) as raised:
        _run(rig)

    assert raised.value is primary
    assert "goto" not in rig.calls
    assert "collector_finish" in rig.calls
    assert rig.native_inputs[0]["result"] is rig.trace_result
    assert "browser_publish" in rig.calls
    assert rig.browser_inputs[0]["failure_stages"] == ("native_trace",)
    assert all(
        rig.browser_inputs[0][name] is None
        for name in ("source_audio", "capture_boundary", "source_state", "app_state")
    )
    assert "disconnect" in rig.calls
    assert "source_cleanup" in rig.calls
    assert rig.page.cleanup_witnesses == [
        ("disconnect", True, True),
        ("source_cleanup", True, True),
    ]


def test_cdp_session_failure_creates_no_collector_or_native_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Failure before collector ownership cannot manufacture native evidence."""
    rig = _rig(tmp_path, monkeypatch)
    primary = RuntimeError("PRIVATE_CDP_SENTINEL")
    rig.failures["cdp_session"] = primary

    with pytest.raises(RuntimeError) as raised:
        _run(rig)

    assert raised.value is primary
    assert "collector_init" not in rig.calls
    assert "collector_finish" not in rig.calls
    assert "native_publish" not in rig.calls
    assert not rig.native_inputs
    assert "goto" not in rig.calls
    assert rig.browser_inputs[0]["failure_stages"] == ("native_trace",)
    assert all(
        rig.browser_inputs[0][name] is None
        for name in ("source_audio", "capture_boundary", "source_state", "app_state")
    )
    assert rig.page.cleanup_witnesses == [
        ("disconnect", True, False),
        ("source_cleanup", True, False),
    ]


def test_end_marker_failure_keeps_actual_finish_and_native_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A marker failure stays primary without discarding the collector result."""
    rig = _rig(tmp_path, monkeypatch)
    primary = RuntimeError("PRIVATE_END_MARKER_SENTINEL")
    rig.failures["end_marker"] = primary

    with pytest.raises(RuntimeError) as raised:
        _run(rig)

    assert raised.value is primary
    assert "collector_finish" in rig.calls
    assert rig.native_inputs[0]["result"] is rig.trace_result
    assert rig.browser_receipt.artifact_path.is_file()
    assert rig.native_receipt.artifact_path.is_file()
    assert rig.page.cleanup_witnesses == [
        ("disconnect", True, True),
        ("source_cleanup", True, True),
    ]


class _FatalDiagnostic(BaseException):
    """Controlled non-Exception primary for cleanup-preservation coverage."""


class _PRIVATE_SECONDARY_TYPE_SENTINEL(BaseException):
    """Controlled private secondary class name that must never become a note."""


def test_secondary_exception_class_name_never_enters_fixed_notes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Secondary cleanup retains fixed stage evidence, never runtime type names."""
    rig = _rig(tmp_path, monkeypatch)
    primary = TimeoutError("controlled primary")
    rig.failures["completion_wait"] = primary
    rig.failures["source_cleanup"] = _PRIVATE_SECONDARY_TYPE_SENTINEL("controlled")
    with pytest.raises(TimeoutError, match="controlled primary") as raised:
        _run(rig)
    assert raised.value is primary
    assert primary.__notes__ == ["native capture diagnostic source cleanup failed"]
    assert all(
        "PRIVATE_SECONDARY_TYPE_SENTINEL" not in note for note in primary.__notes__
    )
    assert rig.browser_receipt.artifact_path.is_file()
    assert rig.native_receipt.artifact_path.is_file()
    assert rig.page.cleanup_witnesses == [
        ("disconnect", True, True),
        ("source_cleanup", True, True),
    ]


def test_baseexception_completion_primary_preserves_evidence_and_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Interrupt-like primaries retain identity across all best-effort stages."""
    rig = _rig(tmp_path, monkeypatch)
    primary = _FatalDiagnostic("PRIVATE_FATAL_SENTINEL")
    rig.failures["completion_wait"] = primary

    with pytest.raises(_FatalDiagnostic) as raised:
        _run(rig)

    assert raised.value is primary
    assert rig.browser_receipt.artifact_path.is_file()
    assert rig.native_receipt.artifact_path.is_file()
    assert rig.browser_inputs[0]["failure_stages"] == ("completion",)
    assert rig.page.cleanup_witnesses == [
        ("disconnect", True, True),
        ("source_cleanup", True, True),
    ]


def test_driver_source_has_no_binding_or_content_comparison_dependency() -> None:
    """The neutral driver reports its witness without making binding voids."""
    raw_module, _ = _module()
    path = Path(cast("str", raw_module.__file__))
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)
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
    raw_relationships = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Compare)
        and any(
            _references_raw_component(left) and _references_raw_component(right)
            for left, right in zip(
                (node.left, *node.comparators[:-1]), node.comparators, strict=True
            )
        )
    ]

    assert "test_press_at_t0_delivers_exact_audio" not in source
    assert "AC1_PROBE" not in source
    assert "_pcm_location" not in source
    assert "_mismatch" not in source
    assert "__ac1ExactAudio" not in source
    assert "concatenate" not in source
    assert "decodeAudio" not in source
    assert not {
        "audioop",
        "base64",
        "binascii",
        "hashlib",
        "logging",
        "numpy",
        "scipy",
        "statistics",
        "struct",
        "sys",
        "wave",
    }.intersection(imported_modules)
    verdict_function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "_judge_failed_source_delivery"
    )
    def prints(root: ast.AST) -> list[ast.Call]:
        return [
            node
            for node in ast.walk(root)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "print"
        ]

    assert len(prints(verdict_function)) == 1
    assert len(prints(tree)) == 1
    assert source.count("SOURCE_DELIVERY_VERDICT") == 1
    assert "declare_void_stimulus" not in source
    assert not raw_relationships
    assert "persist_capture_observation" in source
    assert "persist_native_media_trace" in source
