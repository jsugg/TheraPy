"""The RCA observer must retain errors and partial state without hiding them."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from collections.abc import Callable, Iterator
from datetime import timedelta
from pathlib import Path
from typing import Literal, cast
from uuid import uuid4

import pytest
from playwright.sync_api import JSHandle, Page, Route

from tests.suites.dom import test_exact_capture_source_boundary as observer
from tests.suites.dom.harness import AppHarness
from tests.suites.e2e.test_press_at_t0_delivers_exact_audio import AC1_PROBE

pytestmark = pytest.mark.dom

type FailureStage = Literal["prepare", "arm", "completion"]
type SnapshotComponent = Literal["boundary", "exact_audio", "source", "app_state"]

_BOUNDARY_KEYS = {
    "events",
    "overflow",
    "contexts",
    "nodes",
    "sources",
    "tracks",
    "runs",
}
_APP_STATE_KEYS = {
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
_COMPLETION_EXPRESSION = "() => window.__ac1CaptureBoundaryComplete()"
_CLEANUP_EXPRESSION = "() => disconnectVoice()"


def _mapping(value: object) -> dict[str, object]:
    assert isinstance(value, dict)
    mapping = cast("dict[object, object]", value)
    assert all(isinstance(key, str) for key in mapping)
    return cast("dict[str, object]", mapping)


def _artifact_payload(artifact_root: Path, arm: str = "cold") -> dict[str, object]:
    artifacts = list(artifact_root.glob(f"ac1-capture-boundary-{arm}-*.json"))
    assert len(artifacts) == 1, artifacts
    return _mapping(json.loads(artifacts[0].read_text()))


def _assert_boundary_shape(value: object) -> None:
    boundary = _mapping(value)
    assert _BOUNDARY_KEYS <= boundary.keys(), boundary
    for key in ("events", "contexts", "nodes", "sources", "tracks", "runs"):
        assert isinstance(boundary[key], list), boundary
    assert isinstance(boundary["overflow"], dict), boundary


def _assert_exact_audio_shape(value: object, *, prepared: bool) -> None:
    exact = _mapping(value)
    if not prepared:
        assert set(exact) == {"unavailable"}, exact
        unavailable = _mapping(exact["unavailable"])
        assert unavailable["error_type"] == "Error", unavailable
        message = unavailable["message"]
        assert isinstance(message, str), unavailable
        assert "null" in message, unavailable
        assert "buffer" in message, unavailable
        return
    assert {"expected", "a", "b", "runs"} <= exact.keys(), exact
    assert isinstance(exact["runs"], list), exact
    for key in ("expected", "a", "b"):
        assert isinstance(exact[key], str), exact
        if prepared:
            assert exact[key], exact


def _assert_source_shape(value: object, *, prepared: bool) -> None:
    source = _mapping(value)
    assert "connection" in source, source
    rtc_observer = _mapping(source["rtcObserver"])
    assert isinstance(rtc_observer["peers"], list), rtc_observer
    assert isinstance(rtc_observer["channels"], list), rtc_observer
    rtc_harness = _mapping(source["rtcHarness"])
    assert isinstance(rtc_harness["peerCount"], int), rtc_harness
    assert isinstance(rtc_harness["channelCount"], int), rtc_harness
    if prepared:
        preparation = _mapping(source["preparation"])
        assert preparation["done"] is True, preparation
        assert preparation["error"] is None, preparation


def _assert_app_state_shape(value: object) -> None:
    app_state = _mapping(value)
    assert _APP_STATE_KEYS <= app_state.keys(), app_state
    status = app_state["status"]
    assert isinstance(status, str), app_state
    assert status.strip(), app_state
    for key in (
        "captureActive",
        "captureRequested",
        "captureArmRequested",
        "captureUnavailable",
        "captureNodePresent",
        "captureSourcePresent",
    ):
        assert isinstance(app_state[key], bool), app_state
    assert isinstance(app_state["captureStreamMode"], str), app_state
    captured_samples = app_state["capturedSamples"]
    assert isinstance(captured_samples, int), app_state
    assert captured_samples >= 0, app_state


def _exception_notes(exc: BaseException) -> list[str]:
    notes: object = getattr(exc, "__notes__", [])
    assert isinstance(notes, list)
    raw_notes = cast("list[object]", notes)
    assert all(isinstance(note, str) for note in raw_notes)
    return [cast("str", note) for note in raw_notes]


@pytest.fixture
def artifact_root(monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    path = Path(".e2e-tmp") / f"observer-browser-contract-{uuid4().hex}"
    monkeypatch.setattr(observer, "_ARTIFACT_ROOT", path)
    try:
        yield path
    finally:
        if path.exists():
            shutil.rmtree(path)


def test_capture_boundary_observer_retains_bounded_js_errors_and_forwards_warnings(
    app: AppHarness,
) -> None:
    app.page.add_init_script(
        """(() => {
          const warn = console.warn.bind(console);
          window.__boundaryForwardedWarnings = [];
          console.warn = (...args) => {
            window.__boundaryForwardedWarnings.push(args);
            return warn(...args);
          };
        })();"""
        + observer.CAPTURE_BOUNDARY_PROBE
    )
    app.reopen()
    raw: object = app.page.evaluate(
        """() => {
          const initial = window.__ac1CaptureBoundarySnapshot();
          const before = initial.errors?.length || 0;
          const overflowBefore = initial.overflow?.errors || 0;
          const forwardedBefore = window.__boundaryForwardedWarnings.length;
          const warningError = new Error('boundary warning sentinel');
          const warningContext = { source: 'warning context sentinel' };
          const rejectionError = new Error('boundary rejection sentinel');

          window.dispatchEvent(new ErrorEvent('error', {
            message: 'boundary error sentinel',
            filename: 'boundary-source.js',
            lineno: 71,
            colno: 9,
            error: new Error('boundary error sentinel'),
          }));
          console.warn(
            '[voice-turn capture unavailable]',
            warningError,
            warningContext,
          );
          console.warn('unrelated warning sentinel', warningContext);

          const rejectionEvent = new PromiseRejectionEvent('unhandledrejection', {
            promise: Promise.resolve(),
            reason: rejectionError,
          });
          window.dispatchEvent(rejectionEvent);

          const longError = new Error(`long-message-${'m'.repeat(700)}`);
          longError.stack = `long-stack-${'s'.repeat(5000)}-stack-end`;
          window.dispatchEvent(new ErrorEvent('error', {
            message: longError.message,
            filename: `long-file-${'f'.repeat(700)}-file-end.js`,
            lineno: 73,
            colno: 11,
            error: longError,
          }));
          for (let index = 0; index < 70; index += 1) {
            window.dispatchEvent(new ErrorEvent('error', {
              message: `flood-error-${index}`,
              filename: 'flood-source.js',
              lineno: 80 + index,
              colno: 1,
              error: new Error(`flood-error-${index}`),
            }));
          }

          const warningCall = window.__boundaryForwardedWarnings[forwardedBefore];
          const unrelatedCall = window.__boundaryForwardedWarnings[forwardedBefore + 1];
          return {
            before,
            overflowBefore,
            rejectionDefaultPrevented: rejectionEvent.defaultPrevented,
            warningForwardedExactly:
              warningCall.length === 3
              && warningCall[0] === '[voice-turn capture unavailable]'
              && warningCall[1] === warningError
              && warningCall[2] === warningContext,
            warningMessagePreserved: warningCall[1].message,
            unrelatedForwardedExactly:
              unrelatedCall.length === 2
              && unrelatedCall[0] === 'unrelated warning sentinel'
              && unrelatedCall[1] === warningContext,
            forwardedCalls:
              window.__boundaryForwardedWarnings.length - forwardedBefore,
            snapshot: window.__ac1CaptureBoundarySnapshot(),
          };
        }"""
    )
    result = _mapping(raw)
    snapshot = _mapping(result["snapshot"])
    errors = snapshot["errors"]
    assert isinstance(errors, list)
    records = [_mapping(item) for item in cast("list[object]", errors)]
    before = result["before"]
    overflow_before = result["overflowBefore"]
    assert isinstance(before, int)
    assert isinstance(overflow_before, int)
    assert before <= 60, records
    assert len(records) == 64, records

    error, warning, rejection, truncated = records[before : before + 4]
    assert error["kind"] == "window-error", error
    assert error["message"] == "boundary error sentinel", error
    assert error["filename"] == "boundary-source.js", error
    assert error["line"] == 71, error
    assert error["column"] == 9, error
    error_stack = error["stack"]
    assert isinstance(error_stack, str)
    assert "boundary error sentinel" in error_stack, error

    assert warning["kind"] == "capture-warning", warning
    assert warning["message"] == "boundary warning sentinel", warning
    warning_stack = warning["stack"]
    assert isinstance(warning_stack, str)
    assert "boundary warning sentinel" in warning_stack, warning
    assert result["warningForwardedExactly"] is True, result
    assert result["warningMessagePreserved"] == "boundary warning sentinel", result
    assert result["unrelatedForwardedExactly"] is True, result
    assert result["forwardedCalls"] == 2, result
    assert not any(
        record.get("message") == "unrelated warning sentinel" for record in records
    ), records

    assert rejection["kind"] == "unhandled-rejection", rejection
    assert rejection["message"] == "boundary rejection sentinel", rejection
    assert result["rejectionDefaultPrevented"] is False, result
    rejection_stack = rejection["stack"]
    assert isinstance(rejection_stack, str)
    assert "boundary rejection sentinel" in rejection_stack, rejection
    assert truncated["kind"] == "window-error", truncated
    for key, limit in (("message", 512), ("filename", 512), ("stack", 4096)):
        value = truncated[key]
        assert isinstance(value, str)
        assert 0 < len(value) <= limit, truncated
    assert cast("str", truncated["message"]).startswith("long-message-"), truncated
    assert cast("str", truncated["filename"]).startswith("long-file-"), truncated
    assert cast("str", truncated["stack"]).startswith("long-stack-"), truncated
    assert "stack-end" not in cast("str", truncated["stack"]), truncated

    overflow = _mapping(snapshot["overflow"])
    added_records = 4 + 70
    expected_dropped = max(0, before + added_records - 64)
    assert overflow["errors"] == overflow_before + expected_dropped, snapshot
    assert any(record.get("message") == "flood-error-0" for record in records), records


@pytest.mark.parametrize("stage", ["prepare", "arm", "completion"])
def test_capture_boundary_observer_persists_original_waiter_failure_at_each_stage(
    app: AppHarness,
    artifact_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    stage: FailureStage,
) -> None:
    failure = AssertionError(f"{stage} waiter sentinel")
    prepared = stage != "prepare"

    if stage == "prepare":

        def fail_prepare(_app: AppHarness, _arm: str) -> None:
            raise failure

        monkeypatch.setattr(observer, "_prepare_exact_source", fail_prepare)
    elif stage == "arm":

        def fail_arm(_app: AppHarness, _arm: str) -> None:
            raise failure

        monkeypatch.setattr(observer, "_arm", fail_arm)
    else:
        original_wait = Page.wait_for_function

        def fail_completion(
            self: Page,
            expression: str,
            *,
            arg: object | None = None,
            timeout: float | timedelta | None = None,
            polling: float | Literal["raf"] | None = None,
        ) -> JSHandle:
            if expression == _COMPLETION_EXPRESSION:
                raise failure
            return original_wait(
                self, expression, arg=arg, timeout=timeout, polling=polling
            )

        monkeypatch.setattr(Page, "wait_for_function", fail_completion)

        def do_not_arm(_app: AppHarness, _arm: str) -> None:
            return None

        monkeypatch.setattr(observer, "_arm", do_not_arm)

    with pytest.raises(AssertionError, match=f"{stage} waiter sentinel") as observed:
        observer.test_exact_capture_source_boundary(app, "cold")
    assert observed.value is failure

    payload = _artifact_payload(artifact_root)
    _assert_boundary_shape(payload["boundary"])
    _assert_exact_audio_shape(payload["exact_audio"], prepared=prepared)
    source = _mapping(payload["source"])
    _assert_source_shape(source, prepared=prepared)
    if not prepared:
        preparation = _mapping(source["preparation"])
        assert preparation["done"] is False, preparation
        assert preparation["error"] is None, preparation
        assert preparation["result"] is None, preparation
    assert source["connection"] is None, source
    _assert_app_state_shape(payload["app_state"])
    wait_failure = _mapping(source["wait_failure"])
    assert wait_failure["error_type"] == "AssertionError", wait_failure
    assert wait_failure["message"] == f"{stage} waiter sentinel", wait_failure
    analysis = _mapping(payload["analysis"])
    assert analysis["analysis_outcome"] == "unavailable", analysis
    assert analysis["full_location"] is None, analysis


@pytest.mark.parametrize(
    "failed_component",
    ["boundary", "exact_audio", "source", "app_state"],
)
def test_capture_boundary_observer_retains_other_components_when_collection_fails(
    app: AppHarness,
    artifact_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    failed_component: SnapshotComponent,
) -> None:
    failure = AssertionError("collection trigger sentinel")
    sentinel = f"{failed_component} collection sentinel"
    original_evaluate = Page.evaluate

    def evaluate(self: Page, expression: str, arg: object | None = None) -> object:
        if failed_component == "app_state" and "captureContextState:" in expression:
            return original_evaluate(
                self, f"() => {{ throw new Error('{sentinel}'); }}", arg
            )
        return original_evaluate(self, expression, arg)

    if failed_component == "app_state":
        monkeypatch.setattr(Page, "evaluate", evaluate)

    def fail_arm(harness: AppHarness, _arm: str) -> None:
        if failed_component == "boundary":
            harness.page.evaluate(
                f"""() => {{
                  window.__ac1CaptureBoundarySnapshot = () => {{
                    throw new Error('{sentinel}');
                  }};
                }}"""
            )
        elif failed_component == "exact_audio":
            harness.page.evaluate(
                f"""() => {{
                  window.__ac1ExactAudio = () => {{ throw new Error('{sentinel}'); }};
                }}"""
            )
        elif failed_component == "source":
            harness.page.evaluate(
                f"""() => {{
                  Object.defineProperty(window.__ac1Probe, 'preparation', {{
                    configurable: true,
                    get() {{ throw new Error('{sentinel}'); }},
                  }});
                }}"""
            )
        raise failure

    monkeypatch.setattr(observer, "_arm", fail_arm)
    with pytest.raises(AssertionError, match="collection trigger sentinel") as observed:
        observer.test_exact_capture_source_boundary(app, "cold")
    assert observed.value is failure

    payload = _artifact_payload(artifact_root)
    unavailable = _mapping(payload[failed_component])
    collection_error = _mapping(unavailable["unavailable"])
    assert collection_error["error_type"] == "Error", collection_error
    assert sentinel in cast("str", collection_error["message"]), collection_error
    if failed_component != "boundary":
        _assert_boundary_shape(payload["boundary"])
    if failed_component != "exact_audio":
        _assert_exact_audio_shape(payload["exact_audio"], prepared=True)
    if failed_component != "source":
        _assert_source_shape(payload["source"], prepared=True)
        assert _mapping(payload["source"])["connection"] is None, payload["source"]
    if failed_component != "app_state":
        _assert_app_state_shape(payload["app_state"])
        assert _mapping(payload["app_state"])["status"], payload["app_state"]


def test_secondary_analysis_failure_does_not_replace_original_waiter(
    app: AppHarness,
    artifact_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    failure = AssertionError("original waiter sentinel")

    def fail_arm(_app: AppHarness, _arm: str) -> None:
        raise failure

    def fail_analysis(
        _boundary: dict[str, object], _exact: dict[str, object]
    ) -> dict[str, object]:
        raise RuntimeError("analysis sentinel")

    monkeypatch.setattr(observer, "_arm", fail_arm)
    monkeypatch.setattr(observer, "_analyze_evidence", fail_analysis)
    with pytest.raises(AssertionError, match="original waiter sentinel") as observed:
        observer.test_exact_capture_source_boundary(app, "cold")
    assert observed.value is failure
    assert any("analysis sentinel" in note for note in _exception_notes(failure))

    payload = _artifact_payload(artifact_root)
    source = _mapping(payload["source"])
    wait_failure = _mapping(source["wait_failure"])
    assert wait_failure["message"] == "original waiter sentinel", wait_failure
    _assert_boundary_shape(payload["boundary"])
    _assert_exact_audio_shape(payload["exact_audio"], prepared=True)


def test_persistence_failure_does_not_replace_original_or_create_fake_artifact(
    app: AppHarness,
    artifact_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    failure = AssertionError("original waiter sentinel")

    def fail_arm(_app: AppHarness, _arm: str) -> None:
        raise failure

    def fail_persistence(
        _arm: str,
        _boundary: dict[str, object],
        _exact: dict[str, object],
        _source: dict[str, object],
        _app_state: dict[str, object] | None = None,
    ) -> tuple[Path, dict[str, object]]:
        raise OSError("persistence sentinel")

    monkeypatch.setattr(observer, "_arm", fail_arm)
    monkeypatch.setattr(observer, "persist_capture_boundary_evidence", fail_persistence)
    with pytest.raises(AssertionError, match="original waiter sentinel") as observed:
        observer.test_exact_capture_source_boundary(app, "cold")
    assert observed.value is failure
    assert any("persistence sentinel" in note for note in _exception_notes(failure))
    assert not list(artifact_root.glob("*.json"))


def test_cleanup_runs_after_durable_evidence_and_cannot_replace_original_waiter(
    app: AppHarness,
    artifact_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    failure = AssertionError("original waiter sentinel")
    original_evaluate = Page.evaluate
    witnessed_durable_evidence = False

    def evaluate(self: Page, expression: str, arg: object | None = None) -> object:
        nonlocal witnessed_durable_evidence
        if expression == _CLEANUP_EXPRESSION:
            payload = _artifact_payload(artifact_root)
            source = _mapping(payload["source"])
            wait_failure = _mapping(source["wait_failure"])
            assert wait_failure["message"] == "original waiter sentinel", wait_failure
            witnessed_durable_evidence = True
            return original_evaluate(
                self,
                "() => { throw new Error('cleanup sentinel'); }",
                arg,
            )
        return original_evaluate(self, expression, arg)

    def fail_arm(_app: AppHarness, _arm: str) -> None:
        monkeypatch.setattr(Page, "evaluate", evaluate)
        raise failure

    monkeypatch.setattr(observer, "_arm", fail_arm)
    with pytest.raises(AssertionError, match="original waiter sentinel") as observed:
        observer.test_exact_capture_source_boundary(app, "cold")
    assert observed.value is failure
    assert witnessed_durable_evidence
    assert any("cleanup sentinel" in note for note in _exception_notes(failure))


def test_capture_boundary_observer_retains_cleanup_error_without_changing_primary(
    app: AppHarness,
    artifact_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    failure = AssertionError("original waiter sentinel")
    original_evaluate = Page.evaluate
    primary_bytes: bytes | None = None

    def evaluate(self: Page, expression: str, arg: object | None = None) -> object:
        nonlocal primary_bytes
        if expression == _CLEANUP_EXPRESSION:
            primary = list(artifact_root.glob("ac1-capture-boundary-cold-*.json"))
            assert len(primary) == 1, primary
            primary_bytes = primary[0].read_bytes()
            return original_evaluate(
                self,
                """() => window.dispatchEvent(new ErrorEvent('error', {
                  message: 'cleanup location sentinel',
                  filename: 'cleanup-source.js', lineno: 89, colno: 13,
                  error: new Error('cleanup location sentinel'),
                }))""",
                arg,
            )
        return original_evaluate(self, expression, arg)

    def fail_arm(_app: AppHarness, _arm: str) -> None:
        monkeypatch.setattr(Page, "evaluate", evaluate)
        raise failure

    monkeypatch.setattr(observer, "_arm", fail_arm)
    with pytest.raises(AssertionError, match="original waiter sentinel") as observed:
        observer.test_exact_capture_source_boundary(app, "cold")
    assert observed.value is failure
    assert primary_bytes is not None
    primary = list(artifact_root.glob("ac1-capture-boundary-cold-*.json"))
    assert len(primary) == 1, primary
    assert primary[0].read_bytes() == primary_bytes
    companions = list((artifact_root / "post-cleanup").glob("*.json"))
    assert len(companions) == 1, companions
    companion = _mapping(json.loads(companions[0].read_text()))
    output = capsys.readouterr().out
    with capsys.disabled():
        print(output, end="", flush=True)
    summaries = [
        _mapping(json.loads(line.removeprefix("AC1_CAPTURE_BOUNDARY_CLEANUP ")))
        for line in output.splitlines()
        if line.startswith("AC1_CAPTURE_BOUNDARY_CLEANUP ")
    ]
    assert len(summaries) == 1, output
    assert (
        summaries[0]["artifact_sha256"]
        == hashlib.sha256(companions[0].read_bytes()).hexdigest()
    )
    assert companion["primary_artifact"] == primary[0].name, companion
    assert companion["primary_sha256"] == hashlib.sha256(primary_bytes).hexdigest()
    boundary = _mapping(companion["boundary"])
    errors = boundary["errors"]
    assert isinstance(errors, list)
    matching = [
        _mapping(item)
        for item in cast("list[object]", errors)
        if _mapping(item).get("message") == "cleanup location sentinel"
    ]
    assert len(matching) == 1, errors
    error = matching[0]
    assert error["filename"] == "cleanup-source.js", error
    assert error["line"] == 89, error
    assert error["column"] == 13, error
    stack = error["stack"]
    assert isinstance(stack, str), error
    assert "cleanup location sentinel" in stack, error


def test_capture_boundary_observer_companion_failure_preserves_primary_and_waiter(
    app: AppHarness,
    artifact_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    failure = AssertionError("original waiter sentinel")
    original_replace = Path.replace
    failed_writes = 0
    primary_bytes: bytes | None = None

    def replace(self: Path, target: str | os.PathLike[str]) -> Path:
        nonlocal failed_writes, primary_bytes
        if self.parent == artifact_root / "post-cleanup":
            primary = list(artifact_root.glob("ac1-capture-boundary-cold-*.json"))
            assert len(primary) == 1, primary
            primary_bytes = primary[0].read_bytes()
            failed_writes += 1
            raise OSError("companion write sentinel")
        return original_replace(self, target)

    def fail_arm(_app: AppHarness, _arm: str) -> None:
        raise failure

    monkeypatch.setattr(observer, "_arm", fail_arm)
    monkeypatch.setattr(Path, "replace", replace)
    with pytest.raises(AssertionError, match="original waiter sentinel") as observed:
        observer.test_exact_capture_source_boundary(app, "cold")
    assert observed.value is failure
    assert failed_writes == 1
    assert primary_bytes is not None
    primary = list(artifact_root.glob("ac1-capture-boundary-cold-*.json"))
    assert len(primary) == 1, primary
    assert primary[0].read_bytes() == primary_bytes
    assert any("companion write sentinel" in note for note in _exception_notes(failure))
    payload = _artifact_payload(artifact_root)
    wait_failure = _mapping(_mapping(payload["source"])["wait_failure"])
    assert wait_failure["message"] == "original waiter sentinel", wait_failure
    assert not list((artifact_root / "post-cleanup").glob("*.json"))
    assert not list((artifact_root / "post-cleanup").iterdir())


def test_capture_boundary_observer_retains_serializable_original_connection_cause(
    app: AppHarness,
) -> None:
    app.page.add_init_script(observer.CAPTURE_BOUNDARY_PROBE)
    app.reopen()
    result = _mapping(
        app.page.evaluate(
            """async () => {
              const track = window.__ac1TrackBoundaryConnection;
              if (typeof track !== 'function') return {available: false};
              const cause = new TypeError(`cause-sentinel-${'c'.repeat(600)}-end`);
              cause.stack = `cause-stack-${'c'.repeat(5000)}-end`;
              const error = new Error(`outer-sentinel-${'m'.repeat(600)}-end`, {cause});
              error.name = `ConnectionAttemptError-${'n'.repeat(160)}`;
              error.stage = `peer_setup-${'s'.repeat(160)}`;
              error.stack = `outer-stack-${'s'.repeat(5000)}-end`;
              const operation = Promise.reject(error);
              const tracked = track(operation);
              await operation.catch(() => {});
              const withCause = JSON.parse(JSON.stringify(tracked));
              const plain = new Error('plain-sentinel');
              plain.stack = 'plain-stack';
              const plainOperation = Promise.reject(plain);
              const withoutCause = track(plainOperation);
              await plainOperation.catch(() => {});
              return {
                available: true, withCause,
                withoutCause: JSON.parse(JSON.stringify(withoutCause)),
                legacyErrorUnchanged: tracked.error === error.message,
              };
            }"""
        )
    )
    print(f"CAPTURE_CONNECTION_CAUSE {json.dumps(result, sort_keys=True)}", flush=True)
    assert result["available"] is True, result
    assert result["legacyErrorUnchanged"] is True, result
    tracked = _mapping(result["withCause"])
    assert tracked["state"] == "rejected", tracked
    failure = _mapping(tracked["failure"])
    for key, prefix, limit in (
        ("name", "ConnectionAttemptError-", 128),
        ("message", "outer-sentinel-", 512),
        ("stack", "outer-stack-", 4096),
        ("stage", "peer_setup-", 128),
    ):
        value = failure[key]
        assert isinstance(value, str), failure
        assert value.startswith(prefix), failure
        assert len(value) == limit, failure
    cause = _mapping(failure["cause"])
    assert cause["name"] == "TypeError", cause
    for key, prefix, limit in (
        ("message", "cause-sentinel-", 512),
        ("stack", "cause-stack-", 4096),
    ):
        value = cause[key]
        assert isinstance(value, str), cause
        assert value.startswith(prefix), cause
        assert len(value) == limit, cause
        assert not value.endswith("-end"), cause
    plain = _mapping(result["withoutCause"])
    assert plain["state"] == "rejected", plain
    assert plain["error"] == "plain-sentinel", plain
    assert _mapping(plain["failure"]) == {
        "name": "Error",
        "message": "plain-sentinel",
        "stack": "plain-stack",
        "stage": None,
        "cause": None,
    }, plain


def test_capture_boundary_observer_connection_records_keep_promise_ownership(
    app: AppHarness,
) -> None:
    app.page.add_init_script(observer.CAPTURE_BOUNDARY_PROBE)
    app.reopen()
    result = _mapping(
        app.page.evaluate(
            """async () => {
              const track = window.__ac1TrackBoundaryConnection;
              if (typeof track !== 'function') return {available: false};
              let rejectOlder, resolveNewer;
              const olderOperation = new Promise((resolve, reject) => { rejectOlder = reject; });
              const newerOperation = new Promise(resolve => { resolveNewer = resolve; });
              const older = track(olderOperation), newer = track(newerOperation);
              const newerPublished = window.__ac1BoundaryConnection === newer;
              resolveNewer();
              await newerOperation;
              rejectOlder(new Error('older-sentinel'));
              await olderOperation.catch(() => {});
              return {
                available: true, newerPublished,
                globalStillNewer: window.__ac1BoundaryConnection === newer,
                older: JSON.parse(JSON.stringify(older)),
                newer: JSON.parse(JSON.stringify(newer)),
              };
            }"""
        )
    )
    print(
        f"CAPTURE_CONNECTION_OWNERSHIP {json.dumps(result, sort_keys=True)}", flush=True
    )
    assert result["available"] is True, result
    assert result["newerPublished"] is True, result
    assert result["globalStillNewer"] is True, result
    assert _mapping(result["older"])["state"] == "rejected", result
    assert _mapping(result["older"])["error"] == "older-sentinel", result
    assert _mapping(result["newer"]) == {
        "state": "resolved",
        "error": None,
        "failure": None,
    }, result


def test_capture_boundary_observer_source_snapshot_witnesses_live_rtc_records(
    load_ui: Callable[[], Page],
) -> None:
    page = load_ui()

    def serve_document(route: Route) -> None:
        route.fulfill(
            body="<!doctype html><title>RTC snapshot</title>", content_type="text/html"
        )

    page.route("http://localhost/rtc-snapshot", serve_document)
    page.goto("http://localhost/rtc-snapshot")
    page.add_script_tag(path=str(Path(__file__).with_name("fake_webrtc.js")))
    page.add_script_tag(content=AC1_PROBE + "\n" + observer.CAPTURE_BOUNDARY_PROBE)
    result = _mapping(
        page.evaluate(
            """() => {
              const snapshot = window.__ac1CaptureBoundarySourceSnapshot;
              if (typeof snapshot !== 'function') return {available: false};
              const before = JSON.parse(JSON.stringify(snapshot()));
              const peer = new RTCPeerConnection();
              peer.createDataChannel('rtc-witness');
              const during = JSON.parse(JSON.stringify(snapshot()));
              const harness = window.__rtc;
              delete window.__rtc;
              const absent = JSON.parse(JSON.stringify(snapshot()));
              window.__rtc = harness;
              peer.close();
              return {available: true, before, during, absent};
            }"""
        )
    )
    print(f"CAPTURE_RTC_SNAPSHOT {json.dumps(result, sort_keys=True)}", flush=True)
    assert result["available"] is True, result
    before = _mapping(result["before"])
    assert _mapping(before["rtcHarness"]) == {"peerCount": 0, "channelCount": 0}, before
    during = _mapping(result["during"])
    assert _mapping(during["rtcHarness"]) == {"peerCount": 1, "channelCount": 1}, during
    observed = _mapping(during["rtcObserver"])
    peers = observed["peers"]
    channels = observed["channels"]
    assert isinstance(peers, list), observed
    assert isinstance(channels, list), observed
    peer_records = cast("list[object]", peers)
    channel_records = cast("list[object]", channels)
    assert len(peer_records) == 1, observed
    assert len(channel_records) == 1, observed
    assert _mapping(channel_records[0])["label"] == "rtc-witness", observed
    absent = _mapping(result["absent"])
    assert _mapping(absent["rtcHarness"]) == {
        "peerCount": None,
        "channelCount": None,
    }, absent
    assert _mapping(absent["rtcObserver"]) == observed, absent
