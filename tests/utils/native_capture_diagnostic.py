"""Directly compose bounded nonbinding browser and native capture diagnostics."""

from __future__ import annotations

import json
import math
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, cast

from tests.utils.ac1_release import (
    MONITOR_UNMATCHED,
    SOURCE_OBSERVATION_OVERFLOW,
    print_release_witness,
    release_witness,
)
from tests.utils.capture_boundary_probe import CAPTURE_BOUNDARY_PROBE
from tests.utils.capture_observation_artifact import (
    PersistedCaptureObservation,
    persist_capture_observation,
)
from tests.utils.native_capture_source import SOURCE_RTC_PROBE
from tests.utils.native_trace import NativeTraceCollector, NativeTraceResult
from tests.utils.native_trace_artifact import (
    PersistedNativeTrace,
    persist_native_media_trace,
)
from tests.utils.source_delivery_witness import (
    judge_source_delivery,
)

if TYPE_CHECKING:
    from playwright.sync_api import Page

_RUN_ID = re.compile(r"[A-Za-z0-9_-]{1,64}\Z")
_SOURCE_RATE = 16_000


class _Collector(Protocol):
    def start(self) -> None: ...

    def finish(self) -> NativeTraceResult: ...


class _CollectorFactory(Protocol):
    def __call__(
        self,
        page: object,
        session: object,
        *,
        config: object | None = None,
    ) -> _Collector: ...


@dataclass(frozen=True, slots=True)
class NativeCaptureDiagnosticReceipt:
    """Published accounting only; raw browser/native evidence stays off-repr."""

    browser_artifact: PersistedCaptureObservation | None = field(repr=False)
    native_artifact: PersistedNativeTrace | None = field(repr=False)


@dataclass(slots=True)
class _State:
    primary: BaseException | None = None
    failure_stages: list[str] = field(default_factory=list[str])
    navigated: bool = False

    def remember(
        self,
        error: BaseException,
        *,
        stage: str | None,
        note: str,
    ) -> None:
        """Keep the first failure and attach only fixed secondary diagnostics."""
        if stage is not None and stage not in self.failure_stages:
            self.failure_stages.append(stage)
        if self.primary is None:
            self.primary = error
            return
        self.primary.add_note(f"native capture diagnostic {note} failed")


def _judge_failed_source_delivery(page: Page) -> None:
    """Print a failed monitor's independent source witness as reported evidence."""
    try:
        raw = page.evaluate(
            """async (timeoutMs) => {
              const source = window.__nativeCaptureSnapshot?.();
              if (!source || source.monitor?.fullMatchAt !== null) {
                return { fullMatched: true };
              }
              const witness = window.__sourceDeliveryWitness;
              if (typeof witness !== "function") throw new Error("witness unavailable");
              const snapshot = await Promise.race([
                witness(),
                new Promise((_, reject) => setTimeout(
                  () => reject(new Error("witness snapshot deadline")), timeoutMs,
                )),
              ]);
              return {
                fullMatched: false,
                snapshot,
                sourceStartFrame: source.sourceStartFrame,
                brokeAt: source.monitorBreak?.longestPartialBrokeAt ?? null,
              };
            }""",
            5_000,
        )
    except BaseException:
        return
    if not isinstance(raw, dict):
        return
    result = cast("dict[str, object]", raw)
    if result.get("fullMatched") is not False:
        return
    source_start = result.get("sourceStartFrame")
    broke_at = result.get("brokeAt")
    expected_index = (
        cast("dict[object, object]", broke_at).get("expectedIndex")
        if isinstance(broke_at, dict)
        else None
    )
    break_frame = (
        source_start + expected_index
        if isinstance(source_start, int)
        and not isinstance(source_start, bool)
        and isinstance(expected_index, int)
        and not isinstance(expected_index, bool)
        else None
    )
    snapshot = result.get("snapshot")
    if not isinstance(snapshot, Mapping):
        return
    verdict = judge_source_delivery(
        cast("Mapping[str, object]", snapshot),
        rate=_SOURCE_RATE,
        break_frame=break_frame,
    )
    node_id = os.environ.get("PYTEST_CURRENT_TEST", "unknown-e2e-node").rsplit(" (", 1)[
        0
    ]
    print(
        "SOURCE_DELIVERY_VERDICT "
        + json.dumps(
            {
                "node": node_id,
                "void": verdict.void,
                "reason": verdict.reason,
                "evidence": verdict.evidence,
            },
            sort_keys=True,
            separators=(",", ":"),
        ),
        flush=True,
    )


def run_native_capture_diagnostic(
    page: Page,
    *,
    base_url: str,
    clips: tuple[str, str],
    artifact_root: Path,
    run_id: str,
    timeout_ms: float,
) -> NativeCaptureDiagnosticReceipt:
    """Collect and independently retain browser and projected native evidence.

    Args:
        page: Public synchronous Playwright page on a fresh isolated context.
        base_url: Ready isolated server origin.
        clips: Exactly two controlled browser-decodable base64 WAV strings.
        artifact_root: Existing private artifact directory.
        run_id: Bounded correlation ID; fixed browser/native suffixes are added.
        timeout_ms: Positive finite bound for observable browser completion.

    Returns:
        Frozen browser/native publication receipts containing no raw evidence.

    Raises:
        ValueError: Inputs do not satisfy the bounded driver contract.
        BaseException: The original first operational failure, after independent
            preservation and cleanup attempts.

    Example:
        ``receipt = run_native_capture_diagnostic(page, base_url=url,``
        ``clips=clips, artifact_root=root, run_id="case-1", timeout_ms=8000)``
    """
    _validate_inputs(
        base_url=base_url,
        clips=clips,
        artifact_root=artifact_root,
        run_id=run_id,
        timeout_ms=timeout_ms,
    )
    begin_marker = f"native-capture-diagnostic:{run_id}:begin"
    end_marker = f"native-capture-diagnostic:{run_id}:end"
    init_script = (
        f'performance.mark("{begin_marker}");\n'
        + SOURCE_RTC_PROBE
        + "\n"
        + CAPTURE_BOUNDARY_PROBE
    )
    state = _State()
    collector: _Collector | None = None
    browser_artifact: PersistedCaptureObservation | None = None
    native_artifact: PersistedNativeTrace | None = None

    try:
        page.add_init_script(init_script)
    except BaseException as error:
        state.remember(error, stage="prepare", note="init script")

    if state.primary is None:
        try:
            session = page.context.new_cdp_session(page)
            collector = cast("_CollectorFactory", NativeTraceCollector)(page, session)
            collector.start()
        except BaseException as error:
            state.remember(error, stage="native_trace", note="native trace start")

    if state.primary is None:
        try:
            page.goto(f"{base_url.rstrip('/')}/")
            state.navigated = True
        except BaseException as error:
            state.remember(error, stage="session", note="navigation")

    if state.primary is None:
        try:
            preparation = page.evaluate(
                "clips => window.__nativeCapturePrepare(clips)", list(clips)
            )
            if _preparation_failed(preparation):
                raise RuntimeError("native capture source preparation failed")
        except BaseException as error:
            state.remember(error, stage="prepare", note="source preparation")

    if state.primary is None:
        try:
            page.evaluate(
                """() => {
                  window.__ac1CaptureBoundaryOpen("direct");
                  window.__ac1TrackBoundaryConnection(
                    startConversation({ newSession: true })
                  );
                  window.__ac1CaptureBoundaryPointerDown();
                  window.__nativeCaptureStart();
                }"""
            )
        except BaseException as error:
            state.remember(error, stage="gesture", note="session gesture")

    if state.primary is None:
        try:
            page.wait_for_function(
                """() => (
                  window.__ac1CaptureBoundaryComplete()
                  && window.__ac1BoundaryConnection?.state === "resolved"
                  && window.__ac1Probe.peers.length > 0
                  && window.__ac1Probe.channels.length > 0
                ) || ["monitor_unmatched", "source_observation_overflow"]
                  .includes(window.__ac1Probe.scenario.error)
                """,
                timeout=float(timeout_ms),
            )
        except BaseException as error:
            try:
                _judge_failed_source_delivery(page)
            except BaseException as verdict_error:
                state.remember(
                    verdict_error,
                    stage="completion",
                    note="source-delivery verdict",
                )
            else:
                state.remember(error, stage="completion", note="completion wait")

    source_audio = _snapshot(
        page,
        """() => typeof window.__nativeCaptureSourceAudio === "function"
          ? window.__nativeCaptureSourceAudio() : null""",
        state,
        "source audio snapshot",
    )
    capture_boundary = _snapshot(
        page,
        """() => typeof window.__ac1CaptureBoundarySnapshot === "function"
          ? window.__ac1CaptureBoundarySnapshot() : null""",
        state,
        "capture boundary snapshot",
    )
    source_state = _snapshot(
        page,
        """() => typeof window.__ac1CaptureBoundarySourceSnapshot === "function"
          ? window.__ac1CaptureBoundarySourceSnapshot() : null""",
        state,
        "source state snapshot",
    )
    source_error = _report_release(source_state)
    if source_error is not None and state.primary is None:
        state.remember(AssertionError(source_error), stage="completion", note="source")
    app_state = _snapshot(
        page,
        """() => typeof captureActive === "undefined" ? null : ({
          status: status.textContent,
          captureActive, captureRequested, captureArmRequested, captureUnavailable,
          captureStreamMode,
          captureContextState: captureContext?.state ?? null,
          captureNodePresent: captureNode !== null,
          captureSourcePresent: captureSource !== null,
          capturedSamples: capturedChunks.reduce((sum, chunk) => sum + chunk.length, 0),
          peerState: pc?.connectionState ?? null,
          channelState: channel?.readyState ?? null,
        })""",
        state,
        "app state snapshot",
    )

    try:
        browser_artifact = persist_capture_observation(
            source_audio=source_audio,
            capture_boundary=capture_boundary,
            source_state=source_state,
            app_state=app_state,
            failure_stages=tuple(state.failure_stages),
            artifact_root=artifact_root,
            run_id=f"{run_id}-browser",
        )
    except BaseException as error:
        state.remember(error, stage=None, note="browser persistence")

    trace_result: NativeTraceResult | None = None
    if collector is not None:
        try:
            page.evaluate(f'() => performance.mark("{end_marker}")')
        except BaseException as error:
            state.remember(error, stage="native_trace", note="end marker")
        try:
            trace_result = collector.finish()
        except BaseException as error:
            state.remember(error, stage="native_trace", note="native trace finish")
        if trace_result is not None:
            try:
                native_artifact = persist_native_media_trace(
                    trace_result,
                    marker_names=(begin_marker, end_marker),
                    artifact_root=artifact_root,
                    run_id=f"{run_id}-native",
                )
            except BaseException as error:
                state.remember(error, stage=None, note="native persistence")

    _cleanup(page, state)
    if state.primary is not None:
        raise state.primary
    return NativeCaptureDiagnosticReceipt(
        browser_artifact=browser_artifact,
        native_artifact=native_artifact,
    )


def _snapshot(page: Page, expression: str, state: _State, note: str) -> object | None:
    try:
        return page.evaluate(expression)
    except BaseException as error:
        stage = "completion" if state.navigated else None
        state.remember(error, stage=stage, note=note)
        return None


def _report_release(source_state: object) -> str | None:
    """Print the release witness and return a terminal source error."""
    if not isinstance(source_state, Mapping):
        return None
    snapshot = cast("Mapping[str, object]", source_state)
    scenario = snapshot.get("scenario")
    monitor = snapshot.get("monitor")
    preparation = snapshot.get("preparation")
    if not isinstance(scenario, Mapping) or not isinstance(monitor, Mapping):
        return None
    typed_scenario = cast("Mapping[str, object]", scenario)
    result = (
        cast("Mapping[str, object]", preparation).get("result")
        if isinstance(preparation, Mapping)
        else None
    )
    expected = (
        cast("Mapping[str, object]", result).get("expectedSamples")
        if isinstance(result, Mapping)
        else None
    )
    if isinstance(expected, int) and not isinstance(expected, bool):
        node_id = os.environ.get("PYTEST_CURRENT_TEST", "unknown-e2e-node").rsplit(
            " (", 1
        )[0]
        print_release_witness(
            node_id,
            release_witness(
                typed_scenario, cast("Mapping[str, object]", monitor), expected
            ),
        )
    error = typed_scenario.get("error")
    if error == MONITOR_UNMATCHED:
        return MONITOR_UNMATCHED
    if error == SOURCE_OBSERVATION_OVERFLOW:
        return SOURCE_OBSERVATION_OVERFLOW
    return None


def _cleanup(page: Page, state: _State) -> None:
    try:
        page.evaluate(
            """() => typeof disconnectVoice === "function"
              ? disconnectVoice() : null"""
        )
    except BaseException as error:
        state.remember(error, stage=None, note="disconnect cleanup")
    try:
        page.evaluate(
            """() => typeof window.__nativeCaptureCleanup === "function"
              ? window.__nativeCaptureCleanup() : null"""
        )
    except BaseException as error:
        state.remember(error, stage=None, note="source cleanup")


def _preparation_failed(value: object) -> bool:
    if not isinstance(value, dict):
        return True
    raw = cast("dict[object, object]", value)
    return raw.get("done") is not True or raw.get("error") is not None


def _validate_inputs(
    *,
    base_url: object,
    clips: object,
    artifact_root: object,
    run_id: object,
    timeout_ms: object,
) -> None:
    if not isinstance(base_url, str) or not base_url.startswith(
        ("http://", "https://")
    ):
        raise ValueError("base_url must be an absolute HTTP(S) URL")
    if not isinstance(clips, tuple):
        raise ValueError("clips must contain exactly two nonempty base64 strings")
    clip_values = cast("tuple[object, ...]", clips)
    if len(clip_values) != 2 or not all(
        isinstance(clip, str) and clip for clip in clip_values
    ):
        raise ValueError("clips must contain exactly two nonempty base64 strings")
    if not isinstance(artifact_root, Path):
        raise ValueError("artifact_root must be a Path")
    if not isinstance(run_id, str) or _RUN_ID.fullmatch(run_id) is None:
        raise ValueError("run_id must be a bounded ASCII path segment")
    if (
        isinstance(timeout_ms, bool)
        or not isinstance(timeout_ms, (int, float))
        or not math.isfinite(timeout_ms)
        or timeout_ms <= 0
    ):
        raise ValueError("timeout_ms must be positive and finite")
