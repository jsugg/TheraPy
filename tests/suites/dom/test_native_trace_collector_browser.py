"""Blank-page browser contracts for the ephemeral native-trace bridge."""

from __future__ import annotations

import importlib
import importlib.util
import json
from collections.abc import Callable
from typing import Final, Protocol, cast
from uuid import uuid4

from playwright.sync_api import Page

from tests.utils.deadline import fail_after

_MODULE: Final = "tests.utils.native_trace"
_OUTER_DEADLINE_SECONDS: Final = 15.0

type Primitive = str | int | float | bool | None


class _Metadata(Protocol):
    bridge_name: str
    completion_count: int
    completion_timing: str | None
    chunks_read: int
    decoded_bytes: int
    eof_received: bool
    sha256: str | None
    schema: str | None
    failure_category: str | None
    failure_message: str | None
    cleanup_errors: tuple[str, ...]


class _TraceResult(Protocol):
    raw_json: bytes | None
    metadata: _Metadata


class _Collector(Protocol):
    def start(self) -> None: ...

    def finish(self) -> _TraceResult: ...


class _CollectorFactory(Protocol):
    def __call__(self, page: object, session: object) -> _Collector: ...


class _NativeTraceModule(Protocol):
    NativeTraceCollector: _CollectorFactory


def _native_trace() -> _NativeTraceModule:
    """Import lazily so a missing implementation is a test failure, not collection."""
    spec = importlib.util.find_spec(_MODULE)
    assert spec is not None, f"missing {_MODULE}"
    module = importlib.import_module(_MODULE)
    return cast("_NativeTraceModule", module)


def _trace_events(raw_json: bytes) -> list[dict[str, object]]:
    """Return the validated event list from a collector result."""
    payload: object = json.loads(raw_json)
    assert isinstance(payload, dict)
    mapping = cast("dict[object, object]", payload)
    assert all(isinstance(key, str) for key in mapping)
    events = mapping.get("traceEvents")
    assert isinstance(events, list)
    raw_events = cast("list[object]", events)
    assert all(isinstance(event, dict) for event in raw_events)
    assert all(
        all(isinstance(key, str) for key in cast("dict[object, object]", event))
        for event in raw_events
    )
    return cast("list[dict[str, object]]", raw_events)


def test_blank_page_trace_returns_unique_marker_and_public_bridge_state(
    load_ui: Callable[..., Page],
) -> None:
    """Bundled Chromium returns one controlled marker through the public bridge."""
    page = load_ui()
    native_trace = _native_trace()
    marker = f"native-trace-marker-{uuid4().hex}"

    with fail_after(_OUTER_DEADLINE_SECONDS, "the blank-page native trace"):
        session = page.context.new_cdp_session(page)
        collector = native_trace.NativeTraceCollector(page, session)
        collector.start()
        page.evaluate("name => performance.mark(name)", marker)
        result = collector.finish()
        raw_bridge: object = page.evaluate(
            "async name => await window[name]()",
            result.metadata.bridge_name,
        )

    assert result.raw_json is not None, result.metadata
    events = _trace_events(result.raw_json)
    marker_events = [event for event in events if event.get("name") == marker]
    assert marker_events, marker
    assert any(
        "blink.user_timing" in cast("str", event.get("cat", "")).split(",")
        for event in marker_events
    ), marker_events
    assert isinstance(raw_bridge, dict)
    bridge = cast("dict[object, object]", raw_bridge)
    assert bridge
    assert all(isinstance(key, str) for key in bridge)
    assert all(
        isinstance(value, (str, int, float, bool)) or value is None
        for value in bridge.values()
    )
    assert "raw_json" not in bridge
    assert "raw_bytes" not in bridge


def test_blank_page_trace_accepts_real_completion_timing_and_cleans_up(
    load_ui: Callable[..., Page],
) -> None:
    """Real completion may be early or late but must end at valid EOF exactly once."""
    page = load_ui()
    native_trace = _native_trace()

    with fail_after(_OUTER_DEADLINE_SECONDS, "native tracing completion and EOF"):
        session = page.context.new_cdp_session(page)
        collector = native_trace.NativeTraceCollector(page, session)
        collector.start()
        page.evaluate("() => performance.mark('native-trace-timing-witness')")
        result = collector.finish()

    assert result.raw_json is not None, result.metadata
    assert _trace_events(result.raw_json)
    assert result.metadata.failure_category is None
    assert result.metadata.completion_count == 1
    assert result.metadata.completion_timing in {
        "before_end_return",
        "after_end_return",
    }
    assert result.metadata.chunks_read > 0
    assert result.metadata.decoded_bytes == len(result.raw_json)
    assert result.metadata.eof_received is True
    assert result.metadata.sha256 is not None
    assert result.metadata.schema == "traceEvents"
    assert result.metadata.cleanup_errors == ()


def test_blank_page_rejected_owned_getter_is_bounded_bridge_failure(
    load_ui: Callable[..., Page],
) -> None:
    """A rejected test-owned getter is caught without an unhandled browser error."""
    page = load_ui()
    native_trace = _native_trace()
    with fail_after(_OUTER_DEADLINE_SECONDS, "the rejected native-trace getter"):
        session = page.context.new_cdp_session(page)
        collector = native_trace.NativeTraceCollector(page, session)
        collector.start()
        calibration_raw: object = page.evaluate(
            """() => {
              window.__nativeTraceWindowErrors = 0;
              window.__nativeTraceUnhandledRejections = 0;
              window.addEventListener("error", () => {
                window.__nativeTraceWindowErrors += 1;
              });
              window.addEventListener("unhandledrejection", () => {
                window.__nativeTraceUnhandledRejections += 1;
              });
              const errorEvent = new ErrorEvent("error", {
                message: "calibration window error",
                error: new Error("calibration window error"),
              });
              const rejectionEvent = new PromiseRejectionEvent(
                "unhandledrejection",
                {
                  promise: Promise.resolve(),
                  reason: new Error("calibration rejection"),
                },
              );
              window.dispatchEvent(errorEvent);
              window.dispatchEvent(rejectionEvent);
              return {
                windowErrors: window.__nativeTraceWindowErrors,
                unhandledRejections: window.__nativeTraceUnhandledRejections,
                errorDefaultPrevented: errorEvent.defaultPrevented,
                rejectionDefaultPrevented: rejectionEvent.defaultPrevented,
              };
            }"""
        )
        assert isinstance(calibration_raw, dict)
        calibration = cast("dict[object, object]", calibration_raw)
        assert calibration["windowErrors"] == 1
        assert calibration["unhandledRejections"] == 1
        assert calibration["errorDefaultPrevented"] is False
        assert calibration["rejectionDefaultPrevented"] is False

        owned = vars(collector)
        bridge_name = owned["_bridge_name"]
        assert isinstance(bridge_name, str)
        replaced: object = page.evaluate(
            """name => {
              const original = window[name];
              window[name] = () => Promise.reject(new Error("private sentinel"));
              return typeof original === "function" && window[name] !== original;
            }""",
            bridge_name,
        )
        assert replaced is True
        result = collector.finish()
        counters_raw: object = page.evaluate(
            """() => ({
              windowErrors: window.__nativeTraceWindowErrors,
              unhandledRejections: window.__nativeTraceUnhandledRejections,
            })"""
        )

    assert isinstance(counters_raw, dict)
    counters = cast("dict[object, object]", counters_raw)
    assert counters["windowErrors"] == calibration["windowErrors"]
    assert counters["unhandledRejections"] == calibration["unhandledRejections"]
    assert result.raw_json is None
    assert result.metadata.failure_category == "bridge_poll"
    assert result.metadata.failure_message == "bridge_poll:Error"
    assert result.metadata.cleanup_errors == ()
    assert "private sentinel" not in repr(result.metadata)
