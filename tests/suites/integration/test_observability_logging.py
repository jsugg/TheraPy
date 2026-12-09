"""Broad JSON logging contract.

Proves: fixed-schema single-line JSON, no exception payloads, filtered
package-relative stacks for owned failures only, third-party policy that a
global DEBUG setting cannot override, and rate-limited repeat events.
"""

import io
import json
import logging
from collections.abc import Iterator
from typing import cast

import pytest

from tests.utils.broad_log import capture_broad_log
from tests.utils.otel import tracing_enabled
from therapy.observability import logging as broad_logging
from therapy.observability import telemetry
from therapy.observability.context import TraceContext
from therapy.observability.logging import (
    THIRD_PARTY_LOGGER_POLICY,
    BroadAttributeAllowlist,
    BroadJsonFormatter,
    RateLimitFilter,
    apply_third_party_policy,
    emit_event,
)

ALLOWED_KEYS = {
    "timestamp",
    "severity",
    "event.name",
    "service.name",
    "service.version",
    "service.instance.id",
    "deployment.environment",
    "runtime.python",
    "trace_id",
    "span_id",
    "component",
    "operation",
    "outcome",
    "duration_ms",
    "error.type",
    "retry_count",
    "count",
    "suppressed_count",
    "stack",
}


@pytest.fixture
def capture() -> Iterator[io.StringIO]:
    """DEBUG-level broad capture; the shared helper restores the logger."""
    with capture_broad_log(logging.DEBUG) as stream:
        yield stream


def _lines(stream: io.StringIO) -> list[dict[str, object]]:
    from therapy.observability.interactions import require_json_object

    return [
        cast(
            dict[str, object],
            require_json_object(json.loads(line), "test.log.event"),
        )
        for line in stream.getvalue().splitlines()
    ]


def test_events_are_single_line_fixed_schema_json(capture: io.StringIO) -> None:
    emit_event(
        "voice.connect",
        component="voice",
        operation="negotiate",
        outcome="success",
        duration_ms=12.3456,
    )
    lines = _lines(capture)
    assert len(lines) == 1
    event = lines[0]
    assert event["event.name"] == "voice.connect"
    assert event["component"] == "voice"
    assert event["outcome"] == "success"
    assert event["duration_ms"] == 12.346
    assert set(event) <= ALLOWED_KEYS
    assert event["deployment.environment"] == "test"
    instance_id = event["service.instance.id"]
    assert isinstance(instance_id, str)
    assert len(instance_id) == 32


def test_explicit_trace_context_overrides_a_recording_span(
    capture: io.StringIO,
) -> None:
    recorded = TraceContext("a" * 32, "b" * 16)
    with (
        tracing_enabled(),
        telemetry.broad_span(
            "voice.turn_boundary", component="voice", operation="turn"
        ),
    ):
        ambient = telemetry.active_span_ids()
        assert ambient is not None
        assert ambient != (recorded.trace_id, recorded.span_id)
        emit_event(
            "llm.attempt",
            component="llm",
            operation="reply",
            outcome="success",
            trace_context=recorded,
        )
    (event,) = _lines(capture)
    assert event["trace_id"] == recorded.trace_id
    assert event["span_id"] == recorded.span_id


def test_provider_exception_message_never_reaches_broad_output(
    capture: io.StringIO,
) -> None:
    secret = "sk-super-secret-token in the provider error"
    exc = RuntimeError(secret)
    emit_event(
        "llm.attempt",
        severity=logging.WARNING,
        component="llm",
        operation="summary",
        outcome="error",
        error_type=type(exc).__name__,
        exc=exc,
        owned_failure=False,  # provider failure: classified event only
    )
    text = capture.getvalue()
    assert "sk-super-secret" not in text
    event = _lines(capture)[0]
    assert event["error.type"] == "RuntimeError"
    assert "stack" not in event  # stacks are for unexpected owned failures


def test_owned_failure_gets_filtered_package_relative_stack(
    capture: io.StringIO,
) -> None:
    def _boom() -> None:
        raise ValueError("contains /Users/jsugg/private/path and secrets")

    try:
        _boom()
    except ValueError as exc:
        emit_event(
            "journal.write_failed",
            severity=logging.ERROR,
            component="journal",
            operation="append",
            outcome="error",
            exc=exc,
            owned_failure=True,
        )
    event = _lines(capture)[0]
    assert event["error.type"] == "ValueError"
    stack = event["stack"]
    assert isinstance(stack, list)
    raw_stack = cast(list[object], stack)
    assert all(isinstance(item, str) for item in raw_stack)
    joined = " ".join(cast(list[str], raw_stack))
    assert "secrets" not in joined  # no message text
    assert "/Users/" not in joined  # package-relative paths only
    assert "_boom" in joined


def test_global_debug_cannot_reenable_third_party_loggers() -> None:
    apply_third_party_policy()
    logging.getLogger().setLevel(logging.DEBUG)  # the "global DEBUG" attempt

    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    for name, policy in THIRD_PARTY_LOGGER_POLICY.items():
        logger = logging.getLogger(name)
        logger.addHandler(handler)
        logger.debug("third-party debug payload with content")
        if policy == "disabled":
            logger.critical("even critical is dropped for disabled loggers")
        logger.removeHandler(handler)
    assert stream.getvalue() == ""

    # WARNING passes for fixed-level (non-disabled) loggers
    stream2 = io.StringIO()
    handler2 = logging.StreamHandler(stream2)
    httpx_logger = logging.getLogger("httpx")
    httpx_logger.addHandler(handler2)
    httpx_logger.warning("warn-level passes")
    httpx_logger.removeHandler(handler2)
    assert "warn-level passes" in stream2.getvalue()

    # uvicorn.access stays disabled outright
    stream3 = io.StringIO()
    handler3 = logging.StreamHandler(stream3)
    access = logging.getLogger("uvicorn.access")
    access.addHandler(handler3)
    access.warning("GET /api/sessions?token=abc 200")
    access.removeHandler(handler3)
    assert stream3.getvalue() == ""

    logging.getLogger().setLevel(logging.WARNING)


def test_rate_limit_filter_collapses_repeats() -> None:
    filt = RateLimitFilter(interval_seconds=60.0)

    def record(name: str) -> logging.LogRecord:
        rec = logging.LogRecord("therapy.broad", logging.WARNING, "", 0, name, (), None)
        rec.event_name = name
        rec.rate_limited = True
        return rec

    first = record("capture_degraded")
    assert filt.filter(first) is True
    suppressed = [filt.filter(record("capture_degraded")) for _ in range(5)]
    assert suppressed == [False] * 5
    # unrelated events are unaffected
    other = record("capture_recovered")
    assert filt.filter(other) is True


class _RateLimitClock:
    """Controllable monotonic clock for rate-limit windows."""

    def __init__(self) -> None:
        self._now = 100.0

    def now(self) -> float:
        return self._now

    def advance(self, seconds: float) -> None:
        self._now += seconds


@pytest.fixture
def rate_limit_filter(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[RateLimitFilter, _RateLimitClock]:
    fake_clock = _RateLimitClock()
    monkeypatch.setattr(broad_logging, "clock", fake_clock)
    return RateLimitFilter(interval_seconds=30.0), fake_clock


def _rate_limited_record(
    duration_ms: float,
    *,
    escalation: bool = True,
    count: int | None = None,
) -> logging.LogRecord:
    record = logging.LogRecord(
        "therapy.broad",
        logging.WARNING,
        __file__,
        0,
        "event_loop.stalled",
        (),
        None,
    )
    record.__dict__.update(
        event_name="event_loop.stalled",
        rate_limited=True,
        rate_limit_escalation=escalation,
        duration_ms=duration_ms,
    )
    if count is not None:
        record.__dict__["count"] = count
    return record


def test_rate_limit_escalation_passes_a_doubled_duration(
    rate_limit_filter: tuple[RateLimitFilter, _RateLimitClock],
) -> None:
    filt, fake_clock = rate_limit_filter

    assert filt.filter(_rate_limited_record(150.0)) is True
    fake_clock.advance(0.5)
    assert filt.filter(_rate_limited_record(300.0)) is True


def test_rate_limit_escalation_suppresses_less_than_double(
    rate_limit_filter: tuple[RateLimitFilter, _RateLimitClock],
) -> None:
    filt, fake_clock = rate_limit_filter

    assert filt.filter(_rate_limited_record(150.0)) is True
    fake_clock.advance(0.5)
    assert filt.filter(_rate_limited_record(290.0)) is False


def test_rate_limit_escalation_is_logarithmically_bounded(
    rate_limit_filter: tuple[RateLimitFilter, _RateLimitClock],
) -> None:
    filt, fake_clock = rate_limit_filter
    passed: list[float] = []

    for duration_ms in range(150, 301):
        if filt.filter(_rate_limited_record(float(duration_ms))):
            passed.append(float(duration_ms))
        fake_clock.advance(0.001)

    assert passed == [150.0, 300.0]


def test_rate_limit_filter_preserves_emitter_count_and_reports_suppressed(
    rate_limit_filter: tuple[RateLimitFilter, _RateLimitClock],
) -> None:
    filt, fake_clock = rate_limit_filter

    assert filt.filter(_rate_limited_record(150.0)) is True
    fake_clock.advance(0.1)
    assert filt.filter(_rate_limited_record(225.0)) is False
    fake_clock.advance(30.0)
    resumed = _rate_limited_record(250.0, count=7)
    assert filt.filter(resumed) is True

    assert vars(resumed)["count"] == 7
    assert vars(resumed)["suppressed_count"] == 1
    written = json.loads(BroadJsonFormatter().format(resumed))
    assert written["count"] == 7
    assert written["suppressed_count"] == 1


def test_rate_limit_escalation_is_opt_in(
    rate_limit_filter: tuple[RateLimitFilter, _RateLimitClock],
) -> None:
    filt, fake_clock = rate_limit_filter

    assert filt.filter(_rate_limited_record(150.0)) is True
    fake_clock.advance(0.5)
    assert filt.filter(_rate_limited_record(600.0, escalation=False)) is False


def test_rate_limit_generated_count_includes_suppressed_records(
    rate_limit_filter: tuple[RateLimitFilter, _RateLimitClock],
) -> None:
    filt, fake_clock = rate_limit_filter

    assert filt.filter(_rate_limited_record(150.0, escalation=False)) is True
    for duration_ms in (200.0, 250.0):
        fake_clock.advance(0.1)
        assert filt.filter(_rate_limited_record(duration_ms, escalation=False)) is False
    fake_clock.advance(30.0)
    resumed = _rate_limited_record(275.0, escalation=False)
    assert filt.filter(resumed) is True

    assert vars(resumed)["count"] == 3
    assert not hasattr(resumed, "suppressed_count")


def test_rate_limit_counts_agree_across_both_handlers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The stdout and OTLP handlers each filter the same record, in either order."""
    fake_clock = _RateLimitClock()
    monkeypatch.setattr(broad_logging, "clock", fake_clock)
    first, second = RateLimitFilter(), RateLimitFilter()
    allowlist = BroadAttributeAllowlist()
    for escalation, count in ((True, 7), (False, None)):
        opening = _rate_limited_record(150.0, escalation=escalation, count=count)
        assert first.filter(opening)
        assert allowlist.filter(opening)
        assert second.filter(opening)
        fake_clock.advance(0.1)
        repeat = _rate_limited_record(160.0, escalation=escalation, count=count)
        assert not first.filter(repeat)
        assert not second.filter(repeat)
        fake_clock.advance(30.0)
        resumed = _rate_limited_record(170.0, escalation=escalation, count=count)
        assert first.filter(resumed)
        assert allowlist.filter(resumed)
        assert second.filter(resumed)
        if escalation:
            assert (vars(resumed)["count"], vars(resumed)["suppressed_count"]) == (7, 1)
        else:
            assert vars(resumed)["count"] == 2
            assert not hasattr(resumed, "suppressed_count")
        fake_clock.advance(30.0)


def test_descendant_third_party_loggers_cannot_smuggle_messages() -> None:
    """Audit C-03: records from CHILD loggers (which bypass ancestor
    filters) are sanitized at the root handler — message and args gone."""
    from therapy.observability.logging import (
        BroadJsonFormatter,
        RootPolicyFilter,
    )

    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(BroadJsonFormatter(environment="test"))
    handler.addFilter(RootPolicyFilter())
    root = logging.getLogger()
    old_handlers, old_level = root.handlers, root.level
    root.handlers = [handler]
    root.setLevel(logging.DEBUG)
    try:
        child = logging.getLogger("httpx._client")  # descendant of policy'd httpx
        child.warning("GET https://host/private/PRODUCT-ID?token=SECRET")
        disabled_child = logging.getLogger("aioice.ice")  # descendant of disabled
        disabled_child.error("candidate 192.168.1.10 51234 typ host")
        unknown = logging.getLogger("somevendor.internal.module")
        unknown.warning("payload with secrets sk-XYZ")
        unknown.info("info level from unknown vendor is dropped")
    finally:
        root.handlers, root.level = old_handlers, old_level

    text = stream.getvalue()
    assert "PRODUCT-ID" not in text
    assert "SECRET" not in text
    assert "192.168" not in text
    assert "sk-XYZ" not in text
    lines = [json.loads(line) for line in text.splitlines()]
    names = {line["event.name"] for line in lines}
    assert names == {"third_party.httpx", "third_party.somevendor"}


def test_held_turn_payload_fields_survive_the_schema(capture: io.StringIO) -> None:
    """A replayed turn's measures reach the log, or the next red is blind again."""
    emit_event(
        "voice.held_turn_replayed",
        component="voice",
        operation="turn_hold",
        outcome="replayed",
        turn_id="37a669fe-75ef-4983-8f96-304a5163875b",
        session_id="37a669fe75ef49838f96304a5163875b",
        held_bytes=19200,
        audio_seconds=0.6,
        span_seconds=0.42,
        warmed_up=True,
        peak_abs=3000,
        rms_profile=",".join(["3000"] * 20 + ["10"] * 20),
    )
    (event,) = _lines(capture)
    assert event["held_bytes"] == 19200
    assert event["audio_seconds"] == 0.6
    assert event["span_seconds"] == 0.42
    assert event["warmed_up"] is True
    assert event["peak_abs"] == 3000
    profile = event["rms_profile"]
    assert isinstance(profile, str)
    assert profile.startswith("3000,3000")
    assert event["turn_id"] == "37a669fe-75ef-4983-8f96-304a5163875b"
    assert event["session_id"] == "37a669fe75ef49838f96304a5163875b"


def test_inference_scheduling_fields_survive_the_schema(capture: io.StringIO) -> None:
    """D7: what the speech slot decided reaches the log: the rule that picked
    each unit, the unit, its wait and due miss, a lent slot beside which call,
    and per request its worst wait, worst due miss, overlap and unit count.
    A rule or a suspect operation outside its fixed set is dropped."""
    session = "37a669fe75ef49838f96304a5163875b"
    emit_event(
        "inference.dispatch",
        component="inference",
        operation="synthesize",
        outcome="dispatched",
        priority="live_tts",
        session_id=session,
        rule="waited_w",
        unit=2,
        slot_wait_ms=6012.3456,
        due_miss_ms=12.5,
    )
    emit_event(
        "inference.slot_lent",
        component="inference",
        operation="transcribe",
        outcome="lent",
        priority="live_stt",
        session_id=session,
        rule="due_time",
        suspect_operation="synthesize",
        duration_ms=20001.25,
    )
    emit_event(
        "inference.request",
        component="inference",
        operation="synthesize",
        outcome="success",
        priority="live_tts",
        slot_wait_ms=6012.3456,
        due_miss_ms=0.0,
        overlap_ms=125.0,
        count=3,
    )
    emit_event(
        "inference.dispatch",
        component="inference",
        operation="embed",
        outcome="dispatched",
        rule="whenever",
        suspect_operation="anything",
        unit=-1,
    )
    dispatch, lent, request, unbounded = _lines(capture)

    assert (
        dispatch["rule"],
        dispatch["unit"],
        dispatch["slot_wait_ms"],
        dispatch["due_miss_ms"],
    ) == ("waited_w", 2, 6012.346, 12.5)
    assert (lent["suspect_operation"], lent["rule"], lent["duration_ms"]) == (
        "synthesize",
        "due_time",
        20001.25,
    )
    assert (
        request["slot_wait_ms"],
        request["due_miss_ms"],
        request["overlap_ms"],
        request["count"],
    ) == (6012.346, 0.0, 125.0, 3)
    assert not {"rule", "suspect_operation", "unit"} & set(unbounded), unbounded


def test_a_reservation_names_its_slot_beside_its_worker(capture: io.StringIO) -> None:
    """C2 S12: T1's witness keeps the slot main minted beside the worker it chose.

    A slot that is not a positive count, a bool included, is dropped.
    """
    incarnation = "b2804842969c4eec86c981a321c47148"
    for slot in (7, 0, True):
        emit_event(
            "voice.dispatch",
            component="voice",
            operation="reserve",
            outcome="warm",
            slot=slot,
            index=1,
            incarnation=incarnation,
        )
    reserved, *unminted = _lines(capture)

    assert (
        reserved["slot"],
        reserved["index"],
        reserved["incarnation"],
        reserved["outcome"],
    ) == (7, 1, incarnation, "warm")
    assert [record.get("slot") for record in unminted] == [None, None], unminted
