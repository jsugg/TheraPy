"""PlaneRoutingSpanProcessor behavior with real-ish spans.

Unknown scopes are dropped (never fanned out); broad spans are scrubbed of
denylisted/content keys; restricted spans pass intact; shutdown/flush stay
bounded and never raise.
"""

import json
import logging
import time
from types import SimpleNamespace

import pytest

from tests.utils.type_contracts import MetricCall
from therapy.observability.logging import BROAD_LOGGER_NAME, BroadJsonFormatter
from therapy.observability.telemetry import PlaneRoutingSpanProcessor, state


class RecordingProcessor:
    def __init__(self) -> None:
        self.ended: list[SimpleNamespace] = []

    def on_start(
        self, span: SimpleNamespace, parent_context: object | None = None
    ) -> None:
        pass

    def on_end(self, span: SimpleNamespace) -> None:
        self.ended.append(span)

    def shutdown(self) -> None:
        self.was_shutdown = True

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return True


def _span(scope_name: str | None, attributes: dict[str, object]) -> SimpleNamespace:
    return SimpleNamespace(
        instrumentation_scope=(
            SimpleNamespace(name=scope_name) if scope_name else None
        ),
        attributes=attributes,
        status=None,
    )


def test_restricted_scope_routes_only_restricted() -> None:
    broad, restricted = RecordingProcessor(), RecordingProcessor()
    router = PlaneRoutingSpanProcessor(broad=broad, restricted=restricted)
    span = _span("pipecat.turn", {"transcript": "exact words"})
    router.on_end(span)
    assert restricted.ended == [span]
    assert broad.ended == []
    # content attributes survive on the restricted path
    assert restricted.ended[0].attributes["transcript"] == "exact words"


def test_broad_scope_is_scrubbed() -> None:
    broad, restricted = RecordingProcessor(), RecordingProcessor()
    router = PlaneRoutingSpanProcessor(broad=broad, restricted=restricted)
    router.on_end(
        _span(
            "opentelemetry.instrumentation.fastapi",
            {
                "http.route": "/api/sessions/{session_id}",
                "url.query": "token=abc",
                "transcript": "should never be here",
            },
        )
    )
    assert restricted.ended == []
    assert len(broad.ended) == 1
    attrs = dict(broad.ended[0].attributes)
    assert attrs == {"http.route": "/api/sessions/{session_id}"}


def test_unknown_scope_dropped_and_counted() -> None:
    broad, restricted = RecordingProcessor(), RecordingProcessor()
    router = PlaneRoutingSpanProcessor(broad=broad, restricted=restricted)
    before = state().dropped_unknown_scopes
    router.on_end(_span("random.vendor.sdk", {"anything": "x"}))
    router.on_end(_span(None, {}))
    assert broad.ended == []
    assert restricted.ended == []
    assert state().dropped_unknown_scopes == before + 2


def test_a_forbidden_attribute_drop_names_the_scope_that_carried_it(
    metric_calls: list[MetricCall],
) -> None:
    """The counter has to say whose span it was, or it is not actionable.

    A denylisted key on a vendor instrumentation scope is the guard rail
    working as designed, and it arrives by the thousand. A denylisted key on a
    scope we author is a design question — our own instrumentation is trying to
    put content on the content-free plane, so either the data belongs on the
    restricted plane, or it should be carried as a bounded derivative that
    survives the scrub, or the denylist is miscalibrated for that case. With
    only a `reason` label the two are one number and the question is never
    raised. The scope separates them.
    """
    broad, restricted = RecordingProcessor(), RecordingProcessor()
    router = PlaneRoutingSpanProcessor(broad=broad, restricted=restricted)
    router.on_end(_span("therapy.broad", {"url.full": "https://host/x?token=abc"}))
    drops = [
        attrs
        for name, _, attrs in metric_calls
        if name == "therapy_broad_span_attribute_drops_total"
    ]
    assert drops == [{"reason": "forbidden_attribute", "scope": "therapy.broad"}]
    # The span itself still went out, so it must not also appear as a lost one.
    assert [
        name for name, _, _ in metric_calls if name.endswith("spans_dropped_total")
    ] == []


def test_an_unknown_scope_never_reaches_the_label_as_itself(
    metric_calls: list[MetricCall],
) -> None:
    """The name is arbitrary third-party text, so it cannot become a series."""
    broad, restricted = RecordingProcessor(), RecordingProcessor()
    router = PlaneRoutingSpanProcessor(broad=broad, restricted=restricted)
    router.on_end(_span("random.vendor.sdk.private-canary", {"anything": "x"}))
    drops = [
        attrs
        for name, _, attrs in metric_calls
        if name == "therapy_broad_spans_dropped_total"
    ]
    assert drops == [{"reason": "unknown_scope", "scope": "unknown"}]
    # A span that never shipped is a loss, not a scrub, so the attribute
    # counter must stay silent — the two units are what the split exists for.
    assert [
        name for name, _, _ in metric_calls if name.endswith("attribute_drops_total")
    ] == []
    assert "private-canary" not in repr(metric_calls)


@pytest.mark.parametrize(
    "vendor_scope",
    [
        "opentelemetry.instrumentation.fastapi",
        "opentelemetry.instrumentation.asgi",
        "opentelemetry.instrumentation.httpx",
    ],
)
def test_vendor_broad_scope_scrubs_and_counts_without_warning_log(
    vendor_scope: str,
    metric_calls: list[MetricCall],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Vendor HTTP instrumentation always emits denylisted semconv attributes.

    Stripping them on the broad plane is the guard rail working as designed:
    the attributes must still be scrubbed and counted by metric, without
    flooding production logs with WARNING lines on every request.
    """
    broad, restricted = RecordingProcessor(), RecordingProcessor()
    router = PlaneRoutingSpanProcessor(broad=broad, restricted=restricted)
    before = state().dropped_forbidden_keys
    with caplog.at_level(logging.DEBUG, logger=BROAD_LOGGER_NAME):
        router.on_end(
            _span(
                vendor_scope,
                {
                    "http.route": "/api/sessions/{session_id}",
                    "url.path": "/api/sessions/abc-123",
                    "user_agent.original": "Mozilla/5.0",
                    "client.address": "203.0.113.10",
                    "client.port": 54321,
                },
            )
        )
    assert restricted.ended == []
    assert len(broad.ended) == 1
    assert dict(broad.ended[0].attributes) == {
        "http.route": "/api/sessions/{session_id}"
    }
    assert state().dropped_forbidden_keys == before + 4
    drops = [
        (value, attrs)
        for name, value, attrs in metric_calls
        if name == "therapy_broad_span_attribute_drops_total"
    ]
    assert drops == [
        (4, {"reason": "forbidden_attribute", "scope": vendor_scope})
    ]
    dropped_logs = [
        record
        for record in caplog.records
        if getattr(record, "event_name", None)
        == "telemetry.broad_attribute_dropped"
    ]
    assert dropped_logs == []


def test_first_party_broad_scope_scrubs_counts_and_emits_warning_log(
    metric_calls: list[MetricCall],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A denylisted attribute on an owned broad scope still warns at WARNING."""
    broad, restricted = RecordingProcessor(), RecordingProcessor()
    router = PlaneRoutingSpanProcessor(broad=broad, restricted=restricted)
    before = state().dropped_forbidden_keys
    with caplog.at_level(logging.DEBUG, logger=BROAD_LOGGER_NAME):
        router.on_end(
            _span(
                "therapy.broad",
                {
                    "component": "server",
                    "url.path": "/api/sessions/abc-123",
                    "client.address": "203.0.113.10",
                },
            )
        )
    assert restricted.ended == []
    assert len(broad.ended) == 1
    assert dict(broad.ended[0].attributes) == {"component": "server"}
    assert state().dropped_forbidden_keys == before + 2
    drops = [
        (value, attrs)
        for name, value, attrs in metric_calls
        if name == "therapy_broad_span_attribute_drops_total"
    ]
    assert drops == [
        (2, {"reason": "forbidden_attribute", "scope": "therapy.broad"})
    ]
    dropped_logs = [
        record
        for record in caplog.records
        if getattr(record, "event_name", None)
        == "telemetry.broad_attribute_dropped"
    ]
    assert len(dropped_logs) == 1
    record = dropped_logs[0]
    assert record.levelno == logging.WARNING
    formatted = json.loads(BroadJsonFormatter().format(record))
    assert formatted["event.name"] == "telemetry.broad_attribute_dropped"
    assert formatted["severity"] == "WARNING"
    assert formatted["component"] == "telemetry"
    assert formatted["operation"] == "routing"
    assert formatted["outcome"] == "rejected"
    assert formatted["count"] == 2


def test_shutdown_and_flush_are_bounded() -> None:
    broad, restricted = RecordingProcessor(), RecordingProcessor()
    router = PlaneRoutingSpanProcessor(broad=broad, restricted=restricted)
    started = time.monotonic()
    assert router.force_flush(1000) is True
    router.shutdown()
    assert time.monotonic() - started < 1.0
    assert broad.was_shutdown
    assert restricted.was_shutdown
