"""Strict client telemetry endpoint."""

import random
import time
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import cast

import pytest
from opentelemetry import trace as trace_api
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)

from tests.utils.broad_log import capture_broad_log
from tests.utils.type_contracts import HttpTestClient


@pytest.fixture
def enabled(
    client: HttpTestClient, monkeypatch: pytest.MonkeyPatch
) -> pytest.MonkeyPatch:
    monkeypatch.setenv("THERAPY_CLIENT_TELEMETRY", "1")
    # Same-origin is mandatory: the shared test client
    # presents its own origin so accept-path tests exercise the happy path.
    client.headers["Origin"] = "http://testserver"
    _set_client_tokens(60.0)
    return monkeypatch


def _batch(events: Sequence[Mapping[str, object]]) -> dict[str, object]:
    return {"schema_version": 1, "events": events}


def _set_client_tokens(tokens: float) -> None:
    """Set the test-only rate-limit state through a validated boundary."""
    from therapy.server import app as app_mod

    bucket_value: object = getattr(app_mod, "_client_bucket", None)
    if not isinstance(bucket_value, dict):
        raise TypeError("client telemetry bucket is unavailable")
    raw_bucket = cast(dict[object, object], bucket_value)
    if not all(isinstance(key, str) for key in raw_bucket):
        raise TypeError("client telemetry bucket has invalid keys")
    bucket = cast(dict[str, object], raw_bucket)
    bucket["tokens"] = tokens
    bucket["updated"] = time.monotonic()


@pytest.fixture
def otel_spans(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[tuple[TracerProvider, InMemorySpanExporter]]:
    """Capture owned and instrumented spans without changing the global provider."""
    from therapy.observability import telemetry

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(telemetry.state(), "enabled", True)
    try:
        yield provider, exporter
    finally:
        provider.shutdown()


def test_disabled_by_default_is_404(
    client: HttpTestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("THERAPY_CLIENT_TELEMETRY", raising=False)
    response = client.post(
        "/api/telemetry/client",
        json=_batch([{"name": "sw_lifecycle", "outcome": "installed"}]),
    )
    assert response.status_code == 404


def test_valid_batch_accepted(
    client: HttpTestClient, enabled: pytest.MonkeyPatch
) -> None:
    response = client.post(
        "/api/telemetry/client",
        json=_batch(
            [
                {
                    "name": "webrtc_sample",
                    "rtt_ms": 42.5,
                    "jitter_ms": 3.1,
                    "packet_loss_ratio": 0.01,
                    "candidate_type": "relay",
                },
                {
                    "name": "data_channel_state",
                    "outcome": "connected",
                    "duration_ms": 350,
                },
                {"name": "cache_fallback", "outcome": "fallback"},
            ]
        ),
    )
    assert response.status_code == 200
    assert response.json() == {"status": "accepted"}


def test_audio_turn_liveness_outcomes_are_accepted_and_recorded(
    client: HttpTestClient,
    enabled: pytest.MonkeyPatch,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All three ways a turn goes undelivered stay inside the finite manifest.

    There are three, and this test knew about two of them for weeks: a turn can
    time out, it can fail, or it can never have been recorded at all. The third
    was undeclared everywhere — client set, schema, metrics manifest — so the
    client rewrote it to "success" and the loss was counted as its opposite.
    Enumerating them here is what would have caught that, so the enumeration is
    the point rather than an incidental fixture.
    """
    from therapy.observability import telemetry

    recorded: list[tuple[str, float, dict[str, str]]] = []

    def _record_metric(
        name: str, value: float, attrs: dict[str, str] | None = None
    ) -> None:
        recorded.append((name, value, attrs or {}))

    monkeypatch.setattr(telemetry, "record_metric", _record_metric)
    response = client.post(
        "/api/telemetry/client",
        json=_batch(
            [
                {"name": "audio_turn_undelivered", "outcome": "timeout"},
                {"name": "audio_turn_undelivered", "outcome": "failed"},
                {"name": "audio_turn_undelivered", "outcome": "not_recorded"},
            ]
        ),
    )

    assert response.status_code == 200
    assert [
        event for event in recorded if event[0] == "therapy_client_events_total"
    ] == [
        (
            "therapy_client_events_total",
            1,
            {"name": "audio_turn_undelivered", "outcome": "timeout"},
        ),
        (
            "therapy_client_events_total",
            1,
            {"name": "audio_turn_undelivered", "outcome": "failed"},
        ),
        (
            "therapy_client_events_total",
            1,
            {"name": "audio_turn_undelivered", "outcome": "not_recorded"},
        ),
    ]


def test_only_a_reply_that_was_heard_lands_in_the_client_ttfa_histogram(
    client: HttpTestClient,
    enabled: pytest.MonkeyPatch,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A wait that ran out is counted, but it is not a latency measurement.

    This is the SLI the owner actually experiences — the server's own TTFA is
    stamped before the last processors and the transport, so it is a lower
    bound on it. Which makes the failure mode here specific and nasty: if a
    turn that was never answered were recorded with the budget as its duration,
    or worse, dropped from the counter as well, then the app getting *worse*
    would make this histogram look *better*, because the slowest waits are
    exactly the ones that time out. So the timeout is counted as an event and
    contributes no observation.
    """
    from therapy.observability import telemetry

    recorded: list[tuple[str, float, dict[str, str]]] = []

    def _record_metric(
        name: str, value: float, attrs: dict[str, str] | None = None
    ) -> None:
        recorded.append((name, value, attrs or {}))

    monkeypatch.setattr(telemetry, "record_metric", _record_metric)
    response = client.post(
        "/api/telemetry/client",
        json=_batch(
            [
                {"name": "client_ttfa", "outcome": "success", "duration_ms": 2500},
                {"name": "client_ttfa", "outcome": "timeout"},
            ]
        ),
    )

    assert response.status_code == 200
    assert [
        (value, attrs)
        for name, value, attrs in recorded
        if name == "therapy_client_turn_ttfa_seconds"
    ] == [(2.5, {})], "the wait that timed out must contribute no observation"
    # Both still exist as events, so "how often is a reply never heard at all"
    # remains answerable — it just is not answered by the latency histogram.
    assert [
        attrs
        for name, _, attrs in recorded
        if name == "therapy_client_events_total" and attrs["name"] == "client_ttfa"
    ] == [
        {"name": "client_ttfa", "outcome": "success"},
        {"name": "client_ttfa", "outcome": "timeout"},
    ]


def test_transport_probe_labels_are_accepted_and_recorded(
    client: HttpTestClient,
    enabled: pytest.MonkeyPatch,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A probe is exported as the layer that failed, not as four raw states.

    The four states are still accepted and still validated against closed
    sets — the test below this one holds that line — but they reach the metric
    only as the one name that answers the question the counter is asked:
    which layer stopped working. Here ICE and DTLS are up and SCTP never got
    past `connecting`, so the data channel is stuck as a consequence of SCTP
    rather than a cause of its own, and `sctp` is the only right answer.
    """
    from therapy.observability import telemetry

    recorded: list[tuple[str, float, dict[str, str]]] = []

    def _record_metric(
        name: str, value: float, attrs: dict[str, str] | None = None
    ) -> None:
        recorded.append((name, value, attrs or {}))

    monkeypatch.setattr(telemetry, "record_metric", _record_metric)
    probe = {
        "name": "transport_probe",
        "outcome": "failed",
        "ice_state": "connected",
        "dtls_state": "connected",
        "sctp_state": "connecting",
        "data_channel_state": "connecting",
        "local_candidate_type": "relay",
        "relay_protocol": "tcp",
    }
    response = client.post(
        "/api/telemetry/client",
        json=_batch([probe]),
    )

    assert response.status_code == 200
    assert (
        "therapy_transport_probe_total",
        1,
        {
            "outcome": "failed",
            "failed_layer": "sctp",
            "relay_protocol": "tcp",
        },
    ) in recorded


@pytest.mark.parametrize(
    ("states", "outcome", "expected_layer"),
    [
        # Everything up: there is no failed layer to name.
        (("connected", "connected", "connected", "open"), "healthy", "none"),
        # `completed` is ICE's other healthy terminal state, and a probe that
        # reports it must not be read as a failure.
        (("completed", "connected", "connected", "open"), "healthy", "none"),
        # ICE never connected, so nothing above it could have. Reporting any
        # of the three consequences would point at the wrong layer.
        (("failed", "new", "connecting", "connecting"), "failed", "ice"),
        (("connected", "failed", "connecting", "connecting"), "failed", "dtls"),
        (("connected", "connected", "closed", "closed"), "failed", "sctp"),
        # Only the top layer is down: everything under it carried the traffic
        # and the channel itself is what never opened.
        (
            ("connected", "connected", "connected", "closing"),
            "failed",
            "data_channel",
        ),
        # `none` and `other` are not states. The browser substitutes them when
        # the stat was absent and when it held something unrecognised, so
        # neither says the layer failed and neither leaves the layers above it
        # attributable. A DTLS reading of `none` is what a probe taken a moment
        # after the offer sees on a connection that goes on to work perfectly.
        (("connected", "none", "connecting", "connecting"), "failed", "unknown"),
        (("other", "connected", "connected", "open"), "healthy", "unknown"),
        (("connected", "connected", "none", "none"), "failed", "unknown"),
        (("connected", "connected", "connected", "other"), "failed", "unknown"),
        # A layer that really is down still wins over a sentinel above it: the
        # walk stops at the first definite answer, and ICE failing explains
        # every unreported layer that follows.
        (("failed", "none", "none", "none"), "failed", "ice"),
    ],
)
def test_a_probe_is_named_for_the_lowest_layer_that_is_not_working(
    client: HttpTestClient,
    enabled: pytest.MonkeyPatch,
    monkeypatch: pytest.MonkeyPatch,
    states: tuple[str, str, str, str],
    expected_layer: str,
    outcome: str,
) -> None:
    """The reported layer is the cause, never one of its consequences.

    A connection is built bottom-up — ICE, then DTLS, then SCTP, then the data
    channel — so when a lower layer is down every layer above it is down too,
    and a counter that named any of those would send whoever reads it to a
    layer that was working fine. Only the lowest broken one is a finding.

    And when the lowest layer's state was never really reported, the answer is
    `unknown` rather than a guess: an unproven layer cannot be cleared, so
    nothing above it can be blamed either.
    """
    from therapy.observability import telemetry

    recorded: list[tuple[str, float, dict[str, str]]] = []

    def _record_metric(
        name: str, value: float, attrs: dict[str, str] | None = None
    ) -> None:
        recorded.append((name, value, attrs or {}))

    monkeypatch.setattr(telemetry, "record_metric", _record_metric)
    ice, dtls, sctp, channel = states
    response = client.post(
        "/api/telemetry/client",
        json=_batch(
            [
                {
                    "name": "transport_probe",
                    "outcome": outcome,
                    "ice_state": ice,
                    "dtls_state": dtls,
                    "sctp_state": sctp,
                    "data_channel_state": channel,
                    "local_candidate_type": "relay",
                    "relay_protocol": "udp",
                }
            ]
        ),
    )

    assert response.status_code == 200
    probes = [
        attrs for name, _, attrs in recorded if name == "therapy_transport_probe_total"
    ]
    assert probes == [
        {
            "outcome": outcome,
            "failed_layer": expected_layer,
            "relay_protocol": "udp",
        }
    ]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("outcome", "blocked by 203.0.113.1"),
        ("outcome", "success"),
        ("ice_state", "future-ice"),
        ("dtls_state", "future-dtls"),
        ("sctp_state", "future-sctp"),
        ("data_channel_state", "future-channel"),
        ("local_candidate_type", "relay:203.0.113.1:49170"),
        ("relay_protocol", "quic"),
        ("relay_protocol", None),
    ],
)
def test_transport_probe_rejects_out_of_manifest_labels(
    client: HttpTestClient,
    enabled: pytest.MonkeyPatch,
    field: str,
    value: str | None,
) -> None:
    """No transport value outside the finite manifest crosses the endpoint."""
    probe: dict[str, object] = {
        "name": "transport_probe",
        "outcome": "healthy",
        "ice_state": "connected",
        "dtls_state": "connected",
        "sctp_state": "connected",
        "data_channel_state": "open",
        "local_candidate_type": "relay",
        "relay_protocol": "udp",
    }
    probe[field] = value

    response = client.post(
        "/api/telemetry/client",
        json=_batch([probe]),
    )

    assert response.status_code == 422


def test_valid_and_malformed_traceparents_control_owned_broad_span(
    client: HttpTestClient,
    enabled: pytest.MonkeyPatch,
    monkeypatch: pytest.MonkeyPatch,
    otel_spans: tuple[TracerProvider, InMemorySpanExporter],
) -> None:
    provider, exporter = otel_spans
    monkeypatch.setattr(trace_api, "get_tracer", provider.get_tracer)
    trace_id_hex = "0123456789abcdef0123456789abcdef"
    traceparent = f"00-{trace_id_hex}-0123456789abcdef-01"

    response = client.post(
        "/api/telemetry/client",
        json=_batch([{"name": "shell_fetch", "outcome": "success"}]),
        headers={"traceparent": traceparent},
    )
    assert response.status_code == 200
    spans = [
        span
        for span in exporter.get_finished_spans()
        if span.name == "client_telemetry"
        and span.instrumentation_scope is not None
        and span.instrumentation_scope.name == "therapy.broad"
    ]
    assert len(spans) == 1
    span_context = spans[0].context
    assert span_context is not None
    assert span_context.trace_id == int(trace_id_hex, 16)
    assert spans[0].parent is not None
    assert spans[0].parent.is_remote
    assert dict(spans[0].attributes or {}) == {
        "component": "server",
        "operation": "client_telemetry",
    }

    exporter.clear()
    malformed = client.post(
        "/api/telemetry/client",
        json=_batch([{"name": "shell_fetch", "outcome": "success"}]),
        headers={"traceparent": "not-a-traceparent"},
    )
    assert malformed.status_code == 200
    malformed_spans = [
        span
        for span in exporter.get_finished_spans()
        if span.name == "client_telemetry"
        and span.instrumentation_scope is not None
        and span.instrumentation_scope.name == "therapy.broad"
    ]
    assert len(malformed_spans) == 1
    malformed_context = malformed_spans[0].context
    assert malformed_context is not None
    assert malformed_context.trace_id != int(trace_id_hex, 16)
    assert malformed_context.trace_id != 0
    assert malformed_spans[0].parent is None
    assert dict(malformed_spans[0].attributes or {}) == {
        "component": "server",
        "operation": "client_telemetry",
    }


def test_offer_fastapi_instrumentation_extracts_traceparent(
    data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    otel_spans: tuple[TracerProvider, InMemorySpanExporter],
) -> None:
    # The warming gate releases asynchronously after the voice-stack import;
    # this test drives a bare app without the lifespan that flips it (m37 race).
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
    from opentelemetry.trace import SpanKind

    from therapy.server import app as app_mod
    from therapy.voice.contracts import (
        OfferOrderingToken,
        SessionTarget,
        WebRTCAnswer,
        WebRTCOffer,
    )

    # The warming gate releases asynchronously after the voice-stack import;
    # this test drives a bare app without the lifespan that flips it (m37 race).
    monkeypatch.setattr(app_mod, "_prewarm_done", True)

    class FakeGateway:
        async def negotiate(
            self,
            offer: WebRTCOffer,
            target: SessionTarget,
            ordering: OfferOrderingToken | None = None,
        ) -> WebRTCAnswer:
            del ordering
            return WebRTCAnswer(sdp="answer-sdp", type="answer", pc_id="peer-1")

    provider, exporter = otel_spans
    traced_app = FastAPI()
    traced_app.add_api_route("/api/offer", app_mod.offer, methods=["POST"])
    traced_app.dependency_overrides[app_mod.get_voice_gateway] = FakeGateway
    FastAPIInstrumentor.instrument_app(
        traced_app,
        tracer_provider=provider,
        exclude_spans=["receive", "send"],
    )
    monkeypatch.setattr(trace_api, "get_tracer", provider.get_tracer)
    trace_id_hex = "fedcba9876543210fedcba9876543210"
    traceparent = f"00-{trace_id_hex}-fedcba9876543210-01"
    store_factory = getattr(app_mod, "_store", None)
    cache_clear = getattr(store_factory, "cache_clear", None)
    if not callable(cache_clear):
        raise TypeError("server store cache is unavailable")
    cache_clear()
    try:
        with TestClient(traced_app) as raw_client:
            traced_client = cast(HttpTestClient, raw_client)
            response = traced_client.post(
                "/api/offer?new_session=1",
                json={"sdp": "offer-sdp", "type": "offer"},
                headers={"traceparent": traceparent},
            )
    finally:
        FastAPIInstrumentor.uninstrument_app(traced_app)
        cache_clear()

    assert response.status_code == 200
    trace_id = int(trace_id_hex, 16)
    server_spans = [
        span for span in exporter.get_finished_spans() if span.kind is SpanKind.SERVER
    ]
    assert len(server_spans) == 1
    server_context = server_spans[0].context
    assert server_context is not None
    assert server_context.trace_id == trace_id
    assert server_spans[0].parent is not None
    assert server_spans[0].parent.is_remote
    owned_spans = [
        span
        for span in exporter.get_finished_spans()
        if span.instrumentation_scope is not None
        and span.instrumentation_scope.name == "therapy.broad"
    ]
    assert owned_spans
    owned_contexts = [span.context for span in owned_spans]
    assert all(context is not None for context in owned_contexts)
    assert {context.trace_id for context in owned_contexts if context is not None} == {
        trace_id
    }


@pytest.mark.parametrize(
    "event",
    [
        {"name": "free text about the user"},  # unlisted name
        {"name": "webrtc_sample", "url": "https://leak.example"},  # unknown key
        {"name": "webrtc_sample", "rtt_ms": -1},  # out of range
        {"name": "webrtc_sample", "rtt_ms": 999_999_999},  # out of range
        {"name": "webrtc_sample", "candidate_type": "prflx-with-ip"},  # unlisted
        {"name": "disconnect", "outcome": "because my mic broke"},  # free text
        {"name": "shell_fetch", "outcome": "healthy"},  # probe-only outcome
        {"name": "webrtc_sample", "packet_loss_ratio": 1.5},
    ],
)
def test_free_text_identifiers_and_ranges_rejected(
    client: HttpTestClient,
    enabled: pytest.MonkeyPatch,
    event: dict[str, object],
) -> None:
    response = client.post("/api/telemetry/client", json=_batch([event]))
    assert response.status_code == 422


def test_batch_bounds(client: HttpTestClient, enabled: pytest.MonkeyPatch) -> None:
    too_many = [{"name": "shell_fetch"}] * 21
    assert (
        client.post("/api/telemetry/client", json=_batch(too_many)).status_code == 422
    )
    assert client.post("/api/telemetry/client", json=_batch([])).status_code == 422
    wrong_version = {"schema_version": 2, "events": [{"name": "shell_fetch"}]}
    assert client.post("/api/telemetry/client", json=wrong_version).status_code == 422


def test_oversize_body_rejected(
    client: HttpTestClient, enabled: pytest.MonkeyPatch
) -> None:
    response = client.post(
        "/api/telemetry/client",
        content=b"x" * 100,
        headers={
            "Content-Length": str(20 * 1024),
            "Content-Type": "application/json",
        },
    )
    assert response.status_code == 413


def test_cross_origin_rejected(
    client: HttpTestClient, enabled: pytest.MonkeyPatch
) -> None:
    response = client.post(
        "/api/telemetry/client",
        json=_batch([{"name": "shell_fetch"}]),
        headers={"Origin": "https://evil.example"},
    )
    assert response.status_code == 403


@pytest.mark.parametrize(
    "headers",
    [
        {},  # Origin is required, not optional
        {"Origin": "null"},  # opaque origin
        {"Origin": "::::"},  # malformed origin
        {"Origin": "https://testserver"},  # same netloc, wrong scheme
        {"Origin": "http://testserver/path"},  # an origin has no path
    ],
)
def test_missing_null_malformed_or_wrong_scheme_origin_rejected(
    client: HttpTestClient,
    enabled: pytest.MonkeyPatch,
    headers: dict[str, str],
) -> None:
    request_headers = dict(headers) or {"Origin": ""}
    response = client.post(
        "/api/telemetry/client",
        json=_batch([{"name": "shell_fetch"}]),
        headers=request_headers,
    )
    assert response.status_code == 403


def test_forwarded_proto_defines_the_expected_scheme(
    client: HttpTestClient, enabled: pytest.MonkeyPatch
) -> None:
    """Behind the HTTPS proxy the browser origin is https; the forwarded
    scheme must win over the socket scheme."""
    response = client.post(
        "/api/telemetry/client",
        json=_batch([{"name": "shell_fetch"}]),
        headers={
            "Origin": "https://testserver",
            "X-Forwarded-Proto": "https",
        },
    )
    assert response.status_code == 200
    mismatched = client.post(
        "/api/telemetry/client",
        json=_batch([{"name": "shell_fetch"}]),
        headers={
            "Origin": "http://testserver",
            "X-Forwarded-Proto": "https",
        },
    )
    assert mismatched.status_code == 403


@pytest.mark.parametrize(
    "event_override",
    [
        {"rtt_ms": "12.5"},  # numeric string
        {"bytes_delta": True},  # boolean as integer
        {"bytes_delta": 1.0},  # integral float as integer
        {"jitter_ms": False},  # boolean as float
    ],
)
def test_lax_type_coercions_rejected(
    client: HttpTestClient,
    enabled: pytest.MonkeyPatch,
    event_override: dict[str, object],
) -> None:
    event = {"name": "webrtc_sample", **event_override}
    response = client.post("/api/telemetry/client", json=_batch([event]))
    assert response.status_code == 422


def test_boolean_schema_version_rejected(
    client: HttpTestClient, enabled: pytest.MonkeyPatch
) -> None:
    payload = {"schema_version": True, "events": [{"name": "shell_fetch"}]}
    response = client.post("/api/telemetry/client", json=payload)
    assert response.status_code == 422


def test_malformed_content_length_is_controlled_client_error(
    client: HttpTestClient, enabled: pytest.MonkeyPatch
) -> None:
    response = client.post(
        "/api/telemetry/client",
        content=b"{}",
        headers={
            "Content-Length": "invalid",
            "Content-Type": "application/json",
        },
    )
    assert response.status_code == 400


def test_rejections_emit_fixed_schema_event_without_payload_values(
    client: HttpTestClient, enabled: pytest.MonkeyPatch
) -> None:
    import json

    with capture_broad_log() as stream:
        marker = "sk-secret-payload-value"
        response = client.post(
            "/api/telemetry/client",
            json=_batch([{"name": "webrtc_sample", "url": marker}]),
        )
    assert response.status_code == 422
    assert response.json() == {"detail": "invalid telemetry batch"}
    lines = stream.getvalue().splitlines()
    from therapy.observability.interactions import require_json_object

    events = [require_json_object(json.loads(line), "test.log.event") for line in lines]
    rejected = [e for e in events if e["event.name"] == "client_telemetry_rejected"]
    assert [e["outcome"] for e in rejected] == ["schema_error"]
    assert marker not in stream.getvalue()


def test_oversize_streamed_telemetry_logs_one_bounded_rejection(
    client: HttpTestClient, enabled: pytest.MonkeyPatch
) -> None:
    import json

    from therapy.observability.interactions import require_json_object

    with capture_broad_log() as stream:
        response = client.post(
            "/api/telemetry/client",
            content=iter((b"x" * (16 * 1024), b"x")),
            headers={"Content-Type": "application/json"},
        )

    assert response.status_code == 413
    assert response.json() == {"detail": "telemetry batch too large"}
    events = [require_json_object(json.loads(line), "test.log.event")
              for line in stream.getvalue().splitlines()]
    rejected = [event["outcome"] for event in events
                if event["event.name"] == "client_telemetry_rejected"]
    assert rejected == ["too_large"]


def test_all_accepted_webrtc_fields_feed_metrics(
    client: HttpTestClient,
    enabled: pytest.MonkeyPatch,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Accepted diagnostics must never be silently discarded."""
    from therapy.observability import telemetry

    recorded: list[tuple[str, float, dict[str, str]]] = []

    def _record_metric(
        name: str, value: float, attrs: dict[str, str] | None = None
    ) -> None:
        recorded.append((name, value, attrs or {}))

    monkeypatch.setattr(telemetry, "record_metric", _record_metric)
    response = client.post(
        "/api/telemetry/client",
        json=_batch(
            [
                {
                    "name": "webrtc_sample",
                    "rtt_ms": 42.5,
                    "jitter_ms": 3.1,
                    "packet_loss_ratio": 0.01,
                    "bitrate_kbps": 128.0,
                    "bytes_delta": 20_000,
                    "concealed_samples": 12,
                    "candidate_type": "relay",
                    "dropped_events": 3,
                }
            ]
        ),
    )
    assert response.status_code == 200
    names = {name for name, _, _ in recorded}
    assert {
        "therapy_webrtc_rtt_seconds",
        "therapy_webrtc_jitter_seconds",
        "therapy_webrtc_packet_loss_ratio",
        "therapy_webrtc_bitrate_kbps",
        "therapy_webrtc_bytes_total",
        "therapy_webrtc_concealed_samples_total",
        "therapy_client_dropped_events_total",
        "therapy_client_events_total",
    } <= names


def test_rate_limit_is_process_wide_not_ip_keyed(
    client: HttpTestClient, enabled: pytest.MonkeyPatch
) -> None:
    _set_client_tokens(1.0)
    ok = client.post("/api/telemetry/client", json=_batch([{"name": "shell_fetch"}]))
    assert ok.status_code == 200
    limited = client.post(
        "/api/telemetry/client", json=_batch([{"name": "shell_fetch"}])
    )
    assert limited.status_code == 429


def test_fuzz_random_payloads_never_pass_schema(
    client: HttpTestClient, enabled: pytest.MonkeyPatch
) -> None:
    """Deterministic fuzz loop (O4 gate): randomly structured junk is always
    422, never accepted or a 500."""
    rng = random.Random(20260716)
    fragments = [
        "session-1234",
        "https://x.test/?q=1",
        "v=0\\no=- 46117",
        "sk-abc",
        {"nested": {"deep": True}},
        ["a", 1],
        1e308,
        -5,
        "shell_fetch",
    ]
    for _ in range(100):
        _set_client_tokens(60.0)  # isolate schema behavior
        event = {
            rng.choice(["name", "outcome", "rtt_ms", "extra", "url", "id"]): rng.choice(
                fragments
            )
            for _ in range(rng.randint(1, 4))
        }
        response = client.post("/api/telemetry/client", json=_batch([event]))
        assert response.status_code in (200, 422), response.text
        if response.status_code == 200:
            # only possible when the random draw formed a fully valid event
            assert event.get("name") == "shell_fetch"
            assert set(event) <= {"name", "outcome", "rtt_ms"}


def test_capture_backend_telemetry_carries_bounded_rates_and_fallback_reason(
    client: HttpTestClient, enabled: pytest.MonkeyPatch
) -> None:
    import json

    event = {
        "name": "audio_capture_backend",
        "outcome": "fallback",
        "capture_producer": "native-marked",
        "capture_reason": "attach_failed",
        "track_rate_hz": 48_000,
        "context_rate_hz": 16_000,
        "capture_ua_ch": "missing",
    }
    with capture_broad_log() as stream:
        response = client.post("/api/telemetry/client", json=_batch([event]))
    assert response.status_code == 200
    logged = [
        record
        for line in stream.getvalue().splitlines()
        if (record := json.loads(line))["event.name"] == "client_audio_capture_backend"
    ]
    assert len(logged) == 1
    assert {key: logged[0][key] for key in event if key != "name"} == {
        key: value for key, value in event.items() if key != "name"
    }
    for bad in [
        {"track_rate_hz": 192_001},
        {"context_rate_hz": 16_000.5},
        {"capture_reason": "arbitrary error text"},
        {"capture_producer": "other"},
        {"capture_ua_ch": "arbitrary brand"},
        {"pcm": [1, 2]},
    ]:
        assert (
            client.post(
                "/api/telemetry/client", json=_batch([{**event, **bad}])
            ).status_code
            == 422
        ), bad


def test_client_fallback_dropout_observation_counts_each_packet(
    client: HttpTestClient, enabled: pytest.MonkeyPatch
) -> None:
    from therapy.observability import telemetry

    recorded: list[tuple[str, float]] = []

    def _record_metric(
        name: str, value: float, attrs: dict[str, str] | None = None
    ) -> None:
        recorded.append((name, value))

    enabled.setattr(telemetry, "record_metric", _record_metric)
    event = {"name": "audio_capture_dropout", "outcome": "success", "dropout_count": 2}
    response = client.post("/api/telemetry/client", json=_batch([event]))
    assert response.status_code == 200, response.text
    metric = "therapy_client_capture_dropout_packets_total"
    assert [value for name, value in recorded if name == metric] == [2]

    for invalid in (
        {"dropout_count": 0},
        {"dropout_count": 10_001},
        {"dropout_count": True},
        {"dropout_count": 1.5},
        {"dropout_count": "2"},
        {"dropout_count": None},
        {"name": "audio_capture_backend"},
        {"outcome": "failed"},
        {"pcm": [1, 2]},
    ):
        assert (
            client.post(
                "/api/telemetry/client", json=_batch([{**event, **invalid}])
            ).status_code
            == 422
        ), invalid
    assert [value for name, value in recorded if name == metric] == [2]


@pytest.mark.parametrize(
    "outcome",
    [
        "received",
        "shown",
        "clicked",
        "refreshed",
        "deactivated",
        "auto_healed",
        "auto_heal_failed",
        "permission_default",
        "permission_denied",
        "granted_no_sub",
        "foreign_key",
    ],
)
def test_push_lifecycle_outcomes_are_logged_and_counted_verbatim(
    client: HttpTestClient,
    enabled: pytest.MonkeyPatch,
    outcome: str,
) -> None:
    """Every allowlisted push_lifecycle outcome survives verbatim in logs and metrics."""
    import json

    from therapy.observability import telemetry

    recorded: list[tuple[str, float, dict[str, str]]] = []

    def _record_metric(
        name: str, value: float, attrs: dict[str, str] | None = None
    ) -> None:
        recorded.append((name, value, attrs or {}))

    enabled.setattr(telemetry, "record_metric", _record_metric)
    with capture_broad_log() as stream:
        response = client.post(
            "/api/telemetry/client",
            json=_batch([{"name": "push_lifecycle", "outcome": outcome}]),
        )

    assert response.status_code == 200, response.text
    logged = [
        record
        for line in stream.getvalue().splitlines()
        if (record := json.loads(line))["event.name"] == "client_push_lifecycle"
    ]
    assert [(entry["outcome"], entry["count"]) for entry in logged] == [(outcome, 1)]
    assert (
        "therapy_client_events_total",
        1,
        {"name": "push_lifecycle", "outcome": outcome},
    ) in recorded


def test_push_lifecycle_batch_preserves_distinct_outcomes_without_collapsing(
    client: HttpTestClient,
    enabled: pytest.MonkeyPatch,
) -> None:
    """A batch with multiple push_lifecycle outcomes emits each distinct outcome and count."""
    import json

    with capture_broad_log() as stream:
        response = client.post(
            "/api/telemetry/client",
            json=_batch(
                [
                    {"name": "push_lifecycle", "outcome": "shown"},
                    {"name": "push_lifecycle", "outcome": "auto_healed"},
                    {"name": "push_lifecycle", "outcome": "auto_healed"},
                    {"name": "push_lifecycle", "outcome": "permission_default"},
                ]
            ),
        )

    assert response.status_code == 200, response.text
    logged = [
        (record["outcome"], record["count"])
        for line in stream.getvalue().splitlines()
        if (record := json.loads(line))["event.name"] == "client_push_lifecycle"
    ]
    assert logged == [
        ("shown", 1),
        ("auto_healed", 2),
        ("permission_default", 1),
    ]


@pytest.mark.parametrize(
    "event",
    [
        {"name": "push_lifecycle", "outcome": "pending"},
        {"name": "push_lifecycle", "outcome": "success"},
        {"name": "push_lifecycle", "outcome": "made_up_reason"},
        {"name": "shell_fetch", "outcome": "auto_healed"},
        {"name": "shell_fetch", "outcome": "permission_default"},
        {"name": "shell_fetch", "outcome": "granted_no_sub"},
    ],
)
def test_push_lifecycle_rejects_unlisted_or_misrouted_outcomes(
    client: HttpTestClient,
    enabled: pytest.MonkeyPatch,
    event: dict[str, object],
) -> None:
    """Unknown push_lifecycle outcomes and push-only outcomes on other events are refused."""
    response = client.post("/api/telemetry/client", json=_batch([event]))
    assert response.status_code == 422, response.text


def test_client_turn_check_provenance(client: HttpTestClient, enabled: pytest.MonkeyPatch) -> None:
    import json

    sources = ["model", "legacy", "timeout", "offline", "abort", "unavailable", "error", "circuit_open"]
    events = [{"name": "voice_turn_check", "provenance": source} for source in sources]
    with capture_broad_log() as stream:
        assert client.post("/api/telemetry/client", json=_batch(events)).status_code == 200
    assert [row["provenance"] for line in stream.getvalue().splitlines()
            if (row := json.loads(line))["event.name"] == "client_voice_turn_check"] == sources
    for bad in ({"provenance": "other"}, {"name": "shell_fetch"}, {"provenance": None}):
        assert client.post("/api/telemetry/client", json=_batch([{**events[0], **bad}])).status_code == 422
