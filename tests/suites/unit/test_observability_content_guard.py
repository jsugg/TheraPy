"""Synthetic transcript, audio and credential probes at the export boundary."""

from __future__ import annotations

import io
import json
import logging
import sys
from dataclasses import replace
from pathlib import Path
from typing import cast

import pytest
from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans
from opentelemetry.sdk._logs import LoggerProvider, LoggingHandler
from opentelemetry.sdk._logs.export import (
    InMemoryLogRecordExporter,
)
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import Link, SpanContext, TraceFlags, TraceState

from therapy.observability import telemetry
from therapy.observability.config import ObservabilityConfig
from therapy.observability.interactions import require_json_object
from therapy.observability.logging import (
    THIRD_PARTY_LOGGER_POLICY,
    configure_stdout_json_logging,
)
from therapy.observability.telemetry import PlaneRoutingSpanProcessor

pytestmark = pytest.mark.filterwarnings(
    "ignore:`LoggingHandler` in `opentelemetry-sdk` is deprecated:DeprecationWarning"
)

CONTENT = "OBS-SYNTHETIC-TRANSCRIPT-Jane-555-0100"
AUDIO = "U1lOVEhFVElDLUFVRElPLVBJSS1KTkU="
SECRET = "OBS-SYNTHETIC-CREDENTIAL"
FORBIDDEN = {
    "transcript": CONTENT,
    "request.transcript": CONTENT,
    "gen_ai.input.messages": CONTENT,
    "gen_ai.output.messages": CONTENT,
    "raw_audio": AUDIO,
    "audio.data": AUDIO,
    "audio.samples": AUDIO,
    "audio.base64": AUDIO,
    "api_key": SECRET,
    "authorization": SECRET,
    "cookie": SECRET,
    "sdp": SECRET,
    "ice_candidates": SECRET,
}


@pytest.mark.parametrize("key", FORBIDDEN)
def test_broad_otel_export_contains_no_restricted_payload(key: str) -> None:
    broad = InMemorySpanExporter()
    restricted = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(
        cast(
            SpanProcessor,
            PlaneRoutingSpanProcessor(
                SimpleSpanProcessor(broad),
                SimpleSpanProcessor(restricted),
            ),
        )
    )
    try:
        with provider.get_tracer("therapy.broad").start_as_current_span(
            "guard"
        ) as span:
            span.set_attribute(key, FORBIDDEN[key])
            span.set_attribute("duration_ms", 12)
            span.add_event("raw content", {key: FORBIDDEN[key]})
        exported = broad.get_finished_spans()
        assert len(exported) == 1
        assert exported[0].attributes == {"duration_ms": 12}
        assert not exported[0].events
        assert not restricted.get_finished_spans()
    finally:
        provider.shutdown()


CLASSIFICATION = require_json_object(
    json.loads(
        (
            Path(__file__).resolve().parents[3]
            / "tests/data/observability/classification.json"
        ).read_text()
    ),
    "classification",
)
NON_BROAD_KEYS = sorted(
    key for key, plane in CLASSIFICATION.items() if plane in ("restricted", "forbidden")
)


def _export_broad_probe(
    attributes: dict[str, str | int], links: tuple[Link, ...] = ()
) -> tuple[ReadableSpan, ...]:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(
        cast(
            SpanProcessor,
            PlaneRoutingSpanProcessor(SimpleSpanProcessor(exporter), None),
        )
    )
    try:
        with provider.get_tracer("therapy.broad").start_as_current_span(
            "guard",
            attributes=attributes,
            links=links,
        ):
            pass
        return exporter.get_finished_spans()
    finally:
        provider.shutdown()


@pytest.mark.parametrize("key", NON_BROAD_KEYS)
def test_classified_content_never_reaches_broad_otlp(key: str) -> None:
    marker = f"OBS-CLASSIFIED-{key}"
    spans = _export_broad_probe({key: marker, "duration_ms": 12})
    assert len(spans) == 1
    assert marker.encode() not in encode_spans(spans).SerializeToString()
    assert spans[0].attributes == {"duration_ms": 12}


@pytest.mark.parametrize("key", sorted({"request.transcript", *NON_BROAD_KEYS}))
def test_span_links_preserve_context_without_exporting_content(key: str) -> None:
    top_marker = f"OBS-TOP-{key}"
    link_marker = f"OBS-LINK-{key}"
    context = SpanContext(
        trace_id=1,
        span_id=2,
        is_remote=True,
        trace_flags=TraceFlags(TraceFlags.SAMPLED),
        trace_state=TraceState([("synthetic", "value")]),
    )
    spans = _export_broad_probe(
        {"request.transcript": top_marker, "duration_ms": 12},
        (Link(context, {key: link_marker, "operation": "reply"}),),
    )
    assert len(spans) == 1
    payload = encode_spans(spans).SerializeToString()
    assert top_marker.encode() not in payload
    assert link_marker.encode() not in payload
    assert spans[0].attributes == {"duration_ms": 12}
    assert len(spans[0].links) == 1
    assert spans[0].links[0].context == context
    assert spans[0].links[0].attributes == {"operation": "reply"}


@pytest.mark.parametrize("sink", ["stdout", "otel"])
def test_configured_log_handlers_independently_remove_content(
    sink: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from opentelemetry import _logs
    from opentelemetry.exporter.otlp.proto.http import _log_exporter

    exporter = InMemoryLogRecordExporter()
    output = io.StringIO()
    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    policies = [
        (logger, logger.level, logger.propagate, list(logger.filters))
        for name in THIRD_PARTY_LOGGER_POLICY
        for logger in [logging.getLogger(name)]
    ]
    previous_provider = telemetry.state().logger_provider
    installed_provider: LoggerProvider | None = None

    def exporter_factory(**_kwargs: object) -> InMemoryLogRecordExporter:
        return exporter

    def ignore_global_provider(_provider: LoggerProvider) -> None:
        pass

    try:
        monkeypatch.setattr(sys, "stdout", output)
        configure_stdout_json_logging(environment="test")
        if sink == "otel":
            monkeypatch.setattr(_log_exporter, "OTLPLogExporter", exporter_factory)
            monkeypatch.setattr(_logs, "set_logger_provider", ignore_global_provider)
            config = replace(
                ObservabilityConfig.from_env(),
                otlp_broad_endpoint="http://collector.invalid",
            )
            telemetry._initialize_logs(config, Resource({}))  # pyright: ignore[reportPrivateUsage]
            installed_provider = cast(LoggerProvider, telemetry.state().logger_provider)
            selected = [
                handler
                for handler in root.handlers
                if isinstance(handler, LoggingHandler)
            ]
        else:
            selected = list(root.handlers)
        assert len(selected) == 1
        record = logging.LogRecord(
            "httpx.client", logging.WARNING, __file__, 1, CONTENT, (), None
        )
        record.__dict__.update(FORBIDDEN)
        selected[0].handle(record)
        if installed_provider is not None:
            assert installed_provider.force_flush()
            exported = exporter.get_finished_logs()
            assert len(exported) == 1
            otel = exported[0].log_record
            payload = json.dumps(
                {"body": otel.body, "attributes": dict(otel.attributes or {})}
            )
            assert otel.body == "third_party.httpx"
        else:
            payload = output.getvalue()
            assert json.loads(payload)["event.name"] == "third_party.httpx"
        for marker in (CONTENT, AUDIO, SECRET):
            assert marker not in payload
    finally:
        for handler in root.handlers:
            if handler not in handlers:
                handler.close()
        root.handlers, root.level = handlers, level
        telemetry.state().logger_provider = previous_provider
        if installed_provider is not None:
            installed_provider.shutdown()
        for logger, old_level, propagating, filters in policies:
            logger.setLevel(old_level)
            logger.propagate = propagating
            logger.filters = filters
