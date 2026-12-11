"""Logs never reach the stack.

Reproduction gate: these fail against the commit that introduces them, and name the
defect rather than the fix. Grafana has a Loki datasource provisioned and Loki
reports zero label values — the sink was built and never connected, which is
why the owner "should see many errors but doesn't".

Two halves, and neither alone moves a single line into Loki: the collector
half, the
collector had no logs pipeline, so a perfectly-emitting app had nowhere to
send to; and the app half, which had no LoggerProvider, so `emit_event()` stopped at
stdout. The first group below covers the collector, the second the app.

A logs pipeline that skipped the broad denylist would be a privacy regression,
not a feature, so the scrub is asserted here rather than left to review — and
for the same reason the app half asserts what does *not* leave the process.
"""

from __future__ import annotations

import io
import json
import logging
from collections.abc import Generator, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import pytest
import yaml

from therapy.observability import telemetry
from therapy.observability.logging import (
    INTERNAL_RECORD_FIELDS,
    BroadJsonFormatter,
    RateLimitFilter,
    RootPolicyFilter,
    emit_event,
)

if TYPE_CHECKING:
    from opentelemetry.sdk._logs.export import InMemoryLogRecordExporter


def _collector(repo_root: Path) -> dict[str, Any]:
    text = (repo_root / "deploy/observability/collector.yaml").read_text()
    parsed: dict[str, Any] = yaml.safe_load(text)
    assert isinstance(parsed, dict)
    return parsed


def test_the_collector_defines_a_logs_pipeline(repo_root: Path) -> None:
    pipelines = _collector(repo_root)["service"]["pipelines"]

    assert "logs/broad" in pipelines, (
        "collector defines no logs pipeline, so a perfectly-emitting app would "
        f"have nowhere to send them; has {sorted(pipelines)}"
    )

    logs = pipelines["logs/broad"]
    assert "otlp/broad" in logs["receivers"]
    assert "otlphttp/lgtm" in logs["exporters"]
    # Same scrub the traces pipeline carries — the boundary is non-negotiable.
    assert "attributes/broad_denylist" in logs["processors"], (
        "the logs pipeline must carry the broad denylist, like traces/broad"
    )
    assert "memory_limiter" in logs["processors"]


def test_the_restricted_plane_stays_traces_only(repo_root: Path) -> None:
    """The inverse of the fix: broad gains logs, restricted must not.

    Phoenix carries the restricted plane and has no logs contract; adding one
    here would widen the plane split that the two-pipeline design exists to
    keep. This passes today and must keep passing after the pipeline lands.
    """
    pipelines = _collector(repo_root)["service"]["pipelines"]

    assert "logs/restricted" not in pipelines
    assert [name for name in pipelines if name.endswith("/restricted")] == [
        "traces/restricted"
    ]


# --- the app half -----------------------------------------------------------


def _config(tmp_path: Path, *, broad: str | None) -> Any:
    from therapy.observability.config import (
        DEFAULT_PROFILING_SAMPLE_HZ,
        CaptureMode,
        ObservabilityConfig,
    )

    return ObservabilityConfig(
        capture_mode=CaptureMode.RUNTIME,
        journal_path=tmp_path / "journal.sqlite3",
        interaction_backend="journal",
        remote_export_enabled=False,
        retention_days=30,
        queue_size=32,
        group_commit_ms=10,
        otel_enabled=True,
        otlp_broad_endpoint=broad,
        otlp_restricted_endpoint=None,
        otel_export_timeout_secs=1.0,
        environment="test",
        log_level="INFO",
        client_telemetry_enabled=False,
        stall_threshold_ms=1000,
        stall_poll_ms=250,
        profiling_enabled=False,
        profiling_endpoint=None,
        profiling_sample_hz=DEFAULT_PROFILING_SAMPLE_HZ,
    )


def test_initialize_wires_log_export_into_the_bootstrap(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Reproduction: the bootstrap wires traces and metrics, not logs.

    Every other test in this group calls `_initialize_logs` directly, so none
    of them can see the actual defect — which is not that the handler misbehaves
    but that nothing ever installs it. `emit_event()` therefore stops at stdout
    however well the handler would have worked.

    The span exporter is doubled and the metrics step stubbed out — both are
    just noise the bootstrap would otherwise send over the network.
    """
    from opentelemetry.exporter.otlp.proto.http import _log_exporter, trace_exporter
    from opentelemetry.sdk._logs import LoggingHandler
    from opentelemetry.sdk._logs.export import InMemoryLogRecordExporter

    def _noop() -> None:
        return None

    def _skip_metrics(*_args: object, **_kwargs: object) -> None:
        return None

    def _log_double(**_kwargs: object) -> InMemoryLogRecordExporter:
        return InMemoryLogRecordExporter()

    monkeypatch.setattr(telemetry, "_instrument_fastapi", _noop)
    monkeypatch.setattr(telemetry, "_instrument_system_metrics", _noop)
    monkeypatch.setattr(telemetry, "_initialize_metrics", _skip_metrics)
    monkeypatch.setattr(_log_exporter, "OTLPLogExporter", _log_double)
    monkeypatch.setattr(trace_exporter, "OTLPSpanExporter", _Discard)

    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    state = telemetry.state()
    before = (state.enabled, state.provider, state.meter_provider)
    try:
        assert telemetry.initialize(
            _config(tmp_path, broad="http://collector.invalid"),
            service_version="test",
        )
        installed = [h for h in root.handlers if isinstance(h, LoggingHandler)]
        assert installed, (
            "the bootstrap installed no OTLP log handler, so emit_event() "
            "still stops at stdout and the collector's logs/broad pipeline "
            "receives nothing however correct it is"
        )
    finally:
        providers = (state.meter_provider, state.logger_provider)
        root.handlers, root.level = handlers, level
        state.enabled, state.provider, state.meter_provider = before
        state.logger_provider = None
        for provider in providers:
            if provider is not None:
                _sink(provider).shutdown()


class _Discard:
    """An OTLP exporter double that accepts anything and keeps nothing."""

    def __init__(self, **_kwargs: object) -> None:
        pass

    def export(self, *_args: object, **_kwargs: object) -> None:
        return None

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        del timeout_millis
        return True

    def shutdown(self, *_args: object, **_kwargs: object) -> None:
        return None


@runtime_checkable
class _LogSink(Protocol):
    """The LoggerProvider surface these tests drive.

    `TelemetryState.logger_provider` is `object | None` on purpose — telemetry
    is the one module allowed to name OTel SDK types, and that boundary should
    not soften just because a test finds it inconvenient. So the shape is
    restated here instead of being cast away.
    """

    def force_flush(self, timeout_millis: int = 30000) -> bool: ...

    def shutdown(self) -> None: ...


def _sink(provider: object | None = None) -> _LogSink:
    """The installed provider (or a given one), narrowed to what tests call."""
    if provider is None:
        provider = telemetry.state().logger_provider
    assert provider is not None, "no LoggerProvider was installed"
    assert isinstance(provider, _LogSink)
    return provider


@contextmanager
def _log_export(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, broad: str | None
) -> Generator[InMemoryLogRecordExporter]:
    """The real `_initialize_logs()`, wired to memory instead of the network.

    `_initialize_logs` rather than `initialize()` on purpose: the latter also
    claims the global TracerProvider, which `conftest.otel_isolation` fails the
    test for. The logs half is what is under test here.

    The OTLP exporter is swapped at its own module so the function-local import
    inside `_initialize_logs` picks up the double — the handler, its filters,
    the provider and the batch processor are all the production ones.

    Every caller goes through this one contextmanager because the teardown is
    the load-bearing part: it installs a handler on the *root* logger, so a
    test that leaked one would quietly export every later test's logging and
    leave a batch thread running behind it.
    """
    from opentelemetry.exporter.otlp.proto.http import _log_exporter
    from opentelemetry.sdk._logs.export import InMemoryLogRecordExporter
    from opentelemetry.sdk.resources import Resource

    exporter = InMemoryLogRecordExporter()

    def _double(**_kwargs: object) -> InMemoryLogRecordExporter:
        return exporter

    monkeypatch.setattr(_log_exporter, "OTLPLogExporter", _double)

    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    try:
        telemetry._initialize_logs(  # pyright: ignore[reportPrivateUsage]
            _config(tmp_path, broad=broad), Resource.create({})
        )
        root.setLevel(logging.INFO)
        # OTel's global LoggerProvider is write-once like the tracer one, so
        # every run after the first logs "Overriding of current LoggerProvider
        # is not allowed" — through the root logger, into the handler just
        # attached. Assertions select records by name, but start clean anyway.
        exporter.clear()
        yield exporter
    finally:
        installed = telemetry.state().logger_provider
        root.handlers, root.level = handlers, level
        telemetry.state().logger_provider = None
        if installed is not None:
            _sink(installed).shutdown()  # joins the batch thread


@pytest.fixture
def otlp_logs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Iterator[InMemoryLogRecordExporter]:
    """A broad-endpoint log export, torn down with the test."""
    with _log_export(
        monkeypatch, tmp_path, broad="http://collector.invalid"
    ) as exporter:
        yield exporter


def _exported(exporter: InMemoryLogRecordExporter) -> list[dict[str, Any]]:
    _sink().force_flush()
    return [
        {
            "body": item.log_record.body,
            "severity": item.log_record.severity_text,
            "attributes": dict(item.log_record.attributes or {}),
        }
        for item in exporter.get_finished_logs()
    ]


def test_owned_events_are_exported_over_otlp(
    otlp_logs: InMemoryLogRecordExporter,
) -> None:
    """`emit_event()` reaches the pipeline, not just stdout."""
    emit_event(
        "test.f9_export",
        severity=logging.WARNING,
        component="telemetry",
        operation="export",
        outcome="success",
        duration_ms=12.5,
    )

    records = [r for r in _exported(otlp_logs) if r["body"] == "test.f9_export"]
    assert records, (
        "emit_event() produced no OTLP record, so the app still stops at "
        "stdout and the collector's logs pipeline receives nothing"
    )
    attributes = records[0]["attributes"]
    assert records[0]["severity"] == "WARN"
    assert attributes["component"] == "telemetry"
    assert attributes["operation"] == "export"
    assert attributes["outcome"] == "success"
    assert attributes["duration_ms"] == 12.5


def test_third_party_message_text_never_leaves_the_process(
    otlp_logs: InMemoryLogRecordExporter,
) -> None:
    """`RootPolicyFilter` must be on this handler, not only on stdout.

    Every third-party record reaches the root logger, so an OTLP handler
    attached without it exports library message text — a worse regression than
    having no logs at all, and one that looks exactly like the feature working.
    """
    logging.getLogger("httpx._client").warning(
        "GET https://api.example/v1/users?token=SECRET -> 200"
    )
    logging.getLogger("some.unknown.vendor").error("raw text %s", "SECRET")

    exported = json.dumps(_exported(otlp_logs), default=str)
    assert "SECRET" not in exported, f"raw third-party text was exported: {exported}"
    assert "api.example" not in exported
    bodies = {record["body"] for record in _exported(otlp_logs)}
    assert {"third_party.httpx", "third_party.some"} <= bodies


def test_library_supplied_attributes_are_allowlisted(
    otlp_logs: InMemoryLogRecordExporter,
) -> None:
    """The gap between the two sinks, closed.

    `BroadJsonFormatter` names the keys it writes, so `extra=` from a library
    dies at stdout on its own. Translating a whole record has no such floor.
    The collector denylist does not cover this either — it names `url.full`
    and `client.address`, and a library picks its own keys.
    """
    logging.getLogger("httpx._client").warning(
        "request finished",
        extra={"url": "https://api.example/v1?token=SECRET", "client_addr": "10.0.0.4"},
    )

    records = [r for r in _exported(otlp_logs) if r["body"] == "third_party.httpx"]
    assert records, "the sanitized third-party record should still be exported"
    attributes = records[0]["attributes"]
    assert "url" not in attributes, (
        f"a library-chosen key reached the broad plane: {attributes}"
    )
    assert "client_addr" not in attributes
    assert "SECRET" not in json.dumps(attributes, default=str)


def test_owned_events_keep_their_fields_through_the_allowlist(
    otlp_logs: InMemoryLogRecordExporter,
) -> None:
    """The allowlist must not be a blunt instrument.

    Stripping third-party keys is worthless if it also strips the correlation
    fields that make owned events useful in Loki.
    """
    from therapy.observability.context import TraceContext, trace_scope

    with trace_scope(TraceContext("a" * 32, "b" * 16)):
        emit_event(
            "test.f9_fields",
            severity=logging.ERROR,
            component="memory",
            operation="write",
            outcome="error",
            error_type="TimeoutError",
            retry_count=2,
        )

    records = [r for r in _exported(otlp_logs) if r["body"] == "test.f9_fields"]
    assert records
    attributes = records[0]["attributes"]
    assert attributes["error_type"] == "TimeoutError"
    assert attributes["retry_count"] == 2
    assert attributes["trace_id"] == "a" * 32
    assert attributes["span_id"] == "b" * 16


def test_no_broad_endpoint_means_no_log_handler(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The off switch. No broad endpoint, no provider, no root handler."""
    before = list(logging.getLogger().handlers)
    with _log_export(monkeypatch, tmp_path, broad=None):
        assert telemetry.state().logger_provider is None
        assert logging.getLogger().handlers == before


def test_bootstrap_order_keeps_both_sinks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """`configure_stdout_json_logging()` assigns `root.handlers` outright.

    So it has to run first. Inverted, it drops the OTLP handler on the floor
    and the pipeline silently returns to "the sink exists and nothing arrives" — the
    exact state this section was written to end. Nothing in the type system
    catches that, so it is asserted here against the real bootstrap order.
    """
    from opentelemetry.sdk._logs import LoggingHandler

    from therapy.observability.logging import configure_stdout_json_logging

    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    try:
        configure_stdout_json_logging(level="INFO", service_version="test")
        with _log_export(monkeypatch, tmp_path, broad="http://collector.invalid"):
            kinds = [type(handler) for handler in root.handlers]
        assert LoggingHandler in kinds, (
            "the OTLP handler is gone — configure_stdout_json_logging() ran "
            "after telemetry.initialize() and assigned root.handlers over it"
        )
        assert logging.StreamHandler in kinds
    finally:
        root.handlers, root.level = handlers, level


def test_stdout_and_otlp_agree_on_what_a_library_may_say(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """One boundary, two sinks — asserted against each other rather than a list.

    A future field added to one and forgotten on the other is precisely how the
    planes drift apart, and neither sink's own tests would notice.
    """
    stream = io.StringIO()
    stdout = logging.StreamHandler(stream)
    stdout.setFormatter(BroadJsonFormatter(service_version="test", environment="test"))
    stdout.addFilter(RootPolicyFilter())
    stdout.addFilter(RateLimitFilter())

    root = logging.getLogger()
    handlers = list(root.handlers)
    try:
        root.handlers = [stdout]
        with _log_export(
            monkeypatch, tmp_path, broad="http://collector.invalid"
        ) as exporter:
            logging.getLogger("httpx._client").warning(
                "chatty",
                extra={"url": "https://api.example?token=SECRET", "peer": "1.2.3"},
            )
            _sink().force_flush()

            written = json.loads(stream.getvalue().splitlines()[0])
            record = exporter.get_finished_logs()[0].log_record
            exported = dict(record.attributes or {})
        # Two categories may legitimately differ, and neither is caller data:
        # OTel's own `code.*` translation, which is a source path, and the
        # fields `logging.py` sets for its own filters — which the stdout
        # formatter reads and deliberately does not print. Everything else a
        # library supplied has to be refused by both or by neither.
        caller_keys = {k for k in exported if not k.startswith("code.")}
        assert caller_keys <= set(written) | INTERNAL_RECORD_FIELDS, (
            "OTLP exports keys stdout refuses: "
            f"{caller_keys - set(written) - INTERNAL_RECORD_FIELDS}"
        )
    finally:
        root.handlers = handlers
