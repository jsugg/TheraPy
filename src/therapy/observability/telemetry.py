"""Owned OTel bootstrap: the ONLY module importing the OTel SDK.

Safe no-op when `THERAPY_OTEL_ENABLED=0` or the SDK isn't installed —
journal correlation uses locally generated W3C IDs (`context.py`) and never
depends on an exporter. Pipecat's `setup_tracing()` is never called; the
provider installed here is global before the app imports, so Pipecat obtains
tracers from it.

Routing is default-deny: a span whose instrumentation scope is not
explicitly audited is DROPPED and counted, never fanned out to both planes.
"""

from __future__ import annotations

import concurrent.futures
import contextvars
import functools
import logging
import os
import ssl
import threading
from collections.abc import Callable, Generator, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol, cast, runtime_checkable

from therapy.observability import clock
from therapy.observability.capture_policy import active_metadata_capture
from therapy.observability.config import ObservabilityConfig
from therapy.observability.logging import emit_event
from therapy.observability.model import TelemetryPlane, WorkloadClass
from therapy.observability.profiling import profiled
from therapy.observability.routing import classify_scope, scrub_broad_attributes

if TYPE_CHECKING:
    import httpx
    from opentelemetry.sdk.metrics.view import View
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import SpanProcessor
    from opentelemetry.trace import Link, StatusCode
    from opentelemetry.util.types import AttributeValue

    from therapy.observability.journal import LoadedInteraction


class SpanLike(Protocol):
    """The small span surface exposed to workflow modules.

    Deliberately without `add_event`. Every span reachable through this type
    comes from `broad_span` or `link_root`, both of which use the
    `therapy.broad` tracer, and `_ScrubbedSpanView` presents `events == ()` for
    the whole of that plane without exception — it has to, because FastAPI
    records exception messages and stacktraces as events and none of that may
    leave this process. So an event added here would be written, dropped, and
    never seen, which is exactly what happened to the STT segment policy for as
    long as the method existed. A span still says what it decided; it says it in
    attributes, which survive the scrub and can be filtered on besides.
    """

    def set_attribute(self, key: str, value: str | bool | int | float) -> None:
        """Set one already-scrubbed finite attribute."""
        ...


@runtime_checkable
class _SpanProcessorLike(Protocol):
    """Runtime-validated processor surface used by the optional OTel SDK."""

    def on_start(self, span: object, parent_context: object | None = None) -> None: ...

    def on_end(self, span: object) -> None: ...

    def shutdown(self) -> None: ...

    def force_flush(self, timeout_millis: int = 30000) -> bool: ...


@runtime_checkable
class _InstrumentationScopeLike(Protocol):
    """Minimal instrumentation-scope surface used for default-deny routing."""

    name: str


@runtime_checkable
class _ReadableSpanLike(Protocol):
    """Runtime span envelope required before broad-plane scrubbing."""

    instrumentation_scope: object
    attributes: Mapping[str, object] | None
    status: object


@runtime_checkable
class _StatusLike(Protocol):
    """Status fields retained while dropping free-form descriptions."""

    status_code: object
    description: str | None


def _processor(value: object | None) -> _SpanProcessorLike | None:
    """Validate an optional SDK processor at the integration boundary."""
    if value is None:
        return None
    if not isinstance(value, _SpanProcessorLike):
        raise TypeError("OTel processor does not satisfy the required contract")
    return value


@dataclass
class TelemetryState:
    enabled: bool = False
    provider: object | None = None
    meter_provider: object | None = None
    logger_provider: object | None = None
    instruments: dict[str, object] = field(default_factory=lambda: {})
    dropped_unknown_scopes: int = 0
    dropped_forbidden_keys: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)


_state = TelemetryState()
_executor_lock = threading.Lock()
_executor_active: dict[tuple[WorkloadClass, str], int] = {}


def state() -> TelemetryState:
    return _state


def active_span_ids() -> tuple[str, str] | None:
    """The active OTel span's (trace_id, span_id) hex pair, if recording."""
    if not _state.enabled:
        return None
    try:
        from opentelemetry import trace

        span_context = trace.get_current_span().get_span_context()
        if not span_context.is_valid:
            return None
        return (
            f"{span_context.trace_id:032x}",
            f"{span_context.span_id:016x}",
        )
    except Exception:
        return None


def _service_instance_id() -> str:
    from therapy.observability.logging import SERVICE_INSTANCE_ID

    return SERVICE_INSTANCE_ID


def initialize(
    config: ObservabilityConfig,
    *,
    service_version: str,
    instrument_http: bool = True,
    service_name: Literal["therapy", "therapy-ser"] = "therapy",
) -> bool:
    """Install the one owned global TracerProvider. Returns enabled state.

    `instrument_http=False` is for processes that serve no HTTP: instrumenting
    FastAPI imports `therapy.server.app`, which a conversation worker never
    loads (C2 LD17).
    """
    if service_name not in ("therapy", "therapy-ser"):
        raise ValueError("unknown telemetry service")
    if not config.otel_enabled:
        return False
    import os

    # Stable HTTP semconv: metrics/spans use `http.route` templates instead
    # of legacy `http.target` concrete paths. Pinned by
    # the routing tests; re-audited on every instrumentation upgrade.
    os.environ.setdefault("OTEL_SEMCONV_STABILITY_OPT_IN", "http")
    try:
        from opentelemetry import trace
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
            OTLPSpanExporter,
        )
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
    except ImportError:
        emit_event(
            "telemetry.sdk_unavailable",
            severity=logging.WARNING,
            component="telemetry",
            operation="bootstrap",
            outcome="rejected",
        )
        return False

    import platform

    # Fixed resource ONLY (audit C-02): the direct constructor skips the
    # OTEL_RESOURCE_ATTRIBUTES env detector, so arbitrary env-injected
    # key/values can never ride the broad resource. Belt and braces: the
    # variable is also cleared for any later SDK path that calls create().
    os.environ.pop("OTEL_RESOURCE_ATTRIBUTES", None)
    resource = Resource(
        {
            "service.name": service_name,
            "service.version": service_version,
            "service.instance.id": _service_instance_id(),
            "deployment.environment": config.environment,
            "process.runtime.version": platform.python_version(),
        }
    )
    provider = TracerProvider(resource=resource)

    broad_processor = None
    if config.otlp_broad_endpoint:
        broad_processor = BatchSpanProcessor(
            OTLPSpanExporter(
                endpoint=f"{config.otlp_broad_endpoint}/v1/traces",
                timeout=config.otel_export_timeout_secs,
            ),
            max_queue_size=2048,
            max_export_batch_size=256,
        )
    restricted_processor = None
    if config.otlp_restricted_endpoint:
        restricted_processor = BatchSpanProcessor(
            OTLPSpanExporter(
                endpoint=f"{config.otlp_restricted_endpoint}/v1/traces",
                timeout=config.otel_export_timeout_secs,
            ),
            max_queue_size=2048,
            max_export_batch_size=256,
        )

    routing = PlaneRoutingSpanProcessor(
        broad=broad_processor, restricted=restricted_processor
    )
    provider.add_span_processor(cast("SpanProcessor", routing))
    trace.set_tracer_provider(provider)
    _state.enabled = True
    _state.provider = provider
    _initialize_metrics(config, resource)
    _initialize_logs(config, resource)
    if instrument_http:
        _instrument_fastapi()
    _instrument_system_metrics()
    return True


def _initialize_logs(config: ObservabilityConfig, resource: Resource) -> None:
    """OTLP log export for the broad plane.

    `emit_event()` reaches OTLP only by riding the root logger, and the root
    logger also carries every third-party record. Both of the stdout handler's
    filters are therefore mandatory here: without `RootPolicyFilter` this
    exports raw third-party message text to the broad plane — a worse privacy
    regression than having no logs at all, and one that looks exactly like the
    feature working. They rewrite the record in place but idempotently, so
    running them on both handlers is safe.

    `BroadAttributeAllowlist` has no stdout counterpart because it does not
    need one: `BroadJsonFormatter` names the keys it emits, so `extra=` from a
    library dies there on its own. Translating a whole record has no such
    floor, so the allowlist becomes explicit at this sink. Attach it or the
    handler exports arbitrary library-chosen keys.

    Must run after `configure_stdout_json_logging()`, which assigns
    `root.handlers` outright; inverting the order drops this handler silently.
    """
    if not config.otlp_broad_endpoint:
        return
    try:
        from opentelemetry._logs import set_logger_provider
        from opentelemetry.exporter.otlp.proto.http._log_exporter import (
            OTLPLogExporter,
        )
        from opentelemetry.sdk._logs import LoggerProvider, LoggingHandler
        from opentelemetry.sdk._logs.export import BatchLogRecordProcessor
    except ImportError:
        emit_event(
            "telemetry.logs_sdk_unavailable",
            severity=logging.WARNING,
            component="telemetry",
            operation="bootstrap",
            outcome="rejected",
        )
        return

    from therapy.observability.logging import (
        BroadAttributeAllowlist,
        RateLimitFilter,
        RootPolicyFilter,
    )

    # The SDK's `LoggingHandler` warns that it is deprecated in favour of
    # `opentelemetry-instrumentation-logging`. Staying put deliberately: that
    # is a new dependency, and the whole logs API is still `_logs` — private
    # and unstable — so the warning marks an upgrade to make when the API
    # stabilises, not a dependency to take on now to quiet a message.
    provider = LoggerProvider(resource=resource)
    provider.add_log_record_processor(
        BatchLogRecordProcessor(
            OTLPLogExporter(
                endpoint=f"{config.otlp_broad_endpoint}/v1/logs",
                timeout=config.otel_export_timeout_secs,
            ),
            max_queue_size=2048,
            max_export_batch_size=256,
        )
    )
    set_logger_provider(provider)
    _state.logger_provider = provider

    handler = LoggingHandler(level=logging.NOTSET, logger_provider=provider)
    handler.addFilter(RootPolicyFilter())
    handler.addFilter(RateLimitFilter())
    handler.addFilter(BroadAttributeAllowlist())
    logging.getLogger().addHandler(handler)


def histogram_views() -> list[View]:
    """One view per histogram, carrying the bucket ladder from the manifest.

    Boundaries cannot be set on the instrument -- the OTel metrics API has no
    parameter for them -- so they are attached to the provider as views matched
    by instrument name. Without a view the SDK falls back to a default ladder
    whose first boundary is 5, read in the instrument's own unit, which puts
    every sub-5-second latency this app records into a single bucket and makes
    `histogram_quantile` return arithmetic on one bucket edge rather than a
    measurement.

    Every histogram in the manifest declares boundaries today, so in practice
    this returns a view for all of them; the `is not None` filter is what makes
    a future histogram that omits them degrade to the SDK default instead of
    raising. `test_metrics_manifest.py` is the half that stops such a histogram
    from being added quietly.
    """
    from opentelemetry.sdk.metrics.view import (
        ExplicitBucketHistogramAggregation,
        View,
    )

    from therapy.observability.metrics import INSTRUMENTS, InstrumentKind

    return [
        View(
            instrument_name=spec.name,
            aggregation=ExplicitBucketHistogramAggregation(boundaries=spec.buckets),
        )
        for spec in INSTRUMENTS
        if spec.kind is InstrumentKind.HISTOGRAM and spec.buckets is not None
    ]


def _initialize_metrics(config: ObservabilityConfig, resource: Resource) -> None:
    """Meter provider + every instrument from the frozen manifest."""
    if not config.otlp_broad_endpoint:
        return
    try:
        from opentelemetry import metrics as metrics_api
        from opentelemetry.exporter.otlp.proto.http.metric_exporter import (
            OTLPMetricExporter,
        )
        from opentelemetry.sdk.metrics import MeterProvider
        from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
    except ImportError:
        return
    reader = PeriodicExportingMetricReader(
        OTLPMetricExporter(
            endpoint=f"{config.otlp_broad_endpoint}/v1/metrics",
            timeout=config.otel_export_timeout_secs,
        ),
        export_interval_millis=15_000,
    )
    meter_provider = MeterProvider(
        resource=resource,
        metric_readers=[reader],
        views=histogram_views(),
    )
    metrics_api.set_meter_provider(meter_provider)
    meter = meter_provider.get_meter("therapy.broad")

    from therapy.observability.metrics import INSTRUMENTS, InstrumentKind

    def archive_wake_counts(
        _options: metrics_api.CallbackOptions,
    ) -> Iterator[metrics_api.Observation]:
        from therapy.observability.audio_quality import wake_failures

        for reason, count in wake_failures().items():
            yield metrics_api.Observation(count, {"reason": reason})

    built: dict[str, object] = {}
    for spec in INSTRUMENTS:
        if spec.name == "therapy_archive_audio_wake_failures_total":
            built[spec.name] = meter.create_observable_counter(
                "therapy_archive_audio_wake_failures_total",
                callbacks=[archive_wake_counts],
                unit=spec.unit,
            )
        elif spec.kind is InstrumentKind.COUNTER:
            built[spec.name] = meter.create_counter(spec.name, unit=spec.unit)
        elif spec.kind is InstrumentKind.HISTOGRAM:
            built[spec.name] = meter.create_histogram(spec.name, unit=spec.unit)
        else:
            built[spec.name] = meter.create_gauge(spec.name, unit=spec.unit)
    _state.meter_provider = meter_provider
    _state.instruments = built


def record_metric(
    name: str, value: float, attributes: dict[str, str] | None = None
) -> None:
    """Record on a manifest instrument with bounded-attribute enforcement.

    Unknown instrument names and undeclared attribute keys are dropped and
    counted — arbitrary values never become labels.
    """
    instrument = _state.instruments.get(name)
    if instrument is None:
        return
    from therapy.observability.metrics import INSTRUMENT_INDEX

    spec = INSTRUMENT_INDEX.get(name)
    if spec is None:
        return
    supplied = attributes or {}
    clean: dict[str, str] = {}
    undeclared_count = len(supplied.keys() - spec.attributes.keys())
    if undeclared_count:
        with _state.lock:
            _state.dropped_forbidden_keys += undeclared_count
    for key, allowed in spec.attributes.items():
        raw = supplied.get(key)
        if raw is None:
            with _state.lock:
                _state.dropped_forbidden_keys += 1
            return
        text = str(raw)
        if text in allowed:
            clean[key] = text
        elif "unknown" in allowed:
            clean[key] = "unknown"
        else:
            with _state.lock:
                _state.dropped_forbidden_keys += 1
            return
    add = getattr(instrument, "add", None)
    if callable(add):
        add(value, clean)
        return
    record = getattr(instrument, "record", None)
    if callable(record):
        record(value, clean)
        return
    set_value = getattr(instrument, "set", None)
    if callable(set_value):
        set_value(value, clean)


#: Threads each workload class may occupy, as a share of the machine.
#:
#: The point of the ceilings is what they leave behind: the event loop needs a
#: core to run on, and aiortc drives ICE and the SCTP association as coroutines
#: on it, so CPU-bound decode threads oversubscribing the machine show up to a
#: user as a connection that will not come up. Realtime is capped well under the
#: core count for that reason and not because four decodes at once is a target.
#:
#: Before this existed every class ended at `asyncio.to_thread`, which meant the
#: loop's single default executor — 20 threads on this container, shared by all
#: five classes. The classes were recorded as metric dimensions throughout,
#: which made the partition look real on a dashboard while a burst of speech
#: recognition could take every thread in the process.
_EXECUTOR_SHARE: dict[WorkloadClass, tuple[int, int]] = {
    # (divisor of cpu_count, floor)
    WorkloadClass.REALTIME: (4, 2),
    WorkloadClass.SER_HOP: (4, 1),
    WorkloadClass.BACKGROUND: (4, 2),
    WorkloadClass.BATCH: (8, 2),
    WorkloadClass.MAINTENANCE: (8, 2),
    WorkloadClass.UNKNOWN: (8, 2),
}

_executors: dict[WorkloadClass, concurrent.futures.ThreadPoolExecutor] = {}
_executors_lock = threading.Lock()
_model_load_executor: concurrent.futures.ThreadPoolExecutor | None = None

# AC-1 P2-b: the loop thread and the worker pools compete for the same CPUs.
# Inside a cgroup the process may be granted far fewer than `os.cpu_count()`
# reports (the VM's sockets), so sizing the pools off the raw count
# oversubscribes the box and the loop starves. Gate both fixes behind an env
# var so a quota-limited host can opt in without changing any other path; off
# by default to keep behavior identical where the VM count is honest.
_ENABLE_CGROUP_SIZING = os.environ.get("THERAPY_CGROUP_EXECUTOR_SIZING") == "1"


def _usable_cpus() -> int:
    """CPUs the process actually owns, or `os.cpu_count()` when unknown.

    Reads the cgroup v2 `cpu.max` (``quota period``) and falls back to the v1
    `cpu.cfs_quota_us`/`cpu.cfs_period_us` pair; either yields a fractional
    quota that we round down to whole cores. Without a quota (or when reads
    fail) we trust `os.cpu_count()`. Never returns less than 1.
    """
    if not _ENABLE_CGROUP_SIZING:
        return os.cpu_count() or 1
    quota: int | None = None
    period: int = 100_000
    try:
        cpu_max = Path("/sys/fs/cgroup/cpu.max").read_text().strip().split()
        if cpu_max and cpu_max[0] != "max":
            quota = int(cpu_max[0])
            if len(cpu_max) > 1:
                period = int(cpu_max[1])
    except (OSError, ValueError):
        quota = None
    if quota is None or quota <= 0:
        try:
            q = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text().strip())
            p = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text().strip())
            if q > 0 and p > 0:
                quota = q
                period = p
        except (OSError, ValueError):
            quota = None
    if quota is not None and quota > 0:
        owned = quota // period
        if owned >= 1:
            return owned
    return os.cpu_count() or 1


def executor_for(
    workload_class: WorkloadClass,
) -> concurrent.futures.ThreadPoolExecutor:
    """The pool this class of work runs in, created once and shared thereafter.

    Separate pools are the whole mechanism: a class can exhaust its own threads
    and no other class notices. Built lazily so a process that never does batch
    work never pays for batch threads.
    """
    existing = _executors.get(workload_class)
    if existing is not None:
        return existing
    with _executors_lock:
        # Re-check inside the lock: two coroutines can reach this together on
        # first use, and handing out two pools for one class would silently
        # double its ceiling.
        found = _executors.get(workload_class)
        if found is not None:
            return found
        divisor, floor = _EXECUTOR_SHARE.get(workload_class, (8, 2))
        cpus = _usable_cpus()
        # AC-1 P2-b: lower the worker pools' scheduling priority so decode/embed
        # threads lose CPU to the event-loop thread instead of tying with it.
        # `os.nice` runs inside the worker thread via the initializer, so only
        # pool threads are reniced — the loop thread's priority is untouched.
        initializer = (lambda: os.nice(5)) if _ENABLE_CGROUP_SIZING else None
        created = concurrent.futures.ThreadPoolExecutor(
            max_workers=max(floor, cpus // divisor),
            thread_name_prefix=f"therapy-{workload_class.value}",
            initializer=initializer,
        )
        _executors[workload_class] = created
        return created


def _executor_for_model_load() -> concurrent.futures.ThreadPoolExecutor:
    """Return the serialized worker whose children inherit low CPU priority."""
    global _model_load_executor

    existing = _model_load_executor
    if existing is not None:
        return existing
    with _executors_lock:
        found = _model_load_executor
        if found is not None:
            return found
        created = concurrent.futures.ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="therapy-model-load",
            initializer=functools.partial(os.nice, 5),
        )
        _model_load_executor = created
        return created


async def _run_in_executor[**P, R](
    workload_class: WorkloadClass,
    executor: concurrent.futures.ThreadPoolExecutor,
    queued_at: float | None,
    kind: Literal["task", "hop", "final_tail"],
    func: Callable[P, R],
    /,
    *args: P.args,
    **kwargs: P.kwargs,
) -> R:
    import asyncio

    def invoke() -> R:
        started_at = clock.now()
        dimensions = {"workload_class": workload_class.value, "kind": kind}
        lane = (workload_class, kind)
        # Measured from its own reading rather than by subtracting `started_at`:
        # the wait is published, and only `measure` can tell an unmeasurable
        # interval from a short one.
        waited = clock.measure(queued_at) if queued_at is not None else None
        if waited is None:
            clock.record_clock_refusal()
        else:
            record_metric("therapy_executor_queue_wait_seconds", waited, dimensions)
        with _executor_lock:
            active = _executor_active.get(lane, 0) + 1
            _executor_active[lane] = active
        record_metric("therapy_executor_active", active, dimensions)
        outcome = "success"
        try:
            # `invoke` already runs on the worker thread, and profile tags are
            # thread-local, so this is the one place that can attribute a
            # flamegraph to the class of work burning the wall clock. STT decode
            # and TTS synthesis arrive here as `realtime`, which is exactly the
            # interval `therapy_turn_stage_duration_seconds` reports as slow and
            # cannot explain. Bounded enum value, so the label cardinality is
            # the same five the executor metrics already carry.
            with profiled(workload_class=workload_class.value):
                return func(*args, **kwargs)
        except BaseException:
            outcome = "error"
            raise
        finally:
            elapsed = clock.measure(started_at)
            with _executor_lock:
                remaining = max(0, _executor_active.get(lane, 1) - 1)
                _executor_active[lane] = remaining
            record_metric("therapy_executor_active", remaining, dimensions)
            record_metric(
                "therapy_executor_completed_total",
                1,
                {**dimensions, "outcome": outcome},
            )
            # The task ran and its outcome is counted above; without a
            # trustworthy interval only its duration is held back.
            if elapsed is None:
                clock.record_clock_refusal()
            else:
                record_metric(
                    "therapy_executor_task_seconds",
                    elapsed,
                    {**dimensions, "outcome": outcome},
                )

    # Deliberately not `asyncio.to_thread`: that always uses the loop's single
    # default executor, which is the shared pool this partition exists to
    # replace. Its other job — carrying the caller's context, and with it the
    # active span — is done here explicitly, because losing it would break trace
    # correlation across every offloaded call in the app.
    loop = asyncio.get_running_loop()
    context = contextvars.copy_context()
    return await loop.run_in_executor(executor, functools.partial(context.run, invoke))


async def run_in_thread[**P, R](
    workload_class: WorkloadClass,
    func: Callable[P, R],
    /,
    *args: P.args,
    **kwargs: P.kwargs,
) -> R:
    """Run blocking work with bounded executor queue/active/completion evidence."""
    queued_at = clock.now()
    executor = executor_for(workload_class)
    return await _run_in_executor(
        workload_class, executor, queued_at, "task", func, *args, **kwargs
    )


async def run_ser_hop[**P, R](
    queued_at: float | None,
    kind: Literal["hop", "final_tail"],
    func: Callable[P, R],
    /,
    *args: P.args,
    **kwargs: P.kwargs,
) -> R:
    """Measure from when the PCM became runnable, including fair-queue wait."""
    return await _run_in_executor(
        WorkloadClass.SER_HOP, executor_for(WorkloadClass.SER_HOP), queued_at,
        kind, func, *args, **kwargs,
    )


async def run_model_load_in_thread[**P, R](
    func: Callable[P, R],
    /,
    *args: P.args,
    **kwargs: P.kwargs,
) -> R:
    """Run a model constructor as serialized, low-priority BACKGROUND work."""
    queued_at = clock.now()
    executor = _executor_for_model_load()
    return await _run_in_executor(
        WorkloadClass.BACKGROUND, executor, queued_at, "task", func, *args, **kwargs
    )


def _untraced_route_pattern(path: str) -> str:
    import re

    public_path = "".join(
        (r"[^/?]+" if not part.endswith(":path}") else r"[^?]+")
        if part.startswith("{") else re.escape(part)
        for part in re.split(r"(\{[^}]+\})", path)
    )
    return rf"^https?://[^/]+{public_path}/?(?:\?.*)?$"


def _instrument_fastapi() -> None:
    """Explicit FastAPI/ASGI instrumentation.

    Route templates only; liveness/readiness/static/metrics excluded; the
    plane router's denylist scrub removes any query/header/address
    attribute the instrumentation might still attach.
    """
    try:
        from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

        from therapy.server.app import app
    except ImportError:
        return

    def _server_request_hook(span: SpanLike, scope: dict[str, object]) -> None:
        # Deliberately does nothing to the span's attributes.
        #
        # This used to `set_attribute(key, "")` on six denylisted keys, to strip
        # concrete targets at the source ahead of the routing scrub. Setting an
        # attribute to "" does not remove the key, so the scrub found and dropped
        # all six on every single request anyway -- and counted them. Together
        # with the httpx hook below, that was the whole of the 118,953 drops
        # recorded in a 12h window: a counter measuring its own guard rail.
        #
        # The scrub at `_ScrubbedSpanView` is the authoritative removal and runs
        # unconditionally, so blanking here removed nothing and only manufactured
        # drop volume that buried the real signal -- a genuine leak reaching the
        # broad plane would never have been noticed underneath it.
        del span, scope

    from therapy.observability.model import HTTP_ROUTE_MANIFEST

    excluded = ["health", "ready", "metrics", "static/.*", "favicon.ico", "^/$"]
    excluded.extend(
        _untraced_route_pattern(route.path)
        for route in HTTP_ROUTE_MANIFEST
        if not route.broad_traced and route.path.startswith("/api/")
    )
    FastAPIInstrumentor.instrument_app(
        app,
        excluded_urls=",".join(excluded),
        server_request_hook=_server_request_hook,
        exclude_spans=["receive", "send"],
    )


def _instrument_system_metrics() -> None:
    """Process-only allowlist; broad host set disabled."""
    try:
        from opentelemetry.instrumentation.system_metrics import (
            SystemMetricsInstrumentor,
        )
    except ImportError:
        return
    # exactly the plan's allowlist: CPU time/utilization, RSS/virtual,
    # open FDs, threads, GC — no host/disk/network/context-switch set,
    # no legacy `process.runtime.*` duplicate names
    configuration = {
        "process.cpu.time": ["user", "system"],
        "process.cpu.utilization": ["user", "system"],
        "process.memory.usage": None,
        "process.memory.virtual": None,
        "process.open_file_descriptor.count": None,
        "process.thread.count": None,
        "process.runtime.gc_count": None,
    }
    try:
        SystemMetricsInstrumentor(config=configuration).instrument()
    except Exception:
        emit_event(
            "telemetry.system_metrics_unavailable",
            severity=logging.WARNING,
            component="telemetry",
            operation="bootstrap",
            outcome="rejected",
            rate_limited=True,
        )


_outbound_tls: ssl.SSLContext | None = None
_outbound_tls_lock = threading.Lock()


def outbound_tls_context() -> ssl.SSLContext:
    """The process's one TLS context, read by every outbound HTTP client.

    httpx parses the whole CA bundle into a fresh context for each client built
    without one: ~50 ms of CPU on the thread building it, which for an LLM call
    is its caller's event loop (main stalled 105-114 ms inside a T14 fallback,
    C2 R27a). A context is safe to share between clients, so each process's
    startup builds this one beside its loop (main's lifespan, a worker's
    warm-up); a process that did not builds it once, on first use. It is
    httpx's own default trust: the same CA bundle and the same verification as
    a client built without one.
    """
    global _outbound_tls
    if _outbound_tls is None:
        with _outbound_tls_lock:
            if _outbound_tls is None:
                import httpx

                _outbound_tls = httpx.create_ssl_context()
    return _outbound_tls


def instrumented_async_client(
    destination: str, *, timeout: httpx.Timeout | float = 5.0, trust_env: bool = False,
) -> httpx.AsyncClient:
    """An httpx.AsyncClient for ONE audited outbound destination.

    Never global instrumentation: each owned wrapper
    declares its finite destination; spans carry the destination enum and
    the scrubbed standard HTTP client attributes only.
    """
    import httpx

    from therapy.observability.model import Destination, normalize_enum

    label = normalize_enum(destination, Destination, Destination.UNKNOWN)
    if label is Destination.UNKNOWN:
        emit_event(
            "telemetry.unknown_destination",
            severity=logging.WARNING,
            component="telemetry",
            operation="outbound",
            outcome="rejected",
            rate_limited=True,
        )
    client = httpx.AsyncClient(timeout=timeout, verify=outbound_tls_context(), trust_env=trust_env)

    async def _owned_request(request: httpx.Request) -> None:
        request.extensions["therapy.started_at"] = clock.now()

    async def _owned_response(response: httpx.Response) -> None:
        started = response.request.extensions.pop("therapy.started_at", None)
        # Unknown either way, and zero is not the answer to either. The response
        # arrived and everything else about it is known, so it is still recorded
        # -- without a duration rather than with a zero one, which would read as
        # a request that took no time at all.
        if isinstance(started, float):
            elapsed = clock.measure(started)
            if elapsed is None:
                clock.record_clock_refusal()
        else:
            # No start reading was ever taken for this request, so the interval
            # is unknown for a reason that has nothing to do with the clock --
            # counting it as a clock refusal would overstate that instrument.
            elapsed = None
        status_class = (
            f"{response.status_code // 100}xx"
            if 200 <= response.status_code < 600
            else "none"
        )
        outcome = "success" if 200 <= response.status_code < 400 else "error"
        _record_outbound_result(
            destination=label.value,
            operation=response.request.method.casefold(),
            status_class=status_class,
            tls=response.request.url.scheme.casefold() == "https",
            outcome=outcome,
            elapsed=elapsed,
            request_bytes=_content_length(response.request.headers),
            response_bytes=_content_length(response.headers),
        )

    client.event_hooks["request"].append(_owned_request)
    client.event_hooks["response"].append(_owned_response)
    if not _state.enabled:
        return client
    try:
        from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor

        def _request_hook(span: SpanLike, request: object) -> None:
            del request
            span.set_attribute("therapy.destination", label.value)
            # No blanking of denylisted keys here either -- see the note on the
            # server hook. Setting them to "" left the keys in place for the
            # scrub to drop and count, three per outbound request.

        HTTPXClientInstrumentor.instrument_client(client, request_hook=_request_hook)
    except ImportError:
        pass
    return client


def _content_length(headers: object) -> int | None:
    """Return one bounded HTTP content length without retaining headers."""
    getter = getattr(headers, "get", None)
    if not callable(getter):
        return None
    raw = getter("content-length")
    if not isinstance(raw, str | int):
        return None
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return None
    return value if 0 <= value <= 1_000_000_000_000 else None


def _record_outbound_result(
    *,
    destination: str,
    operation: str,
    status_class: str,
    tls: bool,
    outcome: str,
    elapsed: float | None,
    request_bytes: int | None = None,
    response_bytes: int | None = None,
) -> None:
    """Record one owned outbound request using only finite content-free fields."""
    finite_operation = (
        operation
        if operation in {"get", "post", "put", "patch", "delete", "head", "options"}
        else "other"
    )
    dimensions = {
        "destination": destination,
        "operation": finite_operation,
        "outcome": outcome,
    }
    record_metric(
        "therapy_outbound_requests_total",
        1,
        {
            **dimensions,
            "status_class": status_class,
            "tls": str(tls).lower(),
        },
    )
    if elapsed is not None:
        record_metric("therapy_outbound_request_seconds", elapsed, dimensions)
    for direction, byte_count in (
        ("request", request_bytes),
        ("response", response_bytes),
    ):
        if byte_count is not None:
            record_metric(
                "therapy_outbound_bytes",
                byte_count,
                {"destination": destination, "direction": direction},
            )


def record_outbound_retry_count(destination: str, count: int) -> None:
    """Record retries for one logical owned outbound request."""
    from therapy.observability.model import Destination, normalize_enum

    label = normalize_enum(destination, Destination, Destination.UNKNOWN)
    record_metric(
        "therapy_outbound_retry_count",
        max(0, count),
        {"destination": label.value},
    )


def record_outbound_failure(
    destination: str,
    operation: str,
    *,
    tls: bool,
    started_at: float,
    timed_out: bool,
) -> None:
    """Record a transport failure that has no HTTP response hook."""
    from therapy.observability.model import Destination, normalize_enum

    label = normalize_enum(destination, Destination, Destination.UNKNOWN)
    elapsed = clock.measure(started_at)
    if elapsed is None:
        # The failure itself is the point of this call and is recorded either
        # way; what is dropped is only how long the request had been running.
        clock.record_clock_refusal()
    _record_outbound_result(
        destination=label.value,
        operation=operation,
        status_class="none",
        tls=tls,
        outcome="timeout" if timed_out else "error",
        elapsed=elapsed,
    )


def storage_operation(component: str, operation: str):
    """Finite db.operation instrumentation for owned stores.

    Records operation count/duration and SQLite busy events; never SQL, DB
    paths, or row content. Safe no-op when telemetry is off.
    """
    import sqlite3 as _sqlite3
    from contextlib import contextmanager

    @contextmanager
    def _instrumented():
        started = clock.now()
        outcome = "success"
        try:
            with broad_span("db.operation", component=component, operation=operation):
                yield
        except _sqlite3.OperationalError as exc:
            outcome = "error"
            if "locked" in str(exc).lower() or "busy" in str(exc).lower():
                record_metric("therapy_sqlite_busy_total", 1, {"component": component})
            raise
        except Exception:
            outcome = "error"
            raise
        finally:
            dims = {
                "component": component,
                "operation": operation,
                "outcome": outcome,
            }
            record_metric("therapy_storage_operations_total", 1, dims)
            # The operation and its outcome are counted above; only its
            # duration goes when the clock will not stand behind the interval.
            operated_in = clock.measure(started)
            if operated_in is None:
                clock.record_clock_refusal()
            else:
                record_metric(
                    "therapy_storage_operation_seconds",
                    operated_in,
                    dims,
                )

    return _instrumented()


def record_storage_result(component: str, operation: str, result: object) -> None:
    """Record only a result-size bucket for one successful storage operation."""
    from collections.abc import Sized

    from therapy.observability.model import count_bucket

    if result is None:
        count = 0
    elif isinstance(result, bool):
        count = int(result)
    elif isinstance(result, Sized) and not isinstance(result, (str, bytes, bytearray)):
        count = len(result)
    else:
        count = 1
    record_metric(
        "therapy_storage_result_rows_total",
        1,
        {
            "component": component,
            "operation": operation,
            "bucket": count_bucket(count),
        },
    )


def broad_span(
    name: str, *, component: str, operation: str
) -> AbstractContextManager[SpanLike | None]:
    """Owned broad span helper: records status once, scope `therapy.broad`."""

    @contextmanager
    def _noop() -> Generator[SpanLike | None, None, None]:
        yield None

    if not _state.enabled:
        return _noop()
    from opentelemetry import trace

    tracer = trace.get_tracer("therapy.broad")
    span_cm = tracer.start_as_current_span(
        name,
        attributes={"component": component, "operation": operation},
    )
    return span_cm


def link_root(
    name: str,
    *,
    component: str,
    operation: str,
    parent_trace_id: str,
    parent_span_id: str,
) -> AbstractContextManager[SpanLike | None]:
    """A NEW trace root LINKED to its trigger (detached finalizers/batches);
    never a multi-hour parent span."""

    @contextmanager
    def _noop() -> Generator[SpanLike | None, None, None]:
        yield None

    if not _state.enabled:
        return _noop()
    from opentelemetry import context as context_api
    from opentelemetry import trace
    from opentelemetry.trace import Link, SpanContext, TraceFlags

    tracer = trace.get_tracer("therapy.broad")
    link = Link(
        SpanContext(
            trace_id=int(parent_trace_id, 16),
            span_id=int(parent_span_id, 16),
            is_remote=False,
            trace_flags=TraceFlags(TraceFlags.SAMPLED),
        )
    )
    fresh = context_api.Context()  # detach from any active span
    return tracer.start_as_current_span(
        name,
        context=fresh,
        links=[link],
        attributes={"component": component, "operation": operation},
    )


@dataclass(frozen=True)
class CompletedSpan:
    """One interval that has already ended, waiting to be published under a root."""

    name: str
    start_time_ns: int
    end_time_ns: int
    attributes: Mapping[str, str | int | float | bool]


def emit_completed_trace(
    name: str,
    *,
    component: str,
    operation: str,
    start_time_ns: int,
    end_time_ns: int,
    children: Sequence[CompletedSpan],
) -> None:
    """Publish a whole trace at once, after everything in it has already ended.

    The ordinary way to trace an operation is to open a span and hold it until
    the work is done. Some of this app's operations are spread across tasks
    that hand a frame on and return, and a span held open across those calls
    leaks on precisely the run that never finishes — the run anyone would want
    the trace for. So the caller keeps landmarks while the work happens and
    hands the finished shape here, where the root and its children are created
    with explicit timestamps and ended before this returns.

    The root is built on an empty context so it is a genuine root rather than a
    child of whatever span happens to be active on the calling task, and
    nothing here is ever made current: this runs on a working task whose
    ambient context belongs to something else.
    """
    if not _state.enabled:
        return
    try:
        from opentelemetry import context as context_api
        from opentelemetry import trace

        tracer = trace.get_tracer("therapy.broad")
        root = tracer.start_span(
            name,
            context=context_api.Context(),  # detach from any active span
            start_time=start_time_ns,
            attributes={"component": component, "operation": operation},
        )
        try:
            under_the_root = trace.set_span_in_context(root)
            for child in children:
                span = tracer.start_span(
                    child.name,
                    context=under_the_root,
                    start_time=child.start_time_ns,
                    attributes=child.attributes,
                )
                span.end(end_time=child.end_time_ns)
        finally:
            root.end(end_time=end_time_ns)
    except Exception:
        # Telemetry describes the operation; it is never allowed to become the
        # operation's failure. A caller here is on a live turn's path.
        pass


def shutdown(timeout_millis: int = 5000) -> None:
    """Bounded flush; product shutdown never waits indefinitely.

    Provider shutdowns run in a worker thread joined with the given budget —
    a wedged exporter can leak a daemon thread but can never block exit."""
    import concurrent.futures

    owners = [
        o
        for o in (_state.provider, _state.meter_provider, _state.logger_provider)
        if o is not None
    ]
    _state.enabled = False
    _state.provider = None
    _state.meter_provider = None
    _state.logger_provider = None
    _state.instruments = {}
    if not owners:
        return

    def _shutdown_all() -> None:
        for owner in owners:
            try:
                getattr(owner, "shutdown", lambda: None)()
            except Exception:
                pass

    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    future = executor.submit(_shutdown_all)
    try:
        future.result(timeout=timeout_millis / 1000)
    except concurrent.futures.TimeoutError:
        pass
    finally:
        executor.shutdown(wait=False)


#: Vendor auto-instrumentation scopes on the broad plane. Their spans always
#: arrive carrying HTTP semconv attributes (`url.path`, `user_agent.original`,
#: `client.address`, `client.port`) that the denylist deliberately scrubs;
#: stripping them is the guard rail working as designed (still counted by
#: `therapy_broad_span_attribute_drops_total{scope=...}`), not an owned
#: instrumentation defect that warrants a WARNING log line on every request.
_VENDOR_BROAD_SCOPES: frozenset[str] = frozenset(
    {
        "opentelemetry.instrumentation.fastapi",
        "opentelemetry.instrumentation.asgi",
        "opentelemetry.instrumentation.httpx",
    }
)


class PlaneRoutingSpanProcessor:
    """Default-deny scope router.

    - audited `pipecat.*` / `therapy.interactions` scopes -> restricted;
    - allowlisted broad scopes -> broad, after a denylist scrub;
    - unknown scopes -> dropped and counted (rate-limited diagnostic).

    Implements the OTel SpanProcessor duck interface so this module stays
    importable without the SDK.
    """

    def __init__(self, broad: object | None, restricted: object | None) -> None:
        self._broad = _processor(broad)
        self._restricted = _processor(restricted)

    def on_start(self, span: object, parent_context: object | None = None) -> None:
        for processor in (self._broad, self._restricted):
            if processor is not None:
                processor.on_start(span, parent_context)

    def on_ending(self, span: object) -> None:
        """SDK >=1.4x pre-end hook; routing happens in on_end."""
        del span

    # the SDK's synchronous multiplexer calls the private name directly
    def _on_ending(self, span: object) -> None:
        self.on_ending(span)

    def on_end(self, span: object) -> None:
        readable = span if isinstance(span, _ReadableSpanLike) else None
        scope = readable.instrumentation_scope if readable is not None else None
        scope_name = (
            scope.name if isinstance(scope, _InstrumentationScopeLike) else None
        )
        plane = classify_scope(scope_name)
        if plane is TelemetryPlane.RESTRICTED:
            if self._restricted is not None and active_metadata_capture.get() is None:
                self._restricted.on_end(span)
            return
        if plane is TelemetryPlane.BROAD:
            if self._broad is not None:
                if readable is None:
                    raise TypeError(
                        "broad OTel span does not satisfy the read contract"
                    )
                attributes = dict(readable.attributes or {})
                result = scrub_broad_attributes(attributes)
                view = _ScrubbedSpanView(readable, result.attributes)
                dropped_count = (
                    len(result.dropped_keys) + view.dropped_link_attribute_count
                )
                if dropped_count:
                    with _state.lock:
                        _state.dropped_forbidden_keys += dropped_count
                    record_metric(
                        "therapy_broad_span_attribute_drops_total",
                        dropped_count,
                        # Reaching here means the scope classified BROAD, so
                        # the name is one of the allowlisted few.
                        {
                            "reason": "forbidden_attribute",
                            "scope": scope_name or "unknown",
                        },
                    )
                    if scope_name not in _VENDOR_BROAD_SCOPES:
                        emit_event(
                            "telemetry.broad_attribute_dropped",
                            severity=logging.WARNING,
                            component="telemetry",
                            operation="routing",
                            outcome="rejected",
                            count=dropped_count,
                            rate_limited=True,
                        )
                # EVERY broad span goes out as a strict envelope (audit
                # C-01): denylisted attributes gone, span events (exception
                # message/stack carriers) dropped, status description
                # stripped to its code.
                self._broad.on_end(view)
            return
        with _state.lock:
            _state.dropped_unknown_scopes += 1
        record_metric(
            "therapy_broad_spans_dropped_total",
            1,
            # The real name is an arbitrary third-party string and never
            # becomes a label; `reason` already carries the whole story.
            {"reason": "unknown_scope", "scope": "unknown"},
        )
        emit_event(
            "telemetry.unknown_scope_dropped",
            severity=logging.WARNING,
            component="telemetry",
            operation="routing",
            outcome="rejected",
            rate_limited=True,
        )

    def shutdown(self) -> None:
        for processor in (self._broad, self._restricted):
            if processor is not None:
                processor.shutdown()

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        ok = True
        for processor in (self._broad, self._restricted):
            if processor is not None:
                ok = processor.force_flush(timeout_millis) and ok
        return ok


class PhoenixInteractionExporter:
    """O0-ADR-selected backend adapter (Phoenix 18.0.0 over OTLP HTTP).

    Maps one journaled interaction to one OpenInference LLM span carrying the
    lossless canonical envelope, preserving the journaled trace/span IDs. ACK
    is the OTLP exporter's SUCCESS result — Phoenix returns HTTP success even
    for ignored duplicates (spike evidence), which is exactly the idempotent
    replay semantic the journal needs.
    """

    backend_name = "phoenix"

    def __init__(self, endpoint: str, timeout: float = 3.0) -> None:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
            OTLPSpanExporter,
        )
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.id_generator import IdGenerator

        class _NextIdGenerator(IdGenerator):
            """Serial exports set the next (trace, span) pair explicitly."""

            def __init__(self) -> None:
                self.next_trace_id = 0
                self.next_span_id = 0

            def generate_trace_id(self) -> int:
                return self.next_trace_id

            def generate_span_id(self) -> int:
                return self.next_span_id

        self._id_generator = _NextIdGenerator()
        self._provider = TracerProvider(
            # direct constructor: no env resource detector (audit C-02)
            resource=Resource({"service.name": "therapy-interactions"}),
            id_generator=self._id_generator,
        )
        self._tracer = self._provider.get_tracer("therapy.interactions")
        self._exporter = OTLPSpanExporter(
            endpoint=f"{endpoint}/v1/traces", timeout=timeout
        )

    def shutdown(self) -> None:
        try:
            self._provider.shutdown()
        finally:
            self._exporter.shutdown()

    async def export(self, interaction: LoadedInteraction) -> str | None:
        return await run_in_thread(
            WorkloadClass.BACKGROUND, self._export_sync, interaction
        )

    def _export_sync(self, payload: LoadedInteraction) -> str:
        import json as _json
        from datetime import datetime

        from opentelemetry.sdk.trace import ReadableSpan
        from opentelemetry.sdk.trace.export import SpanExportResult
        from opentelemetry.trace import SpanKind

        from therapy.observability.exporters import ExportError

        row = payload["interaction"]
        events = payload["events"]
        if active_metadata_capture.get() is not None:
            return row["span_id"]

        def _ns(iso: str | None) -> int:
            if not iso:
                return 0
            return int(datetime.fromisoformat(iso).timestamp() * 1_000_000_000)

        self._id_generator.next_trace_id = int(row["trace_id"], 16)
        self._id_generator.next_span_id = int(row["span_id"], 16)

        envelope: dict[str, object] = {
            "interaction": row,
            "events": events,
        }
        attributes = {
            "openinference.span.kind": "LLM",
            "llm.provider": row["provider"],
            "therapy.operation": row["operation"],
            "therapy.status": row["status"],
            "session.id": row["interaction_id"],
            "input.value": row["canonical_request_json"],
            "input.mime_type": "application/json",
            "output.value": row["terminal_json"] or "",
            "output.mime_type": "application/json",
            "therapy.canonical_record": _json.dumps(
                envelope, sort_keys=True, separators=(",", ":"), ensure_ascii=False
            ),
        }
        span = self._tracer.start_span(
            name=f"llm.{row['operation']}",
            kind=SpanKind.CLIENT,
            attributes=attributes,
            start_time=_ns(row["started_at"]) or None,
        )
        span.end(_ns(row["completed_at"] or row["updated_at"]) or None)
        if not isinstance(span, ReadableSpan):
            raise ExportError("owned tracer did not return an SDK readable span")
        result = self._exporter.export([span])
        if result is not SpanExportResult.SUCCESS:
            raise ExportError("phoenix OTLP export failed")
        return row["span_id"]


_LOCAL_HOSTS = frozenset(
    {"localhost", "127.0.0.1", "::1", "phoenix", "collector", "lgtm"}
)


def make_interaction_exporter(
    config: ObservabilityConfig,
) -> PhoenixInteractionExporter | None:
    """The single selected backend adapter, or None for journal-only."""
    if config.interaction_backend != "phoenix":
        return None
    if not config.otlp_restricted_endpoint:
        return None
    # Owner remote-export gate: any destination beyond loopback/compose-
    # internal names requires THERAPY_INTERACTION_REMOTE_EXPORT=1 explicitly.
    from urllib.parse import urlsplit

    host = urlsplit(config.otlp_restricted_endpoint).hostname or ""
    if host not in _LOCAL_HOSTS and not config.remote_export_enabled:
        emit_event(
            "telemetry.remote_export_gated",
            severity=logging.WARNING,
            component="telemetry",
            operation="backend_adapter",
            outcome="rejected",
        )
        return None
    try:
        return PhoenixInteractionExporter(
            config.otlp_restricted_endpoint,
            timeout=config.otel_export_timeout_secs,
        )
    except ImportError:
        emit_event(
            "telemetry.sdk_unavailable",
            severity=logging.WARNING,
            component="telemetry",
            operation="backend_adapter",
            outcome="rejected",
        )
        return None


class _ScrubbedSpanView:
    """Strict broad-span envelope (audit C-01).

    Presents scrubbed attributes, NO span events (FastAPI records exception
    message/stacktrace as events), and a status stripped of its description
    (FastAPI sets it to `ExcType: message`). Link contexts survive with
    scrubbed attributes. Everything else proxies.
    """

    __slots__ = (
        "_span",
        "_attributes",
        "_status",
        "_links",
        "dropped_link_attribute_count",
    )

    def __init__(self, span: _ReadableSpanLike, attributes: dict[str, object]) -> None:
        from opentelemetry.trace import Link

        self._span = span
        self._attributes = attributes
        links: list[Link] = []
        self.dropped_link_attribute_count = 0
        for link in cast("Sequence[Link]", getattr(span, "links", ())):
            result = scrub_broad_attributes(dict(link.attributes or {}))
            self.dropped_link_attribute_count += len(result.dropped_keys)
            links.append(
                Link(
                    link.context,
                    cast("Mapping[str, AttributeValue]", result.attributes),
                )
            )
        self._links = tuple(links)
        status = span.status
        self._status = status
        if isinstance(status, _StatusLike) and status.description:
            try:
                from opentelemetry.trace.status import Status

                self._status = Status(
                    status_code=cast("StatusCode", status.status_code)
                )
            except Exception:
                pass

    @property
    def attributes(self) -> dict[str, object]:
        return self._attributes

    @property
    def events(self) -> tuple[()]:
        return ()

    @property
    def links(self) -> tuple[Link, ...]:
        return self._links

    @property
    def status(self) -> object:
        return self._status

    def __getattr__(self, name: str) -> object:
        return getattr(self._span, name)
