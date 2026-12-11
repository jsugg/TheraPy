"""One OpenTelemetry tracer provider for the whole test process.

OTel's global provider is **write-once**. The second `set_tracer_provider`
logs "Overriding of current TracerProvider is not allowed" and silently
no-ops, so a test that installs its own provider wires its exporter to
something nothing writes to. It then collects zero spans — and any assertion
of the shape "nothing observed is forbidden" passes *vacuously* over the empty
set.

That was not hypothetical. `test_observability_internals.py` calls the real
`telemetry.initialize()`, which claims the global provider at
`telemetry.py:206`; `test_pipecat_emitted_spans.py` then installed its own and
got nothing back. Whichever ran second lost, so the suite's result moved
between runs while every test passed in isolation.

So this module owns the one provider and the one in-memory exporter for the
run. Tests read spans through `exporter()`; nothing else may call
`set_tracer_provider`. The unit and integration conftests import this before
their test modules so it always wins the race; an autouse guard there fails any
test that replaces the provider — on the test that did it, not on the unrelated
one that later finds an empty exporter.
"""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager

from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)

_EXPORTER = InMemorySpanExporter()
_PROVIDER = TracerProvider()
_PROVIDER.add_span_processor(SimpleSpanProcessor(_EXPORTER))
trace.set_tracer_provider(_PROVIDER)


def exporter() -> InMemorySpanExporter:
    """The in-memory exporter attached to the process-wide provider.

    Clear it at the start of whatever records spans; `span_exporter` in
    the lane-scoped conftest does that automatically for function-scoped tests.
    """
    return _EXPORTER


def provider() -> TracerProvider:
    """The one provider every test shares. Attach processors here, not globally."""
    return _PROVIDER


def is_installed() -> bool:
    """Whether the global provider is still the one this module installed."""
    return trace.get_tracer_provider() is _PROVIDER


@contextmanager
def tracing_enabled() -> Generator[InMemorySpanExporter]:
    """Owned span helpers actually on, with the exporter cleared.

    `broad_span` and `link_root` return a no-op yielding `None` while
    `telemetry.state().enabled` is False, which is how the suite leaves it. A
    span test that forgets this asserts against a **disabled tracer**: "no span
    was recorded" then passes for a reason unrelated to the code under test —
    the same vacuous shape this module exists to prevent, arriving through the
    other door. Kept here rather than in one test file so the next span test
    inherits the guard instead of rediscovering it.

    Nothing installs a provider: this module owns the process-wide one, and
    `otel_isolation` fails any test that replaces it.
    """
    from therapy.observability import telemetry

    _EXPORTER.clear()
    state = telemetry.state()
    was_enabled = state.enabled
    state.enabled = True
    try:
        yield _EXPORTER
    finally:
        state.enabled = was_enabled
