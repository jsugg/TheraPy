"""App observability fixtures scoped to unit and integration lanes."""

from __future__ import annotations

import io
import logging
from collections.abc import Iterator
from typing import TYPE_CHECKING

import pytest

from tests.fixtures.metrics import wants_raw_metrics
from tests.utils import otel as _otel
from tests.utils.broad_log import capture_broad_log

if TYPE_CHECKING:
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )


@pytest.fixture
def span_exporter() -> Iterator[InMemorySpanExporter]:
    """Spans recorded during this test from the one process-wide provider."""
    _otel.exporter().clear()
    yield _otel.exporter()
    _otel.exporter().clear()


@pytest.fixture(autouse=True)
def otel_isolation() -> Iterator[None]:
    """Fail the test that replaces the process-wide tracer provider."""
    yield
    installed = _otel.is_installed()
    _otel.exporter().clear()
    assert installed, (
        "this test replaced the global OpenTelemetry TracerProvider, which "
        "silently blinds every exporter that runs after it — record spans via "
        "the `span_exporter` fixture or tests.utils.otel.provider() instead"
    )


@pytest.fixture
def broad_log() -> Iterator[io.StringIO]:
    """Capture `therapy.broad` records for one test."""
    with capture_broad_log() as stream:
        yield stream


@pytest.fixture(autouse=True)
def telemetry_isolation() -> Iterator[None]:
    """Restore telemetry state and blame the test that left it initialized."""
    from therapy.observability import telemetry

    yield
    leaked = telemetry.state().provider is not None
    if leaked:
        telemetry.shutdown()
    assert not leaked, (
        "this test left an owned OpenTelemetry provider installed, which "
        "cancels the lifespan of every TestClient started after it — pair "
        "telemetry.initialize() with telemetry.shutdown() in a fixture"
    )


@pytest.fixture(autouse=True)
def broad_log_isolation() -> Iterator[None]:
    """Restore the broad logger and blame the test that disabled propagation."""
    logger = logging.getLogger("therapy.broad")
    yield
    propagating = logger.propagate
    logger.propagate = True
    assert propagating, (
        "this test left `therapy.broad` non-propagating, so every later test "
        "stops seeing records at the root logger — capture through the "
        "`broad_log` fixture or `capture_broad_log()`, which restore it"
    )


@pytest.fixture(autouse=True)
def every_observation_survives_the_manifest(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    """Fail a unit or integration test when telemetry drops a metric label."""
    if wants_raw_metrics(request):
        return
    from tests.utils.manifest_contract import assert_observation_survives
    from therapy.observability import telemetry

    real = telemetry.record_metric

    def guarded(
        name: str, value: float, attributes: dict[str, str] | None = None
    ) -> None:
        assert_observation_survives(name, attributes)
        real(name, value, attributes)

    monkeypatch.setattr(telemetry, "record_metric", guarded)
