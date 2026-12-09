"""Telemetry is process-global, so initializing it is not a local act.

`telemetry.initialize()` claims provider slots for the whole process. A test
that builds one and never tears it down leaves it installed for every test
that follows, and the symptom does not appear where the leak happened: the
next `TestClient` to start gets its lifespan task cancelled during shutdown
and reports `CancelledError` from inside starlette, with nothing pointing back
at the telemetry call that caused it.

That cost a full-suite cascade — 178 setup errors across files that all passed
on their own, from one unit test twelve files earlier. These pin both halves:
the app survives a provider it did not install, and a leak is blamed on the
test that leaked rather than on its next victim.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, cast

import httpx
import pytest
from fastapi.testclient import TestClient

from therapy.observability import telemetry
from therapy.observability.config import (
    DEFAULT_PROFILING_SAMPLE_HZ,
    CaptureMode,
    ObservabilityConfig,
)


@pytest.fixture
def owned_provider(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    """A real owned provider, installed for the body and always removed.

    Auto-instrumentation is left off. It rewrites the ASGI app underneath the
    client and breaks a lifespan on its own, which would make this pass for a
    reason that has nothing to do with the leak being reproduced.
    """
    monkeypatch.setattr(telemetry, "_instrument_fastapi", lambda: None)
    monkeypatch.setattr(telemetry, "_instrument_system_metrics", lambda: None)
    telemetry.initialize(
        ObservabilityConfig(
            capture_mode=CaptureMode.RUNTIME,
            journal_path=tmp_path / "journal.sqlite3",
            interaction_backend="journal",
            remote_export_enabled=False,
            retention_days=30,
            queue_size=32,
            group_commit_ms=10,
            otel_enabled=True,
            otlp_broad_endpoint=None,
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
        ),
        service_version="test",
    )
    try:
        yield
    finally:
        telemetry.shutdown()


@pytest.mark.usefixtures("owned_provider")
def test_the_app_starts_and_stops_under_a_provider_it_did_not_install(
    client: TestClient,
) -> None:
    """The reproduction. The request is incidental — the lifespan is the test.

    Starting is not the hard part; stopping is. The cancellation surfaced at
    shutdown, which is why this exercises a full client lifecycle rather than
    asserting on a response.
    """
    assert telemetry.state().provider is not None
    get = cast(
        Callable[..., httpx.Response],
        client.get,  # pyright: ignore[reportUnknownMemberType]
    )
    assert get("/api/resumable").status_code == 200


def test_a_test_that_initializes_telemetry_leaves_nothing_installed() -> None:
    """The guard's own contract, stated where it can be read.

    Nothing here initializes telemetry, so nothing may be installed. If this
    fails, some earlier test leaked a provider and the autouse guard that is
    supposed to catch it is gone or no longer runs.
    """
    assert telemetry.state().provider is None
    assert telemetry.state().enabled is False


def test_shutdown_survives_cancelling_its_own_background_tasks() -> None:
    """The mechanism, stated where it can be read without a whole app.

    Enabling telemetry starts monitors that run for the life of the process.
    Closing cancels them and waits — and `CancelledError` is a `BaseException`,
    so suppressing `Exception` lets the cancellation we asked for escape into
    our caller. The caller is the app's shutdown, which then abandons every
    step after this one.
    """
    import asyncio

    from therapy.observability.capture import CaptureRuntime

    async def forever() -> None:
        await asyncio.Event().wait()

    async def close_it() -> None:
        runtime = CaptureRuntime(
            store=cast(Any, None),
            writer=None,
            service=cast(Any, None),
            monitor=asyncio.create_task(forever()),
            stall_watch=asyncio.create_task(forever()),
        )
        await runtime.close()

    asyncio.run(close_it())  # raising here is the defect


def test_shutdown_still_stops_the_tasks_it_cancels() -> None:
    """The inverse: suppressing the cancellation must not mean skipping it.

    A `close()` that swallowed everything and left the monitors running would
    pass the test above while leaking a task per app instance.
    """
    import asyncio

    from therapy.observability.capture import CaptureRuntime

    async def forever() -> None:
        await asyncio.Event().wait()

    async def close_it() -> tuple[bool, bool]:
        monitor = asyncio.create_task(forever())
        stall = asyncio.create_task(forever())
        await CaptureRuntime(
            store=cast(Any, None),
            writer=None,
            service=cast(Any, None),
            monitor=monitor,
            stall_watch=stall,
        ).close()
        return monitor.cancelled(), stall.cancelled()

    assert asyncio.run(close_it()) == (True, True)
