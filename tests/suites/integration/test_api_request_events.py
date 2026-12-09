"""The `api.request` middleware observes the failures it exists to detect.

Positive-witness proof (G-8): each outcome the design names is produced
synthetically on a throwaway app carrying the real middleware, then read back
from the broad log — a slow handler shows its delay in `duration_ms`, a
raising one shows `outcome=exception`, an unmatched `/api` path shows
`outcome=error` against the `unmatched` template, and a non-`/api` request
emits nothing. The peer-lifecycle transition event is proved on the same
surface.
"""

import asyncio
import io
import json
import logging
import time
from collections.abc import Iterator
from typing import cast

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tests.utils.broad_log import capture_broad_log
from therapy.integrations.pipecat.runtime import PipecatVoiceGateway
from therapy.server.app import (
    _ApiRequestEventMiddleware,  # pyright: ignore[reportPrivateUsage]
    _stamps_thread_phase,  # pyright: ignore[reportPrivateUsage]
)


@pytest.fixture
def capture() -> Iterator[io.StringIO]:
    """DEBUG-level broad capture; the shared helper restores the logger."""
    with capture_broad_log(logging.DEBUG) as stream:
        yield stream


async def _slow_handler() -> dict[str, str]:
    await asyncio.sleep(0.2)
    return {"ok": "true"}


def _slow_sync_handler() -> dict[str, str]:
    time.sleep(0.2)
    return {"ok": "true"}


async def _raising_handler() -> dict[str, str]:
    raise RuntimeError("synthetic probe failure")


async def _static_handler() -> dict[str, str]:
    return {"ok": "true"}


def _probe_app() -> FastAPI:
    """A minimal app carrying the production middleware class."""
    app = FastAPI()
    app.add_middleware(_ApiRequestEventMiddleware)
    app.get("/api/slow")(_slow_handler)
    app.get("/api/slow-sync")(_stamps_thread_phase(_slow_sync_handler))
    app.get("/api/boom")(_raising_handler)
    app.get("/static/thing")(_static_handler)
    return app


def _status_of(client: TestClient, path: str) -> int:
    """TestClient's response typing is unknown under strict pyright."""
    response = client.get(path)  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
    return cast(int, response.status_code)  # pyright: ignore[reportUnknownMemberType]


def _api_request_events(stream: io.StringIO) -> list[dict[str, object]]:
    events: list[dict[str, object]] = []
    for line in stream.getvalue().splitlines():
        record = cast(dict[str, object], json.loads(line))
        if record.get("event.name") == "api.request":
            events.append(record)
    return events


def test_a_slow_api_handler_reports_its_duration_and_status(
    capture: io.StringIO,
) -> None:
    assert _status_of(TestClient(_probe_app()), "/api/slow") == 200
    events = _api_request_events(capture)
    assert len(events) == 1
    event = events[0]
    assert event["outcome"] == "success"
    assert event["operation"] == "GET"
    assert event["http.route"] == "/api/slow"
    assert event["http.status"] == 200
    duration = cast(float, event["duration_ms"])
    # The handler sleeps 200 ms; anything far below that means the middleware
    # timed the wrong interval, far above it means the clock is lying.
    assert 150.0 <= duration <= 2000.0, f"duration_ms={duration}"


def test_a_slow_sync_handler_reports_its_in_worker_execution_time(
    capture: io.StringIO,
) -> None:
    """The phase split's positive witness (G-8).

    Reddening input, stated before the run: a sync handler whose worker thread
    runs long must show `handler_exec_ms` near that runtime while an undecorated
    route emits no such field — if the stamp never reached the worker or never
    came back, this assert reds by name instead of the split silently reading 0.
    """
    assert _status_of(TestClient(_probe_app()), "/api/slow-sync") == 200
    events = _api_request_events(capture)
    assert len(events) == 1
    event = events[0]
    duration = cast(float, event["duration_ms"])
    exec_ms = cast(float, event["handler_exec_ms"])
    # The handler sleeps 200 ms in its worker; anything far below means the
    # stamp missed the worker, far above means the clock is lying.
    assert 150.0 <= exec_ms <= 2000.0, f"handler_exec_ms={exec_ms}"
    # The whole request can hardly be faster than the part inside the handler.
    assert duration >= exec_ms - 5.0, f"duration_ms={duration} exec={exec_ms}"


def test_an_unstamped_route_emits_no_handler_exec_field(
    capture: io.StringIO,
) -> None:
    """Bounded schema: only `_stamps_thread_phase` routes carry the field."""
    # Witness: the decorated route in the same window carries the field.
    client = TestClient(_probe_app())
    assert _status_of(client, "/api/slow-sync") == 200
    assert _status_of(client, "/api/slow") == 200

    events = _api_request_events(capture)
    assert len(events) == 2
    stamped = {str(e["http.route"]): e for e in events}
    assert cast(float, stamped["/api/slow-sync"]["handler_exec_ms"]) >= 150.0
    assert "handler_exec_ms" not in stamped["/api/slow"]


def test_a_raising_api_handler_reports_exception_and_the_server_answers_500(
    capture: io.StringIO,
) -> None:
    client = TestClient(_probe_app(), raise_server_exceptions=False)
    assert _status_of(client, "/api/boom") == 500
    events = _api_request_events(capture)
    assert len(events) == 1
    event = events[0]
    assert event["outcome"] == "exception"
    assert event["error.type"] == "RuntimeError"


def test_an_unmatched_api_path_reports_error_against_the_unmatched_template(
    capture: io.StringIO,
) -> None:
    assert _status_of(TestClient(_probe_app()), "/api/nope") == 404
    events = _api_request_events(capture)
    assert len(events) == 1
    event = events[0]
    assert event["outcome"] == "error"
    assert event["http.status"] == 404
    assert event["http.route"] == "unmatched"


def test_a_non_api_request_emits_nothing_while_the_same_capture_is_live(
    capture: io.StringIO,
) -> None:
    # Absence with a witness: the /api call in the same window proves the
    # instrument was running, so zero events for /static is a real absence.
    client = TestClient(_probe_app())
    assert _status_of(client, "/api/slow") == 200
    assert _status_of(client, "/static/thing") == 200

    events = _api_request_events(capture)
    assert len(events) == 1
    assert events[0]["http.route"] == "/api/slow"


def test_a_pipeline_transition_is_emitted_as_an_owned_event(
    capture: io.StringIO,
) -> None:
    PipecatVoiceGateway._transition(  # pyright: ignore[reportPrivateUsage]
        "promote", "success"
    )

    lines = [
        cast(dict[str, object], json.loads(line))
        for line in capture.getvalue().splitlines()
    ]
    transitions = [
        line for line in lines if line.get("event.name") == "voice.peer_transition"
    ]
    assert len(transitions) == 1
    event = transitions[0]
    assert event["component"] == "voice"
    assert event["operation"] == "promote"
    assert event["outcome"] == "success"


async def _two_concurrent_slow_sync_requests(app: FastAPI) -> None:
    """Drive two sync requests through one loop whose worker pool holds one thread.

    The limiter is an anyio `RunVar`, so shrinking it here scopes the change to
    this loop and `asyncio.run` discards it — no global to restore, and no other
    test can inherit a one-thread pool.
    """
    import anyio.to_thread
    import httpx

    anyio.to_thread.current_default_thread_limiter().total_tokens = 1
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://probe"
    ) as client:
        await asyncio.gather(
            client.get("/api/slow-sync"),
            client.get("/api/slow-sync"),
        )


def test_a_sync_handler_that_waits_for_a_worker_reports_that_wait(
    capture: io.StringIO,
) -> None:
    """`handler_exec_ms` alone cannot tell a slow handler from a queued one.

    Observation window, stated before the run: two requests reach a pool holding
    exactly one worker thread, and each handler occupies it for 200 ms. The
    first must enter its worker immediately; the second cannot enter until the
    first leaves. So one request waits ~0 ms and the other waits ~200 ms, while
    BOTH execute in ~200 ms — which is precisely the pair `handler_exec_ms`
    reports identically today. Bounds are 150-2000 ms for the queued wait and
    under 100 ms for the unqueued one: below 150 means the wait was not measured
    from arrival, and a nonzero reading on the first means it is timing
    something other than the wait for a thread.

    This is the discriminator the 2026-08-30 disconnect finding needs: three
    sync endpoints each reported ~280 ms of `duration_ms` against 0.2-12.3 ms of
    `handler_exec_ms`, and nothing in the schema says whether the missing ~270 ms
    was spent waiting for a worker or somewhere else entirely.
    """
    asyncio.run(_two_concurrent_slow_sync_requests(_probe_app()))

    events = _api_request_events(capture)
    assert len(events) == 2, f"expected two requests, got {len(events)}"
    waits = sorted(cast(float, event["handler_wait_ms"]) for event in events)
    execs = sorted(cast(float, event["handler_exec_ms"]) for event in events)

    assert all(150.0 <= value <= 2000.0 for value in execs), f"exec={execs}"
    # The pair the field exists to separate: same execution, different wait.
    assert waits[0] < 100.0, f"unqueued request reported wait={waits[0]}"
    assert 150.0 <= waits[1] <= 2000.0, f"queued request reported wait={waits[1]}"
