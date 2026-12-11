"""Main's arbiter is the process's for as long as its gateway is up (C2 LD22, D6).

Warm-up installs it as `foreground`'s, so main's own housekeeping (catch-up, a manual
finalize, a closing no worker can take) waits in the one queue every worker's does.
Shutdown takes it back down however the gateway's close ends, a cancelled close
included: an arbiter left installed after its gateway closed holds that housekeeping
on a grant nobody is left to give.

The server is the real lifespan, in test mode, with a real `WorkerDispatcher` as its
gateway and no worker pool, since nothing here needs a conversation. Each run has a
thread of its own, as a test client's lifespan does, so a shutdown cut short cannot
leave this process's signal handlers chained.

**Observation windows (G-17).** "Installed" is read from the start of warm-up until
it holds, bounded by `_WITHIN_S`; "gone" once the lifespan has finished, however it
finished, and before anything else runs on its loop.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable, Coroutine, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from functools import cached_property
from pathlib import Path
from typing import Final

import pytest

from therapy.memory import MemoryStore
from therapy.memory.lease import LeaseClock, SessionStanding
from therapy.observability.capture import capture_service, set_capture_service
from therapy.server import app as app_mod
from therapy.voice import foreground
from therapy.voice.push import PushLedger
from therapy.voice.workers.dispatcher import WorkerDispatcher

_WITHIN_S: Final = 30.0
#: The whole of one lifespan, warm-up and shutdown, on its own thread.
_RUN_WITHIN_S: Final = 120.0


def _nothing(_value: str) -> int:
    return 0


class _NoHome:
    """Main closes nothing of its own here."""

    def session_standing(self, session_id: str) -> SessionStanding:
        del session_id
        return SessionStanding(lease_g=0, is_open=True)

    def start(self, session_id: str, done: Callable[[], None]) -> None:
        del session_id, done

    def cancel(self, session_id: str) -> bool:
        del session_id
        return False


class _CloseCutShort(WorkerDispatcher):
    """Closes as it would, then is still closing when the shutdown awaiting it is cancelled."""

    @cached_property
    def closed(self) -> asyncio.Event:
        """Set once the real close has run."""
        return asyncio.Event()

    async def close(self) -> None:
        await super().close()
        self.closed.set()
        await asyncio.Event().wait()


def _dispatcher[D: WorkerDispatcher](kind: type[D], store: MemoryStore) -> D:
    return kind(
        worker_count=1,
        leases=LeaseClock(store.next_boot_epoch()),
        ledger=PushLedger(_nothing),
        resume_grace_s=0.05,
        release_claims=lambda _claimant: (),
        owes_work=store.session_owes_voice_work,
        owing_sessions=store.sessions_owing_voice_work,
        close_attempts=_nothing,
        finalizer=_NoHome(),
    )


@pytest.fixture
def test_mode_server(data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The lifespan in test mode, with no worker pool and the app's caches fresh."""
    del data_dir  # the fixture's isolation is its effect
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setenv("THERAPY_ENVIRONMENT", "test")
    monkeypatch.setattr(app_mod, "_start_the_worker_pool", lambda: None)
    app_mod._store.cache_clear()  # pyright: ignore[reportPrivateUsage]
    app_mod.proactivity_service.cache_clear()
    yield
    app_mod._store.cache_clear()  # pyright: ignore[reportPrivateUsage]
    app_mod.proactivity_service.cache_clear()


def _on_its_own_thread[T](scenario: Coroutine[object, object, T]) -> T:
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, scenario).result(timeout=_RUN_WITHIN_S)


async def _until(condition: Callable[[], bool], what: str) -> None:
    """Wait on observed state, bounded; the bound is a failure, not a pace."""
    deadline = time.monotonic() + _WITHIN_S
    while not condition():
        assert time.monotonic() < deadline, f"never saw: {what}"
        await asyncio.sleep(0.01)


async def _serve_then_stop(
    gateway: WorkerDispatcher, *, cancel_the_close: Callable[[], bool] | None = None
) -> tuple[bool, foreground.Arbiter | None]:
    """Up until main's arbiter is installed, then down; whether it was, and what is after.

    With `cancel_the_close`, the shutdown is cancelled once that says the gateway's
    close is under way, as a second signal to the server would cancel it.
    """
    stop = asyncio.Event()

    async def serve() -> None:
        async with app_mod.lifespan(app_mod.app):
            await stop.wait()

    serving = asyncio.create_task(serve())
    await _until(lambda: foreground.current() is gateway.arbiter, "main's arbiter")
    installed = foreground.current() is gateway.arbiter
    stop.set()
    if cancel_the_close is not None:
        await _until(cancel_the_close, "the gateway's close under way")
        serving.cancel()
    with suppress(asyncio.CancelledError):
        await serving
    return installed, foreground.current()


@pytest.mark.usefixtures("test_mode_server")
def test_mains_arbiter_is_the_processs_from_warm_up_until_shutdown(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gateway = _dispatcher(WorkerDispatcher, MemoryStore(data_dir))
    monkeypatch.setattr(app_mod, "_voice_gateway", gateway)

    installed, after = _on_its_own_thread(_serve_then_stop(gateway))

    print(f"[lifespan] installed={installed} after={after!r}")
    assert installed, "warm-up never made main's arbiter the process's"
    assert after is None, f"shutdown left {after!r} as the process's arbiter"


@pytest.mark.usefixtures("test_mode_server")
def test_a_cancelled_gateway_close_still_takes_mains_arbiter_down(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The rest of a shutdown cut short does not run, so this test closes what it opened."""
    gateway = _dispatcher(_CloseCutShort, MemoryStore(data_dir))
    monkeypatch.setattr(app_mod, "_voice_gateway", gateway)

    try:
        installed, after = _on_its_own_thread(
            _serve_then_stop(gateway, cancel_the_close=gateway.closed.is_set)
        )
    finally:
        service = capture_service()
        set_capture_service(None)
        if service is not None and service.journal is not None:
            service.journal.close()

    print(f"[lifespan, close cancelled] installed={installed} after={after!r}")
    assert installed, "warm-up never made main's arbiter the process's"
    assert after is None, f"a cancelled close left {after!r} as the process's arbiter"
