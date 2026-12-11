"""Warming the voice stack happens beside a worker's event loop, never on it.

Conversations run in the workers, so the first conversation of the day meets a
worker's loop, and every cost it would otherwise pay is paid in that worker's warm
steps (`service._WARMUP`). Lazy is not cheap: pulling the pipecat tree in is two and
a quarter seconds of solid CPU, once, and where those seconds are spent decides
whether the owner's first conversation connects.

They were spent on the event loop. aiortc negotiates ICE on the same loop, so
a peer heard nothing for the whole import and gave up, and the app told the
owner to check their network — on a machine where nothing was wrong with the
network and the only thing that had happened was starting up.

The cost itself cannot be reproduced in here. By the time any test in this
process looks, `sys.modules` is holding the tree and the import is free, which
is exactly why the tests written around this were green throughout. So what is
checked is the thing that guarantees the cost: which thread does the work, and
that nobody is told the worker is warm until all of it is done.
"""

from __future__ import annotations

import asyncio
import builtins
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from tests.utils.control_stream import WITHIN_S, served_worker
from therapy.voice.workers import service
from therapy.voice.workers.client import WorkerClient
from therapy.voice.workers.service import WorkerService

pytestmark = [pytest.mark.integration, pytest.mark.needs_pipecat]

#: The import this is about. Named by prefix rather than exactly, because the
#: warm-up reaches for a module inside the package and the package itself is
#: what costs the seconds.
THE_VOICE_STACK = "therapy.integrations.pipecat"
_IMPORTING_STEPS = frozenset({"pipeline", "hot_modules"})


@pytest.fixture(autouse=True)
def a_real_warm_up_with_no_service_to_ask(monkeypatch: pytest.MonkeyPatch) -> None:
    """The worker's own warm-up: no stand-in, and no inference hello to wait on."""
    monkeypatch.delenv(service.WARMUP_FACTORY_ENV, raising=False)
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")

    def not_declared(index: int, incarnation: str) -> None:
        del index, incarnation

    # A process global: declaring here would mislabel every later test's loads.
    monkeypatch.setattr(service, "_declare_serving", not_declared)


def _warm(worker: WorkerService) -> asyncio.Task[None]:
    return asyncio.create_task(
        worker._warm_process()  # pyright: ignore[reportPrivateUsage]
    )


def _threads_that_imported_the_voice_stack(
    monkeypatch: pytest.MonkeyPatch,
) -> list[int]:
    """Record which thread runs each import of the voice stack, live.

    Watching the import statement rather than `sys.modules` is what makes this
    work in a warm interpreter: Python calls the hook on every import of an
    already-loaded module too, so a cached tree still says who asked for it.
    """
    seen: list[int] = []
    real_import: Callable[..., Any] = builtins.__import__

    def note(name: str, *args: Any, **kwargs: Any) -> Any:
        if name.startswith(THE_VOICE_STACK):
            seen.append(threading.get_ident())
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", note)
    return seen


def test_every_warm_step_runs_off_the_workers_event_loop(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The point: whatever a step costs, the loop that drives ICE does not pay it.

    Each of the real steps, by its real name, so a step added later is covered.
    Mutation: run one step on the loop -> its thread is the loop's -> RED.
    """
    ran_on: dict[str, int] = {}

    def step(name: str) -> Callable[[], None]:
        return lambda: ran_on.__setitem__(name, threading.get_ident())

    names = [name for name, _action in service._WARMUP]  # pyright: ignore[reportPrivateUsage]
    monkeypatch.setattr(service, "_WARMUP", tuple((name, step(name)) for name in names))

    async def scenario() -> int:
        worker = WorkerService(tmp_path / "w.sock", index=1, worker_count=1)
        await _warm(worker)
        return threading.get_ident()

    loop_thread = asyncio.run(scenario())

    assert list(ran_on) == names, "a warm step never ran"
    on_the_loop = [name for name, thread in ran_on.items() if thread == loop_thread]
    assert not on_the_loop, (
        f"{on_the_loop} ran on the worker's event loop, which is where aiortc "
        "negotiates ICE: the owner's first connection of the day waits it out"
    )


def test_a_workers_warm_steps_import_the_voice_stack_off_its_loop(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The real imports, watched: the rule above, on the cost it exists for."""
    monkeypatch.setattr(
        service,
        "_WARMUP",
        tuple(
            (name, action)
            for name, action in service._WARMUP  # pyright: ignore[reportPrivateUsage]
            if name in _IMPORTING_STEPS
        ),
    )
    imported_on = _threads_that_imported_the_voice_stack(monkeypatch)

    async def scenario() -> int:
        worker = WorkerService(tmp_path / "w.sock", index=1, worker_count=1)
        await _warm(worker)
        return threading.get_ident()

    loop_thread = asyncio.run(scenario())

    assert imported_on, (
        "warming the worker never imported the voice stack, so this test is "
        "watching the wrong thing and would pass however the import moved"
    )
    assert loop_thread not in imported_on, (
        "the voice stack was imported on the worker's event loop, which is where "
        "aiortc negotiates ICE: the owner's first connection of the day waits out "
        "the whole import and is told to check their network"
    )


def test_a_worker_does_not_say_it_is_warm_until_its_last_step_is_done(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Warm is what lets an offer in, so a cost left over lands on that offer.

    Read over the real socket, as the supervisor reads it.
    Mutation: report warm before the last step -> warm during it -> RED.
    """
    reached = threading.Event()
    finish = threading.Event()

    def last_step() -> None:
        reached.set()
        finish.wait(WITHIN_S)

    steps = [(name, lambda: None) for name, _action in service._WARMUP[:-1]]  # pyright: ignore[reportPrivateUsage]
    last_name = service._WARMUP[-1][0]  # pyright: ignore[reportPrivateUsage]
    monkeypatch.setattr(service, "_WARMUP", (*steps, (last_name, last_step)))

    async def scenario() -> tuple[dict[str, object], dict[str, object]]:
        async with served_worker() as worker:
            warming = _warm(worker.service)
            await asyncio.to_thread(reached.wait, WITHIN_S)
            client = WorkerClient(worker.socket_path, worker_count=1)
            try:
                during = await client.hello()
                finish.set()
                await warming
                return during, await client.hello()
            finally:
                await client.close()

    during, after = asyncio.run(scenario())

    print(f"[warm] during={during} after={after}")
    assert reached.is_set(), "the last step never ran"
    assert during["warm"] is False, "warm with a warm step still running"
    assert after["warm"] is True, "the worker never said it was warm"
