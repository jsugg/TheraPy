"""Lock-coordinated admission handoff into reply providers without holding locks over I/O."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable, Coroutine, Generator
from contextlib import AbstractContextManager, suppress
from typing import Any, cast

from therapy.database import same_thread_handoff_guard
from therapy.observability.model import WorkloadClass
from therapy.observability.telemetry import run_in_thread


class HandoffAwaitable[T]:
    """Drive a coroutine through synchronous payload acceptance before releasing a guard.

    Executes the coroutine synchronously up to its first suspension point (or
    immediate completion) while the SQLite BEGIN IMMEDIATE handoff guard is held,
    then invokes ``release()`` before awaiting any provider I/O.
    """

    def __init__(
        self,
        coro: Coroutine[Any, Any, T],
        release: Callable[[], None],
        release_and_wait: Callable[[], None] | None = None,
    ) -> None:
        self._coro = coro
        self._release = release
        self._release_and_wait = release_and_wait or release
        self._released = False

    def _release_once(self) -> None:
        if not self._released:
            self._released = True
            self._release()

    def __await__(self) -> Generator[Any, Any, T]:
        iterator = self._coro.__await__()
        try:
            with same_thread_handoff_guard(self._release_and_wait):
                yielded = iterator.send(None)
        except StopIteration as stop:
            self._release_once()
            return cast("T", stop.value)
        except BaseException:
            self._release_once()
            raise
        self._release_once()
        while True:
            try:
                received = yield yielded
            except GeneratorExit:
                iterator.close()
                raise
            except BaseException as exc:
                try:
                    yielded = iterator.throw(exc)
                except StopIteration as stop:
                    return cast("T", stop.value)
            else:
                try:
                    yielded = iterator.send(received)
                except StopIteration as stop:
                    return cast("T", stop.value)


async def run_with_handoff_guard[G, R](
    acquire_guard: Callable[[], AbstractContextManager[G]],
    invoke: Callable[[G], Coroutine[Any, Any, R]],
    *,
    run_worker: Callable[..., Coroutine[Any, Any, Any]] = run_in_thread,
) -> R:
    """Acquire an off-loop SQLite guard, hold it across ``invoke``'s sync entry, release before I/O.

    Cancellation before the worker starts in the executor returns immediately
    without waiting for queued executor work.
    """
    loop = asyncio.get_running_loop()
    admitted: asyncio.Future[G] = loop.create_future()
    started = threading.Event()
    cancelled = threading.Event()
    release_event = threading.Event()
    worker_released = threading.Event()
    released = False

    def release_guard() -> None:
        nonlocal released
        if not released:
            released = True
            release_event.set()

    def release_guard_and_wait() -> None:
        release_guard()
        worker_released.wait(5.0)

    def _set_result(value: G) -> None:
        if not admitted.done():
            admitted.set_result(value)

    def _set_exception(exc: BaseException) -> None:
        if not admitted.done():
            admitted.set_exception(exc)

    def _hold_handoff() -> None:
        entered = False
        try:
            if cancelled.is_set():
                return
            started.set()
            with acquire_guard() as value:
                if cancelled.is_set():
                    return
                entered = True
                loop.call_soon_threadsafe(_set_result, value)
                release_event.wait()
        except BaseException as exc:
            if not entered and not cancelled.is_set():
                loop.call_soon_threadsafe(_set_exception, exc)
            elif entered:
                raise
        finally:
            worker_released.set()

    worker_task = asyncio.ensure_future(
        run_worker(WorkloadClass.REALTIME, _hold_handoff)
    )

    def _consume_bg_error(task: asyncio.Future[Any]) -> None:
        if not task.cancelled():
            with suppress(BaseException):
                task.exception()

    worker_task.add_done_callback(_consume_bg_error)
    outer_cancelled = False
    try:
        guard_value = await admitted
        coro = invoke(guard_value)
        return await HandoffAwaitable(coro, release_guard, release_guard_and_wait)
    except asyncio.CancelledError:
        outer_cancelled = True
        raise
    finally:
        cancelled.set()
        release_guard()
        if not started.is_set():
            worker_task.cancel()
        elif not outer_cancelled:
            await asyncio.shield(worker_task)
        elif worker_released.is_set():
            with suppress(asyncio.CancelledError):
                await asyncio.shield(worker_task)


__all__ = ["HandoffAwaitable", "run_with_handoff_guard"]
