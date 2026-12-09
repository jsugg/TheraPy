"""One loop for a voice scenario and the finalizers it leaves behind."""

import asyncio
from collections.abc import Coroutine, Generator
from contextlib import contextmanager
from contextvars import Context, copy_context


class ScenarioRunner:
    def __init__(self, runner: asyncio.Runner) -> None:
        self._runner = runner
    def run[T](
        self, coro: Coroutine[object, object, T], *, context: Context | None = None
    ) -> T:
        return self._runner.run(
            coro, context=copy_context() if context is None else context
        )


@contextmanager
def finalizing_runner(timeout: float) -> Generator[ScenarioRunner, None, None]:
    """Keep scenario results and their finalizer drain on the same live loop."""
    from therapy.integrations.pipecat import pipeline
    from therapy.memory import finalizer

    async def finish() -> None:
        registered = {
            task
            for tasks in finalizer._finalizers.values()  # pyright: ignore[reportPrivateUsage]
            for task in tasks.values()
        }
        current = asyncio.current_task()
        pending = {
            task
            for task in asyncio.all_tasks()
            if task is not current and task not in registered
        }
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        for task in pending:
            if not task.cancelled() and (error := task.exception()) is not None:
                asyncio.get_running_loop().call_exception_handler(
                    {
                        "message": "unhandled exception during scenario shutdown",
                        "exception": error,
                        "task": task,
                    }
                )
        await pipeline.drain_session_finalizers(timeout)

    with asyncio.Runner() as runner:
        try:
            yield ScenarioRunner(runner)
        finally:
            runner.run(finish(), context=copy_context())
