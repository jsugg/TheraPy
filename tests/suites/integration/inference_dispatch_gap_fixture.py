"""Process fixture: the inference service, with one dispatched unit's start held.

Run as ``python -m tests.suites.integration.inference_dispatch_gap_fixture
--socket PATH``: the unchanged ``therapy.inference`` entry point, on a loop whose
task factory holds back the first unit the service hands the slot once the test
arms it (``gap-arm`` in the fixture release directory), before that unit takes
its first step, until the test lets it go (``gap-release``).

That is the window between the dispatcher giving a unit the slot and the unit
beginning: one loop pass in production, widened here so a cancel or a closed
connection lands in it on purpose rather than by chance. Nothing the service
does is replaced; only when the loop first runs that one task moves. The held
task writes ``gap:held`` to the fixture log as it is held, and ``gap:done`` once
the unit it carries has returned.
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import Coroutine
from pathlib import Path
from typing import Any

from tests.suites.integration.inference_synthesizer_fixture import record_marker

#: The coroutine `InferenceService._start_unit` runs each unit as, in a task.
_UNIT_COROUTINE = "InferenceService._run_unit"
#: Files the test creates in the release directory: arm the gate, then let go.
GAP_ARM = "gap-arm"
GAP_RELEASE = "gap-release"
#: Markers the held task writes to the fixture log.
GAP_HELD = "gap:held"
GAP_DONE = "gap:done"


class _UnitStartGate:
    """Hold the first unit task created once armed, until it is released."""

    def __init__(self, releases: Path) -> None:
        self._arm = releases / GAP_ARM
        self._release = releases / GAP_RELEASE
        self._spent = False

    def __call__[T](
        self,
        loop: asyncio.AbstractEventLoop,
        coro: Coroutine[Any, Any, T],
        /,
        **kwargs: Any,
    ) -> asyncio.Future[T]:
        if (
            not self._spent
            and getattr(coro, "__qualname__", None) == _UNIT_COROUTINE
            and self._arm.exists()
        ):
            self._spent = True
            return asyncio.Task(self._held(coro), loop=loop, **kwargs)
        return asyncio.Task(coro, loop=loop, **kwargs)

    async def _held[T](self, unit: Coroutine[Any, Any, T]) -> T:
        record_marker(GAP_HELD)
        while not self._release.exists():
            await asyncio.sleep(0.01)
        try:
            return await unit
        finally:
            record_marker(GAP_DONE)


class _GatedLoopPolicy(asyncio.DefaultEventLoopPolicy):
    """The default loop, with the unit-start gate as its task factory."""

    def __init__(self, gate: _UnitStartGate) -> None:
        super().__init__()
        self._gate = gate

    def new_event_loop(self) -> asyncio.AbstractEventLoop:
        loop = super().new_event_loop()
        loop.set_task_factory(self._gate)
        return loop


def main() -> int:
    """Run the inference service with its unit-start gate installed."""
    releases = Path(os.environ["THERAPY_INFERENCE_FIXTURE_RELEASE_DIR"])
    # The entry point calls `asyncio.run` itself, whose loop comes from the policy;
    # supported on every Python this project runs (<3.14).
    asyncio.set_event_loop_policy(  # pyright: ignore[reportDeprecated]
        _GatedLoopPolicy(_UnitStartGate(releases))
    )
    from therapy.inference.__main__ import main as serve

    return serve()


if __name__ == "__main__":
    raise SystemExit(main())
