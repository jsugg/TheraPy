"""The startup-owned lane for coherent offer reads, separate from REALTIME."""

import asyncio
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context

from therapy.observability.logging import emit_event
from therapy.voice.offer_timing import stamp_offer


class OfferSnapshotReader:
    """Run each offer's short read transaction to completion on its own lane."""

    def __init__(self) -> None:
        # Main arbitrates a single account; serialize its brief snapshots without competing for multiple cores.
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="offer-snapshot"
        )

    async def start(self) -> None:
        """Acknowledge actual thread entry before admitting offers."""

        def ready() -> None:
            emit_event(
                "voice.offer_snapshot_ready",
                component="voice",
                operation="startup",
                outcome="success",
            )

        await asyncio.get_running_loop().run_in_executor(self._executor, ready)

    async def close(self) -> None:
        """Join the reader without parking the event loop behind a running read."""
        await asyncio.to_thread(self._executor.shutdown, cancel_futures=True)

    async def read[R](self, snapshot: Callable[[], R]) -> R:
        """Submit one complete snapshot, keeping trace and queue boundaries."""

        def read_snapshot() -> R:
            stamp_offer("snapshot_entered")
            try:
                return snapshot()
            finally:
                stamp_offer("snapshot_exited")

        context = copy_context()
        stamp_offer("snapshot_submitted")
        return await asyncio.get_running_loop().run_in_executor(
            self._executor, context.run, read_snapshot
        )
