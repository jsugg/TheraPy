"""Bounded arbitration for committed display events."""

import asyncio
import uuid
from collections.abc import Awaitable, Callable

from therapy.memory.store import DisplayReservation, MemoryStore
from therapy.observability.model import WorkloadClass
from therapy.observability.telemetry import run_in_thread


async def reserve_display(
    store: MemoryStore, session_id: str, answer_id: int, generation: str | None = None, *,
    recover_head: Callable[[], Awaitable[None]] | None = None,
    http_receipts: bool = False,
) -> tuple[DisplayReservation, str]:
    """Wait for older display events to receive a receipt or reach their bound."""
    token = ("http:" if http_receipts else "") + uuid.uuid4().hex
    while True:
        if http_receipts:
            current = await run_in_thread(
                WorkloadClass.REALTIME, store.pending_http_display_token, session_id, answer_id, generation,
            )
            if current is not None:
                return "reserved", current
        state = await run_in_thread(
            WorkloadClass.REALTIME, store.reserve_answer_display, session_id, answer_id, token, generation,
        )
        if state != "wait":
            return state, token
        if recover_head is not None:
            await recover_head()
        await asyncio.sleep(0.05)
