"""A conversation worker's warm-up that writes through the capture its process opened.

Honoured only with `THERAPY_ENVIRONMENT=test` (`voice/workers/service.py`). A
test-mode conversation calls no model, so nothing else in a real worker reaches the
journal: this stands in for the first reply, through the service `start_capture`
installed, and writes nothing if the process installed none.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable

from therapy.observability.capture import capture_service
from therapy.observability.interactions import InteractionRequest
from therapy.observability.model import InteractionOperation, Provider

#: Longer than one durable journal write takes on a loaded host.
_WRITE_WITHIN_S = 30.0


async def _write_an_attempt() -> None:
    service = capture_service()
    if service is None:
        return
    await service.start_attempt(
        operation=InteractionOperation.REPLY,
        provider=Provider.OLLAMA,
        requested_model="worker-journal-fixture",
        request=InteractionRequest(system_instructions="", messages=()),
        provider_request={},
    )


def create_warmup() -> Callable[[int], dict[str, float]]:
    """Called on the worker's loop; the warm-up itself runs on a thread."""
    loop = asyncio.get_running_loop()

    def warm(index: int) -> dict[str, float]:
        del index
        asyncio.run_coroutine_threadsafe(_write_an_attempt(), loop).result(
            _WRITE_WITHIN_S
        )
        return {"journal_fixture": 0.0}

    return warm
