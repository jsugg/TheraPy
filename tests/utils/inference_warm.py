"""Waiting for a freshly started inference service, as its own callers do."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable

from therapy.inference.client import (
    InferenceClient,
    InferenceUnavailable,
    warm_timeout_s,
)

__all__ = ["started", "warm_hello"]


async def started(predicate: Callable[[], bool], message: str) -> None:
    """Return once `predicate` holds of a service still starting; `message` if never."""
    # Hang guard, times nothing: the product's own warm-up horizon.
    guard = time.monotonic() + warm_timeout_s()
    while not predicate():
        if time.monotonic() >= guard:
            raise AssertionError(message)
        await asyncio.sleep(0.01)


async def warm_hello(client: InferenceClient) -> dict[str, object]:
    """The first `hello` in which the service says it is warm; an unreachable or
    cold service is asked again, and a question once sent is waited on, as
    `InferenceClient.wait_warm` does (its answer is nobody else's)."""
    # Hang guard, times nothing: the product's own warm-up horizon.
    guard = time.monotonic() + warm_timeout_s()
    while True:
        try:
            hello = await client.hello(
                deadline_s=max(guard - time.monotonic(), 0.001)
            )
        except InferenceUnavailable:
            pass  # a service still starting is unreachable: ask again
        else:
            if hello["warm"] is True:
                return hello
        if time.monotonic() >= guard:
            raise AssertionError("service did not become warm")
        await asyncio.sleep(0.02)
