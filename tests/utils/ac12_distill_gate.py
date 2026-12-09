"""Hold one AC-12 Ollama completion open in the worker that issued it."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from collections.abc import Awaitable, Callable, Mapping
from contextvars import ContextVar
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    import httpx

    from therapy.observability.capture import AttemptHandle
    from therapy.observability.interactions import JsonValue

GATE_DIRECTORY = "ac12-distill-gate"
_HOLD_S = 300.0


class ProviderAttempt(NamedTuple):
    worker: str
    operation: str
    trace_id: str
    span_id: str
    user: str


class DistillGate:
    def __init__(self, directory: Path) -> None:
        self.directory = directory

    def arm(self, worker: str, first_turn: str) -> None:
        self.directory.mkdir(exist_ok=True)
        pending = self.directory / "arm.pending"
        pending.write_text(json.dumps([worker, first_turn]), encoding="utf-8")
        pending.replace(self.directory / "arm")

    def engaged(self, worker: str, trace_id: str, span_id: str) -> bool:
        try:
            identity = (self.directory / "engaged").read_text(encoding="utf-8")
        except FileNotFoundError:
            return False
        return identity == json.dumps([worker, trace_id, span_id])

    def release(self) -> None:
        (self.directory / "release").touch()

    def _claim(self, attempt: ProviderAttempt) -> bool:
        arm = self.directory / "arm"
        if attempt.operation != "distill" or not arm.is_file():
            return False
        worker, first_turn = json.loads(arm.read_text(encoding="utf-8"))
        if attempt.worker != worker or first_turn not in attempt.user:
            return False
        try:
            with (self.directory / "engaged").open("x", encoding="utf-8") as handle:
                handle.write(
                    json.dumps([attempt.worker, attempt.trace_id, attempt.span_id])
                )
        except FileExistsError:
            return False
        return True

    async def run[T](
        self,
        attempt: ProviderAttempt,
        send: Callable[[], Awaitable[T]],
        *,
        timeout_s: float,
    ) -> T:
        if not self._claim(attempt):
            return await send()

        released = self.directory / "release"
        timeout = asyncio.timeout(timeout_s)
        try:
            async with timeout:
                response = await send()
                while not released.is_file():
                    await asyncio.sleep(0.025)
        except TimeoutError as exc:
            if not timeout.expired():
                raise
            (self.directory / "expired").touch()
            raise TimeoutError("AC-12 distill gate expired before release") from exc
        return response


def install() -> None:
    """Install in the isolated server's voice worker processes."""
    if "--boot-id" not in sys.argv or "--socket" not in sys.argv:
        return

    from therapy.memory import summarizer
    from therapy.observability.logging import SERVICE_INSTANCE_ID

    complete = summarizer._complete_openai_style  # pyright: ignore[reportPrivateUsage]
    post = summarizer.post_ollama_completion
    current = ContextVar[ProviderAttempt | None]("ac12_distill_request", default=None)
    gate = DistillGate(Path(os.environ["THERAPY_DATA_DIR"]) / GATE_DIRECTORY)

    async def identified_completion(
        system: str,
        user: str,
        model: str,
        base_url: str,
        provider: str,
        handle: AttemptHandle | None,
        ollama_options: dict[str, JsonValue],
    ) -> str:
        attempt = handle.record if handle is not None else None
        if (
            provider != "ollama"
            or attempt is None
            or attempt.operation.value != "distill"
        ):
            return await complete(
                system, user, model, base_url, provider, handle, ollama_options
            )

        token = current.set(
            ProviderAttempt(
                SERVICE_INSTANCE_ID,
                attempt.operation.value,
                attempt.trace_id,
                attempt.span_id,
                user,
            )
        )
        try:
            return await complete(
                system, user, model, base_url, provider, handle, ollama_options
            )
        finally:
            current.reset(token)

    async def gated_post(
        client: httpx.AsyncClient, url: str, payload: Mapping[str, object]
    ) -> tuple[httpx.Response, bool]:
        attempt = current.get()
        if attempt is None:
            return await post(client, url, payload)
        return await gate.run(
            attempt, lambda: post(client, url, payload), timeout_s=_HOLD_S
        )

    summarizer._complete_openai_style = identified_completion  # pyright: ignore[reportPrivateUsage]
    summarizer.post_ollama_completion = gated_post
