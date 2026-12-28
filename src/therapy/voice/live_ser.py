"""Forward live PCM while the reply worker independently claims the accepted recording.

`THERAPY_LIVE_SER_STREAM=0` turns this off and leaves SER to the stored recording.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Protocol

from therapy.observability import clock
from therapy.perception.ser_switch import emotion_enabled, stream_limit
from therapy.voice.stream_ingest import LiveTurnStream
from therapy.voice.stream_wire import PcmFrame, SpanMark, TurnEnded

# At 16 kHz these budgets allow eight seconds per slow reader, 32 seconds in total.
_TURN_BYTES = 256_000
_TOTAL_BYTES = 1_024_000
ENABLED_ENV = "THERAPY_LIVE_SER_STREAM"


class Hub(Protocol):
    def subscribe(
        self, callback: Callable[[LiveTurnStream], None]
    ) -> Callable[[], None]: ...


@dataclass
class _Budget:
    used: int = 0


class _Discard(Exception):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


async def _forward(
    stream: LiveTurnStream, path: str, generation: Callable[[str], str], budget: _Budget
) -> None:
    from therapy.perception.ser_client import shed_reason
    from therapy.perception.ser_wire import RATE, SerClient

    queue: asyncio.Queue[tuple[bytes, float] | TurnEnded] = asyncio.Queue(maxsize=512)
    held = 0
    if stream.rate != RATE:
        raise _Discard("not_accepted")

    async def receive() -> None:
        nonlocal held
        cursor = 0
        first_pcm: int | None = None
        last_pcm = 0
        async for event in stream.events(require_continuity=True):
            if isinstance(event, PcmFrame):
                size = len(event.pcm)
                if event.first_sample != cursor or not size or size % 2:
                    raise _Discard("not_accepted")
                if (
                    held + size > _TURN_BYTES
                    or budget.used + size > _TOTAL_BYTES
                    or queue.full()
                ):
                    raise _Discard("queue_full")
                if first_pcm is None:
                    first_pcm = cursor
                cursor += size // 2
                last_pcm = cursor
                held += size
                budget.used += size
                queue.put_nowait((event.pcm, clock.now()))
            elif isinstance(event, SpanMark):
                if event.kind == "cancelled":
                    raise _Discard("cancelled")
                if event.kind == "gap":
                    if event.first_sample != cursor or event.end_sample <= cursor:
                        raise _Discard("not_accepted")
                    cursor = event.end_sample
                elif event.kind == "trimmed" and first_pcm is not None:
                    if event.first_sample < last_pcm and event.end_sample > first_pcm:
                        raise _Discard("digest_mismatch")
            elif isinstance(event, TurnEnded):
                if event.status != "accepted":
                    raise _Discard("not_accepted")
                if (
                    event.first_sample is None
                    or event.end_sample is None
                    or first_pcm is None
                    or not event.first_sample
                    <= first_pcm
                    < last_pcm
                    <= event.end_sample
                    <= cursor
                ):
                    raise _Discard("digest_mismatch")
                await queue.put(event)
                return
        raise _Discard("not_accepted")

    async def send() -> None:
        nonlocal held
        key = (
            stream.account_id,
            stream.session_id,
            stream.turn_id,
            await asyncio.to_thread(generation, stream.account_id),
        )
        digest = hashlib.sha256()
        samples = seq = 0
        async with SerClient(path) as client:
            answer = await client.request("open", key, rate=stream.rate)
            if answer["state"] == "miss":  # Legacy batch-only interpreter.
                return
            if answer["state"] != "open":
                raise _Discard(shed_reason(answer))
            while True:
                event = await queue.get()
                if isinstance(event, TurnEnded):
                    if event.samples != samples or event.sha256 != digest.hexdigest():
                        raise _Discard("digest_mismatch")
                    reply = await client.request(
                        "accepted_end",
                        key,
                        rate=stream.rate,
                        samples=samples,
                        digest=event.sha256,
                    )
                    if reply["state"] != "accepted":
                        raise _Discard(shed_reason(reply))
                    return
                pcm, queued_at = event
                reply = await client.request(
                    "push_pcm", key, pcm=pcm, seq=seq, queued_at=queued_at
                )
                if reply["state"] != "pushed":
                    raise _Discard(shed_reason(reply))
                digest.update(pcm)
                samples += len(pcm) // 2
                seq += 1
                held -= len(pcm)
                budget.used -= len(pcm)

    sending = asyncio.create_task(send())
    receiving = asyncio.create_task(receive())
    try:
        done, _ = await asyncio.wait(
            (receiving, sending), return_when=asyncio.FIRST_COMPLETED
        )
        if receiving in done:
            await receiving
        await sending
    finally:
        for task in (sending, receiving):
            task.cancel()
        await asyncio.gather(sending, receiving, return_exceptions=True)
        budget.used -= held


def attach(
    hub: Hub, generation: Callable[[str], str]
) -> Callable[[], Awaitable[None]] | None:
    if os.environ.get(ENABLED_ENV, "1").strip().lower() in {"0", "false", "off", "no"}:
        return None
    path = os.environ.get("THERAPY_SER_SOCKET")
    if not path or not emotion_enabled(os.environ):
        return None

    from therapy.observability import telemetry

    slots = stream_limit(os.environ)
    tasks: set[asyncio.Task[None]] = set()
    budget = _Budget()

    async def watch(stream: LiveTurnStream) -> None:
        try:
            await _forward(stream, path, generation, budget)
        except _Discard as exc:
            reason = exc.reason
        except TimeoutError:
            reason = "deadline"
        except asyncio.CancelledError:
            reason = "cancelled"
        except Exception:
            reason = "sidecar_down"
        else:
            return
        telemetry.record_metric("therapy_ser_shed_total", 1, {"reason": reason})

    def on_turn(stream: LiveTurnStream) -> None:
        if len(tasks) >= slots:
            telemetry.record_metric("therapy_ser_shed_total", 1, {"reason": "capacity"})
            return
        task = asyncio.create_task(watch(stream))
        tasks.add(task)
        task.add_done_callback(tasks.discard)

    unsubscribe = hub.subscribe(on_turn)

    async def detach() -> None:
        unsubscribe()
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    return detach
