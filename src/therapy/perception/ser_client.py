"""Worker-local clients for concurrent claims on the shared SER sidecar."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Mapping
from typing import Any, cast

from therapy.memory.store import EmotionRecording
from therapy.observability.metrics import INSTRUMENT_INDEX
from therapy.perception.ser_adapter import (
    MAX_WAITING,
    AnalyserUnavailable,
    AnalysisShed,
)
from therapy.perception.ser_switch import stream_limit
from therapy.perception.ser_wire import SerClient

_Result = tuple[str, dict[str, object]]


def shed_reason(reply: Mapping[str, object]) -> str:
    reason = reply.get("reason")
    allowed = INSTRUMENT_INDEX["therapy_ser_shed_total"].attributes["reason"]
    return reason if isinstance(reason, str) and reason in allowed else "sidecar_down"


class SidecarAnalyser:
    def __init__(self, env: Mapping[str, str]) -> None:
        self.path = env.get("THERAPY_SER_SOCKET")
        try:
            self.max_threads = max(1, int(env.get("THERAPY_SER_MAX_THREADS", "2")))
        except ValueError:
            self.max_threads = 2
        self._lock = threading.Lock()
        # Live claims can overlap the host's one offline call and its bounded queue.
        try:
            self.max_concurrent_claims = stream_limit(env) + 1 + MAX_WAITING
        except ValueError:
            self.max_concurrent_claims = 1
        self._claims: dict[asyncio.Task[Any], asyncio.AbstractEventLoop] = {}
        self._closed = False

    @property
    def availability(self) -> str:
        return "ready" if self.path and not self._closed else "unavailable"

    def analyze(
        self, pcm16: bytes, sample_rate_hz: int, *, language: str | None = None
    ) -> dict[str, object]:
        raise AnalyserUnavailable("live analysis requires a claimed recording")

    def analyze_recording(
        self,
        account_id: str,
        recording: EmotionRecording,
        pcm: bytes,
        language: str | None,
    ) -> _Result:
        return asyncio.run(self._claim(account_id, recording, pcm, language))

    def cancel_recording(self, account_id: str, recording: EmotionRecording) -> bool:
        """Best-effort release of an unclaimed stream slot for an empty turn."""
        if not self.path or self._closed:
            return False
        try:
            return asyncio.run(self._cancel(account_id, recording))
        except Exception:
            return False

    async def _cancel(self, account_id: str, recording: EmotionRecording) -> bool:
        if not self.path:
            return False
        key = (
            account_id,
            recording.session_id,
            recording.client_turn_id,
            recording.generation,
        )
        async with (
            asyncio.timeout(2.0),
            SerClient(self.path, timeout_s=2.0) as client,
        ):
            reply = await client.request(
                "cancel",
                key,
                rate=recording.sample_rate,
                samples=recording.sample_count,
                digest=recording.sha256,
            )
            return reply.get("state") == "shed" and reply.get("reason") == "cancelled"

    async def _claim(
        self,
        account_id: str,
        recording: EmotionRecording,
        pcm: bytes,
        language: str | None,
    ) -> _Result:
        if not self.path:
            raise AnalyserUnavailable("no sidecar is configured")
        task = asyncio.current_task()
        assert task is not None
        with self._lock:
            if self._closed:
                raise AnalysisShed("cancelled")
            self._claims[task] = asyncio.get_running_loop()
        key = (
            account_id,
            recording.session_id,
            recording.client_turn_id,
            recording.generation,
        )
        path = "none"
        budget = 12 + 2 * recording.sample_count / recording.sample_rate
        try:
            async with (
                asyncio.timeout(budget),
                SerClient(self.path, timeout_s=budget) as client,
            ):
                async def claim() -> dict[str, object]:
                    return await client.request(
                        "claim", key, rate=recording.sample_rate, samples=recording.sample_count,
                        digest=recording.sha256, language=language,
                    )

                answer = await claim()
                path = "stream"
                if answer["state"] == "miss":
                    path = "offline"
                    answer = await client.request(
                        "fallback",
                        key,
                        pcm=pcm,
                        rate=recording.sample_rate,
                        language=language,
                    )
                    if answer.get("reason") == "stale_claim":
                        # Ingest may have opened the turn between claim and fallback admission.
                        retry = await claim()
                        if retry["state"] in ("pending", "result"):
                            path, answer = "stream", retry
                while answer["state"] == "pending":
                    await asyncio.sleep(0.02)
                    answer = await client.request("result", key)
                if answer["state"] == "result" and isinstance(
                    answer.get("record"), dict
                ):
                    return path, cast(dict[str, object], answer["record"])
                raise AnalysisShed(shed_reason(answer), path=path)
        except asyncio.CancelledError:
            raise AnalysisShed("cancelled", path=path) from None
        except TimeoutError:
            raise AnalysisShed("deadline", path=path) from None
        finally:
            with self._lock:
                self._claims.pop(task, None)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            for task, loop in self._claims.items():
                loop.call_soon_threadsafe(task.cancel)
