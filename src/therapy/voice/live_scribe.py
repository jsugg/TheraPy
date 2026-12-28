"""Scribe hears a live turn while it is spoken, so its words are ready at release.

The hook is `streaming_stt`'s: in the main process, each turn on the ingest hub
is streamed to Scribe in its 100 ms frames, committed at a pause every 18 to
22 s (`ScribeSession.hear`) and when the turn ends, and the whole committed
transcript is handed to the inference service under the turn and
the digest of exactly the audio Scribe heard. The worker's transcribe of the
stored turn asks the service for it and uses it only when the stored audio is
that audio (`StreamedTurns.recall_transcript`); otherwise it decodes as usual.

Nothing reaches Scribe until a frame is loud enough to hold speech, so a silent
turn never opens a connection. A turn cancelled mid-way, refused, or trimmed
to other audio than Scribe heard keeps nothing. A refused pooled credential
can be replaced during startup. Later failures leave the complete recording
for the worker to decode.

Enabled by the server STT setting or an extension resolver, unless
`THERAPY_LIVE_SCRIBE_STREAM=0` turns it off and leaves Scribe to the stored
recording. The inference service keeps the transcript for the worker.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import logging
import os
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Final, Protocol

import numpy as np

from therapy import extensions
from therapy.extensions import InferenceRouteUnavailable, STTRoute
from therapy.inference_routing import (
    resolve_stt,
    voice_account_id,
)
from therapy.observability.logging import emit_event
from therapy.perception.stt import TranscriptQuality
from therapy.speech import scribe
from therapy.voice.fence import DEFAULT_ACCOUNT_ID, own_session
from therapy.voice.stream_wire import (
    PcmFrame,
    SpanMark,
    StreamEvent,
    TurnAudioStream,
    TurnEnded,
)

RATE: Final = scribe.RATE
ENABLED_ENV: Final = "THERAPY_LIVE_SCRIBE_STREAM"
# Replay only startup audio, before any Scribe commit. Longer turns use the stored recording.
_RETRY_SAMPLES: Final = int(scribe.CONNECT_TIMEOUT_S * RATE)

type _LiveTranscript = tuple[str, int, int, str, str | None, TranscriptQuality, float | None]
type Remember = Callable[..., Awaitable[None]]


def _first_loud(pcm: bytes) -> int:
    samples = np.abs(np.frombuffer(pcm, dtype=np.int16).astype(np.int32))
    return int(np.flatnonzero(samples >= scribe.SILENT_PEAK_ABS)[0])


class LiveScribe:
    """One turn's frames to Scribe as they arrive; its transcript to `remember` on acceptance."""

    def __init__(
        self, stt: scribe.ScribeSTT, remember: Remember, *,
        account_id: str | None = None, route: STTRoute | None = None,
    ) -> None:
        self._stt = stt
        self._remember = remember
        self._account_id = account_id
        self._route = route

    @property
    def route_stamp(self) -> str | None:
        return self._route.route_stamp if self._route else None

    async def _check_route(self) -> None:
        if self._account_id is not None:
            await asyncio.to_thread(scribe.check_route_current, self._account_id, "live_stt", self._route, self._stt)

    async def run(self, stream: TurnAudioStream) -> None:
        if stream.rate != RATE:
            return
        try:
            await self._run(stream)
        except InferenceRouteUnavailable:
            return
        except scribe.ScribeError as failure:
            emit_event(
                "stt.provider_fallback",
                severity=logging.WARNING,
                component="voice",
                operation=self._stt.name,
                outcome="fallback",
                error_type=failure.reason,
                http_status=failure.status,
                turn_id=stream.turn_id,
            )

    async def _run(self, stream: TurnAudioStream) -> None:
        heard = await self._hear(stream)
        if heard is not None:
            await self._check_route()
            await self._remember(*heard)

    async def _hear(self, stream: TurnAudioStream) -> _LiveTranscript | None:
        held: list[bytes] = []
        events = stream.events()
        async for item in events:
            if isinstance(item, SpanMark) and item.kind == "cancelled" or isinstance(item, TurnEnded):
                return None
            if not isinstance(item, PcmFrame):
                continue
            held.append(item.pcm)
            if scribe.silent(item.pcm):
                continue
            first_loud = sum(len(pcm) for pcm in held[:-1]) // 2 + _first_loud(item.pcm)
            tried: set[str] = set()
            while True:
                try:
                    return await self._listen(events, held, first_loud)
                except (scribe.ScribeError, InferenceRouteUnavailable) as failure:
                    alternate = await asyncio.to_thread(
                        scribe.retry_route, self._account_id if held else None, "live_stt",
                        self._route, failure, tried,
                    )
                    if alternate is None:
                        raise
                    replacement = scribe.for_route(alternate, self._stt)
                    if replacement is None:
                        return None
                    self._route, self._stt = alternate, replacement
        return None

    async def _listen(
        self, events: AsyncIterator[StreamEvent], held: list[bytes], first_loud: int,
    ) -> _LiveTranscript | None:
        if not self._stt.available:
            raise InferenceRouteUnavailable("credential_unavailable")
        digest = hashlib.sha256()
        samples = 0
        if self._account_id is not None:
            await asyncio.to_thread(scribe.admit_route, self._account_id, "live_stt", self._route, self._stt)
        now = asyncio.get_running_loop().time
        checked_at = now()

        async def authorize_send(commit: bool) -> None:
            nonlocal checked_at
            if commit or now() - checked_at >= 0.25:
                checked_at = now()
                await self._check_route()

        async with self._stt.session(authorize_send=authorize_send) as session:
            for pcm in held:
                await session.hear(pcm)
                digest.update(pcm)
                samples += len(pcm) // 2
            async for event in events:
                if isinstance(event, PcmFrame):
                    samples += len(event.pcm) // 2
                    if held:
                        if self._route is not None and self._route.credential_pool and samples <= _RETRY_SAMPLES:
                            held.append(event.pcm)
                        else:
                            held.clear()
                    await session.hear(event.pcm)
                    digest.update(event.pcm)
                elif isinstance(event, SpanMark) and event.kind == "cancelled":
                    held.clear()
                    return None
                elif isinstance(event, TurnEnded):
                    held.clear()
                    if event.status != "accepted" or event.sha256 != digest.hexdigest():
                        return None
                    transcript = await session.finish()
                    return (
                        digest.hexdigest(), samples, first_loud,
                        transcript.text, transcript.language, transcript.quality,
                        transcript.language_probability,
                    )
        return None


async def _watch(stream: TurnAudioStream, default: scribe.ScribeSTT | None) -> None:
    from therapy.inference.client import InferenceUnavailable, inference_client

    session_id = getattr(stream, "session_id", None)
    account_id = getattr(stream, "account_id", DEFAULT_ACCOUNT_ID)
    if isinstance(session_id, str) and isinstance(account_id, str):
        own_session(session_id, account_id=account_id)
    if os.environ.get("THERAPY_TEST_MODE") == "1" and (default is None or default.uses_network):
        return
    try:
        owner = await asyncio.to_thread(voice_account_id, account_id)
        route = await asyncio.to_thread(resolve_stt, owner)
        stt = scribe.for_route(route, default)
    except InferenceRouteUnavailable:
        return
    if stt is None:
        return
    client = inference_client()

    async def remember(
        sha256: str,
        samples: int,
        first_loud: int,
        text: str,
        language: str | None,
        quality: TranscriptQuality,
        language_probability: float | None = None,
    ) -> None:
        await client.remember_transcript(
            stream.turn_id, sha256=sha256, samples=samples, first_loud=first_loud, text=text, language=language,
            quality=quality, language_probability=language_probability,
            route_stamp=live.route_stamp,
        )

    live = LiveScribe(stt, remember, account_id=owner, route=route)
    with contextlib.suppress(InferenceUnavailable):
        await live.run(stream)


class IngestHub(Protocol):
    def subscribe(self, callback: Callable[[TurnAudioStream], None]) -> Callable[[], None]: ...


class WatcherHandle:
    """Callable unsubscribe handle that also tracks and joins active watcher tasks."""

    def __init__(
        self,
        unsubscribe: Callable[[], None],
        watching: set[asyncio.Task[None]],
    ) -> None:
        self._unsubscribe = unsubscribe
        self._watching = watching
        self._unsubscribed = False

    def __call__(self) -> None:
        if not self._unsubscribed:
            self._unsubscribed = True
            self._unsubscribe()

    @property
    def active_count(self) -> int:
        return sum(1 for task in self._watching if not task.done())

    async def drain(self, timeout: float | None = None) -> bool:
        """Wait for currently active watcher tasks to finish without cancelling them."""
        tasks = tuple(task for task in self._watching if not task.done())
        if not tasks:
            return True
        pending = asyncio.gather(*tasks, return_exceptions=True)
        if timeout is None:
            await pending
            return self.active_count == 0
        try:
            await asyncio.wait_for(asyncio.shield(pending), timeout=timeout)
        except TimeoutError:
            return False
        return self.active_count == 0

    async def close(self, timeout: float | None = None) -> bool:
        """Stop subscribing to new turns and wait for in-flight watchers to settle."""
        self()
        return await self.drain(timeout=timeout)


def attach(hub: IngestHub, stt: scribe.ScribeSTT | None = None) -> WatcherHandle | None:
    """Stream every live turn on `hub` to Scribe; None when Scribe, the service or `ENABLED_ENV` is off."""
    if os.environ.get(ENABLED_ENV, "1").strip().lower() in {"0", "false", "off", "no"}:
        return None
    if not os.environ.get("THERAPY_INFERENCE_SOCKET"):
        return None
    if os.environ.get("THERAPY_TEST_MODE") == "1" and (stt is None or stt.uses_network):
        return None
    if stt is None and not any(policy.resolve_stt is not None for policy in extensions.worker_policies()):
        stt = scribe.configured()
        if stt is None:
            return None
    watching: set[asyncio.Task[None]] = set()

    def on_turn(stream: TurnAudioStream) -> None:
        task = asyncio.ensure_future(_watch(stream, stt))
        watching.add(task)
        task.add_done_callback(watching.discard)

    return WatcherHandle(hub.subscribe(on_turn), watching)
