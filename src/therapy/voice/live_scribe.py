"""Scribe hears a live turn while it is spoken, so its words are ready at release.

The hook is `streaming_stt`'s: in the main process, each turn on the ingest hub
is streamed to Scribe in its 100 ms frames, committed at a pause every 18 to
22 s (`ScribeSession.hear`) and when the turn ends, and the whole committed
transcript is handed to the inference service under the turn and
the digest of exactly the audio Scribe heard. The worker's transcribe of the
stored turn asks the service for it and uses it only when the stored audio is
that audio (`StreamedTurns.recall_transcript`); otherwise it decodes as usual.

Nothing reaches Scribe until 200 ms of consecutive frames have speech-level
audio. A cancelled, refused, or trimmed turn keeps nothing. A refused pooled
credential can be replaced during startup. Later failures leave the complete
recording for the worker to decode.

Enabled by the server STT setting or an extension resolver, unless
`THERAPY_LIVE_SCRIBE_STREAM=0` turns it off and leaves Scribe to the stored
recording. The inference service keeps the transcript for the worker.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import inspect
import logging
import os
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Final, Protocol
from uuid import uuid4

import numpy as np

from therapy import extensions
from therapy.extensions import InferenceRouteUnavailable, STTRoute, STTUsageDisposition
from therapy.inference.client import InferenceClient, InferenceUnavailable
from therapy.inference_routing import (
    resolve_stt,
    voice_account_id,
)
from therapy.observability.logging import emit_event
from therapy.perception.stt import TranscriptQuality
from therapy.speech import scribe
from therapy.voice.fence import DEFAULT_ACCOUNT_ID, own_session
from therapy.voice.stream_ingest import LiveRegistration, LiveTurnStream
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
_ONSET_NON_SILENT_FRAMES: Final = 2
_ONSET_SAMPLES: Final = _ONSET_NON_SILENT_FRAMES * RATE // 10
_REGISTRATION_REFRESH_S: Final = 30.0

type _LiveTranscript = tuple[str, int, int, str, str | None, TranscriptQuality, float | None]
type Remember = Callable[..., Awaitable[None]]


def _first_loud(pcm: bytes) -> int:
    samples = np.abs(np.frombuffer(pcm, dtype=np.int16).astype(np.int32))
    return int(np.flatnonzero(samples >= scribe.SILENT_PEAK_ABS)[0])


class LiveScribe:
    """One turn's frames to Scribe as they arrive; its transcript to `remember` on acceptance."""

    def __init__(
        self, stt: scribe.ScribeSTT, remember: Remember, *,
        account_id: str | None = None, route: STTRoute | None = None, client: InferenceClient | None = None,
    ) -> None:
        self._stt = stt
        self._remember = remember
        self._account_id = account_id
        self._route = route
        self._client = client

    @property
    def route_stamp(self) -> str | None:
        return self._route.route_stamp if self._route else None

    def _usage_account(self, stream: TurnAudioStream) -> str:
        if self._account_id is not None:
            return self._account_id
        account = getattr(stream, "account_id", DEFAULT_ACCOUNT_ID)
        return account if isinstance(account, str) and account else DEFAULT_ACCOUNT_ID

    @staticmethod
    def _usage_session(stream: TurnAudioStream) -> str | None:
        session = getattr(stream, "session_id", None)
        return session if isinstance(session, str) and session else None

    async def _check_route(self) -> None:
        if self._account_id is not None:
            await asyncio.to_thread(scribe.check_route_current, self._account_id, "live_stt", self._route, self._stt)

    async def run(self, stream: TurnAudioStream) -> None:
        if stream.rate != RATE:
            return
        try:
            await self._hear(stream)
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

    async def _hear(self, stream: TurnAudioStream) -> None:
        held: list[bytes] = []
        read_events: Callable[..., AsyncIterator[StreamEvent]] = stream.events
        parameters = inspect.signature(read_events).parameters
        events = (
            read_events(require_continuity=True)
            if "require_continuity" in parameters or any(p.kind == p.VAR_KEYWORD for p in parameters.values())
            else read_events()
        )
        first_loud = None
        samples = voiced_samples = 0
        async for item in events:
            if isinstance(item, TurnEnded) or isinstance(item, SpanMark) and item.kind in ("cancelled", "trimmed"):
                return
            if not isinstance(item, PcmFrame):
                continue
            pcm_samples = len(item.pcm) // 2
            held.append(item.pcm)
            if scribe.silent(item.pcm):
                voiced_samples = 0
            else:
                if first_loud is None:
                    first_loud = samples + _first_loud(item.pcm)
                voiced_samples += pcm_samples
            samples += pcm_samples
            if first_loud is not None and voiced_samples >= _ONSET_SAMPLES:
                await self._attempts(stream, events, held, first_loud)
                return

    @staticmethod
    def _audio_invalidated(stream: TurnAudioStream, registration: LiveRegistration | None) -> bool:
        if registration is not None and registration.invalidated:
            return True
        return isinstance(stream, LiveTurnStream) and not stream.live_audio_valid

    async def _abandon_registered(
        self, turn_id: str, registration: LiveRegistration | None, registered: list[str],
    ) -> None:
        if registration is None or self._client is None or not registered:
            return
        registration.ready.clear()
        attempts = tuple(registered)
        registered.clear()
        for aid in attempts:
            with contextlib.suppress(InferenceUnavailable):
                await self._client.abandon_transcript(turn_id, attempt_id=aid)
        registration.expecting = False

    async def _attempts(
        self, stream: TurnAudioStream, events: AsyncIterator[StreamEvent], held: list[bytes], first_loud: int,
    ) -> None:
        registration = None
        if self._client is not None and isinstance(stream, LiveTurnStream):
            registration = stream.begin_live_registration()
            if registration is None:
                return
        tried: set[str] = set()
        registered: list[str] = []
        remembered = False
        try:
            while not self._audio_invalidated(stream, registration):
                outcome = await self._publish_attempt(
                    stream, events, held, first_loud, registration, tried, registered,
                )
                if outcome == "retry":
                    continue
                remembered = outcome == "remembered"
                return
        finally:
            if not remembered:
                await self._abandon_registered(stream.turn_id, registration, registered)
            if registration is not None:
                registration.ready.set()

    async def _publish_attempt(
        self, stream: TurnAudioStream, events: AsyncIterator[StreamEvent], held: list[bytes], first_loud: int,
        registration: LiveRegistration | None, tried: set[str], registered: list[str],
    ) -> str:
        turn_id = stream.turn_id
        attempt_id = uuid4().hex
        remember_attempt_id = attempt_id if registration is not None else None
        remembered = False
        retrying = False
        finished = False
        attempt_holder: list[scribe.ScribeAttempt] = []
        disposition: STTUsageDisposition | None = None
        try:
            async with contextlib.AsyncExitStack() as resources:
                try:
                    heard, listen_disposition = await self._listen(
                        resources, stream, events, held, first_loud, registration, attempt_id, registered,
                        attempt_holder,
                    )
                    if heard is None:
                        disposition = listen_disposition
                        return "done"
                    finished = True
                    if self._audio_invalidated(stream, registration):
                        disposition = "discarded"
                        return "done"
                    await self._check_route()
                    if self._audio_invalidated(stream, registration):
                        disposition = "discarded"
                        return "done"
                    with contextlib.suppress(InferenceUnavailable):
                        if remember_attempt_id is None:
                            await self._remember(*heard)
                        else:
                            await self._remember(*heard, attempt_id=remember_attempt_id)
                        remembered = True
                        registered.clear()
                        if registration is not None:
                            registration.expecting = False
                    disposition = "delivered" if remembered else "discarded"
                    return "remembered" if remembered else "done"
                except (scribe.ScribeError, InferenceRouteUnavailable) as failure:
                    if self._audio_invalidated(stream, registration):
                        disposition = "discarded" if finished else "cancelled"
                        return "done"
                    if registration is not None:
                        registration.ready.clear()
                    disposition = (
                        "discarded" if finished
                        else ("cancelled" if isinstance(failure, InferenceRouteUnavailable) else "unknown_billability")
                    )
                    alternate = await asyncio.to_thread(
                        scribe.retry_route, self._account_id if held else None, "live_stt",
                        self._route, failure, tried,
                    )
                    if alternate is None:
                        raise
                    if self._audio_invalidated(stream, registration):
                        disposition = "discarded" if finished else "cancelled"
                        return "done"
                    replacement = scribe.for_route(alternate, self._stt)
                    if replacement is None:
                        return "done"
                    self._route, self._stt = alternate, replacement
                    retrying = True
                    disposition = "retried"
                    return "retry"
                finally:
                    if not remembered and not retrying:
                        await self._abandon_registered(turn_id, registration, registered)
        except asyncio.CancelledError:
            if attempt_holder:
                scribe.enqueue_attempt_usage(
                    attempt_holder.pop(),
                    account_id=self._usage_account(stream),
                    slot="live_stt",
                    disposition=disposition or "cancelled",
                    turn_id=turn_id,
                    session_id=self._usage_session(stream),
                    redecode=False,
                )
            raise
        finally:
            if attempt_holder:
                attempt = attempt_holder.pop()
                final_disposition = disposition or "unknown_billability"
                if retrying:
                    scribe.enqueue_attempt_usage(
                        attempt,
                        account_id=self._usage_account(stream),
                        slot="live_stt",
                        disposition=final_disposition,
                        turn_id=turn_id,
                        session_id=self._usage_session(stream),
                        redecode=False,
                    )
                else:
                    await scribe.report_attempt_usage(
                        attempt,
                        account_id=self._usage_account(stream),
                        slot="live_stt",
                        disposition=final_disposition,
                        turn_id=turn_id,
                        session_id=self._usage_session(stream),
                        redecode=False,
                    )

    async def _expect_transcript(
        self, turn_id: str, stream: TurnAudioStream, registration: LiveRegistration, attempt_id: str,
        registered: list[str],
    ) -> bool:
        if self._client is None or self._audio_invalidated(stream, registration):
            return False
        registration.ready.clear()
        registration.expecting = True
        if attempt_id not in registered:
            registered.append(attempt_id)
        try:
            accepted = await self._client.expect_transcript(turn_id, attempt_id=attempt_id, route_stamp=self.route_stamp)
        except InferenceUnavailable:
            return False
        if not accepted:
            registered.clear()
            registration.expecting = False
            return False
        registered[:] = [attempt_id]
        if self._audio_invalidated(stream, registration):
            return False
        registration.ready.set()
        return True

    async def _listen(
        self, resources: contextlib.AsyncExitStack, stream: TurnAudioStream, events: AsyncIterator[StreamEvent],
        held: list[bytes], first_loud: int, registration: LiveRegistration | None,
        attempt_id: str, registered: list[str],
        attempt_holder: list[scribe.ScribeAttempt],
    ) -> tuple[_LiveTranscript | None, STTUsageDisposition]:
        turn_id = stream.turn_id
        if not self._stt.available:
            raise InferenceRouteUnavailable("credential_unavailable")
        digest = hashlib.sha256()
        samples = 0
        if self._account_id is not None:
            await asyncio.to_thread(scribe.admit_route, self._account_id, "live_stt", self._route, self._stt)
        if self._audio_invalidated(stream, registration):
            held.clear()
            return None, "cancelled"

        async def authorize_send(_commit: bool) -> None:
            if self._audio_invalidated(stream, registration):
                raise InferenceRouteUnavailable("not_admitted")
            await self._check_route()
            if self._audio_invalidated(stream, registration):
                raise InferenceRouteUnavailable("not_admitted")

        now = asyncio.get_running_loop().time
        refresh_at = float("inf")
        session = await resources.enter_async_context(
            self._stt.session(
                authorize_send=authorize_send,
                attempt_id=attempt_id,
                route=self._route,
                on_attempt=attempt_holder.append,
            )
        )
        if self._audio_invalidated(stream, registration):
            held.clear()
            return None, "cancelled"
        for pcm in tuple(held):
            if self._audio_invalidated(stream, registration):
                held.clear()
                return None, "cancelled"
            await session.hear(pcm)
            digest.update(pcm)
            samples += len(pcm) // 2
        if registration is not None:
            if not await self._expect_transcript(turn_id, stream, registration, attempt_id, registered):
                return None, "cancelled"
            refresh_at = now() + _REGISTRATION_REFRESH_S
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
                if registration is not None and now() >= refresh_at:
                    if not await self._expect_transcript(turn_id, stream, registration, attempt_id, registered):
                        return None, "cancelled"
                    refresh_at = now() + _REGISTRATION_REFRESH_S
            elif isinstance(event, SpanMark) and event.kind in ("cancelled", "trimmed"):
                held.clear()
                return None, "cancelled"
            elif isinstance(event, TurnEnded):
                held.clear()
                if event.status != "accepted":
                    return None, "cancelled"
                if event.sha256 != digest.hexdigest():
                    return None, "discarded"
                transcript = await session.finish()
                return (
                    digest.hexdigest(), samples, first_loud,
                    transcript.text, transcript.language, transcript.quality,
                    transcript.language_probability,
                ), "delivered"
        return None, "cancelled"


async def _watch(stream: TurnAudioStream, default: scribe.ScribeSTT | None) -> None:
    from therapy.inference.client import inference_client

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
    try:
        client = inference_client()
    except InferenceUnavailable:
        return

    async def remember(
        sha256: str,
        samples: int,
        first_loud: int,
        text: str,
        language: str | None,
        quality: TranscriptQuality,
        language_probability: float | None = None,
        *, attempt_id: str | None = None,
    ) -> None:
        await client.remember_transcript(
            stream.turn_id, sha256=sha256, samples=samples, first_loud=first_loud, text=text, language=language,
            quality=quality, language_probability=language_probability,
            route_stamp=live.route_stamp,
            **({"attempt_id": attempt_id} if attempt_id is not None else {}),
        )

    live = LiveScribe(stt, remember, account_id=owner, route=route, client=client)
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
