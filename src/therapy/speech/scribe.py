"""ElevenLabs Scribe realtime speech-to-text, an overlay on the local recogniser.

`THERAPY_STT` selects it (`local`, the default, or `elevenlabs`). Scribe only
ever hears a copy of the 16 kHz mono PCM16 the local pipeline keeps: the
stored turn, its archive and the emotion model read the same bytes as before.
A clip quieter than `SILENT_PEAK_ABS` never opens a connection.

Any failure (an HTTP refusal at the handshake, a server error message, a closed
socket, a timeout) rests Scribe for `COOLDOWN_S`, and the caller decodes with
the local recogniser instead. Too little audio activity in one clip falls back
the same way but does not rest Scribe. Selecting `elevenlabs` with no usable
API key refuses to start. The key is sent in the `xi-api-key` header and
nowhere else; failures carry only a status or a reason name.
"""

from __future__ import annotations

import asyncio
import base64
import hmac
import json
import math
import os
import time
from collections import OrderedDict
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping
from contextlib import (
    AbstractAsyncContextManager,
    AsyncExitStack,
    asynccontextmanager,
    suppress,
)
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Final, Protocol, cast
from urllib.parse import urlencode

import numpy as np

from therapy.extensions import (
    InferenceRouteUnavailable,
    SpeechProviderIdentity,
    SpeechSlot,
    STTRoute,
)
from therapy.inference_routing import (
    default_credential_ref,
    extension_manages_cooldowns,
    report_speech_status,
    require_credential,
    require_route_current,
    require_speech_admission,
)
from therapy.perception.stt import TranscriptQuality
from therapy.speech import providers

SCRIBE_URL: Final = "wss://api.elevenlabs.io/v1/speech-to-text/realtime"
SCRIBE_MODEL: Final = "scribe_v3_live"
COOLDOWN_S: Final = providers.ELEVENLABS_COOLDOWN_S
RATE: Final = 16_000
#: 100 ms of 16 kHz PCM16.
CHUNK_BYTES: Final = 3_200
#: As `pipeline._SILENT_CLIP_PEAK_ABS`: quieter than this holds no speech.
SILENT_PEAK_ABS: Final = 150
CONNECT_TIMEOUT_S: Final = 5.0
#: From the commit to the committed transcript.
RESULT_TIMEOUT_S: Final = 10.0
#: A failed session is not waited on to close.
_CLOSE_TIMEOUT_S: Final = 1.0

_DEFAULT_KEY_FILE: Final = "/run/secrets/elevenlabs-api-key"
#: Server messages that end a session (ElevenLabs realtime event reference).
_ERRORS: Final = frozenset({
    "error", "auth_error", "quota_exceeded", "transcriber_error", "input_error",
    "invalid_request", "commit_throttled", "unaccepted_terms", "rate_limited",
    "queue_overflow", "resource_exhausted", "session_time_limit_exceeded",
    "chunk_size_exceeded", "insufficient_audio_activity",
})
#: Said of one clip, not of the service.
_NOT_RESTING: Final = frozenset({"insufficient_audio_activity"})
_ISO_639_3: Final[Mapping[str, str]] = {
    "eng": "en", "spa": "es", "por": "pt", "deu": "de", "ger": "de", "fra": "fr",
    "fre": "fr", "ita": "it", "cat": "ca", "glg": "gl", "nld": "nl", "dut": "nl",
}


class ScribeError(Exception):
    """Scribe failed; `reason` is a status, a server message type or a class name."""

    def __init__(self, reason: str, status: int | None = None) -> None:
        super().__init__(f"scribe failed: {reason}")
        self.reason = reason
        self.status = status


@dataclass(frozen=True)
class ScribeTranscript:
    text: str
    #: `en`, `es`, `pt` (or another ISO 639-1 code), None when undetected.
    language: str | None
    quality: TranscriptQuality = "unknown"


def _transcript_quality(text: str, words: object) -> TranscriptQuality:
    if not text:
        return "empty"
    if not isinstance(words, list):
        return "unknown"
    scores: list[float] = []
    incomplete = False
    for word in cast(list[object], words):
        if not isinstance(word, dict):
            incomplete = True
            continue
        fields = cast(dict[str, object], word)
        if fields.get("type") in ("spacing", "audio_event"):
            continue
        score = fields.get("logprob")
        if isinstance(score, (int, float)) and not isinstance(score, bool) and math.isfinite(score) and score <= 0:
            scores.append(score)
        else:
            incomplete = True
    if any(score < -0.9 for score in scores):
        return "low"
    return "high" if scores and not incomplete else "unknown"


def silent(pcm: bytes) -> bool:
    samples = np.frombuffer(pcm, dtype=np.int16)
    return not samples.size or int(np.abs(samples.astype(np.int32)).max()) < SILENT_PEAK_ABS


def normalize_language(code: object) -> str | None:
    if not isinstance(code, str) or not code.strip():
        return None
    primary = code.strip().lower().replace("_", "-").split("-", 1)[0]
    if len(primary) == 2:
        return primary
    return _ISO_639_3.get(primary)


class _Socket(Protocol):
    async def send(self, message: str, /) -> None: ...

    async def recv(self) -> str | bytes: ...

    async def close(self) -> None: ...


type Connect = Callable[[str, dict[str, str]], AbstractAsyncContextManager[_Socket]]


def _websockets_connect(url: str, headers: dict[str, str]) -> AbstractAsyncContextManager[_Socket]:
    from websockets.asyncio.client import connect

    class NoRedirect(connect):
        def process_redirect(self, exc: Exception) -> Exception | str:
            return exc

    return NoRedirect(
        url, additional_headers=headers, open_timeout=None, close_timeout=_CLOSE_TIMEOUT_S,
        max_size=2**20, proxy=None,
    )


def _failure(exc: BaseException) -> ScribeError:
    from websockets.exceptions import ConnectionClosed, InvalidStatus

    if isinstance(exc, ScribeError):
        return exc
    if isinstance(exc, InvalidStatus):
        status = exc.response.status_code
        return ScribeError(f"HTTP {status}", status)
    if isinstance(exc, ConnectionClosed):
        return ScribeError("ws_closed")
    if isinstance(exc, TimeoutError):
        return ScribeError("timeout")
    return ScribeError(type(exc).__name__)


def _message(raw: str | bytes) -> dict[str, object]:
    try:
        message = cast(object, json.loads(raw))
    except ValueError:
        raise ScribeError("bad_message") from None
    if not isinstance(message, dict):
        raise ScribeError("bad_message")
    fields = cast(dict[str, object], message)
    kind = fields.get("message_type")
    if isinstance(kind, str) and kind in _ERRORS:
        raise ScribeError(kind, {"auth_error": 401, "quota_exceeded": 402, "rate_limited": 429}.get(kind))
    return fields


class ScribeSession:
    """One open Scribe stream: audio in, a committed transcript out on `commit`.

    The socket is read for as long as the session is open, so partial
    transcripts never back up and a server error ends the next send.
    """

    def __init__(
        self, socket: _Socket, result_timeout_s: float, *, language: str | None,
        authorize_send: Callable[[bool], Awaitable[None]] | None = None,
    ) -> None:
        self._socket = socket
        self._result_timeout_s = result_timeout_s
        self._authorize_send = authorize_send
        #: A forced language: Scribe then sends no `committed_transcript_with_timestamps`.
        self._language = language
        self._transcript: ScribeTranscript | None = None
        self._failure: ScribeError | None = None
        self._ended = asyncio.Event()
        self._reader = asyncio.create_task(self._read())

    async def _read(self) -> None:
        text: str | None = None
        try:
            while True:
                message = _message(await self._socket.recv())
                kind = message.get("message_type")
                if kind == "committed_transcript":
                    text = str(message.get("text") or "").strip()
                    if self._language is not None:
                        self._transcript = ScribeTranscript(
                            text, normalize_language(self._language), _transcript_quality(text, message.get("words")),
                        )
                        return
                elif kind == "committed_transcript_with_timestamps":
                    final = text if text is not None else str(message.get("text") or "").strip()
                    self._transcript = ScribeTranscript(
                        final,
                        normalize_language(message.get("language_code")),
                        _transcript_quality(final, message.get("words")),
                    )
                    return
        except Exception as exc:  # noqa: BLE001 - reported to the next send or result
            self._failure = _failure(exc)
        finally:
            self._ended.set()

    def _raise_failure(self) -> None:
        if self._failure is not None:
            raise self._failure

    async def close(self) -> None:
        self._reader.cancel()
        with suppress(asyncio.CancelledError):
            await self._reader

    async def send(self, pcm: bytes, *, commit: bool = False) -> None:
        self._raise_failure()
        if self._authorize_send is not None:
            await self._authorize_send(commit)
            self._raise_failure()
        async with asyncio.timeout(self._result_timeout_s):
            await self._socket.send(json.dumps({
                "message_type": "input_audio_chunk",
                "audio_base_64": base64.b64encode(pcm).decode("ascii"),
                "commit": commit,
                "sample_rate": RATE,
            }))

    async def result(self) -> ScribeTranscript:
        """The committed transcript, in the forced language or the one its timestamped copy names."""
        async with asyncio.timeout(self._result_timeout_s):
            await self._ended.wait()
        self._raise_failure()
        if self._transcript is None:
            raise ScribeError("ws_closed")
        return self._transcript


class ScribeSTT:
    """Scribe behind a 60 s circuit breaker; every failure raises `ScribeError`."""

    def __init__(
        self,
        api_key: str,
        *,
        model: str = SCRIBE_MODEL,
        url: str = SCRIBE_URL,
        connect: Connect = _websockets_connect,
        connect_timeout_s: float = CONNECT_TIMEOUT_S,
        result_timeout_s: float = RESULT_TIMEOUT_S,
        clock: Callable[[], float] = time.monotonic,
        zero_retention_params: Mapping[str, str | bool] | None = None,
        credential_ref: str | None = None,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._url = url
        self._connect = connect
        self._connect_timeout_s = connect_timeout_s
        self._result_timeout_s = result_timeout_s
        self._clock = clock
        self._zero_retention_params = dict(zero_retention_params or {})
        self._credential_ref = credential_ref
        self._resting_until = float("-inf")

    def __repr__(self) -> str:
        return f"ScribeSTT(model={self._model!r})"

    @property
    def name(self) -> str:
        return "elevenlabs"

    @property
    def model(self) -> str:
        return self._model

    def identity(self, slot: SpeechSlot, route: STTRoute | None) -> SpeechProviderIdentity:
        return SpeechProviderIdentity(
            slot, self._url, self._model, route.retention_policy if route else None,
            route.credential_ref if route else default_credential_ref("stt"),
            route.credential_generation if route else "",
            zero_retention_enforced=providers.disables_retention(self._zero_retention_params),
        )

    @property
    def available(self) -> bool:
        return self._clock() >= self._resting_until

    @property
    def uses_network(self) -> bool:
        return self._connect is _websockets_connect

    def with_route(self, route: STTRoute) -> ScribeSTT:
        if not route.api_key:
            raise InferenceRouteUnavailable("credential_unavailable")
        return ScribeSTT(
            route.api_key,
            model=route.model or SCRIBE_MODEL,
            url=self._url,
            connect=self._connect,
            zero_retention_params=route.zero_retention_params,
            credential_ref=route.credential_ref,
        )

    def trip(self) -> None:
        self._resting_until = self._clock() + COOLDOWN_S

    def _session_url(self, language: str | None) -> str:
        query: dict[str, str] = {
            **{key: str(value).lower() if isinstance(value, bool) else value
               for key, value in self._zero_retention_params.items()},
            "model_id": self._model,
            "audio_format": f"pcm_{RATE}",
            "commit_strategy": "manual",
        }
        if language:
            query["language_code"] = _language_code(language)
        else:
            query["include_language_detection"] = "true"
            query["include_timestamps"] = "true"
        return f"{self._url}?{urlencode(query)}"

    @asynccontextmanager
    async def session(
        self, language: str | None = None, *,
        authorize_send: Callable[[bool], Awaitable[None]] | None = None,
    ) -> AsyncGenerator[ScribeSession]:
        """A started session; raises `ScribeError` (and rests Scribe) on any failure."""
        failure: ScribeError | None = None
        try:
            async with AsyncExitStack() as stack:
                async with asyncio.timeout(self._connect_timeout_s):
                    socket = await stack.enter_async_context(
                        self._connect(self._session_url(language), {"xi-api-key": self._api_key})
                    )
                    started = _message(await socket.recv())
                if started.get("message_type") != "session_started":
                    raise ScribeError("no_session")
                session = ScribeSession(
                    socket, self._result_timeout_s, language=_language_code(language) if language else None,
                    authorize_send=authorize_send,
                )
                stack.push_async_callback(session.close)
                yield session
        except InferenceRouteUnavailable:
            raise
        except Exception as exc:  # noqa: BLE001 - every failure falls back
            failure = _failure(exc)
        if failure is not None:
            if failure.reason not in _NOT_RESTING and not (
                failure.status in (401, 402, 403, 429)
                and self._credential_ref is not None
                and extension_manages_cooldowns()
            ):
                self.trip()
            raise failure from None

    async def transcribe(
        self,
        pcm: bytes,
        language: str | None = None,
        *,
        authorize_send: Callable[[bool], Awaitable[None]] | None = None,
    ) -> ScribeTranscript:
        """A whole recording, sent in 100 ms chunks and committed on the last.

        A silent recording is heard as nothing without opening a connection.
        """
        if silent(pcm):
            return ScribeTranscript("", None, "empty")
        async with self.session(language, authorize_send=authorize_send) as session:
            chunks = [pcm[at : at + CHUNK_BYTES] for at in range(0, len(pcm), CHUNK_BYTES)]
            for index, chunk in enumerate(chunks):
                await session.send(chunk, commit=index == len(chunks) - 1)
            return await session.result()


def _language_code(language: str) -> str:
    return language.split("-", 1)[0].lower()


def _key_file(path: str, variable: str) -> str:
    try:
        key = Path(path).read_text(encoding="utf-8").strip()
    except OSError:
        raise ValueError(f"{variable} cannot be read") from None
    if not key:
        raise ValueError(f"{variable} is empty")
    return key


def _scribe_key(environ: Mapping[str, str]) -> str:
    for variable in ("THERAPY_ELEVENLABS_STT_API_KEY_FILE", "THERAPY_ELEVENLABS_API_KEY_FILE"):
        if path := environ.get(variable, "").strip():
            return _key_file(path, variable)
    if Path(_DEFAULT_KEY_FILE).is_file():
        return _key_file(_DEFAULT_KEY_FILE, _DEFAULT_KEY_FILE)
    key = environ.get("ELEVENLABS_API_KEY", "").strip()
    if not key:
        raise ValueError(
            "THERAPY_STT=elevenlabs needs THERAPY_ELEVENLABS_STT_API_KEY_FILE, "
            f"THERAPY_ELEVENLABS_API_KEY_FILE, {_DEFAULT_KEY_FILE} or ELEVENLABS_API_KEY"
        )
    return key


_BACKENDS: Final = ("local", "elevenlabs")


def stt_from_environment(environ: Mapping[str, str] | None = None) -> ScribeSTT | None:
    """Scribe when `THERAPY_STT=elevenlabs`, None for the local recogniser alone.

    Raises ValueError on a bad configuration.
    """
    environ = os.environ if environ is None else environ
    name = environ.get("THERAPY_STT", "").strip().lower() or "local"
    if name == "local":
        return None
    if name == "elevenlabs":
        return ScribeSTT(
            _scribe_key(environ),
            model=environ.get("THERAPY_ELEVENLABS_STT_MODEL", "").strip() or SCRIBE_MODEL,
            credential_ref=environ.get("THERAPY_ELEVENLABS_STT_CREDENTIAL_REF") or None,
        )
    raise ValueError(f"THERAPY_STT must be one of {', '.join(_BACKENDS)}, not {name!r}")


_configured: ScribeSTT | None = None
_resolved = False


def configured() -> ScribeSTT | None:
    """This process's Scribe, built once from the environment."""
    global _configured, _resolved
    if not _resolved:
        _configured = stt_from_environment()
        _resolved = True
    return _configured


_ROUTE_CACHE_SALT = os.urandom(32)
_routed_stt: OrderedDict[tuple[str, str, str, str, tuple[tuple[str, str | bool], ...]], ScribeSTT] = OrderedDict()
_routed_stt_lock = Lock()


def for_route(route: STTRoute | None, default: ScribeSTT | None = None) -> ScribeSTT | None:
    if route is None:
        try:
            return default if default is not None else configured()
        except ValueError as error:
            raise InferenceRouteUnavailable("credential_unavailable") from error
    if route.provider == "local":
        return None
    if not route.api_key:
        raise InferenceRouteUnavailable("credential_unavailable")
    model = route.model or SCRIBE_MODEL
    if default is not None and not default.uses_network:
        return default.with_route(route)
    if not route.credential_ref and not route.route_id:
        return ScribeSTT(
            route.api_key, model=model, zero_retention_params=route.zero_retention_params,
            credential_ref=route.credential_ref,
        )
    key_tag = (
        route.credential_generation
        or hmac.digest(_ROUTE_CACHE_SALT, route.api_key.encode("utf-8"), "sha256").hex()
    )
    key = (
        route.credential_ref or "", key_tag, route.route_id, model,
        tuple(sorted((route.zero_retention_params or {}).items())),
    )
    with _routed_stt_lock:
        stt = _routed_stt.pop(key, None)
        if stt is None:
            stt = ScribeSTT(
                route.api_key, model=model, zero_retention_params=route.zero_retention_params,
                credential_ref=route.credential_ref,
            )
        _routed_stt[key] = stt
        if len(_routed_stt) > 16:
            _routed_stt.popitem(last=False)
        return stt


def check_route_current(account_id: str, slot: SpeechSlot, route: STTRoute | None, stt: ScribeSTT) -> None:
    identity = stt.identity(slot, route)
    require_credential("stt", identity.credential_ref, identity.credential_generation)
    require_speech_admission(account_id, identity)
    require_route_current(account_id, slot, route.route_stamp if route is not None else "")


def admit_route(account_id: str, slot: SpeechSlot, route: STTRoute | None, stt: ScribeSTT) -> None:
    check_route_current(account_id, slot, route, stt)


def report_route_failure(route: STTRoute | None, failure: ScribeError) -> None:
    report_speech_status(
        "stt", route.credential_ref if route else default_credential_ref("stt"),
        route.credential_generation if route else "", failure.status,
    )
