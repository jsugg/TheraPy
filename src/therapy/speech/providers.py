"""Speech providers behind one adapter: local Kokoro by default, or ElevenLabs.

`THERAPY_TTS` selects the provider (`kokoro`, the default, or `elevenlabs`).
Every provider returns 24 kHz mono 16-bit signed little-endian PCM, so the live
voice consumes any of them the same way.

ElevenLabs is an overlay on Kokoro, never a replacement: the live voice keeps
Kokoro loaded and speaks a sentence through it whenever ElevenLabs fails before
any audio arrived. A failed provider then rests for `ELEVENLABS_COOLDOWN_S` so
every later sentence goes straight to Kokoro instead of waiting on the same
failure. Selecting `elevenlabs` with no usable API key refuses to start.

The API key is sent in the `xi-api-key` header and nowhere else: failures carry
only an HTTP status or an exception class name, and are raised outside the
`except` block so no httpx request (and its headers) hangs off them.
"""

from __future__ import annotations

import asyncio
import math
import os
import re
import time
import unicodedata
from collections.abc import AsyncGenerator, Awaitable, Callable, Generator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal, Protocol

import httpx
import numpy as np
from numpy.typing import NDArray

from therapy.dialogue.llm_transport import denial_from_response
from therapy.dialogue.persona import persona_for, persona_read_ids
from therapy.extensions import (
    InferenceRouteUnavailable,
    SpeechProviderIdentity,
    TTSRoute,
)
from therapy.inference_routing import (
    extension_manages_cooldowns,
    report_provider_status,
    require_credential,
    resolve_tts,
)
from therapy.speech import tts

if TYPE_CHECKING:
    import ssl

PCM_SAMPLE_RATE: Final = tts.KOKORO_SAMPLE_RATE

ELEVENLABS_URL: Final = "https://api.elevenlabs.io"
ELEVENLABS_MODEL: Final = "eleven_flash_v2_5"
#: Premade voices: Sarah (soft, calm) for Luna and Adam (deep, steady) for Nico.
ELEVENLABS_VOICES: Final[Mapping[str, str]] = {
    "luna": "EXAVITQu4vr4xnSDxMaL",
    "nico": "pNInz6obpgDQGcFmaJgB",
}
ELEVENLABS_COOLDOWN_S: Final = 60.0
_ELEVENLABS_TIMEOUT: Final = httpx.Timeout(20.0, connect=5.0)
#: Models that refuse `language_code`; the rest are told the turn's language.
_NO_LANGUAGE_CODE: Final = frozenset(
    {"eleven_multilingual_v2", "eleven_multilingual_v1", "eleven_monolingual_v1"}
)
_VOICE_SETTINGS: Final = {
    "stability": 0.5,
    "similarity_boost": 0.75,
    "style": 0.0,
    "use_speaker_boost": True,
}
_SSML_MULTI_TAG_NAMES: Final = (
    r"(?:break|phoneme|speak|prosody|emphasis|say-as|sub|audio|voice|lang|mark|"
    r"lexicon|metadata|desc|token|lookup)"
)
_SSML_SINGLE_TAG_NAMES: Final = r"(?:p|s|w)"
SSML_SINGLE_TAGS: Final = frozenset({"p", "s", "w"})
_SSML_ATTR: Final = r"""\s+[A-Za-z_:][\w:.-]*\s*=\s*(?:"[^"]*"|'[^']*'|[^\s"'<>]+)"""
_SSML_ANY_TAG: Final = re.compile(
    rf"</\s*(?P<close>{_SSML_MULTI_TAG_NAMES}|{_SSML_SINGLE_TAG_NAMES})\s*>"
    rf"|<(?P<open>{_SSML_MULTI_TAG_NAMES}|{_SSML_SINGLE_TAG_NAMES})"
    rf"(?P<attrs>(?:{_SSML_ATTR})*)\s*(?P<self>/)?>",
    re.IGNORECASE | re.ASCII,
)
_ANGLE_OPEN_TAG: Final = re.compile(r"(?<!\w)<([^\W\d_][\w'-]+)\s*/?>")
_ANGLE_CLOSE_TAG: Final = re.compile(r"</([^\W\d_][\w'-]+)\s*>")
_URL_TOKEN: Final = re.compile(r"https?://[^\s<>\"']+")
_FULLWIDTH: Final = str.maketrans({"＜": "<", "＞": ">"})
_SPACE_BEFORE_CLOSING: Final = re.compile(r"\s+([.,!?;:…»”’])")
_SPACE_AFTER_OPENING: Final = re.compile(r"([¿¡«“‘])\s+")


class SpeechProviderError(Exception):
    """An external provider failed; `reason` is a status or class, never a secret."""

    def __init__(self, provider: str, reason: str, status: int | None = None) -> None:
        super().__init__(f"{provider} speech failed: {reason}")
        self.provider = provider
        self.reason = reason
        self.status = status


class SpeechProvider(Protocol):
    """Text in, 24 kHz mono int16 little-endian PCM out.

    `language` is the voice's language code (`en-us`, `es`, `pt-br`, or a bare
    `en`/`es`/`pt`); each provider reads what it needs from it.
    """

    @property
    def name(self) -> str: ...

    @property
    def sample_rate(self) -> int: ...

    @property
    def available(self) -> bool:
        """Whether a request is worth making now (False while resting)."""
        ...

    def voice_for(self, language: str, persona: str | None = None) -> str: ...

    def synthesize(self, text: str, *, voice: str, language: str, speed: float = 1.0) -> bytes: ...

    def synthesize_stream(
        self, text: str, *, voice: str, language: str, speed: float = 1.0
    ) -> AsyncGenerator[bytes, None]: ...

    async def aclose(self) -> None: ...


def _primary_language(language: str) -> str:
    return language.split("-", 1)[0].strip().lower()


def _trim_url_suffix(raw: str) -> tuple[str, str]:
    """Keep balanced parentheses/brackets inside URLs while detaching trailing prose punctuation."""
    end = len(raw)
    pairs = {")": "(", "]": "[", "}": "{"}
    while end > 0:
        ch = raw[end - 1]
        if ch in ".,!?;:…»”’":
            end -= 1
            continue
        if ch in pairs:
            opener = pairs[ch]
            if raw[:end].count(ch) > raw[:end].count(opener):
                end -= 1
                continue
        break
    return raw[:end], raw[end:]


def parse_ssml_tag(tag: str) -> tuple[Literal["open", "self", "close"], str, bool] | None:
    """Classify one closed `<...>` token as an SSML open, self-closing, or close tag."""
    match = _SSML_ANY_TAG.fullmatch(tag.translate(_FULLWIDTH))
    if match is None:
        return None
    if (close_name := match.group("close")) is not None:
        return ("close", close_name.lower(), False)
    open_name = match.group("open")
    assert open_name is not None
    has_attrs = bool(match.group("attrs"))
    kind: Literal["open", "self"] = "self" if match.group("self") is not None else "open"
    return (kind, open_name.lower(), has_attrs)


def strip_ssml(text: str) -> str:
    """Single-pass stack-based SSML stripper.

    Multi-letter SSML tags, attributed/self-closing single-letter tags, and
    closing tags are always stripped. Bare single-letter openers (`<s>`, `<p>`,
    `<w>`) are stripped only when matched on the stack by their closing tag,
    preserving inline comparisons like `If x <s>z.` and
    `If x <s>z, <s xml:lang="en-US">pause</s>.`.
    """
    folded = text.translate(_FULLWIDTH)
    remove: list[tuple[int, int]] = []
    stack: list[tuple[str, tuple[int, int] | None]] = []
    for match in _SSML_ANY_TAG.finditer(folded):
        if (close_name := match.group("close")) is not None:
            tag = close_name.lower()
            remove.append(match.span())
            for idx in range(len(stack) - 1, -1, -1):
                if stack[idx][0] == tag:
                    _, deferred_span = stack.pop(idx)
                    if deferred_span is not None:
                        remove.append(deferred_span)
                    break
            continue
        open_name = match.group("open")
        assert open_name is not None
        tag = open_name.lower()
        has_attrs = bool(match.group("attrs"))
        is_self = match.group("self") is not None
        if tag in SSML_SINGLE_TAGS and not has_attrs and not is_self:
            stack.append((tag, match.span()))
        else:
            remove.append(match.span())
            if not is_self:
                stack.append((tag, None))
    if not remove:
        return text
    remove.sort()
    parts: list[str] = []
    cursor = 0
    for start, end in remove:
        parts.append(text[cursor:start])
        parts.append(" ")
        cursor = end
    parts.append(text[cursor:])
    return "".join(parts)


def strip_angle_markup(text: str, *, after_word: bool = False) -> str:
    """Strip SSML tags and standalone angle-bracket directives while keeping comparisons like x<y>z."""
    folded = text.translate(_FULLWIDTH)
    stripped = strip_ssml(folded)
    if not after_word:
        stripped = _ANGLE_OPEN_TAG.sub(lambda match: f" {match.group(1)} ", stripped)
    stripped = _ANGLE_CLOSE_TAG.sub(lambda match: f" {match.group(1)} ", stripped)
    return text if stripped == folded else stripped


def clean_neutralized_spacing(text: str) -> str:
    """Collapse whitespace left by stripped markup and tighten space around punctuation."""
    collapsed = " ".join(text.split())
    return _SPACE_AFTER_OPENING.sub(r"\1", _SPACE_BEFORE_CLOSING.sub(r"\1", collapsed))


def neutralize_markup(text: str) -> str:
    """Remove speech markup (SSML tags, bracketed/parenthesized directives), keeping its words.

    Live probes on eleven_v4_turbo (2026-12-16) showed that both ASCII `(...)`
    and fullwidth `（...）` execute as stage directives (e.g. `(whispering)`),
    so all Unicode Ps/Pe opening and closing brackets outside URLs are neutralized.
    """
    urls: list[str] = []

    def _stash_url(match: re.Match[str]) -> str:
        core, tail = _trim_url_suffix(match.group(0))
        if not core:
            return match.group(0)
        token = f"\ue000{len(urls)}\ue001"
        urls.append(core)
        return token + tail

    protected = _URL_TOKEN.sub(_stash_url, text)
    folded = protected.translate(_FULLWIDTH)
    stripped = strip_ssml(folded)
    stripped = _ANGLE_OPEN_TAG.sub(lambda match: f" {match.group(1)} ", stripped)
    stripped = _ANGLE_CLOSE_TAG.sub(lambda match: f" {match.group(1)} ", stripped)
    stripped = "".join(
        " " if unicodedata.category(char) in ("Ps", "Pe") else char
        for char in stripped
    )
    if stripped == folded:
        return text
    collapsed = " ".join(stripped.split())
    cleaned = _SPACE_AFTER_OPENING.sub(r"\1", _SPACE_BEFORE_CLOSING.sub(r"\1", collapsed))
    for idx, url in enumerate(urls):
        cleaned = cleaned.replace(f"\ue000{idx}\ue001", url)
    return cleaned


def elevenlabs_model_supports_speed(model: str) -> bool:
    """False for models that accept `speed` but speak at their natural pace."""
    return not model.startswith(("eleven_v3", "eleven_v4"))


def resolve_elevenlabs_voice(
    voices: Mapping[str, str], language: str, persona: str | None = None,
) -> str:
    """The persona's voice for this language, else its voice for every one."""
    resolved = persona_for(persona).id
    ids = persona_read_ids(resolved)
    for suffix in (f"_{_primary_language(language)}", ""):
        for read_id in ids:
            if voice := voices.get(f"{read_id}{suffix}"):
                return voice
    return ELEVENLABS_VOICES[resolved]


def resolved_elevenlabs_voices(voices: Mapping[str, str]) -> frozenset[str]:
    """Every voice `resolve_elevenlabs_voice` can pick from these voices."""
    return frozenset(
        resolve_elevenlabs_voice(voices, language, persona)
        for persona in ELEVENLABS_VOICES
        for language in tts.VOICE_BY_LANGUAGE
    )


class _BatchSynthesizer(Protocol):
    def bind(self, voice: str, /) -> object: ...

    def prepare(
        self, voice: object, text: str, language: str, /, *, speed: float = 1.0,
    ) -> list[object]: ...

    def synthesize(self, batch: object, /) -> tuple[NDArray[np.float32], int]: ...


def _load_kokoro() -> _BatchSynthesizer:
    from therapy.integrations.pipecat.pipeline import load_tts_synthesizer

    return load_tts_synthesizer()


class KokoroProvider:
    """The local Kokoro voices, loaded on first synthesis."""

    def __init__(self, load: Callable[[], _BatchSynthesizer] = _load_kokoro) -> None:
        self._load = load
        self._synthesizer: _BatchSynthesizer | None = None

    @property
    def name(self) -> str:
        return "kokoro"

    @property
    def sample_rate(self) -> int:
        return PCM_SAMPLE_RATE

    @property
    def available(self) -> bool:
        return True

    def voice_for(self, language: str, persona: str | None = None) -> str:
        return tts.voice_for(_primary_language(language), persona)

    def _batches(self, text: str, voice: str, language: str, speed: float) -> list[object]:
        if self._synthesizer is None:
            self._synthesizer = self._load()
        bound = self._synthesizer.bind(voice)
        if speed == 1.0:
            return self._synthesizer.prepare(bound, text, language)
        return self._synthesizer.prepare(bound, text, language, speed=speed)

    def _pcm(self, batch: object) -> bytes:
        assert self._synthesizer is not None
        samples, rate = self._synthesizer.synthesize(batch)
        if rate != PCM_SAMPLE_RATE:
            raise ValueError(f"Kokoro produced {rate} Hz audio")
        return (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2").tobytes()

    def synthesize(self, text: str, *, voice: str, language: str, speed: float = 1.0) -> bytes:
        return b"".join(
            self._pcm(batch) for batch in self._batches(text, voice, language, speed)
        )

    async def synthesize_stream(
        self, text: str, *, voice: str, language: str, speed: float = 1.0
    ) -> AsyncGenerator[bytes, None]:
        batches = await asyncio.to_thread(self._batches, text, voice, language, speed)
        for batch in batches:
            yield await asyncio.to_thread(self._pcm, batch)

    async def aclose(self) -> None:
        return None


class _WholeSamples:
    """Re-chunk a byte stream so every chunk holds whole int16 samples."""

    def __init__(self) -> None:
        self._carry = b""

    def feed(self, chunk: bytes) -> bytes:
        data = self._carry + chunk
        whole = len(data) - len(data) % 2
        self._carry = data[whole:]
        return data[:whole]


_tts_before_request: ContextVar[Callable[[], Awaitable[None]] | None] = ContextVar(
    "tts_before_request", default=None,
)


@contextmanager
def elevenlabs_before_request(
    hook: Callable[[], Awaitable[None]] | None,
) -> Generator[None]:
    token = _tts_before_request.set(hook)
    try:
        yield
    finally:
        _tts_before_request.reset(token)


async def _run_tts_before_request(_request: httpx.Request) -> None:
    if (hook := _tts_before_request.get()) is not None:
        await hook()


_tts_usage: ContextVar[Callable[[int, float | None, str | None], None] | None] = ContextVar(
    "tts_usage", default=None,
)


@contextmanager
def elevenlabs_usage(
    record: Callable[[int, float | None, str | None], None] | None,
) -> Generator[None]:
    """Call `record(characters, cost_units, request_id)` once per accepted request."""
    token = _tts_usage.set(record)
    try:
        yield
    finally:
        _tts_usage.reset(token)


def _cost_units(response: httpx.Response) -> float | None:
    try:
        cost = float(response.headers.get("character-cost", ""))
    except ValueError:
        return None
    return cost if math.isfinite(cost) and cost >= 0 else None


class ElevenLabsProvider:
    """ElevenLabs streaming text-to-speech as raw 24 kHz PCM."""

    def __init__(
        self,
        api_key: str,
        *,
        model: str = ELEVENLABS_MODEL,
        voices: Mapping[str, str] = ELEVENLABS_VOICES,
        base_url: str = ELEVENLABS_URL,
        transport: httpx.AsyncBaseTransport | None = None,
        sync_transport: httpx.BaseTransport | None = None,
        credential_ref: str | None = None,
        credential_generation: str = "",
        zero_retention_params: Mapping[str, str | bool] | None = None,
        voice_settings: Mapping[str, Mapping[str, float]] | None = None,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._voices = dict(voices)
        self._base_url = base_url
        self._transport = transport
        self._sync_transport = sync_transport
        self._client: httpx.AsyncClient | None = None
        self._resting_until = 0.0
        self._credential_ref = credential_ref
        self._credential_generation = credential_generation
        self._zero_retention_params = dict(zero_retention_params or {})
        self._voice_settings = voice_settings or {}

    def __repr__(self) -> str:
        return f"ElevenLabsProvider(model={self._model!r})"

    @property
    def name(self) -> str:
        return "elevenlabs"

    @property
    def model(self) -> str:
        return self._model

    def identity(self, route: TTSRoute | None, voice: str) -> SpeechProviderIdentity:
        return SpeechProviderIdentity(
            "tts", f"{self._base_url.rstrip('/')}/v1/text-to-speech/{voice}/stream", self._model,
            route.retention_policy if route else None, self._credential_ref, self._credential_generation,
            zero_retention_enforced=disables_retention(self._zero_retention_params),
        )

    @property
    def sample_rate(self) -> int:
        return PCM_SAMPLE_RATE

    @property
    def available(self) -> bool:
        return time.monotonic() >= self._resting_until

    def voice_for(self, language: str, persona: str | None = None) -> str:
        return resolve_elevenlabs_voice(self._voices, language, persona)

    def _body(self, text: str, voice: str, language: str, speed: float) -> dict[str, object]:
        body: dict[str, object] = {
            "text": neutralize_markup(text),
            "model_id": self._model,
            "voice_settings": {
                **_VOICE_SETTINGS,
                **self._voice_settings.get("default", {}),
                **self._voice_settings.get(voice, {}),
                **({"speed": speed} if speed != 1.0 else {}),
            },
        }
        if self._model not in _NO_LANGUAGE_CODE:
            body["language_code"] = _primary_language(language)
        return body

    def _stream_args(self, voice: str) -> tuple[str, dict[str, str | bool], dict[str, str]]:
        return (
            f"/v1/text-to-speech/{voice}/stream",
            {**self._zero_retention_params, "output_format": f"pcm_{PCM_SAMPLE_RATE}"},
            {"xi-api-key": self._api_key},
        )

    def _verify(self) -> ssl.SSLContext | bool:
        if self._transport is None and self._sync_transport is None:
            return _tls()
        return True

    def _failed(self, reason: str, status: int | None = None) -> SpeechProviderError:
        if not (
            status in (401, 402, 403, 429)
            and self._credential_ref is not None
            and extension_manages_cooldowns()
        ):
            self._resting_until = time.monotonic() + ELEVENLABS_COOLDOWN_S
        return SpeechProviderError(self.name, reason, status)

    def _refusal(self, response: httpx.Response) -> SpeechProviderError | None:
        if response.is_success:
            return None
        return self._failed(f"HTTP {response.status_code}", response.status_code)

    def _report_denial(self, response: httpx.Response) -> None:
        if (denial := denial_from_response(response)) is not None:
            report_provider_status("tts", self._credential_ref, self._credential_generation, denial)

    def _emit_usage_receipt(self, body: Mapping[str, object], response: httpx.Response) -> None:
        if (record := _tts_usage.get()) is not None:
            record(
                len(str(body["text"])),
                _cost_units(response),
                response.headers.get("request-id"),
            )

    async def synthesize_stream(
        self, text: str, *, voice: str, language: str, speed: float = 1.0,
    ) -> AsyncGenerator[bytes, None]:
        if _tts_before_request.get() is None:
            await asyncio.to_thread(
                require_credential, "tts", self._credential_ref, self._credential_generation,
            )
        if self._client is None:
            self._client = httpx.AsyncClient(
                base_url=self._base_url,
                timeout=_ELEVENLABS_TIMEOUT,
                verify=self._verify(),
                transport=self._transport,
                trust_env=False,
                follow_redirects=False,
                event_hooks={"request": [_run_tts_before_request]},
            )
        failure: SpeechProviderError | None = None
        samples = _WholeSamples()
        url, params, headers = self._stream_args(voice)
        body = self._body(text, voice, language, speed)
        try:
            async with self._client.stream(
                "POST",
                url,
                params=params,
                headers=headers,
                json=body,
            ) as response:
                failure = self._refusal(response)
                if failure is not None:
                    await asyncio.to_thread(self._report_denial, response)
                else:
                    self._emit_usage_receipt(body, response)
                    async for chunk in response.aiter_bytes():
                        if pcm := samples.feed(chunk):
                            yield pcm
        except httpx.HTTPError as exc:
            failure = self._failed(type(exc).__name__)
        if failure is not None:
            raise failure

    def synthesize(self, text: str, *, voice: str, language: str, speed: float = 1.0) -> bytes:
        require_credential("tts", self._credential_ref, self._credential_generation)
        failure: SpeechProviderError | None = None
        samples = _WholeSamples()
        pcm = b""
        url, params, headers = self._stream_args(voice)
        body = self._body(text, voice, language, speed)
        try:
            with (
                httpx.Client(
                    base_url=self._base_url,
                    timeout=_ELEVENLABS_TIMEOUT,
                    verify=self._verify(),
                    transport=self._sync_transport,
                    trust_env=False, follow_redirects=False,
                ) as client,
                client.stream(
                    "POST",
                    url,
                    params=params,
                    headers=headers,
                    json=body,
                ) as response,
            ):
                failure = self._refusal(response)
                if failure is not None:
                    self._report_denial(response)
                else:
                    self._emit_usage_receipt(body, response)
                    pcm = b"".join(
                        samples.feed(chunk) for chunk in response.iter_bytes()
                    )
        except httpx.HTTPError as exc:
            failure = self._failed(type(exc).__name__)
        if failure is not None:
            raise failure
        return pcm

    async def aclose(self) -> None:
        client, self._client = self._client, None
        if client is not None:
            await client.aclose()


def _tls() -> ssl.SSLContext:
    from therapy.observability.telemetry import outbound_tls_context

    return outbound_tls_context()


def _elevenlabs_key(environ: Mapping[str, str]) -> str:
    key_file = environ.get("THERAPY_ELEVENLABS_API_KEY_FILE", "").strip()
    if key_file:
        try:
            key = Path(key_file).read_text(encoding="utf-8").strip()
        except OSError:
            raise ValueError("THERAPY_ELEVENLABS_API_KEY_FILE cannot be read") from None
        if not key:
            raise ValueError("THERAPY_ELEVENLABS_API_KEY_FILE is empty")
        return key
    key = environ.get("ELEVENLABS_API_KEY", "").strip()
    if not key:
        raise ValueError(
            "THERAPY_TTS=elevenlabs needs THERAPY_ELEVENLABS_API_KEY_FILE "
            "or ELEVENLABS_API_KEY"
        )
    return key


def _elevenlabs_voices(environ: Mapping[str, str]) -> dict[str, str]:
    """Read voice overrides keyed by a current or retired persona id."""
    keys = [
        key
        for persona in ELEVENLABS_VOICES
        for read_id in persona_read_ids(persona)
        for key in (
            read_id,
            *(f"{read_id}_{language}" for language in tts.VOICE_BY_LANGUAGE),
        )
    ]
    voices = {
        key: environ.get(f"THERAPY_ELEVENLABS_VOICE_{key.upper()}", "").strip()
        for key in keys
    }
    return {key: voice for key, voice in voices.items() if voice}


_PROVIDERS: Final = ("kokoro", "elevenlabs")


def provider_from_environment(
    environ: Mapping[str, str] | None = None,
) -> SpeechProvider:
    """The provider `THERAPY_TTS` names; raises ValueError on a bad configuration."""
    environ = os.environ if environ is None else environ
    name = environ.get("THERAPY_TTS", "").strip().lower() or "kokoro"
    if name == "kokoro":
        return KokoroProvider()
    if name == "elevenlabs":
        return ElevenLabsProvider(
            _elevenlabs_key(environ),
            model=environ.get("THERAPY_ELEVENLABS_MODEL", "").strip()
            or ELEVENLABS_MODEL,
            voices=_elevenlabs_voices(environ),
            credential_ref=environ.get("THERAPY_ELEVENLABS_TTS_CREDENTIAL_REF") or None,
        )
    raise ValueError(
        f"THERAPY_TTS must be one of {', '.join(_PROVIDERS)}, not {name!r}"
    )


def provider_for_route(route: TTSRoute | None) -> SpeechProvider:
    if route is None:
        try:
            return provider_from_environment()
        except ValueError as error:
            raise InferenceRouteUnavailable("credential_unavailable") from error
    if route.provider == "kokoro":
        return KokoroProvider()
    if not route.api_key:
        raise InferenceRouteUnavailable("credential_unavailable")
    return ElevenLabsProvider(
        route.api_key, model=route.model or ELEVENLABS_MODEL,
        voices=route.voices or ELEVENLABS_VOICES,
        credential_ref=route.credential_ref, credential_generation=route.credential_generation,
        zero_retention_params=route.zero_retention_params,
        voice_settings=route.voice_settings,
    )


def tts_speed_supported(account_id: str) -> bool:
    """Whether the voice this account is spoken in honors a speed other than 1.0."""
    try:
        provider = provider_for_route(resolve_tts(account_id))
    except InferenceRouteUnavailable:
        return True
    return not isinstance(provider, ElevenLabsProvider) or elevenlabs_model_supports_speed(provider.model)


def disables_retention(params: Mapping[str, str | bool]) -> bool:
    return params.get("enable_logging") in (False, "false")
