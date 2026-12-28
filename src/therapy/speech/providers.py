"""Speech providers behind one adapter: local Kokoro by default, or ElevenLabs.

`THERAPY_TTS` selects the provider (`kokoro`, the default, or `elevenlabs`).
Every provider returns 24 kHz mono 16-bit signed little-endian PCM, so the live
voice consumes any of them the same way.

ElevenLabs is an overlay on Kokoro, never a replacement: the live voice keeps
Kokoro loaded and speaks a sentence through it whenever ElevenLabs fails before
any audio arrived. A failed provider usually rests for `ELEVENLABS_COOLDOWN_S` so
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
import threading
import time
import unicodedata
from collections import OrderedDict
from collections.abc import (
    AsyncGenerator,
    Awaitable,
    Callable,
    Generator,
    Iterable,
    Mapping,
)
from contextlib import AsyncExitStack, contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass
from http.cookiejar import CookieJar
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal, Protocol, cast
from weakref import WeakKeyDictionary, ref

import httpcore
import httpx
import numpy as np
from numpy.typing import NDArray

from therapy.dialogue.llm_transport import denial_from_response, pool_key_hmac
from therapy.dialogue.persona import persona_for, persona_read_ids
from therapy.extensions import (
    InferenceRouteUnavailable,
    SpeechProviderIdentity,
    TTSRoute,
)
from therapy.inference_routing import (
    extension_manages_cooldowns,
    origin,
    report_provider_status,
    require_credential,
    resolve_tts,
)
from therapy.observability.logging import emit_event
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
_ELEVENLABS_LIMITS: Final = httpx.Limits(
    max_connections=100, max_keepalive_connections=20, keepalive_expiry=60.0,
)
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
_SSML_TAG_ATTRS: Final[dict[str, tuple[str, ...]]] = {
    "audio": (
        "clipbegin", "clipend", "fetchhint", "fetchtimeout",
        "maxage", "maxstale", "repeatcount", "repeatdur",
        "soundlevel", "speed", "src",
    ),
    "break": ("strength", "time"),
    "desc": ("xml:lang",),
    "emphasis": ("level",),
    "lang": ("onlangfailure", "xml:lang"),
    "lexicon": ("fetchhint", "fetchtimeout", "id", "maxage", "maxstale", "type", "uri"),
    "lookup": ("ref",),
    "mark": ("name",),
    "metadata": ("xml:lang",),
    "p": ("xml:lang",),
    "phoneme": ("alphabet", "ph"),
    "prosody": ("contour", "duration", "pitch", "range", "rate", "volume"),
    "s": ("xml:lang",),
    "say-as": ("detail", "format", "interpret-as"),
    "speak": ("onlangfailure", "version", "xml:lang", "xmlns"),
    "sub": ("alias",),
    "token": ("role", "xml:lang"),
    "voice": (
        "age", "gender", "languages", "name", "onvoicefailure",
        "ordering", "required", "variant", "xml:lang",
    ),
    "w": ("role", "xml:lang"),
}
_SSML_SINGLE_TAGS: Final = frozenset({"p", "s", "w"})
_SSML_NAMES: Final = "|".join(sorted(_SSML_TAG_ATTRS, key=len, reverse=True))
_SSML_ATTR: Final = r"""\s+[A-Za-z_:][\w:.-]*\s*=\s*(?:"[^"]*"|'[^']*'|[^\s"'<>]+)"""
_SSML_COMPLETE: Final = re.compile(
    rf"</\s*(?:{_SSML_NAMES})\s*>|<(?:{_SSML_NAMES})(?:{_SSML_ATTR})*\s*/?>",
    re.IGNORECASE | re.ASCII,
)
_SSML_OPEN_HEAD: Final = re.compile(
    rf"^[<＜](/\s*)?({_SSML_NAMES})(?=[\s/]|$)",
    re.IGNORECASE | re.ASCII,
)
_SSML_NAME_TYPING: Final = re.compile(r"^[<＜](/\s*)?([A-Za-z][A-Za-z-]*)$", re.ASCII)
_SSML_ATTR_NAME: Final = re.compile(r"[A-Za-z_:][\w:.-]*", re.ASCII)
_GENERIC_TAG_PREFIX: Final = re.compile(r"^[<＜](?:/\s*$|/?[^\W\d_][\w'-]*\s*/?$)")
_ANGLE_OPEN_TAG: Final = re.compile(r"(?<!\w)<([^\W\d_][\w'-]+)\s*/?>")
_ANGLE_CLOSE_TAG: Final = re.compile(r"</([^\W\d_][\w'-]+)\s*>")
_MARKUP_BUFFER_MAX: Final = 512
_URL_TOKEN: Final = re.compile(r"https?://[^\s<>＜＞\"']+")
_FULLWIDTH: Final = str.maketrans({"＜": "<", "＞": ">"})
_SPACE_BEFORE_CLOSING: Final = re.compile(r"\s+([.,!?;:…»”’])")
_SPACE_AFTER_OPENING: Final = re.compile(r"([¿¡«“‘])\s+")
_PARAGRAPH_BREAK: Final = re.compile(r"\n[ \t]*\n+")
ELEVENLABS_CONTEXT_MAX_CHARS: Final = 400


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

    def synthesize(
        self,
        text: str,
        *,
        voice: str,
        language: str,
        speed: float = 1.0,
        previous_text: str | None = None,
        next_text: str | None = None,
    ) -> bytes: ...

    def synthesize_stream(
        self,
        text: str,
        *,
        voice: str,
        language: str,
        speed: float = 1.0,
        previous_text: str | None = None,
        next_text: str | None = None,
        before_request: Callable[[], Awaitable[None]] | None = None,
        on_usage: Callable[[int, float | None, str | None], None] | None = None,
        require_explicit_callbacks: bool = False,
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


_PendingClass = Literal["commit_discard", "drop_if_unfinished", "keep_buffering", "release"]


def _classify_pending_tag(pending: str, *, after_word: bool) -> _PendingClass:
    """Classify an in-progress `<...` buffer before its closing `>` arrives."""
    if pending in ("<", "＜"):
        return "keep_buffering"
    if _GENERIC_TAG_PREFIX.match(pending) is not None and not _SSML_OPEN_HEAD.match(pending):
        # Covers `</`, `</ `, and generic single-token prefixes like `<don't` or `<whispering `.
        if _SSML_NAME_TYPING.match(pending) is None:
            return "keep_buffering"
    typing = _SSML_NAME_TYPING.match(pending)
    if typing is not None:
        is_close = typing.group(1) is not None
        raw_name = typing.group(2).lower()
        if raw_name in _SSML_TAG_ATTRS:
            if is_close or raw_name not in _SSML_SINGLE_TAGS:
                return "drop_if_unfinished"
            return "keep_buffering"
        if any(name.startswith(raw_name) for name in _SSML_TAG_ATTRS):
            return "keep_buffering"
        return "keep_buffering" if not is_close or typing.group(1) == "/" else "release"
    head = _SSML_OPEN_HEAD.match(pending)
    if head is None:
        return "keep_buffering" if _GENERIC_TAG_PREFIX.match(pending) is not None else "release"
    is_close = head.group(1) is not None
    tag_name = head.group(2).lower()
    rest = pending[head.end() :]
    if is_close:
        return "drop_if_unfinished" if rest.strip() == "" else "release"
    stripped_rest = rest.strip()
    if stripped_rest == "":
        return "keep_buffering" if tag_name in _SSML_SINGLE_TAGS else "drop_if_unfinished"
    if rest.lstrip() == "/":
        return "keep_buffering" if after_word and tag_name in _SSML_SINGLE_TAGS else "drop_if_unfinished"
    allowed = _SSML_TAG_ATTRS[tag_name]
    pos = head.end()
    length = len(pending)
    while pos < length and pending[pos].isspace():
        pos += 1
    name_match = _SSML_ATTR_NAME.match(pending, pos)
    if name_match is None:
        return "release"
    attr_lower = name_match.group(0).lower()
    pos = name_match.end()
    while pos < length and pending[pos].isspace():
        pos += 1
    if pos == length:
        if tag_name in _SSML_SINGLE_TAGS:
            if len(attr_lower) >= 3 and any(attr.startswith(attr_lower) for attr in allowed):
                return "drop_if_unfinished"
            return "keep_buffering"
        if any(attr.startswith(attr_lower) for attr in allowed):
            return "drop_if_unfinished"
        return "keep_buffering"
    if pending[pos] != "=":
        return "release"
    return "commit_discard"


def _strip_complete_tag(tag: str, *, after_word: bool) -> str:
    """Strip one completed `<...>` token (SSML tag or single-token generic angle tag)."""
    folded = tag.translate(_FULLWIDTH)
    if _SSML_COMPLETE.fullmatch(folded) is not None:
        return " "
    if not after_word and (open_match := _ANGLE_OPEN_TAG.fullmatch(folded)) is not None:
        return f" {open_match.group(1)} "
    if (close_match := _ANGLE_CLOSE_TAG.fullmatch(folded)) is not None:
        return f" {close_match.group(1)} "
    return tag


class MarkupStreamSanitizer:
    """Single character-level transducer shared by streaming and batch SSML sanitization.

    Reserves the 19 W3C SSML 1.1 tag names (ASCII, case-insensitive, including
    `<p>`, `<s>`, `<w>`) whenever they form complete tags. Recognizes ASCII and
    fullwidth angle delimiters, releases non-viable prefixes immediately so
    incomplete comparisons never stall streaming speech, and discards committed
    attributed SSML tags in O(1) memory regardless of attribute length.
    """

    def __init__(self, *, after_word: bool = False) -> None:
        self._pending = ""
        self._opened_after_word = False
        self._discarding = False
        self._in_quote: str | None = None
        self._discard_last_non_ws = ""
        self._last_char = "a" if after_word else ""
        self._modified = False

    @property
    def buffered_text(self) -> str:
        return self._pending

    def reset(self) -> None:
        self._clear_pending()
        self._last_char = ""
        self._modified = False

    def take_modified(self) -> bool:
        value = self._modified
        self._modified = False
        return value

    def _clear_pending(self) -> None:
        self._pending = ""
        self._opened_after_word = False
        self._discarding = False
        self._in_quote = None
        self._discard_last_non_ws = ""

    def _enter_discard(self) -> None:
        stripped = self._pending.rstrip()
        self._discard_last_non_ws = stripped[-1] if stripped else ""
        self._pending = ""
        self._discarding = True
        self._modified = True

    def _emit_separator_if_needed(self, out: list[str]) -> None:
        if self._last_char and not self._last_char.isspace():
            out.append(" ")
            self._last_char = " "

    def feed(self, chunk: str) -> str:
        out: list[str] = []
        for ch in chunk:
            if self._discarding:
                if self._in_quote is not None:
                    if ch == "<":
                        self._modified = True
                        self._emit_separator_if_needed(out)
                        self._clear_pending()
                        self._opened_after_word = False
                        self._pending = ch
                        continue
                    if ch == self._in_quote:
                        self._in_quote = None
                        self._discard_last_non_ws = ch
                    continue
                if ch in "<＜":
                    self._modified = True
                    self._emit_separator_if_needed(out)
                    self._clear_pending()
                    self._opened_after_word = False
                    self._pending = ch
                    continue
                if ch in "\"'" and self._discard_last_non_ws == "=":
                    self._in_quote = ch
                    self._discard_last_non_ws = ch
                    continue
                if ch in ">＞":
                    self._modified = True
                    out.append(" ")
                    self._last_char = ch
                    self._clear_pending()
                    continue
                if not ch.isspace():
                    self._discard_last_non_ws = ch
                continue
            if self._pending:
                if ch in "<＜":
                    kind = _classify_pending_tag(
                        self._pending, after_word=self._opened_after_word
                    )
                    if kind in ("commit_discard", "drop_if_unfinished"):
                        self._modified = True
                        self._emit_separator_if_needed(out)
                    else:
                        out.append(self._pending)
                        self._last_char = self._pending[-1]
                    self._clear_pending()
                    self._opened_after_word = self._last_char.isalnum() or self._last_char == "_"
                    self._pending = ch
                    continue
                if ch in ">＞":
                    self._pending += ch
                    cleaned = _strip_complete_tag(
                        self._pending, after_word=self._opened_after_word
                    )
                    if cleaned != self._pending:
                        self._modified = True
                    out.append(cleaned)
                    self._last_char = ch
                    self._clear_pending()
                    continue
                self._pending += ch
                kind = _classify_pending_tag(
                    self._pending, after_word=self._opened_after_word
                )
                if kind == "commit_discard":
                    self._enter_discard()
                elif kind == "release":
                    out.append(self._pending)
                    self._last_char = self._pending[-1]
                    self._clear_pending()
                elif len(self._pending) > _MARKUP_BUFFER_MAX:
                    if _SSML_OPEN_HEAD.match(self._pending) is not None:
                        self._enter_discard()
                    else:
                        out.append(self._pending)
                        self._last_char = self._pending[-1]
                        self._clear_pending()
            elif ch in "<＜":
                self._opened_after_word = self._last_char.isalnum() or self._last_char == "_"
                self._pending = ch
            else:
                out.append(ch)
                self._last_char = ch
        return "".join(out)

    def flush(self) -> str:
        if self._discarding:
            self._modified = True
            self._clear_pending()
            self._last_char = ""
            return ""
        if not self._pending:
            self._last_char = ""
            return ""
        kind = _classify_pending_tag(self._pending, after_word=self._opened_after_word)
        pending = self._pending
        self._clear_pending()
        self._last_char = ""
        if kind in ("commit_discard", "drop_if_unfinished"):
            self._modified = True
            return ""
        return pending


def strip_angle_markup(text: str, *, after_word: bool = False) -> str:
    """Strip SSML tags and standalone angle-bracket directives via MarkupStreamSanitizer."""
    sanitizer = MarkupStreamSanitizer(after_word=after_word)
    result = sanitizer.feed(text) + sanitizer.flush()
    return result if sanitizer.take_modified() else text


def clean_neutralized_spacing(text: str) -> str:
    """Collapse intra-paragraph whitespace left by stripped markup while keeping `\\n\\n` breaks."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    paragraphs: list[str] = []
    for raw_para in _PARAGRAPH_BREAK.split(normalized):
        collapsed = " ".join(raw_para.split())
        cleaned = _SPACE_AFTER_OPENING.sub(
            r"\1", _SPACE_BEFORE_CLOSING.sub(r"\1", collapsed)
        )
        if cleaned:
            paragraphs.append(cleaned)
    return "\n\n".join(paragraphs)


def _context_tail(text: str, limit: int) -> str:
    """Keep the trailing `limit` chars of `previous_text`, trimming to a word boundary."""
    if len(text) <= limit:
        return text
    tail = text[-limit:]
    if not text[-limit - 1].isspace():
        space = tail.find(" ")
        if space > 0:
            tail = tail[space + 1 :]
    return tail.strip()


def _context_head(text: str, limit: int) -> str:
    """Keep the leading `limit` chars of `next_text`, trimming to a word boundary."""
    if len(text) <= limit:
        return text
    head = text[:limit]
    if not text[limit].isspace():
        space = head.rfind(" ")
        if space > 0:
            head = head[:space]
    return head.strip()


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
    sanitizer = MarkupStreamSanitizer()
    stripped = sanitizer.feed(protected) + sanitizer.flush()
    modified = sanitizer.take_modified()
    no_brackets = "".join(
        " " if unicodedata.category(char) in ("Ps", "Pe") else char
        for char in stripped
    )
    if no_brackets != stripped:
        modified = True
        stripped = no_brackets
    if modified:
        while True:
            sanitizer.reset()
            next_pass = sanitizer.feed(stripped) + sanitizer.flush()
            if not sanitizer.take_modified() or next_pass == stripped:
                break
            stripped = next_pass
    if not modified:
        return text
    cleaned = clean_neutralized_spacing(stripped)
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

    def synthesize(
        self,
        text: str,
        *,
        voice: str,
        language: str,
        speed: float = 1.0,
        previous_text: str | None = None,
        next_text: str | None = None,
    ) -> bytes:
        del previous_text, next_text
        return b"".join(
            self._pcm(batch) for batch in self._batches(text, voice, language, speed)
        )

    async def synthesize_stream(
        self,
        text: str,
        *,
        voice: str,
        language: str,
        speed: float = 1.0,
        previous_text: str | None = None,
        next_text: str | None = None,
        before_request: Callable[[], Awaitable[None]] | None = None,
        on_usage: Callable[[int, float | None, str | None], None] | None = None,
        require_explicit_callbacks: bool = False,
    ) -> AsyncGenerator[bytes, None]:
        # Local synthesis is not an external metered HTTP call; honor an explicit
        # `before_request` hook when supplied without enforcing metered callbacks.
        del previous_text, next_text, on_usage, require_explicit_callbacks
        if before_request is not None:
            await before_request()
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


_BEFORE_REQUEST_EXTENSION: Final = "therapy_tts_before_request"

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


# The hook leaves `request.extensions` before the transport sees the request; a repeat
# run of the event hook on the same request still uses it, never the ambient ContextVar.
_consumed_before_request: Final[
    WeakKeyDictionary[httpx.Request, Callable[[], Awaitable[None]] | None]
] = WeakKeyDictionary()


async def _run_tts_before_request(request: httpx.Request) -> None:
    if _BEFORE_REQUEST_EXTENSION in request.extensions:
        hook = cast(
            "Callable[[], Awaitable[None]] | None",
            request.extensions.pop(_BEFORE_REQUEST_EXTENSION),
        )
        _consumed_before_request[request] = hook
    elif request in _consumed_before_request:
        hook = _consumed_before_request[request]
    else:
        hook = _tts_before_request.get()
    if hook is not None:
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


class _ElevenLabsAttempt:
    def __init__(self) -> None:
        self.events: set[str] = set()
        self.write_attempted = False
        self.stale_before_write = False
        self.read_attempted = False
        self.received_bytes = False

    async def trace(self, event: str, _info: dict[str, object]) -> None:
        self.events.add(event)

    @property
    def fresh(self) -> bool:
        return "connection.connect_tcp.started" in self.events

    @property
    def reused(self) -> bool:
        return not self.fresh and any(event.startswith("http11.") for event in self.events)

    @property
    def send_started(self) -> bool:
        return self.write_attempted

    @property
    def headers_started(self) -> bool:
        return "http11.receive_response_headers.started" in self.events

    @property
    def zero_response_bytes(self) -> bool:
        return not self.received_bytes and (self.read_attempted or not self.headers_started)

    def log_connection(self) -> None:
        if self.fresh or self.reused:
            emit_event(
                "tts.http_connection", component="speech", operation="elevenlabs",
                outcome="fresh" if self.fresh else "reused",
            )


_elevenlabs_attempt: ContextVar[_ElevenLabsAttempt | None] = ContextVar(
    "elevenlabs_http_attempt", default=None,
)


class _ElevenLabsStream(httpcore.AsyncNetworkStream):
    def __init__(self, stream: httpcore.AsyncNetworkStream) -> None:
        self._stream = stream

    async def read(self, max_bytes: int, timeout: float | None = None) -> bytes:
        # The header-read trace starts before any bytes arrive. Observe the
        # read itself so a truncated status line still triggers the cooldown.
        attempt = _elevenlabs_attempt.get()
        if attempt is not None:
            attempt.read_attempted = True
        data = await self._stream.read(max_bytes, timeout)
        if data and attempt is not None:
            attempt.received_bytes = True
        return data

    async def write(self, buffer: bytes, timeout: float | None = None) -> None:
        if not buffer:
            return
        attempt = _elevenlabs_attempt.get()
        if attempt is not None and not attempt.write_attempted:
            # On an idle HTTP/1.1 keep-alive socket before any request byte is
            # written, readability means the peer already sent FIN/RST/alert.
            # Raising ConnectError (not WriteError, which httpcore suppresses)
            # closes and evicts the dead socket before a single byte leaves.
            if attempt.reused and bool(self._stream.get_extra_info("is_readable")):
                attempt.stale_before_write = True
                raise httpcore.ConnectError("reused socket closed before write")
            attempt.write_attempted = True
        await self._stream.write(buffer, timeout)

    async def aclose(self) -> None:
        await self._stream.aclose()

    async def start_tls(
        self, ssl_context: ssl.SSLContext, server_hostname: str | None = None,
        timeout: float | None = None,
    ) -> httpcore.AsyncNetworkStream:
        return _ElevenLabsStream(await self._stream.start_tls(ssl_context, server_hostname, timeout))

    def get_extra_info(self, info: str) -> object:
        return self._stream.get_extra_info(info)


class _ElevenLabsBackend(httpcore.AsyncNetworkBackend):
    def __init__(self) -> None:
        self._backend = cast(httpcore.AsyncNetworkBackend, httpcore.AnyIOBackend())

    async def connect_tcp(
        self, host: str, port: int, timeout: float | None = None, local_address: str | None = None,
        socket_options: Iterable[httpcore.SOCKET_OPTION] | None = None,
    ) -> httpcore.AsyncNetworkStream:
        stream = await self._backend.connect_tcp(host, port, timeout, local_address, socket_options)
        return _ElevenLabsStream(stream)


class _ElevenLabsHTTPTransport(httpx.AsyncHTTPTransport):
    def __init__(self) -> None:
        self._pool = httpcore.AsyncConnectionPool(
            ssl_context=_tls(),
            max_connections=_ELEVENLABS_LIMITS.max_connections,
            max_keepalive_connections=_ELEVENLABS_LIMITS.max_keepalive_connections,
            keepalive_expiry=_ELEVENLABS_LIMITS.keepalive_expiry,
            network_backend=_ElevenLabsBackend(),
        )


type _TransportKey = tuple[tuple[str, str, int | None], str, str]
_MAX_SHARED_TRANSPORTS = 16
_shared_transports_lock = threading.Lock()
_shared_transports: WeakKeyDictionary[
    asyncio.AbstractEventLoop, OrderedDict[_TransportKey, _SharedTransport]
] = WeakKeyDictionary()


class _NullCookieJar(CookieJar):
    """Discard response Set-Cookie headers so pooled transports stay stateless across accounts."""

    def extract_cookies(self, response: object, request: object) -> None:
        return None

    def add_cookie_header(self, request: object) -> None:
        return None


@dataclass(slots=True)
class _StreamClientSlot:
    http: httpx.AsyncClient
    shared: _SharedTransport | None
    uses: int = 0
    retired: bool = False


class _SharedTransport(_ElevenLabsHTTPTransport):
    """Each client wrapper and each in-flight stream holds one reference."""

    def __init__(self, key: _TransportKey) -> None:
        super().__init__()
        self.key = key
        self.owner = ref(asyncio.get_running_loop())
        self.uses = 0
        self.retired = False
        self._closed = False

    @classmethod
    def acquire(cls, key: _TransportKey) -> _SharedTransport:
        loop = asyncio.get_running_loop()
        with _shared_transports_lock:
            pool = _shared_transports.setdefault(loop, OrderedDict())
            entry = pool.get(key)
            if entry is None:
                entry = pool[key] = cls(key)
            entry.uses += 1
            return entry

    def is_current(self) -> bool:
        loop = asyncio.get_running_loop()
        with _shared_transports_lock:
            pool = _shared_transports.get(loop)
            return pool is not None and pool.get(self.key) is self

    async def begin_stream(self) -> None:
        loop = asyncio.get_running_loop()
        evicted: _SharedTransport | None = None
        with _shared_transports_lock:
            pool = _shared_transports.get(loop)
            if pool is not None and pool.get(self.key) is self:
                pool.move_to_end(self.key)
                if len(pool) > _MAX_SHARED_TRANSPORTS:
                    _, evicted = pool.popitem(last=False)
                    evicted.retired = True
        if evicted is not None:
            await evicted.retire()
        # Increment after the last await so cancellation mid-eviction never leaks a ref.
        self.uses += 1

    async def retire(self) -> None:
        self.retired = True
        loop = asyncio.get_running_loop()
        with _shared_transports_lock:
            pool = _shared_transports.get(loop)
            if pool is not None and pool.get(self.key) is self:
                del pool[self.key]
        if not self.uses and not self._closed:
            self._closed = True
            await super().aclose()

    @classmethod
    async def retire_key(cls, key: _TransportKey) -> None:
        loop = asyncio.get_running_loop()
        with _shared_transports_lock:
            pool = _shared_transports.get(loop)
            entry = None if pool is None else pool.get(key)
        if entry is not None:
            await entry.retire()

    def retire_from_sync(self) -> None:
        loop = self.owner()
        if loop is not None and loop.is_running():
            asyncio.run_coroutine_threadsafe(self.retire(), loop)

    @classmethod
    def retire_key_from_sync(cls, key: _TransportKey) -> None:
        to_retire: list[tuple[asyncio.AbstractEventLoop, _SharedTransport]] = []
        with _shared_transports_lock:
            for loop, pool in tuple(_shared_transports.items()):
                entry = pool.get(key)
                if entry is None:
                    continue
                if loop.is_running():
                    to_retire.append((loop, entry))
                else:
                    entry.retired = True
                    pool.pop(key, None)
        for loop, entry in to_retire:
            with suppress(RuntimeError):
                asyncio.run_coroutine_threadsafe(entry.retire(), loop)

    async def aclose(self) -> None:
        self.uses -= 1
        if self.retired and not self.uses and not self._closed:
            self._closed = True
            await super().aclose()


async def close_elevenlabs_transports() -> None:
    loop = asyncio.get_running_loop()
    with _shared_transports_lock:
        pool = _shared_transports.pop(loop, None)
        entries = () if pool is None else tuple(pool.values())
    for entry in entries:
        await entry.retire()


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
        self._slot: _StreamClientSlot | None = None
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

    def _body(
        self,
        text: str,
        voice: str,
        language: str,
        speed: float,
        *,
        previous_text: str | None = None,
        next_text: str | None = None,
    ) -> dict[str, object]:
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
        if previous_text:
            cleaned_prev = neutralize_markup(previous_text).strip()
            if cleaned_prev:
                body["previous_text"] = _context_tail(
                    cleaned_prev, ELEVENLABS_CONTEXT_MAX_CHARS
                )
        if next_text:
            cleaned_next = neutralize_markup(next_text).strip()
            if cleaned_next:
                body["next_text"] = _context_head(
                    cleaned_next, ELEVENLABS_CONTEXT_MAX_CHARS
                )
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

    @property
    def _client(self) -> httpx.AsyncClient | None:
        return None if self._slot is None else self._slot.http

    def _transport_key(self) -> _TransportKey:
        return (
            origin(self._base_url),
            self._credential_ref or "",
            self._credential_generation or pool_key_hmac(self._api_key),
        )

    def _new_stream_client(self, transport: httpx.AsyncBaseTransport) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            base_url=self._base_url,
            timeout=_ELEVENLABS_TIMEOUT,
            transport=transport,
            cookies=_NullCookieJar(),
            trust_env=False,
            follow_redirects=False,
            event_hooks={"request": [_run_tts_before_request]},
        )

    async def _acquire_stream_slot(self) -> _StreamClientSlot:
        if (
            self._slot is not None
            and self._slot.shared is not None
            and not self._slot.shared.is_current()
        ):
            await self.aclose()
        if self._slot is None:
            transport = self._transport
            shared: _SharedTransport | None = None
            if transport is None:
                transport = shared = _SharedTransport.acquire(self._transport_key())
            self._slot = _StreamClientSlot(self._new_stream_client(transport), shared)
        slot = self._slot
        slot.uses += 1
        return slot

    async def _release_stream_slot(self, slot: _StreamClientSlot) -> None:
        slot.uses -= 1
        if slot.retired and slot.uses == 0:
            await slot.http.aclose()

    async def retire_shared_transport(self) -> None:
        if self._transport is not None:
            return
        if self._slot is not None and self._slot.shared is not None:
            await self._slot.shared.retire()
        await _SharedTransport.retire_key(self._transport_key())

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

    def _emit_usage_receipt(
        self,
        body: Mapping[str, object],
        response: httpx.Response,
        *,
        on_usage: Callable[[int, float | None, str | None], None] | None = None,
        use_context_var: bool = True,
    ) -> None:
        record = (
            on_usage
            if on_usage is not None or not use_context_var
            else _tts_usage.get()
        )
        if record is not None:
            record(
                len(str(body["text"])),
                _cost_units(response),
                response.headers.get("request-id"),
            )

    async def synthesize_stream(
        self,
        text: str,
        *,
        voice: str,
        language: str,
        speed: float = 1.0,
        previous_text: str | None = None,
        next_text: str | None = None,
        before_request: Callable[[], Awaitable[None]] | None = None,
        on_usage: Callable[[int, float | None, str | None], None] | None = None,
        require_explicit_callbacks: bool = False,
    ) -> AsyncGenerator[bytes, None]:
        if require_explicit_callbacks:
            missing = [
                name
                for name, callback in (
                    ("before_request", before_request),
                    ("on_usage", on_usage),
                )
                if callback is None
            ]
            if missing:
                raise ValueError(
                    f"{type(self).__name__}.synthesize_stream requires explicit "
                    f"{' and '.join(missing)} when require_explicit_callbacks=True"
                )
        effective_before_request = (
            before_request
            if before_request is not None or require_explicit_callbacks
            else _tts_before_request.get()
        )
        effective_on_usage = (
            on_usage
            if on_usage is not None or require_explicit_callbacks
            else _tts_usage.get()
        )
        failure: SpeechProviderError | None = None
        samples = _WholeSamples()
        url, params, headers = self._stream_args(voice)
        body = self._body(
            text,
            voice,
            language,
            speed,
            previous_text=previous_text,
            next_text=next_text,
        )
        slot = await self._acquire_stream_slot()
        client, shared = slot.http, slot.shared
        stream_began = False
        try:
            if shared is not None:
                await shared.begin_stream()
                stream_began = True
            async with AsyncExitStack() as stack:
                for retry in (False, True):
                    if retry:
                        # An empty pool guarantees a new socket without closing concurrent streams.
                        client = await stack.enter_async_context(
                            self._new_stream_client(_ElevenLabsHTTPTransport()),
                        )
                    if effective_before_request is None:
                        await asyncio.to_thread(
                            require_credential, "tts", self._credential_ref, self._credential_generation,
                        )
                    attempt = _ElevenLabsAttempt()
                    token = _elevenlabs_attempt.set(attempt)
                    try:
                        response = await stack.enter_async_context(client.stream(
                            "POST", url, params=params, headers=headers, json=body,
                            extensions={
                                _BEFORE_REQUEST_EXTENSION: effective_before_request,
                                "trace": attempt.trace,
                            },
                        ))
                    except httpx.TransportError as exc:
                        if (
                            attempt.reused
                            and attempt.stale_before_write
                            and not attempt.send_started
                            and not attempt.headers_started
                            and not retry
                            and self._transport is None
                        ):
                            emit_event(
                                "tts.stale_reused_reset", component="speech", operation="elevenlabs",
                                outcome="retry", retry_count=1,
                            )
                            continue
                        if (
                            isinstance(exc, (httpx.RemoteProtocolError, httpx.ReadError))
                            and attempt.reused
                            and attempt.send_started
                            and attempt.zero_response_bytes
                        ):
                            emit_event(
                                "tts.stale_reused_reset", component="speech", operation="elevenlabs",
                                outcome="cooldown_exempt",
                            )
                            failure = SpeechProviderError(self.name, type(exc).__name__)
                            break
                        raise
                    finally:
                        _elevenlabs_attempt.reset(token)
                        attempt.log_connection()

                    failure = self._refusal(response)
                    if failure is not None:
                        if shared is not None and (response.status_code in (401, 403) or not self.available):
                            await shared.retire()
                        await asyncio.to_thread(self._report_denial, response)
                    else:
                        self._emit_usage_receipt(
                            body,
                            response,
                            on_usage=effective_on_usage,
                            use_context_var=False,
                        )
                        async for chunk in response.aiter_bytes():
                            if pcm := samples.feed(chunk):
                                yield pcm
                    break
        except InferenceRouteUnavailable:
            if shared is not None:
                await shared.retire()
            raise
        except httpx.HTTPError as exc:
            failure = self._failed(type(exc).__name__)
            if shared is not None:
                await shared.retire()
        finally:
            if shared is not None and stream_began:
                await shared.aclose()
            await self._release_stream_slot(slot)
        if failure is not None:
            raise failure

    def synthesize(
        self,
        text: str,
        *,
        voice: str,
        language: str,
        speed: float = 1.0,
        previous_text: str | None = None,
        next_text: str | None = None,
    ) -> bytes:
        try:
            require_credential("tts", self._credential_ref, self._credential_generation)
        except InferenceRouteUnavailable:
            if self._transport is None:
                _SharedTransport.retire_key_from_sync(self._transport_key())
            raise
        failure: SpeechProviderError | None = None
        samples = _WholeSamples()
        pcm = b""
        url, params, headers = self._stream_args(voice)
        body = self._body(
            text,
            voice,
            language,
            speed,
            previous_text=previous_text,
            next_text=next_text,
        )
        transport = self._sync_transport
        if transport is None:
            transport = httpx.HTTPTransport(verify=self._verify(), limits=_ELEVENLABS_LIMITS)
        try:
            with (
                httpx.Client(
                    base_url=self._base_url,
                    timeout=_ELEVENLABS_TIMEOUT,
                    transport=transport,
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
            if self._transport is None and (failure.status in (401, 403) or not self.available):
                _SharedTransport.retire_key_from_sync(self._transport_key())
            raise failure
        return pcm

    async def aclose(self) -> None:
        slot, self._slot = self._slot, None
        if slot is not None:
            slot.retired = True
            if slot.uses == 0:
                await slot.http.aclose()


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
