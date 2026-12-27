"""Buffer remote replies before choosing one complete remote or local answer."""

from __future__ import annotations

import asyncio
import fcntl
import io
import json
import logging
from collections.abc import Awaitable, Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO
from weakref import WeakKeyDictionary

import httpx

_LOG = logging.getLogger(__name__)


CIRCUIT_FILE_ENV = "THERAPY_OLLAMA_CIRCUIT_FILE"

_CONNECT_S = 1.0
_PROGRESS_GRACE_S = 3.0
# Approximately six tokens per second at four alphanumeric characters per token.
_WORD_CHARACTERS_PER_S = 24
# Default-ignorable Hangul letters and the alphabetic information-emoji base.
_NON_LEXICAL_LETTERS = frozenset("\u115f\u1160\u2139\u3164\uffa0")


@dataclass
class _Circuit:
    path: Path | None
    memory: io.BytesIO = field(default_factory=io.BytesIO)
    busy: bool = False
    ready: asyncio.Event = field(default_factory=asyncio.Event)
    probe: asyncio.Task[None] | None = None

    @contextmanager
    def claim(self) -> Generator[BinaryIO | None]:
        if self.path is None:
            if self.busy:
                yield None
                return
            self.busy = True
            try:
                self.memory.seek(0)
                yield self.memory
            finally:
                self.busy = False
            return
        try:
            file = self.path.open("a+b", buffering=0)
        except OSError:
            yield None
            return
        with file:
            try:
                fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                yield None
                return
            file.seek(0)
            yield file


_CIRCUITS: WeakKeyDictionary[
    asyncio.AbstractEventLoop, dict[tuple[str, str, Path | None], _Circuit]
] = WeakKeyDictionary()


class RemoteOllamaTransport(httpx.AsyncBaseTransport):
    def __init__(
        self,
        *,
        remote_url: str,
        local_transport: httpx.AsyncBaseTransport,
        circuit_file: Path | None = None,
        remote_transport: httpx.AsyncBaseTransport | None = None,
        health_transport: httpx.AsyncBaseTransport | None = None,
        first_token_timeout: float = 2.0,
        gap_timeout: float = 0.75,
        health_interval: float = 5.0,
        before_request: Callable[[], Awaitable[None]] | None = None,
    ) -> None:
        self._url = remote_url.rstrip("/")
        self._local = local_transport
        self._circuit_file = circuit_file
        self._remote = remote_transport or httpx.AsyncHTTPTransport(retries=0)
        self._health = httpx.AsyncClient(
            transport=health_transport or httpx.AsyncHTTPTransport(retries=0),
            timeout=0.5,
        )
        self._first = first_token_timeout
        self._gap = gap_timeout
        self._interval = health_interval
        self._before_request = before_request
        self._probes: set[asyncio.Task[None]] = set()
        self._circuit: _Circuit | None = None

    def _state(self, model: str) -> _Circuit:
        circuits = _CIRCUITS.setdefault(asyncio.get_running_loop(), {})
        key = (self._url, model, self._circuit_file)
        self._circuit = circuits.get(key)
        if self._circuit is None:
            self._circuit = circuits[key] = _Circuit(self._circuit_file)
        return self._circuit

    def _start_probe(self, state: _Circuit, model: str) -> None:
        if state.probe is None or state.probe.done():
            state.probe = asyncio.create_task(self._recover(state, model))
            self._probes.add(state.probe)

            def finished(task: asyncio.Task[None]) -> None:
                self._probes.discard(task)
                if state.probe is task:
                    state.probe = None

            state.probe.add_done_callback(finished)

    async def _recover(self, state: _Circuit, model: str) -> None:
        expected = model if ":" in model.rsplit("/", 1)[-1] else model + ":latest"
        while True:
            await asyncio.sleep(self._interval)
            with state.claim() as file:
                if file is None:
                    continue
                try:
                    if file.read(1):
                        async with asyncio.timeout(0.5):
                            root = self._url.removesuffix("/v1")
                            response = await self._health.get(root + "/api/ps")
                            response.raise_for_status()
                            loaded = response.json().get("models", [])
                            if not any(
                                row.get("name") == expected
                                or row.get("model") == expected
                                for row in loaded
                            ):
                                continue
                        async with asyncio.timeout(self._first):
                            probe = self._request(
                                json.dumps(
                                    {
                                        "model": model,
                                        "messages": [
                                            {
                                                "role": "user",
                                                "content": "Reply with the word Ready.",
                                            }
                                        ],
                                        "stream": True,
                                        "temperature": 0,
                                        "max_tokens": 4,
                                        "reasoning_effort": "none",
                                    }
                                ).encode()
                            )
                            probe_response = await self._buffer(probe)
                            if not 200 <= probe_response.status_code < 300:
                                continue
                        file.truncate(0)
                    state.ready.set()
                    return
                except Exception:
                    continue

    async def wait_until_ready(self) -> None:
        if self._circuit is not None and self._circuit.probe is not None:
            await self._circuit.ready.wait()

    async def _buffer(self, request: httpx.Request) -> httpx.Response:
        loop = asyncio.get_running_loop()
        started = loop.time()
        progress: float | None = None
        pending_digit: tuple[int, float | None] | None = None
        content = False
        characters = 0
        finished = False
        done = False
        response: httpx.Response | None = None
        try:
            async with asyncio.timeout_at(started + self._first):
                response = await self._remote.handle_async_request(request)
            if not 200 <= response.status_code < 300:
                if 400 <= response.status_code < 500:
                    headers = [
                        (key, value)
                        for key, value in response.headers.multi_items()
                        if key.lower() == "retry-after"
                    ]
                    return httpx.Response(response.status_code, headers=headers, content=b"")
                raise ValueError("remote status")
            wire = bytearray()
            pending = bytearray()
            chunks = response.aiter_bytes().__aiter__()
            while True:
                deadline = (
                    started + self._first
                    if progress is None
                    else min(
                        progress + self._gap,
                        started
                        + max(_PROGRESS_GRACE_S, characters / _WORD_CHARACTERS_PER_S),
                    )
                )
                if loop.time() >= deadline:
                    raise TimeoutError("remote reply deadline")
                async with asyncio.timeout_at(deadline):
                    try:
                        chunk = await anext(chunks)
                    except StopAsyncIteration:
                        break
                if loop.time() >= deadline:
                    raise TimeoutError("remote reply deadline")
                wire.extend(chunk)
                if len(wire) > 1_048_576:
                    raise ValueError("remote response size")
                pending.extend(chunk)
                while b"\n" in pending:
                    line, _, rest = pending.partition(b"\n")
                    pending = bytearray(rest)
                    if not line.startswith(b"data: "):
                        continue
                    payload = bytes(line[6:].strip())
                    if payload == b"[DONE]":
                        done = True
                        continue
                    part = json.loads(payload)
                    if "error" in part:
                        raise ValueError("remote stream error")
                    for choice in part.get("choices", []):
                        text = choice.get("delta", {}).get("content")
                        if isinstance(text, str) and text:
                            if pending_digit is not None:
                                if text[0] in ("\ufe0f", "\u20e3"):
                                    characters, progress = pending_digit
                                    content = bool(characters)
                                    deadline = (
                                        started + self._first
                                        if progress is None
                                        else min(
                                            progress + self._gap,
                                            started
                                            + max(
                                                _PROGRESS_GRACE_S,
                                                characters / _WORD_CHARACTERS_PER_S,
                                            ),
                                        )
                                    )
                                    if loop.time() >= deadline:
                                        raise TimeoutError("remote reply deadline")
                                pending_digit = None
                            word_characters = sum(
                                char.isalnum()
                                and char not in _NON_LEXICAL_LETTERS
                                and not (
                                    char in "0123456789"
                                    and text[index + 1 : index + 2]
                                    in ("\ufe0f", "\u20e3")
                                )
                                for index, char in enumerate(text)
                            )
                            characters += word_characters
                            if word_characters:
                                content = True
                                previous_progress = progress
                                progress = loop.time()
                                # A following delta can select a digit as an emoji.
                                if text[-1] in "0123456789":
                                    pending_digit = (
                                        characters - 1,
                                        progress
                                        if word_characters > 1
                                        else previous_progress,
                                    )
                        finished = finished or choice.get("finish_reason") is not None
            if not (content and finished and done):
                raise ValueError("incomplete remote reply")
            headers = [
                (key, value)
                for key, value in response.headers.multi_items()
                if key.lower()
                not in {"content-encoding", "content-length", "transfer-encoding"}
            ]
            return httpx.Response(
                response.status_code, headers=headers, content=bytes(wire)
            )
        finally:
            if response is not None:
                try:
                    async with asyncio.timeout(0.25):
                        await response.aclose()
                except Exception:
                    pass

    def _request(
        self, body: bytes, extensions: dict[str, Any] | None = None
    ) -> httpx.Request:
        extensions = dict(extensions or {})
        extensions.pop("trace", None)
        extensions["timeout"] = {**extensions.get("timeout", {}), "connect": _CONNECT_S}
        return httpx.Request(
            "POST",
            self._url + "/chat/completions",
            content=body,
            headers={"content-type": "application/json", "accept": "text/event-stream"},
            extensions=extensions,
        )

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        from therapy.dialogue.dispatch import active_reply_dispatch
        from therapy.dialogue.llm_transport import trace_reply_request
        from therapy.observability.capture_policy import active_metadata_capture

        dispatch = active_reply_dispatch.get()
        remote_only = active_metadata_capture.get() is not None or (
            dispatch is not None and not dispatch.override.allow_opaque_failover
        )
        if remote_only:
            if request.method != "POST" or not request.url.path.endswith("/chat/completions"):
                raise httpx.TransportError("Remote provider route unavailable")
            try:
                body = await request.aread()
                remote = self._request(body, request.extensions)
                await trace_reply_request(remote)
                return await self._buffer(remote)
            except Exception:
                raise httpx.TransportError("Remote provider request failed") from None
        if (
            request.method != "POST"
            or not request.url.path.endswith("/chat/completions")
            or request.headers.get("x-stainless-retry-count", "0") != "0"
        ):
            return await self._local.handle_async_request(request)
        body = await request.aread()
        payload = json.loads(body)
        if not payload.get("stream"):
            return await self._local.handle_async_request(request)
        model = payload["model"]
        state = self._state(model)
        fell_back = False
        with state.claim() as file:
            if file is not None:
                if file.read(1):
                    self._start_probe(state, model)
                else:
                    try:
                        remote = self._request(body, request.extensions)
                        await trace_reply_request(remote)
                        return await self._buffer(remote)
                    except Exception:
                        file.write(b"1")
                        state.ready.clear()
                        self._start_probe(state, model)
                        _LOG.warning("remote_ollama_fallback")
                        fell_back = True
        if fell_back and self._before_request is not None:
            await self._before_request()
        return await self._local.handle_async_request(request)

    async def aclose(self) -> None:
        for task in list(self._probes):
            task.cancel()
        await asyncio.gather(*self._probes, return_exceptions=True)
        await self._health.aclose()
        await self._remote.aclose()
        await self._local.aclose()
