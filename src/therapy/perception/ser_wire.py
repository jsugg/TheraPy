"""Local SER control and binary PCM frames, bounded before body allocation."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping
from pathlib import Path
from types import TracebackType
from typing import Any, Final, Self, cast

from therapy.inference.protocol import Frame, ProtocolError, read_frame, write_frame

type TurnKey = tuple[str, str, str, str]
RATE: Final = 16_000
HOP_BYTES: Final = 2 * 5_120
FIRST_HOP_BYTES: Final = HOP_BYTES + 2 * 80  # SER's frontend also needs 80 samples of left context
MAX_PUSH_BYTES: Final = 64 * 1024
MAX_AUDIO_BYTES: Final = 2 * RATE * 120
MAX_RECORD_BYTES: Final = 2 * 1024 * 1024
_OPERATIONS = {"hello", "open", "push_pcm", "accepted_end", "claim", "result", "fallback", "cancel"}


def validate_request(header: Mapping[str, object], pcm: bytes) -> None:
    op = header.get("op")
    if not isinstance(op, str) or op not in _OPERATIONS:
        raise ValueError("invalid SER operation")
    if op != "hello":
        key = header.get("key")
        if (
            not isinstance(key, (list, tuple))
            or len(cast(list[object], key)) != 4
            or not all(isinstance(field, str) and 0 < len(field) <= 256 for field in cast(list[object], key))
        ):
            raise ValueError("invalid SER key")
    if op in {"push_pcm", "fallback"}:
        limit = MAX_PUSH_BYTES if op == "push_pcm" else MAX_AUDIO_BYTES
        if not 0 < len(pcm) <= limit or len(pcm) % 2:
            raise ValueError("invalid SER audio")
    elif pcm:
        raise ValueError("unexpected SER payload")
    cancel_with_proof = op == "cancel" and any(field in header for field in ("rate", "samples", "digest"))
    if op in {"open", "accepted_end", "claim", "fallback"} or cancel_with_proof:
        if header.get("rate") != RATE:
            raise ValueError("invalid SER rate")
    if op == "push_pcm" and (type(header.get("seq")) is not int or cast(int, header["seq"]) < 0):
        raise ValueError("invalid SER sequence")
    if "queued_at" in header:
        stamp = header["queued_at"]
        if (
            op != "push_pcm"
            or not isinstance(stamp, (int, float))
            or isinstance(stamp, bool)
            or not 0 <= stamp <= 2**53
        ):
            raise ValueError("invalid SER queue timestamp")
    if op in {"claim", "accepted_end"} or cancel_with_proof:
        digest = header.get("digest")
        samples = header.get("samples")
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(c not in "0123456789abcdef" for c in digest)
            or type(samples) is not int
            or not 0 < samples <= MAX_AUDIO_BYTES // 2
        ):
            raise ValueError("invalid SER proof")
    hint = header.get("language")
    if hint is not None and (not isinstance(hint, str) or not 0 < len(hint) <= 32):
        raise ValueError("invalid SER language")


def validate_reply(header: Mapping[str, object], payload: bytes) -> None:
    if not isinstance(header.get("state"), str) or len(payload) > MAX_RECORD_BYTES:
        raise ValueError("invalid SER reply")
    if bool(payload) != (header["state"] == "result"):
        raise ValueError("invalid SER result")


def _request_limit(header: Mapping[str, object]) -> int:
    if header.get("op") == "fallback":
        return MAX_AUDIO_BYTES
    return MAX_PUSH_BYTES if header.get("op") == "push_pcm" else 0


async def read_request(reader: asyncio.StreamReader) -> Frame:
    return await read_frame(reader, validator=validate_request, max_payload_bytes=_request_limit)


async def send_reply(writer: asyncio.StreamWriter, reply: dict[str, Any]) -> None:
    record = reply.get("record")
    body = json.dumps(record, allow_nan=False, separators=(",", ":")).encode() if record is not None else b""
    header = {k: v for k, v in reply.items() if k != "record"}
    await write_frame(writer, header, body, validator=validate_reply)


class SerClient:
    """A persistent connection owns its open streams and uncollected claims."""

    def __init__(self, path: str | Path, *, timeout_s: float = 30.0) -> None:
        self.path = path
        self.timeout_s = timeout_s
        self._io: tuple[asyncio.StreamReader, asyncio.StreamWriter] | None = None
        self._lock = asyncio.Lock()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc: TracebackType | BaseException | type[BaseException] | None) -> None:
        await self.aclose()

    async def request(
        self,
        op: str,
        key: TurnKey | None = None,
        *,
        pcm: bytes = b"",
        **fields: object,
    ) -> dict[str, Any]:
        async with self._lock:
            try:
                async with asyncio.timeout(self.timeout_s):
                    if self._io is None:
                        self._io = await asyncio.open_unix_connection(self.path)
                    reader, writer = self._io
                    await write_frame(
                        writer, {"op": op, "key": key, **fields}, pcm, validator=validate_request
                    )
                    frame = await read_frame(
                        reader, validator=validate_reply, max_payload_bytes=MAX_RECORD_BYTES
                    )
                    reply = dict(frame.header)
                    if frame.payload:
                        reply["record"] = json.loads(frame.payload)
                    return reply
            except BaseException:
                await self.aclose()
                raise

    async def hello(self) -> dict[str, Any]:
        async with self:
            return await self.request("hello")

    async def aclose(self) -> None:
        io, self._io = self._io, None
        if io is not None:
            writer = io[1]
            if self._lock.locked():
                # A cancelled request may still have megabytes buffered locally.
                # A graceful close would flush all of it before observing EOF.
                writer.transport.abort()
                return
            writer.close()
            try:
                async with asyncio.timeout(min(self.timeout_s, 0.25)):
                    await writer.wait_closed()
            except (OSError, ProtocolError):
                writer.transport.abort()
            except asyncio.CancelledError:
                writer.transport.abort()
                raise
