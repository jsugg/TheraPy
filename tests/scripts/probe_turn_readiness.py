#!/usr/bin/env python3
"""Plan, or explicitly send one STUN Binding request to each local TURN listener.

This checks unauthenticated STUN responses, not TURN allocation or RTC relaying.
Default/help/plan create no sockets, generate no transactions and read no clock.
"""

from __future__ import annotations

import argparse
import json
import math
import socket
import struct
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, TypeVar

HOST = "127.0.0.1"
MAGIC_COOKIE = 0x2112A442
MAX_BODY_BYTES = 65532  # largest four-byte-aligned 16-bit STUN body length
MAX_RESPONSE_BYTES = 20 + MAX_BODY_BYTES
DEFAULT_TIMEOUT_S = 2.0
_T = TypeVar("_T")


@dataclass(frozen=True)
class Endpoint:
    protocol: str
    port: int


ENDPOINTS = tuple(
    Endpoint(protocol, port) for port in (3478, 3479) for protocol in ("udp", "tcp")
)


class SocketLike(Protocol):
    def settimeout(self, value: float, /) -> None: ...
    def connect(self, address: tuple[str, int], /) -> None: ...
    def send(self, data: bytes, /) -> int: ...
    def sendall(self, data: bytes, /) -> None: ...
    def recv(self, size: int, /) -> bytes: ...
    def close(self) -> None: ...


class StunProtocolError(ValueError):
    """The returned bytes are not this request's complete Binding success."""


def _transaction_bytes(size: int) -> bytes:
    from secrets import token_bytes

    return token_bytes(size)


_CHECKS = (
    "connected",
    "request_sent",
    "header_size",
    "response_type",
    "cookie",
    "transaction",
    "declared_length",
    "frame_size",
    "attributes",
    "socket_closed",
)


def _header(frame: bytes, transaction: bytes, checks: dict[str, bool | None]) -> int:
    checks["header_size"] = len(frame) == 20
    if not checks["header_size"]:
        raise StunProtocolError("short STUN header")
    kind, length, cookie, returned_transaction = struct.unpack("!HHI12s", frame)
    checks.update(
        response_type=kind == 0x0101,
        cookie=cookie == MAGIC_COOKIE,
        transaction=returned_transaction == transaction,
        declared_length=length <= MAX_BODY_BYTES and length % 4 == 0,
    )
    for name in ("response_type", "cookie", "transaction", "declared_length"):
        if not checks[name]:
            raise StunProtocolError("invalid STUN " + name)
    return length


def _attributes(body: bytes) -> bool:
    offset = 0
    while offset < len(body):
        if len(body) - offset < 4:
            return False
        length = struct.unpack_from("!H", body, offset + 2)[0]
        offset += 4 + ((length + 3) & ~3)
        if offset > len(body):
            return False
    return True


def _error(error: Exception) -> dict[str, str]:
    return {"type": type(error).__name__, "message": str(error)[:250]}


def probe_endpoint(
    endpoint: Endpoint,
    *,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    socket_factory: Callable[[int, int], SocketLike] = socket.socket,
    clock: Callable[[], float] = time.monotonic,
    transaction_factory: Callable[[int], bytes] = _transaction_bytes,
) -> dict[str, Any]:
    """One logical request, one absolute connect/send/read deadline, always close.

    Null checks were not observed. A close failure remains separate from the
    primary error. TCP reads are sized to one bounded frame; UDP is connected
    to the probed peer and its entire datagram must be exactly one STUN frame.
    """
    checks: dict[str, bool | None] = {name: None for name in _CHECKS}
    result: dict[str, Any] = dict(
        protocol=endpoint.protocol,
        port=endpoint.port,
        ok=False,
        checks=checks,
        duration_ms=None,
        error=None,
        cleanup_error=None,
    )
    channel: SocketLike | None = None
    started: float | None = None
    deadline: float | None = None
    try:
        started = clock()
        if not math.isfinite(timeout_s) or not 0 < timeout_s <= 30:
            raise ValueError("timeout must be positive and at most 30 seconds")
        deadline = started + timeout_s
        transaction = transaction_factory(12)
        if len(transaction) != 12:
            raise ValueError("STUN transaction must contain exactly 12 random bytes")
        if endpoint.protocol not in ("udp", "tcp"):
            raise ValueError("unsupported endpoint protocol")
        request = struct.pack("!HHI12s", 0x0001, 0, MAGIC_COOKIE, transaction)

        def remaining() -> float:
            assert deadline is not None
            left = deadline - clock()
            if left <= 0:
                raise TimeoutError("endpoint absolute deadline exceeded")
            return left

        remaining()
        channel = socket_factory(
            socket.AF_INET,
            socket.SOCK_DGRAM if endpoint.protocol == "udp" else socket.SOCK_STREAM,
        )
        active = channel

        def perform(call: Callable[[], _T]) -> _T:
            active.settimeout(remaining())
            value = call()
            remaining()  # a late wake/read cannot admit bytes beyond the bound
            return value

        perform(lambda: active.connect((HOST, endpoint.port)))
        checks["connected"] = True
        if endpoint.protocol == "udp":
            sent = perform(lambda: active.send(request))
            checks["request_sent"] = sent == len(request)
            if not checks["request_sent"]:
                raise OSError("short UDP request send")
        else:
            perform(lambda: active.sendall(request))
            checks["request_sent"] = True

        def receive_exact(size: int, check: str) -> bytes:
            chunks = bytearray()
            while len(chunks) < size:
                needed = size - len(chunks)
                chunk = perform(lambda needed=needed: active.recv(needed))
                if not chunk:
                    checks[check] = False
                    raise EOFError("TCP EOF before complete STUN " + check)
                if len(chunk) > needed:
                    checks[check] = False
                    raise StunProtocolError(
                        "socket read exceeded requested frame bound"
                    )
                chunks.extend(chunk)
            return bytes(chunks)

        if endpoint.protocol == "udp":
            frame = perform(lambda: active.recv(MAX_RESPONSE_BYTES + 1))
            if len(frame) > MAX_RESPONSE_BYTES:
                checks["frame_size"] = False
                raise StunProtocolError("STUN datagram exceeds protocol size")
            length = _header(frame[:20], transaction, checks)
            checks["frame_size"] = len(frame) == 20 + length
            if not checks["frame_size"]:
                raise StunProtocolError("truncated or trailing STUN datagram bytes")
            body = frame[20:]
        else:
            header = receive_exact(20, "header_size")
            length = _header(header, transaction, checks)
            body = receive_exact(length, "frame_size")
            checks["frame_size"] = True
        checks["attributes"] = _attributes(body)
        if not checks["attributes"]:
            raise StunProtocolError("malformed STUN attribute framing")
    except Exception as error:
        result["error"] = _error(error)
    finally:
        if channel is not None:
            try:
                channel.close()
                checks["socket_closed"] = True
            except Exception as error:
                checks["socket_closed"] = False
                result["cleanup_error"] = _error(error)
                if result["error"] is None:
                    result["error"] = result["cleanup_error"]
        if started is not None:
            try:
                ended = clock()
                elapsed = ended - started
                if not math.isfinite(elapsed) or elapsed < 0:
                    raise ValueError("monotonic elapsed time unavailable")
                result["duration_ms"] = elapsed * 1000
                if (
                    deadline is not None
                    and ended >= deadline
                    and result["error"] is None
                ):
                    result["error"] = _error(
                        TimeoutError("endpoint absolute deadline exceeded")
                    )
            except Exception as error:
                if result["error"] is None:
                    result["error"] = _error(error)
    result["ok"] = result["error"] is None and all(
        value is True for value in checks.values()
    )
    return result


def probe_matrix(
    *,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    socket_factory: Callable[[int, int], SocketLike] = socket.socket,
    clock: Callable[[], float] = time.monotonic,
    transaction_factory: Callable[[int], bytes] = _transaction_bytes,
) -> dict[str, Any]:
    results = [
        probe_endpoint(
            endpoint,
            timeout_s=timeout_s,
            socket_factory=socket_factory,
            clock=clock,
            transaction_factory=transaction_factory,
        )
        for endpoint in ENDPOINTS
    ]
    return dict(
        mode="turn-readiness",
        executed=True,
        host=HOST,
        timeout_s=timeout_s,
        results=results,
        ok=all(result["ok"] for result in results),
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--execute",
        action="store_true",
        help="send exactly one STUN request to each fixed endpoint",
    )
    parser.add_argument(
        "--plan",
        action="store_true",
        help="print bounds and matrix without executing, the default",
    )
    parser.add_argument("--timeout-s", type=float, default=DEFAULT_TIMEOUT_S)
    args = parser.parse_args(argv)
    if not math.isfinite(args.timeout_s) or not 0 < args.timeout_s <= 30:
        parser.error("timeout must be positive and at most 30 seconds")
    if not args.execute or args.plan:
        payload = dict(
            mode="turn-readiness",
            executed=False,
            host=HOST,
            timeout_s=args.timeout_s,
            requests_per_endpoint=1,
            max_response_bytes=MAX_RESPONSE_BYTES,
            deadline="absolute per endpoint across connect/send/read/close",
            results=[
                dict(protocol=endpoint.protocol, port=endpoint.port)
                for endpoint in ENDPOINTS
            ],
        )
    else:
        payload = probe_matrix(timeout_s=args.timeout_s)
    print(json.dumps(payload, sort_keys=True))
    return 0 if not args.execute or args.plan or payload["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
