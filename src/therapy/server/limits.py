"""Per-client rate and server-wide in-flight bounds on the anonymous expensive routes.

Each bounded route belongs to a group with a token bucket per client address
(`THERAPY_RATE_<GROUP>` = "<burst>/<seconds>": a full bucket holds `burst`
requests and refills at `burst/seconds` per second) and, where the work itself
is what costs, a ceiling on how many run at once across every client
(`THERAPY_INFLIGHT_<GROUP>`). Settings are read when the app starts; a
malformed one fails startup.

The client address is the direct peer, unless that peer is one of
`THERAPY_TRUSTED_PROXIES` (default: the Compose ingress peer, `172.18.0.1`). Use
the last `X-Forwarded-For` hop, which is the address the proxy set or appended. Every
`X-Forwarded-For` line is joined with "," in arrival order, split on ",", and
the last non-empty element must be a bare IP address, or the peer is used.
IPv6 clients are keyed by their /64.
"""

from __future__ import annotations

import ipaddress
import math
import re
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

from starlette.responses import JSONResponse

if TYPE_CHECKING:
    from starlette.types import ASGIApp, Receive, Scope, Send

_Network = ipaddress.IPv4Network | ipaddress.IPv6Network

_DEFAULTS: Mapping[str, tuple[str, str | None]] = {
    "offer": ("120/120", "16"),
    "turn": ("30/60", "4"),
    "research": ("30/1800", "2"),
    "session_work": ("30/60", None),
}

_ROUTES: tuple[tuple[str, re.Pattern[str], str], ...] = (
    ("POST", re.compile(r"/api/offer"), "offer"),
    ("POST", re.compile(r"/api/turn"), "turn"),
    ("POST", re.compile(r"/api/research/ingest"), "research"),
    ("POST", re.compile(r"/api/research/[^/]+/reindex"), "research"),
    ("PATCH", re.compile(r"/api/research/[^/]+/blocks/[^/]+"), "research"),
    ("POST", re.compile(r"/api/sessions/[^/]+/voice-retry"), "session_work"),
    ("POST", re.compile(r"/api/sessions/[^/]+/finalize"), "session_work"),
)

_TRUSTED_DEFAULT = "172.18.0.1/32"
_MAX_CLIENTS = 4096
_BUSY_RETRY_AFTER_S = 5

_clock: Callable[[], float] = time.monotonic


@dataclass(frozen=True)
class Rate:
    burst: int
    seconds: float


@dataclass
class _Bucket:
    tokens: float
    at: float


class Limits:
    def __init__(
        self,
        rates: Mapping[str, Rate],
        inflight: Mapping[str, int],
        trusted: tuple[_Network, ...],
    ) -> None:
        self.rates = dict(rates)
        self.inflight = dict(inflight)
        self.trusted = trusted
        self._buckets: OrderedDict[tuple[str, str], _Bucket] = OrderedDict()
        self._running: dict[str, int] = dict.fromkeys(self.inflight, 0)

    def client_key(self, scope: Scope) -> str:
        client = scope.get("client")
        peer = str(client[0]) if client else _unix_socket_peer(scope)
        address = _address(peer)
        if address is not None and any(address in net for net in self.trusted):
            forwarded = ",".join(
                value.decode("latin-1")
                for name, value in scope.get("headers", ())
                if name == b"x-forwarded-for"
            )
            hops = [hop.strip() for hop in forwarded.split(",") if hop.strip()]
            hop = _address(hops[-1]) if hops else None
            if hop is not None:
                address = hop
        if address is None:
            return peer
        if address.version == 6:
            return str(ipaddress.ip_network(f"{address}/64", strict=False))
        return str(address)

    def retry_after(self, group: str, key: str) -> int | None:
        """Take a token; None if granted, else whole seconds until one is due."""
        rate = self.rates[group]
        now = _clock()
        refill = rate.burst / rate.seconds
        bucket = self._buckets.pop((group, key), None)
        if bucket is None:
            bucket = _Bucket(float(rate.burst), now)
        else:
            elapsed = max(0.0, now - bucket.at)
            bucket = _Bucket(
                min(float(rate.burst), bucket.tokens + elapsed * refill), now
            )
        self._buckets[(group, key)] = bucket
        while len(self._buckets) > _MAX_CLIENTS:
            self._buckets.popitem(last=False)
        if bucket.tokens >= 1:
            bucket.tokens -= 1
            return None
        return max(1, math.ceil((1 - bucket.tokens) / refill))

    def enter(self, group: str) -> bool:
        ceiling = self.inflight.get(group)
        if ceiling is None:
            return True
        if self._running[group] >= ceiling:
            return False
        self._running[group] += 1
        return True

    def leave(self, group: str) -> None:
        if group in self.inflight:
            self._running[group] -= 1


def _unix_socket_peer(scope: Scope) -> str:
    """Trusted direct TCP peer forwarded by a local Unix-socket ingress.

    Only consulted when ASGI `scope['client']` is empty/None (Unix domain socket),
    so direct TCP clients can never spoof `X-Therapy-Peer`.
    """
    values = [
        value.decode("latin-1").strip()
        for name, value in scope.get("headers", ())
        if name == b"x-therapy-peer"
    ]
    if len(values) != 1:
        return ""
    candidate = values[0]
    return candidate if _address(candidate) is not None else ""


def _address(text: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    try:
        address = ipaddress.ip_address(text)
    except ValueError:
        return None
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
        return address.ipv4_mapped
    return address


def _rate(name: str, text: str) -> Rate:
    burst, sep, seconds = text.partition("/")
    try:
        parsed = Rate(int(burst), float(seconds)) if sep else None
    except ValueError:
        parsed = None
    if parsed is None or parsed.burst < 1 or not 0 < parsed.seconds < math.inf:
        raise ValueError(f"{name} must be '<burst>/<seconds>', got {text!r}")
    return parsed


def _ceiling(name: str, text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        value = 0
    if value < 1:
        raise ValueError(f"{name} must be a whole number of at least 1, got {text!r}")
    return value


def load(environ: Mapping[str, str]) -> Limits:
    rates: dict[str, Rate] = {}
    inflight: dict[str, int] = {}
    for group, (rate, ceiling) in _DEFAULTS.items():
        name = f"THERAPY_RATE_{group.upper()}"
        rates[group] = _rate(name, environ.get(name, rate))
        name = f"THERAPY_INFLIGHT_{group.upper()}"
        value = environ.get(name, ceiling)
        if value is not None:
            inflight[group] = _ceiling(name, value)
    name = "THERAPY_TRUSTED_PROXIES"
    try:
        trusted = tuple(
            ipaddress.ip_network(part.strip(), strict=False)
            for part in environ.get(name, _TRUSTED_DEFAULT).split(",")
            if part.strip()
        )
    except ValueError as exc:
        raise ValueError(f"{name} must list IP networks: {exc}") from None
    return Limits(rates, inflight, trusted)


def _group(method: str, path: str) -> str | None:
    for route_method, pattern, group in _ROUTES:
        if method == route_method and pattern.fullmatch(path):
            return group
    return None


class ExpensiveRouteGuard:
    """Refuse a client past its rate (429) or new work past the ceiling (503)."""

    def __init__(self, app: ASGIApp, limits: Callable[[], Limits | None]) -> None:
        self.app = app
        self.limits = limits

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        limits = self.limits() if scope["type"] == "http" else None
        group = (
            _group(str(scope.get("method", "")), str(scope.get("path", "")))
            if limits is not None
            else None
        )
        if limits is None or group is None:
            await self.app(scope, receive, send)
            return
        wait = limits.retry_after(group, limits.client_key(scope))
        if wait is not None:
            await JSONResponse(
                {"detail": "Too many requests"},
                status_code=429,
                headers={"Retry-After": str(wait)},
            )(scope, receive, send)
            return
        if not limits.enter(group):
            await JSONResponse(
                {
                    "detail": {
                        "reason": "busy",
                        "message": "The server is at its limit of work in progress.",
                    }
                },
                status_code=503,
                headers={"Retry-After": str(_BUSY_RETRY_AFTER_S)},
            )(scope, receive, send)
            return
        try:
            await self.app(scope, receive, send)
        finally:
            limits.leave(group)
