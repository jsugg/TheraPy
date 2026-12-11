"""DTLS certificates for new peers, made before they are needed and off the loop.

aiortc makes a certificate for every peer connection in its constructor
(`RTCPeerConnection.__init__` -> `RTCCertificate.generateCertificate`): an EC
P-256 key and a self-signed X.509 certificate, and on the first call of the
process also the import of cryptography's OpenSSL backend. pipecat builds that
peer on the event loop while it negotiates, so all of it ran inside the answer
leg: 14 ms in a quiet run and up to 284 ms in a loaded one (R-B profile).

The certificate carries no connection state, so it can be made earlier. A pool
of `POOL_SIZE` is filled in the serving process before it accepts offers, and
topped up off the loop once an answer has been sent. Each certificate goes to
exactly one connection and never comes back, so every peer keeps a fingerprint
of its own; one made by another process (a fork) or more than `MAX_AGE_S` ago
is never served. An empty pool makes one inline, which is aiortc's own path.
"""

from __future__ import annotations

import os
import threading
import time
from collections import deque
from collections.abc import Callable
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from aiortc.rtcdtlstransport import RTCCertificate

#: Certificates kept ready: one for the next connection and one for a quick
#: reconnect, which arrives before the refill after the first has finished.
POOL_SIZE: Final = 2
#: Hygiene, not validity: aiortc's certificates are valid for 30 days.
MAX_AGE_S: Final = 3600.0

_ready: deque[tuple[float, int, RTCCertificate]] = deque()
_fill_lock = threading.Lock()
#: aiortc's own `generateCertificate`, bound to `RTCCertificate`; set by `install`.
_make: Callable[[], RTCCertificate] | None = None


def install() -> None:
    """Serve aiortc's per-peer certificates from the pool. Idempotent."""
    global _make
    if _make is not None:
        return
    from aiortc.rtcdtlstransport import RTCCertificate

    make = RTCCertificate.generateCertificate
    _make = make

    def generate(cls: type[RTCCertificate]) -> RTCCertificate:
        if cls is RTCCertificate:
            ready = _take()
            if ready is not None:
                return ready
        return make.__func__(cls)

    RTCCertificate.generateCertificate = classmethod(generate)  # type: ignore[method-assign, assignment]


def _take() -> RTCCertificate | None:
    """The next servable certificate, removed from the pool; never returned."""
    pid = os.getpid()
    now = time.monotonic()
    while True:
        try:
            made_at, made_by, certificate = _ready.popleft()
        except IndexError:
            return None
        if made_by == pid and now - made_at <= MAX_AGE_S:
            return certificate


def fill() -> None:
    """Top the pool up to `POOL_SIZE`, in the calling thread; never the loop's."""
    if _make is None:
        return
    with _fill_lock:
        pid = os.getpid()
        now = time.monotonic()
        while _ready and (_ready[0][1] != pid or now - _ready[0][0] > MAX_AGE_S):
            _ready.popleft()
        while len(_ready) < POOL_SIZE:
            _ready.append((time.monotonic(), pid, _make()))


def prewarm() -> None:
    """Before the process accepts offers: load the OpenSSL backend and fill.

    Synchronous on purpose. A first import still running in a background
    thread when the first offer arrives would hold the module's import lock,
    and the loop would wait on it for the rest of the import.
    """
    from cryptography.hazmat.backends import default_backend

    default_backend()
    install()
    fill()


def ready_count() -> int:
    """How many certificates are waiting; for tests and diagnostics."""
    return len(_ready)
