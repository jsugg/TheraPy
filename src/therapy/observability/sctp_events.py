"""Make every data-channel retransmission say how late its timer fired.

aiortc arms its retransmission timer (T3) with ``call_later(self._rto, …)`` and
reports an expiry only as a debug line. A lost chunk was retransmitted 1.2 s
after the original with a 0.4 s RTO floor (AC-12, `.e2e-tmp/losshunt-1.pcap`),
and nothing could say whether the timer was armed late or fired late — a busy
event loop and a restarted timer need different fixes. Only expiries are
reported, so an association that never retransmits pays nothing.
"""

from __future__ import annotations

import functools
import threading
from collections.abc import Callable
from typing import Any

from therapy.observability.logging import emit_event

_ARMED = "_therapy_t3_armed"
_install_lock = threading.Lock()
_installed: set[type] = set()


def _stamp(method: Callable[[Any], None]) -> Callable[[Any], None]:
    @functools.wraps(method)
    def armed(self: Any) -> None:
        method(self)
        setattr(self, _ARMED, (self._loop.time(), float(self._rto)))  # noqa: SLF001

    return armed


def _report(method: Callable[[Any], None]) -> Callable[[Any], None]:
    @functools.wraps(method)
    def expired(self: Any) -> None:
        stamped = getattr(self, _ARMED, None)
        if stamped is not None:
            armed_at, rto = stamped
            waited = self._loop.time() - armed_at  # noqa: SLF001
            emit_event(
                "voice.sctp_retransmit",
                component="voice",
                operation="t3",
                outcome="expired",
                duration_ms=round(waited * 1000, 1),
                phase_ms=f"rto={rto * 1000:.0f},late={max(0.0, waited - rto) * 1000:.0f}",
            )
        method(self)

    return expired


def observe_retransmissions(transport_class: type) -> None:
    """Idempotently wrap a transport class's T3 arm and expiry methods."""
    with _install_lock:
        if transport_class in _installed:
            return
        wrappers = {"_t3_start": _stamp, "_t3_restart": _stamp, "_t3_expired": _report}
        for name, wrap in wrappers.items():
            setattr(transport_class, name, wrap(getattr(transport_class, name)))
        _installed.add(transport_class)


def install_sctp_retransmission_events() -> None:
    """Route aiortc's data-channel retransmissions into structured events."""
    from aiortc.rtcsctptransport import RTCSctpTransport

    observe_retransmissions(RTCSctpTransport)
