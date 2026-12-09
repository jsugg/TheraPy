"""Turn aiortc's DTLS handshake debug lines into structured events.

aiortc reports a handshake retransmission only as a debug line
("x DTLS handling timeout"), and the `aiortc` logger is held at WARNING, so a
peer whose data channel opened a full DTLS retransmission timeout late left no
trace of why (AC-12, 2026-10-10). Only the handshake lines become events; the
transport's other debug output stays discarded, and its warnings still reach
the `aiortc` logger's normal path.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections.abc import Callable, Iterable
from typing import Protocol, cast

from therapy.observability.context import TraceContext, new_span_id
from therapy.observability.logging import emit_event

_DTLS_LOGGER = "aiortc.rtcdtlstransport"
_OUTCOMES = (
    ("x DTLS handling timeout", "retransmit"),
    ("- DTLS handshake complete", "complete"),
    ("x DTLS handshake failed", "failed"),
)

_install_lock = threading.Lock()
_installed = False


class DtlsHandshakeHandler(logging.Handler):
    """Emit `voice.dtls_handshake` for handshake lines; pass warnings upward."""

    def emit(self, record: logging.LogRecord) -> None:
        if record.levelno >= logging.WARNING:
            logging.getLogger("aiortc").handle(record)
            return
        message = record.getMessage()
        for marker, outcome in _OUTCOMES:
            if marker in message:
                role = (
                    record.args[0]
                    if isinstance(record.args, tuple) and record.args
                    else None
                )
                emit_event(
                    "voice.dtls_handshake",
                    component="voice",
                    operation=role if isinstance(role, str) else "unknown",
                    outcome=outcome,
                )
                return


def install_dtls_handshake_events() -> None:
    """Idempotently route the DTLS transport's handshake lines into events."""
    global _installed
    with _install_lock:
        if _installed:
            return
        logger = logging.getLogger(_DTLS_LOGGER)
        logger.setLevel(logging.DEBUG)
        logger.propagate = False
        logger.addHandler(DtlsHandshakeHandler())
        _installed = True


class _TransportBinding(Protocol):
    setTransport: Callable[[object], None]


def observe_dtls_transports(pc: object, *, pc_id: str, trace_id: str) -> None:
    """Observe the negotiated peer's DTLS transports before exposing its answer."""
    sctp = getattr(pc, "sctp", None)
    data_transport: object = getattr(sctp, "transport", None)
    bindings: list[object] = [sctp]
    get_transceivers = getattr(pc, "getTransceivers", None)
    if callable(get_transceivers):
        for transceiver in cast("Iterable[object]", get_transceivers()):
            bindings.extend(
                getattr(transceiver, name, None) for name in ("sender", "receiver")
            )

    transports: list[object] = []
    context = TraceContext(trace_id, new_span_id())
    pid = os.getpid()

    def report(operation: str, outcome: str, transport_id: int) -> None:
        emit_event(
            "voice.dtls_transport",
            component="voice",
            operation=operation,
            outcome=outcome,
            pc_id=pc_id,
            pid=pid,
            transport_id=transport_id,
            monotonic_ns=time.monotonic_ns(),
            trace_context=context,
        )

    def register(transport: object) -> int:
        # Reserve ID 1 for SCTP even if this peer has no data channel.
        start = 1 if data_transport is not None else 2
        for identity, prior in enumerate(transports, start):
            if prior is transport:
                return identity
        identity = start + len(transports)
        transports.append(transport)

        def report_state(operation: str) -> None:
            state: object = getattr(transport, "state", None)
            if isinstance(state, str):
                report(operation, state, identity)

        on = getattr(transport, "on", None)
        if callable(on):
            on("statechange", lambda: report_state("statechange"))
            report_state("observed")
        return identity

    def watch_binding(binding: object) -> None:
        initial: object = getattr(binding, "transport", None)
        if initial is not None:
            register(initial)
        set_transport = getattr(binding, "setTransport", None)
        if not callable(set_transport):
            return

        def rebind(transport: object) -> None:
            previous: object = getattr(binding, "transport", None)
            set_transport(transport)
            current: object = getattr(binding, "transport", None)
            if current is not previous:
                report("binding_changed", "replaced", register(current))

        cast("_TransportBinding", binding).setTransport = rebind

    for binding in bindings:
        watch_binding(binding)
