"""A DTLS handshake that has to retransmit says so in the structured log.

aiortc only reports a handshake retransmission as a debug line, and its logger
is held at WARNING; an ICE-connected peer whose data channel opened a full
second late (AC-12, 2026-10-10) left no trace of why.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from types import SimpleNamespace

import pytest

from therapy.observability import dtls_events

_DTLS_LOGGER = "aiortc.rtcdtlstransport"


@pytest.fixture
def emitted(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[list[tuple[str, dict[str, object]]]]:
    calls: list[tuple[str, dict[str, object]]] = []

    def record(name: str, **fields: object) -> None:
        calls.append((name, fields))

    monkeypatch.setattr(dtls_events, "emit_event", record)
    monkeypatch.setattr(dtls_events, "_installed", False)
    logger = logging.getLogger(_DTLS_LOGGER)
    level, propagate = logger.level, logger.propagate
    # A server started earlier in this worker may already have installed the
    # real handler; left in place it would emit every line a second time.
    prior = [
        handler
        for handler in logger.handlers
        if isinstance(handler, dtls_events.DtlsHandshakeHandler)
    ]
    for handler in prior:
        logger.removeHandler(handler)
    yield calls
    for handler in list(logger.handlers):
        if isinstance(handler, dtls_events.DtlsHandshakeHandler):
            logger.removeHandler(handler)
    for handler in prior:
        logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = propagate


def _log(message: str, *args: object) -> None:
    logging.getLogger(_DTLS_LOGGER).debug(
        f"RTCDtlsTransport(%s) {message}", "client", *args
    )


def test_handshake_retransmissions_and_completion_become_events(
    emitted: list[tuple[str, dict[str, object]]],
) -> None:
    dtls_events.install_dtls_handshake_events()
    dtls_events.install_dtls_handshake_events()

    _log("x DTLS handling timeout")
    _log("- DTLS handshake complete")
    _log("x DTLS handshake failed (connection error)")
    _log("x RTP parsing failed: %s", "noise")

    outcomes = [
        fields["outcome"] for name, fields in emitted if name == "voice.dtls_handshake"
    ]
    assert outcomes == ["retransmit", "complete", "failed"], emitted
    assert all(fields["operation"] == "client" for _, fields in emitted), emitted


class _Transport:
    def __init__(self) -> None:
        self.state = "new"
        self.handlers: list[Callable[[], None]] = []

    def on(self, event: str, handler: Callable[[], None]) -> None:
        assert event == "statechange"
        self.handlers.append(handler)

    def move_to(self, state: str) -> None:
        self.state = state
        for handler in self.handlers:
            handler()


def test_transport_states_keep_their_peer_trace_and_transport_identity(
    emitted: list[tuple[str, dict[str, object]]],
) -> None:
    sctp = _Transport()
    audio = _Transport()
    peer = SimpleNamespace(
        sctp=SimpleNamespace(transport=sctp),
        getTransceivers=lambda: [
            SimpleNamespace(sender=SimpleNamespace(transport=sctp)),
            SimpleNamespace(sender=SimpleNamespace(transport=audio)),
        ],
    )
    trace_id = "1" * 32
    dtls_events.observe_dtls_transports(peer, pc_id="peer-a", trace_id=trace_id)
    sctp.move_to("connected")
    audio.move_to("closed")

    assert [
        (name, fields["transport_id"], fields["operation"], fields["outcome"])
        for name, fields in emitted
    ] == [
        ("voice.dtls_transport", 1, "observed", "new"),
        ("voice.dtls_transport", 2, "observed", "new"),
        ("voice.dtls_transport", 1, "statechange", "connected"),
        ("voice.dtls_transport", 2, "statechange", "closed"),
    ]
    assert all(fields["pc_id"] == "peer-a" for _, fields in emitted)
    assert all(
        isinstance(context, dtls_events.TraceContext) and context.trace_id == trace_id
        for _, fields in emitted
        for context in [fields["trace_context"]]
    )


def test_a_temporary_worker_transport_rebinding_is_observed(
    emitted: list[tuple[str, dict[str, object]]],
) -> None:
    class Binding:
        def __init__(self, transport: _Transport) -> None:
            self.transport = transport

        def setTransport(self, transport: _Transport) -> None:
            self.transport = transport

    primary = _Transport()
    temporary = _Transport()
    sender = Binding(primary)
    peer = SimpleNamespace(
        sctp=Binding(primary),
        getTransceivers=lambda: [SimpleNamespace(sender=sender)],
    )
    dtls_events.observe_dtls_transports(peer, pc_id="peer-a", trace_id="1" * 32)
    sender.setTransport(temporary)
    # aiortc stop while "new" need not emit any state transition.
    sender.setTransport(primary)
    primary.move_to("connected")

    replacements = [
        fields["transport_id"]
        for name, fields in emitted
        if name == "voice.dtls_transport" and fields["operation"] == "binding_changed"
    ]
    assert replacements == [2, 1]
