"""Transport failure evidence says what connected and what never did.

The field failure is a half-open peer: ICE and DTLS reached a TURN relay, but
SCTP and the data channel never followed. A generic ``failed`` counter cannot
distinguish that from signaling, relay, or permission failures. These tests
pin one privacy-safe snapshot at the recovery deadline and one at the healthy
inverse, with every value constrained to a closed enum.
"""

from __future__ import annotations

import pytest

from tests.suites.dom.harness import AppHarness

pytestmark = pytest.mark.dom


def _plan_stats(
    app: AppHarness,
    *,
    dtls: str,
    sctp: str | None,
    candidate: str,
    relay_protocol: str | None,
) -> None:
    """Arm the next peer with transport-only stats and no network identifiers."""
    app.page.evaluate(
        """([dtls, sctp, candidate, relayProtocol]) => window.__rtc.planStats({
            transport: { dtlsState: dtls },
            sctpState: sctp,
            localCandidate: {
                candidateType: candidate,
                ...(relayProtocol === null ? {} : { relayProtocol }),
            },
        })""",
        [dtls, sctp, candidate, relay_protocol],
    )


def _probes(app: AppHarness) -> list[dict[str, object]]:
    """Return only the transport snapshots from all posted telemetry batches."""
    return [
        event
        for event in app.telemetry_events
        if event.get("name") == "transport_probe"
    ]


def _flush(app: AppHarness) -> None:
    """Let the probe microtask enqueue, then await the existing batch sender."""
    app.page.evaluate(
        """async () => {
            await Promise.resolve();
            await window.telemetry.flush();
        }"""
    )


@pytest.mark.fake_clock
def test_half_open_recovery_deadline_emits_failed_transport_probe(
    app: AppHarness,
) -> None:
    """ICE and DTLS connect, SCTP stalls: the settled failure preserves that split.

    The first peer starts recovery. Its retry reaches peer-level connected over
    a TCP TURN relay, but the channel remains connecting until the budget ends.
    The emitted sample must describe that exact abandoned peer, not the dead
    predecessor and not the state after close mutated it.
    """
    app.start_conversation()
    app.drive("failed")
    _plan_stats(
        app,
        dtls="connected",
        sctp="connecting",
        candidate="relay",
        relay_protocol="tcp",
    )
    app.fast_forward(1)
    app.page.wait_for_function(
        "() => window.__rtc.peers.length >= 2 && connectionAttempt === null",
        timeout=8000,
    )

    app.drive("connected")
    app.exhaust_recovery()
    _flush(app)

    assert _probes(app) == [
        {
            "name": "transport_probe",
            "outcome": "failed",
            "ice_state": "connected",
            "dtls_state": "connected",
            "sctp_state": "connecting",
            "data_channel_state": "connecting",
            "local_candidate_type": "relay",
            "relay_protocol": "tcp",
        }
    ]


def test_data_channel_open_emits_one_healthy_transport_probe(
    app: AppHarness,
) -> None:
    """A carrying peer contributes one healthy baseline, even if open repeats.

    Healthy evidence is sampled at the same boundary as the failure evidence:
    peer connected, channel open, SCTP connected, and the selected relay known.
    A duplicate open notification must not double-count the baseline.
    """
    _plan_stats(
        app,
        dtls="connected",
        sctp="connected",
        candidate="relay",
        relay_protocol="udp",
    )
    app.start_conversation()
    app.drive("connected")

    app.open_channel()
    app.page.evaluate("() => window.__rtc.channel().onopen()")
    _flush(app)

    assert _probes(app) == [
        {
            "name": "transport_probe",
            "outcome": "healthy",
            "ice_state": "connected",
            "dtls_state": "connected",
            "sctp_state": "connected",
            "data_channel_state": "open",
            "local_candidate_type": "relay",
            "relay_protocol": "udp",
        }
    ]


def test_transport_probe_normalizes_unexpected_stats_to_closed_labels(
    app: AppHarness,
) -> None:
    """Future browser values become ``other`` and an absent SCTP becomes ``none``.

    Browser stats enums can grow without warning. Raw future values must never
    become metric labels, while an explicitly absent transport is represented
    by the finite ``none`` label rather than omitted or stringified.
    """
    _plan_stats(
        app,
        dtls="future-dtls",
        sctp=None,
        candidate="vpn-over-user-address",
        relay_protocol="quic",
    )
    app.start_conversation()
    app.drive("connected")
    app.page.evaluate(
        "() => { window.__rtc.latest().iceConnectionState = 'future-ice'; }"
    )

    app.open_channel()
    _flush(app)

    assert _probes(app) == [
        {
            "name": "transport_probe",
            "outcome": "healthy",
            "ice_state": "other",
            "dtls_state": "other",
            "sctp_state": "none",
            "data_channel_state": "open",
            "local_candidate_type": "other",
            "relay_protocol": "other",
        }
    ]
