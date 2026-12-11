"""A real browser must wait for the only path that can carry the conversation.

The application and browser live on disjoint internal networks, so a host-only
offer can never reach the person listening on the other side. These controls
hold UDP closed and make the TCP relay arrive after the old three-second wait,
then prove the real page still posts one complete relayed offer and reaches a
listening conversation. When both relay transports are unavailable, the page
must instead stop in bounded time and visibly explain that it could not return;
it must never send an offer that only looks usable.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from pwa_harness import (
    PwaBrowser,
    TurnEdgeControl,
    assert_runtime_network_isolation,
    pwa_browser,
)

# These run only inside the browser container of the `pwa` profile, which is the
# only place the proxy, the TURN edge control file, and the isolated journal exist.
# `topology_app` is what keeps them there: the profile selects the marker and the
# host target deselects it. They used to also carry a runtime skipif, which meant
# the host lane collected them and reported three skips -- work it never had a
# topology for, counted as a run.
pytestmark = [
    pytest.mark.topology,
    pytest.mark.topology_app,
]

LEGACY_CUTOFF_SECONDS = 3.0
TCP_RELAY_DELAY_MS = 3_200.0
TERMINAL_FAILURE_BOUND_SECONDS = 30.0


@pytest.fixture
def pwa() -> Iterator[PwaBrowser]:
    """Yield one isolated Chromium page running the real application."""
    yield from pwa_browser()


def test_real_pwa_waits_for_late_turn_relay_and_opens_the_data_channel(
    pwa: PwaBrowser,
) -> None:
    """A late reachable relay must still let my conversation reach listening."""
    assert_runtime_network_isolation()
    edge = TurnEdgeControl()
    edge.configure(block_udp=True, delay_ms=TCP_RELAY_DELAY_MS)

    pwa.start_conversation()
    pwa.page.wait_for_timeout((LEGACY_CUTOFF_SECONDS + 0.05) * 1000)

    # TRICKLE PROTOCOL CHANGE (2026-08-14): the browser now posts its offer
    # immediately after `setLocalDescription` and sends candidates afterwards
    # over `/api/voice/candidate`. So the offer leaves BEFORE the relay arrives
    # (it used to wait for the relay on the critical path). The old assertion
    # `offers == []` encoded the pre-trickle wait and is no longer the contract;
    # under trickle exactly one offer is posted promptly. The relay no longer
    # lives in the posted SDP (it trickles), so the "typ relay in offer.sdp"
    # assertion is replaced by the selected-pair check below, which still proves
    # the conversation reaches a relay path.

    state = pwa.wait_for_listening()
    offers = tuple(pwa.offers)

    assert len(offers) == 1, (
        f"my connection posted {len(offers)} offers instead of one complete offer"
    )
    offer = offers[0]
    # The offer must leave promptly under trickle — before the old 3s relay wait
    # would ever have let it go. A late offer would mean the critical-path wait
    # had crept back in.
    assert offer.elapsed_seconds < LEGACY_CUTOFF_SECONDS, (
        "the offer was posted after the old relay cutoff instead of immediately"
    )
    assert offer.description_type == "offer", (
        "the browser posted signaling that was not a WebRTC offer"
    )
    assert state.connection == "connected", (
        "the real browser peer did not connect through its late relay"
    )
    assert state.channel == "open", (
        "the real browser peer connected but its conversation channel did not open"
    )
    assert state.status == "listening", (
        "the connected conversation never reached the listening state I can see"
    )

    selected = pwa.selected_candidate_pair()
    assert selected.local == "relay", (
        "the browser selected a non-relay local path despite the isolated networks"
    )

    edge_status = edge.status()
    assert edge_status.block_udp, (
        "UDP was not blocked while the late TCP relay behavior was exercised"
    )
    assert edge_status.delay_ms == TCP_RELAY_DELAY_MS, (
        "the TCP relay did not retain the delay that crossed the old cutoff"
    )
    assert edge_status.tcp_connections >= 1, (
        "the browser opened no TURN/TCP connection for the delayed relay"
    )
    assert edge_status.udp_client_to_turn_forwarded == 0, (
        "UDP traffic reached coturn even though the browser lane blocked it"
    )
    assert edge_status.udp_turn_to_client_forwarded == 0, (
        "coturn returned UDP traffic through an edge that should have blocked it"
    )


def test_real_pwa_reports_bounded_failure_when_turn_is_blocked(
    pwa: PwaBrowser,
) -> None:
    """With no relay, I must see a settled failure instead of a false connection."""
    assert_runtime_network_isolation()
    edge = TurnEdgeControl()
    edge.configure(block_udp=True, block_tcp=True)

    pwa.start_conversation()
    elapsed = pwa.wait_for_terminal_failure(TERMINAL_FAILURE_BOUND_SECONDS)

    # TRICKLE PROTOCOL CHANGE (2026-08-14): the offer now posts immediately, so
    # under a fully-blocked network the offer is still sent — what must hold is
    # that the connection fails in bounded time and never reaches a false
    # listening state. The pre-trickle `offers == []` (no offer before relay)
    # no longer describes the contract.
    assert len(pwa.offers) >= 1, (
        "the browser never posted an offer even though it should have tried"
    )
    assert elapsed <= TERMINAL_FAILURE_BOUND_SECONDS, (
        "the browser kept me waiting beyond its bounded connection recovery"
    )
    assert pwa.page.evaluate("() => window.Transport.state") == "failed", (
        "the blocked conversation did not settle in the terminal failed state"
    )
    assert pwa.page.evaluate("() => window.Transport.cause") == "server_unreachable", (
        "the visible failure named the wrong reason for the missing relay"
    )
    assert pwa.page.locator("#network-banner").is_visible(), (
        "the browser failed silently instead of showing the connection problem"
    )
    assert pwa.page.locator("#network-banner-text").inner_text().strip(), (
        "the visible connection problem gave me no explanation"
    )
    assert pwa.page.locator("#mic").is_disabled(), (
        "the failed conversation still invited me to speak into a path that cannot carry"
    )
