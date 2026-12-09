"""A peer that reached `connected` is not a failed connection, relay or no relay.

The client's no-relay veto (`waitForIceGathering`, `app.js:2838`) runs *after* the
offer has been posted, the answer applied and the trickled candidates flushed
(`app.js:3413`). By then ICE is already negotiating. The veto's only job is to
fail an attempt that has no reachable path — so when the peer has demonstrably
found one, the veto has nothing left to veto.

It vetoes anyway, and libwebrtc arranges for it to happen exactly when it hurts.
`stop_gather_on_strongly_connected` (default true,
`p2p/base/p2p_transport_channel_ice_field_trials.h:66`) stops candidate
gathering the instant any pair goes writable AND receiving.
`BasicPortAllocatorSession::OnConfigStop` then silently marks every
still-in-progress port errored, the gathering state goes `complete`, and any
allocation that lands afterwards is discarded outright at
`basic_port_allocator.cc:960`. So on a host where the direct path is quick, the
sequence is: ICE succeeds -> gathering stops early -> zero relay candidates ->
the client tears down the working peer it just built. The better the network,
the likelier the teardown. Full trace in VERIFICATION.md, "AC-9 mode A, ROOT
CAUSE FOUND".

Reproducing that through the race is not honest: it needs the relay to lose by
single-digit milliseconds and it came up twice in eight runs. A fix measured
against a flaky red cannot be told apart from the red not firing. So this test
drives the peer to the same END STATE by a route that has no race in it — the
relay is given a credential it will refuse, while the host path between browser
and container is left completely alone. The relay can then never produce a
candidate, on any run, and the client still has a working peer. That is the
invariant under test, stated once: **a connected peer is not an error.**

What this deliberately does NOT do is assert how the relay failed, or that
gathering reached any particular state. Those are the race's business. This
test only cares that the app kept a connection ICE had already made.

Real e2e: the shipped app in a real browser against `real_voice_server` — real
backend, real transport, real relay refusing a real credential. Nothing about
the subsystem under test (the client's connect path) is stubbed; the only thing
changed is the relay password the page is handed, which is a fact about the
environment, not about the code being tested.
"""

from __future__ import annotations

import json

import pytest
from playwright.sync_api import Page, Route
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

from tests.utils.gate_marker import GateMarker

pytestmark = pytest.mark.e2e

#: Generous on purpose. The defect fails the attempt within about two seconds of
#: the answer, so this window is far wider than the mechanism it has to observe
#: — it separates "the app rejected the peer" from "the app was merely slow",
#: and cannot go blind on the failure it exists to catch (G-17).
CONNECT_CEILING_MS = 60_000

#: Handed to the page in place of the real relay password. coturn answers the
#: long-term-credential challenge, the client re-sends signed with this, and the
#: HMAC does not verify — so no ALLOCATE ever succeeds and no relay candidate can
#: exist. Nothing else about the relay, the server or the network is touched.
REFUSED_CREDENTIAL = "not-the-relay-password"

_INSTRUMENT = """
(() => {
  window.__seen = { types: {}, iceStates: [], closed: false, gathering: [] };
  const NPC = window.RTCPeerConnection;
  const close = NPC.prototype.close;
  NPC.prototype.close = function () {
    window.__seen.closed = true;
    return close.apply(this, arguments);
  };
  window.RTCPeerConnection = class extends NPC {
    constructor() {
      super(...arguments);
      const pc = this;
      pc.addEventListener('icecandidate', (event) => {
        // The end-of-candidates signal is a null candidate, not a typeless one.
        if (!event.candidate) return;
        const type = event.candidate.type || 'unknown';
        window.__seen.types[type] = (window.__seen.types[type] || 0) + 1;
      });
      pc.addEventListener('icegatheringstatechange',
        () => window.__seen.gathering.push(pc.iceGatheringState));
      pc.addEventListener('iceconnectionstatechange',
        () => window.__seen.iceStates.push(pc.iceConnectionState));
    }
  };
})();
"""


def test_a_connected_peer_is_not_a_failure_when_no_relay_candidate_arrives(
    speaking_page: Page, real_voice_server: str
) -> None:
    page = speaking_page

    def refuse_the_relay(route: Route) -> None:
        """Hand the page a relay password the relay will reject."""
        response = route.fetch()
        config = response.json()
        config["credential"] = REFUSED_CREDENTIAL
        route.fulfill(response=response, json=config)

    page.route("**/api/ice-config*", refuse_the_relay)
    page.add_init_script(_INSTRUMENT)

    page.goto(f"{real_voice_server}/")
    history = page.locator("#history")
    if history.is_visible():
        history.click()
    page.locator("#session-new").click()

    # Observation window, stated before the wait runs: `#status` is polled until
    # it reads "listening" or CONNECT_CEILING_MS elapses. Under the defect the
    # attempt is failed roughly two seconds in and the ring never reaches
    # "listening", so the window closes on a settled outcome either way.
    failure = None
    try:
        page.wait_for_function(
            "() => document.querySelector('#status')?.textContent === 'listening'",
            timeout=CONNECT_CEILING_MS,
        )
    except PlaywrightTimeoutError:
        failure = "the connection never reached 'listening'"

    seen = page.evaluate("() => window.__seen")
    types = seen["types"]

    # Preconditions. These do not test the app — they establish that the test
    # actually reproduced the situation it claims to, and each names the value
    # that would red it (G-8, as amended r12).
    #
    # Reds here mean the REPRO is wrong, not that the app is:
    #   relay > 0        -> the credential was not refused after all
    #   host == 0        -> nothing gathered; the silence below is blindness
    #   no connect state -> ICE never succeeded, so there is no working peer
    #                       for the app to have wrongly discarded
    assert types.get("relay", 0) == 0, (
        "this test needs a peer with NO relay candidate; the refused credential "
        f"did not stop one arriving: {json.dumps(seen)}"
    )
    # The positive witness the absence above requires (G-8, as amended r13):
    # counted over the same collection, in the same window, so "no relay
    # candidate" is distinguishable from "the instrument saw nothing at all".
    assert sum(types.values()) > 0, (
        "no candidate of ANY type was observed, so the absence of a relay "
        f"candidate proves nothing about the relay: {json.dumps(seen)}"
    )
    assert {"connected", "completed"} & set(seen["iceStates"]), (
        "ICE never reported a working path, so this run cannot say whether the "
        f"app discards one: {json.dumps(seen)}"
    )

    gate = GateMarker(
        "AC-9",
        "a-connected-peer-without-a-relay-candidate-is-kept",
        start="the new conversation is started with the relay credential refused",
        end="#status reads 'listening' or CONNECT_CEILING_MS (60s) elapses",
        server=real_voice_server,
    )
    gate.measured.update(
        candidate_types=types,
        ice_states=seen["iceStates"],
        peer_closed_by_app=seen["closed"],
        failure=failure,
    )

    # The invariant. ICE found a path and said so; the app must keep it.
    gate.record({"connected_peer_reached_listening": failure is None})
    assert failure is None, (
        f"{failure}. ICE reached {seen['iceStates']} — it HAD a working path — "
        "and the client discarded it because no relay candidate turned up "
        f"(candidates by type: {json.dumps(types)}, peer closed by the app: "
        f"{seen['closed']}). A connected peer is not a failed connection."
    )
    gate.emit()
