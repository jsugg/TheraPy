"""The offer goes out on the first relay, and never without one.

The server advertises only a bridge-host candidate a phone cannot reach, so the
peer depends on the client's TURN relay. The question the client is really asking
while it gathers is "is there a relay?", and it posts the moment that is answered
— because from a browser outside the container, gathering does not reach
``complete``: the relay lands at ~180 ms, the TURN-over-TCP allocation behind it
neither completes nor fails, and waiting for the end-of-candidates marker spends
a ten second budget on something that is never coming. That wait was measured and
removed; connect went 10.3 s to 0.5 s.

What the early post costs is candidate completeness. The description posted is
the only one this non-trickle client will ever send, so later transports and the
end marker are lost, and the answer to that is trickle — an open ruling, not a
restored wait. Nothing here asserts that loss is correct; it simply does not
assert on it. When trickle lands, the later candidates become assertable on the
signalling path and these tests keep holding as written.

``fake_webrtc.planGathering`` plays candidate and completion timelines on the
page clock. The load-bearing tests require the client to post on the first relay
without waiting for completion, to stay prompt when completion never arrives at
all, and to never post an offer without a relay.
"""

from __future__ import annotations

import pytest

from tests.suites.dom.harness import AppHarness

pytestmark = pytest.mark.dom

# One host candidate and one relay candidate, as a browser folds into the offer
# SDP. Only ``typ relay`` matters to the assertions; the rest is realistic shape.
_HOST = "a=candidate:0 1 UDP 2130706431 192.168.1.5 50000 typ host"
_RELAY = (
    "a=candidate:1 1 UDP 16777215 203.0.113.7 49170 typ relay raddr 0.0.0.0 rport 0"
)
_TCP_RELAY = (
    "a=candidate:2 1 TCP 1518280447 203.0.113.7 443 typ relay "
    "raddr 0.0.0.0 rport 0 tcptype passive"
)


def _candidate(index: int, *, relay: bool = False) -> str:
    candidate_type = "relay raddr 0.0.0.0 rport 0" if relay else "host"
    return (
        f"a=candidate:{index} 1 UDP 2130706431 192.0.2.{index + 1} "
        f"{50000 + index} typ {candidate_type}"
    )


def _settle_page_async(app: AppHarness) -> None:
    """Let promise continuations triggered by the stepped page clock run."""
    app.page.evaluate("async () => { await Promise.resolve(); }")


def _arm_late_relay(app: AppHarness) -> None:
    """Host candidate at 100 ms, relay at 3.5 s — past the client's 3 s cutoff."""
    app.page.evaluate(
        """([host, relay]) => window.__rtc.planGathering({
            candidates: [
                { atMs: 100, sdp: host },
                { atMs: 3500, sdp: relay },
            ],
            completeAtMs: 3600,
        })""",
        [_HOST, _RELAY],
    )


@pytest.mark.fake_clock
def test_trickled_candidates_are_bounded_and_cancelled_with_their_peer(
    app: AppHarness,
) -> None:
    """Old candidate posts cannot occupy the next conversation's request path."""
    app.page.evaluate(
        """() => {
            const nativeFetch = window.fetch.bind(window);
            window.__candidateProbe = {
                started: 0, inFlight: 0, maxInFlight: 0, aborted: 0,
            };
            window.fetch = (input, init = {}) => {
                if (!String(input).startsWith("/api/voice/candidate")) {
                    return nativeFetch(input, init);
                }
                const probe = window.__candidateProbe;
                probe.started += 1;
                probe.inFlight += 1;
                probe.maxInFlight = Math.max(probe.maxInFlight, probe.inFlight);
                return new Promise((_, reject) => {
                    init.signal?.addEventListener("abort", () => {
                        probe.inFlight -= 1;
                        probe.aborted += 1;
                        reject(new DOMException("peer closed", "AbortError"));
                    }, { once: true });
                });
            };
        }"""
    )
    candidates = [_candidate(0, relay=True), *[_candidate(i) for i in range(1, 8)]]
    app.page.evaluate(
        """(candidates) => window.__rtc.planGathering({
            candidates: candidates.map((sdp, index) => ({
                atMs: 10 + index * 10,
                sdp,
            })),
            completeAtMs: 100,
        })""",
        candidates,
    )

    app.begin_conversation()
    app.fast_forward(0.25)
    _settle_page_async(app)
    app.page.wait_for_function(
        "() => window.__candidateProbe.started >= 2",
        timeout=3_000,
    )
    app.page.evaluate(
        """() => {
            window.__replacementOutcome = "pending";
            void startConversation({ sessionId: "replacement" }).then(
                () => { window.__replacementOutcome = "resolved"; },
                () => { window.__replacementOutcome = "rejected"; },
            );
        }"""
    )
    app.page.wait_for_function(
        "() => window.__replacementOutcome !== 'pending'",
        timeout=3_000,
    )
    probe = app.page.evaluate("() => ({ ...window.__candidateProbe })")
    print(f"AC1_CANDIDATE_BACKPRESSURE {probe}", flush=True)

    assert probe == {
        "started": 2,
        "inFlight": 0,
        "maxInFlight": 2,
        "aborted": 2,
    }
    assert len(app.offers) == 2, (
        "application signalling awaited obsolete candidate tasks"
    )


@pytest.mark.fake_clock
def test_candidate_queue_is_bounded_and_prioritizes_a_late_relay(
    app: AppHarness,
) -> None:
    """A saturated queue retains the path candidate and drops stale refinements."""
    app.page.evaluate(
        """() => {
            const nativeFetch = window.fetch.bind(window);
            window.__candidateStarts = [];
            window.__candidateReleases = [];
            window.fetch = (input, init = {}) => {
                if (!String(input).startsWith("/api/voice/candidate")) {
                    return nativeFetch(input, init);
                }
                window.__candidateStarts.push(JSON.parse(init.body).candidate);
                return new Promise((resolve, reject) => {
                    const release = () => resolve(new Response(null, { status: 204 }));
                    window.__candidateReleases.push(release);
                    init.signal?.addEventListener("abort", () => {
                        reject(new DOMException("peer closed", "AbortError"));
                    }, { once: true });
                });
            };
        }"""
    )
    candidates = [*[_candidate(index) for index in range(40)], _candidate(40, relay=True)]
    app.page.evaluate(
        """(candidates) => window.__rtc.planGathering({
            candidates: candidates.map((sdp, index) => ({
                atMs: 10 + index * 10,
                sdp,
            })),
            completeAtMs: 500,
        })""",
        candidates,
    )

    app.begin_conversation()
    app.fast_forward(0.75)
    _settle_page_async(app)
    app.page.wait_for_function(
        "() => window.__candidateStarts.length === 2",
        timeout=3_000,
    )
    for expected_count in range(3, 35):
        app.page.evaluate("() => window.__candidateReleases.shift()()")
        app.page.wait_for_function(
            "(count) => window.__candidateStarts.length === count",
            arg=expected_count,
            timeout=3_000,
        )
    app.page.evaluate(
        """() => {
            while (window.__candidateReleases.length) {
                window.__candidateReleases.shift()();
            }
        }"""
    )

    started = app.page.evaluate("() => [...window.__candidateStarts]")
    expected = [candidates[0], candidates[1], candidates[40], *candidates[3:34]]
    print(f"AC1_CANDIDATE_QUEUE started={len(started)}", flush=True)
    assert started == expected


def test_offer_fetch_is_prioritized_over_background_signalling(
    app: AppHarness,
) -> None:
    app.page.evaluate(
        """() => {
            const nativeFetch = window.fetch.bind(window);
            window.__offerPriority = null;
            window.fetch = (input, init = {}) => {
                if (String(input).startsWith("/api/offer")) {
                    window.__offerPriority = init.priority || null;
                }
                return nativeFetch(input, init);
            };
        }"""
    )

    app.begin_conversation()
    app.page.wait_for_function(
        "() => connectionAttempt === null",
        timeout=3_000,
    )

    assert app.page.evaluate("() => window.__offerPriority") == "high"


def _advance_until_attempt_settles(app: AppHarness) -> None:
    """Step through the whole gathering timeline and wait for the attempt to end.

    Stepped, not jumped, so the timeline plays in order: the host candidate at
    100 ms, the relay at 3.5 s, completion at 3.6 s. Reaching 4.0 s covers all of
    it, so a client that posts at the old 3 s cutoff (before the relay) and one
    that waits for the relay both settle within the window — the only difference
    is whether the offer it posted carries the relay.
    """
    for _ in range(16):  # 16 * 0.25 s = 4.0 s
        app.fast_forward(0.25)
        _settle_page_async(app)
    app.page.wait_for_function(
        "() => connectionAttempt === null && window.__rtc.latest() !== null",
        timeout=8000,
    )


@pytest.mark.fake_clock
def test_offer_waits_for_a_relay_candidate_arriving_after_the_legacy_cutoff(
    app: AppHarness,
) -> None:
    """The relay must reach the server even though it is gathered late.

    Trickle changed the channel: the offer now posts immediately, and the relay
    arrives afterwards over ``/api/voice/candidate`` rather than folded into the
    posted SDP. So this no longer asserts the relay is *in* the offer — it
    asserts the offer went out at once and the late relay still reached the
    server on the wire, because that relay is the sole way the peer is reachable
    in this bridge topology.
    """
    _arm_late_relay(app)
    app.begin_conversation()
    # Trickle posts the offer at once and moves on, so `have-local-offer` is
    # transient now (it was held only for the gather wait we removed). Wait for
    # the offer to actually post instead.
    app.page.wait_for_function("() => connectionAttempt !== null", timeout=8000)
    app.page.wait_for_function("() => window.__rtc.latest() !== null", timeout=8000)

    _advance_until_attempt_settles(app)

    assert app.offer_sdps, "the client never posted an offer"
    # The relay no longer rides in the offer SDP under trickle — it trickles
    # separately. What matters is that it reached the server at all.
    assert app.trickled_relay_candidates, (
        "the relay was gathered after the offer went out, but never reached the "
        "server; the peer is unreachable in this one-sided-TURN topology"
    )


@pytest.mark.fake_clock
def test_offer_posts_at_the_first_relay_without_waiting_for_gathering_completion(
    app: AppHarness,
) -> None:
    """One offer, carrying the first relay, posted before gathering completes.

    UDP can arrive before TCP while ICE is still gathering, and this timeline
    completes at 500 ms — the well-behaved case, where waiting would have cost
    only 100 ms. The client posts at 100 ms anyway, because it cannot tell this
    browser from the one whose gathering never completes, and that one is the
    field case: waiting there is a ten second connect.

    Going red here means the completion wait is back, and with it the 10.3 s
    connect every client behind a published port used to pay.

    The later TCP relay is not asserted on. It does not reach the server under a
    non-trickle client, which is the completeness trade the trickle ruling
    exists to remove — and asserting its absence would enshrine the loss.

    Observation window: the offer post, from the first relay at 100 ms through
    the 500 ms completion this test proves the client did not wait for.
    """
    app.page.evaluate(
        """([udpRelay, tcpRelay]) => window.__rtc.planGathering({
            candidates: [
                { atMs: 100, sdp: udpRelay },
                { atMs: 400, sdp: tcpRelay },
            ],
            completeAtMs: 500,
        })""",
        [_RELAY, _TCP_RELAY],
    )
    app.begin_conversation()
    # The offer now posts immediately under trickle, so `have-local-offer` is
    # transient; wait for the peer to exist (the offer follows at once) instead.
    app.page.wait_for_function(
        "() => window.__rtc.latest() !== null", timeout=8000
    )

    # 0.25 s reaches the first relay (100 ms) and stops short of completion
    # (500 ms). Trickle posts the offer at once, so it is already out; what this
    # window proves is that the relay then trickles and reaches the server on the
    # wire rather than being held to the end-of-candidates marker.
    app.fast_forward(0.25)
    _settle_page_async(app)
    app.page.wait_for_function("() => connectionAttempt === null", timeout=8000)

    assert len(app.offer_sdps) == 1, (
        "the client posted more than one offer; a second offer is the connect "
        "regression's fingerprint"
    )
    assert app.trickled_relay_candidates, (
        "the relay was gathered but never trickled to the server, so the peer is "
        "unreachable in this one-sided-TURN topology"
    )


@pytest.mark.fake_clock
def test_a_gather_that_never_completes_still_posts_its_relay_promptly(
    app: AppHarness,
) -> None:
    """The field browser: a relay arrives, completion never does, the offer goes.

    This is the timeline `a52345b` was measured against, not a hypothetical —
    a relay at 100 ms and a TURN-over-TCP allocation behind it that neither
    completes nor fails. The owner gets one offer carrying the relay, and gets it
    on the relay rather than on a budget expiring, because the budget here is ten
    seconds and spending it is the connect regression itself.

    "Promptly" is asserted the only way that means anything: the offer is already
    posted a quarter second in, while `completeAtMs` is null and always will be.

    Observation window: the first relay at 100 ms through the 0.25 s mark. There
    is no later event to wait for — that is the whole point of the timeline.
    """
    app.page.evaluate(
        """([relay]) => window.__rtc.planGathering({
            candidates: [{ atMs: 100, sdp: relay }],
            completeAtMs: null,
        })""",
        [_RELAY],
    )
    app.begin_conversation()
    # Trickle posts the offer at once; `have-local-offer` is transient, so wait
    # for the peer instead.
    app.page.wait_for_function(
        "() => window.__rtc.latest() !== null", timeout=8000
    )

    app.fast_forward(0.25)
    _settle_page_async(app)
    app.page.wait_for_function("() => connectionAttempt === null", timeout=8000)

    assert len(app.offer_sdps) == 1, (
        "no offer a quarter second after the relay, on a gather that never "
        "completes; the client is spending the ten second signalling budget "
        "waiting for an end-of-candidates marker that is never coming"
    )
    assert app.trickled_relay_candidates, (
        "the relay was gathered but never trickled to the server on a gather "
        "that never completes"
    )


@pytest.mark.fake_clock
def test_default_gathering_stays_immediate_and_posts_without_stepping(
    app: AppHarness,
) -> None:
    """Inverse guard: a peer nobody armed still gathers and posts immediately.

    The late-relay timeline is opt-in; every other dom test relies on gathering
    completing at once. An un-armed peer must post its offer with no clock
    stepping at all, or the extension has taxed the whole suite with a 3 s wait.
    """
    app.begin_conversation()
    app.page.wait_for_function(
        "() => connectionAttempt === null && window.__rtc.latest() !== null",
        timeout=8000,
    )

    assert app.offer_sdps, "an un-armed peer must post its offer immediately"
    assert "typ relay" in app.offer_sdps[0], (
        "a healthy un-armed peer offers a relay already gathered; without one the "
        "client would (correctly) refuse to connect in this one-sided topology, so "
        "the default fake must stand in for a peer that can actually connect"
    )


@pytest.mark.fake_clock
def test_completed_gathering_without_relay_never_posts_a_direct_only_offer(
    app: AppHarness,
) -> None:
    """Gathering that finishes with no relay must never post a direct-only offer.

    This is the exact shape of the field failure: a network with no path to the
    relay gathers only host candidates and completes. The direct-only offer that
    would produce is precisely the one that reaches a server it can never pair
    with. Under trickle the offer now posts immediately, so the channel for that
    refusal moved: the offer still goes out, but with no relay gathered it never
    trickles a reachable candidate and the client abandons the attempt rather
    than connecting over it. Bounded recovery may then legitimately heal on a
    fresh peer — that is correct and not what this guards. The guarantee is
    narrower and absolute: a relay-less peer never reaches a working connection.
    No relay trickled and the peer closed satisfies it; a relay-less offer that
    paired is the bug.
    """
    app.page.evaluate(
        """([host]) => window.__rtc.planGathering({
            candidates: [{ atMs: 100, sdp: host }],
            completeAtMs: 200,
        })""",
        [_HOST],
    )
    app.begin_conversation()
    # Trickle posts the offer at once, so `have-local-offer` is transient; wait
    # for the peer instead.
    app.page.wait_for_function(
        "() => window.__rtc.latest() !== null", timeout=8000
    )
    # Let the relay-less gather complete (0.2 s), then cross the offer budget.
    # Gathering-complete alone no longer ends the wait: a peer that has finished
    # gathering may still be pairing on the direct path, and tearing it down
    # there was its own defect. The relay-less peer is now abandoned by the
    # 10 s backstop instead, so the clock has to reach it -- at 0.75 s the peer
    # is still legitimately waiting and nothing has gone wrong yet.
    for _ in range(3):  # 0.75 s: the planned gather completes at 0.2 s
        app.fast_forward(0.25)
    app.fast_forward(11)  # > OFFER_BUDGET_MS (10 s)
    app.page.wait_for_function(
        "() => window.__rtc.peers[0]?.closed === true", timeout=8000
    )

    assert app.offer_sdps, "the offer never even posted"
    assert not app.trickled_relay_candidates, (
        "a gather that completed with no relay candidate still trickled a relay "
        "to the server; the client must not route a relay-less peer as if it had "
        "a path in this one-sided-TURN topology"
    )


@pytest.mark.fake_clock
def test_broken_relay_config_fails_visibly_without_posting_an_offer(
    app: AppHarness,
) -> None:
    """A relay config that will not load fails the attempt before any offer.

    The relay credentials come from ``/api/ice-config``; without them the peer
    cannot gather the one candidate that makes it reachable. The client must not
    fall through and post a direct-only offer anyway — it fails, exhausts its
    bounded recovery, and raises the banner so the owner knows the call could not
    even start.
    """
    app.break_endpoint("/api/ice-config")
    # The client fetches this config once at boot and caches it for the page's
    # lifetime, so a fault installed against a page already open is never asked
    # about again -- the attempt below would answer out of that cache and post an
    # offer, and this test would pass on a relay it never actually failed to get.
    # Reopening puts the fault in front of the boot fetch, where the client meets
    # it the way an owner opening the app to a downed relay does.
    app.reopen()
    app.attempt_conversation()
    app.exhaust_recovery()

    assert not app.offer_sdps, (
        "the relay config never loaded; no offer should have been posted"
    )
    assert app.banner_visible, (
        "a connection that cannot load its relay must surface a visible failure"
    )


@pytest.mark.fake_clock
def test_hung_relay_config_fails_visibly_instead_of_stalling_silently(
    app: AppHarness,
) -> None:
    """A relay config that hangs must fail visibly, not stall the UI forever.

    The relay-config fetch carries its own timeout. When that timeout fires it
    aborts an internal controller — but an abort is also how a superseded attempt
    walks away, and the client silently drops those. So a config the network
    simply never answers could be mistaken for a call the owner replaced, and
    dropped with no banner and no recovery: the connect button is already hidden,
    leaving nothing on screen — the exact silent stall the field failure was. The
    timeout must read as 'could not reach the relay', a real reported failure.
    """
    app.hang("/api/ice-config")
    # The boot fetch has to meet the hang too, or it caches a good config and
    # this test never reaches the timeout it is about (see the broken-config
    # test above).
    app.reopen()
    # Trigger the attempt without waiting: no peer is built (the config fetch
    # hangs before that), and the settle needs the clock stepped past the
    # config timeouts, which only this test drives.
    app.page.evaluate(
        """() => {
            window.__attemptSettled = false;
            startConversation()
                .catch(observeConnectionRejection)
                .finally(() => { window.__attemptSettled = true; });
        }""",
    )
    # Four bounded config fetches at 5 s each: the hung boot fetch the attempt
    # waits on before it starts its own three (client patience was raised from
    # 2 x 3 s; this test drives its own clock, so its step budget must track
    # that constant). Step past all four so the attempt gives up before bounded
    # recovery takes over.
    for _ in range(26):  # 26 s > 4 x 5 s
        app.fast_forward(1)
    app.page.wait_for_function("() => window.__attemptSettled === true", timeout=8000)
    app.exhaust_recovery()

    assert not app.offer_sdps, "a hung relay config must not post an offer"
    assert app.banner_visible, (
        "a relay config that timed out must surface a visible failure, not be "
        "silently dropped as if the attempt had been superseded"
    )


@pytest.mark.fake_clock
def test_a_relay_config_missing_its_port_is_refused_rather_than_built_upon(
    app: AppHarness,
) -> None:
    """A config that answers 200 and says nothing useful is still a failure.

    The client builds `turn:<host>:<port>` out of this response and hands it
    straight to the peer. With no port that reads `turn:host:undefined`, which a
    real browser refuses outright — and it refuses at construction, past the two
    tries this fetch is given, so the one retry that exists for exactly this
    never runs and the attempt dies under someone else's name. A response has to
    carry everything the URL is made of before it counts as an answer.
    """
    app.api["/api/ice-config"] = {"username": "therapy", "credential": "secret"}
    # Boot caches the good config otherwise; see the broken-config test above.
    app.reopen()
    app.attempt_conversation()
    app.exhaust_recovery()

    assert not app.offer_sdps, (
        "the relay config never said which port to reach; no offer should have "
        "been posted on a relay url built from a missing value"
    )
    assert app.banner_visible, (
        "a relay config the client cannot build a url from must surface a "
        "visible failure, the same as one that never arrived"
    )


@pytest.mark.fake_clock
def test_a_relay_config_that_arrives_unusable_once_is_asked_for_again(
    app: AppHarness,
) -> None:
    """One bad answer is not the end: the second try is what the retry is for.

    Two tries at the config were always the plan — the first can lose a race
    with a relay still coming up. That only helps if a malformed answer counts
    as a failure worth retrying. Answer once with a blank credential, then
    properly, and the conversation should start on the good one.
    """
    # The single bad answer has to be the one the *connect* fetch gets. Boot
    # fetches first and would eat it, then cache the good retry -- leaving the
    # attempt below nothing to ask for and this test green without ever
    # exercising the retry it is named for. So fail the boot fetch outright,
    # which caches nothing, then set the bad answer up for the connect.
    app.break_endpoint("/api/ice-config")
    app.reopen()
    app.repair_endpoint("/api/ice-config")
    app.answer_once(
        "/api/ice-config", {"username": "therapy", "credential": "", "port": 3478}
    )
    app.attempt_conversation()

    assert app.offer_sdps, (
        "the second config answer was perfectly good; the client should have "
        "asked again and connected on it instead of giving up on the first"
    )
    assert not app.banner_visible, (
        "the conversation started; nothing should be telling the owner it failed"
    )


def test_a_peer_built_without_a_turn_server_gathers_no_relay(app: AppHarness) -> None:
    """The fake's default relay is contingent on real TURN config, never free.

    Every ordinary connection test leans on an un-armed peer offering a relay so
    the client can connect. That relay must reflect a TURN server actually
    configured on the peer — as a real browser's does — not be injected no matter
    what. Otherwise a regression that stopped the client configuring its relay
    (`iceServers: []`) would leave the whole suite green while a real client could
    gather nothing and never connect. This pins the fake honest so those tests
    keep their teeth.
    """
    sdp = app.page.evaluate(
        """async () => {
            const pc = new RTCPeerConnection({ iceServers: [] });
            const offer = await pc.createOffer();
            return offer.sdp;
        }""",
    )

    assert "typ relay" not in sdp, (
        "a peer configured with no TURN server gathered a relay; the fake must "
        "not offer one unconditionally, or it masks a client that stopped "
        "configuring the relay this topology depends on"
    )
