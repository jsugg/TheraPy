"""Where the 4.6 seconds between the SDP answer and a usable peer actually go.

The AC-1 segment run on an idle server reads:

    create->offer_post=317  offer_post->offer_answer=35
    negotiate->ice=4605     ice->dc_open=21     dc_open->listening=3

Every number in that line is small except the one nothing gates. 4605ms was
being read as "the TURN relay leg, which is the network's business" — but the
relay is a compose service on the same Docker bridge as the server, where a
round trip is a fraction of a millisecond. Four and a half seconds is roughly a
thousand times what that topology can explain, which makes "network latency"
the wrong answer even before knowing the right one.

This test does not gate anything. It exists to split that span into the parts
the app can be held responsible for and the parts it cannot:

    answer -> ICE transport 'checking'    how fast checks even begin
    'checking' -> ICE 'connected'         the actual connectivity checks
    ICE connected -> DTLS 'connected'     the handshake on top of them
    DTLS connected -> peer 'connected'    what is left over

and to name the candidate pair that won, because "which path did it pick" and
"how long did picking take" are the same question asked twice. A timeout the
app configures and a genuinely slow network look identical in the total and
nothing alike in the breakdown.

Real e2e: the shipped app in a real browser against `real_voice_server` (real
backend, real transport, real relay). Nothing is stubbed and no press is made —
this is a plain connect, watched closely.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Page, expect
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

from tests.suites.e2e.inference_fault import records
from tests.utils.evidence_clock import container_monotonic_ns, sample_offset
from tests.utils.gate_marker import GateMarker
from tests.utils.gate_void import declare_void
from tests.utils.server_events import ServerEventCursor
from tests.utils.worker_transport_evidence import worker_transport_teardowns
from therapy.voice.offer_timing import OFFER_TRACE_HEADER

pytestmark = pytest.mark.e2e

#: Well above anything this should take. Not a budget — a budget for this span
#: is exactly what is not yet known, and inventing one here would bake today's
#: number in as tomorrow's expectation. This only separates "slow" from "never".
CONNECT_CEILING_MS = 60_000

_INSTRUMENT = """
(() => {
  window.__t0 = performance.now();
  window.__ice = [];
  const log = (what, extra) => window.__ice.push(
    Object.assign({ what: what, at: performance.now() }, extra || {})
  );
  window.__log = log;

  // Renderer starvation detector. Every mark above is stamped on the page's own
  // main thread, so if that thread freezes they are all late together and the
  // step that appears to be slow is only the one the freeze happened to
  // straddle. A 50ms timer that records only the intervals it was late for
  // makes that failure mode visible instead of letting it masquerade as a slow
  // handshake.
  window.__gaps = [];
  let __last = performance.now();
  setInterval(() => {
    const now = performance.now();
    if (now - __last > 250) {
      window.__gaps.push({
        from: Math.round(__last), to: Math.round(now), ms: Math.round(now - __last),
      });
    }
    __last = now;
  }, 50);

  const NPC = window.RTCPeerConnection;
  const peerProbes = new WeakMap();
  let lastPeer = 0, lastAnswer = 0;
  window.__answerSDPs = {};
  const srd = NPC.prototype.setRemoteDescription;
  NPC.prototype.setRemoteDescription = function (desc) {
    const probe = peerProbes.get(this);
    const peer = probe?.peer;
    const answerId = ++lastAnswer;
    const sdp = desc?.sdp;
    // BUNDLE can replace SCTP's transport while the answer is applied.
    probe?.observeSctp();
    log('answer_invoked', { peer, answerId });
    const applying = srd.apply(this, arguments);
    void applying.then(() => {
      if (typeof sdp === 'string') {
        window.__answerSDPs[answerId] = sdp;
        log('answer_applied', { peer, answerId });
      }
      probe?.observeSctp();
    }, () => {});
    // The answer's own candidate lines, counted by type. aiortc is non-trickle,
    // so whatever the server is ever going to offer is already in here — which
    // makes "the server was still gathering" a checkable claim rather than a
    // suspicion.
    try {
      const sdp = (desc && desc.sdp) || '';
      const types = {};
      for (const line of sdp.split(/\\r?\\n/)) {
        const m = /^a=candidate:\\S+ \\d+ (\\S+) \\d+ (\\S+) (\\d+) typ (\\S+)/.exec(line);
        if (m) types[m[4]] = (types[m[4]] || 0) + 1;
      }
      log('answer_candidates', { detail: JSON.stringify(types) });
    } catch (e) { /* the timings matter more than this note */ }
    return applying;
  };

  const origFetch = window.fetch;
  window.fetch = function (input) {
    const url = (input && input.url) || input || '';
    if (typeof url === 'string' && url.indexOf('/api/offer') !== -1) {
      log('offer_post');
      return origFetch.apply(this, arguments).then((r) => { log('offer_answer'); return r; });
    }
    return origFetch.apply(this, arguments);
  };

  window.RTCPeerConnection = class extends NPC {
    constructor() {
      super(...arguments);
      const pc = this;
      const peer = ++lastPeer;
      log('pc_created', { peer });
      pc.addEventListener('icegatheringstatechange',
        () => log('gathering', { detail: pc.iceGatheringState }));
      pc.addEventListener('iceconnectionstatechange',
        () => log('ice_conn', { detail: pc.iceConnectionState }));
      pc.addEventListener('connectionstatechange',
        () => log('pc_state', { detail: pc.connectionState, peer }));
      pc.addEventListener('icecandidate',
        (e) => log('local_candidate', { detail: e.candidate ? e.candidate.type : 'end-of-candidates' }));
      // `pc.sctp` only exists once the data channel has been negotiated, and its
      // transports are where ICE and DTLS are separable at all: the peer's own
      // connectionState folds both together and cannot say which one was slow.
      const observed = new WeakSet();
      const observeSctp = () => {
        const dtls = pc.sctp?.transport;
        if (!dtls) return false;
        if (observed.has(dtls)) return true;
        observed.add(dtls);
        const ice = dtls.iceTransport;
        log('transports_available', { detail: (ice && ice.state) + '/' + dtls.state });
        if (ice) {
          ice.addEventListener('statechange', () => {
            log('ice_transport', { detail: ice.state });
            if (ice.state === 'connected' || ice.state === 'completed') {
              const pair = ice.getSelectedCandidatePair && ice.getSelectedCandidatePair();
              if (pair) {
                log('selected_pair', {
                  detail: (pair.local && pair.local.type) + ' -> ' + (pair.remote && pair.remote.type),
                });
              }
            }
          });
        }
        dtls.addEventListener('statechange', () => log('dtls', { detail: dtls.state, peer }));
        return true;
      };
      peerProbes.set(pc, { peer, observeSctp });
      if (!observeSctp()) {
        const poll = setInterval(() => { if (observeSctp()) clearInterval(poll); }, 10);
        setTimeout(() => clearInterval(poll), 60000);
      }
    }
  };
  const create = NPC.prototype.createDataChannel;
  NPC.prototype.createDataChannel = function () {
    const ch = create.apply(this, arguments);
    ch.addEventListener('open', () => log('dc_open'));
    return ch;
  };
})();
"""


def test_the_gap_between_the_answer_and_a_connected_peer_is_accounted_for(
    speaking_page: Page, real_voice_server: str
) -> None:
    """Connect once, and print where every millisecond after the answer went."""
    page = speaking_page
    page.add_init_script(_INSTRUMENT)

    page.goto(f"{real_voice_server}/")
    history = page.locator("#history")
    if history.is_visible():
        history.click()
    page.evaluate("() => window.__log('create')")
    page.locator("#session-new").click()

    try:
        expect(page.locator("#status")).to_have_text(
            "listening", timeout=CONNECT_CEILING_MS
        )
    except (AssertionError, PlaywrightTimeoutError):
        events = page.evaluate("() => window.__ice")
        raise AssertionError(
            "the connection never came up at all, so there is no gap to account "
            f"for — here is everything that did happen: {json.dumps(events, indent=2)}"
        ) from None

    events = page.evaluate("() => window.__ice")
    base = events[0]["at"] if events else 0.0

    print("\nICE decomposition (ms from first mark):")
    for event in events:
        detail = event.get("detail")
        suffix = f"  {detail}" if detail is not None else ""
        print(f"  {event['at'] - base:8.0f}  {event['what']}{suffix}")

    gaps = page.evaluate("() => window.__gaps")
    print("\nrenderer freezes over 250ms (ms from first mark):")
    if not gaps:
        print("  none — every client mark above was stamped by a responsive page")
    for gap in gaps:
        print(f"  {gap['from'] - base:8.0f} -> {gap['to'] - base:8.0f}  {gap['ms']}ms")

    def first(what: str, detail: str | None = None) -> float | None:
        for event in events:
            if event["what"] == what and (
                detail is None or event.get("detail") == detail
            ):
                return float(event["at"])
        return None

    answer = first("answer_invoked")
    ice_checking = first("ice_transport", "checking")
    ice_connected = first("ice_transport", "connected")
    dtls_connected = first("dtls", "connected")
    peer_connected = first("pc_state", "connected")

    def span(start: float | None, end: float | None) -> str:
        if start is None or end is None:
            return "n/a"
        return f"{end - start:.0f}ms"

    print(
        "ICE spans: "
        f"answer->checking={span(answer, ice_checking)} "
        f"checking->ice_connected={span(ice_checking, ice_connected)} "
        f"ice_connected->dtls={span(ice_connected, dtls_connected)} "
        f"dtls->peer_connected={span(dtls_connected, peer_connected)} "
        f"answer->peer_connected={span(answer, peer_connected)}"
    )

    # The one thing worth failing on here: if the peer never reports connected,
    # every span above is measured against something that did not happen.
    assert peer_connected is not None, (
        "the ring said 'listening' but the peer connection never reported "
        f"'connected', so these timings describe nothing: {json.dumps(events, indent=2)}"
    )


def test_no_transport_is_torn_down_between_answer_and_connected(
    speaking_page: Page, real_voice_server: str, real_voice_server_log_path: Path
) -> None:
    """AC-17: no DTLS transport may be torn down and rebuilt after the answer is applied.

    Spec: ``dtls closed`` appears ~1ms after ``answer_applied``, then ``pc_state new``
    ~8ms later, then ``pc_state connecting`` — in *every* instrumented run. A transport
    is being torn down and rebuilt during connection establishment.

    The browser covers the native answer call through ``pc_state connected``.
    The worker window uses the invocation and fulfillment of that call to
    bracket application. The answer, a live DTLS listener, and the eventual
    connected peer are positive witnesses.
    """
    page = speaking_page
    page.add_init_script(_INSTRUMENT)
    page.goto(f"{real_voice_server}/")
    history = page.locator("#history")
    if history.is_visible():
        history.click()
    browser_precision_ns = 1_000_000

    def browser_ns() -> int:
        return round(float(page.evaluate("() => performance.now()")) * 1e6)

    worker_start_clock = sample_offset(container_monotonic_ns)
    browser_start_clock = sample_offset(browser_ns, precision_ns=browser_precision_ns)
    page.evaluate("() => window.__log('create')")
    with ServerEventCursor(real_voice_server_log_path) as server_events:
        with page.expect_response(
            lambda response: (
                response.request.method == "POST"
                and response.url.split("?", 1)[0].endswith("/api/offer")
                and response.ok
            ),
            timeout=CONNECT_CEILING_MS,
        ) as offer:
            page.locator("#session-new").click()

        expect(page.locator("#status")).to_have_text(
            "listening", timeout=CONNECT_CEILING_MS
        )
        response = offer.value
        trace_id = response.header_value(OFFER_TRACE_HEADER)
        answer_body = cast("dict[str, object]", response.json())
        pc_id = answer_body.get("pc_id")
        # Allow the server log reader to catch up to this connection.
        if isinstance(pc_id, str) and pc_id:
            try:
                server_events.wait_for_fields(
                    {
                        "event.name": "voice.control_plane",
                        "operation": "first_data_channel_send",
                        "pc_id": pc_id,
                    },
                    timeout=2.0,
                )
            except TimeoutError:
                pass

    events = page.evaluate("() => window.__ice")
    sdp = answer_body.get("sdp")
    assert isinstance(sdp, str), "the offer response had no SDP to join"
    assert sdp, "the offer response had empty SDP"
    assert isinstance(pc_id, str), "the offer response had no server peer ID"
    assert pc_id, "the offer response had an empty server peer ID"
    assert trace_id, "the offer response had no negotiation trace"
    browser_gate = GateMarker(
        "AC-17",
        "no-dtls-teardown-between-the-answer-and-a-connected-peer",
        start="answer_invoked",
        end="pc_state connected",
        server=real_voice_server,
        trace_id=trace_id,
        pc_id=pc_id,
    )
    browser_gate.measured["events"] = len(events)
    applied_answer_ids = cast(
        "list[str]",
        page.evaluate(
            """sdp => Object.keys(window.__answerSDPs)
              .filter(answerId => window.__answerSDPs[answerId] === sdp)""",
            sdp,
        ),
    )
    browser_gate.record({"answer_applied_captured": len(applied_answer_ids) == 1})
    assert len(applied_answer_ids) == 1, (
        f"the exact server answer had {len(applied_answer_ids)} successful applications"
    )
    answer_id = int(applied_answer_ids[0])
    [applied] = [
        event
        for event in events
        if event.get("what") == "answer_applied" and event.get("answerId") == answer_id
    ]
    browser_peer = int(applied["peer"])
    browser_gate.witness.update(browser_peer=browser_peer, answer_id=answer_id)
    peer_applied_at = float(applied["at"])
    peer_answer_at = next(
        (
            float(event["at"])
            for event in events
            if event.get("what") == "answer_invoked"
            and event.get("peer") == browser_peer
            and event.get("answerId") == answer_id
        ),
        None,
    )
    peer_connected_at = next(
        (
            float(event["at"])
            for event in events
            if event.get("what") == "pc_state"
            and event.get("peer") == browser_peer
            and event.get("detail") == "connected"
        ),
        None,
    )
    browser_gate.record({"answer_invocation_captured": peer_answer_at is not None})
    assert peer_answer_at is not None, "the matched browser peer never invoked the answer"
    browser_gate.record({"peer_reached_connected": peer_connected_at is not None})
    assert peer_connected_at is not None, "the matched browser peer never connected"
    assert peer_answer_at <= peer_connected_at, (
        "the matched peer connected before its answer"
    )
    assert peer_answer_at <= peer_applied_at <= peer_connected_at, (
        "the matched SDP application did not finish between invocation and connected"
    )
    dtls_events = [
        event
        for event in events
        if event.get("what") == "dtls" and event.get("peer") == browser_peer
    ]
    dtls_connected = any(event.get("detail") == "connected" for event in dtls_events)
    browser_gate.record({"dtls_listener_fired": dtls_connected})
    assert dtls_connected, "no DTLS connection event belonged to the matched browser peer"

    teardown = next(
        (
            event
            for event in dtls_events
            if event.get("detail") in ("closed", "failed")
            and peer_answer_at <= float(event["at"]) <= peer_connected_at
        ),
        None,
    )
    browser_gate.measured.update(
        dtls_states=[event.get("detail") for event in dtls_events],
        selected_pairs=[
            event.get("detail") for event in events if event.get("what") == "selected_pair"
        ],
        answer_to_connected_ms=peer_connected_at - peer_answer_at,
        teardown_peer=None if teardown is None else teardown["peer"],
        teardown_after_answer_ms=(
            None if teardown is None else float(teardown["at"]) - peer_answer_at
        ),
    )
    browser_gate.record({"no_dtls_teardown_mid_connect": teardown is None})
    assert teardown is None, (
        "a DTLS transport was torn down "
        f"{float(teardown['at']) - peer_answer_at:.0f}ms after answer invocation, "
        "before the matched peer connected — AC-17 forbids a mid-connect teardown: "
        f"{json.dumps(events, indent=2)}"
    )
    browser_gate.emit()

    worker_clock = worker_start_clock.across(sample_offset(container_monotonic_ns))
    browser_clock = browser_start_clock.across(
        sample_offset(browser_ns, precision_ns=browser_precision_ns)
    )
    invocation_start, _ = browser_clock.host_interval(
        round(peer_answer_at * 1e6), browser_precision_ns
    )
    _, application_end = browser_clock.host_interval(
        round(peer_applied_at * 1e6), browser_precision_ns
    )
    worker_window_start = (invocation_start, application_end)
    worker_window_end = browser_clock.host_interval(
        round(peer_connected_at * 1e6), browser_precision_ns
    )
    window = records(real_voice_server_log_path)
    worker_receives = [
        record
        for record in window
        if record.get("event.name") == "voice.offer_timing"
        and record.get("operation") == "worker_received"
        and record.get("trace_id") == trace_id
    ]
    worker_pid = worker_receives[0].get("pid") if len(worker_receives) == 1 else None
    worker_peer = [
        record
        for record in window
        if record.get("event.name") == "voice.dtls_transport"
        and record.get("pc_id") == pc_id
    ]
    joined = (
        isinstance(worker_pid, int)
        and bool(worker_peer)
        and all(
            record.get("trace_id") == trace_id and record.get("pid") == worker_pid
            for record in worker_peer
        )
    )
    initial_ids = [
        record.get("transport_id")
        for record in worker_peer
        if record.get("operation") == "observed"
    ]
    observed = (
        bool(initial_ids)
        and all(type(identity) is int for identity in initial_ids)
        and len(initial_ids) == len(set(initial_ids))
        and set(initial_ids) == {record.get("transport_id") for record in worker_peer}
        and any(
            record.get("transport_id") == 1
            and record.get("operation") == "statechange"
            and record.get("outcome") == "connected"
            for record in worker_peer
        )
    )
    server_teardowns, uncertain = worker_transport_teardowns(
        worker_peer, worker_clock, worker_window_start, worker_window_end
    )

    worker_gate = GateMarker(
        "AC-17",
        "worker-dtls-survives-through-matched-browser-connect",
        start="the matched browser peer applies the worker's SDP answer",
        end="that browser peer reaches connected",
        trace_id=trace_id,
        pc_id=pc_id,
        worker_pid=worker_pid,
        browser_peer=browser_peer,
    )
    worker_gate.measured.update(
        transports=worker_peer,
        answer_host_ns=worker_window_start,
        connected_host_ns=worker_window_end,
        worker_offset_ns=(worker_clock.low_ns, worker_clock.high_ns),
    )
    worker_gate.record(
        {
            "worker_states_joined_to_exact_offer": joined,
            "worker_transports_observed": observed,
            "no_worker_dtls_teardown_before_browser_connect": not server_teardowns,
        }
    )
    assert joined, f"no unambiguous worker for offer {trace_id!r}: {worker_peer!r}"
    assert observed, f"worker DTLS observation was incomplete: {worker_peer!r}"
    assert not server_teardowns, (
        f"the matched worker peer lost a DTLS transport: {server_teardowns!r}"
    )
    if uncertain:
        declare_void(
            "precondition",
            "a worker transport change overlaps an uncertain browser boundary",
            {"events": uncertain, **worker_gate.measured},
            pending={"worker_transport_clock_resolved": False},
            explains={"worker_transport_clock_resolved": "overlapping clock bounds"},
        )
    worker_gate.emit()
