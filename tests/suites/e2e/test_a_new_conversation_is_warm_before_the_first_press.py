"""AC-1 — eager connect + press-before-warm safety.

Field session (2026-07-28): a freshly created conversation sat showing
"waiting for the connection" and the first thing the owner said went into a
connection that was not there yet. The revised spec (AC-1) makes the binding,
relay-independent invariant explicit:

    press at T+0 after conversation creation -> no waiting state ever rendered,
    zero audio loss, utterance delivered in order.

Two tests carry AC-1:

* `test_a_press_before_warm_loses_nothing_and_shows_no_waiting_state` — the
  binding behavioural invariant. It makes the not-warm condition DETERMINISTIC
  rather than hoping the relay is slow: the `/api/offer` answer is held on the
  wire, so the data channel is provably still closed when the owner releases.
  Holding a request is latency injection — a slow network — not mocking the
  transport: the real offer, real answer, real ICE, real STT all still happen,
  just later. This is exactly the 4G case the TURN relay exists to stand in for.

* `test_the_connect_segments_stay_within_their_app_budgets` — the segment
  budget. It measures the four marks the spec gates and records them every run:
    t_create -> t_negotiate_success   app        HARD <= 1.5s
    t_negotiate -> t_peer_connected   transport  RECORD ONLY
    t_dc_open -> t_listening          app        HARD <= 500ms
  (`t_press -> audio_captured` is asserted behaviourally as zero-loss in the
  first test; capture engaging before warm is what makes the delivery possible.)

Real e2e: `speaking_page` drives the shipped app in a real browser with a real
getUserMedia fed a real WAV (the spec permits a fake capture device fed a real
recording for AC-1..AC-7 — the mic driver is not the subsystem under test),
against `real_voice_server` (real backend, real transport through the TURN
relay, real Whisper). Nothing under test is stubbed.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Page, expect
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

from tests.suites.e2e.voice_helpers import (
    V62_CAPTURE_PROBE,
    assert_v62_capture_probe_clean,
)
from tests.utils.gate_marker import GateMarker
from tests.utils.inference_work import CLOSING_EVENTS, open_inference_work
from tests.utils.server_events import ServerEventCursor
from tests.utils.type_contracts import PointerDispatcher

pytestmark = pytest.mark.e2e

# The hard connect segment budgets in the spec.
CREATE_TO_NEGOTIATE_BUDGET_MS = 1_500
# The spec's segment table gates the two halves of that span separately, and the
# 2026-07-28 ruling on the split refused record-only for either half: the client
# builds and posts the offer (`create -> offer_post`, HARD <=1.5s), then the
# server has to answer it (`offer_post -> offer_answer`, HARD <=500ms). Only the
# combined span was ever asserted here, so the server-answer gate the table calls
# HARD has never actually been enforced by a test.
CREATE_TO_OFFER_POST_BUDGET_MS = 1_500
OFFER_POST_TO_ANSWER_BUDGET_MS = 500
# How long the page may take to hand over an `/api/offer` response that has
# already arrived (Resource Timing `responseEnd` -> the fetch resolving). With
# nothing holding it, that is under 9 ms (0.2-1.0 ms on the worklet, 0.3-8.9 ms
# with the browser's audio service already running). At `55986e0` the first
# connect on the track processor held it 77-372 ms behind the audio service the
# connect's own getUserMedia launched, and the 500 ms answer leg above still
# passed 14 of 15 such runs: it cannot see this.
OFFER_DELIVERY_BUDGET_MS = 50
# Heartbeat lateness that counts as the page's own main thread being busy, the
# same line the stall summary below draws (`late>20ms`).
MAIN_THREAD_CONTENTION_LATE_MS = 20
NEGOTIATE_TO_ICE_BUDGET_MS = 500
ICE_TO_DCOPEN_BUDGET_MS = 500
DCOPEN_TO_LISTENING_BUDGET_MS = 500
SERVER_FIRST_SEND_BUDGET_MS = 500
# NO WHOLE-CONNECT BOUND HERE, AND THAT IS A DECISION, NOT AN OMISSION.
# `CREATE_TO_LISTENING_BUDGET_MS = 3_500` lived here briefly and came out under
# adversarial review. It was not a tautology -- `negotiate -> dc_open` is ungated,
# so it did constrain something nothing else did -- but three objections killed it.
# Its 500ms allowance for the TBD cell was set by symmetry with the other cells,
# which is a fitted constant with an argument draped over it. One of its endpoints
# was the unsound `ice_connected` mark. And 3500ms permits rendering a waiting
# state for 3.4 seconds, while AC-1's text forbids one being rendered at all: a
# duration can never enforce a presence contract. What replaces it is the ordering
# assert at the end of this function, which has no constant to defend.
# Watching the ring come up must not itself hang the lane; well above the real
# number so a failure reports how far past the budget it was, not just "timed out".
CONNECT_CEILING_MS = 30_000

# The press test's reply runs whole before an idle connect is measured: its
# decode, its words and its speech on the loaded lane. The AC-7 carrier's ceiling.
QUIET_CEILING_MS = 120_000

# How long the button is held after capture engages: long enough to feed the
# capture a real slice of speech, short enough to release well before the relay
# has the channel open (~5-6s, proven by the segment test) — so release is
# reliably into a not-yet-warm connection, which is the case AC-1 is about.
HOLD_MS = 1_500

# How long the eager offer POST may take to reach its answer gate. The microphone
# and candidate gathering now proceed concurrently, so the offer can arrive
# before the press ends. Generous: this bounds a wiring check, not a budget.
HOLD_WIRING_CEILING_MS = 15_000

# The bubble the owner's screenshot was a column of, in every shipped language.
# AC-1: this text must never be rendered for a press into a connection that is
# merely still coming up — only a genuinely failed/absent one, which a freshly
# created (eagerly connecting) conversation is not.
WAITING_BUBBLES = (
    "Voice message — waiting for the connection.",
    "Mensaje de voz — esperando la conexión.",
    "Mensagem de voz — aguardando a conexão.",
)

# Injected before the app runs. It marks the connect milestones on one page
# clock, records every waiting-bubble sighting for all time (a point-in-time
# check would miss a bubble that flickered), and keeps the server's turn
# confirmations so delivery can be proven from the wire, not the screen.
_INSTRUMENT = """
(() => {
  // One bucket per measured leg, not one per page. A page's lifetime holds work
  // that belongs to no connect -- the boot ICE prewarm is one -- and a
  // page-lifetime `__seg` with first-write-wins bound each milestone to whoever
  // reached it first, which is how subdivisions of the leg under test came out
  // negative. Every wrapper below that has a continuation captures its bucket at
  // CALL time, so a late `gum_done` or `offer_answer` from a connect that has
  // been superseded settles into its own leg and can never contaminate this one.
  window.__segs = [];
  const stamp = (bucket, k) => { if (bucket[k] === undefined) bucket[k] = performance.now(); };
  const openLeg = () => { const s = {}; window.__segs.push(s); window.__seg = s; return s; };
  const leg = () => window.__seg;
  openLeg();
  const mark = (k) => stamp(leg(), k);
  window.__mark = mark;
  // Opened just before the click that starts a connect, so the click's own work
  // is the first thing in the leg and nothing before it can be.
  window.__legStart = () => { const s = openLeg(); stamp(s, 'create'); return s.create; };

  // Whether the main thread was RUNNING, as opposed to what it ran. `longtask`
  // answers the second question and reports nothing below 50ms, so a thread that
  // is unavailable without executing any long task -- descheduled by the host, or
  // blocked inside a native call -- is invisible to it. This timer is: it asks to
  // be woken every 4ms and records how late it actually was, so a gap here means
  // no JS ran at all for that long, which is a different defect from slow JS.
  // `scheduled` is read BEFORE the timer is armed. Reading it inside the
  // callback instead makes the subtraction the callback's own start minus
  // itself, which is zero however long the thread was away -- an instrument that
  // reports a quiet thread unconditionally, including across a 10s gap.
  window.__lag = [];
  (function pump() {
    const scheduled = performance.now();
    setTimeout(() => {
      // Every wakeup, not just the late ones. A span the thread was absent for
      // and a span it was present and merely not given the work look identical
      // from a list of stalls: both show no stall. The count of wakeups inside
      // the span is what separates them -- ~n/4 wakeups means the thread was
      // idle and available, and the continuation was not scheduled.
      const late = performance.now() - scheduled - 4;
      if (window.__lag.length < 6000) {
        window.__lag.push({ at: Math.round(scheduled), late: Math.round(late * 10) / 10 });
      }
      pump();
    }, 4);
  })();

  // What occupied the main thread while the app-built offer leg ran.
  // Record-only: nothing asserts on these tasks, they name what fills the leg.
  window.__longtasks = [];
  try {
    new PerformanceObserver((list) => {
      for (const entry of list.getEntries()) {
        const source = entry.attribution && entry.attribution[0];
        window.__longtasks.push({
          at: Math.round(entry.startTime),
          ms: Math.round(entry.duration),
          from: (source && (source.containerName || source.containerSrc || source.name)) || entry.name,
        });
      }
    }).observe({ type: 'longtask', buffered: true });
  } catch (_) { /* Chromium-only; the Firefox leg keeps the marks alone. */ }

  const NPC = window.RTCPeerConnection;
  const peers = new WeakMap();
  const selected = new WeakMap();
  const answers = new WeakMap();
  const stampPeer = (peer, key) => {
    const sample = peers.get(peer);
    if (!sample) return;
    stamp(sample.marks, key);
    if (selected.get(sample.leg) === sample) sample.leg[key] = sample.marks[key];
  };
  const srd = NPC.prototype.setRemoteDescription;
  NPC.prototype.setRemoteDescription = function (...a) {
    const sample = peers.get(this);
    const observed = answers.get(a[0]);
    const invoked = performance.now();
    const applying = srd.apply(this, a);
    if (sample && observed?.leg === sample.leg) {
      void applying.then(() => {
        const s = sample.leg;
        if (selected.has(s)) {
          s.offer.ambiguous = true;
          return;
        }
        const {leg: _, trace, pcId, ...offerMarks} = observed;
        sample.marks.negotiate = invoked;
        selected.set(s, sample);
        Object.assign(s, sample.marks, offerMarks, {offer: {trace, pcId}});
      }, () => {});
    }
    return applying;
  };

  const co = NPC.prototype.createOffer;
  NPC.prototype.createOffer = function (...a) {
    stampPeer(this, 'offer_build_start');
    return co.apply(this, a).then((o) => { stampPeer(this, 'offer_built'); return o; });
  };
  const sld = NPC.prototype.setLocalDescription;
  NPC.prototype.setLocalDescription = function (...a) {
    return sld.apply(this, a).then((v) => { stampPeer(this, 'local_desc_set'); return v; });
  };
  const md = navigator.mediaDevices;
  if (md && md.getUserMedia) {
    const gum = md.getUserMedia.bind(md);
    md.getUserMedia = function (...a) {
      const bucket = leg();
      stamp(bucket, 'gum_start');
      return gum(...a).then((s) => { stamp(bucket, 'gum_done'); return s; });
    };
  }

  // What happens between the microphone arriving and the offer being built was
  // measured by nothing, and it was 1376ms of a 3314ms failure — larger than
  // every named span except gum itself. Attributing that overage to the one
  // number the instrument happened to cover is how an instrument decides an RCA
  // instead of informing it. These partition the gap: an audio graph is stood
  // up (a context, and a worklet module that is fetched and compiled over the
  // wire), then a peer is built. Pass-through wrappers, installed before app JS.
  // Every construction, not the first one. `audio_ctx` is first-write-wins and
  // the app builds four contexts from three call sites, so the mark named
  // whichever ran first -- a cue player, usually -- and the 2.2s that follows it
  // was read as one span when it spans two unrelated objects. The constructor is
  // synchronous, so `ms` here is main-thread time held: the number that decides
  // whether standing up the capture graph is what starves the rest of connect.
  window.__audioctx = [];
  const AC = window.AudioContext;
  if (AC) {
    window.AudioContext = class extends AC {
      constructor(...a) {
        mark('audio_ctx');
        const at = performance.now();
        super(...a);
        window.__audioctx.push({
          at: Math.round(at),
          ms: Math.round((performance.now() - at) * 10) / 10,
          rate: (a[0] && a[0].sampleRate) || 'default',
        });
      }
    };
  }
  // Which synchronous call held the thread. The stall meter proves the renderer
  // stopped answering a 4ms timer for 10s while the server's own liveness beat
  // kept ticking every 260ms -- so the block is native work this page entered,
  // not a frozen host. The JS in that window is trivial (`applyMicMode` sets one
  // boolean), which leaves the Web Audio and media entry points it calls into.
  // Each is timed around the real call and passes its arguments and result
  // through untouched.
  window.__slow = [];
  const timed = (owner, name) => {
    const original = owner && owner[name];
    if (typeof original !== 'function') return;
    owner[name] = function (...a) {
      const at = performance.now();
      try {
        return original.apply(this, a);
      } finally {
        const ms = performance.now() - at;
        if (ms > 20) window.__slow.push({ call: name, at: Math.round(at), ms: Math.round(ms) });
      }
    };
  };
  const BAC = window.BaseAudioContext || window.AudioContext;
  for (const name of ['createAnalyser', 'createMediaStreamSource', 'createGain', 'close', 'resume', 'suspend']) {
    timed(BAC && BAC.prototype, name);
  }
  timed(window.URL, 'createObjectURL');
  if (window.AudioWorkletNode) {
    const AWN = window.AudioWorkletNode;
    window.AudioWorkletNode = class extends AWN {
      constructor(...a) {
        const at = performance.now();
        super(...a);
        const ms = performance.now() - at;
        if (ms > 20) window.__slow.push({ call: 'AudioWorkletNode', at: Math.round(at), ms: Math.round(ms) });
        // The first instant a spoken sample has anywhere to land. `worklet_done`
        // is only the module being compiled; the node has to exist and be wired
        // to the stream before capture can hold anything. AC-1 promises no audio
        // is lost from a press at T+0, so this is the mark 'listening' has to
        // come after.
        stamp(leg(), 'capture_ready');
      }
    };
  }
  if (window.MediaStreamTrackProcessor) {
    // The track-processor producer's equivalent: from its construction on the
    // microphone's clone, the processor's queue holds every captured frame.
    window.MediaStreamTrackProcessor = new Proxy(window.MediaStreamTrackProcessor, {
      construct(target, args) {
        const processor = Reflect.construct(target, args, target);
        stamp(leg(), 'capture_ready');
        return processor;
      },
    });
  }

  if (window.AudioWorklet) {
    const am = window.AudioWorklet.prototype.addModule;
    window.AudioWorklet.prototype.addModule = function (...a) {
      const s = leg();
      stamp(s, 'worklet_start');
      return am.apply(this, a).then((v) => { stamp(s, 'worklet_done'); return v; });
    };
  }
  const at = NPC.prototype.addTransceiver;
  NPC.prototype.addTransceiver = function (...a) {
    stampPeer(this, 'transceiver_added');
    return at.apply(this, a);
  };

  // Decompose create->negotiate: mark when the offer POST leaves and when its
  // answer returns, so client offer-build vs network+server-answer are separable.
  const origFetch = window.fetch;
  window.fetch = function (...a) {
    const url = (a[0] && a[0].url) || a[0] || '';
    const s = leg();
    if (typeof url === 'string' && url.indexOf('/api/offer') !== -1) {
      const postedAt = performance.now();
      s.offer_post ??= postedAt;
      return origFetch.apply(this, a).then((r) => {
        if (r.ok) {
          const observed = {
            leg: s,
            trace: r.headers.get('x-therapy-offer-trace'),
            selected_offer_post: postedAt,
            offer_answer: performance.now(),
          };
          const json = r.json;
          r.json = function (...args) {
            observed.offer_json_start = performance.now();
            const reading = json.apply(this, args);
            void reading.then((answer) => {
              observed.offer_json_end = performance.now();
              if (answer && typeof answer === 'object') {
                observed.pcId = answer.pc_id;
                answers.set(answer, observed);
              }
            }, () => {});
            return reading;
          };
        }
        return r;
      });
    }
    // RCA (AC-1 return-visit inflation): decompose the `worklet_done->pc_ctor`
    // span — which the connect code walks as `applyMicMode()` (sync) then
    // `await iceServers()` (this fetch) then `new RTCPeerConnection`. The fetch
    // duration alone decides whether the overage is the round trip or app work.
    // Since the warm-up gate came off `/api/ice-config`, the boot prewarm
    // succeeds and this pair normally belongs to the BOOT leg, not to a connect:
    // `iceServers()` awaits the prewarmed promise instead of fetching again. The
    // span is still worth stamping -- it is what proves the round trip stayed
    // outside the budgeted segment -- but it is only reported for the leg it
    // actually happened in.
    if (typeof url === 'string' && url.indexOf('/api/ice-config') !== -1) {
      stamp(s, 'ice_cfg_req');
      return origFetch.apply(this, a).then((r) => { stamp(s, 'ice_cfg_res'); return r; });
    }
    // The worklet source is warmed at page load, so `setupAudioCapture` should
    // await an already-settled promise. Stamped to prove that rather than assume
    // it: if this pair lands in a connect leg, the warm-up did not take and the
    // network is back inside the gum_done -> worklet_start gap.
    if (typeof url === 'string' && url.indexOf('mic-capture-worklet') !== -1) {
      stamp(s, 'worklet_src_req');
      return origFetch.apply(this, a).then((r) => { stamp(s, 'worklet_src_res'); return r; });
    }
    return origFetch.apply(this, a);
  };
  const create = NPC.prototype.createDataChannel;
  window.__received = [];
  window.RTCPeerConnection = class extends NPC {
    constructor(...a) {
      const sample = {leg: leg(), marks: {pc_ctor: performance.now()}};
      super(...a);
      peers.set(this, sample);
      this.addEventListener('iceconnectionstatechange', () => {
        if (['connected', 'completed'].includes(this.iceConnectionState)) {
          stampPeer(this, 'ice_connected');
        }
      });
    }
  };
  // Everything the client puts on the wire, and everything it tried to. A turn
  // that never leaves the page and a turn the server never answers look identical
  // from `__received` alone; this separates them. `send` is wrapped, not replaced:
  // the call is passed straight through and its throw re-thrown, so the app's own
  // retry sees exactly what it would have.
  window.__sent = [];
  window.__channels = [];
  NPC.prototype.createDataChannel = function (...a) {
    stampPeer(this, 'dc_created');
    const ch = create.apply(this, a);
    window.__channels.push({ label: ch.label, at: performance.now() });
    // The data channel opening is the SCTP association completing — a transport
    // milestone that happens AFTER ICE connects, not app work. Marked so the
    // ice->listening span can be split into its transport and app halves.
    ch.addEventListener('open', () => stampPeer(this, 'dc_open'));
    ch.addEventListener('close', () => window.__sent.push(['close', ch.label, performance.now()]));
    ch.addEventListener('message', (e) => {
      try { window.__received.push(JSON.parse(e.data)); } catch (_) {}
    });
    const origSend = ch.send;
    ch.send = function (payload) {
      let kind = 'other';
      try {
        const parsed = JSON.parse(payload);
        kind = parsed.type === 'audio_turn' ? `audio_turn:${parsed.phase}` : parsed.type;
      } catch (_) {}
      try {
        const value = origSend.call(this, payload);
        window.__sent.push([kind, this.readyState, performance.now()]);
        return value;
      } catch (error) {
        window.__sent.push([`THREW ${kind}`, this.readyState, performance.now()]);
        throw error;
      }
    };
    return ch;
  };

  // Prove the shipped dock gesture actually ran (rather than gating on an
  // internal capture flag): record every voice-start/voice-end the dock emits.
  window.__voice = [];
  document.addEventListener('therapy:voice-start', (e) => window.__voice.push(['start', e.detail && e.detail.mode, performance.now()]));
  document.addEventListener('therapy:voice-end', (e) => window.__voice.push(['end', e.detail && e.detail.cancelled, performance.now()]));
  // capture-v62 dispatches neither: its gestures as its capture worker receives them.
  (window.__v62CaptureListeners ||= []).push((r) => {
    if (r.kind === 'start') window.__voice.push(['start', r.mode, r.at]);
    else if (r.kind === 'end') window.__voice.push(['end', r.cancelled, r.at]);
  });

  const WAIT = %WAIT%;
  window.__waitingSeen = [];
  const scan = () => {
    const text = document.body ? (document.body.textContent || '') : '';
    if (WAIT.some((w) => text.includes(w))) window.__waitingSeen.push(performance.now());
  };
  const start = () => {
    const status = document.getElementById('status');
    if (status) {
      new MutationObserver(() => {
        // The one mark driven by the DOM rather than by a call, so it has no
        // call site to capture a leg from and stamps into whichever leg is
        // open. Guarded by `dc_open` -- the ordering the dc_open->listening
        // budget already assumes -- so a stale connect that reaches 'listening'
        // in the instant between `__legStart()` and the click cannot land here.
        const open = leg();
        if ((status.textContent || '').trim() === 'listening' && open.dc_open !== undefined) {
          stamp(open, 'listening');
        }
      }).observe(status, { childList: true, characterData: true, subtree: true });
    }
    new MutationObserver(scan).observe(document.body, { childList: true, subtree: true, characterData: true });
  };
  if (document.body) start();
  else document.addEventListener('DOMContentLoaded', start);
})();
""".replace("%WAIT%", str(list(WAITING_BUBBLES)))


def _instrument(page: Page) -> None:
    page.add_init_script(_INSTRUMENT + V62_CAPTURE_PROBE)


def _collect_console(page: Page) -> list[str]:
    """Keep the page's own console and uncaught errors for the failure report.

    The app narrates the one failure that silences a turn entirely — the capture
    worklet failing to load — to `console.warn` and nowhere else. Without this a
    run where capture died and a run where the wire dropped the turn produce the
    same empty evidence.
    """
    log: list[str] = []
    page.on("console", lambda message: log.append(f"{message.type}: {message.text}"))
    page.on("pageerror", lambda error: log.append(f"pageerror: {error}"))
    return log


#: Hold the `/api/offer` answer until the test lets it go.
#:
#: Without this the "not warm" condition is a race against connect speed rather
#: than a property of the test, and it is a race the test lost: measured, the
#: data channel opened 743ms BEFORE the release it is supposed to precede, so
#: the buffered path this test exists to cover was never entered. Connect is
#: ~1.4s and the hold is 1.5s; nothing but luck decided the order.
#:
#: Delaying the request in the page rather than intercepting it keeps the offer,
#: the answer, the ICE and the STT real -- this injects latency, the thing a
#: slow network does, and mocks no part of the transport.
_HOLD_OFFER = """
(() => {
  const origFetch = window.fetch;
  window.__offerHeld = false;
  const gate = new Promise((resolve) => { window.__releaseOffer = resolve; });
  window.fetch = function (...a) {
    const url = (a[0] && a[0].url) || a[0] || '';
    if (typeof url === 'string' && url.indexOf('/api/offer') !== -1) {
      window.__offerHeld = true;
      return gate.then(() => origFetch.apply(this, a));
    }
    return origFetch.apply(this, a);
  };
})();
"""


def _hold_offer_answer(page: Page) -> None:
    """Install the offer hold; pairs with `_release_offer_answer`."""
    page.add_init_script(_HOLD_OFFER)


def _release_offer_answer(page: Page) -> None:
    """Let the held offer go, and prove it was actually held first.

    Observation window (G-17): the hold is asserted until
    `HOLD_WIRING_CEILING_MS`, not sampled at a single instant. The eager offer may
    reach the gate before or after the microphone release; waiting does not weaken
    the assertion because a hold that is not wired never sets the flag. AC-1's
    precondition — channel closed at release — is asserted separately by the
    caller: the channel cannot open before the answer this gate is holding.
    """
    try:
        page.wait_for_function(
            "() => window.__offerHeld === true", timeout=HOLD_WIRING_CEILING_MS
        )
    except PlaywrightTimeoutError:
        raise AssertionError(
            "the offer was never held, so this run never had the closed channel "
            "it is meant to press into — the hold is not wired up"
        ) from None
    page.evaluate("() => window.__releaseOffer()")


def _create_new_conversation(page: Page, server: str) -> float:
    """Open the app and create a blank conversation; return the create mark (ms)."""
    page.goto(f"{server}/")
    history = page.locator("#history")
    if history.is_visible():
        history.click()
    # Opened BEFORE the click, not stamped after it: the connect the click
    # starts is asynchronous, and its first milestones can be stamped before a
    # round trip to stamp `create` would return.
    t_create = float(page.evaluate("() => window.__legStart()"))
    page.locator("#session-new").click()
    return t_create


def _press_mic(page: Page) -> None:
    """Put a finger on the halo and hold past the dock's tap/hold threshold.

    The dock (`ui/voice-dock.js`) binds `pointerdown`/`pointerup` on `#mic` and
    only after HOLD_MS (200ms) of a held primary pointer does it emit
    `therapy:voice-start` with mode 'hold' — the event app.js turns into capture.
    A synthetic `mouse.down()` never satisfied that guard, so we dispatch real
    pointer events at the halo with a stable pointerId (pointerup must match it).
    We wait on the shipped `therapy:voice-start`, the true observable of a press;
    on capture-v62, which dispatches none, on the hold its capture worker armed
    and the dock promoted (`V62_CAPTURE_PROBE`).
    """
    mic = page.locator("#mic")
    mic.scroll_into_view_if_needed()
    box = mic.bounding_box()
    assert box is not None, "the microphone button was not on screen to press"
    cx = box["x"] + box["width"] / 2
    cy = box["y"] + box["height"] / 2
    page.evaluate("() => window.__mark('press')")
    cast("PointerDispatcher", mic).dispatch_event(
        "pointerdown",
        {
            "pointerId": 1,
            "isPrimary": True,
            "button": 0,
            "buttons": 1,
            "clientX": cx,
            "clientY": cy,
        },
    )
    # The dock's 200ms hold timer must elapse for the hold turn to begin; wait on
    # the emitted event, not the clock, so this is a real observable not a sleep.
    page.wait_for_function(
        "() => (window.__voice || []).some((v) => v[0] === 'start' && v[1] === 'hold')",
        timeout=5_000,
    )
    assert_v62_capture_probe_clean(page)


def _release_mic(page: Page) -> None:
    """Lift the finger; pointerId must match the press or the dock ignores it."""
    box = page.locator("#mic").bounding_box()
    assert box is not None, "the microphone button vanished before release"
    cast("PointerDispatcher", page.locator("#mic")).dispatch_event(
        "pointerup",
        {
            "pointerId": 1,
            "isPrimary": True,
            "button": 0,
            "buttons": 0,
            "clientX": box["x"] + box["width"] / 2,
            "clientY": box["y"] + box["height"] / 2,
        },
    )


def test_a_press_before_warm_loses_nothing_and_shows_no_waiting_state(
    speaking_page: Page, real_voice_server: str
) -> None:
    """The point: I speak the instant the conversation exists, and nothing is lost.

    The offer answer is held on the wire, so the data channel is certainly still
    closed when I let go — this is the worst case, a press into a connection that
    has not warmed, made deterministic. The old code answered it with a "waiting
    for the connection" bubble and a 15s countdown to failure. AC-1 says the
    audio is buffered and flushed when the channel opens, the turn is delivered,
    and that alarming waiting state is never shown.
    """
    page = speaking_page
    _instrument(page)
    console = _collect_console(page)
    _hold_offer_answer(page)

    _create_new_conversation(page, real_voice_server)

    gate = GateMarker(
        "AC-1",
        "press-before-warm-loses-nothing-and-shows-no-waiting-state",
        start="mic press into held offer answer",
        end="user message confirmed and rendered",
        server=real_voice_server,
    )
    _press_mic(page)  # returns once the dock has emitted therapy:voice-start 'hold'
    page.evaluate("() => window.__mark('audio_captured')")
    assert page.evaluate("() => window.__therapyCaptureKind") == "mstp"
    # Keep the button down for a real utterance's worth of time: the fake device
    # is playing a real WAV into the graph, and the worklet (loaded during connect,
    # ~1s in) records it. This models the owner holding while speaking; it is the
    # utterance's own duration, not a wait on an internal flag.
    page.wait_for_timeout(HOLD_MS)
    _release_mic(page)

    # The moment of the defect: released, channel still closed. The waiting bubble
    # must not be here now (and the observer proves it was never here at all).
    waiting_at_release = page.evaluate("() => window.__waitingSeen.length")
    gate.measured["waiting_seen_at_release"] = waiting_at_release
    gate.record({"no_waiting_state_at_release": waiting_at_release == 0})
    assert waiting_at_release == 0, (
        "I pressed the instant the conversation existed, spoke, and let go before "
        "the connection had warmed — and the app showed me 'waiting for the "
        "connection', the exact bubble from the field session, instead of quietly "
        "holding my words until it could send them"
    )

    # The press is over and the channel never opened during it, which is the
    # whole point — assert it rather than trusting the hold to have arranged it.
    # This is AC-1's precondition: without a closed channel at release there is no
    # buffered path under test, and a green run would prove nothing.
    assert page.evaluate("() => window.__seg.dc_open === undefined"), (
        "the data channel opened while the button was still down, so this run "
        "never exercised a press into a connection that had not warmed — the "
        "held answer did not hold"
    )

    # Let the answer through so the connection can finish.
    _release_offer_answer(page)

    # Now let the connection finish and prove the held words were delivered whole:
    # the server confirms the turn (so no audio was lost), and exactly one of my
    # messages is on screen (so nothing was dropped or duplicated).
    try:
        page.wait_for_function(
            """() => (window.__received || []).some(
                (m) => m && (m.type === 'audio_turn_received' || m.type === 'audio_turn_ack'))""",
            timeout=CONNECT_CEILING_MS,
        )
    except PlaywrightTimeoutError:
        # Say what did happen, not only what did not. The old message asserted
        # the audio had been lost, and the server log disagrees -- it negotiates
        # and produces a turn on runs that fail here -- so the message was
        # sending every reader after the wrong thing. These four are what
        # separate "the client never sent" from "the reply never arrived".
        seen = page.evaluate(
            """() => ({
              received: (window.__received || []).map((m) => m && m.type),
              sent: window.__sent || [],
              channels: window.__channels || [],
              voice: window.__voice || [],
              marks: window.__seg || {},
              channel: (window.__seg || {}).dc_open ? 'opened' : 'never opened',
              bubbles: [...document.querySelectorAll('.msg')].map(
                (m) => `${m.className}=${(m.textContent || '').trim().slice(0, 80)}`),
            })"""
        )
        gate.measured["channel"] = seen["channel"]
        gate.record({"turn_confirmed_by_server": False})
        raise AssertionError(
            "the held message was never confirmed by the server within "
            f"{CONNECT_CEILING_MS}ms. data channel {seen['channel']}; "
            f"messages received: {seen['received']}; "
            f"put on the wire: {seen['sent']}; "
            f"channels created: {seen['channels']}; "
            f"on screen: {seen['bubbles']}; "
            f"dock events: {seen['voice']}; marks: "
            f"{sorted(seen['marks'].items(), key=lambda kv: kv[1])}; "
            f"console: {console}"
        ) from None
    gate.record({"turn_confirmed_by_server": True})

    try:
        expect(page.locator(".msg.user")).to_have_count(1, timeout=CONNECT_CEILING_MS)
    except AssertionError:
        gate.measured["user_message_count"] = page.locator(".msg.user").count()
        gate.record({"single_user_message_rendered": False})
        raise
    gate.measured["user_message_count"] = 1
    gate.record({"single_user_message_rendered": True})
    waiting_after_delivery = page.evaluate("() => window.__waitingSeen.length")
    gate.measured["waiting_seen_after_delivery"] = waiting_after_delivery
    gate.record({"no_waiting_state_after_delivery": waiting_after_delivery == 0})
    assert waiting_after_delivery == 0, (
        "the message was delivered, but at some point along the way the app still "
        "flashed the 'waiting for the connection' state AC-1 forbids"
    )
    gate.emit()


def _wait_for_no_inference_in_flight(log_path: Path) -> None:
    """Hold until the shared server is doing no recognition or reply work.

    The press test before these ends once its message is confirmed, and its
    decode and reply keep running on the same server: a connect measured then
    is a loaded connect (AC-12's case), not the idle one these budgets are for.
    Waking on the decode's end alone returned into the gap before its reply
    started, which is where every gate red of these connects was measured.
    """
    deadline = time.monotonic() + QUIET_CEILING_MS / 1000
    # Opened before the first count, so a closer appended after it still wakes us.
    with ServerEventCursor(log_path) as cursor:
        while True:
            counted = {id(event.record) for event in cursor.snapshot()}
            records: list[dict[str, object]] = []
            # The piece after the last newline may be a record still being written.
            *lines, _partial = log_path.read_text(encoding="utf-8").split("\n")
            for line in lines:
                if not line.startswith("{"):
                    continue
                record = json.loads(line)
                if isinstance(record, dict):
                    records.append(cast("dict[str, object]", record))
            in_flight = open_inference_work(records)
            if all(open_count <= 0 for open_count in in_flight.values()):
                return
            remaining = deadline - time.monotonic()
            try:
                if remaining <= 0:
                    raise TimeoutError
                cursor.wait_for(
                    lambda record, counted=counted: (
                        id(record) not in counted
                        and record.get("event.name") in CLOSING_EVENTS
                    ),
                    timeout=remaining,
                )
            except TimeoutError:
                raise AssertionError(
                    "the shared server never went quiet before an idle measurement: "
                    f"{in_flight}"
                ) from None


def test_the_connect_segments_stay_within_their_app_budgets(
    speaking_page: Page,
    real_voice_server: str,
    real_voice_server_log_path: Path,
    record_property: object,
) -> None:
    """Gate each connect segment and the worker's first send without a press."""
    page = speaking_page
    _instrument(page)
    _wait_for_no_inference_in_flight(real_voice_server_log_path)

    with ServerEventCursor(real_voice_server_log_path) as server_events:
        t_create = _create_new_conversation(page, real_voice_server)
        _await_listening(page, which="first")
        _gate_connect_segments(
            page, t_create, record_property, server_events, label="first"
        )
    _assert_the_answer_reaches_the_page_when_it_arrives(page, label="first")


def _assert_the_answer_reaches_the_page_when_it_arrives(
    page: Page, *, label: str
) -> None:
    """The page's offer fetch resolves once its response has arrived, not later.

    Observation window: the leg's `/api/offer` from Resource Timing `responseEnd`
    (the response fully arrived) to the page's `offer_answer` milestone (the
    fetch resolving), on the first connect of a fresh page. Reddening value:
    `OFFER_DELIVERY_BUDGET_MS`. A gap over it reds one of two ways and never
    passes: under CONTENTION when a long task, or a heartbeat woken more than
    `MAIN_THREAD_CONTENTION_LATE_MS` late, overlaps the window (the page's own
    main thread is a suspect), otherwise as a HELD delivery (the browser held a
    response the page was free to take).
    """
    seg = cast(dict[str, float], page.evaluate("() => window.__seg"))
    timing = cast(dict[str, float] | None, _resource_timing(page, "/api/offer"))
    assert timing is not None, f"AC-1[{label}] no resource timing entry for /api/offer"
    opened, closed = timing["responseEnd"], seg["offer_answer"]
    gap = closed - opened
    kind = page.evaluate("() => window.__therapyCaptureKind")
    print(
        f"AC-1[{label}] offer delivery (ms): responseEnd->offer_answer={gap:.1f} "
        f"producer={kind}"
    )
    if gap <= OFFER_DELIVERY_BUDGET_MS:
        return
    long_tasks = [
        task
        for task in cast(
            list[dict[str, float]], page.evaluate("() => window.__longtasks || []")
        )
        if task["at"] < closed and task["at"] + task["ms"] > opened
    ]
    late_beats = [
        beat
        for beat in cast(
            list[dict[str, float]], page.evaluate("() => window.__lag || []")
        )
        if beat["late"] > MAIN_THREAD_CONTENTION_LATE_MS
        and beat["at"] + 4 < closed
        and beat["at"] + 4 + beat["late"] > opened
    ]
    window = (
        f"window responseEnd={opened:.1f} -> offer_answer={closed:.1f} "
        f"(first connect, producer={kind}); reddening value "
        f"{OFFER_DELIVERY_BUDGET_MS} ms"
    )
    if long_tasks or late_beats:
        raise AssertionError(
            f"AC-1[{label}] CONTENTION: the offer answer reached the page {gap:.1f} ms "
            f"after its response arrived while the page's main thread was busy "
            f"(long tasks {long_tasks}, heartbeats late >"
            f"{MAIN_THREAD_CONTENTION_LATE_MS} ms {late_beats}); {window}"
        )
    raise AssertionError(
        f"AC-1[{label}] HELD DELIVERY: the offer answer reached the page {gap:.1f} ms "
        f"after its response arrived, with no long task and no late heartbeat in the "
        f"window: the browser held a response the page was free to take; {window}"
    )


def _held_across(
    tasks: list[dict[str, float | str]], opened: float, closed: float, span_ms: float
) -> str:
    """How much of `opened -> closed` the main thread was already busy for.

    Tasks that straddle either edge count: a task that started before the span
    and ran into it is exactly the kind that pushes the span out.
    """
    during = [
        task
        for task in tasks
        if opened <= cast(float, task["at"]) + cast(float, task["ms"])
        and cast(float, task["at"]) <= closed
    ]
    held = sum(cast(float, task["ms"]) for task in during)
    return f"held={held:.0f} of {span_ms:.0f} count={len(during)} " + " ".join(
        f"{task['from']}@{task['at']}+{task['ms']}" for task in during[:12]
    )


def _resource_timing(page: Page, route: str) -> object:
    """The browser's own breakdown of one request, rather than a hypothesis.

    `workerStart` is the service worker (this is a PWA, and a worker controls
    every load after the one that registers it), `connectStart/End` the socket,
    and `requestStart -> responseStart` the server -- which its own `api.request`
    events put at 5-34ms for `/api/ice-config` and 40-845ms for `/api/offer`.
    """
    return page.evaluate(
        """(route) => {
          const hit = performance.getEntriesByType('resource')
            .filter((e) => e.name.indexOf(route) !== -1).pop();
          if (!hit) return null;
          const at = (v) => Math.round(v * 10) / 10;
          return {
            duration: at(hit.duration), workerStart: at(hit.workerStart),
            fetchStart: at(hit.fetchStart), connectStart: at(hit.connectStart),
            connectEnd: at(hit.connectEnd), requestStart: at(hit.requestStart),
            responseStart: at(hit.responseStart), responseEnd: at(hit.responseEnd),
          };
        }""",
        route,
    )


def _gate_connect_segments(
    page: Page,
    t_create: float,
    record_property: object,
    server_events: ServerEventCursor,
    *,
    label: str,
) -> None:
    """Read the connect marks off the one page clock, log them all, gate the app's.

    Observation window (G-17): every mark below is taken from a single
    `performance.now()` timeline in the page, opened by `create` — stamped by
    `window.__legStart()` in the instant before the conversation-creation click —
    and closed by `listening`, the ring's own text transition. Nothing outside
    that window is measured, and the window is per-LEG, not per-navigation:
    re-initialising `window.__seg` on each page load was not enough, because one
    navigation also runs the boot ICE prewarm, and `create` taken *after* the
    click lands after the connect that click started has already called
    getUserMedia. Both put marks in the leg that the leg did not produce, and
    both are what the two asserts below now refuse.
    """
    seg = cast(
        "dict[str, float]",
        page.evaluate(
            "() => { const { offer, ...marks } = window.__seg; return marks; }"
        ),
    )
    offer = cast("dict[str, object]", page.evaluate("() => window.__seg.offer || {}"))
    pc_id = offer.get("pcId")
    single_answer = offer.get("ambiguous") is not True
    first_send: float | None = None
    if isinstance(pc_id, str) and pc_id:
        try:
            event = server_events.wait_for_fields(
                {
                    "event.name": "voice.sctp_first_send",
                    "operation": "first_data_channel_send",
                    "pc_id": pc_id,
                },
                timeout=2.0,
            )
        except TimeoutError:
            pass
        else:
            value = event.record.get("duration_ms")
            if event.record.get("outcome") == "written" and type(value) in (float, int):
                first_send = float(cast("int | float", value))
    first_send_in_budget = (
        first_send is not None and 0 <= first_send <= SERVER_FIRST_SEND_BUDGET_MS
    )
    # The TURN round trip is the one span worth reading from OUTSIDE this leg.
    # Since the warm-up gate came off `/api/ice-config`, the boot prewarm
    # succeeds and `iceServers()` awaits it instead of fetching again — so the
    # fetch belongs to the boot leg, and "it happened outside the budgeted
    # segment" is exactly the property to record. Finding it in this leg instead
    # would mean the prewarm did not take, which is why the leg it came from is
    # reported alongside the number rather than quietly averaged in.
    boot = cast(dict[str, float], page.evaluate("() => window.__segs[0] || {}"))
    ice_cfg_from = seg if seg.get("ice_cfg_req") is not None else boot
    ice_cfg_where = "connect-leg" if ice_cfg_from is seg else "boot"
    ice_cfg_ms = (
        ice_cfg_from["ice_cfg_res"] - ice_cfg_from["ice_cfg_req"]
        if ice_cfg_from.get("ice_cfg_req") is not None
        and ice_cfg_from.get("ice_cfg_res") is not None
        else float("nan")
    )
    # `offer_post`/`offer_answer` are required, not optional. They bound a HARD
    # gate now, and a gate whose value the run never emitted is a hole, not a pass.
    for key in (
        "transceiver_added",
        "offer_post",
        "selected_offer_post",
        "offer_answer",
        "negotiate",
        "ice_connected",
        "dc_open",
        "listening",
    ):
        assert seg.get(key) is not None, f"never observed the {key!r} milestone: {seg}"

    create_to_negotiate = seg["negotiate"] - t_create
    # The two halves of create->negotiate, gated separately per the spec's table:
    # create->offer_post is the client building and posting the offer;
    # offer_post->offer_answer is the round trip plus the server building the answer.
    create_to_offer_post = seg["offer_post"] - t_create
    offer_post_to_answer = seg["offer_answer"] - seg["offer_post"]
    json_read_ms = (
        seg["offer_json_end"] - seg["offer_json_start"]
        if seg.get("offer_json_end") is not None
        and seg.get("offer_json_start") is not None
        else None
    )

    # Subdivide the client leg so the segment-boundary question is decided by a
    # number. Microphone acquisition is printed as a concurrent branch; the
    # peer/transceiver/offer chain partitions the app-owned offer leg.
    def _span(a: str, b: str) -> str:
        start, end = seg.get(a), seg.get(b)
        if start is None or end is None:
            return f"{a}->{b}=MISSING"
        return f"{a}->{b}={round(end - start)}"

    print(
        f"AC-1[{label}] client-leg subdivision (ms): "
        + " ".join(
            (
                _span("create", "gum_start"),
                _span("gum_start", "gum_done"),
                _span("create", "pc_ctor"),
                _span("pc_ctor", "dc_created"),
                _span("dc_created", "transceiver_added"),
                _span("transceiver_added", "offer_build_start"),
                _span("offer_build_start", "offer_built"),
                _span("offer_built", "local_desc_set"),
                _span("local_desc_set", "selected_offer_post"),
            )
        )
    )
    # Record-only: what held the main thread while the leg ran. Tasks that
    # straddle `create` are kept: those are exactly the kind that push a leg out.
    tasks = cast(
        list[dict[str, float | str]],
        page.evaluate("() => window.__longtasks || []"),
    )
    print(
        f"AC-1[{label}] main-thread long tasks in leg (ms): "
        + _held_across(tasks, seg["create"], seg["offer_post"], create_to_offer_post)
    )

    # The two readings above and below, asked of `offer_post -> offer_answer`.
    # That span is stamped in a `.then()`, so it charges the budget for time the
    # response spent waiting on a busy main thread, and its server half is
    # separately in `server.log` as `voice.offer` -- which the 2026-09-04 batch
    # put at 40-844ms against a browser-measured 75-1269ms. This is what decides
    # whether the difference is the wire, the service worker, or the stamp.
    print(
        f"AC-1[{label}] main-thread long tasks across the offer POST (ms): "
        + _held_across(
            tasks, seg["offer_post"], seg["offer_answer"], offer_post_to_answer
        )
    )

    # The same question asked of the boot fetch itself, which is where the time
    # actually sits: the server answers this route in 5-34ms (its own
    # `api.request` events), yet the client reads 300-960ms for it on a return
    # visit even with the host quiet. That gap is the `.then()` waiting for the
    # main thread, and these are what it waited behind.
    if (
        ice_cfg_from.get("ice_cfg_req") is not None
        and ice_cfg_from.get("ice_cfg_res") is not None
    ):
        print(
            f"AC-1[{label}] main-thread long tasks across the {ice_cfg_where} ICE "
            "fetch (ms): "
            + _held_across(
                tasks,
                ice_cfg_from["ice_cfg_req"],
                ice_cfg_from["ice_cfg_res"],
                ice_cfg_ms,
            )
        )

    for route in ("/api/ice-config", "/api/offer"):
        print(f"AC-1[{label}] {route} resource timing: {_resource_timing(page, route)}")
    # Both timelines are the same `performance.now()` origin, so printing the two
    # offer marks next to the resource entry above says which SIDE of the fetch a
    # gap is on: `offer_post -> fetchStart` is the call being dispatched late,
    # `responseEnd -> offer_answer` is the `.then()` being run late. The batch at
    # `3294316` needs this because the browser span ran 2-3x the resource entry's
    # own `duration` with zero long tasks across it, which neither the server nor
    # the wire nor a blocked main thread explains.
    print(
        f"AC-1[{label}] offer marks: first_post={seg['offer_post']:.1f} "
        f"selected_post={seg['selected_offer_post']:.1f} "
        f"offer_answer={seg['offer_answer']:.1f}"
    )

    # Concurrent with the chain above, never part of it. Recorded because they
    # compete for the same main thread, and because `ice_cfg` is what shows the
    # TURN round trip staying outside the budgeted segment where it belongs.
    print(
        f"AC-1[{label}] concurrent (ms): "
        + " ".join(
            (
                _span("gum_done", "audio_ctx"),
                _span("audio_ctx", "worklet_start"),
                # `setupAudioCapture` is called synchronously from the gUM
                # callback, so this span is that function's own head: a second
                # `AudioContext` at 16kHz, then an already-warmed promise. It
                # measured 2.1-2.3s in every run of the `4f3ec36` batch, green
                # ones included, which is the size of the whole overage.
                _span("gum_done", "worklet_start"),
                _span("worklet_start", "worklet_done"),
                _span("create", "worklet_done"),
                _span("worklet_src_req", "worklet_src_res"),
                f"ice_cfg_req->ice_cfg_res={ice_cfg_ms:.0f}@{ice_cfg_where}",
            )
        )
    )
    # Each construction with the time its constructor held the main thread. The
    # `audio_ctx` mark above is first-write-wins across three call sites, so it
    # names a cue player's context and the span after it belongs to a different
    # object entirely.
    print(
        f"AC-1[{label}] audio contexts: {page.evaluate('() => window.__audioctx || []')}"
    )
    # Every stall over 20ms, whatever caused it. Printed whole rather than joined
    # to a span: the spans that breach move between runs, and a stall list that
    # only covered the current suspect would have to be re-cut for the next one.
    lag = cast(list[dict[str, float]], page.evaluate("() => window.__lag || []"))
    worst = sorted(lag, key=lambda entry: -entry["late"])[:10]
    print(
        f"AC-1[{label}] main-thread stalls: wakeups={len(lag)} "
        f"late>20ms={sum(1 for entry in lag if entry['late'] > 20)} "
        f"lost={sum(entry['late'] for entry in lag if entry['late'] > 2):.0f}ms worst="
        + " ".join(f"{entry['late']:.0f}@{entry['at']:.0f}" for entry in worst)
    )
    print(
        f"AC-1[{label}] slow sync calls >20ms: {page.evaluate('() => window.__slow || []')}"
    )
    # Every mark above is `performance.now()`, whose zero is this page's own
    # navigation. Chromium's browser-process log stamps UTC. Without the offset
    # between them a 10.2s renderer stall cannot be laid against what the browser
    # process was doing during it, which is the only remaining place the cause
    # can be read.
    print(
        f"AC-1[{label}] time origin (UTC epoch ms): "
        f"{page.evaluate('() => Math.round(performance.timeOrigin)')}"
    )
    # The reading that decides Mode A. `responseEnd -> offer_answer` has been
    # 72-363ms in every run measured, with no stall over 20ms inside it. Either
    # the thread was busy in pieces too small for that threshold, or it was idle
    # and the continuation simply was not run -- and a wakeup count is what tells
    # those apart, because an idle thread still answers a 4ms timer.
    in_offer = [
        entry
        for entry in lag
        if seg["offer_post"] <= entry["at"] <= seg["offer_answer"]
    ]
    expected = max(1.0, (offer_post_to_answer) / 4)
    print(
        f"AC-1[{label}] thread availability across the offer POST: "
        f"wakeups={len(in_offer)} of ~{expected:.0f} expected "
        f"({len(in_offer) / expected:.0%} served) "
        f"lost={sum(entry['late'] for entry in in_offer if entry['late'] > 2):.0f}ms "
        f"of {offer_post_to_answer:.0f}ms"
    )
    # Whatever the named spans do not cover. Printed rather than assumed to be
    # zero: the marks are placed from a reading of the code, and a reading can
    # be wrong in a way that only arithmetic notices.
    named = sum(
        seg[b] - seg[a]
        for a, b in (
            ("create", "pc_ctor"),
            ("pc_ctor", "dc_created"),
            ("dc_created", "transceiver_added"),
            ("transceiver_added", "offer_build_start"),
            ("offer_build_start", "offer_built"),
            ("offer_built", "local_desc_set"),
            ("local_desc_set", "selected_offer_post"),
        )
        if seg.get(a) is not None and seg.get(b) is not None
    )
    create_to_selected_post = seg["selected_offer_post"] - t_create
    print(
        f"AC-1[{label}] client leg to selected POST (ms): "
        f"total={create_to_selected_post:.0f} "
        f"named={named:.0f} unaccounted={create_to_selected_post - named:.0f}"
    )
    negotiate_to_ice = seg["ice_connected"] - seg["negotiate"]
    ice_to_listening = seg["listening"] - seg["ice_connected"]
    ice_to_dcopen = seg["dc_open"] - seg["ice_connected"]
    dcopen_to_listening = seg["listening"] - seg["dc_open"]
    # Record-only: no budget, but the number nothing else reports.
    create_to_listening = seg["listening"] - t_create
    # The ordering AC-1 actually promises. `None` when this leg reused a capture
    # graph an earlier leg built, which is why only the first leg asserts it.
    capture_ready = seg.get("capture_ready")

    # Logged every run so drift is visible even when the run is green.
    line = (
        f"AC-1[{label}] segments (ms): create->negotiate={create_to_negotiate:.0f} "
        f"(create->offer_post={create_to_offer_post:.0f} "
        f"offer_post->offer_answer={offer_post_to_answer:.0f}) "
        f"negotiate->ice={negotiate_to_ice:.0f} "
        f"ice->dc_open={ice_to_dcopen:.0f} "
        f"dc_open->listening={dcopen_to_listening:.0f} "
        f"(ice->listening total={ice_to_listening:.0f}) "
        f"server_first_send={first_send!r} "
        f"[negotiate->listening={seg['listening'] - seg['negotiate']:.0f} record-only]"
    )
    print(line)
    if callable(record_property):
        record_property(f"ac1_segments_ms_{label}", line)

    # The same verdict again, in the shape the loaded arm can read. The arm
    # decides an iteration from this record rather than from an exit code,
    # because an exit code cannot tell a real red apart from a harness fault —
    # which is the whole distinction a load classification exists to make. It is
    # printed before the asserts on purpose, so a failing run still produces it.
    # Nothing here is a second gate: `passed` restates the app-owned budgets
    # the asserts below enforce, and those asserts are what fail the test.
    print(
        "GATE_ASSERTION "
        + json.dumps(
            {
                "ac": "AC-1-connect-segments",
                "leg": label,
                "evaluated": True,
                "create_to_offer_post_ms": round(create_to_offer_post, 1),
                "create_to_offer_post_budget_ms": CREATE_TO_OFFER_POST_BUDGET_MS,
                "offer_post_to_answer_ms": round(offer_post_to_answer, 1),
                "offer_post_to_answer_budget_ms": OFFER_POST_TO_ANSWER_BUDGET_MS,
                "offer_trace": offer.get("trace"),
                "pc_id": pc_id,
                "single_applied_answer": single_answer,
                "offer_json_read_ms": json_read_ms,
                "create_to_negotiate_ms": round(create_to_negotiate, 1),
                "create_to_negotiate_budget_ms": CREATE_TO_NEGOTIATE_BUDGET_MS,
                "ice_config_fetch_ms": round(ice_cfg_ms, 1),
                "ice_config_fetch_leg": ice_cfg_where,
                "negotiate_to_ice_ms": round(negotiate_to_ice, 1),
                "negotiate_to_ice_budget_ms": NEGOTIATE_TO_ICE_BUDGET_MS,
                "ice_to_dcopen_ms": round(ice_to_dcopen, 1),
                "ice_to_dcopen_budget_ms": ICE_TO_DCOPEN_BUDGET_MS,
                "server_first_send_ms": first_send,
                "server_first_send_budget_ms": SERVER_FIRST_SEND_BUDGET_MS,
                "dcopen_to_listening_ms": round(dcopen_to_listening, 1),
                "dcopen_to_listening_budget_ms": DCOPEN_TO_LISTENING_BUDGET_MS,
                "create_to_listening_ms": round(create_to_listening, 1),
                "capture_ready_ms": (
                    None if capture_ready is None else round(capture_ready, 1)
                ),
                "listening_after_capture_ready": (
                    None if capture_ready is None else capture_ready <= seg["listening"]
                ),
                "passed": (
                    single_answer
                    and create_to_offer_post <= CREATE_TO_OFFER_POST_BUDGET_MS
                    and offer_post_to_answer <= OFFER_POST_TO_ANSWER_BUDGET_MS
                    and create_to_negotiate <= CREATE_TO_NEGOTIATE_BUDGET_MS
                    and 0 <= negotiate_to_ice <= NEGOTIATE_TO_ICE_BUDGET_MS
                    and 0 <= ice_to_dcopen <= ICE_TO_DCOPEN_BUDGET_MS
                    and first_send_in_budget
                    and dcopen_to_listening <= DCOPEN_TO_LISTENING_BUDGET_MS
                    and (
                        label != "first"
                        or (
                            capture_ready is not None
                            and capture_ready <= seg["listening"]
                        )
                    )
                ),
            },
            sort_keys=True,
        ),
        flush=True,
    )

    assert single_answer, (
        "more than one SDP answer was applied in the measured connect leg"
    )

    # Both checks run ahead of every budget, because a budget a negative number
    # satisfies is not a gate: `create->offer_post` once "passed" at -110.5ms,
    # which means its two marks came from two different connects and the leg was
    # never measured at all.

    # The leg-composition invariant: `create` opens the leg, so nothing in the
    # leg can precede it. This is what catches a mark stamped by the boot ICE
    # prewarm, or by a connect that was already running when the leg opened —
    # the whole class, rather than one span pair at a time.
    before_create = sorted(
        (
            f"{name}={value - seg['create']:.1f}"
            for name, value in seg.items()
            if value < seg["create"]
        ),
    )
    assert not before_create, (
        f"the {label!r} leg contains {len(before_create)} mark(s) stamped before "
        f"its own `create`: {', '.join(before_create)}. They belong to something "
        f"that was running before this connect started, so any span built from "
        f"them describes a leg that never happened: {seg}"
    )

    # Ordering the app actually has, read at source: every arrow here is an
    # `await` or an event that cannot fire before the one to its left. The audio
    # graph's marks are deliberately absent — `setupAudioCapture` is launched
    # with `void` and runs concurrently with the rest of connect, so subtracting
    # `worklet_done` from anything on this chain names a duration that does not
    # exist. Zero is legal: two marks can land in the same millisecond.
    backwards = [
        f"{a}->{b}={seg[b] - seg[a]:.1f}"
        for a, b in (
            ("create", "gum_start"),
            ("gum_start", "gum_done"),
            ("create", "pc_ctor"),
            ("pc_ctor", "dc_created"),
            ("dc_created", "transceiver_added"),
            ("transceiver_added", "offer_build_start"),
            ("offer_build_start", "offer_built"),
            ("offer_built", "local_desc_set"),
            ("offer_post", "selected_offer_post"),
            ("local_desc_set", "selected_offer_post"),
            ("selected_offer_post", "offer_answer"),
            ("offer_answer", "negotiate"),
            ("negotiate", "ice_connected"),
            ("ice_connected", "dc_open"),
            ("dc_open", "listening"),
        )
        if seg.get(a) is not None and seg.get(b) is not None and seg[b] < seg[a]
    ]
    assert not backwards, (
        f"the connect instrument reported {len(backwards)} span(s) running "
        f"backwards on the {label!r} leg: {', '.join(backwards)}. Each arrow is "
        f"an ordering the app guarantees, so a negative duration means the marks "
        f"did not come from the same connect and the budgets below are measuring "
        f"nothing: {seg}"
    )

    assert create_to_offer_post <= CREATE_TO_OFFER_POST_BUDGET_MS, (
        f"the app took {create_to_offer_post:.0f}ms from creating the conversation "
        f"to getting its offer onto the wire — past the "
        f"{CREATE_TO_OFFER_POST_BUDGET_MS}ms budget for the client's own half of "
        f"negotiating (the server then took {offer_post_to_answer:.0f}ms to answer)"
    )
    assert offer_post_to_answer <= OFFER_POST_TO_ANSWER_BUDGET_MS, (
        f"the offer went out and the server took {offer_post_to_answer:.0f}ms to "
        f"answer it — past the {OFFER_POST_TO_ANSWER_BUDGET_MS}ms budget for the "
        f"server's half of negotiating. The client's half before it was "
        f"{create_to_offer_post:.0f}ms. Do NOT read this as the server's wait: "
        f"pairing this span against the server's own api.request duration over ten "
        f"idle runs put the server's share anywhere from 8% to 96%, so a red here "
        f"has at least two disjoint owners and this message cannot pick between "
        f"them. Read the paired server duration before attributing it."
    )
    assert create_to_negotiate <= CREATE_TO_NEGOTIATE_BUDGET_MS, (
        f"the app took {create_to_negotiate:.0f}ms from creating the conversation "
        f"to the server's answer — past the {CREATE_TO_NEGOTIATE_BUDGET_MS}ms budget "
        f"for the work the app owns (transport was a further {negotiate_to_ice:.0f}ms)"
    )
    assert 0 <= negotiate_to_ice <= NEGOTIATE_TO_ICE_BUDGET_MS, (
        f"negotiate to ICE connected took {negotiate_to_ice:.1f}ms "
        f"with a {NEGOTIATE_TO_ICE_BUDGET_MS}ms budget"
    )
    assert 0 <= ice_to_dcopen <= ICE_TO_DCOPEN_BUDGET_MS, (
        f"ICE connected to data channel open took {ice_to_dcopen:.1f}ms "
        f"with a {ICE_TO_DCOPEN_BUDGET_MS}ms budget"
    )
    assert first_send_in_budget, (
        f"peer {pc_id!r} reported {first_send!r}ms for the SCTP-to-first-send interval "
        f"with a {SERVER_FIRST_SEND_BUDGET_MS}ms budget"
    )
    assert dcopen_to_listening <= DCOPEN_TO_LISTENING_BUDGET_MS, (
        f"the data channel opened but the app took {dcopen_to_listening:.0f}ms more to "
        f"reach microphone-and-sender readiness — past the "
        f"{DCOPEN_TO_LISTENING_BUDGET_MS}ms user-readiness budget."
    )

    # Last on purpose, and the only assert here that is not a clock. AC-1
    # promises that a press at T+0 loses no audio. `listening` is what tells the
    # owner it is safe to press, and the app raises it on `microphoneReady`
    # alone -- `setupAudioCapture` is launched with `void` and never awaited, so
    # the node that receives samples may not exist yet. A press in that window
    # keeps its REQUEST (`captureRequested` is carried across the teardown and
    # honoured when the graph comes up) but not its AUDIO: there is no node for
    # those samples to land in. Ordering, not duration, is what closes that
    # window, and an ordering assert has no constant anyone can fit.
    #
    # First leg only. A later connect reuses the graph the first one built and
    # constructs no node, so `capture_ready` is legitimately absent there.
    if label == "first":
        assert capture_ready is not None, (
            "the capture graph was never built on this leg: no AudioWorkletNode "
            "was constructed between creating the conversation and the ring "
            "reading 'listening'. The ring therefore invited a press that had "
            "nowhere to record to. AC-1 requires a press at T+0 to lose no audio."
        )
        assert capture_ready <= seg["listening"], (
            f"the ring read 'listening' {capture_ready - seg['listening']:.0f}ms "
            f"before the capture graph existed, so for that long the app was "
            f"inviting a press it could not record. `microphoneReady` is set "
            f"without awaiting `setupAudioCapture`, which is where the worklet "
            f"node is built. Audio spoken in that window has no node to land in: "
            f"the deferred start preserves the request, not the samples. "
            f"listening={seg['listening']:.0f} capture_ready={capture_ready:.0f} "
            f"worklet_start={seg.get('worklet_start')} "
            f"worklet_done={seg.get('worklet_done')} "
            f"dc_open={seg['dc_open']:.0f}"
        )


def _await_listening(page: Page, *, which: str) -> None:
    """Wait for the ring to say 'listening', and explain the failure if it never does."""
    try:
        expect(page.locator("#status")).to_have_text(
            "listening", timeout=CONNECT_CEILING_MS
        )
    except (AssertionError, PlaywrightTimeoutError):
        status = (page.locator("#status").text_content() or "").strip()
        raise AssertionError(
            f"the {which} connection never came up on its own — the ring said "
            f"{status!r}, not 'listening'. Nothing pressed the mic, so a connection "
            f"that never warms is one that only warms on first press, which AC-1 "
            f"forbids."
        ) from None


def test_the_connect_segments_stay_within_budget_on_a_later_conversation(
    speaking_page: Page,
    real_voice_server: str,
    real_voice_server_log_path: Path,
    record_property: object,
) -> None:
    """The point: coming back and starting another conversation is not itself slow.

    A real owner does not stop after one conversation — they finish one, come
    back, and start another against the same running server. The spec's segment
    budgets are written about the segments, not about the first occurrence of
    them, so that return visit has to meet them too.

    This is the control for the red next door. Here the previous conversation
    warmed to 'listening' and was never spoken into; the sibling measures the
    same segment after a conversation that *was* spoken into. Same code path,
    same unchanged budgets, same lane; the only difference is whether the
    pipeline being replaced had done work. This control must keep proving that
    an ordinary return visit is prompt rather than assuming that it is.
    """
    page = speaking_page
    _instrument(page)
    _wait_for_no_inference_in_flight(real_voice_server_log_path)

    _create_new_conversation(page, real_voice_server)
    _await_listening(page, which="first")

    # Re-entering the app is a real return visit. The navigation is not what
    # keeps the second leg clean — `__legStart()` inside the helper is, and it
    # would be needed even without a reload.
    with ServerEventCursor(real_voice_server_log_path) as server_events:
        t_create = _create_new_conversation(page, real_voice_server)
        _await_listening(page, which="second")
        _gate_connect_segments(
            page, t_create, record_property, server_events, label="later"
        )
