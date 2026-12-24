

from playwright.sync_api import Page


def test_overlapping_connects_supersede_safely_and_surface_failures(
    connection_robustness_page: Page, e2e_server: str
) -> None:
    page = connection_robustness_page
    console_errors: list[str] = []
    page.on(
        "console",
        lambda message: (
            console_errors.append(message.text) if message.type == "error" else None
        ),
    )
    page.add_init_script(
        """
        window.__fakePeers = [];
        window.__fakeTracks = [];
        // The server here answers only on an address no client can route to, so
        // the app refuses to post an offer that gathered no relay — an offer
        // nobody could ever answer. A stand-in peer that gathers none is a peer
        // the app is right to reject, and this test is not about that.
        const RELAYED_OFFER_SDP =
          "v=0\\r\\na=candidate:1 1 udp 41885439 203.0.113.7 3478 typ relay\\r\\n";
        class FakePeerConnection extends EventTarget {
          constructor() {
            super();
            this.connectionState = "new";
            this.iceConnectionState = "new";
            this.iceGatheringState = "complete";
            this.signalingState = "stable";
            this.localDescription = null;
            this.closed = false;
            window.__fakePeers.push(this);
          }
          addTrack() {}
          addTransceiver() {
            const sender = {
              track: null,
              async replaceTrack(track) { this.track = track; },
            };
            return { sender };
          }
          createDataChannel() {
            return { readyState: "connecting", send() {}, close() { this.readyState = "closed"; } };
          }
          async createOffer() { return { type: "offer", sdp: RELAYED_OFFER_SDP }; }
          async setLocalDescription(offer) { this.localDescription = offer; }
          async setRemoteDescription() {
            this.connectionState = "connected";
            this.onconnectionstatechange?.();
          }
          async getStats() { return new Map(); }
          close() { this.closed = true; this.connectionState = "closed"; }
        }
        window.RTCPeerConnection = FakePeerConnection;
        navigator.mediaDevices.getUserMedia = async () => {
          const stream = new AudioContext().createMediaStreamDestination().stream;
          window.__fakeTracks.push(stream.getAudioTracks()[0]);
          return stream;
        };
        // The boot prewarm caches the ICE config for the page's whole lifetime,
        // so a connect started later fetches nothing and the supersede scenario
        // below would never reach the ICE fetch it is about. Fail the prewarm
        // once — the cache stays empty by its own design — and let every later
        // request through, so the replacement connect still succeeds.
        window.__failBootIce = true;
        const bootFetch = window.fetch.bind(window);
        window.fetch = (input, init) => {
          if (String(input).startsWith("/api/ice-config") && window.__failBootIce) {
            window.__failBootIce = false;
            return Promise.resolve({ ok: false, status: 503, json: async () => ({}) });
          }
          return bootFetch(input, init);
        };
        """
    )
    page.goto(f"{e2e_server}/")
    result = page.evaluate(
        """async () => {
          const originalFetch = window.fetch.bind(window);
          window.__offerCalls = [];
          window.__offerOrdering = [];
          window.__disconnectCalls = [];
          const microphoneReports = [];
          window.__failOffers = false;
          window.__hangNextIce = false;
          window.__icePending = false;
          window.__iceAborted = false;
          window.fetch = (input, init = {}) => {
            const url = String(input);
            if (url === "/api/telemetry/client") {
              for (const event of JSON.parse(init.body).events) {
                if (event.name === "media_permission") microphoneReports.push(event.outcome);
              }
              return Promise.resolve(new Response(null, {status: 204}));
            }
            if (url.startsWith("/api/ice-config") && window.__hangNextIce) {
              window.__hangNextIce = false;
              window.__icePending = true;
              return new Promise((resolve, reject) => {
                init.signal?.addEventListener("abort", () => {
                  window.__iceAborted = true;
                  reject(new DOMException("superseded", "AbortError"));
                }, { once: true });
              });
            }
            if (url.startsWith("/api/voice/disconnect")) {
              window.__disconnectCalls.push({
                peerClosed: window.__fakePeers.at(-1)?.closed ?? null,
              });
              return new Promise((resolve) => setTimeout(
                () => resolve({ ok: true, status: 200, json: async () => ({}) }),
                40,
              ));
            }
            if (!url.startsWith("/api/offer")) return originalFetch(input, init);
            // The page's ordering token rides on every offer; the route is what
            // this test is about, so it is recorded without it, and its presence
            // is recorded on its own.
            const parsed = new URL(url, window.location.href);
            window.__offerOrdering.push(
              Boolean(parsed.searchParams.get("client_id"))
                && /^[0-9]+$/.test(parsed.searchParams.get("seq") || ""),
            );
            parsed.searchParams.delete("client_id");
            parsed.searchParams.delete("seq");
            parsed.searchParams.delete("answer_shown");
            const call = { url: `${parsed.pathname}${parsed.search}`, aborted: false };
            window.__offerCalls.push(call);
            return new Promise((resolve, reject) => {
              const abort = () => {
                call.aborted = true;
                reject(new DOMException("superseded", "AbortError"));
              };
              init.signal?.addEventListener("abort", abort, { once: true });
              const delay = url.includes("first") ? 10000 : 15;
              setTimeout(() => {
                if (call.aborted) return;
                if (window.__failOffers) {
                  resolve({ ok: false, status: 503, json: async () => ({}) });
                  return;
                }
                resolve({
                  ok: true,
                  status: 200,
                  json: async () => ({ type: "answer", sdp: "v=0\\r\\n", pc_id: url }),
                });
              }, delay);
            });
          };
          const waitFor = async (predicate) => {
            const deadline = performance.now() + 2000;
            while (!predicate()) {
              if (performance.now() > deadline) throw new Error("condition timeout");
              await new Promise((resolve) => setTimeout(resolve, 5));
            }
          };

          window.__hangNextIce = true;
          const stalledIce = startConversation({ sessionId: "ice-stalled" });
          await waitFor(() => window.__icePending);
          if (!await startVoiceInput()) throw new Error("stalled attempt had no microphone");
          const replacementIce = startConversation({ sessionId: "ice-replacement" });
          const iceResults = await Promise.allSettled([stalledIce, replacementIce]);
          const iceOverlap = {
            aborted: window.__iceAborted,
            trackStopped: window.__fakeTracks[0].readyState === "ended",
            outcomes: iceResults.map((item) => ({
              status: item.status,
              reason: item.status === "rejected" ? item.reason.name : null,
            })),
          };
          disconnectConversation(true, {conversationEnded: true});
          window.__offerCalls = [];
          window.__fakePeers = [];
          window.__fakeTracks = [];

          const first = startConversation({ sessionId: "first" });
          await waitFor(() => window.__offerCalls.length === 1);
          if (!await startVoiceInput()) throw new Error("first attempt had no microphone");
          const second = startConversation({ sessionId: "second" });
          const overlapResults = await Promise.allSettled([first, second]);
          const overlap = {
            offers: window.__offerCalls.map((call) => ({ ...call })),
            firstPeerClosed: window.__fakePeers[0].closed,
            firstTrackStopped: window.__fakeTracks[0].readyState === "ended",
            outcomes: overlapResults.map((item) => ({
              status: item.status,
              reason: item.status === "rejected" ? item.reason.name : null,
            })),
          };

          const beforeSwitch = window.__offerCalls.length;
          const beforeDisconnect = window.__disconnectCalls.length;
          // `switchConversation` directly: opening a conversation now reads it
          // rather than joining it, so the sheet is no longer what produces
          // overlapping connections. Switching between live ones still is.
          switchConversation({ sessionId: "switch-first" });
          switchConversation({ sessionId: "switch-last" });
          await waitFor(() => window.__offerCalls.some(
            (call) => call.url.endsWith("switch-last") && !call.aborted
          ));
          await new Promise((resolve) => setTimeout(resolve, 60));
          const switchOffers = window.__offerCalls.slice(beforeSwitch).map((call) => call.url);
          const switchDisconnects = window.__disconnectCalls.slice(beforeDisconnect);

          disconnectConversation(true, {conversationEnded: true});
          const beforeSame = window.__offerCalls.length;
          const sameA = startConversation({ sessionId: "same" });
          const sameB = startConversation({ sessionId: "same" });
          const samePromise = sameA === sameB;
          await Promise.all([sameA, sameB]);
          const sameOfferCount = window.__offerCalls.length - beforeSame;

          disconnectConversation(true, {conversationEnded: true});
          const getUserMedia = navigator.mediaDevices.getUserMedia;
          navigator.mediaDevices.getUserMedia = async () => {
            throw new DOMException("permission denied", "NotAllowedError");
          };
          await startConversation({ sessionId: "microphone-failure" });
          const microphoneFailure = {
            ready: await startVoiceInput(),
            cause: document.getElementById("microphone-notice").dataset.cause,
            notice: document.querySelector("#microphone-notice strong").textContent,
          };
          navigator.mediaDevices.getUserMedia = getUserMedia;
          while (telemetry.size && await telemetry.flush() === 204) {}

          window.__failOffers = true;
          let offerFailure;
          try {
            await startConversation({ sessionId: "failure" });
          } catch (error) {
            offerFailure = {
              name: error.name,
              stage: error.stage,
              // Try first, announce second: a retryable offer failure is retried
              // silently, so the outage banner stays hidden on the first miss.
              announced: !document.getElementById("network-banner").hidden,
              retrying: window.Reconnect.attempts >= 1,
            };
          }
          return {
            iceOverlap, overlap, switchOffers, switchDisconnects,
            samePromise, sameOfferCount,
            microphoneFailure, microphoneReports, offerFailure,
            offerOrdering: window.__offerOrdering,
          };
        }"""
    )
    assert result["iceOverlap"] == {
        "aborted": True,
        "trackStopped": True,
        "outcomes": [
            {"status": "rejected", "reason": "AbortError"},
            {"status": "fulfilled", "reason": None},
        ],
    }
    assert result["overlap"]["offers"] == [
        {"url": "/api/offer?session=first", "aborted": True},
        {"url": "/api/offer?session=second", "aborted": False},
    ]
    assert result["overlap"]["firstPeerClosed"] is True
    assert result["overlap"]["firstTrackStopped"] is True
    assert result["overlap"]["outcomes"] == [
        {"status": "rejected", "reason": "AbortError"},
        {"status": "fulfilled", "reason": None},
    ]
    assert result["switchOffers"] == ["/api/offer?session=switch-last"]
    assert result["offerOrdering"], "no offer was recorded"
    assert all(result["offerOrdering"]), (
        f"an offer went out without the page's ordering token: {result['offerOrdering']}"
    )
    assert result["switchDisconnects"] == [{"peerClosed": False}]
    assert result["samePromise"] is True
    assert result["sameOfferCount"] == 1
    assert result["microphoneFailure"] == {
        "ready": False,
        "cause": "microphone_denied",
        "notice": "I can't hear you until the microphone is allowed.",
    }
    assert result["offerFailure"] == {
        "name": "ConnectionAttemptError",
        "stage": "offer_request",
        "announced": False,
        "retrying": True,
    }
    assert result["microphoneReports"].count("denied") == 1
    assert any("failed at offer_request" in item for item in console_errors)


def test_a_granted_microphone_never_reads_as_denied(
    connection_robustness_page: Page, e2e_server: str
) -> None:
    """A getUserMedia failure is only a refusal when the OS says so.

    Owner report: the app shows "I can't hear you until the microphone is
    allowed" while the microphone is, in fact, allowed. The browser refuses a
    mic request for reasons that are not a refusal — a backgrounded tab, a busy
    device — and every one of them arrives as the same NotAllowedError a real
    "no" does. So the cause has to be read from the permission state, not the
    error name. Both polarities in one page: a granted permission yields
    "unavailable" (retry), a denied one still yields "denied" (allow it).
    """
    page = connection_robustness_page
    page.add_init_script(
        """
        navigator.mediaDevices.getUserMedia = async () => {
          throw new DOMException("permission denied", "NotAllowedError");
        };
        window.__micPermission = "granted";
        navigator.permissions.query = async (descriptor) => {
          if (descriptor && descriptor.name === "microphone") {
            return { state: window.__micPermission, onchange: null };
          }
          throw new DOMException("unsupported", "TypeError");
        };
        """
    )
    page.goto(f"{e2e_server}/")
    result = page.evaluate(
        """async () => {
          const attempt = async (permission, session) => {
            window.__micPermission = permission;
            await startConversation({ sessionId: session });
            if (await startVoiceInput()) return null;
            return {
              cause: document.getElementById("microphone-notice").dataset.cause,
              notice: document.querySelector("#microphone-notice strong").textContent,
            };
          };
          const granted = await attempt("granted", "granted-mic");
          disconnectConversation(true, {conversationEnded: true});
          const denied = await attempt("denied", "denied-mic");
          return { granted, denied };
        }"""
    )
    # Granted: not the owner's refusal, so not the "allow it" sentence.
    assert result["granted"] == {
        "cause": "microphone_unavailable",
        "notice": "Something else is using the microphone right now.",
    }
    # Denied: a real "no" still reads as one, with the remedy that fits it.
    assert result["denied"] == {
        "cause": "microphone_denied",
        "notice": "I can't hear you until the microphone is allowed.",
    }


def test_a_reconnect_while_backgrounded_waits_and_does_not_blame_the_mic(
    connection_robustness_page: Page, e2e_server: str
) -> None:
    """Switching away and back must return to the transcript, not a mic error.

    Owner report: "if I switch to another app and then come back, I see this
    error instead of the transcript." Backgrounding drops the peer; the retry
    timer then fires a mic request while the tab is hidden, which the browser
    refuses even though the permission is granted — and that refusal was being
    shown as a microphone error. A mic request must wait for the foreground: no
    getUserMedia while hidden, no banner while hidden, and the connection
    completing on return.
    """
    page = connection_robustness_page
    page.add_init_script(
        """
        window.__visibility = "hidden";
        Object.defineProperty(document, "visibilityState", {
          configurable: true, get: () => window.__visibility,
        });
        Object.defineProperty(document, "hidden", {
          configurable: true, get: () => window.__visibility === "hidden",
        });
        window.__setVisibility = (value) => {
          window.__visibility = value;
          document.dispatchEvent(new Event("visibilitychange"));
        };
        navigator.permissions.query = async (descriptor) => {
          if (descriptor && descriptor.name === "microphone") {
            return { state: "granted", onchange: null };
          }
          throw new DOMException("unsupported", "TypeError");
        };
        window.__gumCalls = [];
        navigator.mediaDevices.getUserMedia = async () => {
          window.__gumCalls.push(document.visibilityState);
          // The browser's own behaviour: a mic request off the foreground is
          // refused with NotAllowedError even when the permission is granted.
          if (document.visibilityState !== "visible") {
            throw new DOMException("not focused", "NotAllowedError");
          }
          return new AudioContext().createMediaStreamDestination().stream;
        };
        // The app will not post an offer that gathered no relay candidate,
        // because this deployment's server is reachable no other way. A
        // stand-in peer has to gather one or it never gets as far as the
        // reconnect this test is about.
        const RELAYED_OFFER_SDP =
          "v=0\\r\\na=candidate:1 1 udp 41885439 203.0.113.7 3478 typ relay\\r\\n";
        class FakePeerConnection extends EventTarget {
          constructor() {
            super();
            this.connectionState = "new";
            this.iceGatheringState = "complete";
            this.signalingState = "stable";
            this.localDescription = null;
          }
          addTrack() {}
          addTransceiver() {
            const sender = {
              track: null,
              async replaceTrack(track) { this.track = track; },
            };
            return { sender };
          }
          createDataChannel() { return { readyState: "connecting", send() {}, close() {} }; }
          async createOffer() { return { type: "offer", sdp: RELAYED_OFFER_SDP }; }
          async setLocalDescription(offer) { this.localDescription = offer; }
          async setRemoteDescription() {
            this.connectionState = "connected";
            this.onconnectionstatechange?.();
          }
          async getStats() { return new Map(); }
          close() { this.connectionState = "closed"; }
        }
        window.RTCPeerConnection = FakePeerConnection;
        """
    )
    page.goto(f"{e2e_server}/")
    result = page.evaluate(
        """async () => {
          const originalFetch = window.fetch.bind(window);
          window.fetch = (input, init = {}) => {
            const url = String(input);
            if (!url.startsWith("/api/offer")) return originalFetch(input, init);
            return Promise.resolve({
              ok: true, status: 200,
              json: async () => ({
                type: "answer", sdp: "v=0\\r\\n", pc_id: "p1",
                session_id: "resume", turns: [], resumed: true, persona: "nico",
              }),
            });
          };
          const wait = (ms) => new Promise((r) => setTimeout(r, ms));
          const waitFor = async (predicate) => {
            const deadline = performance.now() + 2000;
            while (!predicate()) {
              if (performance.now() > deadline) throw new Error("condition timeout");
              await wait(5);
            }
          };
          const bannerShown = () => !document.getElementById("network-banner").hidden
            || !document.getElementById("microphone-retry").hidden;

          // The retry timer firing while the owner is in another app.
          const connecting = startConversation({ sessionId: "resume" });
          const microphone = startVoiceInput();
          await wait(150);
          const whileHidden = {
            gumCalls: window.__gumCalls.length,
            banner: bannerShown(),
            cause: document.getElementById("microphone-notice").dataset.cause ?? null,
          };

          // Coming back to the foreground.
          window.__setVisibility("visible");
          await waitFor(() => window.__gumCalls.length > 0);
          await connecting;
          const ready = await microphone;
          await waitFor(() => !!peerConnectionId);
          const afterReturn = {
            gumCalls: [...window.__gumCalls],
            banner: bannerShown(),
            ready,
          };
          return { whileHidden, afterReturn };
        }"""
    )
    # Hidden: the mic was never asked for, so nothing failed and nothing showed.
    assert result["whileHidden"] == {"gumCalls": 0, "banner": False, "cause": None}
    # Foreground: the one mic request happened visible, and the peer came up.
    assert result["afterReturn"] == {"gumCalls": ["visible"], "banner": False, "ready": True}
