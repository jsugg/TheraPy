/* A peer connection the test drives, installed before any page script runs.
 *
 * The client's connection state machine is a reaction to
 * `connectionstatechange`, and a real `RTCPeerConnection` only reaches those
 * states by negotiating with a real peer over a real network. That is the e2e
 * lane's job. Here the states are the input: `__rtc.drive("failed")` puts the
 * client in the state a dropped call puts it in, in the same turn, with no
 * server and no ICE.
 *
 * Everything else stays real. Media comes from Chromium's fake capture device
 * rather than a stub, so `getUserMedia` resolves a genuine `MediaStream` with a
 * genuine audio track and `connect()` walks its real microphone path.
 *
 * Only the members `app.js` actually touches are implemented. A missing one
 * should surface as a `TypeError` naming it — the alternative is a permissive
 * fake that quietly diverges from the browser it stands in for.
 */

(() => {
  if (window.__AC1_NATIVE_RTC_OPT_IN === true) {
    window.__AC1_NATIVE_RTC = window.RTCPeerConnection;
    window.__AC1_NATIVE_RTP_SENDER = window.RTCRtpSender;
  }
  const peers = [];

  // Arms the ICE gathering timeline for the next peer built. Default (null)
  // keeps gathering immediate; a test about candidate timing sets this first.
  let pendingGatherPlan = null;
  // Opt-in transport internals for the next peer. Most tests keep the existing
  // empty stats report and absent SCTP transport.
  let pendingStatsPlan = null;

  // The relay candidate a healthy, un-armed peer offers by default. The client
  // now requires a relay before it posts — this topology is reachable only
  // through one — so an ordinary connection test must offer one or it would be
  // asserting against a peer that (correctly) refuses to connect. An armed peer
  // offers bare and gathers its relay late, on the timeline the test controls.
  const DEFAULT_RELAY_CANDIDATE =
    "a=candidate:1 1 UDP 16777215 203.0.113.7 49170 typ relay raddr 0.0.0.0 rport 0";

  class FakeRtpSender {
    constructor(track = null, stream = null) {
      this.track = track;
      this.stream = stream;
      this.replacements = [];
    }

    replaceTrack(replacement) {
      this.replacements.push(replacement);
      this.track = replacement;
      return Promise.resolve();
    }
  }

  class FakeDataChannel extends EventTarget {
    constructor(label, options = {}) {
      super();
      this.label = label;
      this.ordered = options.ordered !== false;
      this.readyState = "connecting";
      this.sent = [];
      this.bufferedAmount = 0;
      for (const type of ["open", "message", "close"]) {
        let handler = null;
        const listener = (event) => handler?.call(this, event);
        Object.defineProperty(this, `on${type}`, {
          configurable: true,
          enumerable: true,
          get: () => handler,
          set: (value) => {
            const next = typeof value === "function" ? value : null;
            // Replacing an IDL handler keeps its original listener position.
            if (handler === null && next !== null) this.addEventListener(type, listener);
            if (handler !== null && next === null) this.removeEventListener(type, listener);
            handler = next;
          },
        });
      }
    }

    send(payload) {
      if (this.readyState !== "open") throw new Error("channel is not open");
      this.sent.push(payload);
      this.server?.carry(payload);
    }

    close() {
      if (this.readyState === "closed") return;
      this.readyState = "closed";
      this.dispatchEvent(new Event("close"));
    }
  }

  /* Gathering is immediate by default: `waitForIceGathering` returns at once
   * when the state is already "complete", and candidate timing is not what most
   * of these tests are about — a pending state would add the full signaling
   * budget to every one of them. A test that IS about candidate timing arms
   * `planGathering` first; only that peer starts out "gathering" and folds
   * candidates into its local SDP on a clock the test steps, exactly as
   * non-trickle gathering builds the single description the client posts. */
  class FakePeerConnection extends EventTarget {
    constructor(config = {}) {
      super();
      this.config = config;
      // A relay is gatherable only when the peer was actually configured with a
      // TURN server, exactly as a real client: no valid TURN url and credentials
      // in `iceServers`, no relay candidate. This keeps the default healthy peer
      // honest — a client that stopped configuring its relay would offer bare and
      // (correctly) fail to connect here, instead of the fake papering over it.
      this.hasTurn = (config.iceServers || []).some((server) => {
        const urls = Array.isArray(server.urls) ? server.urls : [server.urls];
        return (
          urls.some((url) => /^turns?:/.test(url || "")) &&
          server.username && server.credential
        );
      });
      this.connectionState = "new";
      this.signalingState = "stable";
      this.iceConnectionState = "new";
      this.gatherPlan = pendingGatherPlan;
      pendingGatherPlan = null;
      this.statsPlan = pendingStatsPlan;
      pendingStatsPlan = null;
      if (this.statsPlan && Object.hasOwn(this.statsPlan, "sctpState")) {
        this.sctp = this.statsPlan.sctpState === null
          ? null : { state: this.statsPlan.sctpState };
      }
      this.iceGatheringState = this.gatherPlan ? "gathering" : "complete";
      this.gatherTimers = [];
      this.localDescription = null;
      this.remoteDescription = null;
      this.closed = false;
      this.channels = [];
      this.senders = [];
      this.transceivers = [];
      this.operations = [];
      this.onconnectionstatechange = null;
      this.onsignalingstatechange = null;
      this.oniceconnectionstatechange = null;
      this.ontrack = null;
      // Who built this peer, captured at construction. A test that asserts a
      // peer was NOT replaced can otherwise only see that one exists, not which
      // code path asked for it -- and "a second connection appeared" has three
      // possible authors in `app.js`, all routed through `Reconnect.schedule`.
      // Reading the stack here is the same device that attributed the stray
      // `audio_turn` chunk to the `pagehide` listener rather than to the
      // emitter first suspected.
      this.builtBy = new Error("peer built here").stack || "(no stack)";
      peers.push(this);
    }

    getConfiguration() {
      return {
        ...this.config,
        iceTransportPolicy: this.config.iceTransportPolicy ?? "all",
      };
    }

    addTrack(track, stream) {
      const sender = new FakeRtpSender(track, stream);
      this.senders.push(sender);
      this.transceivers.push({
        kind: track.kind,
        direction: "sendrecv",
        sender,
      });
      this.operations.push(`track:${track.kind}`);
      return sender;
    }

    getSenders() {
      return this.senders;
    }

    getTransceivers() {
      return this.transceivers;
    }

    addTransceiver(trackOrKind, options = {}) {
      const track = typeof trackOrKind === "string" ? null : trackOrKind;
      const kind = track?.kind || trackOrKind;
      const sender = new FakeRtpSender(track, options.streams?.[0] || null);
      const transceiver = {
        kind,
        direction: options.direction || "sendrecv",
        sender,
      };
      this.senders.push(sender);
      this.transceivers.push(transceiver);
      this.operations.push(`transceiver:${kind}:${transceiver.direction}`);
      return transceiver;
    }

    createDataChannel(label, options = {}) {
      this.operations.push(`data-channel:${label}`);
      const channel = new FakeDataChannel(label, options);
      this.channels.push(channel);
      return channel;
    }

    async createOffer() {
      // Un-armed peers offer with a relay already gathered (the healthy case an
      // ordinary connection test wants) — but only when a TURN server was
      // configured to gather one (see `hasTurn`); armed peers offer bare and fold
      // their candidates in later via `startGathering`.
      const relay =
        !this.gatherPlan && this.hasTurn ? `${DEFAULT_RELAY_CANDIDATE}\r\n` : "";
      return {
        type: "offer",
        sdp: `v=0\r\no=- 0 0 IN IP4 127.0.0.1\r\ns=-\r\n${relay}`,
      };
    }

    async setLocalDescription(description) {
      this.localDescription = description;
      this.signalingState = "have-local-offer";
      this.onsignalingstatechange?.();
      // A real peer begins gathering the moment the local description is set.
      if (this.gatherPlan) this.startGathering();
    }

    /* Play out the armed gathering timeline on the page clock. Each candidate
     * folds into `localDescription.sdp` before completion — non-trickle, so the
     * one description the client posts carries exactly the candidates gathered
     * by the time it stops waiting. `null` completion models a browser whose
     * gathering never finishes, exercising the client's bounded fallback.
     * The `icecandidate` event carries a `candidate` object with `toJSON()`,
     * so the client's trickle listener can read and post it exactly as the real
     * browser would. Uses `RTCPeerConnectionIceEvent` (available in Chromium
     * dom lane) so `event.candidate` is properly populated. */
    startGathering() {
      const { candidates = [], completeAtMs = 0 } = this.gatherPlan;
      for (const { atMs = 0, sdp } of candidates) {
        this.gatherTimers.push(setTimeout(() => {
          this.localDescription = {
            type: this.localDescription.type,
            sdp: `${this.localDescription.sdp}${sdp}\r\n`,
          };
          // A real `RTCIceCandidate` instance, because `RTCPeerConnectionIceEvent`
          // rejects a plain object for its `candidate` — the constructor throws
          // and that throw, landing inside the clock-driven gather timer, kills
          // the page clock so the client's `have-local-offer` poll never resolves.
          const candidate = new RTCIceCandidate({
            candidate: sdp.replace(/\r\n$/, ""),
            sdpMid: null,
            sdpMLineIndex: 0,
          });
          this.dispatchEvent(
            new RTCPeerConnectionIceEvent("icecandidate", { candidate })
          );
        }, atMs));
      }
      if (completeAtMs === null) return;
      this.gatherTimers.push(setTimeout(() => {
        this.localDescription = {
          type: this.localDescription.type,
          sdp: `${this.localDescription.sdp}a=end-of-candidates\r\n`,
        };
        this.iceGatheringState = "complete";
        // A browser ends gathering with a null candidate.
        this.dispatchEvent(
          new RTCPeerConnectionIceEvent("icecandidate", { candidate: null })
        );
        this.dispatchEvent(new Event("icegatheringstatechange"));
      }, completeAtMs));
    }

    async setRemoteDescription(description) {
      this.remoteDescription = description;
      this.signalingState = "stable";
      this.onsignalingstatechange?.();
    }

    async getStats() {
      if (!this.statsPlan) return new Map();
      const transport = {
        id: "transport",
        type: "transport",
        selectedCandidatePairId: "selected-pair",
        ...(this.statsPlan.transport || {}),
      };
      const pair = {
        id: "selected-pair",
        type: "candidate-pair",
        state: "succeeded",
        nominated: true,
        localCandidateId: "local-candidate",
        ...(this.statsPlan.pair || {}),
      };
      const localCandidate = {
        id: "local-candidate",
        type: "local-candidate",
        ...(this.statsPlan.localCandidate || {}),
      };
      return new Map([
        [transport.id, transport],
        [pair.id, pair],
        [localCandidate.id, localCandidate],
      ]);
    }

    close() {
      this.closed = true;
      this.connectionState = "closed";
      for (const timer of this.gatherTimers) clearTimeout(timer);
    }
  }

  /* The transition, not the assignment: the client reads `connectionState`
   * inside the handler, so the two have to move together or a test would be
   * asserting against a state the client never saw. ICE is carried along
   * because `connectionState` is derived from it in a real peer, and the
   * connection-state work
   * will read both. */
  function drive(state, peer) {
    const target = peer || peers[peers.length - 1];
    if (!target) throw new Error("no peer connection has been created yet");
    target.connectionState = state;
    target.iceConnectionState = state === "connected" ? "connected" : state;
    target.oniceconnectionstatechange?.();
    target.onconnectionstatechange?.();
    return target;
  }

  /* The channel opens on its own schedule in a real peer — after the answer,
   * independently of `connectionState` — and it can die while the peer lives.
   * Both halves are inputs here for the same reason the peer states are. */
  const channelOf = () => peers[peers.length - 1]?.channels[0] || null;

  function openChannel() {
    const channel = channelOf();
    if (!channel || channel.readyState === "open") return channel;
    channel.readyState = "open";
    channel.dispatchEvent(new Event("open"));
    deliver({ type: "control_ready" });
    return channel;
  }

  function closeChannel() {
    channelOf()?.close();
  }

  /* The server's side of the same channel. Everything the client can know about
   * a turn in flight arrives this way, so a test with no way to speak as the
   * server can only assert on what the client says to itself. */
  function deliver(message) {
    const channel = channelOf();
    if (!channel || channel.readyState !== "open") {
      throw new Error("there is no open channel to deliver on");
    }
    channel.dispatchEvent(new MessageEvent("message", { data: JSON.stringify(message) }));
  }

  /* The server's side of `audio_turn`, behind a send buffer that drains at `bytesPerSecond`, as
   * the owner's phone's data channel did (21-32 KB/s). A message reaches the server once its bytes
   * have drained. An `end` with audio is accepted durably, a second copy as the duplicate it is;
   * an empty `end` is answered rejected/empty (pipeline.py, phase `end`). `trains` counts the
   * copies of each turn's audio the server received. */
  function serveAudioTurns({ bytesPerSecond = Infinity } = {}) {
    const channel = channelOf();
    if (!channel) throw new Error("no data channel has been created yet");
    const server = { trains: {}, received: [], open: new Map() };
    const queue = [];
    let head = 0;
    const answer = (message) => setTimeout(() => {
      if (channel.readyState === "open") {
        channel.dispatchEvent(new MessageEvent("message", { data: JSON.stringify(message) }));
      }
    }, 0);
    const arrive = (payload) => {
      const message = JSON.parse(payload);
      if (message.type !== "audio_turn") return;
      const { turn_id: id, phase } = message;
      server.received.push({ id, phase, at: performance.now() });
      if (phase === "begin") server.open.set(id, { session: message.session_id, samples: 0 });
      const turn = server.open.get(id);
      if (phase === "chunk" && turn) turn.samples += atob(message.pcm).length / 2;
      if (phase !== "end") return;
      server.open.delete(id);
      if (!turn?.samples) {
        answer({ type: "audio_turn_ack", turn_id: id, status: "rejected", reason: "empty" });
        return;
      }
      server.trains[id] = [...(server.trains[id] || []), turn.samples];
      answer({ type: "audio_turn_ack", turn_id: id, session_id: turn.session,
        status: "accepted", acceptance: "durable_audio" });
    };
    let last = performance.now();
    const drain = setInterval(() => {
      const now = performance.now();
      let budget = (now - last) * bytesPerSecond / 1000;
      last = now;
      while (queue.length && budget > 0) {
        const left = queue[0].length - head;
        if (budget < left) {
          head += budget;
          channel.bufferedAmount -= budget;
          break;
        }
        budget -= left;
        channel.bufferedAmount -= left;
        head = 0;
        arrive(queue.shift());
      }
      if (!queue.length) channel.bufferedAmount = 0;
      if (channel.readyState === "closed") clearInterval(drain);
    }, 20);
    channel.server = {
      carry(payload) {
        if (bytesPerSecond === Infinity) {
          arrive(payload);
          return;
        }
        queue.push(payload);
        channel.bufferedAmount += payload.length;
      },
    };
    return server;
  }

  /* Arm the next peer's ICE gathering timeline (see the class comment). Times
   * are milliseconds on the page clock, so a fake-clock test steps them. Call
   * before the action that builds the peer.
   *   plan = { candidates: [{ atMs, sdp }], completeAtMs }
   * Set `completeAtMs` to null to leave gathering in progress indefinitely. */
  function planGathering(plan) {
    pendingGatherPlan = plan;
  }

  /* Configure the next peer's privacy-safe transport stats. Only enum-like
   * transport fields belong here; addresses and candidate strings stay out. */
  function planStats(plan) {
    pendingStatsPlan = plan;
  }

  /* The reply's audio track, and it is genuinely audible.
   *
   * A stub stream would defeat the only test that needs this: the client
   * measures how long it waited by listening to the track through an
   * `AnalyserNode`, so the stream has to carry real samples or the analyser
   * reads silence forever and the measurement never happens. An oscillator
   * through a gain node gives exactly that, with the gain as the switch: the
   * track exists and is silent, which is what an idle connection sounds like,
   * until `speak()` makes it a voice.
   *
   * Returns handles rather than doing both at once because the gap between
   * them is the thing under test — a track that is audible from the moment it
   * arrives could not distinguish "the reply came back in 300 ms" from "the
   * client started its clock after the reply".
   */
  function deliverReplyTrack() {
    const context = new AudioContext();
    const destination = context.createMediaStreamDestination();
    const gain = context.createGain();
    gain.gain.value = 0;
    const oscillator = context.createOscillator();
    oscillator.frequency.value = 220;
    oscillator.connect(gain).connect(destination);
    oscillator.start();
    const target = peers[peers.length - 1];
    if (!target) throw new Error("no peer connection has been created yet");
    target.ontrack?.({ streams: [destination.stream], track: destination.stream.getAudioTracks()[0] });
    return { context, gain };
  }

  let replyAudio = null;

  window.RTCPeerConnection = FakePeerConnection;
  window.RTCRtpSender = FakeRtpSender;
  window.__rtc = {
    peers,
    drive,
    openChannel,
    closeChannel,
    deliver,
    serveAudioTurns(options) {
      window.__audioServer = serveAudioTurns(options);
      return true;
    },
    planGathering,
    planStats,
    latest: () => peers[peers.length - 1] || null,
    channel: channelOf,
    /** The reply's track arrives, silent, as it does on a live connection. */
    deliverReplyTrack() {
      replyAudio = deliverReplyTrack();
      return replyAudio.context.resume();
    },
    /** The reply starts. Everything after this is the client's to measure. */
    speak() {
      if (!replyAudio) throw new Error("no reply track has been delivered yet");
      replyAudio.gain.gain.value = 1;
    },
  };

  /* Registering a real service worker would leave one controlling the origin
   * for every later test in the file, and `app.js` only wants to record the
   * outcome. `ready` never settles because nothing here reaches the push path.
   */
  Object.defineProperty(navigator, "serviceWorker", {
    configurable: true,
    value: Object.assign(new EventTarget(), {
      register: () => Promise.resolve({ scope: "/" }),
      ready: new Promise(() => {}),
    }),
  });
})();
