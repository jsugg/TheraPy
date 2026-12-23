/* What the connection is doing, named once and derived only from facts.
 *
 * State used to be inferred in three places that had to be kept in agreement,
 * one of which was the text of a screen-reader live region. They drifted, and
 * the drift is what reached the owner: loss was announced from one place and
 * withdrawn from another, so a peer that recovered on its own left the page
 * insisting it was offline.
 *
 * The rule is one direction. Facts come in through `observe`, presentation
 * goes out through `subscribe`, and presentation is never an input.
 */
(() => {
  "use strict";

  const STATES = Object.freeze({
    // No conversation, and nothing wrong: the app before it starts, and after
    // the owner ends one. Distinct from OFFLINE because an outage is news and
    // this is not — reaching for the banner here announces a failure that has
    // not happened, on a device that is working.
    IDLE: "idle",
    OFFLINE: "offline",
    CONNECTING: "connecting",
    CONNECTED: "connected",
    DEGRADED: "degraded",
    FAILED: "failed",
  });

  // Why it failed, when that is knowable. The remedy differs per cause and the
  // copy is translated three ways, so the answer has to be a name rather than a
  // sentence — otherwise every locale is its own state machine again.
  const CAUSES = Object.freeze({
    DEVICE_OFFLINE: "device_offline",
    SERVER_UNREACHABLE: "server_unreachable",
    MICROPHONE_DENIED: "microphone_denied",
    MICROPHONE_UNAVAILABLE: "microphone_unavailable",
    CALLS_BLOCKED: "calls_blocked",
  });

  // What no attempt of ours can put right. Anything else is told once the app gives up.
  const ONLY_THE_PERSON_CAN_FIX = new Set([CAUSES.MICROPHONE_DENIED, CAUSES.MICROPHONE_UNAVAILABLE]);

  // How long connecting waits before marking as slow.
  const SLOW_MS = 3000;

  const FROM_PEER = Object.freeze({
    new: STATES.CONNECTING,
    connecting: STATES.CONNECTING,
    checking: STATES.CONNECTING,
    connected: STATES.CONNECTED,
    completed: STATES.CONNECTED,
    disconnected: STATES.DEGRADED,
    failed: STATES.FAILED,
    closed: STATES.FAILED,
  });

  const facts = {
    peer: null,
    channel: null,
    online: navigator.onLine !== false,
    recovering: false,
    // Nothing is left that was not tried (Reconnect.gaveUp): the outage is told
    // while the attempts go on, until one carries.
    gaveUp: false,
    cause: null,
    // Whether this peer ever carried anything. A peer that fails having never
    // connected is a network that will not let calls through; one that fails
    // after connecting is a connection that was lost. Same peer state, two
    // different things to tell the owner.
    carried: false,
  };
  const listeners = new Set();
  let state = derive();
  let cause = causeOf(state);
  let slow = false;
  let notified = { state, slow: false, cause };
  let slowTimer = null;

  /* Pure: same facts, same answer, every time. Everything else here is
   * bookkeeping around this. */
  function derive() {
    if (!facts.online) return STATES.OFFLINE;
    const trying = facts.gaveUp ? STATES.FAILED : STATES.DEGRADED;
    if (facts.peer === null) {
      return facts.recovering ? trying : STATES.IDLE;
    }
    const reached = FROM_PEER[facts.peer] || STATES.FAILED;
    // Carrying means the peer is connected AND its channel is open. Audio and
    // messages ride different paths: the channel can die under a peer that
    // stays connected — and it can also simply never open, which is a peer
    // wearing a connection's ring over a conversation that carries nothing.
    if (reached === STATES.CONNECTED && facts.channel === "open") {
      return STATES.CONNECTED;
    }
    // A connected peer whose channel is still on its way up has not carried
    // yet: that is connecting, not success — and not yet failure either.
    if (
      reached === STATES.CONNECTED
      && (facts.channel === "connecting" || facts.channel === null)
      && !facts.recovering
    ) {
      return STATES.CONNECTING;
    }
    // Everything short of carrying reads as recoverable while something is
    // still trying — including a peer a retry has only just built, which would
    // otherwise read `connecting` and lose the difference between starting for
    // the first time and coming back.
    if (facts.recovering) return trying;
    if (reached === STATES.CONNECTING) return reached;
    // Dropped, and nobody repairs it at this moment: the repair is being handed over, or its
    // handler forgot it. Neither is the end of trying, so neither is a failure to tell.
    return ONLY_THE_PERSON_CAN_FIX.has(facts.cause) ? STATES.FAILED : trying;
  }

  function causeOf(next) {
    if (next === STATES.OFFLINE) return CAUSES.DEVICE_OFFLINE;
    if (next !== STATES.FAILED) return null;
    if (facts.cause) return facts.cause;
    return facts.carried ? null : CAUSES.CALLS_BLOCKED;
  }

  function armSlow(active) {
    if (!active) {
      slow = false;
      if (slowTimer !== null) clearTimeout(slowTimer);
      slowTimer = null;
    } else if (slowTimer === null && !slow) {
      slowTimer = setTimeout(() => {
        slowTimer = null;
        slow = true;
        settle();
      }, SLOW_MS);
    }
  }

  function settle() {
    state = derive();
    cause = causeOf(state);
    armSlow(state === STATES.CONNECTING);

    // A wait that has become slow, or a failure that turned out to have a
    // different cause, is worth rendering even though the state has not moved.
    if (
      notified.state === state
      && notified.slow === slow
      && notified.cause === cause
    ) {
      return;
    }
    const previous = notified.state;
    notified = { state, slow, cause };
    for (const listener of [...listeners]) {
      try {
        listener(state, previous, cause);
      } catch (error) {
        // One broken subscriber must not strand the others, or a rendering bug
        // becomes a stuck transport.
        console.error("[transport subscriber failed]", error);
      }
    }
  }

  function observe(next = {}) {
    if ("peer" in next) {
      // A fresh peer has carried nothing yet, and remembering otherwise would
      // let a retry inherit the last connection's history.
      if (next.peer === "new") facts.carried = false;
      facts.peer = next.peer;
    }
    if ("channel" in next) facts.channel = next.channel;
    if ("online" in next) facts.online = next.online !== false;
    if ("recovering" in next) facts.recovering = next.recovering === true;
    if ("gaveUp" in next) facts.gaveUp = next.gaveUp === true;
    if ("cause" in next) facts.cause = next.cause || null;
    if (derive() === STATES.CONNECTED) {
      facts.carried = true;
      facts.cause = null;
    }
    settle();
  }

  function subscribe(listener) {
    if (typeof listener !== "function") return () => {};
    listeners.add(listener);
    listener(state, state); // so a subscriber renders without waiting for a change
    return () => listeners.delete(listener);
  }

  /* A conversation the owner ended is not an outage.
   *
   * `recovering` and `cause` survive this, because they belong to the recovery
   * rather than to any one conversation — and every retry starts by tearing its
   * predecessor down. Only whoever started the recovery ends it, and only a
   * connection that carries clears why the last one did not. */
  function reset() {
    facts.peer = null;
    facts.channel = null;
    facts.carried = false;
    settle();
  }

  window.addEventListener("online", () => observe({ online: true }));
  window.addEventListener("offline", () => observe({ online: false }));

  window.Transport = {
    STATES,
    CAUSES,
    SLOW_MS,
    get state() {
      return state;
    },
    get cause() {
      return cause;
    },
    get slow() {
      return slow;
    },
    get facts() {
      return { ...facts };
    },
    observe,
    subscribe,
    reset,
  };
})();
