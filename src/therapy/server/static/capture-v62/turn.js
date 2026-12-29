/* Where the turn the owner is waiting on has got to.
 *
 * Fed from both ends. The client knows what it captured and what it put on the
 * wire; everything between arrival and a reply is only visible to the server,
 * which reports it or does not. A turn that nobody narrates still has to end,
 * so the reply completes it either way.
 */
(function () {
  "use strict";

  const STATES = Object.freeze({
    IDLE: "idle",
    CAPTURING: "capturing",
    CAPTURED: "captured",
    SENDING: "sending",
    RECEIVED: "received",
    TRANSCRIBING: "transcribing",
    ANSWERING: "answering",
    COMPLETE: "complete",
    FAILED: "failed",
  });

  // The client cannot witness these for itself; it only ever learns them by
  // being told. Anything else arriving as a turn state is not one we know.
  const REPORTABLE = new Set([
    STATES.RECEIVED, STATES.TRANSCRIBING, STATES.ANSWERING, STATES.FAILED,
  ]);

  // A report is only meaningful about a turn that is actually outstanding.
  const IN_FLIGHT = new Set([
    STATES.SENDING, STATES.RECEIVED, STATES.TRANSCRIBING, STATES.ANSWERING,
  ]);

  let state = STATES.IDLE;
  let reason = null;
  let revision = 0;
  const listeners = new Set();

  function settle(next, why) {
    const because = why || null;
    if (state === next && reason === because) return;
    const previous = state;
    state = next;
    reason = because;
    revision += 1;
    for (const listener of [...listeners]) {
      try {
        listener(state, reason, previous);
      } catch (error) {
        console.error("[turn subscriber failed]", error);
      }
    }
  }

  window.Turn = {
    STATES,
    get state() { return state; },
    get reason() { return reason; },

    /** The owner has started speaking, or started composing. */
    capture() { settle(STATES.CAPTURING); },

    reserveCaptureFailure() {
      if (![STATES.IDLE, STATES.COMPLETE, STATES.FAILED].includes(state)) return null;
      const reservedRevision = revision;
      return () => {
        if (revision !== reservedRevision) return false;
        settle(STATES.FAILED, "not_recorded");
        return true;
      };
    },

    captureFailed() { settle(STATES.FAILED, "not_recorded"); },

    /* On a live audio track the capture is already the wire, so these two are
     * the same instant. Both are announced because they are different facts. */
    endCapture() {
      settle(STATES.CAPTURED);
      settle(STATES.SENDING);
    },

    /** Typed turns skip capture: the text exists, then it is on the wire. */
    send() { settle(STATES.SENDING); },

    complete() {
      // A reply lands with its audio, seconds after its words; by then the
      // owner may be recording the next turn, which no reply can finish.
      if (state !== STATES.IDLE && state !== STATES.CAPTURING) {
        const wasComplete = state === STATES.COMPLETE;
        settle(STATES.COMPLETE);
        if (!wasComplete) document.dispatchEvent(new CustomEvent("therapy:turn-complete"));
      }
    },

    report(next, why) {
      if (!REPORTABLE.has(next) || !IN_FLIGHT.has(state)) return;
      settle(next, why);
    },

    reset() { settle(STATES.IDLE); },

    subscribe(listener) {
      listeners.add(listener);
      listener(state, reason, state);
      return () => listeners.delete(listener);
    },
  };
})();
