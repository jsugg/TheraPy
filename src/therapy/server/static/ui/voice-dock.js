(() => {
  "use strict";

  const HOLD_MS = 200;
  const CANCEL_DISTANCE_PX = 48;
  const VOICE_THRESHOLD = 0.045;
  const ENDPOINT_TIMINGS = Object.freeze({ quick: 700, normal: 1200, patient: 2500, extra_patient: 4000 });
  const state = {
    pointerId: null,
    key: null,
    startY: 0,
    phase: "idle",
    pressAt: null,
    holdTimer: null,
    tapListening: false,
    handsFree: false,
    handsFreeTurn: false,
    refusedTurn: false,
    heardVoice: false,
    lastVoiceAt: 0,
    contact: 0,
    endpoint: readEndpoint(),
  };
  const elements = {};

  window.VoiceDock = Object.freeze({
    init,
    setMicLevel,
    startTyping,
    endpoint: () => state.endpoint,
    setEndpoint,
    setHandsFree,
    // The page's lifecycle is no longer read here. `app.js` owns the single
    // `visibilitychange` listener because it also decides when the recording is
    // released, and while both files listened, which of those two happened first
    // was decided by registration order — module evaluation against
    // `DOMContentLoaded`. In the order a `defer`, a bundler, or a dynamic import
    // would have produced, capture was released before the gesture ended and the
    // turn was reported as one that never recorded. So app.js calls this, in the
    // order it has written down, instead of racing it.
    endGestureForLifecycle,
  });

  function init() {
    if (elements.dock) return;
    elements.dock = document.getElementById("composer");
    elements.row = document.getElementById("controls");
    elements.halo = document.getElementById("mic");
    elements.handsFree = document.getElementById("hands-free");
    elements.textToggle = document.getElementById("text-toggle");
    elements.input = document.getElementById("text");
    elements.send = document.getElementById("send");
    if (!elements.dock || !elements.halo || !elements.handsFree) return;

    wireHalo();
    wireText();
    wireHandsFree();
  }

  function wireHalo() {
    const halo = elements.halo;
    halo.addEventListener("contextmenu", prevent);
    halo.addEventListener("selectstart", prevent);
    halo.addEventListener("pointerdown", pointerDown);
    halo.addEventListener("pointermove", pointerMove);
    halo.addEventListener("pointerup", pointerUp);
    halo.addEventListener("pointercancel", cancelGesture);
    halo.addEventListener("lostpointercapture", lostCapture);
    halo.addEventListener("keydown", keyDown);
    halo.addEventListener("keyup", keyUp);
    halo.addEventListener("blur", keyFocusLost);
  }

  function pointerDown(event) {
    if (!event.isPrimary || event.button !== 0 || state.phase !== "idle") return;
    prevent(event);
    state.pointerId = event.pointerId;
    state.pointerType = event.pointerType ?? "";
    state.startY = event.clientY;
    beginContact();
    try { elements.halo.setPointerCapture(event.pointerId); } catch { /* no-op */ }
  }

  function beginContact() {
    state.contact += 1;
    state.phase = state.tapListening ? "stopping-tap" : "pending";
    state.pressAt = performance.timeOrigin + performance.now();
    state.heardVoice = false;
    clearGestureTimers();
    state.holdTimer = window.setTimeout(startHeld, HOLD_MS);
    // From here the gesture is unreadable for HOLD_MS — tap and press-and-hold
    // look identical until one of them runs out of time. The owner is talking
    // through that wait, so recording starts at the touch and whichever turn
    // this becomes opens with it. A touch that becomes no turn is disarmed
    // below and nothing it heard is kept.
    if (state.phase === "pending") dispatch("therapy:voice-arm", {});
  }

  function pointerMove(event) {
    if (event.pointerId !== state.pointerId) return;
    if (state.pointerType === "mouse" || state.pointerType === "pen") return;
    if (state.startY - event.clientY <= CANCEL_DISTANCE_PX) return;
    if (state.phase === "held" || state.tapListening) emitStop(true);
    else dispatch("therapy:voice-disarm", {}); // armed, but never became a turn
    state.phase = "cancelled";
    state.tapListening = false;
    clearGestureTimers();
    renderListening();
    // A cancel is the one buzz cues.js will not fire: it announces turns, and a
    // cancel took nothing to become one. So this "discarded" pattern stays here.
    vibrate([12, 35, 12]);
  }

  function pointerUp(event) {
    if (event.pointerId !== state.pointerId) return;
    prevent(event);
    endContact();
  }

  function endContact() {
    const phase = state.phase;
    clearGestureTimers();

    if (phase === "cancelled") {
      dispatch("therapy:voice-disarm", {});
      return resetGesture();
    }
    if (phase === "stopping-tap" && !state.tapListening) return resetGesture();
    if (phase === "held") {
      emitStop(false);
      resetGesture();
      renderListening();
      return;
    }

    if (state.tapListening) {
      state.tapListening = false;
      emitStop(false);
    } else {
      state.tapListening = true;
      state.heardVoice = false;
      emitStart("tap");
    }
    resetGesture();
    renderListening();
  }

  function startHeld() {
    if (state.phase !== "pending") return;
    state.phase = "held";
    emitStart("hold");
  }

  function cancelGesture(event) {
    if (event && event.pointerId !== state.pointerId) return;
    if (state.phase === "held" || state.tapListening) emitStop(true);
    else if (state.phase === "pending") {
      dispatch("therapy:voice-disarm", {});
    }
    clearGestureTimers();
    state.tapListening = false;
    resetGesture();
    renderListening();
  }

  function endGestureForLifecycle() {
    // Callable from the moment the script runs, so it cannot assume the halo it
    // renders through exists: nothing wired is also nothing being held.
    if (!elements.halo) return;
    if (
      state.phase === "held"
      || state.tapListening
      || state.handsFreeTurn
    ) emitStop(false, true);
    clearGestureTimers();
    state.tapListening = false;
    state.handsFreeTurn = false;
    state.refusedTurn = false;
    resetGesture();
    renderListening();
  }

  function lostCapture(event) {
    if (event.pointerId !== state.pointerId || state.phase === "idle") return;
    if (state.phase === "held") {
      clearGestureTimers();
      emitStop(false);
      resetGesture();
      renderListening();
      return;
    }
    cancelGesture(event);
  }

  function keyDown(event) {
    if (![' ', "Enter"].includes(event.key) || event.repeat || state.phase !== "idle") return;
    prevent(event);
    state.key = event.key;
    beginContact();
  }

  // Keyup goes wherever focus went, so a key hold cannot outlive Talk's focus:
  // what it recorded is kept as a draft, and an unpromoted press is disarmed.
  function keyFocusLost() {
    if (state.key === null) return;
    if (state.phase === "held" || state.tapListening) endGestureForLifecycle();
    else cancelGesture();
  }

  function keyUp(event) {
    if (state.key !== event.key) return;
    prevent(event);
    endContact();
  }

  function syncTypingToggle() {
    const toggle = elements.textToggle;
    if (!toggle || !elements.dock) return;
    const typing = elements.dock.classList.contains("typing");
    const key = typing ? "backToVoice" : "typeMessage";
    const label = window.I18n?.t?.(key) || (typing ? "Back to voice" : "Type a message");
    toggle.setAttribute("aria-expanded", String(typing));
    toggle.dataset.i18nAria = key;
    toggle.dataset.i18nTitle = key;
    toggle.setAttribute("aria-label", label);
    toggle.setAttribute("title", label);
  }

  /* Open the composer, from the toggle or from anywhere else that has reason
   * to — an outage that has taken voice away still leaves this working, and
   * the dock is the only thing that should be touching its own classes. */
  function startTyping({ focus = true } = {}) {
    if (!elements.dock || !elements.input) return;
    elements.dock.classList.add("typing");
    syncTypingToggle();
    if (focus) elements.input.focus();
  }

  function stopTyping({ focus = false } = {}) {
    if (!elements.dock) return;
    const wasTyping = elements.dock.classList.contains("typing");
    elements.dock.classList.remove("typing");
    syncTypingToggle();
    if (wasTyping && elements.input && document.activeElement === elements.input) elements.input.blur();
    if (wasTyping && focus) elements.textToggle?.focus();
  }

  function wireText() {
    elements.textToggle.addEventListener("pointerdown", (event) => {
      if (elements.dock?.classList.contains("typing")) event.preventDefault();
    });
    elements.textToggle.addEventListener("click", () => {
      if (elements.dock?.classList.contains("typing")) stopTyping({ focus: true });
      else startTyping();
    });
    elements.input.addEventListener("blur", () => {
      window.setTimeout(() => {
        if (!elements.input.value.trim()
          && document.activeElement !== elements.send
          && document.activeElement !== elements.textToggle) {
          stopTyping();
        }
      }, 0);
    });
    elements.input.addEventListener("keydown", (event) => {
      if (event.key === "Escape") {
        event.preventDefault();
        stopTyping({ focus: true });
        return;
      }
      if (event.key === "Enter") submitText();
    });
    elements.send.addEventListener("click", submitText);
    document.addEventListener("pointerdown", (event) => {
      if (!elements.dock?.classList.contains("typing") || elements.input?.value.trim()) return;
      if (event.target instanceof Node && elements.dock.contains(event.target)) return;
      stopTyping();
    });
    syncTypingToggle();
  }

  function submitText() {
    const text = elements.input.value.trim();
    if (!text) return;
    dispatch("therapy:text-submit", { text });
    elements.input.value = "";
    stopTyping();
  }

  function setHandsFree(enabled) {
    const next = Boolean(enabled);
    if (next === state.handsFree) return;
    state.handsFree = next;
    // Leaving hands-free sends anything the user already said; switching modes from a manual gesture cancels it.
    if (!next && state.handsFreeTurn) emitStop(false);
    else if (state.tapListening || state.phase === "held") emitStop(true);
    else if (state.phase === "pending") {
      dispatch("therapy:voice-disarm", {});
    }
    state.tapListening = false;
    state.handsFreeTurn = false;
    state.heardVoice = false;
    endRefusedTurn();
    resetGesture();
    elements.handsFree?.setAttribute("aria-pressed", String(state.handsFree));
    elements.halo?.classList.toggle("hands-free", state.handsFree);
    renderListening();
  }

  function wireHandsFree() {
    elements.handsFree.addEventListener("click", () => {
      setHandsFree(!state.handsFree);
      dispatch("therapy:hands-free", { enabled: state.handsFree });
      renderListening();
    });
  }

  function readEndpoint() {
    try {
      const value = window.localStorage.getItem("voiceEndpoint") || "normal";
      return Object.hasOwn(ENDPOINT_TIMINGS, value) ? value : "normal";
    } catch {
      return "normal";
    }
  }

  function setEndpoint(value) {
    if (!Object.hasOwn(ENDPOINT_TIMINGS, value)) return false;
    state.endpoint = value;
    try { window.localStorage.setItem("voiceEndpoint", value); } catch { /* no-op */ }
    return true;
  }

  function setMicLevel(level) {
    const normalized = Number.isFinite(level) ? Math.min(1, Math.max(0, level)) : 0;
    elements.halo?.style.setProperty("--mic-level", normalized.toFixed(3));

    if (normalized >= VOICE_THRESHOLD) {
      // Hands-free has no gesture to open a turn, so voice itself does — on the
      // rising edge only, so speech mid-turn does not keep restarting it.
      if (state.handsFree && !state.handsFreeTurn && !state.refusedTurn) {
        state.handsFreeTurn = true;
        emitStart("hands-free");
      }
      state.heardVoice = true;
      state.lastVoiceAt = performance.now();
      return;
    }

    // Silence closes a turn only once it has heard voice and then held quiet past
    // the endpoint window — one rule for a latched tap and a hands-free turn.
    if (!state.heardVoice) return;
    if (performance.now() - state.lastVoiceAt < ENDPOINT_TIMINGS[state.endpoint]) return;
    if (state.refusedTurn) {
      state.heardVoice = false;
      endRefusedTurn();
    } else if (state.handsFree && state.handsFreeTurn) {
      state.handsFreeTurn = false;
      state.heardVoice = false;
      emitStop(false);
    } else if (state.tapListening && !state.handsFree) {
      state.tapListening = false;
      state.heardVoice = false;
      emitStop(false);
    }
  }

  function emitStart(mode) {
    const contact = state.contact;
    const event = dispatch("therapy:voice-start", {
      mode, pressAt: mode === "hands-free" ? null : state.pressAt,
    });
    void Promise.resolve(event.detail?.admission ?? !event.defaultPrevented)
      .then((admitted) => {
        if (admitted && !event.defaultPrevented) return;
        // The refused utterance must end at its own quiet endpoint, or the
        // next loud frame would open a turn halfway through it.
        if (event.detail?.refusedUntilQuiet) state.refusedTurn = true;
        // A later contact, or a stop, owns the dock now; this refusal is not its.
        if (contact !== state.contact) return;
        state.tapListening = false;
        state.handsFreeTurn = false;
        resetGesture();
        renderListening();
      });
    renderListening();
  }

  function endRefusedTurn() {
    if (!state.refusedTurn) return;
    state.refusedTurn = false;
    dispatch("therapy:refused-utterance-ended", {});
  }

  function emitStop(cancelled, lifecycle = false) {
    state.contact += 1;
    dispatch("therapy:voice-end", { cancelled, lifecycle });
    renderListening();
  }

  function renderListening() {
    const listening = state.handsFree || state.tapListening
      || state.phase === "held";
    elements.halo.setAttribute("aria-pressed", String(listening));
    elements.halo.classList.toggle("armed", listening);
  }

  function resetGesture() {
    state.pointerId = null;
    state.key = null;
    state.phase = "idle";
    state.pressAt = null;
    state.startY = 0;
  }

  function clearGestureTimers() {
    if (state.holdTimer !== null) window.clearTimeout(state.holdTimer);
    state.holdTimer = null;
  }

  function dispatch(name, detail) {
    const event = new CustomEvent(name, { detail, cancelable: true });
    document.dispatchEvent(event);
    return event;
  }

  function prevent(event) {
    if (event?.cancelable) event.preventDefault();
  }

  function vibrate(pattern) {
    // A vibration is motion; declining motion declines it too.
    if (prefersReducedMotion()) return;
    try { navigator.vibrate?.(pattern); } catch { /* no-op */ }
  }

  function prefersReducedMotion() {
    return window.matchMedia?.("(prefers-reduced-motion: reduce)").matches === true;
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init, { once: true });
  } else {
    init();
  }
})();
