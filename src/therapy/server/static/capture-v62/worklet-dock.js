(() => {
  "use strict";

  const HOLD_MS = 200;
  const CANCEL_DISTANCE_PX = 48;
  const VOICE_THRESHOLD = 0.045;
  const ENDPOINT_TIMINGS = Object.freeze({ quick: 700, normal: 1200, patient: 2500, extra_patient: 4000 });
  const state = {
    pointerId: null,
    pointerType: "",
    startY: 0,
    phase: "idle",
    pressAt: null,
    holdTimer: null,
    handsFree: false,
    handsFreeTurn: false,
    refusedTurn: false,
    heardVoice: false,
    lastVoiceAt: 0,
    contact: 0,
    endpoint: readEndpoint(),
    onQuickTap: null,
  };
  const elements = {};
  const isComputer = () => window.matchMedia?.("(pointer: fine)")?.matches === true;
  const allowsSlideCancel = pointerType => pointerType !== "mouse" && pointerType !== "pen";
  const canClickToRecord = (kind, pointerType) => !state.handsFree && isComputer()
    && kind === "pointer" && (pointerType === "mouse" || pointerType === "pen");

  window.VoiceDock = Object.freeze({
    init,
    setMicLevel,
    startTyping,
    endpoint: () => state.endpoint,
    setEndpoint,
    setHandsFree,
    isLatched: () => ["latched", "stopping-latched", "stopping-latched-key"].includes(state.phase),
    hasPhysicalContact: () => ["pending", "held", "pending-key", "held-key"].includes(state.phase),
    endPhysicalHoldForHide,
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

  function init(options) {
    if (options && Object.hasOwn(options, "onQuickTap")) {
      state.onQuickTap = typeof options.onQuickTap === "function" ? options.onQuickTap : null;
    }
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
    if (!event.isPrimary || event.button !== 0 || state.handsFreeTurn) return;
    if (state.phase === "latched") {
      prevent(event);
      state.pointerId = event.pointerId;
      state.phase = "stopping-latched";
      try { elements.halo.setPointerCapture(event.pointerId); } catch { /* no-op */ }
      return;
    }
    if (state.pointerId !== null || state.phase !== "idle") return;
    prevent(event);
    state.contact += 1;
    state.pointerId = event.pointerId;
    state.pointerType = event.pointerType ?? "";
    state.startY = event.clientY;
    state.phase = "pending";
    state.pressAt = performance.timeOrigin + performance.now();
    state.heardVoice = false;
    clearGestureTimers();
    state.holdTimer = window.setTimeout(startHeld, HOLD_MS);
    // Recording starts at the touch so a press-and-hold keeps speech from t=0.
    // A touch released before HOLD_MS is disarmed below and nothing it heard is kept.
    dispatch("therapy:voice-arm", {});
    try { elements.halo.setPointerCapture(event.pointerId); } catch { /* no-op */ }
  }

  function pointerMove(event) {
    if (event.pointerId !== state.pointerId) return;
    if (!allowsSlideCancel(state.pointerType)) return;
    if (state.startY - event.clientY <= CANCEL_DISTANCE_PX) return;
    if (state.phase === "held") emitStop(true);
    else dispatch("therapy:voice-disarm", {}); // armed, but never became a turn
    state.phase = "cancelled";
    clearGestureTimers();
    renderListening();
    // A cancel is the one buzz cues.js will not fire: it announces turns, and a
    // cancel took nothing to become one. So this "discarded" pattern stays here.
    vibrate([12, 35, 12]);
  }

  function pointerUp(event) {
    if (event.pointerId !== state.pointerId) return;
    prevent(event);
    const phase = state.phase;
    const pointerType = state.pointerType;
    clearGestureTimers();

    if (phase === "cancelled") {
      dispatch("therapy:voice-disarm", {});
      return resetGesture();
    }
    if (phase === "held" || phase === "stopping-latched") {
      emitStop(false);
      resetGesture();
      renderListening();
      return;
    }
    if (phase === "pending" && canClickToRecord("pointer", pointerType)) {
      state.pointerId = null;
      state.pointerType = "";
      state.phase = "latched";
      emitStart("hold");
      return;
    }

    dispatch("therapy:voice-disarm", {});
    resetGesture();
    renderListening();
    if (!state.handsFree) state.onQuickTap?.();
  }

  function startHeld() {
    if (state.phase !== "pending") return;
    state.phase = "held";
    emitStart("hold");
  }

  function cancelGesture(event) {
    if (event?.pointerId !== undefined && event.pointerId !== state.pointerId) return;
    if (state.phase === "stopping-latched") {
      clearGestureTimers();
      emitStop(false);
      resetGesture();
      renderListening();
      return;
    }
    if (state.phase === "held" || state.phase === "latched") emitStop(true);
    else if (["pending", "pending-key"].includes(state.phase)) {
      dispatch("therapy:voice-disarm", {});
    }
    clearGestureTimers();
    resetGesture();
    renderListening();
  }

  function endPhysicalHoldForHide() {
    if (!elements.halo) return false;
    if (["latched", "stopping-latched", "stopping-latched-key"].includes(state.phase) || state.handsFreeTurn) {
      return false;
    }
    if (["held", "held-key"].includes(state.phase)) {
      emitStop(false, true);
      clearGestureTimers();
      resetGesture();
      renderListening();
      return true;
    }
    if (["pending", "pending-key"].includes(state.phase)) {
      cancelGesture();
      return true;
    }
    return false;
  }

  function endGestureForLifecycle() {
    // Callable from the moment the script runs, so it cannot assume the halo it
    // renders through exists: nothing wired is also nothing being held.
    if (!elements.halo) return;
    if (
      ["held", "held-key", "latched", "stopping-latched", "stopping-latched-key"].includes(state.phase)
      || state.handsFreeTurn
    ) emitStop(false, true);
    clearGestureTimers();
    state.handsFreeTurn = false;
    state.refusedTurn = false;
    resetGesture();
    renderListening();
  }

  function lostCapture(event) {
    if (event.pointerId !== state.pointerId || state.phase === "idle") return;
    if (state.phase === "held" || state.phase === "stopping-latched") {
      clearGestureTimers();
      emitStop(false);
      resetGesture();
      renderListening();
      return;
    }
    cancelGesture(event);
  }

  function keyDown(event) {
    if (![' ', "Enter"].includes(event.key) || event.repeat || state.handsFreeTurn) return;
    if (state.phase === "latched") {
      prevent(event);
      state.phase = "stopping-latched-key";
      return;
    }
    if (state.phase !== "idle") return;
    prevent(event);
    state.contact += 1;
    state.phase = "pending-key";
    state.pressAt = performance.timeOrigin + performance.now();
    dispatch("therapy:voice-arm", {});
    state.holdTimer = window.setTimeout(() => {
      if (state.phase !== "pending-key") return;
      state.phase = "held-key";
      emitStart("hold");
    }, HOLD_MS);
  }

  // Keyup goes wherever focus went, so a key hold cannot outlive Talk's focus:
  // what it recorded is kept as a draft, and an unpromoted press is disarmed.
  function keyFocusLost() {
    if (state.phase === "held-key") {
      endGestureForLifecycle();
    } else if (state.phase === "stopping-latched-key") {
      clearGestureTimers();
      emitStop(false);
      resetGesture();
      renderListening();
    } else if (state.phase === "pending-key") cancelGesture();
  }

  function keyUp(event) {
    if (![' ', "Enter"].includes(event.key)) return;
    prevent(event);
    if (!["pending-key", "held-key", "stopping-latched-key"].includes(state.phase)) return;
    const phase = state.phase;
    clearGestureTimers();
    if (phase === "held-key" || phase === "stopping-latched-key") {
      emitStop(false);
      resetGesture();
      renderListening();
      return;
    }
    if (phase === "pending-key" && canClickToRecord("key", "")) {
      state.phase = "latched";
      emitStart("hold");
      return;
    }
    dispatch("therapy:voice-disarm", {});
    resetGesture();
    renderListening();
    if (!state.handsFree) state.onQuickTap?.();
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
    if (["held", "held-key", "latched", "stopping-latched", "stopping-latched-key"].includes(state.phase)) {
      endGestureForLifecycle();
    } else if (["pending", "pending-key"].includes(state.phase)) {
      cancelGesture();
    }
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
    // Leaving hands-free sends anything the user already said; switching modes from a manual hold cancels it.
    if (!next && state.handsFreeTurn) emitStop(false);
    else if (["held", "held-key", "latched", "stopping-latched", "stopping-latched-key"].includes(state.phase)) {
      emitStop(true);
    } else if (["pending", "pending-key"].includes(state.phase)) {
      dispatch("therapy:voice-disarm", {});
    }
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

    // Silence closes a hands-free turn only once it has heard voice and then
    // held quiet past the endpoint window.
    if (!state.heardVoice) return;
    if (performance.now() - state.lastVoiceAt < ENDPOINT_TIMINGS[state.endpoint]) return;
    if (state.refusedTurn) {
      state.heardVoice = false;
      endRefusedTurn();
    } else if (state.handsFree && state.handsFreeTurn) {
      state.handsFreeTurn = false;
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
    const listening = state.handsFree
      || ["held", "held-key", "latched", "stopping-latched", "stopping-latched-key"].includes(state.phase);
    elements.halo.setAttribute("aria-pressed", String(listening));
    elements.halo.classList.toggle("armed", listening);
  }

  function resetGesture() {
    state.pointerId = null;
    state.pointerType = "";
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
    if (window.Cues?.haptic !== true || prefersReducedMotion()) return;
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
