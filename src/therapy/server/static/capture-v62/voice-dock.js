/* capture-v62. The dock reports occurrence times and gestures to CaptureSession. */
const HOLD_MS = 200;
const CANCEL_DISTANCE_PX = 48;
const ENDPOINT_TIMINGS = Object.freeze({quick: 700, normal: 1200, patient: 2500, extra_patient: 4000});
// The longest pause a hands-free turn is held open after Smart Turn says the thought goes on.
const ENDPOINT_CAPS = Object.freeze({quick: 1800, normal: 3200, patient: 5000, extra_patient: 8000});

export function mountVoiceDock({input, doc = document, holdTimer = setTimeout,
  clearHoldTimer = clearTimeout, handsFree = false, held = null, onQuickTap = null,
  allowClickToRecord = true}) {
  const composer = doc.getElementById("composer");
  const mic = doc.getElementById("mic");
  const handsFreeButton = doc.getElementById("hands-free");
  const textToggle = doc.getElementById("text-toggle");
  const text = doc.getElementById("text");
  const send = doc.getElementById("send");
  const events = new AbortController();
  let endpoint = readEndpoint();
  // A gesture another dock began and handed over: this dock carries it to its end.
  let gesture = held ? {id: held.id, mode: held.mode, latched: Boolean(held.latched)} : null;
  let contact = held?.contact ? {...held.contact, timer: null} : null;
  let stoppingLatched = null;

  const nowUs = () => (performance.timeOrigin + performance.now()) * 1000;
  const occurrence = event => performance.timeOrigin * 1000 + event.timeStamp * 1000;
  const isComputer = () => doc.defaultView?.matchMedia?.("(pointer: fine)")?.matches === true;
  const allowsSlideCancel = pointerType => pointerType !== "mouse" && pointerType !== "pen";
  const canClickToRecord = (kind, pointerType) => allowClickToRecord && !handsFree && isComputer()
    && kind === "pointer" && (pointerType === "mouse" || pointerType === "pen");

  function listen(element, type, handler) {
    element?.addEventListener(type, handler, {signal: events.signal});
  }

  function render() {
    // A closed dock no longer owns the halo: a gesture finishing in it must not redraw it.
    if (events.signal.aborted) return;
    const listening = handsFree || Boolean(gesture?.mode);
    mic.setAttribute("aria-pressed", String(listening));
    mic.classList.toggle("armed", listening);
    mic.classList.toggle("hands-free", handsFree);
    handsFreeButton?.setAttribute("aria-pressed", String(handsFree));
  }

  function clearContact() {
    if (contact?.timer !== null && contact?.timer !== undefined) clearHoldTimer(contact.timer);
    contact = null;
  }

  function scheduleHold(pressed, id, delay = HOLD_MS) {
    pressed.timer = holdTimer(() => {
      if (contact === pressed && gesture?.id === id) promote("hold");
    }, delay);
  }

  function startContact(kind, token, event) {
    if (stoppingLatched) return;
    if (gesture?.latched) {
      event.preventDefault();
      stoppingLatched = {kind, token};
      return;
    }
    if (contact || gesture?.mode === "hands-free") return;
    event.preventDefault();
    const pointerType = kind === "pointer" ? (event.pointerType ?? "") : "";
    const pressed = {kind, token, startY: event.clientY, pointerType, timer: null};
    contact = pressed;
    const id = crypto.randomUUID();
    gesture = {id, mode: null, latched: false};
    input({type: "arm", id, mode: "manual", pressUs: occurrence(event), deliveredUs: nowUs(),
      input: kind === "key" ? "keyboard" : event.pointerType});
    scheduleHold(pressed, id);
  }

  function promote(mode) {
    gesture.mode = mode;
    input({type: "promote", id: gesture.id, mode, latched: Boolean(gesture.latched)});
    render();
  }

  function endGesture(type, atUs) {
    if (!gesture) return;
    const {id} = gesture;
    gesture = null;
    stoppingLatched = null;
    input({type, id, atUs});
    render();
  }

  function endContact(kind, token, event, cancelled = false) {
    if (stoppingLatched?.kind === kind && stoppingLatched.token === token) {
      event.preventDefault();
      stoppingLatched = null;
      if (gesture?.latched) endGesture("release", occurrence(event));
      return;
    }
    if (contact?.kind !== kind || contact.token !== token) return;
    const {pointerType} = contact;
    event.preventDefault();
    clearContact();
    if (!gesture) return;
    if (cancelled) endGesture("cancel", occurrence(event));
    else if (gesture.mode === "hold") endGesture("release", occurrence(event));
    else if (canClickToRecord(kind, pointerType)) {
      gesture.latched = true;
      promote("hold");
    } else {
      endGesture("cancel", occurrence(event));
      if (!handsFree) onQuickTap?.();
    }
  }

  function effect(event) {
    if (event.type === "level") {
      const level = Number.isFinite(event.level) ? Math.min(1, Math.max(0, event.level)) : 0;
      mic.style.setProperty("--mic-level", level.toFixed(3));
    } else if (event.type === "detector") {
      detectorEdge(event);
    } else if (gesture?.id === event.id && ["refused", "discarded", "draft", "not-recorded"].includes(event.type)) {
      clearContact();
      stoppingLatched = null;
      gesture = null;
      render();
    }
  }

  function detectorEdge({edge, nativeUs, source, sample, nativeOnsetBounds}) {
    // A render source's edges are sample indices of its own stream.
    const index = Number.isSafeInteger(sample) ? sample : undefined;
    if (edge === "onset" && handsFree && !gesture) {
      const id = crypto.randomUUID();
      gesture = {id, mode: null};
      input({type: "arm", id, mode: "auto", nativeUs, source, deliveredUs: nowUs(), pressSample: index,
        nativeOnsetBounds});
      promote("hands-free");
    } else if (edge === "endpoint" && !contact && gesture?.mode === "hands-free") {
      const {id} = gesture;
      gesture = null;
      input({type: "release", id, nativeUs, source, releaseSample: index});
      render();
    }
  }

  function endGestureForLifecycle(atUs = nowUs()) {
    clearContact();
    stoppingLatched = null;
    gesture = null;
    input({type: "interrupt", atUs});
    render();
  }

  // On benign tab/app hide, a physical press-and-hold cannot receive pointerup/keyup
  // so it drafts/cancels cleanly, while a latched click-to-talk or hands-free turn
  // keeps recording until the user returns and clicks Stop.
  function endPhysicalHoldForHide(atUs = nowUs()) {
    if (!gesture || gesture.latched || gesture.mode === "hands-free") return false;
    if (!contact) return false;
    const mode = gesture.mode;
    clearContact();
    endGesture(mode ? "draft" : "cancel", atUs);
    return true;
  }

  function preserveCancellation(cancel) {
    if (contact?.kind !== "pointer" || !gesture) return;
    const {token, startY, pointerType} = contact;
    const {id} = gesture;
    const lease = new AbortController();
    const options = {signal: lease.signal};
    const finish = (event, cancelled) => {
      if (event.pointerId !== token) return;
      lease.abort();
      if (cancelled) cancel(id, occurrence(event));
    };
    doc.addEventListener("pointermove", event => {
      if (allowsSlideCancel(pointerType) && startY - event.clientY > CANCEL_DISTANCE_PX) finish(event, true);
    }, options);
    doc.addEventListener("pointerup", event => finish(event, false), options);
    doc.addEventListener("pointercancel", event => finish(event, true), options);
    doc.defaultView?.addEventListener("pagehide", () => lease.abort(), options);
  }

  function syncTypingToggle() {
    if (!textToggle || !composer) return;
    const typing = composer.classList.contains("typing");
    const key = typing ? "backToVoice" : "typeMessage";
    const label = doc.defaultView?.I18n?.t?.(key) || (typing ? "Back to voice" : "Type a message");
    textToggle.setAttribute("aria-expanded", String(typing));
    if (textToggle.dataset) {
      textToggle.dataset.i18nAria = key;
      textToggle.dataset.i18nTitle = key;
    }
    textToggle.setAttribute("aria-label", label);
    textToggle.setAttribute("title", label);
  }

  function startTyping({ focus = true, atUs = nowUs() } = {}) {
    if (!composer || !text) return;
    if (gesture?.mode) {
      clearContact();
      endGesture("draft", atUs);
    } else if (gesture) {
      clearContact();
      endGesture("cancel", atUs);
    }
    composer.classList.add("typing");
    syncTypingToggle();
    if (focus) text.focus();
  }

  function stopTyping({ focus = false } = {}) {
    if (!composer) return;
    const wasTyping = composer.classList.contains("typing");
    composer.classList.remove("typing");
    syncTypingToggle();
    if (wasTyping && text && doc.activeElement === text) text.blur();
    if (wasTyping && focus) textToggle?.focus();
  }

  function submitText() {
    const value = text.value.trim();
    if (!value) return;
    doc.dispatchEvent(new CustomEvent("therapy:text-submit", {detail: {text: value}}));
    text.value = "";
    stopTyping();
  }

  function readEndpoint() {
    try {
      const value = localStorage.getItem("voiceEndpoint");
      return Object.hasOwn(ENDPOINT_TIMINGS, value) ? value : "normal";
    } catch {
      return "normal";
    }
  }

  function setEndpoint(value) {
    if (!Object.hasOwn(ENDPOINT_TIMINGS, value)) return false;
    endpoint = value;
    input({type: "meter-policy", endpointMs: ENDPOINT_TIMINGS[endpoint], endpointCapMs: ENDPOINT_CAPS[endpoint], handsFree});
    try { localStorage.setItem("voiceEndpoint", value); } catch { /* Unavailable. */ }
    return true;
  }

  function setHandsFree(enabled) {
    if (enabled === handsFree) return;
    handsFree = enabled;
    if (!enabled && gesture && (!gesture.mode || gesture.mode === "hands-free")) {
      clearContact();
      // Closing hands-free must send anything the user already spoke instead of dropping it.
      endGesture(gesture.mode === "hands-free" ? "release" : "cancel", nowUs());
    }
    input({type: "meter-policy", endpointMs: ENDPOINT_TIMINGS[endpoint], endpointCapMs: ENDPOINT_CAPS[endpoint], handsFree});
    render();
  }

  listen(mic, "contextmenu", event => event.preventDefault());
  listen(mic, "selectstart", event => event.preventDefault());
  listen(mic, "pointerdown", event => {
    if (!event.isPrimary || event.button !== 0) return;
    startContact("pointer", event.pointerId, event);
    if (contact?.token === event.pointerId || stoppingLatched?.token === event.pointerId) {
      try { mic.setPointerCapture(event.pointerId); } catch { /* Pointer already released. */ }
    }
  });
  listen(mic, "pointerup", event => endContact("pointer", event.pointerId, event));
  listen(mic, "pointercancel", event => endContact("pointer", event.pointerId, event, true));
  listen(mic, "lostpointercapture", event => endContact("pointer", event.pointerId, event, !gesture?.mode));
  listen(mic, "pointermove", event => {
    if (contact?.kind === "pointer" && contact.token === event.pointerId
      && allowsSlideCancel(contact.pointerType)
      && contact.startY - event.clientY > CANCEL_DISTANCE_PX) {
      endContact("pointer", event.pointerId, event, true);
      if (window.Cues?.haptic === true && !matchMedia("(prefers-reduced-motion: reduce)").matches) {
        navigator.vibrate?.([12, 35, 12]);
      }
    }
  });
  listen(mic, "keydown", event => {
    if (!event.repeat && (event.key === "Enter" || event.key === " ")) startContact("key", event.key, event);
  });
  listen(mic, "keyup", event => endContact("key", event.key, event));
  listen(mic, "blur", event => {
    if (stoppingLatched?.kind === "key") {
      stoppingLatched = null;
      if (gesture?.latched) endGesture("release", occurrence(event));
      return;
    }
    if (contact?.kind !== "key") return;
    clearContact();
    // The window took the focus, so the key's release never comes: what was said is sent, as with the mouse.
    endGesture(gesture?.mode ? "release" : "cancel", occurrence(event));
  });
  listen(handsFreeButton, "click", event => {
    clearContact();
    // Leaving hands-free finishes and sends an active hands-free turn; switching from a manual hold still cancels it.
    endGesture(handsFree && gesture?.mode === "hands-free" ? "release" : "cancel", occurrence(event));
    setHandsFree(!handsFree);
    doc.dispatchEvent(new CustomEvent("therapy:hands-free", {detail: {enabled: handsFree}}));
    render();
  });
  // Prevent pointerdown on the toggle while typing from blurring #text and collapsing
  // .typing before the click handler runs (which would otherwise re-open typing).
  listen(textToggle, "pointerdown", event => {
    if (composer?.classList.contains("typing")) event.preventDefault();
  });
  listen(textToggle, "click", event => {
    if (composer?.classList.contains("typing")) stopTyping({ focus: true });
    else startTyping({ atUs: occurrence(event) });
  });
  listen(send, "click", submitText);
  // Shift+Enter means a new line on a computer, and Enter can still be finishing an accent.
  listen(text, "keydown", event => {
    if (event.key === "Escape") {
      event.preventDefault();
      stopTyping({ focus: true });
      return;
    }
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) submitText();
  });
  listen(text, "blur", () => {
    setTimeout(() => {
      if (events.signal.aborted) return;
      if (!text.value.trim() && doc.activeElement !== send && doc.activeElement !== textToggle) {
        stopTyping();
      }
    }, 0);
  });
  // On mobile (Android), tapping the transcript often does not blur #text; collapse empty typing.
  listen(doc, "pointerdown", event => {
    if (!composer?.classList.contains("typing") || text?.value.trim()) return;
    if (event.target instanceof Node && composer.contains(event.target)) return;
    stopTyping();
  });
  syncTypingToggle();

  if (handsFree) input({type: "meter-policy", endpointMs: ENDPOINT_TIMINGS[endpoint], endpointCapMs: ENDPOINT_CAPS[endpoint], handsFree});
  if (contact && !gesture.mode && Number.isFinite(held.deliveredUs)) {
    scheduleHold(contact, held.id, Math.max(0, HOLD_MS - (nowUs() - held.deliveredUs) / 1000));
  }
  render();
  function openContact() {
    return contact && {kind: contact.kind, token: contact.token, startY: contact.startY, pointerType: contact.pointerType};
  }

  function openGesture() {
    return gesture && {id: gesture.id, mode: gesture.mode, latched: Boolean(gesture.latched)};
  }

  function isLatched() {
    return Boolean(gesture?.latched);
  }

  function hasPhysicalContact() {
    return Boolean(contact);
  }

  return {effect, endGestureForLifecycle, endPhysicalHoldForHide, preserveCancellation, startTyping,
    endpoint: () => endpoint, setEndpoint, setHandsFree, openContact, openGesture, isLatched, hasPhysicalContact,
    close() { events.abort(); clearContact(); }};
}
