/* capture-v62. The dock reports occurrence times and gestures to CaptureSession. */
const HOLD_MS = 200;
const CANCEL_DISTANCE_PX = 48;
const ENDPOINT_TIMINGS = Object.freeze({quick: 700, normal: 1200, patient: 2500, extra_patient: 4000});
// The longest pause a hands-free turn is held open after Smart Turn says the thought goes on.
const ENDPOINT_CAPS = Object.freeze({quick: 1800, normal: 3200, patient: 5000, extra_patient: 8000});

export function mountVoiceDock({input, doc = document, holdTimer = setTimeout,
  clearHoldTimer = clearTimeout, handsFree = false, held = null}) {
  const composer = doc.getElementById("composer");
  const mic = doc.getElementById("mic");
  const handsFreeButton = doc.getElementById("hands-free");
  const text = doc.getElementById("text");
  const events = new AbortController();
  let endpoint = readEndpoint();
  // A gesture another dock began and handed over: this dock carries it to its end.
  let gesture = held ? {id: held.id, mode: held.mode} : null;
  let contact = held?.contact ? {...held.contact, timer: null} : null;

  const nowUs = () => (performance.timeOrigin + performance.now()) * 1000;
  const occurrence = event => performance.timeOrigin * 1000 + event.timeStamp * 1000;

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
    if (contact || gesture?.mode === "hands-free") return;
    event.preventDefault();
    const pressed = {kind, token, startY: event.clientY, stopping: gesture?.mode === "tap", timer: null};
    contact = pressed;
    if (pressed.stopping) return;
    const id = crypto.randomUUID();
    gesture = {id, mode: null};
    input({type: "arm", id, mode: "manual", pressUs: occurrence(event), deliveredUs: nowUs(),
      input: kind === "key" ? "keyboard" : event.pointerType});
    scheduleHold(pressed, id);
  }

  function promote(mode) {
    gesture.mode = mode;
    input({type: "promote", id: gesture.id, mode});
    render();
  }

  function endGesture(type, atUs) {
    if (!gesture) return;
    const {id} = gesture;
    gesture = null;
    input({type, id, atUs});
    render();
  }

  function endContact(kind, token, event, cancelled = false) {
    if (contact?.kind !== kind || contact.token !== token) return;
    event.preventDefault();
    const stopping = contact.stopping;
    clearContact();
    if (!gesture) return;
    if (cancelled) endGesture("cancel", occurrence(event));
    else if (stopping || gesture.mode === "hold") endGesture("release", occurrence(event));
    else promote("tap");
  }

  function effect(event) {
    if (event.type === "level") {
      const level = Number.isFinite(event.level) ? Math.min(1, Math.max(0, event.level)) : 0;
      mic.style.setProperty("--mic-level", level.toFixed(3));
    } else if (event.type === "detector") {
      detectorEdge(event);
    } else if (gesture?.id === event.id && ["refused", "discarded", "draft", "not-recorded"].includes(event.type)) {
      clearContact();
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
    } else if (edge === "endpoint" && !contact && gesture?.mode === "tap" && index !== undefined) {
      // The recorder ends only a hands-free turn at a sample. A tapped one ends now, as at a second tap.
      endGesture("release", nowUs());
    } else if (edge === "endpoint" && !contact && ["tap", "hands-free"].includes(gesture?.mode)) {
      const {id} = gesture;
      gesture = null;
      input({type: "release", id, nativeUs, source, releaseSample: index});
      render();
    }
  }

  function endGestureForLifecycle(atUs = nowUs()) {
    clearContact();
    gesture = null;
    input({type: "interrupt", atUs});
    render();
  }

  function preserveCancellation(cancel) {
    if (contact?.kind !== "pointer" || !gesture) return;
    const {token, startY} = contact;
    const {id} = gesture;
    const lease = new AbortController();
    const options = {signal: lease.signal};
    const finish = (event, cancelled) => {
      if (event.pointerId !== token) return;
      lease.abort();
      if (cancelled) cancel(id, occurrence(event));
    };
    doc.addEventListener("pointermove", event => {
      if (startY - event.clientY > CANCEL_DISTANCE_PX) finish(event, true);
    }, options);
    doc.addEventListener("pointerup", event => finish(event, false), options);
    doc.addEventListener("pointercancel", event => finish(event, true), options);
    doc.defaultView?.addEventListener("pagehide", () => lease.abort(), options);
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
    if (focus) text.focus();
  }

  function submitText() {
    const value = text.value.trim();
    if (!value) return;
    doc.dispatchEvent(new CustomEvent("therapy:text-submit", {detail: {text: value}}));
    text.value = "";
    composer.classList.remove("typing");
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
      endGesture("cancel", nowUs());
    }
    input({type: "meter-policy", endpointMs: ENDPOINT_TIMINGS[endpoint], endpointCapMs: ENDPOINT_CAPS[endpoint], handsFree});
    render();
  }

  listen(mic, "contextmenu", event => event.preventDefault());
  listen(mic, "selectstart", event => event.preventDefault());
  listen(mic, "pointerdown", event => {
    if (!event.isPrimary || event.button !== 0) return;
    startContact("pointer", event.pointerId, event);
    if (contact?.token === event.pointerId) {
      try { mic.setPointerCapture(event.pointerId); } catch { /* Pointer already released. */ }
    }
  });
  listen(mic, "pointerup", event => endContact("pointer", event.pointerId, event));
  listen(mic, "pointercancel", event => endContact("pointer", event.pointerId, event, true));
  listen(mic, "lostpointercapture", event => endContact("pointer", event.pointerId, event, true));
  listen(mic, "pointermove", event => {
    if (contact?.kind === "pointer" && contact.token === event.pointerId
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
    if (contact?.kind !== "key") return;
    clearContact();
    // The window took the focus, so the key's release never comes: what was said is sent, as with the mouse.
    endGesture(gesture?.mode ? "release" : "cancel", occurrence(event));
  });
  listen(handsFreeButton, "click", event => {
    clearContact();
    endGesture("cancel", occurrence(event));
    setHandsFree(!handsFree);
    doc.dispatchEvent(new CustomEvent("therapy:hands-free", {detail: {enabled: handsFree}}));
    render();
  });
  listen(doc.getElementById("text-toggle"), "click", event => startTyping({atUs: occurrence(event)}));
  listen(doc.getElementById("send"), "click", submitText);
  // Shift+Enter means a new line on a computer, and Enter can still be finishing an accent.
  listen(text, "keydown", event => { if (event.key === "Enter" && !event.shiftKey && !event.isComposing) submitText(); });
  listen(text, "blur", () => {
    setTimeout(() => {
      if (events.signal.aborted) return;
      if (!text.value.trim() && doc.activeElement !== doc.getElementById("send")) composer.classList.remove("typing");
    }, 0);
  });

  if (handsFree) input({type: "meter-policy", endpointMs: ENDPOINT_TIMINGS[endpoint], endpointCapMs: ENDPOINT_CAPS[endpoint], handsFree});
  if (contact && !gesture.mode && Number.isFinite(held.deliveredUs)) {
    scheduleHold(contact, held.id, Math.max(0, HOLD_MS - (nowUs() - held.deliveredUs) / 1000));
  }
  render();
  function openContact() {
    return contact && {kind: contact.kind, token: contact.token, startY: contact.startY, stopping: contact.stopping};
  }

  return {effect, endGestureForLifecycle, preserveCancellation, startTyping, endpoint: () => endpoint, setEndpoint, setHandsFree,
    openContact, close() { events.abort();clearContact(); }};
}
