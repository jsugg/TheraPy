// Toast slot contract. One shared DOM slot, one `elements.undo` button;
// slot ownership decides which action "Undo" refers to, so ownership is a
// correctness concern, not presentation.
//
// Entry taxonomy by shape, never by subject:
// - deferred: carries onExpire (with or without onUndo); letting the window elapse PERFORMS the action.
// - compensating: onUndo only; already applied, the window is a courtesy.
// - notice: neither.
//
// Invariants (earned by defects, see 604c919, b1c34f6, bea3562 — header supersedes scattered notes):
// 1. Entries queue, never evict. Timer starts at drain(), not show(). Only
//    TIMEOUT runs the destructive branch.
// 2. Priority insert: deferred spliced ahead-of-courtesy, FIFO within kind; courtesy appended to tail (its priority pos).
// 3. Displacement SUSPENDS the courtesy holder (re-queued head-of-courtesy,
//    timer cleared, undo hidden); it must never settle it.
// 4. Deferred never displaces deferred.
// 5. settle() must set elements.undo.hidden = true: .toast:not(.show) only
//    fades, so a left-behind button stays tabbable and wired to the next
//    occupant.
(() => {
  "use strict";

  const elements = {
    toast: null,
    message: null,
    undo: null,
  };
  const state = {
    current: null,
    queue: [],
    actionsInFlight: 0,
  };

  window.Toast = Object.freeze({ show, dismiss, reportFailure, hasPendingAction });

  function hasPendingAction() {
    const pending = (entry) => entry && entry.noticeKey !== "app-update"
      && (entry.onExpire || entry.onUndo);
    return state.actionsInFlight > 0 || Boolean(pending(state.current)) || state.queue.some(pending);
  }

  // A destructive action commits when its undo window runs out, so the ONLY
  // thing allowed to commit it is that window actually elapsing while the undo
  // was on screen and reachable. Anything else settling the entry -- a second
  // message arriving, a programmatic dismissal, the page going away -- would be
  // deciding on the owner's behalf that they declined to undo.
  const TIMEOUT = "timeout";
  const UNDO = "undo";
  const CANCEL = "cancel";

  function show(config) {
    validateConfig(config);
    ensureElements();

    const entry = {
      message: config.message,
      undoLabel: Object.hasOwn(config, "undoLabel") ? config.undoLabel : null,
      duration: Object.hasOwn(config, "duration") ? config.duration : 5000,
      noticeKey: Object.hasOwn(config, "noticeKey") ? config.noticeKey : null,
      onUndo: config.onUndo,
      onExpire: config.onExpire,
      onError: config.onError,
      settled: false,
      timer: null,
    };

    // A poll that keeps losing reports the same sentence every time. Saying it
    // once is the whole message; a queue that repeated it would bury whatever
    // is behind it under identical copies.
    if (entry.noticeKey !== null && alreadyAnnounced(entry.noticeKey)) {
      return { cancel: () => {} };
    }

    enqueue(entry);
    suspendCurrentFor(entry);
    drain();
    return { cancel: () => settle(entry, CANCEL) };
  }

  // `onExpire` is what makes an entry deferred: the action has NOT happened yet,
  // and letting the window run out is what performs it.
  function isDeferred(entry) {
    return typeof entry.onExpire === "function";
  }

  // Authorization ahead of courtesy, arrival order within each. A deferred
  // entry's window IS the permission for what happens when it ends, so it cannot
  // wait behind messages that are only being read; everything else keeps the
  // order it arrived in.
  function enqueue(entry) {
    if (isDeferred(entry)) insertBeforeCourtesy(entry);
    else state.queue.push(entry);
  }

  function insertBeforeCourtesy(entry) {
    const boundary = state.queue.findIndex((queued) => !isDeferred(queued));
    state.queue.splice(boundary === -1 ? state.queue.length : boundary, 0, entry);
  }

  // Make room for an authorization by taking a courtesy entry off the screen
  // WITHOUT settling it: it is not committed, not reversed and not discarded, it
  // simply has not had its turn yet. Withdrawing it as CANCEL instead would
  // destroy an undo the owner was already offered, or drop a message that was
  // never delivered. It goes back at the head of the courtesy run, and since
  // `604c919` starts the countdown at `drain` rather than `show`, it returns
  // with its whole window instead of a spent one.
  //
  // Only a courtesy entry may be moved this way. Displacing a deferred holder
  // would spend or abandon an authorization that is not the newcomer's to touch,
  // which is what keeps `604c919` intact: an entry carrying `onExpire` is still
  // settled by nothing but its own timeout, its own undo, or an explicit cancel.
  function suspendCurrentFor(incoming) {
    if (!isDeferred(incoming)) return;
    const holder = state.current;
    if (!holder || isDeferred(holder)) return;

    if (holder.timer !== null) window.clearTimeout(holder.timer);
    holder.timer = null;
    state.current = null;
    elements.toast.classList.remove("show");
    makeRoom(false);
    elements.undo.hidden = true;
    insertBeforeCourtesy(holder);
  }

  // Retire the visible entry WITHOUT choosing either branch for it. Deliberately
  // not "run the destructive callback now": a caller taking a message off the
  // screen is not the owner declining to undo.
  function dismiss() {
    if (state.current) settle(state.current, CANCEL);
  }

  // Callers opt into this as their `onError`. It is not selected by the module
  // itself -- a presentation primitive that reports its own callback failures
  // ends up composing application copy, and it loses the caller's context for
  // logging and rollback.
  function reportFailure(error) {
    console.error("[toast action failed]", error);
    show({
      message: window.I18n?.t("requestFailed") || "That action did not finish. Try again.",
      duration: 6000,
      noticeKey: "request-failed",
    });
  }

  function alreadyAnnounced(noticeKey) {
    if (state.current?.noticeKey === noticeKey) return true;
    return state.queue.some((queued) => queued.noticeKey === noticeKey);
  }

  function validateConfig(config) {
    if (!config || typeof config !== "object") throw new TypeError("Invalid toast config");
    if (typeof config.message !== "string") throw new TypeError("Invalid toast message");
    if (Object.hasOwn(config, "undoLabel") && typeof config.undoLabel !== "string") {
      throw new TypeError("Invalid toast undo label");
    }
    if (Object.hasOwn(config, "noticeKey") && typeof config.noticeKey !== "string") {
      throw new TypeError("Invalid toast notice key");
    }
    if (
      Object.hasOwn(config, "duration")
      && (typeof config.duration !== "number" || !Number.isFinite(config.duration) || config.duration < 0)
    ) {
      throw new TypeError("Invalid toast duration");
    }
    for (const key of ["onUndo", "onExpire", "onError"]) {
      if (Object.hasOwn(config, key) && typeof config[key] !== "function") {
        throw new TypeError(`Invalid toast ${key} callback`);
      }
    }
  }

  function ensureElements() {
    if (elements.toast) return;

    const toast = document.createElement("div");
    toast.className = "toast";
    toast.setAttribute("role", "status");
    toast.setAttribute("aria-live", "polite");

    const message = document.createElement("span");
    message.className = "msg";

    const undo = document.createElement("button");
    undo.className = "undo";
    undo.type = "button";
    undo.hidden = true;
    undo.addEventListener("click", undoCurrent);

    toast.append(message, undo);
    // A window someone has moved focus into waits for them (WCAG 2.2.1). Focus,
    // not hover: a toast that appears under a resting pointer must still run out.
    toast.addEventListener("focusin", hold);
    toast.addEventListener("focusout", (event) => {
      // After the focus change settles: during focusout the leaving button can
      // still be the active element.
      if (!toast.contains(event.relatedTarget)) queueMicrotask(release);
    });
    document.body.appendChild(toast);

    elements.toast = toast;
    elements.message = message;
    elements.undo = undo;
  }

  // The toast floats over the end of the transcript; while it shows, the
  // transcript gets room below its last message and stays at the end if it was.
  function makeRoom(open) {
    const chat = document.getElementById("chat");
    const atEnd = chat && chat.scrollHeight - chat.scrollTop - chat.clientHeight < 8;
    document.body.classList.toggle("toast-open", open);
    if (open && atEnd) chat.scrollTop = chat.scrollHeight;
  }

  function undoCurrent() {
    if (state.current) settle(state.current, UNDO);
  }

  // One visible slot, but entries wait their turn rather than evicting each
  // other. The timer starts HERE and not at `show`, because a countdown that ran
  // while the entry was still queued would spend an undo window the owner never
  // had the chance to see.
  function drain() {
    if (state.current || state.queue.length === 0) return;

    const entry = state.queue.shift();
    state.current = entry;

    elements.message.textContent = entry.message;
    elements.undo.textContent = entry.undoLabel ?? "";
    elements.undo.hidden = entry.undoLabel === null;
    // Lets a failure look like one, not like any other notice.
    elements.toast.dataset.notice = entry.noticeKey ?? "";
    elements.toast.classList.add("show");
    makeRoom(true);

    entry.remaining = undefined;
    entry.deadline = Date.now() + entry.duration;
    entry.timer = window.setTimeout(() => settle(entry, TIMEOUT), entry.duration);
  }

  // Held, the window stops; released, it resumes with at least 2s left. Only an
  // elapsed window still reaches onExpire.
  function hold() {
    const entry = state.current;
    if (!entry || entry.timer === null) return;
    window.clearTimeout(entry.timer);
    entry.timer = null;
    entry.remaining = Math.max(0, entry.deadline - Date.now());
  }

  function release() {
    const entry = state.current;
    if (!entry || entry.settled || entry.timer !== null || entry.remaining === undefined) return;
    if (elements.toast.contains(document.activeElement)) return;
    const wait = Math.max(entry.remaining, 2000);
    entry.deadline = Date.now() + wait;
    entry.remaining = undefined;
    entry.timer = window.setTimeout(() => settle(entry, TIMEOUT), wait);
  }

  function settle(entry, outcome) {
    if (entry.settled) return;

    // A cancel can name an entry that is still queued, which has no timer and
    // owns nothing on screen: drop it where it stands.
    if (state.current !== entry) {
      const queued = state.queue.indexOf(entry);
      if (queued !== -1) {
        entry.settled = true;
        state.queue.splice(queued, 1);
      }
      return;
    }

    entry.settled = true;
    state.current = null;
    if (entry.timer !== null) window.clearTimeout(entry.timer);
    elements.toast.classList.remove("show");
    makeRoom(false);
    // `.show` only fades the container -- it keeps its box, stays hit-testable to
    // a11y tooling and keeps its children in the tab order. An undo button left
    // behind here is reachable by keyboard and wired to whatever takes the slot
    // next, which is the same wrong-owner bug arriving through the DOM. Retiring
    // an entry has to retire its affordance.
    elements.undo.hidden = true;

    if (outcome === TIMEOUT) safeCall(entry.onExpire, entry);
    if (outcome === UNDO) safeCall(entry.onUndo, entry);

    // A microtask rather than a direct call: `safeCall` may synchronously show
    // another toast, and that entry must reach the queue before the next one is
    // pulled off it.
    queueMicrotask(drain);
  }

  function safeCall(fn, { onError, noticeKey }) {
    if (typeof fn !== "function") return;
    const tracked = noticeKey !== "app-update";
    if (tracked) state.actionsInFlight += 1;
    const done = () => { if (tracked) state.actionsInFlight -= 1; };
    try {
      const result = fn();
      if (result && typeof result.then === "function") {
        void Promise.resolve(result).catch((error) => safeReport(onError, error)).finally(done);
        return;
      }
    } catch (error) {
      safeReport(onError, error);
    }
    done();
  }

  // A handler that throws while reporting a failure would replace the original
  // error with its own and lose both.
  function safeReport(onError, error) {
    if (typeof onError !== "function") {
      console.error("[toast action failed, unreported]", error);
      return;
    }
    try {
      onError(error);
    } catch (reportingError) {
      console.error("[toast onError threw]", reportingError, "while reporting", error);
    }
  }
})();
