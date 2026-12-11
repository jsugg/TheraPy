(() => {
  "use strict";

  const enabled = document.querySelector('meta[name="therapy-presentation-receipts"]') !== null;
  const epoch = enabled ? crypto.randomUUID() : null;
  const observed = new WeakSet();
  const presented = new Set();
  const pending = new Map();
  let retryTimer;
  const visible = () => document.visibilityState === "visible"
    && !document.documentElement.classList.contains("therapy-covered");

  function onset(clockUs) {
    if (!epoch || !Number.isFinite(clockUs)) return undefined;
    const onsetMs = clockUs / 1000 - performance.timeOrigin;
    if (onsetMs < 0 || onsetMs > performance.now() + 5) return undefined;
    return { client_session_epoch_id: epoch, onset_mono_ms: onsetMs };
  }

  function present(node, kind) {
    if (!node?.isConnected || !node.classList.contains("assistant")) return false;
    const { sessionId, turnId, ownerGeneration } = node.dataset;
    return presentTurn({ sessionId, answerTurnId: Number(turnId), ownerGeneration }, kind);
  }

  function presentTurn({ sessionId, answerTurnId, ownerGeneration }, kind) {
    if (!epoch || !visible() || !sessionId || !Number.isSafeInteger(answerTurnId) || answerTurnId <= 0) return false;
    const key = JSON.stringify([sessionId, answerTurnId, ownerGeneration, kind]);
    if (presented.has(key)) return true;
    if (!pending.has(key)) {
      pending.set(key, {
        inFlight: false,
        body: JSON.stringify({
          kind, session_id: sessionId, answer_turn_id: answerTurnId,
          client_session_epoch_id: epoch, event_mono_ms: performance.now(),
          ...(ownerGeneration ? { generation: ownerGeneration } : {}),
        }),
      });
    }
    void post(key, pending.get(key));
    return true;
  }

  async function post(key, receipt) {
    if (receipt.inFlight || !visible()) return;
    receipt.inFlight = true;
    try {
      const response = await fetch("/api/presentation-receipts", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        keepalive: true,
        body: receipt.body,
      });
      if (response.ok) {
        pending.delete(key);
        presented.add(key);
        if (presented.size > 4096) presented.delete(presented.values().next().value);
        return;
      }
    } catch {
      // Retry after a network failure using the original observation.
    } finally {
      receipt.inFlight = false;
    }
    retryTimer ??= setTimeout(() => {
      retryTimer = undefined;
      retryPending();
    }, 1000);
  }

  function retryPending() {
    for (const [key, receipt] of pending) void post(key, receipt);
  }

  function textIsShown(node) {
    if (document.querySelector("dialog[open]") || node.closest("[hidden],[inert]")) return false;
    const copy = node.dataset.audioUrl ? node.querySelector("details.voice-transcript[open]") : node;
    if (!copy || getComputedStyle(copy).visibility !== "visible") return false;
    const bounds = copy.getBoundingClientRect();
    const transcript = node.closest("#chat")?.getBoundingClientRect();
    const top = Math.max(0, transcript?.top ?? 0);
    const bottom = Math.min(innerHeight, transcript?.bottom ?? innerHeight);
    return bounds.width > 0 && bounds.height > 0 && bounds.top < bottom
      && bounds.bottom > top && bounds.bottom <= bottom;
  }

  function checkText(node) {
    if (observed.has(node) && node.isConnected && textIsShown(node) && present(node, "text_displayed")) {
      observed.delete(node);
      observer?.unobserve(node);
    }
  }

  const observer = enabled && typeof IntersectionObserver === "function"
    ? new IntersectionObserver((entries) => {
      for (const { target, isIntersecting } of entries) {
        if (!target.isConnected) observer.unobserve(target);
        else if (isIntersecting) checkText(target);
      }
    }) : null;

  function watch(node) {
    if (enabled && node.classList.contains("assistant")) {
      observed.add(node);
      observer?.observe(node);
    }
  }

  if (enabled) {
    const checkAgain = () => {
      retryPending();
      if (visible()) {
        for (const node of document.querySelectorAll("#chat .msg.assistant")) checkText(node);
      }
    };
    document.addEventListener("visibilitychange", checkAgain);
    document.addEventListener("therapy:uncovered", checkAgain);
    document.addEventListener("close", checkAgain, true);
    document.addEventListener("scroll", checkAgain, { capture: true, passive: true });
    window.addEventListener("resize", checkAgain);
    document.addEventListener("toggle", (event) => {
      const node = event.target.closest?.(".msg.assistant");
      if (node) checkText(node);
    }, true);
  }

  function audioCompleted(node, audio) {
    if (!epoch || !audio.ended || audio.muted || audio.volume === 0 || audio.played.length !== 1
        || !Number.isFinite(audio.duration) || audio.played.start(0) > 0
        || audio.played.end(0) + 0.001 < audio.duration) return;
    present(node, "audio_completed");
  }

  function liveAudioCompleted(turn) {
    if (turn.ownerGeneration) presentTurn(turn, "audio_completed");
  }

  window.PresentationReceipts = Object.freeze({ enabled, onset, watch, audioCompleted, liveAudioCompleted });
})();
