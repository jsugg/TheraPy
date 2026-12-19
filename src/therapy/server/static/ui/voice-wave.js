(() => {
  "use strict";

  const BAR_COUNT = 40;
  const LIVE_RAMP_MS = 8000;
  const LIVE_RAMP_CEILING = 0.9;
  const SCRUB_SLOP_PX = 8;
  const active = { button: null, audio: null, frame: null };
  // The clip last played stays seekable once paused: the waveform is its slider.
  const selected = { button: null, audio: null };
  const live = { button: null, frame: null, startedAt: 0, durationMs: NaN, progress: 0 };
  // Visual progress held while a seek is loading or seeking so rAF never flashes back to 0.
  const pending = { button: null, ratio: 0, previousRatio: 0 };
  // Active pointer drag/scrub state across .wave-bars.
  const scrub = {
    seek: null,
    button: null,
    pointerId: null,
    pointerType: "",
    startX: 0,
    startY: 0,
    axisLocked: null,
    ratio: 0,
    previousRatio: 0,
    deferredKeyTarget: null,
    windowBound: false,
  };
  const seekHandlers = new WeakMap();
  const scrubCancelHandlers = new WeakMap();
  const progressByWave = new WeakMap();

  window.VoiceWave = Object.freeze({
    create, update, setMediaDuration, setPlayback, setLive, endLive, resetProgress,
    paintProgress, clearPendingProgress, setPendingProgress, transferPendingProgress,
    isScrubbing, cancelScrubFor,
  });

  function create({ peaks, transcript = "", durationMs, onSeek, onScrubCancel } = {}) {
    const root = document.createElement("div");
    root.className = "voice-wave";

    const row = document.createElement("div");
    row.className = "voice-wave-row";
    const play = document.createElement("button");
    play.type = "button";
    play.className = "play-button";
    play.dataset.i18nAria = "playAudio";
    play.setAttribute("aria-label", window.I18n.t("playAudio"));
    setIcon(play, "i-play");

    const seek = document.createElement("div");
    seek.className = "wave-bars";
    seek.tabIndex = 0;
    seek.setAttribute("role", "slider");
    seek.setAttribute("aria-label", window.I18n.t("seekAudio"));
    seek.dataset.i18nAria = "seekAudio";
    seek.setAttribute("aria-valuemin", "0");
    seek.setAttribute("aria-valuemax", "100");
    seek.setAttribute("aria-valuenow", "0");
    if (typeof onSeek === "function") seekHandlers.set(seek, onSeek);
    if (typeof onScrubCancel === "function") scrubCancelHandlers.set(seek, onScrubCancel);
    for (const value of normalizePeaks(peaks)) {
      const bar = document.createElement("span");
      bar.className = "wave-bar";
      bar.style.height = `${Math.max(0.18, value / 255) * 100}%`;
      seek.appendChild(bar);
    }
    seek.addEventListener("pointerdown", (event) => startScrub(event, seek));
    seek.addEventListener("pointercancel", (event) => cancelScrubEvent(event, seek));
    seek.addEventListener("lostpointercapture", (event) => cancelScrubEvent(event, seek));
    seek.addEventListener("keydown", (event) => keyboardSeek(event, seek));

    const duration = document.createElement("span");
    duration.className = "voice-duration";
    updateDuration(duration, durationMs, true);
    row.append(play, seek, duration);
    root.appendChild(row);

    if (transcript) ensureTranscript(root, transcript);
    return root;
  }

  function ensureTranscript(root, transcript) {
    if (!transcript) return;
    const existing = root.querySelector(":scope > details.voice-transcript");
    if (existing) {
      const paragraph = existing.querySelector("p");
      if (paragraph) paragraph.textContent = transcript;
      return;
    }
    const details = document.createElement("details");
    details.className = "voice-transcript";
    const summary = document.createElement("summary");
    const relabel = () => {
      summary.dataset.i18n = details.open ? "hideTranscript" : "showTranscript";
      summary.textContent = window.I18n.t(summary.dataset.i18n);
    };
    relabel();
    details.addEventListener("toggle", relabel);
    const text = document.createElement("p");
    text.textContent = transcript;
    details.append(summary, text);
    root.appendChild(details);
  }

  function update(root, { peaks, durationMs, transcript } = {}, sourceChanged = false, { preserveProgress = false } = {}) {
    const label = root.querySelector(".voice-duration");
    updateDuration(label, durationMs, sourceChanged && !preserveProgress);
    if (sourceChanged && !preserveProgress) {
      const button = root.querySelector(".play-button");
      if (button) {
        clearPendingProgress(button);
        if (scrub.button === button) cancelScrub();
        paintProgress(button, 0);
      }
    }
    if (peaks != null || (sourceChanged && !preserveProgress)) {
      const values = normalizePeaks(peaks);
      root.querySelectorAll(".wave-bar").forEach((bar, index) => {
        bar.style.height = `${Math.max(0.18, values[index] / 255) * 100}%`;
      });
    }
    if (typeof transcript === "string" && transcript) ensureTranscript(root, transcript);
  }

  function updateDuration(label, durationMs, sourceChanged) {
    if (Number.isSafeInteger(durationMs) && durationMs >= 0) {
      label.dataset.archivedDuration = "true";
      paintDuration(label, durationMs / 1000);
    } else if (sourceChanged) {
      delete label.dataset.archivedDuration;
      delete label.dataset.durationSeconds;
      label.textContent = "–:––";
      label.dataset.i18nTitle = "durationUnknown";
      label.title = window.I18n.t("durationUnknown");
    }
  }

  function setMediaDuration(button, seconds) {
    const label = button.closest(".voice-wave")?.querySelector(".voice-duration");
    if (!label || label.dataset.archivedDuration || !Number.isFinite(seconds) || seconds <= 0) return;
    paintDuration(label, seconds);
  }

  function paintDuration(label, seconds) {
    label.dataset.durationSeconds = String(seconds);
    label.textContent = formatDuration(seconds);
    delete label.dataset.i18nTitle;
    label.removeAttribute("title");
  }

  function normalizePeaks(value) {
    let values = [];
    if (Array.isArray(value)) values = value;
    else if (typeof value === "string" && value) {
      try { values = [...Uint8Array.from(atob(value), (char) => char.charCodeAt(0))]; }
      catch { values = []; }
    }
    const clean = values.map((item) => Math.min(255, Math.max(0, Number(item) || 0)));
    if (!clean.length) return Array(BAR_COUNT).fill(72);
    return Array.from({ length: BAR_COUNT }, (_, index) => {
      const source = Math.min(clean.length - 1, Math.floor(index * clean.length / BAR_COUNT));
      return clean[source];
    });
  }

  function setPlayback(button, audio, playing) {
    if (!(button instanceof HTMLButtonElement)) return;
    if (!playing) {
      paintButton(button, false);
      if (active.button === button) {
        stopFrame();
        active.button = null;
        active.audio = null;
      }
      return;
    }
    if (live.button) endLive(live.button);
    if (active.button && active.button !== button) paintButton(active.button, false);
    if (pending.button && pending.button !== button) {
      clearPendingProgress(pending.button, { restore: true });
    }
    stopFrame();
    active.button = button;
    active.audio = audio;
    selected.button = button;
    selected.audio = audio;
    paintButton(button, true);
    frame();
  }

  function clearPendingProgress(button, { restore = false } = {}) {
    if (!button || pending.button === button) {
      const target = pending.button;
      const previousRatio = pending.previousRatio;
      pending.button = null;
      if (restore && target?.isConnected) {
        paintProgress(target, previousRatio);
        return true;
      }
    }
    return false;
  }

  function setPendingProgress(button, ratio, previousRatio = 0) {
    if (!(button instanceof HTMLButtonElement)) return;
    if (pending.button && pending.button !== button) {
      clearPendingProgress(pending.button, { restore: true });
    }
    const normalized = clampRatio(ratio);
    pending.button = button;
    pending.ratio = normalized;
    pending.previousRatio = clampRatio(previousRatio);
    paintProgress(button, normalized);
  }

  function transferPendingProgress(fromButton, toButton) {
    if (!(fromButton instanceof HTMLButtonElement) || !(toButton instanceof HTMLButtonElement)) {
      return false;
    }
    if (selected.button === fromButton) selected.button = toButton;
    if (active.button === fromButton) active.button = toButton;
    if (pending.button !== fromButton) return false;
    pending.button = toButton;
    paintProgress(toButton, pending.ratio);
    return true;
  }

  // Luna is speaking this bubble over the live downlink: there is no archived
  // audio to read a position from, so progress follows the clock against the
  // known duration, or eases toward a ceiling until the duration arrives.
  function setLive(button, startedAt, durationMs) {
    if (!(button instanceof HTMLButtonElement) || active.button === button) return;
    if (live.button !== button) {
      if (live.button) endLive(live.button);
      live.button = button;
      live.startedAt = startedAt;
      live.progress = 0;
      button.closest(".voice-wave")?.setAttribute("data-live", "true");
      paintButton(button, true);
    }
    live.durationMs = durationMs;
    if (live.frame === null) liveFrame();
  }

  function liveFrame() {
    live.frame = null;
    const { button } = live;
    if (!button) return;
    if (!button.isConnected) {
      live.button = null;
      return;
    }
    const elapsed = Math.max(0, performance.now() - live.startedAt);
    const target = Number.isFinite(live.durationMs) && live.durationMs > 0
      ? elapsed / live.durationMs
      : LIVE_RAMP_CEILING * (1 - Math.exp(-elapsed / LIVE_RAMP_MS));
    live.progress = Math.max(live.progress, Math.min(1, target));
    if (!(scrub.button === button && scrub.axisLocked === "x")) paintProgress(button, live.progress);
    live.frame = requestAnimationFrame(liveFrame);
  }

  function endLive(button, { keepProgress = false } = {}) {
    if (live.button !== button) return;
    if (live.frame !== null) cancelAnimationFrame(live.frame);
    live.frame = null;
    live.button = null;
    button.closest(".voice-wave")?.removeAttribute("data-live");
    if (active.button === button) return;
    if (!keepProgress) paintProgress(button, 0);
    paintButton(button, false);
  }

  function frame() {
    const { button, audio } = active;
    if (!button || !audio) return;
    if (!(scrub.button === button && scrub.axisLocked === "x")) {
      if (pending.button === button) {
        paintProgress(button, pending.ratio);
      } else if (sameMediaUrl(audio.currentSrc, button.dataset.audioUrl)) {
        const duration = audio.duration;
        const progress = Number.isFinite(duration) && duration > 0 ? audio.currentTime / duration : 0;
        paintProgress(button, progress);
      }
    }
    if (!audio.paused && !audio.ended) active.frame = requestAnimationFrame(frame);
  }

  function resetProgress(button) {
    if (!(button instanceof HTMLButtonElement)) return;
    clearPendingProgress(button);
    paintProgress(button, 0);
  }

  function paintProgress(button, progress) {
    const root = button?.closest?.(".voice-wave");
    if (!root) return;
    const normalized = clampRatio(progress);
    progressByWave.set(root, normalized);
    const bars = root.querySelectorAll(".wave-bar");
    bars.forEach((bar, index) => bar.classList.toggle("played", index / bars.length < normalized));
    const seek = root.querySelector(".wave-bars");
    if (!seek) return;
    seek.setAttribute("aria-valuenow", String(normalized > 0 ? Math.max(1, Math.round(normalized * 100)) : 0));
    const durationSeconds = knownDurationSeconds(seek);
    if (Number.isFinite(durationSeconds) && durationSeconds > 0) {
      seek.setAttribute(
        "aria-valuetext",
        `${formatDuration(normalized * durationSeconds)} / ${formatDuration(durationSeconds)}`,
      );
    } else {
      seek.removeAttribute("aria-valuetext");
    }
  }

  function paintButton(button, playing) {
    button.dataset.i18nAria = playing ? "pauseAudio" : "playAudio";
    setIcon(button, playing ? "i-pause" : "i-play");
    button.setAttribute("aria-label", window.I18n.t(playing ? "pauseAudio" : "playAudio"));
  }

  function clampRatio(value) {
    if (!Number.isFinite(value)) return 0;
    return Math.min(1, Math.max(0, value));
  }

  function resolveUrl(url) {
    if (!url) return "";
    try { return new URL(url, document.baseURI).href; }
    catch { return url; }
  }

  function sameMediaUrl(currentSrc, datasetUrl) {
    return Boolean(currentSrc && datasetUrl && currentSrc === resolveUrl(datasetUrl));
  }

  function waveButton(seek) {
    const button = seek.closest(".voice-wave")?.querySelector("button.play-button");
    return button instanceof HTMLButtonElement && button.isConnected ? button : null;
  }

  function knownDurationSeconds(seek) {
    const root = seek.closest(".voice-wave");
    const label = root?.querySelector(".voice-duration");
    const fromLabel = Number(label?.dataset.durationSeconds);
    if (Number.isFinite(fromLabel) && fromLabel > 0) return fromLabel;
    const fromMsg = Number(root?.closest(".msg")?.dataset.audioDurationMs);
    return Number.isFinite(fromMsg) && fromMsg > 0 ? fromMsg / 1000 : NaN;
  }

  function pointerRatio(event, seek) {
    const rect = seek.getBoundingClientRect();
    if (rect.width <= 0) return 0;
    return clampRatio((event.clientX - rect.left) / rect.width);
  }

  function seekTarget(seek) {
    const { button, audio } = active.audio ? active : selected;
    if (
      audio === null || !Number.isFinite(audio.duration) || audio.duration <= 0
      || !button?.isConnected || !sameMediaUrl(audio.currentSrc, button.dataset.audioUrl)
      || button.closest(".voice-wave") !== seek.closest(".voice-wave")
    ) return null;
    return { button, audio };
  }

  function onWindowPointerMove(event) {
    if (scrub.seek) moveScrub(event, scrub.seek);
  }

  function onWindowPointerUp(event) {
    if (scrub.seek) endScrub(event, scrub.seek);
  }

  function onWindowPointerCancel(event) {
    if (scrub.seek) cancelScrubEvent(event, scrub.seek);
  }

  function onDocumentLostPointerCapture(event) {
    // Disconnecting a captured element delivers `lostpointercapture` to `document`.
    if (scrub.seek && scrub.pointerId === event.pointerId) cancelScrub();
  }

  function onWindowTouchMove(event) {
    if (scrub.axisLocked === "x" && event.cancelable) event.preventDefault();
  }

  function bindWindowScrub() {
    if (scrub.windowBound) return;
    scrub.windowBound = true;
    window.addEventListener("pointermove", onWindowPointerMove);
    window.addEventListener("pointerup", onWindowPointerUp);
    window.addEventListener("pointercancel", onWindowPointerCancel);
    window.addEventListener("touchmove", onWindowTouchMove, { passive: false });
    document.addEventListener("lostpointercapture", onDocumentLostPointerCapture);
  }

  function unbindWindowScrub() {
    if (!scrub.windowBound) return;
    scrub.windowBound = false;
    window.removeEventListener("pointermove", onWindowPointerMove);
    window.removeEventListener("pointerup", onWindowPointerUp);
    window.removeEventListener("pointercancel", onWindowPointerCancel);
    window.removeEventListener("touchmove", onWindowTouchMove);
    document.removeEventListener("lostpointercapture", onDocumentLostPointerCapture);
  }

  function clearScrubState() {
    const { seek, pointerId } = scrub;
    scrub.seek = null;
    scrub.button = null;
    scrub.pointerId = null;
    scrub.pointerType = "";
    scrub.startX = 0;
    scrub.startY = 0;
    scrub.axisLocked = null;
    scrub.deferredKeyTarget = null;
    unbindWindowScrub();
    if (seek) {
      seek.removeAttribute("data-scrubbing");
      if (pointerId !== null) {
        try {
          if (typeof seek.hasPointerCapture !== "function" || seek.hasPointerCapture(pointerId)) {
            seek.releasePointerCapture?.(pointerId);
          }
        } catch { /* capture already released */ }
      }
    }
  }

  function isScrubbing(button) {
    if (scrub.pointerId === null || !scrub.button) return false;
    if (!scrub.seek?.isConnected || !scrub.button.isConnected) {
      clearScrubState();
      return false;
    }
    return button ? scrub.button === button : true;
  }

  function cancelScrubFor(button) {
    if (scrub.pointerId === null) return false;
    if (button && scrub.button !== button) return false;
    cancelScrub();
    return true;
  }

  function cancelScrub() {
    const { seek, button, previousRatio, axisLocked } = scrub;
    clearScrubState();
    if (axisLocked === "x" && button?.isConnected) paintProgress(button, previousRatio);
    if (seek && button) scrubCancelHandlers.get(seek)?.(button);
  }

  function activateHorizontalScrub(seek, pointerId) {
    scrub.axisLocked = "x";
    seek.setAttribute("data-scrubbing", "true");
    try {
      seek.setPointerCapture?.(pointerId);
    } catch { /* window listeners remain attached */ }
  }

  function startScrub(event, seek) {
    if (event.pointerType === "mouse" && event.button !== 0) return;
    if (scrub.pointerId !== null && (!scrub.seek?.isConnected || !scrub.button?.isConnected)) {
      cancelScrub();
    }
    if (scrub.pointerId !== null) return;
    const button = waveButton(seek);
    if (!button || !button.dataset.audioUrl) return;
    const rect = seek.getBoundingClientRect();
    if (rect.width <= 0) return;

    const isTouch = event.pointerType === "touch";
    if (!isTouch) event.preventDefault();

    const root = seek.closest(".voice-wave");
    const ratio = pointerRatio(event, seek);
    scrub.seek = seek;
    scrub.button = button;
    scrub.pointerId = event.pointerId;
    scrub.pointerType = event.pointerType || "";
    scrub.startX = Number.isFinite(event.clientX) ? event.clientX : 0;
    scrub.startY = Number.isFinite(event.clientY) ? event.clientY : 0;
    scrub.axisLocked = null;
    scrub.ratio = ratio;
    scrub.previousRatio = progressByWave.get(root) ?? 0;
    scrub.deferredKeyTarget = null;

    bindWindowScrub();
    if (!isTouch) {
      activateHorizontalScrub(seek, event.pointerId);
      paintProgress(button, ratio);
    }
  }

  function moveScrub(event, seek) {
    if (scrub.seek !== seek || scrub.pointerId !== event.pointerId) return;
    if (!seek.isConnected || !scrub.button?.isConnected) {
      cancelScrub();
      return;
    }
    if (scrub.axisLocked === null) {
      const dx = Math.abs((Number.isFinite(event.clientX) ? event.clientX : scrub.startX) - scrub.startX);
      const dy = Math.abs((Number.isFinite(event.clientY) ? event.clientY : scrub.startY) - scrub.startY);
      if (dy >= SCRUB_SLOP_PX && dy > dx) {
        cancelScrub();
        return;
      }
      if (dx < SCRUB_SLOP_PX) return;
      activateHorizontalScrub(seek, event.pointerId);
    }
    if (event.cancelable) event.preventDefault();
    scrub.ratio = pointerRatio(event, seek);
    scrub.deferredKeyTarget = null;
    paintProgress(scrub.button, scrub.ratio);
  }

  function endScrub(event, seek) {
    if (scrub.seek !== seek || scrub.pointerId !== event.pointerId) return;
    if (!seek.isConnected || !scrub.button?.isConnected) {
      cancelScrub();
      return;
    }
    if (scrub.axisLocked === null && scrub.pointerType === "touch" && Number.isFinite(event.clientY)) {
      const dx = Math.abs((Number.isFinite(event.clientX) ? event.clientX : scrub.startX) - scrub.startX);
      const dy = Math.abs(event.clientY - scrub.startY);
      if (dy >= SCRUB_SLOP_PX && dy > dx) {
        cancelScrub();
        return;
      }
    }
    if (scrub.axisLocked === "x" || scrub.pointerType !== "touch") {
      if (event.cancelable) event.preventDefault();
    }
    const button = scrub.button;
    const previousRatio = scrub.previousRatio;
    const deferredKeyTarget = scrub.deferredKeyTarget;
    const ratio = Number.isFinite(event.clientX) ? pointerRatio(event, seek) : scrub.ratio;
    clearScrubState();
    if (!button?.isConnected) return;
    if (deferredKeyTarget) {
      commitSeek(seek, button, { ...deferredKeyTarget, previousRatio });
      return;
    }
    commitSeek(seek, button, { ratio, previousRatio });
  }

  function cancelScrubEvent(event, seek) {
    if (scrub.seek !== seek || scrub.pointerId !== event.pointerId) return;
    cancelScrub();
  }

  function commitSeek(seek, button, target) {
    const ratio = clampRatio(target?.ratio);
    const handler = seekHandlers.get(seek);
    if (typeof handler === "function") {
      if (pending.button !== button) {
        if (pending.button) clearPendingProgress(pending.button, { restore: true });
        pending.previousRatio = Number.isFinite(target?.previousRatio)
          ? clampRatio(target.previousRatio)
          : (progressByWave.get(seek.closest(".voice-wave")) ?? 0);
      }
      pending.button = button;
      pending.ratio = ratio;
      paintProgress(button, ratio);
      handler(button, { ...target, ratio });
      return;
    }
    const direct = seekTarget(seek);
    if (!direct) return;
    const seconds = Number.isFinite(target?.seconds)
      ? Math.min(direct.audio.duration, Math.max(0, target.seconds))
      : ratio * direct.audio.duration;
    direct.audio.currentTime = seconds;
    paintProgress(direct.button, seconds / direct.audio.duration);
  }

  function keyboardSeek(event, seek) {
    if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) return;
    const button = waveButton(seek);
    if (!button || !button.dataset.audioUrl) return;
    const handler = seekHandlers.get(seek);
    const target = seekTarget(seek);
    if (!target && typeof handler !== "function") return;
    event.preventDefault();
    const deferForScrub = isScrubbing(button);
    const apply = (nextTarget) => {
      if (deferForScrub) {
        scrub.deferredKeyTarget = nextTarget;
        if (scrub.axisLocked === "x") paintProgress(button, clampRatio(nextTarget?.ratio));
        return;
      }
      commitSeek(seek, button, nextTarget);
    };

    if (target) {
      const { audio } = target;
      let seconds;
      if (event.key === "Home") seconds = 0;
      else if (event.key === "End") seconds = audio.duration;
      else {
        const delta = event.key === "ArrowRight" ? 5 : -5;
        const baseSeconds = deferForScrub && Number.isFinite(scrub.deferredKeyTarget?.seconds)
          ? scrub.deferredKeyTarget.seconds
          : audio.currentTime;
        seconds = Math.min(audio.duration, Math.max(0, baseSeconds + delta));
      }
      apply({ ratio: seconds / audio.duration, seconds });
      return;
    }

    const durationSeconds = knownDurationSeconds(seek);
    if (event.key === "Home") {
      apply({ ratio: 0, seconds: 0 });
    } else if (event.key === "End") {
      apply({ ratio: 1 });
    } else {
      const root = seek.closest(".voice-wave");
      const currentRatio = deferForScrub && Number.isFinite(scrub.deferredKeyTarget?.ratio)
        ? scrub.deferredKeyTarget.ratio
        : (progressByWave.get(root) ?? 0);
      const delta = event.key === "ArrowRight" ? 5 : -5;
      if (Number.isFinite(durationSeconds) && durationSeconds > 0) {
        const seconds = Math.min(durationSeconds, Math.max(0, currentRatio * durationSeconds + delta));
        apply({ ratio: seconds / durationSeconds, seconds });
      } else {
        const seconds = Math.max(0, delta);
        const ratio = clampRatio(currentRatio + (event.key === "ArrowRight" ? 0.1 : -0.1));
        apply({ ratio, seconds });
      }
    }
  }

  function formatDuration(value) {
    const seconds = Math.round(value);
    return `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")}`;
  }

  function setIcon(button, id) {
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.classList.add("icon");
    svg.setAttribute("aria-hidden", "true");
    const use = document.createElementNS("http://www.w3.org/2000/svg", "use");
    use.setAttribute("href", `#${id}`);
    svg.appendChild(use);
    button.replaceChildren(svg);
  }

  function stopFrame() {
    if (active.frame !== null) cancelAnimationFrame(active.frame);
    active.frame = null;
  }
})();
