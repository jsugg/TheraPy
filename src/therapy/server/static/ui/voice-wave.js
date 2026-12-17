(() => {
  "use strict";

  const BAR_COUNT = 40;
  const LIVE_RAMP_MS = 8000;
  const LIVE_RAMP_CEILING = 0.9;
  const active = { button: null, audio: null, frame: null };
  // The clip last played stays seekable once paused: the waveform is its slider.
  const selected = { button: null, audio: null };
  const live = { button: null, frame: null, startedAt: 0, durationMs: NaN, progress: 0 };
  window.VoiceWave = Object.freeze({
    create, update, setMediaDuration, setPlayback, setLive, endLive, resetProgress,
  });

  function create({ peaks, transcript = "", durationMs } = {}) {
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
    for (const value of normalizePeaks(peaks)) {
      const bar = document.createElement("span");
      bar.className = "wave-bar";
      bar.style.height = `${Math.max(0.18, value / 255) * 100}%`;
      seek.appendChild(bar);
    }
    seek.addEventListener("pointerdown", (event) => seekTo(event, seek));
    seek.addEventListener("keydown", (event) => keyboardSeek(event, seek));

    const duration = document.createElement("span");
    duration.className = "voice-duration";
    updateDuration(duration, durationMs, true);
    row.append(play, seek, duration);
    root.appendChild(row);

    if (transcript) {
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
    return root;
  }

  function update(root, { peaks, durationMs }, sourceChanged) {
    const label = root.querySelector(".voice-duration");
    updateDuration(label, durationMs, sourceChanged);
    if (sourceChanged) paintProgress(root.querySelector(".play-button"), 0);
    if (peaks != null || sourceChanged) {
      const values = normalizePeaks(peaks);
      root.querySelectorAll(".wave-bar").forEach((bar, index) => {
        bar.style.height = `${Math.max(0.18, values[index] / 255) * 100}%`;
      });
    }
  }

  function updateDuration(label, durationMs, sourceChanged) {
    if (Number.isSafeInteger(durationMs) && durationMs >= 0) {
      label.dataset.archivedDuration = "true";
      paintDuration(label, durationMs / 1000);
    } else if (sourceChanged) {
      delete label.dataset.archivedDuration;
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
    stopFrame();
    active.button = button;
    active.audio = audio;
    selected.button = button;
    selected.audio = audio;
    paintButton(button, true);
    frame();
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
    paintProgress(button, live.progress);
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
    if (audio.currentSrc === button.dataset.audioUrl) {
      const duration = audio.duration;
      const progress = Number.isFinite(duration) && duration > 0 ? audio.currentTime / duration : 0;
      paintProgress(button, progress);
    }
    if (!audio.paused && !audio.ended) active.frame = requestAnimationFrame(frame);
  }

  function resetProgress(button) {
    if (!(button instanceof HTMLButtonElement)) return;
    paintProgress(button, 0);
  }

  function paintProgress(button, progress) {
    const root = button.closest(".voice-wave");
    if (!root) return;
    const normalized = Math.min(1, Math.max(0, progress));
    const bars = root.querySelectorAll(".wave-bar");
    bars.forEach((bar, index) => bar.classList.toggle("played", index / bars.length < normalized));
    const seek = root.querySelector(".wave-bars");
    seek?.setAttribute("aria-valuenow", String(normalized > 0 ? Math.max(1, Math.round(normalized * 100)) : 0));
  }

  function paintButton(button, playing) {
    button.dataset.i18nAria = playing ? "pauseAudio" : "playAudio";
    setIcon(button, playing ? "i-pause" : "i-play");
    button.setAttribute("aria-label", window.I18n.t(playing ? "pauseAudio" : "playAudio"));
  }

  function seekTarget(seek) {
    const { button, audio } = active.audio ? active : selected;
    if (
      audio === null || !Number.isFinite(audio.duration) || audio.duration <= 0
      || !button?.isConnected || audio.currentSrc !== button.dataset.audioUrl
      || button.closest(".voice-wave") !== seek.closest(".voice-wave")
    ) return null;
    return { button, audio };
  }

  function seekTo(event, seek) {
    const target = seekTarget(seek);
    if (!target) return;
    const rect = seek.getBoundingClientRect();
    const ratio = Math.min(1, Math.max(0, (event.clientX - rect.left) / rect.width));
    target.audio.currentTime = ratio * target.audio.duration;
    paintProgress(target.button, ratio);
  }

  function keyboardSeek(event, seek) {
    if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) return;
    const target = seekTarget(seek);
    if (!target) return;
    event.preventDefault();
    const { button, audio } = target;
    if (event.key === "Home") audio.currentTime = 0;
    else if (event.key === "End") audio.currentTime = audio.duration;
    else {
      const delta = event.key === "ArrowRight" ? 5 : -5;
      audio.currentTime = Math.min(audio.duration, Math.max(0, audio.currentTime + delta));
    }
    paintProgress(button, audio.currentTime / audio.duration);
    seek.setAttribute("aria-valuenow", String(Math.round(100 * audio.currentTime / audio.duration)));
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
