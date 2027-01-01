/*
Companion ids: #avatar, #presence, #presence-label, #presence-dot,
#avatar-name, #avatar-tagline, #avatar-pick, #mic.
*/
(() => {
  "use strict";

  // The end of one reply's speech can be told after the next reply was named.
  const NEXT_REPLY_NAMED_MS = 1000;
  const DEFAULT_MANIFEST = Object.freeze({
    id: "luna",
    name: "Luna",
    tagline: "Steady, curious, unhurried",
    light: { accent: "#3E625C", accentSoft: "#D6E6E4" },
    dark: { accent: "#7FB8AE", accentSoft: "#3E625C" },
  });

  const PRESENCE_LABEL_KEYS = Object.freeze({
    offline: "presenceReady",
    connecting: "presenceConnecting",
    reconnecting: "presenceReconnecting",
    listening: "presenceListening",
    capturing: "presenceHearing",
    thinking: "presenceThinking",
    speaking: "presenceSpeaking",
    "mic-off": "presenceMicOff",
  });

  // What each transport state looks like. `connected` is absent on purpose:
  // there the conversation decides, which is the only case where anything below
  // the transport gets a say.
  const TRANSPORT_PRESENCE = Object.freeze({
    idle: "offline",
    offline: "offline",
    failed: "offline",
    connecting: "connecting",
    degraded: "reconnecting",
  });

  const SAFE_ID = /^[a-z0-9_-]{1,64}$/i;

  // Until this long after it starts, a microphone is starting, not failing.
  const MICROPHONE_START_MS = 2000;
  // Once told, a problem stays long enough to be read.
  const MICROPHONE_NOTICE_MS = 2000;
  // A reopening that takes longer gives its button back.
  const MICROPHONE_REOPEN_MS = 6000;

  // How long a companion's own description may take to arrive before I carry on
  // without it. Nothing here is worth blocking on: every one of these files has
  // a working stand-in, and the picker waits for this list, so a request that
  // hangs rather than fails would leave the button doing nothing at all.
  const AVATAR_ASSET_TIMEOUT_MS = 5000;

  // Resolve retired ids in saved preferences and conversation history.
  const AVATAR_ALIASES = Object.freeze({ rowan: "nico", alder: "nico" });
  const SEASONAL_PORTRAITS_KEY = "seasonalPortraits";
  const COMPANION_ANIMAL_KEY = "companionAnimal"; // index.html reads it too
  // Any other pack keeps its own pictures.
  const PACKS_WITH_DOGS = Object.freeze(["luna", "nico"]);
  const root = document.documentElement;
  const callbacks = {
    onHoldStart: null,
    onHoldEnd: null,
    onMicMode: null,
  };

  let birthdayWeek = []; // [start, end) in ms, from the server
  const state = {
    initPromise: null,
    index: { default: DEFAULT_MANIFEST.id, avatars: [DEFAULT_MANIFEST.id] },
    avatarOptions: [],
    pickerBuild: null, // the list being gathered, so the picker can wait for it
    manifest: DEFAULT_MANIFEST,
    avatarId: DEFAULT_MANIFEST.id,
    selectSequence: 0,
    shownPersona: null,
    avatarSm: portraitUrl(DEFAULT_MANIFEST.id, "small"),
    presence: "offline",
    liveRestart: null,
    serverDriven: false, // the pipeline has pushed authoritative presence
    serverPresence: null, // last state it pushed (re-applied after a local mute)
    micOff: false, // local mic mute — client-owned, wins over server presence
    micMode: "push",
    focusReturn: null, // element to restore focus to when focus mode closes
    dismissedFocusReflections: new Set(),
    schemeQuery: null,
    playbackElement: null,
    get playbackAudio() { return this.playbackSelection?.buffered || this.playbackElement; },
    playbackSelection: null,
    activePlayButton: null,
    conversationSwitching: false,
    switchTargetSessionId: null,
    clearPendingSeekListeners: null,
    observingMessagesDepth: 0,
    pendingReboundEnd: null,
    speaking: false, // the reply is being spoken live over the downlink
    speechStartedAt: 0,
    speechBound: false, // a bubble already took this stretch of speech
    liveMsg: null, // the assistant bubble following the live speech
    pausedLiveMsg: null, // the one that goes on when the speech does: still being written, or just named
    liveStartedAt: 0,
    liveDismissed: false, // the owner tapped it; stays off until the speech ends
    silencedStretch: null, // when the speech the owner silenced began
    transport: window.Transport?.state || "idle",
    transportCause: window.Transport?.cause || null,
    conversation: "listening", // what the conversation infers, under the transport
    turn: window.Turn?.state || "idle",
    turnReason: null,
    microphoneNotice: null,
    microphoneMissing: false,
    microphoneStartedAt: -Infinity,
    microphoneShown: null, // the problem the card above the mic is telling
    microphoneShownAt: 0,
    microphoneRetry: null, // the reopening the owner asked for from that card
    micLevel: 0,
    thinkingTimer: null,
    thinkingRotations: 0,
  };

  const api = {
    init,
    setPresence,
    setServerPresence,
    setMicLevel,
    showFocusReflection,
    clearFocusReflection,
    setMicrophoneNotice(key, previous = state.microphoneNotice, { missing = false } = {}) {
      if (state.microphoneNotice !== previous) return;
      if (key === "no-audio" && (state.turn !== "failed" || state.turnReason !== "not_recorded")) return;
      if (key === "starting" && state.microphoneNotice !== key) state.microphoneStartedAt = performance.now();
      state.microphoneNotice = key;
      state.microphoneMissing = missing;
      if (key === "not-ready") window.setTimeout(renderMicrophoneState, MICROPHONE_START_MS);
      renderMicrophoneState();
    },
    avatarId: () => state.avatarId,
    pickedPersona,
    showConversationPersona,
    avatarSmUrl: () => state.avatarSm,
    isHolidayWindow,
    seasonalPortraitsEnabled,
    setSeasonalPortraits,
    companionAnimal,
    setCompanionAnimal,
    // The current companion as a cat or as a dog, for the sheet that chooses between the two.
    animalPortrait: (animal) => avatarUrl(state.avatarId,
      `portrait-sm${animal === "dogs" && PACKS_WITH_DOGS.includes(state.avatarId) ? "-dog" : ""}.webp`),
    setBirthdayWeek(week) {
      birthdayWeek = week;
      refreshSeasonalPortraits();
    },
    displayName: () => state.manifest.name,
    selectAvatar,
    decorateAssistant,
    attachLiveSpeaking,
    hasActiveLiveSpeaking,
    cancelLiveSpeaking,
    addPlayButton,
    playMessage,
    primePlaybackAudio,
    resumePlayback,
    stopPlayback,
    releasePlayback,
    isPlayingArchived: () => Boolean(
      state.playbackAudio && !state.playbackAudio.paused && !state.playbackAudio.ended && !state.playbackAudio.error
    ),
    isPlayingArchivedAudibly: (msgEl = null) => {
      const audio = state.playbackAudio;
      if (state.playbackSelection?.buffered && (!audio.source || audio.context.state !== "running")) return false;
      if (!audio || audio.paused || audio.ended || audio.error || audio.muted || audio.volume <= 0) {
        return false;
      }
      if (msgEl?.dataset?.audioUrl) {
        try {
          const expected = new URL(msgEl.dataset.audioUrl, document.baseURI).href;
          if (audio.currentSrc !== expected && audio.src !== expected) return false;
        } catch {
          return false;
        }
      }
      return true;
    },
    currentPlaybackTurn: () => {
      const msg = state.playbackSelection?.button?.closest?.(".msg");
      if (!msg?.dataset?.turnId) return null;
      return {
        sessionId: state.playbackSelection.sessionId || msg.dataset.sessionId || null,
        turnId: msg.dataset.turnId,
      };
    },
    // Until `started` settles, the live player's start is no reply: it must not stop the message
    // the same touch plays.
    liveRepliesRestarting(started) {
      state.liveRestart = started;
      const settle = () => { if (state.liveRestart === started) state.liveRestart = null; };
      started?.then(settle, settle);
    },
    setConversationSwitching(switching, { targetSessionId = null } = {}) {
      state.conversationSwitching = Boolean(switching);
      state.switchTargetSessionId = state.conversationSwitching && typeof targetSessionId === "string"
        ? targetSessionId
        : null;
    },
    // WebRTC fires play even for a silent standby peer. Explicit server presence still wins.
    isPlaying: ({ silentPeer = false } = {}) => ((!silentPeer || state.serverDriven) && liveSpeakingNow())
      || Boolean(state.liveMsg?.isConnected)
      || Boolean(state.playbackAudio && !state.playbackAudio.paused && !state.playbackAudio.ended && !state.playbackAudio.error),
  };

  defineCallback("onHoldStart");
  defineCallback("onHoldEnd");
  defineCallback("onMicMode");
  defineCallback("onReplySilenced");
  window.Companion = api;
  replaceStaticCats();

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", () => { init(); }, { once: true });
  } else {
    queueMicrotask(() => { init(); });
  }

  function defineCallback(name) {
    Object.defineProperty(api, name, {
      configurable: true,
      enumerable: true,
      get() {
        if (name === "onMicMode" && callbacks.onMicMode) {
          const fn = callbacks.onMicMode;
          return (mode, userChanged) => {
            state.micMode = mode === "open" ? "open" : "push";
            if (state.micMode === "push" && closeFocusOverlay()) restoreFocusAfterExit();
            return fn(mode, userChanged);
          };
        }
        return callbacks[name];
      },
      set(fn) {
        callbacks[name] = typeof fn === "function" ? fn : null;
        if (name === "onMicMode" && callbacks[name]) {
          queueMicrotask(() => safeCall(callbacks[name], state.micMode));
        }
      },
    });
  }

  function init() {
    if (state.initPromise) return state.initPromise;
    if (!window.TherapyAccountGate) document.querySelector(".launch")?.removeAttribute("data-launch");

    setPresence("offline");
    setupSchemeListener();
    setupPickerShell();
    setupMicMode();
    setupTransport();
    setupMicrophoneNotice();
    setupMessageObservers();
    setupAudioPresence();
    setupSessionPlaybackListeners();
    setupFocusMode();
    document.addEventListener("visibilitychange", refreshSeasonalPortraits);
    window.addEventListener("pageshow", refreshSeasonalPortraits);

    state.initPromise = (async () => {
      const [index] = await Promise.all([loadAvatarIndex(), window.TherapyAccountGate?.accountReady]);
      state.index = index;
      const stored = safeAvatarId(storageGet(avatarPreferenceKey()));
      const chosen = stored && index.avatars.includes(stored) ? stored : index.default;
      await selectAvatar(chosen, { persist: Boolean(stored) });
      await buildAvatarPicker();
      await updateSharedMemoryCopy();
      decorateExistingMessages();
      setPresence("offline");
    })().catch(() => {
      applyManifest(DEFAULT_MANIFEST);
      buildAvatarPicker();
      decorateExistingMessages();
      setPresence("offline");
    });

    return state.initPromise;
  }

  async function loadAvatarIndex() {
    try {
      const raw = await fetchJson("/avatars/index.json");
      const defaultId = safeAvatarId(raw.default) || DEFAULT_MANIFEST.id;
      const avatars = Array.isArray(raw.avatars)
        ? raw.avatars.map(safeAvatarId).filter(Boolean)
        : [];
      const unique = [...new Set([defaultId, ...avatars])];
      return { default: defaultId, avatars: unique.length ? unique : [DEFAULT_MANIFEST.id] };
    } catch {
      return { default: DEFAULT_MANIFEST.id, avatars: [DEFAULT_MANIFEST.id] };
    }
  }

  async function selectAvatar(id, options = {}) {
    const sequence = ++state.selectSequence;
    const wanted = safeAvatarId(id) || state.index.default || DEFAULT_MANIFEST.id;
    const preferenceKey = options.persist ? avatarPreferenceKey() : null;
    // Recorded before the load, so a header following the pick meanwhile follows this one.
    if (preferenceKey) storageSet(preferenceKey, wanted);
    let manifest = await loadManifest(wanted);
    if (!manifest && wanted !== state.index.default) {
      manifest = await loadManifest(state.index.default);
    }
    if (sequence !== state.selectSequence) return;
    applyManifest(manifest || DEFAULT_MANIFEST);
    if (preferenceKey) storageSet(preferenceKey, state.avatarId);
  }

  async function loadManifest(id) {
    const safeId = safeAvatarId(id);
    if (!safeId) return null;
    try {
      return normalizeManifest(await fetchJson(`/avatars/${safeId}/manifest.json`), safeId);
    } catch {
      if (safeId === DEFAULT_MANIFEST.id) return DEFAULT_MANIFEST;
      return null;
    }
  }

  function applyManifest(manifest) {
    state.manifest = normalizeManifest(manifest, DEFAULT_MANIFEST.id);
    state.avatarId = state.manifest.id;
    state.avatarSm = portraitUrl(state.avatarId, "small");
    // The token layer keys its accent ramp off this attribute, so the persona
    // owns its colour in exactly one place (ui/tokens.css) instead of every
    // component re-deriving it.
    root.dataset.persona = state.avatarId;
    applyPalette();
    updatePortrait();
    updateCompanionText();
    refreshDecorations();
  }

  function normalizeManifest(raw, fallbackId) {
    const obj = isObject(raw) ? raw : {};
    const id = safeAvatarId(obj.id) || safeAvatarId(fallbackId) || DEFAULT_MANIFEST.id;
    return {
      id,
      name: nonEmptyString(obj.name) || titleFromId(id),
      tagline: nonEmptyString(obj.tagline) || DEFAULT_MANIFEST.tagline,
      light: normalizePalette(obj.light, DEFAULT_MANIFEST.light),
      dark: normalizePalette(obj.dark, DEFAULT_MANIFEST.dark),
    };
  }

  function normalizePalette(raw, fallback) {
    const obj = isObject(raw) ? raw : {};
    return {
      accent: cssColor(obj.accent) || fallback.accent,
      accentSoft: cssColor(obj.accentSoft) || fallback.accentSoft,
    };
  }

  function applyPalette() {
    root.style.removeProperty("--accent");
    root.style.removeProperty("--accent-soft");
  }

  function isHolidayWindow(now = new Date()) {
    return now.getMonth() === 11 && now.getDate() >= 19 && now.getDate() <= 26;
  }

  function seasonalPortraitsEnabled() {
    return storageGet(SEASONAL_PORTRAITS_KEY) !== "off";
  }

  function holidayPortraitsActive() {
    return isHolidayWindow() && seasonalPortraitsEnabled();
  }

  function companionAnimal() {
    return storageGet(COMPANION_ANIMAL_KEY) === "dogs" ? "dogs" : "cats";
  }

  function birthdayPortraitsActive() {
    const [start, end] = birthdayWeek;
    return Date.now() >= start && Date.now() < end;
  }

  // The one place that decides which picture is worn: a birthday wins over the holidays.
  function occasion() {
    if (birthdayPortraitsActive()) return "-birthday";
    return holidayPortraitsActive() ? "-holiday" : "";
  }

  function standardPortraitUrl(id, variant) {
    return portraitUrl(id, variant, "");
  }

  function portraitUrl(id, variant, worn = occasion()) {
    const size = variant === "small" ? "-sm" : "";
    const animal = companionAnimal() === "dogs" && PACKS_WITH_DOGS.includes(id) ? "-dog" : "";
    return avatarUrl(id, `portrait${size}${animal}${worn}.webp`);
  }

  function setSeasonalPortraits(enabled) {
    storageSet(SEASONAL_PORTRAITS_KEY, enabled ? "on" : "off");
    refreshSeasonalPortraits();
  }

  function setCompanionAnimal(animal) {
    storageSet(COMPANION_ANIMAL_KEY, animal);
    refreshSeasonalPortraits();
  }

  // index.html comes with cats, hidden from someone who chose dogs. An image shows its
  // old picture until the new one has loaded, so the cats go before the dogs are asked for.
  function replaceStaticCats() {
    if (!root.dataset.awaitingDogs) return;
    for (const id of ["avatar", "avatar-chip", "focus-avatar"]) {
      byId(id)?.removeAttribute("srcset");
      byId(id)?.removeAttribute("src");
    }
    queueMicrotask(() => {
      updatePortrait();
      delete root.dataset.awaitingDogs;
    });
  }

  function refreshSeasonalPortraits() {
    const small = portraitUrl(state.avatarId, "small");
    if (small === state.avatarSm) return;
    state.avatarSm = small;
    updatePortrait();
    refreshDecorations();
  }

  function setImageWithFallback(img, src, fallbackSrc) {
    delete img.dataset.holidayFallback;
    if (fallbackSrc && fallbackSrc !== src) {
      img.onerror = () => {
        if (img.dataset.holidayFallback) return;
        img.dataset.holidayFallback = "true";
        img.src = fallbackSrc;
      };
    } else {
      img.onerror = null;
    }
    if (img.getAttribute("src") !== src) img.src = src;
  }

  function updatePortrait() {
    const img = byId("avatar");
    if (!img) return;
    const large = portraitUrl(state.avatarId, "large");
    const small = state.avatarSm;
    const standardLarge = standardPortraitUrl(state.avatarId, "large");
    const standardSmall = standardPortraitUrl(state.avatarId, "small");
    img.hidden = false;
    img.alt = (window.I18n?.t("companionPortrait") || "{persona} companion portrait")
      .replace("{persona}", state.manifest.name);
    img.sizes = "(max-width: 520px) 56vw, 220px";
    delete img.dataset.standardFallback;
    delete img.dataset.smallFallback;
    img.onerror = () => {
      if (large !== standardLarge && !img.dataset.standardFallback) {
        img.dataset.standardFallback = "true";
        img.srcset = `${standardSmall} 96w, ${standardLarge} 512w`;
        img.src = standardLarge;
        return;
      }
      if (!img.dataset.smallFallback) {
        img.dataset.smallFallback = "true";
        img.removeAttribute("srcset");
        img.src = standardSmall;
        return;
      }
      img.hidden = true;
    };
    img.srcset = `${small} 96w, ${large} 512w`;
    img.src = large;
    const chip = byId("avatar-chip");
    if (chip) setImageWithFallback(chip, small, standardSmall);
    updateFocusPortrait();
  }

  function presenceLabelKey(presence) {
    if (presence === "connecting" && window.Transport?.slow) return "stillConnecting";
    if (state.avatarId === "nico") {
      if (presence === "offline") return "presenceReadyNico";
      if (presence === "listening") return "presenceListeningNico";
    }
    return PRESENCE_LABEL_KEYS[presence] || PRESENCE_LABEL_KEYS.offline;
  }

  function updateCompanionText() {
    setText("avatar-name", state.manifest.name);
    setText("avatar-tagline", window.I18n?.t(state.avatarId === "nico" ? "nicoStyle" : "lunaStyle") || state.manifest.tagline);
    const pickerButton = byId("avatar-pick");
    if (pickerButton) {
      const label = window.I18n?.t("chooseCompanion") || "Switch companion";
      pickerButton.setAttribute("aria-label", label);
      pickerButton.title = label;
    }
    updatePresenceLabel(state.presence);
    mirrorFocusPresence(state.presence);
    renderTransport(); // the offline copy names the persona
  }

  // Presence records what the *conversation* is doing. What the connection is
  // doing belongs to the transport, and the transport wins — there is nothing
  // for the companion to be listening to when nothing can reach it.
  function setPresence(next) {
    const presence = normalizePresence(next);
    if (presence === "offline") {
      // The floor. It also releases the server latch, so the next connection
      // can be inferred again if its pipeline stays quiet.
      state.serverDriven = false;
      state.serverPresence = null;
      state.micOff = false;
      state.conversation = "listening";
    } else if (presence === "mic-off") {
      state.micOff = true;
    } else {
      state.micOff = false;
      state.conversation = presence;
    }
    render();
  }

  function setServerPresence(next) {
    if (!Object.hasOwn(PRESENCE_LABEL_KEYS, next)) return;
    state.serverDriven = true;
    state.serverPresence = next;
    render();
  }

  function normalizePresence(next) {
    return Object.hasOwn(PRESENCE_LABEL_KEYS, next) ? next : "offline";
  }

  /* One answer, in one place, from facts nobody has to read off the screen. */
  function resolvePresence() {
    const fromTransport = TRANSPORT_PRESENCE[state.transport];
    if (fromTransport) return fromTransport;
    // A local mute wins over the server: it can only see that no audio is
    // arriving, not that we stopped sending it.
    if (state.micOff) return "mic-off";
    if (state.serverDriven && state.serverPresence) return state.serverPresence;
    // Before the server's first word on it, "speaking" is a guess from a sound element that plays silence too.
    return state.conversation === "speaking" ? "listening" : state.conversation;
  }

  function render() {
    applyPresence(resolvePresence());
    renderTransport();
    renderMicrophoneState();
  }

  function applyPresence(next) {
    const presence = normalizePresence(next);
    state.presence = presence;
    if (presence === "thinking" || presence === "offline") releaseLiveReply();
    syncLiveSpeaking();

    updatePresenceLabel(presence);

    const pill = byId("presence");
    if (pill) pill.dataset.presence = presence;

    const frame = byId("avatar-frame") || byId("avatar")?.parentElement;
    if (frame) {
      frame.dataset.presence = presence;
      frame.classList.toggle("is-pulsing", presence === "listening" || presence === "speaking");
    }
    const compactFrame = byId("avatar-chip-frame");
    if (compactFrame) compactFrame.dataset.presence = presence;
    mirrorFocusPresence(presence);
  }

  function updatePresenceLabel(presence) {
    if (state.thinkingTimer !== null) window.clearInterval(state.thinkingTimer);
    state.thinkingTimer = null;
    state.thinkingRotations = 0;
    const label = byId("presence-label");
    if (!label) return;
    const key = presenceLabelKey(presence);
    label.dataset.i18n = key;
    const base = window.I18n?.t(key) || presence;
    label.textContent = base;
    if (presence !== "thinking") return;
    const alternateKey = state.avatarId === "nico" ? "thinkingNico" : "thinkingLuna";
    state.thinkingTimer = window.setInterval(() => {
      state.thinkingRotations += 1;
      label.textContent = state.thinkingRotations % 2
        ? window.I18n?.t(alternateKey) || base
        : base;
      if (state.thinkingRotations >= 2) {
        window.clearInterval(state.thinkingTimer);
        state.thinkingTimer = null;
      }
    }, 1600);
  }

  function setMicLevel(level) {
    const normalized = Number.isFinite(level) ? Math.min(1, Math.max(0, level)) : 0;
    for (const id of ["avatar-frame", "avatar-chip-frame", "focus-avatar-frame"]) {
      byId(id)?.style.setProperty("--mic-level", normalized.toFixed(3));
    }
    // A level that moves is a microphone being heard; a dead one leaves it still.
    const heard = normalized > 0 && normalized !== state.micLevel;
    state.micLevel = normalized;
    if (heard && state.microphoneNotice === "not-ready" && (!state.microphoneShown
      || performance.now() >= state.microphoneShownAt + MICROPHONE_NOTICE_MS)) {
      api.setMicrophoneNotice(null);
    }
  }

  // What each way of failing says, and what it offers. The remedies genuinely
  // differ: a denied permission lives in browser chrome this app cannot open, a
  // device another app is holding is free the moment it lets go, and a network
  // that blocks calls has blocked nothing else. One sentence for all of them
  // sends most of these owners to fix something that is not broken.
  const OUTAGES = Object.freeze({
    device_offline: { copy: "offlineBanner", actions: [] },
    server_unreachable: {
      copy: "outageServerUnreachable", actions: ["transport-retry"],
    },
    microphone_denied: {
      copy: "outageMicrophoneDenied", actions: ["transport-permission-help"],
    },
    microphone_unavailable: {
      copy: "outageMicrophoneUnavailable", actions: ["transport-retry"],
    },
    calls_blocked: {
      copy: "outageCallsBlocked", actions: ["transport-text-only"],
    },
  });

  const OUTAGE_ACTIONS = Object.freeze([
    "transport-retry",
    "transport-permission-help",
    "transport-text-only",
  ]);

  // A connection that failed for no nameable reason is still a failure to
  // announce, and trying again is still the thing to offer.
  const UNNAMED_OUTAGE = Object.freeze({
    copy: "connectionLost", actions: ["transport-retry"],
  });

  /* Announcing an outage and withdrawing the announcement are one decision,
   * made here, from one input. They used to be two call sites in two files. */
  function renderTransport() {
    const failed = state.transport === "failed";
    const transportFailed = failed || state.transport === "offline";
    const cause = state.transportCause;
    const outage = transportFailed ? OUTAGES[cause] || UNNAMED_OUTAGE : null;
    const banner = byId("network-banner");
    if (banner) {
      banner.hidden = !outage;
      if (outage && cause) {
        banner.dataset.cause = cause;
      } else {
        delete banner.dataset.cause;
      }
      const copy = byId("network-banner-text") || banner;
      copy.textContent = outage ? bannerCopy(outage.copy) : "";
    }
    // The way out, offered where the failure is explained. A disabled halo says
    // neither what happened nor what to do.
    for (const id of OUTAGE_ACTIONS) {
      const action = byId(id);
      if (action) action.hidden = !outage?.actions.includes(id);
    }
    const halo = byId("mic");
    // Still being repaired, the microphone still takes what is said: it is kept and sent.
    if (halo) halo.disabled = transportFailed && !(failed && window.Transport?.facts.recovering);
  }

  // What happened to the microphone, and the button that goes with it.
  const MICROPHONE_PROBLEMS = Object.freeze({
    "not-ready": ["microphoneNotReady", "microphoneNotRecorded"],
    "no-audio": ["microphoneNoAudio"],
    microphone_unavailable: [OUTAGES.microphone_unavailable.copy],
    microphone_denied: [OUTAGES.microphone_denied.copy],
  });
  const MICROPHONE_ACTIONS = Object.freeze({ "no-audio": "sayItAgain", microphone_denied: "whereToAllow" });

  function renderMicrophoneState() {
    renderMicrophoneNotice();
    renderTurn();
    mirrorFocusPresence(state.presence);
  }

  function microphoneStarting() {
    return state.microphoneNotice === "starting" || (state.microphoneNotice === "not-ready"
      && performance.now() < state.microphoneStartedAt + MICROPHONE_START_MS);
  }

  function microphoneProblem() {
    if (state.transport === "failed" || state.transport === "offline") return null;
    if (microphoneStarting()) return state.microphoneRetry?.problem ?? null;
    return state.microphoneNotice;
  }

  function renderMicrophoneNotice() {
    const notice = byId("microphone-notice");
    const text = byId("microphone-notice-text");
    const retry = byId("microphone-retry");
    if (!notice || !text || !retry) return;
    const problem = microphoneProblem();
    if (!problem && document.activeElement === retry) byId(isFocusOpen() ? "focus-exit" : "mic")?.focus();
    notice.classList.toggle("sr-only", !problem);
    // A press on the mic is the retry of one that was not ready; a permission is given elsewhere.
    retry.hidden = !problem || problem === "not-ready";
    const busy = Boolean(state.microphoneRetry?.busy);
    retry.setAttribute("aria-busy", String(busy));
    retry.dataset.i18n = busy ? "microphoneStarting" : MICROPHONE_ACTIONS[problem] || "tryAgainNow";
    retry.textContent = bannerCopy(retry.dataset.i18n);
    // Rewriting the text would announce it again.
    if (problem === state.microphoneShown) return;
    state.microphoneShown = problem;
    state.microphoneShownAt = performance.now();
    if (problem) notice.dataset.cause = problem;
    else delete notice.dataset.cause;
    const lines = problem === "microphone_unavailable" && state.microphoneMissing
      ? ["microphoneMissing"] : MICROPHONE_PROBLEMS[problem] || [];
    text.replaceChildren(...lines.map((key, index) => {
      const line = document.createElement(index ? "span" : "strong");
      line.dataset.i18n = key;
      line.textContent = bannerCopy(key);
      return line;
    }));
    if (problem && isFocusOpen()) byId("focus-mode").scrollTop = byId("focus-mode").scrollHeight;
  }

  function setupMicrophoneNotice() {
    byId("microphone-retry")?.addEventListener("click", () => { void retryMicrophone(); });
    const notice = byId("microphone-notice");
    if (!notice || typeof ResizeObserver !== "function") return;
    new ResizeObserver(() => {
      const height = notice.classList.contains("sr-only") ? 0 : notice.offsetHeight;
      root.style.setProperty("--microphone-notice-height", `${height}px`);
    }).observe(notice);
  }

  async function retryMicrophone() {
    const problem = state.microphoneShown;
    if (!problem || state.microphoneRetry?.busy) return;
    if (problem === "microphone_denied") return byId("transport-permission-help")?.click();
    const attempt = state.microphoneRetry = { problem, busy: true };
    const late = window.setTimeout(() => {
      attempt.busy = false;
      renderMicrophoneState();
    }, MICROPHONE_REOPEN_MS);
    let reopened = false;
    try {
      const reopening = reopenMicrophone(problem);
      renderMicrophoneState();
      reopened = await reopening !== false;
    } catch (error) {
      console.warn("[microphone retry failed]", error);
    }
    window.clearTimeout(late);
    if (state.microphoneRetry !== attempt) return;
    state.microphoneRetry = null;
    if (reopened) {
      api.setMicrophoneNotice(null, problem);
    } else {
      if (state.microphoneNotice === "starting") state.microphoneNotice = problem;
      state.microphoneShown = null; // it failed again, which is news
    }
    renderMicrophoneState();
  }

  function reopenMicrophone(problem) {
    if (typeof window.restartMicrophone === "function") return window.restartMicrophone();
    // The microphone is open but the call refused it: hands-free takes it up again.
    if (problem === "microphone_unavailable" && typeof micTrack !== "undefined"
      && micTrack?.readyState === "live") return byId("hands-free")?.click();
    return window.startVoiceInput?.();
  }

  // A turn that failed is told by its own message, once the app has done what it can for it.
  function renderTurn() {
    const status = byId("turn-status");
    if (status) {
      status.textContent = microphoneStarting() && !state.microphoneRetry ? bannerCopy("microphoneStarting") : "";
    }
  }

  function bannerCopy(key) {
    const copy = window.I18n?.t(key) || key;
    return copy.replace("{persona}", state.manifest.name);
  }

  // ---- Fullscreen focus mode (phase C) ---------------------------------
  // Fullscreen focus mode is hands-free mode: opened exclusively via the
  // #hands-free button and closed via #focus-exit or Escape (which turns
  // hands-free off and returns to the chat view with exchanged bubbles, or the
  // centered home portrait when #chat is still empty). It is a separate
  // overlay, not a reflow of the header, so the base layout — and every id the
  // WebRTC path and E2E depend on — is left untouched. All hooks no-op if the
  // overlay markup is absent.

  function focusModeTabbables() {
    const items = [];
    const exit = byId("focus-exit");
    if (exit && !exit.hidden && !exit.disabled) items.push(exit);
    const notice = byId("microphone-notice");
    const retry = byId("microphone-retry");
    if (notice && !notice.classList.contains("sr-only") && retry && !retry.hidden && !retry.disabled) {
      items.push(retry);
    }
    const card = byId("focus-reflection");
    if (card && !card.hidden) {
      for (const btn of card.querySelectorAll("button")) {
        if (!btn.hidden && !btn.disabled) items.push(btn);
      }
    }
    return items;
  }

  function setupFocusMode() {
    byId("focus-exit")?.addEventListener("click", exitFocus);
    document.addEventListener("keydown", (event) => {
      if (!isFocusOpen() || document.querySelector("dialog:modal") || root.classList.contains("sheet-open")) return;
      if (event.key === "Escape") exitFocus();
      // The overlay is modal: Tab cycles across its close button, microphone
      // warning button, and any visible reflection actions.
      if (event.key === "Tab") {
        event.preventDefault();
        const items = focusModeTabbables();
        if (!items.length) return;
        const idx = items.indexOf(document.activeElement);
        const step = event.shiftKey ? -1 : 1;
        const next = idx < 0
          ? (event.shiftKey ? items[items.length - 1] : items[0])
          : items[(idx + step + items.length) % items.length];
        next?.focus();
      }
    });
    updateFocusPortrait();
    mirrorFocusPresence(state.presence);
    if (typeof MutationObserver === "function") {
      new MutationObserver(() => mirrorFocusPresence(state.presence)).observe(root, {
        attributes: true,
        attributeFilter: ["data-voice-debug"],
      });
    }
  }

  function isFocusOpen() {
    const overlay = byId("focus-mode");
    return Boolean(overlay && !overlay.hidden);
  }

  function handsFreeIsOn() {
    return byId("hands-free")?.getAttribute("aria-pressed") === "true";
  }

  function switchHandsFree(enabled) {
    document.dispatchEvent(new CustomEvent("therapy:hands-free", { detail: { enabled } }));
  }

  function restoreFocusAfterExit() {
    if (document.querySelector("dialog:modal") || root.classList.contains("therapy-covered")) return;
    const back = state.focusReturn instanceof HTMLElement ? state.focusReturn : byId("hands-free");
    back?.focus?.();
    if (back && document.activeElement !== back) byId("mic")?.focus();
  }

  function showFocusReflection({ id, text = "", controls } = {}) {
    if (!isFocusOpen() || !id || !(controls instanceof HTMLElement)) return false;
    const key = String(id);
    if (state.dismissedFocusReflections.has(key)) return false;
    const overlay = byId("focus-mode");
    const card = byId("focus-reflection");
    const body = byId("focus-reflection-text");
    const host = byId("focus-reflection-controls");
    if (!overlay || !card || !body || !host) return false;
    if (!card.hidden && card.dataset.reflectionId === key) return false;
    card.dataset.reflectionId = key;
    const display = typeof text === "string" ? text.trim() : "";
    body.textContent = display;
    body.hidden = !display;
    host.replaceChildren(controls);
    card.hidden = false;
    overlay.classList.add("has-reflection");
    return true;
  }

  function clearFocusReflection(id = null, { dismiss = false } = {}) {
    const key = id != null ? String(id) : null;
    if (dismiss && key) state.dismissedFocusReflections.add(key);
    const overlay = byId("focus-mode");
    const card = byId("focus-reflection");
    const body = byId("focus-reflection-text");
    const host = byId("focus-reflection-controls");
    if (!card) return false;
    if (key !== null && card.dataset.reflectionId !== key) return false;
    const hadFocus = card.contains(document.activeElement);
    delete card.dataset.reflectionId;
    if (body) {
      body.textContent = "";
      body.hidden = true;
    }
    host?.replaceChildren();
    card.hidden = true;
    overlay?.classList.remove("has-reflection");
    if (hadFocus && isFocusOpen()) byId("focus-exit")?.focus();
    return true;
  }

  function enterFocus() {
    const overlay = byId("focus-mode");
    if (!overlay || isFocusOpen()) return;
    state.dismissedFocusReflections.clear();
    clearFocusReflection();
    updateFocusPortrait();
    mirrorFocusPresence(state.presence);
    overlay.hidden = false;
    overlay.setAttribute("aria-hidden", "false");
    root.classList.add("focus-active");
    state.focusReturn = byId("hands-free") || document.activeElement;
    byId("focus-exit")?.focus();
    const notice = byId("microphone-notice");
    if (notice) (byId("focus-presence")?.parentElement?.classList.contains("focus-presence-slot") ? byId("focus-presence").parentElement : byId("focus-presence"))?.after(notice);
    renderMicrophoneNotice();
  }

  function closeFocusOverlay() {
    const overlay = byId("focus-mode");
    if (!overlay || !isFocusOpen()) return false;
    clearFocusReflection();
    state.dismissedFocusReflections.clear();
    overlay.hidden = true;
    overlay.setAttribute("aria-hidden", "true");
    root.classList.remove("focus-active");
    const notice = byId("microphone-notice");
    if (notice) byId("controls")?.before(notice);
    return true;
  }

  function exitFocus() {
    if (!closeFocusOverlay()) return;
    if (handsFreeIsOn()) {
      byId("hands-free")?.click();
      if (handsFreeIsOn()) switchHandsFree(false);
    } else if (state.micMode === "open") {
      switchHandsFree(false);
    }
    restoreFocusAfterExit();
  }

  function mirrorFocusPresence(presence) {
    if (presence === "listening") {
      if (microphoneProblem()) presence = "mic-off";
      else if (microphoneStarting()) presence = "connecting";
    }
    // Live speech capture overrides server "thinking" / "listening" so split
    // utterances show the user is being heard rather than stuck on "Thinking…".
    const canCapture = presence !== "offline" && presence !== "connecting"
      && presence !== "reconnecting" && presence !== "mic-off";
    if (canCapture && state.turn === "capturing" && !microphoneProblem()) {
      presence = "capturing";
    }
    const label = byId("focus-presence");
    if (label) {
      const key = presenceLabelKey(presence);
      label.dataset.i18n = key;
      label.textContent = window.I18n?.t(key)
        || window.I18n?.t(presenceLabelKey("offline"))
        || presence;
      // Normal mode shows the single calm prompt only when waiting to listen
      // (plus mic-off/offline fallback); active states are communicated by the
      // ring cues, while voice-debug mode reveals exact state words.
      const debug = root.dataset.voiceDebug === "true";
      const showPrompt = debug || presence === "listening" || presence === "offline" || presence === "mic-off";
      label.classList.toggle("sr-only", !showPrompt);
    }
    const frame = byId("focus-avatar-frame");
    if (frame) {
      frame.dataset.presence = presence;
      frame.classList.toggle("is-pulsing", presence === "listening" || presence === "speaking");
    }
  }

  function updateFocusPortrait() {
    const img = byId("focus-avatar");
    if (!img) return;
    const large = portraitUrl(state.avatarId, "large");
    const small = state.avatarSm;
    const standardLarge = standardPortraitUrl(state.avatarId, "large");
    const standardSmall = standardPortraitUrl(state.avatarId, "small");
    img.alt = (window.I18n?.t("companionPortrait") || "{persona} companion portrait")
      .replace("{persona}", state.manifest.name);
    img.sizes = "(max-width: 520px) 68vw, 22rem";
    delete img.dataset.standardFallback;
    delete img.dataset.smallFallback;
    img.onerror = () => {
      if (large !== standardLarge && !img.dataset.standardFallback) {
        img.dataset.standardFallback = "true";
        img.srcset = `${standardSmall} 96w, ${standardLarge} 512w`;
        img.src = standardLarge;
        return;
      }
      if (!img.dataset.smallFallback) {
        img.dataset.smallFallback = "true";
        img.removeAttribute("srcset");
        img.src = standardSmall;
      }
    };
    img.srcset = `${small} 96w, ${large} 512w`;
    img.src = large;
  }

  function setupSchemeListener() {
    if (!window.matchMedia) return;
    state.schemeQuery = window.matchMedia("(prefers-color-scheme: dark)");
    const onChange = () => applyPalette();
    if (typeof state.schemeQuery.addEventListener === "function") {
      state.schemeQuery.addEventListener("change", onChange);
    } else if (typeof state.schemeQuery.addListener === "function") {
      state.schemeQuery.addListener(onChange);
    }
  }

  function setupPickerShell() {
    const button = byId("avatar-pick");
    if (!button) return;
    button.addEventListener("click", () => { void openPersonaSheet(); });
    // A conversation's first turn settles its persona, so the picker is put
    // away once the one on screen holds a turn (`conversation-settled`, owned by
    // app.js). An empty one, live or not, is still the pick's to make.
    const reflect = () => {
      button.disabled = root.classList.contains("conversation-settled");
    };
    reflect();
    if (typeof MutationObserver === "function") {
      new MutationObserver(reflect).observe(root, {
        attributes: true,
        attributeFilter: ["class"],
      });
    }
  }

  // Gathered aside and swapped in whole. Pushing each companion into the list
  // the picker reads from meant the picker could open on a list that was still
  // being filled — and a companion whose description had not landed yet is not
  // late from where the owner is sitting, they are absent: no spinner, no
  // second chance, the sheet settles on a choice and closes. The build is kept
  // so the picker can wait for the one already running, because "the list has
  // something in it" was never the same question as "the list is finished".
  function buildAvatarPicker() {
    state.pickerBuild = (async () => {
      const gathered = [];
      for (const id of state.index.avatars) {
        const manifest = await loadManifest(id) || normalizeManifest({ id }, id);
        gathered.push(manifest);
      }
      state.avatarOptions = gathered;
    })();
    return state.pickerBuild;
  }

  async function openPersonaSheet() {
    if (!window.Sheet) return;
    // Wait for initial catalog load before building, and retry if an earlier fetch
    // fell back to the single default companion.
    if (state.initPromise) await state.initPromise.catch(() => {});
    if (state.index.avatars.length < 2) {
      const refreshed = await loadAvatarIndex();
      if (refreshed.avatars.length > state.index.avatars.length) {
        state.index = refreshed;
        state.avatarOptions = [];
        state.pickerBuild = null;
      }
    }
    // A build that failed leaves the list empty rather than short, and the
    // rebuild below is the answer to that one.
    if (state.pickerBuild) await state.pickerBuild.catch(() => {});
    if (!state.avatarOptions.length) await buildAvatarPicker();
    const choice = await Sheet.open({
      title: window.I18n?.t("companions") || "Companions",
      subtitle: window.I18n?.t("companionsShare") || "They share one memory.",
      options: state.avatarOptions.map((manifest) => ({
        id: manifest.id,
        label: manifest.name,
        description: window.I18n?.t(manifest.id === "luna" ? "lunaStyle" : "nicoStyle")
          || manifest.tagline,
        avatar: portraitUrl(manifest.id, "small"),
        avatarFallback: standardPortraitUrl(manifest.id, "small"),
        selected: manifest.id === state.avatarId,
      })),
      cancelLabel: window.I18n?.t("cancel") || "Cancel",
    });
    if (!choice) return;
    const changed = safeAvatarId(choice) !== state.avatarId;
    await selectAvatar(choice, { persist: true });
    if (changed) document.dispatchEvent(new CustomEvent("therapy:persona-picked"));
  }

  // The owner's pick, which a conversation not yet opened will be had with.
  function pickedPersona() {
    const key = avatarPreferenceKey();
    return (key && safeAvatarId(storageGet(key))) || state.index.default || DEFAULT_MANIFEST.id;
  }

  function avatarPreferenceKey() {
    const gate = window.TherapyAccountGate;
    if (!gate || gate.accountId === null) return "avatar";
    return gate.accountId ? `avatar:${gate.accountId}` : null;
  }

  // The header wears the persona of the conversation on screen once its turns
  // say which one that is, and the owner's pick while there is none.
  function showConversationPersona(id) {
    const wanted = safeAvatarId(id) || pickedPersona();
    if (wanted === state.shownPersona) return;
    state.shownPersona = wanted;
    // Already worn: a repaint here would land on whatever the page is doing, a
    // turn starting included. A load still on its way is now stale.
    if (wanted === state.avatarId) state.selectSequence += 1;
    else void selectAvatar(wanted);
  }

  // Name every companion in the first-visit note about shared memory.
  async function updateSharedMemoryCopy() {
    const subtitle = byId("memory-note")?.querySelector("span");
    if (!subtitle) return;
    const names = [];
    for (const id of state.index.avatars) {
      const manifest = state.avatarOptions.find((entry) => entry.id === id)
        || await loadManifest(id)
        || normalizeManifest({ id }, id);
      names.push(manifest.name);
    }
    if (!names.length) return;
    const formattedNames = new Intl.ListFormat(window.I18n?.locale() || "en", {
      style: "long",
      type: "conjunction",
    }).format(names);
    subtitle.textContent = names.length > 1
      ? window.I18n?.t("sharedMemoryMultiple", { names: formattedNames })
      : window.I18n?.t("sharedMemorySingle", { name: names[0] });
  }

  function setupMicMode() {
    let voiceStartSequence = 0;
    state.micMode = byId("hands-free")?.getAttribute("aria-pressed") === "true"
      ? "open" : "push";
    document.addEventListener("therapy:voice-start", (event) => {
      if (event.detail?.mode === "hands-free" || !event.defaultPrevented) {
        if (state.playbackSelection) {
          state.playbackSelection.intendedToPlay = false;
          delete state.playbackSelection.endedWhileScrubbing;
        }
        const audio = state.playbackAudio;
        if (audio && !audio.paused) {
          audio.pause();
          setPlayButton(state.activePlayButton, false);
        } else if (state.activePlayButton) {
          setPlayButton(state.activePlayButton, false);
        }
      }
      const sequence = ++voiceStartSequence;
      queueMicrotask(() => {
        void Promise.resolve(event.detail?.admission ?? !event.defaultPrevented)
          .then((admitted) => {
            if (
              sequence === voiceStartSequence
              && admitted
              && !event.defaultPrevented
            ) safeCall(callbacks.onHoldStart);
          });
      });
    });
    document.addEventListener("therapy:voice-end", () => {
      voiceStartSequence += 1;
      safeCall(callbacks.onHoldEnd);
    });
    document.addEventListener("therapy:hands-free", (event) => {
      const enabled = event.detail?.enabled === true;
      state.micMode = enabled ? "open" : "push";
      safeCall(callbacks.onMicMode, state.micMode, true);
      if (enabled) enterFocus();
      else if (closeFocusOverlay()) restoreFocusAfterExit();
    });
  }

  function setupTransport() {
    window.Transport?.subscribe((next, _previous, cause) => {
      state.transport = next;
      state.transportCause = cause || null;
      render();
    });
    window.Turn?.subscribe((next, reason) => {
      if (state.microphoneNotice === "no-audio") state.microphoneNotice = null;
      state.turn = next;
      state.turnReason = reason;
      render();
    });
  }

  function syncChatHasContent(chat) {
    if (!chat) return;
    const hasContent = Boolean(chat.firstChild || chat.classList.contains("hydrating"));
    if (root.classList.contains("chat-has-content") !== hasContent) {
      root.classList.toggle("chat-has-content", hasContent);
    }
  }

  function setupMessageObservers() {
    const chat = byId("chat");
    syncChatHasContent(chat);
    if (chat && typeof MutationObserver === "function") {
      new MutationObserver(() => syncChatHasContent(chat)).observe(chat, {
        childList: true,
        attributes: true,
        attributeFilter: ["class"],
      });
    }
    observeMessages(chat, true);
    observeMessages(byId("session-turns"), false);
  }

  function flushPendingReboundEnd() {
    while (state.pendingReboundEnd && state.observingMessagesDepth === 0) {
      const entry = state.pendingReboundEnd;
      state.pendingReboundEnd = null;
      entry.finish();
    }
  }

  function observeMessages(container, live) {
    if (!container || typeof MutationObserver !== "function") return;
    const observer = new MutationObserver((mutations) => {
      state.observingMessagesDepth += 1;
      try {
        for (const mutation of mutations) {
          for (const node of mutation.addedNodes) {
            processAddedMessageNode(node, live);
          }
        }
        if (mutations.some((mutation) => mutation.target === container)) regroupAssistantRuns(container);
      } finally {
        state.observingMessagesDepth -= 1;
        if (state.observingMessagesDepth === 0) flushPendingReboundEnd();
      }
    });
    observer.observe(container, { childList: true, subtree: true });
  }

  function processAddedMessageNode(node, live) {
    if (!(node instanceof Element)) return;
    const messages = node.matches(".msg") ? [node] : [...node.querySelectorAll(".msg")];
    for (const msg of messages) {
      // Either side can have spoken: a voice turn is playable whoever said it.
      const audioUrl = msg.dataset.audioUrl || msg.getAttribute("data-audio-url");
      if (audioUrl) {
        addPlayButton(msg, audioUrl, {
          peaks: msg.dataset.peaks || null,
          durationMs: Number(msg.dataset.audioDurationMs),
          transcript: msg.dataset.transcript || "",
        });
      } else if (live && msg.classList.contains("assistant") && msg.dataset.liveSpeaking === "true") {
        attachLiveSpeaking(msg, { announced: true });
      }
      if (msg.classList.contains("assistant")) {
        decorateAssistant(msg);
        if (live && msg.dataset.liveSpeaking !== "true") {
          if (!state.speaking || state.speechStartedAt !== state.silencedStretch) releaseLiveReply();
          setPresence(liveAudioPlaying() ? "speaking" : baseConnectedPresence());
        }
      } else if (live && msg.classList.contains("user")) {
        releaseLiveReply();
        setPresence("thinking");
      }
    }
  }

  function decorateExistingMessages() {
    document.querySelectorAll(".msg.assistant").forEach((msg) => decorateAssistant(msg));
  }

  // The avatar and name identify a *run*, not a message. Repeating them on
  // every consecutive reply reads as three different speakers.
  function startsAssistantRun(msgEl) {
    let previous = msgEl.previousElementSibling;
    while (previous && !previous.classList.contains("msg")) {
      previous = previous.previousElementSibling; // skip language dividers
    }
    return !previous || !previous.classList.contains("assistant");
  }

  // A message placed above one already shown, or taken out, moves where a run starts.
  function regroupAssistantRuns(container) {
    container.querySelectorAll(".msg.assistant").forEach((msgEl) => {
      const decorated = msgEl.dataset.companionDecorated === "true";
      if (startsAssistantRun(msgEl) === decorated) return;
      if (decorated) {
        msgEl.querySelector(":scope > .assistant-chip")?.remove();
        msgEl.querySelector(":scope > .assistant-name")?.remove();
        delete msgEl.dataset.companionDecorated;
      } else {
        delete msgEl.dataset.companionRun;
      }
      decorateAssistant(msgEl);
    });
  }

  // The face and name a turn was made under. A turn frozen to a persona
  // (`data-persona`, set when its transcript was rendered) keeps that one; a
  // live turn has none and wears the current persona, following a later pick.
  function personaSkin(msgEl) {
    const id = safeAvatarId(msgEl?.dataset?.persona) || state.avatarId;
    const current = id === state.avatarId;
    return {
      avatar: current ? state.avatarSm : portraitUrl(id, "small"),
      avatarFallback: standardPortraitUrl(id, "small"),
      name: current ? state.manifest.name : titleFromId(id),
    };
  }

  function decorateAssistant(msgEl) {
    if (!(msgEl instanceof HTMLElement) || !msgEl.classList.contains("assistant")) return;
    if (msgEl.dataset.companionDecorated === "true") return;
    if (!startsAssistantRun(msgEl)) {
      msgEl.dataset.companionRun = "continued";
      return;
    }

    const skin = personaSkin(msgEl);
    const chip = document.createElement("span");
    chip.className = "assistant-chip";
    chip.setAttribute("aria-hidden", "true");

    const img = document.createElement("img");
    setImageWithFallback(img, skin.avatar, skin.avatarFallback);
    img.alt = "";
    img.loading = "lazy";
    img.decoding = "async";
    chip.appendChild(img);

    const name = document.createElement("span");
    name.className = "assistant-name";
    name.textContent = skin.name;

    msgEl.prepend(chip, name);
    msgEl.dataset.companionDecorated = "true";
  }

  // A persona change repaints each run to ITS OWN persona, not to the new one:
  // the turns that carry a frozen persona keep it, and only the current-persona
  // turns follow the switch. Repointing everything is what re-skinned history.
  function refreshDecorations() {
    document.querySelectorAll(".msg.assistant").forEach((msgEl) => {
      const img = msgEl.querySelector(".assistant-chip img");
      const name = msgEl.querySelector(".assistant-name");
      if (!img && !name) return;
      const skin = personaSkin(msgEl);
      if (img) setImageWithFallback(img, skin.avatar, skin.avatarFallback);
      if (name) name.textContent = skin.name;
    });
  }

  // Presence says whether Luna is speaking; the transport overrides it when the
  // connection is not carrying anything, and a local mute does not stop her.
  function liveSpeakingNow() {
    if (TRANSPORT_PRESENCE[state.transport]) return false;
    const conversation = state.serverDriven && state.serverPresence
      ? state.serverPresence
      : state.conversation;
    return conversation === "speaking";
  }

  function syncLiveSpeaking() {
    if (!liveSpeakingNow()) {
      if (!state.speaking) {
        if (state.presence === "offline" && state.liveMsg) {
          state.speechBound = false;
          state.liveDismissed = false;
          endLiveSpeaking();
        }
        return;
      }
      state.speaking = false;
      state.speechBound = false;
      state.liveDismissed = false;
      state.pausedLiveMsg = state.presence === "thinking"
        || performance.now() - state.liveStartedAt < NEXT_REPLY_NAMED_MS ? state.liveMsg : null;
      endLiveSpeaking();
      return;
    }
    if (state.speaking) return;
    state.speaking = true;
    state.liveMsg ??= state.pausedLiveMsg;
    state.pausedLiveMsg = null;
    const existingLive = state.liveMsg?.isConnected ? state.liveMsg : null;
    state.speechStartedAt = existingLive ? state.liveStartedAt : performance.now();
    if (state.liveDismissed && state.silencedStretch !== null) {
      state.silencedStretch = state.speechStartedAt;
    }
    yieldToLiveSpeech();
    if (existingLive) refreshLiveSpeaking(existingLive);
  }

  function hasActiveLiveSpeaking() {
    return Boolean(state.liveMsg?.isConnected || (state.speaking && state.speechBound));
  }

  /* The server names the reply its voice is saying: `announced` when the reply's sound is ready,
   * and again when it is the one being heard. Only that one follows the live speech. A reply that
   * is merely drawn, from storage or as text, never does. */
  function attachLiveSpeaking(msgEl, { announced = false } = {}) {
    if (!(msgEl instanceof HTMLElement) || !msgEl.classList.contains("assistant")) return;
    decorateAssistant(msgEl);
    if (msgEl.dataset.liveSpeaking === "true"
        && !msgEl.querySelector(".voice-wave, .message-playback") && window.VoiceWave) {
      const wrap = VoiceWave.create({
        peaks: null,
        durationMs: NaN,
        transcript: "",
        onSeek: (targetButton, target) => seekAudio(targetButton.dataset.audioUrl, targetButton, target),
        onScrubCancel: (targetButton) => onScrubCancelled(targetButton),
      });
      const button = wrap.querySelector("button.play-button");
      button.addEventListener("click", () => onPlayClick(button));
      msgEl.insertBefore(wrap, msgEl.querySelector(":scope > .voice-processing-notice"));
    }
    // Its sound waits behind the reply being heard.
    if (announced && state.liveMsg !== msgEl && hasActiveLiveSpeaking()) return;
    if (state.liveMsg !== msgEl || !state.speaking || state.speechStartedAt !== state.silencedStretch) releaseLiveReply();
    if (state.liveMsg !== msgEl) {
      endLiveSpeaking();
      state.liveDismissed = false;
      state.liveMsg = msgEl;
      state.liveStartedAt = state.speaking && !state.speechBound ? state.speechStartedAt : performance.now();
      state.speechBound = true;
      yieldToLiveSpeech();
    }
    refreshLiveSpeaking(msgEl);
  }

  // One voice at a time: a stored message stops where it is for the reply that is being said.
  function yieldToLiveSpeech() {
    if (state.silencedStretch !== null) return;
    cancelQueuedPlayback({ anySession: true });
    const { playbackAudio: audio, playbackSelection: selection } = state;
    if (!audio || audio.paused || audio.ended || byId("bot-audio")?.muted) return;
    if (selection) selection.intendedToPlay = false;
    audio.pause();
    setPlayButton(state.activePlayButton, false);
  }

  function cancelLiveSpeaking(msgEl) {
    if (msgEl && state.pausedLiveMsg === msgEl) state.pausedLiveMsg = null;
    if (!msgEl || state.liveMsg === msgEl) {
      state.speechBound = false;
      endLiveSpeaking();
    }
  }

  function refreshLiveSpeaking(msg) {
    if (state.liveMsg !== msg) return;
    const button = liveButton();
    if (!button || !button.closest(".voice-wave") || state.activePlayButton === button) return;
    window.VoiceWave?.setLive?.(button, state.liveStartedAt, Number(msg.dataset.audioDurationMs));
  }

  function liveButton() {
    return state.liveMsg?.querySelector("button.play-button") || null;
  }

  function endLiveSpeaking(dismiss = false, options = {}) {
    const button = liveButton();
    state.liveMsg = null;
    if (dismiss) state.liveDismissed = true;
    if (button) window.VoiceWave?.endLive?.(button, options);
  }

  // Luna was cut off: her bubble keeps how far she got, and playing it goes on from there.
  function interruptLiveSpeaking() {
    const button = liveButton();
    if (button) button.dataset.resumeAt = String(Math.max(0, (performance.now() - state.liveStartedAt) / 1000));
    endLiveSpeaking(true, { keepProgress: true });
  }

  // The owner stopped listening to Luna: the rest of this reply is not heard, even
  // across a gap in her speech. The next reply or turn is heard again.
  function silenceLiveReply() {
    if (!state.speaking && !state.liveMsg) return;
    const silenced = state.silencedStretch !== null;
    state.silencedStretch = state.speaking ? state.speechStartedAt : state.liveStartedAt;
    if (!silenced) safeCall(callbacks.onReplySilenced, true);
  }

  function releaseLiveReply() {
    if (state.silencedStretch === null) return;
    state.silencedStretch = null;
    safeCall(callbacks.onReplySilenced, false);
  }

  function onPlayClick(button) {
    if (button === liveButton()) {
      silenceLiveReply();
      interruptLiveSpeaking();
      return Promise.resolve(false);
    }
    if (!button.dataset.audioUrl) return Promise.resolve(false);
    return playAudio(button.dataset.audioUrl, button);
  }

  function addPlayButton(msgEl, audioUrl, options = {}) {
    if (!(msgEl instanceof HTMLElement)) return;
    const url = safeAudioUrl(audioUrl);
    if (!url) return;

    let wrap = msgEl.querySelector(".voice-wave, .message-playback");
    if (wrap) {
      const button = wrap.querySelector("button");
      if (!button) return;
      const hadSource = Boolean(button.dataset.audioUrl);
      const sourceChanged = button.dataset.audioUrl !== url;
      if (sourceChanged && state.playbackSelection?.button === button) {
        cancelQueuedPlayback({ anySession: true, force: true });
      }
      button.dataset.audioUrl = url;
      if (wrap.classList.contains("voice-wave")) {
        window.VoiceWave.update(wrap, options, sourceChanged, {
          preserveProgress: !hadSource || button === liveButton(),
        });
      }
      refreshLiveSpeaking(msgEl);
      return;
    }

    if (window.VoiceWave) {
      wrap = VoiceWave.create({
        ...options,
        onSeek: (targetButton, target) => seekAudio(targetButton.dataset.audioUrl, targetButton, target),
        onScrubCancel: (targetButton) => onScrubCancelled(targetButton),
      });
      const button = wrap.querySelector("button.play-button");
      button.dataset.audioUrl = url;
      button.addEventListener("click", () => onPlayClick(button));
      // Before a processing notice that arrived first, so the notice is always the bubble's last row.
      msgEl.insertBefore(wrap, msgEl.querySelector(":scope > .voice-processing-notice"));
      rebindPlayback(button);
      refreshLiveSpeaking(msgEl);
      return;
    }

    wrap = document.createElement("span");
    wrap.className = "message-playback";

    const button = document.createElement("button");
    button.type = "button";
    button.className = "play-button";
    button.dataset.audioUrl = url;
    button.setAttribute("aria-label", window.I18n?.t("playAudio") || "Play message audio");
    setButtonIcon(button, "i-play");
    button.addEventListener("click", () => playAudio(button.dataset.audioUrl, button));

    wrap.appendChild(button);
    msgEl.insertBefore(wrap, msgEl.querySelector(":scope > .voice-processing-notice"));
    rebindPlayback(button);
  }

  function rebindPlayback(button) {
    const { playbackSelection: selection, playbackAudio: audio } = state;
    if (!selection || !audio || selection.url !== button.dataset.audioUrl
        || selection.button.isConnected) return;
    const previousButton = selection.button;
    selection.button = button;
    if (state.activePlayButton === previousButton) state.activePlayButton = button;
    const msgEl = button.closest(".msg");
    selection.container = button.closest("#chat, #session-turns") || msgEl?.parentElement || null;
    selection.sessionId = msgEl?.dataset?.sessionId || selection.sessionId || null;
    window.VoiceWave?.cancelScrubFor?.(previousButton);
    if (audio.currentSrc === selection.url) {
      window.VoiceWave?.setMediaDuration(button, audio.duration);
    }
    const deferredEnd = selection.endedWhileScrubbing
      || (state.pendingReboundEnd?.selection === selection ? state.pendingReboundEnd.deferredEnd : null);
    if (deferredEnd) {
      delete selection.endedWhileScrubbing;
      if (state.pendingReboundEnd?.selection === selection) state.pendingReboundEnd = null;
      setPlayButton(previousButton, false);
      const finish = () => {
        if (state.playbackSelection !== selection || selection.button !== button) return;
        if (audio.ended && audio.currentSrc === selection.url && button.isConnected && selection.container) {
          finalizeEndedPlayback(audio, selection, {
            wasIntended: true,
            finishedButton: button,
            previousWasVisible: deferredEnd.previousWasVisible,
          });
        } else {
          setPlayButton(button, false);
        }
      };
      if (state.observingMessagesDepth > 0) {
        state.pendingReboundEnd = { selection, deferredEnd, finish };
      } else {
        finish();
      }
      return;
    }
    const transferredPending = window.VoiceWave?.transferPendingProgress?.(previousButton, button) === true;
    const pendingRatio = selection.pendingSeek?.target?.ratio;
    const hasPendingSeek = transferredPending
      || Boolean(selection.pendingSeek && Number.isFinite(pendingRatio));
    if (!transferredPending && hasPendingSeek) {
      window.VoiceWave?.setPendingProgress?.(button, pendingRatio);
    }
    if (!hasPendingSeek && audio.currentSrc === selection.url
        && Number.isFinite(audio.duration) && audio.duration > 0) {
      window.VoiceWave?.paintProgress?.(button, audio.currentTime / audio.duration);
    }
    if (!audio.paused && !audio.ended) {
      state.activePlayButton = button;
      setPlayButton(button, true);
    }
  }

  // Plays a message's own audio as its play button does, and settles true once the
  // audio is playing, false if it has none or cannot start (R34: a landing the page
  // never streamed is heard in focus mode before it is acknowledged).
  function playMessage(msgEl, options = {}) {
    if (!(msgEl instanceof HTMLElement) || window.TherapyAccountGate?.isHardLocked?.()) return Promise.resolve(false);
    const url = msgEl.dataset.audioUrl
      || msgEl.querySelector("button.play-button")?.dataset.audioUrl;
    if (!url) return Promise.resolve(false);
    addPlayButton(msgEl, url, {
      peaks: msgEl.dataset.peaks || null,
      transcript: msgEl.dataset.transcript || "",
    });
    const button = msgEl.querySelector("button.play-button");
    if (!button) return Promise.resolve(false);
    const audio = sharedPlaybackAudio();
    const resolvedUrl = new URL(button.dataset.audioUrl, document.baseURI).href;
    if (state.playbackSelection?.url === resolvedUrl && !audio.paused && !audio.ended && !audio.error) {
      if (options.autoAdvanceEnabled !== undefined) {
        state.playbackSelection.autoAdvanceEnabled = options.autoAdvanceEnabled !== false;
      }
      if (state.playbackSelection.playPromise) return state.playbackSelection.playPromise;
      if (!state.playbackSelection.awaitingLoad && !audio.muted && audio.volume > 0
        && audio.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA) {
        return Promise.resolve(true);
      }
    }
    if (document.hidden && replyContext?.state === "running" && state.playbackSelection?.url !== resolvedUrl) {
      cancelQueuedPlayback({anySession: true, force: true});
      const selection = createPlaybackSelection(button, resolvedUrl, options);
      state.playbackSelection = selection;
      selection.buffered = new BufferedReply(selection, replyContext);
      return selection.buffered.play();
    }
    return playAudio(button.dataset.audioUrl, button, options);
  }

  // Android Chrome can defer even a blob-backed media element until the tab returns.
  // Use the context unlocked by the send gesture and keep the same selection on return.
  let replyContext = null;
  class BufferedReply {
    constructor(selection, context) {
      this.selection = selection;
      this.context = context;
      this.currentSrc = selection.url;
      this.offset = Number(selection.button.dataset.resumeAt) || 0;
      this.completeFromStart = this.offset === 0;
      this.paused = true;
      this.ended = false;
    }

    get duration() { return this.buffer?.duration ?? NaN; }
    get currentTime() {
      return this.source ? Math.min(this.duration, this.offset + this.context.currentTime - this.started) : this.offset;
    }

    pause() {
      this.request?.abort();
      this.request = null;
      this.offset = this.currentTime;
      this.paused = true;
      if (this.source) {
        this.source.onended = null;
        this.source.stop();
        this.source.disconnect();
        this.source = null;
      }
      this.selection.intendedToPlay = false;
      setPlayButton(this.selection.button, false);
    }

    play() {
      if (!this.paused) return this.selection.playPromise;
      if (this.ended) {
        this.offset = 0;
        this.ended = false;
        this.completeFromStart = true;
      }
      this.paused = false;
      this.selection.awaitingLoad = !this.buffer;
      this.selection.intendedToPlay = true;
      this.request = new AbortController();
      this.selection.playPromise = this.start(this.request);
      return this.selection.playPromise;
    }

    async start(request) {
      const selection = this.selection;
      const timer = setTimeout(() => request.abort(), 15000);
      try {
        if (!this.buffer) {
          const response = await fetch(selection.url, {signal: request.signal});
          if (!response.ok) throw new Error("Reply audio unavailable");
          const decoded = await this.context.decodeAudioData(await response.arrayBuffer());
          if (request !== this.request) return false;
          this.buffer = decoded;
        }
        if (this.request !== request || state.playbackSelection !== selection) return false;
        if (request.signal.aborted || !selection.intendedToPlay || window.TherapyAccountGate?.isHardLocked?.()
            || this.context.state !== "running" || !selection.button.isConnected) {
          this.pause();
          return false;
        }
        const source = this.context.createBufferSource();
        source.buffer = this.buffer;
        source.connect(this.context.destination);
        this.started = this.context.currentTime;
        this.source = source;
        selection.awaitingLoad = false;
        delete selection.button.dataset.resumeAt;
        source.onended = () => {
          if (this.source !== source || state.playbackSelection !== selection) return;
          source.disconnect();
          this.source = null;
          this.offset = this.duration;
          this.ended = this.paused = true;
          finalizeEndedPlayback(this, selection, {
            wasIntended: selection.intendedToPlay, finishedButton: selection.button,
          });
        };
        source.start(0, this.offset);
        state.activePlayButton = selection.button;
        setPlayButton(selection.button, true);
        // Scheduling a source does not mean the audio clock has advanced.
        while (this.source === source && this.context.currentTime === this.started && !request.signal.aborted) {
          await new Promise(resolve => setTimeout(resolve, 20));
        }
        if (this.source !== source) return false;
        if (request.signal.aborted) {
          this.pause();
          return false;
        }
        return this.context.state === "running";
      } catch {
        if (this.request === request) this.pause();
        return false;
      } finally {
        clearTimeout(timer);
      }
    }
  }

  function createPlaybackSelection(button, resolvedUrl, {
    autoAdvanceEnabled = true,
    intendedToPlay = true,
    awaitingLoad = true,
    pendingSeekToken = null,
    pendingSeek = null,
  } = {}) {
    const msgEl = button.closest(".msg");
    return {
      button,
      url: resolvedUrl,
      container: button.closest("#chat, #session-turns") || msgEl?.parentElement || null,
      sessionId: msgEl?.dataset?.sessionId || null,
      autoAdvanceEnabled,
      intendedToPlay,
      awaitingLoad,
      pendingSeekToken,
      pendingSeek,
    };
  }

  // Settles true once playback has started, false when it paused or failed instead.
  function playAudio(url, button, options = {}) {
    if (window.TherapyAccountGate?.isHardLocked?.()) return Promise.resolve(false);
    state.pendingReboundEnd = null;
    const resolvedUrl = new URL(url, document.baseURI).href;
    silenceLiveReply();
    if (state.speaking) interruptLiveSpeaking();
    else endLiveSpeaking();
    const buffered = state.playbackSelection?.buffered;
    if (buffered && buffered.currentSrc === resolvedUrl) {
      if (buffered.paused) return buffered.play();
      buffered.pause();
      return Promise.resolve(false);
    }
    if (buffered) cancelQueuedPlayback({anySession: true, force: true});
    const audio = sharedPlaybackAudio();
    if (!audio.paused && !audio.ended && state.playbackSelection?.button === button && audio.src === resolvedUrl) {
      state.playbackSelection.intendedToPlay = false;
      audio.pause();
      setPlayButton(button, false);
      return Promise.resolve(false);
    }

    const sameSelection = state.playbackSelection?.button === button
      && state.playbackSelection?.url === resolvedUrl;
    const pendingSameSeek = sameSelection && !audio.error
      ? state.playbackSelection.pendingSeek || null
      : null;
    // A message paused part-way, by its own button or by talk, goes on from there.
    // A load that never got data (Android Chrome stalls one) is loaded again instead.
    const resume = audio.paused && !audio.ended && !audio.error
      && audio.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA
      && sameSelection && audio.currentSrc === resolvedUrl;
    const preserveAutoAdvanceOptOut = sameSelection && options.autoAdvanceEnabled === undefined
      && (state.playbackSelection.restoreAutoAdvanceOnResume === false
        || (!audio.ended && state.playbackSelection.restoreAutoAdvanceOnResume === undefined
          && state.playbackSelection.autoAdvanceEnabled === false));
    const autoAdvanceEnabled = options.autoAdvanceEnabled !== undefined
      ? options.autoAdvanceEnabled !== false
      : !preserveAutoAdvanceOptOut;
    const fromAutoAdvance = options.autoAdvance === true;
    if (!resume && state.playbackSelection && !(pendingSameSeek && !fromAutoAdvance)) {
      window.VoiceWave?.clearPendingProgress?.(state.playbackSelection.button, { restore: true });
    }
    if (state.activePlayButton) setPlayButton(state.activePlayButton, false);

    const selection = resume
      ? state.playbackSelection
      : createPlaybackSelection(button, resolvedUrl, {
          autoAdvanceEnabled,
          intendedToPlay: true,
          awaitingLoad: true,
        });
    if (resume) {
      if (options.autoAdvanceEnabled !== undefined) {
        selection.autoAdvanceEnabled = options.autoAdvanceEnabled !== false;
      } else if (selection.restoreAutoAdvanceOnResume !== undefined) {
        selection.autoAdvanceEnabled = selection.restoreAutoAdvanceOnResume;
      }
      delete selection.restoreAutoAdvanceOnResume;
    }
    delete selection.endedWhileScrubbing;
    selection.intendedToPlay = true;
    const resumeAt = fromAutoAdvance ? 0 : Number(button.dataset.resumeAt);
    if (fromAutoAdvance) delete button.dataset.resumeAt;
    if (!resume) {
      state.playbackPrimeToken = null;
      delete audio.dataset.priming;
      audio.muted = false;
      if (state.playbackSelection) state.playbackSelection.intendedToPlay = false;
      state.clearPendingSeekListeners?.();
      audio.pause();
      state.playbackSelection = selection;
      audio.src = url;
      // Force the resource-selection algorithm to start fetching now. A fresh
      // element can leave `play()` stalled at HAVE_NOTHING
      // with a promise that never settles (observed: zero resource requests,
      // duration NaN, hung play). `load()` kicks the fetch deterministically.
      audio.load();
      if (pendingSameSeek && !fromAutoAdvance) {
        seekWhenLoaded(audio, selection, pendingSameSeek.target, {
          clampBeforeEnd: pendingSameSeek.clampBeforeEnd === true,
          wrapFromEnd: pendingSameSeek.wrapFromEnd === true,
          resumeOnSeeked: true,
        });
      } else if (resumeAt > 0) {
        seekWhenLoaded(audio, selection, { seconds: resumeAt }, { clampBeforeEnd: true, wrapFromEnd: true });
      }
    }
    state.activePlayButton = button;
    const started = audio.play();
    setPlayButton(button, true);
    if (fromAutoAdvance && options.scrollIntoView !== false) {
      scrollMessageIntoViewIfOffscreen(button.closest(".msg"));
    }
    // Where Luna stopped is kept until a play gets past it, not lost to one that never started.
    const settled = started.then(() => {
      if (selection.playPromise === settled) selection.playPromise = null;
      if (state.playbackSelection !== selection) return false;
      if (!fromAutoAdvance && Number(button.dataset.resumeAt) === resumeAt) delete button.dataset.resumeAt;
      return !audio.paused && !audio.ended && !audio.error && !audio.muted && audio.volume > 0;
    }, (error) => {
      if (selection.playPromise === settled) selection.playPromise = null;
      console.debug("message audio did not start", error?.name, playbackDiagnostics(audio));
      if (state.playbackSelection === selection) {
        const abortedAfterPause = error?.name === "AbortError" && !selection.intendedToPlay;
        selection.intendedToPlay = false;
        if (!audio.paused) audio.pause();
        setPlayButton(selection.button, false);
        if (!abortedAfterPause) window.VoiceWave?.resetProgress?.(selection.button);
      }
      return false;
    });
    selection.playPromise = settled;
    return settled;
  }

  // Finds the immediately following `.msg` sibling in the same conversation container,
  // skipping non-message UI chrome (language dividers, hidden merged-voice markers,
  // waiting sublines, retry prompts) without ever skipping a real text-only `.msg`.
  function nextAutoAdvanceTarget(selection) {
    if (!selection || selection.autoAdvanceEnabled === false || liveSpeakingNow() || liveAudioPlaying()) return null;
    const button = selection.button;
    if (!button?.isConnected) return null;
    const currentMsg = button.closest(".msg");
    if (!currentMsg?.isConnected) return null;
    const currentSession = currentMsg.dataset.sessionId || selection.sessionId || null;
    if (state.conversationSwitching
        && (!state.switchTargetSessionId || !currentSession || currentSession !== state.switchTargetSessionId)) {
      return null;
    }
    if (selection.container && !selection.container.contains(currentMsg)) return null;
    let sibling = currentMsg.nextElementSibling;
    while (sibling && !sibling.classList.contains("msg")) {
      sibling = sibling.nextElementSibling;
    }
    if (!(sibling instanceof HTMLElement) || !sibling.isConnected) return null;
    const nextMsgSession = sibling.dataset.sessionId || null;
    if (selection.sessionId && nextMsgSession && nextMsgSession !== selection.sessionId) return null;
    const url = sibling.dataset.audioUrl
      || sibling.querySelector("button.play-button")?.dataset.audioUrl;
    if (!url) return null;
    const nextButton = sibling.querySelector("button.play-button");
    if (!(nextButton instanceof HTMLButtonElement) || !nextButton.isConnected) return null;
    const safeUrl = safeAudioUrl(nextButton.dataset.audioUrl || url);
    if (!safeUrl) return null;
    return { button: nextButton, url: safeUrl };
  }

  function isMessageVisibleInContainer(msgEl) {
    if (!(msgEl instanceof HTMLElement) || !msgEl.isConnected) return false;
    const container = msgEl.closest("#chat, #session-turns");
    const msgRect = msgEl.getBoundingClientRect();
    if (msgRect.width === 0 && msgRect.height === 0) return false;
    const bounds = container
      ? container.getBoundingClientRect()
      : { top: 0, bottom: window.innerHeight };
    const topEdge = Math.max(0, bounds.top);
    const bottomEdge = Math.min(window.innerHeight, bounds.bottom);
    return msgRect.bottom > topEdge && msgRect.top < bottomEdge;
  }

  function scrollMessageIntoViewIfOffscreen(msgEl) {
    if (!(msgEl instanceof HTMLElement) || !msgEl.isConnected) return;
    const container = msgEl.closest("#chat, #session-turns");
    const msgRect = msgEl.getBoundingClientRect();
    if (msgRect.width === 0 && msgRect.height === 0) return;
    const bounds = container
      ? container.getBoundingClientRect()
      : { top: 0, bottom: window.innerHeight };
    const topEdge = Math.max(0, bounds.top);
    const bottomEdge = Math.min(window.innerHeight, bounds.bottom);
    if (msgRect.top >= topEdge && msgRect.bottom <= bottomEdge) return;
    const reduced = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches === true;
    msgEl.scrollIntoView({ behavior: reduced ? "auto" : "smooth", block: "nearest" });
  }

  // Jumps any voice message's playback to the tapped/scrubbed position:
  // - Currently playing this clip: seeks immediately and keeps playing.
  // - Paused or ended on this clip (already loaded): seeks and stays paused.
  // - Unstarted, live-speaking, or a different clip: stops any other playback,
  //   loads this archive, seeks once decodable, and plays from the target position.
  function seekAudio(url, button, target = {}) {
    if (!url || !(button instanceof HTMLButtonElement)) return Promise.resolve(false);
    state.pendingReboundEnd = null;
    const buffered = state.playbackSelection?.buffered;
    if (buffered?.selection.button === button && buffered.buffer) {
      const playing = !buffered.paused;
      buffered.pause();
      buffered.offset = resolveSeekSeconds(buffered.duration, target);
      buffered.completeFromStart = buffered.offset === 0;
      buffered.ended = buffered.offset >= buffered.duration;
      window.VoiceWave?.paintProgress?.(button, buffered.offset / buffered.duration);
      if (buffered.ended) {
        finalizeEndedPlayback(buffered, buffered.selection, {
          wasIntended: false, finishedButton: button, skipped: true,
        });
        return Promise.resolve(false);
      }
      return playing ? buffered.play() : Promise.resolve(false);
    }
    if (buffered) cancelQueuedPlayback({anySession: true, force: true});
    const audio = sharedPlaybackAudio();
    const resolvedUrl = new URL(url, document.baseURI).href;
    const wasLiveSelf = button === liveButton();
    const sameSelected = state.playbackSelection?.button === button
      && state.playbackSelection?.url === resolvedUrl
      && !audio.error;

    delete button.dataset.resumeAt;

    if (sameSelected && !wasLiveSelf) {
      const selection = state.playbackSelection;
      const endedDuringScrub = selection.endedWhileScrubbing || null;
      delete selection.endedWhileScrubbing;

      if (endedDuringScrub) {
        const end = Number.isFinite(audio.duration) && audio.duration > 0
          ? audio.duration
          : audio.seekable.length > 0 ? audio.seekable.end(audio.seekable.length - 1) : NaN;
        const targetSeconds = resolveSeekSeconds(end, target, { clampBeforeEnd: false });
        const isEndTarget = (Number.isFinite(target?.ratio) && target.ratio >= 1)
          || (Number.isFinite(end) && end > 0 && targetSeconds >= end);
        if (isEndTarget) {
          finalizeEndedPlayback(audio, selection, {
            wasIntended: true,
            finishedButton: button,
            previousWasVisible: endedDuringScrub.previousWasVisible,
          });
          return Promise.resolve(false);
        }
        silenceLiveReply();
        if (state.speaking) interruptLiveSpeaking();
        else endLiveSpeaking();
        selection.intendedToPlay = true;
        state.clearPendingSeekListeners?.();
        const token = (selection.pendingSeekToken || 0) + 1;
        selection.pendingSeekToken = token;
        if (audio.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA && audio.currentSrc === resolvedUrl) {
          selection.pendingSeek = { target, clampBeforeEnd: false, wrapFromEnd: false, token };
          applySeek(audio, selection, target, {
            clampBeforeEnd: false,
            resumeOnSeeked: true,
            forceResume: true,
            endedDuringScrub,
            token,
          });
        } else {
          if (audio.src !== resolvedUrl) {
            audio.src = url;
            audio.load();
          }
          seekWhenLoaded(audio, selection, target, {
            clampBeforeEnd: false,
            resumeOnSeeked: true,
            forceResume: true,
            endedDuringScrub,
            token,
          });
        }
        return Promise.resolve(true);
      }

      const playing = !audio.paused && !audio.ended && selection.intendedToPlay !== false;
      if (!playing) {
        if (selection.restoreAutoAdvanceOnResume === undefined) {
          selection.restoreAutoAdvanceOnResume = selection.autoAdvanceEnabled !== false;
        }
        selection.autoAdvanceEnabled = false;
        selection.intendedToPlay = false;
      } else {
        silenceLiveReply();
        if (state.speaking) interruptLiveSpeaking();
        else endLiveSpeaking();
      }

      if (audio.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA
          && audio.currentSrc === resolvedUrl) {
        state.clearPendingSeekListeners?.();
        const token = (selection.pendingSeekToken || 0) + 1;
        selection.pendingSeekToken = token;
        selection.pendingSeek = { target, clampBeforeEnd: false, wrapFromEnd: false, token };
        applySeek(audio, selection, target, {
          clampBeforeEnd: false,
          resumeOnSeeked: playing,
          token,
        });
        return Promise.resolve(playing);
      }

      if (audio.src !== resolvedUrl) {
        audio.src = url;
        audio.load();
      }
      seekWhenLoaded(audio, selection, target, {
        clampBeforeEnd: false,
        resumeOnSeeked: playing,
      });
      return Promise.resolve(playing);
    }

    silenceLiveReply();
    if (wasLiveSelf) endLiveSpeaking(true, { keepProgress: true });
    else if (state.speaking) interruptLiveSpeaking();
    else endLiveSpeaking();

    const previousSelection = state.playbackSelection;
    if (previousSelection) {
      previousSelection.intendedToPlay = false;
      delete previousSelection.endedWhileScrubbing;
      previousSelection.pendingSeekToken = (previousSelection.pendingSeekToken || 0) + 1;
      previousSelection.pendingSeek = null;
      if (previousSelection.button !== button) {
        window.VoiceWave?.clearPendingProgress?.(previousSelection.button, { restore: true });
      }
    }
    state.clearPendingSeekListeners?.();
    if (state.activePlayButton) setPlayButton(state.activePlayButton, false);
    const selection = createPlaybackSelection(button, resolvedUrl, {
      autoAdvanceEnabled: true,
      intendedToPlay: true,
      awaitingLoad: true,
      pendingSeekToken: 1,
    });
    audio.pause();
    state.playbackSelection = selection;
    audio.src = url;
    audio.load();
    seekWhenLoaded(audio, selection, target, {
      clampBeforeEnd: false,
      token: selection.pendingSeekToken,
    });
    state.activePlayButton = button;
    const started = audio.play();
    setPlayButton(button, true);
    return started.then(() => {
      if (state.playbackSelection !== selection || !selection.button.isConnected) {
        if (state.playbackSelection === selection) cancelQueuedPlayback({ anySession: true, force: true });
        else if (!state.playbackSelection && !audio.paused) audio.pause();
        return false;
      }
      return true;
    }, (error) => {
      console.debug("message audio did not start", error?.name, playbackDiagnostics(audio));
      if (state.playbackSelection === selection) {
        const abortedAfterPause = error?.name === "AbortError" && !selection.intendedToPlay;
        selection.intendedToPlay = false;
        if (!abortedAfterPause) {
          window.VoiceWave?.clearPendingProgress?.(selection.button, { restore: true });
        }
        if (!audio.paused) audio.pause();
        setPlayButton(selection.button, false);
      }
      return false;
    });
  }

  function cancelQueuedPlayback({ anySession = false, sessionId = null, force = false } = {}) {
    const selection = state.playbackSelection;
    const audio = state.playbackAudio;
    if (!selection || (!force && !selection.awaitingLoad)) return;
    if (!anySession && sessionId !== null && selection.sessionId && selection.sessionId === sessionId) return;
    if (state.pendingReboundEnd?.selection === selection) state.pendingReboundEnd = null;
    selection.awaitingLoad = false;
    selection.intendedToPlay = false;
    selection.pendingSeekToken = (selection.pendingSeekToken || 0) + 1;
    selection.pendingSeek = null;
    state.clearPendingSeekListeners?.();
    window.VoiceWave?.clearPendingProgress?.(selection.button, { restore: true });
    setPlayButton(selection.button, false);
    state.playbackSelection = null;
    if (state.activePlayButton === selection.button) state.activePlayButton = null;
    if (audio) {
      audio.pause();
      if (!selection.buffered) {
        audio.removeAttribute("src");
        audio.load();
      }
    }
  }

  function releasePlayback() {
    cancelQueuedPlayback({ anySession: true, force: true });
    stopPlayback();
    if (replyContext) {
      void replyContext.close().catch(() => {});
      replyContext = null;
    }
  }

  function setupSessionPlaybackListeners() {
    document.addEventListener("therapy:session-open", (event) => {
      const nextId = event.detail?.sessionId;
      cancelQueuedPlayback({ sessionId: typeof nextId === "string" ? nextId : null });
    });
    for (const event of ["therapy:session-new", "therapy:account-changed", "therapy:data-reset"]) {
      document.addEventListener(event, releasePlayback);
    }
    document.addEventListener("therapy:covered", (event) => {
      if (event?.detail?.visualOnly === true) return;
      releasePlayback();
    });
    window.addEventListener("pagehide", releasePlayback);
    document.addEventListener("therapy:session-deleted", (event) => {
      const deletedId = event.detail?.sessionId;
      const current = state.playbackSelection?.sessionId;
      if (!deletedId || current === String(deletedId)) releasePlayback();
      else if (!current) cancelQueuedPlayback({ anySession: true, force: true });
    });
  }

  // Talk was pressed. A message still playing pauses where it is, so playing it again
  // picks up there; dismissing live progress while nothing is spoken would hide the next reply's.
  function stopPlayback() {
    state.pendingReboundEnd = null;
    if (state.speaking || state.liveMsg) interruptLiveSpeaking();
    if (state.playbackSelection) {
      state.playbackSelection.intendedToPlay = false;
      delete state.playbackSelection.endedWhileScrubbing;
    }
    const audio = state.playbackAudio;
    if (!audio) return;
    if (audio.paused) {
      if (state.activePlayButton) setPlayButton(state.activePlayButton, false);
      return;
    }
    audio.pause();
    setPlayButton(state.activePlayButton, false);
  }

  function resumePlayback() {
    if (window.TherapyAccountGate?.isHardLocked?.()) return false;
    const audio = state.playbackAudio;
    const selection = state.playbackSelection;
    if (!audio || !selection || !audio.paused || audio.ended || audio.error) return false;
    if (selection.url !== audio.currentSrc || !selection.button?.isConnected) return false;
    void playAudio(selection.url, selection.button, {
      autoAdvanceEnabled: selection.autoAdvanceEnabled,
    });
    return true;
  }

  function resolveSeekSeconds(end, target, { clampBeforeEnd = false, wrapFromEnd = false } = {}) {
    const hasSeconds = Number.isFinite(target?.seconds);
    const hasRatio = Number.isFinite(target?.ratio);
    const ratio = hasRatio ? Math.min(1, Math.max(0, target.ratio)) : NaN;
    if (!Number.isFinite(end) || end <= 0) {
      return hasSeconds ? Math.max(0, target.seconds) : 0;
    }
    const wanted = hasSeconds ? target.seconds : hasRatio ? ratio * end : 0;
    if (wrapFromEnd && wanted >= end) return 0;
    if (clampBeforeEnd && (!hasRatio || ratio < 1)) {
      return Math.max(0, Math.min(wanted, Math.max(0, end - 0.15)));
    }
    return Math.max(0, Math.min(wanted, end));
  }

  function applySeek(audio, selection, target, options = {}) {
    if (state.playbackSelection !== selection) return;
    const { duration, seekable } = audio;
    const end = Number.isFinite(duration) && duration > 0 ? duration
      : seekable.length > 0 ? seekable.end(seekable.length - 1) : NaN;
    const nextTime = resolveSeekSeconds(end, target, options);
    const shouldResume = options.resumeOnSeeked !== false;
    const forceResume = options.forceResume === true;
    const settle = () => {
      if (state.playbackSelection !== selection) return;
      if (options.token !== undefined && selection.pendingSeekToken !== options.token) return;
      if (!selection.button.isConnected) {
        if (selection.awaitingLoad) cancelQueuedPlayback({ anySession: true, force: true });
        return;
      }
      if (selection.awaitingLoad && audio.currentSrc === selection.url
          && audio.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA && !audio.seeking) {
        selection.awaitingLoad = false;
      }
      selection.pendingSeekToken = null;
      selection.pendingSeek = null;
      window.VoiceWave?.clearPendingProgress?.(selection.button);
      if (forceResume && options.endedDuringScrub
          && (audio.ended || (Number.isFinite(end) && end > 0 && audio.currentTime >= end))) {
        finalizeEndedPlayback(audio, selection, {
          wasIntended: true,
          finishedButton: selection.button,
          previousWasVisible: options.endedDuringScrub.previousWasVisible,
        });
        return;
      }
      if ((!audio.ended || !shouldResume) && Number.isFinite(end) && end > 0) {
        window.VoiceWave?.paintProgress?.(selection.button, audio.currentTime / end);
      }
      if (shouldResume && selection.intendedToPlay !== false
          && (forceResume || !audio.paused) && !audio.ended
          && !(Number.isFinite(end) && end > 0 && audio.currentTime >= end)
          && audio.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA) {
        const resumed = audio.play();
        if (forceResume) {
          state.activePlayButton = selection.button;
          setPlayButton(selection.button, true);
        }
        resumed.then(() => {
          if (forceResume && state.playbackSelection === selection && selection.intendedToPlay
              && !audio.paused && !audio.ended) {
            state.activePlayButton = selection.button;
            setPlayButton(selection.button, true);
          }
        }, () => {
          console.debug("message audio stalled after seek", playbackDiagnostics(audio));
          if (forceResume && state.playbackSelection === selection) {
            selection.intendedToPlay = false;
            if (!audio.paused) audio.pause();
            setPlayButton(selection.button, false);
          }
        });
      }
    };
    audio.currentTime = nextTime;
    if ((!audio.ended || !shouldResume) && Number.isFinite(end) && end > 0) {
      window.VoiceWave?.paintProgress?.(selection.button, nextTime / end);
    }
    if (audio.seeking) {
      audio.addEventListener("seeked", settle, { once: true });
    } else {
      settle();
    }
  }

  // Seeking before the first frame is decoded stalls playback on Android Chrome.
  function seekWhenLoaded(audio, selection, target, options = {}) {
    state.clearPendingSeekListeners?.();
    const token = options.token ?? (selection.pendingSeekToken = (selection.pendingSeekToken || 0) + 1);
    selection.pendingSeek = {
      target,
      clampBeforeEnd: options.clampBeforeEnd === true,
      wrapFromEnd: options.wrapFromEnd === true,
      token,
    };
    const seek = () => {
      if (state.playbackSelection !== selection || selection.pendingSeekToken !== token) return;
      if (!selection.button.isConnected) {
        if (selection.awaitingLoad) cancelQueuedPlayback({ anySession: true, force: true });
        return;
      }
      selection.hasLoadedData = true;
      applySeek(audio, selection, target, { ...options, token });
    };
    if (audio.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA && audio.currentSrc === selection.url) {
      seek();
      return;
    }
    if (audio.currentSrc === selection.url && selection.hasLoadedData
        && audio.readyState >= HTMLMediaElement.HAVE_METADATA) {
      // Mid-seek buffering can drop readyState back to HAVE_METADATA after loadeddata already fired.
      seek();
      return;
    }
    const cleanup = () => {
      audio.removeEventListener("loadeddata", onReady);
      audio.removeEventListener("canplay", onReady);
      audio.removeEventListener("seeked", onReady);
      audio.removeEventListener("error", onAbortOrError);
      audio.removeEventListener("abort", onAbortOrError);
      if (state.clearPendingSeekListeners === cleanup) state.clearPendingSeekListeners = null;
    };
    const onAbortOrError = () => {
      if (audio.error && selection.pendingSeek?.token === token) selection.pendingSeek = null;
      cleanup();
    };
    const onReady = () => {
      if (state.playbackSelection === selection && selection.pendingSeekToken === token
          && audio.readyState < HTMLMediaElement.HAVE_CURRENT_DATA && !selection.hasLoadedData) {
        return;
      }
      cleanup();
      seek();
    };
    state.clearPendingSeekListeners = cleanup;
    audio.addEventListener("loadeddata", onReady);
    audio.addEventListener("canplay", onReady);
    audio.addEventListener("seeked", onReady);
    audio.addEventListener("error", onAbortOrError);
    audio.addEventListener("abort", onAbortOrError);
  }

  function playbackDiagnostics(audio) {
    const { readyState, networkState, currentTime, seeking, duration, paused } = audio;
    return { readyState, networkState, currentTime, seeking, duration, paused, error: audio.error?.code };
  }

  function finalizeEndedPlayback(audio, selection, { wasIntended, finishedButton, previousWasVisible, skipped } = {}) {
    if (selection) {
      selection.intendedToPlay = false;
      delete selection.endedWhileScrubbing;
    }
    if (selection?.url === audio.currentSrc && !selection.wasInaudible && wasIntended) {
      const node = selection.button.closest(".msg");
      if (!selection.buffered) window.PresentationReceipts?.audioCompleted(node, audio);
      else if (audio.completeFromStart) window.PresentationReceipts?.bufferedAudioCompleted?.(node);
    }
    const endedTurnId = selection?.button?.closest(".msg")?.dataset?.turnId ?? null;
    const endedAudible = Boolean(selection?.url === audio.currentSrc && !selection.wasInaudible && wasIntended);
    setPlayButton(finishedButton, false);
    if (finishedButton && wasIntended && selection?.url === audio.currentSrc) {
      window.VoiceWave?.resetProgress?.(finishedButton);
    }
    document.dispatchEvent(new CustomEvent("therapy:archived-playback-ended", {
      detail: {
        sessionId: selection?.sessionId ?? null,
        turnId: endedTurnId,
        audible: endedAudible,
        skipped,
      },
    }));
    if (!selection || !wasIntended || selection.url !== audio.currentSrc) return;
    const next = nextAutoAdvanceTarget(selection);
    if (next) void playAudio(next.url, next.button, { autoAdvance: true, scrollIntoView: previousWasVisible });
  }

  function onScrubCancelled(button) {
    const selection = state.playbackSelection;
    const audio = state.playbackAudio;
    if (!selection || selection.button !== button || !selection.endedWhileScrubbing) return;
    const deferred = selection.endedWhileScrubbing;
    delete selection.endedWhileScrubbing;
    if (!audio || !audio.ended || selection.url !== audio.currentSrc) {
      setPlayButton(button, false);
      return;
    }
    finalizeEndedPlayback(audio, selection, {
      wasIntended: true,
      finishedButton: button,
      previousWasVisible: deferred.previousWasVisible,
    });
  }

  // Minimal valid 1-sample silent PCM WAV data URI for one-time user-gesture autoplay unlock.
  const SILENT_PRIME_WAV = "data:audio/wav;base64,UklGRigAAABXQVZFZm10IBIAAAABAAEARKwAAIhYAQACABAAAABkYXRhAgAAAAEA";
  let playbackAudioPrimed = false;

  function primePlaybackAudio() {
    if (/Android/.test(navigator.userAgent) && window.AudioContext) {
      try {
        replyContext ??= new AudioContext({latencyHint: "playback"});
        if (replyContext.state === "suspended") void replyContext.resume().catch(() => {});
      } catch { /* Keep the media element on devices without Web Audio. */ }
    }
    if (playbackAudioPrimed || state.playbackSelection) return;
    const audio = sharedPlaybackAudio();
    if (!audio || audio.currentSrc || audio.src) {
      playbackAudioPrimed = true;
      return;
    }
    audio.dataset.priming = "true";
    audio.muted = true;
    audio.src = SILENT_PRIME_WAV;
    try {
      const played = audio.play();
      if (played && typeof played.catch === "function") played.catch(() => {});
      audio.pause();
    } catch (_) { /* Autoplay policy or unsupported stub in test harness. */ }
    audio.removeAttribute("src");
    try { audio.load(); } catch (_) { /* stub audio element */ }
    audio.muted = false;
    delete audio.dataset.priming;
    playbackAudioPrimed = true;
  }

  function sharedPlaybackAudio() {
    if (state.playbackAudio) return state.playbackAudio;
    const audio = document.createElement("audio");
    audio.preload = "auto";
    audio.hidden = true;
    audio.addEventListener("ended", () => {
      if (audio.dataset.priming === "true" || !audio.ended) return;
      const selection = state.playbackSelection;
      const wasIntended = selection?.intendedToPlay === true;
      const finishedButton = state.activePlayButton || selection?.button || null;
      const previousWasVisible = isMessageVisibleInContainer(finishedButton?.closest(".msg"));
      if (selection && wasIntended && selection.url === audio.currentSrc
          && window.VoiceWave?.isScrubbing?.(selection.button)) {
        selection.endedWhileScrubbing = { previousWasVisible };
        selection.intendedToPlay = false;
        return;
      }
      finalizeEndedPlayback(audio, selection, { wasIntended, finishedButton, previousWasVisible });
    });
    const noteInaudible = () => {
      if ((audio.muted || audio.volume === 0) && state.playbackSelection) {
        state.playbackSelection.wasInaudible = true;
      }
    };
    audio.addEventListener("volumechange", noteInaudible);
    audio.addEventListener("play", () => {
      if (audio.dataset.priming === "true") return;
      if (state.playbackSelection?.url === audio.currentSrc) {
        state.playbackSelection.intendedToPlay = true;
      }
      noteInaudible();
    });
    audio.addEventListener("pause", () => {
      if (audio.dataset.priming === "true") return;
      if (audio.paused && !audio.ended && state.playbackSelection?.url === audio.currentSrc) {
        state.playbackSelection.intendedToPlay = false;
      }
      if (audio.paused && !(audio.ended && window.VoiceWave?.isScrubbing?.(state.playbackSelection?.button))) {
        setPlayButton(state.activePlayButton, false);
      }
    });
    audio.addEventListener("error", () => {
      if (audio.dataset.priming === "true") return;
      if (audio.error) {
        state.clearPendingSeekListeners?.();
        if (state.playbackSelection) {
          state.playbackSelection.intendedToPlay = false;
          state.playbackSelection.pendingSeek = null;
        }
        const failedButton = state.activePlayButton || state.playbackSelection?.button || null;
        const restored = failedButton
          ? window.VoiceWave?.clearPendingProgress?.(failedButton, { restore: true }) === true
          : false;
        if (!audio.paused) audio.pause();
        setPlayButton(failedButton, false);
        if (failedButton && !restored) window.VoiceWave?.resetProgress?.(failedButton);
      }
    });
    const readDuration = () => {
      // Selection outlives pause. currentSrc belongs to the resource that
      // emitted metadata, whereas src can already point at the next message.
      const selection = state.playbackSelection;
      if (selection?.url === audio.currentSrc && selection.button.dataset.audioUrl === selection.url) {
        window.VoiceWave?.setMediaDuration(selection.button, audio.duration);
      }
    };
    audio.addEventListener("playing", () => {
      const selection = state.playbackSelection;
      if (selection && selection.awaitingLoad && selection.url === audio.currentSrc
          && !selection.pendingSeekToken && !audio.seeking
          && audio.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA) {
        selection.awaitingLoad = false;
      }
    });
    audio.addEventListener("loadeddata", () => {
      if (state.playbackSelection?.url === audio.currentSrc) {
        state.playbackSelection.hasLoadedData = true;
      }
    });
    audio.addEventListener("loadedmetadata", readDuration);
    audio.addEventListener("durationchange", readDuration);
    document.body.appendChild(audio);
    state.playbackElement = audio;
    return audio;
  }

  function setPlayButton(button, playing) {
    if (!button) return;
    if (window.VoiceWave && button.closest(".voice-wave")) {
      VoiceWave.setPlayback(button, sharedPlaybackAudio(), playing);
      if (!playing && state.activePlayButton === button) state.activePlayButton = null;
      return;
    }
    setButtonIcon(button, playing ? "i-pause" : "i-play");
    button.setAttribute("aria-label", window.I18n?.t(playing ? "pauseAudio" : "playAudio")
      || (playing ? "Pause message audio" : "Play message audio"));
    if (!playing && state.activePlayButton === button) state.activePlayButton = null;
  }

  function setupAudioPresence() {
    const audio = byId("bot-audio");
    if (!audio) return;
    const cancelIfAudibleDownlink = () => {
      if (!audio.muted && audio.volume > 0 && state.silencedStretch === null) {
        cancelQueuedPlayback({ anySession: true });
      }
    };
    audio.addEventListener("playing", () => {
      if (audio.dataset.priming === "true" || state.liveRestart) return;
      cancelIfAudibleDownlink();
      setPresence("speaking");
    });
    audio.addEventListener("play", () => {
      if (audio.dataset.priming === "true" || state.liveRestart) return;
      cancelIfAudibleDownlink();
      setPresence("speaking");
    });
    audio.addEventListener("volumechange", () => {
      if (audio.dataset.priming === "true") return;
      if (!audio.paused && !audio.ended) cancelIfAudibleDownlink();
    });
    audio.addEventListener("pause", () => { if (audio.dataset.priming !== "true") setPresence(baseConnectedPresence()); });
    audio.addEventListener("ended", () => { if (audio.dataset.priming !== "true") setPresence(baseConnectedPresence()); });
    audio.addEventListener("emptied", () => { if (audio.dataset.priming !== "true") setPresence(baseConnectedPresence()); });
  }

  function baseConnectedPresence() {
    return state.micOff ? "mic-off" : "listening";
  }

  function liveAudioPlaying() {
    const audio = byId("bot-audio");
    return Boolean(audio && !audio.paused && !audio.ended && audio.readyState > 2);
  }

  async function fetchJson(url) {
    const response = await fetch(url, {
      cache: "no-cache",
      signal: AbortSignal.timeout(AVATAR_ASSET_TIMEOUT_MS),
    });
    if (!response.ok) throw new Error(`Could not load ${url}`);
    return response.json();
  }

  function safeAudioUrl(value) {
    if (typeof value !== "string" || !value.trim()) return "";
    try {
      const url = new URL(value, window.location.href);
      if (url.protocol === "blob:" || url.origin === window.location.origin) return url.href;
    } catch {
      return "";
    }
    return "";
  }

  function avatarUrl(id, file) {
    return `/avatars/${encodeURIComponent(id)}/${file}`;
  }

  function byId(id) {
    return document.getElementById(id);
  }

  function buildIcon(id, className = "") {
    const span = document.createElement("span");
    if (className) span.className = className;
    span.setAttribute("aria-hidden", "true");
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.classList.add("icon");
    const use = document.createElementNS("http://www.w3.org/2000/svg", "use");
    use.setAttribute("href", `#${id}`);
    svg.appendChild(use);
    span.appendChild(svg);
    return span;
  }

  function setButtonIcon(button, id) {
    button.replaceChildren(buildIcon(id));
  }

  function setText(id, value) {
    const el = byId(id);
    if (el) el.textContent = value;
  }

  function isDarkScheme() {
    return Boolean(state.schemeQuery?.matches);
  }

  function isObject(value) {
    return typeof value === "object" && value !== null;
  }

  function nonEmptyString(value) {
    return typeof value === "string" && value.trim() ? value.trim() : "";
  }

  function cssColor(value) {
    const text = nonEmptyString(value);
    if (/^#[0-9a-f]{3,8}$/i.test(text)) return text;
    if (/^(rgb|hsl)a?\(/i.test(text)) return text;
    return "";
  }

  function safeAvatarId(value) {
    const text = nonEmptyString(value);
    if (!SAFE_ID.test(text)) return "";
    const id = text.toLowerCase();
    return Object.hasOwn(AVATAR_ALIASES, id) ? AVATAR_ALIASES[id] : text;
  }

  function titleFromId(id) {
    return id
      .split(/[-_]+/)
      .filter(Boolean)
      .map((part) => part.charAt(0).toUpperCase() + part.slice(1).toLowerCase())
      .join(" ") || DEFAULT_MANIFEST.name;
  }

  function storageGet(key) {
    try {
      return window.localStorage.getItem(key);
    } catch {
      return null;
    }
  }

  function storageSet(key, value) {
    try {
      window.localStorage.setItem(key, value);
    } catch {
      /* Storage can be unavailable in privacy modes; the UI still works. */
    }
  }

  function safeCall(fn, ...args) {
    if (typeof fn !== "function") return;
    try {
      fn(...args);
    } catch (error) {
      console.warn("Companion callback failed", error);
    }
  }
})();
